"""One probe session on an AlpaSim PAI scene (NuRec reconstruction, NRE renderer) instead of CARLA.

    source <Alpasim_garage>/env.sh
    PYTHONPATH=<this repo>:$PYTHONPATH python -m reins.alpasim_session SCENE_ID SESSION_DIR

Launched by scripts/run_session_alpasim.sh (reins run --benchmark alpasim). The daemon is the real
``ProbeAgent`` on the sensors track, with stub ``carla`` / ``leaderboard`` / ``srunner`` modules: the
driver's client, commands, percepts, code tool and perception service are the CARLA ones, unchanged.
This file only replaces the two ends that touch the simulator:

  sensors   the runtime's camera JPEGs, resampled into the daemon's camera rig (RigViews), and its
            egomotion as speed, acceleration and pose
  control   the daemon's active plan (or hold / raw control) as the trajectory AlpaSim's own linear
            MPC tracks (its default, the nonlinear one, swerved). The daemon's PID, and so PID_PRESET, has no effect here.

AlpaSim comes through Alpasim_garage's ``AlpasimDriveEnv``. The renderer is the full one: NRE with its
harmonizer, and the ego's hood drawn on the front camera (Alpasim_garage checks and stages the overlay,
refusing to start without it). Only speed-ups that leave the photos alone are used: no drive call during
the 1.7 s the recording is replayed, JPEGs decoded only on the steps the driver looks at.

With every percept, frames/frame_<step>/scene_input.json holds what FlexFuser (flexfuser_server.py,
behind the perception service) needs: the simulator's own messages for the front camera now and 1 s
ago, and the ego poses in between.

Time: AlpaSim steps every 0.1 s, the daemon every 0.05 s tick, so one step is two ticks.

Frames: AlpaSim's local and rig frames are x forward, y LEFT, yaw counter-clockwise, the rig's origin
at the rear axle. The daemon's world is CARLA's (y right, yaw clockwise) and its ego origin is the
middle of the car. ``d`` below is how far the body's middle is ahead of the rig's origin.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os
import signal
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

STEP_S = 0.1            # AlpaSim's PAI control step
TICKS_PER_STEP = 2      # the daemon's 0.05 s ticks in one step
HORIZON = 40            # plan poses handed to AlpaSim, STEP_S apart
ACCEL_MPS2, BRAKE_MPS2, JERK_MPS3 = 2.5, 6.0, 12.0
REJOIN_S, REJOIN_MIN_M = 1.5, 4.0       # how gently the ego comes back to its plan (poses_along)
WHEELBASE_M, MAX_STEER_RAD = 2.9, math.radians(35.0)   # set_control only


# ------------------------------------------------------------------ plans -> AlpaSim (pure numpy)
def speed_profile(v0: float, v_target: float, a0: float = 0.0, accel: float = ACCEL_MPS2, brake: float = BRAKE_MPS2,
                  n: int = HORIZON, dt: float = STEP_S) -> np.ndarray:
    """Distance driven after 1..n steps, from v0 towards v_target, the acceleration building up from the
    car's own (a0) at JERK_MPS3. Full braking at once is a trajectory no car can follow: it runs past the
    poses and the controller turns the car to get back to them (2026-12-10: 6 deg at 14 m/s)."""
    v_target = max(float(v_target), 0.0)
    v, a, s, out = max(v0, 0.0), float(np.clip(a0, -brake, accel)), 0.0, []
    for _ in range(n):
        gap = v_target - v
        # ease off in time: the speed still to change while the acceleration comes back to zero
        ease = math.sqrt(2.0 * JERK_MPS3 * abs(gap))
        want = min(accel, ease) if gap > 0 else (-min(brake, ease) if gap < 0 else 0.0)
        a = float(np.clip(want, a - JERK_MPS3 * dt, a + JERK_MPS3 * dt))
        new = max(v + a * dt, 0.0)
        if gap != 0.0 and (new - v_target) * (v - v_target) <= 0:
            new, a = v_target, 0.0
        s += 0.5 * (v + new) * dt
        v = new
        out.append(s)
    return np.asarray(out)


def plan_speed(plan_ego: np.ndarray, target_speed, interval_s: float) -> float:
    """The speed a plan asks for: target_speed, else its spacing (points interval_s apart)."""
    if target_speed is not None:
        return max(float(target_speed), 0.0)
    if len(plan_ego) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(plan_ego, axis=0), axis=1).mean() / interval_s)


def poses_along(path: np.ndarray, s: np.ndarray, speed: float = 0.0) -> np.ndarray:
    """(x, y, yaw) after driving the distances ``s`` along a plan, from the ego's pose (the origin,
    heading +x). ``path``: the plan's points in the ego frame, from where it was issued on; straight on
    past its end.

    The ego is never exactly on the plan. Its offset and heading error fade out over REJOIN_S seconds of
    driving: aiming at the next waypoint instead, which may be 1 m away, turns a few centimetres into a
    violent swerve at speed (2026-12-10: 50 m/s2 sideways at 22 m/s on a straight plan)."""
    from scipy.interpolate import CubicHermiteSpline

    pts = [np.asarray(path[0], float)]
    for p in path[1:]:
        if np.linalg.norm(p - pts[-1]) > max(0.3, 0.3 * speed):      # a 5 cm kink over 3 m is a jerk at 80 km/h
            pts.append(np.asarray(p, float))
    if len(pts) < 2:
        return np.stack([s, np.zeros_like(s), np.zeros_like(s)], axis=1)
    pts = np.asarray(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.diff(pts, axis=0) / seg[:, None]
    w = (seg[1:] / (seg[:-1] + seg[1:]))[:, None]            # the nearer neighbour's direction counts more
    tan = np.vstack([d[0], w * d[:-1] + (1 - w) * d[1:], d[-1]])
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-6)
    curve = CubicHermiteSpline(cum, pts, tan)

    def at(u):
        inside = np.clip(u, 0.0, cum[-1])
        g = curve(inside, 1)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-6)
        return curve(inside) + (u - inside)[:, None] * g, g

    grid = np.arange(0.0, cum[-1] + 30.0, 0.1)
    xy, g = at(grid)
    k = int(np.argmin(np.linalg.norm(xy, axis=1)))           # where the ego is along the plan
    s0, t0 = grid[k], g[k]
    off = float(-xy[k] @ np.array([-t0[1], t0[0]]))          # the ego's offset to the LEFT of it
    slope = math.tan(float(np.clip(-math.atan2(t0[1], t0[0]), -0.6, 0.6)))     # and how its heading differs
    rejoin = max(REJOIN_MIN_M, REJOIN_S * speed)
    fine = np.arange(0.0, float(s[-1]) + 0.5, 0.1)
    xy, g = at(s0 + fine)
    q = np.minimum(fine / rejoin, 1.0)
    fade = off * (1 - 3 * q ** 2 + 2 * q ** 3) + slope * rejoin * (q - 2 * q ** 2 + q ** 3)
    xy = xy + fade[:, None] * np.column_stack([-g[:, 1], g[:, 0]])
    step = np.gradient(xy, axis=0)
    yaw = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return np.column_stack([np.interp(s, along, xy[:, 0]), np.interp(s, along, xy[:, 1]), np.interp(s, along, yaw)])


def raw_poses(v0: float, steer: float, throttle: float, brake: float) -> np.ndarray:
    """A kinematic-bicycle roll-out of set_control (steer + = right, as CARLA)."""
    x = y = yaw = 0.0
    v, out = max(v0, 0.0), []
    k = -math.tan(steer * MAX_STEER_RAD) / WHEELBASE_M
    for _ in range(HORIZON):
        v = max(v + (3.0 * throttle - 8.0 * brake) * STEP_S, 0.0)
        yaw += v * k * STEP_S
        x, y = x + v * math.cos(yaw) * STEP_S, y + v * math.sin(yaw) * STEP_S
        out.append((x, y, yaw))
    return np.asarray(out)


def to_rig(poses: np.ndarray, d: float) -> np.ndarray:
    """Poses of the body's middle, in its current frame -> poses of the rig's origin, in its own."""
    x, y, yaw = poses.T
    return np.column_stack([x + d - d * np.cos(yaw), y - d * np.sin(yaw), yaw])


# ------------------------------------------------------------------ route
def merge_route(known: np.ndarray, sent: np.ndarray) -> np.ndarray:
    """The route known so far, continued by the section the runtime sends now (both in world points).
    It only ever sends 40 to 80 m ahead, so the part nearer than that is known only from earlier steps."""
    if len(sent) == 0:
        return known
    if len(known) == 0:
        return sent
    d = np.linalg.norm(known - sent[0], axis=1)
    i = int(np.argmin(d))
    return np.vstack([known[:i], sent]) if d[i] < 6.0 else sent


def route_ahead(route: np.ndarray, ego_xy: np.ndarray, spacing_m: float = 8.0) -> np.ndarray:
    """The known route points still ahead, thinned. Nothing is made up between the ego and the first one."""
    if len(route) == 0:
        return route
    i = int(np.argmin(np.linalg.norm(route - ego_xy, axis=1)))
    if i + 1 < len(route):      # past the nearest point already?
        seg = route[i + 1] - route[i]
        i += int(np.dot(ego_xy - route[i], seg) > 0)
    elif len(route) > 1 and np.dot(ego_xy - route[i], route[i] - route[i - 1]) > 0:
        return route[:0]        # past the end of what the clip gives
    out = [route[i]]
    for p in route[i + 1:]:
        if np.linalg.norm(p - out[-1]) >= spacing_m:
            out.append(p)
    return np.asarray(out)


# ------------------------------------------------------------------ cameras
class RigViews:
    """The daemon's pinhole cameras resampled from the PAI rig's f-theta images: rotation only, each
    pixel from the source camera that sees its ray closest to its axis (Alpasim_garage's ftheta)."""

    def __init__(self, available: Dict[str, Any], source_ids: Tuple[str, ...], cameras: List[Dict[str, Any]], d: float):
        from alpasim_garage.ftheta import FthetaCamera

        self.ids = source_ids            # the sources of a camera that names none itself ("sources")
        used = {c for cam in cameras for c in cam.get("sources", source_ids)}
        self.src = {c: FthetaCamera(available[c]) for c in used}
        self.pos = {c: available[c].rig_to_camera.vec for c in used}
        self.cams = cameras
        self.maps: Dict[str, list] = {}
        self.coverage: Dict[str, float] = {}
        self.d = d

    def _rays(self, cam: Dict[str, Any]) -> np.ndarray:
        w, h = cam["width"], cam["height"]
        f = (w / 2.0) / math.tan(math.radians(cam["fov"]) / 2.0)
        u, v = np.meshgrid((np.arange(w) + 0.5 - w / 2.0) / f, (np.arange(h) + 0.5 - h / 2.0) / f)
        yaw, pitch = -math.radians(cam["yaw"]), math.radians(cam.get("pitch", 0.0))   # yaw: CARLA clockwise -> rig
        cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
        fwd, right = np.array([cp * cy, cp * sy, sp]), np.array([sy, -cy, 0.0])
        down = -np.array([-sp * cy, -sp * sy, cp])
        r = fwd + u[..., None] * right + v[..., None] * down
        r = r.reshape(-1, 3)
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def build(self, hw: Dict[str, Tuple[int, int]]) -> None:
        """Maps for images of these sizes; sets each camera's x / y / z to its main source's mount."""
        for cam in self.cams:
            rays, shape = self._rays(cam), (cam["height"], cam["width"])
            best, which, px = np.full(len(rays), np.inf), np.full(len(rays), -1), []
            ids = tuple(cam.get("sources", self.ids))
            for i, c in enumerate(ids):
                p, theta, ok = self.src[c].project(rays, hw[c])
                better = ok & (theta < best)
                best[better], which[better] = theta[better], i
                px.append(p.astype(np.float32))
            self.maps[cam["id"]] = [(c, px[i][:, 0].reshape(shape), px[i][:, 1].reshape(shape), (which == i).reshape(shape))
                                    for i, c in enumerate(ids) if (which == i).any()]
            self.coverage[cam["id"]] = round(float((which >= 0).mean()), 3)
            share = [int((which == i).sum()) for i in range(len(ids))]
            m = self.pos[ids[int(np.argmax(share))]]
            cam.update(x=round(m.x - self.d, 3), y=round(-m.y, 3), z=round(m.z, 3))

    def view(self, cam_id: str, images: Dict[str, np.ndarray]) -> np.ndarray:
        import cv2

        out = None
        for c, mx, my, mask in self.maps[cam_id]:
            got = cv2.remap(images[c], mx, my, cv2.INTER_AREA if mx.shape[0] < 400 else cv2.INTER_LINEAR)
            out = np.zeros_like(got) if out is None else out
            out[mask] = got[mask]
        return out


class LazyInput(dict):
    """A tick's ``input_data``: the cameras' BGR images are decoded and resampled when first read."""

    def __init__(self, base: Dict[str, Any], jpegs: Dict[str, bytes], views: RigViews, frame: int):
        super().__init__(base)
        self._jpegs, self._views, self._frame, self._decoded = jpegs, views, frame, None

    def __missing__(self, cam_id: str):
        if self._decoded is None:
            self._decoded = {c: decode_bgr(j) for c, j in self._jpegs.items()}
        self[cam_id] = (self._frame, self._views.view(cam_id, self._decoded))
        return self[cam_id]


def decode_bgr(jpeg: bytes) -> np.ndarray:
    import cv2

    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


# ------------------------------------------------------------------ FlexFuser's input
FRONT, TELE = "camera_front_wide_120fov", "camera_front_tele_30fov"
# Extra front views for lib/lights.py: a light 50 m away is 2 px in CAM_FRONT and ~20 px in CAM_TELE.
# Written with every percept as <id>_full.jpg, and not in the percept's default views.
LIGHT_CAMERAS = [
    {"id": "CAM_TELE", "yaw": 0.0, "pitch": 0.0, "width": 1600, "height": 900, "fov": 28, "sources": [TELE]},
    {"id": "CAM_LIGHTS", "yaw": 0.0, "pitch": 12.0, "width": 1600, "height": 900, "fov": 90, "sources": [FRONT]},
]
HOOD_RIG = "hyperion_8_1"       # AlpaSim's runtime.simulation_config.ego_mask_rig_config_id


class Recorder:
    """Keeps the last seconds of the runtime's messages to the driver, as sent: the session start, the
    front camera's frames and the egomotion. The route is not kept: perception does not need it."""

    KEEP_US = 2_500_000

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.start = b""
        self.images: Dict[int, bytes] = {}
        self.ego: Dict[int, bytes] = {}

    def install(self, driver_cls: type) -> None:
        def wrap(name: str, keep) -> None:
            original = getattr(driver_cls, name)

            def method(servicer, request, context):
                keep(request)
                return original(servicer, request, context)
            setattr(driver_cls, name, method)
        wrap("start_session", self._start)
        wrap("submit_image_observation", self._image)
        wrap("submit_egomotion_observation", self._egomotion)

    def _start(self, request) -> None:
        data = request.SerializeToString()
        with self._lock:
            self.start, self.images, self.ego = data, {}, {}

    def _image(self, request) -> None:
        if request.camera_image.logical_id == FRONT:
            self._add(self.images, int(request.camera_image.frame_end_us), request)

    def _egomotion(self, request) -> None:
        if request.trajectory.poses:
            self._add(self.ego, int(request.trajectory.poses[-1].timestamp_us), request)

    def _add(self, store: Dict[int, bytes], t_us: int, request) -> None:
        data = request.SerializeToString()
        with self._lock:
            store[t_us] = data
            for t in [t for t in store if t < t_us - self.KEEP_US]:
                del store[t]

    def scene_input(self, image_time_us: int, now_us: int, d: float) -> Dict[str, Any]:
        with self._lock:
            if not self.images:
                raise RuntimeError("no front camera frame recorded yet for scene_input")
            keys = sorted(self.images)
            candidates = [t for t in keys if t <= image_time_us]
            cur = candidates[-1] if candidates else keys[0]
            past = min(keys, key=lambda t: abs(t - (cur - 1_000_000)))
            selected = [self.images[t] for t in sorted({past, cur})]
            ego_msgs = [self.ego[t] for t in sorted(self.ego) if t <= now_us]
            start_msg = self.start
        b64 = lambda m: base64.b64encode(m).decode()  # noqa: E731
        return {"session": b64(start_msg), "images": [b64(m) for m in selected],
                "egomotion": [b64(m) for m in ego_msgs],
                "time_us": now_us, "rig_to_centre_m": d}


def check_hood() -> str:
    """The front camera's hood overlay NRE will draw. Raises when it is missing: NRE would not say."""
    f = Path(os.environ["ALPASIM_PAI_ROOT"]) / "nre-artifacts" / "ego-hoods" / HOOD_RIG / f"{FRONT}.png"
    if not f.is_file():
        raise RuntimeError(f"no ego hood at {f}: the front camera would be rendered without the car's hood")
    return str(f)


# ------------------------------------------------------------------ the daemon
def install_stubs() -> None:
    """What reins.agent imports and the sensors track never uses."""
    def mod(name: str, **attrs: Any) -> types.ModuleType:
        m = sys.modules.setdefault(name, types.ModuleType(name))
        m.__dict__.update(attrs)
        return m

    class VehicleControl:
        def __init__(self) -> None:
            self.steer = self.throttle = self.brake = 0.0

    class AutonomousAgent:
        pass

    mod("carla", VehicleControl=VehicleControl)
    aa = mod("leaderboard.autoagents.autonomous_agent", AutonomousAgent=AutonomousAgent,
             Track=types.SimpleNamespace(SENSORS="SENSORS"))
    mod("leaderboard")
    mod("leaderboard.autoagents", autonomous_agent=aa)
    for name in ("srunner", "srunner.scenariomanager"):
        mod(name)
    mod("srunner.scenariomanager.carla_data_provider", CarlaDataProvider=None)


def make_agent_class():
    from reins import agent as agent_mod
    from reins import geometry as geo

    class AlpasimProbeAgent(agent_mod.ProbeAgent):
        alpasim_pose: Dict[str, float] = {}
        alpasim_route: np.ndarray = np.zeros((0, 2))
        _alpasim_plan = None                             # the plan in flight, and where it was issued
        _alpasim_start: np.ndarray = np.zeros((1, 2))
        alpasim_known: np.ndarray = np.zeros((0, 2))     # world points, every section sent so far
        alpasim_ahead: np.ndarray = np.zeros((0, 2))     # ... those still ahead
        alpasim_scene_input = None       # () -> dict, what the scene service needs at this step

        def _percept(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
            out = super()._percept(cmd)
            if self._full_res_frames:
                self._write_cameras(Path(out["frames_dir"]), [c["id"] for c in LIGHT_CAMERAS], 1.0, suffix="_full")
            if self.alpasim_scene_input is not None:
                (Path(out["frames_dir"]) / "scene_input.json").write_text(json.dumps(self.alpasim_scene_input()))
            return out

        def _estimate_pose(self, input_data: dict, speed: float) -> Dict[str, float]:
            return {**self.alpasim_pose, "speed": speed}       # the runtime's egomotion, no GNSS

        def _update_route_progress(self) -> None:
            e = self._ego
            xy = (e["x"], e["y"])
            sent = geo.ego_to_world(xy, e["yaw"], self.alpasim_route) if len(self.alpasim_route) else np.zeros((0, 2))
            self.alpasim_known = merge_route(self.alpasim_known, sent)
            self.alpasim_ahead = route_ahead(self.alpasim_known, np.asarray(xy))
            # for render_bev: the known points, or no route at all
            known = len(self.alpasim_ahead) >= 2
            self._route = self.alpasim_ahead if known else None
            self._route_cum = geo.cumulative_arclength(self._route) if known else None
            self._route_options = ["LANEFOLLOW"] * len(self.alpasim_ahead)
            self._route_idx, self._route_s, self._route_lat = 0, 0.0, 0.0

        def _nav(self):
            e = self._ego
            pts = geo.world_to_ego((e["x"], e["y"]), e["yaw"], self.alpasim_ahead) if len(self.alpasim_ahead) else []
            return {"route_points_ego": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts],
                    "route_points_at_m": [round(float(np.hypot(*p)), 1) for p in pts]}

        def _sensor_observe(self) -> Dict[str, Any]:
            out = super()._sensor_observe()
            b = self._ego_body
            out["legend"] = (
                "AlpaSim: the scene is only in the cameras (percept). Route points are the real route, in the ego frame "
                "(fwd ahead, left to the LEFT), and are exact; route_points_at_m is how far each is in a straight line. "
                "Only the route 40 to 80 m ahead is ever announced, so the first points can be far: how the road gets there "
                "is not given, find it in the cameras and the map. An empty list means the clip's route has ended: keep "
                f"following your road. Distances are to the ego ORIGIN: your body reaches {b['front_m']:.2f} m ahead of it, "
                f"{b['rear_m']:.2f} m behind and {b['half_width_m']:.2f} m each side, so subtract that before calling a "
                "distance clearance")
            return out

        def _status(self) -> Dict[str, Any]:
            return {**super()._status(), "route": None}

        def alpasim_plan(self, d: float) -> np.ndarray:
            """(HORIZON, 3) rig-frame poses for the mode the driver left the daemon in."""
            e, a0 = self._ego, float(self._last_input["IMU"][1][0])
            if self._mode == "raw":
                return to_rig(raw_poses(e["speed"], **self._raw), d)
            if self._mode == "plan" and self._plan_world is not None and not self._plan_done:
                if self._plan_world is not self._alpasim_plan:       # a new plan starts where the ego is now
                    self._alpasim_plan, self._alpasim_start = self._plan_world, np.array([[e["x"], e["y"]]])
                path = geo.world_to_ego((e["x"], e["y"]), e["yaw"], np.vstack([self._alpasim_start, self._plan_world]))
                v = plan_speed(path[1:], self._plan_speed, self._plan_interval_s)
                return to_rig(poses_along(path, speed_profile(e["speed"], v, a0), e["speed"]), d)
            s = speed_profile(e["speed"], 0.0, a0)
            return to_rig(np.column_stack([s, np.zeros_like(s), np.zeros_like(s)]), d)

    return AlpasimProbeAgent


def main(argv: List[str]) -> int:
    scene_id, out = argv[0], Path(argv[1]).resolve()
    import yaml
    from alpasim_garage.driver_server import EgoDriver
    from alpasim_garage.env import AlpasimDriveEnv, EnvConfig
    from alpasim_garage.ftheta import PAI_SOURCE_IDS

    install_stubs()
    Agent = make_agent_class()
    t_start = time.time()
    flexfuser = os.environ.get("FLEXFUSER", "0") == "1"
    recorder = Recorder()
    recorder.install(EgoDriver)
    env = AlpasimDriveEnv(EnvConfig(
        track="pai", scenes=(scene_id,), rig="pai", render=False, ego_hood=True, skip_force_gt_drive=True,
        renderer_cache_size=2, plan_poses=HORIZON, plan_timestep=STEP_S, log_dir=str(out / "alpasim"),
        # the simulation waits inside a drive call while the driver thinks
        drive_timeout_s=86400.0, gpu=int(os.environ.get("GPU_RANK", "0")),
        wizard_overrides=("controller=default",)))           # AlpaSim's linear MPC; its preset's is the nonlinear one
    def _on_signal(signum, _frame):
        raise SystemExit(128 + signum)
    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)
    timing: Dict[str, Any] = {"services_up_s": round(time.time() - t_start, 1), "step_s": []}
    agent = None
    result: Dict[str, Any] = {"benchmark": "alpasim", "scene": scene_id, "harmonizer": True, "ego_hood": True, "controller": "linear"}
    try:
        t0 = time.time()
        _, info = env.reset(options={"scenario": scene_id})
        timing["reset_s"] = round(time.time() - t0, 1)
        ep = env._ep
        if getattr(ep, "stack", None) is not None and getattr(ep.stack, "hood_file", None):
            result["ego_hood"] = ep.stack.hood_file
        session = env.driver.session(ep.uuid)
        box, centre = session.bounding_box, session.rig_to_bounding_box.vec
        d = float(centre.x)

        cfg = yaml.safe_load((out / "config.yaml").read_text())
        assert cfg["access"] == "sensors", "AlpaSim sessions are on the sensors track only"
        cfg["output_dir"] = str(out)
        cfg["ego"] = {"front_m": box.size_x / 2, "rear_m": box.size_x / 2, "half_width_m": box.size_y / 2}
        cfg["ego"] = {k: round(float(v), 3) for k, v in cfg["ego"].items()}
        cfg["percept"]["cams"] = cfg["percept"]["cams"] or [c["id"] for c in cfg["cameras"]]
        cfg["cameras"] += [{"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, **c} for c in LIGHT_CAMERAS]
        views = RigViews(session.available_cameras, PAI_SOURCE_IDS, cfg["cameras"], d)
        from PIL import Image
        views.build({c: Image.open(io.BytesIO(j)).size[::-1] for c, j in ep.snapshot.jpegs.items()})
        (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        result.update(ego_body=cfg["ego"], rig_to_centre_m=round(d, 3), view_coverage=views.coverage)

        agent = Agent()
        agent.setup(str(out / "config.yaml"))
        print(f"[alpasim] scene {scene_id} ready: body {cfg['ego']}, coverage {views.coverage}", flush=True)

        step, done = 0, False
        while not done:
            x, y, yaw = (float(v) for v in info["ego_pose"])
            agent.alpasim_pose = {"x": x + d * math.cos(yaw), "y": -(y + d * math.sin(yaw)), "yaw": -math.degrees(yaw)}
            route = np.asarray(info["route_xy"], float).reshape(-1, 2)
            agent.alpasim_route = route[np.isfinite(route).all(axis=1)] - [d, 0.0]
            a = info["acceleration"]
            compass = math.radians(agent.alpasim_pose["yaw"] + 90.0) % (2 * math.pi)
            base = {"SPEED": (step, {"speed": float(info["speed"])}), "GPS": (step, np.zeros(3)),
                    "IMU": (step, np.array([a[0], -a[1], 9.81, 0.0, 0.0, 0.0, compass]))}
            if flexfuser:
                snap, now = env._ep.snapshot, int(info["timestamp_us"])
                agent.alpasim_scene_input = lambda: recorder.scene_input(snap.image_time_us, now, d)
            data = LazyInput(base, env._ep.snapshot.jpegs, views, step)
            for sub in range(TICKS_PER_STEP):
                agent.run_step(data, step * STEP_S + sub * STEP_S / TICKS_PER_STEP)   # blocks while paused
            t0 = time.time()
            _, _, _, done, info = env.step(agent.alpasim_plan(d).astype(np.float64))
            timing["step_s"].append(round(time.time() - t0, 3))
            step += 1
        metrics = info["episode_metrics"]
        if metrics.get("alpasim_status") == "crashed":
            result.update(status=f"failed: {metrics.get('alpasim_failure') or 'crashed'}", steps=step, metrics=metrics)
        else:
            result.update(status="completed", steps=step, metrics=metrics)
    except BaseException as e:
        result.update(status=f"failed: {e!r}", metrics={"alpasim_score": 0.0})
        print(f"[alpasim] {e!r}", flush=True)
    finally:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
        steps = timing.pop("step_s")
        if len(steps) > 1:     # the last one includes the scene's evaluation
            timing.update(step_mean_s=round(float(np.mean(steps[:-1])), 3), step_p95_s=round(float(np.percentile(steps[:-1], 95)), 3),
                          sim_total_s=round(float(np.sum(steps)), 1), eval_s=steps[-1])
        timing["session_total_s"] = round(time.time() - t_start, 1)
        result["timing"] = timing
        # before the reply that tells the driver the route has ended
        (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
        if agent is not None:
            agent.destroy()
        env.close()
    print(f"[alpasim] {result['status']}: {json.dumps(result['timing'])}", flush=True)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
