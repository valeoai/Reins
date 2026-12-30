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
ACCEL_MPS2, BRAKE_MPS2, JERK_MPS3 = 3.0, 6.0, 12.0
REJOIN_S, REJOIN_MIN_M = 1.0, 2.0       # how gently the ego comes back to its plan (poses_along)
WHEELBASE_M, MAX_STEER_RAD = 2.9, math.radians(35.0)   # set_control only


# ------------------------------------------------------------------ plans -> AlpaSim (pure numpy)
def speed_profile(v0: float, v_target: float, a0: float = 0.0, accel: float = ACCEL_MPS2, brake: float = BRAKE_MPS2,
                  n: int = HORIZON, dt: float = STEP_S) -> np.ndarray:
    """Distance driven after 1..n steps, from v0 towards v_target, the acceleration building up from the
    car's own (a0) at JERK_MPS3. Full braking at once is a trajectory no car can follow: it runs past the
    poses and the controller turns the car to get back to them (2026-12-10: 6 deg at 14 m/s)."""
    for name, val in (("v0", v0), ("v_target", v_target), ("a0", a0), ("accel", accel), ("brake", brake), ("dt", dt)):
        if not math.isfinite(float(val)):
            raise ValueError(f"speed_profile: {name} must be finite, got {val!r}")
    if accel <= 0 or brake <= 0 or dt <= 0 or n < 0:
        raise ValueError("speed_profile: accel, brake, dt must be > 0 and n >= 0")
    v_target = max(float(v_target), 0.0)
    v, a, s, out = max(float(v0), 0.0), float(np.clip(float(a0), -brake, accel)), 0.0, []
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
        val = float(target_speed)
        if not math.isfinite(val):
            raise ValueError(f"plan_speed: target_speed must be finite, got {target_speed!r}")
        return max(val, 0.0)
    plan_ego = np.asarray(plan_ego, float)
    if len(plan_ego) < 2:
        return 0.0
    if not np.isfinite(plan_ego).all() or not math.isfinite(float(interval_s)) or interval_s <= 0:
        raise ValueError("plan_speed: waypoints and interval_s must be finite with interval_s > 0")
    return float(np.linalg.norm(np.diff(plan_ego, axis=0), axis=1).mean() / interval_s)


def poses_along(path: np.ndarray, s: np.ndarray, speed: float = 0.0, start_tan: Any = None,
                rig_offset_m: float = 0.0) -> np.ndarray:
    """(x, y, yaw) after driving the distances ``s`` along a plan, from the ego's pose (the origin,
    heading +x). ``path``: the plan's points in the ego frame, from where it was issued on; straight on
    past its end. ``start_tan``: optional unit tangent at ``path[0]`` (the ego's body-centre velocity
    direction when the plan was issued, expressed in the current ego frame) so curved plans do not
    suffer a false chord-angle heading error and outward rejoin kick at ``path[0]``.
    ``rig_offset_m``: if > 0, integrates the exact non-holonomic bicycle ODE (d_psi/ds_c =
    sin(theta_c - psi) / d, psi(0)=0) so the rear axle has zero lateral slip, interpolates ``s`` along
    rear-axle arclength, and returns poses directly in the current rig frame.

    The ego is never exactly on the plan. Its offset and heading error fade out over REJOIN_S seconds of
    driving: aiming at the next waypoint instead, which may be 1 m away, turns a few centimetres into a
    violent swerve at speed (2026-12-10: 50 m/s2 sideways at 22 m/s on a straight plan)."""
    from scipy.interpolate import CubicHermiteSpline

    path = np.asarray(path, float)
    s = np.asarray(s, float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) == 0 or not np.isfinite(path).all():
        raise ValueError("poses_along: path must be a finite (N, 2) array")
    if s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all():
        raise ValueError("poses_along: s must be a finite 1-D array")
    if not math.isfinite(float(speed)):
        raise ValueError(f"poses_along: speed must be finite, got {speed!r}")
    speed = max(float(speed), 0.0)
    d_rig = max(float(rig_offset_m), 0.0)

    pts = [path[0]]
    min_step = min(0.6, max(0.3, 0.05 * speed))
    straight_step = max(min_step, 0.25 * speed)
    for idx in range(1, len(path)):
        p = path[idx]
        dist = float(np.linalg.norm(p - pts[-1]))
        if dist <= min_step:
            continue
        if dist < straight_step and idx + 1 < len(path):
            # Drop redundant near-collinear stair-step kinks at motorway speed while keeping every curved waypoint
            v1 = p - pts[-1]
            v2 = path[idx + 1] - p
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-6 and n2 > 1e-6 and abs((v1[0] * v2[1] - v1[1] * v2[0]) / (n1 * n2)) < 0.04:
                continue
        pts.append(p)
    if len(pts) >= 2:
        rem = float(np.linalg.norm(path[-1] - pts[-1]))
        stub_min = max(0.8, 0.12 * speed)
        if rem > stub_min:
            pts.append(path[-1])
        elif rem > 0.05 and np.linalg.norm(path[-1] - pts[-2]) > min_step:
            pts[-1] = path[-1]
    if len(pts) < 2:
        if np.linalg.norm(path[-1] - path[0]) > 1e-3:
            pts = [path[0], path[-1]]
        else:
            return np.stack([s, np.zeros_like(s), np.zeros_like(s)], axis=1)
    pts = np.asarray(pts)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    d = np.diff(pts, axis=0) / seg[:, None]
    w = (seg[1:] / (seg[:-1] + seg[1:]))[:, None]            # the nearer neighbour's direction counts more
    t0_vec = d[0]
    if start_tan is not None:
        st = np.asarray(start_tan, float).reshape(-1)
        if st.shape == (2,) and np.isfinite(st).all():
            sn = float(np.linalg.norm(st))
            if sn > 1e-6:
                st = st / sn
                if float(np.dot(st, d[0])) > 0.3:
                    t0_vec = st
    mid = w * d[:-1] + (1 - w) * d[1:]
    tan = np.vstack([t0_vec, mid, d[-1]])
    tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-6)
    # Prevent wrong-way Hermite bulge on flat-to-bend transitions (e.g. straight approach into a corner):
    # if segment i-1 enters aligned with its chord (|cross| < 0.03), align its end tangent with that chord.
    for i in range(1, len(tan) - 1):
        c_prev = float(tan[i - 1, 0] * d[i - 1, 1] - tan[i - 1, 1] * d[i - 1, 0])
        c_bend = float(d[i - 1, 0] * d[i, 1] - d[i - 1, 1] * d[i, 0])
        if abs(c_prev) < 0.03 and abs(c_bend) > 0.08:
            tan[i] = d[i - 1]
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
    step_ds = 0.05 if d_rig > 0.0 else 0.1
    fine = np.arange(0.0, max(float(np.max(s)) * 1.25 + 6.0, 2.0), step_ds)
    xy, g = at(s0 + fine)
    q = np.minimum(fine / rejoin, 1.0)
    fade = off * (1 - 3 * q ** 2 + 2 * q ** 3) + slope * rejoin * (q - 2 * q ** 2 + q ** 3)
    xy = xy + fade[:, None] * np.column_stack([-g[:, 1], g[:, 0]])
    if d_rig > 0.0:
        # Exact non-holonomic bicycle ODE: d(psi)/ds_c = sin(theta_c - psi) / d, psi(0) = 0
        diffs = np.diff(xy, axis=0)
        ds_c = np.hypot(diffs[:, 0], diffs[:, 1])
        th_c = np.arctan2(diffs[:, 1], diffs[:, 0])
        psi = np.zeros(len(xy), dtype=float)
        cur = 0.0
        for idx in range(len(ds_c)):
            ds_i = float(ds_c[idx])
            if ds_i > 1e-9:
                th_i = float(th_c[idx])
                k1 = math.sin(th_i - cur) / d_rig
                mid_psi = cur + 0.5 * ds_i * k1
                cur = cur + ds_i * math.sin(th_i - mid_psi) / d_rig
            psi[idx + 1] = cur
        xr = xy[:, 0] + d_rig - d_rig * np.cos(psi)
        yr = xy[:, 1] - d_rig * np.sin(psi)
        # Rear-axle arclength (info["speed"] is rear-axle speed)
        along_r = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(xr), np.diff(yr)))])
        return np.column_stack([np.interp(s, along_r, xr), np.interp(s, along_r, yr), np.interp(s, along_r, psi)])
    step = np.gradient(xy, axis=0)
    yaw = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    along = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))])
    return np.column_stack([np.interp(s, along, xy[:, 0]), np.interp(s, along, xy[:, 1]), np.interp(s, along, yaw)])


def raw_poses(v0: float, steer: float, throttle: float, brake: float, reverse: bool = False) -> np.ndarray:
    """A kinematic-bicycle roll-out of set_control (steer + = right, as CARLA; reverse backs out cleanly)."""
    vals = (float(v0), float(steer), float(throttle), float(brake))
    if not all(math.isfinite(val) for val in vals):
        raise ValueError(f"raw_poses: inputs must be finite, got {vals}")
    v0, steer, throttle, brake = vals
    steer = float(np.clip(steer, -1.0, 1.0))
    throttle = float(np.clip(throttle, 0.0, 1.0))
    brake = float(np.clip(brake, 0.0, 1.0))
    sgn = -1.0 if reverse else 1.0
    x = y = yaw = 0.0
    v, out = max(v0, 0.0), []
    k = -math.tan(steer * MAX_STEER_RAD) / WHEELBASE_M
    for _ in range(HORIZON):
        v = max(v + (3.0 * throttle - 8.0 * brake) * STEP_S, 0.0)
        yaw += sgn * v * k * STEP_S
        x, y = x + sgn * v * math.cos(yaw) * STEP_S, y + sgn * v * math.sin(yaw) * STEP_S
        out.append((x, y, yaw))
    return np.asarray(out)


def to_rig(poses: np.ndarray, d: float) -> np.ndarray:
    """Poses of the body's middle, in its current frame -> poses of the rig's origin, in its own."""
    x, y, yaw = poses.T
    return np.column_stack([x + d - d * np.cos(yaw), y - d * np.sin(yaw), yaw])


# ------------------------------------------------------------------ route
def merge_route(known: np.ndarray, sent: np.ndarray, min_step_m: float = 1.5) -> np.ndarray:
    """The route known so far, continued by the section the runtime sends now (both in world points).
    AlpaSim only ever sends 40 to 80 m ahead (~8 m spacing), so the part nearer than that is known
    only from earlier steps. We accumulate every distinct goal point in world coordinates without
    overwriting already-remembered points behind `sent[0]` (which at 10 Hz shifts < 2 m/step)."""
    if len(sent) == 0:
        return known
    if len(known) == 0:
        return sent
    s0 = sent[0]
    sent_dir = None
    if len(sent) >= 2:
        v = sent[1] - s0
        vn = float(np.linalg.norm(v))
        if vn > 1e-6:
            sent_dir = v / vn
    if len(known) == 1:
        d0 = float(np.linalg.norm(s0 - known[0]))
        if d0 < min_step_m:
            return np.vstack([known, sent[1:]]) if len(sent) > 1 else known
        if d0 < 30.0 and (sent_dir is None or float(np.dot((s0 - known[0]) / d0, sent_dir)) >= 0.0):
            return np.vstack([known, sent])
        return sent
    # Project s0 onto every directed segment of `known` whose direction is compatible with `sent_dir`
    # (prevents U-turns / parallel legs from snapping onto an opposing outbound leg).
    a, b = known[:-1], known[1:]
    ab = b - a
    seg_len = np.linalg.norm(ab, axis=1)
    denom = np.maximum(seg_len * seg_len, 1e-12)
    t = np.clip(np.sum((s0 - a) * ab, axis=1) / denom, 0.0, 1.0)
    proj = a + t[:, None] * ab
    seg_d = np.linalg.norm(proj - s0, axis=1)
    near_mask = seg_d < 6.0
    if sent_dir is not None:
        unit = ab / np.maximum(seg_len[:, None], 1e-12)
        compat = (seg_len <= 1e-6) | (unit @ sent_dir >= 0.0)
        near_mask = near_mask & compat
    near = np.flatnonzero(near_mask)
    if len(near) == 0:
        # If s0 is a forward continuation past known[-1] (e.g. sparse gap > 6 m), append instead of wiping history.
        end_vec = known[-1] - known[-2]
        end_n = float(np.linalg.norm(end_vec))
        gap_vec = s0 - known[-1]
        gap_n = float(np.linalg.norm(gap_vec))
        if gap_n <= 30.0 and end_n > 1e-6 and float(np.dot(gap_vec / max(gap_n, 1e-6), end_vec / end_n)) > 0.2:
            if sent_dir is None or float(np.dot(end_vec / end_n, sent_dir)) >= 0.0:
                return np.vstack([known, sent])
        return sent
    # Latest contiguous matching segment run so loops/self-crossings attach near the tail of `known`.
    cuts = np.flatnonzero(np.diff(near) > 1)
    tail = near[cuts[-1] + 1:] if len(cuts) else near
    seg_k = int(tail[int(np.argmin(seg_d[tail]))])
    # If s0 actually moved backward behind known[0], update from sent cleanly.
    if seg_k == 0 and t[0] == 0.0 and seg_len[0] > 1e-6:
        if float(np.dot(s0 - known[0], ab[0] / seg_len[0])) <= -0.3:
            return sent
    # Keep every previously remembered world goal up to and including the anchor behind s0.
    anchor = seg_k + 1 if t[seg_k] >= 1.0 - 1e-6 else seg_k
    prefix = known[:anchor + 1]
    if float(np.linalg.norm(s0 - prefix[-1])) >= min_step_m:
        return np.vstack([prefix, sent])
    return np.vstack([prefix, sent[1:]]) if len(sent) > 1 else prefix


def _route_ahead_start(route: np.ndarray, ego_xy: np.ndarray, ego_yaw_deg: float | None = None) -> int | None:
    if len(route) == 0:
        return None
    if len(route) == 1:
        if ego_yaw_deg is not None:
            r = math.radians(ego_yaw_deg)
            fwd = np.array([math.cos(r), math.sin(r)])
            if float(np.dot(route[0] - ego_xy, fwd)) <= 0.0:
                return None
        elif float(np.linalg.norm(route[0] - ego_xy)) < 1.0:
            return None
        return 0
    i = int(np.argmin(np.linalg.norm(route - ego_xy, axis=1)))
    if i + 1 < len(route):      # past the nearest point already?
        seg = route[i + 1] - route[i]
        i += int(np.dot(ego_xy - route[i], seg) > 0)
    elif np.dot(ego_xy - route[i], route[i] - route[i - 1]) > 0:
        return None             # past the end of what the clip gives
    return i


def route_ahead(route: np.ndarray, ego_xy: np.ndarray, spacing_m: float = 8.0,
                ego_yaw_deg: float | None = None, near_spacing_m: float | None = None,
                near_dist_m: float = 35.0) -> np.ndarray:
    """The known route points still ahead, thinned. Nothing is made up between the ego and the first one.
    When `near_spacing_m` is set, remembered corridor points within `near_dist_m` of ego use that finer spacing."""
    i = _route_ahead_start(route, ego_xy, ego_yaw_deg=ego_yaw_deg)
    if i is None:
        return route[:0]
    out = [route[i]]
    for p in route[i + 1:]:
        step = near_spacing_m if (near_spacing_m is not None and float(np.linalg.norm(p - ego_xy)) <= near_dist_m) else spacing_m
        if np.linalg.norm(p - out[-1]) >= step:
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
        self.shapes: Dict[str, Tuple[int, int]] = {}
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
            self.shapes[cam["id"]] = shape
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

    def view(self, cam_id: str, images: Dict[str, np.ndarray | None]) -> np.ndarray:
        import cv2

        shape = self.shapes.get(cam_id)
        if shape is None:
            cam = next((c for c in self.cams if c["id"] == cam_id), None)
            shape = (cam["height"], cam["width"]) if cam is not None else (0, 0)
        out = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
        for c, mx, my, mask in self.maps.get(cam_id, ()):
            src = images.get(c)
            if src is None:
                continue
            got = cv2.remap(src, mx, my, cv2.INTER_AREA if mx.shape[0] < 400 else cv2.INTER_LINEAR)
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


def decode_bgr(jpeg: bytes) -> np.ndarray | None:
    import cv2

    if not jpeg:
        return None
    return cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)


# ------------------------------------------------------------------ FlexFuser's input
FRONT, TELE = "camera_front_wide_120fov", "camera_front_tele_30fov"
# Extra front views for lib/lights.py: a light 50 m away is 2 px in CAM_FRONT and ~20 px in CAM_TELE.
# Written with every percept as <id>_full.jpg, and not in the percept's default views.
LIGHT_CAMERAS = [
    {"id": "CAM_TELE", "yaw": 0.0, "pitch": 0.0, "width": 1600, "height": 900, "fov": 28, "sources": [TELE]},
    {"id": "CAM_LIGHTS", "yaw": 0.0, "pitch": 12.0, "width": 1600, "height": 900, "fov": 90, "sources": [FRONT]},
]


class Recorder:
    """Keeps the last seconds of the runtime's messages to the driver, as sent: the session start, the
    front camera's frames and the egomotion. ``scene_input()`` omits the route (perception-only);
    ``plan_input()`` includes the latest route protobuf for FlexFuser System-1 guarded cruise."""

    KEEP_US = 2_500_000

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.start = b""
        self.route = b""
        self.images: Dict[int, bytes] = {}
        self.ego: Dict[int, bytes] = {}
        self._originals: Dict[Tuple[type, str], Any] = {}

    def install(self, driver_cls: type) -> None:
        if getattr(driver_cls, "_reins_recorder_installed", False):
            return

        def wrap(name: str, keep) -> None:
            original = getattr(driver_cls, name)
            self._originals[(driver_cls, name)] = original

            def method(servicer, request, context):
                keep(request)
                return original(servicer, request, context)
            setattr(driver_cls, name, method)
        wrap("start_session", self._start)
        wrap("submit_image_observation", self._image)
        wrap("submit_egomotion_observation", self._egomotion)
        if hasattr(driver_cls, "submit_route"):
            wrap("submit_route", self._route)
        driver_cls._reins_recorder_installed = True

    def uninstall(self, driver_cls: type) -> None:
        for (cls, name), original in list(self._originals.items()):
            if cls is driver_cls:
                setattr(driver_cls, name, original)
                del self._originals[(cls, name)]
        if hasattr(driver_cls, "_reins_recorder_installed"):
            delattr(driver_cls, "_reins_recorder_installed")

    def _start(self, request) -> None:
        data = request.SerializeToString()
        with self._lock:
            self.start, self.route, self.images, self.ego = data, b"", {}, {}

    def _route(self, request) -> None:
        data = request.SerializeToString()
        with self._lock:
            self.route = data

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

    def plan_input(self, image_time_us: int, now_us: int, d: float) -> Dict[str, Any]:
        """Same observations as ``scene_input`` plus the latest AlpaSim route protobuf for System-1 FlexFuser /plan."""
        out = self.scene_input(image_time_us, now_us, d)
        with self._lock:
            route_msg = self.route
        if route_msg:
            out["route"] = base64.b64encode(route_msg).decode()
        return out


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


def _scale_poses_rig(poses_rig: np.ndarray, raw_speed_mps: float, target_speed_mps: float) -> np.ndarray:
    """Rescale a rig-frame ``(H, 3)`` ``[x, y, yaw]`` trajectory along its own path when a speed cap applies."""
    pts = np.asarray(poses_rig, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0 or raw_speed_mps <= 1e-3 or target_speed_mps >= raw_speed_mps - 1e-3:
        return pts.copy()
    scale = max(0.0, min(1.0, float(target_speed_mps) / float(raw_speed_mps)))
    n = len(pts)
    t_orig = np.arange(0, n + 1, dtype=np.float64)
    xy = np.vstack([np.zeros((1, 2), dtype=np.float64), pts[:, :2]])
    yaw = np.unwrap(np.concatenate([[0.0], pts[:, 2]]))
    t_new = np.arange(1, n + 1, dtype=np.float64) * scale
    out = np.zeros((n, 3), dtype=np.float64)
    out[:, 0] = np.interp(t_new, t_orig, xy[:, 0])
    out[:, 1] = np.interp(t_new, t_orig, xy[:, 1])
    yw = np.interp(t_new, t_orig, yaw)
    out[:, 2] = np.arctan2(np.sin(yw), np.cos(yw))
    return out


def make_agent_class():
    from reins import agent as agent_mod
    from reins import geometry as geo
    from reins import tfv6_control, tfv6_guard

    class AlpasimProbeAgent(agent_mod.ProbeAgent):
        def __init__(self) -> None:
            super().__init__()
            self.alpasim_pose: Dict[str, float] = {}
            self.alpasim_route: np.ndarray = np.zeros((0, 2))
            self._alpasim_plan = None                    # the plan in flight, and where it was issued
            self._alpasim_start: np.ndarray = np.zeros((1, 2))
            self._alpasim_start_ahead: np.ndarray = np.array([[1.0, 0.0]])
            self._alpasim_wz: float = 0.0
            self._alpasim_prev_yaw: float | None = None
            self.alpasim_known: np.ndarray = np.zeros((0, 2))   # world points, every section sent so far
            self.alpasim_ahead: np.ndarray = np.zeros((0, 2))   # ... those still ahead
            self.alpasim_scene_input = None              # () -> dict, what the scene service needs at this step
            self.alpasim_plan_input = None               # () -> dict, includes route for FlexFuser System-1 /plan
            self._flexfuser_poses_rig: np.ndarray | None = None
            self.alpasim_sub: int = 0

        def _cruise_enabled(self) -> bool:
            return bool(self._tfv6_cruise_addr and self.alpasim_plan_input is not None)

        def _cruise_guard_overrides(self) -> Dict[str, Any]:
            return dict(tfv6_guard.ALPASIM_GUARD_OVERRIDES)

        def _clamp_apply_plan_ticks(self, wps: np.ndarray, plan_speed: Optional[float], ticks: int) -> int:
            """Soft open-loop burst clamp on AlpaSim curves/high speed so S2 re-observes before drifting off-road."""
            if ticks <= 16 or len(wps) < 2:
                return ticks
            v = float(plan_speed) if plan_speed is not None else float((self._ego or {}).get("speed", 0.0))
            pts = np.vstack([[[0.0, 0.0]], np.asarray(wps, dtype=np.float64)])
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            keep = np.concatenate([[True], seg > 1e-3])
            pts = pts[keep]
            if len(pts) < 2:
                return ticks
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            cum = np.concatenate([[0.0], np.cumsum(seg)])
            d_horizon = min(float(cum[-1]), max(10.0, v * ticks * 0.05 + 6.0))
            # Sample densely along polyline (1 m steps) to estimate turn angle and minimum turning radius
            s_vals = np.arange(0.0, max(d_horizon, 2.0) + 1e-6, 1.0)
            xs = np.interp(s_vals, cum, pts[:, 0])
            ys = np.interp(s_vals, cum, pts[:, 1])
            dx, dy = np.diff(xs), np.diff(ys)
            ds = np.maximum(np.hypot(dx, dy), 1e-6)
            yaws = np.unwrap(np.arctan2(dy, dx))
            turn_deg = float(np.degrees(np.ptp(yaws))) if len(yaws) else 0.0
            if len(yaws) >= 2:
                # 2-step smoothed curvature reduces vertex noise on sparse waypoints
                kappa = np.abs(np.diff(yaws)) / np.maximum(0.5 * (ds[:-1] + ds[1:]), 1e-3)
                k_max = float(kappa.max()) if len(kappa) else 0.0
            else:
                k_max = 0.0
            r_min = (1.0 / k_max) if k_max > 1e-4 else 999.0
            new_ticks = ticks
            why_clamp = ""
            if r_min < 15.0 or turn_deg > 28.0:
                new_ticks = min(ticks, 16)
                why_clamp = f"sharp turn R={r_min:.1f}m ({turn_deg:.0f}deg)"
            elif r_min < 30.0 or turn_deg > 14.0:
                new_ticks = min(ticks, 20)
                why_clamp = f"turn R={r_min:.1f}m ({turn_deg:.0f}deg)"
            elif r_min < 65.0 or v >= 14.0:
                new_ticks = min(ticks, 24)
                why_clamp = f"curve/speed R={r_min:.1f}m v={v:.1f}m/s"
            if new_ticks < ticks:
                self._next_notices.append(
                    f"apply_plan burst clamped {ticks} -> {new_ticks} ticks ({new_ticks * 0.05:.1f}s) for {why_clamp}"
                )
            return new_ticks

        def _check_cruise_off_route(self, st: Dict[str, Any], gcfg: Dict[str, Any]) -> Optional[str]:
            lat = getattr(self, "_alpasim_lat", None)
            e = getattr(self, "_ego", None)
            spd = float((e or {}).get("speed", 0.0))
            lat_thr = float(gcfg.get("off_route_lat_m", 0.0))
            fast_lat = float(gcfg.get("off_route_lat_fast_m", 0.0))
            if spd >= 18.0 and fast_lat > lat_thr:
                lat_thr = fast_lat
            if lat is not None and lat_thr > 0.0 and abs(float(lat)) >= lat_thr:
                return f"alpasim corridor lateral_offset={float(lat):+.2f}m (limit {lat_thr:.1f}m)"
            off_turn = tfv6_guard.check_offset_turn(st.get("planned_turn_deg"), lat, spd, gcfg)
            if off_turn is not None:
                return off_turn
            # At high highway speeds (>= 18 m/s) before any passed corridor goal exists, skip the first
            # ~0.7 s of sparse-goal lane offsets so smooth Autobahn lane changes do not false-wake S2.
            fast_min = int(gcfg.get("off_route_min_ticks_fast", 0))
            cur_ticks = int((self._advance or {}).get("ticks", 0))
            if lat is None and spd >= 18.0 and fast_min > 0 and cur_ticks < fast_min:
                return None
            wps = getattr(self, "_tfv6_ego_wps", None)
            ahead = getattr(self, "alpasim_ahead", None)
            if wps is not None and ahead is not None and len(ahead) >= 2 and e is not None:
                rt_ego = geo.world_to_ego((e["x"], e["y"]), e["yaw"], ahead)
                div_cfg = gcfg
                fast_div = float(gcfg.get("plan_route_div_fast_m", 0.0))
                if spd >= 18.0 and fast_div > float(gcfg.get("plan_route_div_m", 0.0)):
                    div_cfg = {**gcfg, "plan_route_div_m": fast_div}
                div = tfv6_guard.check_plan_route_divergence(wps, rt_ego, div_cfg)
                if div is not None:
                    return div
            return None

        def _tfv6_replan(self, state: Dict[str, Any]) -> Dict[str, Any]:
            """Run one FlexFuser-D1 /plan query as AlpaSim's System-1 autopilot."""
            if self.alpasim_plan_input is None:
                return super()._tfv6_replan(state)
            e = self._ego
            assert e is not None
            resp = tfv6_guard.request_flexfuser_plan(
                self._tfv6_cruise_addr, {**self.alpasim_plan_input(), "horizon": HORIZON},
            )
            turn_deg = (resp.get("bev_hazards") or {}).get("planned_turn_deg")
            state["planned_turn_deg"] = None if turn_deg is None else float(turn_deg)
            poses_rig = np.asarray(resp.get("poses_rig") or [], dtype=np.float64).reshape(-1, 3)
            wps = np.asarray(resp.get("waypoints") or [], dtype=np.float64)
            if wps.ndim == 2 and wps.shape[1] == 2 and len(wps) >= 2:
                self._tfv6_ego_wps = wps
                self._plan_world = geo.ego_to_world((e["x"], e["y"]), e["yaw"], wps)
                self._plan_done = False
            gcfg = state["guard_cfg"]
            raw_ts = float(resp.get("target_speed_mps", 0.0))
            ts = raw_ts
            if state["max_speed_cap"] is not None:
                ts = min(ts, state["max_speed_cap"])
            curv_a = float(gcfg.get("curvature_max_lat_accel", 0.0))
            if curv_a > 0.0 and self._tfv6_ego_wps is not None and len(self._tfv6_ego_wps) >= 3:
                v_curv = tfv6_control.curvature_speed_limit(
                    self._tfv6_ego_wps,
                    max_lat_accel=curv_a,
                    min_curvature=float(gcfg.get("curvature_min_kappa", 0.045)),
                    min_speed_mps=float(gcfg.get("curvature_min_speed_mps", 4.5)),
                )
                if v_curv is not None and ts > v_curv:
                    ts = v_curv
                    state["curvature_cap_ticks"] = int(state.get("curvature_cap_ticks", 0)) + 1
            cur_tick = int((self._advance or {}).get("ticks", 0))
            if cur_tick < int(state.get("cautious_until_tick", 0)):
                ts = tfv6_guard.apply_cautious_cap(ts, gcfg)
            body = getattr(self, "_ego_body", None) or {}
            ttc_hit = tfv6_guard.predict_ttc_hazard(
                self._tfv6_ego_wps,
                float(e["speed"]),
                resp.get("boxes") or [],
                gcfg,
                ego_half_l=float(body.get("front_m", 2.45)),
                ego_half_w=float(body.get("half_width_m", 0.96)),
            )
            if ttc_hit is not None:
                ts = 0.0
                state["ttc_consec_ticks"] = int(state.get("ttc_consec_ticks", 0)) + 1
                state["ttc_brake_ticks"] = int(state.get("ttc_brake_ticks", 0)) + 1
                state["ttc_detail"] = ttc_hit[1]
                state["ttc_min_s"] = float(ttc_hit[0])
            else:
                state["ttc_consec_ticks"] = 0
                state["ttc_detail"] = ""
                state["ttc_min_s"] = None
            self._plan_speed = max(0.0, ts)
            if len(poses_rig) == HORIZON:
                if state.get("pure"):
                    self._flexfuser_poses_rig = poses_rig.copy()
                else:
                    self._flexfuser_poses_rig = _scale_poses_rig(poses_rig, raw_ts, self._plan_speed)
            else:
                self._flexfuser_poses_rig = None
            state["last_nav_cmd"] = "LANEFOLLOW"
            if len(self.alpasim_ahead):
                tp_ego = geo.world_to_ego((e["x"], e["y"]), e["yaw"], self.alpasim_ahead[:1])[0]
                state["last_tp_curr"] = [float(tp_ego[0]), float(tp_ego[1])]
            state["replan_calls"] += 1
            state["last_target_speed"] = self._plan_speed
            state["last_brake_prob"] = float(resp.get("brake_prob", 0.0))
            state["max_speed_std"] = max(state["max_speed_std"], float(resp.get("speed_std_mps", 0.0)))
            state["max_route_spread"] = max(state["max_route_spread"], float(resp.get("route_spread_m", 0.0)))
            state["rear_closing"] = tfv6_guard.find_rear_closing(
                resp.get("boxes") or [],
                float(e["speed"]),
                ego_rear_m=float((getattr(self, "_ego_body", None) or {}).get("rear_m", 2.45)),
            )
            return resp

        def _advance_reason(self):
            # Only pause on fresh AlpaSim step boundaries (sub == 0): prevents ticks=1 on sub=0 from
            # returning before env.step() runs, and keeps odd ticks aligned with real simulator steps.
            if self.alpasim_sub != 0:
                return None
            return super()._advance_reason()

        def _write_extra_percept(self, out_dir: Path) -> List[str]:
            if self._full_res_frames:
                self._write_cameras(out_dir, [c["id"] for c in LIGHT_CAMERAS], 1.0, suffix="_full")
            if self.alpasim_scene_input is not None:
                (out_dir / "scene_input.json").write_text(json.dumps(self.alpasim_scene_input()))
            return []

        def _estimate_pose(self, input_data: dict, speed: float) -> Dict[str, float]:
            return {**self.alpasim_pose, "speed": speed}       # the runtime's egomotion, no GNSS

        def _update_route_progress(self) -> None:
            e = self._ego
            xy = (e["x"], e["y"])
            sent = geo.ego_to_world(xy, e["yaw"], self.alpasim_route) if len(self.alpasim_route) else np.zeros((0, 2))
            self.alpasim_known = merge_route(self.alpasim_known, sent)
            start_idx = _route_ahead_start(self.alpasim_known, np.asarray(xy), ego_yaw_deg=e["yaw"])
            self._alpasim_lat: float | None = None
            if start_idx is None:
                self.alpasim_known = self.alpasim_known[:0]
                self.alpasim_ahead = self.alpasim_known
            else:
                # Keep up to ~15 m of passed world goals behind ego so we can project ego onto the
                # accumulated corridor cleanly, while pruning older points so U-turns cannot snap back.
                if start_idx > 1:
                    cum = geo.cumulative_arclength(self.alpasim_known[:start_idx + 1])
                    keep_from = int(np.searchsorted(cum, max(0.0, float(cum[-1]) - 15.0)))
                    keep_from = min(keep_from, start_idx - 1)
                    if keep_from > 0:
                        self.alpasim_known = self.alpasim_known[keep_from:]
                        start_idx -= keep_from
                if start_idx >= 1 and len(self.alpasim_known) >= 2:
                    d_prev = float(np.linalg.norm(self.alpasim_known[start_idx - 1] - np.asarray(xy)))
                    d_next = float(np.linalg.norm(self.alpasim_known[start_idx] - np.asarray(xy)))
                    if d_prev < 25.0 and d_next < 25.0:
                        _, _, lat = geo.project_on_route(self.alpasim_known, xy, hint_idx=start_idx - 1, window=3)
                        self._alpasim_lat = float(lat)
                self.alpasim_ahead = route_ahead(
                    self.alpasim_known, np.asarray(xy), spacing_m=8.0,
                    ego_yaw_deg=e["yaw"], near_spacing_m=5.0, near_dist_m=35.0,
                )
            # for render_bev: the known points, or no route at all
            known = len(self.alpasim_ahead) >= 2
            self._route = self.alpasim_ahead if known else None
            self._route_cum = geo.cumulative_arclength(self._route) if known else None
            self._route_options = ["LANEFOLLOW"] * len(self.alpasim_ahead)
            self._route_idx, self._route_s, self._route_lat = 0, 0.0, (self._alpasim_lat or 0.0)

        def _nav(self):
            e = self._ego
            pts = geo.world_to_ego((e["x"], e["y"]), e["yaw"], self.alpasim_ahead) if len(self.alpasim_ahead) else []
            out: Dict[str, Any] = {
                "route_points_ego": [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in pts],
                "route_points_at_m": [round(float(np.hypot(*p)), 1) for p in pts],
            }
            if getattr(self, "_alpasim_lat", None) is not None:
                out["lateral_offset_m"] = round(float(self._alpasim_lat), 2)
            return out

        def _sensor_observe(self) -> Dict[str, Any]:
            out = super()._sensor_observe()
            b = self._ego_body
            out["legend"] = (
                "AlpaSim: the scene is only in the cameras (percept). Route points are the real route, in the ego frame "
                "(fwd ahead, left to the LEFT), and are exact; route_points_at_m is how far each is in a straight line. "
                "New goals are announced 40 to 80 m ahead and remembered in world coordinates as you drive, so once you "
                "reach them the nearer corridor appears directly ahead of you (and lateral_offset_m reports signed offset "
                "left of the corridor). Before you reach the first points, find the path in the cameras and map. An empty "
                f"list means the clip's route has ended: keep following your road. Distances are to the ego ORIGIN: your "
                f"body reaches {b['front_m']:.2f} m ahead of it, {b['rear_m']:.2f} m behind and {b['half_width_m']:.2f} m "
                "each side, so subtract that before calling a distance clearance")
            return out

        def _status(self) -> Dict[str, Any]:
            return {**super()._status(), "route": None}

        def alpasim_plan(self, d: float) -> np.ndarray:
            """(HORIZON, 3) rig-frame poses for the mode the driver left the daemon in."""
            e = self._ego
            a0 = float(self._last_input["IMU"][1][0])
            if not math.isfinite(a0):
                a0 = 0.0
            spd = float(e["speed"])
            if not math.isfinite(spd):
                spd = 0.0
            if self._mode == "raw":
                return to_rig(raw_poses(spd, **self._raw), d)
            if self._mode == "tfv6" and self._flexfuser_poses_rig is not None:
                is_pure = bool((getattr(self, "_tfv6_state", None) or {}).get("pure", False))
                if not is_pure and self._plan_speed is not None and self._plan_speed < 0.05:
                    s = speed_profile(spd, 0.0, a0)
                    return to_rig(np.column_stack([s, np.zeros_like(s), np.zeros_like(s)]), d)
                return self._flexfuser_poses_rig.copy()
            if self._mode == "plan" and self._plan_world is not None:
                if self._plan_world is not self._alpasim_plan:       # a new plan starts where the ego is now
                    self._alpasim_plan = self._plan_world
                    self._alpasim_start = np.array([[e["x"], e["y"]]])
                    # Body-centre instantaneous velocity direction in ego frame is (v, d*wz) during a turn
                    vx, vy = (spd, d * self._alpasim_wz) if spd > 1.0 else (1.0, 0.0)
                    vn = math.hypot(vx, vy) or 1.0
                    self._alpasim_start_ahead = geo.ego_to_world(
                        (e["x"], e["y"]), e["yaw"], np.array([[vx / vn, vy / vn]])
                    )
                path = geo.world_to_ego((e["x"], e["y"]), e["yaw"], np.vstack([self._alpasim_start, self._plan_world]))
                start_tan = geo.world_to_ego((e["x"], e["y"]), e["yaw"], self._alpasim_start_ahead)[0] - path[0]
                v = 0.0 if self._plan_done else plan_speed(path[1:], self._plan_speed, self._plan_interval_s)
                return poses_along(path, speed_profile(spd, v, a0), spd, start_tan=start_tan, rig_offset_m=d)
            s = speed_profile(spd, 0.0, a0)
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
    recorder = Recorder() if flexfuser else None
    if recorder is not None:
        recorder.install(EgoDriver)

    def _on_signal(signum, _frame):
        raise SystemExit(128 + signum)

    prev_term = signal.signal(signal.SIGTERM, _on_signal)
    prev_int = signal.signal(signal.SIGINT, _on_signal)
    timing: Dict[str, Any] = {"step_s": []}
    env = None
    agent = None
    result: Dict[str, Any] = {"benchmark": "alpasim", "scene": scene_id, "harmonizer": True, "ego_hood": True, "controller": "linear"}
    try:
        env = AlpasimDriveEnv(EnvConfig(
            track="pai", scenes=(scene_id,), rig="pai", render=False, ego_hood=True, skip_force_gt_drive=True,
            renderer_cache_size=2, plan_poses=HORIZON, plan_timestep=STEP_S, log_dir=str(out / "alpasim"),
            # the simulation waits inside a drive call while the driver thinks
            drive_timeout_s=86400.0, gpu=int(os.environ.get("GPU_RANK", "0")),
            wizard_overrides=("controller=default",)))           # AlpaSim's linear MPC; its preset's is the nonlinear one
        timing["services_up_s"] = round(time.time() - t_start, 1)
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
        # Pin single-source PAI cameras to eliminate multi-camera stitch parallax (1.4-3.9 m on turns)
        # and replace stitched CAM_BACK (which erased a 2.13 m blind corridor behind ego) with un-stitched
        # CAM_BACK_LEFT and CAM_BACK_RIGHT whose 70-deg cones overlap past 180 deg with exact extrinsics.
        alpa_cams: List[Dict[str, Any]] = []
        source_pin = {
            "CAM_FRONT": ["camera_front_wide_120fov"],
            "CAM_FRONT_LEFT": ["camera_cross_left_120fov"],
            "CAM_FRONT_RIGHT": ["camera_cross_right_120fov"],
        }
        for c in cfg["cameras"]:
            cid = c["id"]
            if cid == "CAM_BACK":
                alpa_cams.append({"id": "CAM_BACK_LEFT", "x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0,
                                  "yaw": -151.0, "width": 800, "height": 450, "fov": 70,
                                  "sources": ["camera_rear_left_70fov"]})
                alpa_cams.append({"id": "CAM_BACK_RIGHT", "x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0,
                                  "yaw": 151.0, "width": 800, "height": 450, "fov": 70,
                                  "sources": ["camera_rear_right_70fov"]})
            elif cid in source_pin:
                alpa_cams.append({**c, "sources": source_pin[cid]})
            else:
                alpa_cams.append(c)
        cfg["cameras"] = alpa_cams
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
            if agent._alpasim_prev_yaw is not None:
                dy = math.atan2(math.sin(yaw - agent._alpasim_prev_yaw), math.cos(yaw - agent._alpasim_prev_yaw))
                agent._alpasim_wz = dy / STEP_S
            agent._alpasim_prev_yaw = yaw
            agent.alpasim_pose = {"x": x + d * math.cos(yaw), "y": -(y + d * math.sin(yaw)), "yaw": -math.degrees(yaw)}
            route = np.asarray(info["route_xy"], float).reshape(-1, 2)
            agent.alpasim_route = route[np.isfinite(route).all(axis=1)] - [d, 0.0]
            raw_a = info["acceleration"]
            a0 = float(raw_a[0]) if math.isfinite(float(raw_a[0])) else 0.0
            a1 = float(raw_a[1]) if math.isfinite(float(raw_a[1])) else 0.0
            spd = float(info["speed"])
            if not math.isfinite(spd):
                spd = 0.0
            compass = math.radians(agent.alpasim_pose["yaw"] + 90.0) % (2 * math.pi)
            base = {"SPEED": (step, {"speed": spd}), "GPS": (step, np.zeros(3)),
                    "IMU": (step, np.array([a0, -a1, 9.81, 0.0, 0.0, 0.0, compass]))}
            if recorder is not None:
                snap, now = env._ep.snapshot, int(info["timestamp_us"])
                agent.alpasim_scene_input = lambda snap=snap, now=now: recorder.scene_input(snap.image_time_us, now, d)
                agent.alpasim_plan_input = lambda snap=snap, now=now: recorder.plan_input(snap.image_time_us, now, d)
            data = LazyInput(base, env._ep.snapshot.jpegs, views, step)
            for sub in range(TICKS_PER_STEP):
                agent.alpasim_sub = sub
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
        if isinstance(e, RuntimeError) and "probe shutdown requested by client" in str(e):
            status = f"failed: shutdown ({e})"
        else:
            status = f"failed: {e!r}"
        result.update(status=status, metrics={})
        print(f"[alpasim] {status}", flush=True)
    finally:
        # Ignore SIGTERM/SIGINT during teardown so a follow-up launcher.terminate() cannot kill us mid-env.close()
        # and orphan NRE/Singularity containers on the GPU.
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        try:
            steps = timing.pop("step_s", [])
            if len(steps) > 1:     # the last one includes the scene's evaluation
                timing.update(step_mean_s=round(float(np.mean(steps[:-1])), 3), step_p95_s=round(float(np.percentile(steps[:-1], 95)), 3),
                              sim_total_s=round(float(np.sum(steps)), 1), eval_s=steps[-1])
            timing["session_total_s"] = round(time.time() - t_start, 1)
            result["timing"] = timing
            # before the reply that tells the driver the route has ended
            try:
                (out / "result.json").write_text(json.dumps(result, indent=1, default=float))
            except Exception as e:
                print(f"[alpasim] failed to write result.json: {e!r}", flush=True)
            if agent is not None:
                try:
                    agent.destroy()
                except Exception as e:
                    print(f"[alpasim] agent.destroy() failed: {e!r}", flush=True)
            if env is not None:
                try:
                    env.close()
                except Exception as e:
                    print(f"[alpasim] env.close() failed: {e!r}", flush=True)
            if recorder is not None:
                try:
                    recorder.uninstall(EgoDriver)
                except Exception:
                    pass
        finally:
            signal.signal(signal.SIGTERM, prev_term)
            signal.signal(signal.SIGINT, prev_int)
    print(f"[alpasim] {result['status']}: {json.dumps(result['timing'])}", flush=True)
    return 0 if result["status"] == "completed" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
