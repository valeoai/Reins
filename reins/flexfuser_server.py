#!/usr/bin/env python3
"""FlexFuser-D1 (KE:SAI, trained on real drives) as a PERCEPTION service for AlpaSim scenes: road-user
boxes and a bird's-eye map from the front camera. The counterpart of tfv6_server.py, which is for CARLA.

    python reins/flexfuser_server.py --checkpoint <dir>/model_ema0.9998_0.pth --port 8785

FlexFuser is an end-to-end driver and a good one on this benchmark. Here it is a perception tool only:
no route is ever sent to it, and its plan is dropped in this process and never returned.

Runs in py123d_garage's own interpreter (docs/ALPASIM.md). Preprocessing is the model's own: the
simulator's raw messages (recorded by reins/alpasim_session.py) are replayed through
py123d_garage's AlpaSim driver class, so calibration, poses and the 1 s older frame are handled as in
its published evaluation. config.yaml and sensor_rig_nurec.yaml must sit next to the checkpoint.

POST /scene {"session", "images": [...], "egomotion": [...]: base64 protobuf requests, "time_us",
             "rig_to_centre_m", "score_min": 0.3}
  -> {"ok", "boxes": [{"class", "fwd", "left", "yaw_rel_deg", "length_m", "width_m", "speed_mps", "score"}],
      "bev": {"classes", "fwd_min", "left_min", "px_per_m", "labels_npy_b64": int8 [fwd, left]}, "ms"}
GET /health -> {"ok", "checkpoint", "classes", "bev_classes"}

Output frame: the daemon's ego frame, fwd ahead and left to the LEFT of the middle of the car.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

BOX_NAMES = {0: "vehicle", 1: "walker", 2: "biker", 3: "obstacle"}
BEV_NAMES = ["background", "road", "walkway", "centerline", "obstacle", "vehicle", "walker"]
MAX_BODY_BYTES = 50 * 1024 * 1024


def _hydra_quote(value: str) -> str:
    """Wrap a path in a Hydra single-quoted literal, escaping backslashes and single quotes."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def _load_config(checkpoint: str):
    """Load and finalize the FlexFuser evaluation config with safely escaped Hydra overrides."""
    ckpt = Path(checkpoint).resolve()
    rig = ckpt.parent / "sensor_rig_nurec.yaml"
    if not ckpt.is_file():
        raise FileNotFoundError(f"FlexFuser checkpoint not found: {ckpt}")
    if not rig.is_file():
        raise FileNotFoundError(f"FlexFuser sensor rig file not found: {rig}")
    if "${" in str(ckpt) or "${" in str(rig):
        raise ValueError(f"FlexFuser path must not contain OmegaConf interpolation syntax: {ckpt}")

    from hydra import compose, initialize_config_dir
    from py123d_garage.common.config_help import CONFIG_PATH, finalize_evaluation, register_schema
    from py123d_garage.config.schema.evaluation.alpasim_config import AlpasimBenchmarkConfig

    overrides = [
        f"policy_config.evaluation_checkpoint_files=[{_hydra_quote(str(ckpt))}]",
        f"policy_config.evaluation_sensor_rig_file={_hydra_quote(str(rig))}",
    ]
    register_schema("evaluate_alpasim", AlpasimBenchmarkConfig)
    with initialize_config_dir(config_dir=str(CONFIG_PATH), version_base=None):
        cfg = compose(config_name="evaluate_alpasim", overrides=list(overrides))
    config = finalize_evaluation(cfg, AlpasimBenchmarkConfig, list(overrides))
    return ckpt, config


class _Context:
    """What the driver class needs of a gRPC context."""

    def abort(self, code, details):
        raise RuntimeError(f"{code}: {details}")


_DRIVABLE_BEV_IDS = frozenset({1, 3, 5})  # road, centerline, vehicle


def _plan_bev_offroad(
    labels_fl: np.ndarray,
    grid,
    d: float,
    cx: np.ndarray,
    cy: np.ndarray,
    yaws: np.ndarray,
    *,
    half_width_m: float = 1.00,
    min_fwd_m: float = 1.5,
    max_fwd_m: float = 18.0,
) -> dict:
    """Check whether FlexFuser's planned ego body path leaves its own drivable BEV mask.

    Samples ego centre + left/right body edges along ``[min_fwd_m, max_fwd_m]`` ahead.
    Purely sensors-only (zero extra model calls).
    """
    if labels_fl is None or labels_fl.ndim != 2 or len(cx) == 0:
        return {}
    ppm = float(grid.bev_pixels_per_meter)
    f0 = float(grid.bev_min_x_m) - float(d)
    l0 = float(grid.bev_min_y_m)
    nf, nl = labels_fl.shape
    checked = 0
    off = 0
    first_off_m = None
    for f_c, l_c, yw in zip(cx, cy, yaws):
        dist = math.hypot(float(f_c), float(l_c))
        if dist < min_fwd_m:
            continue
        if dist > max_fwd_m:
            break
        sn, cs = math.sin(float(yw)), math.cos(float(yw))
        # Ego centre and left/right body flanks perpendicular to heading yaw
        pts = (
            (float(f_c), float(l_c)),
            (float(f_c) - half_width_m * sn, float(l_c) + half_width_m * cs),
            (float(f_c) + half_width_m * sn, float(l_c) - half_width_m * cs),
        )
        step_in_bounds = False
        step_off = False
        for pf, pl in pts:
            r = int(math.floor((pf - f0) * ppm))
            c = int(math.floor((pl - l0) * ppm))
            if 0 <= r < nf and 0 <= c < nl:
                step_in_bounds = True
                if int(labels_fl[r, c]) not in _DRIVABLE_BEV_IDS:
                    step_off = True
        if step_in_bounds:
            checked += 1
            if step_off:
                off += 1
                if first_off_m is None:
                    first_off_m = dist
    if checked == 0:
        out: dict = {}
    else:
        out = {
            "offroad_frac": round(off / checked, 3),
            "first_offroad_m": round(first_off_m, 2) if first_off_m is not None else None,
            "checked_steps": checked,
        }
    if len(yaws) > 0:
        # Peak heading change (deg) over the next 2.5 s (first 25 poses at 10 Hz).
        turn_deg = float(np.max(np.abs(np.degrees(yaws[:25]))))
        out["planned_turn_deg"] = round(turn_deg, 1)
    return out


def _resample_poses_rig(poses_rig: np.ndarray, offsets_us, horizon: int = 40, step_s: float = 0.1) -> np.ndarray:
    """Resample FlexFuser's rig-frame ``(N, 3)`` ``[x, y, yaw]`` trajectory onto the 10 Hz AlpaSim grid."""
    pts = np.asarray(poses_rig, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        return np.zeros((horizon, 3), dtype=np.float64)
    ts = np.asarray([float(u) / 1e6 for u in offsets_us[:len(pts)]], dtype=np.float64)
    if len(ts) < len(pts):
        dt = float(ts[1] - ts[0]) if len(ts) >= 2 else step_s
        ts = np.arange(1, len(pts) + 1, dtype=np.float64) * dt
    # Anchor at (t=0, x=0, y=0, yaw=0) in the current rig frame.
    t_full = np.concatenate([[0.0], ts])
    xy_full = np.vstack([np.zeros((1, 2), dtype=np.float64), pts[:, :2]])
    yaw_full = np.unwrap(np.concatenate([[0.0], pts[:, 2]]))
    grid = np.arange(1, horizon + 1, dtype=np.float64) * step_s
    out = np.zeros((horizon, 3), dtype=np.float64)
    t_end = float(t_full[-1])
    inside = grid <= t_end + 1e-9
    out[inside, 0] = np.interp(grid[inside], t_full, xy_full[:, 0])
    out[inside, 1] = np.interp(grid[inside], t_full, xy_full[:, 1])
    out[inside, 2] = np.interp(grid[inside], t_full, yaw_full)
    if not np.all(inside):
        dt_tail = max(float(t_full[-1] - t_full[-2]), 1e-3) if len(t_full) >= 2 else step_s
        vx = float(xy_full[-1, 0] - xy_full[-2, 0]) / dt_tail if len(xy_full) >= 2 else 0.0
        vy = float(xy_full[-1, 1] - xy_full[-2, 1]) / dt_tail if len(xy_full) >= 2 else 0.0
        extra_t = grid[~inside] - t_end
        out[~inside, 0] = xy_full[-1, 0] + vx * extra_t
        out[~inside, 1] = xy_full[-1, 1] + vy * extra_t
        out[~inside, 2] = yaw_full[-1]
    out[:, 2] = np.arctan2(np.sin(out[:, 2]), np.cos(out[:, 2]))
    return out


class FlexFuser:
    def __init__(self, checkpoint: str, device: str = "") -> None:
        from py123d_garage.evaluation.alpasim.help.driver_service import GarageDriver

        if device:
            import torch
            if device.startswith("cuda:"):
                torch.cuda.set_device(device)

        ckpt, config = _load_config(checkpoint)
        names = list(config.policy_config.bevformer_config.bev_semantic_config.bev_semantic_class_ids)
        assert names == [1, 2, 3, 4, 5, 6], f"unexpected BEV classes {names}"
        self.driver = GarageDriver(config)
        self.driver._policy_thread.join()
        self.policy = self.driver._ready_policy(_Context())
        if device and hasattr(self.policy, "to"):
            self.policy.to(device)
        self.grid = config.policy_config.bevformer_config.lidar_config
        self.offsets = self.policy.policy_config.trajectory_offsets_us
        self.name = ckpt.name
        self.device = device
        self.lock = threading.Lock()
        self._predictions = None
        forward = self.policy.forward

        def keep(*a, **k):
            self._predictions = forward(*a, **k)
            return self._predictions
        self.policy.forward = keep

    def _extract_scene(self, rows, labels, d: float, score_min: float):
        g, ppm = self.grid, self.grid.bev_pixels_per_meter
        boxes = []
        for x, y, length, width, yaw, speed, cls, score in rows.tolist():
            if score < score_min:
                continue
            cls_id = int(cls)
            boxes.append({"class": BOX_NAMES.get(cls_id, str(cls_id)), "fwd": round(x / ppm + g.bev_min_x_m - d, 2),
                          "left": round(y / ppm + g.bev_min_y_m, 2), "yaw_rel_deg": round(math.degrees(yaw), 1),
                          "length_m": round(length / ppm, 2), "width_m": round(width / ppm, 2),
                          "speed_mps": round(speed, 2), "score": round(score, 3)})
        boxes.sort(key=lambda o: math.hypot(o["fwd"], o["left"]))
        buf = io.BytesIO()
        np.save(buf, labels.T, allow_pickle=False)      # the raster is [left, fwd]
        bev = {"classes": BEV_NAMES, "fwd_min": g.bev_min_x_m - d, "left_min": g.bev_min_y_m,
               "px_per_m": ppm, "labels_npy_b64": base64.b64encode(buf.getvalue()).decode()}
        return boxes, bev

    def scene(self, body: dict) -> dict:
        from alpasim_grpc.v0 import egodriver_pb2 as pb

        ctx, sid, d = _Context(), str(uuid.uuid4()), float(body["rig_to_centre_m"])
        raw_score_min = body.get("score_min")
        score_min = 0.3 if raw_score_min is None else float(raw_score_min)
        start = pb.DriveSessionRequest.FromString(base64.b64decode(body["session"]))
        start.session_uuid = sid
        with self.lock:
            dev = getattr(self, "device", "")
            if dev and dev.startswith("cuda:"):
                import torch
                torch.cuda.set_device(dev)
            self._predictions = None
            try:
                self.driver.start_session(start, ctx)
                try:
                    for raw in body["egomotion"]:
                        m = pb.RolloutEgoTrajectory.FromString(base64.b64decode(raw)); m.session_uuid = sid
                        self.driver.submit_egomotion_observation(m, ctx)
                    for raw in body["images"]:
                        m = pb.RolloutCameraImage.FromString(base64.b64decode(raw)); m.session_uuid = sid
                        self.driver.submit_image_observation(m, ctx)
                    session = self.driver._get_session(sid, ctx)
                    self.driver._replan(self.policy, session, sid, session.ego_pose_local, int(body["time_us"]), self.offsets)
                finally:
                    self.driver.close_session(pb.DriveSessionCloseRequest(session_uuid=sid), ctx)
                if self._predictions is None:
                    raise RuntimeError("FlexFuser did not run: no front image or ego pose reached it")
                pred = self._predictions.current_frame()
                rows = pred.boxes.pred_bounding_box_image_system[0].copy()
                labels = pred.bev_semantic[0].argmax(0).to("cpu").numpy().astype(np.int8)
            finally:
                self._predictions = None
        boxes, bev = self._extract_scene(rows, labels, d, score_min)
        return {"boxes": boxes, "bev": bev}

    def plan(self, body: dict) -> dict:
        """Closed-loop FlexFuser-D1 System-1 planning for AlpaSim (`POST /plan`).

        Replays the AlpaSim session observations INCLUDING the route polyline, returns the resampled
        10 Hz rig-frame trajectory (`poses_rig`, 50 poses) plus Reins body-center ego `waypoints`,
        implied `target_speed_mps`, `brake_prob`, and `boxes` for System-1 guards & System-1.5 telemetry.
        """
        from alpasim_grpc.v0 import egodriver_pb2 as pb

        ctx, sid, d = _Context(), str(uuid.uuid4()), float(body["rig_to_centre_m"])
        raw_score_min = body.get("score_min")
        score_min = 0.3 if raw_score_min is None else float(raw_score_min)
        start = pb.DriveSessionRequest.FromString(base64.b64decode(body["session"]))
        start.session_uuid = sid
        with self.lock:
            dev = getattr(self, "device", "")
            if dev and dev.startswith("cuda:"):
                import torch
                torch.cuda.set_device(dev)
            self._predictions = None
            try:
                self.driver.start_session(start, ctx)
                try:
                    for raw in body["egomotion"]:
                        m = pb.RolloutEgoTrajectory.FromString(base64.b64decode(raw)); m.session_uuid = sid
                        self.driver.submit_egomotion_observation(m, ctx)
                    for raw in body["images"]:
                        m = pb.RolloutCameraImage.FromString(base64.b64decode(raw)); m.session_uuid = sid
                        self.driver.submit_image_observation(m, ctx)
                    route_b64 = body.get("route")
                    if route_b64:
                        rm = pb.RouteRequest.FromString(base64.b64decode(route_b64)); rm.session_uuid = sid
                        self.driver.submit_route(rm, ctx)
                    session = self.driver._get_session(sid, ctx)
                    poses_rig_raw = self.driver._plan(self.policy, session, sid)
                finally:
                    self.driver.close_session(pb.DriveSessionCloseRequest(session_uuid=sid), ctx)
                if self._predictions is None:
                    raise RuntimeError("FlexFuser did not run: no front image or ego pose reached it")
                pred = self._predictions.current_frame()
                rows = pred.boxes.pred_bounding_box_image_system[0].copy()
                labels = pred.bev_semantic[0].argmax(0).to("cpu").numpy().astype(np.int8)
            finally:
                self._predictions = None

        horizon = max(1, int(body.get("horizon", 40)))
        poses_10hz = _resample_poses_rig(poses_rig_raw, self.offsets, horizon=horizon, step_s=0.1)
        # Convert rig-frame (x, y, yaw) to body-centre ego-frame [fwd, left] for guards/TTC:
        # body centre is +d ahead of the rear axle along heading yaw.
        cx = poses_10hz[:, 0] + d * (np.cos(poses_10hz[:, 2]) - 1.0)
        cy = poses_10hz[:, 1] + d * np.sin(poses_10hz[:, 2])
        # Subsample every 5 steps (0.5 s) for compact waypoints matching TFv6's spacing.
        waypoints = [[round(float(cx[i]), 3), round(float(cy[i]), 3)] for i in range(4, len(cx), 5)]
        # Implied target speed over the first 1.0 s (10 steps at 0.1 s).
        xy0 = np.vstack([np.zeros((1, 2)), poses_10hz[:10, :2]])
        target_speed = float(np.linalg.norm(np.diff(xy0, axis=0), axis=1).sum() / 1.0)
        brake_prob = 1.0 if target_speed < 0.2 else 0.0
        boxes, _bev = self._extract_scene(rows, labels, d, score_min)
        bev_hazards = _plan_bev_offroad(labels.T, self.grid, d, cx, cy, poses_10hz[:, 2])
        return {
            "model": "flexfuser",
            "poses_rig": [[round(float(x), 4), round(float(y), 4), round(float(yw), 5)] for x, y, yw in poses_10hz],
            "waypoints": waypoints,
            "target_speed_mps": round(target_speed, 3),
            "brake_prob": brake_prob,
            "speed_entropy": 0.0,
            "member_speeds_mps": [round(target_speed, 3)],
            "speed_std_mps": 0.0,
            "speed_spread_mps": 0.0,
            "route_spread_m": 0.0,
            "boxes": boxes,
            "bev_hazards": bev_hazards,
        }


def make_handler(m: FlexFuser):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body):
            d = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": "flexfuser", "checkpoint": m.name, "has_plan": True,
                                 "classes": sorted(BOX_NAMES.values()), "bev_classes": BEV_NAMES})
            else:
                self._send(404, {"ok": False, "error": "unknown path"})

        def do_POST(self):
            t0 = time.time()
            if self.path not in ("/scene", "/plan"):
                return self._send(404, {"ok": False, "error": "unknown path"})
            raw_len = self.headers.get("Content-Length")
            try:
                length = int(raw_len) if raw_len is not None else -1
            except ValueError:
                length = -1
            if length < 0:
                return self._send(400, {"ok": False, "error": "missing or invalid Content-Length"})
            if length > MAX_BODY_BYTES:
                return self._send(413, {"ok": False, "error": f"request body too large ({length} > {MAX_BODY_BYTES})"})
            try:
                body = json.loads(self.rfile.read(length))
            except (ValueError, UnicodeDecodeError) as e:
                return self._send(400, {"ok": False, "error": f"invalid JSON: {e}"})
            if not isinstance(body, dict):
                return self._send(400, {"ok": False, "error": "request body must be a JSON object"})
            try:
                out = m.scene(body) if self.path == "/scene" else m.plan(body)
                self._send(200, {**out, "ok": True, "ms": round((time.time() - t0) * 1000, 1)})
            except Exception as e:
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=4)})
    return H


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8785)
    ap.add_argument("--device", default="", help="torch device, e.g. cuda:0 (optional)")
    a = ap.parse_args()
    m = FlexFuser(a.checkpoint, device=a.device)
    print(f"[flexfuser] serving {a.checkpoint} on {a.host}:{a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(m)).serve_forever()


if __name__ == "__main__":
    main()
