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
        return {"boxes": boxes, "bev": {"classes": BEV_NAMES, "fwd_min": g.bev_min_x_m - d, "left_min": g.bev_min_y_m,
                                        "px_per_m": ppm, "labels_npy_b64": base64.b64encode(buf.getvalue()).decode()}}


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
                self._send(200, {"ok": True, "model": "flexfuser", "checkpoint": m.name,
                                 "classes": sorted(BOX_NAMES.values()), "bev_classes": BEV_NAMES})
            else:
                self._send(404, {"ok": False, "error": "unknown path"})

        def do_POST(self):
            t0 = time.time()
            if self.path != "/scene":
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
                self._send(200, {**m.scene(body), "ok": True, "ms": round((time.time() - t0) * 1000, 1)})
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
