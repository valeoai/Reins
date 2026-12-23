#!/usr/bin/env python3
"""TransFuser v6 (LEAD) as a PERCEPTION service: 3D boxes and a bird's-eye semantic map from cameras,
and from LiDAR with a LiDAR checkpoint.

    env -u LD_LIBRARY_PATH ~/workspace/venv_lead/bin/python reins/tfv6_server.py \\
        --checkpoint ~/workspace/lead/outputs/checkpoints/visiononly_resnet34 --port 8785

The study is how an agentic model drives and which tools it needs; TransFuser here is a perception
tool only. Its planning outputs (waypoints, target speed) are computed by the network but never
returned: the planning inputs it needs are fixed dummies, so they could not carry route information
anyway. Runs in LEAD's own interpreter (torch 2.5, Python 3.10), separate from the daemon's venv.

Input: TFV6_rgb.jpg, the 6 TransFuser cameras stitched left to right (reins/agent.py with
TFV6_CAMERAS=1). Preprocessing follows lead/inference/sensor_agent.py: BGR -> RGB, horizontal FOV
crop and camera selection per the checkpoint config, (C, H, W) float.

LiDAR. A checkpoint whose config says LTF=False (noradar_resnet34) also reads a LiDAR raster, and the
request must carry "lidar" (reins/lidar.py has the format: the raw float32 sweeps of LEAD's two
LiDARs and four radars for the last 10 ticks, each tick with the car's motion since). The raster is
built as LEAD's own sensor agent builds it, with LEAD's own functions, step for step: BaseAgent.tick
per tick (sensor to vehicle frame, LEAD's ego cut, radar merged in with the returns within 32 m five
more times, ground removed from the two together, cropped to the grid), accumulate_lidar (the last 5
LiDAR and 10 radar ticks moved into the frame of now, an age column), then SensorAgent's age filter,
0.1 m quantisation, rasterize_lidar and the 16-bit PNG round trip. Every tick carries its LiDAR, also
the 5 whose LiDAR the model does not see: their radar is ground-filtered with it, as in LEAD. A tick
is processed once: the result is cached by the request's (key, step), so the next call reuses it.
A camera-only checkpoint (LTF=True) ignores a "lidar" it is sent and says so; asked without one, it
answers as it always did.

POST /scene {"image_b64": <jpeg>, "score_min": 0.3[, "lidar": {...}]}
  -> {"ok", "boxes": [{"class", "fwd", "left", "yaw_rel_deg", "length_m", "width_m", "speed_mps",
                       "braking", "score"}],
      "bev": {"classes": [...], "shape": [H, W], "labels_npy_b64": <int8 H x W, 0.25 m/cell;
              rows along ego-right, cols along ego-forward (see reins/driver_lib/scene.py)>},
      ["lidar_used": bool, "lidar": {"points", "ticks", "radar_ticks", "processed"} | "lidar_note"],
      "ms"}
  lidar_used: true from a LiDAR checkpoint (with what went into its raster), false from a camera-only
  one that was sent a "lidar" (with lidar_note); absent otherwise.
  A LiDAR checkpoint asked without "lidar" answers 400 with the reason.
POST /scene {"lidar_probe": true} -> {"ok": true, "lidar_used": <the checkpoint reads LiDAR>}, no model run
  (reins.run --config map-lidar checks the service with it).
GET /health -> {"ok", "model": "tfv6", "checkpoint", "classes", "bev_classes", "lidar"}

Ego frame on output: fwd metres ahead, left metres to the LEFT (TransFuser's vehicle system is
x forward, y right; converted here). length_m / width_m are full extents.
"""
from __future__ import annotations

import argparse
import base64
import contextlib
import io
import json
import math
import os
import threading
import time
import traceback
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:                    # LEAD's interpreter. The payload helpers below need only numpy (tests/test_lidar.py).
    import cv2
    import torch
    from lead.common import common_utils, ransac
    from lead.common.constants import TransfuserBEVSemanticClass, TransfuserBoundingBoxClass
    from lead.data_loader import training_cache
    from lead.data_loader.carla_dataset_utils import rasterize_lidar
    from lead.expert.config_expert import ExpertConfig
    from lead.inference.config_open_loop import OpenLoopConfig
    from lead.inference.open_loop_inference import OpenLoopInference
    from lead.training.config_training import TrainingConfig
    BOX_NAMES = {c.value: c.name.lower() for c in TransfuserBoundingBoxClass}
    BEV_NAMES = [c.name.lower() for c in sorted(TransfuserBEVSemanticClass, key=lambda c: c.value)]
    LEAD_MISSING: Optional[ImportError] = None
except ImportError as e:
    BOX_NAMES = {}
    BEV_NAMES = []
    LEAD_MISSING = e

MAX_BODY_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
REQUEST_TIMEOUT_S = 60.0
CACHE_TICKS = 64                       # processed ticks kept: a few calls' worth for several sessions


class _BadRequest(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


class BadRequest(ValueError):
    """A request this checkpoint cannot serve: answered 400 with the reason."""


def _npy_b64(a: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode()


# ------------------------------------------------------------------------------ the LiDAR payload (numpy only)
def decode_f32(d: Dict[str, Any]) -> np.ndarray:
    """reins/lidar.py encode_f32 -> the float32 array it was, bit for bit."""
    return np.frombuffer(base64.b64decode(d["f32_b64"]), dtype="<f4").reshape([int(n) for n in d["shape"]]).astype(np.float32)


def payload_ticks(lidar: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The payload's ticks, newest first, checked: consecutive ages from 0 (LEAD's age column is the position in its
    queue, and the pose of age i is i ticks back), LiDAR sweeps on every tick (a radar tick is ground-filtered with
    its own LiDAR). Sweeps stay encoded: a tick the server has already processed is never decoded again."""
    ticks = sorted(lidar["ticks"], key=lambda t: int(t["i"]))
    if [int(t["i"]) for t in ticks] != list(range(len(ticks))) or not ticks:
        raise BadRequest(f"lidar: the ticks must have ages 0, 1, 2, ... (got {[t['i'] for t in lidar['ticks']]})")
    for t in ticks:
        if not t.get("lidar"):
            raise BadRequest(f"lidar: tick {t['i']} (step {t['step']}) has no LiDAR sweeps")
    return ticks


def lidar_note(checkpoint: str, uses_lidar: bool, lidar: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """What a request's "lidar" adds to the answer before any raster is built: nothing from a camera-only checkpoint
    asked without one (its answers stay what they were), a note from one that was sent one, and a 400 from a LiDAR
    checkpoint asked without one."""
    if not uses_lidar:
        if lidar is None:
            return {}
        return {"lidar_used": False, "lidar_note": "this checkpoint is camera-only (LTF): the LiDAR in the request was not used"}
    if lidar is None:
        raise BadRequest(f"checkpoint {os.path.basename(checkpoint.rstrip('/'))} reads LiDAR (LTF=False) and the "
                         "request has none: run the session with --config map-lidar (reins.run), or serve a camera-only checkpoint")
    return {"lidar_used": True}


# ------------------------------------------------------------------------------ the LiDAR raster (LEAD)
class LeadLidar:
    """rasterized_lidar for a LiDAR checkpoint, as LEAD's SensorAgent builds it from BaseAgent.tick/accumulate_lidar.
    Preprocessing constants come from ExpertConfig, as in LEAD's agent (not from the checkpoint's config.json): leave
    LEAD_EXPERT_CONFIG unset, it would change them."""

    def __init__(self, cfg: "TrainingConfig") -> None:
        self.cfg = cfg
        self.ex = ExpertConfig()
        self.cache: "OrderedDict[Tuple[str, int], Tuple[np.ndarray, Optional[np.ndarray]]]" = OrderedDict()
        self.lock = threading.Lock()
        ransac.remove_ground(np.random.rand(1000, 3), self.ex, parallel=True)      # numba compiles once, as BaseAgent.setup does

    def _radar(self, radars: Dict[str, Any]) -> np.ndarray:
        """The 4 radars of one tick in LEAD's vehicle frame, x y z (BaseAgent.tick)."""
        c = self.ex
        return np.concatenate([common_utils.radar_points_to_ego(decode_f32(radars[f"radar{i}"]),
                                                                 sensor_pos=c.radar_calibration[str(i)]["pos"],
                                                                 sensor_rot=c.radar_calibration[str(i)]["rot"])[:, :3]
                               for i in range(1, c.num_radar_sensors + 1)], axis=0)

    def _tick(self, t: Dict[str, Any]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """One tick through BaseAgent.tick (lead/common/base_agent.py, '# --- LiDAR ---' on), in its order.
        Returns what it appends to lidar_pc_queue and radar_pc_queue."""
        c = self.ex
        lidar = common_utils.lidar_to_ego_coordinate(c.lidar_rot_1, c.lidar_pos_1, (0, decode_f32(t["lidar"]["lidar1"])))
        if c.use_two_lidars:
            lidar = np.concatenate((lidar, common_utils.lidar_to_ego_coordinate(
                c.lidar_rot_2, c.lidar_pos_2, (0, decode_f32(t["lidar"]["lidar2"])))), axis=0)
        # LEAD's ego cut keeps |x| > ex AND |y| > ey: it also drops a corridor ahead and behind. Kept: trained on it.
        lidar = lidar[(np.abs(lidar[:, 0]) > c.ego_extent_x) & (np.abs(lidar[:, 1]) > c.ego_extent_y)]
        n_lidar = lidar.shape[0]
        radar = None
        if c.use_radars:
            radar = self._radar(t["radar"])
            if c.save_radar_pc_as_lidar:
                lidar = np.concatenate([lidar, radar], axis=0)
                if c.duplicate_radar_near_ego:
                    near = radar[np.linalg.norm(radar[:, :2], axis=1) < c.duplicate_radar_radius]
                    lidar = np.concatenate([lidar, np.concatenate([near] * c.duplicate_radar_factor, axis=0)], axis=0)
        if c.save_only_non_ground_lidar:
            ground = ransac.remove_ground(lidar, c, parallel=True)
            lidar = lidar[~ground]
            if c.use_radars and c.save_radar_pc_as_lidar:
                radar = radar[~ground[n_lidar:][:radar.shape[0]]]
        if c.save_lidar_only_inside_bev:
            x, y, z = lidar[:, 0], lidar[:, 1], lidar[:, 2]
            lidar = lidar[(c.min_x_meter <= x) & (x <= c.max_x_meter) & (c.min_y_meter <= y) & (y <= c.max_y_meter)
                          & (c.min_height_lidar <= z) & (z <= c.max_height_lidar)]
        return lidar, radar

    def _queues(self, lidar: Dict[str, Any]) -> Tuple[List[Tuple[np.ndarray, ...]], List[Tuple[np.ndarray, ...]], Dict[str, int]]:
        """LEAD's two queues for this request, newest first, each entry (points, dx, dy, dyaw): every tick through
        _tick once, from the cache after that. LEAD keeps lidar_stack_size LiDAR ticks and twice as many radar ticks."""
        ticks = payload_ticks(lidar)
        n_lidar, n_radar = int(lidar["lidar_ticks"]), int(lidar["radar_ticks"])
        lidar_q, radar_q, info = [], [], {"processed": 0}
        for t in ticks[:max(n_lidar, n_radar)]:
            k = (str(lidar["key"]), int(t["step"]))
            done = self.cache.get(k)
            if done is None:
                done = self.cache[k] = self._tick(t)
                info["processed"] += 1
                while len(self.cache) > CACHE_TICKS:
                    self.cache.popitem(last=False)
            else:
                self.cache.move_to_end(k)
            pose = (float(t["dx"]), float(t["dy"]), float(t["dyaw"]))
            if int(t["i"]) < n_lidar:
                lidar_q.append((done[0],) + pose)
            if int(t["i"]) < n_radar and done[1] is not None:
                radar_q.append((done[1],) + pose)
        return lidar_q, radar_q, info

    def _accumulate(self, lidar_q, radar_q) -> np.ndarray:
        """BaseAgent.accumulate_lidar: newest (i = 0) to oldest, LEAD's align_lidar form, the age in the 4th column."""
        c = self.ex
        out = []
        for queue, radar in ((lidar_q, False), (radar_q, True)):
            for i, (pc, dx, dy, dyaw) in enumerate(queue):
                if i > 0 and not c.lidar_accumulation:
                    break
                if not radar or c.save_radar_pc_as_lidar:
                    pc = common_utils.align_lidar(pc, np.array([-dx, -dy, 0.0]), -dyaw)
                    if radar and c.duplicate_radar_near_ego:
                        near = pc[np.linalg.norm(pc[:, :2], axis=1) < c.duplicate_radar_radius]
                        pc = np.concatenate([pc, np.concatenate([near] * c.duplicate_radar_factor, axis=0)], axis=0)
                    out.append(np.concatenate([pc, np.ones((pc.shape[0], 1), dtype=pc.dtype) * i], axis=1))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 4), dtype=np.float32)

    def raster(self, lidar: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, int]]:
        """(1, 1, 320, 384) float32, as SensorAgent.run_step makes input_data["rasterized_lidar"]."""
        with self.lock:
            lidar_q, radar_q, info = self._queues(lidar)
            pts = self._accumulate(lidar_q, radar_q)
        pts = pts[pts[:, -1] < self.cfg.training_used_lidar_steps]
        for k, step in enumerate((self.ex.point_precision_x, self.ex.point_precision_y, self.ex.point_precision_z)):
            pts[:, k] = np.round(pts[:, k] / step) * step              # as laspy stored the training clouds
        r = rasterize_lidar(config=self.cfg, lidar=pts[:, :3])[..., None]
        r = training_cache.compress_float_image(r, self.cfg)          # as the training cache stored the rasters
        r = training_cache.decompress_float_image(r).squeeze()[None, None]
        info.update({"points": int(pts.shape[0]), "ticks": len(lidar_q), "radar_ticks": len(radar_q)})
        return r.astype(np.float32), info


# ------------------------------------------------------------------------------ the model
class TFv6:
    def __init__(self, checkpoint: str, device: str = "cuda:0") -> None:
        with open(os.path.join(checkpoint, "config.json")) as f:
            self.cfg = TrainingConfig(json.load(f))
        self.device = torch.device(device)
        self.inf = OpenLoopInference(self.cfg, OpenLoopConfig(raise_error_on_missing_key=False), checkpoint,
                                     self.device, prefix="model")
        self.checkpoint = checkpoint
        self.lock = threading.Lock()
        self.uses_lidar = not self.cfg.LTF
        self.lidar = LeadLidar(self.cfg) if self.uses_lidar else None

    def _rgb(self, bgr: np.ndarray) -> "torch.Tensor":
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        if self.cfg.horizontal_fov_reduction > 0:
            chw = common_utils.fov_crop(chw, self.cfg.horizontal_fov_reduction, chw=True)
        if self.cfg.num_used_cameras != self.cfg.num_available_cameras:
            w = chw.shape[2] // self.cfg.num_available_cameras
            chw = np.concatenate([chw[:, :, i * w:(i + 1) * w] for i, use in enumerate(self.cfg.used_cameras) if use], axis=2)
        return torch.tensor(chw, dtype=torch.float32, device=self.device)[None]

    def _lidar(self, lidar: Optional[Dict[str, Any]]) -> Tuple["torch.Tensor", Dict[str, Any]]:
        uses_lidar = bool(getattr(self, "uses_lidar", False))
        note = lidar_note(getattr(self, "checkpoint", ""), uses_lidar, lidar)
        if not uses_lidar:
            return torch.zeros((1, 1, 1, 1), device=self.device), note             # unused in LTF mode
        r, info = self.lidar.raster(lidar)
        return torch.tensor(r, dtype=torch.float32, device=self.device), {**note, "lidar": info}

    def scene(self, bgr: np.ndarray, score_min: float = 0.3, lidar: Optional[Dict[str, Any]] = None) -> dict:
        raster, note = self._lidar(lidar)
        ctx = torch.inference_mode()
        cm = ctx if hasattr(ctx, "__enter__") else contextlib.nullcontext()
        with cm, self.lock:
            one_hot = torch.zeros((1, 6), device=self.device); one_hot[0, 3] = 1.0      # "lane follow"
            data = {
                "rgb": self._rgb(bgr),
                "rasterized_lidar": raster,
                "target_point_previous": torch.tensor([[0.0, 0.0]], device=self.device),
                "target_point": torch.tensor([[20.0, 0.0]], device=self.device),
                "target_point_next": torch.tensor([[40.0, 0.0]], device=self.device),
                "speed": torch.tensor([0.0], device=self.device),
                "command": one_hot, "next_command": one_hot.clone(),
                "town": np.array(["Town00"]),
                # The checkpoint keeps an auxiliary radar-detection head that its planner does not use
                # (use_radar_detection=False); it still expects the tensor, so it gets an empty one.
                "radar": torch.zeros((1, self.cfg.num_radar_sensors * self.cfg.num_radar_points_per_sensor, 5),
                                     device=self.device),
            }
            pred = self.inf.forward(data)
        boxes = []
        for b in pred.pred_bounding_box_vehicle_system or []:
            if b.score < score_min:
                continue
            boxes.append({"class": BOX_NAMES.get(int(b.clazz), str(b.clazz)),
                          "fwd": round(float(b.x), 2), "left": round(-float(b.y), 2),
                          "yaw_rel_deg": round(-math.degrees(float(b.yaw)), 1),
                          "length_m": round(2 * float(b.w), 2), "width_m": round(2 * float(b.h), 2),
                          "speed_mps": round(float(b.velocity), 2), "braking": bool(b.brake > 0.5),
                          "score": round(float(b.score), 3)})
        boxes.sort(key=lambda o: math.hypot(o["fwd"], o["left"]))
        bev = None
        if pred.pred_bev_semantic is not None:
            lab = pred.pred_bev_semantic[0].argmax(0).to(torch.int8).cpu().numpy()
            bev = {"classes": BEV_NAMES, "shape": list(lab.shape), "labels_npy_b64": _npy_b64(lab)}
        return {"boxes": boxes, "bev": bev, **note}


def make_handler(m: TFv6):
    class H(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(REQUEST_TIMEOUT_S)
            super().setup()

        def log_message(self, *a):
            pass

        def _read_body(self) -> bytes:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                raise _BadRequest(400, "missing Content-Length header")
            try:
                length = int(raw_len)
            except ValueError as exc:
                raise _BadRequest(400, "invalid Content-Length header") from exc
            if length < 0:
                raise _BadRequest(400, "negative Content-Length header")
            if length > MAX_BODY_BYTES:
                raise _BadRequest(413, f"request body too large ({length} > {MAX_BODY_BYTES} bytes)")
            return self.rfile.read(length)

        def _send(self, code, body):
            d = json.dumps(body).encode()
            self.send_response(code); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"ok": True, "model": "tfv6", "checkpoint": os.path.basename(m.checkpoint.rstrip("/")),
                                 "classes": sorted(BOX_NAMES.values()), "bev_classes": BEV_NAMES,
                                 "lidar": bool(getattr(m, "uses_lidar", False))})
            else:
                self._send(404, {"ok": False, "error": "unknown path"})

        def do_POST(self):
            t0 = time.time()
            try:
                if self.path != "/scene":
                    return self._send(404, {"ok": False, "error": "unknown path"})
                raw = self._read_body()
                try:
                    body = json.loads(raw)
                except (ValueError, UnicodeDecodeError) as exc:
                    raise _BadRequest(400, f"invalid JSON body: {exc}") from exc
                if not isinstance(body, dict):
                    raise _BadRequest(400, "request body must be a JSON object")
                if body.get("lidar_probe") and "image_b64" not in body:
                    return self._send(200, {"ok": True, "lidar_used": bool(getattr(m, "uses_lidar", False))})
                img_b64 = body.get("image_b64")
                if not isinstance(img_b64, str) or not img_b64:
                    raise _BadRequest(400, "missing or invalid image_b64")
                try:
                    img_bytes = base64.b64decode("".join(img_b64.split()), validate=True)
                except (ValueError, TypeError) as exc:
                    raise _BadRequest(400, f"invalid base64 image_b64: {exc}") from exc
                arr = np.frombuffer(img_bytes, np.uint8)
                bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if bgr is None:
                    raise _BadRequest(400, "could not decode image")
                h, w = bgr.shape[:2]
                if h * w > MAX_IMAGE_PIXELS:
                    raise _BadRequest(400, f"image too large ({w}x{h} > {MAX_IMAGE_PIXELS} pixels)")
                raw_score = body.get("score_min", 0.3)
                try:
                    score_min = 0.3 if raw_score is None else float(raw_score)
                except (TypeError, ValueError) as exc:
                    raise _BadRequest(400, "score_min must be a finite number") from exc
                if not math.isfinite(score_min):
                    raise _BadRequest(400, "score_min must be finite")
                lidar = body.get("lidar")
                out = m.scene(bgr, score_min) if lidar is None else m.scene(bgr, score_min, lidar)
                out.update({"ok": True, "ms": round((time.time() - t0) * 1000, 1)})
                self._send(200, out)
            except _BadRequest as e:
                self._send(e.code, {"ok": False, "error": str(e)})
            except BadRequest as e:
                self._send(400, {"ok": False, "error": str(e)})
            except Exception as e:
                if hasattr(torch, "cuda") and getattr(torch.cuda, "is_available", lambda: False)():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)})
    return H


def _resolve_cuda_visible_devices(device: str) -> str:
    """Map ``--device cuda:N`` onto ``CUDA_VISIBLE_DEVICES`` so LEAD always runs on ``cuda:0``."""
    if device.startswith("cuda:") and device != "cuda:0":
        if torch.cuda.is_initialized():
            raise SystemExit("tfv6_server: CUDA started before --device could be applied; set CUDA_VISIBLE_DEVICES")
        idx = int(device.split(":", 1)[1])
        visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if v.strip()]
        if visible:
            if idx < 0 or idx >= len(visible):
                raise SystemExit(
                    f"tfv6_server: --device {device} out of range for CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}"
                )
            os.environ["CUDA_VISIBLE_DEVICES"] = visible[idx]
        else:
            if idx < 0:
                raise SystemExit(f"tfv6_server: invalid --device {device}")
            os.environ["CUDA_VISIBLE_DEVICES"] = str(idx)
        return "cuda:0"
    return device


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8785)
    ap.add_argument("--device", default="cuda:0")
    a = ap.parse_args()
    if LEAD_MISSING is not None:
        raise SystemExit(f"tfv6_server: run it in LEAD's interpreter ({LEAD_MISSING})")
    # LEAD runs part of its forward pass on the default "cuda" device, so a model on any GPU but the
    # first fails with "Expected all tensors to be on the same device". Show the process only the
    # requested GPU instead (before CUDA starts), and use it as cuda:0.
    a.device = _resolve_cuda_visible_devices(a.device)
    m = TFv6(a.checkpoint, a.device)
    print(f"[tfv6] serving {a.checkpoint} on {a.host}:{a.port} (LiDAR: {'yes' if m.uses_lidar else 'no'})", flush=True)
    ThreadingHTTPServer((a.host, a.port), make_handler(m)).serve_forever()


if __name__ == "__main__":
    main()
