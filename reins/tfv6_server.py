#!/usr/bin/env python3
"""TransFuser v6 (LEAD) as a PERCEPTION service: 3D boxes and a bird's-eye semantic map from cameras.

    env -u LD_LIBRARY_PATH ~/workspace/venv_lead/bin/python reins/tfv6_server.py \\
        --checkpoint ~/workspace/lead/outputs/checkpoints/visiononly_resnet34 --port 8785

The study is how an agentic model drives and which tools it needs; TransFuser here is a perception
tool only. Its planning outputs (waypoints, target speed) are computed by the network but never
returned: the planning inputs it needs are fixed dummies, so they could not carry route information
anyway. Runs in LEAD's own interpreter (torch 2.5, Python 3.10), separate from the daemon's venv.

Input: TFV6_rgb.jpg, the 6 TransFuser cameras stitched left to right (reins/agent.py with
TFV6_CAMERAS=1). Preprocessing follows lead/inference/sensor_agent.py: BGR -> RGB, horizontal FOV
crop and camera selection per the checkpoint config, (C, H, W) float.

POST /scene {"image_b64": <jpeg>, "score_min": 0.3}
  -> {"ok", "boxes": [{"class", "fwd", "left", "yaw_rel_deg", "length_m", "width_m", "speed_mps",
                       "braking", "score"}],
      "bev": {"classes": [...], "shape": [H, W], "labels_npy_b64": <int8 H x W, 0.25 m/cell;
              rows along ego-right, cols along ego-forward (see reins/driver_lib/scene.py)>},
      "ms"}
GET /health -> {"ok", "model": "tfv6", "checkpoint", "classes", "bev_classes"}

Ego frame on output: fwd metres ahead, left metres to the LEFT (TransFuser's vehicle system is
x forward, y right; converted here). length_m / width_m are full extents.
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

# Cap OpenMP / Numba thread pools before importing numpy/torch/numba so multiple servers + CARLA
# instances do not thrash 200+ threads per process (~6-18x latency penalty on many-core hosts).
for _env_k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_env_k, "4")

import cv2
import numpy as np
import torch
try:
    import torch.nn.functional as F
except ImportError:  # lightweight unit-test stubs without torch.nn
    F = None  # type: ignore[assignment]

if hasattr(torch, "set_num_threads"):
    torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

from lead.common import common_utils
from lead.common.constants import TransfuserBEVSemanticClass, TransfuserBoundingBoxClass
from lead.inference.config_open_loop import OpenLoopConfig
from lead.inference.open_loop_inference import OpenLoopInference
from lead.training.config_training import TrainingConfig

try:
    from lead.common import ransac
    from lead.common.constants import CarlaNavigationCommand
    from lead.data_loader import training_cache
    from lead.data_loader.carla_dataset_utils import rasterize_lidar
    from lead.tfv6.planning_decoder import decode_two_hot
except ImportError:  # lightweight unit-test stubs covering /scene only
    ransac = None  # type: ignore[assignment]
    CarlaNavigationCommand = None  # type: ignore[assignment]
    training_cache = None  # type: ignore[assignment]
    rasterize_lidar = None  # type: ignore[assignment]
    decode_two_hot = None  # type: ignore[assignment]

if hasattr(torch, "backends"):
    if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
        torch.backends.cuda.matmul.allow_tf32 = True
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.allow_tf32 = True

BOX_NAMES = {c.value: c.name.lower() for c in TransfuserBoundingBoxClass}
BEV_NAMES = [c.name.lower() for c in sorted(TransfuserBEVSemanticClass, key=lambda c: c.value)]
MAX_BODY_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
REQUEST_TIMEOUT_S = 60.0
CMD_MAP = (
    {c.name.upper(): int(c.value) for c in CarlaNavigationCommand}
    if CarlaNavigationCommand is not None
    else {"LEFT": 1, "RIGHT": 2, "STRAIGHT": 3, "LANEFOLLOW": 4, "CHANGELANELEFT": 5, "CHANGELANERIGHT": 6}
)
_BEV_IDX = {name: i for i, name in enumerate(BEV_NAMES)}


class _BadRequest(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _npy_b64(a: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode()


def _cmd_one_hot(cmd, device: torch.device) -> torch.Tensor:
    """Convert CARLA RoadOption int (1..6) or name string to TFv6's (1, 6) one-hot vector."""
    default_code = int(CarlaNavigationCommand.LANEFOLLOW) if CarlaNavigationCommand is not None else 4
    if isinstance(cmd, str):
        code = CMD_MAP.get(cmd.strip().upper(), default_code)
    else:
        try:
            code = int(cmd)
        except (TypeError, ValueError):
            code = default_code
    idx = code - 1
    if idx not in (0, 1, 2, 3, 4, 5):
        idx = 3  # LANEFOLLOW
    oh = torch.zeros((1, 6), device=device)
    oh[0, idx] = 1.0
    return oh


def _extract_boxes(pred, score_min: float) -> list[dict]:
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
    return boxes


class TFv6:
    def __init__(self, checkpoint: str, device: str = "cuda:0") -> None:
        with open(os.path.join(checkpoint, "config.json")) as f:
            self.cfg = TrainingConfig(json.load(f))
        self.device = torch.device(device)
        # Pre-Ampere GPUs (e.g. Turing / RTX 2080 Ti, sm_75) lack hardware bfloat16 Tensor Cores and
        # software-emulate bfloat16 autocast ~1.5x slower with higher rounding error than native fp32.
        if (
            self.device.type == "cuda"
            and bool(getattr(self.cfg, "use_mixed_precision_training", False))
            and getattr(self.cfg, "torch_float_type", None) == torch.bfloat16
            and torch.cuda.get_device_capability(self.device)[0] < 8
        ):
            self.cfg.use_mixed_precision_training = False
        self.inf = OpenLoopInference(self.cfg, OpenLoopConfig(raise_error_on_missing_key=False), checkpoint,
                                     self.device, prefix="model")
        self.checkpoint = checkpoint
        self.use_lidar = not bool(getattr(self.cfg, "LTF", True))
        self.use_radar = bool(getattr(self.cfg, "use_radar_detection", False))
        self.lock = threading.Lock()
        if self.use_lidar:
            # Pre-compile numba RANSAC ground-removal cache once at server startup.
            ransac.remove_ground(np.random.rand(1000, 3), self.cfg, parallel=True)

    def _lidar_and_radar(self, lidar_npy_b64: str | None = None, radar_npy_b64: str | None = None,
                         remove_ground: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        n_rad = int(self.cfg.num_radar_sensors * self.cfg.num_radar_points_per_sensor)
        use_lidar = bool(getattr(self, "use_lidar", False))
        use_radar = bool(getattr(self, "use_radar", False))
        if not use_lidar:
            lidar_t = torch.zeros((1, 1, 1, 1), device=self.device)
        else:
            if lidar_npy_b64:
                pts = np.load(io.BytesIO(base64.b64decode(lidar_npy_b64)), allow_pickle=False).astype(np.float32)
            else:
                pts = np.zeros((0, 3), dtype=np.float32)
            if pts.ndim == 2 and pts.shape[1] >= 3 and len(pts) > 0:
                pts = pts[:, :3]
                if remove_ground and len(pts) >= 64:
                    gmask = ransac.remove_ground(pts, self.cfg, parallel=True)
                    pts = pts[~gmask]
                if len(pts) > 0:
                    pts = np.round(pts / 0.1) * 0.1  # match LEAD ExpertConfig point_precision_{x,y,z}=0.1
                rast = rasterize_lidar(self.cfg, pts)[..., None]
                rast = training_cache.compress_float_image(rast, self.cfg)
                rast = training_cache.decompress_float_image(rast).squeeze()
                lidar_t = torch.tensor(rast, dtype=torch.float32, device=self.device)[None, None]
            else:
                h = int((self.cfg.max_y_meter - self.cfg.min_y_meter) * self.cfg.pixels_per_meter)
                w = int((self.cfg.max_x_meter - self.cfg.min_x_meter) * self.cfg.pixels_per_meter)
                lidar_t = torch.zeros((1, 1, h, w), dtype=torch.float32, device=self.device)

        if use_radar and radar_npy_b64:
            rad = np.load(io.BytesIO(base64.b64decode(radar_npy_b64)), allow_pickle=False).astype(np.float32)
            radar_t = torch.tensor(rad, dtype=torch.float32, device=self.device)[None]
        else:
            radar_t = torch.zeros((1, n_rad, 5), device=self.device)
        return lidar_t, radar_t

    def _rgb(self, bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        chw = np.transpose(rgb, (2, 0, 1))
        if self.cfg.horizontal_fov_reduction > 0:
            chw = common_utils.fov_crop(chw, self.cfg.horizontal_fov_reduction, chw=True)
        if self.cfg.num_used_cameras != self.cfg.num_available_cameras:
            w = chw.shape[2] // self.cfg.num_available_cameras
            chw = np.concatenate([chw[:, :, i * w:(i + 1) * w] for i, use in enumerate(self.cfg.used_cameras) if use], axis=2)
        return torch.tensor(chw, dtype=torch.float32, device=self.device)[None]

    def _bev_hazards(self, lab: np.ndarray) -> dict:
        """Summarize traffic lights and stop signs in the forward BEV corridor (0.25 m grid)."""
        min_fwd = float(getattr(self.cfg, "min_x_meter", -32.0))
        min_right = float(getattr(self.cfg, "min_y_meter", -40.0))
        px_per_m = float(getattr(self.cfg, "pixels_per_meter", 4.0))

        def nearest_in_corridor(class_names: tuple[str, ...], max_fwd: float, max_abs_left: float, min_cells: int = 4):
            mask = np.zeros(lab.shape, dtype=bool)
            for name in class_names:
                idx = _BEV_IDX.get(name)
                if idx is not None:
                    mask |= (lab == idx)
            cells = np.argwhere(mask)
            if len(cells) == 0:
                return None, 0
            fwd = cells[:, 1] / px_per_m + min_fwd
            left = -(cells[:, 0] / px_per_m + min_right)
            keep = (fwd > 0.0) & (fwd <= max_fwd) & (np.abs(left) <= max_abs_left)
            n = int(keep.sum())
            if n < min_cells:
                return None, n
            return round(float(fwd[keep].min()), 1), n

        red_fwd, red_n = nearest_in_corridor(("traffic_red_normal", "traffic_red_not_normal"), 30.0, 12.0, min_cells=4)
        stop_fwd, stop_n = nearest_in_corridor(("stop_signs",), 25.0, 8.0, min_cells=4)
        green_fwd, green_n = nearest_in_corridor(("traffic_green",), 30.0, 12.0, min_cells=4)
        return {
            "red_light_fwd_m": red_fwd,
            "red_light_cells": red_n,
            "stop_sign_fwd_m": stop_fwd,
            "stop_sign_cells": stop_n,
            "green_light_fwd_m": green_fwd,
            "green_light_cells": green_n,
        }

    @torch.inference_mode()
    def scene(self, bgr: np.ndarray, score_min: float = 0.3, lidar_npy_b64: str | None = None,
              radar_npy_b64: str | None = None, remove_ground: bool = True) -> dict:
        with self.lock:
            one_hot = torch.zeros((1, 6), device=self.device); one_hot[0, 3] = 1.0      # "lane follow"
            lidar_t, radar_t = self._lidar_and_radar(lidar_npy_b64, radar_npy_b64, remove_ground=remove_ground)
            data = {
                "rgb": self._rgb(bgr),
                "rasterized_lidar": lidar_t,
                "target_point_previous": torch.tensor([[0.0, 0.0]], device=self.device),
                "target_point": torch.tensor([[20.0, 0.0]], device=self.device),
                "target_point_next": torch.tensor([[40.0, 0.0]], device=self.device),
                "speed": torch.tensor([0.0], device=self.device),
                "command": one_hot, "next_command": one_hot.clone(),
                "town": np.array(["Town00"]),
                "radar": radar_t,
            }
            pred = self.inf.forward(data)
        boxes = _extract_boxes(pred, score_min)
        bev = None
        if pred.pred_bev_semantic is not None:
            lab = pred.pred_bev_semantic[0].argmax(0).to(torch.int8).cpu().numpy()
            bev = {"classes": BEV_NAMES, "shape": list(lab.shape), "labels_npy_b64": _npy_b64(lab)}
        return {"boxes": boxes, "bev": bev}

    @torch.inference_mode()
    def plan(self, bgr: np.ndarray, speed_mps: float, tp_prev: list[float], tp_curr: list[float],
             tp_next: list[float], command=4, next_command=4, score_min: float = 0.3,
             lidar_npy_b64: str | None = None, radar_npy_b64: str | None = None,
             remove_ground: bool = True) -> dict:
        """Full closed-loop TFv6 planning + ensemble epistemic uncertainty + perception hazards.

        Target points are given in Reins ego frame [fwd, left] and converted here to TFv6's
        [x_fwd, y_right] = [fwd, -left]. Returned waypoints are in Reins ego frame [fwd, left].
        """
        def _to_tfv6(pt: list[float]) -> torch.Tensor:
            return torch.tensor([[float(pt[0]), -float(pt[1])]], dtype=torch.float32, device=self.device)

        lidar_t, radar_t = self._lidar_and_radar(lidar_npy_b64, radar_npy_b64, remove_ground=remove_ground)
        data = {
            "rgb": self._rgb(bgr),
            "rasterized_lidar": lidar_t,
            "target_point_previous": _to_tfv6(tp_prev),
            "target_point": _to_tfv6(tp_curr),
            "target_point_next": _to_tfv6(tp_next),
            "speed": torch.tensor([float(speed_mps)], dtype=torch.float32, device=self.device),
            "command": _cmd_one_hot(command, self.device),
            "next_command": _cmd_one_hot(next_command, self.device),
            "town": np.array(["Town00"]),
            "radar": radar_t,
        }
        with self.lock:
            pred = self.inf.forward(data)
            members = list(getattr(self.inf, "predictions", []) or [])

        # Ensemble waypoints (pred_route preferred over temporal waypoints, matching LEAD ClosedLoopConfig).
        route_t = pred.pred_route if pred.pred_route is not None else pred.pred_future_waypoints
        waypoints = []
        if route_t is not None:
            pts = route_t[0].detach().float().cpu().numpy()
            waypoints = [[round(float(x), 3), round(-float(y), 3)] for x, y in pts]

        target_speed = float(pred.pred_target_speed_scalar[0, 0].item()) if pred.pred_target_speed_scalar is not None else 0.0
        brake_prob = 0.0
        speed_entropy = 0.0
        if pred.pred_target_speed_distribution is not None:
            probs = pred.pred_target_speed_distribution[0].detach().float().cpu().numpy()
            brake_prob = float(probs[0])
            p_clip = np.clip(probs, 1e-9, 1.0)
            speed_entropy = float(-np.sum(p_clip * np.log(p_clip)))

        # Per-member epistemic uncertainty across the ensemble checkpoints.
        member_speeds: list[float] = []
        member_routes: list[np.ndarray] = []
        brake_thr = float(self.inf.config_open_loop.brake_threshold)
        for m in members:
            if getattr(m, "pred_target_speed_distribution", None) is not None:
                mp = F.softmax(m.pred_target_speed_distribution.float(), dim=-1)
                ms = float(decode_two_hot(mp, self.cfg.target_speed_classes, self.device).reshape(-1)[0].item())
                if float(mp[0, 0].item()) > brake_thr:
                    ms = 0.0
                member_speeds.append(round(ms, 3))
            mr = getattr(m, "pred_route", None)
            if mr is not None:
                member_routes.append(mr[0].detach().float().cpu().numpy())

        speed_std = float(np.std(member_speeds)) if len(member_speeds) >= 2 else 0.0
        speed_spread = float(max(member_speeds) - min(member_speeds)) if len(member_speeds) >= 2 else 0.0
        route_spread_m = 0.0
        if len(member_routes) >= 2:
            # Max pairwise Euclidean disagreement among ensemble members over first 8 checkpoints (~8 m).
            k = min(8, min(r.shape[0] for r in member_routes))
            arr = np.stack([r[:k] for r in member_routes], axis=0)  # (M, k, 2)
            max_d = 0.0
            for i in range(len(member_routes)):
                for j in range(i + 1, len(member_routes)):
                    d = float(np.max(np.linalg.norm(arr[i] - arr[j], axis=-1)))
                    if d > max_d:
                        max_d = d
            route_spread_m = max_d

        boxes = _extract_boxes(pred, score_min)
        bev_hazards = {}
        if pred.pred_bev_semantic is not None:
            lab = pred.pred_bev_semantic[0].argmax(0).to(torch.int8).cpu().numpy()
            bev_hazards = self._bev_hazards(lab)

        return {
            "waypoints": waypoints,
            "target_speed_mps": round(target_speed, 3),
            "brake_prob": round(brake_prob, 3),
            "speed_entropy": round(speed_entropy, 3),
            "member_speeds_mps": member_speeds,
            "speed_std_mps": round(speed_std, 3),
            "speed_spread_mps": round(speed_spread, 3),
            "route_spread_m": round(route_spread_m, 3),
            "boxes": boxes,
            "bev_hazards": bev_hazards,
        }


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
                self._send(200, {
                    "ok": True,
                    "model": "tfv6",
                    "checkpoint": os.path.basename(m.checkpoint.rstrip("/")),
                    "use_lidar": bool(getattr(m, "use_lidar", False)),
                    "use_radar": bool(getattr(m, "use_radar", False)),
                    "num_cameras": int(getattr(getattr(m, "cfg", None), "num_available_cameras", 6)),
                    "classes": sorted(BOX_NAMES.values()),
                    "bev_classes": BEV_NAMES,
                })
            else:
                self._send(404, {"ok": False, "error": "unknown path"})

        def do_POST(self):
            t0 = time.time()
            try:
                if self.path not in ("/scene", "/plan"):
                    return self._send(404, {"ok": False, "error": "unknown path"})
                raw = self._read_body()
                try:
                    body = json.loads(raw)
                except (ValueError, UnicodeDecodeError) as exc:
                    raise _BadRequest(400, f"invalid JSON body: {exc}") from exc
                if not isinstance(body, dict):
                    raise _BadRequest(400, "request body must be a JSON object")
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
                lidar_b64 = body.get("lidar_npy_b64")
                radar_b64 = body.get("radar_npy_b64")
                rm_ground = bool(body.get("remove_ground", True))
                if self.path == "/scene":
                    if lidar_b64 is not None or radar_b64 is not None or not rm_ground:
                        out = m.scene(bgr, score_min,
                                      lidar_npy_b64=lidar_b64, radar_npy_b64=radar_b64, remove_ground=rm_ground)
                    else:
                        out = m.scene(bgr, score_min)
                else:
                    out = m.plan(
                        bgr,
                        speed_mps=float(body.get("speed_mps", 0.0)),
                        tp_prev=list(body.get("target_point_previous") or [0.0, 0.0]),
                        tp_curr=list(body.get("target_point") or [20.0, 0.0]),
                        tp_next=list(body.get("target_point_next") or [40.0, 0.0]),
                        command=body.get("command", 4),
                        next_command=body.get("next_command", 4),
                        score_min=score_min,
                        lidar_npy_b64=lidar_b64,
                        radar_npy_b64=radar_b64,
                        remove_ground=rm_ground,
                    )
                out.update({"ok": True, "ms": round((time.time() - t0) * 1000, 1)})
                self._send(200, out)
            except _BadRequest as e:
                self._send(e.code, {"ok": False, "error": str(e)})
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
    # LEAD runs part of its forward pass on the default "cuda" device, so a model on any GPU but the
    # first fails with "Expected all tensors to be on the same device". Show the process only the
    # requested GPU instead (before CUDA starts), and use it as cuda:0.
    a.device = _resolve_cuda_visible_devices(a.device)
    m = TFv6(a.checkpoint, a.device)
    print(f"[tfv6] serving {a.checkpoint} on {a.host}:{a.port}", flush=True)
    # Single-thread HTTPServer avoids ThreadingHTTPServer's ~1.3s/request per-thread CUDA/Numba init penalty.
    HTTPServer((a.host, a.port), make_handler(m)).serve_forever()


if __name__ == "__main__":
    main()
