#!/usr/bin/env python3
"""Learned perception as a service, for the driver's scripts: metric depth and instance masks.

    ~/workspace/venv_perception/bin/python reins/perception_server.py --port 8795 --device cuda:0

This is experiment 2 of the privileged ladder: give the driver the same KINDS of arrays the dense
track gives it (reins/gt_dense.py), but estimated from its own cameras by off-the-shelf
models, so a run stays Bench2Drive-eligible. The gap between the two is the price of imperfect
pixels.

Models (both via transformers, loaded once):
  depth    Depth Anything V2, metric, outdoor (trained on Virtual KITTI 2: synthetic driving, which
           is close to CARLA). Output resized to the input image: metres along the optical axis.
  segment  SAM 3 (gated on the Hugging Face hub: needs an approved token in HF_TOKEN) --
           open-vocabulary, honours free-text prompts. Fails fast rather than silently downgrading;
           pass `--segmenter panoptic` explicitly for Mask2Former panoptic on Cityscapes (fixed
           label set: car, truck, bus, person, rider, bicycle, motorcycle, ..., filtered by
           `prompts`). /health says which one is live.

Runs in its OWN interpreter (torch + recent transformers): the daemon's venv must not grow torch.
HTTP + JSON, bodies carry base64 .npy, so the client stays stdlib
+ numpy inside the code tool's confinement. It never reads a path: the client sends image bytes.

POST /depth    {"image_b64"}                -> {"ok", "depth_npy_b64", "shape", "ms"}
POST /segment  {"image_b64", "prompts": []} -> {"ok", "labels_npy_b64", "segments": [...], "ms"}
POST /scene    forwarded to the TransFuser v6 perception service when --tfv6-addr is set
GET  /health                                -> {"ok", "depth_model", "segment_model", "open_vocabulary"}
"""
from __future__ import annotations

import argparse
import contextlib
import base64
import io
import json
import os
import threading
import time
import traceback
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf"
SAM3_MODEL = "facebook/sam3"
PANOPTIC_MODEL = "facebook/mask2former-swin-large-cityscapes-panoptic"
# Cityscapes says "person"; drivers say "pedestrian".
_ALIASES = {"pedestrian": "person", "people": "person", "cyclist": "rider", "bike": "bicycle",
            "motorbike": "motorcycle", "vehicle": "car"}
MAX_BODY_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 4096 * 4096
MAX_PROMPTS = 64
REQUEST_TIMEOUT_S = 60.0


class _BadRequest(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def _npy_b64(a: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode()


def _decode_image(b64: str) -> np.ndarray:
    try:
        raw = base64.b64decode("".join(b64.split()), validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"invalid base64 image_b64: {exc}") from exc
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("could not decode the image")
    h, w = img.shape[:2]
    if h * w > MAX_IMAGE_PIXELS:
        raise ValueError(f"image too large ({w}x{h} > {MAX_IMAGE_PIXELS} pixels)")
    return img[..., ::-1].copy()   # RGB


VEHICLE_PROMPTS = ["car", "truck", "bus", "pedestrian", "bicycle", "motorcycle"]


class Models:
    """Legacy backend: Depth Anything V2 (metric outdoor) + SAM 3 via transformers or Mask2Former."""

    def __init__(self, device: str, segmenter: str) -> None:
        self.depth_model_name = DEPTH_MODEL
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        self.device = device
        self.lock = threading.Lock()
        self.depth_proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
        self.depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).to(device).eval()
        self.segment_model_name = None
        self.open_vocab = False
        if segmenter in ("auto", "sam3"):
            try:
                from transformers import Sam3Model, Sam3Processor
                self.sam_proc = Sam3Processor.from_pretrained(SAM3_MODEL)
                self.sam = Sam3Model.from_pretrained(SAM3_MODEL).to(device).eval()
                self.segment_model_name, self.open_vocab = SAM3_MODEL, True
            except Exception as e:
                raise RuntimeError(
                    f"SAM 3 ({SAM3_MODEL}) failed to load ({type(e).__name__}: {e}). "
                    f"Refusing to silently downgrade to fixed-vocabulary {PANOPTIC_MODEL}; "
                    f"pass --segmenter panoptic explicitly if you want Mask2Former."
                ) from e
        if self.segment_model_name is None:
            from transformers import AutoImageProcessor as P, Mask2FormerForUniversalSegmentation
            self.pan_proc = P.from_pretrained(PANOPTIC_MODEL)
            self.pan = Mask2FormerForUniversalSegmentation.from_pretrained(PANOPTIC_MODEL).to(device).eval()
            self.segment_model_name = PANOPTIC_MODEL

    @torch.inference_mode()
    def depth(self, rgb: np.ndarray, f_px: Optional[float] = None) -> np.ndarray:
        with self.lock:
            inputs = self.depth_proc(images=rgb, return_tensors="pt").to(self.device)
            pred = self.depth_model(**inputs).predicted_depth          # 1 x h x w, metres
            pred = torch.nn.functional.interpolate(pred[:, None], size=rgb.shape[:2], mode="bicubic",
                                                   align_corners=False)[0, 0]
        return pred.clamp(min=0.0, max=1000.0).float().cpu().numpy()

    @torch.inference_mode()
    def segment(self, rgb: np.ndarray, prompts: List[str]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        h, w = rgb.shape[:2]
        labels = np.zeros((h, w), dtype=np.int32)
        segs: List[Dict[str, Any]] = []
        with self.lock:
            if self.open_vocab:
                for prompt in prompts or VEHICLE_PROMPTS:
                    inputs = self.sam_proc(images=rgb, text=prompt, return_tensors="pt").to(self.device)
                    out = self.sam(**inputs)
                    res = self.sam_proc.post_process_instance_segmentation(
                        out, threshold=0.5, mask_threshold=0.5, target_sizes=[(h, w)])[0]
                    scores = res["scores"]
                    order = torch.argsort(scores, descending=True).tolist()
                    for i in order:
                        m = res["masks"][i].cpu().numpy().astype(bool)
                        m = m & (labels == 0)
                        if not m.any():
                            continue
                        sid = len(segs) + 1
                        labels[m] = sid
                        segs.append(self._seg(sid, prompt, float(scores[i]), m))
            else:
                inputs = self.pan_proc(images=rgb, return_tensors="pt").to(self.device)
                out = self.pan(**inputs)
                res = self.pan_proc.post_process_panoptic_segmentation(out, target_sizes=[(h, w)],
                                                                       label_ids_to_fuse=set())[0]
                seg_map = res["segmentation"].cpu().numpy()
                wanted = {_ALIASES.get(p.lower(), p.lower()) for p in prompts}
                id2label = self.pan.config.id2label
                for info in res["segments_info"]:
                    name = id2label[info["label_id"]]
                    if wanted and name not in wanted:
                        continue
                    m = (seg_map == info["id"]) & (labels == 0)
                    if not m.any():
                        continue
                    sid = len(segs) + 1
                    labels[m] = sid
                    segs.append(self._seg(sid, name, float(info.get("score", 1.0)), m))
        return labels, segs

    @staticmethod
    def _seg(sid: int, label: str, score: float, m: np.ndarray) -> Dict[str, Any]:
        ys, xs = np.nonzero(m)
        return {"id": sid, "label": label, "score": round(score, 3), "area": int(m.sum()),
                "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]}


class StrongModels:
    """Strong backend: Apple Depth Pro 2 (metric depth, sharp edges) + Meta SAM 3 (open-vocabulary
    instance masks), each from its own package (third_party/ml-depth-pro-2, third_party/sam3; see
    scripts/setup_perception2.sh). Needs Python >= 3.12, so it runs from ~/workspace/venv_perception2.
    SAM 3 weights are gated on the Hugging Face hub: the token in ~/.cache/huggingface/token must have
    access to facebook/sam3. Depth Pro 2 weights are for research use only (its LICENSE_MODEL).

    Depth takes the camera's focal length in pixels when the caller knows it (every CARLA camera
    does: frames/cameras.json); otherwise Depth Pro 2 estimates it from the image.
    """

    def __init__(self, device: str, depth_preset: str = "depthpro2-h", sam_threshold: float = 0.5,
                 segment_device: Optional[str] = None) -> None:
        from depth_pro_2 import create_model_and_transforms
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model
        self.device = device
        self.lock = threading.Lock()
        self.dp, self.dp_transform = create_model_and_transforms(depth_preset, device=device)
        self.dp.eval()
        # SAM 3 may sit on its own GPU: both models need ~11 GB together without Flash Attention (pre-Ampere)
        sd = self.segment_device = segment_device or device
        # SAM 3 precomputes caches on the default "cuda" device while building, and creates more per call:
        # make its own GPU the default for both (segment() does the same)
        with self._sam_device():
            self.sam = build_sam3_image_model(device="cpu").to(sd).eval()   # its builder moves only for device == "cuda"
            self.sam_proc = Sam3Processor(self.sam, device=sd, confidence_threshold=sam_threshold)
        self.depth_model_name = f"apple/{depth_preset}"
        self.segment_model_name = "facebook/sam3"
        self.open_vocab = True

    def _sam_device(self):
        sd = self.segment_device
        return torch.cuda.device(sd) if sd.startswith("cuda") else contextlib.nullcontext()

    def _sam_autocast(self):
        if not self.segment_device.startswith("cuda") or not torch.cuda.is_available():
            return contextlib.nullcontext()
        with self._sam_device():
            bf16 = getattr(torch.cuda, "is_bf16_supported", lambda: False)()
        return torch.autocast("cuda", dtype=torch.bfloat16 if bf16 else torch.float16)

    @torch.inference_mode()
    def depth(self, rgb: np.ndarray, f_px: Optional[float] = None) -> np.ndarray:
        with self.lock:
            pred = self.dp.infer(self.dp_transform(rgb), f_px=f_px)
            d = pred["depth"].float()
        return torch.nan_to_num(d, posinf=1000.0).clamp(0, 1000.0).cpu().numpy()

    @torch.inference_mode()
    def segment(self, rgb: np.ndarray, prompts: List[str]) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        from PIL import Image
        h, w = rgb.shape[:2]
        labels = np.zeros((h, w), dtype=np.int32)
        segs: List[Dict[str, Any]] = []
        with self.lock, self._sam_device():
            with self._sam_autocast():
                state = self.sam_proc.set_image(Image.fromarray(rgb))   # encode once, prompt many times
                for prompt in prompts or VEHICLE_PROMPTS:
                    self.sam_proc.reset_all_prompts(state)
                    out = self.sam_proc.set_text_prompt(prompt=prompt, state=state)
                    order = torch.argsort(out["scores"], descending=True)
                    for i in order.tolist():
                        m = out["masks"][i, 0].cpu().numpy().astype(bool)
                        m &= labels == 0                       # higher-scoring masks keep shared pixels
                        if m.sum() < 8:
                            continue
                        sid = len(segs) + 1
                        labels[m] = sid
                        segs.append(Models._seg(sid, prompt, float(out["scores"][i]), m))
        return labels, segs


def _probe_scene_health(addr: str, timeout: float = 2.0) -> Tuple[bool, Optional[str]]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://{addr}/health", timeout=timeout) as r:
            if r.status != 200:
                return False, None
            data = json.loads(r.read())
            if not isinstance(data, dict) or not data.get("ok"):
                return False, None
            model = data.get("model")
            return True, (str(model) if model is not None else None)
    except Exception:
        return False, None


def make_handler(models, tfv6_addr: Optional[str] = None):
    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            self.request.settimeout(REQUEST_TIMEOUT_S)
            super().setup()

        def log_message(self, fmt, *args):
            pass

        def _tfv6_addr(self) -> str:
            return TFV6_ADDR if tfv6_addr is None else tfv6_addr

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

        def _send(self, code: int, body: Dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                addr = self._tfv6_addr()
                scene_configured = bool(addr)
                payload: Dict[str, Any] = {
                    "ok": True,
                    "depth_model": models.depth_model_name,
                    "segment_model": models.segment_model_name,
                    "open_vocabulary": models.open_vocab,
                    "scene_configured": scene_configured,
                }
                if scene_configured:
                    scene_ok, scene_model = _probe_scene_health(addr)
                    payload["scene_ok"] = scene_ok
                    payload["scene_model"] = scene_model
                self._send(200, payload)
            elif self.path == "/tfv6_health":
                addr = self._tfv6_addr()
                if not addr:
                    return self._send(404, {"ok": False, "error": "no TransFuser service in this session"})
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(f"http://{addr}/health", timeout=10) as r:
                        self._send(200, json.loads(r.read()))
                except Exception as e:
                    self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            else:
                self._send(404, {"ok": False, "error": "unknown path"})

        def do_POST(self):
            t0 = time.time()
            if self.path in ("/scene", "/plan"):
                # TransFuser v6 perception/planning (reins/tfv6_server.py), forwarded so the
                # session talks to one perception address.
                return self._forward_tfv6(self.path, t0)
            if self.path not in ("/depth", "/segment"):
                return self._send(404, {"ok": False, "error": "unknown path"})
            try:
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
                    rgb = _decode_image(img_b64)
                except ValueError as exc:
                    raise _BadRequest(400, str(exc)) from exc
                if self.path == "/depth":
                    raw_f = body.get("f_px")
                    f_px = None
                    if raw_f is not None:
                        try:
                            f_px = float(raw_f)
                        except (TypeError, ValueError) as exc:
                            raise _BadRequest(400, "f_px must be a finite positive number") from exc
                        if not np.isfinite(f_px) or f_px <= 0.0:
                            raise _BadRequest(400, "f_px must be a finite positive number")
                    d = models.depth(rgb, f_px=f_px)
                    self._send(200, {"ok": True, "depth_npy_b64": _npy_b64(d.astype(np.float16)), "shape": list(d.shape),
                                     "ms": round((time.time() - t0) * 1000, 1)})
                else:
                    raw_prompts = body.get("prompts") or []
                    if not isinstance(raw_prompts, list) or not all(isinstance(p, str) for p in raw_prompts):
                        raise _BadRequest(400, "prompts must be a list of strings")
                    if len(raw_prompts) > MAX_PROMPTS:
                        raise _BadRequest(400, f"too many prompts ({len(raw_prompts)} > {MAX_PROMPTS})")
                    labels, segs = models.segment(rgb, raw_prompts)
                    self._send(200, {"ok": True, "labels_npy_b64": _npy_b64(labels.astype(np.int16)), "segments": segs,
                                     "ms": round((time.time() - t0) * 1000, 1)})
            except _BadRequest as e:
                self._send(e.code, {"ok": False, "error": str(e)})
            except Exception as e:
                if hasattr(torch, "cuda") and getattr(torch.cuda, "is_available", lambda: False)():
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc(limit=3)})
        def _forward_tfv6(self, path: str, t0: float) -> None:
            addr = self._tfv6_addr()
            if not addr:
                return self._send(404, {"ok": False, "error": "no TransFuser scene service in this session"})
            try:
                raw = self._read_body()
            except _BadRequest as e:
                return self._send(e.code, {"ok": False, "error": str(e)})
            try:
                req = urllib.request.Request(f"http://{addr}{path}", data=raw, headers={"Content-Type": "application/json"})
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                with opener.open(req, timeout=120) as r:
                    out = json.loads(r.read())
                self._send(200 if out.get("ok") else 500, out)
            except urllib.error.HTTPError as e:      # the scene service's own error, not just "HTTP Error 500"
                try:
                    self._send(e.code, json.loads(e.read()))
                except ValueError:
                    self._send(502, {"ok": False, "error": f"scene service: {e}"})
            except (urllib.error.URLError, OSError, TimeoutError) as e:
                self._send(502, {"ok": False, "error": f"scene service unreachable: {type(e).__name__}: {e}"})
            except Exception as e:
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
    return Handler


TFV6_ADDR = ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8795)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--segment-device", default="", help="strong backend only: SAM 3's device (default: --device)")
    ap.add_argument("--backend", default="legacy", choices=["legacy", "strong"],
                    help="legacy = Depth Anything V2 + Mask2Former/SAM 3 (transformers); strong = Depth Pro 2 + SAM 3")
    ap.add_argument("--segmenter", default="auto", choices=["auto", "sam3", "panoptic"],
                    help="legacy backend only: auto/sam3 require SAM 3 (no silent downgrade); pass panoptic for Mask2Former")
    ap.add_argument("--depth-preset", default="depthpro2-h", help="strong backend only: depthpro2-{s,b,l,h}")
    ap.add_argument("--tfv6-addr", default="", help="host:port of reins/tfv6_server.py; enables POST /scene")
    a = ap.parse_args()
    global TFV6_ADDR
    TFV6_ADDR = a.tfv6_addr
    models = StrongModels(a.device, a.depth_preset, segment_device=a.segment_device or None) if a.backend == "strong" else Models(a.device, a.segmenter)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(models))
    print(f"[perception] serving on {a.host}:{a.port} depth={models.depth_model_name} segment={models.segment_model_name}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
