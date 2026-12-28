"""Zoom into part of a camera image, optionally brightened (fog, dusk), and save it for viewing.

    from lib import zoom
    path = zoom.crop(frame_dir, "CAM_FRONT", (600, 200, 760, 290), scale=4, brighten=2.5)
    path = zoom.around(frame_dir, "CAM_FRONT", fwd=25, left=-3.5, size_m=6)   # a box around a ground point

Then read the PNG it returns. Upscaling adds no detail; it makes what is there easier to see.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]
import numpy as np

from . import camera as _camera


def _out(name: str) -> str:
    d = os.environ.get("CARLA_PROBE_CODE_DIR") or os.getcwd()
    return os.path.join(d, name)


_GAMMA_22_LUT = np.array([round(255.0 * (i / 255.0) ** (1.0 / 2.2)) for i in range(256)], dtype=np.uint8)


def _auto_lift_shadow(c: np.ndarray) -> np.ndarray:
    """Auto-lift dark or deep-shadowed crops via luminance-only YCrCb CLAHE without washing out highlights."""
    if c is None or c.size == 0 or c.ndim != 3 or c.shape[2] != 3:
        return c
    h, w = c.shape[:2]
    step = 4 if min(h, w) >= 240 else 1
    v = c[::step, ::step].max(axis=2)
    valid = v[v > 5]
    if valid.size < 32:
        return c
    med = float(np.median(valid))
    is_dark = med < 55.0
    is_hdr_shadow = (
        not is_dark
        and float(np.percentile(valid, 90)) >= 130.0
        and float((valid < 45).mean()) >= 0.12
        and float(np.percentile(valid, 15)) < 40.0
    )
    if not (is_dark or is_hdr_shadow):
        return c
    ycrcb = cv2.cvtColor(c, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[..., 0]
    tile = (4, 4) if min(h, w) < 240 else (8, 8)
    y_gamma = _GAMMA_22_LUT[y_ch]
    y_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=tile).apply(y_gamma)
    y_lifted = cv2.addWeighted(y_gamma, 0.5, y_clahe, 0.5, 0)
    if is_dark:
        ycrcb[..., 0] = np.maximum(y_ch, y_lifted)
    else:
        small = cv2.resize(y_ch, (max(4, w // 4), max(4, h // 4)), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (7, 7), 0)
        y_blur = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
        diff = np.maximum(0, y_lifted.astype(np.int16) - y_ch.astype(np.int16))
        w_q = np.clip((115 - y_blur.astype(np.int16)) * 256 // 80, 0, 256)
        ycrcb[..., 0] = np.clip(y_ch.astype(np.int16) + ((diff * w_q) >> 8), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def crop(frame_dir: str, cam: str, box: Tuple[float, float, float, float], scale: float = 4.0, brighten: float = 1.0,
         out: Optional[str] = None) -> Optional[str]:
    """box = (x0, y0, x1, y1) in pixels of <cam>_full.jpg. brighten > 1 stretches contrast (CLAHE),
    for fog; brighten == 1.0 auto-lifts dark or underpass-shadowed crops; brighten < 1.0 disables
    brightening. Returns the PNG path, or None if the clamped box is empty."""
    if cv2 is None:
        raise ImportError("opencv-python (cv2) is required for zoom.crop()")
    if scale <= 0:
        raise ValueError(f"scale must be positive (got {scale!r})")
    img_path = os.path.join(frame_dir, f"{cam}_full.jpg")
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    h, w = img.shape[:2]
    x0, y0, x1, y1 = max(0, int(box[0])), max(0, int(box[1])), min(w, int(box[2])), min(h, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return None
    c = img[y0:y1, x0:x1]
    if brighten is not None and brighten > 1.0:
        lab = cv2.cvtColor(c, cv2.COLOR_BGR2LAB)
        lab[..., 0] = cv2.createCLAHE(clipLimit=1.5 * brighten, tileGridSize=(4, 4)).apply(lab[..., 0])
        c = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    elif brighten == 1.0:
        c = _auto_lift_shadow(c)
    c = cv2.resize(c, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    path = out or _out(f"zoom_{cam}.png")
    cv2.imwrite(path, c)
    return path


def around(frame_dir: str, cam: str, fwd: float, left: float, size_m: float = 6.0, height_m: float = 3.0,
           **kw) -> Optional[str]:
    """Crop a box size_m wide and height_m tall standing on the ground at (fwd, left) in the ego frame.
    None when that point is not in this camera's view."""
    c = _camera.load(frame_dir)[cam]
    half = size_m / 2.0
    pts3d = np.array([
        [fwd + df, left + dl, up]
        for df in (-half, half)
        for dl in (-half, half)
        for up in (0.0, height_m)
    ], dtype=float)
    proj = c.to_pixels(pts3d)
    corners = proj[proj[:, 2] > 0.1, :2]
    if len(corners) < 2:
        return None
    x0, y0 = corners.min(axis=0)
    x1, y1 = corners.max(axis=0)
    if x1 <= 0 or y1 <= 0 or x0 >= c.width or y0 >= c.height:
        return None
    return crop(frame_dir, cam, (x0 - 8, y0 - 8, x1 + 8, y1 + 8), **kw)
