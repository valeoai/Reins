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


def crop(frame_dir: str, cam: str, box: Tuple[float, float, float, float], scale: float = 4.0, brighten: float = 1.0,
         out: Optional[str] = None) -> Optional[str]:
    """box = (x0, y0, x1, y1) in pixels of <cam>_full.jpg. brighten > 1 stretches contrast (CLAHE),
    for fog. Returns the PNG path, or None if the clamped box is empty."""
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
