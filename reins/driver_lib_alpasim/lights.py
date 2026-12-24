"""Traffic lights ahead: where they are and which lamp is lit. For AlpaSim scenes.

    from lib import lights
    found = lights.scan(frame_dir)            # ~2 s
    print(lights.describe(found))
    sheet = lights.sheet(frame_dir, found)    # one PNG with every light enlarged: look before you trust a colour

Each light: state (red / amber / green / unknown), state_conf (0 to 1), fwd / left / up (m, from Depth
Pro 2: rough beyond ~40 m), bearing_deg (+ = to your left), score (SAM 3), cam, bbox, lamp_px (size of
the lit area: under ~12 px the colour is a guess).

How: SAM 3 finds "traffic light" in two sharp front views (CAM_TELE, 28 degrees wide, for far lights;
CAM_LIGHTS, 90 degrees wide and tilted up, for near ones), and the colour is read from the lit lamp:
a compact, bright, coloured spot with darker housing around it.

At night SAM 3 misses lit lamps when asked for "traffic light" alone, so it is also asked for red and
green lights, and the colour is read from the lamp's glow. Those entries say night: True and can be
something else that glows (a sign, a distant tail light uphill): look at the sheet.

It does NOT know which light is yours. Pedestrian, tram, bicycle and cross-street lights come back too.
`unknown` is usually a light seen from behind or from the side, or one that is off. Decide from the
sheet, the bearing and your lane.
"""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional

import cv2
import numpy as np

try:
    from . import camera as _camera
    from . import objects as _objects
except ImportError:
    from reins.driver_lib import camera as _camera
    from reins.driver_lib import objects as _objects

CAMS = ("CAM_TELE", "CAM_LIGHTS")
PROMPTS = ("traffic light",)
NIGHT_PROMPTS = ("traffic light", "red traffic light", "green traffic light", "red light", "green light")
NIGHT_V = 75.0                           # median brightness of the upper half of CAM_LIGHTS under this: night
MAX_GLOW_PX, MIN_GLOW_ELEV_DEG = 40, 2.0  # a "red / green light" bigger or lower than this is a sign or a tail light
MIN_UP_M, MAX_UP_M = 1.6, 12.0          # below: tail lights and reflections. Above: not a traffic light, but
FAR_M, MAX_ELEV_DEG = 40.0, 12.0         # far depths run long, at night above all: past FAR_M use the angle instead
# OpenCV hue (0-180). "Green" lamps are blue-green, so the band runs well past pure green (60).
HUES = {"red": ((0, 10), (165, 180)), "amber": ((11, 36),), "green": ((37, 105),)}


def lamp_state(bgr: np.ndarray, mask: np.ndarray) -> Dict:
    """The lit lamp in one light: {"state", "state_conf", "lamp_px"}. mask: the light's pixels.

    A lit lamp is one compact, bright, coloured spot with darker housing around it. Colour alone is not
    enough: leaves, brick and sky show through a light seen from the side."""
    none = {"state": "unknown", "state_conf": 0.0, "lamp_px": 0}
    if mask.sum() < 6:
        return none
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    housing = float(np.median(v[mask]))
    cols = np.nonzero(mask.any(axis=0))[0]
    left, width = float(cols[0]), float(cols[-1] - cols[0] + 1)
    lit = mask & (v > max(90.0, housing + 45.0)) & (sat > 85)
    best = None
    for name, bands in HUES.items():
        sel = np.zeros_like(lit)
        for lo, hi in bands:
            sel |= lit & (h >= lo) & (h <= hi)
        n, comp, stats, _ = cv2.connectedComponentsWithStats(sel.astype(np.uint8), connectivity=8)
        for k in range(1, n):
            x, y, w, t, area = stats[k]
            if area < 2 or not 0.4 <= w / t <= 2.5 or area / (w * t) < 0.45 or area > 0.5 * mask.sum():
                continue
            # many lights have a yellow frame: an amber lamp is round and sits in the middle of the light
            if name == "amber" and not (0.6 <= w / t <= 1.6 and 0.25 <= (x + w / 2.0 - left) / width <= 0.75):
                continue
            spot = comp == k
            ring = cv2.dilate(spot.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=max(2, int(0.4 * max(w, t))))
            ring = (ring > 0) & ~cv2.dilate(spot.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            ring_in = ring & mask
            if ring_in.sum() >= 4:
                ring = ring_in
            if ring.sum() < 4:
                continue
            level = float(np.median(v[spot]))
            contrast = 1.0 - float(np.median(v[ring])) / level            # 0: no darker around it, 1: black around it
            dark_side = float(np.mean(v[ring] < 0.75 * level))            # share of the surroundings that is darker
            if contrast < 0.3 or dark_side < 0.7:
                continue
            strength = area * level * float(np.median(sat[spot])) / 255.0
            if best is None or strength > best[0]:
                best = (strength, name, int(area), min(1.0, contrast / 0.5) * dark_side)
    if best is None:
        return none
    _, name, area, quality = best
    return {"state": name, "state_conf": round(quality * min(1.0, area / 12.0), 2), "lamp_px": area}


def glow_state(bgr: np.ndarray) -> Dict:
    """The colour of a lamp at night, from its bounding box: a blown-out core keeps a tint of it."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0].astype(int), hsv[..., 1].astype(float), hsv[..., 2].astype(float)
    # the brightest part alone votes: around it the haze can have another light's colour
    bright = max(float(np.percentile(v, 80)), 0.5 * (float(v.max()) + float(np.median(v))))
    core = (v >= bright) & (sat > 25)
    if v.max() < 170 or core.sum() < 4:
        return {"state": "unknown", "state_conf": 0.0, "lamp_px": 0}
    votes = {name: sum(float(sat[core & (h >= lo) & (h <= hi)].sum()) for lo, hi in bands) for name, bands in HUES.items()}
    name = max(votes, key=lambda k: votes[k])
    share = votes[name] / float(sat[core].sum())
    if share < 0.6:
        return {"state": "unknown", "state_conf": 0.0, "lamp_px": int(core.sum())}
    return {"state": name, "state_conf": round(0.8 * share * min(1.0, core.sum() / 12.0), 2), "lamp_px": int(core.sum())}


def scan(frame_dir: str, min_score: float = 0.5) -> List[Dict]:
    """Traffic lights ahead, nearest first."""
    pc, cams, out = _objects._client(), _camera.load(frame_dir), []
    sky = cv2.imread(os.path.join(frame_dir, "CAM_LIGHTS_full.jpg"))
    night = False
    if sky is not None:
        # Use HSV Value max(B,G,R) so sunny blue sky (low grayscale luma ~55) is never misread as night.
        v_img = sky.max(axis=2) if sky.ndim == 3 else sky
        upper = v_img[: v_img.shape[0] // 2]
        valid = upper[upper > 0]
        night = bool(valid.size == 0 or float(np.median(valid)) < NIGHT_V)
    for name in CAMS:
        cam = cams.get(name)
        if cam is None or not os.path.exists(cam.image_path(frame_dir)):
            raise RuntimeError(f"no {name} image in {frame_dir}: lights.scan needs an AlpaSim session's percept")
        path = cam.image_path(frame_dir)
        labels, segs = pc.segment(path, prompts=list(NIGHT_PROMPTS if night else PROMPTS))
        segs = [s for s in segs if s["score"] >= min_score]
        if not segs:
            continue
        img, depth = cv2.imread(path), pc.depth(path, f_px=cam.fx)
        if img is None:
            raise RuntimeError(f"could not read {path}")
        ih, iw = img.shape[:2]
        for s in segs:
            m = labels == s["id"]
            v, u = np.nonzero(m)
            z = depth[v, u]
            good = np.isfinite(z) & (z > 1.0) & (z < 250)
            if good.sum() < 4:
                continue
            fwd, left, up = (float(x) for x in np.median(cam.point_at_depth(u[good], v[good], z[good]), axis=0))
            x0, y0, x1, y1 = (int(b) for b in s["bbox"])
            if x1 < 0 or y1 < 0 or x0 >= iw or y0 >= ih or x1 < x0 or y1 < y0:
                continue
            x0, x1 = max(0, min(x0, iw - 1)), max(0, min(x1, iw - 1))
            y0, y1 = max(0, min(y0, ih - 1)), max(0, min(y1, ih - 1))
            box = (slice(y0, y1 + 1), slice(x0, x1 + 1))
            # the lamp glows past its mask's edge and masks leave it out when it is bright: fill the mask
            filled = cv2.morphologyEx(m[box].astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
            ray = cam.rays(np.array([(x0 + x1) / 2.0]), np.array([(y0 + y1) / 2.0]))[0]
            elevation = math.degrees(math.atan2(ray[2], math.hypot(ray[0], ray[1])))
            if up < MIN_UP_M or (up > MAX_UP_M if fwd < FAR_M else elevation > MAX_ELEV_DEG):
                continue
            lamp = lamp_state(img[box], filled)
            if night and lamp["state"] == "unknown":
                lamp = glow_state(img[box])
            if s["label"] in ("red light", "green light") and (
                    max(x1 - x0, y1 - y0) > MAX_GLOW_PX or elevation < MIN_GLOW_ELEV_DEG
                    or not 0.6 <= (x1 - x0 + 1) / (y1 - y0 + 1) <= 1.6 or m[box].sum() < 0.55 * m[box].size    # not round
                    or not s["label"].startswith(lamp["state"])):
                continue
            out.append({**lamp, "night": night, "fwd": round(fwd, 1), "left": round(left, 1), "up": round(up, 1),
                        "bearing_deg": round(math.degrees(math.atan2(ray[1], ray[0])), 1),
                        "elevation_deg": round(elevation, 1),
                        "score": s["score"], "cam": name, "bbox": [x0, y0, x1, y1]})
    return _merge(out)


def _merge(found: List[Dict]) -> List[Dict]:
    """One entry per light: deduplicate overlapping detections within a view and across views,
    preferring the telephoto camera (more pixels), then known lamp state and higher score."""
    def _rank(o: Dict):
        return (0 if o["cam"] == CAMS[0] else 1, 0 if o.get("state") != "unknown" else 1, -float(o.get("score", 0.0)))

    kept: List[Dict] = []
    for o in sorted(found, key=_rank):
        if any(abs(o["bearing_deg"] - k["bearing_deg"]) < 2.0
               and abs(o["elevation_deg"] - k["elevation_deg"]) < 2.5 for k in kept):
            continue
        kept.append(o)
    kept.sort(key=lambda o: math.hypot(o["fwd"], o["left"]))
    return kept


def describe(found: List[Dict]) -> str:
    if not found:
        return "no traffic lights found: not proof that there are none, look at CAM_TELE_full.jpg near a junction"
    night = ", night: glowing signs can slip in" if found[0]["night"] else ""
    rows = [f"{len(found)} traffic lights (nearest first; none is marked as yours{night}):"]
    for i, o in enumerate(found):
        sure = "" if o["state"] == "unknown" else f" ({o['state_conf']:.2f}{', tiny: look' if o['lamp_px'] < 12 else ''})"
        rows.append(f"  [{i}] {o['state']}{sure}  ~{o['fwd']:.0f} m ahead, {o['left']:+.0f} m left, {o['up']:.0f} m up, "
                    f"bearing {o['bearing_deg']:+.0f} deg  {o['cam']}")
    return "\n".join(rows)


def sheet(frame_dir: str, found: List[Dict], out: Optional[str] = None, tile: int = 180) -> Optional[str]:
    """Up to 12 nearest lights enlarged side by side, numbered as in describe(). None when there are none."""
    if not found:
        return None
    tiles, images = [], {}
    for i, o in enumerate(found[:12]):
        cam = o["cam"]
        if cam not in images:
            images[cam] = cv2.imread(os.path.join(frame_dir, f"{cam}_full.jpg"))
        img = images[cam]
        if img is None:
            continue
        ih, iw = img.shape[:2]
        x0, y0, x1, y1 = (int(b) for b in o["bbox"])
        if x1 < 0 or y1 < 0 or x0 >= iw or y0 >= ih or x1 < x0 or y1 < y0:
            continue
        x0, x1 = max(0, min(x0, iw - 1)), max(0, min(x1, iw - 1))
        y0, y1 = max(0, min(y0, ih - 1)), max(0, min(y1, ih - 1))
        r = max(1, int(max(x1 - x0, y1 - y0) * 0.9) + 6)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        c = cv2.copyMakeBorder(img, r, r, r, r, cv2.BORDER_CONSTANT)[cy:cy + 2 * r, cx:cx + 2 * r]
        c = cv2.resize(c, (tile, tile), interpolation=cv2.INTER_CUBIC)
        c = cv2.copyMakeBorder(c, 22, 0, 0, 4, cv2.BORDER_CONSTANT)
        cv2.putText(c, f"[{i}] {o['state']} {o['fwd']:.0f}m", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(c)
    if not tiles:
        return None
    while len(tiles) % 6 and len(tiles) > 6:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]
    path = out or os.path.join(os.environ.get("CARLA_PROBE_CODE_DIR") or os.getcwd(), "lights.png")
    cv2.imwrite(path, np.vstack(rows))
    return path
