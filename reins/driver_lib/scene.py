"""The scene as TransFuser v6 sees it: road users as boxes, and a bird's-eye map of road, lane
markings and traffic-light states. Available only when the session runs the TransFuser service
(the prompt says so; otherwise every call raises with that message).

    from lib import scene
    s = scene.read(frame_dir)                 # ~1.5 s
    print(scene.describe(s))
    s["objects"]      # boxes, nearest first
    s["lanes"]        # same format as lanes.markings(): lines, centre_left, width, heading_deg
    s["lights"]       # traffic-light cells ahead: state, nearest fwd/left
    scene.is_road(s, fwd, left)               # True / False from the map
    png = scene.render(s)                     # a picture of the map and the boxes, to look at

TransFuser v6 is a driving network trained on CARLA; only its perception outputs are used here. It
looks through its own ring of six cameras (TFV6_1 ... TFV6_6, also yours to view). The map covers
32 m behind to 64 m ahead and 40 m to each side, at 0.25 m.

Each object: class (vehicle, walker, biker, parking = a parked vehicle, special = an emergency
vehicle, obstacle = cones / barriers / debris, traffic_light, stop_sign), fwd / left (box centre),
yaw_rel_deg (+ = turned left, about 180 = oncoming), length_m / width_m, near_fwd / near_left (the
box corner or edge point nearest you), speed_mps (rough), braking, score.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import urllib.error
import urllib.request
from typing import Dict, List, Optional, Tuple

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]
import numpy as np

from . import lanes as _lanes

MIN_FWD, MAX_FWD, MIN_RIGHT, MAX_RIGHT, PX_PER_M = -32.0, 64.0, -40.0, 40.0, 4.0
LIGHT_STATES = {"traffic_green": "green", "traffic_red_normal": "red", "traffic_red_not_normal": "red"}
MIN_LIGHT_CELLS = 2  # filter single-cell noise blips in the BEV traffic-light mask


def _npy_b64(a: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, a, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode()


def _post(frame_dir: str, score_min: float, lidar: Optional[Dict] = None) -> Dict:
    addr = os.environ.get("CARLA_PROBE_PERCEPTION_ADDR", "")
    if not addr:
        raise RuntimeError("no perception service in this session")
    path = os.path.join(frame_dir, "TFV6_rgb.jpg")
    if not os.path.exists(path):
        raise RuntimeError("this session has no TransFuser camera ring (no TFV6_rgb.jpg in the frame)")
    with open(path, "rb") as f:
        fields = {"image_b64": base64.b64encode(f.read()).decode(), "score_min": score_min}
    if lidar is not None:                                  # map-first LiDAR sessions (the daemon's map_builder only)
        fields["lidar"] = lidar
    else:
        lidar_path = os.path.join(frame_dir, "TFV6_lidar.npz")
        if os.path.exists(lidar_path):
            with np.load(lidar_path, allow_pickle=False) as z:
                if "lidar" in z:
                    fields["lidar_npy_b64"] = _npy_b64(z["lidar"])
                if "radar" in z:
                    fields["radar_npy_b64"] = _npy_b64(z["radar"])
    body = json.dumps(fields).encode()
    req = urllib.request.Request(f"http://{addr}/scene", data=body, headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=120) as r:
            raw = r.read()
        try:
            out = json.loads(raw)
        except ValueError:
            snippet = raw.decode("utf-8", errors="replace").strip()[:200]
            raise RuntimeError(f"scene service returned non-JSON response: {snippet}") from None
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            out = json.loads(raw)
        except ValueError:
            snippet = raw.decode("utf-8", errors="replace").strip()[:200]
            raise RuntimeError(f"scene service HTTP {e.code}: {snippet or e.reason}") from None
    if not isinstance(out, dict) or not out.get("ok"):
        err = out.get("error") if isinstance(out, dict) else out
        raise RuntimeError(f"scene service: {err}")
    return out


def _cell(fwd, left):
    """Map cell (row, col) of ego points. Rows run to the right, columns forward."""
    r = ((-np.asarray(left, float)) - MIN_RIGHT) * PX_PER_M
    c = (np.asarray(fwd, float) - MIN_FWD) * PX_PER_M
    return np.floor(r).astype(int), np.floor(c).astype(int)


def _nearest_point(o: Dict):
    c, s = math.cos(math.radians(o["yaw_rel_deg"])), math.sin(math.radians(o["yaw_rel_deg"]))
    rx, ry = -o["fwd"], -o["left"]
    bx, by = c * rx + s * ry, -s * rx + c * ry
    bx = max(-o["length_m"] / 2, min(o["length_m"] / 2, bx)); by = max(-o["width_m"] / 2, min(o["width_m"] / 2, by))
    return round(o["fwd"] + c * bx - s * by, 2), round(o["left"] + s * bx + c * by, 2)


def _light_clusters(mask: np.ndarray, min_cells: int = MIN_LIGHT_CELLS) -> List[Tuple[np.ndarray, int]]:
    """Connected components of an ahead traffic-light boolean mask, filtering tiny noise blobs."""
    if not mask.any():
        return []
    if cv2 is None:
        raise ImportError("opencv-python (cv2) is required for traffic-light clustering")
    n_comp, comp_labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    clusters: List[Tuple[np.ndarray, int]] = []
    for cid in range(1, n_comp):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_cells:
            continue
        clusters.append((np.argwhere(comp_labels == cid), area))
    return clusters


def read(frame_dir: str, score_min: float = 0.3, lidar: Optional[Dict] = None) -> Dict:
    out = _post(frame_dir, score_min) if lidar is None else _post(frame_dir, score_min, lidar)
    objs = []
    for o in out.get("boxes") or []:
        if o["length_m"] < 0.2 or o["width_m"] < 0.2:          # degenerate placeholders
            continue
        o["near_fwd"], o["near_left"] = _nearest_point(o)
        objs.append(o)
    objs.sort(key=lambda o: math.hypot(o["near_fwd"], o["near_left"]))
    bev = out.get("bev")
    if bev is None:
        empty_ln = {"cam": "TransFuser map", "lines": [], "n_lines": 0,
                    "centre_left": None, "width": None, "heading_deg": None}
        return {"objects": objs, "lanes": empty_ln, "lights": [], "labels": None, "classes": []}
    lab = np.load(io.BytesIO(base64.b64decode(bev["labels_npy_b64"])), allow_pickle=False)
    names = list(bev.get("classes") or [])
    name_to_id = {n: i for i, n in enumerate(names)}
    # lanes: the lane-marker class resampled onto lanes.py's grid, then the same line fit
    F, L = np.meshgrid(_lanes.FWD, _lanes.LEFT, indexing="ij")
    rr, cc = _cell(F, L)
    ok = (rr >= 0) & (rr < lab.shape[0]) & (cc >= 0) & (cc < lab.shape[1])
    paint = np.zeros(F.shape, bool)
    lm_id = name_to_id.get("lane_markers")
    if lm_id is not None:
        paint[ok] = lab[rr[ok], cc[ok]] == lm_id
    ln = _lanes.lines_from_paint(paint, np.zeros_like(paint), "TransFuser map")
    col_fwd = np.arange(lab.shape[1], dtype=float) / PX_PER_M + MIN_FWD
    ahead_cols = col_fwd > 0.0
    lights = []
    for name, state in LIGHT_STATES.items():
        cls_id = name_to_id.get(name)
        if cls_id is None:
            continue
        ahead_mask = (lab == cls_id) & ahead_cols[None, :]
        for cells, area in _light_clusters(ahead_mask):
            fwd = cells[:, 1] / PX_PER_M + MIN_FWD
            left = -(cells[:, 0] / PX_PER_M + MIN_RIGHT)
            fwd_min = float(fwd.min())
            front = fwd <= fwd_min + 0.5
            left_val = float(np.median(left[front]))
            lights.append({
                "state": state,
                "fwd": round(fwd_min, 1),
                "left": round(left_val, 1),
                "cells": area,
            })
    lights.sort(key=lambda d: (d["fwd"], abs(d["left"])))
    return {"objects": objs, "lanes": ln, "lights": lights, "labels": lab, "classes": names}


def is_road(s: Dict, fwd: float, left: float) -> bool:
    lab = s.get("labels")
    if lab is None:
        return False
    r, c = _cell(fwd, left)
    ri, ci = int(r), int(c)
    if not (0 <= ri < lab.shape[0] and 0 <= ci < lab.shape[1]):
        return False
    classes = s.get("classes") or []
    cid = int(lab[ri, ci])
    return 0 <= cid < len(classes) and classes[cid] in ("road", "lane_markers")


def describe(s: Dict, n: int = 12) -> str:
    rows = [f"{len(s['objects'])} objects (nearest first):"]
    for o in s["objects"][:n]:
        rows.append(f"  {o['class']:13} near {o['near_fwd']:6.1f} {o['near_left']:+6.1f}  centre {o['fwd']:6.1f} {o['left']:+6.1f}  "
                    f"yaw {o['yaw_rel_deg']:+6.1f}  {o['length_m']:.1f}x{o['width_m']:.1f} m  {o['speed_mps']:.1f} m/s"
                    f"{'  braking' if o['braking'] else ''}  score {o['score']:.2f}")
    if s["lights"]:
        rows.append("traffic lights ahead: " + ", ".join(f"{d['state']} at {d['fwd']} m (left {d['left']:+})" for d in s["lights"]))
    rows.append(_lanes.describe(s["lanes"]))
    return "\n".join(rows)


def render(s: Dict, out: Optional[str] = None, back_m: float = 20.0, ahead_m: float = 50.0, side_m: float = 20.0) -> str:
    """A bird's-eye picture (forward is up, your car at the bottom centre) of the map and boxes."""
    if cv2 is None:
        raise ImportError("opencv-python (cv2) is required to render the scene")
    lab = s.get("labels")
    if lab is None:
        raise RuntimeError("scene has no BEV map to render")
    colours = {"road": (80, 80, 80), "lane_markers": (255, 255, 255), "stop_signs": (0, 0, 200),
               "traffic_green": (0, 200, 0), "traffic_red_normal": (0, 0, 255), "traffic_red_not_normal": (0, 0, 255)}
    img = np.zeros(lab.shape + (3,), np.uint8)
    for k, name in enumerate(s.get("classes") or []):
        if name in colours:
            img[lab == k] = colours[name]
    for o in s["objects"]:
        c, sn = math.cos(math.radians(o["yaw_rel_deg"])), math.sin(math.radians(o["yaw_rel_deg"]))
        corners = []
        for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
            f = o["fwd"] + c * dx * o["length_m"] / 2 - sn * dy * o["width_m"] / 2
            l = o["left"] + sn * dx * o["length_m"] / 2 + c * dy * o["width_m"] / 2
            r, cc = _cell(f, l)
            corners.append([int(cc), int(r)])
        col = {"walker": (0, 140, 255), "special": (255, 0, 255), "obstacle": (0, 200, 255)}.get(o["class"], (255, 180, 0))
        cv2.polylines(img, [np.array(corners)], True, col, 2)
    r0, c0 = _cell(0, 0)
    cv2.rectangle(img, (int(c0 - 2.4 * PX_PER_M), int(r0 - 0.9 * PX_PER_M)), (int(c0 + 2.4 * PX_PER_M), int(r0 + 0.9 * PX_PER_M)), (0, 255, 255), -1)
    # crop and turn so that forward is up and left is left
    rb, cb = _cell(np.array([-back_m, ahead_m]), np.array([side_m, -side_m]))
    r0_c = max(0, min(lab.shape[0], int(rb[0])))
    r1_c = max(0, min(lab.shape[0], int(rb[1])))
    c0_c = max(0, min(lab.shape[1], int(cb[0])))
    c1_c = max(0, min(lab.shape[1], int(cb[1])))
    if r1_c <= r0_c or c1_c <= c0_c:
        raise ValueError(f"empty render crop for back_m={back_m}, ahead_m={ahead_m}, side_m={side_m}")
    crop = img[r0_c:r1_c, c0_c:c1_c]
    crop = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)
    crop = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST)
    path = out or os.path.join(os.environ.get("CARLA_PROBE_CODE_DIR") or os.getcwd(), "scene_bev.png")
    cv2.imwrite(path, crop)
    return path
