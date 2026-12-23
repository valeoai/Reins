"""The scene as FlexFuser sees it: road users as boxes, and a bird's-eye map of the road, its lane
centrelines and walkways, AHEAD of you only. For AlpaSim scenes.

    from lib import scene
    s = scene.read(frame_dir)                 # ~1 s
    print(scene.describe(s))
    s["objects"]      # boxes, nearest first
    s["lanes"]        # your lane: centre_left, heading_deg (works with lanes.LaneTracker); centrelines in "lines"
    scene.is_road(s, fwd, left)               # True / False from the map
    png = scene.render(s)                     # a picture of the map and the boxes, to look at

It uses the front camera, now and 1 s ago, and covers about 0 to 62 m ahead, 32 m to each side. It sees
nothing beside or behind you and reports no traffic lights and no lane markings: use the cameras,
objects.scan, lights.scan and lanes.markings for those.

Each object: class (vehicle, walker, biker, obstacle = signs / cones / barriers / debris), fwd / left
(box centre), yaw_rel_deg (+ = turned left, about 180 = oncoming), length_m / width_m, near_fwd /
near_left (the box point nearest you), speed_mps, score.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import urllib.error
import urllib.request
from typing import Dict, Optional

import cv2
import numpy as np


HTTP_TIMEOUT_S = 90
MAX_CENTRELINE_RMSE_M = 0.6


def _post(frame_dir: str, score_min: float) -> Dict:
    addr = os.environ.get("CARLA_PROBE_PERCEPTION_ADDR", "")
    if not addr:
        raise RuntimeError("no perception service in this session")
    input_path = os.path.join(frame_dir, "scene_input.json")
    if not os.path.isfile(input_path):
        raise RuntimeError(f"no scene_input.json in {frame_dir}: scene.read needs an AlpaSim bev session")
    try:
        with open(input_path) as f:
            body = json.load(f)
    except (OSError, ValueError) as e:
        raise RuntimeError(f"could not read {input_path}: {e}") from e
    if not isinstance(body, dict):
        raise RuntimeError(f"invalid scene_input.json in {frame_dir}: expected JSON object")
    body["score_min"] = score_min
    req = urllib.request.Request(f"http://{addr}/scene", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=HTTP_TIMEOUT_S) as r:
            out = json.loads(r.read())
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            out = json.loads(raw)
        except ValueError:
            raise RuntimeError(f"scene service HTTP {e.code}: {raw.decode(errors='replace')[:200]}") from e
    except ValueError as e:
        raise RuntimeError(f"scene service returned invalid JSON: {e}") from e
    if not isinstance(out, dict):
        raise RuntimeError(f"scene service returned non-object JSON: {type(out).__name__}")
    if not out.get("ok"):
        raise RuntimeError(f"scene service: {out.get('error')}")
    return out


def _nearest_point(o: Dict):
    c, s = math.cos(math.radians(o["yaw_rel_deg"])), math.sin(math.radians(o["yaw_rel_deg"]))
    rx, ry = -o["fwd"], -o["left"]
    bx, by = c * rx + s * ry, -s * rx + c * ry
    bx = max(-o["length_m"] / 2, min(o["length_m"] / 2, bx))
    by = max(-o["width_m"] / 2, min(o["width_m"] / 2, by))
    return round(o["fwd"] + c * bx - s * by, 2), round(o["left"] + s * bx + c * by, 2)


def _corners(o: Dict):
    c, s = math.cos(math.radians(o["yaw_rel_deg"])), math.sin(math.radians(o["yaw_rel_deg"]))
    for dx, dy in ((1, 1), (1, -1), (-1, -1), (-1, 1)):
        x, y = dx * o["length_m"] / 2, dy * o["width_m"] / 2
        yield o["fwd"] + c * x - s * y, o["left"] + s * x + c * y


def _cell(s: Dict, fwd, left):
    """Map cell (row = forward, column = to the left) of ego points."""
    return (np.floor((np.asarray(fwd, float) - s["fwd_min"]) * s["px_per_m"]).astype(int),
            np.floor((np.asarray(left, float) - s["left_min"]) * s["px_per_m"]).astype(int))


def centrelines(s: Dict, fwd_from: float = 2.0, fwd_to: float = 25.0) -> Dict:
    """Quadratic fits to the map's lane centrelines, and the one nearest you as your lane.
    High-residual components (such as branching forks at junctions) are rejected."""
    empty = {"cam": "FlexFuser map", "lines": [], "n_lines": 0,
             "centre_left": None, "width": None, "heading_deg": None}
    classes = s.get("classes") or ()
    if "centerline" not in classes:
        return empty
    mask = (s["labels"] == classes.index("centerline")).astype(np.uint8)
    r0, r1 = (int(v) for v in _cell(s, [fwd_from, fwd_to], [0, 0])[0])
    r0, r1 = max(0, min(r0, mask.shape[0])), max(0, min(r1, mask.shape[0]))
    if r1 <= r0:
        return empty
    n, comp = cv2.connectedComponents(mask[r0:r1], connectivity=8)
    lines = []
    for i in range(1, n):
        rows, cols = np.nonzero(comp == i)
        f = (rows + r0 + 0.5) / s["px_per_m"] + s["fwd_min"]
        left = (cols + 0.5) / s["px_per_m"] + s["left_min"]
        if np.ptp(f) < 6.0:
            continue
        deg = 2 if (f.min() <= 6.0 and np.ptp(f) > 8.0 and len(np.unique(rows)) >= 3) else 1
        co = np.polyfit(f, left, deg)
        rmse = float(np.sqrt(np.mean((left - np.polyval(co, f)) ** 2)))
        if rmse > MAX_CENTRELINE_RMSE_M:
            continue
        c2 = float(co[0]) if deg == 2 else 0.0
        b, a = float(co[-2]), float(co[-1])
        lines.append({"left0": round(a, 2), "left_at_10": round(a + 10.0 * b + 100.0 * c2, 2),
                      "slope": round(b, 4), "curvature": round(2.0 * c2, 4), "rmse": round(rmse, 3),
                      "fwd_from": round(float(f.min()), 1), "fwd_to": round(float(f.max()), 1)})
    lines.sort(key=lambda d: (d["fwd_from"] > 12.0, abs(d["left0"])))
    out = {**empty, "lines": lines, "n_lines": len(lines)}
    if lines and lines[0]["fwd_from"] <= 12.0 and abs(lines[0]["left0"]) < 1.8 and abs(lines[0]["slope"]) < 0.35:
        out["centre_left"] = lines[0]["left0"]
        out["heading_deg"] = round(math.degrees(math.atan(lines[0]["slope"])), 2)
    return out


def read(frame_dir: str, score_min: float = 0.3) -> Dict:
    out = _post(frame_dir, score_min)
    raw_boxes = out.get("boxes")
    bev = out.get("bev")
    if not isinstance(raw_boxes, list) or not isinstance(bev, dict):
        raise RuntimeError("scene service returned incomplete payload (missing boxes or bev)")
    objs = [o for o in raw_boxes if o["length_m"] >= 0.2 and o["width_m"] >= 0.2]
    for o in objs:
        o["near_fwd"], o["near_left"] = _nearest_point(o)
    objs.sort(key=lambda o: math.hypot(o["near_fwd"], o["near_left"]))
    labels = np.load(io.BytesIO(base64.b64decode(bev["labels_npy_b64"])), allow_pickle=False)
    s = {"objects": objs, "labels": labels, "classes": bev["classes"],
         "fwd_min": bev["fwd_min"], "left_min": bev["left_min"], "px_per_m": bev["px_per_m"]}
    s["lanes"] = centrelines(s)
    return s


def is_road(s: Dict, fwd: float, left: float) -> bool:
    r, c = _cell(s, fwd, left)
    lab = s["labels"]
    return bool(0 <= r < lab.shape[0] and 0 <= c < lab.shape[1]
                and s["classes"][int(lab[r, c])] in ("road", "centerline"))


def describe(s: Dict, n: int = 12) -> str:
    rows = [f"{len(s['objects'])} objects ahead (nearest first):"]
    for o in s["objects"][:n]:
        rows.append(f"  {o['class']:9} near {o['near_fwd']:6.1f} {o['near_left']:+6.1f}  centre {o['fwd']:6.1f} {o['left']:+6.1f}  "
                    f"yaw {o['yaw_rel_deg']:+6.1f}  {o['length_m']:.1f}x{o['width_m']:.1f} m  {o['speed_mps']:.1f} m/s  score {o['score']:.2f}")
    lane = s["lanes"]
    rows.append(f"lane centrelines: {lane['n_lines']}")
    for d in lane["lines"][:5]:
        rows.append(f"  left {d['left0']:+6.2f} m at fwd 0, {d['left_at_10']:+6.2f} at 10 m (seen from {d['fwd_from']} to {d['fwd_to']} m)")
    if lane["centre_left"] is not None:
        rows.append(f"  your lane's centre {lane['centre_left']:+.2f} m (+ = left of you), heading {lane['heading_deg']:+.1f} deg")
    return "\n".join(rows)


def render(s: Dict, out: Optional[str] = None, ahead_m: float = 50.0, side_m: float = 20.0) -> str:
    """A bird's-eye picture (forward is up, your car at the bottom centre) of the map and boxes."""
    colours = {"road": (80, 80, 80), "walkway": (60, 110, 60), "centerline": (255, 255, 255)}
    k = 10.0                                                  # px per metre
    F, L = np.meshgrid(ahead_m - (np.arange(int((ahead_m + 5) * k)) + 0.5) / k,
                       side_m - (np.arange(int(2 * side_m * k)) + 0.5) / k, indexing="ij")
    r, c = _cell(s, F, L)
    ok = (r >= 0) & (r < s["labels"].shape[0]) & (c >= 0) & (c < s["labels"].shape[1])
    lab = np.zeros(F.shape, np.int8)
    lab[ok] = s["labels"][r[ok], c[ok]]
    img = np.zeros(F.shape + (3,), np.uint8)
    for i, name in enumerate(s["classes"]):
        if name in colours:
            img[lab == i] = colours[name]

    def px(f, left):
        return [int((side_m - left) * k), int((ahead_m - f) * k)]
    tints = {"walker": (0, 140, 255), "biker": (255, 0, 255), "obstacle": (0, 200, 255)}
    for o in s["objects"]:
        cv2.polylines(img, [np.array([px(f, left) for f, left in _corners(o)])], True, tints.get(o["class"], (255, 180, 0)), 2)
    cv2.rectangle(img, tuple(px(2.6, 1.1)), tuple(px(-2.6, -1.1)), (0, 255, 255), -1)
    path = out or os.path.join(os.environ.get("CARLA_PROBE_CODE_DIR") or os.getcwd(), "scene_bev.png")
    cv2.imwrite(path, img)
    return path
