"""Compact metric object tables and top-down ASCII bird's-eye views for camera tracks.

Turns either TransFuser v6 scene outputs (`lib.scene.read`) or SAM 3 + Depth Pro 2 footprints
(`lib.objects.scan` + `lib.lanes.markings`) into a fixed-scale text BEV grid plus bumper-to-bumper
clearance table. Useful alongside camera images to eliminate visual distance/offset guesswork.

    from lib import scene, ascii_bev
    s = scene.read(frame_dir)
    print(ascii_bev.from_scene(s, route=route_points_ego))

    # Without TransFuser v6 (SAM 3 + Depth Pro 2 + lane markings):
    from lib import objects, lanes, ascii_bev
    objs = objects.scan(frame_dir)
    m = lanes.markings(frame_dir)
    print(ascii_bev.from_objects(objs, lane_info=m, route=route_points_ego))
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from . import lanes as _lanes

# Ego vehicle physical bounds in ego frame (fwd ahead, left to the LEFT).
EGO_FWD_MAX = 2.44
EGO_FWD_MIN = -2.45
EGO_HALF_WIDTH = 0.92

# TFv6 BEV grid geometry (mirrors scene.py).
_TFV6_MIN_FWD = -32.0
_TFV6_MIN_RIGHT = -40.0
_TFV6_PX_PER_M = 4.0

# Raster class priority for subsampling TFv6 25 cm cells into coarser ASCII cells.
_RASTER_SYMBOL = {
    "unlabeled": (".", 0),
    "road": ("#", 1),
    "lane_markers": ("|", 2),
    "traffic_green": ("G", 3),
    "traffic_red_normal": ("R", 4),
    "traffic_red_not_normal": ("R", 4),
    "stop_signs": ("S", 4),
    "parking_vehicle": ("p", 5),
    "vehicle": ("v", 6),
    "biker": ("b", 7),
    "walker": ("w", 8),
    "obstacle": ("O", 9),
    "special_vehicle": ("e", 10),
}

_BOX_SYMBOL = {
    "vehicle": ("V", 11),
    "parking": ("P", 11),
    "biker": ("B", 12),
    "walker": ("W", 13),
    "obstacle": ("X", 14),
    "special": ("E", 15),
    "stop_sign": ("S", 10),
    "traffic_light": ("T", 10),
}


def body_gap(fwd_min: float, fwd_max: float, left_min: float, left_max: float) -> float:
    """Shortest Euclidean gap (m) between an axis-aligned box and the ego vehicle body."""
    if fwd_max < EGO_FWD_MIN:
        df = EGO_FWD_MIN - fwd_max
    elif fwd_min > EGO_FWD_MAX:
        df = fwd_min - EGO_FWD_MAX
    else:
        df = 0.0
    if left_max < -EGO_HALF_WIDTH:
        dl = -EGO_HALF_WIDTH - left_max
    elif left_min > EGO_HALF_WIDTH:
        dl = left_min - EGO_HALF_WIDTH
    else:
        dl = 0.0
    return round(math.hypot(df, dl), 2)


def scene_box_bounds(obj: Dict) -> Tuple[float, float, float, float]:
    """Axis-aligned (fwd_min, fwd_max, left_min, left_max) enclosing a rotated TFv6 box."""
    cx, cy = float(obj["fwd"]), float(obj["left"])
    hl = float(obj["length_m"]) / 2.0
    hw = float(obj["width_m"]) / 2.0
    th = math.radians(float(obj.get("yaw_rel_deg") or 0.0))
    c, s = math.cos(th), math.sin(th)
    fs, ls = [], []
    for dx in (-hl, hl):
        for dy in (-hw, hw):
            fs.append(cx + dx * c - dy * s)
            ls.append(cy + dx * s + dy * c)
    return min(fs), max(fs), min(ls), max(ls)


def _object_label_symbol(label: str) -> Tuple[str, int]:
    low = label.lower()
    if any(k in low for k in ("ped", "person", "walk", "human")):
        return "W", 13
    if any(k in low for k in ("cycl", "bike", "motor")):
        return "B", 12
    if any(k in low for k in ("emerg", "police", "ambul", "fire")):
        return "E", 15
    if any(k in low for k in ("car", "truck", "bus", "van", "veh", "trailer")):
        return "V", 11
    return "X", 14


def _grid_axes(ahead_m: float, back_m: float, left_m: float, right_m: float,
               fwd_step: float, left_step: float) -> Tuple[np.ndarray, np.ndarray]:
    fwds = np.arange(ahead_m, -back_m - 1e-6, -fwd_step, dtype=float)
    lefts = np.arange(left_m, -right_m - 1e-6, -left_step, dtype=float)
    return fwds, lefts


def _format_grid(grid: np.ndarray, fwds: np.ndarray, lefts: np.ndarray, header: str) -> str:
    lines = [header]
    for ri, f in enumerate(fwds):
        lines.append(f"{f:+4.0f}m | {''.join(grid[ri])}")
    # Column reference digits (units digit of |left_m|, plus summary range).
    digits = "".join(str(abs(int(round(lv))) % 10) for lv in lefts)
    lines.append(f"        {digits}")
    lines.append(f"        left {lefts[0]:+.0f}m .. 0m .. {lefts[-1]:+.0f}m (step {abs(lefts[0]-lefts[1]):.1g}m)")
    return "\n".join(lines)


def _overlay_route(grid: np.ndarray, prio: np.ndarray, fwds: np.ndarray, lefts: np.ndarray,
                   route: Optional[Sequence[Sequence[float]]], fwd_step: float, left_step: float) -> None:
    if not route:
        return
    pts = [(0.0, 0.0)] + [(float(p[0]), float(p[1])) for p in route]
    samples: List[Tuple[float, float]] = []
    for (f0, l0), (f1, l1) in zip(pts, pts[1:]):
        dist = math.hypot(f1 - f0, l1 - l0)
        steps = max(1, int(math.ceil(dist / max(min(fwd_step, left_step), 0.5))))
        for k in range(1, steps + 1):
            t = k / steps
            samples.append((f0 + t * (f1 - f0), l0 + t * (l1 - l0)))
    for f, l in samples:
        ri = int(round((fwds[0] - f) / fwd_step))
        ci = int(round((lefts[0] - l) / left_step))
        if 0 <= ri < len(fwds) and 0 <= ci < len(lefts) and prio[ri, ci] < 10:
            grid[ri, ci] = "*"
            prio[ri, ci] = 10


def _overlay_ego(grid: np.ndarray, prio: np.ndarray, fwds: np.ndarray, lefts: np.ndarray,
                 fwd_step: float, left_step: float) -> None:
    ri = int(round((fwds[0] - 0.0) / fwd_step))
    ci = int(round((lefts[0] - 0.0) / left_step))
    if 0 <= ri < len(fwds) and 0 <= ci < len(lefts):
        grid[ri, ci] = "@"
        prio[ri, ci] = 99


def table_from_scene(s: Dict, n: int = 12) -> str:
    """Metric object table for a TFv6 scene, sorted by bumper-to-bumper body gap."""
    enriched = []
    for o in s.get("objects", []):
        fmin, fmax, lmin, lmax = scene_box_bounds(o)
        gap = body_gap(fmin, fmax, lmin, lmax)
        enriched.append((gap, fmin, fmax, lmin, lmax, o))
    enriched.sort(key=lambda item: item[0])

    rows = [f"=== TFV6 OBJECTS ({len(enriched)}, nearest body-gap first) ==="]
    for idx, (gap, fmin, fmax, lmin, lmax, o) in enumerate(enriched[:n]):
        brk = " brk" if o.get("braking") else ""
        rows.append(
            f"[{idx:2d}] {o['class']:11s} fwd=[{fmin:5.1f},{fmax:5.1f}] left=[{lmin:+5.1f},{lmax:+5.1f}] "
            f"yaw={o.get('yaw_rel_deg', 0.0):+6.1f} spd={o.get('speed_mps', 0.0):4.1f}{brk} "
            f"scr={o.get('score', 0.0):.2f} gap={gap:.2f}m"
        )
    if s.get("lights"):
        lights_txt = ", ".join(
            f"{d['state']} at fwd={d['fwd']:.1f}m (left={d['left']:+.1f}m)" for d in s["lights"]
        )
        rows.append(f"lights ahead: {lights_txt}")
    if s.get("lanes") is not None:
        rows.append(_lanes.describe(s["lanes"]))
    return "\n".join(rows)


def scene_background(s: Dict, fwds: np.ndarray, lefts: np.ndarray, fwd_step: float,
                     left_step: float) -> Tuple[np.ndarray, np.ndarray]:
    """TFv6's semantic raster sampled onto the text grid: (symbols, their priorities), no boxes."""
    grid = np.full((len(fwds), len(lefts)), ".", dtype="<U1")
    prio = np.zeros((len(fwds), len(lefts)), dtype=np.int16)

    lab = s.get("labels")
    names = s.get("classes") or []
    if lab is not None and len(names):
        sym_lut = []
        pr_lut = []
        for nm in names:
            ch, pr = _RASTER_SYMBOL.get(nm, (".", 0))
            sym_lut.append(ch)
            pr_lut.append(pr)
        pr_arr = np.asarray(pr_lut, dtype=np.int16)
        H, W = lab.shape
        hf = fwd_step / 2.0
        hl = left_step / 2.0
        for ri, f in enumerate(fwds):
            c0 = max(0, int(math.floor((f - hf - _TFV6_MIN_FWD) * _TFV6_PX_PER_M)))
            c1 = min(W, int(math.ceil((f + hf - _TFV6_MIN_FWD) * _TFV6_PX_PER_M)))
            if c0 >= c1:
                continue
            for ci, lv in enumerate(lefts):
                r0 = max(0, int(math.floor((-(lv + hl) - _TFV6_MIN_RIGHT) * _TFV6_PX_PER_M)))
                r1 = min(H, int(math.ceil((-(lv - hl) - _TFV6_MIN_RIGHT) * _TFV6_PX_PER_M)))
                if r0 >= r1:
                    continue
                patch = lab[r0:r1, c0:c1]
                pvals = pr_arr[patch]
                best = int(pvals.max())
                if best >= 3 and best > prio[ri, ci]:
                    # Max-pool hazard classes (lights/vehicles/walkers/obstacles) so small objects never drop.
                    cls_id = int(patch.flat[int(np.argmax(pvals))])
                    grid[ri, ci] = sym_lut[cls_id]
                    prio[ri, ci] = best
                else:
                    # Center-sample background (road / lane_markers / off-road) for crisp 1-col lane lines.
                    rc = min(H - 1, max(0, int(round((-lv - _TFV6_MIN_RIGHT) * _TFV6_PX_PER_M))))
                    cc = min(W - 1, max(0, int(round((f - _TFV6_MIN_FWD) * _TFV6_PX_PER_M))))
                    cls_id = int(lab[rc, cc])
                    if pr_lut[cls_id] > prio[ri, ci]:
                        grid[ri, ci] = sym_lut[cls_id]
                        prio[ri, ci] = pr_lut[cls_id]
    return grid, prio


def grid_from_scene(
    s: Dict,
    route: Optional[Sequence[Sequence[float]]] = None,
    ahead_m: float = 56.0,
    back_m: float = 14.0,
    left_m: float = 12.0,
    right_m: float = 6.0,
    fwd_step: float = 2.0,
    left_step: float = 1.0,
) -> str:
    """Top-down ASCII BEV of a TFv6 scene (semantic raster + 3D boxes + route + ego)."""
    fwds, lefts = _grid_axes(ahead_m, back_m, left_m, right_m, fwd_step, left_step)
    grid, prio = scene_background(s, fwds, lefts, fwd_step, left_step)

    # Overlay 3D boxes cleanly on top of raster.
    for o in s.get("objects", []):
        ch, pr = _BOX_SYMBOL.get(o.get("class", ""), ("X", 14))
        fmin, fmax, lmin, lmax = scene_box_bounds(o)
        r_idx = np.where((fwds >= fmin - fwd_step * 0.5) & (fwds <= fmax + fwd_step * 0.5))[0]
        c_idx = np.where((lefts >= lmin - left_step * 0.5) & (lefts <= lmax + left_step * 0.5))[0]
        for ri in r_idx:
            for ci in c_idx:
                if pr >= prio[ri, ci]:
                    grid[ri, ci] = ch
                    prio[ri, ci] = pr

    _overlay_route(grid, prio, fwds, lefts, route, fwd_step, left_step)
    _overlay_ego(grid, prio, fwds, lefts, fwd_step, left_step)
    header = (
        f"=== ASCII BEV ({fwd_step:.1g}m/row x {left_step:.1g}m/col; "
        f"@=ego *=route |=lane #=road .=off V=veh P=park X/O=obst W=walk B=bike E=emerg R/G=light) ==="
    )
    return _format_grid(grid, fwds, lefts, header)


def from_scene(
    s: Dict,
    route: Optional[Sequence[Sequence[float]]] = None,
    n_objects: int = 12,
    **grid_kw,
) -> str:
    """Combined metric object/lane table + top-down ASCII BEV from a TFv6 scene dict."""
    return table_from_scene(s, n=n_objects) + "\n\n" + grid_from_scene(s, route=route, **grid_kw)


def from_objects(
    objs: Iterable[Dict],
    lane_info: Optional[Dict] = None,
    route: Optional[Sequence[Sequence[float]]] = None,
    ahead_m: float = 44.0,
    back_m: float = 14.0,
    left_m: float = 12.0,
    right_m: float = 12.0,
    fwd_step: float = 2.0,
    left_step: float = 1.0,
    n_objects: int = 12,
) -> str:
    """Metric footprint table + top-down ASCII BEV from SAM 3 + Depth Pro 2 (`lib.objects.scan`)."""
    enriched = []
    for o in objs:
        gap = body_gap(o["fwd_min"], o["fwd_max"], o["left_min"], o["left_max"])
        enriched.append((gap, o))
    enriched.sort(key=lambda item: item[0])

    rows = [f"=== OBJECT FOOTPRINTS ({len(enriched)}, nearest body-gap first) ==="]
    for idx, (gap, o) in enumerate(enriched[:n_objects]):
        df = o.get("depth_fwd", float("nan"))
        dl = o.get("depth_left", float("nan"))
        ag = o.get("agree_m", float("nan"))
        tr = " trunc" if o.get("truncated") else ""
        rows.append(
            f"[{idx:2d}] {o['label'][:11]:11s} {o['cam']:15s} "
            f"fwd=[{o['fwd_min']:5.1f},{o['fwd_max']:5.1f}] left=[{o['left_min']:+5.1f},{o['left_max']:+5.1f}] "
            f"depth=({df:5.1f},{dl:+5.1f}) agree={ag:4.1f}m gap={gap:.2f}m{tr}"
        )
    if lane_info is not None:
        rows.append(_lanes.describe(lane_info))

    fwds, lefts = _grid_axes(ahead_m, back_m, left_m, right_m, fwd_step, left_step)
    grid = np.full((len(fwds), len(lefts)), ".", dtype="<U1")
    prio = np.zeros((len(fwds), len(lefts)), dtype=np.int16)

    # Draw detected lane lines from lane_info (valid over fwd 0..ahead_m).
    if lane_info and lane_info.get("lines"):
        for ln in lane_info["lines"]:
            l0 = float(ln.get("left0", 0.0))
            sl = float(ln.get("slope", 0.0))
            curv = float(ln.get("curvature", 0.0))
            for ri, f in enumerate(fwds):
                if f < -2.0 or f > 32.0:
                    continue
                lv = l0 + sl * f + 0.5 * curv * f * f
                ci = int(round((lefts[0] - lv) / left_step))
                if 0 <= ci < len(lefts) and prio[ri, ci] < 2:
                    grid[ri, ci] = "|"
                    prio[ri, ci] = 2

    # Overlay SAM 3 + Depth Pro 2 object footprints.
    for _, o in enriched:
        ch, pr = _object_label_symbol(o.get("label", ""))
        r_idx = np.where((fwds >= o["fwd_min"] - fwd_step * 0.5) & (fwds <= o["fwd_max"] + fwd_step * 0.5))[0]
        c_idx = np.where((lefts >= o["left_min"] - left_step * 0.5) & (lefts <= o["left_max"] + left_step * 0.5))[0]
        for ri in r_idx:
            for ci in c_idx:
                if pr >= prio[ri, ci]:
                    grid[ri, ci] = ch
                    prio[ri, ci] = pr

    _overlay_route(grid, prio, fwds, lefts, route, fwd_step, left_step)
    _overlay_ego(grid, prio, fwds, lefts, fwd_step, left_step)
    header = (
        f"=== ASCII BEV ({fwd_step:.1g}m/row x {left_step:.1g}m/col; "
        f"@=ego *=route |=lane V=veh W=walk B=bike X=obst E=emerg .=empty) ==="
    )
    return "\n".join(rows) + "\n\n" + _format_grid(grid, fwds, lefts, header)
