"""Map-first sessions: the DRAFT text map of every look, built by the daemon from perception models.

The driver of a map-first session (reins.run --config map) has no perception service of its own. The
daemon calls it instead, at every percept, and hands over the result as a map: frames/frame_<step>/
map.json, printed in the reply as text. The driver corrects that draft with its own code and eyes
(reins/map_lib/textmap.py), and drives from the corrected one.

Sources, both Bench2Drive-eligible (they see only the session's own SENSORS-track sensors):
  tfv6   TransFuser v6 (perception service POST /scene): boxes with heading and speed, and the
         bird's-eye map of road, lane markings and light states. In a LiDAR session (reins.run
         --config map-lidar) every call also carries the last ticks of LEAD's LiDARs and radars (reins/
         lidar.py), in memory, for the LiDAR checkpoint; the cloud of the tick is kept as lidar_cloud.
  sam3   SAM 3 masks + Depth Pro 2 depth (POST /segment, /depth), as footprints on the road, plus the
         classical lane-marking finder on CAM_FRONT.
With both, objects are matched: one seen by both keeps TransFuser's box (it has the far side, heading
and speed); one seen by only one is kept and listed under DOUBTS, as is a pair that disagrees.

The LiDAR check (reins.run --config map-lidar, config text_map.lidar_refine; lidar_says and below): every TransFuser
result is compared with the occupancy of its tick's cloud before tracking. A box with returns says so in its `by`
("TransFuser, LiDAR"); a road user's box that is empty, with nothing standing as far around it as TransFuser
misplaces bodies, where the LiDAR could see it, is taken off (and the map's notes say where); what stands on the
road with no object near it becomes an obstacle "by": "LiDAR" with a doubt; and a remembered car the LiDAR still
sees where it should be says so (an empty place never takes one off). maps/lidar.jsonl logs each check.

A source that fails never breaks the look: the map says so ("!! ..."), the operator finds it in
maps/builds.jsonl, and the driver fills the map in from the cameras.
"""
from __future__ import annotations

import json
import math
import os
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from reins.driver_lib import ascii_bev, lanes, objects, road, scene
from reins.driver_lib_alpasim import lights as alpasim_lights, scene as alpasim_scene
from reins import crossing, tokopt
from reins.lidar import BEV, LidarLook, Occupancy
from reins.map_lib import textmap
from reins.odometry import Odometry, Pose
from reins.stopping import StopZones
from reins.tracks import Tracker

SAM_CLASS = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "van": "vehicle", "pedestrian": "walker", "person": "walker",
             "bicycle": "biker", "motorcycle": "biker", "cyclist": "biker"}
# Longest believable footprint (m) of one object. Beyond it the mask covers several things or its lower
# edge is hidden (a distant queue came out as one 36 m vehicle), and only its nearest point is kept.
SAM_MAX_M = {"truck": 14.0, "bus": 14.0, "vehicle": 7.0, "walker": 1.5, "biker": 3.0, "obstacle": 3.0}
TFV6_CLASS = {"special": "special", "vehicle": "vehicle", "parking": "parking", "walker": "walker", "biker": "biker",
              "obstacle": "obstacle", "stop_sign": "stop_sign", "traffic_light": "traffic_light"}
GROUP = {"vehicle": "vehicle", "parking": "vehicle", "special": "vehicle", "walker": "person", "biker": "biker",
         "obstacle": "obstacle"}
ACROSS_M = 1.2                    # sideways, a third of a lane: more than that is the car in the next lane
CUTS_AT = (-10, -5, 0, 5, 10, 15, 20, 25, 30, 35, 40, 45)
GRID = {"ahead_m": 50.0, "back_m": 15.0, "left_m": 10.0, "right_m": 10.0, "fwd_step": 2.5, "left_step": 1.0}

MISSED_FROM_M = 20.0                   # nearer than this TransFuser missed 1 of 1264 cars that were there: one it does not show is gone
MEMORY_S = 1.2                         # a moving car that an image misses is taken to be there for this long after the last that showed it
BODIES = ("vehicle", "parking", "special", "walker", "biker")      # what the LiDAR may take off the map: a cone or a sign is too thin
SMALL = ("walker", "biker")                                        # thin enough to fall between the beams: lidar_trust_small_m


class LidarRules(NamedTuple):
    """config text_map.lidar_* (config.yaml says why each is what it is)."""
    min_h: float
    max_h: float
    cell_m: float
    ground_cell_m: float
    cell_returns: int
    min_points: int
    min_returns: int
    grow_m: float
    near_m: float
    near_per_m: float
    reach_m: float
    blind_m: float
    trust_m: float
    trust_small_m: float
    memory_grow_m: float
    cluster_returns: int
    cluster_max_m: float
    clear_m: float
    road_margin_m: float
    pole_m: float
    pole_top_m: float
    sign_m: float
    sign_range_m: float
    sign_plate_m: float
    sign_share: float
    sign_low_m: float
    sign_low_share: float
    sign_post_m: float
    sign_returns: int
    line_thin_m: float
    line_m: float
    max_added: int

    @classmethod
    def of(cls, cfg: Dict[str, Any]) -> "LidarRules":
        return cls(float(cfg["lidar_min_height_m"]), float(cfg["lidar_max_height_m"]), float(cfg["lidar_cell_m"]),
                   float(cfg["lidar_ground_cell_m"]), int(cfg["lidar_cell_returns"]), int(cfg["lidar_min_points"]),
                   int(cfg["lidar_min_returns"]), float(cfg["lidar_box_grow_m"]), float(cfg["lidar_near_m"]),
                   float(cfg["lidar_near_per_m"]), float(cfg["lidar_reach_m"]), float(cfg["lidar_blind_m"]),
                   float(cfg["lidar_trust_m"]), float(cfg["lidar_trust_small_m"]), float(cfg["lidar_memory_grow_m"]),
                   int(cfg["lidar_cluster_returns"]), float(cfg["lidar_cluster_max_m"]), float(cfg["lidar_clear_m"]),
                   float(cfg["lidar_road_margin_m"]), float(cfg["lidar_pole_m"]), float(cfg["lidar_pole_top_m"]),
                   float(cfg["lidar_sign_m"]), float(cfg["lidar_sign_range_m"]), float(cfg["lidar_sign_plate_m"]),
                   float(cfg["lidar_sign_share"]), float(cfg["lidar_sign_low_m"]), float(cfg["lidar_sign_low_share"]),
                   float(cfg["lidar_sign_post_m"]), int(cfg["lidar_sign_returns"]),
                   float(cfg["lidar_line_thin_m"]), float(cfg["lidar_line_m"]), int(cfg["lidar_max_added"]))


def _r(x: Any, nd: int = 2) -> float:
    return round(float(x), nd)


# ------------------------------------------------------------------------------ TransFuser
def tfv6_objects(s: Dict) -> List[Dict]:
    return [{"cls": TFV6_CLASS.get(o["class"], "obstacle"), "fwd": _r(o["fwd"]), "left": _r(o["left"]),
             "length_m": _r(o["length_m"]), "width_m": _r(o["width_m"]), "yaw_rel_deg": _r(o["yaw_rel_deg"], 1),
             "speed_mps": abs(_r(o["speed_mps"], 1)), "braking": bool(o.get("braking")), "score": _r(o.get("score", 0.0)),
             "by": "TransFuser"} for o in s["objects"]]


def tfv6_lane(s: Dict) -> Dict:
    r = road.lanes(s)
    if not r.get("found"):
        return {"why": road.text(s, r).split("\n", 1)[-1].strip().replace("\n", " ")}
    keep = ("width", "left_lanes", "right_lanes", "path", "end")
    out = {k: r.get(k) for k in keep}
    out["width"] = out["width"] or 3.5
    out["path"] = _behind(s, out["path"], out["width"]) + [[_r(f, 1), _r(l)] for f, l in out["path"]]
    if len(out["path"]) < 2:
        return {"why": "the map shows lane lines only right under your car; use the cameras and your route points."}
    here = textmap.lane_centre({"lane": out}, min(float(r["ref_fwd"]), out["path"][-1][0]))
    for side in out["left_lanes"] + out["right_lanes"]:            # where each lane lies from yours, as measured
        side["offset"] = _r(side["centre_left"] - here)
    return json.loads(json.dumps(out, default=lambda x: x.item()))        # road.lanes mixes in numpy scalars


def _behind(s: Dict, path: List[List[float]], width: float, reach_m: float = 25.0) -> List[List[float]]:
    """Your lane followed backwards from under the car (road.lanes only looks ahead), farthest first."""
    ids, mark = road._class_ids(s)
    out = [list(path[0])]
    f, last = float(path[0][0]), float(path[0][0])
    while f - 1.0 >= -reach_m and last - f < 8.0:
        f -= 1.0
        old = out[-6:]
        slope = float(np.polyfit([p[0] for p in old], [p[1] for p in old], 1)[0]) if len(old) >= 3 else 0.0
        pred = out[-1][1] + slope * (f - out[-1][0])
        cut = road._lanes_in(road._cut(s, f, ids, mark), pred)
        for ln in (cut or {"lanes": []})["lanes"]:
            if abs(ln["centre"] - pred) <= 0.35 * width and 0.7 * width <= ln["width"] <= 1.4 * width:
                out.append([f, _r(ln["centre"])])
                last = f
                break
    return out[:0:-1]


def tfv6_cuts(s: Dict, lane: Dict) -> List[Dict]:
    """Road edges and markings at each distance, on the stretch of road your lane is on."""
    ids, mark = road._class_ids(s)
    m = {"lane": lane}
    out = []
    for f in CUTS_AT:
        c = road._cut(s, float(f), ids, mark)
        near = textmap.lane_centre(m, float(f)) or 0.0
        best = min(c["roads"], key=lambda r: max(r[0] - near, near - r[1], 0.0), default=None)
        if best is None or max(best[0] - near, near - best[1], 0.0) > 3.0:
            out.append({"fwd": f, "road": None, "lines": []})
            continue
        out.append({"fwd": f, "road": [_r(best[0], 1), _r(best[1], 1)],
                    "lines": [_r(x, 1) for x, _ in c["marks"] if best[0] - 0.5 <= x <= best[1] + 0.5]})
    return out


def tfv6_grid(s: Dict) -> Dict:
    g = GRID
    fwds, lefts = ascii_bev._grid_axes(g["ahead_m"], g["back_m"], g["left_m"], g["right_m"], g["fwd_step"], g["left_step"])
    s = {**s, "labels": _static_labels(s)}
    grid, _ = ascii_bev.scene_background(s, fwds, lefts, g["fwd_step"], g["left_step"])
    # A line is narrower than a column: sampling misses it, so every marking found across the road is
    # drawn in the column nearest to it.
    grid[grid == "|"] = "#"
    ids, mark = road._class_ids(s)
    for i, f in enumerate(fwds):
        for x, width in road._cut(s, float(f), ids, mark)["marks"]:
            half = max(0.0, width / 2 - 0.5)
            for y in np.arange(x - half, x + half + 0.01, g["left_step"]):
                j = int(round((lefts[0] - y) / g["left_step"]))
                if 0 <= j < len(lefts) and grid[i, j] in "#.":
                    grid[i, j] = "|"
    return {**g, "rows": ["".join(r) for r in grid], "blank": "off the road"}


def _road_labels(s: Dict) -> np.ndarray:
    """BEV labels with road users, stop lines and traffic-light bands painted as road (for LiDAR road membership)."""
    names, lab = list(s["classes"]), np.array(s["labels"])
    on_road = [i for i, n in enumerate(names)
               if any(k in n for k in ("vehicle", "walker", "biker", "obstacle", "stop_sign", "traffic_"))]
    lab[np.isin(lab, on_road)] = names.index("road")
    return lab


def _static_labels(s: Dict) -> np.ndarray:
    """The map with road users painted over as road: they are on the text map as objects, once."""
    names, lab = list(s["classes"]), np.array(s["labels"])
    users = [i for i, n in enumerate(names) if any(k in n for k in ("vehicle", "walker", "biker", "obstacle"))]
    lab[np.isin(lab, users)] = names.index("road")
    return lab


# ------------------------------------------------------------------------------ FlexFuser (AlpaSim)
_FF_ROAD = ("road", "centerline", "vehicle")


def flexfuser_objects(s: Dict) -> List[Dict]:
    return [{"cls": TFV6_CLASS.get(o["class"], "obstacle"), "fwd": _r(o["fwd"]), "left": _r(o["left"]),
             "length_m": _r(o["length_m"]), "width_m": _r(o["width_m"]), "yaw_rel_deg": _r(o["yaw_rel_deg"], 1),
             "speed_mps": abs(_r(o["speed_mps"], 1)), "braking": False, "score": _r(o.get("score", 0.0)),
             "by": "FlexFuser"} for o in s["objects"]]


def _ff_class_ids(s: Dict) -> Tuple[List[int], int]:
    names = list(s["classes"])
    cl = names.index("centerline") if "centerline" in names else -1
    return [i for i, n in enumerate(names) if n in _FF_ROAD], cl


def _ff_axis(s: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    lab = s["labels"]
    ppm = float(s["px_per_m"])
    fwd = (np.arange(lab.shape[0]) + 0.5) / ppm + float(s["fwd_min"])
    left = (np.arange(lab.shape[1]) + 0.5) / ppm + float(s["left_min"])
    return lab, fwd, left


def _ff_cut(s: Dict, f: float, ids_road: Sequence[int], id_cl: int) -> Dict:
    """One cut across FlexFuser's [fwd, left] BEV at fwd f: road stretches and lane centrelines (ascending left)."""
    lab, fwd, left = _ff_axis(s)
    ppm = float(s["px_per_m"])
    if f < fwd[0] - 0.5 or f > fwd[-1] + 0.5:
        return {"fwd": f, "centres": [], "roads": []}
    r = int(np.argmin(np.abs(fwd - f)))
    w = max(1, int(round(1.0 * ppm)))
    band = lab[max(0, r - w):r + w + 1, :]
    r_lo, r_hi = max(0, r - 1), min(lab.shape[0], r + 2)
    rd = np.isin(lab[r_lo:r_hi, :], ids_road).sum(axis=0) >= ((r_hi - r_lo + 1) // 2)
    roads = [(float(left[a]) - 0.5 / ppm, float(left[b]) + 0.5 / ppm) for a, b in road._runs(rd, gap=1)]
    centres: List[float] = []
    if id_cl >= 0:
        cl_mask = (band == id_cl).any(axis=0)
        raw = [((float(left[a]) + float(left[b])) / 2.0, int(b - a + 1)) for a, b in road._runs(cl_mask, gap=2)]
        # Merge adjacent centreline blobs closer than 2.0 m (split strokes of one lane centre)
        for c, span in raw:
            if centres and abs(c - centres[-1]) < 2.0:
                centres[-1] = (centres[-1] + c) / 2.0
            else:
                centres.append(c)
    return {"fwd": f, "centres": centres, "roads": roads}


def _ff_road_at(cut: Dict, near: float, tol: float = 1.5) -> Optional[Tuple[float, float]]:
    best = None
    for r0, r1 in cut["roads"]:
        d = 0.0 if r0 <= near <= r1 else min(abs(near - r0), abs(near - r1))
        if d <= tol and (best is None or d < best[0]):
            best = (d, r0, r1)
    return None if best is None else (best[1], best[2])


def flexfuser_lane(s: Dict) -> Dict:
    """Your lane and adjacent lanes from FlexFuser's bird's-eye centrelines (ahead only, 0..45 m)."""
    ids_road, id_cl = _ff_class_ids(s)
    cuts: Dict[float, Dict] = {}

    def cut(f: float) -> Dict:
        if f not in cuts:
            cuts[f] = _ff_cut(s, f, ids_road, id_cl)
        return cuts[f]

    start = None
    for f in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0):
        c = cut(f)
        rd = _ff_road_at(c, 0.0)
        if rd is None:
            continue
        near = [x for x in c["centres"] if rd[0] - 0.5 <= x <= rd[1] + 0.5 and abs(x) <= 2.0]
        if near:
            x0 = min(near, key=abs)
            start = (f, x0, c, rd)
            break

    if start is None:
        # Fallback to connected-component quadratic fit from alpasim_scene.centrelines(s)
        cl = s.get("lanes") or alpasim_scene.centrelines(s)
        if cl.get("centre_left") is not None and cl.get("lines"):
            ln0 = cl["lines"][0]
            end_f = min(45.0, float(ln0["fwd_to"]))
            path = [[float(f), _r(ln0["left0"] + ln0["slope"] * f + 0.5 * ln0["curvature"] * f * f)]
                    for f in range(0, int(math.floor(end_f)) + 1)]
            if len(path) >= 2:
                return {"width": 3.5, "left_lanes": [], "right_lanes": [], "path": path, "end": "centerlines"}
        return {"why": "FlexFuser's map shows no lane centreline under you (a junction or open area); use the cameras and your route points."}

    f0, x0, c0, _ = start
    track = [(f0, x0, c0)]
    misses, end = 0, None
    f = f0
    while f + 1.0 <= 45.0:
        f += 1.0
        pts = track[-6:]
        slope = float(np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0]) if len(pts) >= 3 else 0.0
        pred = track[-1][1] + slope * (f - track[-1][0])
        c = cut(f)
        rd = _ff_road_at(c, pred, tol=2.0)
        cand = [x for x in c["centres"] if abs(x - pred) <= 1.4 and (rd is None or rd[0] - 0.5 <= x <= rd[1] + 0.5)]
        if cand:
            track.append((f, min(cand, key=lambda x: abs(x - pred)), c))
            misses = 0
            continue
        misses += 1
        if misses > 6:
            end = "road" if rd is None else "centerlines"
            break

    followed = track[-1][0]
    fs = np.array([t[0] for t in track], float)
    cs = np.array([t[1] for t in track], float)
    if len(fs) < 2:
        return {"why": "FlexFuser's map shows a lane centreline only right under your car; use the cameras and your route points."}

    keep = np.ones(len(fs), bool)
    if len(fs) >= 5:
        pred_arr = cs.copy()
        for i in range(1, len(fs) - 1):
            df = fs[i + 1] - fs[i - 1]
            t = (fs[i] - fs[i - 1]) / df if abs(df) > 1e-6 else 0.5
            pred_arr[i] = cs[i - 1] + t * (cs[i + 1] - cs[i - 1])
        keep = np.abs(cs - pred_arr) < 0.45
        if keep.sum() < 3:
            keep = np.ones(len(fs), bool)

    def local(x: float, half: float = 5.0) -> float:
        d = np.abs(fs[keep] - x)
        w = np.clip(1.0 - (d / half) ** 3, 0.0, None) ** 3
        if (w > 0).sum() < 3:
            return float(np.interp(x, fs[keep], cs[keep]))
        b, a = np.polyfit(fs[keep], cs[keep], 1, w=np.sqrt(w))
        return float(a + b * x)

    path = [[float(x), _r(local(float(x)))] for x in np.arange(0.0, followed + 0.01, 1.0)]
    if len(path) < 2:
        return {"why": "FlexFuser's map shows a lane centreline only right under your car; use the cameras and your route points."}

    # Reference cut around 8..10 m ahead for adjacent lanes and lane width
    ref_t = min(track, key=lambda t: abs(t[0] - min(10.0, followed)))
    ref_f, ref_c, ref_cut = ref_t
    ref_rd = _ff_road_at(ref_cut, ref_c, tol=2.0)
    on_road = [x for x in ref_cut["centres"] if ref_rd is None or ref_rd[0] - 0.5 <= x <= ref_rd[1] + 0.5]
    if not on_road:
        on_road = [ref_c]
    gaps = [b - a for a, b in zip(on_road, on_road[1:]) if 2.2 <= b - a <= 5.5]
    width = _r(float(np.clip(np.median(gaps), 2.8, 4.5))) if gaps else 3.5

    here = textmap.lane_centre({"lane": {"path": path}}, ref_f)
    here = ref_c if here is None else here
    left_c = sorted(x for x in on_road if x - here >= 2.2)
    right_c = sorted((x for x in on_road if here - x >= 2.2), reverse=True)

    # Infer lane direction from FlexFuser's vehicle boxes
    veh = [o for o in s.get("objects", []) if o.get("class") in ("vehicle", "biker") and 0.0 <= o["fwd"] <= followed + 2.0]

    def direction(offset: float) -> str:
        ds = []
        for o in veh:
            lc = textmap.lane_centre({"lane": {"path": path}}, float(o["fwd"]))
            if lc is not None and abs(float(o["left"]) - (lc + offset)) <= 0.5 * width:
                yaw = abs(((float(o["yaw_rel_deg"]) + 180.0) % 360.0) - 180.0)
                if yaw < 45.0:
                    ds.append("your way")
                elif yaw > 135.0:
                    ds.append("oncoming")
        if not ds:
            return "unknown"
        return "oncoming" if ds.count("oncoming") > ds.count("your way") else "your way"

    left_lanes = [{"width": width, "offset": _r(x - here), "direction": direction(x - here)} for x in left_c[:4]]
    right_lanes = [{"width": width, "offset": _r(x - here), "direction": direction(x - here)} for x in right_c[:4]]
    return {"width": width, "left_lanes": left_lanes, "right_lanes": right_lanes, "path": path, "end": end}


def flexfuser_cuts(s: Dict, lane: Dict, route: Sequence[Sequence[float]] = ()) -> List[Dict]:
    """Road edges and lane centrelines at each forward distance (0..45 m)."""
    ids_road, id_cl = _ff_class_ids(s)
    m = {"lane": lane}
    route_pts = [[0.0, 0.0]] + [list(p) for p in route] if route else []
    out = []
    f_min = max(0.0, float(s["fwd_min"]))
    anchor = 0.0
    for f in CUTS_AT:
        if f < f_min - 0.5:
            continue
        c = _ff_cut(s, float(f), ids_road, id_cl)
        lc = textmap.lane_centre(m, float(f))
        if lc is not None:
            near, tol = lc, 3.0
        else:
            rt_l = textmap._at(route_pts, float(f)) if route_pts and f > 0 else None
            # Prefer ego-anchored continuity; steer toward route only if a road run sits within 4 m of it
            near = anchor
            if rt_l is not None and _ff_road_at(c, rt_l, tol=3.5) is not None and abs(rt_l - anchor) <= 10.0:
                near = rt_l
            tol = 4.0
        rd = _ff_road_at(c, near, tol=tol)
        if rd is None:
            out.append({"fwd": f, "road": None, "lines": [], "centres": []})
            continue
        # Keep anchor inside our current carriageway rather than jumping to the midpoint of a wide multi-lane highway
        lo_a = min(rd[0] + 1.5, 0.5 * (rd[0] + rd[1]))
        hi_a = max(rd[1] - 1.5, 0.5 * (rd[0] + rd[1]))
        anchor = float(np.clip(near, lo_a, hi_a))
        out.append({"fwd": f, "road": [_r(rd[0], 1), _r(rd[1], 1)], "lines": [],
                    "centres": [_r(x, 1) for x in c["centres"] if rd[0] - 0.5 <= x <= rd[1] + 0.5]})
    return out


def flexfuser_edge_warn(s: Dict, ego: Dict[str, float]) -> Optional[str]:
    """Check FlexFuser's drivable mask beside the ego body (fwd 0..+4 m); warn if margin < 0.35 m."""
    ids_road, id_cl = _ff_class_ids(s)
    hw = float(ego.get("half_width_m", 1.08))
    worst_side, worst_margin, worst_f = None, 99.0, 0.0
    for f in (0.0, 2.0, 4.0):
        c = _ff_cut(s, f, ids_road, id_cl)
        rd = _ff_road_at(c, 0.0, tol=2.0)
        if rd is None:
            continue
        r_margin = -rd[0] - hw      # road right edge is rd[0] (negative); ego right edge is -hw
        l_margin = rd[1] - hw       # road left edge is rd[1] (positive); ego left edge is +hw
        if r_margin < worst_margin:
            worst_margin, worst_side, worst_f = r_margin, "RIGHT", f
        if l_margin < worst_margin:
            worst_margin, worst_side, worst_f = l_margin, "LEFT", f
    if worst_side is not None and worst_margin < 0.35:
        return (f"your {worst_side} body edge is only {worst_margin:+.2f} m from FlexFuser's road edge "
                f"at fwd {worst_f:.0f} m: steer back inside asphalt and check m.check_plan()/m.overlay()")
    return None


class RearTracker:
    """Lightweight multi-look rear-follower closing-speed tracker (for AlpaSim / non-TFv6 sessions)."""

    MAX_ABS_LEFT_M = 3.5
    PROXIMITY_GAP_M = 12.0

    def __init__(self, ego_rear_m: float) -> None:
        self.ego_rear_m = float(ego_rear_m)
        self._tracks: List[Dict[str, Any]] = []   # {"t", "gap", "left", "hits", "closing"}
        self.last_alerts: List[Dict[str, Any]] = []
        self.last_t: float = -1e9

    def latest_closing(self, now_t: float, max_age_s: float = 4.0) -> Optional[Dict[str, Any]]:
        """Return the most urgent recent rear alert for System-1.5 telemetry carryover, or None."""
        if not self.last_alerts:
            return None
        age = float(now_t) - self.last_t
        if age < -0.5 or age > float(max_age_s):
            return None
        top = self.last_alerts[0]
        return {
            "gap_m": top["gap_m"],
            "closing_mps": top.get("closing_mps"),
            "speed_mps": top.get("speed_mps"),
            "left_m": top.get("left_m", 0.0),
            "ttc_s": top.get("ttc_s"),
        }

    @staticmethod
    def _same_direction_cos(o: Dict[str, Any]) -> Optional[float]:
        yaw = o.get("yaw_rel_deg")
        if yaw is None:
            return 1.0
        yd = ((float(yaw) + 180.0) % 360.0) - 180.0
        if abs(yd) > 65.0:
            return None
        return math.cos(math.radians(yd))

    def update(self, objs: List[Dict[str, Any]], t: float, ego_speed: float) -> List[Dict[str, Any]]:
        alive = [tr for tr in self._tracks if 0.0 < (t - tr["t"]) <= 3.5]
        new_tracks: List[Dict[str, Any]] = []
        used: set = set()
        alerts: List[Dict[str, Any]] = []
        for o in objs:
            if o.get("cls") not in ("vehicle", "biker", "special"):
                continue
            fwd, left = float(o["fwd"]), float(o["left"])
            if fwd >= -1.0 or abs(left) > self.MAX_ABS_LEFT_M:
                continue
            cos_yaw = self._same_direction_cos(o)
            if cos_yaw is None:
                continue
            gap = max(0.0, -fwd - self.ego_rear_m - 0.5 * float(o.get("length_m", 4.5)))
            best_i, best_cost = None, 1e9
            for i, tr in enumerate(alive):
                if i in used:
                    continue
                dt = t - tr["t"]
                if dt < 0.15:
                    continue
                closing = (tr["gap"] - gap) / dt
                dl = abs(left - tr["left"])
                if dl <= 2.2 and -15.0 <= closing <= 35.0:
                    cost = dl + 0.15 * abs(closing - tr["closing"])
                    if cost < best_cost:
                        best_cost, best_i = cost, i
            if best_i is not None:
                used.add(best_i)
                tr = alive[best_i]
                dt = t - tr["t"]
                closing = (tr["gap"] - gap) / dt
                hits = tr["hits"] + 1
                new_tracks.append({"t": t, "gap": gap, "left": left, "hits": hits, "closing": closing})
                est_v = max(0.0, ego_speed + closing)
                if o.get("speed_mps") is None and closing > -5.0:
                    o["speed_mps"] = _r(est_v, 1)
                if (closing >= 1.5 and gap < 40.0 and (hits >= 2 or gap < 14.0)) or (closing >= 0.5 and gap < 12.0):
                    ttc = gap / max(closing, 0.1)
                    alerts.append({"id": o["id"], "gap_m": _r(gap, 1), "left_m": _r(left, 1),
                                   "closing_mps": _r(closing, 1), "speed_mps": _r(est_v, 1), "ttc_s": _r(ttc, 1)})
            else:
                # First look for this rear actor: use known speed if present, else flag close proximity (<= 12 m).
                known_spd = o.get("speed_mps")
                closing0 = 0.0
                if known_spd is not None:
                    spd_f = float(known_spd)
                    closing0 = spd_f * cos_yaw - float(ego_speed)
                    if (closing0 >= 1.5 and gap < 40.0) or (closing0 >= 0.5 and gap < 12.0):
                        ttc = gap / max(closing0, 0.1)
                        alerts.append({"id": o["id"], "gap_m": _r(gap, 1), "left_m": _r(left, 1),
                                       "closing_mps": _r(closing0, 1), "speed_mps": _r(spd_f, 1), "ttc_s": _r(ttc, 1)})
                elif gap <= self.PROXIMITY_GAP_M:
                    alerts.append({"id": o["id"], "gap_m": _r(gap, 1), "left_m": _r(left, 1),
                                   "closing_mps": None, "speed_mps": None, "ttc_s": None})
                new_tracks.append({"t": t, "gap": gap, "left": left, "hits": 1, "closing": closing0})
        # Coast unmatched tracks for 1 look (dt <= 2.2 s) to survive momentary occlusion/edge clip
        for i, tr in enumerate(alive):
            if i not in used and (t - tr["t"]) <= 2.2:
                new_tracks.append(tr)
        self._tracks = new_tracks
        alerts.sort(key=lambda a: (0, a["ttc_s"]) if a.get("ttc_s") is not None else (1, a["gap_m"]))
        self.last_alerts = alerts[:2]
        self.last_t = float(t)
        return self.last_alerts


def flexfuser_grid(s: Dict) -> Dict:
    g = GRID
    fwds, lefts = ascii_bev._grid_axes(g["ahead_m"], g["back_m"], g["left_m"], g["right_m"], g["fwd_step"], g["left_step"])
    ids_road, id_cl = _ff_class_ids(s)
    lab = s["labels"]
    ppm, f0, l0 = float(s["px_per_m"]), float(s["fwd_min"]), float(s["left_min"])
    grid = np.full((len(fwds), len(lefts)), ".", dtype="<U1")
    for i, f in enumerate(fwds):
        r = int(math.floor((float(f) - f0) * ppm))
        if not (0 <= r < lab.shape[0]):
            continue
        for j, lv in enumerate(lefts):
            c = int(math.floor((float(lv) - l0) * ppm))
            if 0 <= c < lab.shape[1] and int(lab[r, c]) in ids_road:
                grid[i, j] = "#"
        for x in _ff_cut(s, float(f), ids_road, id_cl)["centres"]:
            j = int(round((lefts[0] - x) / g["left_step"]))
            if 0 <= j < len(lefts) and grid[i, j] in "#.":
                grid[i, j] = ":"
    return {**g, "rows": ["".join(r) for r in grid], "blank": "off the road or behind FlexFuser's range"}


# ------------------------------------------------------------------------------ SAM 3 + Depth Pro 2
def sam_objects(objs: Sequence[Dict]) -> List[Dict]:
    out = []
    for o in objs:
        cls = SAM_CLASS.get(o["label"].lower(), "obstacle")
        dl, dw = textmap.DEFAULT_SIZE[cls]
        f0, f1, l0, l1 = o["fwd_min"], o["fwd_max"], o["left_min"], o["left_max"]
        smeared = math.hypot(f1 - f0, l1 - l0) > SAM_MAX_M.get(o["label"].lower(), SAM_MAX_M[cls])
        if smeared:                                     # a box of the usual size, its near edge on that point
            f, l = o["near_fwd"], o["near_left"]
            f0, f1, l0, l1 = (f, f + dl, l - dw / 2, l + dw / 2) if f >= 0 else (f - dl, f, l - dw / 2, l + dw / 2)
        d = {"cls": cls, "label": o["label"], "fwd": _r((f0 + f1) / 2), "left": _r((l0 + l1) / 2),
             "length_m": _r(max(f1 - f0, min(dl, 0.5))), "width_m": _r(max(l1 - l0, min(dw, 0.5))), "yaw_rel_deg": None,
             "speed_mps": None, "score": _r(o["score"]), "by": "SAM3", "cam": o["cam"],
             "near": [o["near_fwd"], o["near_left"]], "partial": bool(o.get("truncated")), "smeared": smeared,
             "agree_m": o.get("agree_m")}
        out.append(d)
    return out


def camera_lane(m: Dict) -> Dict:
    """Your lane from the CAM_FRONT marking fit (no TransFuser): straight/curved lines over 4-20 m."""
    if m.get("centre_left") is None:
        return {"why": "the marking finder saw no lane around you on CAM_FRONT; judge it from the cameras."}
    (r, l) = m["bounds"]

    def at(ln, f):
        return ln["left0"] + ln["slope"] * f + ln["curvature"] / 2 * f * f

    path = [[float(f), _r((at(r, f) + at(l, f)) / 2)] for f in range(-5, 21)]
    w = m["width"]

    def beside(edge, sign):                          # lanes outward from your line: each needs a lane's width
        n = 0
        for x in sorted((sign * ln["left0"] for ln in m["lines"])):
            if x >= edge + 2.4:
                n, edge = n + 1, x
        return [{"width": w, "direction": "unknown"} for _ in range(min(n, 3))]

    return {"width": w, "path": path, "end": "range", "left_lanes": beside(l["left0"], 1),
            "right_lanes": beside(-r["left0"], -1)}


def camera_cuts(m: Dict) -> List[Dict]:
    return [{"fwd": f, "road": None,
             "lines": sorted(_r(ln["left0"] + ln["slope"] * f + ln["curvature"] / 2 * f * f, 1) for ln in m["lines"])
             if 0 <= f <= 20 else []} for f in CUTS_AT]


def camera_grid(m: Dict) -> Dict:
    g = GRID
    fwds, lefts = ascii_bev._grid_axes(g["ahead_m"], g["back_m"], g["left_m"], g["right_m"], g["fwd_step"], g["left_step"])
    rows = [["."] * len(lefts) for _ in fwds]
    for ln in m["lines"]:
        for i, f in enumerate(fwds):
            j = int(round((lefts[0] - (ln["left0"] + ln["slope"] * f + ln["curvature"] / 2 * f * f)) / g["left_step"]))
            if 0 <= f <= 20 and 0 <= j < len(lefts):
                rows[i][j] = "|"
    return {**g, "rows": ["".join(r) for r in rows], "blank": "not known to be road"}


# ------------------------------------------------------------------------------ fusion
def _near_gap(box: Dict, pt: Sequence[float]) -> float:
    p = np.array([pt, pt, pt], float)
    return textmap.poly_gap(textmap.corners(box), p)


def _miss(box: Dict, pt: Sequence[float]) -> Tuple[float, float]:
    """How far a SAM 3 near point is from a box: (along the line of sight, across it). Monocular range
    is what is uncertain; the bearing is good, so the two get different tolerances."""
    if _near_gap(box, pt) == 0.0:
        return 0.0, 0.0
    p, q = np.array(pt, float), textmap.corners(box)
    best = None
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        t = float(np.clip(np.dot(p - a, b - a) / max(float(np.dot(b - a, b - a)), 1e-9), 0.0, 1.0))
        v = a + t * (b - a) - p
        if best is None or np.hypot(*v) < np.hypot(*best):
            best = v
    u = p / max(float(np.hypot(*p)), 1e-6)
    return abs(float(best @ u)), abs(float(best[0] * u[1] - best[1] * u[0]))


def fuse(tf: List[Dict], sam: List[Dict], look_m: float = 35.0, scene_name: str = "TransFuser",
         ahead_only: bool = False) -> Dict[str, Any]:
    """Match the two object lists; the BEV scene model's box wins where both see a thing."""
    doubts: List[str] = []
    pairs = []
    for i, t in enumerate(tf):
        for j, o in enumerate(sam):
            if GROUP.get(t["cls"]) and GROUP.get(t["cls"]) == GROUP.get(o["cls"]):
                along, across = _miss(t, o["near"])
                if along <= max(2.0, 0.15 * math.hypot(*o["near"])) and across <= ACROSS_M:
                    pairs.append((math.hypot(along, across), i, j))
    used_t, used_s = {}, {}
    for d, i, j in sorted(pairs):
        if i not in used_t and j not in used_s:
            used_t[i], used_s[j] = (j, d), i
    out = []
    for i, t in enumerate(tf):
        t = dict(t)
        if i in used_t:
            j, d = used_t[i]
            t["by"] = "both"
            t["label"] = sam[j]["label"]
            if d > 1.5:
                t["doubt"] = f"SAM 3 puts its nearest point at ({sam[j]['near'][0]:.1f},{sam[j]['near'][1]:+.1f}), {d:.1f} m from this box"
        elif t["cls"] in GROUP and math.hypot(t["fwd"], t["left"]) < look_m and sam is not None and not t.get("lidar_n"):
            t["doubt"] = f"only {scene_name} reports it" + (f" (score {t['score']:.2f})" if t["score"] < 0.6 else "")
        out.append(t)
    for j, o in enumerate(sam):
        if j in used_s:
            continue
        # a second mask on a box already matched (two cameras, or a car and its parts) is the same thing
        if any(_near_gap(t, o["near"]) < 0.5 and GROUP.get(t["cls"]) == GROUP.get(o["cls"]) for t in tf):
            continue
        o = dict(o)
        why = "only SAM 3 reports it, on " + o["cam"]
        if ahead_only and o["near"][0] < 1.0:
            why += f" ({scene_name} looks ahead only)"
        if o["partial"]:
            why += ", cut off by the image edge"
        if o.get("smeared"):
            why += "; its outline is unclear (several objects, or one half hidden), only its nearest point is measured"
        elif (o.get("agree_m") or 0) > 3:
            why += f"; its depth disagrees with its footprint by {o['agree_m']:.1f} m"
        if math.hypot(*o["near"]) < look_m:
            o["doubt"] = why
        out.append(o)
    return {"objects": out, "doubts": doubts}


def number(objs: List[Dict], ego: Dict, tracked: bool = False) -> List[str]:
    """Give ids (V1 = the vehicle with the smallest gap, or its track's number) and turn per-object doubts into lines."""
    objs.sort(key=lambda o: textmap.gap(o, ego))
    count: Dict[str, int] = {}
    doubts = []
    for o in objs:
        p = textmap.PREFIX[o["cls"]]
        if o.get("track"):                            # its own number, the same at every look
            o["id"] = f"{p}{o['track']['n']}"
        elif tracked:                                 # letters: a name for this look only
            o["id"] = p + textmap.letters(count.setdefault(p, 0))
            count[p] += 1
        else:
            count[p] = count.get(p, 0) + 1
            o["id"] = f"{p}{count[p]}"
        o.setdefault("notes", [])
        if o.get("label") and o["label"] not in ("car", "pedestrian") and o["by"] != "TransFuser":
            o["notes"].append(f"SAM 3 calls it a {o['label']}")
        for k in ("near", "cam", "agree_m", "partial", "smeared", "label"):
            o.pop(k, None)
        if o.get("doubt"):
            doubts.append(f"{o['id']}: {o.pop('doubt')}")
    return doubts


# ------------------------------------------------------------------------------ LiDAR (MAP_LIDAR=1)
def lidar_says(occ: Occupancy, r: LidarRules, box: Dict, grow: float) -> Tuple[Optional[bool], str, int, float]:
    """Is something in this box (grown by `grow`)? (True: min_returns standing returns or more; False: none, none
    either as far around it as TransFuser misplaces a body (near_m + near_per_m per metre of range), and the box is
    within the LiDAR's reach and in clear view; None: it cannot tell), why not, the returns, the highest (m).
    The tolerance matters because only a box drawn BEHIND the real body is protected by the view being blocked: one
    drawn short of it or beside it is in clear view, and empty."""
    n, top = occ.returns(box, grow)
    if n >= r.min_returns:
        return True, "", n, top
    c = textmap.corners(box)
    if (c[:, 0] < BEV[0]).any() or (c[:, 0] >= BEV[1]).any() or (c[:, 1] < BEV[2]).any() or (c[:, 1] >= BEV[3]).any():
        return None, "outside grid", n, top
    rng = math.hypot(float(box["fwd"]), float(box["left"]))
    trust = r.trust_small_m if box.get("cls") in SMALL else r.trust_m
    why = ("a few returns" if n else "far" if rng > trust else "under the beams" if rng < r.blind_m
           else "returns near it" if occ.returns(box, grow + r.near_m + r.near_per_m * rng)[0]
           else "not reached" if occ.reached(box, grow + r.reach_m) < r.min_returns
           else "hidden" if not occ.clear([(box["fwd"], box["left"])] + textmap.corners(box).tolist(), r.cell_m) else "")
    return (None if why else False), why, n, top


def lidar_boxes(tf: List[Dict], occ: Occupancy, r: LidarRules) -> Tuple[List[Dict], Dict[str, List]]:
    """TransFuser's boxes against the LiDAR. A box with returns is marked (lidar_n, for its `by`); a road user's box
    that the LiDAR shows empty in clear view is taken off, before it can start a track; the rest stay as they are."""
    kept, row = [], {"confirmed": [], "dropped": [], "unsure": []}
    for o in tf:
        if o["cls"] in textmap.NOT_BODIES:
            kept.append(o)
            continue
        says, why, n, _ = lidar_says(occ, r, o, r.grow_m)
        place = [o["cls"], o["fwd"], o["left"]]
        if says:
            o["lidar_n"] = n
            row["confirmed"].append(place + [n])
        elif says is False and o["cls"] in BODIES:
            row["dropped"].append(place + [_r(math.hypot(o["fwd"], o["left"]), 1)])
            continue
        else:
            row["unsure"].append(place + [why or "thin"])
        kept.append(o)
    return kept, row


def sign_like(c: Dict[str, Any], r: LidarRules) -> bool:
    """A group's returns as a sign's: a thin post with a plate up high has most of them on the plate (sign_share from
    sign_plate_m up) and few below sign_low_m, and those few within sign_post_m of the middle of the plate, as on its
    post; a person or a cyclist has them from the knees to the head. A person beside a sign is one group with the
    sign's plate, and their legs stand apart from it. With fewer than sign_returns, one row of beams more or less swings
    the shares (a slim walker's legs can fall between the beams): those groups are not judged."""
    h, xy = c["h"], c["xy"]
    high = h >= r.sign_plate_m
    if len(h) < max(r.sign_returns, 1) or high.mean() < r.sign_share or (h < r.sign_low_m).mean() > r.sign_low_share:
        return False
    low = xy[h < r.sign_low_m]
    return len(low) == 0 or float(np.hypot(*(low - np.median(xy[high], axis=0)).T).max()) <= r.sign_post_m


def lidar_only(occ: Occupancy, r: LidarRules, s: Dict, objects: Sequence[Dict], ego: Dict) -> List[Dict]:
    """What stands on the road with no box of any model near it: groups of occupied cells of a believable size and
    shape (not a pole, a sign or a fence), well inside TransFuser's road (a pole at the kerb is not), within the range
    the LiDAR is trusted, not cut off by the back edge of the grid. Nearest first."""
    road = {**s, "labels": _road_labels(s)}
    out = []
    for c in occ.clusters(r.trust_m):
        f, l = (c["fwd0"] + c["fwd1"]) / 2, (c["left0"] + c["left1"]) / 2
        length, width = c["fwd1"] - c["fwd0"], c["left1"] - c["left0"]
        if c["n"] < r.cluster_returns or max(length, width) > r.cluster_max_m:
            continue
        # Only the front of a car behind the grid's back edge (BEV fwd -32 m) is in it: its box would be metres short.
        # TransFuser boxes it once its centre is on the map; until then it is 31 m behind the car.
        if c["fwd0"] < BEV[0] + 1.5 * r.cell_m:
            continue
        if max(length, width) <= r.pole_m and c["above"] > r.pole_top_m:
            continue                                    # a pole or a sign: thin, and taller than anyone who walks
        # A sign with its top under pole_top_m, by where its returns are: only where the view to its foot is clear (a
        # person behind a car's bonnet shows only the upper body) and near enough for enough returns to tell.
        if (max(length, width) <= r.sign_m and math.hypot(f, l) <= r.sign_range_m and sign_like(c, r)
                and occ.clear([(f, l)], max(length, width) / 2 + r.cell_m)):
            continue
        if min(length, width) <= r.line_thin_m and max(length, width) >= r.line_m:
            continue                                    # a fence, a rail or a wall: thin and long
        if not all(scene.is_road(road, f, l + d) for d in (-r.road_margin_m, 0.0, r.road_margin_m)):
            continue
        o = {"cls": "obstacle", "fwd": _r(f), "left": _r(l), "length_m": _r(length), "width_m": _r(width), "yaw_rel_deg": None,
             "speed_mps": None, "braking": False, "score": None, "by": "LiDAR"}
        if textmap.gap(o, ego) == 0.0 or any(
            textmap.poly_gap(textmap.corners(o), textmap.corners(b)) < r.clear_m
            for b in objects if b.get("cls") not in textmap.NOT_BODIES
        ):
            continue
        o["doubt"] = f"only LiDAR reports it ({c['n']} returns up to {c['top']:.1f} m high); no camera model sees it"
        out.append(o)
    return sorted(out, key=lambda o: math.hypot(o["fwd"], o["left"]))[:r.max_added]


# ------------------------------------------------------------------------------ the builder
class MapBuilder:
    """build(frame_dir, ...) -> the draft map as lines of text; writes map.json beside the images."""

    def __init__(self, cfg: Dict[str, Any], ego: Dict[str, float], out_dir: Path) -> None:
        self.addr = str(cfg["perception_addr"])
        assert self.addr, "text_map.perception_addr must be set (host:port of reins/perception_server.py)"
        self.sources = [str(x) for x in cfg["sources"]]
        assert self.sources and set(self.sources) <= {"tfv6", "flexfuser", "sam3"}, f"text_map.sources: {self.sources!r}"
        assert not ({"tfv6", "flexfuser"} <= set(self.sources)), "text_map.sources cannot mix tfv6 and flexfuser"
        self.alpasim = bool(cfg.get("alpasim")) or ("flexfuser" in self.sources)
        self.fmt = str(cfg["format"])
        assert all(p in textmap.FORMATS for p in self.fmt.split("+")), f"text_map.format must be from {textmap.FORMATS}"
        self.prompts = [str(p) for p in cfg["sam3_prompts"]]
        self.sam_cams = [str(c) for c in cfg["sam3_cams"]]
        self.keep_m = float(cfg["keep_m"])
        self.ego = dict(ego)
        self.odo = Odometry()
        # Their memory. The agent ticks it with the car's motion; None = stop signs are plain objects (or AlpaSim).
        self.zones = StopZones(float(cfg["stop_done_m"]), float(cfg["stop_aim_m"]), float(cfg["stop_stand_s"]), self.odo) if (cfg["stop_zones"] and not self.alpasim) else None
        # Road users followed from result to result, also between looks (burst()).
        self.every = int(cfg["track_every_ticks"]) if "tfv6" in self.sources else 0
        assert self.every >= 0, "text_map.track_every_ticks must be 0 (off) or positive"
        self.tracker = Tracker() if self.every else None
        self.rear_tracker = RearTracker(float(self.ego.get("rear_m", 2.6))) if self.alpasim else None
        self.v0: Optional[float] = None
        self._pool = ThreadPoolExecutor(1) if self.every else None
        self._job: Optional[Tuple[Future, int, float, Pose, Optional[np.ndarray]]] = None
        self.seen_t = -1e9                            # sim time of the last image TransFuser answered for
        self.zone_lines: List[str] = []               # what the refined map of this look must still say
        self.off_side = (0, 0)                        # the route a lane or more to one side (-1 right, +1 left): readings in a row
        # LiDAR sessions: the 360-degree cloud of the last tick sent to TransFuser (client ego frame, the car's own
        # box taken out; reins/lidar.py) and that tick's step. None without LiDAR.
        self.lidar_cloud: Optional[np.ndarray] = None
        self.lidar_step = -1
        # MAP_LIDAR=1: every TransFuser result is checked against that cloud (lidar_boxes, lidar_only), and so are the cars
        # remembered from before; the last check's occupancy, the car's pose and the sim time then. None = no check.
        self.lidar = LidarRules.of(cfg) if (cfg["lidar_refine"] and not self.alpasim) else None
        self.occ: Optional[Tuple[Occupancy, Pose, float]] = None
        self.out = out_dir
        self.out.mkdir(parents=True, exist_ok=True)
        self.tok = tokopt.parse()
        # The library calls below are the driver library's own (one implementation of each), and they
        # take the service address from the environment -- of THIS process, which the driver never sees.
        os.environ["CARLA_PROBE_PERCEPTION_ADDR"] = self.addr
        objects._pc = None                            # its client is cached with the address it was made with

    def reset_after_cruise(self) -> None:
        """Clear stale pre-cruise tracks and occupancy after a long System-1 autopilot cruise."""
        self.collect()
        if self.tracker is not None:
            self.tracker = Tracker()
        self.occ = None
        self.lidar_cloud = None
        self.lidar_step = -1

    def log_zones(self) -> None:
        """Zones left behind since the last call, for the analysis of the drive (maps/stop_zones.jsonl)."""
        if self.zones is not None and self.zones.closed:
            with open(self.out / "stop_zones.jsonl", "a") as f:
                f.write("".join(json.dumps(z) + "\n" for z in self.zones.closed))
            self.zones.closed.clear()

    def _try(self, name: str, fn, errors: List[str]):
        for attempt in (1, 2):
            try:
                return fn()
            except Exception as e:
                if attempt == 2:
                    errors.append(f"{name} failed ({type(e).__name__}): its part of this map is missing")
                    print(f"[PROBE] map: {name} failed:\n{traceback.format_exc(limit=4)}", flush=True)
        return None

    # -- between the looks
    def tick(self, speed: float, yaw_deg: float, dt: float) -> None:
        self.odo.tick(speed, yaw_deg, dt)
        if self.zones is not None:
            self.zones.moved(speed, dt)

    def burst(self, jpeg: bytes, step: int, t: float, lidar: Optional[LidarLook] = None) -> None:
        """One image of the ring from within a command: TransFuser runs in the background, the result is used at the
        next call or look. One at a time, so that a slow service slows the car's time down and not the other way.
        lidar: this tick's LiDAR (LiDAR sessions), sent with the image and never written anywhere."""
        self.collect()
        d = self.out / "_burst"
        d.mkdir(exist_ok=True)
        (d / "TFV6_rgb.jpg").write_bytes(jpeg)
        self._keep_lidar(lidar)
        self._job = (self._pool.submit(scene.read, str(d), lidar=None if lidar is None else lidar.payload), step, t, self.odo.pose,
                     self.lidar_cloud)

    def _keep_lidar(self, lidar: Optional[LidarLook]) -> None:
        self.lidar_cloud, self.lidar_step = (None, -1) if lidar is None else (lidar.cloud, lidar.step)

    def _occupancy(self, cloud: Optional[np.ndarray], pose: Pose, t: float) -> Occupancy:
        """The check's view of a cloud, kept (with the car's pose and the time) for the cars remembered from before."""
        self.occ = None
        r = self.lidar
        if cloud is None:
            raise RuntimeError("no LiDAR cloud came with this look")
        if len(cloud) < r.min_points:
            raise RuntimeError(f"the LiDAR gave {len(cloud)} returns, too few to trust")
        occ = Occupancy(cloud, r.cell_m, r.ground_cell_m, r.min_h, r.max_h, r.cell_returns)
        self.occ = (occ, pose, t)
        return occ

    def _log_lidar(self, row: Dict[str, Any]) -> None:
        with open(self.out / "lidar.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def _lidar_on(self, k: Any) -> Optional[bool]:
        """Does the last LiDAR check show tracked road user k where it should be by then (lidar_says)? None: it cannot
        tell, there was none, or k was seen after it. Only a True is acted on (a note): see _remembered."""
        if self.occ is None:
            return None
        occ, pose, t = self.occ
        if t < k.seen + 1e-6:
            return None
        fwd, left = pose.to_ego(*k.place(t - k.t))
        size = k.size or textmap.DEFAULT_SIZE[k.group]
        box = {"fwd": fwd, "left": left, "length_m": size[0], "width_m": size[1],
               "yaw_rel_deg": math.degrees(math.atan2(float(k.face[1]), float(k.face[0])) - pose.h)}
        return lidar_says(occ, self.lidar, box, self.lidar.memory_grow_m)[0]

    def poll(self) -> bool:
        """Take over a result that has arrived. True if there was one."""
        if self._job is None or not self._job[0].done():
            return False
        self.collect()
        return True

    def collect(self) -> None:
        if self._job is None:
            return
        (f, step, t, pose, cloud), self._job = self._job, None
        try:
            s = f.result(timeout=60.0)
        except Exception as e:                        # a missed result is a gap in the tracks, never a failed drive
            self._log_tracks({"step": step, "ok": False, "error": f"{type(e).__name__}: {e}"[:200]})
            return
        tf = tfv6_objects(s)
        if self.lidar is not None:
            t0, row = time.time(), {"step": step, "look": False}
            try:
                tf, said = lidar_boxes(tf, self._occupancy(cloud, pose, t), self.lidar)
                row.update(said, ok=True)
            except Exception as e:                    # unchecked boxes, as without the LiDAR
                self.occ = None
                row.update(ok=False, error=f"{type(e).__name__}: {e}"[:200])
            self._log_lidar({**row, "s": _r(time.time() - t0, 3)})
        self._follow(tf, step, t, pose, look=False)

    def _follow(self, tf: List[Dict], step: int, t: float, pose: Pose, look: bool) -> None:
        """One TransFuser result into the tracks (and, between looks, into the stop zones)."""
        tracks = self.tracker.update(t, tf, pose)
        self.seen_t = t
        for o, k in zip(tf, tracks):
            if k is not None:
                o["track"] = k.info(pose)
        if not look and self.zones is not None:
            self.zones.look(step, [o for o in tf if o["cls"] == "stop_sign"], [o for o in tf if o["cls"] == "traffic_light"], pose, misses=False)
        self._log_tracks({"step": step, "ok": True, "t": _r(t), "look": look, "pose": [_r(v, 3) for v in pose[:3]],
                          "objects": [{"n": (o.get("track") or {}).get("n"), "cls": o["cls"], "fwd": o["fwd"], "left": o["left"], "yaw": o["yaw_rel_deg"],
                                       "one_look_mps": o["speed_mps"], "mps": (o.get("track") or {}).get("speed_mps"), "known": (o.get("track") or {}).get("known"),
                                       "score": o["score"]} for o in tf]})

    def _log_tracks(self, row: Dict[str, Any]) -> None:
        with open(self.out / "tracks.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    # -- crossing traffic
    def others(self, objects: List[Dict], dropped: Sequence[int] = ()) -> List["crossing.Other"]:
        """The road users of a map with the ways they will take, and the cars the cameras may not show yet. A car of the
        traffic that the last image missed but one shortly before showed is taken to have driven on, unless the driver took it off."""
        p = self.odo.pose
        trails = self.tracker.trails(p)
        lost = self._remembered(objects, dropped)
        seen = crossing.from_map(list(objects) + lost, trails, self._lane_speed, self._halt_ahead)
        for o in seen[len(seen) - len(lost):] if lost else ():
            o.doubt = "the last image does not show it, one shortly before did: taken to have driven on"
        gaps = {o.id: [m for m, _ in self.tracker.spacings(*p.to_world(o.x, o.y), o.heading + p.h)] for o in seen if o.speed > 0}
        return seen + crossing.unseen(seen, trails, gaps, self._lane_speed)

    def _remembered(self, objects: List[Dict], dropped: Sequence[int] = (), now: Optional[float] = None) -> List[Dict]:
        """Moving cars that the last image does not show but one shortly before did, where TransFuser does miss cars.
        With the LiDAR check, those it still sees there say so (o["lidar"] True). An empty predicted place never takes
        one off: a car that braked or turned is off its constant-speed prediction, beside or short of it, where the view
        is clear and the box empty, and keeping it for MEMORY_S is the safe side."""
        if self.tracker is None:
            return []
        ref_t = self.seen_t if now is None else max(self.seen_t, now)
        on_map = {(o.get("track") or {}).get("n") for o in objects} | set(dropped)
        lost = [(self._followed(k, max(0.0, ref_t - k.t), {}), k) for k in self.tracker.tracks
                if k.group == "vehicle" and k.n not in on_map and 1e-6 < ref_t - k.seen <= MEMORY_S and float(np.hypot(*k.s[2:])) >= 3.0]
        lost = [(o, k) for o, k in lost if MISSED_FROM_M <= math.hypot(o["fwd"], o["left"]) < 60.0]
        if self.lidar is not None:
            for o, k in lost:
                o["lidar"] = self._lidar_on(k)
        return [o for o, _ in lost]

    def beside_route(self, m: Dict[str, Any], nodes: Sequence[Sequence[float]] = ()) -> Optional[Dict[str, Any]]:
        """The map's OFF THE ROUTE line: the route runs a lane or more beside the car, no turn is due, on
        textmap.OFF_ROUTE_LOOKS readings in a row. A driver that had pulled onto the shoulder to yield took the shoulder for
        its lane and drove 78 m on it, with the route 3 m to its left on every map. nodes: [fwd, left] of the route plan's
        own points (textmap.route_side). Only the route plan, the car's own pose and the draft's lane."""
        nc = m.get("next_command")
        if nc is not None and float(nc["distance_m"]) <= textmap.OFF_ROUTE_TURN_M:
            self.off_side = (0, 0)
            return None
        side = textmap.route_side(m, nodes)
        if side is None:                              # no plan point where the lane is known: no reading, the count stays
            return None
        w = (m.get("lane") or {}).get("width")
        limit = max(textmap.OFF_ROUTE_MIN_M, textmap.OFF_ROUTE_LANE * float(w)) if w else textmap.OFF_ROUTE_MIN_M
        if abs(side) <= limit:
            self.off_side = (0, 0)
            return None
        sign = 1 if side > 0 else -1
        self.off_side = (sign, self.off_side[1] + 1 if self.off_side[0] == sign else 1)
        if self.off_side[1] < textmap.OFF_ROUTE_LOOKS:
            return None
        return {"side_m": _r(side, 1), "looks": self.off_side[1]}

    def headways(self, o: "crossing.Other") -> List[float]:
        """Seconds between following cars in the lane of `o`, as measured so far."""
        p = self.odo.pose
        return sorted(m / max(v, 1.0) for m, v in self.tracker.spacings(*p.to_world(o.x, o.y), o.heading + p.h))

    def live(self, static: List[Dict], dropped: Sequence[int], t: float, moved: Optional[Dict[int, Dict[str, Any]]] = None,
             gone: Optional[Dict[int, float]] = None) -> List["crossing.Other"]:
        """The road users as tracked now (time t), during a command. What the driver took off its map stays off, and where it
        corrected a box (moved: track number -> shift in the world frame, size) the correction stays on. gone: remembered cars
        it took off, track number -> when; one that an image shows again after that counts again."""
        p, objs = self.odo.pose, []
        for k in self.tracker.tracks:
            i = k.info(p)
            # The last image does not show it any more: a car of the flow is on its way behind something, a slow one is gone.
            missed = k.seen < self.seen_t - 1e-6
            near = math.hypot(*p.to_ego(*k.place(t - k.t))) < MISSED_FROM_M
            if k.n in dropped or k.seen <= (gone or {}).get(k.n, -1.0) or t - k.seen > (0.6 if missed and near else MEMORY_S) or (k.seen < self.seen_t - 1e-6 and i["speed_mps"] < 3.0):
                continue
            o = self._followed(k, t - k.t, (moved or {}).get(k.n) or {})
            # its place is metres off until it has been measured from nearer
            if k.hits < 2 and math.hypot(o["fwd"], o["left"]) > 25.0 and not k.flow:
                continue
            objs.append(o)
        return crossing.from_map(objs + static, self.tracker.trails(p), self._lane_speed, self._halt_ahead)

    def _followed(self, k: Any, dt: float, c: Dict[str, Any]) -> Dict[str, Any]:
        """A tracked road user as an object of the map, dt after the last result. c: what the driver corrected."""
        p = self.odo.pose
        i = k.info(p)
        dx, dy = c.get("shift") or (0.0, 0.0)
        x, y = k.place(dt)
        i["fwd"], i["left"] = p.to_ego(x + dx, y + dy)     # where it is now, not at the time of the image
        size = c.get("size") or k.size or textmap.DEFAULT_SIZE[k.group]
        return {"id": f"{textmap.PREFIX[k.group]}{k.n}", "cls": k.group, "fwd": i["fwd"], "left": i["left"], "yaw_rel_deg": math.degrees(math.atan2(float(k.face[1]), float(k.face[0])) - p.h),
                "speed_mps": i["speed_mps"], "length_m": size[0], "width_m": size[1], "by": "TransFuser", "track": i}

    def _halt_ahead(self, x: float, y: float, heading: float, n: Optional[int] = None, at_line: bool = False) -> Optional[float]:
        p = self.odo.pose
        return self.tracker.halt_ahead(*p.to_world(x, y), heading + p.h, n, at_line)

    def _lane_speed(self, way: np.ndarray) -> Optional[Tuple[float, float, int]]:
        p = self.odo.pose
        return self.tracker.lane_speed(np.array([p.to_world(*q) for q in way]))

    def _lidar_map(self, occ: Occupancy, s: Dict, fused: List[Dict], m: Dict[str, Any], said: Dict[str, Any],
                   errors: List[str]) -> List[Dict]:
        """The look's objects after the LiDAR check: what it confirmed says so in its `by`, what only it shows is added
        (with a doubt), and what it took off is said in the notes."""
        for o in fused:
            if o.pop("lidar_n", 0):
                o["by"] += ", LiDAR"
                if str(o.get("doubt", "")).startswith("only TransFuser reports it"):
                    o.pop("doubt", None)
        m["notes"] += [f"the LiDAR shows nothing where TransFuser drew a {textmap.WORDS[c]} at fwd {f:.1f}, left {l:+.1f} "
                       f"({d:.0f} m away, in clear view): it is not on this map" for c, f, l, d in said["dropped"]]
        try:                                        # a remembered car the LiDAR still sees is that car, not a new obstacle
            added = lidar_only(occ, self.lidar, s, fused + self._remembered(fused), self.ego)
        except Exception as e:
            added = []
            said["added_error"] = f"{type(e).__name__}: {e}"[:200]
            errors.append(f"the LiDAR's own obstacles are missing ({e})")
        said["added"] = [[o["fwd"], o["left"], o["length_m"], o["width_m"]] for o in added]
        return fused + added

    def build(self, frame_dir: Path, step: int, speed_mps: float, nav: Optional[Dict[str, Any]], t: float = 0.0,
              lidar: Optional[LidarLook] = None, route_nodes: Sequence[Sequence[float]] = ()) -> List[str]:
        """lidar: this tick's LiDAR (LiDAR sessions), sent to TransFuser in memory, its cloud kept as lidar_cloud.
        route_nodes: [fwd, left] of the route plan's own points near the car (agent._route_nodes), for OFF THE ROUTE."""
        t0 = time.time()
        if self.tracker is not None:
            self.collect()
        errors: List[str] = []
        m: Dict[str, Any] = {"step": int(step), "speed_mps": _r(speed_mps), "ego": self.ego, "format": self.fmt,
                             "route": (nav or {}).get("route_points_ego") or [], "next_command": (nav or {}).get("next_command"),
                             "objects": [], "lights": [], "lane": {}, "cuts": [], "grid": None, "doubts": [], "errors": errors,
                             "notes": [], "edits": []}
        if self.tok.compact_map:
            m["compact"] = True
        if self.tok.delta_save:
            m["save_delta"] = True
        fd = str(frame_dir)
        self._keep_lidar(lidar)
        payload = None if lidar is None else lidar.payload
        use_flex = "flexfuser" in self.sources
        scene_name = "FlexFuser" if use_flex else "TransFuser"
        if self.alpasim:
            m["alpasim"] = True
            if self.v0 is None:
                self.v0 = _r(speed_mps)
            m["v0_mps"] = self.v0
        if use_flex:
            s = self._try("FlexFuser", lambda: alpasim_scene.read(fd), errors)
        elif "tfv6" in self.sources:
            s = self._try("TransFuser", lambda: scene.read(fd, lidar=payload), errors)
        else:
            s = None
        sam = None
        if "sam3" in self.sources:
            sam = self._try("SAM 3 + Depth Pro 2", lambda: objects.scan(fd, cams=self.sam_cams, prompts=self.prompts), errors)
        tf = (flexfuser_objects(s) if use_flex else tfv6_objects(s)) if s is not None else []
        occ, said = None, {"step": int(step), "look": True}           # the LiDAR check of this look (maps/lidar.jsonl)
        if self.lidar is not None and s is not None:
            t1 = time.time()
            try:
                occ = self._occupancy(None if lidar is None else lidar.cloud, self.odo.pose, t)
                tf, boxes = lidar_boxes(tf, occ, self.lidar)
                said.update(boxes, ok=True, points=int(len(lidar.cloud)))
            except Exception as e:                  # the map as without the LiDAR, and the driver is told
                occ, self.occ = None, None
                for o in tf:
                    o.pop("lidar_n", None)
                said.update(ok=False, error=f"{type(e).__name__}: {e}"[:200])
                errors.append(f"the LiDAR check failed ({e}): this map is not checked against the LiDAR")
            said["s"] = _r(time.time() - t1, 3)
        if self.tracker is not None:
            m["tracked"] = True
            if s is not None:
                self._follow(tf, step, t, self.odo.pose, look=True)
                for o in tf:
                    k = o.get("track")
                    if k and (k["known"] or k["flow"] or k["still_s"]):
                        o["speed_mps"] = k["speed_mps"]
        if s is not None and use_flex:
            def from_flexfuser():
                m["lane"] = flexfuser_lane(s)
                m["cuts"], m["grid"] = flexfuser_cuts(s, m["lane"], route=m["route"]), flexfuser_grid(s)
                ew = flexfuser_edge_warn(s, self.ego)
                if ew:
                    m["edge_warn"] = ew
                ids_r, _ = _ff_class_ids(s)
                np.savez_compressed(Path(frame_dir) / "drivable.npz", mask=np.isin(s["labels"], ids_r))
                m["drivable"] = {"file": "drivable.npz", "fwd_min": float(s["fwd_min"]),
                                 "left_min": float(s["left_min"]), "px_per_m": float(s["px_per_m"])}
            self._try("reading FlexFuser's road map", from_flexfuser, errors)
        elif s is not None:
            def from_tfv6():
                m["lane"] = tfv6_lane(s)
                m["cuts"], m["grid"] = tfv6_cuts(s, m["lane"]), tfv6_grid(s)
                m["lights"] = [{k: d[k] for k in ("state", "fwd", "left")} for d in s["lights"]]
            self._try("reading TransFuser's road map", from_tfv6, errors)
        else:
            def from_camera():
                mk = lanes.markings(fd)
                m["lane"], m["cuts"], m["grid"] = camera_lane(mk), camera_cuts(mk), camera_grid(mk)
            self._try("the lane-marking finder", from_camera, errors)
        if self.alpasim and "sam3" in self.sources:
            found_lights = self._try("SAM 3 + Depth Pro 2 traffic lights", lambda: alpasim_lights.scan(fd), errors)
            if found_lights:
                m["lights"] = [{**d, "source": "lights"} for d in found_lights]
                sheet = self._try(
                    "traffic light sheet",
                    lambda: alpasim_lights.sheet(fd, found_lights, out=str(Path(frame_dir) / "lights_sheet.png")),
                    errors,
                )
                if sheet:
                    m["lights_sheet"] = Path(sheet).name
        if s is not None and sam is not None:
            fused = fuse(tf, sam_objects(sam), scene_name=scene_name, ahead_only=use_flex)["objects"]
        else:
            fused = tf + (sam_objects(sam) if sam else [])
            for o in fused:
                if o.get("partial"):
                    o["doubt"] = "cut off by the image edge on " + o["cam"]
                elif o.get("smeared"):
                    o["doubt"] = "its outline on " + o["cam"] + " is unclear, only its nearest point is measured"
                elif (o.get("agree_m") or 0) > 3:
                    o["doubt"] = f"its depth disagrees with its footprint by {o['agree_m']:.1f} m"
        if occ is not None:
            fused = self._lidar_map(occ, s, fused, m, said, errors)
        m["objects"] = [o for o in fused if math.hypot(o["fwd"], o["left"]) <= self.keep_m]
        if self.zones is not None:
            if s is not None:                       # no TransFuser on this look: nothing seen, nothing missed
                self.zones.look(step, [o for o in tf if o["cls"] == "stop_sign"], [o for o in tf if o["cls"] == "traffic_light"])
            m["objects"] = [o for o in m["objects"] if o["cls"] != "stop_sign"]
            m["stop_zones"] = [z for z in self.zones.view(step) if z["fwd"] <= self.keep_m]
            for z in m["stop_zones"]:
                z["off_route_m"] = textmap.off_route(m, z)
            self.zone_lines = [r for r in textmap.zone_lines(m) if not r.startswith(textmap.ASIDE)]
            self.log_zones()
        m["doubts"] = number(m["objects"], self.ego, bool(m.get("tracked")))
        if self.rear_tracker is not None:
            rear_alerts = self.rear_tracker.update(m["objects"], float(t), float(speed_mps))
            if rear_alerts:
                m["rear_alerts"] = rear_alerts
        remembered = self._remembered(m["objects"], now=t)
        ref_t = max(self.seen_t, t)
        m["remembered"] = [{"id": o["id"], "n": o["track"]["n"], "fwd": _r(o["fwd"], 1), "left": _r(o["left"], 1), "speed_mps": _r(o["speed_mps"], 1),
                            "seen_s_ago": _r(ref_t - next(k.seen for k in self.tracker.tracks if k.n == o["track"]["n"]), 1)} for o in remembered]
        if occ is not None:
            seen = [o["id"] for o in remembered if o["lidar"]]
            m["notes"] += [f"{i} (NOT IN THIS IMAGE): the LiDAR still has returns where it should be now" for i in seen]
            said.update(remembered_seen=seen, remembered_empty=[o["id"] for o in remembered if o["lidar"] is False])
        if self.lidar is not None and s is not None:
            self._log_lidar(said)
        m["off_route"] = self.beside_route(m, route_nodes)
        if (s is None) != (sam is None):                # one model only, by configuration or because the other failed
            m["single_source"] = scene_name if s is not None else "SAM 3 + Depth Pro 2"
        (Path(frame_dir) / "map.json").write_text(json.dumps(m, indent=1))
        rows = textmap.render(m)
        with open(self.out / "builds.jsonl", "a") as f:
            f.write(json.dumps({"step": int(step), "ok": not errors, "errors": errors, "objects": len(m["objects"]),
                                "doubts": len(m["doubts"]), "s": _r(time.time() - t0)}) + "\n")
        return rows
