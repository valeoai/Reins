"""Your lane, in words: TransFuser v6's bird's-eye map of road and lane markings turned into text.

    from lib import scene, road
    s = scene.read(frame_dir)
    print(road.text(s))                         # also part of scene.describe(s)
    r = road.lanes(s)                           # the same, as numbers
    wps = road.plan(s, target_speed=6)          # lane-centre waypoints for apply_plan

TransFuser's map marks road, and lane markings (both the lines between lanes and the lines at the
road's edges), 64 m ahead and 40 m to each side at 0.25 m. Every metre ahead this module cuts the
map across the road and reads, from right to left, where the road starts and ends and where each
marking is. The gaps between markings are the lanes. Your lane is the one under the car, followed
forward cut by cut, so a lane that bends is followed around the bend. The followed centres are then
smoothed with a curve.

Directions come from TransFuser's boxes: a vehicle in a lane facing you (yaw about 180 deg) makes it
an oncoming lane, one facing your way makes it a lane going your way. The map itself does not say
which way a lane runs, so with no vehicle in a lane its direction is "unknown".

Limits: the map is TransFuser's prediction, not the truth. A missing marking makes two lanes read as
one wide lane (reported as "wide"); a junction has no markings, so your lane is followed only up to
where its markings end (reported). Use the route points to choose your way through a junction.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np

from . import scene as _scene

STEP_M = 1.0              # distance between cuts across the road
REACH_M = 45.0            # farthest cut
MARK_WIN_M = 1.5          # a marking counts at a cut if seen within this distance along the road (dashes)
MIN_LANE_M = 2.0          # narrower gaps between markings are not lanes (kerb strips, double lines)
WIDE_LANE_M = 5.0         # wider gaps are reported as "wide" (a marking is probably missing)
REPORT_AT = (0, 5, 10, 20, 30, 40)
VEHICLES = ("vehicle", "special", "biker", "parking")


def _axis(s: Dict):
    lab = s["labels"]
    rows, cols = lab.shape
    left = -(np.arange(rows) + 0.5) / _scene.PX_PER_M - _scene.MIN_RIGHT        # row -> left (m)
    fwd = (np.arange(cols) + 0.5) / _scene.PX_PER_M + _scene.MIN_FWD             # col -> fwd (m)
    return lab, left, fwd


def _runs(mask: np.ndarray, gap: int = 2):
    """[start, end] index pairs of True runs, joining runs separated by <= gap False cells."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    out = [[idx[0], idx[0]]]
    for i in idx[1:]:
        if i - out[-1][1] <= gap + 1:
            out[-1][1] = i
        else:
            out.append([i, i])
    return out


def _cut(s: Dict, f: float, ids_road, id_mark) -> Dict:
    """One cut across the road at fwd f: road stretches and markings, as left offsets (ascending)."""
    lab, left, fwd = _axis(s)
    c = int(np.argmin(np.abs(fwd - f)))
    w = int(round(MARK_WIN_M * _scene.PX_PER_M))
    c0 = max(0, c - w)
    band = lab[:, c0:c + w + 1][::-1]                     # rows now run from right (-40) to left (+40)
    la = left[::-1]
    mark = (band == id_mark).any(axis=1)
    road = np.isin(band[:, c - c0], ids_road)
    marks = [((la[a] + la[b]) / 2, la[b] - la[a] + 1 / _scene.PX_PER_M) for a, b in _runs(mark, gap=2)]
    roads = [(la[a] - 0.125, la[b] + 0.125) for a, b in _runs(road | mark, gap=2)]
    return {"fwd": f, "marks": marks, "roads": roads}


def _lanes_in(cut: Dict, near: float) -> Optional[Dict]:
    """The road stretch at `near` (or the closest one within 1.5 m) and the lanes across it."""
    best = None
    for r0, r1 in cut["roads"]:
        d = 0.0 if r0 <= near <= r1 else min(abs(near - r0), abs(near - r1))
        if d <= 1.5 and (best is None or d < best[0]):
            best = (d, r0, r1)
    if best is None:
        return None
    _, r0, r1 = best
    bounds = [(m, True) for m, wd in cut["marks"] if r0 - 0.5 <= m <= r1 + 0.5]
    if not bounds or bounds[0][0] - r0 > 1.0:
        bounds.insert(0, (r0, False))                     # road edge without a line
    if r1 - bounds[-1][0] > 1.0:
        bounds.append((r1, False))
    lanes = []
    for (a, la), (b, lb) in zip(bounds, bounds[1:]):
        if b - a >= MIN_LANE_M:
            lanes.append({"right": round(a, 2), "left": round(b, 2), "width": round(b - a, 2),
                          "centre": round((a + b) / 2, 2), "lines": (la, lb), "wide": b - a > WIDE_LANE_M})
    return {"fwd": cut["fwd"], "road": (round(r0, 2), round(r1, 2)), "lanes": lanes}


# TransFuser's map classes (LEAD lead/common/constants.py, TransfuserBEVSemanticClass): unlabeled, road,
# lane_markers, stop_signs, vehicle, walker, obstacle, parking_vehicle, special_vehicle, biker,
# traffic_green, traffic_red_normal, traffic_red_not_normal. Everything but unlabeled lies on the road.
ON_ROAD = ("road", "stop", "vehicle", "walker", "obstacle", "biker", "traffic")


def _class_ids(s: Dict):
    """Map classes that lie on the road surface (the road itself, and road users, lights and stop
    lines drawn over it, which hide the road beneath), and the lane-marking class."""
    names = s["classes"]
    mark = names.index("lane_markers")
    return [i for i, n in enumerate(names) if i != mark and any(k in n for k in ON_ROAD)], mark


def lanes(s: Dict) -> Dict:
    """Your lane and the lanes around it, from scene.read()'s map. Ego frame: fwd ahead, left + to
    your left. Keys: found, centre_left (lane centre at fwd 0; + = it is to your left), width,
    heading_deg (+ = the lane turns left relative to your heading), radius_m (None = straight),
    centre_at {fwd: left}, followed_m (how far ahead your lane was followed), end (why it stopped),
    lane_no / n_lanes (counted from the right, 1 = rightmost), left_lanes / right_lanes (nearest
    first: width, direction, wide), road (right edge, left edge) at the reference cut, ahead_in_lane
    (nearest road user in your lane ahead), path [[fwd, left], ...] every metre (smoothed)."""
    ids_road, id_mark = _class_ids(s)
    out = {"found": False}
    cuts = {}

    def cut(f):
        if f not in cuts:
            cuts[f] = _cut(s, f, ids_road, id_mark)
        return cuts[f]

    # the lane under the car: the first of the cuts at 0-4 m with a lane containing left = 0
    start = None
    for f in (0.0, 1.0, 2.0, 3.0, 4.0):
        L = _lanes_in(cut(f), 0.0)
        if L:
            inside = [i for i, ln in enumerate(L["lanes"]) if ln["right"] - 0.3 <= 0.0 <= ln["left"] + 0.3
                      and not ln["wide"]]
            if inside:
                i = min(inside, key=lambda i: abs(L["lanes"][i]["centre"]))
                start = (f, L, i)
                break
    if start is None:
        # no marked lane under the car: a junction, an open area, or off the road
        here = _lanes_in(cut(2.0), 0.0)
        if here is None:
            out["end"] = "off_road"
            return out
        out["end"] = "junction"
        out["road_here"] = round(here["road"][1] - here["road"][0], 1)
        # the nearest marked lane ahead (the way out): first cut 5-30 m with a normal lane within 8 m sideways
        for f in np.arange(5.0, 31.0, 1.0):
            c = cut(float(f))
            for r0, r1 in c["roads"]:
                L = _lanes_in(c, (r0 + r1) / 2)
                for ln in (L or {"lanes": []})["lanes"]:
                    if not ln["wide"] and abs(ln["centre"]) <= 8.0:
                        out.setdefault("lane_entries", []).append({"fwd": float(f), "centre_left": ln["centre"], "width": ln["width"]})
            if out.get("lane_entries"):
                out["lane_entries"].sort(key=lambda e: abs(e["centre_left"]))
                break
        return out
    f0, L0, i0 = start
    w0 = L0["lanes"][i0]["width"] if not L0["lanes"][i0]["wide"] else 3.5
    track = [(f0, L0["lanes"][i0]["centre"], L0, i0)]
    misses, end = 0, None
    f = f0
    while f + STEP_M <= REACH_M:
        f += STEP_M
        pts = track[-6:]
        slope = 0.0
        if len(pts) >= 3:
            slope = float(np.polyfit([p[0] for p in pts], [p[1] for p in pts], 1)[0])
        pred = track[-1][1] + slope * (f - track[-1][0])
        L = _lanes_in(cut(f), pred)
        hit = None
        if L:
            for i, ln in enumerate(L["lanes"]):
                if ln["right"] - 0.2 <= pred <= ln["left"] + 0.2 and 0.6 * w0 <= ln["width"] <= 1.6 * w0:
                    hit = i
                    break
        if hit is not None and abs(L["lanes"][hit]["centre"] - pred) <= 0.45 * w0:
            track.append((f, L["lanes"][hit]["centre"], L, hit))
            misses = 0
            continue
        misses += 1
        if misses * STEP_M > 8.0:                          # a car's length: a box can hide the paint
            if L is None:
                end = "road"
            else:
                end = "markings"
            break
    followed = track[-1][0]
    fs = np.array([t[0] for t in track]); cs = np.array([t[1] for t in track])
    # the centre line: a local straight-line fit around each metre (+-5 m, tricube weights), which
    # follows S-bends that one curve over the whole range would cut; single bad cuts are dropped first
    keep = np.ones(len(fs), bool)
    if len(fs) >= 5:
        # drop single bad cuts against local linear interpolation of their neighbours, not raw median
        # (a raw median drops every point on a steep heading or tight curve)
        pred = cs.copy()
        for i in range(1, len(fs) - 1):
            df = fs[i + 1] - fs[i - 1]
            t = (fs[i] - fs[i - 1]) / df if abs(df) > 1e-6 else 0.5
            pred[i] = cs[i - 1] + t * (cs[i + 1] - cs[i - 1])
        keep = np.abs(cs - pred) < 0.35
        if keep.sum() < 3:
            keep = np.ones(len(fs), bool)

    def local(x, half=5.0):
        d = np.abs(fs[keep] - x)
        w = np.clip(1 - (d / half) ** 3, 0, None) ** 3
        if (w > 0).sum() < 3:
            return float(np.interp(x, fs[keep], cs[keep])), 0.0
        b, a = np.polyfit(fs[keep], cs[keep], 1, w=np.sqrt(w))
        return float(a + b * x), float(b)

    centre0, slope0 = local(0.0, half=8.0)
    path = [[float(x), round(local(float(x))[0], 2)] for x in np.arange(0.0, followed + 0.01, 1.0)]
    path[0][1] = round(centre0, 2)
    # bend: a parabola over the first 25 m (None = straight, radius above 600 m)
    near = keep & (fs <= 25.0)
    c2 = float(np.polyfit(fs[near], cs[near], 2)[0]) if near.sum() >= 8 and fs[near].max() >= 12 else 0.0
    radius = None if abs(c2) < 1 / 1200 else round(1 / (2 * abs(c2)), 0)
    at = {p[0]: p[1] for p in path}

    # reference cut for neighbours: about 8 m ahead (clear of the car's own footprint), within the track
    ref = min(track, key=lambda t: abs(t[0] - min(8.0, followed)))
    _, _, Lr, ir = ref
    lanes_r = Lr["lanes"]
    widths = [t[2]["lanes"][t[3]]["width"] for t in track if not t[2]["lanes"][t[3]]["wide"]]
    width = round(float(np.median(widths)), 2) if widths else None

    # directions and road users per lane, from the boxes
    users = {}
    for o in s.get("objects", []):
        if o.get("class") not in VEHICLES or o["fwd"] < -5 or o["fwd"] > followed + 2:
            continue
        t = min(track, key=lambda t: abs(t[0] - max(0.0, o["fwd"])))
        L, ie = t[2], t[3]
        for j, ln in enumerate(L["lanes"]):
            if ln["right"] <= o["left"] <= ln["left"]:
                yaw = abs(((o["yaw_rel_deg"] + 180) % 360) - 180)
                d = "parked" if o["class"] == "parking" else ("same" if yaw < 45 else "oncoming" if yaw > 135 else "crossing")
                users.setdefault(j - ie, []).append((o, d))
                break

    def direction(rel):
        ds = [d for _, d in users.get(rel, []) if d in ("same", "oncoming")]
        if not ds:
            return "unknown"
        return "oncoming" if ds.count("oncoming") > ds.count("same") else "your way"

    def side(idxs, rel_sign):
        res = []
        for k, j in enumerate(idxs, start=1):
            ln = lanes_r[j]
            res.append({"width": ln["width"], "wide": ln["wide"], "direction": direction(rel_sign * k),
                        "centre_left": ln["centre"]})
        return res

    ahead = [(o, d) for o, d in users.get(0, []) if o["fwd"] > 0]
    ahead.sort(key=lambda od: od[0].get("near_fwd", od[0]["fwd"]))
    out.update({
        "found": True,
        "centre_left": round(centre0, 2),
        "width": width,
        "heading_deg": round(math.degrees(math.atan(slope0)), 1),
        "radius_m": radius,
        "turns": None if radius is None else ("left" if c2 > 0 else "right"),
        "centre_at": {x: at[float(x)] for x in REPORT_AT if x <= followed},
        "followed_m": followed,
        "end": end,
        "lane_no": ir + 1,
        "n_lanes": len(lanes_r),
        "left_lanes": side(list(range(ir + 1, len(lanes_r))), +1),
        "right_lanes": side(list(range(ir - 1, -1, -1)), -1),
        "road": Lr["road"],
        "ref_fwd": ref[0],
        "lines": tuple(lanes_r[ir]["lines"]),
        "ahead_in_lane": None if not ahead else {"class": ahead[0][0]["class"], "fwd": ahead[0][0].get("near_fwd", ahead[0][0]["fwd"]),
                                                  "direction": ahead[0][1], "speed_mps": ahead[0][0].get("speed_mps")},
        "path": path,
    })
    # what lies beyond the end of the followed lane
    if end == "markings":
        far = _lanes_in(cut(min(REACH_M, followed + 4)), path[-1][1])
        if far:
            out["road_beyond"] = round(far["road"][1] - far["road"][0], 1)
    # lanes appearing or disappearing ahead
    if followed >= 33:
        t30 = min(track, key=lambda t: abs(t[0] - 30.0))
        out["n_lanes_ahead"] = (t30[0], len(t30[2]["lanes"]))
    return out


def plan(s: Dict, target_speed: float = None, spacing: float = 2.5, reach: float = 20.0,
         r: Optional[Dict] = None) -> List[List[float]]:
    """Waypoints [[fwd, left], ...] along your lane's centre for apply_plan: every `spacing` m from
    `spacing` to `reach` (default 20 m, at least target_speed * 2 s + 10 m), cut where the lane was
    followed. Empty if no lane was found. These keep you in your lane; they do not turn at junctions."""
    r = r or lanes(s)
    if not r.get("found"):
        return []
    if target_speed:
        reach = max(reach, target_speed * 2 + 10)
    reach = min(reach, max(spacing * 2, r["followed_m"]))
    pts = {p[0]: p[1] for p in r["path"]}
    out = []
    x = spacing
    while x <= reach + 1e-6:
        k = min(pts, key=lambda f: abs(f - x))
        out.append([round(x, 1), pts[k]])
        x += spacing
    return out


def _lr(x: float) -> str:
    return f"{abs(x):.2f} m to your {'left' if x > 0 else 'right'}" if abs(x) >= 0.05 else "right under you"


def text(s: Dict, r: Optional[Dict] = None) -> str:
    """A few lines describing your lane and the road, for reading before you plan."""
    r = r or lanes(s)
    rows = ["Lanes (TransFuser map; ego frame, + left = to your left):"]
    if not r.get("found"):
        if r.get("end") == "junction":
            rows.append(f"  No lane markings around you: you are in a junction or an open area (the road here is "
                        f"{r['road_here']:.0f} m across). Steer by your route points and the cameras.")
            for e in r.get("lane_entries", [])[:3]:
                rows.append(f"  A marked lane starts {e['fwd']:.0f} m ahead, its centre {_lr(e['centre_left'])} "
                            f"({e['width']:.1f} m wide).")
        else:
            rows.append("  The map shows no road under you. Steer by the cameras and your route points.")
        return "\n".join(rows)
    c = r["centre_left"]
    wtxt = f"is {r['width']:.1f} m wide" if r["width"] else "has an unclear width (a marking is missing)"
    rows.append(f"  You are in lane {r['lane_no']} of {r['n_lanes']}, counting from the right (1 = rightmost); "
                f"your lane {wtxt}.")
    if abs(c) < 0.15:
        rows.append(f"  You are centred in it (its centre is {_lr(c)}).")
    else:
        rows.append(f"  Its centre is {_lr(c)}: you are {abs(c):.2f} m {'RIGHT' if c > 0 else 'LEFT'} of centre.")
    shape = "straight" if r["radius_m"] is None else f"curving {r['turns']}, radius about {r['radius_m']:.0f} m"
    h = r["heading_deg"]
    rows.append(f"  It runs {abs(h):.1f} deg {'left' if h > 0 else 'right'} of your heading and is {shape}."
                if abs(h) >= 0.5 else f"  It runs parallel to your heading and is {shape}.")
    rows.append("  Lane centre ahead (fwd m: left m): " + "  ".join(f"{f}: {v:+.2f}" for f, v in r["centre_at"].items()))

    def neigh(lst, side, edge):
        if not lst:
            return f"  {side}: no lane; road edge {_lr(edge)}." if edge is not None else f"  {side}: no lane."
        parts = []
        for ln in lst:
            d = {"oncoming": "oncoming traffic", "your way": "traffic going your way", "unknown": "direction unknown"}[ln["direction"]]
            parts.append(f"{ln['width']:.1f} m{' (wide: a marking may be missing)' if ln['wide'] else ''}, {d}")
        return f"  {side}: {len(lst)} lane{'s' if len(lst) > 1 else ''} ({'; then '.join(parts)}), road edge {_lr(edge)}."
    rows.append(neigh(r["left_lanes"], "To your left", r["road"][1]))
    rows.append(neigh(r["right_lanes"], "To your right", r["road"][0]))
    if r.get("ahead_in_lane"):
        a = r["ahead_in_lane"]
        rows.append(f"  In your lane ahead: {a['class']} at {a['fwd']:.1f} m"
                    + (f", {a['speed_mps']:.1f} m/s" if a.get("speed_mps") is not None else "")
                    + ("" if a["direction"] in ("same",) else f" ({a['direction']})") + ".")
    f = r["followed_m"]
    if r["end"] is None:
        rows.append(f"  Your lane is followed on the map to {f:.0f} m ahead (as far as this reads).")
    elif r["end"] == "markings":
        extra = f"; there the road is {r['road_beyond']:.0f} m across (a junction or an open area)" if r.get("road_beyond") else ""
        rows.append(f"  Your lane's markings end {f:.0f} m ahead{extra}. Past that, follow your route points.")
    else:
        rows.append(f"  The road under your lane ends {f:.0f} m ahead (it turns, or a junction). Follow your route points.")
    if r.get("n_lanes_ahead") and r["n_lanes_ahead"][1] != r["n_lanes"]:
        n = r["n_lanes_ahead"][1]
        rows.append(f"  At {r['n_lanes_ahead'][0]:.0f} m the road has {n} lane{'s' if n > 1 else ''} (here {r['n_lanes']}).")
    wps = plan(s, r=r)
    if wps:
        rows.append("  Lane-centre waypoints (road.plan): " + str(wps).replace(" ", ""))
    return "\n".join(rows)
