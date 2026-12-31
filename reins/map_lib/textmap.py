"""The scene as a text map: read it, check it against the cameras, correct it, then decide from it.

In a map-first session every look comes with a map the harness made for you from perception models
(frames/frame_<step>/map.json, also printed in the reply as `map`). It is a draft: the models miss
things, misplace things and do not know what matters. Your script corrects it and adds what only you
can see, and the refined map is what you drive from.

    from lib import textmap
    m = textmap.load(frame_dir)                          # the draft map of this look
    print(m.overlay("CAM_FRONT"))                        # PNG: the map's boxes drawn on the camera image
    m.move("V2", fwd=18.5, left=-3.1)                    # correct a position (fwd, left = box centre)
    m.change("V2", speed_mps=0.0, cls="parking")         # correct anything else
    m.add("obstacle", fwd=24, left=-0.5, length=0.4, width=0.4, note="cone, first of a row")
    m.lanes(centre=0.4, left=["oncoming"], right=[])     # correct your lane and the ones beside it
    m.drop("V5", "a reflection in a shop window")
    m.note("V1", "police car, blue lights on, blocks half of my lane")
    m.say("My light is red (CAM_FRONT, near-side head). The one the map shows is for the side road.")
    print(m.save(checked="CAM_FRONT, CAM_BACK opened: V1 and V2 confirmed, nothing else on the road"))

save() writes map_<step>.txt (and .json) in your code dir and returns the refined map as text, with the
file's path on its last line. Driving commands take that path as map=...

Ego frame everywhere: fwd metres ahead, left metres to your LEFT, origin on the road under the centre
of your car. Nothing here calls a perception model: numpy for the numbers, OpenCV for the overlay.
"""
from __future__ import annotations

import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# class -> id prefix
PREFIX = {"vehicle": "V", "parking": "P", "special": "E", "biker": "B", "walker": "W", "obstacle": "X",
          "stop_sign": "S", "traffic_light": "T"}
WORDS = {"vehicle": "vehicle", "parking": "parked vehicle", "special": "emergency vehicle", "biker": "two-wheeler",
         "walker": "pedestrian", "obstacle": "obstacle", "stop_sign": "stop sign", "traffic_light": "traffic light"}
ALIASES = {"car": "vehicle", "truck": "vehicle", "bus": "vehicle", "van": "vehicle", "parked vehicle": "parking",
           "emergency vehicle": "special", "two-wheeler": "biker", "cyclist": "biker", "bicycle": "biker",
           "motorcycle": "biker", "pedestrian": "walker", "person": "walker", "cone": "obstacle",
           "stop sign": "stop_sign", "traffic light": "traffic_light"}
DIRECTIONS = ("oncoming", "your way", "unknown")
NOT_BODIES = ("stop_sign", "traffic_light")          # on the map, but nothing you can hit
DEFAULT_SIZE = {"vehicle": (4.6, 2.0), "parking": (4.6, 2.0), "special": (5.6, 2.2), "biker": (1.8, 0.7),
                "walker": (0.5, 0.5), "obstacle": (0.5, 0.5), "stop_sign": (0.5, 0.5), "traffic_light": (0.5, 0.5)}
FORMATS = ("lanes", "cuts", "ascii")
EDITABLE = ("cls", "fwd", "left", "length_m", "width_m", "yaw_rel_deg", "speed_mps")
EGO = {"front_m": 2.44, "rear_m": 2.45, "half_width_m": 0.92}
# The route beside you (route_side; the OFF THE ROUTE line, which map_builder sets). On the sensors track the plan has a
# point every 50 m (Bench2Drive; Fail2Drive 200 m), and the nav route points between two of them lie on the straight line
# from one to the next: up to 5 m inside a curve of 60 m radius. So the side is read at the plan's own points, which lie
# on the route's lane, against the bend of your lane up to them.
ROUTE_NODES_M = (-10.0, 40.0)     # plan points read from this far behind you to this far ahead (fwd)
ROUTE_STRAIGHT_M = 10.0           # past the ends of the lane the draft followed, your lane is taken straight on this far at most
ROUTE_NEAR_M, ROUTE_FAR_M = 5.0, 25.0   # with no lane known: at least three plan points this far ahead, on one straight line
ROUTE_BEND_DEG = 8.0              # as agent._where_it_ends: a sharper bend and the line no longer runs along one lane
ROUTE_HEADING_DEG = 25.0          # turned more than this from the line (in a turn), where the line runs says nothing of your lane
OFF_ROUTE_MIN_M = 2.0             # the route farther than this beside you, and farther than OFF_ROUTE_LANE x the lane's width:
OFF_ROUTE_LANE = 0.8              # a lane away (GNSS adds 0.5 m at most)
OFF_ROUTE_LOOKS = 2               # ... on this many readings in a row: one can be the middle of a lane change
OFF_ROUTE_TURN_M = 50.0           # with a command (turn, lane change) nearer than this the route may leave the lane on purpose
LIGHT_NEAR_M = 6.0                # a light state of TransFuser's road map this near its light box is the state of that box
STOP_STATES = ("red", "amber", "yellow")


def letters(i: int) -> str:
    """0 -> a, 25 -> z, 26 -> aa: names that are not track numbers."""
    return letters(i // 26 - 1) + letters(i % 26) if i >= 26 else "abcdefghijklmnopqrstuvwxyz"[i]


def speed_text(o: Dict, compact: bool = False) -> str:
    """A road user's speed and what it rests on."""
    k = o.get("track")
    if o.get("speed_mps") is None:
        return ""
    if compact:
        if not k or "speed_mps" in (o.get("mine") or ()):
            return f"{o['speed_mps']:.1f}m/s"
        if k["still_s"]:
            ge = ">=" if k["still_s"] >= k["age_s"] - 0.3 else ""
            return f"still({ge}{k['still_s']:.0f}s)"
        if k["known"]:
            return f"{o['speed_mps']:.1f}m/s({k['age_s']:.1f}s)"
        if k.get("flow"):
            return f"~{o['speed_mps']:.0f}m/s(flow)"
        return f"{o['speed_mps']:.1f}m/s(1img)"
    if not k or "speed_mps" in (o.get("mine") or ()):
        return f"{o['speed_mps']:.1f} m/s"
    if k["still_s"]:
        return f"standing still for {k['still_s']:.0f} s" + (" or more" if k["still_s"] >= k["age_s"] - 0.3 else "")
    if k["known"]:
        return f"{o['speed_mps']:.1f} m/s (measured over {k['age_s']:.1f} s)"
    if k.get("flow"):
        return f"about {o['speed_mps']:.0f} m/s (as measured for the cars before it in its lane)"
    return f"{o['speed_mps']:.1f} m/s (a guess from one image)"


# ------------------------------------------------------------------------------ geometry
def corners(o: Dict) -> np.ndarray:
    """The four corners (fwd, left) of an object's box, in order."""
    th = math.radians(float(o.get("yaw_rel_deg") or 0.0))
    c, s = math.cos(th), math.sin(th)
    hl, hw = float(o["length_m"]) / 2, float(o["width_m"]) / 2
    return np.array([[o["fwd"] + c * a - s * b, o["left"] + s * a + c * b]
                     for a, b in ((hl, hw), (hl, -hw), (-hl, -hw), (-hl, hw))], float)


def spans(o: Dict) -> Tuple[float, float, float, float]:
    """(fwd_min, fwd_max, left_min, left_max) of an object's box."""
    p = corners(o)
    return float(p[:, 0].min()), float(p[:, 0].max()), float(p[:, 1].min()), float(p[:, 1].max())


def _seg_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    t = float(np.clip(np.dot(p - a, ab) / max(float(np.dot(ab, ab)), 1e-12), 0.0, 1.0))
    return float(np.hypot(*(p - (a + t * ab))))


def poly_gap(p: np.ndarray, q: np.ndarray) -> float:
    """Distance between two convex polygons; 0 when they touch or overlap."""
    for poly in (p, q):                               # separating axes
        for i in range(len(poly)):
            e = poly[(i + 1) % len(poly)] - poly[i]
            n = np.array([-e[1], e[0]])
            a, b = p @ n, q @ n
            if a.max() < b.min() or b.max() < a.min():
                return min(min(_seg_dist(v, w[j], w[(j + 1) % len(w)]) for v in u for j in range(len(w)))
                           for u, w in ((p, q), (q, p)))
    return 0.0


def ego_box(ego: Optional[Dict] = None) -> np.ndarray:
    e = ego or EGO
    return np.array([[e["front_m"], e["half_width_m"]], [e["front_m"], -e["half_width_m"]],
                     [-e["rear_m"], -e["half_width_m"]], [-e["rear_m"], e["half_width_m"]]], float)


def gap(o: Dict, ego: Optional[Dict] = None) -> float:
    """Metres between your bodywork and an object's box, as they stand now."""
    return round(poly_gap(corners(o), ego_box(ego)), 2)


def _band(o: Dict, f0: float, f1: float) -> Optional[Tuple[float, float]]:
    """The (right, left) extent of a box within fwd f0..f1, or None where it does not reach."""
    p = corners(o)
    out = [v[1] for v in p if f0 <= v[0] <= f1]
    for i in range(4):
        a, b = p[i], p[(i + 1) % 4]
        for f in (f0, f1):
            if (a[0] - f) * (b[0] - f) < 0:
                out.append(a[1] + (f - a[0]) / (b[0] - a[0]) * (b[1] - a[1]))
    return (min(out), max(out)) if out else None


def _at(points: Sequence[Sequence[float]], f: float) -> Optional[float]:
    """left of a polyline at fwd f (None outside it; the first crossing when it doubles back)."""
    for a, b in zip(points, points[1:]):
        if min(a[0], b[0]) <= f <= max(a[0], b[0]) and a[0] != b[0]:
            return a[1] + (f - a[0]) / (b[0] - a[0]) * (b[1] - a[1])
    return None


# ------------------------------------------------------------------------------ lanes of objects
def lane_centre(m: Dict, f: float) -> Optional[float]:
    """Where the centre of YOUR lane is at fwd f (negative = behind you), as far as it was followed."""
    return _at((m.get("lane") or {}).get("path") or [], f)


def lane_band(m: Dict, k: int) -> Tuple[float, float]:
    """(offset of lane k's centre from the centre of your lane, its width). A neighbour the map measured
    has its own (a missing line makes one wide lane); otherwise lanes lie side by side."""
    ln = m["lane"]
    edge, sign = ln["width"] / 2, 1 if k > 0 else -1
    off, w = 0.0, ln["width"]
    for side in ((ln.get("left_lanes") if k > 0 else ln.get("right_lanes")) or [])[:abs(k)]:
        w = float(side.get("width") or ln["width"])
        off = float(side["offset"]) if side.get("offset") is not None else sign * (edge + w / 2)
        edge = abs(off) + w / 2
    return off, w


def lanes_of(m: Dict, o: Dict) -> Optional[List[Tuple[int, float]]]:
    # Read in slices along the body: a long or turned vehicle can stand in one lane and reach into another.
    """[(lane, overlap_m)] an object's box covers: 0 = your lane, +1 = the next lane to your left,
    -1 = to your right. [] = in none of the lanes the map found (verge, side road, or a lane it missed). None = your
    lane is not known at that distance."""
    ln = m.get("lane") or {}
    width, path = ln.get("width"), ln.get("path") or []
    f0, f1, _, _ = spans(o)
    if not width or len(path) < 2:
        return None
    f0, f1 = max(f0, path[0][0]), min(f1, path[-1][0])          # the part of the body beside the known lane
    if f0 > f1:
        return None
    best: Dict[int, float] = {}
    bands = {k: lane_band(m, k) for k in range(-len(ln.get("right_lanes") or []), len(ln.get("left_lanes") or []) + 1)}
    n = max(1, int(math.ceil((f1 - f0) / 0.5)))
    for i in range(n):
        a, z = f0 + (f1 - f0) * i / n, f0 + (f1 - f0) * (i + 1) / n
        c, b = lane_centre(m, (a + z) / 2), _band(o, a, z)
        if c is None or b is None:
            continue
        for k, (off, w) in bands.items():
            ov = min(c + off + w / 2, b[1]) - max(c + off - w / 2, b[0])
            if ov > best.get(k, 0.0):
                best[k] = ov
    thin = min(0.15, 0.5 * float(o["width_m"]), 0.5 * float(o["length_m"]))
    return [(k, round(ov, 1)) for k, ov in sorted(best.items()) if ov > thin]


def route_gap(m: Dict, o: Dict) -> Optional[float]:
    """Metres from an object's box to the line through your route points (0 = the line crosses it)."""
    r = [[0.0, 0.0]] + [list(p) for p in m.get("route") or []]
    if len(r) < 2:
        return None
    q = corners(o)
    return min(poly_gap(np.array([a, b, b], float), q) for a, b in zip(r, r[1:]))


def off_route(m: Dict, z: Dict) -> Optional[float]:
    """Metres from a stop zone's centre to the line through your route points."""
    r = [[0.0, 0.0]] + [list(p) for p in m.get("route") or []]
    if len(r) < 2:
        return None
    a, b = np.array(r[-2], float), np.array(r[-1], float)             # beyond the last point the road goes on
    r.append(list(b + (b - a) / max(float(np.hypot(*(b - a))), 1e-6) * 40.0))
    p = np.array([z["fwd"], z["left"]], float)
    return round(min(_seg_dist(p, np.array(a, float), np.array(b, float)) for a, b in zip(r, r[1:])), 1)


def _lane_at(m: Dict, f: float) -> Optional[Tuple[float, float]]:
    """(left, slope) of your lane's centre at fwd f: as the draft followed it, or straight on from the nearer end of what it
    followed, for ROUTE_STRAIGHT_M at most and within ROUTE_STRAIGHT_M of you."""
    path = (m.get("lane") or {}).get("path") or []
    if len(path) < 2:
        return None
    if path[0][0] <= f <= path[-1][0]:
        a, b = _at(path, max(f - 1.0, path[0][0])), _at(path, min(f + 1.0, path[-1][0]))
        span, c = min(f + 1.0, path[-1][0]) - max(f - 1.0, path[0][0]), _at(path, f)
        return None if c is None else (c, (b - a) / span if a is not None and b is not None and span > 0 else 0.0)
    end, nxt = (path[0], path[1]) if f < path[0][0] else (path[-1], path[-2])
    if abs(f - end[0]) > ROUTE_STRAIGHT_M or abs(f) > ROUTE_STRAIGHT_M or end[0] == nxt[0]:
        return None
    slope = (end[1] - nxt[1]) / (end[0] - nxt[0])
    return end[1] + slope * (f - end[0]), slope


def route_side(m: Dict, nodes: Sequence[Sequence[float]] = ()) -> Optional[float]:
    """Metres from your car to your route, + = it runs to your LEFT. nodes: [fwd, left] of the route plan's own points,
    which lie on the route's lane. Read at the nearest one within ROUTE_NODES_M where your lane is known: its left, less
    how far your lane bends between you and it, taken across the lane. With no lane known: the line through at least
    three plan points ROUTE_NEAR_M..ROUTE_FAR_M ahead (a dense plan), where it is straight and roughly along your
    heading. Else None."""
    here, best = _lane_at(m, 0.0), None
    for f, l in ((float(q[0]), float(q[1])) for q in nodes or []):
        there = _lane_at(m, f) if ROUTE_NODES_M[0] <= f <= ROUTE_NODES_M[1] else None
        if here is not None and there is not None and (best is None or abs(f) < best[0]):
            best = (abs(f), (l - (there[0] - here[0])) / math.hypot(1.0, there[1]))
    if best is not None:
        return round(best[1], 2)
    p = [np.array(q[:2], float) for q in nodes or [] if ROUTE_NEAR_M <= math.hypot(q[0], q[1]) <= ROUTE_FAR_M]
    if len(p) < 3:                                  # two points of a sparse plan: a chord, inside any curve between them
        return None
    for a, b, c in zip(p, p[1:], p[2:]):
        u, v = b - a, c - b
        if abs(math.degrees(math.atan2(u[0] * v[1] - u[1] * v[0], float(u @ v)))) > ROUTE_BEND_DEG:
            return None
    d = p[-1] - p[0]
    if float(np.hypot(*d)) < 1.0 or abs(math.degrees(math.atan2(d[1], d[0]))) > ROUTE_HEADING_DEG:
        return None
    d = d / float(np.hypot(*d))
    return round(float(d[0] * p[0][1] - d[1] * p[0][0]), 2)


def off_route_line(m: Dict) -> Optional[str]:
    o = m.get("off_route")
    if not o:
        return None
    return (f"!! OFF THE ROUTE: the route runs {abs(o['side_m']):.1f} m to your {'LEFT' if o['side_m'] > 0 else 'RIGHT'} "
            f"(measured {o['looks']} times in a row) and no turn is due: "
            "you are not in the route's lane. If you pulled over (to yield, or out of a parking place), you are on the shoulder "
            "even where its lines make it look like a lane, and the shoulder is scored as outside the lanes. Move back to the "
            "route's lane as soon as nothing blocks it.")


def outside(m: Dict) -> bool:
    """True when your car's centre is NOT inside the lane the map follows (crossing a line, or the map
    picked the lane beside you)."""
    c, w = lane_centre(m, 0.0), (m.get("lane") or {}).get("width")
    return c is not None and bool(w) and abs(c) > w / 2


def lane_name(m: Dict, k: int) -> str:
    if k == 0:
        return "the followed lane" if outside(m) else "your lane"
    return f"{'left' if k > 0 else 'right'} lane {abs(k)}"


def _where(m: Dict, o: Dict) -> str:
    ls = lanes_of(m, o)
    if ls is None:                                    # no lane to relate it to: relate it to the route
        g = route_gap(m, o) if o["fwd"] > 0 else None
        return "" if g is None or g > 3 else "on your route line" if g < 0.05 else f"{g:.1f} m beside your route line"
    if not ls:
        return "in none of the lanes found"
    ls = sorted(ls, key=lambda t: -t[1])
    s = "in " + lane_name(m, ls[0][0])
    for k, ov in ls[1:]:
        s += f" and {ov:.1f} m into {lane_name(m, k)}"
    return s


def _facing(o: Dict) -> str:
    if o["cls"] in ("obstacle", "walker") + NOT_BODIES:
        return ""
    if o.get("yaw_rel_deg") is None:
        return "heading unknown"
    y = ((float(o["yaw_rel_deg"]) + 180) % 360) - 180
    if abs(y) < 30:
        return "facing your way"
    if abs(y) > 150:
        return "facing you"
    return f"across, nose to your {'left' if y > 0 else 'right'} ({y:+.0f} deg)"


# ------------------------------------------------------------------------------ your traffic light
def _in_your_lane(m: Dict, o: Dict) -> Optional[float]:
    """How much a TransFuser traffic_light box lies in your lane, when it is ahead of ego and mostly in your lane (the
    box of the lane beside yours reaches into yours): its overlap, or minus its gap to your route line where your lane
    is not known. None when it is behind you or not in your lane."""
    if o["cls"] != "traffic_light" or "TransFuser" not in str(o.get("by") or ""):
        return None
    if spans(o)[1] <= 0.0:
        return None
    ls = lanes_of(m, o)
    if ls is None:
        g = route_gap(m, o)
        return -g if g is not None and g < 1.0 else None
    k, ov = max(ls, key=lambda q: q[1], default=(None, 0.0))
    return float(ov) if k == 0 else None


def own_light(m: Dict, o: Dict) -> bool:
    """TransFuser's traffic_light box in your lane. It is not a signal head: TransFuser draws it where your lane stops
    for a red or amber light of its own (never for a green one), around the stop line. Drivers took it for a head on
    the mast above, dropped it, and watched the cross road's head instead. TransFuser draws one box per lane: of those
    at the nearest stop line ahead in your lane, only the one that lies most in it is yours."""
    mine = _in_your_lane(m, o)
    if mine is None:
        return False
    my_fwd = float(o["fwd"])
    before = True
    for q in m.get("objects") or []:
        if q is o:
            before = False
            continue
        other = _in_your_lane(m, q)
        if other is None:
            continue
        df = float(q["fwd"]) - my_fwd
        if df < -6.0:                               # another stop line clearly nearer ahead beats this one
            return False
        if abs(df) <= 6.0 and (other > mine or (before and other == mine)):   # same stop line: most in lane, then first
            return False
    return True


def _light_in_your_lane(m: Dict, d: Dict) -> bool:
    sp = _spot(d)
    if sp["fwd"] <= 0.0:
        return False
    ls = lanes_of(m, sp)
    if ls is None:
        g = route_gap(m, sp)
        return g is not None and g < 1.0
    k, _ = max(ls, key=lambda q: q[1], default=(None, 0.0))
    return k == 0


def _box_state(m: Dict, o: Dict) -> str:
    near = [d for d in m.get("lights") or [] if not d.get("by") and math.hypot(d["fwd"] - o["fwd"], d["left"] - o["left"]) < LIGHT_NEAR_M]
    if not near:
        return "RED or AMBER"
    state = str(min(near, key=lambda d: math.hypot(d["fwd"] - o["fwd"], d["left"] - o["left"]))["state"])
    return state.upper() if state in STOP_STATES else f"RED or AMBER (its road map shows {state} there: look at your lane's head)"


def draft_light(m: Dict) -> Optional[Dict]:
    """What the draft says of YOUR light when it says red: {"where": ...}, else None."""
    for o in m.get("objects") or []:
        if own_light(m, o):
            f0, f1, _, _ = spans(o)
            st = _box_state(m, o)
            return {"state": "RED or AMBER" if st.startswith("RED or AMBER") else st, "where": f"its stop line at fwd {f0:.1f}..{f1:.1f}, in your lane"}
    for d in m.get("lights") or []:
        if not d.get("by") and not d.get("cam") and d.get("source") != "lights" and d["state"] in STOP_STATES and _light_in_your_lane(m, d):
            return {"state": d["state"].upper(), "where": f"at fwd {d['fwd']:.1f}, in your lane"}
    return None


def light_doubt(m: Dict) -> Optional[str]:
    """A refined map that says green (or unknown, or has no light) where the draft read red for your lane, with no word on
    which head. A driver once took the cross road's head for its own, and went on that head's green through its red."""
    was = m.get("draft_light")
    if not m.get("checked") or not was:
        return None
    lights = m.get("lights") or []
    by_driver = [d for d in lights if d.get("by")]
    if by_driver:
        states = [str(d.get("state", "")).lower() for d in by_driver]
        if any(s in x for x in states for s in STOP_STATES):
            return None
        if any(str(d.get("head") or "").strip() for d in by_driver):
            return None
        green = any("green" in x for x in states)
        now = "says green" if green else f"says {states[0]}" if states and states[0] else "has no light"
    else:
        own_draft = [d for d in lights if _light_in_your_lane(m, d)]
        own_states = [str(d.get("state", "")).lower() for d in own_draft]
        if any(own_light(m, o) for o in m["objects"]) or any(s in x for x in own_states for s in STOP_STATES):
            return None
        green = any("green" in x for x in own_states)
        now = "says green" if green else f"says {own_states[0]}" if own_states and own_states[0] else "has no light"
    return (f"!! YOUR LIGHT: the draft read {was['state']} for your lane ({was['where']}) and this map {now}. Your head hangs "
            "over YOUR lane or faces you square-on; a head you see side-on, or on the near corner for the cross road, is not "
            "yours. Go on green only once you see it on your own head, and say which: m.light(\"green\", fwd, left, "
            "head=\"where it hangs, why it is yours\").")


def _spot(d: Dict) -> Dict:
    return {"cls": "traffic_light", "fwd": float(d["fwd"]), "left": float(d["left"]), "length_m": 0.5, "width_m": 0.5, "yaw_rel_deg": 0.0}


def light_line(m: Dict, d: Dict) -> str:
    if m.get("compact"):
        if d.get("by"):
            return f"  light: {d['state']} f={d['fwd']:.1f} l={d['left']:+.1f} (you{': ' + d['head'] if d.get('head') else ''})"
        if d.get("source") == "lights" or d.get("cam"):
            sure = "" if d["state"] == "unknown" else f"({d.get('state_conf', 0.0):.2f}{',tiny' if d.get('lamp_px', 99) < 12 else ''})"
            night = ",night" if d.get("night") else ""
            up = f" u={d['up']:.0f}" if d.get("up") is not None else ""
            bearing = f" b={d['bearing_deg']:+.0f}°" if d.get("bearing_deg") is not None else ""
            return f"  light: {d['state']}{sure} ~f={d['fwd']:.0f} l={d['left']:+.0f}{up}{bearing} [{d.get('cam', 'lights')}{night}]"
        w = _where(m, _spot(d))
        return f"  light: {d['state']} f={d['fwd']:.1f} l={d['left']:+.1f}" + (f" {w}" if w else "") + " (TFv6 stop line)"
    if d.get("by"):
        return (f"  light: {d['state']} at fwd {d['fwd']:.1f}, left {d['left']:+.1f}"
                f" (set by you{': ' + d['head'] if d.get('head') else ''})")
    if d.get("source") == "lights" or d.get("cam"):
        sure = "" if d["state"] == "unknown" else f" ({d.get('state_conf', 0.0):.2f}{', tiny: look' if d.get('lamp_px', 99) < 12 else ''})"
        night = ", night: check sheet" if d.get("night") else ""
        up = f", up {d['up']:.0f} m" if d.get("up") is not None else ""
        bearing = f", bearing {d['bearing_deg']:+.0f} deg" if d.get("bearing_deg") is not None else ""
        return (f"  light: {d['state']}{sure} at ~fwd {d['fwd']:.0f}, left {d['left']:+.0f}{up}{bearing} "
                f"[{d.get('cam', 'lights')}{night}; none is marked as yours]")
    s = f"  light: {d['state']} at fwd {d['fwd']:.1f}, left {d['left']:+.1f}"
    w = _where(m, _spot(d))
    return s + (f", {w}" if w else "") + " (a stop line on TransFuser's road map: not a signal head)"


# ------------------------------------------------------------------------------ text
def _ordered(m: Dict) -> List[Dict]:
    return sorted(m["objects"], key=lambda o: (o["cls"] in NOT_BODIES, gap(o, m.get("ego"))))


def _compact_select(m: Dict, objs: List[Dict], limit: int) -> Tuple[List[Dict], List[Dict]]:
    """Keep up to `limit` objects prioritizing own_light, your lane (k=0), adjacent lanes (|k|<=1), then nearest."""
    if len(objs) <= limit:
        return objs, []
    def prio(o: Dict) -> Tuple[int, float]:
        if own_light(m, o):
            return (0, gap(o, m.get("ego")))
        ls = lanes_of(m, o)
        if ls:
            ks = [k for k, _ in ls]
            if 0 in ks:
                return (1, gap(o, m.get("ego")))
            if any(abs(k) == 1 for k in ks):
                return (2, gap(o, m.get("ego")))
        return (3, gap(o, m.get("ego")))
    picked_ids = {id(o) for o in sorted(objs, key=prio)[:limit]}
    # Also ensure own_light is never cut off
    for o in objs:
        if own_light(m, o):
            picked_ids.add(id(o))
    kept = [o for o in objs if id(o) in picked_ids]
    rest = [o for o in objs if id(o) not in picked_ids]
    return kept, rest


def object_lines(m: Dict, limit: int = 14) -> List[str]:
    objs = _ordered(m)
    compact = bool(m.get("compact"))
    if compact:
        eff_limit = min(limit, 10)
        shown, rest = _compact_select(m, objs, eff_limit)
        rows = [f"OBJECTS ({len(objs)}, gap-sorted):"]
        for o in shown:
            f0, f1, l0, l1 = spans(o)
            if own_light(m, o):
                rows.append(
                    f"  {o['id']:<3} YOUR LIGHT (TFv6 stop line, NOT head): {_box_state(m, o)} "
                    f"f={f0:.1f}..{f1:.1f} l={l0:+.1f}..{l1:+.1f} [{o['by']}] — drop only if own head is green"
                )
                rows += [f"      - {n}" for n in o.get("notes") or []]
                continue
            bits = [f"{o['id']:<3} {WORDS.get(o['cls'], o['cls'])} f={f0:.1f}..{f1:.1f} l={l0:+.1f}..{l1:+.1f}"]
            w = _where(m, o)
            if w:
                bits.append(w)
            fc = _facing(o)
            if fc:
                bits.append(fc)
            if o.get("speed_mps") is not None and o["cls"] not in ("obstacle",) + NOT_BODIES:
                bits.append(speed_text(o, compact=True) + (" braking" if o.get("braking") and not (o.get("track") or {}).get("still_s") else ""))
            if o["cls"] not in NOT_BODIES:
                bits.append(f"gap {gap(o, m.get('ego')):.1f}m")
            if o.get("by"):
                bits.append(f"[{o['by']}]")
            rows.append("  " + "; ".join(bits))
            rows += [f"      - {n}" for n in o.get("notes") or []]
        if rest:
            rows.append(f"  ... +{len(rest)} far: " + ", ".join(f"{o['id']}({o['fwd']:.0f},{o['left']:+.0f})" for o in rest[:12]))
        if not objs:
            rows.append("  none seen")
        if m.get("lights_sheet") and any(d.get("source") == "lights" or d.get("cam") for d in m.get("lights") or []):
            rows.append(f"  traffic lights (CAM_TELE/CAM_LIGHTS; open {m['lights_sheet']} in frames_dir before trusting colour):")
        rows += [light_line(m, d) for d in m.get("lights") or []]
        return rows
    rows = [f"OBJECTS ({len(objs)}; smallest gap to your bodywork first; spans are of the body, + = left):"]
    mine = [o for o in objs[limit:] if own_light(m, o)]           # your light is never cut off
    for o in objs[:limit] + mine:
        f0, f1, l0, l1 = spans(o)
        if own_light(m, o):
            rows.append(f"  {o['id']:<3} YOUR LIGHT, as TransFuser reads it: {_box_state(m, o)}; where your lane stops for it: "
                        f"fwd {f0:.1f}..{f1:.1f}, left {l0:+.1f}..{l1:+.1f}; [{o['by']}]")
            rows.append("      - not a signal head, and not on the image: TransFuser marks here the stop line of the light that "
                        "applies to your lane, and only when it is red or amber. Drop it only if your own lane's head shows green.")
            rows += [f"      - {n}" for n in o.get("notes") or []]
            continue
        bits = [f"{o['id']:<3} {WORDS.get(o['cls'], o['cls'])}", f"fwd {f0:.1f}..{f1:.1f}", f"left {l0:+.1f}..{l1:+.1f}"]
        bits += [b for b in (_where(m, o), _facing(o)) if b]
        if o.get("speed_mps") is not None and o["cls"] not in ("obstacle",) + NOT_BODIES:
            bits.append(speed_text(o) + (" braking" if o.get("braking") and not (o.get("track") or {}).get("still_s") else ""))
        if o["cls"] not in NOT_BODIES:
            bits.append(f"gap {gap(o, m.get('ego')):.1f} m")
        if o.get("by"):
            bits.append(f"[{o['by']}]")
        rows.append("  " + "; ".join(bits))
        rows += [f"      - {n}" for n in o.get("notes") or []]
    rest = [o for o in objs[limit:] if o not in mine]
    if rest:
        rows.append(f"  ... {len(rest)} more, farther away: "
                    + ", ".join(f"{o['id']} at ({o['fwd']:.0f},{o['left']:+.0f})" for o in rest[:12]))
    if not objs:
        rows.append("  none seen")
    if m.get("lights_sheet") and any(d.get("source") == "lights" or d.get("cam") for d in m.get("lights") or []):
        rows.append(f"  traffic lights (SAM 3 + Depth Pro 2 on CAM_TELE/CAM_LIGHTS; enlarged sheet: {m['lights_sheet']} in frames_dir — open before trusting a colour):")
    rows += [light_line(m, d) for d in m.get("lights") or []]
    return rows


ASIDE = "      - "                              # what follows from the rest of the map, under the fixed line of a zone


def zone_lines(m: Dict) -> List[str]:
    """The stop zones, as measured and remembered by the harness. These lines go into your refined map as they are."""
    rows = []
    for z in m.get("stop_zones") or []:
        d, t, need, state = z["closest_stop_m"], z["stood_s"], z["need_m"], z["state"]
        aside = z.get("off_route_m") is not None and z["off_route_m"] > 4.0 and (z["fwd"] > 0 or abs(z["left"]) > 4.0)
        s = f"  {z['id']} centre at fwd {z['fwd']:.1f}, left {z['left']:+.1f}; seen in {z['looks']} look{'s' if z['looks'] > 1 else ''}"
        s += "" if z["seen_now"] else ", not in this one (its place is carried by your own motion)"
        if state == "light":
            s += "; NO STOP OWED HERE: a traffic light stands at it, and the light alone decides."
        elif state == "done":
            s += f"; DONE: you stood still {t:.1f} s, {d:.1f} m from the centre. The sign is settled; a light, or traffic with priority, can still hold you."
        elif state == "passed":
            s += "; PASSED: it is behind you" + (f" (closest stop {d:.1f} m from the centre)" if d is not None else "") + ". Nothing more to do for it: do not stop for it, go on as traffic allows."
        elif aside:
            s += f"; {z['off_route_m']:.0f} m beside your route line, so probably another road's: stop for it only if your own path crosses it."
        elif state == "doubt":
            s += "; DOUBTFUL: one weak sighting. Look for a stop sign on the cameras; if there is one, stop here."
        elif state == "lost":
            s += (f"; DOUBTFUL: the last looks did not show it where it should be. A vehicle may stand on it, or it is not there: check the "
                  f"cameras for a stop sign. If there is one, stop_at={z['id']}.")
        elif d is not None and d < 12.0:
            s += (f"; NOT DONE: your closest stop was {d:.1f} m from the centre, and only within {need:.1f} m is it sure to count. "
                  f"Move up with stop_at={z['id']}.")
        else:
            s += f"; NOT DONE: you have not stopped there yet. stop_at={z['id']} does it."
        if "NOT DONE" in s and any(math.hypot(q["fwd"] - z["fwd"], q["left"] - z["left"]) < 8.0 for q in m.get("lights") or []):
            rows += [s, f"{ASIDE}the map also shows a light at {z['id']}: if you see one for your lane, the light decides, so no stop on green."]
            continue
        rows.append(s)
    header = ("STOP ZONES (fixed, road stop area):" if m.get("compact")
              else "STOP ZONES (the piece of road in the lane where a stop for a stop sign is judged; NOT the sign's pole, which stands elsewhere. Fixed: you cannot move them):")
    return [header] + rows if rows else []


def road_lines(m: Dict) -> List[str]:
    ln = m.get("lane") or {}
    if not ln.get("path"):
        return ["ROAD: " + (ln.get("why") or "no lane found under you; use the cameras and your route points.")]
    n_r, n_l = len(ln.get("right_lanes") or []), len(ln.get("left_lanes") or [])
    c = lane_centre(m, 0.0)
    centre_tol = 0.25 if m.get("alpasim") else 0.15
    off = "your position in it is not known" if c is None else "you are centred in it" if abs(c) < centre_tol else f"you are {abs(c):.2f} m {'right' if c > 0 else 'left'} of its centre"
    if outside(m):
        rows = [f"ROAD: the map follows lane {n_r + 1} of {n_r + n_l + 1} counted from the right ({ln['width']:.1f} m wide), but your "
                f"car is NOT inside it: its centre is {abs(c):.2f} m to your {'left' if c > 0 else 'right'}. You are crossing a line, "
                "or it is the lane beside you: CAM_FRONT decides."]
    else:
        rows = [f"ROAD: you are in lane {n_r + 1} of {n_r + n_l + 1} counted from the right; your lane is "
                f"{ln['width']:.1f} m wide; {off}."]
    if ln.get("extended_from") is not None and c is not None:
        rows.append(f"  (estimated: your lane points start {ln['extended_from']:.0f} m ahead and were extended back to you)")
    end = ln["path"][-1][0]
    rows.append("  lane centre ahead (fwd: left): " + "  ".join(
        f"{f}: {v:+.1f}" for f in (5, 10, 15, 20, 30, 40) for v in [_at(ln["path"], f)] if v is not None))
    rows.append(f"  followed to {end:.0f} m ahead" + {"markings": "; its markings end there (a junction or an open area)",
                                                      "centerlines": "; its centreline ends there (a junction or an open area)",
                                                      "road": "; the road under it ends there (a bend or a junction)",
                                                      "range": " (the marking finder looks no farther)"}.get(ln.get("end"), "") + ".")
    return rows


def _free(m: Dict, k: int) -> str:
    """One lane, from near to far: who is in it and the clear stretches between them."""
    ln = m["lane"]
    back, reach = max(-25.0, ln["path"][0][0]), min(45.0, ln["path"][-1][0])
    items = []
    for o in m["objects"]:
        if o["cls"] in NOT_BODIES:
            continue
        hit = [ov for j, ov in (lanes_of(m, o) or []) if j == k]
        f0, f1, _, _ = spans(o)
        if hit and f1 > back and f0 < reach:
            items.append((f0, f1, o, hit[0]))
    items.sort(key=lambda t: t[0])
    parts, at = [], back
    for f0, f1, o, ov in items:
        if f0 - at > 1.0:
            parts.append(f"clear {at:.0f}..{f0:.0f}")
        full = ov >= 0.6 * min(float(o["width_m"]), lane_band(m, k)[1])
        parts.append(f"{o['id']} {f0:.1f}..{f1:.1f}" + ("" if full else f" (only {ov:.1f} m inside)"))
        at = max(at, f1)
    if reach - at > 1.0:
        parts.append(f"clear {at:.0f}..{reach:.0f}")
    return " | ".join(parts)


def lane_lines(m: Dict) -> List[str]:
    """Format `lanes`: each lane as a line you read from behind you to ahead of you."""
    ln = m.get("lane") or {}
    if not ln.get("path") or not ln.get("width"):
        return ["LANES: not available here (no lane under you). Use the object spans and CUTS."] + cut_lines(m)
    e = m.get("ego") or EGO
    rows = [f"LANES (left->right, fwd m; ego {-e['rear_m']:.1f}..{e['front_m']:.1f}):" if m.get("compact")
            else "LANES (leftmost first; each read along the road, from behind you to ahead, fwd in metres; you cover -2.4..2.4):"]
    left, right = ln.get("left_lanes") or [], ln.get("right_lanes") or []
    for k in range(len(left), -len(right) - 1, -1):
        side = left[k - 1] if k > 0 else right[-k - 1] if k < 0 else None
        d = {"oncoming": ", oncoming", "your way": ", your way"}.get((side or {}).get("direction"), "" if k == 0 else ", direction unknown")
        c = lane_centre(m, 0.0)
        at = "centre not known beside you" if c is None else f"centre {c + lane_band(m, k)[0]:+.1f}"
        if side and side.get("wide"):
            d += f", {side['width']:.1f} m wide: a line is probably missing, it may be two lanes"
        rows.append(f"  {lane_name(m, k).upper() if k == 0 else lane_name(m, k)} ({at}{d}): {_free(m, k)}")
    out = [o["id"] for o in _ordered(m) if lanes_of(m, o) == []]
    if out:
        rows.append("  in none of these (verge, side road, or a lane the map missed): " + ", ".join(out))
    unk = [o["id"] for o in _ordered(m) if lanes_of(m, o) is None]
    if unk:
        rows.append("  beyond where your lane was followed: " + ", ".join(unk))
    return rows


def cut_lines(m: Dict) -> List[str]:
    """Format `cuts`: what lies across the road at each distance, from your left to your right."""
    cuts = m.get("cuts") or []
    rows = ["CUTS (what lies across the road at each distance, read from your LEFT to your RIGHT; numbers are left offsets in m):"]
    half = 2.5
    for c in sorted(cuts, key=lambda c: -c["fwd"]):
        f = c["fwd"]
        items = [(x, f"line {x:+.1f}") for x in c.get("lines") or []]
        items += [(x, f"centre {x:+.1f}") for x in c.get("centres") or []]
        if c.get("road"):
            items += [(c["road"][1], f"road edge {c['road'][1]:+.1f}"), (c["road"][0], f"road edge {c['road'][0]:+.1f}")]
        r = _at([[0.0, 0.0]] + list(m.get("route") or []), f) if f > 0 else None
        if r is not None:
            items.append((r, f"route {r:+.1f}"))
        for o in m["objects"]:
            b = _band(o, f - half, f + half)
            if b and abs(o["left"]) < 25:
                items.append((b[1], f"{o['id']} {b[1]:+.1f}..{b[0]:+.1f}"))
        if abs(f) < half:
            h = (m.get("ego") or EGO)["half_width_m"]
            items.append((h, f"YOU {h:+.1f}..{-h:+.1f}"))
        items.sort(key=lambda t: -t[0])
        rows.append(f"  {f:+3.0f} m: " + (" | ".join(t for _, t in items) if items else "nothing on the map"))
    return rows


def ascii_lines(m: Dict) -> List[str]:
    """Format `ascii`: a top-down grid, forward up, left on the left, with object ids in the cells."""
    g = m.get("grid")
    if not g:
        return ["GRID: not available."]
    cells = [list(r) for r in g["rows"]]
    fwds = [g["ahead_m"] - i * g["fwd_step"] for i in range(len(cells))]
    lefts = [g["left_m"] - i * g["left_step"] for i in range(len(cells[0]))]
    r = [[0.0, 0.0]] + [list(p) for p in m.get("route") or []]
    w = max([2] + [len(o["id"]) for o in m["objects"]])            # every cell as wide as the longest id
    grid = [[f"{c:>{w}}" for c in row] for row in cells]
    for i, f in enumerate(fwds):
        x = _at(r, f) if f > 0 else None
        j = None if x is None else int(round((lefts[0] - x) / g["left_step"]))
        if j is not None and 0 <= j < len(lefts):
            grid[i][j] = f"{'*':>{w}}"
    for o in reversed(_ordered(m)):
        for i, f in enumerate(fwds):
            b = _band(o, f - g["fwd_step"] / 2, f + g["fwd_step"] / 2)
            if b is None:
                continue
            js = [j for j, x in enumerate(lefts) if b[0] - g["left_step"] / 2 <= x <= b[1] + g["left_step"] / 2]
            for j in js:
                grid[i][j] = f"{o['id']:>{w}}"
    for i, f in enumerate(fwds):
        if abs(f) <= g["fwd_step"] / 2 + 1e-6:
            grid[i][int(round(lefts[0] / g["left_step"]))] = f"{'@':>{w}}"
    has_centre = any(":" in row for row in g["rows"])
    line_key = ": lane centreline" if has_centre else "| lane line"
    rows = [f"GRID ({g['fwd_step']:g} m per row, {g['left_step']:g} m per column; forward is up; @ you, * route, {line_key}, "
            f"# road, . {g.get('blank', 'off the road')}, V1 = object id):",
            "   left  " + " ".join(f"{int(x):>{w}}" for x in lefts)]
    for f, row in zip(fwds, grid):
        rows.append(f"  {f:+5.1f} " + " ".join(row))
    return rows


def _class(cls: str) -> str:
    c = ALIASES.get(str(cls).strip().lower(), str(cls).strip().lower())
    if c not in PREFIX:
        raise ValueError(f"cls must be one of {sorted(PREFIX)} (or {sorted(ALIASES)})")
    return c


def _format_rear_alert(ra: Dict[str, Any], *, short: bool = False) -> str:
    left_s = ""
    if ra.get("left_m") is not None and abs(float(ra["left_m"])) >= 1.2:
        left_s = f", left {float(ra['left_m']):+.1f}m"
    if ra.get("closing_mps") is None:
        tail = " — check REAR cams before slowing" if not short else ""
        return f"REAR: {ra['id']} gap {float(ra['gap_m']):.1f}m behind{left_s} (speed unmeasured){tail}"
    if short:
        return (f"REAR: {ra['id']} gap {float(ra['gap_m']):.1f}m{left_s}, "
                f"closing +{float(ra['closing_mps']):.1f}m/s (TTC {float(ra['ttc_s']):.1f}s)")
    return (f"REAR: {ra['id']} gap {float(ra['gap_m']):.1f}m{left_s}, closing +{float(ra['closing_mps']):.1f}m/s "
            f"(~{float(ra['speed_mps']):.1f}m/s, TTC {float(ra['ttc_s']):.1f}s) — do not brake needlessly or crawl")


_GAMMA_22_LUT = np.array([round(255.0 * (i / 255.0) ** (1.0 / 2.2)) for i in range(256)], dtype=np.uint8)


def _auto_enhance_image(img: np.ndarray) -> np.ndarray:
    """Auto-brighten dark/night scenes and apply luminance-only local shadow-lift (YCrCb CLAHE)
    for daytime underpasses/tunnels without overexposing bright sky or altering colors."""
    import cv2

    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    step = 4 if min(h, w) >= 240 else 1
    sub = img[::step, ::step]
    v_sub = sub.max(axis=2) if sub.ndim == 3 else sub
    valid = v_sub[v_sub > 5]
    if not valid.size:
        return img
    if float(np.median(valid)) < 55.0:
        return cv2.LUT(cv2.GaussianBlur(img, (3, 3), 0), _GAMMA_22_LUT)
    if img.ndim != 3 or img.shape[2] != 3 or float(np.percentile(valid, 90)) < 130.0:
        return img
    sh, sw = v_sub.shape[:2]
    roi = v_sub[int(0.30 * sh):int(0.85 * sh), int(0.10 * sw):int(0.90 * sw)]
    roi_valid = roi[roi > 5]
    if roi_valid.size < 32 or float((roi_valid < 45).mean()) < 0.12 or float(np.percentile(roi_valid, 15)) >= 40.0:
        return img
    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[..., 0]
    tile = (4, 4) if min(h, w) < 240 else (8, 8)
    y_gamma = _GAMMA_22_LUT[y_ch]
    y_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=tile).apply(y_gamma)
    y_lifted = cv2.addWeighted(y_gamma, 0.5, y_clahe, 0.5, 0)
    small = cv2.resize(y_ch, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (11, 11), 0)
    y_blur = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    diff = np.maximum(0, y_lifted.astype(np.int16) - y_ch.astype(np.int16))
    w_q = np.clip((115 - y_blur.astype(np.int16)) * 256 // 80, 0, 256)
    ycrcb[..., 0] = np.clip(y_ch.astype(np.int16) + ((diff * w_q) >> 8), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def render(m: Dict, fmt: Optional[str] = None) -> List[str]:
    """The whole map as lines of text. fmt: lanes | cuts | ascii, or several joined with '+'."""
    fmt = fmt or m.get("format") or "lanes"
    e = m.get("ego") or EGO
    compact = bool(m.get("compact"))
    if compact:
        v0 = m.get("v0_mps")
        v0_s = f" v0={v0:.1f}m/s" if v0 is not None else ""
        head = f"MAP step={m['step']} {'REFINED' if m.get('checked') else 'DRAFT'}  v={m.get('speed_mps', 0.0):.1f}m/s{v0_s}"
    else:
        head = (f"MAP step={m['step']} {'REFINED' if m.get('checked') else 'DRAFT'}  speed {m.get('speed_mps', 0.0):.1f} m/s  "
                f"(ego frame, metres: fwd ahead, left + to your left; your body is fwd {-e['rear_m']:.2f}..{e['front_m']:.2f}, "
                f"left {-e['half_width_m']:.2f}..{e['half_width_m']:.2f})")
    rows = [head]
    if m.get("errors"):
        rows += [f"!! {x}" for x in m["errors"]]
    if m.get("edge_warn"):
        rows.append(f"!! ROAD EDGE: {m['edge_warn']}")
    rows += [x for x in (off_route_line(m), light_doubt(m)) if x]
    rows += road_lines(m)
    if m.get("route"):
        nc = m.get("next_command")
        rlabel = "ROUTE: " if compact else ("ROUTE (40-80 m ahead announced, exact): " if m.get("alpasim") else "ROUTE (GPS, +-0.5 m): ")
        rows.append(rlabel + " ".join(f"({p[0]:g},{p[1]:+g})" for p in m["route"])
                    + (f"; next: {nc['command']} in {nc['distance_m']:.0f} m" if nc else ""))
    if m.get("rear_alerts"):
        for ra in m["rear_alerts"]:
            rows.append(_format_rear_alert(ra))
    zones = zone_lines(m)
    rows += zones
    if zones:
        rows += [f"      - about {z['id']}: {n}" for z in m["stop_zones"] for n in z.get("notes") or []]
    rows += object_lines(m)
    if m.get("remembered"):
        rows.append("NOT IN THIS IMAGE (crossing assumes moving; drop if gone):" if compact
                    else "NOT IN THIS IMAGE, seen just before (`crossing` takes them to have driven on; if the cameras show one is gone, drop(id, why)):")
        rows += [f"  {r['id']:<3} now about fwd {r['fwd']:.0f}, left {r['left']:+.0f}, {r['speed_mps']:.0f} m/s; last seen {r['seen_s_ago']:.1f} s ago" for r in m["remembered"]]
    for part in fmt.split("+"):
        rows += {"lanes": lane_lines, "cuts": cut_lines, "ascii": ascii_lines}[part](m)
    if m.get("doubts") and not m.get("checked"):
        rows.append("DOUBTS:" if compact else "DOUBTS (check these on the cameras first):")
        rows += [f"  - {d}" for d in m["doubts"]]
    if m.get("single_source") and not m.get("checked"):
        rows.append(f"NOT CROSS-CHECKED: only {m['single_source']} made this map. Any object may be missing, misplaced or not there.")
    if m.get("notes"):
        rows.append("NOTES:")
        rows += [f"  - {n}" for n in m["notes"]]
    if m.get("checked"):
        rows.append(f"CHECKED: {m['checked']}")
        rows.append("EDITS: " + ("; ".join(m["edits"]) if m.get("edits") else "none, the draft stands"))
    return rows


# ------------------------------------------------------------------------------ editing
class TextMap:
    """A map you can correct. `data` is the plain dict (map.json); change it directly if you prefer."""

    def __init__(self, data: Dict, frame_dir: Optional[str] = None) -> None:
        self.data, self.frame_dir = data, frame_dir
        self.data.setdefault("edits", [])
        self.data.setdefault("notes", [])
        if not data.get("checked") and "draft_light" not in data:
            data["draft_light"] = draft_light(data)          # kept for the refined map: light_doubt

    @property
    def objects(self) -> List[Dict]:
        return self.data["objects"]

    def get(self, oid: str) -> Dict:
        for o in self.objects:
            if o["id"] == oid:
                return o
        if any(z["id"] == oid for z in self.data.get("stop_zones") or []):
            raise ValueError(f"{oid} is a stop zone: measured over several looks and fixed. If you think it is wrong, say so with note({oid!r}, ...)")
        raise KeyError(f"no object {oid!r} on the map (have {[o['id'] for o in self.objects]})")

    def move(self, oid: str, fwd: float, left: float, note: str = "") -> None:
        """Put the CENTRE of an object's box at (fwd, left)."""
        o = self.get(oid)
        self.data["edits"].append(f"moved {oid} from ({o['fwd']:.1f},{o['left']:+.1f}) to ({fwd:.1f},{left:+.1f})")
        o["fwd"], o["left"] = float(fwd), float(left)
        self._mine(o, ("fwd", "left"))
        if note:
            self.note(oid, note)

    def change(self, oid: str, **fields) -> None:
        """Change any of cls, fwd, left, length_m, width_m, yaw_rel_deg, speed_mps of an object.
        speed_mps=None or yaw_rel_deg=None = not known."""
        o = self.get(oid)
        bad = [k for k in fields if k not in EDITABLE]
        if bad:
            raise ValueError(f"cannot change {bad}: use one of {EDITABLE}")
        if "cls" in fields:
            fields["cls"] = _class(fields["cls"])
        fields = {k: v if k == "cls" or (v is None and k in ("speed_mps", "yaw_rel_deg")) else float(v)
                  for k, v in fields.items()}
        self.data["edits"].append(f"{oid}: " + ", ".join(f"{k} {o.get(k)} -> {v}" for k, v in fields.items()))
        o.update(fields)
        self._mine(o, fields)

    @staticmethod
    def _mine(o: Dict, fields) -> None:
        o["mine"] = sorted({*(o.get("mine") or ()), *fields})          # what you corrected; the rest is still as measured
        if o.get("by") and "you" not in o["by"]:
            o["by"] += ", corrected by you"

    def add(self, cls: str, fwd: float, left: float, length: Optional[float] = None, width: Optional[float] = None,
            yaw: Optional[float] = None, speed: Optional[float] = None, note: str = "") -> str:
        """Add something the map is missing; (fwd, left) is the centre of its box. yaw in degrees relative
        to you (0 = facing your way, + = turned left, 180 = facing you); speed in m/s. Leave out what you
        cannot tell: the map then says it is unknown. Returns its id."""
        cls = _class(cls)
        dl, dw = DEFAULT_SIZE[cls]
        used = {o["id"] for o in self.objects} | {e.split()[1] for e in self.data["edits"] if e.startswith("dropped ")}
        names = (letters(n) for n in range(1000)) if self.data.get("tracked") else range(1, 1000)
        oid = next(i for i in (f"{PREFIX[cls]}{n}" for n in names) if i not in used)
        self.objects.append({"id": oid, "cls": cls, "fwd": float(fwd), "left": float(left),
                             "length_m": float(length or dl), "width_m": float(width or dw), "yaw_rel_deg": None if yaw is None else float(yaw),
                             "speed_mps": None if speed is None else float(speed), "by": "you", "notes": []})
        self.data["edits"].append(f"added {oid} ({cls}) at ({fwd:.1f},{left:+.1f})")
        if note:
            self.note(oid, note)
        return oid

    def drop(self, oid: str, why: str) -> None:
        """Take an object off the map; say why it is not there. Also one that is only remembered (NOT IN THIS IMAGE)."""
        for r in self.data.get("remembered") or []:
            if r["id"] == oid:
                self.data["remembered"].remove(r)
                self.data["edits"].append(f"dropped {oid} ({why})")
                return
        self.objects.remove(self.get(oid))
        self.data["edits"].append(f"dropped {oid} ({why})")

    def note(self, oid: str, text: str) -> None:
        """What the models cannot say about an object: what it is, what it is doing, what it will do."""
        for z in self.data.get("stop_zones") or []:
            if z["id"] == oid:
                z.setdefault("notes", []).append(" ".join(str(text).split()))
                return
        self.get(oid).setdefault("notes", []).append(str(text))

    def say(self, text: str) -> None:
        """Anything else the map should say: light states, signs, weather, who goes first, where you can go."""
        self.data["notes"].append(str(text))

    def lanes(self, centre=None, width: Optional[float] = None, left: Optional[Sequence[str]] = None,
              right: Optional[Sequence[str]] = None) -> None:
        """Correct the lanes; every object's lane follows from this. centre: where the centre of YOUR lane is,
        either its left offset beside you (the draft's shape is kept, or a straight lane) or points
        [[fwd, left], ...] (points that start up to 12 m ahead of you are extended back to you, and the map says so). width in m. left / right: the lanes beside yours, nearest first, each
        "oncoming", "your way" or "unknown"; [] = none on that side."""
        ln = dict(self.data.get("lane") or {})
        if centre is not None:
            if isinstance(centre, (int, float)):
                old = ln.get("path") or []
                old = old if len(old) > 1 else [[-10.0, 0.0], [40.0, 0.0]]
                at0 = _at(old, 0.0)
                d = float(centre) - (old[0][1] if at0 is None else at0)
                ln["path"] = [[f, round(x + d, 2)] for f, x in old]
                ln.pop("extended_from", None)
            else:
                ln["path"] = sorted([float(f), float(x)] for f, x in centre)
                if len(ln["path"]) < 2:
                    raise ValueError("centre needs at least two [fwd, left] points, or one number")
                ln.pop("extended_from", None)
                first = ln["path"][0][0]
                if 0.0 < first <= 12.0:
                    # back to beside you, along the bend the points show; not behind you, which they do not
                    near = np.array(ln["path"][:5])
                    fit = np.polyfit(near[:, 0], near[:, 1], 2 if len(near) >= 3 else 1)
                    ln["path"][:0] = [[f, round(float(np.polyval(fit, f)), 2)] for f in (-3.0, 0.0)]
                    ln["extended_from"] = first
                ln["end"] = None
        if not ln.get("path"):
            raise ValueError("the draft has no lane to change: give centre= as well")
        ln["width"] = float(width or ln.get("width") or 3.5)
        for side, given in (("left_lanes", left), ("right_lanes", right)):
            if given is not None:
                if isinstance(given, str) or any(d not in DIRECTIONS for d in given):
                    raise ValueError(f"left / right are lists of {DIRECTIONS}, nearest lane first")
                ln[side] = [{"direction": d} for d in given]
            ln.setdefault(side, [])
        ln.pop("why", None)
        self.data["lane"] = ln
        self.data["edits"].append("lanes: " + ", ".join(
            f"{k} {v}" for k, v in (("centre", centre), ("width", width), ("left", left), ("right", right)) if v is not None))

    def light(self, state: str, fwd: float, left: float, head: str = "") -> None:
        """Set the state of the traffic light that is yours: (fwd, left) of the head you read. Replaces every light of the
        draft. head: where it hangs and why it is yours, e.g. "far-side mast arm, over my lane, faces me square-on"."""
        self.data["objects"] = [o for o in self.objects if o["cls"] != "traffic_light"]
        self.data["lights"] = [{"state": str(state), "fwd": float(fwd), "left": float(left), "by": "you",
                                "head": " ".join(str(head).split())}]
        self.data["edits"].append(f"light: {state} at ({fwd:.1f},{left:+.1f})" + (f", head: {' '.join(str(head).split())}" if str(head).strip() else ""))

    def gap(self, oid: str) -> float:
        return gap(self.get(oid), self.data.get("ego"))

    def along(self, waypoints: Sequence[Sequence[float]], step_m: float = 0.5) -> List[Tuple[float, str]]:
        """[(closest gap, id)] of your body driven along ego-frame waypoints past every object WHERE IT
        STANDS NOW, closest first. Moving objects will have moved: think about those yourself."""
        e = self.data.get("ego") or EGO
        pts = [np.zeros(2)] + [np.asarray(p, float) for p in waypoints]
        poses = []
        for a, b in zip(pts, pts[1:]):
            d = float(np.hypot(*(b - a)))
            if d < 1e-6:
                continue
            h = math.atan2(b[1] - a[1], b[0] - a[0])
            poses += [(a + (b - a) * t, h) for t in np.linspace(0, 1, max(2, int(d / step_m) + 1))]
        box = ego_box(e)
        reach = float(np.hypot(box[:, 0], box[:, 1]).max())
        bodies = [(p, box @ np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]]) + p) for p, h in poses]
        out = []
        for o in self.objects:
            if o["cls"] in NOT_BODIES:
                continue
            q = corners(o)
            c, size = np.array([o["fwd"], o["left"]]), math.hypot(o["length_m"], o["width_m"]) / 2
            best = self.gap(o["id"])
            # nearest poses first; stop once even the circles around both bodies are farther than the best
            for low, i in sorted((float(np.hypot(*(p - c))) - reach - size, i) for i, (p, _) in enumerate(bodies)):
                if low >= best:
                    break
                best = min(best, poly_gap(bodies[i][1], q))
            out.append((round(best, 2), o["id"]))
        return sorted(out)

    @staticmethod
    def _sample_spline(raw_wps: Sequence[Sequence[float]], step_m: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
        """Sample the smooth cubic Hermite spline matching poses_along (start tangent = ego +x)."""
        arr = np.asarray(raw_wps, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 1 or not np.isfinite(arr).all():
            return np.zeros((0, 2)), np.zeros((0, 2))
        if np.hypot(arr[0, 0], arr[0, 1]) > 0.5:
            arr = np.vstack([[[0.0, 0.0]], arr])
        if len(arr) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        keep = np.concatenate([[True], seg > 1e-3])
        arr = arr[keep]
        if len(arr) < 2:
            return np.zeros((0, 2)), np.zeros((0, 2))
        seg = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        d = np.diff(arr, axis=0) / seg[:, None]
        w = (seg[1:] / (seg[:-1] + seg[1:]))[:, None]
        t0 = np.array([1.0, 0.0]) if float(d[0, 0]) > 0.3 else d[0]
        tan = np.vstack([t0, w * d[:-1] + (1.0 - w) * d[1:], d[-1]])
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-6)
        for i in range(1, len(tan) - 1):
            c_prev = float(tan[i - 1, 0] * d[i - 1, 1] - tan[i - 1, 1] * d[i - 1, 0])
            c_bend = float(d[i - 1, 0] * d[i, 1] - d[i - 1, 1] * d[i, 0])
            if abs(c_prev) < 0.03 and abs(c_bend) > 0.08:
                tan[i] = d[i - 1]
        dense, dtans = [], []
        for i in range(len(arr) - 1):
            L = float(seg[i])
            n_seg = max(2, int(math.ceil(L / step_m)))
            ts = np.linspace(0.0, 1.0, n_seg, endpoint=(i == len(arr) - 2))
            p0, p1 = arr[i], arr[i + 1]
            m0, m1 = tan[i] * L, tan[i + 1] * L
            for t in ts:
                t2, t3 = t * t, t * t * t
                dense.append((2 * t3 - 3 * t2 + 1) * p0 + (t3 - 2 * t2 + t) * m0
                             + (-2 * t3 + 3 * t2) * p1 + (t3 - t2) * m1)
                dtans.append((6 * t2 - 6 * t) * p0 + (3 * t2 - 4 * t + 1) * m0
                             + (-6 * t2 + 6 * t) * p1 + (3 * t2 - 2 * t) * m1)
        pts = np.asarray(dense, float)
        dt = np.asarray(dtans, float)
        dt /= np.maximum(np.linalg.norm(dt, axis=1, keepdims=True), 1e-6)
        return pts, dt

    def check_plan(self, waypoints: Sequence[Sequence[float]], target_speed: Optional[float] = None,
                   ticks: int = 20) -> str:
        """Fast 0-token numeric plan verifier (1 ms): checks the smooth Hermite spline for object clearance,
        FlexFuser drivable-mask / CUTS curb margin (sweeping all 4 ego corners), curvature/lateral accel,
        and waypoint spacing/horizon. Use m.overlay() only when check_plan warns or lane is missing."""
        arr = np.asarray(waypoints, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 2 or not np.isfinite(arr).all():
            return "WARN: waypoints must be finite [[fwd,left], ...] with >= 2 points"
        pts, dt = self._sample_spline(arr, step_m=0.5)
        if len(pts) < 2:
            return "WARN: degenerate waypoints"
        warns: List[str] = []
        # 1. Waypoint spacing & horizon
        raw_full = np.vstack([[[0.0, 0.0]], arr]) if np.hypot(arr[0, 0], arr[0, 1]) > 0.5 else arr
        raw_seg = np.linalg.norm(np.diff(raw_full, axis=0), axis=1)
        arc = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))
        if float(raw_seg.min()) < 0.6:
            warns.append(f"tight wp spacing {raw_seg.min():.2f}m (<0.6m)")
        v = float(target_speed) if target_speed is not None else float(self.data.get("speed_mps") or 0.0)
        need_m = v * max(ticks, 2) * 0.05 + 5.0
        if arc < need_m:
            warns.append(f"short horizon {arc:.1f}m < {need_m:.1f}m needed")
        # 2. Curvature & lateral acceleration
        ds = np.maximum(np.linalg.norm(np.diff(pts, axis=0), axis=1), 1e-6)
        yaws = np.unwrap(np.arctan2(dt[:, 1], dt[:, 0]))
        kappa = np.abs(np.diff(yaws)) / ds
        k_max = float(kappa.max()) if len(kappa) else 0.0
        r_min = (1.0 / k_max) if k_max > 1e-4 else 999.0
        turn_deg = float(np.degrees(np.ptp(yaws))) if len(yaws) else 0.0
        a_lat = v * v * k_max
        if a_lat > 3.8:
            warns.append(f"high lat accel {a_lat:.1f}m/s^2 (R={r_min:.1f}m at v={v:.1f})")
        elif (r_min < 25.0 and turn_deg > 18.0) or r_min < 12.0:
            warns.append(f"tight turn R={r_min:.1f}m ({turn_deg:.0f}deg) -> inspect with m.overlay()")
        # 3. Object clearance along spline
        along_res = self.along(pts.tolist(), step_m=0.5)
        obj_txt = "clear"
        if along_res:
            g0, oid = along_res[0]
            obj_txt = f"{oid} {g0:.2f}m"
            if g0 < 0.5:
                warns.append(f"close to {oid} ({g0:.2f}m)")
        # 4. Swept 4-corner road/curb margin against FlexFuser drivable mask (or CUTS fallback)
        e = self.data.get("ego") or EGO
        hw = float(e.get("half_width_m", EGO["half_width_m"]))
        box = ego_box(e)
        check_len = min(arc, max(16.0, v * max(ticks, 2) * 0.05 + 6.0))
        cum = np.concatenate([[0.0], np.cumsum(ds)])
        sel = pts[cum <= check_len + 0.5]
        sel_yaws = yaws[:len(sel)]
        edge_txt = "n/a"
        drv = self.data.get("drivable")
        mask_path = os.path.join(self.frame_dir, drv["file"]) if (drv and self.frame_dir) else None
        if mask_path and os.path.isfile(mask_path):
            mask = np.load(mask_path)["mask"]
            ppm, f0, l0 = float(drv["px_per_m"]), float(drv["fwd_min"]), float(drv["left_min"])
            H, W = mask.shape
            min_l, min_r, bad_f, off_cnt = 99.0, 99.0, None, 0
            for p, h in zip(sel, sel_yaws):
                ch, sh = math.cos(float(h)), math.sin(float(h))
                rot = np.array([[ch, sh], [-sh, ch]])
                cs = box @ rot + p
                for cp in cs:
                    rr = int(math.floor((float(cp[0]) - f0) * ppm))
                    cc = int(math.floor((float(cp[1]) - l0) * ppm))
                    if 0 <= rr < H and 0 <= cc < W and not mask[rr, cc]:
                        off_cnt += 1
                        if bad_f is None:
                            bad_f = float(p[0])
                # Measure left/right road edge margin perpendicular to heading from p
                nrm = np.array([-sh, ch])
                for sign, side in ((1.0, "L"), (-1.0, "R")):
                    dist_m = 0.0
                    for step_k in range(1, 20):
                        q = p + sign * (hw + step_k * 0.25) * nrm
                        rr = int(math.floor((float(q[0]) - f0) * ppm))
                        cc = int(math.floor((float(q[1]) - l0) * ppm))
                        if not (0 <= rr < H and 0 <= cc < W):
                            dist_m = 5.0
                            break
                        if not mask[rr, cc]:
                            dist_m = (step_k - 1) * 0.25
                            break
                        dist_m = step_k * 0.25
                    if side == "L":
                        min_l = min(min_l, dist_m)
                    else:
                        min_r = min(min_r, dist_m)
            if off_cnt > 0:
                edge_txt = f"OFF-MASK({off_cnt} corners, first f={bad_f:.1f}m) L={min_l:.2f}m R={min_r:.2f}m"
                warns.append(f"ego corner off FlexFuser drivable mask at f={bad_f:.1f}m -> inspect with m.overlay()")
            else:
                edge_txt = f"L={min_l:.2f}m R={min_r:.2f}m"
                edge_thr = 0.75 if (r_min < 15.0 and turn_deg > 20.0) else 0.4
                if min(min_l, min_r) < edge_thr:
                    warns.append(f"tight road edge margin ({edge_txt}) -> inspect with m.overlay()")
        elif self.data.get("cuts"):
            min_l, min_r = 99.0, 99.0
            for c in self.data["cuts"]:
                rd = c.get("road")
                if not rd or c["fwd"] < 0 or c["fwd"] > check_len:
                    continue
                pl = _at(sel.tolist(), float(c["fwd"]))
                if pl is None:
                    continue
                min_l = min(min_l, rd[1] - (pl + hw))
                min_r = min(min_r, (pl - hw) - rd[0])
            if min_l < 90:
                edge_txt = f"L={min_l:.2f}m R={min_r:.2f}m"
                edge_thr = 0.75 if (r_min < 15.0 and turn_deg > 20.0) else 0.4
                if min(min_l, min_r) < edge_thr:
                    warns.append(f"tight road edge margin ({edge_txt}) -> inspect with m.overlay()")
        # 5. Accumulated goal-corridor lateral drift check (when remembered route points cover near horizon)
        corr_txt = ""
        rt_pts = [np.array(q[:2], float) for q in (self.data.get("route") or []) if len(q) >= 2]
        if len(rt_pts) >= 2 and min(float(np.hypot(*q)) for q in rt_pts) < 35.0:
            rt_arr = np.asarray(rt_pts, dtype=float)
            ra, rb = rt_arr[:-1], rt_arr[1:]
            rab = rb - ra
            rden = np.maximum(np.sum(rab * rab, axis=1), 1e-12)
            max_rt, worst_f = 0.0, 0.0
            for p in sel:
                t = np.sum((p - ra) * rab, axis=1) / rden
                inside = (t >= -0.05) & (t <= 1.05)
                if not inside.any():
                    continue
                tc = np.clip(t[inside], 0.0, 1.0)
                proj = ra[inside] + tc[:, None] * rab[inside]
                d_min = float(np.min(np.linalg.norm(proj - p, axis=1)))
                if d_min > max_rt:
                    max_rt, worst_f = d_min, float(p[0])
            if max_rt > 0.0:
                corr_txt = f" | corr={max_rt:.2f}m"
                if max_rt > 2.8:
                    warns.append(f"drifts {max_rt:.1f}m from goal corridor at f={worst_f:.1f}m (limit 4.0m)")
        status = "OK" if not warns else "WARN: " + "; ".join(warns)
        return f"CHECK_PLAN {status} | obj={obj_txt} | edge={edge_txt}{corr_txt} | R_min={r_min:.1f}m a_lat={a_lat:.1f}m/s^2 | arc={arc:.1f}m"

    def overlay(self, cam: str = "CAM_FRONT", out: Optional[str] = None, brighten: float = 1.0,
                waypoints: Optional[Sequence[Sequence[float]]] = None,
                plans: Optional[Dict[str, Sequence[Sequence[float]]]] = None) -> str:
        """Draw the map on a camera image: each object's box on the road with its id, your lane's centre
        (dots), FlexFuser/BEV road edges (red ticks), and the route (crosses). Pass `waypoints=[[fwd,left],...]`
        or `plans={"name": [[fwd,left],...]}` to also project each candidate path WITH the car's actual
        left and right body edges (±half_width_m) so you can verify curb/island clearance before moving.
        Flat-road geometry, so boxes drift up or down on slopes. brighten: 2-3 for night scenes (auto-brightens
        dark frames when brighten=1.0)."""
        import cv2

        try:
            from . import camera                           # installed next to this file in the driver's lib/
        except ImportError:
            from reins.driver_lib import camera
        if not self.frame_dir:
            raise RuntimeError("overlay needs the frame directory: use textmap.load(frame_dir)")
        c = camera.load(self.frame_dir)[cam]
        img = cv2.imread(c.image_path(self.frame_dir))
        if img is None:
            raise FileNotFoundError(f"no {cam}_full.jpg in {self.frame_dir}")
        if brighten == 1.0:
            img = _auto_enhance_image(img)
        elif brighten > 1.0:
            img = (255.0 * (cv2.GaussianBlur(img, (3, 3), 0) / 255.0) ** (1.0 / brighten)).astype(np.uint8)

        def px(f, l, up=0.0):
            u, v, z = c.to_pixels(np.array([[f, l, up]]))[0]
            return None if z < 0.5 or not (-4000 < u < 8000 and -4000 < v < 8000) else (int(u), int(v))

        for p in (self.data.get("lane") or {}).get("path") or []:
            q = px(*p)
            if q:
                cv2.circle(img, q, 2, (0, 255, 255), -1)
        for cut in self.data.get("cuts") or []:
            rd = cut.get("road")
            if rd and cut.get("fwd", 0) >= 2:
                for edge_l in (rd[0], rd[1]):
                    q = px(cut["fwd"], edge_l)
                    if q:
                        cv2.circle(img, q, 3, (0, 80, 255), -1)
        for p in self.data.get("route") or []:
            q = px(*p)
            if q:
                cv2.drawMarker(img, q, (255, 255, 0), cv2.MARKER_CROSS, 12, 2)
        for z in self.data.get("stop_zones") or []:        # a 3 x 3 m square on the road
            ring = [px(z["fwd"] + a, z["left"] + b) for a, b in ((1.5, 1.5), (1.5, -1.5), (-1.5, -1.5), (-1.5, 1.5))]
            for a, b in zip(ring, ring[1:] + ring[:1]):
                if a and b:
                    cv2.line(img, a, b, (0, 0, 255), 2)
            if ring[0]:
                cv2.putText(img, z["id"], ring[0], cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tall = {"walker": 1.7, "biker": 1.7, "obstacle": 0.8, "special": 2.0}
        for o in self.objects:
            if o["cls"] in NOT_BODIES:
                continue
            col = {"walker": (0, 140, 255), "special": (255, 0, 255), "obstacle": (0, 200, 255)}.get(o["cls"], (0, 255, 0))
            low = [px(*p) for p in corners(o)]
            top = [px(p[0], p[1], tall.get(o["cls"], 1.5)) for p in corners(o)]
            for ring in (low, top):
                for a, b in zip(ring, ring[1:] + ring[:1]):
                    if a and b:
                        cv2.line(img, a, b, col, 2 if ring is low else 1)
            for a, b in zip(low, top):
                if a and b:
                    cv2.line(img, a, b, col, 1)
            seen = [q for q in top if q and 0 <= q[0] < img.shape[1]]
            if seen:
                q = min(seen, key=lambda t: t[1])
                cv2.putText(img, o["id"], (q[0], max(14, q[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

        cand_map: Dict[str, Sequence[Sequence[float]]] = {}
        if waypoints is not None:
            cand_map["plan"] = waypoints
        if plans:
            cand_map.update(plans)
        if cand_map:
            half_w = float((self.data.get("ego") or EGO).get("half_width_m", EGO["half_width_m"]))
            palette = [(255, 255, 0), (255, 0, 255), (0, 255, 128), (0, 215, 255), (255, 140, 0)]
            for idx, (label, raw_wps) in enumerate(cand_map.items()):
                pts, dt = self._sample_spline(raw_wps, step_m=0.5)
                if len(pts) < 2:
                    continue
                nrm = np.column_stack([-dt[:, 1], dt[:, 0]])   # unit left normal
                col = palette[idx % len(palette)]
                # On tight turns (|kappa| > 0.04, R < 25 m), widen the inner-turn rail by rear-axle/MPC
                # off-tracking so the drawn ribbon reflects true inner-curb clearance on 90-deg corners.
                ds_o = np.maximum(np.linalg.norm(np.diff(pts, axis=0), axis=1), 1e-6)
                yaws_o = np.unwrap(np.arctan2(dt[:, 1], dt[:, 0]))
                sk = np.zeros(len(pts), dtype=float)
                if len(ds_o):
                    seg_k = np.diff(yaws_o) / ds_o  # + left turn, - right turn
                    sk[:-1] = seg_k
                    sk[-1] = seg_k[-1]
                hw_l = half_w + np.where(sk > 0.04, np.minimum(0.35, 1.8 * sk), 0.0)
                hw_r = half_w + np.where(sk < -0.04, np.minimum(0.35, -1.8 * sk), 0.0)
                c_px = [px(p[0], p[1]) for p in pts]
                l_px = [px(p[0], p[1]) for p in pts + hw_l[:, None] * nrm]
                r_px = [px(p[0], p[1]) for p in pts - hw_r[:, None] * nrm]
                for series, thick in ((c_px, 1), (l_px, 2), (r_px, 2)):
                    for a, b in zip(series[:-1], series[1:]):
                        if a and b:
                            cv2.line(img, a, b, col, thick)
                # Cross-bars every ~4 m so width & scale are visually obvious
                for k in range(4, len(pts), 8):
                    if l_px[k] and r_px[k]:
                        cv2.line(img, l_px[k], r_px[k], col, 1)
                vis = [q for q in c_px if q and 0 <= q[0] < img.shape[1] and 0 <= q[1] < img.shape[0]]
                if vis:
                    frac = 0.28 + 0.14 * (idx % 4)
                    anchor = vis[min(len(vis) - 1, int(len(vis) * frac))]
                    cv2.putText(img, f"{label}(+/-{half_w:.2f}m)", (anchor[0] + 4, max(18, anchor[1] - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2)
        prefix = "plan" if cand_map else "map"
        path = out or os.path.join(_code_dir(), f"{prefix}_{self.data['step']:05d}_{cam}.png")
        cv2.imwrite(path, img)
        return path

    def text(self, fmt: Optional[str] = None) -> str:
        return "\n".join(render(self.data, fmt))

    def save(self, checked: str, fmt: Optional[str] = None, delta: Optional[bool] = None) -> str:
        """Write the refined map (map_<step>.txt and .json in your code dir) and return it as text.
        checked: which camera views you compared it with, and what you concluded.
        delta: when True (or when map.json carries save_delta=True), return a concise confirmation
        plus any !! alerts and EDITS instead of echoing the full map (full map is still written to disk)."""
        if not str(checked or "").strip():
            raise ValueError("save(checked=...): say which camera views you compared the map with, and what you found")
        if fmt and not all(p in FORMATS for p in str(fmt).split("+")):
            raise ValueError(f"save(fmt=...): unknown format {fmt!r}, expected from {FORMATS}")
        self.data["checked"] = " ".join(str(checked).split())
        if fmt:
            self.data["format"] = fmt
        path = os.path.join(_code_dir(), f"map_{self.data['step']:05d}.txt")
        text = self.text()
        with open(path, "w") as f:
            f.write(text + "\n")
        with open(path[:-4] + ".json", "w") as f:
            json.dump(self.data, f, indent=1)
        use_delta = bool(self.data.get("save_delta")) if delta is None else bool(delta)
        if use_delta and not fmt:
            out = [f"MAP step={self.data['step']} REFINED"]
            if self.data.get("errors"):
                out += [f"!! {x}" for x in self.data["errors"]]
            if self.data.get("edge_warn"):
                out.append(f"!! ROAD EDGE: {self.data['edge_warn']}")
            out += [x for x in (off_route_line(self.data), light_doubt(self.data)) if x]
            if self.data.get("rear_alerts"):
                for ra in self.data["rear_alerts"]:
                    out.append(_format_rear_alert(ra, short=True))
            edits = self.data.get("edits") or []
            if any(e.startswith("lanes:") for e in edits):
                out += road_lines(self.data) + lane_lines(self.data)
            out.append(f"CHECKED: {self.data['checked']}")
            out.append("EDITS: " + ("; ".join(edits) if edits else "none, the draft stands"))
            out.append(f"refined map saved: map={path}")
            return "\n".join(out)
        return f"{text}\nrefined map saved: map={path}"


def _code_dir() -> str:
    return os.environ.get("CARLA_PROBE_CODE_DIR") or os.getcwd()


def load(frame_dir: str) -> TextMap:
    """The draft map of a look: frames_dir of the percept, or the path of a map .json (e.g. one you saved)."""
    path = frame_dir if frame_dir.endswith(".json") else os.path.join(frame_dir, "map.json")
    with open(path) as f:
        data = json.load(f)
    return TextMap(data, None if frame_dir.endswith(".json") else frame_dir)
