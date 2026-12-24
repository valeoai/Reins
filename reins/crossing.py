"""When can the car start to cross or enter moving traffic? (map-first sessions, command `crossing`)

The driver gives the path it wants to drive from standstill; this answers with the start times that work.
It moves both sides forward and measures body to body:

  the car     the measured launch (motion_model.py) with the daemon's own steering controller (pid.py) and the
              fitted response of the car to it, so the path is the one it will drive, not the one it was given
  the others  at constant speed along the way the cars before them took (tracks.py trails), else straight on.
              They are assumed never to yield
  the unseen  a lane with traffic goes on beyond what the cameras show: from the smallest distance seen in that
              lane on, behind the last car in view, it is taken to be full. So is a lane that had traffic in the
              last 90 s and shows nobody now, from where its cars usually come into view

Waiting for a long gap does not work in steady traffic: none comes. What works (measured at the left turns of the
2026-12 drives, true positions) is to turn tightly across the lane and to set off before the car in front of the gap has
passed, so that the launch is over when the gap arrives: then most gaps of 2 to 3 s will do, where the wide path along the
route needs longer ones than such traffic ever has. The car waits about 2 m back from the lane, for a run-up: with its
nose at the edge of the lane the crossing begins at walking pace, and fewer looks have a start with 0.8 m to spare at five
of the six turns (scripted tests on real CARLA). Half a metre too far forward leaves almost none at four of them. Hence start times, a
place to wait, and tighter paths to the same exit. A place to wait is named only where the cars passing beside it keep the
full distance from the body, also when it comes to stand a few degrees askew, and the move there waits for those passing
close (route 2091, 2026-12-15: an oncoming lane that curved towards the place).

Pure numpy; everything comes from the sensors track. The answer is advice: the driver decides.
"""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from reins.pid import PIDController
from reins.stopping import brake_distance
from reins.tracks import GROUPS

DT = 0.05
HORIZON_S = 10.0                            # a start counts only if the whole crossing lies within this
STEER_GAIN, STEER_LAG_S = 0.82, 0.11        # response to the steer command, fitted on 2026-12 drives (turns within 0.4 m)
MAX_SIDE_ACCEL = 12.0                         # 18 turns from the launch on, 2026-12-10: 9 of 10 places within 0.4 m of this model
SPREAD = {"steady": 0.3, "measured": 1.0, "lane": 1.5, "image": 4.0, "you": 1.0, "unseen": 1.5}        # m/s: how wrong a speed may be
SIGHT_M = 40.0                              # cars farther away than this are often not reported
ROLLS_MPS, HALT_DECEL = 6.0, 3.0            # a car slower than this stops where the cars before it stood, if it can by braking so
GOOD_M, BARE_M = 0.5, 0.15                  # clearance to aim for, and what must be left if a speed is wrong
STILL_M = 0.35                              # and to what stands: the turns driven on 2026-12-10 passed it up to 0.2 m nearer than said
STANDS_MPS = 1.2                            # slower than this a car is taken to stand: boxes of standing cars wander
SETS_OFF_MPS = 4.0                          # how fast a car that stood and is setting off is taken to drive
AT_LINE_M = 1.0                             # how far past the place where others stood a car may come to rest
WALKS_MPS = 0.3                             # and a pedestrian or cyclist
MOVE_UP_MPS = 3.0
SWING_DEG, SWING_AFTER_M = 5.0, 5.9         # how far the heading may come out off the path's after moving up, and after how many metres
                                            # (route 2091, 2026-12-15: 5 degrees after 5.9 m on a straight path, and the oncoming cars passed
                                            # 0.1 to 0.3 m into the body line). A drift: a shorter move turns the body less, in proportion
REAR_AXLE_M = 1.39                          # behind the centre of the body (config pid.rear_axle_m): what a wrong heading turns about
DEEPER_M, SWING_M = 0.5, 0.4                # and, if those have no start, variants of the two tightest (route 2091: the queue beside the exit)
TIGHT_M, QUICK_MPS = (5.5, 6.5, 8.0), 9.0   # radii and speed to try when the path asked about has no start
NOSE_M, RUN_UP_M = 0.7, 2.0                 # room to leave to a lane with traffic, and the run-up before it, while waiting
BESIDE_M, LEAVES_M = 1.3, 0.3                # a lane nearer than this runs beside ours; how far the body may lean towards it while waiting
TOO_GOOD = 1.4                              # a gap this much longer than any measured in the lane is first taken for a missed car: of those truly
                                            # there TransFuser misses 2 % at 20-30 m, 6 % at 30-35, 11 % at 35-40 (n=1519)
OCCLUDED_M = 30.0                           # a lane whose cars are first seen nearer than this comes out from behind something
CATCH_UP = 2.5                              # m/s^2 to count on when speeding up to the traffic of a lane just joined
STOP_LOOK_S = 3.0                           # how long a stop on the way must stay clear of the others to count as safe


# ------------------------------------------------------------------------------ the car
def own_motion(waypoints: Sequence[Sequence[float]], v0: float, target: float, pid_cfg: Dict[str, Any], model: Any,
               plan_interval_s: float, seconds: float = HORIZON_S, curvature: float = 0.0) -> np.ndarray:
    """[fwd, left, heading, speed] at every tick after the command, in the ego frame of now. curvature: of its way now
    (1/m, + = left), which says how the front wheels stand."""
    w = np.asarray(waypoints, float).reshape(-1, 2)
    keep_w = np.concatenate([[True], np.hypot(*np.diff(w, axis=0).T) > 1e-6])
    if keep_w.sum() >= 2:
        w = w[keep_w]
    d = w[-1] - w[-2]
    dn = float(np.hypot(*d))
    unit = d / dn if dn > 1e-6 else np.array([1.0, 0.0])
    w = np.vstack([w, w[-1] + np.arange(2.0, 61.0, 2.0)[:, None] * unit])
    pid = PIDController(pid_cfg)
    ra, wb, lock = pid.rear_axle, pid.wheelbase, pid.max_steer_rad
    n = int(round(seconds / DT))
    speed = np.concatenate([[v0], model.speed_profile(v0, float(pid.cruise_target(target)), n)])
    a = 1.0 - math.exp(-DT / STEER_LAG_S)
    rear, h = np.array([-ra, 0.0]), 0.0
    held = math.atan(curvature * wb / STEER_GAIN) / (lock * float(np.interp(v0 * 3.6, pid._steer_curve_kph, pid._steer_curve_scale)))
    held = float(np.clip(held, -1.0, 1.0))
    out = np.empty((n + 1, 4))
    for i in range(n + 1):
        v = float(speed[i])
        c, s = math.cos(h), math.sin(h)
        o = rear + ra * np.array([c, s])
        out[i] = (o[0], o[1], h, v)
        q = w - o
        ego = np.stack([q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c], axis=1)
        k = min(int(np.argmin(np.hypot(ego[:, 0], ego[:, 1]))), len(ego) - 2)
        steer = pid.control(ego[k:], v, target, plan_interval_s)[0]
        held += a * (-steer - held)
        scale = float(np.interp(v * 3.6, pid._steer_curve_kph, pid._steer_curve_scale))
        curv = STEER_GAIN * math.tan(lock * scale * held) / wb
        curv = float(np.clip(curv, -MAX_SIDE_ACCEL / max(v, 0.5) ** 2, MAX_SIDE_ACCEL / max(v, 0.5) ** 2))
        mid = h + v * DT * curv / 2
        rear = rear + v * DT * np.array([math.cos(mid), math.sin(mid)])
        h += v * DT * curv
    return out


# ------------------------------------------------------------------------------ bodies
@lru_cache(maxsize=64)
def _outline(front: float, rear: float, half: float) -> np.ndarray:
    """Points around a body (read only: the same array is handed out again, it is asked for thousands of times per answer)."""
    a, b = np.linspace(-rear, front, 9), np.linspace(-half, half, 5)
    out = np.vstack([np.c_[a, 0 * a + half], np.c_[a, 0 * a - half], np.c_[0 * b + front, b], np.c_[0 * b - rear, b]])
    out.flags.writeable = False
    return out


def _outside(px, py, front, rear, half):
    return np.hypot(np.maximum(np.maximum(px - front, -rear - px), 0.0), np.maximum(np.abs(py) - half, 0.0))


def gaps(own: np.ndarray, other: np.ndarray, ego: Dict[str, float], length: float, width: float) -> np.ndarray:
    """Body-to-body distance at every row of two pose arrays ([x, y, heading, ...], same length); 0 = contact."""
    f, r, w = ego["front_m"], ego["rear_m"], ego["half_width_m"]
    hl, hw = length / 2, width / 2
    far = np.hypot(own[:, 0] - other[:, 0], own[:, 1] - other[:, 1]) - math.hypot(max(f, r), w) - math.hypot(hl, hw)
    out = np.maximum(far, 0.0)
    near = np.nonzero(far < 3.0)[0]
    if not len(near):
        return out
    a, b = own[near], other[near]
    ca, sa, cb, sb = np.cos(a[:, 2]), np.sin(a[:, 2]), np.cos(b[:, 2]), np.sin(b[:, 2])
    best = np.full(len(near), 99.0)
    for pts, (p, cp, sp), (q, cq, sq), (qf, qr, qw) in (
            (_outline(f, r, w), (a, ca, sa), (b, cb, sb), (hl, hl, hw)), (_outline(hl, hl, hw), (b, cb, sb), (a, ca, sa), (f, r, w))):
        gx = p[:, 0, None] + pts[:, 0] * cp[:, None] - pts[:, 1] * sp[:, None] - q[:, 0, None]
        gy = p[:, 1, None] + pts[:, 0] * sp[:, None] + pts[:, 1] * cp[:, None] - q[:, 1, None]
        lx, ly = gx * cq[:, None] + gy * sq[:, None], -gx * sq[:, None] + gy * cq[:, None]
        best = np.minimum(best, _outside(lx, ly, qf, qr, qw).min(axis=1))
    out[near] = best
    return out


def lane_gaps(own: np.ndarray, way: np.ndarray, cum: np.ndarray, ego: Dict[str, float], reach: float,
              half_width: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """(s, d): d[k, j] = distance of the car's body at tick k to a lane that is full of cars over the first s[j] metres of `way`."""
    hi = min(float(cum[-1]), reach)
    s = np.arange(0.0, hi, 1.0) if hi > 0.0 else np.array([0.0])
    w = np.stack([np.interp(s, cum, way[:, 0]), np.interp(s, cum, way[:, 1])], axis=1)
    pts = _outline(ego["front_m"], ego["rear_m"], ego["half_width_m"])
    c, sn = np.cos(own[:, 2]), np.sin(own[:, 2])
    x = own[:, 0, None] + pts[:, 0] * c[:, None] - pts[:, 1] * sn[:, None]
    y = own[:, 1, None] + pts[:, 0] * sn[:, None] + pts[:, 1] * c[:, None]
    d = np.empty((len(own), len(s)))
    for a in range(0, len(own), 50):                              # blocks, to keep the arrays small
        d[a:a + 50] = ((x[a:a + 50, :, None] - w[None, None, :, 0]) ** 2 + (y[a:a + 50, :, None] - w[None, None, :, 1]) ** 2).min(axis=1)
    return s, np.minimum.accumulate(np.maximum(0.0, np.sqrt(d) - half_width), axis=1)


# ------------------------------------------------------------------------------ the others
class Other:
    """A road user with a way to go. way: points ahead of it, starting at its centre (ego frame)."""

    def __init__(self, oid: str, x: float, y: float, heading: float, speed: float, length: float, width: float, source: str,
                 way: Optional[np.ndarray] = None, doubt: str = "", slack: float = 0.0, halt: Optional[float] = None,
                 guessed: Optional[bool] = None) -> None:
        self.id, self.x, self.y, self.heading, self.speed = oid, x, y, heading, speed
        # its way is a straight line on from one heading, not one that cars were seen to drive (copies keep the flag: _guess)
        self.guessed = (way is None or len(way) < 2) if guessed is None else guessed
        self.doubt = doubt                         # what had to be assumed about it
        self.slack = slack                         # m along its way: how far it may be ahead of or behind where it is drawn
        self.halt = halt                           # m along its way at which it is taken to stop
        self.length, self.width, self.source = length, width, source
        straight = np.array([[x, y], [x + 200.0 * math.cos(heading), y + 200.0 * math.sin(heading)]])
        self.way = straight if way is None or len(way) < 2 else np.asarray(way, float)
        keep_w = np.concatenate([[True], np.hypot(*np.diff(self.way, axis=0).T) > 1e-6])
        self.way = self.way[keep_w] if keep_w.sum() >= 2 else straight
        d = self.way[-1] - self.way[-2]
        dn = float(np.hypot(*d))
        unit = d / dn if dn > 1e-6 else np.array([math.cos(heading), math.sin(heading)])
        self.way = np.vstack([self.way, self.way[-1] + 200.0 * unit])
        seg = np.hypot(*np.diff(self.way, axis=0).T)
        self.cum = np.concatenate([[0.0], np.cumsum(seg)])

    def poses(self, n: int, sign: int = 0) -> np.ndarray:
        """Where it is at each tick. sign: +1 / -1 = as early / as late as its place and its speed allow."""
        dv = sign * SPREAD[self.source] if self.speed > 0 else 0.0
        s = np.maximum(0.0, max(0.0, self.speed + dv) * DT * np.arange(n) + (sign * self.slack if self.speed > 0 else 0.0))
        if self.halt is not None:
            s = np.minimum(s, self.halt)
        return self.along(s)

    def along(self, s: np.ndarray) -> np.ndarray:
        """[x, y, heading] at these metres along its way."""
        at = lambda q: np.stack([np.interp(q, self.cum, self.way[:, 0]), np.interp(q, self.cum, self.way[:, 1])], axis=1)
        p = at(s)
        if self.speed < 0.5:
            return np.c_[p, np.full(len(s), self.heading)]
        s_hi = np.minimum(s + 1.5, float(self.cum[-1]))
        s_lo = np.maximum(s_hi - 3.0, 0.0)
        d = at(s_hi) - at(s_lo)
        return np.c_[p, np.arctan2(d[:, 1], d[:, 0])]


def way_ahead(x: float, y: float, heading: float, trails: Sequence[np.ndarray]) -> Optional[np.ndarray]:
    """The way earlier cars took from here on: the longest trail that passes here in this direction, or that begins
    ahead (trails begin where cars come near enough to be measured)."""
    best, ahead = None, 0.0
    fwd = np.array([math.cos(heading), math.sin(heading)])
    for tr in trails:
        if len(tr) < 3:
            continue
        to = tr[0] - np.array([x, y])
        along = float(to @ fwd)
        if 3.0 < along < 40.0 and abs(float(to @ [-fwd[1], fwd[0]])) < 1.5 + 0.12 * along:
            go = tr[2] - tr[0]
            if abs(math.sin(math.atan2(go[1], go[0]) - heading)) < 0.45 and float(go @ fwd) > 0:
                length = along + float(np.hypot(*np.diff(tr, axis=0).T).sum())
                if length > max(ahead, 8.0):
                    best, ahead = tr, length
                continue
        d = np.hypot(tr[:, 0] - x, tr[:, 1] - y)
        i = int(np.argmin(d[:-1]))
        seg = tr[i + 1] - tr[i]
        if d[i] > 6.0 or float(np.hypot(*seg)) < 0.3:
            continue
        u = seg / np.hypot(*seg)
        off = np.array([x, y]) - tr[i]
        side = float(off @ np.array([-u[1], u[0]]))
        turn = math.atan2(math.sin(math.atan2(u[1], u[0]) - heading), math.cos(math.atan2(u[1], u[0]) - heading))
        if abs(side) > 1.5 or abs(turn) > math.radians(25):
            continue
        rest = tr[i + 1:][((tr[i + 1:] - [x, y]) @ u) > 0.5] if float(off @ u) > 0 else tr[i + 1:]
        if not len(rest):
            continue
        length = float(np.hypot(*np.diff(np.vstack([[x, y], rest]), axis=0).T).sum())
        if length > max(ahead, 8.0):
            best, ahead = rest, length
    if best is None:
        return None
    # its own place beside the trail fades into the trail over the first metres
    return np.vstack([[x, y], best])


def _lane_at(x: float, y: float, trails: Sequence[np.ndarray]) -> Optional[float]:
    """Heading of the traffic that has passed through this place, if any has."""
    for tr in reversed(trails):
        d = np.hypot(tr[:, 0] - x, tr[:, 1] - y)
        i = min(int(np.argmin(d)), len(tr) - 2)
        seg = tr[i + 1] - tr[i]
        n = float(np.hypot(*seg))
        if n > 0.3 and d[i] < 3.0 and abs(float((np.array([x, y]) - tr[i]) @ [-seg[1], seg[0]]) / n) < 1.6:
            return math.atan2(seg[1], seg[0])
    return None


def slack(x: float, y: float, track: Dict[str, Any]) -> float:
    """How far a moving car may be from where it is drawn, along its way. With SPREAD this covers about 9 of 10 errors of the place
    2.5 s ahead in the CARLA tests of 2026-12-10 (cars in steady lanes, n=1900): 1.2 m up to 20 m away, 1.9 m at 25 m, 2.2 m
    (not measured yet) at 35 m; 8 of 10 (3.3 m) at 45 m."""
    far = min(max(0.0, math.hypot(x, y) - 15.0), 35.0)
    return 0.3 + 0.05 * far if track.get("known") else 0.4 + 0.07 * far


def from_map(objects: Sequence[Dict[str, Any]], trails: Sequence[np.ndarray], lane_speed: Any = None, halt_ahead: Any = None) -> List[Other]:
    """The road users of a (refined) map. lane_speed(way) -> (speed, spread, cars) of the traffic measured along a way.
    halt_ahead(x, y, heading) -> metres to the next place where cars have stood in this lane."""
    out = []
    for o in objects:
        if o["cls"] in ("stop_sign", "traffic_light"):
            continue
        k, mine = o.get("track") or {}, o.get("mine") or ()
        group = GROUPS.get(o["cls"])
        yaw, speed = o.get("yaw_rel_deg"), o.get("speed_mps")
        told = speed is not None and ("speed_mps" in mine or (not k and "you" in (o.get("by") or "")))
        h = math.radians(float(yaw or 0.0))
        v = float(speed or 0.0)
        source = "you" if told else "measured" if k.get("known") else "lane" if k.get("flow") else "image"
        if source == "measured" and v > 1.5 and "yaw_rel_deg" not in mine:
            h = math.atan2(k["v_left"], k["v_fwd"])
        x, y = float(o["fwd"]), float(o["left"])
        if source == "measured" and not {"fwd", "left"} & set(mine) and math.hypot(x - k.get("fwd", x), y - k.get("left", y)) < 1.5:
            x, y = float(k["fwd"]), float(k["left"])           # steadier than the box of one look
        doubt = ""
        stands = v < (STANDS_MPS if group in ("vehicle", None) else WALKS_MPS) or bool(k.get("still_s") and not told)
        if group == "vehicle" and o["cls"] != "parking" and (yaw is None or stands) and not (told and yaw is not None) and source != "measured" and not k.get("still_s"):
            # Nobody has measured that it stands. In a lane with traffic it drives like the others there.
            lane = _lane_at(x, y, trails) if yaw is None or way_ahead(x, y, h, trails) is None else h
            way = None if lane is None else way_ahead(x, y, lane, trails)
            pace = lane_speed(way) if way is not None and lane_speed is not None else None
            if pace is not None and not (told and stands):
                h, v, source, stands = lane, (v if told else pace[0]), ("you" if told else "image"), False
                doubt = f"its {'heading' if told else 'speed'} is not known: taken to drive with the traffic of its lane at {v:.0f} m/s" + ("" if told else ". If you see that it stands, m.change(id, speed_mps=0)")
            elif stands and speed is None:
                doubt = "its speed is not known: taken to stand. If it may be moving, give it a speed and a heading (m.change) first"
            elif stands and not told:
                doubt = "it reads as standing in one image only: hold 10 ticks and ask again before you rely on it"
            elif yaw is None:
                doubt = "its heading is not known: taken to drive your way. Give it one (m.change yaw_rel_deg) first"
        sets_off = bool(k.get("sets_off") and source == "measured" and "speed_mps" not in mine and o["cls"] != "parking")
        if sets_off:
            # seen in one image only, but if it is true the way is closed in a second or two
            stands, v, source = False, SETS_OFF_MPS, "image"
            doubt = "it stood, and the last image shows it setting off: do not count on it staying there"
        if stands:
            v = 0.0
        way = way_ahead(x, y, h, trails) if v > 0 else None
        if way is not None and lane_speed is not None and source != "you" and not sets_off:
            lane = lane_speed(way)
            # In steady traffic the cars before it say more about its speed than its own few boxes do,
            # except when a single-image reading looks markedly slower (e.g. braking/accelerating).
            if lane is not None and ((source == "lane") or (source == "measured" and abs(lane[0] - v) < 2.5)
                                     or (source == "image" and v >= 0.6 * lane[0])):
                v, source = (0.3 * v + 0.7 * lane[0] if source == "measured" else lane[0]), "steady"
        halt = halt_ahead(x, y, h, k.get("n"), not k.get("sets_off")) if halt_ahead is not None and group == "vehicle" and not told and 0.0 < v < ROLLS_MPS else None
        if halt is not None and halt < v ** 2 / (2 * HALT_DECEL) - AT_LINE_M:
            halt = None
        halt = None if halt is None else max(halt, 0.0)
        if halt is not None and not doubt:
            doubt = f"it is taken to stop {max(halt, 0.0):.0f} m farther on, where cars before it stopped. If it has the way free there, do not rely on that"
        out.append(Other(o["id"], x, y, h, v, float(o["length_m"]), float(o["width_m"]), source, way, doubt, slack(x, y, k) if v > 0 and not told else 0.0, halt))
    return out


def _along(way: np.ndarray, x: float, y: float, heading: float) -> bool:
    """Does `way` pass through this place in this direction?"""
    seg = np.diff(way, axis=0)
    n2 = np.maximum((seg ** 2).sum(axis=1), 1e-9)
    d = np.array([x, y]) - way[:-1]
    s = np.clip((d * seg).sum(axis=1) / n2, 0.0, 1.0)
    off = np.hypot(*(d - s[:, None] * seg).T)
    i = int(np.argmin(off))
    return bool(off[i] < 2.0 and math.cos(math.atan2(seg[i][1], seg[i][0]) - heading) > 0.85)


def _sight(way: np.ndarray, trails: Sequence[np.ndarray]) -> float:
    """How far off the cars of this lane come into view: SIGHT_M, or less behind an obstacle, judged by the cars before."""
    far = [math.hypot(*tr[0]) for tr in trails if len(tr) >= 3 and _along(way, *tr[len(tr) // 2], math.atan2(*(tr[-1] - tr[0])[::-1]))]
    mid = float(np.median(far)) if len(far) >= 3 else SIGHT_M
    return mid if mid < OCCLUDED_M else SIGHT_M


def unseen(others: Sequence[Other], trails: Sequence[np.ndarray], spacings: Dict[str, List[float]], lane_speed: Any = None) -> List[Other]:
    """One car per lane of moving traffic that the cameras may not show yet: behind the last one seen in it, or, in a lane
    that had traffic and shows nobody now, where its cars come into view."""
    out = []
    measured = [o.speed for o in others if o.speed > 3.0 and o.source in ("steady", "measured", "lane")]
    for o in others:
        # far off and not measured: where it is and how fast is too uncertain, so the lane counts as full from there on
        if o.source == "image" and o.speed > 2.0 and math.hypot(o.x, o.y) > 30.0:
            out.append(Other(f"{o.id} (far, not measured)", o.x, o.y, o.heading, max([o.speed + 1.0] + [v for v in measured if v < 2.0 * o.speed + 3.0]), o.length, o.width,
                             "unseen", o.way, guessed=o.guessed))
    moving = [o for o in others if o.speed > 3.0 and o.source != "image"]
    for o in moving:
        u = np.array([math.cos(o.heading), math.sin(o.heading)])
        rel = [(np.array([q.x - o.x, q.y - o.y]), q) for q in others if q is not o and q.speed > 1.5]
        next_one = min((-float(d @ u) for d, q in rel if -60.0 < float(d @ u) < -3.0 and abs(float(d @ [-u[1], u[0]])) < 2.0 - 0.02 * float(d @ u)
                        and math.cos(q.heading - o.heading) > 0.85), default=None)
        known = spacings.get(o.id) or []
        usual = max(known) if len(known) >= 3 else math.inf
        if next_one is not None and next_one <= TOO_GOOD * usual:
            continue                                               # not the last one of its lane
        missed = next_one is not None
        dist = usual if missed else min(known) if len(known) >= 2 else 0.0
        back = np.array([o.x, o.y]) - max(dist, o.length + 2.0) * u
        # It would have been seen if it were near.
        sight = _sight(o.way, trails)
        while math.hypot(*back) < sight and float(-back @ u) > 0 and math.hypot(o.x - back[0], o.y - back[1]) < usual:
            back = back - 1.0 * u
        h = o.heading
        w = way_ahead(float(back[0]), float(back[1]), h, trails)
        out.append(Other(f"a car behind {o.id} that the last image may have missed (they come at most {usual:.0f} m apart)" if missed else f"an unseen car behind {o.id}", float(back[0]), float(back[1]), h, o.speed, 4.8, 2.0, "unseen",
                         w if w is not None else np.vstack([back, o.way]), guessed=o.guessed if w is None else False))
    for tr in reversed(trails) if lane_speed is not None else ():
        pace = lane_speed(tr) if len(tr) >= 3 else None
        i = len(tr) // 2
        if pace is None or any(o.speed > 3.0 and _along(o.way, *tr[i], math.atan2(*(tr[min(i + 1, len(tr) - 1)] - tr[i - 1])[::-1])) for o in [*others, *out]):
            continue
        u = (tr[2] - tr[0]) / max(float(np.hypot(*(tr[2] - tr[0]))), 1e-6)
        back, sight = np.array(tr[0]), _sight(tr, trails)
        while math.hypot(*back) < sight and float(-back @ u) > 0:
            back = back - 1.0 * u
        out.append(Other("the next car of a lane that had traffic and shows nobody now", float(back[0]), float(back[1]), math.atan2(u[1], u[0]), pace[0], 4.8, 2.0,
                         "unseen", np.vstack([back, tr]) if float(np.hypot(*(back - tr[0]))) > 0.5 else tr))
    return out


# ------------------------------------------------------------------------------ the answer
def _follower(o: Other) -> bool:
    """Behind us in our own lane, not the one beside it, going our way: it waits for us, whatever its speed is now."""
    return o.x < -2.0 and abs(o.y) < 1.5 and abs(math.sin(o.heading)) < 0.5 and math.cos(o.heading) > 0


class Check:
    """One path against the traffic. start: ticks from now until the car sets off."""

    def __init__(self, own: np.ndarray, others: Sequence[Other], ego: Dict[str, float], length_m: float = 1e9) -> None:
        """length_m: how far the path goes that was asked about; nothing is checked beyond it."""
        self.own, self.ego = own, ego
        self.others = [o for o in others if not _follower(o)]
        self.n = len(own)
        self.cum = np.concatenate([[0.0], np.cumsum(own[1:, 3] * DT)])
        self.last = int(np.searchsorted(self.cum, length_m))       # ticks of driving until its end
        self.others = [o for o in self.others if self._near(o)]
        self._way: Dict[Tuple[int, int], np.ndarray] = {}
        self._memo: Dict[Tuple[str, int], Any] = {}

    def _near(self, o: Other) -> bool:
        """Can its way come near the path at all?"""
        mine = self.own[:self.last + 2:4, :2]
        s = np.arange(0.0, min(float(o.cum[-1]), (o.speed + SPREAD[o.source]) * HORIZON_S + 2.0) if o.speed > 0 else 1.0, 2.0)
        its = np.stack([np.interp(s, o.cum, o.way[:, 0]), np.interp(s, o.cum, o.way[:, 1])], axis=1)
        d = np.hypot(mine[:, None, 0] - its[None, :, 0], mine[:, None, 1] - its[None, :, 1])
        return float(d.min()) < 2.7 + math.hypot(o.length, o.width) / 2 + 3.0

    def _poses(self, i: int, sign: int) -> np.ndarray:
        if (i, sign) not in self._way:
            self._way[(i, sign)] = self.others[i].poses(self.n, sign)
        return self._way[(i, sign)]

    def start(self, wait: int) -> Dict[str, Any]:
        """Clearance to every road user when setting off in `wait` ticks: at its speed, and at the worse of the two speeds
        its reading allows."""
        first = int(np.searchsorted(self.cum, 0.1))                # ticks until it moves
        end = min(wait + self.last, self.n - 1) + 1                # checked: ticks [wait + first, end)
        t = np.arange(wait + first, end)
        own = self.own[t - wait]
        rows = []
        for i, o in enumerate(self.others):
            if not len(t):
                break
            beside = None
            if o.source == "unseen":
                g, worst = self._lane(i, t, wait, 0), float(self._lane(i, t, wait, 1).min())
            elif o.speed <= 0:
                g = self._still(i)[t - wait]
                worst = float(g.min())
            else:
                g, beside = self._passing(i, t, wait, 0)
                worst = min(float(self._passing(i, t, wait, q)[0].min()) for q in (-1, 1))
                if wait > 0:
                    tw = np.arange(0, min(wait + first, self.n))
                    if len(tw):
                        gw = float(gaps(np.repeat(self.own[:1], len(tw), axis=0), self._poses(i, 0)[tw], self.ego, o.length, o.width).min())
                        if gw < BARE_M:
                            worst = min(worst, gw)
                            g = np.minimum(g, gw)
            k = int(np.argmin(g))
            p, q = own[k], self._poses(i, 0)[t[k]]
            ahead = float((q[0] - p[0]) * math.cos(q[2]) + (q[1] - p[1]) * math.sin(q[2]))     # > 0: it has passed in front of us
            m, joins = float(g[k]), None
            if o.speed > 0:
                joins = self._joined(i, wait, end - 1)
                if joins is not None:
                    m, worst = min(m, joins["spare_m"]), min(worst, joins["spare_m"])
            rows.append({"id": o.id, "m": round(m, 2), "worst_m": round(min(worst, m), 2), "t": round(t[k] * DT, 2), "unseen": o.source == "unseen", "joins": joins, "beside": beside,
                         "behind_it": ahead > 0 and o.source != "unseen", "still": o.speed <= 0, "speed": o.speed, "source": o.source,
                         "spread": SPREAD[o.source] if o.speed > 0 else 0.0, "slack": round(o.slack, 1)})
        rows.sort(key=lambda r: (r["m"], r["worst_m"]))
        clear = bool(len(t)) and wait + self.last < self.n and all(r["m"] >= STILL_M if r["still"] else r["m"] >= GOOD_M and r["worst_m"] >= BARE_M for r in rows)
        return {"wait": wait, "rows": rows, "clear": clear, "m": min([r["m"] for r in rows] or [99.0]), "worst_m": min([r["worst_m"] for r in rows] or [99.0])}

    def _passing(self, i: int, t: np.ndarray, wait: int, sign: int) -> Tuple[np.ndarray, Optional[float]]:
        """Distance to a moving one at ticks t. One that passes while our body is still in the strip it stands in, and the tail of
        one that has passed us when we leave it, come no nearer than if we had stayed: where the car stands less than GOOD_M
        beside a lane no start would ever do otherwise. That counts as GOOD_M, and the second value is how near it really
        passes. The next car gets no such allowance."""
        o, own, its = self.others[i], self.own[t - wait], self._poses(i, sign)[t]
        g = gaps(own, its, self.ego, o.length, o.width)
        early = ~np.maximum.accumulate(_leaves_strip(self, own, 0.1))
        if not early.any() or g[early].min() >= GOOD_M:
            return g, None
        k = min(int(early.argmin()), len(own) - 1)                  # leaving the strip: has it passed us by then?
        if (its[k, 0] - own[k, 0]) * math.cos(its[k, 2]) + (its[k, 1] - own[k, 1]) * math.sin(its[k, 2]) > 0.0:
            early = np.ones(len(own), bool)
        all_its = self._poses(i, sign)
        stay = float(gaps(np.repeat(self.own[:1], len(all_its), axis=0), all_its, self.ego, o.length, o.width).min())
        same = (g[early] < GOOD_M) & (g[early] >= max(stay - 0.1, BARE_M))
        if not same.any():
            return g, None
        near, out = float(g[early][same].min()), g.copy()
        out[np.nonzero(early)[0][same]] = GOOD_M
        return out, round(near, 2)

    def _joined(self, i: int, wait: int, tick: int) -> Optional[Dict[str, float]]:
        """A faster car close behind in the lane the path ends in: the room to it then, and what is left of that once we
        have sped up to its speed."""
        o, p, q = self.others[i], self.own[tick - wait], self._poses(i, 0)[tick]
        d = q[:2] - p[:2]
        c, s = math.cos(p[2]), math.sin(p[2])
        along, side, faster = float(d[0] * c + d[1] * s), float(-d[0] * s + d[1] * c), o.speed - float(p[3])
        if not -40.0 < along < 0.0 or abs(side) > 2.0 or math.cos(q[2] - p[2]) < 0.85 or faster <= 0.0:
            return None
        room = -along - self.ego["rear_m"] - o.length / 2
        return {"room_m": round(max(0.0, room), 1), "speed": round(o.speed, 1), "spare_m": round(max(0.0, room - faster ** 2 / (2 * CATCH_UP)), 2)}

    def _still(self, i: int) -> np.ndarray:
        """Distance to a standing one at every tick of driving: the same for every start."""
        if ("still", i) not in self._memo:
            o = self.others[i]
            self._memo[("still", i)] = gaps(self.own, self._poses(i, 0), self.ego, o.length, o.width)
        return self._memo[("still", i)]

    def _lane(self, i: int, t: np.ndarray, wait: int, sign: int) -> np.ndarray:
        """Distance at ticks t to a lane full of cars behind the last one in view, until we drive along in that lane ourselves."""
        o = self.others[i]
        v = o.speed + sign * SPREAD["unseen"]
        if ("lane", i) not in self._memo:
            s, d = lane_gaps(self.own[:self.last + 2], o.way, o.cum, self.ego,
                             o.length / 2 + (o.speed + SPREAD["unseen"]) * HORIZON_S + 1.0, half_width=max(1.0, o.width / 2))
            k = np.hypot(self.own[:self.last + 2, None, 0] - o.way[None, :-1, 0], self.own[:self.last + 2, None, 1] - o.way[None, :-1, 1]).argmin(axis=1)
            seg = np.diff(o.way, axis=0)[k]
            seg_len = np.maximum(np.hypot(*seg.T), 1e-6)
            off = self.own[:self.last + 2, :2] - o.way[k]
            beside = np.abs(off[:, 1] * seg[:, 0] - off[:, 0] * seg[:, 1]) / seg_len
            ego_s = o.cum[k] + np.clip((off[:, 0] * seg[:, 0] + off[:, 1] * seg[:, 1]) / seg_len, 0.0, seg_len)
            # in the lane and along it: mask only unseen-stream positions still behind ego (_joined checks speed);
            # an unseen stream that has already reached or overtaken the merge point must never be masked out.
            aligned = (np.cos(np.arctan2(seg[:, 1], seg[:, 0]) - self.own[:self.last + 2, 2]) > 0.87) & (beside < 1.2) & (np.arange(len(d)) > 10)
            behind_ego = s[None, :] < (ego_s[:, None] - self.ego["rear_m"])
            d[aligned[:, None] & behind_ego] = 99.0
            self._memo[("lane", i)] = (s, d)
        s, d = self._memo[("lane", i)]
        j = np.searchsorted(s, o.length / 2 + v * DT * t, side="right") - 1
        return d[np.minimum(t - wait, len(d) - 1), np.clip(j, 0, len(s) - 1)]

    def stop_gap(self, wait: int, k: int, unseen: bool = False, at: Optional[int] = None) -> Dict[int, float]:
        """Clearance to each of the others over the seconds after a stop, if the car, set off `wait` ticks from now, brakes k
        ticks later. unseen: also to the lanes whose next car is not in view. at: standing at that tick's place instead.
        The lesser of two places to come to rest: a car that is gathering speed goes on doing so for a moment (aborted
        starts of the CARLA tests: 5.1 m from 7.7 m/s instead of 3.3, 0.9 m from 2 m/s instead of 0.5)."""
        v = float(self.own[k, 3])
        if at is None:
            ends = [min(int(np.searchsorted(self.cum, self.cum[k] + m)), self.n - 1) for m in (brake_distance(v), brake_distance(v + 0.7) + 0.1 * v)]
            near, far = (self._stands_at(wait, k, j, v, unseen) for j in (ends if v > 0.3 else ends[:1] * 2))
            return {i: min(near.get(i, 99.0), far.get(i, 99.0)) for i in {**near, **far}}
        return self._stands_at(wait, k, at, v, unseen)

    def _stands_at(self, wait: int, k: int, j: int, v: float, unseen: bool) -> Dict[int, float]:
        a = min(wait + k + int(v / 6.0 / DT), self.n - 1)
        t = np.arange(a, min(a + int(STOP_LOOK_S / DT), self.n - 1) + 1)
        own, out = np.repeat(self.own[j:j + 1], len(t), axis=0), {}
        for i, o in enumerate(self.others):
            if o.source == "unseen":
                if unseen and j <= self.last + 1:
                    s, d = lane_gaps(self.own[j:j + 1], o.way, o.cum, self.ego, o.length / 2 + o.speed * HORIZON_S + 1.0)
                    out[i] = float(d[0, np.clip(np.searchsorted(s, o.length / 2 + o.speed * DT * t[-1], side="right") - 1, 0, len(s) - 1)])
            elif o.source != "image" or math.hypot(o.x, o.y) < OCCLUDED_M:          # one image, far off: its place and speed say nothing
                g = gaps(own, self._poses(i, 0)[t], self.ego, o.length, o.width)
                # nearest at the first moment and then going away: it passes whatever we do, unless it already hits (0.0 m) at t=a
                past = unseen and o.speed > 2.0 and g[0] > 0.0 and int(g.argmin()) <= 1 and g[-1] > 3.0
                out[i] = float(g[min(6, len(g) - 1):].min()) if past else float(g.min())
        return out

    def standing_room(self) -> Tuple[float, bool]:
        """If it brakes now: the least room to anybody while it stands there, cars not yet in view included, and whether that
        is a place to stay at."""
        g = self.stop_gap(0, 0, True)
        return min(g.values(), default=99.0), all(m >= (GOOD_M if self.others[i].speed > 0 else STILL_M) for i, m in g.items())

    def abort_until(self, wait: int) -> Optional[float]:
        """Seconds after setting off until which braking still keeps the body clear of everyone (0.3 m, or what there is
        where the car stands anyway)."""
        last, here = None, None
        for k in range(0, min(self.n - wait, int(4.0 / DT))):
            g = self.stop_gap(wait, k, True)
            here = g if here is None else here
            if any(m < min(0.3, here.get(i, 99.0) - 0.05) for i, m in g.items()):
                return last
            last = k * DT
        return last


def _leaves_strip(check: Check, own: np.ndarray, by: float = LEAVES_M) -> np.ndarray:
    """At each tick: is the body, on either side, more than `by` outside the strip it stands in now?"""
    half = check.ego["half_width_m"]
    return np.abs(own[:, 1]) + check.ego["front_m"] * np.abs(np.sin(own[:, 2])) + half * np.abs(np.cos(own[:, 2])) > half + by


def _runs_beside(check: Check, own: np.ndarray, o: Other) -> bool:
    """Does its way run along our own lane, either way, from here to where our path turns off? A car that turns across our front
    does not, whatever its heading is now."""
    turns = np.abs(own[:, 2]) > math.radians(20)
    ahead = max(6.0, float(own[int(np.argmax(turns)), 0]) if turns.any() else float(own[-1, 0]))
    s = np.arange(0.0, min(float(o.cum[-1]), 150.0), 0.5)
    w = np.stack([np.interp(s, o.cum, o.way[:, 0]), np.interp(s, o.cum, o.way[:, 1])], axis=1)
    d = np.diff(w, axis=0)
    here = (w[:-1, 0] > -3.0) & (w[:-1, 0] < ahead) & (np.abs(w[:-1, 1]) < 6.0)
    return bool(here.any() and (np.abs(d[here, 1]) < 0.35 * np.abs(d[here, 0])).all())


def waiting_point(check: Check) -> Optional[float]:
    """Metres along the path to the place to wait at: RUN_UP_M before the nose would stand NOSE_M short of the first lane with
    traffic that the path crosses. None if no lane with traffic is crossed, or the car is there already."""
    lanes = [o for o in check.others if o.speed > 3.0]
    if not lanes:
        return None
    own = check.own[:check.last + 1]
    near = np.zeros(len(own), bool)
    for o in lanes:
        room = lane_gaps(own, o.way, o.cum, check.ego, 150.0)[1][:, -1]
        if room[0] >= BESIDE_M and not (_guess(o) and _runs_beside(check, own, o)):
            near |= room < NOSE_M
        elif _runs_beside(check, own, o):
            # So near that its way, some decimetres off, may even touch us here, or lie on the wrong side of us. It is entered
            # where the body leaves the strip it stands in now; on either side, since too early is the safe mistake.
            near |= _leaves_strip(check, own)
        elif room[0] < NOSE_M:
            return None                                            # the nose is at a lane that crosses in front of us: no farther
        else:
            near |= room < NOSE_M
    k = int(np.argmax(near)) - 1 if near.any() else -1
    return float(check.cum[k]) - RUN_UP_M if k > 0 and check.cum[k] - RUN_UP_M > 0.8 else None


def _guess(o: Other) -> bool:
    """Straight on from one heading, far off: where it passes beside us is metres wrong. It is measured again from nearer."""
    return o.guessed and math.hypot(o.x, o.y) > 20.0


def _swing(moved: float) -> float:
    """Degrees the heading may be off after moving up this many metres."""
    return SWING_DEG * min(1.0, max(moved, 0.0) / SWING_AFTER_M)


def _swung(own: np.ndarray, rad: Any) -> np.ndarray:
    """Poses turned by rad about the rear axle: where the body is if the heading comes out that far off the path's."""
    c, s = np.cos(own[:, 2]), np.sin(own[:, 2])
    rear = own[:, :2] - REAR_AXLE_M * np.c_[c, s]
    h = own[:, 2] + rad
    return np.c_[rear + REAR_AXLE_M * np.c_[np.cos(h), np.sin(h)], h]


def room_at(pose: np.ndarray, tick: int, cars: Sequence[Other], ego: Dict[str, float], swing: float = SWING_DEG) -> Tuple[float, Optional[str], float]:
    """Least room to the body standing at pose ([x, y, heading]) from `tick` on, to whom, and to that one with the body
    straight. Each car counts wherever it can be from then to the end of the check, along the way it takes, at the speeds
    its reading allows: what the cars before it drove, curves included, not a straight lane. The cars behind it take the
    same way. The body is also tried turned by `swing` degrees either way: the heading after a move is that far off."""
    best: Tuple[float, Optional[str], float] = (99.0, None, 99.0)
    bodies = [_swung(pose[None, :3], math.radians(a)) for a in (0.0, -swing, swing)]
    for o in cars:
        dv = SPREAD[o.source]
        lo = 0.0 if o.source == "unseen" else max(0.0, (o.speed - dv) * tick * DT - o.slack)
        hi = min(float(o.cum[-1]), (o.speed + dv) * HORIZON_S + o.slack + o.length)
        if o.halt is not None:                    # it stands there from then on
            hi = min(hi, o.halt)
            lo = min(lo, hi)
        if hi < lo:
            continue
        its = o.along(np.arange(lo, hi + 0.25, 0.5))
        m = [float(gaps(np.repeat(b, len(its), axis=0), its, ego, o.length, o.width).min()) for b in bodies]
        if min(m) < best[0]:
            best = (min(m), o.id, m[0])
    return best


def _move_room(go: Check, at: int, cars: Sequence[Other]) -> Optional[str]:
    """Who comes too near on the way to the place at tick `at` (moving up takes seconds: the body is checked all along it,
    against where each car is then). The heading may come out _swing(metres moved) off, growing along the move."""
    own = go.own[:at + 1]
    part = np.clip(go.cum[:at + 1] / max(float(go.cum[at]), 0.1), 0.0, 1.0)
    end = _swing(float(go.cum[at]))
    bodies = [_swung(own, math.radians(a) * part) for a in (-end, 0.0, end)]
    for o in cars:
        g = {q: min(float(gaps(b, o.poses(go.n, q)[:at + 1], go.ego, o.length, o.width).min()) for b in bodies) for q in (-1, 0, 1)}
        if g[0] < GOOD_M or min(g.values()) < BARE_M:
            return o.id
    return None


def waiting_place(option: Dict[str, Any], others: Sequence[Other], ego: Dict[str, float], drive: Any) -> Dict[str, Any]:
    """The farthest place, up to the option's wait_at, where the moving cars keep GOOD_M from the body standing there (room_at,
    askew by _swing of the distance moved). at: metres along the path, None if there is none. go: the move there at MOVE_UP_MPS.
    beyond: (who, metres askew, metres straight, degrees askew) at the first place that does not keep it. safer: whether any
    place ahead has more room than where the car stands."""
    top = option["found"]["wait_at"]
    go = Check(drive(option["waypoints"], MOVE_UP_MPS), others, ego, top)
    top_c = min(top, float(go.cum[-1]))
    cars = [o for o in go.others if o.speed > 3.0 and not _guess(o)]
    beyond, d, most = None, top_c, 0.0
    while d > 0.8:
        k = min(int(np.searchsorted(go.cum, d)), go.n - 1)
        m, oid, straight = room_at(go.own[k], k, cars, ego, _swing(d))
        if m >= GOOD_M:
            # if we backed off from an unsafe place just ahead, also check +0.5 m stopping overshoot stays clear
            if beyond is not None and d + 0.5 <= top_c:
                ko = min(int(np.searchsorted(go.cum, d + 0.5)), go.n - 1)
                mo, _, _ = room_at(go.own[ko], ko, cars, ego, _swing(d + 0.5))
                if mo < BARE_M:
                    most = max(most, m)
                    d -= 0.5
                    continue
            return {"at": d, "go": go, "tick": k, "beyond": beyond, "safer": True}
        beyond, most = beyond or (oid, round(m, 2), round(straight, 2), round(_swing(d), 1)), max(most, m)
        d -= 0.5
    # where it stands now its heading is known
    return {"at": None, "go": go, "tick": None, "beyond": beyond, "safer": most > room_at(go.own[0], 0, cars, ego, 0.0)[0] + 0.05}


def scan(check: Check, longest: int = 60, step: int = 2) -> Dict[str, Any]:
    """All start times, the windows that work, and the best one."""
    starts = [check.start(w) for w in range(0, longest + 1, step)]
    good = [s for s in starts if s["clear"]]
    windows: List[List[int]] = []
    for s in good:
        if windows and s["wait"] - windows[-1][1] <= step:
            windows[-1][1] = s["wait"]
        else:
            windows.append([s["wait"], s["wait"]])
    # the first window; within it the start that leaves most if a speed is wrong
    pick = max((s for s in good if windows[0][0] <= s["wait"] <= windows[0][1]), key=lambda s: (min(s["worst_m"], 1.5), min(s["m"], 2.0), -s["wait"])) if good else None
    near = max(starts, key=lambda s: (s["worst_m"], s["m"]))
    return {"starts": starts, "windows": windows, "best": pick, "closest": near, "wait_at": waiting_point(check)}


def tighter(waypoints: np.ndarray, radius: float, deeper: float = 0.0, swing: float = 0.0) -> Optional[np.ndarray]:
    """Another path to the exit of the given one: straight on, one arc, then 8 m along the exit. None if the exit is not
    to one side, or too near for this radius. deeper: the exit line this much farther on, away from what stands beside it on
    our side. swing: first this far over to the side away from the turn."""
    w = np.asarray(waypoints, float)
    u = w[-1] - w[-3] if len(w) >= 3 else w[-1] - w[-2]
    u = u / max(float(np.hypot(*u)), 1e-6)
    phi = math.atan2(u[1], u[0])
    if not math.radians(35) < abs(phi) < math.radians(150):
        return None
    side = math.copysign(1.0, phi)
    y0 = -side * swing
    meet = w[-1][0] + deeper / abs(u[1]) + u[0] / u[1] * (y0 - w[-1][1])             # where the exit line crosses our own line
    d0 = meet - radius * math.tan(abs(phi) / 2)
    if d0 < (0.0 if swing == 0.0 else 8.0 * swing):      # no room to swing out gently
        return None
    p = [(x, y0 * (1 - math.cos(math.pi * x / d0)) / 2) for x in np.arange(1.5, d0, 1.5)]
    p += [(d0 + radius * math.sin(t), y0 + side * radius * (1 - math.cos(t))) for t in np.linspace(0.0, abs(phi), max(5, int(abs(phi) * radius / 1.5)))]
    end = np.array(p[-1])
    p += [tuple(end + u * z) for z in np.arange(1.5, 8.1, 1.5)]
    p = np.array(p)
    return p[np.hypot(p[:, 0], p[:, 1]) > 0.6]


def length(waypoints: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(np.vstack([np.zeros((1, 2)), waypoints]), axis=0), axis=1).sum())


def _before_contact(o: Dict[str, Any]) -> bool:
    """Is the place to wait at really in front of where this path meets the traffic?"""
    check = o["check"]
    t = [r["t"] for r in o["found"]["starts"][0]["rows"] if r["m"] <= 0.0 and r["speed"] > 3.0]
    return not t or float(check.cum[min(int(min(t) / DT), check.n - 1)]) > o["found"]["wait_at"]


def advise(waypoints: np.ndarray, target: float, others: Sequence[Other], ego: Dict[str, float], drive: Any) -> Dict[str, Any]:
    """The path asked about, and, if it has no start, tighter and quicker ones to the same exit. drive(waypoints, target) ->
    own_motion. Each option: name, waypoints, target, check, found."""
    def option(name: str, w: np.ndarray, v: float) -> Dict[str, Any]:
        check = Check(drive(w, v), others, ego, length(w))
        return {"name": name, "waypoints": w, "target": v, "check": check, "found": scan(check)}

    asked = option("your path", waypoints, target)
    out = {"asked": asked, "other": None}
    if asked["found"]["best"] is not None:
        return out
    tries = [(None, QUICK_MPS, 0.0, 0.0)] if target < QUICK_MPS else []
    tries += [(r, v, 0.0, 0.0) for r in TIGHT_M for v in sorted({target, QUICK_MPS})]
    # only if none of these has a start: swinging out first; and last, as it brings the car nearer to the far side of the
    # exit road, the exit a little farther on
    swung = [(r, QUICK_MPS, 0.0, SWING_M) for r in TIGHT_M[:2]]
    deeper = [(r, QUICK_MPS, DEEPER_M, b) for r in TIGHT_M[:2] for b in (0.0, SWING_M)]
    options: List[Dict[str, Any]] = []
    good: List[Dict[str, Any]] = []
    usual = 0
    for batch in (tries, swung, deeper):
        for r, v, a, b in batch if not good else ():
            w = waypoints if r is None else tighter(waypoints, r, a, b)
            if w is not None:
                options.append(option("your path, quicker" if r is None else f"a turn of {r:g} m radius" + (f", {a:g} m deeper into the exit road" if a else "")
                                      + (f", swinging out {b:g} m first" if b else ""), w, v))
        good = [o for o in options if o["found"]["best"] is not None]
        usual = usual or len(options)
    if good:
        out["other"] = max(good, key=lambda o: (min(o["found"]["best"]["worst_m"], 1.0), min(o["found"]["best"]["m"], 1.5)))
    else:
        # nowhere a start: the place to wait at belongs to the tightest path, which goes farthest before it crosses
        far = sorted((o for o in options[:usual] + [asked] if o["found"]["wait_at"] is not None and _before_contact(o)), key=lambda o: -o["found"]["wait_at"])
        # Only a place where the passing cars keep their distance from the body standing there, even a little askew: on route 2091
        # (2026-12-15) the oncoming lane curved towards the place named, and the car moved up into it, twice.
        best: Optional[Tuple[Dict[str, Any], Dict[str, Any]]] = None
        for o in far:
            if best is not None and best[1]["at"] >= o["found"]["wait_at"]:
                break
            got = waiting_place(o, others, ego, drive)
            out["beyond"] = out.get("beyond") or got["beyond"]
            out["safer"] = out.get("safer") or got["safer"]
            if got["at"] is not None and (best is None or got["at"] > best[1]["at"]):
                best = (o, got)
        if best is not None:
            p, got = best
            out["place"], out["wait_at"], out["beyond"] = p, got["at"], got["beyond"]
            # the way there at 3 m/s: does anybody stand in it, or come too near while the car is on it?
            go = got["go"]
            r = next((r for r in Check(go.own, others, ego, got["at"]).start(0)["rows"] if r["still"] and r["m"] < STILL_M), None)
            out["in_the_way"], out["it_stands"] = (r["id"], True) if r else (_move_room(go, got["tick"], [o for o in go.others if o.speed > 0 and not _guess(o)]), False)
    return out


def _text(w: np.ndarray) -> str:
    return "[" + ",".join(f"[{x:.1f},{y:.1f}]" for x, y in w) + "]"


def _row(r: Dict[str, Any]) -> str:
    if r["unseen"]:
        return f"{r['id']}: {r['m']:.1f} m to where it could be" if r["m"] > 0 else f"{r['id']} could be there"
    far = f"{r['m']:.1f} m" if r["m"] > 0 else "CONTACT"
    if r["still"]:
        return f"{r['id']} (standing) {far}"
    bad = "contact" if r["worst_m"] <= 0.0 else f"{r['worst_m']:.1f} m"
    if r.get("beside") is not None and r["m"] >= GOOD_M:
        return f"{r['id']} passes {r['beside']:.1f} m beside you before you are in its lane, about as it would if you stayed"
    return f"{r['id']} {'passes before you' if r['behind_it'] else 'comes after you'}, {far} ({bad} if it is {r['slack']:g} m and {r['spread']:g} m/s off)"


def _near_text(s: Dict[str, Any]) -> str:
    rows = [r for r in s["rows"] if r["m"] < 2.5 or r["worst_m"] < 0.5][:4]
    return "; ".join(_row(r) for r in rows) if rows else "nobody comes within 2.5 m"


def _starts(o: Dict[str, Any]) -> List[str]:
    f, b = o["found"], o["found"]["best"]
    lo, hi = next(w for w in f["windows"] if w[0] <= b["wait"] <= w[1])
    out = [f"    start_in={b['wait']} ({b['wait'] * DT:.1f} s from now; {lo} to {hi} works): {_near_text(b)}"]
    for lo, hi in f["windows"]:
        if lo > b["wait"]:
            out.append(f"    or later, start_in={(lo + hi) // 4 * 2}")
            break
    for r in b["rows"]:
        if r["joins"] and r["joins"]["room_m"] < 25.0 and not r["unseen"]:
            out.append(f"    Where this path ends, {r['id']} is {r['joins']['room_m']:.0f} m behind you in the same lane and does {r['joins']['speed']:.0f} m/s: drive on at that speed at once. "
                       "A plan that runs out brakes the car in the lane.")
            break
    stop = o["check"].abort_until(b["wait"])
    out.append(f"    You can still stop short of everyone until {stop:.1f} s after setting off." if stop is not None else "    There is no safe stop once you have set off.")
    return out


def _staying(check: Check) -> List[str]:
    """Said when the car stands in the way of somebody: waiting there is no safe choice either."""
    # (cars of the lane beside ours pass us all the time)
    near = {i: m for i, m in check.stop_gap(0, 0).items()
            if check.others[i].speed > 2.0 and m < (BARE_M if _runs_beside(check, check.own[:check.last + 1], check.others[i]) else GOOD_M)}
    if not near:
        return []
    i, m = min(near.items(), key=lambda q: q[1])
    return [f"  YOU STAND IN THE WAY: if you stay, {check.others[i].id} {f'passes {m:.1f} m from your body' if m > 0 else 'HITS you'} within {STOP_LOOK_S:.0f} s. There is no reverse, so leave by the first "
            "start below that leaves more than that, on this path or on one that only clears the lane."]


def _too_long(check: Check, headways: Dict[str, List[float]]) -> Optional[str]:
    """Said when the path is in a lane for longer than any gap between its cars is open: then waiting cannot help."""
    worst = None
    for o in check.others:
        h = headways.get(o.id) or []
        if len(h) < 3 or o.speed < 3.0:
            continue
        own = check.own[:check.last + 1]
        inside = lane_gaps(own, o.way, o.cum, check.ego, 150.0)[1][:, -1] < 0.3
        if inside[0]:                                         # a way that grazes us where we stand: from where we turn into it
            if not _runs_beside(check, own, o):
                continue
            inside &= np.maximum.accumulate(_leaves_strip(check, own))
        if not inside.any() or inside[-1]:                    # never in it, or it ends in it: joining is another matter
            continue
        first = int(np.argmax(inside))
        run = int(np.argmin(inside[first:]))                  # the first stretch in it
        mid = own[first + run // 2]
        k = int(np.hypot(*(o.way[:-1] - mid[:2]).T).argmin()) if len(o.way) > 3 else 0
        way = o.way[k + 1] - o.way[k]
        if math.cos(math.atan2(way[1], way[0]) - float(mid[2])) > 0.5:      # it goes our way there: no gap to be waited for
            continue
        took, free = run * DT, h[-1] - (o.length + 2 * GOOD_M) / o.speed
        if took > free and (worst is None or took - free > worst[0]):
            worst = (took - free, o.id, took, free)
    return None if worst is None else (f"    WAITING DOES NOT HELP HERE: this path is in the lane of {worst[1]} for {worst[2]:.1f} s, and between its cars that lane is open for {max(worst[3], 0.0):.1f} s "
                                       "at most. Only a path that is out of it sooner has a start: a tighter turn (5 to 7 m radius), entered from close by.")


def _passes(beyond: Tuple[str, float, float, float]) -> str:
    """How near the binding car passes a place that was not named."""
    who, askew, straight, deg = beyond
    return f"{who} would pass {straight:.1f} m from your body" + (f", {askew:.1f} m if you stand {deg:g} degrees askew" if askew < straight - 0.05 else "")


def describe(advice: Dict[str, Any], headways: Dict[str, List[float]], holds: Sequence[str] = (), end: Optional[str] = None) -> List[str]:
    """The answer as text, for the driver. holds: what on its map keeps the car where it is, whatever the traffic does.
    end: what is wrong with where the path ends."""
    a, o = advice["asked"], advice["other"]
    f = a["found"]
    staying = _staying(a["check"])
    out = [f"CROSSING CHECK from standstill, body to body. The others are taken to keep their speed and never to yield.",
           *(f"  FIRST: {h}" for h in holds), *staying, f"  YOUR PATH ({len(a['waypoints'])} waypoints) at {a['target']:g} m/s:"]
    if a["check"].last >= a["check"].n - 1:
        out.append(f"    It takes longer than the {HORIZON_S:.0f} s that are checked: give a shorter path (8 m into the exit lane) or a higher target_speed.")
    elif f["best"] is not None:
        out += _starts(a)
    else:
        now = f["starts"][0]
        hit = next((r for r in now["rows"] if r["m"] <= 0.0 and not r["unseen"]), None)
        out.append(f"    NO START in the next {f['starts'][-1]['wait'] * DT:.1f} s leaves room ({GOOD_M} m to moving cars, {STILL_M} m to standing ones)."
                   + (f" Setting off now HITS {hit['id']} after {hit['t']:.1f} s." if hit else ""))
        out.append(f"    The closest, start_in={f['closest']['wait']}: {_near_text(f['closest'])}")
        long = _too_long(a["check"], headways)
        if long and o is None:
            out.append(long)
    if end:
        out.append(f"  WHERE IT ENDS: {end}")
    if o is not None:
        out.append(f"  THIS ONE WORKS, {o['name']} to the same exit, target_speed={o['target']:g}, waypoints={_text(o['waypoints'])}")
        out += _starts(o)
        out.append("    Check it against the cameras first: kerbs, islands, and cars waiting in the exit road."
                   + (" It ends nearer to the far side of that road than your path: is there a fence, wall or kerb?" if "deeper" in o["name"] else "")
                   + (" It first moves over to the side away from the turn: is that free?" if "swinging" in o["name"] else ""))
    p, beyond = advice.get("place"), advice.get("beyond")
    if p is not None and not holds:
        at = advice["wait_at"]
        there = (f"your nose is {NOSE_M + RUN_UP_M:.1f} m short of the first lane with traffic (a run-up: no closer); from there the crossing is short and the cars that matter are in view"
                 if beyond is None else f"the passing cars keep {GOOD_M:g} m from your body. No farther: a little farther on {_passes(beyond)}")
        out.append(f"  MOVE UP FIRST. Standing {at:.1f} m farther on, {there}. Go there with stop_at={at + p['check'].ego['front_m']:.1f} target_speed={MOVE_UP_MPS:g} waypoints={_text(p['waypoints'])}, if the "
                   "cameras show nobody crossing in front of you on the way, then ask again."
                   + ("" if not advice.get("in_the_way") else f" BUT {advice['in_the_way']} stands in that way: go round it, or wait behind it if it is a queue." if advice.get("it_stands")
                      else f" NOT YET: {advice['in_the_way']} would come too close on that way now. Let it pass first."))
    elif beyond is not None and not holds:
        out.append(f"  DO NOT MOVE UP: farther along this path {_passes(beyond)}, and {GOOD_M:g} m is needed. "
                   + ("No place ahead keeps that much. " if advice.get("safer") else "No place ahead is safer than where you stand. ")
                   + ("No start leaves room yet either: hold, ask again at once, and take the first start that leaves room." if staying
                      else "Wait here and ask again."))
    for q in sorted((q for q in a["check"].others if q.doubt and math.hypot(q.x, q.y) < 45.0), key=lambda q: math.hypot(q.x, q.y))[:4]:
        out.append(f"  {q.id}: {q.doubt}.")
    guess = [q.id for q in a["check"].others if q.source == "image" and not q.doubt and q.speed > 2.0 and math.hypot(q.x, q.y) < 35.0]
    if guess:
        out.append(f"  The speed of {', '.join(guess[:4])} is a guess from one image: hold 10 ticks and ask again before you rely on it.")
    for oid, h in headways.items():
        if len(h) >= 3:
            out.append(f"  In the lane of {oid} a car comes every {h[0]:.1f} to {h[-1]:.1f} s ({len(h)} measured): do not wait for a longer gap than that.")
            break
    return out
