"""Road users followed from one perception result to the next (map-first sessions, config text_map.track_*).

TransFuser's speed comes from a single image and is off by more than 2 m/s for about 40 % of crossing and
oncoming cars, in either direction; how far a car really moved between two results is right on the median.
So the daemon asks TransFuser every few ticks while the car drives or waits (map_builder.py), and this
module links the boxes: a lasting number per road user, its speed from its displacement, and since when it
has been standing.

One constant-velocity Kalman filter per road user, in the dead-reckoned frame (odometry.py), where things
that stand still stay put. Uses only what the sensors track allows. No CARLA here.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from reins.odometry import Pose

GROUPS = {"vehicle": "vehicle", "parking": "vehicle", "special": "vehicle", "walker": "walker", "biker": "biker"}
KEEP_TRAILS_S = 90.0
HALT_S = 1.0                          # a car that stands this long marks a place where cars halt (a stop line, a queue)
LOST_AFTER_S = 1.6                    # not seen for longer than this: gone
FAR_M = 40.0                          # beyond this TransFuser draws cars nearer than they are (at 60 m by about 5 m),
                                      # so that they seem to crawl: the number is kept, the speed is not measured
GATE = 12.0                           # squared Mahalanobis distance, 2 dof (99.8 %)
REACH_M = {"vehicle": 7.0, "biker": 4.0, "walker": 2.5}      # and never farther than this from where it was expected
ACCEL = {"vehicle": 2.5, "biker": 1.5, "walker": 1.0}        # m/s^2, what the constant velocity leaves out
FIRST_SPEED_SD = 3.0                  # m/s: how much the single-image speed is trusted at first sight
KNOWN_SD = 1.6                        # m/s: below this the speed of a track is better than the single image
STILL_MPS = 0.7
WOKE_S = 1.0                          # so is one that has just left the place where it stood: 53 % of those were moving within about
                                      # 1.2 s (76 % while our own car drives), of the others that stand 5 % (same recordings)
SETS_OFF = (1.0, 8)                   # a car that stood and, for at most this many results, reads faster than this in the single image
                                      # is taken to be setting off. Recorded waits (n=7070 looks at standing cars): 40 % of those
                                      # were moving within 2 s, of the others 10 %. Some standing cars read fast all the time.
READING_SD = 3.0                      # m/s: weight of the single-image speed when choosing which box is which car
FLOW_SD = 1.5                         # m/s: a new car in a lane where others were measured drives about like them


def _noise(fwd: float, left: float, h: float) -> np.ndarray:
    """Covariance of a box centre in the world frame: the range is less certain than the bearing. Parked cars of the
    recorded drives came out 0.26 m (under 10 m) to 0.5 m (beyond 30 m) apart from one look to the next."""
    r = math.hypot(fwd, left)
    a = h + math.atan2(left, fwd)
    u = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    return u @ np.diag([(0.2 + 0.015 * r) ** 2, (0.12 + 0.008 * r) ** 2]) @ u.T


class Track:
    def __init__(self, n: int, group: str, t: float, z: np.ndarray, noise: np.ndarray, v: np.ndarray, sd: float) -> None:
        self.n, self.group = n, group
        self.s = np.array([z[0], z[1], v[0], v[1]])
        self.P = np.zeros((4, 4))
        self.P[:2, :2] = noise
        self.P[2:, 2:] = np.eye(2) * sd ** 2
        self.t = self.t0 = self.seen = t
        self.hits = 1                                      # of those near enough to measure by
        self.face = v / max(float(np.hypot(*v)), 1e-6)
        self.size: Optional[Tuple[float, float]] = None
        self.trail: List[Tuple[float, float]] = []         # where it was, while near enough to measure
        self.when: List[float] = []                        # and when
        self.flow = sd == FLOW_SD                          # started with the speed of its lane
        self.anchor = (float(z[0]), float(z[1]), t)        # where and since when it has not moved
        self.rest = (float(z[0]), float(z[1]), 1)          # mean of its boxes since then, and how many
        self.woke = -99.0                                  # when it last left a place where it had stood
        self.fast = 0                                      # for how many results in a row its single image has read SETS_OFF

    def predict(self, t: float) -> None:
        dt = t - self.t
        if dt <= 0.0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = ACCEL[self.group] ** 2
        G = np.array([[dt * dt / 2, 0.0], [0.0, dt * dt / 2], [dt, 0.0], [0.0, dt]])
        self.s, self.P, self.t = F @ self.s, F @ self.P @ F.T + q * G @ G.T, t

    def far(self, z: np.ndarray, noise: np.ndarray) -> Tuple[float, float]:
        """(squared Mahalanobis distance, metres) of a measurement from where this one is expected."""
        d = z - self.s[:2]
        return float(d @ np.linalg.solve(self.P[:2, :2] + noise, d)), float(np.hypot(*d))

    def update(self, z: np.ndarray, noise: np.ndarray, rng: float, v: np.ndarray, sd: float) -> None:
        """v, sd: the speed to assume while the box is too far away to measure by."""
        self.seen = self.t
        if rng > FAR_M:
            fresh = Track(self.n, self.group, self.t, z, noise, v, sd)
            self.s, self.P, self.hits, self.anchor, self.flow, self.rest = fresh.s, fresh.P, 0, fresh.anchor, fresh.flow, fresh.rest
            self.trail, self.when = [], []
            return
        K = self.P[:, :2] @ np.linalg.inv(self.P[:2, :2] + noise)
        self.s = self.s + K @ (z - self.s[:2])
        self.P = self.P - K @ self.P[:2, :]
        self.hits += 1
        if not self.trail or math.hypot(self.trail[-1][0] - self.s[0], self.trail[-1][1] - self.s[1]) > 1.0:
            self.trail.append((float(self.s[0]), float(self.s[1])))
            self.when.append(self.t)
        if math.hypot(self.s[0] - self.anchor[0], self.s[1] - self.anchor[1]) > 0.8 + 0.02 * rng:
            if self.t - self.anchor[2] >= 1.0 and self.hits >= 4:
                self.woke = self.t
            self.anchor = (float(self.s[0]), float(self.s[1]), self.t)
            self.rest = (float(z[0]), float(z[1]), 1)
        else:
            x, y, n = self.rest
            self.rest = (x + (float(z[0]) - x) / (n + 1), y + (float(z[1]) - y) / (n + 1), n + 1)

    def place(self, dt: float = 0.0) -> Tuple[float, float]:
        """Where it is, dt after the last result (world frame). One that stands: the mean of all looks at it since it stopped,
        as a single box is off by half a metre now and then, more so while our own car turns."""
        if self.t - self.anchor[2] >= 1.0 and self.rest[2] >= 3 and float(np.hypot(*self.s[2:])) < 1.5:
            return self.rest[0], self.rest[1]
        return float(self.s[0] + self.s[2] * dt), float(self.s[1] + self.s[3] * dt)

    @property
    def speed_sd(self) -> float:
        v = self.s[2:]
        n = float(np.hypot(*v))
        u = v / n if n > 0.5 else np.array([1.0, 0.0])
        return float(math.sqrt(max(0.0, u @ self.P[2:, 2:] @ u)))

    def info(self, pose: Pose) -> Dict[str, Any]:
        """What the map says about it. known: its speed comes from its movement, not from one image. flow: not measured
        yet, taken from the cars measured in its lane."""
        vf, vl = pose.turn(float(self.s[2]), float(self.s[3]))
        speed = float(np.hypot(self.s[2], self.s[3]))
        still = self.t - self.anchor[2]
        standing = still >= 1.0 and speed < STILL_MPS
        known = self.hits >= 3 and self.speed_sd < KNOWN_SD
        # Its movement shows a second late; the image shows it at once.
        off = self.group == "vehicle" and known and (speed < 1.5 and 0 < self.fast <= SETS_OFF[1] or speed < 4.0 and self.t - self.woke < WOKE_S)
        return {"n": self.n, "known": known, "flow": self.flow and not known, "speed_mps": 0.0 if standing else round(speed, 1),
                "speed_sd": round(self.speed_sd, 1), "v_fwd": round(vf, 1), "v_left": round(vl, 1), "age_s": round(self.t - self.t0, 1),
                "fwd": round(pose.to_ego(*self.place())[0], 2), "left": round(pose.to_ego(*self.place())[1], 2),
                "hits": self.hits, "still_s": round(still, 1) if standing else 0.0, "sets_off": off}


class Tracker:
    """update() with every perception result, in time order."""

    def __init__(self) -> None:
        self.tracks: List[Track] = []
        self.count = 0
        self.gone: List[Tuple[float, List[Tuple[float, float]]]] = []      # (last seen, trail) of cars no longer followed
        self.pace: Dict[int, Tuple[float, float, float, float, float]] = {}      # see _paces
        self.spacing: Dict[Tuple[int, int], Tuple[float, float, float, float, float, float]] = {}      # see _spacings
        self.halts: Dict[int, Tuple[float, float, float, float]] = {}      # per car, where it stood last: (time, x, y, heading)

    def update(self, t: float, boxes: Sequence[Dict[str, Any]], pose: Pose) -> List[Optional[Track]]:
        """boxes: cls, fwd, left, yaw_rel_deg, speed_mps in the ego frame of `pose` (the car at time t).
        Returns the track of each box (None for what is not followed: lights, signs, cones)."""
        self.gone = [g for g in self.gone if t - g[0] < KEEP_TRAILS_S] + [
            (k.seen, k.trail) for k in self.tracks if t - k.seen > LOST_AFTER_S and k.group == "vehicle" and len(k.trail) >= 5]
        self.tracks = [k for k in self.tracks if t - k.seen <= LOST_AFTER_S]
        for k in self.tracks:
            k.predict(t)
        meas = []
        for b in boxes:
            g = GROUPS.get(b["cls"])
            a = pose.h + math.radians(float(b.get("yaw_rel_deg") or 0.0))
            meas.append(None if g is None else (g, np.array(pose.to_world(b["fwd"], b["left"])), _noise(b["fwd"], b["left"], pose.h),
                                                np.array([math.cos(a), math.sin(a)]), float(b.get("speed_mps") or 0.0)))
        pairs = []
        for i, m in enumerate(meas):
            for k in self.tracks if m else ():
                if k.group == m[0]:
                    d2, d = k.far(m[1], m[2])
                    if d2 <= GATE and d <= REACH_M[m[0]]:
                        pairs.append((d2 + ((float(k.s[2:] @ m[3]) - m[4]) / READING_SD) ** 2, i, k))
        out: List[Optional[Track]] = [None] * len(meas)
        taken = set()
        for d2, i, k in sorted(pairs, key=lambda p: p[0]):
            if out[i] is None and k.n not in taken:
                g, z, noise, face, v = meas[i]
                out[i] = k
                taken.add(k.n)
                k.face, k.fast = face, (k.fast + 1 if v > SETS_OFF[0] else 0)
                rng = math.hypot(boxes[i]["fwd"], boxes[i]["left"])
                if rng > FAR_M and k.group == "vehicle" and len(k.trail) >= 5:
                    self.gone.append((k.seen, list(k.trail)))
                k.update(z, noise, rng, *self._first(boxes[i], g, z, face, v))
        for i, m in enumerate(meas):
            if m and out[i] is None:
                g, z, noise, face, v = m
                self.count += 1
                out[i] = Track(self.count, g, t, z, noise, *self._first(boxes[i], g, z, face, v))
                out[i].face = face
                out[i].hits = int(math.hypot(boxes[i]["fwd"], boxes[i]["left"]) <= FAR_M)
                self.tracks.append(out[i])
        for b, k in zip(boxes, out):
            if k is not None and b.get("length_m"):
                k.size = (float(b["length_m"]), float(b["width_m"]))
        self._paces(t)
        self._spacings(t)
        for k in self.tracks:
            if k.group == "vehicle" and k.seen == t and k.hits >= 3 and t - k.anchor[2] >= HALT_S and float(np.hypot(*k.s[2:])) < STILL_MPS:
                self.halts[k.n] = (t, float(k.s[0]), float(k.s[1]), math.atan2(float(k.face[1]), float(k.face[0])))
        # Clear stale halts once moving traffic flows past them without stopping (e.g. light turned green).
        flowing = [(k.n, float(k.s[0]), float(k.s[1]), math.atan2(float(k.s[3]), float(k.s[2])))
                   for k in self.tracks if k.group == "vehicle" and k.seen == t and k.hits >= 3 and float(np.hypot(*k.s[2:])) > 3.0]
        def _cleared(hn, hv):
            ht, px, py, hh = hv
            if t - ht <= 0.5:
                return False
            c, s = math.cos(hh), math.sin(hh)
            for fn, fx, fy, fh in flowing:
                if fn != hn and math.cos(fh - hh) > 0.9:
                    along = (fx - px) * c + (fy - py) * s
                    side = -(fx - px) * s + (fy - py) * c
                    if -3.0 <= along <= 3.0 and abs(side) < 1.5:
                        return True
            return False
        self.halts = {n: v for n, v in self.halts.items() if t - v[0] < KEEP_TRAILS_S and not _cleared(n, v)}
        return out

    def halt_ahead(self, x: float, y: float, heading: float, n: Optional[int] = None, at_line: bool = False) -> Optional[float]:
        """Metres to the nearest place ahead where another car (not n itself) has stood in this lane and direction (world
        frame). at_line: also one it has just reached."""
        best = None
        for m, (_, px, py, h) in self.halts.items():
            if m == n:
                continue
            c, s = math.cos(heading), math.sin(heading)
            along, side = (px - x) * c + (py - y) * s, -(px - x) * s + (py - y) * c
            if (-0.5 if at_line else 1.5) < along < 40.0 and abs(side) < 1.5 and math.cos(h - heading) > 0.9 and (best is None or along < best):
                best = along
        return best

    def _paces(self, t: float) -> None:
        """Speed of each car over the last 12 to 25 m it drove in view: (time, x, y, heading, speed). Over that distance a
        box error of half a metre no longer matters."""
        for k in self.tracks:
            if k.group != "vehicle" or k.seen != t or len(k.trail) < 4:
                continue
            p = np.array(k.trail)
            step = np.hypot(*np.diff(p, axis=0).T)
            i = len(step)
            while i > 0 and float(step[i - 1:].sum()) < 25.0:
                i -= 1
            far, dt = float(step[i:].sum()), k.when[-1] - k.when[i]
            if far >= 12.0 and dt > 0.5:
                m = (p[i] + p[-1]) / 2
                d = p[-1] - p[i]
                self.pace[k.n] = (t, float(m[0]), float(m[1]), math.atan2(d[1], d[0]), far / dt)
        self.pace = {n: v for n, v in self.pace.items() if t - v[0] < KEEP_TRAILS_S}

    def lane_speed(self, way: np.ndarray) -> Optional[Tuple[float, float, int]]:
        """(median, spread, cars) of the speeds driven along `way` (world frame, a polyline in driving direction) by the cars
        measured before, if they were steady enough to say anything about the next one."""
        seg = np.diff(way, axis=0)
        n = np.hypot(*seg.T)
        v = []
        for _, x, y, h, speed in self.pace.values():
            d = np.array([x, y]) - way[:-1]
            s = np.clip((d * seg).sum(axis=1) / np.maximum(n, 1e-6) ** 2, 0.0, 1.0)
            off = np.hypot(*(d - s[:, None] * seg).T)
            i = int(np.argmin(off))
            if off[i] < 1.8 and math.cos(math.atan2(seg[i][1], seg[i][0]) - h) > 0.85:
                v.append(speed)
        if len(v) < 3:
            return None
        lo, mid, hi = np.percentile(v[-12:], [20, 50, 80])
        return (float(mid), float(hi - lo), len(v)) if hi - lo < 1.5 and mid > 3.0 else None

    def _spacings(self, t: float) -> None:
        """Distance between each moving car and the next one behind it in its lane, kept per pair (the last value):
        (time, x, y, heading of the car in front, metres, speed)."""
        cars = [k for k in self.tracks if k.group == "vehicle" and k.seen == t and k.hits >= 3 and float(np.hypot(*k.s[2:])) > 3.0]
        for a in cars:
            u = a.s[2:] / float(np.hypot(*a.s[2:]))
            back = []
            for b in cars:
                d = b.s[:2] - a.s[:2]
                if b is not a and float(d @ u) < -3.0 and abs(float(d @ [-u[1], u[0]])) < 3.0 and float(b.s[2:] @ u) > 0.8 * float(np.hypot(*b.s[2:])):
                    back.append((float(np.hypot(*d)), b))
            if back:
                m, b = min(back, key=lambda q: q[0])
                self.spacing[(a.n, b.n)] = (t, float(a.s[0]), float(a.s[1]), math.atan2(u[1], u[0]), m, float(a.s[2:] @ u))
        self.spacing = {pair: v for pair, v in self.spacing.items() if t - v[0] < KEEP_TRAILS_S}

    def spacings(self, x: float, y: float, heading: float) -> List[Tuple[float, float]]:
        """(metres, speed) between following cars measured so far in the lane through this place (world frame)."""
        out = []
        for _, px, py, h, m, v in self.spacing.values():
            along = (x - px) * math.cos(h) + (y - py) * math.sin(h)
            side = -(x - px) * math.sin(h) + (y - py) * math.cos(h)
            if math.cos(h - heading) > 0.85 and abs(side) < 3.0 and abs(along) < 80.0:
                out.append((m, v))
        return out

    def trails(self, pose: Pose) -> List[np.ndarray]:
        """The ways cars took, in the ego frame of `pose`, the latest last."""
        ways = [w for _, w in sorted(self.gone, key=lambda g: g[0])] + [k.trail for k in self.tracks if k.group == "vehicle" and len(k.trail) >= 5]
        return [np.array([pose.to_ego(*p) for p in w]) for w in ways if math.hypot(w[-1][0] - w[0][0], w[-1][1] - w[0][1]) > 6.0]

    def _first(self, b: Dict[str, Any], group: str, z: np.ndarray, face: np.ndarray, v: float) -> Tuple[np.ndarray, float]:
        """(velocity, its uncertainty) to start a road user with: the median of those measured in the same lane and
        direction, else what the single image says."""
        if b["cls"] == "parking":
            return 0.0 * face, FIRST_SPEED_SD
        far = math.hypot(b["fwd"], b["left"]) > FAR_M - 5.0
        side = np.array([-face[1], face[0]])
        like = [float(k.s[2:] @ face) for k in self.tracks if k.group == group and k.hits >= 4 and float(k.face @ face) > 0.85
                and abs(float((z - k.s[:2]) @ side)) < 4.0]
        like = [x for x in like if x > 3.0]
        # far away even a moving car can read 0
        return (float(np.median(like)) * face, FLOW_SD) if like and (v > 2.5 or far) else (v * face, FIRST_SPEED_SD)
