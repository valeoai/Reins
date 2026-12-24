"""Stopping in a map-first session: where a stop sign's stop counts, and braking to a point.

``StopZones``  remembers stop zones from look to look. TransFuser's ``stop_sign`` box is not the sign's
               pole: it is the piece of road in the lane where the stop is judged. Each look measures
               it again; between looks the car's own motion (speedometer + compass, no GNSS) carries
               it, so it stays known when it has left the cameras' view, which happens just as the car
               stands where it should. It also remembers where the car stood still, hence whether the
               stop has been made.
``StopPoint``  one ``apply_plan ... stop_at=``: how fast the car may still go, and when to brake, so
               that it comes to rest after a given distance.

Both use only what the sensors track allows: the session's cameras (through the perception models),
the speedometer and the compass. No CARLA here: the logic is replayed offline on recorded drives.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from reins.odometry import Odometry, Pose

STILL_MPS = 0.1                   # below this the car stands
BEHIND_M = 6.0                    # a zone this far behind the car is over
PASSED_M = -1.0                   # centre behind this: the scorer has judged the stop, and there is no reverse
BESIDE_M = 8.0                    # this far to the side of a car that is level with it: another road's
MATCH_M = (2.0, 0.12)             # a box belongs to a known zone within a + b * range
ONE_LINE_M = 4.0                  # zones closer together than this are one stop line
SERVED_M = 6.0                    # and so is what lies this close to a line where the stop is made
LIGHT_M = 8.0                     # a traffic_light box this close makes it the light's line. On the 230 drives of
                                  # 2026-12: at 0 of 41 zones of real stop signs, at most zones of light junctions
WEAK_SCORE = 0.4
SAME_SPOT_M = 1.0                 # looks from the same place repeat the same error: they count once
IN_VIEW_FWD_M = (3.0, 18.0)       # where the models report a zone nearly every time
BRAKE_BIAS_M = 0.2                # the car stopped 0.1-0.4 m early in the CARLA test of 2026-12-10
APPROACH_DECEL = 2.0              # m/s^2 of the slow-down before the final brake
CREEP_MPS = 1.5                   # the car never slows below this before the final brake


def brake_distance(speed: float) -> float:
    """Metres from the brake command to standstill, measured on 393 full stops of the 2026-12 drives
    (0.7 m from 3 m/s, 1.9 m from 5 m/s; p10/p90 of the residual -0.4/+0.5 m)."""
    v = max(0.0, float(speed))
    return 0.168 * v + 0.0337 * v * v


class StopPoint:
    """Bring the car to rest ``travel_m`` metres of driving from where it is now."""

    def __init__(self, travel_m: float, label: str) -> None:
        self.travel_m, self.label = float(travel_m), label
        self.driven_m = 0.0
        self.braking = False

    @property
    def remaining_m(self) -> float:
        return self.travel_m - self.driven_m

    def tick(self, speed: float, dt: float) -> None:
        self.driven_m += max(0.0, float(speed)) * dt

    def allowed_speed(self, speed: float) -> float:
        """The speed the car may have now; 0 = brake until it stands (and stay there)."""
        left = self.remaining_m
        if self.braking or left <= max(0.05, brake_distance(speed) - BRAKE_BIAS_M):
            self.braking = True
            return 0.0
        return max(CREEP_MPS, math.sqrt(2.0 * APPROACH_DECEL * left))


class _Zone:
    def __init__(self, zid: str) -> None:
        self.id = zid
        self.obs: List[Dict[str, float]] = []      # x, y, sigma, score, driven (where the car was)
        self.x = self.y = 0.0
        self.missed = 0                            # places in a row without it although it should be in view
        self.miss_at = -1e9
        self.hidden = False                        # hardly seen and then missed: not shown; it comes back when seen again
        self.light = False                         # a traffic light stands at it
        self.seen_step = -1
        self.done = False

    def add(self, x: float, y: float, rng: float, score: float, driven: float, step: int) -> None:
        o = {"x": x, "y": y, "sigma": 0.1 + 0.1 * rng, "score": score, "driven": driven}
        if self.obs and abs(self.obs[-1]["driven"] - driven) < SAME_SPOT_M:
            # keep the bucket's starting driven anchor so creeping < SAME_SPOT_M still accumulates distinct looks
            o["driven"] = self.obs[-1]["driven"]
            o["score"] = max(self.obs[-1]["score"], score)
            self.obs[-1] = o
        else:
            self.obs.append(o)
        self.missed, self.seen_step, self.hidden = 0, step, False
        self.place()

    def absorb(self, other: "_Zone") -> None:
        """Two zones turned out to be one: the looks of both, one per place."""
        mine = [o["driven"] for o in self.obs]
        self.obs = sorted(self.obs + [o for o in other.obs if all(abs(o["driven"] - d) >= SAME_SPOT_M for d in mine)], key=lambda o: o["driven"])
        self.missed, self.seen_step = min(self.missed, other.missed), max(self.seen_step, other.seen_step)
        self.light, self.done, self.hidden = self.light or other.light, self.done or other.done, self.hidden and other.hidden
        self.place()

    def place(self) -> None:
        p = np.array([[q["x"], q["y"]] for q in self.obs])
        w = np.array([q["sigma"] ** -2 for q in self.obs])
        if len(p) >= 3:                            # a single look can be metres off: leave it out
            mid = np.array([_wmedian(p[:, i], w) for i in (0, 1)])
            keep = np.hypot(*(p - mid).T) <= 2.0
            p, w = (p[keep], w[keep]) if keep.any() else (mid[None], np.ones(1))
        self.x, self.y = (p * w[:, None]).sum(axis=0) / w.sum()


def _wmedian(v: np.ndarray, w: np.ndarray) -> float:
    i = np.argsort(v)
    c = np.cumsum(w[i])
    return float(v[i][int(np.searchsorted(c, c[-1] / 2.0))])


class StopZones:
    """tick() every simulation tick, look() at every percept, view() for the text map."""

    def __init__(self, done_m: float, aim_m: float, stand_s: float, odo: Optional[Odometry] = None) -> None:
        self.odo = odo or Odometry()
        self.done_m, self.aim_m, self.stand_s = float(done_m), float(aim_m), float(stand_s)
        assert 0.0 <= self.aim_m < self.done_m, "text_map.stop_aim_m must be smaller than stop_done_m"
        self._stands: List[List[float]] = []       # [x, y, seconds] of every standstill
        self._zones: List[_Zone] = []
        self._lights: List[Tuple[float, float]] = []
        self._n = 0
        self.closed: List[Dict[str, Any]] = []     # zones left behind, for the session log

    # -- motion
    def tick(self, speed: float, yaw_deg: float, dt: float) -> None:
        """The odometry one tick on, then moved(). For a StopZones with an odometry of its own."""
        self.odo.tick(speed, yaw_deg, dt)
        self.moved(speed, dt)

    def moved(self, speed: float, dt: float) -> None:
        """After every tick of the odometry: standstills, and zones left behind."""
        p = self.odo.pose
        if max(0.0, float(speed)) < STILL_MPS:
            if self._stands and math.hypot(self._stands[-1][0] - p.x, self._stands[-1][1] - p.y) < 0.3:
                self._stands[-1][2] += dt
            else:
                self._stands.append([p.x, p.y, dt])
            self._settle()
        for z in list(self._zones):
            f, l = p.to_ego(z.x, z.y)
            if f < -BEHIND_M or (f < PASSED_M and abs(l) > BESIDE_M):
                self._close(z)

    def _close(self, z: _Zone) -> None:
        self._zones.remove(z)
        d, s = self._closest(z)
        if not z.hidden:
            self.closed.append({"id": z.id, "done": z.done, "light": z.light, "closest_stop_m": d, "stood_s": s, "looks": len(z.obs)})

    # -- looks
    def look(self, step: int, boxes: Sequence[Dict[str, Any]], lights: Sequence[Dict[str, Any]] = (),
             pose: Optional[Pose] = None, misses: bool = True) -> None:
        """boxes / lights: the stop_sign and traffic_light boxes of one perception result, centre (fwd, left) in
        the ego frame of `pose` (default: now). misses: what it does not show counts against a zone."""
        pose = pose or self.odo.pose

        def place(b: Dict[str, Any]) -> Tuple[float, float, float, float]:
            f, l = float(b["fwd"]), float(b["left"])
            return (*pose.to_world(f, l), math.hypot(f, l), float(b.get("score") or 0.0))

        world = [place(b) for b in boxes]
        pairs = [(math.hypot(z.x - w[0], z.y - w[1]), i, z) for i, w in enumerate(world) for z in self._zones]
        used, hit = set(), set()
        for d, i, z in sorted(pairs, key=lambda p: p[0]):
            if d <= MATCH_M[0] + MATCH_M[1] * world[i][2] and i not in used and z.id not in hit:
                used.add(i)
                hit.add(z.id)
                z.add(*world[i], pose.driven, step)
        for i, w in enumerate(world):
            # a second box of one look beside a zone already there is the same stop line
            if i in used or any(math.hypot(z.x - w[0], z.y - w[1]) < ONE_LINE_M for z in self._zones):
                continue
            self._n += 1
            z = _Zone(f"Z{self._n}")
            z.add(*w, pose.driven, step)
            self._zones.append(z)
            hit.add(z.id)
        # Zones that drew together are one; the older keeps its id.
        for a in list(self._zones):
            for b in [b for b in self._zones if a in self._zones and int(b.id[1:]) > int(a.id[1:]) and math.hypot(a.x - b.x, a.y - b.y) < ONE_LINE_M]:
                a.absorb(b)
                self._zones.remove(b)
        for q in map(place, lights):               # kept, as the zone may be reported later than its light
            if all(math.hypot(x - q[0], y - q[1]) > 2.0 for x, y in self._lights):
                self._lights.append(q[:2])
        for z in self._zones:
            z.light = z.light or any(math.hypot(z.x - x, z.y - y) < LIGHT_M for x, y in self._lights)
        for z in self._zones if misses else ():
            f, l = pose.to_ego(z.x, z.y)
            # misses from one spot are one miss, as looks from one spot are one look
            if z.id not in hit and IN_VIEW_FWD_M[0] <= f <= IN_VIEW_FWD_M[1] and abs(l) < BESIDE_M and pose.driven - z.miss_at >= SAME_SPOT_M:
                z.missed, z.miss_at = z.missed + 1, pose.driven
                z.hidden = z.hidden or (z.missed >= 3 and len(z.obs) <= 2 and not z.done)
        self._settle()

    # -- the stop
    def _closest(self, z: _Zone) -> Tuple[Optional[float], float]:
        """(distance to the zone's centre, seconds) of the closest standstill, of those long enough."""
        near = [(math.hypot(x - z.x, y - z.y), t, math.hypot(x, y) < 0.5) for x, y, t in self._stands if t >= self.stand_s - 1e-6]
        # Waiting for the route to start is no attempt at a stop, unless the car happened to start in the zone.
        best = min(((d, t) for d, t, start in near if not start or d <= self.done_m), default=None)
        return (None, 0.0) if best is None or best[0] > 15.0 else (round(best[0], 1), round(best[1], 1))

    def _settle(self) -> None:
        for z in self._zones:
            d, _ = self._closest(z)
            # once done it stays done unless a later look moves the zone well away from where the car stood
            z.done = not z.hidden and d is not None and d <= self.done_m + (0.7 if z.done else 0.0)
        # What lies next to a line already served is that line, unless it is the better seen of the two or is an
        # actively seen zone clearly ahead of the served spot (not a stale missed far-off duplicate).
        p = self.odo.pose
        for a in [z for z in self._zones if z.done]:
            fa, _ = p.to_ego(a.x, a.y)
            for b in [b for b in self._zones if not b.done and len(b.obs) <= len(a.obs) and math.hypot(a.x - b.x, a.y - b.y) < SERVED_M]:
                fb, _ = p.to_ego(b.x, b.y)
                if fb <= fa + 1.0 or b.missed > 0:
                    self._zones.remove(b)

    def get(self, zid: str) -> Optional[Dict[str, Any]]:
        return next((v for v in self.view() if v["id"] == str(zid).strip().upper()), None)

    def view(self, step: int = -1) -> List[Dict[str, Any]]:
        """The zones as the text map shows them, nearest first, in the ego frame of now. state:
        light   a traffic light stands there: it decides, the zone asks for nothing
        done    the stop is made
        passed  behind the car without a stop close enough: nothing can be done about it any more
        doubt   seen once, weakly
        lost    seen well, then not any more where it should be in view (a vehicle standing on it, or a ghost)
        owed    still to be made"""
        out = []
        for z in self._zones:
            if z.hidden:
                continue
            f, l = self.odo.pose.to_ego(z.x, z.y)
            d, t = self._closest(z)
            weak = len(z.obs) == 1 and z.obs[0]["score"] < WEAK_SCORE
            state = "light" if z.light else "done" if z.done else "passed" if f < PASSED_M else "doubt" if weak else "lost" if z.missed >= 3 else "owed"
            out.append({"id": z.id, "fwd": round(f, 1), "left": round(l, 1), "looks": len(z.obs), "seen_now": z.seen_step == step,
                        "state": state, "closest_stop_m": d, "stood_s": t, "need_m": self.done_m})
        return sorted(out, key=lambda v: math.hypot(v["fwd"], v["left"]))
