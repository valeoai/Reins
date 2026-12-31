"""The car's own motion by dead reckoning: speedometer + compass, no GNSS.

The leaderboard adds noise to the GNSS and to neither of these, so over a few looks this frame is steady
to a few decimetres: something measured at one look can be compared with, or carried to, another. It drifts
over a whole route (0.03-0.7 m in most recorded drives, more after a collision): carry things over tens of
metres and measure them again, not over hundreds.

Frame: x ahead and y to the left of where the car started, h its heading there (radians, + = turned left).
"""
from __future__ import annotations

import math
from typing import NamedTuple, Optional, Tuple


AHEAD_M = 0.97                         # in a turn the rear axle moves along the heading and the car's centre, ahead of it, swings
                                       # out. Fitted on true poses at both ends of 41 turns (2026-12-10); the axle is 1.39 m back,
                                       # the rest is slip. Left out, a 90 degree turn ended 1.1 m off; with it 0.14 m.


class Pose(NamedTuple):
    x: float = 0.0
    y: float = 0.0
    h: float = 0.0
    driven: float = 0.0                # metres driven so far

    def to_world(self, fwd: float, left: float) -> Tuple[float, float]:
        c, s = math.cos(self.h), math.sin(self.h)
        return self.x + fwd * c - left * s, self.y + fwd * s + left * c

    def to_ego(self, x: float, y: float) -> Tuple[float, float]:
        return self.turn(x - self.x, y - self.y)

    def turn(self, dx: float, dy: float) -> Tuple[float, float]:
        """A direction or velocity of the world frame, as (fwd, left)."""
        c, s = math.cos(self.h), math.sin(self.h)
        return dx * c + dy * s, -dx * s + dy * c


class Odometry:
    def __init__(self) -> None:
        self.pose = Pose()
        self._yaw0: Optional[float] = None
        self._v = 0.0
        self.curvature = 0.0           # of the way it is driving now, 1/m, + = to the left

    def tick(self, speed: float, yaw_deg: float, dt: float) -> None:
        """yaw_deg: the compass heading in CARLA's convention (clockwise positive)."""
        if self._yaw0 is None:
            self._yaw0 = float(yaw_deg)
        p = self.pose
        h = -math.radians(float(yaw_deg) - self._yaw0)
        v = max(0.0, float(speed))
        ds = 0.5 * (self._v + v) * dt
        turn = math.atan2(math.sin(h - p.h), math.cos(h - p.h))
        mid = p.h + 0.5 * turn
        self.pose = Pose(p.x + ds * math.cos(mid) + AHEAD_M * (math.cos(h) - math.cos(p.h)),
                         p.y + ds * math.sin(mid) + AHEAD_M * (math.sin(h) - math.sin(p.h)), h, p.driven + ds)
        self.curvature = 0.0 if v < 0.5 else 0.6 * self.curvature + 0.4 * turn / max(ds, 0.02)
        self._v = v
