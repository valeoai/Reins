#!/usr/bin/env python3
"""A scripted driver distilled from the LLM drivers' traces: no language model in the loop.

    python -m reins.scripted_driver <ADDR> [--log OUT.jsonl] [--wait 900]

It runs the drive loop the LLM drivers ran (docs/OPERATOR_GUIDE.md §6): look, plan, advance, repeat,
with `percept=true` on every driving command so each decision costs one round trip. Perception is
TransFuser v6's scene (reins/driver_lib/scene.py: boxes, lane markings, traffic-light cells),
the B5 arm's tool, read through the service at $CARLA_PROBE_PERCEPTION_ADDR. It reads nothing a
sensors-track driver may not: the percept replies and the frames they name.

What it does on each look, in the order of the guide's five questions (§6a), with the numbers the
drivers actually used (mined from 1,000+ sessions):

  path   route points for where to go, the lane markings for exactly where (near points from the lane
         centre, far ones from the route); a lateral target that only moves on a real change
         (> 0.3 m, or the same shift twice), spread over ~15 m of travel per 0.5 m.
  Q1     slow zone: within 30 m of a junction command, cap 4.9 m/s; curves capped by lateral accel.
  Q2     follow: the nearest moving road user in the path corridor; speed = its speed corrected
         toward a gap of 4 m + 1 s of its speed (bumper to bumper).
  Q3     stop line: a red light cell ahead in the lane, or a stop sign not yet stopped at
         (1.5 s below 0.1 m/s); stop the bumper ~1.5 m short.
  Q4     path conflict: every moving road user extrapolated over 3 s against the ego body along the
         plan (2.44 m ahead, 2.45 m behind, 0.92 m each side, plus a margin); a conflict means stop.
  Q5     overtake: a stationary blocker in the lane (parked car, cones, broken-down car, a stopped
         car that has not moved for 3 s outside a queue): step aside by its edge + body + 0.9 m over
         a ~15 m ramp starting ~2.5 m ahead, at 4.9 m/s, only when the target lane is clear (no
         oncoming within 64 m, nothing closing from behind) and the map says road; return 6 m past it.
  yield  an emergency vehicle behind in the lane: leave the lane promptly (never stop in front of it),
         return once it is past.
  stuck  stopped 25 s with nothing moving ahead: treat what is ahead as a blocker; after 45 s creep.

Burst length: 20 ticks on open road, 10 near road users, 6 when stopping or very close.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reins.client import ProbeClient  # noqa: E402
from reins.driver_lib import scene as scene_lib  # noqa: E402

# ---- parameters -------------------------------------------
DT = 0.05
BODY_FRONT, BODY_BACK, BODY_HALF_W = 2.44, 2.45, 0.92
CRUISE = 6.8            # camera-track open-road median 7.0 (IQR 6.8-8.0); 6.8 sits outside the gearbox band
CRUISE_OPEN = 8.0       # long empty straight
SLOW_ZONE = 4.9         # camera-track slow-zone median
PASS_SPEED = 4.9        # camera-track overtake/avoid median 3.5-6.8
GEAR_BAND = (5.0, 6.7)  # the gearbox hunts here; the controller remaps, we ask for 4.9 / 6.8 directly
LAT_ACC = 2.2           # m/s^2 cap in curves
SLOW_ZONE_M = 30.0
FOLLOW_GAP_M, FOLLOW_TIME_S = 4.0, 1.0
PASS_MARGIN = 0.9       # beyond the body: flank clearance accepted when passing a static object
PASS_RAMP_M, PASS_START_M, PASS_RETURN_PAST_M = 15.0, 2.5, 6.0
PASS_MIN_OFFSET, PASS_RAMP_MIN_M = 2.2, 6.0   # camera-track peak offset median 2.25-2.9 m
ONCOMING_CLEAR_M = 64.0
CONFLICT_HORIZON_S, CONFLICT_MARGIN = 3.0, 0.6
STOPLINE_GAP = 1.5
STOP_SIGN_HOLD_S = 1.5
BLOCKER_STILL_S = 3.0
EV_CLOSING_MPS = 3.0  # TransFuser often labels the ambulance a plain vehicle: fast closing from behind = yield
MEMORY_S = 1.5         # a still object close ahead that drops out of one look is kept this long
STILL_RADIUS_M = 1.5    # TransFuser boxes jitter by ~0.5-1 m between looks
STUCK_PASS_S, STUCK_CREEP_S = 25.0, 45.0
CORRIDOR_HALF = BODY_HALF_W + 0.7   # an object whose near edge is inside this is "in my path"
ROAD_USERS = ("vehicle", "parking", "special", "biker", "walker", "obstacle")


def gear_safe(v: float) -> float:
    if GEAR_BAND[0] <= v <= GEAR_BAND[1]:
        return 4.9 if v < (GEAR_BAND[0] + GEAR_BAND[1]) / 2 else 6.8
    return v


def interp(xs: List[float], ys: List[float], x: float) -> float:
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            t = (x - xs[i - 1]) / max(1e-6, xs[i] - xs[i - 1])
            return ys[i - 1] + t * (ys[i] - ys[i - 1])
    return ys[-1]


class Track:
    """One road user followed across looks in an odometry frame (x along travel, y = left)."""

    def __init__(self, tid: int, o: Dict, x: float, t: float) -> None:
        self.id, self.cls = tid, o["class"]
        self.hist: List[Tuple[float, float, float]] = []
        self.o = o
        self.update(o, x, t)

    def update(self, o: Dict, odo: float, t: float) -> None:
        self.o = o
        self.hist.append((t, odo + o["fwd"], o["left"]))
        self.hist = self.hist[-12:]

    def speed(self) -> Optional[float]:
        """Ground speed from the track (m/s), None until it spans 0.5 s."""
        if len(self.hist) < 2 or self.hist[-1][0] - self.hist[0][0] < 0.5:
            return None
        (t0, x0, y0), (t1, x1, y1) = self.hist[0], self.hist[-1]
        return math.hypot(x1 - x0, y1 - y0) / (t1 - t0)

    def still_for(self) -> float:
        """How long it has stayed within STILL_RADIUS_M of where it is now (s)."""
        t1, x1, y1 = self.hist[-1]
        t0 = t1
        for t, x, y in reversed(self.hist):
            if math.hypot(x - x1, y - y1) > STILL_RADIUS_M:
                break
            t0 = t
        return t1 - t0


class ScriptedDriver:
    def __init__(self, probe: ProbeClient, log_path: Optional[str]) -> None:
        self.p = probe
        self.log = open(log_path, "a") if log_path else None
        self.tracks: List[Track] = []
        self.next_id = 0
        self.odo = 0.0                 # metres driven
        self.t = 0.0                   # sim time
        self.lat_target: Optional[float] = None   # lane-centre target held against noise
        self.lat_pending: Optional[float] = None
        self.pass_state: Optional[Dict] = None    # active overtake / yield
        self.stop_signs_done: List[float] = []    # odometry of stop signs already served
        self.stop_sign_wait = 0.0
        self.stopped_since: Optional[float] = None
        self.last_speed = 0.0
        self.n = 0

    def close(self) -> None:
        if self.log is not None:
            try:
                self.log.close()
            finally:
                self.log = None

    def __enter__(self) -> "ScriptedDriver":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- perception ------------------------------------------------------------------------
    def look(self, frames_dir: str) -> Dict:
        try:
            s = scene_lib.read(frames_dir)
        except Exception as e:  # a failed read is "nothing seen", flagged in the why
            return {"objects": [], "lanes": {}, "lights": [], "error": str(e)[:120], "labels": None}
        objs = [o for o in s["objects"] if o["class"] in ROAD_USERS or o["class"] == "stop_sign"]
        # associate with tracks (odometry frame), greedy nearest within 3 m
        used = set()
        for o in objs:
            ox = self.odo + o["fwd"]
            best, bd = None, 3.0
            for tr in self.tracks:
                if tr.id in used or (tr.cls == "stop_sign") != (o["class"] == "stop_sign"):
                    continue
                _, px, py = tr.hist[-1]
                d = math.hypot(px - ox, py - o["left"])
                if d < bd:
                    best, bd = tr, d
            if best is None:
                best = Track(self.next_id, o, self.odo, self.t)
                self.next_id += 1
                self.tracks.append(best)
            else:
                best.update(o, self.odo, self.t)
            used.add(best.id)
            o["track"] = best
        self.tracks = [tr for tr in self.tracks if tr.id in used or self.t - tr.hist[-1][0] < 2.0]
        for tr in self.tracks:
            if tr.id in used or tr.cls == "stop_sign" or self.t - tr.hist[-1][0] > MEMORY_S:
                continue
            _, x, y = tr.hist[-1]
            f = x - self.odo
            if -3.0 < f < 10.0 and abs(y) < 2.0 and tr.still_for() >= 0.5:
                o = dict(tr.o, fwd=round(f, 2), left=y, remembered=True, track=tr)
                o["near_fwd"], o["near_left"] = scene_lib._nearest_point(o)
                objs.append(o)
        s["objects"] = objs
        return s

    @staticmethod
    def obj_velocity(o: Dict) -> Tuple[float, float]:
        """Ground velocity in the ego frame (fwd, left), from the track when it has one, else TFV6."""
        # The odometry frame ignores the ego's rotation, so differenced tracks are wrong in turns:
        # direction and speed come from TransFuser; a track that has not moved overrides to zero.
        tr = o.get("track")
        if o.get("remembered") or (tr is not None and tr.still_for() >= 1.0):
            return 0.0, 0.0
        sp = float(o.get("speed_mps") or 0.0)
        yaw = math.radians(o.get("yaw_rel_deg") or 0.0)
        return sp * math.cos(yaw), sp * math.sin(yaw)

    # ---- path ------------------------------------------------------------------------------
    def base_path(self, nav: Dict, lanes: Dict, update_state: bool = True) -> Tuple[List[float], List[float], str]:
        """(fwd samples, left samples) of the path to drive, and how it was built."""
        rp = [(float(p[0]), float(p[1])) for p in (nav.get("route_points_ego") or [])]
        # Keep route points in polyline order (never sort by fwd, which scrambles sharp turns / U-turns).
        first_ahead = next((i for i, (f, _) in enumerate(rp) if f > 0.0), None)
        if first_ahead is None:
            poly = [(0.0, 0.0), (40.0, 0.0)]
        elif first_ahead > 0:
            f0, l0_prev = rp[first_ahead - 1]
            f1, l1 = rp[first_ahead]
            t = -f0 / max(1e-6, f1 - f0)
            l0 = l0_prev + t * (l1 - l0_prev)
            poly = [(0.0, l0)] + rp[first_ahead:]
        else:
            l0 = 0.0
            if len(rp) >= 2:
                df = rp[1][0] - rp[0][0]
                dl = rp[1][1] - rp[0][1]
                # Skip linear extrapolation when consecutive points have near-zero fwd delta (e.g. 90 deg turn).
                if abs(df) >= 0.5 and df > 0.0 and abs(dl) <= df:
                    l0 = rp[0][1] - dl * (rp[0][0] / df)
            poly = [(0.0, l0)] + rp
        pf = [p[0] for p in poly]
        pl = [p[1] for p in poly]
        ss = [0.0]
        for i in range(1, len(poly)):
            ss.append(ss[-1] + math.hypot(pf[i] - pf[i - 1], pl[i] - pl[i - 1]))
        cmd = ((nav.get("next_command") or {}).get("command") or "").upper()
        cmd_d = (nav.get("next_command") or {}).get("distance_m")
        turning = cmd in ("LEFT", "RIGHT") and cmd_d is not None and cmd_d < 15.0
        bend = len(ss) >= 2 and (
            abs(interp(ss, pl, 20.0) - interp(ss, pl, 5.0)) > 2.5
            or interp(ss, pf, 20.0) < interp(ss, pf, 5.0)
        )
        centre = lanes.get("centre_left") if lanes else None
        width = lanes.get("width") if lanes else None
        how = "route"
        lane_off = 0.0
        if centre is not None and not turning and not bend and (width is None or 2.4 <= width <= 4.6):
            # where the lane says I should be, relative to where the route says: hold against noise
            want = centre - pl[0]
            if abs(want) < 1.8:
                if update_state:
                    if self.lat_target is None or abs(want - self.lat_target) <= 0.3:
                        self.lat_target = want if self.lat_target is None else self.lat_target
                        self.lat_pending = None
                    elif self.lat_pending is not None and abs(want - self.lat_pending) <= 0.3:
                        self.lat_target, self.lat_pending = want, None
                    else:
                        self.lat_pending = want
                lane_off = self.lat_target or 0.0
                how = "lane"
        elif update_state:
            self.lat_target, self.lat_pending = None, None
        s_samples = [2.5 * i for i in range(1, 7)] + [17.5, 20.0, 25.0, 30.0, 40.0]
        fs: List[float] = []
        ls: List[float] = []
        for s_val in s_samples:
            w = math.exp(-s_val / 15.0)            # near points from the lane, far ones from the route
            fs.append(interp(ss, pf, s_val))
            ls.append(interp(ss, pl, s_val) + w * lane_off)
        return fs, ls, how

    @staticmethod
    def path_left_at(fs: List[float], ls: List[float], f: float) -> float:
        if not fs:
            return 0.0
        if len(fs) >= 2 and abs(fs[1] - fs[0]) >= 0.5:
            l0 = ls[0] - (ls[1] - ls[0]) * (fs[0] / (fs[1] - fs[0]))
        else:
            l0 = ls[0]
        return interp([0.0] + fs, [l0] + ls, f)

    @staticmethod
    def curve_speed(fs: List[float], ls: List[float]) -> float:
        """Speed cap from the tightest curvature of the first 20 m (three-point circle)."""
        vmax = 99.0
        pts = [(0.0, 0.0)] + list(zip(fs, ls))
        for i in range(1, len(pts) - 1):
            if pts[i][0] > 25:
                break
            (x1, y1), (x2, y2), (x3, y3) = pts[i - 1], pts[i], pts[i + 1]
            a, b, c = math.dist((x1, y1), (x2, y2)), math.dist((x2, y2), (x3, y3)), math.dist((x1, y1), (x3, y3))
            area = abs((x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)) / 2
            if area < 1e-3:
                continue
            r = a * b * c / (4 * area)
            vmax = min(vmax, math.sqrt(LAT_ACC * r))
        return max(3.0, vmax)

    # ---- the decision ----------------------------------------------------------------------
    def decide(self, rep: Dict, s: Optional[Dict] = None) -> Dict:
        obs = rep.get("observe") or {}
        st = rep.get("status") or {}
        nav = obs.get("nav") or {}
        speed = float(st.get("speed_mps") or 0.0)
        replan = s is not None
        if s is None:
            s = self.look(rep.get("frames_dir") or "")
        fs, ls, how = self.base_path(nav, s.get("lanes") or {}, update_state=not replan)
        cmd = ((nav.get("next_command") or {}).get("command") or "").upper()
        cmd_d = (nav.get("next_command") or {}).get("distance_m")
        near_junction = cmd in ("LEFT", "RIGHT", "STRAIGHT") and cmd_d is not None and cmd_d < SLOW_ZONE_M
        notes: List[str] = []
        q = {"Q1": "n", "Q2": "n", "Q3": "n", "Q4": "n", "Q5": "n"}
        objs = [o for o in s["objects"] if o["class"] in ROAD_USERS]

        def in_path(o, f_min=0.0, f_max=60.0, half=CORRIDOR_HALF):
            nf, nl = o["near_fwd"], o["near_left"]
            if not (f_min < nf < f_max):
                return False
            pl = self.path_left_at(fs, ls, nf)
            # any part of the box within the corridor
            return abs(o["left"] - pl) - o["width_m"] / 2 < half

        # --- emergency vehicle behind in my lane: yield by leaving the lane ---------------------
        ev = [o for o in objs if -45 < o["fwd"] < -2 and abs(o["left"] - ls[0]) < 2.2 and o["class"] == "special"
              and float(o.get("speed_mps") or 0) > 2.0 and not (o.get("track") and o["track"].still_for() >= 1.0)]
        if ev and (self.pass_state is None or self.pass_state["kind"] != "yield"):
            side = self.free_side(s, fs, ls, objs, 3.2, need_oncoming_clear=False)
            if side is not None:
                self.pass_state = {"kind": "yield", "offset": side * 3.2, "start_odo": self.odo, "until": None, "merge_ok": True}
                notes.append(f"emergency vehicle {ev[0]['fwd']:.0f} m behind in my lane: moving {'left' if side > 0 else 'right'} out of it")
        if self.pass_state and self.pass_state["kind"] == "yield":
            still_behind = [o for o in objs if -45 < o["fwd"] < 6 and o["class"] == "special"]
            if not still_behind and self.odo - self.pass_state["start_odo"] > 15:
                notes.append("emergency vehicle past: back to my lane")
                self.pass_state = None

        # --- the obstacle pass in progress: offset profile in this look's frame ----------------
        offset_f = None
        if self.pass_state and self.pass_state["kind"] == "pass":
            ps = self.pass_state
            done_at = ps["blocker_end_odo"] + PASS_RETURN_PAST_M
            if self.odo > done_at + PASS_RAMP_M:
                notes.append("passed the blocker: back in lane")
                self.pass_state = None
            else:
                start = ps["start_odo"] - self.odo
                end = done_at - self.odo
                off = ps["offset"]
                ramp = ps.get("ramp", PASS_RAMP_M)

                def offset_f(f, start=start, end=end, off=off, ramp=ramp):
                    x = f
                    if x < start:
                        return 0.0
                    if x < start + ramp:
                        return off * (x - start) / ramp
                    if x < end:
                        return off
                    if x < end + PASS_RAMP_M:
                        return off * (1 - (x - end) / PASS_RAMP_M)
                    return 0.0
        elif self.pass_state and self.pass_state["kind"] == "yield":
            off = self.pass_state["offset"]
            rel = self.pass_state["start_odo"] - self.odo

            def offset_f(f, off=off, rel=rel):
                x = f - rel
                return off * min(1.0, max(0.0, x / 10.0))
        if offset_f is not None:
            ls = [l + offset_f(f) for f, l in zip(fs, ls)]

        stop_merge = False
        shift = self.path_left_at(fs, ls, 12.0) - self.path_left_at(fs, ls, 0.0)
        straight_after = abs(self.path_left_at(fs, ls, 30.0) - self.path_left_at(fs, ls, 12.0)) < 1.0
        if abs(shift) > 1.5 and straight_after and not near_junction and not (self.pass_state and self.pass_state.get("merge_ok")):
            base = [ls[0]] * len(ls)
            why_busy = self.lane_blocked([o for o in objs if (o["left"] - ls[0]) * shift > 0], fs, base, shift, -2.0, 12.0, 0.0)
            if why_busy:
                q["Q4"] = "y"
                notes.append(f"moving {'left' if shift > 0 else 'right'} by {abs(shift):.1f} m but that lane is not free ({why_busy}): wait")
                ls = [ls[0] + (l - ls[0]) * 0.15 for l in ls]          # hold my line, do not start the move
                if speed < 1.0:
                    stop_merge = True
        target = CRUISE_OPEN if (not objs or min(math.hypot(o["fwd"], o["left"]) for o in objs) > 40) else CRUISE
        target = min(target, self.curve_speed(fs, ls))
        if near_junction:
            q["Q1"] = "y"
            target = min(target, SLOW_ZONE)
        ticks = 20
        stop_at: Optional[float] = None     # fwd of the point the origin must stop at
        if stop_merge:
            stop_at = 0.0

        # --- Q3: red light and stop signs -----------------------------------------------------
        for lt in s.get("lights") or []:
            if lt["state"] == "red" and 1.0 < lt["fwd"] < 45 and abs(lt["left"] - self.path_left_at(fs, ls, lt["fwd"])) < 4.0:
                q["Q3"] = "y"
                stop_at = lt["fwd"] - BODY_FRONT - STOPLINE_GAP
                notes.append(f"red light cell {lt['fwd']:.0f} m ahead: stop short of it")
                break
        for o in s["objects"]:
            if o["class"] != "stop_sign" or not (0 < o["fwd"] < 22) or abs(o["left"]) > 9:
                continue
            sign_odo = self.odo + o["fwd"]
            if any(abs(sign_odo - d) < 15 for d in self.stop_signs_done):
                continue
            line = o["fwd"] - 1.0
            if line < 3.5 and speed < 0.1:
                if not replan:
                    self.stop_sign_wait += self.last_ticks_s()
                if self.stop_sign_wait >= STOP_SIGN_HOLD_S:
                    self.stop_signs_done.append(sign_odo)
                    self.stop_sign_wait = 0.0
                    notes.append("stop sign served (1.5 s stopped)")
                    continue
            q["Q3"] = "y"
            stop_at = line if stop_at is None else min(stop_at, line)
            notes.append(f"stop sign {o['fwd']:.0f} m ahead: full stop at it")
            break

        # --- Q2 / Q5: what is ahead in my path ----------------------------------------------------
        ahead = sorted((o for o in objs if in_path(o, 0.5, 60.0)), key=lambda o: o["near_fwd"])
        lead = ahead[0] if ahead else None
        if lead is not None:
            gap = lead["near_fwd"] - BODY_FRONT
            vf, vl = self.obj_velocity(lead)
            lead_v = max(0.0, vf)
            tr = lead.get("track")
            still = tr.still_for() if tr else 0.0
            static_cls = lead["class"] in ("parking", "obstacle")
            queue = near_junction or q["Q3"] == "y" or any(
                o is not lead and o["class"] == "vehicle" and abs(o["left"] - lead["left"]) > 2.5 and 0 < o["fwd"] < lead["fwd"] + 10
                and (o.get("track") and o["track"].still_for() > 1.0) for o in objs)
            blocker = static_cls or (lead_v < 0.5 and still >= BLOCKER_STILL_S and not queue)
            if self.stuck_for() > STUCK_PASS_S and lead_v < 0.5 and q["Q3"] == "n":
                blocker = True
                notes.append(f"stopped {self.stuck_for():.0f} s behind a still {lead['class']}: treating it as a blocker")
            if blocker and lead["class"] in ("walker", "biker") and still < 6 and self.stuck_for() <= STUCK_PASS_S:
                blocker = False
            if blocker and gap < 30 and self.pass_state is None:
                q["Q5"] = "y"
                plan = self.plan_pass(s, fs, ls, objs, lead)
                if plan:
                    self.pass_state = plan
                    notes.append(f"{lead['class']} blocking my lane {gap:.1f} m ahead: passing {'left' if plan['offset'] > 0 else 'right'} by {abs(plan['offset']):.1f} m")
                    return self.decide_again(rep, s, notes)
                notes.append(f"{lead['class']} blocking my lane {gap:.1f} m ahead; cannot pass ({'; '.join(getattr(self, 'pass_reject', []))}): wait behind it")
                stop_at = lead["near_fwd"] - BODY_FRONT - 3.0 if stop_at is None else min(stop_at, lead["near_fwd"] - BODY_FRONT - 3.0)
            elif not blocker or self.pass_state is None:
                if lead["class"] in ("walker", "biker") and gap < max(8.0, speed * speed / 6 + 6):
                    q["Q4"] = "y"
                    stop_at = 0.0
                    notes.append(f"{lead['class']} in my path {gap:.1f} m ahead: stop")
                elif gap < 40:
                    q["Q2"] = "y"
                    want_gap = FOLLOW_GAP_M + FOLLOW_TIME_S * lead_v
                    v = lead_v + 0.5 * (gap - want_gap)
                    if gap < FOLLOW_GAP_M:
                        v = 0.0
                    target = min(target, max(0.0, v))
                    notes.append(f"{lead['class']} {gap:.1f} m ahead (bumper) at {lead_v:.1f} m/s: follow, gap goal {want_gap:.1f} m")

        # --- Q4: moving road users against my body along the plan ---------------------------------
        conflict = self.first_conflict(objs, fs, ls, max(target, 2.0), lead,
                                       margin=1.0 if near_junction else CONFLICT_MARGIN, horizon=4.0 if near_junction else CONFLICT_HORIZON_S)
        if conflict is not None:
            o, tc = conflict
            q["Q4"] = "y"
            notes.append(f"{o['class']} at ({o['fwd']:.1f}, {o['left']:.1f}) reaches my path in {tc:.1f} s: stop")
            if self.stuck_for() > STUCK_CREEP_S and q["Q3"] == "n" and stop_at is None:
                target = min(target, 2.0)
                notes.append(f"stopped {self.stuck_for():.0f} s: creeping at 2 m/s")
            else:
                stop_at = 0.0 if stop_at is None else min(stop_at, 0.0)

        # --- speed from the stop point ------------------------------------------------------------
        if stop_at is not None:
            dist = max(0.0, stop_at)
            v_stop = math.sqrt(2 * 2.0 * dist) if dist > 0.5 else 0.0
            target = min(target, v_stop)
        target = gear_safe(round(max(0.0, target), 1))
        if any(v == "y" for k, v in q.items() if k in ("Q2", "Q3", "Q4")) or self.pass_state:
            ticks = 10
        if target == 0.0 or (lead is not None and lead["near_fwd"] - BODY_FRONT < 6):
            ticks = 6
        reach = max(target, speed) * ticks * DT + 10.0
        wps: List[List[float]] = []
        for f, l in zip(fs, ls):
            if f <= max(15.0, reach) or len(wps) < 2:
                pt = [round(f, 2), round(l, 2)]
                if not wps or math.hypot(pt[0] - wps[-1][0], pt[1] - wps[-1][1]) >= 0.1:
                    wps.append(pt)
        if len(wps) < 2:
            wps = [[2.5, round(ls[0], 2)], [5.0, round(ls[1], 2)]]
        why = " ".join(f"{k}:{v}" for k, v in q.items()) + " - " + ("; ".join(notes) or f"clear: follow the {how} at {target} m/s")
        if s.get("error"):
            why += f" (scene read failed: {s['error']})"
        if self.pass_state:
            why += f" [{self.pass_state['kind']} offset {self.pass_state['offset']:+.1f} m]"
        return {"waypoints": wps, "target_speed": target, "ticks": ticks, "why": why[:900], "q": q, "how": how}

    def decide_again(self, rep: Dict, s: Dict, notes: List[str]) -> Dict:
        """Re-plan in the same look once a pass has been committed (so the offset applies now)."""
        d = self.decide(rep, s=s)
        d["why"] = (d["why"] + " | " + "; ".join(notes))[:900]
        return d

    def last_ticks_s(self) -> float:
        return getattr(self, "_last_ticks", 0) * DT

    def stuck_for(self) -> float:
        return 0.0 if self.stopped_since is None else self.t - self.stopped_since

    # ---- manoeuvre checks ------------------------------------------------------------------
    def lane_blocked(self, objs: List[Dict], fs, ls, off: float, f_from: float, f_to: float, oncoming_m: float) -> str:
        """Why the lane at lateral `off` from my path is not usable over [f_from, f_to]; "" if it is."""
        for o in objs:
            pl = self.path_left_at(fs, ls, max(0.0, o["fwd"])) + off
            lat = abs(o["left"] - pl) - o["width_m"] / 2
            vf, _ = self.obj_velocity(o)
            moving = math.hypot(*self.obj_velocity(o)) > 0.8
            if not moving:
                if lat < BODY_HALF_W + 0.4 and f_from - 2 < o["fwd"] < f_to + 2:
                    return f"{o['class']} standing in it at {o['fwd']:.0f} m"
                continue
            if lat > 1.9:
                continue
            yaw = abs(o.get("yaw_rel_deg") or 0.0)
            if yaw > 120 and vf < -0.5 and -5 < o["fwd"] < oncoming_m:
                return f"oncoming {o['class']} at {o['fwd']:.0f} m"
            if f_from - 3 < o["fwd"] < f_to + 3:
                return f"{o['class']} in it at {o['fwd']:.0f} m"
            if -25 < o["fwd"] < 0 and vf > 1.0:
                return f"{o['class']} closing from behind at {o['fwd']:.0f} m"
        return ""

    def lane_clear(self, objs, fs, ls, off, f_from, f_to, oncoming_m) -> bool:
        return not self.lane_blocked(objs, fs, ls, off, f_from, f_to, oncoming_m)

    def free_side(self, s, fs, ls, objs, off_abs: float, need_oncoming_clear: bool) -> Optional[int]:
        for side in (+1, -1) if need_oncoming_clear else (-1, +1):   # pass on the left; yield to the right first
            off = side * off_abs
            road = s.get("labels") is not None and all(
                scene_lib.is_road(s, f, self.path_left_at(fs, ls, f) + off) for f in (5.0, 10.0, 15.0))
            if s.get("labels") is not None and not road:
                continue
            if self.lane_clear(objs, fs, ls, off, -2, 25, ONCOMING_CLEAR_M if need_oncoming_clear else 0):
                return side
        return None

    def plan_pass(self, s, fs, ls, objs, b: Dict) -> Optional[Dict]:
        pl = self.path_left_at(fs, ls, b["fwd"])
        half = b["width_m"] / 2
        far_end = b["fwd"] + b["length_m"] / 2
        # stretches of blockers one behind the other are passed in one go
        for o in objs:
            if o is not b and o["class"] in ("parking", "obstacle", "vehicle") and b["fwd"] < o["fwd"] < far_end + 12 \
                    and abs(o["left"] - b["left"]) < 2.0 and self.obj_velocity(o)[0] < 0.5:
                far_end = max(far_end, o["fwd"] + o["length_m"] / 2)
        prefer = -1 if b["left"] > pl + 0.3 else +1          # blocker on my left half -> pass right
        cluster = [o for o in objs if o is b or (o["class"] in ("obstacle", "parking") and abs(o["left"] - b["left"]) < 2.5
                                                  and b["fwd"] - 3 < o["fwd"] < far_end + 3)]
        self.pass_reject = []
        for side in (prefer, -prefer):
            edge = max(o["left"] + o["width_m"] / 2 for o in cluster) if side > 0 else min(o["left"] - o["width_m"] / 2 for o in cluster)
            off = (edge - pl) + side * (BODY_HALF_W + PASS_MARGIN)
            if side * off < PASS_MIN_OFFSET:
                off = side * PASS_MIN_OFFSET
            if abs(off) > 4.5:
                self.pass_reject.append(f"{'left' if side > 0 else 'right'}: needs {abs(off):.1f} m")
                continue
            road_ok = s.get("labels") is None or all(
                scene_lib.is_road(s, f, self.path_left_at(fs, ls, f) + off) for f in (b["near_fwd"], (b["near_fwd"] + far_end) / 2, far_end))
            if not road_ok:
                self.pass_reject.append(f"{'left' if side > 0 else 'right'}: not road")
                continue
            why_not = self.lane_blocked([o for o in objs if not any(o is c for c in cluster)], fs, ls, off,
                                        b["near_fwd"] - 5, far_end + 5, ONCOMING_CLEAR_M)
            if why_not:
                self.pass_reject.append(f"{'left' if side > 0 else 'right'}: {why_not}")
                continue
            ramp = max(PASS_RAMP_MIN_M, min(PASS_RAMP_M, b["near_fwd"] - BODY_FRONT - 0.5))
            start = max(0.0, b["near_fwd"] - BODY_FRONT - 0.5 - ramp)
            return {"kind": "pass", "offset": round(off, 2), "start_odo": self.odo + start, "ramp": ramp,
                    "blocker_end_odo": self.odo + far_end, "cls": b["class"], "merge_ok": True}
        return None

    def first_conflict(self, objs, fs, ls, v_plan: float, lead, margin: float = CONFLICT_MARGIN,
                       horizon: float = CONFLICT_HORIZON_S) -> Optional[Tuple[Dict, float]]:
        """The first moving road user whose box meets the ego body along the plan within the horizon."""
        best = None
        for o in objs:
            if o is lead:
                continue
            vf, vl = self.obj_velocity(o)
            if math.hypot(vf, vl) < 0.8:
                continue
            if o["fwd"] < -BODY_BACK and vf > 0:               # behind me, same way: it follows me
                continue
            if abs(o["left"]) < 1.6 and o["fwd"] > 0 and vf > 0.5 and abs(vl) < 0.8:
                continue                                       # a lead going my way: Q2's job
            yaw = math.radians(float(o.get("yaw_rel_deg") or 0.0))
            cy, sy = abs(math.cos(yaw)), abs(math.sin(yaw))
            half_f = cy * (o["length_m"] / 2.0) + sy * (o["width_m"] / 2.0)
            half_l = sy * (o["length_m"] / 2.0) + cy * (o["width_m"] / 2.0)
            for k in range(0, int(horizon / 0.25) + 1):
                t = k * 0.25
                ef = v_plan * t
                el = self.path_left_at(fs, ls, ef)
                of, ol = o["fwd"] + vf * t, o["left"] + vl * t
                m = margin + (0.8 if o["class"] in ("walker", "biker") else 0.0)
                if abs(of - ef) < (BODY_FRONT + half_f + m) and \
                        abs(ol - el) < (BODY_HALF_W + half_l + m):
                    if best is None or t < best[1]:
                        best = (o, t)
                    break
        return best

    # ---- the loop --------------------------------------------------------------------------
    def run(self) -> int:
        try:
            st = self.p.call("status")
            if not st.get("ok"):
                print("status refused:", st.get("error"))
                return 1
            rep = self.p.call("percept")
            self._last_ticks = 0
            while True:
                if not rep.get("ok"):
                    print("command refused:", rep.get("error"))
                    return 1
                status = rep.get("status") or {}
                self.t = float(status.get("sim_time") or self.t)
                speed = float(status.get("speed_mps") or 0.0)
                if speed < 0.1:
                    self.stopped_since = self.t if self.stopped_since is None else self.stopped_since
                else:
                    self.stopped_since = None
                t0 = time.time()
                d = self.decide(rep)
                think = time.time() - t0
                out = self.p.call("apply_plan", waypoints=d["waypoints"], target_speed=d["target_speed"],
                                  ticks=d["ticks"], percept=True, why=d["why"])
                if not out.get("ok"):
                    print("apply_plan refused:", out.get("error"))
                    return 1
                self.n += 1
                res = out.get("result") or {}
                st2 = out.get("status") or {}
                v2 = float(st2.get("speed_mps") or 0.0)
                # odometry: mean of the speeds at both ends over the burst
                raw_ticks = res.get("ticks_advanced")
                ticks = int(raw_ticks) if raw_ticks is not None else 0
                self._last_ticks = ticks
                self.odo += max(0.0, (speed + v2) / 2) * ticks * DT
                self.last_speed = v2
                if self.log:
                    self.log.write(json.dumps({"n": self.n, "step": status.get("step"), "speed": speed, "odo": round(self.odo, 1),
                                               "target": d["target_speed"], "ticks": d["ticks"], "how": d["how"], "q": d["q"],
                                               "pass": self.pass_state, "why": d["why"], "think_s": round(think, 2),
                                               "result": res.get("reason")}, default=str) + "\n")
                    self.log.flush()
                if self.n % 10 == 0:
                    print(f"cmd {self.n:>4} step {st2.get('step')} v={v2:.1f} progress={(st2.get('route') or {}).get('progress_pct')}% {d['why'][:110]}", flush=True)
                if res.get("reason") in ("route_end", "shutdown"):
                    print(f"done: {res.get('reason')} after {self.n} commands")
                    return 0
                if "observe" not in out:          # percept=true should always return the next look
                    p_out = self.p.call("percept")
                    if not p_out.get("ok"):
                        print("percept refused:", p_out.get("error"))
                        return 1
                    out = dict(out, **p_out)
                rep = out
        finally:
            self.close()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("addr")
    ap.add_argument("--log", default=None, help="JSON lines: one record per decision")
    ap.add_argument("--wait", type=float, default=900.0)
    a = ap.parse_args()
    if not os.environ.get("CARLA_PROBE_PERCEPTION_ADDR"):
        print("CARLA_PROBE_PERCEPTION_ADDR is unset: the scripted driver needs the TransFuser scene service")
        return 2
    return ScriptedDriver(ProbeClient(a.addr, wait_s=a.wait), a.log).run()


if __name__ == "__main__":
    raise SystemExit(main())
