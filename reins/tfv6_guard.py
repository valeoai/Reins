"""Sensors-only closed-loop TransFuser v6 guard logic for `tfv6_cruise`.

Everything here operates strictly on Bench2Drive / Leaderboard 2.0 SENSORS-track
inputs (sparse GPS route, GNSS+compass pose estimate, speedometer, and TransFuser
v6's own RGB-only ensemble predictions). Zero privileged world or actor state.
"""
from __future__ import annotations

import base64
import json
import math
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from reins import geometry as geo

_LANE_OPTIONS = frozenset({"LANEFOLLOW", "VOID"})
_VULNERABLE_CLASSES = frozenset({"walker", "biker", "obstacle"})

DEFAULT_GUARD_CFG: Dict[str, Any] = {
    "wake_on_signal": True,
    "wake_on_maneuver": True,
    "wake_on_hazard": True,
    "wake_on_emergency": True,
    "signal_dist_m": 24.0,
    "maneuver_dist_m": 22.0,
    "hazard_dist_m": 18.0,
    "emergency_dist_m": 35.0,
    "max_speed_std": 1.8,
    "max_route_spread": 1.2,
    "stall_ticks": 40,
}

EXCEPTION_GUARD_CFG: Dict[str, Any] = {
    "wake_on_signal": False,
    "wake_on_maneuver": False,
    "wake_on_hazard": False,
    "wake_on_emergency": True,
    "signal_dist_m": 26.0,
    "maneuver_dist_m": 22.0,
    "hazard_dist_m": 18.0,
    "emergency_dist_m": 40.0,
    "max_speed_std": 1.8,
    "max_route_spread": 1.2,
    "hard_route_spread": 2.5,
    "stall_ticks": 60,
    "stall_ticks_red": 600,
}

DECISION_GUARD_CFG: Dict[str, Any] = {
    **EXCEPTION_GUARD_CFG,
    "hard_route_spread": 0.0,
    "stall_ticks": 240,
    "stall_ticks_red": 900,
    "stall_red_dist_m": 45.0,
    "emergency_score_min": 0.50,
    "emergency_lat_m": 8.0,
    "decision_every_ticks": 20,
    "decision_min_ticks": 20,
    "vet_uncertainty": True,
    # High-floor cautious moderation: trims >10 m/s speed in tight corridors without tripping min-speed infractions.
    "cautious_speed_cap_enabled": True,
    "cautious_speed_mps": 8.5,
    "cautious_speed_factor": 0.85,
    "cautious_min_speed_mps": 8.5,
    "cautious_hold_ticks": 20,
    # Physics-based cornering speed limit (only active for sharp turns R <= 22 m).
    "curvature_max_lat_accel": 4.2,
    "curvature_min_kappa": 0.045,
    "curvature_min_speed_mps": 4.5,
    # 20 Hz sensors-only TTC protective yield brake + early S1.5 vet on persistent dynamic conflict.
    "ttc_brake_s": 1.15,
    "ttc_score_min": 0.55,
    "ttc_min_ego_speed_mps": 2.0,
    "ttc_vet_ticks": 8,
    # Geometric missed-turn / wrong-fork off-route detector (immune to sparse 200 m approaching-bend chords).
    "off_route_lat_m": 10.0,
    "off_route_fork_lat_m": 12.0,
    "off_route_fork_fwd_m": 12.0,
    "off_route_fork_angle_deg": 82.0,
    "off_route_ticks": 10,
    "off_route_min_ticks": 40,
}


def apply_cautious_cap(target_speed_mps: float, cfg: Dict[str, Any]) -> float:
    """Apply relative speed moderation in cautious mode when enabled."""
    ts = max(0.0, float(target_speed_mps))
    if not cfg.get("cautious_speed_cap_enabled", True):
        return ts
    factor = float(cfg.get("cautious_speed_factor", 0.85))
    floor = float(cfg.get("cautious_min_speed_mps", 6.5))
    cap_slow = float(cfg.get("cautious_speed_mps", 5.5))
    if ts > 7.5:
        return min(ts, max(floor, ts * factor))
    return min(ts, cap_slow)

GUARD_MODES: Dict[str, Dict[str, Any]] = {
    "strict": DEFAULT_GUARD_CFG,
    "exception": EXCEPTION_GUARD_CFG,
    "decision": DECISION_GUARD_CFG,
}

# AlpaSim-calibrated overrides for FlexFuser-D1 System-1 cruising (10 Hz steps, 18 s clips, 4.0 m corridor limit).
ALPASIM_GUARD_OVERRIDES: Dict[str, Any] = {
    "stall_ticks": 60,            # 3.0 s empty-road phantom stall at 20 Hz daemon ticks (AlpaSim runs 2 ticks / 0.1 s step)
    "stall_ticks_red": 60,        # red lights are not penalized in AlpaSim
    "stall_ticks_queue": 240,     # 12.0 s when waiting behind a real stopped lead vehicle in lane (avoid queue FP wakes)
    "off_route_lat_m": 2.2,       # AlpaSim corridor penalty fires at 4.0 m; wake well before 4.0 m
    "off_route_lat_fast_m": 2.9,  # at highway speed (>= 18 m/s), allow normal 3.5 m lane-change transitions without FP wakes
    "off_route_vet_fast_mps": 18.0,  # at highway speed (>= 18 m/s), route moderate off_route (< 4.5 m) through S1.5 vet first
    "off_route_vet_fast_max_lat_m": 4.5,
    "plan_route_div_m": 2.4,      # FlexFuser planned path diverging >= 2.4 m from accumulated route ahead -> wake S2
    "plan_route_div_fast_m": 4.2, # at highway speed (>= 18 m/s), only wake on genuine exit-fork miss (not 3.5 m lane changes)
    "offset_turn_lat_m": 1.2,     # combined off-center + curve guard: |lat| >= 1.2 m AND turn >= 22 deg -> wake S2
    "offset_turn_deg": 22.0,
    "off_route_ticks": 3,         # 0.3 s sustained corridor drift or planned-path divergence
    "off_route_min_ticks": 6,     # after first 0.3 s of cruise
    "off_route_min_ticks_fast": 14, # at highway speed (>= 18 m/s), skip first 0.7 s initial sparse-goal lane jumps
    "bev_offroad_m": 12.0,        # FlexFuser planned path leaving own BEV road within 12 m -> S1.5 vet
    "bev_offroad_hard_m": 0.0,    # route all BEV offroad through S1.5 vetting (avoids night construction/scaffolding FPs)
    "bev_offroad_hard_min_speed_mps": 1.5,
    "bev_offroad_frac": 0.25,
    "bev_offroad_ticks": 2,       # 0.2 s sustained BEV curb/offroad encroachment
    "sharp_turn_deg": 36.0,       # >= 36 deg heading change in next 2.5 s -> wake S2 directly (avoids routine 28-35 deg FPs)
    "sharp_turn_min_speed_mps": 2.5,
    "sharp_turn_ticks": 2,
    "sharp_turn_hard_wake": True, # FlexFuser-D1 fails 50-67% of tight turns; hand tight turns straight to Map-First S2
    "sharp_turn_cooldown_ticks": 40,
    "ttc_brake_s": 1.15,
    "ttc_hard_s": 0.65,           # imminent <= 0.65 s TTC collision -> hard-wake S2 (never let S1.5 suppress)
    "ttc_score_min": 0.55,
    "ttc_min_ego_speed_mps": 2.0,
    "ttc_vet_ticks": 3,           # 0.3 s sustained softer TTC conflict -> immediate S1.5 vet
    "cautious_escalate_streak": 2,# 2 consecutive S1.5 cautious flags -> escalate persistent tight corridor to S2
    "curvature_max_lat_accel": 4.2,
    "curvature_min_kappa": 0.045,
    "curvature_min_speed_mps": 4.5,
    "decision_first_ticks": 20,   # 1.0 s early S1.5 look to catch tight initial turns/ramps
    "decision_every_ticks": 40,   # 2.0 s steady-state periodic System-1.5 check (cuts high-speed blind window by 33%)
    "decision_min_ticks": 6,
}


def check_bev_offroad(plan_resp: Dict[str, Any], cfg: Dict[str, Any]) -> Optional[str]:
    """Return a detail string when FlexFuser's planned path encroaches off its own drivable BEV mask."""
    max_m = float(cfg.get("bev_offroad_m", 0.0))
    min_frac = float(cfg.get("bev_offroad_frac", 0.0))
    if max_m <= 0.0 and min_frac <= 0.0:
        return None
    bev = plan_resp.get("bev_hazards") or {}
    first_m = bev.get("first_offroad_m")
    frac = float(bev.get("offroad_frac", 0.0) or 0.0)
    if first_m is None:
        return None
    if (max_m > 0.0 and float(first_m) <= max_m) and (min_frac <= 0.0 or frac >= min_frac):
        return f"planned path leaves BEV road at {float(first_m):.1f}m (offroad_frac={frac:.2f})"
    return None


def is_bev_offroad_hard(plan_resp: Dict[str, Any], speed_mps: float, cfg: Dict[str, Any]) -> bool:
    """True when BEV off-road encroachment is imminent while moving (direct S2 wake, skip S1.5 latency)."""
    hard_m = float(cfg.get("bev_offroad_hard_m", 0.0))
    min_spd = float(cfg.get("bev_offroad_hard_min_speed_mps", 1.5))
    if hard_m <= 0.0 or speed_mps < min_spd:
        return False
    bev = plan_resp.get("bev_hazards") or {}
    first_m = bev.get("first_offroad_m")
    return first_m is not None and float(first_m) <= hard_m


def check_sharp_turn(plan_resp: Dict[str, Any], speed_mps: float, cfg: Dict[str, Any]) -> Optional[str]:
    """Return a detail string when the autopilot plans a sharp turn at speed (for immediate S1.5 vet)."""
    thr_deg = float(cfg.get("sharp_turn_deg", 0.0))
    min_spd = float(cfg.get("sharp_turn_min_speed_mps", 2.5))
    if thr_deg <= 0.0 or speed_mps < min_spd:
        return None
    bev = plan_resp.get("bev_hazards") or {}
    turn_deg = bev.get("planned_turn_deg")
    if turn_deg is not None and float(turn_deg) >= thr_deg:
        return f"sharp planned turn {float(turn_deg):.0f}deg at {speed_mps:.1f}m/s"
    return None


def check_offset_turn(
    planned_turn_deg: Optional[float],
    lateral_offset_m: Optional[float],
    speed_mps: float,
    cfg: Dict[str, Any],
) -> Optional[str]:
    """Wake S2 when ego is simultaneously off-center and entering/holding a curve (before curb clip)."""
    lat_thr = float(cfg.get("offset_turn_lat_m", 0.0))
    deg_thr = float(cfg.get("offset_turn_deg", 0.0))
    min_spd = float(cfg.get("sharp_turn_min_speed_mps", 2.5))
    if lat_thr <= 0.0 or deg_thr <= 0.0 or speed_mps < min_spd:
        return None
    if planned_turn_deg is None or lateral_offset_m is None:
        return None
    abs_lat = abs(float(lateral_offset_m))
    tdeg = float(planned_turn_deg)
    if abs_lat >= lat_thr and tdeg >= deg_thr:
        return (
            f"off-center curve lateral_offset={float(lateral_offset_m):+.2f}m "
            f"(>= {lat_thr:.1f}m) + planned_turn={tdeg:.0f}deg (>= {deg_thr:.0f}deg)"
        )
    return None


def check_plan_route_divergence(
    waypoints_fwd_left: Optional[np.ndarray],
    route_ego_fwd_left: Optional[np.ndarray],
    cfg: Dict[str, Any],
) -> Optional[str]:
    """Proactive corridor guard: wake before ego drifts off-route when S1's planned path diverges from the route.

    Only inspects planned waypoints within ``[6 m, 30 m]`` ahead whose forward coordinate falls inside the
    accumulated route's forward span (so initial clips before reaching the first 40 m goal never false-trigger).
    """
    thr = float(cfg.get("plan_route_div_m", 0.0))
    if thr <= 0.0 or waypoints_fwd_left is None or route_ego_fwd_left is None:
        return None
    wps = np.asarray(waypoints_fwd_left, dtype=np.float64).reshape(-1, 2)
    rt = np.asarray(route_ego_fwd_left, dtype=np.float64).reshape(-1, 2)
    if len(wps) < 2 or len(rt) < 2:
        return None
    r_fwd = rt[:, 0]
    r_min = float(np.min(r_fwd)) - 2.0
    r_max = float(np.max(r_fwd)) + 2.0
    a, b = rt[:-1], rt[1:]
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    valid_seg = denom > 1e-6
    if not np.any(valid_seg):
        return None
    a, ab, denom = a[valid_seg], ab[valid_seg], denom[valid_seg]

    worst_d = 0.0
    worst_fwd = 0.0
    for wp in wps:
        fx = float(wp[0])
        if fx < 6.0 or fx > 30.0 or fx < r_min or fx > r_max:
            continue
        t = np.clip(np.sum((wp - a) * ab, axis=1) / denom, 0.0, 1.0)
        proj = a + t[:, None] * ab
        d = float(np.min(np.linalg.norm(proj - wp, axis=1)))
        if d > worst_d:
            worst_d = d
            worst_fwd = fx
    if worst_d >= thr:
        return f"planned path diverges {worst_d:.1f}m from route at fwd={worst_fwd:.0f}m (limit {thr:.1f}m)"
    return None


def select_target_points(
    route: Optional[np.ndarray],
    route_options: Sequence[str],
    route_cum: Optional[np.ndarray],
    route_s: float,
    ego_xy: Tuple[float, float],
    ego_yaw_deg: float,
    pop_dist: float = 5.0,
    dense_pop_dist: float = 4.0,
    skip_distant_m: float = 50.0,
) -> Tuple[List[float], List[float], List[float], str, str]:
    """Match LEAD SensorAgent's sparse GPS target-point & command selection in Reins ego frame [fwd, left]."""
    if route is None or route_cum is None or len(route) < 2:
        return [0.0, 0.0], [20.0, 0.0], [40.0, 0.0], "LANEFOLLOW", "LANEFOLLOW"

    n = len(route)
    # Find the first vertex ahead of ego along the route that has not yet been popped.
    k = n - 1
    for i in range(1, n):
        if float(route_cum[i]) <= route_s:
            continue
        seg_len = float(route_cum[i] - route_cum[i - 1])
        d_pop = dense_pop_dist if seg_len < 10.0 else pop_dist
        dist_euc = math.hypot(float(route[i, 0]) - ego_xy[0], float(route[i, 1]) - ego_xy[1])
        if dist_euc > d_pop or i == n - 1:
            k = i
            break

    i_prev = max(0, k - 1)
    i_curr = k
    i_next = min(n - 1, k + 1)

    pts_ego = geo.world_to_ego(ego_xy, ego_yaw_deg, np.asarray([route[i_prev], route[i_curr], route[i_next]], dtype=np.float64))
    tp_prev = [round(float(pts_ego[0, 0]), 2), round(float(pts_ego[0, 1]), 2)]
    tp_curr = [round(float(pts_ego[1, 0]), 2), round(float(pts_ego[1, 1]), 2)]
    tp_next = [round(float(pts_ego[2, 0]), 2), round(float(pts_ego[2, 1]), 2)]

    # Match LEAD ClosedLoopConfig.sensor_agent_skip_distant_target_point_threshold = 50 m.
    if math.hypot(tp_next[0], tp_next[1]) > skip_distant_m:
        tp_next = list(tp_curr)

    cmd = str(route_options[i_prev]) if i_prev < len(route_options) else "LANEFOLLOW"
    next_cmd = str(route_options[i_curr]) if i_curr < len(route_options) else "LANEFOLLOW"
    return tp_prev, tp_curr, tp_next, cmd, next_cmd


def next_maneuver_ahead(
    route_options: Sequence[str],
    route_cum: Optional[np.ndarray],
    route_s: float,
    route_idx: int = 0,
    max_dist_m: float = 22.0,
    min_dist_m: float = 2.0,
) -> Optional[Dict[str, Any]]:
    """Return the nearest non-LANEFOLLOW/VOID sparse route command strictly ahead within [min_dist_m, max_dist_m]."""
    if route_cum is None or not route_options:
        return None
    start = max(0, min(route_idx, len(route_options) - 1))
    for i in range(start, len(route_options)):
        ahead = float(route_cum[i]) - route_s
        if ahead > max_dist_m:
            break
        if ahead >= min_dist_m and str(route_options[i]) not in _LANE_OPTIONS:
            return {"command": str(route_options[i]), "distance_m": round(ahead, 1)}
    return None


_DYNAMIC_TTC_CLASSES = frozenset({"vehicle", "car", "truck", "van", "bus", "parking", "walker", "biker", "special"})


def _sample_path_pose(wps: np.ndarray, dist: float) -> Tuple[float, float, float]:
    """Return ``(fwd, left, yaw_rad)`` at arclength ``dist`` along ego-frame waypoints starting at (0,0)."""
    pts = np.vstack([np.zeros((1, 2), dtype=np.float64), wps])
    seg = np.diff(pts, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    cum = 0.0
    for i, sl in enumerate(lens):
        if sl < 1e-6:
            continue
        if cum + sl >= dist or i == len(lens) - 1:
            t = min(1.0, max(0.0, (dist - cum) / sl))
            x = float(pts[i, 0] + t * seg[i, 0])
            y = float(pts[i, 1] + t * seg[i, 1])
            yaw = math.atan2(float(seg[i, 1]), float(seg[i, 0]))
            return x, y, yaw
        cum += sl
    return float(pts[-1, 0]), float(pts[-1, 1]), 0.0


def predict_ttc_hazard(
    waypoints_fwd_left: Optional[np.ndarray],
    ego_speed_mps: float,
    boxes: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
    *,
    ego_half_l: float = 2.45,
    ego_half_w: float = 0.96,
) -> Optional[Tuple[float, str]]:
    """20 Hz sensors-only footprint-overlap TTC check on TFv6's own boxes & planned waypoints.

    Returns ``(ttc_s, detail)`` if a high-confidence forward/crossing actor will overlap ego's
    projected path within ``ttc_brake_s`` seconds, else ``None``. Purely kinematic (no privileged
    data) and conservative against adjacent-lane / rear-traffic false alarms.
    """
    horizon_s = float(cfg.get("ttc_brake_s", 0.0))
    if horizon_s <= 0.0 or waypoints_fwd_left is None or len(waypoints_fwd_left) < 2:
        return None
    if ego_speed_mps < float(cfg.get("ttc_min_ego_speed_mps", 2.0)):
        return None
    score_min = float(cfg.get("ttc_score_min", 0.55))
    wps = np.asarray(waypoints_fwd_left, dtype=np.float64).reshape(-1, 2)

    ego_half_l = float(ego_half_l)
    ego_half_w = float(ego_half_w)
    lat_inset = 0.02 if ego_speed_mps < 10.0 else 0.08
    times = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, horizon_s]
    ego_poses = [_sample_path_pose(wps, ego_speed_mps * t) for t in times]

    best: Optional[Tuple[float, str]] = None
    for b in boxes:
        cls = str(b.get("class", ""))
        if cls not in _DYNAMIC_TTC_CLASSES:
            continue
        score = float(b.get("score", 0.0))
        if score < score_min:
            continue
        bl = float(b.get("length_m", 0.0))
        bw = float(b.get("width_m", 0.0))
        if bl < 0.2 or bw < 0.2:
            continue
        ax0 = float(b.get("fwd", 999.0))
        ay0 = float(b.get("left", 999.0))
        # Ignore actors behind ego's front half or far away beyond horizon reach.
        if ax0 < -0.5 or math.hypot(ax0, ay0) > max(28.0, ego_speed_mps * horizon_s + 18.0):
            continue
        av = max(0.0, float(b.get("speed_mps", 0.0)))
        ayaw = math.radians(float(b.get("yaw_rel_deg", 0.0)))
        avx = av * math.cos(ayaw)
        avy = av * math.sin(ayaw)

        for t, (ex, ey, eyaw) in zip(times, ego_poses):
            ax = ax0 + avx * t
            ay = ay0 + avy * t
            dx = ax - ex
            dy = ay - ey
            ce, se = math.cos(eyaw), math.sin(eyaw)
            # Transform actor center into ego's projected right-handed [fwd, left] frame.
            rel_f = dx * ce + dy * se
            rel_l = -dx * se + dy * ce
            # Require actor to be ahead of ego's rear bumper so rear-enders don't lock brakes.
            if rel_f < -0.5:
                continue
            dpsi = ayaw - eyaw
            cd, sd = abs(math.cos(dpsi)), abs(math.sin(dpsi))
            a_lon = 0.5 * bl * cd + 0.5 * bw * sd
            a_lat = 0.5 * bl * sd + 0.5 * bw * cd
            # Slight -0.08 m lateral inset avoids false triggers when passing close in parallel lanes.
            if abs(rel_f) < (ego_half_l + a_lon + 0.25) and abs(rel_l) < (ego_half_w + a_lat - lat_inset):
                det = f"{cls} ttc={t:.2f}s (fwd={ax0:.1f}m left={ay0:.1f}m v={av:.1f}m/s score={score:.2f})"
                if best is None or t < best[0]:
                    best = (t, det)
                break
    return best


def check_off_route(
    route_lat_m: float,
    tp_curr: Sequence[float],
    cfg: Dict[str, Any],
    *,
    tp_dist_increasing: bool = False,
) -> Optional[str]:
    """Detect a missed turn or wrong highway fork from sensors-only sparse GPS route geometry.

    Immune to sparse 200 m approaching-bend and sweeping-highway chords (where ``route_lat`` can
    briefly be 15–50 m while ``tp_curr`` is far ahead and getting closer) by requiring either:
    1. ``tp_curr[0] < 0`` (ego has literally driven past the target point) with ``|route_lat| >= 10 m``, or
    2. ``|route_lat| >= 12 m``, ``tp_curr[0] <= 12 m``, ``angle >= 82 deg``, AND distance to ``tp_curr``
       is actively increasing (diverging onto the wrong branch of a fork).
    """
    lat_thr = float(cfg.get("off_route_lat_m", 0.0))
    if lat_thr <= 0.0:
        return None
    abs_lat = abs(float(route_lat_m))
    if abs_lat < lat_thr:
        return None
    tx, ty = float(tp_curr[0]), float(tp_curr[1])
    if math.hypot(tx, ty) < 2.0:
        return None
    ang_deg = abs(math.degrees(math.atan2(ty, tx)))
    if tx < 0.0:
        return f"lateral_offset={route_lat_m:+.1f}m, tp_curr=[{tx:.1f},{ty:.1f}] (passed, angle={ang_deg:.0f}deg)"
    fork_lat = float(cfg.get("off_route_fork_lat_m", 12.0))
    fork_fwd = float(cfg.get("off_route_fork_fwd_m", 12.0))
    fork_ang = float(cfg.get("off_route_fork_angle_deg", 82.0))
    if tp_dist_increasing and abs_lat >= fork_lat and tx <= fork_fwd and ang_deg >= fork_ang:
        return f"lateral_offset={route_lat_m:+.1f}m, tp_curr=[{tx:.1f},{ty:.1f}] (diverging, angle={ang_deg:.0f}deg)"
    return None


def evaluate_guards(
    plan_resp: Dict[str, Any],
    *,
    speed_mps: float,
    cruise_stall_ticks: int,
    nav_maneuver: Optional[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Tuple[Optional[str], str]:
    """Evaluate sensors-only safety & epistemic-uncertainty watchdogs on a TFv6 /plan response.

    Returns ``(trigger_name, detail)`` or ``(None, "")`` when safe to keep cruising.
    """
    boxes: List[Dict[str, Any]] = list(plan_resp.get("boxes") or [])
    bev: Dict[str, Any] = dict(plan_resp.get("bev_hazards") or {})

    # 1a. Emergency (`special`) vehicles anywhere nearby — active even when routine hazard wake is off.
    if cfg.get("wake_on_emergency", True):
        e_dist = float(cfg.get("emergency_dist_m", 35.0))
        e_lat = float(cfg.get("emergency_lat_m", 12.0))
        e_score = float(cfg.get("emergency_score_min", 0.0))
        for b in boxes:
            if float(b.get("length_m", 1.0)) < 0.2 or float(b.get("width_m", 1.0)) < 0.2:
                continue
            if str(b.get("class", "")) == "special":
                if float(b.get("score", 1.0)) < e_score:
                    continue
                fwd = float(b.get("fwd", 999.0))
                left = float(b.get("left", 999.0))
                if abs(fwd) <= e_dist and abs(left) <= e_lat:
                    return "hazard_ahead", f"special vehicle at fwd={fwd:.1f}m left={left:.1f}m"

    # 1b. Routine hazards ahead (pedestrians, cyclists, cones/debris, or stopped lane-blocker).
    if cfg.get("wake_on_hazard", True):
        h_dist = float(cfg.get("hazard_dist_m", 18.0))
        for b in boxes:
            # Skip TFv6's zero-extent degenerate placeholder detections.
            if float(b.get("length_m", 1.0)) < 0.2 or float(b.get("width_m", 1.0)) < 0.2:
                continue
            cls = str(b.get("class", ""))
            fwd = float(b.get("fwd", 999.0))
            left = float(b.get("left", 999.0))
            bspd = float(b.get("speed_mps", 0.0))
            if cls in _VULNERABLE_CLASSES and -1.0 <= fwd <= h_dist and abs(left) <= 4.0:
                return "hazard_ahead", f"{cls} at fwd={fwd:.1f}m left={left:.1f}m"
            if cls in ("vehicle", "parking") and 0.0 < fwd <= 12.0 and abs(left) <= 1.8 and bspd < 0.8:
                return "hazard_ahead", f"stopped {cls} in lane at fwd={fwd:.1f}m left={left:.1f}m"

    # 2. Traffic signals & stop signs ahead.
    if cfg.get("wake_on_signal", True):
        s_dist = float(cfg.get("signal_dist_m", 24.0))
        red_fwd = bev.get("red_light_fwd_m")
        if red_fwd is not None and float(red_fwd) <= s_dist:
            return "signal_ahead", f"BEV red light at fwd={float(red_fwd):.1f}m ({bev.get('red_light_cells', 0)} cells)"
        stop_fwd = bev.get("stop_sign_fwd_m")
        if stop_fwd is not None and float(stop_fwd) <= s_dist:
            return "signal_ahead", f"BEV stop sign at fwd={float(stop_fwd):.1f}m ({bev.get('stop_sign_cells', 0)} cells)"
        for b in boxes:
            if float(b.get("length_m", 1.0)) < 0.2 or float(b.get("width_m", 1.0)) < 0.2:
                continue
            if str(b.get("class", "")) == "stop_sign":
                fwd = float(b.get("fwd", 999.0))
                left = float(b.get("left", 999.0))
                if 0.0 < fwd <= s_dist and abs(left) <= 8.0:
                    return "signal_ahead", f"stop_sign box at fwd={fwd:.1f}m left={left:.1f}m"

    # 3. Epistemic ensemble uncertainty (3-checkpoint TFv6 disagreement).
    # High-speed open-road bin spread (e.g. [15, 16, 19] m/s) is not safety-critical; wake on speed
    # disagreement when at least one member wants to slow/brake (< 4.5 m/s) or spread is extreme (> 3.0 m/s).
    speed_std = float(plan_resp.get("speed_std_mps", 0.0))
    route_spread = float(plan_resp.get("route_spread_m", 0.0))
    member_speeds = [float(v) for v in (plan_resp.get("member_speeds_mps") or [])]
    min_member_speed = min(member_speeds) if member_speeds else 0.0
    max_std = float(cfg.get("max_speed_std", 1.8))
    max_spread = float(cfg.get("max_route_spread", 1.2))
    hard_spread = float(cfg.get("hard_route_spread", 0.0))
    # Severe spatial route disagreement (e.g. highway fork split) cannot be vetted by a mapless VLM:
    # emit `route_uncertain` so it bypasses visual suppression and wakes System 2 directly.
    if hard_spread > 0.0 and route_spread >= hard_spread and max_spread < 100.0:
        return "route_uncertain", f"route_spread={route_spread:.2f}m >= {hard_spread:.2f}m (hard fork/path split)"
    if speed_std > max_std and (min_member_speed < 4.5 or speed_std > 3.0):
        return "ensemble_uncertain", (
            f"speed_std={speed_std:.2f}m/s > {max_std:.2f} "
            f"(members={plan_resp.get('member_speeds_mps')})"
        )
    if route_spread > max_spread:
        return "ensemble_uncertain", f"route_spread={route_spread:.2f}m > {max_spread:.2f}m"

    # 4. Upcoming non-lane-follow maneuver on the sparse GPS route.
    if cfg.get("wake_on_maneuver", True) and nav_maneuver is not None:
        return "maneuver_ahead", f"{nav_maneuver['command']} in {nav_maneuver['distance_m']}m"

    # 5. Stalled / stuck during cruise (respects longer patience while waiting at a red light or stopped traffic queue).
    stall_lim = int(cfg.get("stall_ticks", 40))
    if stall_lim > 0 and speed_mps < 0.3:
        red_fwd = bev.get("red_light_fwd_m")
        red_dist = max(float(cfg.get("signal_dist_m", 24.0)), float(cfg.get("stall_red_dist_m", 0.0)))
        at_red = red_fwd is not None and float(red_fwd) <= red_dist
        queue_lim = int(cfg.get("stall_ticks_queue", 0))
        behind_queue = False
        if queue_lim > 0:
            for b in boxes:
                if float(b.get("length_m", 1.0)) < 0.2 or float(b.get("width_m", 1.0)) < 0.2:
                    continue
                if str(b.get("class", "")) in ("vehicle", "car", "truck", "van", "bus", "parking"):
                    fwd = float(b.get("fwd", 999.0))
                    left = float(b.get("left", 999.0))
                    bspd = float(b.get("speed_mps", 0.0))
                    score = float(b.get("score", 1.0))
                    if 0.0 < fwd <= 20.0 and abs(left) <= 2.6 and bspd < 2.0 and score >= 0.30:
                        behind_queue = True
                        break
        eff_lim = int(cfg.get("stall_ticks_red", stall_lim)) if at_red else stall_lim
        if behind_queue:
            eff_lim = max(eff_lim, queue_lim)
        if eff_lim > 0 and cruise_stall_ticks >= eff_lim:
            suffix = " (behind queue)" if behind_queue else (" (at red light)" if at_red else "")
            return "stalled", f"speed={speed_mps:.2f}m/s for {cruise_stall_ticks} cruise ticks{suffix}"

    return None, ""


def evaluate_wait_guards(
    plan_resp: Dict[str, Any],
    *,
    signal_dist_m: float = 26.0,
) -> Tuple[Optional[str], str]:
    """Evaluate sensors-only wake conditions while stopped in `hold(..., wake_on_green=True)`.

    Wakes immediately on:
    - an emergency (`special`) vehicle anywhere nearby, or
    - the red light clearing into green (BEV green light with no red light ahead, OR no red light
      ahead and TFv6's own ensemble strongly wants to accelerate).
    """
    boxes: List[Dict[str, Any]] = list(plan_resp.get("boxes") or [])
    bev: Dict[str, Any] = dict(plan_resp.get("bev_hazards") or {})

    for b in boxes:
        if float(b.get("length_m", 1.0)) < 0.2 or float(b.get("width_m", 1.0)) < 0.2:
            continue
        if str(b.get("class", "")) == "special":
            fwd = float(b.get("fwd", 999.0))
            left = float(b.get("left", 999.0))
            if abs(fwd) <= 35.0 and abs(left) <= 12.0:
                return "hazard_ahead", f"special vehicle at fwd={fwd:.1f}m left={left:.1f}m"

    red_fwd = bev.get("red_light_fwd_m")
    green_fwd = bev.get("green_light_fwd_m")
    has_red = red_fwd is not None and float(red_fwd) <= signal_dist_m
    has_green = green_fwd is not None and float(green_fwd) <= signal_dist_m
    if not has_red and has_green:
        return "signal_green", f"BEV green light at fwd={float(green_fwd):.1f}m ({bev.get('green_light_cells', 0)} cells)"
    ts = float(plan_resp.get("target_speed_mps", 0.0))
    bp = float(plan_resp.get("brake_prob", 1.0))
    if not has_red and ts >= 2.5 and bp < 0.25:
        return "signal_green", f"no red light ahead and TFv6 ready to go (target_speed={ts:.1f}m/s)"
    return None, ""


def request_plan(
    addr: str,
    jpeg_bytes: bytes,
    speed_mps: float,
    tp_prev: List[float],
    tp_curr: List[float],
    tp_next: List[float],
    command: str,
    next_command: str,
    score_min: float = 0.3,
    timeout: float = 30.0,
    lidar_npy_b64: Optional[str] = None,
    radar_npy_b64: Optional[str] = None,
) -> Dict[str, Any]:
    """Send a synchronous POST /plan request to the perception/TFv6 server."""
    body: Dict[str, Any] = {
        "image_b64": base64.b64encode(jpeg_bytes).decode(),
        "speed_mps": float(speed_mps),
        "target_point_previous": tp_prev,
        "target_point": tp_curr,
        "target_point_next": tp_next,
        "command": command,
        "next_command": next_command,
        "score_min": float(score_min),
    }
    if lidar_npy_b64:
        body["lidar_npy_b64"] = lidar_npy_b64
    if radar_npy_b64:
        body["radar_npy_b64"] = radar_npy_b64
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{addr}/plan",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if not out.get("ok"):
        raise RuntimeError(f"tfv6 /plan error: {out.get('error')}")
    return out


def request_flexfuser_plan(
    addr: str,
    plan_input: Dict[str, Any],
    *,
    score_min: float = 0.3,
    timeout: float = 30.0,
) -> Dict[str, Any]:
    """Send a synchronous POST /plan request to the perception/FlexFuser server (AlpaSim System 1)."""
    body = {**plan_input, "score_min": float(score_min)}
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{addr}/plan",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if not out.get("ok"):
        raise RuntimeError(f"flexfuser /plan error: {out.get('error')}")
    return out


_REAR_CLOSING_CLASSES = frozenset({
    "vehicle", "car", "truck", "bus", "van", "biker", "bicycle", "motorcycle",
    "special", "emergency", "emergency_vehicle",
})


def find_rear_closing(
    boxes: Sequence[Dict[str, Any]],
    ego_speed_mps: float,
    ego_rear_m: float = 2.45,
    *,
    max_gap_m: float = 35.0,
    max_abs_left_m: float = 3.5,
    min_closing_mps: float = 1.5,
) -> Optional[Dict[str, Any]]:
    """Return the most urgent fast-closing vehicle/biker behind ego from S1 perception boxes, or None.

    Zero-GPU helper reusing boxes already returned by `/plan` (works immediately for 360° TFv6 and
    any rear/flank boxes from FlexFuser). Filters out opposite-direction traffic (`|yaw_rel| > 65 deg`).
    """
    best: Optional[Dict[str, Any]] = None
    best_ttc = float("inf")
    ego_spd = float(ego_speed_mps)
    for b in boxes or ():
        cls = str(b.get("class") or b.get("cls") or "").lower()
        if cls not in _REAR_CLOSING_CLASSES:
            continue
        try:
            fwd = float(b["fwd"])
            left = float(b["left"])
        except (KeyError, TypeError, ValueError):
            continue
        if fwd >= -1.0 or abs(left) > float(max_abs_left_m):
            continue
        raw_spd = b.get("speed_mps")
        if raw_spd is None:
            continue
        spd = float(raw_spd)
        yaw_deg = b.get("yaw_rel_deg")
        if yaw_deg is not None:
            # Wrap into [-180, 180] and require roughly same travel direction as ego.
            yd = ((float(yaw_deg) + 180.0) % 360.0) - 180.0
            if abs(yd) > 65.0:
                continue
            along_spd = spd * math.cos(math.radians(yd))
        else:
            along_spd = spd
        closing = along_spd - ego_spd
        length_m = float(b.get("length_m") or 4.5)
        gap = max(0.0, -fwd - float(ego_rear_m) - 0.5 * length_m)
        if not ((closing >= float(min_closing_mps) and gap <= float(max_gap_m))
                or (closing >= 0.5 and gap <= 12.0)):
            continue
        ttc = gap / max(closing, 0.1)
        if ttc < best_ttc:
            best_ttc = ttc
            best = {
                "gap_m": round(gap, 1),
                "closing_mps": round(closing, 1),
                "speed_mps": round(spd, 1),
                "left_m": round(left, 1),
                "ttc_s": round(ttc, 1),
            }
    return best


_GAMMA_22_LUT = np.array([round(255.0 * (i / 255.0) ** (1.0 / 2.2)) for i in range(256)], dtype=np.uint8)


def enhance_dark_or_shadow(img: np.ndarray, *, region: str = "road") -> Tuple[np.ndarray, str]:
    """Zero-GPU auto-brightening for night frames AND daytime underpass/tunnel cast shadows.

    - Night / uniformly dark frames (`median(valid) < 55`): global gamma 2.2 (unchanged).
    - Daytime high-contrast shadow (`p90 >= 130` and deep shadow pocket in the road-ahead band):
      luminance-only YCrCb gamma + local CLAHE blended smoothly onto dark pixels only
      (`Y_blur < 115`), leaving bright sky/sunlit road and chrominance (lights/stripes) untouched.
    - Well-lit uniform frames: returned unmodified (`mode="none"`) in ~5 ms on 1600x900 CPU.
    """
    import cv2

    if img is None or img.size == 0:
        return img, "none"
    h, w = img.shape[:2]
    step = 4 if min(h, w) >= 240 else 1
    sub = img[::step, ::step]
    v_sub = sub.max(axis=2) if sub.ndim == 3 else sub
    valid = v_sub[v_sub > 5]
    if not valid.size:
        return img, "none"
    med = float(np.median(valid))
    if med < 55.0:
        return cv2.LUT(cv2.GaussianBlur(img, (3, 3), 0), _GAMMA_22_LUT), "night"

    if img.ndim != 3 or img.shape[2] != 3:
        return img, "none"
    if float(np.percentile(valid, 90)) < 130.0:
        return img, "none"
    sh, sw = v_sub.shape[:2]
    if region == "road":
        roi = v_sub[int(0.30 * sh):int(0.85 * sh), int(0.10 * sw):int(0.90 * sw)]
    else:
        roi = v_sub
    roi_valid = roi[roi > 5]
    if roi_valid.size < 32:
        return img, "none"
    shadow_frac = float((roi_valid < 45).mean())
    if shadow_frac < 0.12 or float(np.percentile(roi_valid, 15)) >= 40.0:
        return img, "none"

    ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[..., 0]
    tile = (4, 4) if min(h, w) < 240 else (8, 8)
    # Lift deep shadows with gamma 2.2 LUT first, then run local CLAHE on the lifted luminance
    # so dark underpass details expand cleanly without fighting a crushed [0..30] histogram.
    y_gamma = _GAMMA_22_LUT[y_ch]
    y_clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=tile).apply(y_gamma)
    y_lifted = cv2.addWeighted(y_gamma, 0.5, y_clahe, 0.5, 0)
    small = cv2.resize(y_ch, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (11, 11), 0)
    y_blur = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    diff = np.maximum(0, y_lifted.astype(np.int16) - y_ch.astype(np.int16))
    w_q = np.clip((115 - y_blur.astype(np.int16)) * 256 // 80, 0, 256)
    ycrcb[..., 0] = np.clip(y_ch.astype(np.int16) + ((diff * w_q) >> 8), 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR), "shadow"


def _resample_polyline(pts: np.ndarray, step_m: float = 0.5, max_arc_m: float = 28.0) -> Tuple[np.ndarray, np.ndarray]:
    """Uniformly resample a 2D ego-frame polyline `[fwd, left]` and return `(points, unit_tangents)`."""
    arr = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 2:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    # Remove near-duplicate points
    keep = [arr[0]]
    for p in arr[1:]:
        if math.hypot(float(p[0] - keep[-1][0]), float(p[1] - keep[-1][1])) >= 0.05:
            keep.append(p)
    arr = np.asarray(keep, dtype=np.float64)
    if len(arr) < 2:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    seg = np.diff(arr, axis=0)
    lens = np.linalg.norm(seg, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(lens)])
    total = min(float(cum[-1]), max_arc_m)
    if total < 0.5:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 2), dtype=np.float64)
    s_grid = np.arange(0.0, total + 1e-6, step_m)
    if s_grid[-1] < total - 0.1:
        s_grid = np.append(s_grid, total)
    fx = np.interp(s_grid, cum, arr[:, 0])
    fy = np.interp(s_grid, cum, arr[:, 1])
    out = np.column_stack([fx, fy])
    d = np.gradient(out, axis=0)
    dn = np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
    return out, d / dn


def render_s1_plan_overlay(
    frames_dir,
    waypoints_ego: Sequence[Sequence[float]],
    *,
    half_width_m: float = 0.96,
    route_points_ego: Optional[Sequence[Sequence[float]]] = None,
    cam_id: str = "CAM_FRONT",
    save_name: Optional[str] = "s1_plan_overlay.jpg",
) -> Optional[bytes]:
    """Project System-1's planned trajectory + vehicle body edges (±half_width_m) onto CAM_FRONT.

    Uses the exact camera intrinsics/extrinsics from `<frames_dir>/../cameras.json` (same 3D
    flat-road geometry as `TextMap.overlay()`), auto-brightens dark/night frames so curbs are
    legible, draws a semi-transparent cyan vehicle footprint ribbon with crisp left/right rails
    and 3 m cross-bars, and optionally marks `route_points_ego` with yellow crosses.
    """
    try:
        import cv2
        from pathlib import Path
        from reins.driver_lib import camera as cam_lib
    except Exception:
        return None
    fdir = Path(frames_dir)
    if not fdir.is_dir() or not waypoints_ego:
        return None
    cam = None
    for sz in ("full", "half"):
        try:
            cams = cam_lib.load(str(fdir), size=sz)
            if cam_id in cams and Path(cams[cam_id].image_path(str(fdir))).is_file():
                cam = cams[cam_id]
                break
        except Exception:
            continue
    if cam is None:
        return None
    img = cv2.imread(cam.image_path(str(fdir)))
    if img is None:
        return None

    # Auto-brighten dark/night scenes and lift deep daytime overpass/tunnel shadows so curbs & cars stay crisp.
    img, _ = enhance_dark_or_shadow(img, region="road")

    h, w = img.shape[:2]
    sx = w / float(cam.width) if cam.width > 0 else 1.0
    sy = h / float(cam.height) if cam.height > 0 else 1.0

    def px(f: float, l: float, up: float = 0.0) -> Optional[Tuple[int, int]]:
        u, v, z = cam.to_pixels(np.array([[float(f), float(l), float(up)]]))[0]
        if z < 0.5 or not (-4000 < u < 8000 and -4000 < v < 8000):
            return None
        return int(round(u * sx)), int(round(v * sy))

    wps = [[0.0, 0.0]] + [[float(p[0]), float(p[1])] for p in waypoints_ego if len(p) >= 2]
    pts, tang = _resample_polyline(np.asarray(wps, dtype=np.float64), step_m=0.5, max_arc_m=28.0)
    if len(pts) >= 2:
        nrm = np.column_stack([-tang[:, 1], tang[:, 0]])  # unit left normal
        l_pts = pts + float(half_width_m) * nrm
        r_pts = pts - float(half_width_m) * nrm
        c_px = [px(p[0], p[1]) for p in pts]
        l_px = [px(p[0], p[1]) for p in l_pts]
        r_px = [px(p[0], p[1]) for p in r_pts]

        # Semi-transparent cyan fill of the swept vehicle footprint
        poly_l = [q for q, r in zip(l_px, r_px) if q is not None and r is not None]
        poly_r = [r for q, r in zip(l_px, r_px) if q is not None and r is not None]
        if len(poly_l) >= 2:
            poly = np.array(poly_l + poly_r[::-1], dtype=np.int32)
            tint = img.copy()
            cv2.fillPoly(tint, [poly], (255, 255, 0))
            cv2.addWeighted(tint, 0.16, img, 0.84, 0.0, img)

        cyan = (255, 255, 0)
        for series, thick in ((c_px, 1), (l_px, 2), (r_px, 2)):
            for a, b in zip(series[:-1], series[1:]):
                if a and b:
                    cv2.line(img, a, b, cyan, thick, cv2.LINE_AA)
        # Cross-bars every 3 m so vehicle width and curb clearance are visually obvious
        for k in range(4, len(pts), 6):
            if l_px[k] and r_px[k]:
                cv2.line(img, l_px[k], r_px[k], cyan, 1, cv2.LINE_AA)

    for rp in (route_points_ego or []):
        if len(rp) < 2:
            continue
        rf, rl = float(rp[0]), float(rp[1])
        if 3.0 <= rf <= 55.0:
            q = px(rf, rl)
            if q and 0 <= q[0] < w and 0 <= q[1] < h:
                cv2.drawMarker(img, q, (0, 230, 255), cv2.MARKER_CROSS, 14, 2, cv2.LINE_AA)

    banner = f"CYAN RIBBON = S1 AUTOPILOT PATH (+/-{half_width_m:.2f}m car edges) | YELLOW X = ROUTE"
    cv2.rectangle(img, (0, 0), (min(w, 720), 26), (0, 0, 0), -1)
    cv2.putText(img, banner, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 86])
    if not ok:
        return None
    out_bytes = buf.tobytes()
    if save_name:
        try:
            (fdir / save_name).write_bytes(out_bytes)
        except OSError:
            pass
    return out_bytes


def request_decision(
    addr: str,
    front_jpg: bytes,
    back_jpg: Optional[bytes],
    telemetry: Dict[str, Any],
    *,
    extra_images: Optional[List[Tuple[str, bytes]]] = None,
    resolution: str = "medium",
    rear_resolution: Optional[str] = None,
    front_label: str = "FRONT (CAM_FRONT)",
    thresholds: Optional[Dict[str, float]] = None,
    timeout: float = 12.0,
) -> Dict[str, Any]:
    """Send a synchronous POST /decide request to the isolated System-1.5 decision server."""
    r_res = rear_resolution or resolution
    images: List[Dict[str, Any]] = [{
        "label": front_label,
        "data_b64": base64.b64encode(front_jpg).decode(),
        "mime_type": "image/jpeg",
        "resolution": resolution,
    }]
    if back_jpg:
        images.append({
            "label": "REAR (CAM_BACK)",
            "data_b64": base64.b64encode(back_jpg).decode(),
            "mime_type": "image/jpeg",
            "resolution": r_res,
        })
    for label, img_bytes in (extra_images or []):
        if img_bytes:
            images.append({
                "label": label,
                "data_b64": base64.b64encode(img_bytes).decode(),
                "mime_type": "image/jpeg",
                "resolution": r_res,
            })
    body: Dict[str, Any] = {"images": images, "telemetry": telemetry}
    if thresholds:
        body["thresholds"] = thresholds
    payload = json.dumps(body).encode()
    req = urllib.request.Request(
        f"http://{addr}/decide",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if not out.get("ok"):
        raise RuntimeError(f"decision /decide error: {out.get('error')}")
    return out
