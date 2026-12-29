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
    # Route moving/approaching `special` vehicles through System-1.5 emergency vetting (never trap on parked/passed police/fire vehicles).
    "emergency_dist_m": 50.0,
    "emergency_score_min": 0.50,
    "emergency_lat_m": 8.0,
    "emergency_require_moving": True,
    "emergency_min_speed_mps": 1.5,
    "vet_emergency": True,
    "decision_every_ticks": 20,
    "decision_min_ticks": 20,
    "vet_uncertainty": True,
    # Let System-1 complete standard roadwork/accident overtakes while actively moving; wake on lane_blocked once slowed/stalled.
    "defer_lane_blocked_min_speed_mps": 2.0,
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
    # 5 Hz closed-loop safety shield during System-2 `apply_plan` & forward `set_control`:
    # guards moving oncoming/crossing actors, pedestrians/cyclists at any speed, and stopped lead vehicles at >= 4 m/s.
    "plan_ttc_every_ticks": 4,
    "raw_ttc_every_ticks": 2,
    "plan_ttc_brake_s": 1.40,
    "plan_ttc_min_ego_speed_mps": 2.0,
    "plan_ttc_min_actor_speed_mps": 1.5,
    "plan_ped_ttc_brake_s": 1.65,
    "plan_ped_min_ego_speed_mps": 1.5,
    "plan_lead_ttc_brake_s": 1.30,
    "plan_lead_min_ego_speed_mps": 4.0,
    "plan_max_ticks": 40,
    "plan_max_ticks_fast": 25,
    "plan_fast_speed_mps": 8.0,
    # Safe reverse-gear guardrails for `set_control(reverse=True)` (low-speed dead-end recovery only).
    "reverse_max_speed_mps": 2.0,
    "reverse_max_throttle": 0.45,
    "reverse_off_route_lat_m": 14.0,
    # Geometric missed-turn / wrong-fork off-route detector (speed-adaptive ticks; immune to approaching-bend chords).
    "off_route_lat_m": 10.0,
    "off_route_fork_lat_m": 12.0,
    "off_route_fork_fwd_m": 12.0,
    "off_route_fork_angle_deg": 82.0,
    "off_route_ticks": 10,
    "off_route_ticks_fast": 4,
    "off_route_fast_speed_mps": 12.0,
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


_DYNAMIC_TTC_CLASSES = frozenset({"vehicle", "car", "truck", "van", "bus", "walker", "biker", "special"})
_PEDESTRIAN_TTC_CLASSES = frozenset({"walker", "pedestrian", "biker", "cyclist"})
_VEHICLE_TTC_CLASSES = frozenset({"vehicle", "car", "truck", "van", "bus", "special"})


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
    min_actor_speed_mps: float = 0.0,
    allowed_classes: Optional[Sequence[str]] = None,
    lat_inset_m: float = 0.08,
    min_fwd_m: float = -0.5,
) -> Optional[Tuple[float, str]]:
    """20 Hz sensors-only footprint-overlap TTC check on TFv6's own boxes & planned waypoints.

    Returns ``(ttc_s, detail)`` if a high-confidence forward/crossing actor will overlap ego's
    projected path within ``ttc_brake_s`` seconds, else ``None``. Purely kinematic (no privileged
    data) and conservative against adjacent-lane / rear-traffic false alarms. When
    ``min_actor_speed_mps > 0``, stationary actors are skipped (used by System-2 ``apply_plan`` so
    slow creeping around static obstacles never false-aborts while oncoming/crossing traffic does).
    """
    horizon_s = float(cfg.get("ttc_brake_s", 0.0))
    if horizon_s <= 0.0 or waypoints_fwd_left is None or len(waypoints_fwd_left) < 2:
        return None
    if ego_speed_mps < float(cfg.get("ttc_min_ego_speed_mps", 2.0)):
        return None
    score_min = float(cfg.get("ttc_score_min", 0.55))
    cls_set = frozenset(allowed_classes) if allowed_classes is not None else _DYNAMIC_TTC_CLASSES
    wps = np.asarray(waypoints_fwd_left, dtype=np.float64).reshape(-1, 2)

    ego_half_l = 2.45
    ego_half_w = 0.96
    times = [0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20, horizon_s]
    times = sorted({t for t in times if t <= horizon_s + 1e-6})
    ego_poses = [_sample_path_pose(wps, ego_speed_mps * t) for t in times]

    best: Optional[Tuple[float, str]] = None
    for b in boxes:
        cls = str(b.get("class", ""))
        if cls not in cls_set:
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
        if ax0 < min_fwd_m or math.hypot(ax0, ay0) > max(28.0, ego_speed_mps * horizon_s + 22.0):
            continue
        av = max(0.0, float(b.get("speed_mps", 0.0)))
        if min_actor_speed_mps > 0.0 and av < min_actor_speed_mps:
            continue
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
            if abs(rel_f) < (ego_half_l + a_lon + 0.25) and abs(rel_l) < max(0.25, ego_half_w + a_lat - lat_inset_m):
                det = f"{cls} ttc={t:.2f}s (fwd={ax0:.1f}m left={ay0:.1f}m v={av:.1f}m/s score={score:.2f})"
                if best is None or t < best[0]:
                    best = (t, det)
                break
    return best


def predict_manual_safety_hazard(
    waypoints_fwd_left: Optional[np.ndarray],
    ego_speed_mps: float,
    boxes: Sequence[Dict[str, Any]],
    cfg: Dict[str, Any],
) -> Optional[Tuple[str, str]]:
    """5 Hz closed-loop safety shield for System-2 ``apply_plan`` and forward ``set_control``.

    Returns ``(kind, detail)`` where ``kind`` is one of ``"pedestrian_hazard"``, ``"ttc_hazard"``,
    or ``"lead_vehicle_hazard"``, or ``None`` if clear:
    1. Pedestrians/cyclists at ANY speed (>= 0 m/s) when ego >= 1.5 m/s.
    2. Moving oncoming/crossing actors (>= 1.5 m/s) when ego >= 2.0 m/s.
    3. Stopped/slow lead vehicles directly in swept path when ego >= 4.0 m/s (preserves < 4 m/s tight creeping).
    """
    if waypoints_fwd_left is None or len(waypoints_fwd_left) < 2:
        return None
    ped_h = float(cfg.get("plan_ped_ttc_brake_s", 1.65))
    ped_min_ego = float(cfg.get("plan_ped_min_ego_speed_mps", 1.5))
    if ped_h > 0.0 and ego_speed_mps >= ped_min_ego:
        ped_cfg = {**cfg, "ttc_brake_s": ped_h, "ttc_min_ego_speed_mps": ped_min_ego}
        hit = predict_ttc_hazard(
            waypoints_fwd_left, ego_speed_mps, boxes, ped_cfg,
            min_actor_speed_mps=0.0, allowed_classes=_PEDESTRIAN_TTC_CLASSES, lat_inset_m=0.0,
        )
        if hit is not None:
            return "pedestrian_hazard", hit[1]

    mov_h = float(cfg.get("plan_ttc_brake_s", 1.40))
    mov_min_ego = float(cfg.get("plan_ttc_min_ego_speed_mps", 2.0))
    if mov_h > 0.0 and ego_speed_mps >= mov_min_ego:
        mov_cfg = {**cfg, "ttc_brake_s": mov_h, "ttc_min_ego_speed_mps": mov_min_ego}
        hit = predict_ttc_hazard(
            waypoints_fwd_left, ego_speed_mps, boxes, mov_cfg,
            min_actor_speed_mps=float(cfg.get("plan_ttc_min_actor_speed_mps", 1.5)),
        )
        if hit is not None:
            return "ttc_hazard", hit[1]

    lead_h = float(cfg.get("plan_lead_ttc_brake_s", 1.30))
    lead_min_ego = float(cfg.get("plan_lead_min_ego_speed_mps", 4.0))
    if lead_h > 0.0 and ego_speed_mps >= lead_min_ego:
        lead_cfg = {**cfg, "ttc_brake_s": lead_h, "ttc_min_ego_speed_mps": lead_min_ego}
        hit = predict_ttc_hazard(
            waypoints_fwd_left, ego_speed_mps, boxes, lead_cfg,
            min_actor_speed_mps=0.0, allowed_classes=_VEHICLE_TTC_CLASSES,
            lat_inset_m=0.22, min_fwd_m=1.5,
        )
        if hit is not None:
            return "lead_vehicle_hazard", hit[1]
    return None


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


def effective_off_route_ticks(speed_mps: float, cfg: Dict[str, Any]) -> int:
    """Speed-adaptive confirmation ticks so high-speed missed exits trigger before CARLA's 30 m limit."""
    base = int(cfg.get("off_route_ticks", 0))
    if base <= 0:
        return 0
    fast_lim = int(cfg.get("off_route_ticks_fast", base))
    fast_spd = float(cfg.get("off_route_fast_speed_mps", 12.0))
    if speed_mps >= fast_spd and fast_lim > 0:
        return min(base, fast_lim)
    return base


def is_approaching_special(
    box: Dict[str, Any],
    ego_speed_mps: float,
    cfg: Dict[str, Any],
) -> bool:
    """True if a TFv6 ``special`` box is an active, relevant emergency vehicle (not a parked/passed vehicle)."""
    if float(box.get("length_m", 1.0)) < 0.2 or float(box.get("width_m", 1.0)) < 0.2:
        return False
    if str(box.get("class", "")) != "special":
        return False
    e_score = float(cfg.get("emergency_score_min", 0.0))
    if float(box.get("score", 1.0)) < e_score:
        return False
    e_dist = float(cfg.get("emergency_dist_m", 35.0))
    e_lat = float(cfg.get("emergency_lat_m", 12.0))
    fwd = float(box.get("fwd", 999.0))
    left = float(box.get("left", 999.0))
    if abs(fwd) > e_dist or abs(left) > e_lat:
        return False
    if not bool(cfg.get("emergency_require_moving", False)):
        return True
    min_spd = float(cfg.get("emergency_min_speed_mps", 1.5))
    bspd = max(0.0, float(box.get("speed_mps", 0.0)))
    if bspd < min_spd:
        return False
    if fwd < -2.0:
        # Behind ego: require same-direction forward closing velocity so already-passed/receding cars never trap S2.
        yaw_rad = math.radians(float(box.get("yaw_rel_deg", 0.0)))
        vx = bspd * math.cos(yaw_rad)
        if vx <= 1.0 or vx < float(ego_speed_mps) - 1.5:
            return False
    return True


def should_defer_lane_blocked_wake(
    dresp: Dict[str, Any],
    speed_mps: float,
    cfg: Dict[str, Any],
) -> bool:
    """Downgrade non-OOD / non-emergency wakes (``lane_blocked`` or generic ``routing=wake_system2``)
    to cautious while System 1 is actively moving.

    Prevents interrupting System 1's 20 Hz closed-loop two-way overtake on roadworks/accidents
    while preserving immediate wakes on OOD obstacles, emergency vehicles, text signs, or once
    ego actually slows/stops (< ``defer_lane_blocked_min_speed_mps``) before a blockage.
    """
    if str(dresp.get("action", "")) != "wake":
        return False
    min_spd = float(cfg.get("defer_lane_blocked_min_speed_mps", 0.0))
    if min_spd <= 0.0 or float(speed_mps) < min_spd:
        return False
    detail = str(dresp.get("detail", "")).strip()
    if not detail:
        return False
    keys = {part.strip().split("=")[0].strip() for part in detail.split(",") if part.strip()}
    return bool(keys) and keys.issubset({"lane_blocked", "routing"})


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

    # 1a. Emergency (`special`) vehicles nearby — in decision mode, require moving/approaching:
    # front/side specials are vetted by System 1.5; fast-closing REAR specials (fwd < -2 m) wake
    # directly so highway rear-approaching emergency vehicles never slip past front-camera vetting.
    if cfg.get("wake_on_emergency", True):
        vet_emg = bool(cfg.get("vet_emergency", False))
        for b in boxes:
            if is_approaching_special(b, speed_mps, cfg):
                fwd = float(b.get("fwd", 999.0))
                left = float(b.get("left", 999.0))
                bspd = float(b.get("speed_mps", 0.0))
                trig = "emergency_suspect" if (vet_emg and fwd >= -2.0) else "hazard_ahead"
                return trig, f"special vehicle at fwd={fwd:.1f}m left={left:.1f}m v={bspd:.1f}m/s"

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

    # 5. Stalled / stuck during cruise (respects longer patience while waiting at a red light or red-light queue).
    stall_lim = int(cfg.get("stall_ticks", 40))
    if stall_lim > 0 and speed_mps < 0.3:
        red_fwd = bev.get("red_light_fwd_m")
        red_dist = max(float(cfg.get("signal_dist_m", 24.0)), float(cfg.get("stall_red_dist_m", 0.0)))
        at_red = red_fwd is not None and float(red_fwd) <= red_dist
        eff_lim = int(cfg.get("stall_ticks_red", stall_lim)) if at_red else stall_lim
        if eff_lim > 0 and cruise_stall_ticks >= eff_lim:
            suffix = " (at red light)" if at_red else ""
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
            bspd = max(0.0, float(b.get("speed_mps", 0.0)))
            # Ignore explicitly stationary/passed police or fire vehicles parked behind ego while waiting at a red light.
            if fwd < -3.0 and "speed_mps" in b and max(0.0, float(b["speed_mps"])) < 1.0:
                continue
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


def request_decision(
    addr: str,
    front_jpg: bytes,
    back_jpg: Optional[bytes],
    telemetry: Dict[str, Any],
    *,
    resolution: str = "medium",
    thresholds: Optional[Dict[str, float]] = None,
    timeout: float = 12.0,
) -> Dict[str, Any]:
    """Send a synchronous POST /decide request to the isolated System-1.5 decision server."""
    images: List[Dict[str, Any]] = [{
        "label": "FRONT (CAM_FRONT)",
        "data_b64": base64.b64encode(front_jpg).decode(),
        "mime_type": "image/jpeg",
        "resolution": resolution,
    }]
    if back_jpg:
        images.append({
            "label": "REAR (CAM_BACK)",
            "data_b64": base64.b64encode(back_jpg).decode(),
            "mime_type": "image/jpeg",
            "resolution": resolution,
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
