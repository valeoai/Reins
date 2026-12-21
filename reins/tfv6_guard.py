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
    "stall_red_dist_m": 45.0,
    "emergency_score_min": 0.50,
    "emergency_lat_m": 8.0,
    "decision_every_ticks": 20,
    "decision_min_ticks": 20,
    "vet_uncertainty": True,
    "cautious_speed_cap_enabled": False,
    "cautious_speed_mps": 5.5,
    "cautious_speed_factor": 0.85,
    "cautious_min_speed_mps": 6.5,
    "cautious_hold_ticks": 20,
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
