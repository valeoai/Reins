"""LEAD-faithful closed-loop control, route planning, and post-processing for `tfv6_cruise`.

Pure NumPy (no carla/torch imports) so it runs in both the simulator daemon and unit tests.
Every constant and equation matches LEAD's ``SensorAgent``, ``ClosedLoopInference``,
``LateralPIDController``, ``get_throttle``, ``RoutePlanner``, ``StopSignPostProcessor``,
and ``ForceMovePostProcessor`` (`third_party/lead/lead/`).
"""
from __future__ import annotations

import math
from collections import deque
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from reins import geometry as geo

# LEAD ExpertConfig longitudinal linear regression parameters (km/h, scaled /100).
_LEAD_LONG_PARAMS = np.array(
    [
        1.1990342347353184,
        -0.8057602384167799,
        1.710818710950062,
        0.921890257450335,
        1.556497522998393,
        -0.7013479734904027,
    ],
    dtype=np.float64,
)
_LEAD_LONG_BRAKE_RATIO = 1.031266635497984
_LEAD_MAX_ACCEL_KPH = 1.89
_LEAD_MIN_TARGET_MPS = 1.0 / 3.6  # ~0.278 m/s

# LEAD ConfigBase safety box bounds for ForceMovePostProcessor (ego frame: x fwd, y right, z up).
_EGO_EXTENT_X = 2.4508416652679443
_EGO_EXTENT_Y = 1.0641621351242065
_SAFETY_X_MIN = _EGO_EXTENT_X
_SAFETY_X_MAX = _EGO_EXTENT_X + 2.5
_SAFETY_Y_MIN = -_EGO_EXTENT_Y * 0.8
_SAFETY_Y_MAX = _EGO_EXTENT_Y * 0.8
_SAFETY_Z_MIN = 0.5
_SAFETY_Z_MAX = 1.5


def lead_longitudinal_control(
    target_speed_mps: float,
    speed_mps: float,
    brake_ratio: float = 1.1,
) -> Tuple[float, float]:
    """Exact port of LEAD ``execute_route_and_target_speed`` + ``get_throttle``.

    Returns ``(throttle, brake)`` in ``[0.0, 1.0]``.
    """
    hazard_brake = (
        target_speed_mps < 0.01
        or (speed_mps / max(target_speed_mps, 1e-9)) > brake_ratio
    )
    if target_speed_mps < 1e-5 or hazard_brake:
        return 0.0, 1.0
    ts = max(float(target_speed_mps), _LEAD_MIN_TARGET_MPS)
    v_kph = float(speed_mps) * 3.6
    t_kph = ts * 3.6
    err_kph = t_kph - v_kph
    if err_kph > _LEAD_MAX_ACCEL_KPH:
        return 1.0, 0.0
    if v_kph / t_kph > _LEAD_LONG_BRAKE_RATIO:
        return 0.0, 1.0
    err = max(err_kph, 0.0) / 100.0
    v = v_kph / 100.0
    feats = np.array([v, v * v, 100.0 * err, err * err, v * err, v * v * err], dtype=np.float64)
    throttle = float(np.clip(feats @ _LEAD_LONG_PARAMS, 0.0, 1.0))
    return throttle, 0.0


class LeadLateralPID:
    """Exact port of LEAD ``LateralPIDController`` operating on ego-frame TFv6 ``pred_route``."""

    def __init__(
        self,
        k_p: float = 3.118357247806046,
        k_i: float = 0.6406067986034124,
        k_d: float = 1.3782508892109167,
        speed_scale: float = 0.9755321901954155,
        speed_offset: float = 1.9152884533402488,
        n: int = 6,
        steer_correction: bool = True,
        steer_correction_param: float = 3.5,
    ) -> None:
        self.k_p = k_p
        self.k_i = k_i
        self.k_d = k_d
        self.speed_scale = speed_scale
        self.speed_offset = speed_offset
        self.n = n
        self.steer_correction = steer_correction
        self.steer_correction_param = steer_correction_param
        self._window: List[float] = []

    def reset(self) -> None:
        self._window.clear()

    def step(self, waypoints_fwd_left: np.ndarray, speed_mps: float) -> float:
        """Compute CARLA steer in ``[-1, 1]`` from Reins ego-frame ``[fwd, left]`` waypoints."""
        wps = np.asarray(waypoints_fwd_left, dtype=np.float64).reshape(-1, 2)
        if len(wps) == 0:
            return 0.0
        # Convert Reins [fwd, left] -> LEAD [x_fwd, y_right].
        route = np.stack([wps[:, 0], -wps[:, 1]], axis=-1)

        v_kph = float(speed_mps) * 3.6
        n_la = float(np.clip(self.speed_scale * v_kph + self.speed_offset, 24.0, 105.0)) / 10.0 - 2.0
        n_la_i = int(min(n_la, len(route) - 1))
        curvature = float(np.mean(np.abs(np.arctan2(route[:, 1], route[:, 0]))))
        if self.steer_correction:
            n_la_i += int(np.clip(int(curvature * self.steer_correction_param), 0, 2))
        n_la_i = int(np.clip(n_la_i, 0, len(route) - 1))

        desired = route[n_la_i]
        yaw_path = math.atan2(float(desired[1]), float(desired[0]))
        heading_error = yaw_path * 180.0 / math.pi / 90.0

        self._window.append(heading_error)
        self._window = self._window[-self.n :]
        derivative = 0.0 if len(self._window) == 1 else self._window[-1] - self._window[-2]
        integral = float(np.mean(self._window))
        steering = float(np.clip(self.k_p * heading_error + self.k_d * derivative + self.k_i * integral, -1.0, 1.0))
        return round(steering, 3)


class _SinglePopPlanner:
    """Single-threshold sequential-pop route queue (exact port of LEAD ``RoutePlanner``)."""

    def __init__(
        self,
        route_xy: np.ndarray,
        route_options: Sequence[str],
        min_distance: float,
        max_distance: float = 50.0,
    ) -> None:
        self.min_distance = float(min_distance)
        self.max_distance = float(max_distance)
        pts = np.asarray(route_xy, dtype=np.float64).reshape(-1, 2)
        self.route: deque[Tuple[np.ndarray, str, int]] = deque()
        self.distances: deque[float] = deque()
        for idx in range(len(pts)):
            opt = str(route_options[idx]) if idx < len(route_options) else "LANEFOLLOW"
            self.route.append((pts[idx].copy(), opt, idx))
        self.distances.append(0.0)
        for i in range(1, len(pts)):
            d = float(math.hypot(pts[i, 0] - pts[i - 1, 0], pts[i, 1] - pts[i - 1, 1]))
            self.distances.append(d)

    @property
    def head_idx(self) -> int:
        return self.route[0][2] if self.route else 0

    def run_step(
        self,
        ego_xy: Tuple[float, float],
        ego_yaw_deg: Optional[float] = None,
        resync_max_distance: float = 160.0,
        resync_max_lat_m: float = 14.0,
        resync_max_heading_deg: float = 65.0,
    ) -> None:
        if len(self.route) <= 2:
            return
        ex, ey = float(ego_xy[0]), float(ego_xy[1])
        to_pop = 0
        farthest_in_range = -math.inf
        cum_dist = 0.0
        for i in range(1, len(self.route)):
            if cum_dist > self.max_distance:
                break
            cum_dist += self.distances[i]
            pt = self.route[i][0]
            dist = math.hypot(float(pt[0]) - ex, float(pt[1]) - ey)
            if farthest_in_range < dist <= self.min_distance:
                farthest_in_range = dist
                to_pop = i
        if to_pop == 0 and resync_max_distance > 0.0 and len(self.route) > 2:
            # Monotonic multi-lane pass-through resync: if ego cleanly bypasses a sparse GPS
            # waypoint laterally (e.g. 2-lane highway overtake at > 5 m offset), never let the
            # sequential 5 m pop queue freeze permanently behind ego.
            best_i = 0
            best_lat = math.inf
            best_t = 0.0
            scan_dist = 0.0
            for i in range(1, len(self.route)):
                seg_len = self.distances[i]
                if scan_dist > resync_max_distance:
                    break
                scan_dist += seg_len
                if seg_len < 0.5:
                    continue
                pa = self.route[i - 1][0]
                pb = self.route[i][0]
                dx = float(pb[0] - pa[0])
                dy = float(pb[1] - pa[1])
                if ego_yaw_deg is not None:
                    seg_yaw = math.degrees(math.atan2(dy, dx))
                    if abs(geo.wrap_deg(float(ego_yaw_deg) - seg_yaw)) > resync_max_heading_deg:
                        continue
                t = ((ex - float(pa[0])) * dx + (ey - float(pa[1])) * dy) / (seg_len * seg_len)
                tc = min(1.0, max(0.0, t))
                px = float(pa[0]) + tc * dx
                py = float(pa[1]) + tc * dy
                lat = math.hypot(ex - px, ey - py)
                if lat <= resync_max_lat_m and lat < best_lat:
                    best_lat = lat
                    best_i = i
                    best_t = t
            if best_i >= 2:
                to_pop = best_i - 1 if best_t < 0.95 else best_i
            elif best_i == 1 and best_t >= 0.95:
                da = math.hypot(ex - float(self.route[0][0][0]), ey - float(self.route[0][0][1]))
                db = math.hypot(ex - float(self.route[1][0][0]), ey - float(self.route[1][0][1]))
                if da > max(8.0, self.min_distance) and db < da:
                    to_pop = 1
        for _ in range(to_pop):
            if len(self.route) > 2:
                self.route.popleft()
                self.distances.popleft()

    def target_points(
        self,
        ego_xy: Tuple[float, float],
        ego_yaw_deg: float,
    ) -> Tuple[List[float], List[float], List[float], str, str]:
        """Extract deduplicated (tp_prev, tp_curr, tp_next, cmd, next_cmd) in Reins [fwd, left]."""
        if len(self.route) < 2:
            return [0.0, 0.0], [20.0, 0.0], [40.0, 0.0], "LANEFOLLOW", "LANEFOLLOW"
        raw_pts = [item[0] for item in self.route]
        raw_cmds = [item[1] for item in self.route]
        filt_pts: List[np.ndarray] = []
        filt_cmds: List[str] = []
        n_raw = len(raw_pts)
        for pt, cmd in zip(raw_pts, raw_cmds):
            if n_raw == 2 or not filt_pts or not np.allclose(pt, filt_pts[-1]):
                filt_pts.append(pt)
                filt_cmds.append(cmd)
        if len(filt_pts) == 1:
            filt_pts.append(filt_pts[0])
            filt_cmds.append(filt_cmds[0])

        if len(filt_pts) > 2:
            p_prev, p_curr, p_next = filt_pts[0], filt_pts[1], filt_pts[2]
        else:
            p_prev, p_curr, p_next = filt_pts[0], filt_pts[1], filt_pts[1]

        pts_ego = geo.world_to_ego(ego_xy, ego_yaw_deg, np.asarray([p_prev, p_curr, p_next], dtype=np.float64))
        tp_prev = [round(float(pts_ego[0, 0]), 2), round(float(pts_ego[0, 1]), 2)]
        tp_curr = [round(float(pts_ego[1, 0]), 2), round(float(pts_ego[1, 1]), 2)]
        tp_next = [round(float(pts_ego[2, 0]), 2), round(float(pts_ego[2, 1]), 2)]
        cmd = filt_cmds[0]
        next_cmd = filt_cmds[1] if len(filt_cmds) > 1 else filt_cmds[0]
        return tp_prev, tp_curr, tp_next, cmd, next_cmd


class LeadRoutePlanner:
    """Dual-pop-distance sequential route planner matching LEAD ``SensorAgent``."""

    def __init__(
        self,
        route_xy: np.ndarray,
        route_options: Sequence[str],
        pop_distance: float = 5.0,
        dense_pop_distance: float = 4.0,
        max_distance: float = 50.0,
        skip_distant_m: float = 50.0,
    ) -> None:
        self._main = _SinglePopPlanner(route_xy, route_options, pop_distance, max_distance)
        self._dense = _SinglePopPlanner(route_xy, route_options, dense_pop_distance, max_distance)
        self._skip_distant_m = float(skip_distant_m)

    @property
    def head_idx(self) -> int:
        return self._main.head_idx

    def update(self, ego_xy: Tuple[float, float], ego_yaw_deg: Optional[float] = None) -> None:
        """Advance both sequential planners by one tick. Call every tick even outside tfv6_cruise."""
        self._main.run_step(ego_xy, ego_yaw_deg=ego_yaw_deg)
        self._dense.run_step(ego_xy, ego_yaw_deg=ego_yaw_deg)

    def select_target_points(
        self,
        ego_xy: Tuple[float, float],
        ego_yaw_deg: float,
    ) -> Tuple[List[float], List[float], List[float], str, str]:
        tp_prev, tp_curr, tp_next, cmd, next_cmd = self._main.target_points(ego_xy, ego_yaw_deg)

        # LEAD SensorAgent.tick adaptive dense-waypoint switch (< 10 m).
        p0 = np.asarray(tp_prev, dtype=np.float64)
        p1 = np.asarray(tp_curr, dtype=np.float64)
        p2 = np.asarray(tp_next, dtype=np.float64)
        near_ego = min(float(np.linalg.norm(p0)), float(np.linalg.norm(p1))) < 10.0
        dense = near_ego and (
            float(np.linalg.norm(p1 - p2)) < 10.0 or float(np.linalg.norm(p0 - p1)) < 10.0
        )
        if dense:
            tp_prev, tp_curr, tp_next, cmd, next_cmd = self._dense.target_points(ego_xy, ego_yaw_deg)

        if math.hypot(tp_next[0], tp_next[1]) > self._skip_distant_m:
            tp_next = list(tp_curr)
        return tp_prev, tp_curr, tp_next, cmd, next_cmd


class LeadStopSignPostProcessor:
    """Exact port of LEAD ``StopSignPostProcessor`` (``slower_for_stop_sign=True``)."""

    def __init__(
        self,
        dist_threshold: float = 1.0,
        cool_down: int = 120,
        slower_count: int = 40,
        throttle_threshold: float = 0.1,
        max_x_meter: float = 64.0,
    ) -> None:
        self.dist_threshold = float(dist_threshold)
        self.cool_down = int(cool_down)
        self.slower_count = int(slower_count)
        self.throttle_threshold = float(throttle_threshold)
        self.max_x_meter = float(max_x_meter)
        self._stop_xy: Optional[np.ndarray] = None  # [x_fwd, y_right] in current ego frame
        self._clear_cd = 0
        self._slower_cd = 0
        self._slower_ticks = 0
        self._last_yaw_rad: Optional[float] = None
        self._last_t: Optional[float] = None

    def update_ego_motion(self, speed_mps: float, yaw_deg: float, sim_time: float) -> None:
        """Propagate the buffered stop-sign box into the current ego frame via ego odometry."""
        yaw_rad = math.radians(yaw_deg)
        dt = 0.0 if self._last_t is None else max(0.0, float(sim_time) - self._last_t)
        dyaw = 0.0 if self._last_yaw_rad is None else (
            (yaw_rad - self._last_yaw_rad + math.pi) % (2.0 * math.pi) - math.pi
        )
        self._last_yaw_rad = yaw_rad
        self._last_t = float(sim_time)

        if self._stop_xy is None:
            return
        # Past ego moved forward by dx = speed*dt and rotated by dyaw (clockwise in CARLA).
        dx = float(speed_mps) * dt
        p = self._stop_xy - np.array([dx, 0.0], dtype=np.float64)
        c, s = math.cos(-dyaw), math.sin(-dyaw)
        self._stop_xy = np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]], dtype=np.float64)

    def ingest_boxes(self, boxes: Sequence[Dict[str, Any]]) -> None:
        """Update buffered stop sign from TFv6 /plan detections (Reins [fwd, left])."""
        for b in boxes:
            if float(b.get("length_m", 1.0)) < 0.2 or float(b.get("width_m", 1.0)) < 0.2:
                continue
            if str(b.get("class", "")) == "stop_sign":
                self._stop_xy = np.array([float(b["fwd"]), -float(b["left"])], dtype=np.float64)

    def adjust(self, speed_mps: float, throttle: float, brake: float) -> Tuple[float, float]:
        if self._clear_cd > 0:
            self._clear_cd -= 1
        if self._slower_cd > 0:
            self._slower_cd -= 1

        stop_predicted = False
        if self._stop_xy is not None:
            dist = float(np.linalg.norm(self._stop_xy))
            if dist < self.dist_threshold and self._clear_cd <= 0:
                if speed_mps > 0.01:
                    stop_predicted = True
                else:
                    self._stop_xy = None
                    self._clear_cd = self.cool_down
                    self._slower_ticks = 0
            elif self._slower_cd <= 0 and dist < self.dist_threshold:
                self._slower_ticks = self.slower_count
                self._slower_cd = self.cool_down

        if self._stop_xy is not None and float(np.linalg.norm(self._stop_xy)) > self.max_x_meter:
            self._stop_xy = None

        if stop_predicted:
            throttle = 0.0
            brake = 1.0

        if self._slower_ticks > 0:
            throttle = float(np.clip(throttle, 0.0, self.throttle_threshold))
            self._slower_ticks -= 1

        return float(throttle), float(brake)


class LeadForceMovePostProcessor:
    """Exact port of LEAD ``ForceMovePostProcessor`` (``sensor_agent_creeping=True``)."""

    def __init__(
        self,
        stuck_threshold: int = 1100,
        move_duration: int = 20,
        stuck_throttle: float = 0.4,
    ) -> None:
        self.stuck_threshold = int(stuck_threshold)
        self.move_duration = int(move_duration)
        self.stuck_throttle = float(stuck_throttle)
        self.stuck_detector = 0
        self.force_move = 0

    def adjust(
        self,
        speed_mps: float,
        throttle: float,
        brake: float,
        latest_lidar_xyz: Optional[np.ndarray] = None,
    ) -> Tuple[float, float]:
        if speed_mps < 0.1:
            self.stuck_detector += 1
        else:
            self.stuck_detector = 0

        if self.stuck_detector > self.stuck_threshold:
            self.force_move = self.move_duration

        if self.force_move > 0:
            emergency_stop = False
            if latest_lidar_xyz is not None and len(latest_lidar_xyz) > 0:
                pts = latest_lidar_xyz
                in_box = (
                    (pts[:, 2] > _SAFETY_Z_MIN) & (pts[:, 2] < _SAFETY_Z_MAX)
                    & (pts[:, 1] > _SAFETY_Y_MIN) & (pts[:, 1] < _SAFETY_Y_MAX)
                    & (pts[:, 0] > _SAFETY_X_MIN) & (pts[:, 0] < _SAFETY_X_MAX)
                )
                if bool(np.any(in_box)):
                    emergency_stop = True
            if not emergency_stop:
                throttle = max(self.stuck_throttle, float(throttle))
                brake = 0.0
                self.force_move -= 1
            else:
                throttle = 0.0
                brake = 1.0
                self.force_move = self.move_duration
        return float(throttle), float(brake)


def curvature_speed_limit(
    waypoints_fwd_left: np.ndarray,
    *,
    max_lat_accel: float = 4.2,
    min_curvature: float = 0.045,
    min_speed_mps: float = 4.5,
) -> Optional[float]:
    """Compute a physics-based lateral-acceleration speed ceiling from TFv6's planned path.

    Returns ``None`` on straight roads and gentle highway bends (``curvature < min_curvature``,
    i.e. turn radius > ~22 m) so normal cruising and highway speeds are completely untouched.
    On sharp urban turns and hairpins (R <= 22 m), returns ``max(min_speed_mps, sqrt(a_lat / kappa))``
    to prevent high-speed cornering understeer and give reactive conflict guards margin.
    """
    if max_lat_accel <= 0.0:
        return None
    wps = np.asarray(waypoints_fwd_left, dtype=np.float64).reshape(-1, 2)
    if len(wps) < 3:
        return None
    kappas: List[float] = []
    for pt in wps:
        x, y = float(pt[0]), float(pt[1])
        r2 = x * x + y * y
        if x < 1.0 or r2 < 9.0 or r2 > 121.0:  # 3 m .. 11 m lookahead chord
            continue
        kappas.append(2.0 * abs(y) / r2)
    if not kappas:
        return None
    kappa = float(np.median(kappas))
    if kappa < min_curvature:
        return None
    return max(float(min_speed_mps), math.sqrt(float(max_lat_accel) / kappa))


class LeadClosedLoopController:
    """Combines LEAD lateral PID, longitudinal regression, and optional stop-sign / creeping heuristics."""

    def __init__(
        self,
        enable_stop_sign: bool = False,
        enable_creeping: bool = False,
    ) -> None:
        self.lateral = LeadLateralPID()
        self.stop_sign = LeadStopSignPostProcessor() if enable_stop_sign else None
        self.force_move = LeadForceMovePostProcessor() if enable_creeping else None

    def reset_lateral(self) -> None:
        self.lateral.reset()

    def update_ego_motion(self, speed_mps: float, yaw_deg: float, sim_time: float) -> None:
        if self.stop_sign is not None:
            self.stop_sign.update_ego_motion(speed_mps, yaw_deg, sim_time)

    def ingest_plan_boxes(self, boxes: Sequence[Dict[str, Any]]) -> None:
        if self.stop_sign is not None:
            self.stop_sign.ingest_boxes(boxes)

    def step(
        self,
        waypoints_fwd_left: np.ndarray,
        target_speed_mps: float,
        speed_mps: float,
        latest_lidar_xyz: Optional[np.ndarray] = None,
    ) -> Tuple[float, float, float]:
        """Compute ``(steer, throttle, brake)`` matching LEAD ``ClosedLoopInference`` + ``SensorAgent``."""
        throttle, brake = lead_longitudinal_control(target_speed_mps, speed_mps)
        steer = self.lateral.step(waypoints_fwd_left, speed_mps)

        # Exact match to ClosedLoopInference.ensemble lines 259-265.
        if brake > 0.0:
            throttle = 0.0
            if speed_mps < 0.01:
                steer = 0.0

        if self.force_move is not None:
            throttle, brake = self.force_move.adjust(speed_mps, throttle, brake, latest_lidar_xyz)
        if self.stop_sign is not None:
            throttle, brake = self.stop_sign.adjust(speed_mps, throttle, brake)
            if brake > 0.0:
                throttle = 0.0
                if speed_mps < 0.01:
                    steer = 0.0

        return float(steer), float(throttle), float(brake)
