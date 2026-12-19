"""Unit tests for LEAD-faithful closed-loop TFv6 control, route planner, and post-processors."""

from __future__ import annotations

import numpy as np
import pytest

from reins.tfv6_control import (
    LeadClosedLoopController,
    LeadForceMovePostProcessor,
    LeadLateralPID,
    LeadRoutePlanner,
    LeadStopSignPostProcessor,
    lead_longitudinal_control,
)


def test_lead_longitudinal_control_matches_thresholds():
    # Hard stop when target < 0.01
    assert lead_longitudinal_control(0.0, 5.0) == (0.0, 1.0)
    assert lead_longitudinal_control(0.005, 0.0) == (0.0, 1.0)
    # Hard brake when speed / target > 1.1 (or > 1.03127)
    assert lead_longitudinal_control(8.0, 9.0) == (0.0, 1.0)
    assert lead_longitudinal_control(10.0, 10.5) == (0.0, 1.0)
    # Full throttle when speed error > 1.89 km/h (~0.525 m/s)
    assert lead_longitudinal_control(10.0, 5.0) == (1.0, 0.0)
    # Smooth regression throttle near steady cruise
    th, br = lead_longitudinal_control(10.0, 9.8)
    assert br == 0.0
    assert 0.0 < th <= 1.0


def test_lead_lateral_pid_sign_and_window():
    pid = LeadLateralPID()
    # Waypoints curving to the ego's LEFT (positive left in Reins frame) -> negative CARLA steer.
    wps_left = np.array([[float(i + 1), 0.15 * (i + 1)] for i in range(10)], dtype=np.float64)
    steer_left = pid.step(wps_left, speed_mps=5.0)
    assert steer_left < 0.0

    pid.reset()
    # Symmetric waypoints curving RIGHT -> exact opposite steer.
    wps_right = np.array([[float(i + 1), -0.15 * (i + 1)] for i in range(10)], dtype=np.float64)
    steer_right = pid.step(wps_right, speed_mps=5.0)
    assert steer_right == pytest.approx(-steer_left, abs=1e-6)


def test_lead_route_planner_never_snaps_across_loop():
    """Looping route (like Town03 route 16): start passes near finish, must NOT jump to finish."""
    # Square loop: (0,0) -> (100,0) -> (100,100) -> (0,100) -> (2,2) [only 2.8m from start!]
    pts = np.array([
        [0.0, 0.0], [25.0, 0.0], [50.0, 0.0], [75.0, 0.0], [100.0, 0.0],
        [100.0, 50.0], [100.0, 100.0], [50.0, 100.0], [0.0, 100.0], [0.0, 50.0], [2.0, 2.0],
    ])
    opts = ["LANEFOLLOW"] * len(pts)
    opts[4] = "RIGHT"
    planner = LeadRoutePlanner(pts, opts)

    # At ego=(1, 1), only 1.4m from final vertex (2, 2), planner MUST stay at head_idx=0!
    planner.update((1.0, 1.0))
    assert planner.head_idx == 0
    tp_prev, tp_curr, tp_next, cmd, next_cmd = planner.select_target_points((1.0, 1.0), 0.0)
    assert tp_curr[0] == pytest.approx(24.0, abs=0.2)
    assert tp_next[0] == pytest.approx(49.0, abs=0.2)

    # Advance past (25, 0) within pop_distance=5.0 -> head_idx advances to 1.
    planner.update((23.0, 0.0))
    assert planner.head_idx == 1
    tp_prev, tp_curr, tp_next, cmd, next_cmd = planner.select_target_points((23.0, 0.0), 0.0)
    assert tp_curr[0] == pytest.approx(27.0, abs=0.2)


def test_lead_route_planner_adaptive_dense_and_skip_distant():
    # Dense vertices (6 m apart) near ego should switch to 4 m pop planner; distant >50 m next skipped.
    pts = np.array([[0.0, 0.0], [4.5, 0.0], [10.0, 0.0], [100.0, 0.0]])
    opts = ["LEFT", "LANEFOLLOW", "STRAIGHT", "LANEFOLLOW"]
    planner = LeadRoutePlanner(pts, opts)
    # At (0.0, 0.0), vertex 1 at (4.5, 0.0) is within 5.0 m (popped by main) but > 4.0 m (kept by dense).
    planner.update((0.0, 0.0))
    assert planner._main.head_idx == 1
    assert planner._dense.head_idx == 0
    tp_prev, tp_curr, tp_next, cmd, next_cmd = planner.select_target_points((0.0, 0.0), 0.0)
    # Main sees tp_prev=(4.5,0), tp_curr=(10,0), dist=5.5<10 and near ego -> switches to dense!
    assert tp_prev == [0.0, 0.0]
    assert tp_curr == [4.5, 0.0]
    assert tp_next == [10.0, 0.0]

    # When tp_next is > 50 m away, tp_next collapses to tp_curr.
    planner2 = LeadRoutePlanner(np.array([[0.0, 0.0], [20.0, 0.0], [90.0, 0.0]]), ["LANEFOLLOW"] * 3)
    planner2.update((0.0, 0.0))
    _, tp_curr, tp_next, _, _ = planner2.select_target_points((0.0, 0.0), 0.0)
    assert tp_curr == [20.0, 0.0]
    assert tp_next == [20.0, 0.0]


def test_stop_sign_post_processor_enforces_full_stop_then_clears():
    sp = LeadStopSignPostProcessor(dist_threshold=1.0, cool_down=10)
    sp.update_ego_motion(5.0, 0.0, 0.0)
    sp.ingest_boxes([{"class": "stop_sign", "fwd": 0.6, "left": 0.0, "length_m": 1.0, "width_m": 1.0}])

    # Moving inside trigger zone -> forces full stop
    th, br = sp.adjust(speed_mps=2.0, throttle=0.8, brake=0.0)
    assert th == 0.0 and br == 1.0

    # Once stopped (speed <= 0.01) -> clears stop sign & starts cooldown
    th, br = sp.adjust(speed_mps=0.0, throttle=0.5, brake=0.0)
    assert th == 0.5 and br == 0.0
    assert sp._stop_xy is None
    assert sp._clear_cd == 10


def test_force_move_post_processor_creeps_unless_blocked():
    fm = LeadForceMovePostProcessor(stuck_threshold=2, move_duration=3, stuck_throttle=0.4)
    # 3 ticks stopped -> triggers force_move on tick 3
    for _ in range(2):
        assert fm.adjust(0.0, 0.0, 1.0) == (0.0, 1.0)
    # Clear LiDAR -> creeps forward
    clear_lidar = np.array([[10.0, 0.0, 1.0]], dtype=np.float32)
    th, br = fm.adjust(0.0, 0.0, 1.0, latest_lidar_xyz=clear_lidar)
    assert th == pytest.approx(0.4) and br == 0.0
    # Obstacle inside front safety box -> emergency stop overrides creep
    blocked_lidar = np.array([[3.5, 0.0, 1.0]], dtype=np.float32)
    th, br = fm.adjust(0.0, 0.0, 1.0, latest_lidar_xyz=blocked_lidar)
    assert th == 0.0 and br == 1.0


def test_closed_loop_controller_zeroes_steer_when_stopped_and_braking():
    ctrl = LeadClosedLoopController(enable_stop_sign=True, enable_creeping=False)
    wps = np.array([[float(i + 1), 0.3 * (i + 1)] for i in range(10)], dtype=np.float64)
    steer, th, br = ctrl.step(wps, target_speed_mps=0.0, speed_mps=0.0)
    assert steer == 0.0 and th == 0.0 and br == 1.0
