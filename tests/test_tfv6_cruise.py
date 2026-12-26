"""Unit tests for sensors-only TransFuser v6 guarded cruise (`tfv6_cruise`)."""
from __future__ import annotations

import numpy as np
import pytest

from reins import adapters, mcp_server, prompt, run, tfv6_guard, tfv6_sensors


def _base_plan(**overrides):
    base = {
        "ok": True,
        "waypoints": [[2.0, 0.0], [5.0, 0.0], [10.0, 0.0]],
        "target_speed_mps": 6.0,
        "brake_prob": 0.01,
        "speed_entropy": 0.2,
        "member_speeds_mps": [6.0, 6.1, 5.9],
        "speed_std_mps": 0.08,
        "speed_spread_mps": 0.2,
        "route_spread_m": 0.15,
        "boxes": [],
        "bev_hazards": {
            "red_light_fwd_m": None,
            "red_light_cells": 0,
            "stop_sign_fwd_m": None,
            "stop_sign_cells": 0,
            "green_light_fwd_m": 20.0,
            "green_light_cells": 12,
        },
    }
    base.update(overrides)
    return base


def test_select_target_points_sparse_and_skip_distant():
    # Straight route along +x (yaw = 0 -> +fwd = +x, +left = -y in CARLA world).
    route = np.array([[0.0, 0.0], [30.0, 0.0], [90.0, 0.0]], dtype=np.float64)
    opts = ["LANEFOLLOW", "LEFT", "LANEFOLLOW"]
    cum = np.array([0.0, 30.0, 90.0], dtype=np.float64)

    tp_prev, tp_curr, tp_next, cmd, next_cmd = tfv6_guard.select_target_points(
        route, opts, cum, route_s=10.0, ego_xy=(10.0, 0.0), ego_yaw_deg=0.0,
    )
    assert tp_prev == [-10.0, 0.0]
    assert tp_curr == [20.0, 0.0]
    # Next vertex is 80 m away (> 50 m threshold) -> clamped to tp_curr.
    assert tp_next == [20.0, 0.0]
    assert cmd == "LANEFOLLOW"
    assert next_cmd == "LEFT"

    # Once within 5 m of vertex 1 (x=27), pop to vertex 2.
    tp_prev, tp_curr, tp_next, cmd, next_cmd = tfv6_guard.select_target_points(
        route, opts, cum, route_s=27.0, ego_xy=(27.0, 0.0), ego_yaw_deg=0.0,
    )
    assert tp_prev == [3.0, 0.0]
    assert tp_curr == [63.0, 0.0]
    assert cmd == "LEFT"
    assert next_cmd == "LANEFOLLOW"


def test_next_maneuver_ahead_ignores_passed_and_lanefollow():
    opts = ["LEFT", "LANEFOLLOW", "VOID", "RIGHT", "LANEFOLLOW"]
    cum = np.array([0.0, 5.0, 10.0, 20.0, 50.0], dtype=np.float64)

    # At route_s=0: vertex 0 is at ahead=0 (< min_dist 2.0), so skipped; vertex 3 is RIGHT at 20 m.
    m = tfv6_guard.next_maneuver_ahead(opts, cum, route_s=0.0, route_idx=0, max_dist_m=22.0)
    assert m == {"command": "RIGHT", "distance_m": 20.0}

    # With tighter max_dist_m=15.0, RIGHT at 20 m does not trigger yet.
    assert tfv6_guard.next_maneuver_ahead(opts, cum, route_s=0.0, route_idx=0, max_dist_m=15.0) is None


def test_evaluate_guards_clear_road():
    # Moving car ahead, parked car in adjacent lane, degenerate zero-size boxes, and high-speed
    # open-road bin spread ([15, 16, 19] m/s) must NOT trigger.
    plan = _base_plan(
        speed_std_mps=1.91,
        member_speeds_mps=[15.2, 16.0, 19.6],
        boxes=[
            {"class": "vehicle", "fwd": 10.0, "left": 0.2, "length_m": 4.5, "width_m": 2.0, "speed_mps": 5.5},
            {"class": "parking", "fwd": 8.0, "left": -2.8, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0},
            {"class": "walker", "fwd": 5.0, "left": 0.0, "length_m": 0.0, "width_m": 0.0, "speed_mps": 0.0},
        ],
    )
    trig, detail = tfv6_guard.evaluate_guards(
        plan, speed_mps=6.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=tfv6_guard.DEFAULT_GUARD_CFG,
    )
    assert trig is None and detail == ""


def test_evaluate_guards_all_triggers():
    cfg = dict(tfv6_guard.DEFAULT_GUARD_CFG)

    # 1a. Pedestrian ahead
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(boxes=[{"class": "walker", "fwd": 12.0, "left": 1.5, "speed_mps": 1.0}]),
        speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "hazard_ahead"

    # 1b. Emergency vehicle even behind ego
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(boxes=[{"class": "special", "fwd": -20.0, "left": 0.5, "speed_mps": 8.0}]),
        speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "hazard_ahead"

    # 1c. Stopped lane-blocking vehicle directly ahead
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(boxes=[{"class": "vehicle", "fwd": 10.0, "left": 0.3, "speed_mps": 0.1}]),
        speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "hazard_ahead"

    # 2a. Red light in BEV
    p_red = _base_plan()
    p_red["bev_hazards"]["red_light_fwd_m"] = 19.5
    p_red["bev_hazards"]["red_light_cells"] = 8
    trig, _ = tfv6_guard.evaluate_guards(
        p_red, speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "signal_ahead"

    # Respects wake_on_signal=False
    trig, _ = tfv6_guard.evaluate_guards(
        p_red, speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None,
        cfg={**cfg, "wake_on_signal": False},
    )
    assert trig is None

    # 2b. Stop sign box
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(boxes=[{"class": "stop_sign", "fwd": 16.0, "left": -3.0, "speed_mps": 0.0}]),
        speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "signal_ahead"

    # 3a. Epistemic speed std
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(speed_std_mps=2.1, member_speeds_mps=[0.0, 5.0, 4.5]),
        speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "ensemble_uncertain"

    # 3b. Epistemic route spread
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(route_spread_m=1.8),
        speed_mps=5.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "ensemble_uncertain"

    # 4. Upcoming maneuver
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(), speed_mps=5.0, cruise_stall_ticks=0,
        nav_maneuver={"command": "LEFT", "distance_m": 18.0}, cfg=cfg,
    )
    assert trig == "maneuver_ahead"

    # 5. Stalled
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(), speed_mps=0.05, cruise_stall_ticks=40, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "stalled"


def test_evaluate_wait_guards():
    # Red light still present -> keep waiting.
    p_red = _base_plan(target_speed_mps=0.0, brake_prob=0.95)
    p_red["bev_hazards"]["red_light_fwd_m"] = 9.0
    p_red["bev_hazards"]["red_light_cells"] = 12
    p_red["bev_hazards"]["green_light_fwd_m"] = None
    assert tfv6_guard.evaluate_wait_guards(p_red)[0] is None

    # Red light clears + BEV green light appears -> wake with signal_green.
    p_green = _base_plan(target_speed_mps=0.0, brake_prob=0.6)
    p_green["bev_hazards"]["red_light_fwd_m"] = None
    p_green["bev_hazards"]["green_light_fwd_m"] = 9.0
    p_green["bev_hazards"]["green_light_cells"] = 10
    assert tfv6_guard.evaluate_wait_guards(p_green)[0] == "signal_green"

    # No red light and TFv6 ready to launch (even if green occluded by fog) -> wake with signal_green.
    p_go = _base_plan(target_speed_mps=4.5, brake_prob=0.05)
    p_go["bev_hazards"]["red_light_fwd_m"] = None
    p_go["bev_hazards"]["green_light_fwd_m"] = None
    assert tfv6_guard.evaluate_wait_guards(p_go)[0] == "signal_green"

    # Emergency vehicle appears while red -> wake immediately with hazard_ahead.
    p_emg = _base_plan(
        target_speed_mps=0.0, brake_prob=0.95,
        boxes=[{"class": "special", "fwd": -15.0, "left": 0.2, "length_m": 5.0, "width_m": 2.0}],
    )
    p_emg["bev_hazards"]["red_light_fwd_m"] = 9.0
    assert tfv6_guard.evaluate_wait_guards(p_emg)[0] == "hazard_ahead"


def test_mcp_and_prompt_and_cli_integration():
    assert "tfv6_cruise" in mcp_server.ADVANCING_COMMANDS
    gem = adapters.get("gemini")
    p_off = prompt.build(gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True, guarded_cruise=False)
    p_on = prompt.build(gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True, guarded_cruise=True)
    assert "tfv6_cruise" not in p_off
    assert "tfv6_cruise" in p_on

    s_on = prompt.build_stateless_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True,
    )
    c_on = prompt.build_stateless_continuation_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True,
    )
    assert "tfv6_cruise" in s_on
    assert "tfv6_cruise" in c_on

    # --guarded-cruise without --config bev must fail fast.
    with pytest.raises(SystemExit, match="requires --config bev"):
        run.main(["25378", "--agent", "gemini", "--config", "cam", "--guarded-cruise"])

    # Exception guard mode prompt wiring.
    p_exc = prompt.build_stateless_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True, guard_mode="exception",
    )
    assert "Exception Fallback" in p_exc
    assert "Do NOT cap `max_speed`" in p_exc
    c_exc = prompt.build_stateless_continuation_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True, guard_mode="exception",
    )
    assert "Exception-Only Autopilot" in c_exc


def test_exception_guard_mode():
    cfg = dict(tfv6_guard.EXCEPTION_GUARD_CFG)

    # Routine red light, stop sign, walker, stopped car, and upcoming maneuver do NOT wake in exception mode.
    p_busy = _base_plan(boxes=[
        {"class": "walker", "fwd": 10.0, "left": 1.0, "length_m": 0.6, "width_m": 0.6, "speed_mps": 1.0},
        {"class": "vehicle", "fwd": 8.0, "left": 0.1, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0},
        {"class": "stop_sign", "fwd": 12.0, "left": -3.0, "length_m": 0.5, "width_m": 0.5, "speed_mps": 0.0},
    ])
    p_busy["bev_hazards"]["red_light_fwd_m"] = 10.0
    p_busy["bev_hazards"]["red_light_cells"] = 20
    trig, _ = tfv6_guard.evaluate_guards(
        p_busy, speed_mps=4.0, cruise_stall_ticks=0,
        nav_maneuver={"command": "LEFT", "distance_m": 15.0}, cfg=cfg,
    )
    assert trig is None

    # Stopped at a red light for 60 ticks does NOT trigger stall (uses stall_ticks_red=600).
    trig, _ = tfv6_guard.evaluate_guards(
        p_busy, speed_mps=0.0, cruise_stall_ticks=60, nav_maneuver=None, cfg=cfg,
    )
    assert trig is None
    # Stuck at a red light for 600 ticks DOES trigger stall.
    trig, detail = tfv6_guard.evaluate_guards(
        p_busy, speed_mps=0.0, cruise_stall_ticks=600, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "stalled" and "red light" in detail

    # Stopped with NO red light for 60 ticks DOES trigger stall (deadlock/lane blocker).
    trig, detail = tfv6_guard.evaluate_guards(
        _base_plan(), speed_mps=0.0, cruise_stall_ticks=60, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "stalled" and "red light" not in detail

    # Emergency (`special`) vehicle still wakes immediately even when wake_on_hazard=False.
    trig, detail = tfv6_guard.evaluate_guards(
        _base_plan(boxes=[{"class": "special", "fwd": -32.0, "left": 0.5, "length_m": 5.5, "width_m": 2.2}]),
        speed_mps=8.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "hazard_ahead" and "special" in detail

    # Ensemble epistemic disagreement still wakes immediately.
    trig, _ = tfv6_guard.evaluate_guards(
        _base_plan(speed_std_mps=2.5, member_speeds_mps=[0.0, 5.0, 5.2]),
        speed_mps=6.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "ensemble_uncertain"


def test_lidar_radar_transforms_and_buffer():
    # Sensor counts strictly within Bench2Drive & LB2 SENSORS limits (<=8 RGB, <=2 LiDAR, <=4 Radar).
    assert len(tfv6_sensors.TFV6_3CAMERAS) == 3
    assert len(tfv6_sensors.TFV6_LIDAR_SPECS) == 2
    assert len(tfv6_sensors.TFV6_RADAR_SPECS) == 4

    # Check align_lidar translation + 90 deg clockwise rotation (pole at [10, 0] -> [0, -10]).
    pts = np.array([[10.0, 0.0, 0.0]], dtype=np.float32)
    shifted = tfv6_sensors.align_lidar(pts, [2.0, 0.0, 0.0], 0.0)
    assert np.allclose(shifted, [[8.0, 0.0, 0.0]], atol=1e-4)
    rot90 = tfv6_sensors.align_lidar(pts, [0.0, 0.0, 0.0], np.pi / 2.0)
    assert np.allclose(rot90, [[0.0, -10.0, 0.0]], atol=1e-4)

    # Check LidarRadarBuffer temporal accumulation and radar tensor shape (300, 5).
    buf = tfv6_sensors.LidarRadarBuffer(stack_size=5)
    # lidar1 yaw=-90 -> sensor point (0, 10, 0) maps to ego (+10, 0, 1.25); pick (3, 10, 0) so |y|>1.06
    l1 = np.array([[3.0, 10.0, 0.0, 1.0], [-4.0, 12.0, 0.5, 1.0]], dtype=np.float32)
    r1 = np.array([[10.0, 0.0, 0.0, 5.0]], dtype=np.float32)  # depth=10, alt=0, az=0, vel=5
    buf.push(l1, None, [r1, None, None, None], speed_mps=10.0, yaw_deg=0.0, sim_time=0.0)
    buf.push(l1, None, [r1, None, None, None], speed_mps=10.0, yaw_deg=0.0, sim_time=0.05)
    cloud, rad = buf.accumulated()
    assert cloud.ndim == 2 and cloud.shape[1] == 3 and len(cloud) > 0
    assert rad.shape == (300, 5) and rad.dtype == np.float32
    assert rad[0, 3] == pytest.approx(5.0) and rad[0, 4] == 0.0
    # Base64 round-trip
    dec = tfv6_sensors.decode_npy_b64(tfv6_sensors.encode_npy_b64(cloud))
    assert np.array_equal(dec, cloud)
