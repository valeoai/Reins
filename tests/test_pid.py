import pytest
import yaml
from pathlib import Path

from reins.pid import PIDController

CFG = yaml.safe_load((Path(__file__).resolve().parents[1] / "reins" / "config.yaml").read_text())


def _ctrl():
    return PIDController(CFG["pid"])


def test_straight_plan_accelerates_without_steering():
    steer, throttle, brake, meta = _ctrl().control([[3, 0], [6, 0], [9, 0], [12, 0]], 0.0, None, 0.5)
    assert meta["desired_speed"] == pytest.approx(6.0)
    assert steer == pytest.approx(0.0, abs=1e-9)
    assert throttle > 0.0 and brake == 0.0


@pytest.mark.parametrize("left, sign", [(-4.0, 1.0), (4.0, -1.0)])
def test_steer_sign(left, sign):
    # Plan bending to the ego's right (negative left) must steer right (positive CARLA steer).
    plan = [[3, 0.25 * left], [6, 0.5 * left], [9, 0.75 * left], [12, left]]
    steer, _t, _b, _m = _ctrl().control(plan, 5.0, None, 0.5)
    assert steer * sign > 0.0


def test_target_speed_overrides_spacing_and_brakes_when_fast():
    plan = [[1, 0], [2, 0], [3, 0]]
    _s, throttle, brake, meta = _ctrl().control(plan, 10.0, 3.0, 0.5)
    assert meta["desired_speed"] == pytest.approx(3.0)
    assert brake == 1.0 and throttle == 0.0


def test_zero_target_holds():
    _s, throttle, brake, _m = _ctrl().control([[1, 0], [2, 0]], 0.0, 0.0, 0.5)
    assert brake == 1.0 and throttle == 0.0


# --------------------------------------------------------------------------- aim point / lookahead
def _ctrl_with(**over):
    cfg = dict(CFG["pid"])
    cfg.update(over)
    return PIDController(cfg)


def _straight(spacing, length=30.0):
    return [[i * spacing, 0.0] for i in range(int(length / spacing) + 1)]


@pytest.mark.parametrize("spacing", [1.0, 2.0, 3.0, 5.0, 6.0, 7.5, 10.0, 15.0])
def test_interpolating_modes_ignore_waypoint_spacing(spacing):
    """The whole point of `adaptive`: the lookahead is an arc-length, so how densely the driver
    happened to space its waypoints cannot change where the controller aims."""
    c = _ctrl_with(steer_mode="adaptive")
    _s, _t, _b, meta = c.control(_straight(spacing), 5.0, 5.0, 0.5)
    assert meta["aim_fwd"] == pytest.approx(meta["lookahead"], abs=1e-6)


def test_fixed_mode_lookahead_is_the_spacing_not_aim_dist():
    """`fixed` snaps to a waypoint, so the driver's spacing sets the real lookahead. Pinned because
    the tuned gains assume this behaviour, and so a change to it cannot pass unnoticed."""
    c = _ctrl_with(steer_mode="fixed", aim_dist=7.0)
    ahead = lambda sp: c.control([[(i + 1) * sp, 0.0] for i in range(int(30 / sp))], 5.0, 5.0, 0.5)[3]["aim_fwd"]
    assert ahead(4.0) == pytest.approx(4.0)     # nominal 7 m, actually 4
    assert ahead(15.0) == pytest.approx(15.0)   # nominal 7 m, actually 15


def test_fixed_mode_can_aim_at_the_ego_itself():
    """_compute_control passes the plan from the waypoint nearest the ego, so on reaching one that
    point sits at ~0 m. At spacings where its midpoint is the nearest to aim_dist, `fixed` steers
    on a zero-length vector -- the degenerate case the interpolating modes remove."""
    c = _ctrl_with(steer_mode="fixed", aim_dist=7.0)
    assert c.control(_straight(7.5), 5.0, 5.0, 0.5)[3]["aim_fwd"] == pytest.approx(0.0)
    assert _ctrl_with(steer_mode="adaptive").control(_straight(7.5), 5.0, 5.0, 0.5)[3]["aim_fwd"] > 1.0


def test_adaptive_lookahead_grows_with_speed_and_is_clipped():
    c = _ctrl_with(steer_mode="adaptive")
    slow = c.control(_straight(2.0), 0.0, 5.0, 0.5)[3]["lookahead"]
    fast = c.control(_straight(2.0), 20.0, 5.0, 0.5)[3]["lookahead"]
    assert slow < fast
    assert slow >= CFG["pid"]["lookahead_min"] and fast <= CFG["pid"]["lookahead_max"]


def test_aim_falls_back_to_the_last_waypoint_when_the_plan_is_short():
    c = _ctrl_with(steer_mode="adaptive")
    meta = c.control([[1.0, 0.0], [2.0, 0.0]], 20.0, 5.0, 0.5)[3]
    assert meta["aim_fwd"] == pytest.approx(2.0)


def test_lead_longitudinal_is_memoryless_and_stops_hard():
    c = _ctrl_with(long_mode="lead")
    _s, throttle, brake, _m = c.control(_straight(3.0), 0.0, 6.0, 0.5)
    assert throttle == pytest.approx(1.0) and brake == 0.0   # crisp launch, no integral to build
    assert c.control(_straight(3.0), 5.0, 0.0, 0.5)[2] == 1.0  # ~zero target is a hard stop


def test_brake_zero_steer_drains_the_turn_integral():
    """Braking on a bending plan must not accumulate steer, or the first ticks after a red light
    launch with a pre-loaded wheel."""
    plan = [[3, -1.0], [6, -2.0], [9, -3.5], [12, -5.0]]
    c = _ctrl_with(brake_zero_steer=True)
    for _ in range(10):
        steer, _t, brake, _m = c.control(plan, 5.0, 0.0, 0.5)   # target 0 -> braking
    assert brake == 1.0 and steer == pytest.approx(0.0, abs=1e-9)


# ----------------------------------------------------------------------------- Privileged+ controller knobs
def _cfg(**over):
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "reins" / "config.yaml").read_text())["pid"]
    cfg.update(over)
    return cfg


def test_defaults_are_the_stock_controller():
    from reins.pid import PIDController
    c = PIDController(_cfg())
    assert c.gear(6.0, 6.0) is None                       # gear hold off by default
    _, brake, _ = c._longitudinal(6.7, 6.0)               # 12% over: stock brakes hard
    assert brake == 1.0


def test_gear_hold_only_at_cruise_when_enabled():
    from reins.pid import PIDController
    c = PIDController(_cfg(cruise_gear_hold=True))
    assert c.gear(6.0, 2.0) is None                       # launching: automatic gearbox
    assert c.gear(6.0, 5.6) == 2 and c.gear(9.0, 8.5) == 3 and c.gear(4.0, 4.0) is None
    assert c.gear(0.0, 0.0) is None                       # a stop request never holds a gear


def test_graded_braking_coasts_then_brakes_gently_but_stops_hard():
    from reins.pid import PIDController
    c = PIDController(_cfg(cruise_brake_ratio=1.25, cruise_brake=0.4))
    thr, brake, _ = c._longitudinal(6.9, 6.0)             # 15% over: coast
    assert brake == 0.0 and thr == 0.0
    _, brake, _ = c._longitudinal(8.0, 6.0)               # 33% over: gentle brake
    assert brake == 0.4
    _, brake, _ = c._longitudinal(5.0, 0.0)               # asked to stop: full brake
    assert brake == 1.0


def test_a_cruise_target_inside_the_hunting_band_moves_to_its_nearer_edge():
    from reins.pid import PIDController
    c = PIDController(_cfg(avoid_speed_band=[5.0, 6.7]))
    assert c.cruise_target(5.5) == pytest.approx(4.9) and c.cruise_target(6.2) == pytest.approx(6.8)
    assert c.cruise_target(4.0) == 4.0 and c.cruise_target(8.0) == 8.0
    assert PIDController(_cfg()).cruise_target(6.0) == 6.0           # off by default


@pytest.mark.parametrize("preset", ["stock_adaptive", "plus", "pursuit"])
def test_straight_road_passing_waypoints_never_swerves(preset):
    """Regression test for P0-1: passing a waypoint on a straight plan must interpolate strictly
    forward from the ego's projection and never create a backward segment that slams full lock."""
    if preset == "plus":
        c = _ctrl_with(steer_mode="adaptive", avoid_speed_band=[5.0, 6.7], launch_throttle=1.0,
                       cruise_brake_ratio=1.25, cruise_brake=0.4, speed_scale=0.5, speed_offset=2.0,
                       lookahead_min=2.0, lookahead_max=8.0)
    elif preset == "pursuit":
        c = _ctrl_with(steer_mode="pursuit")
    else:
        c = _ctrl_with(steer_mode="adaptive")

    # Simulate ego advancing straight along x through waypoints at [5, 10, 20, 40]
    world_wps = [[5.0, 0.0], [10.0, 0.0], [20.0, 0.0], [40.0, 0.0]]
    x = 0.0
    for _tick in range(150):
        # Include the passed waypoint behind ego (the exact P0-1 trigger when x is 5..7.5 or 10..15)
        ego_wps = [[wx - x, 0.0] for wx, _wy in world_wps]
        steer, _thr, _brk, meta = c.control(ego_wps, 4.0, 5.0, 0.5)
        assert abs(steer) < 1e-6, (preset, x, steer, meta)
        assert meta["aim_fwd"] > 0.0, (preset, x, meta)
        x += 0.25
        if x > 35.0:
            break


def test_rear_left_bearing_angle_steers_left_not_right():
    """Regression test for P1-1: aim point in rear-left quadrant (-0.5, +5.0) must steer LEFT (< 0)."""
    c = _ctrl_with(steer_mode="fixed", aim_dist=5.0)
    steer, _t, _b, meta = c.control([[-0.5, 5.0], [-1.0, 5.5]], 2.0, 3.0, 0.5)
    assert meta["angle"] < -1.0
    assert steer < 0.0


def test_cruise_target_never_exceeds_max_speed():
    c = _ctrl_with(avoid_speed_band=[5.0, 6.7], max_speed=6.75)
    assert c.cruise_target(6.2) == pytest.approx(6.75)
    _s, _t, _b, meta = c.control([[3, 0], [6, 0], [9, 0]], 5.0, 6.2, 0.5)
    assert meta["desired_speed"] <= 6.75 + 1e-9


def test_brake_zero_steer_ignores_gentle_cruise_brake():
    plan = [[3, -1.0], [6, -2.0], [9, -3.5], [12, -5.0]]
    c = _ctrl_with(brake_zero_steer=True, cruise_brake_ratio=1.25, cruise_brake=0.4)
    # 33% over target -> gentle cruise_brake=0.4 (NOT a stop): steering must stay active!
    steer, _t, brake, meta = c.control(plan, 8.0, 6.0, 0.5)
    assert brake == pytest.approx(0.4)
    assert abs(meta["angle"]) > 0.05 and steer > 0.0
    # Full stop brake -> steering error zeroed
    c2 = _ctrl_with(brake_zero_steer=True, cruise_brake_ratio=1.25, cruise_brake=0.4)
    steer2, _t2, brake2, meta2 = c2.control(plan, 5.0, 0.0, 0.5)
    assert brake2 == pytest.approx(1.0) and meta2["angle"] == 0.0 and steer2 == 0.0


def test_non_finite_inputs_raise():
    c = _ctrl()
    with pytest.raises(ValueError):
        c.control([[float("nan"), 0.0], [5.0, 0.0]], 2.0, 5.0, 0.5)
    with pytest.raises(ValueError):
        c.control([[3.0, 0.0], [6.0, 0.0]], float("inf"), 5.0, 0.5)
    with pytest.raises(ValueError):
        c.control([[3.0, 0.0], [6.0, 0.0]], 2.0, float("nan"), 0.5)
    with pytest.raises(ValueError):
        c.control([[3.0, 0.0], [6.0, 0.0]], 2.0, 5.0, 0.0)


def test_pursuit_lookahead_at_plan_start_not_biased_by_rear_axle():
    """Regression for BLOCKER 1: at plan start track_ego starts at (0,0), so rear = wps + [rear_axle, 0]
    starts ahead of the rear axle; actual lookahead distance must equal la (NOT la + rear_axle)."""
    c = _ctrl_with(steer_mode="pursuit")
    # Plan starts at ego (0, 0), advancing smoothly past rear_axle=1.389 m
    world_wps = [[0.0, 0.0], [5.0, 0.0], [10.0, 0.0], [20.0, 0.0]]
    for x in (0.0, 0.5, 1.0, 1.389, 2.0, 3.0):
        ego_wps = [[wx - x, 0.0] for wx, _wy in world_wps]
        steer, _t, _b, meta = c.control(ego_wps, 5.0, 5.0, 0.5)
        assert abs(steer) < 1e-9
        # aim returned in meta is in ego frame; from rear axle its x-coord is aim_fwd + rear_axle
        actual_ld = meta["aim_fwd"] + c.rear_axle
        assert actual_ld == pytest.approx(meta["lookahead"], abs=1e-6), (x, actual_ld, meta)


def test_direct_control_when_polyline_starts_ahead_of_origin():
    """Regression for BLOCKER 1: direct pid.control([[5,2],[10,2]], ...) must measure lookahead
    from origin (0,0) along the gap to pts[0] rather than clamping s_ego=0 at pts[0]."""
    import math
    wps = [[5.0, 2.0], [10.0, 2.0]]
    d0 = math.hypot(5.0, 2.0)

    # Adaptive mode: lookahead <= d0 interpolates along (0,0) -> (5,2)
    c_ad = _ctrl_with(steer_mode="adaptive")
    _s, _t, _b, meta = c_ad.control(wps, 2.0, 5.0, 0.5)
    la = meta["lookahead"]
    assert la < d0
    assert meta["aim_fwd"] == pytest.approx((la / d0) * 5.0, abs=1e-6)
    assert meta["aim_left"] == pytest.approx((la / d0) * 2.0, abs=1e-6)

    # Adaptive mode: lookahead > d0 subtracts d0 and continues along pts[0] -> pts[1]
    c_ad_far = _ctrl_with(steer_mode="adaptive", lookahead_min=7.0, lookahead_max=10.0, speed_offset=7.0)
    _s2, _t2, _b2, meta2 = c_ad_far.control(wps, 2.0, 5.0, 0.5)
    la2 = meta2["lookahead"]
    assert la2 > d0
    assert meta2["aim_fwd"] == pytest.approx(5.0 + (la2 - d0), abs=1e-6)
    assert meta2["aim_left"] == pytest.approx(2.0, abs=1e-6)

    # Pursuit mode: strong left steer (negative CARLA steer), not attenuated 4x by shifting aim to (10,2)
    c_pu = _ctrl_with(steer_mode="pursuit")
    steer_pu, _tp, _bp, meta_pu = c_pu.control(wps, 2.0, 5.0, 0.5)
    assert steer_pu < -0.25, (steer_pu, meta_pu)
    actual_ld = math.hypot(meta_pu["aim_fwd"] + c_pu.rear_axle, meta_pu["aim_left"])
    assert actual_ld == pytest.approx(meta_pu["lookahead"], abs=1e-6)


def test_lead_lookahead_ignores_behind_ego_waypoints():
    """Regression for BLOCKER 2: a passed waypoint behind ego (x <= 0) on a dead-straight road
    must NOT trigger the lead-mode curvature lookahead bonus."""
    c = _ctrl_with(steer_mode="lead", curvature_gain=5.0)
    fwd_straight = [[5.0, 0.0], [10.0, 0.0], [20.0, 0.0], [40.0, 0.0]]
    passed_straight = [[-0.1, 0.0], [4.9, 0.0], [9.9, 0.0], [19.9, 0.0], [39.9, 0.0]]
    all_behind = [[-1.0, 0.0], [-2.0, 0.0]]
    curved = [[5.0, 2.0], [10.0, 6.0], [15.0, 12.0]]

    la_fwd = c.control(fwd_straight, 5.0, 5.0, 0.5)[3]["lookahead"]
    la_passed = c.control(passed_straight, 5.0, 5.0, 0.5)[3]["lookahead"]
    la_behind = c.control(all_behind, 5.0, 5.0, 0.5)[3]["lookahead"]
    la_curved = c.control(curved, 5.0, 5.0, 0.5)[3]["lookahead"]

    assert la_passed == pytest.approx(la_fwd, abs=1e-9)
    assert la_behind == pytest.approx(la_fwd, abs=1e-9)
    assert la_curved > la_fwd
