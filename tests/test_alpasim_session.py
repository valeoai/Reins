"""The AlpaSim bridge's geometry: no AlpaSim, NRE or CARLA needed."""

import math

import numpy as np
import pytest

from reins import alpasim_session as al


def test_speed_profile_reaches_the_target_within_the_limits():
    s = al.speed_profile(10.0, 10.0)
    assert s[-1] == pytest.approx(10.0 * al.HORIZON * al.STEP_S)
    stop = al.speed_profile(12.0, 0.0)
    shortest = 12.0 ** 2 / (2 * al.BRAKE_MPS2)
    assert shortest < stop[-1] < shortest + 6.0              # the build-up costs a little distance
    assert (np.diff(stop) >= 0).all() and stop[-1] - stop[-2] < 1e-6


def test_braking_builds_up_from_what_the_car_is_doing():
    v = lambda a0: np.diff(np.concatenate([[0.0], al.speed_profile(14.5, 8.0, a0)])) / al.STEP_S  # noqa: E731
    cold, braking = v(0.0), v(-5.0)
    assert 14.5 - cold[0] < 0.2 and braking[0] < cold[0]
    decel = -np.diff(cold) / al.STEP_S
    assert decel.max() <= al.BRAKE_MPS2 + 0.1
    assert np.diff(decel[:5]).max() <= al.JERK_MPS3 * al.STEP_S + 1e-6       # no jump when it starts
    assert np.abs(np.diff(decel)).max() < 2.5                                # nor much of one when it ends
    assert cold[-1] == pytest.approx(8.0, abs=0.05)


def test_poses_follow_a_left_plan_and_continue_past_its_end():
    path = np.array([[0.0, 0.0], [5.0, 0.2], [10.0, 1.0], [15.0, 2.5]])
    p = al.poses_along(path, np.array([0.5, 10.0, 15.3, 40.0]), 5.0)
    assert abs(p[0, 2]) < 0.05
    assert p[2, :2] == pytest.approx([15.0, 2.5], abs=0.2)
    assert p[3, 0] > 30 and p[3, 1] > 5 and p[3, 2] > 0.2


def test_poses_ignore_the_driven_part_of_a_plan():
    path = np.array([[-10.0, 0.0], [-6.0, 0.0], [-2.0, 0.0], [2.0, 0.0], [6.0, 0.0]])
    p = al.poses_along(path, np.linspace(0.5, 10, 20), 5.0)
    assert (np.diff(p[:, 0]) > 0).all() and np.abs(p[:, 1]).max() < 1e-6


def _drive(plan, speed, steps, offset=0.0):
    """Closed loop: the car moves exactly along the poses it is given, re-planned every step."""
    x, y, yaw, out = 0.0, offset, 0.0, []
    for _ in range(steps):
        c, s = math.cos(yaw), math.sin(yaw)
        rel = plan - [x, y]
        ego = np.column_stack([rel[:, 0] * c + rel[:, 1] * s, -rel[:, 0] * s + rel[:, 1] * c])
        p = al.poses_along(ego, al.speed_profile(speed, speed), speed)[0]
        x, y, yaw = x + p[0] * c - p[1] * s, y + p[0] * s + p[1] * c, yaw + p[2]
        out.append((x, y, yaw))
    return np.asarray(out)


@pytest.mark.parametrize("offset", [0.0, 0.3, -0.6])
def test_no_swerve_at_motorway_speed(offset):
    plan = np.array([[0, 0], [3, 0], [6, -0.05], [9, -0.05], [12, -0.1], [15, -0.1], [20, -0.15], [25, -0.2], [40, -0.3], [66, -0.4], [90, -0.4]], float)
    out = _drive(plan, 22.0, 35, offset)
    lateral = np.abs(np.diff(np.unwrap(out[:, 2]))) / al.STEP_S * 22.0
    assert lateral.max() < 5.0                               # it was 50 m/s2
    assert abs(out[-1, 1] - -0.4) < 0.15                     # and it does come back to the plan


def test_a_tight_slow_turn_is_followed():
    a = np.radians(np.arange(0, 91, 10))
    plan = np.vstack([np.column_stack([7 * np.sin(a), 7 * np.cos(a) - 7]), [[7, -12], [7, -20]]])      # 7 m radius, right
    out = _drive(plan, 3.0, 55)
    on_arc = out[(out[:, 1] > -7)]
    assert np.abs(np.hypot(on_arc[:, 0], on_arc[:, 1] + 7) - 7).max() < 0.25
    assert abs(out[-1, 0] - 7) < 0.2 and math.degrees(out[-1, 2]) == pytest.approx(-90, abs=3)


def test_to_rig_moves_the_rear_axle_not_the_centre():
    d = 1.4
    poses = np.array([[0.0, 0.0, 0.0], [8.0, 3.0, math.pi / 2]])
    rig = al.to_rig(poses, d)
    assert rig[0] == pytest.approx([0, 0, 0])
    # the centre, recovered from the rig pose in the CURRENT RIG frame, is the asked one shifted by d
    centre = rig[1, :2] + d * np.array([math.cos(rig[1, 2]), math.sin(rig[1, 2])])
    assert centre == pytest.approx([8.0 + d, 3.0])


def test_raw_control_steers_right_for_positive_steer_and_brakes_to_a_stop():
    assert al.raw_poses(8.0, 0.3, 0.0, 0.0)[-1, 1] < -1.0
    assert np.ptp(al.raw_poses(5.0, 0.0, 0.0, 1.0)[-5:, 0]) == pytest.approx(0.0)


def test_camera_rays_point_where_the_mount_says():
    views = al.RigViews.__new__(al.RigViews)
    cam = {"width": 384, "height": 384, "fov": 60, "yaw": -57.5}          # CARLA: negative = left
    r = views._rays(cam).reshape(384, 384, 3)
    c = r[192, 192]
    assert math.degrees(math.atan2(c[1], c[0])) == pytest.approx(57.5, abs=0.2)
    left, right = r[192, 0], r[192, -1]
    assert math.atan2(left[1], left[0]) > math.atan2(right[1], right[0])
    assert r[0, 192, 2] > 0 > r[-1, 192, 2]


def test_route_is_never_made_up_between_the_car_and_the_first_announced_point():
    sent = np.array([[40.0, 0.0], [44.0, 0.0], [48.0, 1.0], [52.0, 2.0], [56.0, 3.0]])
    known = al.merge_route(np.zeros((0, 2)), sent)
    ahead = al.route_ahead(known, np.zeros(2))
    assert ahead[0].tolist() == [40.0, 0.0]


def test_earlier_route_sections_are_remembered_until_passed():
    a = np.array([[40.0 + 4 * i, 0.0] for i in range(10)])
    b = a + [8.0, 0.0]
    known = al.merge_route(al.merge_route(np.zeros((0, 2)), a), b)
    assert known[0, 0] == 40.0 and known[-1, 0] == b[-1, 0] and (np.diff(known[:, 0]) > 0).all()
    assert al.route_ahead(known, np.array([50.0, 0.5]))[0, 0] == 52.0


def test_a_finished_route_is_empty_and_nothing_sent_keeps_what_was_known():
    a = np.array([[40.0, 0.0], [44.0, 0.0], [48.0, 0.0]])
    known = al.merge_route(a, np.zeros((0, 2)))
    assert len(known) == 3
    assert len(al.route_ahead(known, np.array([49.0, 0.0]))) == 0


def test_speed_profile_edge_cases_and_short_plan_speed():
    s = al.speed_profile(10.0, 10.0, a0=-2.0)
    v = np.diff(np.concatenate([[0.0], s])) / al.STEP_S
    assert abs(v[0] - 10.0) <= 2.0 * al.STEP_S + 1e-6       # respects jerk instead of snapping a=0
    assert (al.speed_profile(0.0, -3.0) == 0.0).all()
    assert al.plan_speed(np.array([[1.0, 0.0]]), None, 0.5) == 0.0


def test_recorder_handles_missing_exact_timestamp():
    class Msg:
        def __init__(self, data):
            self._data = data

        def SerializeToString(self):
            return self._data

    rec = al.Recorder()
    rec._start(Msg(b"start"))
    rec._add(rec.images, 1_000_000, Msg(b"img0"))
    rec._add(rec.images, 2_000_000, Msg(b"img1"))
    rec._add(rec.ego, 2_000_500, Msg(b"ego0"))
    # image_time_us slightly after the last FRONT frame (e.g. from another camera)
    got = rec.scene_input(2_000_400, 2_000_500, 1.4)
    assert len(got["images"]) == 2 and len(got["egomotion"]) == 1
    with pytest.raises(RuntimeError, match="no front camera frame"):
        al.Recorder().scene_input(1_000_000, 1_000_000, 1.4)


def test_alpasim_helpers_handle_missing_data(tmp_path):
    import importlib.util
    import json
    import shutil
    import subprocess
    import sys
    from reins import run
    lib = tmp_path / "lib"
    shutil.copytree(run.LIBRARY, lib, ignore=shutil.ignore_patterns("__pycache__"))
    run.install_alpasim_library(lib)
    sys.path.insert(0, str(tmp_path))
    try:
        import lib.lights as lights
        import lib.scene as scene
        assert lights.sheet(str(tmp_path), [{"cam": "CAM_TELE", "bbox": [0, 0, 10, 10], "state": "red", "fwd": 5.0}]) is None
        s = {"labels": np.zeros((10, 10), dtype=np.uint8), "classes": ["road", "centerline"],
             "fwd_min": 0.0, "left_min": -5.0, "px_per_m": 1.0}
        assert scene.centrelines(s, fwd_from=50.0, fwd_to=60.0)["n_lines"] == 0
    finally:
        sys.path.remove(str(tmp_path))
        for m in [k for k in sys.modules if k == "lib" or k.startswith("lib.")]:
            sys.modules.pop(m, None)
    bad = tmp_path / "s_bad"
    bad.mkdir()
    (bad / "result.json").write_text(json.dumps({"status": "failed: boom", "metrics": None, "timing": None}))
    good = tmp_path / "s_ok"
    good.mkdir()
    (good / "result.json").write_text(json.dumps({"status": "completed", "metrics": {"alpasim_score": 1.0}, "timing": {}}))
    p = subprocess.run([sys.executable, "tools/alpasim_cost.py", str(bad), str(good)], capture_output=True, text=True, check=True)
    assert "summary: 1/2 completed, mean score 1.000 (1 scored)" in p.stdout
