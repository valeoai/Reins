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


def test_short_plan_at_speed_still_steers_and_preserves_endpoint():
    # At 20 m/s, thinning step is 6.0 m; all waypoints here are within 6 m of origin.
    path = np.array([[0.0, 0.0], [3.0, 0.5], [5.5, 1.2]])
    s = np.array([1.0, 3.0, 5.5, 10.0])
    p = al.poses_along(path, s, speed=20.0)
    assert p[-1, 1] > 1.0
    assert p[-1, 2] > 0.15


@pytest.mark.parametrize("y_err", [0.05, 0.10])
def test_motorway_stub_final_waypoint_does_not_swerve(y_err):
    # At 22 m/s (min_step = 6.6 m), a final waypoint 0.4 m past the last thinned knot with 5-10 cm
    # lateral rounding must NOT create a tiny stub segment causing 21-33 m/s^2 lateral jerk.
    path = np.array([[0.0, 0.0], [7.0, 0.0], [14.0, 0.0], [21.0, 0.0], [28.0, 0.0], [28.4, y_err]])
    s = al.speed_profile(22.0, 22.0)
    p = al.poses_along(path, s, speed=22.0)
    lateral_accel = np.abs(np.diff(np.unwrap(p[:, 2]))) / al.STEP_S * 22.0
    assert lateral_accel.max() < 2.0
    assert np.abs(np.degrees(p[:, 2])).max() < 2.0
    assert abs(p[-1, 1]) < 1.5
    # Endpoint is still preserved cleanly via replacement (at s ~ 28.4 m, y is near y_err).
    at_end = al.poses_along(path, np.array([28.4]), speed=22.0)[0]
    assert at_end[1] == pytest.approx(y_err, abs=0.02)


def test_inside_curve_poses_along_does_not_clamp_tail_to_stop():
    # Tight left curve with ego offset to the inside (left) so rejoined curve arc length < fine.
    a = np.radians(np.arange(0, 91, 10))
    plan = np.column_stack([10.0 * np.sin(a), 10.0 - 10.0 * np.cos(a)])
    # Shift plan down by 2.0 m so ego at (0, 0) is 2.0 m to the inside (left) of the curve.
    plan_ego = plan - np.array([0.0, 2.0])
    s = al.speed_profile(8.0, 8.0)
    p = al.poses_along(plan_ego, s, speed=8.0)
    step_dist = np.hypot(np.diff(p[:, 0]), np.diff(p[:, 1]))
    assert step_dist[-1] > 0.5                               # must keep moving, not clamp to xy[-1]


def test_raw_poses_clips_controls_and_rejects_non_finite():
    # Negative throttle must act as 0 (not brake); negative brake must act as 0 (not accelerate).
    neg_throttle = al.raw_poses(10.0, 0.0, -1.0, 0.0)
    zero_ctrl = al.raw_poses(10.0, 0.0, 0.0, 0.0)
    assert neg_throttle == pytest.approx(zero_ctrl)

    neg_brake = al.raw_poses(0.0, 0.0, 0.0, -1.0)
    assert neg_brake[:, 0] == pytest.approx(0.0)

    # Steer > 1 must clip to 1.0 instead of wrapping tan(>90 deg) and flipping sign.
    clipped_right = al.raw_poses(8.0, 2.6, 0.0, 0.0)
    max_right = al.raw_poses(8.0, 1.0, 0.0, 0.0)
    assert clipped_right == pytest.approx(max_right)
    assert clipped_right[-1, 1] < 0.0

    for bad in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            al.raw_poses(bad, 0.0, 0.0, 0.0)
        with pytest.raises(ValueError):
            al.raw_poses(5.0, bad, 0.0, 0.0)
        with pytest.raises(ValueError):
            al.speed_profile(5.0, bad)
        with pytest.raises(ValueError):
            al.speed_profile(5.0, 5.0, a0=bad)
        with pytest.raises(ValueError):
            al.poses_along(np.array([[0.0, 0.0], [5.0, bad]]), np.array([1.0, 2.0]), 5.0)


def test_merge_route_handles_u_turn_without_snapping_to_outbound():
    outbound = np.array([[40.0 + 4 * i, 0.0] for i in range(10)])          # east along y=0 (x=40..76)
    apex = np.array([[80.0, 1.5], [80.0, 3.0]])
    ret = np.array([[76.0 - 4 * i, 4.0] for i in range(4)])                # west along y=4 (x=76..64)
    known = np.vstack([outbound, apex, ret])
    # Next section continues west along y=4, 4 m from both outbound [60,0] and return [64,4]
    sent = np.array([[60.0 - 4 * i, 4.0] for i in range(5)])               # x=60..44, y=4
    merged = al.merge_route(known, sent)
    # Must preserve the U-turn apex and return leg rather than truncating at outbound x=60
    assert len(merged) >= len(known) + len(sent) - 2
    assert any(p[0] == 80.0 for p in merged)
    assert merged[-1].tolist() == [44.0, 4.0]


def test_route_ahead_clears_single_point_once_passed():
    pt = np.array([[10.0, 0.0]])
    assert len(al.route_ahead(pt, np.array([0.0, 0.0]), ego_yaw_deg=0.0)) == 1
    assert len(al.route_ahead(pt, np.array([12.0, 0.0]), ego_yaw_deg=0.0)) == 0
    assert len(al.route_ahead(pt, np.array([10.0, 0.0]))) == 0


def test_recorder_install_is_idempotent_and_restores():
    class FakeDriver:
        calls = 0

        def start_session(self, req, ctx):
            self.calls += 1
            return "started"

        def submit_image_observation(self, req, ctx):
            return "img"

        def submit_egomotion_observation(self, req, ctx):
            return "ego"

    orig_start = FakeDriver.start_session
    rec = al.Recorder()
    rec.install(FakeDriver)
    wrapped = FakeDriver.start_session
    rec.install(FakeDriver)                                  # second install is a no-op
    assert FakeDriver.start_session is wrapped
    rec.uninstall(FakeDriver)
    assert FakeDriver.start_session is orig_start


def test_rig_views_zero_coverage_and_corrupt_jpeg_return_black():
    views = al.RigViews.__new__(al.RigViews)
    views.cams = [{"id": "CAM_BACK", "width": 32, "height": 24}]
    views.shapes = {"CAM_BACK": (24, 32)}
    views.maps = {"CAM_BACK": []}
    out = views.view("CAM_BACK", {})
    assert out.shape == (24, 32, 3) and out.dtype == np.uint8 and not out.any()
    assert al.decode_bgr(b"") is None
    assert al.decode_bgr(b"not-a-jpeg") is None


def test_alpasim_sub_tick_prevents_finishing_before_env_step():
    import threading

    al.install_stubs()
    Agent = al.make_agent_class()
    a = Agent()
    a._collisions = []
    if not hasattr(a, "_collisions_lock"):
        a._collisions_lock = threading.Lock()
    a._advance = {"kind": "ticks", "ticks": 1, "n": 1, "stop_on_collision": False}
    a.alpasim_sub = 1
    assert a._advance_reason() is None
    a.alpasim_sub = 0
    assert a._advance_reason() == "ticks"


def test_main_teardown_records_empty_metrics_ignores_sigterm_and_closes_env(tmp_path, monkeypatch):
    import json
    import signal
    import subprocess
    import sys
    import types

    events = []
    term_during_close = []

    class FakeEnv:
        def __init__(self, cfg):
            events.append("env_init")

        def reset(self, options=None):
            events.append("env_reset")
            raise RuntimeError("NRE OOM crash")

        def close(self):
            term_during_close.append(signal.getsignal(signal.SIGTERM))
            events.append("env_close")

    class FakeDriver:
        def start_session(self, r, c): pass
        def submit_image_observation(self, r, c): pass
        def submit_egomotion_observation(self, r, c): pass

    monkeypatch.setitem(sys.modules, "alpasim_garage", types.ModuleType("alpasim_garage"))
    monkeypatch.setitem(sys.modules, "alpasim_garage.driver_server", types.SimpleNamespace(EgoDriver=FakeDriver))
    monkeypatch.setitem(sys.modules, "alpasim_garage.env", types.SimpleNamespace(AlpasimDriveEnv=FakeEnv, EnvConfig=lambda **kw: kw))
    monkeypatch.setitem(sys.modules, "alpasim_garage.ftheta", types.SimpleNamespace(PAI_SOURCE_IDS=()))
    monkeypatch.setenv("FLEXFUSER", "0")

    bad = tmp_path / "s_crash"
    bad.mkdir()
    rc = al.main(["clipgt-test", str(bad)])
    assert rc == 1
    assert events == ["env_init", "env_reset", "env_close"]
    assert term_during_close == [signal.SIG_IGN]
    res = json.loads((bad / "result.json").read_text())
    assert res["status"].startswith("failed:") and res["metrics"] == {}

    # Verify alpasim_cost excludes the real crashed session from mean score
    good = tmp_path / "s_ok"
    good.mkdir()
    (good / "result.json").write_text(json.dumps({"status": "completed", "metrics": {"alpasim_score": 1.0}, "timing": {}}))
    p = subprocess.run([sys.executable, "tools/alpasim_cost.py", str(bad), str(good)], capture_output=True, text=True, check=True)
    assert "summary: 1/2 completed, mean score 1.000 (1 scored)" in p.stdout


def test_alpasim_cost_parses_claude_codex_gemini_and_guards_malformed(tmp_path):
    import json
    import subprocess
    import sys

    # 1. Claude with null durations, non-str failure, input tokens, malformed commands.jsonl
    s_claude = tmp_path / "s_claude"
    s_claude.mkdir()
    (s_claude / "result.json").write_text(json.dumps({
        "status": "completed",
        "metrics": {"alpasim_score": 0.8, "alpasim_failure": 42},
        "timing": {"eval_s": 12.0},
    }))
    (s_claude / "driver_transcript.jsonl").write_text(json.dumps({
        "type": "result", "total_cost_usd": 1.25, "num_turns": 7,
        "duration_ms": None, "duration_api_ms": None,
        "usage": {"input_tokens": 1234, "cache_read_input_tokens": 5000, "cache_creation_input_tokens": 200, "output_tokens": 300},
    }) + "\n")
    (s_claude / "commands.jsonl").write_text(
        json.dumps({"advancing": True, "t_wall": 10.0}) + "\n"
        + json.dumps({"advancing": True}) + "\n"                      # missing t_wall
        + json.dumps({"event": "advance_done", "t_wall": 14.5}) + "\n"
    )

    # 2. Codex transcript (turn.completed, including cache_write_input_tokens / cache_creation_input_tokens)
    s_codex = tmp_path / "s_codex"
    s_codex.mkdir()
    (s_codex / "result.json").write_text(json.dumps({"status": "completed", "metrics": {"alpasim_score": 1.0}, "timing": {}}))
    (s_codex / "driver_transcript.jsonl").write_text(
        json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 1000, "cached_input_tokens": 400, "cache_write_input_tokens": 150, "output_tokens": 50,
        }}) + "\n"
        + json.dumps({"type": "turn.completed", "usage": {
            "input_tokens": 2000, "cached_input_tokens": 800, "cache_creation_input_tokens": 250, "output_tokens": 75,
        }}) + "\n"
    )

    # 3. Gemini transcript (event == "result")
    s_gemini = tmp_path / "s_gemini"
    s_gemini.mkdir()
    (s_gemini / "result.json").write_text(json.dumps({"status": "completed", "metrics": {"alpasim_score": 0.6}, "timing": {}}))
    (s_gemini / "driver_transcript.jsonl").write_text(json.dumps({
        "event": "result",
        "result": {"response": "done", "duration_ms": 60000, "num_turns": 5,
                   "usage": {"input_tokens": 900, "cached_tokens": 300, "output_tokens": 120}},
    }) + "\n")

    # 4. Corrupt result.json + failed session with numeric 0.0 score + bool score
    s_corrupt = tmp_path / "s_corrupt"
    s_corrupt.mkdir()
    (s_corrupt / "result.json").write_text("{truncated")

    s_failed_zero = tmp_path / "s_failed_zero"
    s_failed_zero.mkdir()
    (s_failed_zero / "result.json").write_text(json.dumps({
        "status": "failed: crashed", "metrics": {"alpasim_score": 0.0}, "timing": {},
    }))

    s_bool = tmp_path / "s_bool"
    s_bool.mkdir()
    (s_bool / "result.json").write_text(json.dumps({
        "status": "completed", "metrics": {"alpasim_score": True}, "timing": {},
    }))

    p = subprocess.run(
        [sys.executable, "tools/alpasim_cost.py", str(s_claude), str(s_codex), str(s_gemini),
         str(s_corrupt), str(s_failed_zero), str(s_bool)],
        capture_output=True, text=True, check=True,
    )
    assert "1,234 input" in p.stdout
    assert "driver 0 s" not in p.stdout
    assert "(42)" in p.stdout
    assert "3,000 input, 1,200 cache read, 400 cache write" in p.stdout
    assert "900 input, 300 cache read" in p.stdout
    # Mean over 0.8, 1.0, 0.6 = 0.800 (3 scored; corrupt, failed 0.0, and bool excluded)
    assert "summary: 4/6 completed, mean score 0.800 (3 scored)" in p.stdout

    # Verify --json exposes driver_s: None for Claude duration_ms: None and Codex cache_write: 400
    pj = subprocess.run(
        [sys.executable, "tools/alpasim_cost.py", "--json", str(s_claude), str(s_codex)],
        capture_output=True, text=True, check=True,
    )
    rows = json.loads(pj.stdout)
    assert rows[0]["driver_s"] is None and rows[0]["api_s"] is None
    assert rows[1]["tokens"]["cache_write"] == 400


def test_alpasim_helpers_handle_missing_data(tmp_path):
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
    (bad / "result.json").write_text(json.dumps({"status": "failed: RuntimeError('boom')", "metrics": {}, "timing": {}}))
    good = tmp_path / "s_ok"
    good.mkdir()
    (good / "result.json").write_text(json.dumps({"status": "completed", "metrics": {"alpasim_score": 1.0}, "timing": {}}))
    p = subprocess.run([sys.executable, "tools/alpasim_cost.py", str(bad), str(good)], capture_output=True, text=True, check=True)
    assert "summary: 1/2 completed, mean score 1.000 (1 scored)" in p.stdout


def test_poses_along_bicycle_rig_and_start_tan_on_tight_turn():
    # Exact R=8m left circular arc, body-centre waypoints every 2m, rear-axle offset d=1.467m
    R, d, v = 8.0, 1.467, 5.0
    th = np.arange(0.0, 18.0, 2.0) / R
    path = np.column_stack([R * np.sin(th), R * (1.0 - np.cos(th))])
    s = al.speed_profile(v, v, 0.0)
    rig = al.poses_along(path, s, v, start_tan=(1.0, 0.0), rig_offset_m=d)
    # Recover body centre from rig pose: p_c = p_r - (d, 0) + d*(cos psi, sin psi)
    cx = rig[:, 0] - d + d * np.cos(rig[:, 2])
    cy = rig[:, 1] + d * np.sin(rig[:, 2])
    rad_err = np.abs(np.hypot(cx, cy - R) - R)
    assert rad_err[:15].max() < 0.02
    # Verify non-holonomic zero rear-axle lateral slip (velocity direction matches heading psi)
    dr = np.diff(rig[:15, :2], axis=0)
    move_ang = np.arctan2(dr[:, 1], dr[:, 0])
    mid_psi = 0.5 * (rig[:14, 2] + rig[1:15, 2])
    slip_deg = np.degrees(np.abs(np.arctan2(np.sin(move_ang - mid_psi), np.cos(move_ang - mid_psi))))
    assert slip_deg.max() < 2.0
    # Verify delayed bend has no wrong-way bulge
    delayed = np.array([[0.0, 0.0], [4.0, 0.0], [8.0, -2.0], [12.0, -5.0]])
    p_del = al.poses_along(delayed, al.speed_profile(6.0, 6.0, 0.0), 6.0, start_tan=(1.0, 0.0))
    assert p_del[:10, 1].max() < 0.01
    # Verify min_step does not drop 2m waypoints at 20 m/s
    fast_arc = np.column_stack([25.0 * np.sin(np.arange(0, 26, 2.0) / 25.0),
                                25.0 * (1.0 - np.cos(np.arange(0, 26, 2.0) / 25.0))])
    p_fast = al.poses_along(fast_arc, np.array([2.0, 6.0, 12.0, 18.0]), 20.0, start_tan=(1.0, 0.0))
    assert np.abs(np.hypot(p_fast[:, 0], p_fast[:, 1] - 25.0) - 25.0).max() < 0.05


def test_merge_route_accumulates_at_10hz_without_erasing_past_goals():
    # Real AlpaSim sends 5 points ~40..73.2m ahead (~8.3m spacing) every 0.1s (~1.3m/step).
    known = np.zeros((0, 2))
    for step in range(50):
        ego_x = step * 1.3
        sent = np.array([[ego_x + 40.0 + 8.3 * k, 0.0] for k in range(5)])
        known = al.merge_route(known, sent)
    # Earlier goals starting at x=40.0m must still be anchored (never overwritten by 10Hz shifts).
    assert known[0, 0] == pytest.approx(40.0, abs=0.05)
    assert known[-1, 0] >= 49 * 1.3 + 40.0 + 8.3 * 4 - 0.1
    assert (np.diff(known[:, 0]) > 0).all()
    # Once ego reaches x=50m, route_ahead returns remembered goals right in front of the bumper at ~5m near spacing.
    ahead = al.route_ahead(known, np.array([50.0, 0.0]), spacing_m=8.0, ego_yaw_deg=0.0, near_spacing_m=5.0)
    assert 0.0 < ahead[0, 0] - 50.0 <= 5.0
    assert ahead[1, 0] - ahead[0, 0] < 8.0

    # Stopped at a light (v=0): 30 identical ticks must not duplicate points or grow memory.
    stopped = known.copy()
    n0 = len(stopped)
    last_sent = np.array([[49 * 1.3 + 40.0 + 8.3 * k, 0.0] for k in range(5)])
    for _ in range(30):
        stopped = al.merge_route(stopped, last_sent)
    assert len(stopped) == n0


def test_merge_route_curved_turn_and_agent_lateral_offset():
    # Quarter-circle right turn (R=40m in CARLA world: +x then +y), 10Hz 1.2m/step, ~8m goal spacing.
    R = 40.0

    def pt_at(s):
        if s <= 40.0:
            return np.array([s, 0.0])
        ang = (s - 40.0) / R
        if ang <= math.pi / 2:
            return np.array([40.0 + R * math.sin(ang), R * (1.0 - math.cos(ang))])
        extra = (ang - math.pi / 2) * R
        return np.array([40.0 + R, R + extra])

    al.install_stubs()
    Agent = al.make_agent_class()
    a = Agent()
    from reins import geometry as geo
    for step in range(45):
        s_ego = step * 1.2
        p_ego = pt_at(s_ego)
        p_next = pt_at(s_ego + 0.5)
        yaw_deg = math.degrees(math.atan2(p_next[1] - p_ego[1], p_next[0] - p_ego[0]))
        # Place ego 1.5m to the LEFT of the corridor (CARLA left = (sin yaw, -cos yaw))
        yr = math.radians(yaw_deg)
        ego_xy = p_ego + 1.5 * np.array([math.sin(yr), -math.cos(yr)])
        world_sent = np.array([pt_at(s_ego + 40.0 + 8.0 * k) for k in range(5)])
        a._ego = {"x": float(ego_xy[0]), "y": float(ego_xy[1]), "yaw": yaw_deg, "speed": 12.0}
        a.alpasim_route = geo.world_to_ego((ego_xy[0], ego_xy[1]), yaw_deg, world_sent)
        a._update_route_progress()
    nav = a._nav()
    # After 52.8m (>40m), accumulated corridor reaches right in front of ego and lateral_offset_m ~ +1.5m.
    assert nav["route_points_at_m"][0] < 8.0
    assert nav["lateral_offset_m"] == pytest.approx(1.5, abs=0.2)
