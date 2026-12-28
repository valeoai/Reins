"""Integration tests for 3-tier System 1 (TFv6 on CARLA / FlexFuser on AlpaSim) + System 1.5 + Map-First System 2."""
from __future__ import annotations

import base64
import json
import math
import types
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import pytest

from reins import adapters, alpasim_session, flexfuser_server, mcp_server, prompt, run, tfv6_guard, tokopt


def test_flexfuser_resample_poses_rig_10hz_and_unwrapped_yaw():
    # 4 sparse poses at 0.5 s intervals (0.5, 1.0, 1.5, 2.0 s) curving left through yaw ~ pi -> -pi wrap
    offsets_us = [500_000, 1_000_000, 1_500_000, 2_000_000]
    poses = np.array([
        [5.0, 0.2, 0.1],
        [10.0, 0.8, 0.2],
        [15.0, 1.8, 0.3],
        [20.0, 3.2, 0.4],
    ], dtype=np.float64)
    out = flexfuser_server._resample_poses_rig(poses, offsets_us, horizon=50, step_s=0.1)
    assert out.shape == (50, 3)
    assert np.all(np.isfinite(out))
    # t=0.5s is index 4, t=1.0s is index 9, t=2.0s is index 19
    assert np.allclose(out[4], poses[0], atol=1e-6)
    assert np.allclose(out[9], poses[1], atol=1e-6)
    assert np.allclose(out[19], poses[3], atol=1e-6)
    # Linear extrapolation past 2.0 s continues forward along last segment velocity (10 m/s in x)
    assert out[29, 0] == pytest.approx(30.0, abs=1e-3)


def test_alpasim_scale_poses_rig():
    poses = np.column_stack([
        np.arange(1, 51, dtype=np.float64) * 1.0,  # 10 m/s straight
        np.zeros(50),
        np.zeros(50),
    ])
    half = alpasim_session._scale_poses_rig(poses, raw_speed_mps=10.0, target_speed_mps=5.0)
    assert half.shape == (50, 3)
    assert half[0, 0] == pytest.approx(0.5, abs=1e-6)
    assert half[9, 0] == pytest.approx(5.0, abs=1e-6)
    # No scaling up when target >= raw
    same = alpasim_session._scale_poses_rig(poses, raw_speed_mps=10.0, target_speed_mps=12.0)
    assert np.allclose(same, poses)


def test_alpasim_recorder_keeps_scene_input_route_free_and_plan_input_with_route():
    class _Msg:
        def __init__(self, payload: bytes, **attrs):
            self._p = payload
            for k, v in attrs.items():
                setattr(self, k, v)

        def SerializeToString(self):
            return self._p

    class _FakeDriver:
        def start_session(self, req, ctx):
            return None

        def submit_image_observation(self, req, ctx):
            return None

        def submit_egomotion_observation(self, req, ctx):
            return None

        def submit_route(self, req, ctx):
            return None

    rec = alpasim_session.Recorder()
    rec.install(_FakeDriver)
    try:
        drv = _FakeDriver()
        drv.start_session(_Msg(b"START"), None)
        drv.submit_image_observation(
            _Msg(b"IMG1", camera_image=type("C", (), {"logical_id": alpasim_session.FRONT, "frame_end_us": 1_000_000})()),
            None,
        )
        drv.submit_egomotion_observation(
            _Msg(b"EGO1", trajectory=type("T", (), {"poses": [type("P", (), {"timestamp_us": 1_000_000})()]})()),
            None,
        )
        drv.submit_route(_Msg(b"ROUTE_PROTO"), None)

        sc = rec.scene_input(1_000_000, 1_000_000, 1.5)
        pl = rec.plan_input(1_000_000, 1_000_000, 1.5)
        assert "route" not in sc
        assert base64.b64decode(pl["route"]) == b"ROUTE_PROTO"
        assert pl["images"] == sc["images"]
    finally:
        rec.uninstall(_FakeDriver)


def test_alpasim_system1_flexfuser_cruise_and_unstitched_decision_images(monkeypatch):
    alpasim_session.install_stubs()
    Agent = alpasim_session.make_agent_class()
    a = Agent()
    a._ego = {"x": 0.0, "y": 0.0, "yaw": 0.0, "speed": 6.0}
    a._tfv6_cruise_addr = "127.0.0.1:8795"
    a._tfv6_guard_mode = "decision"
    a._advance = {"ticks": 20}
    a.alpasim_ahead = np.array([[20.0, 0.0], [40.0, 0.0]])
    a.alpasim_plan_input = lambda: {"session": "s", "images": ["i"], "egomotion": ["e"], "route": "r",
                                    "time_us": 1_000_000, "rig_to_centre_m": 1.4}
    assert a._cruise_enabled() is True

    # Unstitched rear cameras for System-1.5 watchdog (no CAM_BACK, separate CAM_BACK_LEFT + CAM_BACK_RIGHT)
    blank = np.zeros((64, 96, 3), dtype=np.uint8)
    a._last_input = {
        "CAM_FRONT": (1, blank),
        "CAM_BACK_LEFT": (1, blank),
        "CAM_BACK_RIGHT": (1, blank),
        "IMU": (1, np.array([0.0, 0.0, 9.81, 0.0, 0.0, 0.0, 0.0])),
    }
    front, back, extra = a._decision_images()
    assert front is not None and back is None
    assert [lbl for lbl, _ in extra] == ["REAR_LEFT (CAM_BACK_LEFT)", "REAR_RIGHT (CAM_BACK_RIGHT)"]

    # Mock FlexFuser /plan response -> AlpasimProbeAgent routes System 1 through FlexFuser
    poses_rig = [[float(i) * 0.8, 0.0, 0.0] for i in range(1, alpasim_session.HORIZON + 1)]
    fake_resp = {
        "ok": True,
        "model": "flexfuser",
        "poses_rig": poses_rig,
        "waypoints": [[float(i) * 4.0, 0.0] for i in range(1, 9)],
        "target_speed_mps": 8.0,
        "brake_prob": 0.0,
        "speed_std_mps": 0.0,
        "route_spread_m": 0.0,
        "boxes": [],
        "bev_hazards": {},
    }
    with mock.patch.object(tfv6_guard, "request_flexfuser_plan", return_value=fake_resp) as m_req:
        state = {
            "guard_cfg": dict(tfv6_guard.DECISION_GUARD_CFG),
            "max_speed_cap": None,
            "replan_calls": 0,
            "max_speed_std": 0.0,
            "max_route_spread": 0.0,
            "last_target_speed": 0.0,
            "last_brake_prob": 0.0,
            "cautious_until_tick": 0,
        }
        a._tfv6_replan(state)
        assert m_req.call_count == 1
    assert state["replan_calls"] == 1
    assert a._flexfuser_poses_rig is not None and a._flexfuser_poses_rig.shape == (alpasim_session.HORIZON, 3)

    # In "tfv6" (System-1) mode, alpasim_plan returns FlexFuser's rig poses directly
    a._mode = "tfv6"
    out_poses = a.alpasim_plan(d=1.4)
    assert np.allclose(out_poses, np.asarray(poses_rig), atol=1e-6)


def test_map_first_as_system2_gate_exemption_and_lazy_map(tmp_path):
    """Verify MAP_GATE exempts tfv6_cruise/flexfuser_cruise, routine ticks skip MapBuilder, guard wakes build map."""
    alpasim_session.install_stubs()
    from reins import agent as agent_mod

    a = agent_mod.ProbeAgent()
    a._access = "sensors"
    a._sensors_only = True
    a._require_why = True
    a._map_gate = True
    a._map_rows = (-1, [])
    a._map_accepted = None
    a._tfv6_cruise_addr = "127.0.0.1:8795"
    a._tfv6_cameras = [{"id": "TFV6_1"}]
    a._tfv6_guard_mode = "decision"
    a._tfv6_ctrl = None
    a._percept_on_advance = True
    a._percept_cams = ["CAM_FRONT"]
    a._percept_scale = 0.5
    a._nearest_k = 10
    a._full_res_frames = False
    a._dense_rig = None
    a._ego_state_file = False
    a._truth_log = False
    a._cameras = [{"id": "CAM_FRONT", "x": 1.5, "y": 0.0, "yaw": 0.0, "fov": 90}]
    a._out = tmp_path
    a._camera_model_path = tmp_path / "cameras.json"
    a._tok = tokopt.parse({"REINS_TOKOPT": "B"})
    a._legend_sent = True
    a._ego = {"x": 0.0, "y": 0.0, "yaw": 0.0, "speed": 5.0}
    a._ego_body = {"front_m": 2.44, "rear_m": 2.45, "half_width_m": 0.92}
    a._last_control = {"steer": 0.0, "throttle": 0.0, "brake": 0.0}
    a._stopped_run = 0
    a._max_ticks = None
    a._stop = None
    a._start = None
    a._route = None
    a._route_cum = None
    a._plan_world = None
    a._plan_done = False
    a._mode = "hold"
    a._next_notices = []
    a._collisions = []
    a._advance = None
    a._traj_log = None
    a._truth_traj = None
    a._pending_decision = None
    a._cmd_log = open(tmp_path / "commands.jsonl", "a")
    a.step = 10
    a._sim_time = 0.5
    a._frame = 10
    blank = np.zeros((32, 48, 3), dtype=np.uint8)
    a._last_input = {
        "CAM_FRONT": (10, blank),
        "TFV6_1": (10, blank),
        "GPS": (10, np.zeros(3)),
        "IMU": (10, np.array([0.0, 0.0, 9.81, 0.0, 0.0, 0.0, 0.0])),
    }
    a._lidar_buf = None
    a._lidar = None
    a._info_extras = False
    a._want_collision_sensor = False

    mb = mock.MagicMock()
    mb.build.return_value = ["MAP step=10 DRAFT", "ROAD: straight"]
    a._map_builder = mb
    a._map_cams = ["CAM_FRONT"]
    sent = []
    a._server = mock.MagicMock(send=lambda msg: sent.append(msg))

    # 1. apply_plan without map= MUST still be refused by MAP_GATE
    res_plan = a._dispatch({"cmd": "apply_plan", "waypoints": [[5, 0], [10, 0]], "ticks": 10, "why": "test"})
    assert res_plan is not None and res_plan["ok"] is False and "map=" in res_plan["error"]

    # 2. tfv6_cruise without map= MUST succeed (exempt from MAP_GATE)
    with mock.patch.object(a, "_tfv6_replan", return_value={"ok": True}):
        res_cruise = a._dispatch({"cmd": "tfv6_cruise", "max_ticks": 1800, "percept": True, "why": "cruise"})
    assert res_cruise is None
    assert a._advance is not None and a._advance["kind"] == "tfv6"

    # 3. Routine reason="ticks" wake after >20 ticks resets tracker and SKIPS MapBuilder
    a._advance["ticks"] = 1800
    a._finish_advance("ticks")
    assert mb.reset_after_cruise.call_count == 1
    assert mb.build.call_count == 0
    assert "map_skipped" in sent[-1] and "map" not in sent[-1]

    # 4. Guard wake (tfv6_guard:decision_wake) MUST run MapBuilder and attach full draft map
    a.step = 2000
    with mock.patch.object(a, "_tfv6_replan", return_value={"ok": True}):
        a._dispatch({"cmd": "tfv6_cruise", "max_ticks": 1800, "percept": True, "why": "cruise"})
    a._advance["ticks"] = 50
    a._tfv6_state["trigger"] = "decision_wake"
    a._tfv6_state["trigger_detail"] = "ood_obstacle=0.91"
    a._finish_advance("tfv6_guard:decision_wake")
    assert mb.reset_after_cruise.call_count == 2
    assert mb.build.call_count == 1
    assert sent[-1]["map"] == ["MAP step=10 DRAFT", "ROAD: straight"]
    assert sent[-1]["result"]["tfv6_cruise"]["trigger"] == "decision_wake"
    a._cmd_log.close()


def test_prompts_for_map_first_system2_carla_and_alpasim():
    assert "flexfuser_cruise" in mcp_server.ADVANCING_COMMANDS
    gem = adapters.get("gemini")
    t_b = tokopt.parse({"REINS_TOKOPT": "B,direct_read,max_context=170000"})

    # CARLA: System 1 = TransFuser v6 (tfv6_cruise), System 2 = Map-First
    carla_p = prompt.build_map_stateless_prefix(
        gem, "CARLA Leaderboard 2.0 (Longest6 v2)", "sensors", "", library=False, bev=False,
        map_first=dict(stop_zones=True, tfv6=True, tracks=True, lidar=True, flexfuser=False),
        tokopt=t_b, max_context=170_000, guarded_cruise=True, guard_mode="decision",
    )
    assert "tfv6_cruise(max_ticks=1800" in carla_p
    assert "TransFuser v6" in carla_p
    assert "Map-First System 2" in carla_p
    assert "TextMap.overlay()" in carla_p
    assert "decision_wake" in carla_p

    # AlpaSim: System 1 = FlexFuser-D1 (flexfuser_cruise), System 2 = Map-First, unstitched rear cams
    ego = {"front_m": 2.4, "rear_m": 2.4, "half_width_m": 1.08}
    alpa_p = prompt.build_map_stateless_prefix(
        gem, "AlpaSim", "sensors", "", library=False, bev=False, alpasim_body=ego,
        map_first=dict(stop_zones=False, tfv6=False, tracks=False, lidar=False, flexfuser=True),
        tokopt=t_b, max_context=170_000, guarded_cruise=True, guard_mode="decision",
    )
    assert "flexfuser_cruise(max_ticks=1800" in alpa_p
    assert "FlexFuser-D1" in alpa_p
    assert "CAM_BACK_LEFT" in alpa_p and "CAM_BACK_RIGHT" in alpa_p
    assert "Map-First System 2" in alpa_p
    assert "tfv6_cruise" not in alpa_p

    alpa_cont = prompt.build_map_continuation_prefix(
        gem, "AlpaSim", "sensors", alpasim_body=ego,
        map_first=dict(stop_zones=False, tfv6=False, tracks=False, lidar=False, flexfuser=True),
        tokopt=t_b, max_context=170_000, guarded_cruise=True, guard_mode="decision",
    )
    assert "flexfuser_cruise(max_ticks=1800" in alpa_cont
    assert "Map-First System 2" in alpa_cont


def test_agy_decision_backend_parsing_and_sandbox():
    from reins.decision import AgyDecisionBackend, DecisionImage, DecisionRequest, create
    from reins.decision.prompts import DRIVING_WATCHDOG_QUESTIONS, evaluate_routing_policy

    assert "agy_decision" in __import__("reins.decision", fromlist=["BACKENDS"]).BACKENDS
    captured = {}

    def fake_run(cmd, cwd, env, capture_output, text, timeout):
        captured["cmd"] = cmd
        captured["env"] = env
        s_idx = cmd.index("--settings") + 1
        captured["settings"] = json.loads(Path(cmd[s_idx]).read_text())
        out = {
            "status": "SUCCESS",
            "usage": {"input_tokens": 1200, "output_tokens": 80},
            "structured_output": {
                "emergency_vehicle": 0.02,
                "ood_obstacle": 0.85,
                "lane_blocked": 0.1,
                "readable_sign_or_text": 0.0,
                "high_conflict_merge": 0.05,
                "routing_action": "wake_system2",
                "routing_action_probs": {"keep_autopilot": 0.05, "cautious_autopilot": 0.10, "wake_system2": 0.85},
                "reason": "fallen debris ahead in lane",
            },
        }
        return types.SimpleNamespace(returncode=0, stdout=json.dumps(out), stderr="")

    with mock.patch("shutil.which", return_value="/usr/local/bin/agy"), \
         mock.patch("subprocess.run", side_effect=fake_run):
        backend = create("agy_decision", model="gemini-helium-low")
        assert isinstance(backend, AgyDecisionBackend)
        ans = backend.evaluate(DecisionRequest(
            images=[DecisionImage(label="FRONT", data=b"\xff\xd8fake")],
            context_text="Driving watchdog telemetry: ego_speed=8.0m/s, corridor_lat=+1.20m.",
            questions=DRIVING_WATCHDOG_QUESTIONS,
        ))
    assert "REINS_DECISION_API_KEY" not in captured["env"]
    assert captured["settings"]["allowNonWorkspaceAccess"] is False
    assert "command(*)" in captured["settings"]["permissions"]["deny"]
    assert backend.last_usage["input_tokens"] == 1200
    assert "debris" in backend.last_reason
    action, trigger, detail = evaluate_routing_policy(ans)
    assert action == "wake" and trigger == "decision_wake" and "ood_obstacle=0.85" in detail


def test_flexfuser_plan_bev_offroad_and_guard():
    from reins import flexfuser_server, tfv6_guard

    grid = types.SimpleNamespace(bev_pixels_per_meter=2.0, bev_min_x_m=-10.0, bev_min_y_m=-10.0)
    # 60x40 [fwd, left] grid: road=1 everywhere except left >= 2.0 m which is walkway=2
    lab = np.ones((60, 40), dtype=np.int8)
    # left index for l >= 2.0 m: (2.0 - (-10.0)) * 2 = 24
    lab[:, 24:] = 2
    # Clean straight path along left=0 -> offroad_frac == 0
    cx = np.linspace(0.5, 16.0, 20)
    cy = np.zeros_like(cx)
    yaws = np.zeros_like(cx)
    clean = flexfuser_server._plan_bev_offroad(lab, grid, 1.5, cx, cy, yaws)
    assert clean["offroad_frac"] == 0.0 and clean["first_offroad_m"] is None
    assert tfv6_guard.check_bev_offroad({"bev_hazards": clean}, tfv6_guard.ALPASIM_GUARD_OVERRIDES) is None

    # Drifting path crossing left >= 2.0 m around fwd=5 m -> triggers check_bev_offroad
    cy_bad = np.linspace(0.0, 4.0, 20)
    bad = flexfuser_server._plan_bev_offroad(lab, grid, 1.5, cx, cy_bad, yaws)
    assert bad["offroad_frac"] > 0.3 and bad["first_offroad_m"] is not None and bad["first_offroad_m"] <= 8.0
    det = tfv6_guard.check_bev_offroad({"bev_hazards": bad}, tfv6_guard.ALPASIM_GUARD_OVERRIDES)
    assert det is not None and "BEV road" in det


def test_hpc_relay_decision_chunked_cruise(tmp_path):
    from reins import hpc_relay

    # Prepare two frames on disk as if unpacked by Remote
    for st in (20, 40):
        fd = tmp_path / "frames" / f"frame_{st:05d}"
        fd.mkdir(parents=True, exist_ok=True)
        (fd / "CAM_FRONT.jpg").write_bytes(b"\xff\xd8front")
        (fd / "CAM_BACK_LEFT.jpg").write_bytes(b"\xff\xd8bl")
        (fd / "CAM_BACK_RIGHT.jpg").write_bytes(b"\xff\xd8br")

    calls = []

    class FakeRemote:
        name = "sess"
        retries = 0
        session = tmp_path

        def run(self, what, *args, stdin=""):
            req = json.loads(stdin)
            calls.append(req)
            idx = len(calls)
            step = 20 * idx
            return {
                "daemon_s": 1.2,
                "reply": {
                    "ok": True,
                    "frames_dir": f"/remote/sess/frames/frame_{step:05d}",
                    "observe": {"step": step, "sim_time": step * 0.05, "ego": {"speed_mps": 9.0}, "nav": {"lateral_offset_m": 0.4}},
                    "status": {"step": step, "speed_mps": 9.0},
                    "result": {
                        "reason": "ticks",
                        "ticks_advanced": req["max_ticks"],
                        "tfv6_cruise": {"replan_calls": 10, "min_speed_mps": 8.0, "max_speed_mps": 9.5, "last_target_speed_mps": 9.0},
                    },
                },
            }

    mb = mock.MagicMock()
    mb.build.return_value = ["MAP step=40 DRAFT"]
    map_layer = hpc_relay.RelayMapLayer(mb, tmp_path, tmp_path / "code", gate=True)
    log_io = (tmp_path / "relay.jsonl").open("w")
    relay = hpc_relay.Relay(
        FakeRemote(), "/remote/sess", 0, log_io, map_layer=map_layer,
        decision_addr="127.0.0.1:8786", guard_mode="decision", benchmark="alpasim",
    )
    dec_resps = [
        {"ok": True, "action": "cautious", "trigger": "decision_cautious", "detail": "tight", "latency_ms": 5000},
        {"ok": True, "action": "wake", "trigger": "decision_wake", "detail": "lane_blocked=0.90", "reason": "blocked", "latency_ms": 5100},
    ]
    with mock.patch("reins.tfv6_guard.request_decision", side_effect=dec_resps) as m_dec:
        out = relay.ask({"cmd": "flexfuser_cruise", "max_ticks": 1800, "decision_every_ticks": 60, "why": "cruise"})
    relay.server.close()
    log_io.close()

    assert len(calls) == 2
    assert calls[1].get("max_speed") == 8.5  # cautious cap applied on chunk 2
    assert m_dec.call_count == 2
    assert out["result"]["reason"] == "tfv6_guard:decision_wake"
    assert out["result"]["ticks_advanced"] == 120
    assert out["result"]["tfv6_cruise"]["decision_calls"] == 2
    assert out["result"]["tfv6_cruise"]["decision_cautious_hits"] == 1
    # MapBuilder runs ONCE on the final wake (NOT on chunk 1) and resets after long cruise
    assert mb.reset_after_cruise.call_count == 1
    assert mb.build.call_count == 1
    assert out["map"] == ["MAP step=40 DRAFT"]
    assert (tmp_path / "decision_watchdog.jsonl").is_file()


def test_v2_adjustments_agy_threshold_hard_bev_sharp_turn_and_stall_carry(tmp_path):
    from reins import decision, decision_server, flexfuser_server, hpc_relay, tfv6_guard
    from reins.decision.prompts import evaluate_routing_policy

    # 1. agy_decision default_thresholds wakes when Helium Low reports keep=0.10, caut=0.25, wake=0.65
    ans = {
        "emergency_vehicle": decision.DecisionAnswer("bool", False, 0.0, {"true": 0.0, "false": 1.0}, 1.0),
        "ood_obstacle": decision.DecisionAnswer("bool", False, 0.1, {"true": 0.1, "false": 0.9}, 0.9),
        "lane_blocked": decision.DecisionAnswer("bool", False, 0.1, {"true": 0.1, "false": 0.9}, 0.9),
        "readable_sign_or_text": decision.DecisionAnswer("bool", False, 0.0, {"true": 0.0, "false": 1.0}, 1.0),
        "high_conflict_merge": decision.DecisionAnswer("bool", False, 0.2, {"true": 0.2, "false": 0.8}, 0.8),
        "routing_action": decision.DecisionAnswer(
            "choice", "wake_system2", 0.65,
            {"keep_autopilot": 0.10, "cautious_autopilot": 0.25, "wake_system2": 0.65}, 0.65,
        ),
    }
    act, trig, _ = evaluate_routing_policy(ans, thresholds=decision.AgyDecisionBackend.default_thresholds)
    assert act == "wake" and trig == "decision_wake"

    # 2. Hard BEV off-road (<= 6.5 m while moving) vs soft vet (6.5..12 m) and sharp turn check
    gcfg = dict(tfv6_guard.ALPASIM_GUARD_OVERRIDES)
    assert tfv6_guard.is_bev_offroad_hard({"bev_hazards": {"first_offroad_m": 5.5}}, 5.0, gcfg) is True
    assert tfv6_guard.is_bev_offroad_hard({"bev_hazards": {"first_offroad_m": 5.5}}, 0.2, gcfg) is False
    assert tfv6_guard.is_bev_offroad_hard({"bev_hazards": {"first_offroad_m": 9.5}}, 5.0, gcfg) is False
    assert tfv6_guard.check_sharp_turn({"bev_hazards": {"planned_turn_deg": 35.0}}, 6.0, gcfg) is not None
    assert tfv6_guard.check_sharp_turn({"bev_hazards": {"planned_turn_deg": 10.0}}, 6.0, gcfg) is None

    # 3. _plan_bev_offroad emits planned_turn_deg
    grid = types.SimpleNamespace(bev_pixels_per_meter=2.0, bev_min_x_m=-10.0, bev_min_y_m=-10.0)
    lab = np.ones((60, 40), dtype=np.int8)
    cx = np.linspace(1.0, 15.0, 25)
    cy = np.zeros_like(cx)
    yaws = np.radians(np.linspace(0.0, 40.0, 25))
    hz = flexfuser_server._plan_bev_offroad(lab, grid, 1.5, cx, cy, yaws)
    assert hz["planned_turn_deg"] == pytest.approx(40.0, abs=0.2)

    # 4. HPC relay uses decision_first_ticks=20 on chunk 1, carries init_stall_ticks, and passes vet cooldown
    for st in (20, 30):
        fd = tmp_path / "frames" / f"frame_{st:05d}"
        fd.mkdir(parents=True, exist_ok=True)
        (fd / "CAM_FRONT.jpg").write_bytes(b"\xff\xd8front")
    calls = []

    class FakeRemote2:
        name = "sess2"
        retries = 0
        session = tmp_path

        def run(self, what, *args, stdin=""):
            req = json.loads(stdin)
            calls.append(req)
            if len(calls) == 1:
                return {
                    "daemon_s": 0.5,
                    "reply": {
                        "ok": True,
                        "frames_dir": "/remote/sess2/frames/frame_00020",
                        "observe": {"step": 20, "sim_time": 1.0, "ego": {"speed_mps": 0.0}, "nav": {}},
                        "status": {"step": 20, "speed_mps": 0.0},
                        "result": {
                            "reason": "tfv6_guard:vet_sharp_turn",
                            "ticks_advanced": 12,
                            "tfv6_cruise": {
                                "replan_calls": 6, "min_speed_mps": 0.0, "max_speed_mps": 0.0,
                                "last_target_speed_mps": 0.0, "cruise_stall_ticks": 10,
                                "planned_turn_deg": 35.0, "trigger": "vet_sharp_turn", "trigger_detail": "sharp",
                            },
                        },
                    },
                }
            return {
                "daemon_s": 0.5,
                "reply": {
                    "ok": True,
                    "frames_dir": "/remote/sess2/frames/frame_00030",
                    "observe": {"step": 30, "sim_time": 1.5, "ego": {"speed_mps": 0.0}, "nav": {}},
                    "status": {"step": 30, "speed_mps": 0.0},
                    "result": {
                        "reason": "tfv6_guard:stalled",
                        "ticks_advanced": 20,
                        "tfv6_cruise": {
                            "replan_calls": 10, "min_speed_mps": 0.0, "max_speed_mps": 0.0,
                            "last_target_speed_mps": 0.0, "cruise_stall_ticks": 30,
                            "trigger": "stalled", "trigger_detail": "stalled 3.0s",
                        },
                    },
                },
            }

    log_io = (tmp_path / "relay2.jsonl").open("w")
    relay = hpc_relay.Relay(
        FakeRemote2(), "/remote/sess2", 0, log_io,
        decision_addr="127.0.0.1:8786", guard_mode="decision", benchmark="alpasim",
    )
    with mock.patch("reins.tfv6_guard.request_decision", return_value={"ok": True, "action": "keep", "detail": "ok"}):
        out = relay.ask({"cmd": "flexfuser_cruise", "max_ticks": 1800, "why": "cruise"})
    relay.server.close()
    log_io.close()
    assert calls[0]["max_ticks"] == 20  # decision_first_ticks=20 on chunk 1
    assert calls[1]["init_stall_ticks"] == 10
    assert calls[1]["vet_cooldown_kind"] == "vet_sharp_turn"
    assert calls[1]["vet_cooldown_ticks"] == 40
    assert out["result"]["reason"] == "tfv6_guard:stalled"


def test_render_s1_plan_overlay_and_agy_ribbon_prompt(tmp_path):
    from reins import decision, tfv6_guard
    from reins.decision.agy_decision import _build_prompt

    # Create a realistic cameras.json + dark night CAM_FRONT_full.jpg
    frames = tmp_path / "frames"
    f0 = frames / "frame_00010"
    f0.mkdir(parents=True)
    cam_spec = {
        "CAM_FRONT": {
            "mount": {"x": 0.5, "y": 0.0, "z": 1.35, "yaw": 0.0, "pitch": 0.0, "roll": 0.0},
            "intrinsics": {
                "full_jpg": {"fx": 360.0, "fy": 360.0, "cx": 512.0, "cy": 256.0, "width": 1024, "height": 512},
                "jpg": {"fx": 281.25, "fy": 281.25, "cx": 400.0, "cy": 200.0, "width": 800, "height": 400},
            },
        }
    }
    (frames / "cameras.json").write_text(json.dumps({"cameras": cam_spec}))
    dark = np.full((512, 1024, 3), 25, dtype=np.uint8)
    cv2.imwrite(str(f0 / "CAM_FRONT_full.jpg"), dark)

    wps = [[3.0, 0.0], [6.0, 0.4], [10.0, 1.4], [14.0, 3.0], [18.0, 5.0]]
    route = [[10.0, 0.2], [20.0, 0.8]]
    ov = tfv6_guard.render_s1_plan_overlay(f0, wps, half_width_m=1.05, route_points_ego=route)
    assert ov is not None and len(ov) > 5000
    assert (f0 / "s1_plan_overlay.jpg").is_file()
    decoded = cv2.imdecode(np.frombuffer(ov, np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape == (512, 1024, 3)
    # Auto-brightened + cyan ribbon pixels must be present (high B & G, low R)
    cyan_mask = (decoded[:, :, 0] > 200) & (decoded[:, :, 1] > 200) & (decoded[:, :, 2] < 80)
    assert int(cyan_mask.sum()) > 500

    # Verify agy_decision prompt explains CYAN RIBBON and honors medium vs low resolution
    req = decision.DecisionRequest(
        images=[
            decision.DecisionImage("FRONT (CAM_FRONT WITH CYAN S1 AUTOPILOT TRAJECTORY RIBBON)", ov, resolution="medium"),
            decision.DecisionImage("REAR_LEFT (CAM_BACK_LEFT)", b"x", resolution="low"),
        ],
        context_text="ego_speed=8.0m/s",
        questions=decision.prompts.DRIVING_WATCHDOG_QUESTIONS,
    )
    txt = _build_prompt(req, [("FRONT (CAM_FRONT WITH CYAN S1 AUTOPILOT TRAJECTORY RIBBON)", f0 / "s1_plan_overlay.jpg", "medium"),
                              ("REAR_LEFT (CAM_BACK_LEFT)", f0 / "rear.jpg", "low")])
    assert "CYAN RIBBON" in txt
    assert "MediaResolution=medium" in txt
    assert "MediaResolution=low" in txt
    assert "parallax" in txt


def test_v4_persistent_cautious_escalation_and_hard_guards(tmp_path):
    from reins import hpc_relay, tfv6_guard

    assert tfv6_guard.ALPASIM_GUARD_OVERRIDES["sharp_turn_hard_wake"] is True
    assert tfv6_guard.ALPASIM_GUARD_OVERRIDES["ttc_hard_s"] == pytest.approx(0.65)
    assert tfv6_guard.ALPASIM_GUARD_OVERRIDES["cautious_escalate_streak"] == 2

    for st in (20, 80):
        fd = tmp_path / "frames" / f"frame_{st:05d}"
        fd.mkdir(parents=True, exist_ok=True)
        (fd / "CAM_FRONT.jpg").write_bytes(b"\xff\xd8front")

    calls = []

    class FakeRemote3:
        name = "sess3"
        retries = 0
        session = tmp_path

        def run(self, what, *args, stdin=""):
            req = json.loads(stdin)
            calls.append(req)
            step = 20 if len(calls) == 1 else 80
            return {
                "daemon_s": 0.5,
                "reply": {
                    "ok": True,
                    "frames_dir": f"/remote/sess3/frames/frame_{step:05d}",
                    "observe": {"step": step, "sim_time": step * 0.05, "ego": {"speed_mps": 1.5}, "nav": {}},
                    "status": {"step": step, "speed_mps": 1.5},
                    "result": {
                        "reason": "ticks",
                        "ticks_advanced": req["max_ticks"],
                        "tfv6_cruise": {"replan_calls": 10, "min_speed_mps": 1.0, "max_speed_mps": 2.0, "last_target_speed_mps": 1.5},
                    },
                },
            }

    log_io = (tmp_path / "relay3.jsonl").open("w")
    relay = hpc_relay.Relay(
        FakeRemote3(), "/remote/sess3", 0, log_io,
        decision_addr="127.0.0.1:8786", guard_mode="decision", benchmark="alpasim",
    )
    caut = {"ok": True, "action": "cautious", "trigger": "decision_cautious", "detail": "tight corridor", "reason": "parked cars"}
    with mock.patch("reins.tfv6_guard.request_decision", side_effect=[caut, caut]):
        out = relay.ask({"cmd": "flexfuser_cruise", "max_ticks": 1800, "why": "cruise"})
    relay.server.close()
    log_io.close()
    assert len(calls) == 2
    assert out["result"]["reason"] == "tfv6_guard:decision_wake"
    assert "persistent cautious corridor" in out["result"]["tfv6_cruise"]["trigger_detail"]


def test_plan_route_divergence_detects_merge_and_ignores_uncovered_start():
    cfg = dict(tfv6_guard.ALPASIM_GUARD_OVERRIDES)
    assert cfg["decision_every_ticks"] == 40
    assert cfg["off_route_lat_m"] == 2.0
    assert cfg["plan_route_div_m"] == 2.4
    assert cfg["offset_turn_lat_m"] == 1.2
    assert cfg["offset_turn_deg"] == 22.0

    # Aligned straight highway plan -> None
    wps_straight = np.array([[5.0, 0.0], [10.0, 0.1], [18.0, 0.2], [26.0, 0.3]])
    rt_straight = np.array([[0.0, 0.0], [15.0, 0.4], [30.0, 0.6], [45.0, 0.6]])
    assert tfv6_guard.check_plan_route_divergence(wps_straight, rt_straight, cfg) is None

    # Highway merge: route shifts +2.8 m left while S1 keeps going straight -> fires at 2.4 m threshold!
    rt_merge = np.array([[0.0, 0.3], [10.0, 1.5], [20.0, 3.0], [35.0, 3.5]])
    det = tfv6_guard.check_plan_route_divergence(wps_straight, rt_merge, cfg)
    assert det is not None and "diverges" in det

    # Clip start before ego reaches first 40..80 m route segment -> uncovered -> None
    rt_far = np.array([[42.0, 8.0], [50.0, 8.0], [58.0, 8.0]])
    assert tfv6_guard.check_plan_route_divergence(wps_straight, rt_far, cfg) is None

    # Combined offset + curve guard: off-center (-1.78 m) + 24.9 deg curve at 6.1 m/s -> fires!
    assert tfv6_guard.check_offset_turn(24.9, -1.78, 6.1, cfg) is not None
    # Straight Easy road (|lat|=0.8 m, turn=5 deg) or centered 24 deg curve (|lat|=0.4 m) -> None
    assert tfv6_guard.check_offset_turn(5.0, -0.8, 12.0, cfg) is None
    assert tfv6_guard.check_offset_turn(24.9, -0.4, 6.1, cfg) is None
    assert tfv6_guard.check_offset_turn(24.9, -1.78, 1.0, cfg) is None


def test_relay_saves_s1_plan_overlay_on_wake(tmp_path):
    from reins import hpc_relay

    fdir = tmp_path / "frames" / "frame_00020"
    fdir.mkdir(parents=True)
    (fdir / "CAM_FRONT.jpg").write_bytes(b"\xff\xd8\xffraw")

    class FakeRemoteOverlay:
        name = "sess_ov"
        retries = 0
        session = tmp_path

        def run(self, what, *args, stdin=""):
            req = json.loads(stdin)
            return {
                "daemon_s": 0.5,
                "reply": {
                    "ok": True,
                    "frames_dir": "/remote/sess_ov/frames/frame_00020",
                    "files": ["CAM_FRONT.jpg"],
                    "observe": {"step": 20, "sim_time": 1.0, "ego": {"speed_mps": 7.0}, "nav": {}},
                    "status": {"step": 20, "speed_mps": 7.0},
                    "result": {
                        "reason": "ticks",
                        "ticks_advanced": req["max_ticks"],
                        "tfv6_cruise": {
                            "replan_calls": 10,
                            "min_speed_mps": 6.5,
                            "max_speed_mps": 7.2,
                            "last_target_speed_mps": 7.0,
                            "planned_waypoints_ego": [[4.0, 0.0], [8.0, 0.5], [12.0, 1.2]],
                            "ego_half_width_m": 1.0,
                        },
                    },
                },
            }

    log_io = (tmp_path / "relay_ov.jsonl").open("w")
    relay = hpc_relay.Relay(
        FakeRemoteOverlay(), "/remote/sess_ov", 0, log_io,
        decision_addr="127.0.0.1:8786", guard_mode="decision", benchmark="alpasim",
    )
    wake = {"ok": True, "action": "wake", "trigger": "decision_wake", "detail": "curb clip", "reason": "cyan crosses curb"}
    with mock.patch("reins.tfv6_guard.render_s1_plan_overlay", return_value=b"\xff\xd8\xffoverlay"), \
         mock.patch("reins.tfv6_guard.request_decision", return_value=wake):
        out = relay.ask({"cmd": "flexfuser_cruise", "max_ticks": 1800, "why": "cruise"})
    relay.server.close()
    log_io.close()
    assert out["result"]["reason"] == "tfv6_guard:decision_wake"
    assert (fdir / "s1_plan_overlay.jpg").read_bytes() == b"\xff\xd8\xffoverlay"
    assert "s1_plan_overlay.jpg" in out["files"]
    assert "s1_plan_overlay.jpg" in out["result"]["tfv6_cruise"]["trigger_detail"]


def test_alpasim_decision_prompt_separates_handback_from_carla():
    from reins import prompt as prompt_mod

    carla_blk = prompt_mod._guarded_cruise_block("decision", alpasim=False, map_first=True, short=False)
    alpa_blk = prompt_mod._guarded_cruise_block("decision", alpasim=True, map_first=True, short=False)
    alpa_short = prompt_mod._guarded_cruise_block("decision", alpasim=True, map_first=True, short=True)

    assert "NEVER chain multi-turn" in carla_blk
    assert "NEVER chain multi-turn" not in alpa_blk
    assert "s1_plan_overlay.jpg" in alpa_blk
    assert ">= 1.5 s" in alpa_blk
    assert "dark shadow or underpass" in alpa_blk
    assert "REAR:" in alpa_blk
    assert "s1_plan_overlay.jpg" in alpa_short
    assert "NEVER chain multi-turn" not in alpa_short


def test_local_shadow_lift_underpass_night_and_sunlit(tmp_path):
    import time
    from reins import tfv6_guard
    from reins.driver_lib import zoom
    from reins.map_lib import textmap

    # 1. Daytime overpass shadow: bright sky (V=220) + pitch-black road underpass (V=16) with dark car (V=28)
    underpass = np.full((360, 640, 3), 150, dtype=np.uint8)
    underpass[:120, :] = (230, 210, 190)          # bright sunlit sky
    underpass[125:300, 120:520] = (16, 16, 16)    # pitch-black underpass interior
    underpass[180:250, 270:370] = (28, 26, 26)    # dark car body hidden in overpass shadow
    underpass[215:230, 285:315] = (32, 32, 48)    # dim red taillight inside shadow

    lifted, mode = tfv6_guard.enhance_dark_or_shadow(underpass, region="road")
    assert mode == "shadow"
    # Car inside shadow must brighten substantially while bright sunlit sky stays untouched
    car_before = float(underpass[180:250, 270:370].mean())
    car_after = float(lifted[180:250, 270:370].mean())
    sky_delta = float(np.abs(lifted[:80, :].astype(float) - underpass[:80, :].astype(float)).mean())
    assert car_after - car_before >= 35.0, f"expected >=35 lift in shadow, got {car_before:.1f}->{car_after:.1f}"
    assert sky_delta < 2.0, f"expected sky untouched, got mean delta {sky_delta:.2f}"
    # Red channel dominance on dim taillight preserved (chrominance intact)
    assert float(lifted[215:230, 285:315, 2].mean()) > float(lifted[215:230, 285:315, 0].mean()) + 5.0

    # 2. Normal sunlit daytime scene: untouched (mode == "none")
    sunlit = np.full((360, 640, 3), 110, dtype=np.uint8)
    sunlit[:120, :] = (220, 200, 180)
    sunlit[220:240, 300:320] = 20                 # tiny shadow (< 1% of road ROI)
    same, mode_sun = tfv6_guard.enhance_dark_or_shadow(sunlit, region="road")
    assert mode_sun == "none"
    assert np.array_equal(same, sunlit)

    # 3. Night scene: still uses global night gamma (mode == "night")
    night = np.full((360, 640, 3), 24, dtype=np.uint8)
    lit_night, mode_night = tfv6_guard.enhance_dark_or_shadow(night, region="road")
    assert mode_night == "night"
    assert float(lit_night.mean()) > 70.0

    # 4. TextMap.overlay() and zoom.crop() automatically lift daytime underpass shadows at brighten=1.0
    frames = tmp_path / "frames"
    f0 = frames / "frame_00010"
    f0.mkdir(parents=True)
    cam_spec = {
        "CAM_FRONT": {
            "mount": {"x": 0.5, "y": 0.0, "z": 1.35, "yaw": 0.0, "pitch": 0.0, "roll": 0.0},
            "intrinsics": {
                "full_jpg": {"fx": 360.0, "fy": 360.0, "cx": 320.0, "cy": 180.0, "width": 640, "height": 360},
                "jpg": {"fx": 360.0, "fy": 360.0, "cx": 320.0, "cy": 180.0, "width": 640, "height": 360},
            },
        }
    }
    (frames / "cameras.json").write_text(json.dumps({"cameras": cam_spec}))
    cv2.imwrite(str(f0 / "CAM_FRONT_full.jpg"), underpass)
    tm = textmap.TextMap({"step": 10, "speed_mps": 8.0, "objects": [], "lane": {}, "cuts": [], "route": []}, frame_dir=str(f0))
    ov_path = tm.overlay("CAM_FRONT", out=str(tmp_path / "ov.png"), brighten=1.0)
    ov_img = cv2.imread(ov_path)
    assert float(ov_img[180:250, 270:370].mean()) - car_before >= 35.0
    assert float(np.abs(ov_img[:80, :].astype(float) - underpass[:80, :].astype(float)).mean()) < 4.0

    z_path = zoom.crop(str(f0), "CAM_FRONT", (100, 60, 520, 300), scale=1.0, brighten=1.0, out=str(tmp_path / "z.png"))
    z_img = cv2.imread(z_path)
    assert float(z_img[120:190, 170:270].mean()) - car_before >= 30.0
    # brighten=0.0 disables auto-lift cleanly
    z_off = zoom.crop(str(f0), "CAM_FRONT", (100, 60, 520, 300), scale=1.0, brighten=0.0, out=str(tmp_path / "z0.png"))
    z0_img = cv2.imread(z_off)
    assert abs(float(z0_img[120:190, 170:270].mean()) - car_before) < 6.0

    # 5. Zero-GPU CPU latency stays fast even at 1600x900
    hd = cv2.resize(underpass, (1600, 900))
    t0 = time.monotonic()
    _, m_hd = tfv6_guard.enhance_dark_or_shadow(hd, region="road")
    dt_ms = (time.monotonic() - t0) * 1000.0
    assert m_hd == "shadow" and dt_ms < 200.0


def test_rear_closing_telemetry_pipeline(tmp_path):
    from reins import decision, hpc_relay, map_builder, tfv6_guard
    from reins.decision.agy_decision import _build_prompt
    from reins.decision.prompts import format_telemetry
    from reins.map_lib import textmap

    # 1. find_rear_closing catches fast overtaking rear car, ignores oncoming & ahead & slow
    boxes = [
        {"class": "vehicle", "fwd": 12.0, "left": 0.0, "speed_mps": 20.0, "yaw_rel_deg": 0.0, "length_m": 4.5},
        {"class": "vehicle", "fwd": -14.0, "left": 2.4, "speed_mps": 14.0, "yaw_rel_deg": 175.0, "length_m": 4.5},  # opposite dir
        {"class": "vehicle", "fwd": -15.0, "left": 0.2, "speed_mps": 6.0, "yaw_rel_deg": 0.0, "length_m": 4.5},     # slower
        {"class": "vehicle", "fwd": -16.0, "left": 2.5, "speed_mps": 14.5, "yaw_rel_deg": 10.0, "length_m": 4.4},   # overtaking VW Golf
    ]
    rc = tfv6_guard.find_rear_closing(boxes, ego_speed_mps=8.0, ego_rear_m=2.45)
    assert rc is not None
    assert rc["gap_m"] == pytest.approx(11.3, abs=0.2)
    assert rc["closing_mps"] == pytest.approx(6.3, abs=0.2)
    assert rc["left_m"] == 2.5

    # 2. RearTracker catches wider overtaking flank (|left| <= 3.5m) + look-1 proximity & known-speed alerts
    rt = map_builder.RearTracker(ego_rear_m=2.5)
    # Look-1 close rear vehicle with unknown speed (gap = 12 - 2.5 - 2.2 = 7.3m <= 12m)
    a1 = rt.update([{"id": "c4", "cls": "vehicle", "fwd": -12.0, "left": 2.6, "length_m": 4.4, "speed_mps": None}], t=1.0, ego_speed=7.5)
    assert len(a1) == 1 and a1[0]["gap_m"] == 7.3 and a1[0]["left_m"] == 2.6 and a1[0]["closing_mps"] is None
    assert rt.latest_closing(now_t=2.5) is not None
    assert rt.latest_closing(now_t=6.0) is None   # stale after 4.0 s

    # Look-1 known-speed fast-closing vehicle emits closing_mps + ttc_s immediately
    rt2 = map_builder.RearTracker(ego_rear_m=2.5)
    a_known = rt2.update([{"id": "c7", "cls": "vehicle", "fwd": -20.0, "left": 2.4, "length_m": 4.4, "speed_mps": 15.0, "yaw_rel_deg": 5.0}], t=2.0, ego_speed=8.0)
    assert len(a_known) == 1 and a_known[0]["closing_mps"] >= 6.5 and a_known[0]["left_m"] == 2.4

    # 3. TextMap renders both proximity-only and measured rear alerts cleanly (full + delta save)
    m_prox = {"step": 10, "speed_mps": 7.5, "objects": [], "lane": {}, "cuts": [], "rear_alerts": a1}
    txt_prox = "\n".join(textmap.render(m_prox))
    assert "REAR: c4 gap 7.3m behind, left +2.6m (speed unmeasured)" in txt_prox
    m_meas = {"step": 11, "speed_mps": 8.0, "objects": [], "lane": {}, "cuts": [], "rear_alerts": a_known}
    txt_meas = "\n".join(textmap.render(m_meas))
    assert "REAR: c7 gap 15.3m, left +2.4m, closing +" in txt_meas

    # 4. format_telemetry & agy_decision prompt include rear_closing only when present
    assert "rear_closing" not in format_telemetry({"speed_mps": 8.0})
    ctx = format_telemetry({"speed_mps": 8.0, "rear_closing": rc})
    assert "rear_closing=gap:11.4m,closing:+6.3m/s,left:+2.5m" in ctx
    req_with = decision.DecisionRequest(images=[], context_text=ctx, questions=decision.prompts.DRIVING_WATCHDOG_QUESTIONS)
    req_without = decision.DecisionRequest(images=[], context_text="ego_speed=8.0m/s", questions=decision.prompts.DRIVING_WATCHDOG_QUESTIONS)
    assert "REAR TRAFFIC NOTE" in _build_prompt(req_with, [])
    assert "REAR TRAFFIC NOTE" not in _build_prompt(req_without, [])

    # 5. Relay forwards rear_closing from MapBuilder.rear_tracker into S1.5 request_decision telemetry
    fdir = tmp_path / "frames" / "frame_00020"
    fdir.mkdir(parents=True)
    (fdir / "CAM_FRONT.jpg").write_bytes(b"\xff\xd8front")

    class FakeRemoteRear:
        name = "sess_rear"
        retries = 0
        session = tmp_path

        def run(self, what, *args, stdin=""):
            req = json.loads(stdin)
            return {
                "daemon_s": 0.5,
                "reply": {
                    "ok": True,
                    "frames_dir": "/remote/sess_rear/frames/frame_00020",
                    "files": ["CAM_FRONT.jpg"],
                    "observe": {"step": 20, "sim_time": 2.5, "ego": {"speed_mps": 7.5}, "nav": {}},
                    "status": {"step": 20, "sim_time": 2.5, "speed_mps": 7.5},
                    "result": {
                        "reason": "ticks",
                        "ticks_advanced": req["max_ticks"],
                        "tfv6_cruise": {
                            "replan_calls": 10,
                            "min_speed_mps": 7.0,
                            "max_speed_mps": 7.5,
                            "last_target_speed_mps": 7.5,
                        },
                    },
                },
            }

    seen_telem = []
    fake_map_layer = types.SimpleNamespace(
        builder=types.SimpleNamespace(rear_tracker=rt),
        before_ask=lambda req: None,
        after_ask=lambda req, rep: (rep, 0.0),
    )
    log_io = (tmp_path / "relay_rear.jsonl").open("w")
    relay = hpc_relay.Relay(
        FakeRemoteRear(), "/remote/sess_rear", 0, log_io, map_layer=fake_map_layer,
        decision_addr="127.0.0.1:8786", guard_mode="decision", benchmark="alpasim",
    )
    def fake_req_dec(addr, front, back, telem, **kw):
        seen_telem.append(dict(telem))
        return {"ok": True, "action": "keep", "trigger": "", "detail": "ok"}

    with mock.patch("reins.tfv6_guard.request_decision", side_effect=fake_req_dec):
        relay.ask({"cmd": "flexfuser_cruise", "max_ticks": 40, "why": "cruise"})
    relay.server.close()
    log_io.close()
    assert len(seen_telem) == 1
    assert seen_telem[0].get("rear_closing", {}).get("gap_m") == 7.3
    assert seen_telem[0].get("rear_closing", {}).get("left_m") == 2.6






