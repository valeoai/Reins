"""Unit tests for the System-1.5 multimodal decision watchdog architecture."""
from __future__ import annotations

import base64
import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from reins import adapters, decision, decision_server, prompt, tfv6_guard
from reins.decision import DecisionAnswer, DecisionRequest, MockDecisionBackend
from reins.decision.gemini_decision import GeminiDecisionBackend, _to_gemini_questions
from reins.decision.prompts import (
    DRIVING_WATCHDOG_QUESTIONS,
    evaluate_routing_policy,
    format_telemetry,
)


def _ans_bool(p: float) -> DecisionAnswer:
    return DecisionAnswer(kind="bool", value=p >= 0.5, probability=p, probabilities={"true": p, "false": 1.0 - p}, confidence=max(p, 1.0 - p))


def _ans_choice(keep: float, caut: float, wake: float) -> DecisionAnswer:
    probs = {"keep_autopilot": keep, "cautious_autopilot": caut, "wake_system2": wake}
    best = max(probs, key=probs.get)
    return DecisionAnswer(kind="choice", value=best, probability=probs[best], probabilities=probs, confidence=probs[best])


def _clean_answers(**overrides) -> dict[str, DecisionAnswer]:
    base = {
        "emergency_vehicle": _ans_bool(0.01),
        "ood_obstacle": _ans_bool(0.02),
        "lane_blocked": _ans_bool(0.01),
        "readable_sign_or_text": _ans_bool(0.01),
        "high_conflict_merge": _ans_bool(0.02),
        "routing_action": _ans_choice(0.90, 0.06, 0.04),
    }
    base.update(overrides)
    return base


def test_question_suite_is_general_and_includes_readable_text():
    assert "readable_sign_or_text" in DRIVING_WATCHDOG_QUESTIONS
    assert "emergency_vehicle" in DRIVING_WATCHDOG_QUESTIONS
    assert "ood_obstacle" in DRIVING_WATCHDOG_QUESTIONS
    assert "lane_blocked" in DRIVING_WATCHDOG_QUESTIONS
    assert "high_conflict_merge" in DRIVING_WATCHDOG_QUESTIONS
    assert "routing_action" in DRIVING_WATCHDOG_QUESTIONS
    # Must remain benchmark-agnostic (no Fail2Drive-specific illusion question).
    assert "visual_illusion" not in DRIVING_WATCHDOG_QUESTIONS
    gq = _to_gemini_questions(DRIVING_WATCHDOG_QUESTIONS)
    assert gq["readable_sign_or_text"]["type"] == "noul"
    assert gq["routing_action"]["type"] == "choice"


def test_routing_policy_keep_cautious_and_wake():
    # Routine clear road -> keep autopilot.
    act, trig, _ = evaluate_routing_policy(_clean_answers())
    assert act == "keep" and trig == ""

    # Tight corridor / crowd -> cautious autopilot (no System-2 wake!).
    act, trig, det = evaluate_routing_policy(_clean_answers(routing_action=_ans_choice(0.10, 0.80, 0.10)))
    assert act == "cautious" and trig == "decision_cautious" and "cautious" in det

    # Marginal routine traffic (0.58 merge / 0.60 wake / 0.50 white van) -> keep autopilot (no false wake!).
    act, trig, _ = evaluate_routing_policy(
        _clean_answers(
            emergency_vehicle=_ans_bool(0.50),
            high_conflict_merge=_ans_bool(0.62),
            readable_sign_or_text=_ans_bool(0.70),
            routing_action=_ans_choice(0.35, 0.05, 0.60),
        )
    )
    assert act == "keep" and trig == ""

    # High-confidence emergency vehicle (>= 0.72) -> immediate wake; borderline 0.65 -> keep (no parked-police false wake).
    act_lo, trig_lo, _ = evaluate_routing_policy(_clean_answers(emergency_vehicle=_ans_bool(0.65)))
    assert act_lo == "keep" and trig_lo == ""
    act, trig, det = evaluate_routing_policy(_clean_answers(emergency_vehicle=_ans_bool(0.75)))
    assert act == "wake" and trig == "decision_wake" and "emergency_vehicle" in det

    # OOD obstacle -> immediate wake.
    act, trig, det = evaluate_routing_policy(_clean_answers(ood_obstacle=_ans_bool(0.73)))
    assert act == "wake" and trig == "decision_wake" and "ood_obstacle" in det

    # High-confidence actionable detour/message board -> immediate wake.
    act, trig, det = evaluate_routing_policy(_clean_answers(readable_sign_or_text=_ans_bool(0.88)))
    assert act == "wake" and trig == "decision_wake" and "readable_sign_or_text" in det

    # Physically blocked lane -> immediate wake.
    act, trig, det = evaluate_routing_policy(_clean_answers(lane_blocked=_ans_bool(0.80)))
    assert act == "wake" and trig == "decision_wake" and "lane_blocked" in det


def test_relative_cautious_cap_and_hard_route_spread():
    cfg = tfv6_guard.DECISION_GUARD_CFG
    # Decision mode uses high-floor cautious moderation: trims reckless >10 m/s speed without dropping below 8.5 m/s.
    assert cfg["cautious_speed_cap_enabled"] is True
    assert tfv6_guard.apply_cautious_cap(15.0, cfg) == pytest.approx(12.75)
    assert tfv6_guard.apply_cautious_cap(9.0, cfg) == pytest.approx(8.5)
    assert tfv6_guard.apply_cautious_cap(6.5, cfg) == pytest.approx(6.5)
    assert tfv6_guard.apply_cautious_cap(3.0, cfg) == pytest.approx(3.0)

    # Disabling cautious cap passes speeds through unchanged.
    cfg_off = {**cfg, "cautious_speed_cap_enabled": False}
    assert tfv6_guard.apply_cautious_cap(15.0, cfg_off) == pytest.approx(15.0)

    # Decision mode disables hard_route_spread so spatial spread is vetted by System 1.5 instead of waking on turns.
    assert cfg["hard_route_spread"] == 0.0
    trig_dec, _ = tfv6_guard.evaluate_guards(
        {"route_spread_m": 4.2, "speed_std_mps": 0.2, "member_speeds_mps": [10.0, 10.0, 10.0], "boxes": [], "bev_hazards": {}},
        speed_mps=10.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig_dec == "ensemble_uncertain"

    # Exception mode (no System 1.5) still keeps hard_route_spread=2.5 -> route_uncertain.
    trig_exc, det = tfv6_guard.evaluate_guards(
        {"route_spread_m": 4.2, "speed_std_mps": 0.2, "member_speeds_mps": [10.0, 10.0, 10.0], "boxes": [], "bev_hazards": {}},
        speed_mps=10.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=tfv6_guard.EXCEPTION_GUARD_CFG,
    )
    assert trig_exc == "route_uncertain" and "4.20m" in det


def test_curvature_speed_limit_ttc_hazard_and_off_route():
    import numpy as np
    from reins import tfv6_control

    # Straight road and gentle highway curve (R=80 m) -> no cap.
    straight = np.array([[float(i), 0.0] for i in range(1, 11)])
    assert tfv6_control.curvature_speed_limit(straight) is None
    gentle = np.array([[float(i), (i * i) / (2.0 * 80.0)] for i in range(1, 11)])
    assert tfv6_control.curvature_speed_limit(gentle) is None

    # Sharp 90-deg urban turn (R=10 m) -> capped around sqrt(4.2 * 10) ~= 6.48 m/s.
    sharp = np.array([[float(i), (i * i) / (2.0 * 10.0)] for i in range(1, 11)])
    v_lim = tfv6_control.curvature_speed_limit(sharp)
    assert v_lim is not None and 5.5 < v_lim < 7.5

    # TTC hazard: crossing vehicle into our straight path -> triggers protective brake.
    cfg = tfv6_guard.DECISION_GUARD_CFG
    hit = tfv6_guard.predict_ttc_hazard(
        straight, 8.0,
        [{"class": "vehicle", "fwd": 8.0, "left": -4.0, "yaw_rel_deg": 90.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 5.0, "score": 0.85}],
        cfg,
    )
    assert hit is not None and hit[0] <= 1.15

    # TTC hazard: parallel adjacent-lane oncoming car (left=+3.6 m) -> no false brake.
    no_hit = tfv6_guard.predict_ttc_hazard(
        straight, 10.0,
        [{"class": "vehicle", "fwd": 12.0, "left": 3.6, "yaw_rel_deg": 180.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 10.0, "score": 0.90}],
        cfg,
    )
    assert no_hit is None

    # TTC hazard: matched-speed lead car 10 m ahead -> no false brake.
    no_hit_lead = tfv6_guard.predict_ttc_hazard(
        straight, 10.0,
        [{"class": "vehicle", "fwd": 10.0, "left": 0.0, "yaw_rel_deg": 0.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 10.0, "score": 0.90}],
        cfg,
    )
    assert no_hit_lead is None

    # Off-route: curved-highway & approaching-90deg-bend sparse GPS chords -> ZERO false wakes.
    assert tfv6_guard.check_off_route(14.0, [45.0, 4.0], cfg) is None
    assert tfv6_guard.check_off_route(21.3, [52.6, -127.0], cfg) is None
    assert tfv6_guard.check_off_route(-39.1, [15.6, 150.3], cfg, tp_dist_increasing=False) is None
    assert tfv6_guard.check_off_route(-33.2, [103.9, 89.2], cfg, tp_dist_increasing=True) is None
    # Missed turn (route_lat=-11.5 m, tp_curr behind ego) -> wakes immediately.
    off_det = tfv6_guard.check_off_route(-11.5, [-8.0, -10.0], cfg)
    assert off_det is not None and "-11.5m" in off_det
    # Diverging wrong highway fork (route_23 step 432: route_lat=+12.8 m, tp_curr=[9.9,-109.4], dist increasing) -> wakes.
    fork_det = tfv6_guard.check_off_route(12.8, [9.9, -109.4], cfg, tp_dist_increasing=True)
    assert fork_det is not None and "+12.8m" in fork_det
    # Same angle while still approaching corner (dist decreasing) -> NO false wake.
    assert tfv6_guard.check_off_route(12.8, [9.9, -109.4], cfg, tp_dist_increasing=False) is None


def test_decision_stall_patience_and_emergency_box_filter():
    cfg = tfv6_guard.DECISION_GUARD_CFG
    # Routine 3-10s stop (e.g. stop sign / yield) does NOT wake S2 in decision mode (stall_ticks=240 = 12s).
    trig, _ = tfv6_guard.evaluate_guards(
        {"route_spread_m": 0.2, "speed_std_mps": 0.1, "member_speeds_mps": [0.0, 0.0, 0.0], "boxes": [], "bev_hazards": {}},
        speed_mps=0.0, cruise_stall_ticks=120, nav_maneuver=None, cfg=cfg,
    )
    assert trig is None

    # Genuine 12s stall (240 ticks) with no red light wakes S2.
    trig2, _ = tfv6_guard.evaluate_guards(
        {"route_spread_m": 0.2, "speed_std_mps": 0.1, "member_speeds_mps": [0.0, 0.0, 0.0], "boxes": [], "bev_hazards": {}},
        speed_mps=0.0, cruise_stall_ticks=240, nav_maneuver=None, cfg=cfg,
    )
    assert trig2 == "stalled"

    # Waiting 2-3 cars back in a red-light queue (red_light_fwd_m=32m <= stall_red_dist_m=45m) waits up to 30s (600t).
    trig3, _ = tfv6_guard.evaluate_guards(
        {"route_spread_m": 0.2, "speed_std_mps": 0.1, "member_speeds_mps": [0.0, 0.0, 0.0], "boxes": [], "bev_hazards": {"red_light_fwd_m": 32.0}},
        speed_mps=0.0, cruise_stall_ticks=300, nav_maneuver=None, cfg=cfg,
    )
    assert trig3 is None

    # Low-score, far-lateral, stationary parked, or receding behind `special` detections do NOT wake S2 in decision mode.
    trig4, _ = tfv6_guard.evaluate_guards(
        {"route_spread_m": 0.2, "speed_std_mps": 0.1, "member_speeds_mps": [8.0, 8.0, 8.0], "boxes": [
            {"class": "special", "fwd": 20.0, "left": 0.5, "score": 0.35, "speed_mps": 10.0, "length_m": 4.5, "width_m": 2.0},
            {"class": "special", "fwd": 15.0, "left": -11.5, "score": 0.85, "speed_mps": 10.0, "length_m": 4.5, "width_m": 2.0},
            # Parked police/fire vehicle at roadwork/accident ahead or already passed behind:
            {"class": "special", "fwd": 18.0, "left": -1.0, "score": 0.90, "speed_mps": 0.0, "length_m": 5.5, "width_m": 2.2},
            {"class": "special", "fwd": -26.8, "left": -4.5, "score": 0.92, "speed_mps": 0.2, "length_m": 5.5, "width_m": 2.2},
            # Moving emergency vehicle receding behind ego in opposite direction:
            {"class": "special", "fwd": -20.0, "left": 3.5, "score": 0.92, "speed_mps": 12.0, "yaw_rel_deg": 180.0, "length_m": 5.5, "width_m": 2.2},
        ], "bev_hazards": {}},
        speed_mps=8.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig4 is None

    # Moving rear-approaching emergency vehicle (closing from -45m at 16m/s) -> direct `hazard_ahead` wake
    # (front-camera S1.5 cannot reliably catch fast rear highway approaches).
    trig5, det5 = tfv6_guard.evaluate_guards(
        {"route_spread_m": 0.2, "speed_std_mps": 0.1, "member_speeds_mps": [8.0, 8.0, 8.0], "boxes": [
            {"class": "special", "fwd": -45.0, "left": 0.2, "score": 0.72, "speed_mps": 16.0, "yaw_rel_deg": 0.0, "length_m": 5.5, "width_m": 2.2},
        ], "bev_hazards": {}},
        speed_mps=8.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig5 == "hazard_ahead" and "special" in det5

    # Exception mode (no System 1.5) still hard-wakes on `special` boxes as `hazard_ahead`.
    trig6, det6 = tfv6_guard.evaluate_guards(
        {"route_spread_m": 0.2, "speed_std_mps": 0.1, "member_speeds_mps": [8.0, 8.0, 8.0], "boxes": [
            {"class": "special", "fwd": -18.0, "left": 0.2, "score": 0.72, "length_m": 5.5, "width_m": 2.2},
        ], "bev_hazards": {}},
        speed_mps=8.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=tfv6_guard.EXCEPTION_GUARD_CFG,
    )
    assert trig6 == "hazard_ahead" and "special" in det6


def test_v4_lane_blocked_deferral_plan_ttc_and_fast_off_route():
    import numpy as np

    cfg = tfv6_guard.DECISION_GUARD_CFG
    # 1. `lane_blocked`-only wake while actively moving (>= 2 m/s) -> deferred to cautious so S1 finishes 20 Hz overtake.
    assert tfv6_guard.should_defer_lane_blocked_wake({"action": "wake", "detail": "lane_blocked=0.82"}, 6.0, cfg) is True
    # Once ego slows/stops (< 2 m/s) before a real blockage -> wake immediately!
    assert tfv6_guard.should_defer_lane_blocked_wake({"action": "wake", "detail": "lane_blocked=0.82"}, 0.8, cfg) is False
    # Never defer OOD obstacles, emergency vehicles, or text signs! (Generic lane_blocked + routing=wake_system2 IS deferred while moving >= 2 m/s.)
    assert tfv6_guard.should_defer_lane_blocked_wake({"action": "wake", "detail": "ood_obstacle=0.75"}, 8.0, cfg) is False
    assert tfv6_guard.should_defer_lane_blocked_wake({"action": "wake", "detail": "lane_blocked=0.82, ood_obstacle=0.70"}, 8.0, cfg) is False
    assert tfv6_guard.should_defer_lane_blocked_wake({"action": "wake", "detail": "emergency_vehicle=0.72"}, 8.0, cfg) is False
    assert tfv6_guard.should_defer_lane_blocked_wake({"action": "wake", "detail": "lane_blocked=0.82, readable_sign_or_text=0.90"}, 8.0, cfg) is False
    assert tfv6_guard.should_defer_lane_blocked_wake({"action": "wake", "detail": "lane_blocked=0.82, routing=wake_system2(0.80)"}, 8.0, cfg) is True

    # 2. Moving-actor TTC guard for `apply_plan`: ignores stationary obstacles (creeping around walls/parked cars)
    #    but aborts on fast oncoming vehicle in our overtake path within 1.4 s.
    straight = np.array([[float(i), 0.0] for i in range(1, 20)])
    plan_cfg = {**cfg, "ttc_brake_s": cfg["plan_ttc_brake_s"], "ttc_min_ego_speed_mps": cfg["plan_ttc_min_ego_speed_mps"]}
    static_box = [{"class": "vehicle", "fwd": 5.0, "left": 0.0, "yaw_rel_deg": 0.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0, "score": 0.90}]
    assert tfv6_guard.predict_ttc_hazard(straight, 5.0, static_box, plan_cfg, min_actor_speed_mps=1.5) is None
    oncoming_box = [{"class": "vehicle", "fwd": 24.0, "left": 0.2, "yaw_rel_deg": 180.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 16.0, "score": 0.90}]
    hit = tfv6_guard.predict_ttc_hazard(straight, 6.0, oncoming_box, plan_cfg, min_actor_speed_mps=1.5)
    assert hit is not None and hit[0] <= 1.40

    # 3. Speed-adaptive off-route ticks: 10 at urban speed, 4 at highway speed (>= 12 m/s).
    assert tfv6_guard.effective_off_route_ticks(8.0, cfg) == 10
    assert tfv6_guard.effective_off_route_ticks(18.0, cfg) == 4

    # 4. Wait guard ignores stationary parked police car behind ego while waiting at red light.
    wt, _ = tfv6_guard.evaluate_wait_guards(
        {"boxes": [{"class": "special", "fwd": -15.0, "left": -1.0, "score": 0.9, "speed_mps": 0.0, "length_m": 5.0, "width_m": 2.2}], "bev_hazards": {"red_light_fwd_m": 12.0}},
    )
    assert wt is None


def test_backend_registry_extensibility():
    class DummyLogprobBackend:
        name = "dummy_logprob"

        def __init__(self, model: str = "qwen-vl-test") -> None:
            self.model = model

        def evaluate(self, req: DecisionRequest):
            return _clean_answers(ood_obstacle=_ans_bool(0.88))

    decision.register("dummy_logprob", DummyLogprobBackend)
    try:
        b = decision.create("dummy_logprob", model="qwen-vl-7b")
        assert b.name == "dummy_logprob" and b.model == "qwen-vl-7b"
        ans = b.evaluate(DecisionRequest(images=[], context_text="test", questions=DRIVING_WATCHDOG_QUESTIONS))
        assert ans["ood_obstacle"].probability == pytest.approx(0.88)
    finally:
        decision.BACKENDS.pop("dummy_logprob", None)


def test_gemini_backend_security_and_key_scrubbing(monkeypatch):
    monkeypatch.delenv("REINS_DECISION_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="REINS_DECISION_API_KEY is not set"):
        GeminiDecisionBackend()

    # Verify _scrub never leaks the key in error messages or repr.
    fake_secret = "SECRET_KEY_DO_NOT_LEAK_12345"
    obj = object.__new__(GeminiDecisionBackend)
    obj.model = "gemini-decision-2"
    obj._api_key_env = "REINS_DECISION_API_KEY"
    obj._key_fingerprint = fake_secret
    assert fake_secret not in repr(obj)
    assert fake_secret not in obj._scrub(f"Upstream error using {fake_secret} failed")
    assert "<REDACTED>" in obj._scrub(f"Upstream error using {fake_secret} failed")


def test_decision_server_http_roundtrip_and_request_helper():
    backend = MockDecisionBackend(fixed_answers=_clean_answers(ood_obstacle=_ans_bool(0.91)))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), decision_server.make_handler(backend))
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            health = json.loads(r.read())
        assert health["ok"] is True and health["backend"] == "mock"

        resp = tfv6_guard.request_decision(
            f"127.0.0.1:{port}",
            front_jpg=b"\xff\xd8\xff\xd9",
            back_jpg=b"\xff\xd8\xff\xd9",
            telemetry={"speed_mps": 6.5, "nav_command": "LANEFOLLOW"},
        )
        assert resp["ok"] is True
        assert resp["action"] == "wake"
        assert resp["trigger"] == "decision_wake"
        assert "ood_obstacle=0.91" in resp["detail"]
        assert len(backend.calls) == 1
        assert len(backend.calls[0].images) == 2
        assert "ego_speed=6.5m/s" in backend.calls[0].context_text
    finally:
        srv.shutdown()
        srv.server_close()


def test_decision_guard_mode_config_and_prompts():
    assert "decision" in tfv6_guard.GUARD_MODES
    cfg = tfv6_guard.DECISION_GUARD_CFG
    assert cfg["vet_uncertainty"] is True
    assert cfg["vet_emergency"] is True
    assert cfg["emergency_require_moving"] is True
    assert cfg["decision_every_ticks"] == 20
    assert cfg["wake_on_emergency"] is True
    assert cfg["wake_on_signal"] is False

    gem = adapters.get("gemini")
    p_dec = prompt.build_stateless_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True, guard_mode="decision",
    )
    assert "decision_wake" in p_dec and "System-1.5" in p_dec and "plan_guard:ttc_hazard" in p_dec
    c_dec = prompt.build_stateless_continuation_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True, guard_mode="decision",
    )
    assert "System-1.5" in c_dec and "plan_guard:ttc_hazard" in c_dec
    assert "ego_speed=8.0m/s" in format_telemetry({"speed_mps": 8.0, "nav_command": "LEFT"})


def test_lead_route_planner_multilane_resync_and_loop_safety():
    """2-lane highway overtake (>5 m lat) must resync monotonically without snapping onto opposing loop legs."""
    import numpy as np
    from reins.tfv6_control import LeadRoutePlanner

    # Straight 200 m highway with sparse 25 m GPS waypoints, then a U-turn return leg 8 m offset.
    outbound = [[float(x), 0.0] for x in range(0, 201, 25)]
    returning = [[float(x), 8.0] for x in range(200, -1, -25)]
    pts = np.asarray(outbound + returning, dtype=np.float64)
    opts = ["LANEFOLLOW"] * len(pts)
    planner = LeadRoutePlanner(pts, opts)

    # Ego drives in an adjacent lane 8.5 m laterally (> 5 m pop_distance) heading East (yaw=0 deg).
    for x in (10.0, 30.0, 60.0, 100.0, 130.0):
        planner.update((x, -8.5), ego_yaw_deg=0.0)
    # Planner must have monotonically advanced near x=100..125 (head_idx >= 4), NOT frozen at 0!
    assert planner.head_idx >= 4, f"planner froze at head_idx={planner.head_idx}"
    assert planner.head_idx < len(outbound), f"planner snapped onto opposing return leg: head_idx={planner.head_idx}"


def test_rear_approaching_special_wakes_directly_while_front_vets():
    """Moving rear-approaching special wakes directly; front moving special routes to System-1.5 vetting."""
    from reins import tfv6_guard

    cfg = dict(tfv6_guard.DECISION_GUARD_CFG)
    rear_fast = {
        "class": "special", "score": 0.85, "fwd": -18.0, "left": 0.5,
        "length_m": 4.8, "width_m": 2.0, "speed_mps": 24.0, "yaw_rel_deg": 0.0,
    }
    trig, _ = tfv6_guard.evaluate_guards(
        {"boxes": [rear_fast], "bev_hazards": {}},
        speed_mps=18.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "hazard_ahead"

    front_moving = {
        "class": "special", "score": 0.85, "fwd": 18.0, "left": 0.5,
        "length_m": 4.8, "width_m": 2.0, "speed_mps": 8.0, "yaw_rel_deg": 180.0,
    }
    trig_f, _ = tfv6_guard.evaluate_guards(
        {"boxes": [front_moving], "bev_hazards": {}},
        speed_mps=8.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig_f == "emergency_suspect"


def test_defer_moving_routing_and_manual_safety_shield():
    """Verify moving routing/lane_blocked deferral and 5 Hz S2 pedestrian + lead-car safety shield."""
    import numpy as np
    from reins import tfv6_guard

    cfg = dict(tfv6_guard.DECISION_GUARD_CFG)
    assert tfv6_guard.should_defer_lane_blocked_wake(
        {"action": "wake", "detail": "lane_blocked=0.80, routing=wake_system2(0.81)"}, 5.0, cfg
    )
    assert not tfv6_guard.should_defer_lane_blocked_wake(
        {"action": "wake", "detail": "ood_obstacle=0.80, routing=wake_system2(0.81)"}, 5.0, cfg
    )

    straight = np.asarray([[3.0, 0.0], [8.0, 0.0], [15.0, 0.0], [25.0, 0.0]], dtype=np.float64)
    # 1. Slow/walking pedestrian ahead triggers pedestrian_hazard even at low ego speed (2.5 m/s).
    ped = {
        "class": "walker", "score": 0.80, "fwd": 4.5, "left": 0.2,
        "length_m": 0.8, "width_m": 0.8, "speed_mps": 0.4, "yaw_rel_deg": 90.0,
    }
    hit_ped = tfv6_guard.predict_manual_safety_hazard(straight, 2.5, [ped], cfg)
    assert hit_ped is not None and hit_ped[0] == "pedestrian_hazard"

    # 2. Stopped lead car ahead triggers lead_vehicle_hazard at 10 m/s, but allows low-speed 3.0 m/s creeping!
    stopped_car = {
        "class": "vehicle", "score": 0.90, "fwd": 10.0, "left": 0.0,
        "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0, "yaw_rel_deg": 0.0,
    }
    hit_lead = tfv6_guard.predict_manual_safety_hazard(straight, 10.0, [stopped_car], cfg)
    assert hit_lead is not None and hit_lead[0] == "lead_vehicle_hazard"
    assert tfv6_guard.predict_manual_safety_hazard(straight, 3.0, [stopped_car], cfg) is None

    # 3. Adjacent-lane stopped car does NOT false-abort at 10 m/s.
    adj_car = {**stopped_car, "left": 3.4}
    assert tfv6_guard.predict_manual_safety_hazard(straight, 10.0, [adj_car], cfg) is None

