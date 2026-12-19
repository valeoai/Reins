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

    # High-confidence emergency vehicle -> immediate wake.
    act, trig, det = evaluate_routing_policy(_clean_answers(emergency_vehicle=_ans_bool(0.65)))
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
    # Fast arterial/highway (15 m/s) -> 0.85x = 12.75 m/s (stays above CARLA 80% min-speed threshold).
    assert tfv6_guard.apply_cautious_cap(15.0, cfg) == pytest.approx(12.75)
    assert tfv6_guard.apply_cautious_cap(8.0, cfg) == pytest.approx(6.8)
    # Slow tight urban street (6.5 m/s) -> capped gently at 5.5 m/s.
    assert tfv6_guard.apply_cautious_cap(6.5, cfg) == pytest.approx(5.5)
    assert tfv6_guard.apply_cautious_cap(3.0, cfg) == pytest.approx(3.0)

    # Severe spatial fork disagreement (>= 2.5 m) returns `route_uncertain` (bypasses VLM suppression).
    trig, det = tfv6_guard.evaluate_guards(
        {"route_spread_m": 4.2, "speed_std_mps": 0.2, "member_speeds_mps": [10.0, 10.0, 10.0], "boxes": [], "bev_hazards": {}},
        speed_mps=10.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig == "route_uncertain" and "4.20m" in det

    # Mild route spread (1.5 m) still returns `ensemble_uncertain` (vetted by System 1.5).
    trig2, _ = tfv6_guard.evaluate_guards(
        {"route_spread_m": 1.5, "speed_std_mps": 0.2, "member_speeds_mps": [10.0, 10.0, 10.0], "boxes": [], "bev_hazards": {}},
        speed_mps=10.0, cruise_stall_ticks=0, nav_maneuver=None, cfg=cfg,
    )
    assert trig2 == "ensemble_uncertain"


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
    assert cfg["decision_every_ticks"] == 20
    assert cfg["wake_on_emergency"] is True
    assert cfg["wake_on_signal"] is False

    gem = adapters.get("gemini")
    p_dec = prompt.build_stateless_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True, guard_mode="decision",
    )
    assert "decision_wake" in p_dec and "System-1.5" in p_dec
    c_dec = prompt.build_stateless_continuation_prefix(
        gem, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
        max_context=95000, guarded_cruise=True, guard_mode="decision",
    )
    assert "System-1.5" in c_dec
    assert "ego_speed=8.0m/s" in format_telemetry({"speed_mps": 8.0, "nav_command": "LEFT"})
