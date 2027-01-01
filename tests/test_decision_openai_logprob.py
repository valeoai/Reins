import math

from reins.decision import create
from reins.decision.base import DecisionImage, DecisionRequest, QuestionSpec
from reins.decision.openai_logprob import OpenAILogprobBackend, _top_probs


def _choice(tops):
    return {"logprobs": {"content": [{"top_logprobs": [{"token": t, "logprob": math.log(p)} for t, p in tops]}]}}


def test_top_probs_normalises_spellings():
    probs = _top_probs(_choice([("Yes", 0.6), (" yes", 0.1), ("No", 0.2), ("no.", 0.05)]))
    assert round(probs["yes"], 3) == 0.7 and round(probs["no"], 3) == 0.25


def test_answers_bool_choice_score():
    b = OpenAILogprobBackend(base_urls="http://x/v1")
    a = b._answer(QuestionSpec("bool", "q"), {"yes": 0.3, "no": 0.6}, [])
    assert a.value is False and abs(a.probability - 1 / 3) < 1e-6
    keys = ["keep", "cautious", "wake"]
    c = b._answer(QuestionSpec("choice", "q", {k: k for k in keys}), {"a": 0.1, "c": 0.3}, keys)
    assert c.value == "wake" and abs(c.probabilities["wake"] - 0.75) < 1e-6
    s = b._answer(QuestionSpec("score", "q"), {"10": 0.5, "0": 0.5}, [])
    assert abs(s.value - 0.5) < 1e-6
    assert b._answer(QuestionSpec("bool", "q"), {}, []).probability == 0.5  # no yes/no token: undecided


def test_evaluate_round_robins_and_asks_every_question(monkeypatch):
    b = create("openai_logprob", model="m")
    b._urls = ["http://a/v1", "http://b/v1"]
    import itertools
    b._rr = itertools.cycle(b._urls)
    seen = []

    def fake_ask(url, messages):
        seen.append((url, messages[-1]["content"][-1]["text"]))
        return {"yes": 0.9, "no": 0.1}

    monkeypatch.setattr(b, "_ask", fake_ask)
    req = DecisionRequest(images=[DecisionImage("FRONT", b"\xff\xd8")], context_text="ctx",
                          questions={"q1": QuestionSpec("bool", "one?"), "q2": QuestionSpec("bool", "two?")})
    out = b.evaluate(req)
    assert set(out) == {"q1", "q2"} and all(v.value for v in out.values())
    b.evaluate(req)
    assert {u for u, _ in seen} == {"http://a/v1", "http://b/v1"}
