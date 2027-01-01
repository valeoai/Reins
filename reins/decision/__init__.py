"""Extensible registry for System-1.5 decision watchdog backends.

To add a new provider (e.g. OpenAI logprob classifier, vLLM/Qwen-VL, or a local VLM),
implement ``DecisionBackend`` in a sibling module and call ``register(name, factory)``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict

from reins.decision.base import (
    DecisionAnswer,
    DecisionBackend,
    DecisionImage,
    DecisionRequest,
    QuestionSpec,
)
from reins.decision.gemini_decision import GeminiDecisionBackend
from reins.decision.openai_logprob import OpenAILogprobBackend


class MockDecisionBackend:
    """Deterministic local backend for unit tests and offline dry runs."""

    name = "mock"

    def __init__(self, model: str = "mock-v0", fixed_answers: Dict[str, DecisionAnswer] | None = None) -> None:
        self.model = model
        self._fixed = dict(fixed_answers or {})
        self.calls: list[DecisionRequest] = []

    def evaluate(self, req: DecisionRequest) -> Dict[str, DecisionAnswer]:
        self.calls.append(req)
        if self._fixed:
            return {k: v for k, v in self._fixed.items() if k in req.questions}
        out: Dict[str, DecisionAnswer] = {}
        for qid, spec in req.questions.items():
            if spec.kind == "bool":
                out[qid] = DecisionAnswer(kind="bool", value=False, probability=0.01, probabilities={"true": 0.01, "false": 0.99}, confidence=0.99)
            elif spec.kind == "choice":
                keys = list(spec.criteria.keys()) if isinstance(spec.criteria, dict) else ["default"]
                probs = {k: (0.9 if i == 0 else 0.1 / max(1, len(keys) - 1)) for i, k in enumerate(keys)}
                out[qid] = DecisionAnswer(kind="choice", value=keys[0], probability=probs[keys[0]], probabilities=probs, confidence=probs[keys[0]])
            else:
                out[qid] = DecisionAnswer(kind="score", value=1.0, probability=0.9, confidence=0.9)
        return out


BACKENDS: Dict[str, Callable[..., DecisionBackend]] = {
    "gemini_decision": GeminiDecisionBackend,
    "openai_logprob": OpenAILogprobBackend,
    "mock": MockDecisionBackend,
}


def register(name: str, factory: Callable[..., DecisionBackend]) -> None:
    """Register a custom System-1.5 decision backend by name."""
    BACKENDS[name] = factory


def create(name: str, **kwargs: Any) -> DecisionBackend:
    if name not in BACKENDS:
        raise ValueError(f"unknown decision backend {name!r}; available: {sorted(BACKENDS)}")
    return BACKENDS[name](**kwargs)


__all__ = [
    "BACKENDS",
    "DecisionAnswer",
    "DecisionBackend",
    "DecisionImage",
    "DecisionRequest",
    "GeminiDecisionBackend",
    "MockDecisionBackend",
    "OpenAILogprobBackend",
    "QuestionSpec",
    "create",
    "register",
]
