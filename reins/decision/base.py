"""Provider-agnostic schema and protocol for System-1.5 multimodal decision watchdogs.

Backends (Gemini Decisions API, OpenAI/vLLM logprob classifiers, local VLMs, or mock test
backends) implement ``DecisionBackend.evaluate(req)`` and return calibrated ``DecisionAnswer``
objects without exposing provider-specific SDK types to the driving harness.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Protocol, Union, runtime_checkable

QuestionKind = Literal["bool", "choice", "score"]


@dataclass(frozen=True)
class QuestionSpec:
    """One structured question evaluated against the shared multimodal input."""

    kind: QuestionKind
    instructions: str
    criteria: Optional[Union[Dict[str, str], List[str]]] = None


@dataclass(frozen=True)
class DecisionImage:
    """One labeled camera frame included in a decision request."""

    label: str
    data: bytes
    mime_type: str = "image/jpeg"
    resolution: str = "medium"


@dataclass(frozen=True)
class DecisionRequest:
    """Shared multimodal state + typed question suite evaluated in one pass."""

    images: List[DecisionImage]
    context_text: str
    questions: Dict[str, QuestionSpec]


@dataclass(frozen=True)
class DecisionAnswer:
    """Calibrated provider-agnostic answer for one ``QuestionSpec``."""

    kind: QuestionKind
    value: Any
    probability: float
    probabilities: Dict[str, float] = field(default_factory=dict)
    confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "value": self.value,
            "probability": round(float(self.probability), 4),
            "probabilities": {k: round(float(v), 4) for k, v in self.probabilities.items()},
            "confidence": round(float(self.confidence), 4),
        }


@runtime_checkable
class DecisionBackend(Protocol):
    """Minimal interface any System-1.5 decision provider implements."""

    name: str
    model: str

    def evaluate(self, req: DecisionRequest) -> Dict[str, DecisionAnswer]:
        ...
