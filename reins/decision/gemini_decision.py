"""Gemini Decisions API backend (`gemini-decision-2` via `google-genai >= 3.2.0`).

Security: reads its API key strictly from ``REINS_DECISION_API_KEY`` (isolated from
``GEMINI_API_KEY`` so it never alters Antigravity CLI auth) and scrubs the key from any
propagated error strings.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List

from reins.decision.base import DecisionAnswer, DecisionRequest, QuestionSpec


def _to_gemini_questions(questions: Dict[str, QuestionSpec]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for qid, spec in questions.items():
        if spec.kind == "bool":
            out[qid] = {"type": "noul", "instructions": spec.instructions}
        elif spec.kind == "choice":
            if not isinstance(spec.criteria, dict) or not spec.criteria:
                raise ValueError(f"choice question {qid!r} requires a non-empty dict of criteria")
            out[qid] = {
                "type": "choice",
                "instructions": spec.instructions,
                "criteria": dict(spec.criteria),
            }
        elif spec.kind == "score":
            if not isinstance(spec.criteria, list) or not spec.criteria:
                raise ValueError(f"score question {qid!r} requires a non-empty list of criteria")
            out[qid] = {
                "type": "score",
                "instructions": spec.instructions,
                "criteria": list(spec.criteria),
            }
        else:
            raise ValueError(f"unsupported question kind {spec.kind!r}")
    return out


class GeminiDecisionBackend:
    """Stateless multimodal System-1.5 classifier backed by Google's Decisions API."""

    name = "gemini_decision"

    def __init__(
        self,
        model: str = "gemini-decision-2",
        api_key_env: str = "REINS_DECISION_API_KEY",
        api_version: str = "v1beta",
    ) -> None:
        self.model = model
        self._api_key_env = api_key_env
        self._api_version = api_version
        key = os.environ.get(api_key_env, "").strip()
        if not key:
            raise RuntimeError(
                f"{api_key_env} is not set (source ~/.config/reins/secrets.env before starting decision_server.py)"
            )
        self._key_fingerprint = key
        try:
            from google import genai
        except ImportError as exc:
            raise RuntimeError(
                "google-genai>=3.2.0 is required for gemini_decision (run inside .venv-decision)"
            ) from exc
        self._client = genai.Client(api_key=key, http_options={"api_version": api_version})

    def __repr__(self) -> str:
        return f"GeminiDecisionBackend(model={self.model!r}, api_key_env={self._api_key_env!r})"

    def _scrub(self, text: str) -> str:
        return text.replace(self._key_fingerprint, "<REDACTED>") if self._key_fingerprint else text

    def evaluate(self, req: DecisionRequest) -> Dict[str, DecisionAnswer]:
        items: List[Dict[str, Any]] = []
        if req.context_text:
            items.append({"type": "text", "text": req.context_text})
        for idx, img in enumerate(req.images, start=1):
            items.append({"type": "text", "text": f"Image {idx} ({img.label}):"})
            items.append({
                "type": "image",
                "data": img.data,
                "mime_type": img.mime_type,
                "resolution": img.resolution,
            })
        g_questions = _to_gemini_questions(req.questions)
        try:
            resp = self._client.decisions.create(
                model=self.model,
                input=items,
                questions=g_questions,
            )
        except Exception as exc:
            raise RuntimeError(f"gemini decisions API error: {self._scrub(str(exc))}") from None

        out: Dict[str, DecisionAnswer] = {}
        for qid, spec in req.questions.items():
            raw = resp.answers.get(qid)
            if raw is None:
                continue
            conf = float(getattr(raw, "confidence", 0.0) or 0.0)
            if spec.kind == "bool":
                p = float(getattr(raw, "noul", 0.0) or 0.0)
                out[qid] = DecisionAnswer(
                    kind="bool", value=bool(p >= 0.5), probability=p,
                    probabilities={"true": p, "false": 1.0 - p}, confidence=conf,
                )
            elif spec.kind == "choice":
                choice = str(getattr(raw, "choice", ""))
                probs = {str(k): float(v) for k, v in (getattr(raw, "probabilities", None) or {}).items()}
                out[qid] = DecisionAnswer(
                    kind="choice", value=choice, probability=float(probs.get(choice, conf)),
                    probabilities=probs, confidence=conf,
                )
            elif spec.kind == "score":
                score = float(getattr(raw, "score", 0.0) or 0.0)
                probs = {str(k): float(v) for k, v in (getattr(raw, "probabilities", None) or {}).items()}
                out[qid] = DecisionAnswer(
                    kind="score", value=score, probability=conf,
                    probabilities=probs, confidence=conf,
                )
        return out
