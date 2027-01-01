"""System-1.5 decision backend for an OpenAI-compatible vision model (e.g. Qwen3.8-27B on vLLM).

Each question is one chat request carrying the same context text and labeled camera frames, asked in
non-thinking mode for a single-token answer; the answer's probability comes from the token logprobs:

- bool:   P(yes) / (P(yes) + P(no)) over the "yes"/"no" spellings among the top logprobs;
- choice: the options are lettered A, B, ...; the letters' probabilities, normalised;
- score:  a digit 0-10; the expected value / 10.

The questions of one request run concurrently, so the shared prefix (context + images) is computed once
by the server's prefix cache. Endpoints: REINS_DECISION_BASE_URLS (comma-separated, round-robin per
request; default http://127.0.0.1:8000/v1), key REINS_DECISION_OPENAI_API_KEY (default "EMPTY").
"""
from __future__ import annotations

import base64
import concurrent.futures as cf
import itertools
import json
import math
import os
import string
import threading
import urllib.request
from typing import Any, Dict, List, Tuple

from reins.decision.base import DecisionAnswer, DecisionRequest, QuestionSpec

SYSTEM = ("You are a fast, careful driving-scene classifier for an autonomous car. Look at the camera "
          "images and the telemetry, then answer the question exactly in the requested format.")
YES = {"yes", "y", "true"}
NO = {"no", "n", "false"}


def _top_probs(choice: Dict[str, Any]) -> Dict[str, float]:
    """{normalised token text: probability} summed over the first generated token's top logprobs."""
    content = ((choice.get("logprobs") or {}).get("content") or [])
    if not content:
        return {}
    out: Dict[str, float] = {}
    for alt in content[0].get("top_logprobs") or []:
        tok = str(alt.get("token", "")).strip().strip(".,:;\"'").lower()
        if tok:
            out[tok] = out.get(tok, 0.0) + math.exp(float(alt.get("logprob", -1e9)))
    return out


class OpenAILogprobBackend:
    name = "openai_logprob"

    def __init__(self, model: str = "qwen3.8-27b", base_urls: str = "", api_key: str = "",
                 timeout: float = 10.0, top_logprobs: int = 20) -> None:
        self.model = model
        urls = base_urls or os.environ.get("REINS_DECISION_BASE_URLS", "http://127.0.0.1:8000/v1")
        self._urls = [u.strip().rstrip("/") for u in urls.split(",") if u.strip()]
        self._key = api_key or os.environ.get("REINS_DECISION_OPENAI_API_KEY", "EMPTY")
        self._timeout = timeout
        self._top = top_logprobs
        self._rr = itertools.cycle(self._urls)
        self._lock = threading.Lock()
        self._pool = cf.ThreadPoolExecutor(max_workers=16)
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def __repr__(self) -> str:
        return f"OpenAILogprobBackend(model={self.model!r}, base_urls={self._urls!r})"

    # -- prompts -----------------------------------------------------------------------------------
    @staticmethod
    def _question_text(spec: QuestionSpec) -> Tuple[str, List[str]]:
        """The question's text and, for a choice, the option keys in letter order."""
        if spec.kind == "bool":
            return f"Question: {spec.instructions}\nAnswer with exactly one word: yes or no.", []
        if spec.kind == "choice":
            crit = spec.criteria or {}
            keys = list(crit.keys()) if isinstance(crit, dict) else list(crit)
            lines = [f"{string.ascii_uppercase[i]}. {k}" + (f": {crit[k]}" if isinstance(crit, dict) else "")
                     for i, k in enumerate(keys)]
            return (f"Question: {spec.instructions}\nOptions:\n" + "\n".join(lines) +
                    "\nAnswer with exactly one letter."), keys
        return (f"Question: {spec.instructions}\nAnswer with exactly one integer from 0 (lowest) to 10 "
                "(highest)."), []

    def _messages(self, req: DecisionRequest, question: str) -> List[Dict[str, Any]]:
        parts: List[Dict[str, Any]] = []
        if req.context_text:
            parts.append({"type": "text", "text": req.context_text})
        for idx, img in enumerate(req.images, start=1):
            parts.append({"type": "text", "text": f"Image {idx} ({img.label}):"})
            parts.append({"type": "image_url", "image_url": {
                "url": f"data:{img.mime_type};base64,{base64.b64encode(img.data).decode()}"}})
        parts.append({"type": "text", "text": question})
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": parts}]

    def _ask(self, url: str, messages: List[Dict[str, Any]]) -> Dict[str, float]:
        body = {"model": self.model, "messages": messages, "max_tokens": 1, "temperature": 0.0,
                "logprobs": True, "top_logprobs": self._top,
                "chat_template_kwargs": {"enable_thinking": False}}
        r = urllib.request.Request(f"{url}/chat/completions", json.dumps(body).encode(),
                                   {"Content-Type": "application/json", "Authorization": f"Bearer {self._key}"})
        with self._opener.open(r, timeout=self._timeout) as resp:
            out = json.loads(resp.read())
        return _top_probs(out["choices"][0])

    # -- answers -----------------------------------------------------------------------------------
    @staticmethod
    def _answer(spec: QuestionSpec, probs: Dict[str, float], keys: List[str]) -> DecisionAnswer:
        if spec.kind == "bool":
            py = sum(v for k, v in probs.items() if k in YES)
            pn = sum(v for k, v in probs.items() if k in NO)
            p = py / (py + pn) if py + pn > 0 else 0.5
            return DecisionAnswer(kind="bool", value=bool(p >= 0.5), probability=p,
                                  probabilities={"true": p, "false": 1.0 - p}, confidence=max(p, 1.0 - p))
        if spec.kind == "choice":
            raw = {keys[i]: probs.get(string.ascii_lowercase[i], 0.0) for i in range(len(keys))}
            tot = sum(raw.values())
            dist = {k: (v / tot if tot > 0 else 1.0 / max(1, len(keys))) for k, v in raw.items()}
            best = max(dist, key=dist.get) if dist else ""
            return DecisionAnswer(kind="choice", value=best, probability=dist.get(best, 0.0),
                                  probabilities=dist, confidence=dist.get(best, 0.0))
        digits = {int(k): v for k, v in probs.items() if k.isdigit() and 0 <= int(k) <= 10}
        tot = sum(digits.values())
        score = sum(k * v for k, v in digits.items()) / tot / 10.0 if tot > 0 else 0.5
        conf = max(digits.values()) / tot if tot > 0 else 0.0
        return DecisionAnswer(kind="score", value=score, probability=conf,
                              probabilities={str(k): v / tot for k, v in digits.items()} if tot else {},
                              confidence=conf)

    def evaluate(self, req: DecisionRequest) -> Dict[str, DecisionAnswer]:
        with self._lock:
            url = next(self._rr)
        jobs = {}
        for qid, spec in req.questions.items():
            text, keys = self._question_text(spec)
            jobs[qid] = (spec, keys, self._pool.submit(self._ask, url, self._messages(req, text)))
        out: Dict[str, DecisionAnswer] = {}
        for qid, (spec, keys, fut) in jobs.items():
            try:
                out[qid] = self._answer(spec, fut.result(), keys)
            except Exception as exc:  # one failed question must not hide the others
                raise RuntimeError(f"openai_logprob: question {qid!r} failed: {exc}") from None
        return out
