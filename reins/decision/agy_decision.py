"""Google Antigravity CLI (`agy`) backend for System-1.5 multimodal decision watchdogs.

Runs a fast, stateless, JSON-schema-constrained turn via `agy --model gemini-helium-low`
using the user's existing Antigravity login (no separate ``REINS_DECISION_API_KEY`` needed).

Security & isolation:
- Each call writes ONLY the incoming camera JPEGs into a fresh temporary directory and passes a
  strict `--settings` file that denies every built-in tool except ``read_file`` on that temp dir.
- Never mounts the repository, session logs, or private benchmark files.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from reins.decision.base import DecisionAnswer, DecisionRequest, QuestionSpec


def _build_json_schema(questions: Dict[str, QuestionSpec]) -> Dict[str, Any]:
    props: Dict[str, Any] = {}
    required: List[str] = []
    for qid, spec in questions.items():
        if spec.kind == "bool":
            props[qid] = {"type": "number", "minimum": 0.0, "maximum": 1.0}
            required.append(qid)
        elif spec.kind == "choice":
            choices = list(spec.criteria.keys()) if isinstance(spec.criteria, dict) else ["keep_autopilot"]
            props[qid] = {"type": "string", "enum": choices}
            required.append(qid)
            prob_props = {c: {"type": "number", "minimum": 0.0, "maximum": 1.0} for c in choices}
            props[f"{qid}_probs"] = {
                "type": "object",
                "properties": prob_props,
                "required": choices,
            }
            required.append(f"{qid}_probs")
        elif spec.kind == "score":
            props[qid] = {"type": "number"}
            required.append(qid)
    props["reason"] = {"type": "string"}
    required.append("reason")
    return {"type": "object", "properties": props, "required": required}


def _build_prompt(req: DecisionRequest, image_paths: List[tuple[str, Path, str]]) -> str:
    lines: List[str] = [
        "You are a fast System-1.5 driving safety watchdog supervising a closed-loop neural autopilot.",
        "Read ALL camera images below in one parallel batch using `read_file` with the requested `ImageOptions.MediaResolution`.",
        "Camera frames:",
    ]
    has_ribbon = False
    for label, path, res in image_paths:
        if "RIBBON" in label.upper() or "OVERLAY" in label.upper():
            has_ribbon = True
        lines.append(f"- {label} (MediaResolution={res}): {path}")
    if has_ribbon:
        lines.append("")
        lines.append(
            "IMPORTANT OVERLAY GUIDE: The FRONT image has a CYAN RIBBON projected in exact 3D onto the road "
            "showing the System-1 autopilot's planned path WITH the car's actual left and right body edges "
            "(±half_width_m, cross-bars every 3 m). Yellow X markers show the route (often 20-80 m ahead). "
            "Carefully inspect whether either cyan body-edge rail clearly crosses onto a physical curb, "
            "raised median island, sidewalk, grass, oncoming lane, or clips a vehicle/pedestrian/obstacle — "
            "if it does (or misses an imminent turn < 15 m away), set `routing_action=\"wake_system2\"` with "
            "`wake_system2 >= 0.70`. Note: flat-road projection has ~0.2 m parallax on road crowns/slopes, "
            "and the cyan ribbon only spans the next ~2.5 s while distant yellow X markers curve further "
            "ahead — so do NOT wake merely because a cyan rail lightly grazes a painted lane stripe on a "
            "straight open road (`planned_turn < 10 deg`, `|corridor_lat| < 1.2 m`), because distant "
            "yellow markers (> 20 m ahead) bend beyond the ribbon while ego safely follows its lane/lead car, "
            "or on a highway when yellow X markers sit off-road on a hard shoulder/grass outside a solid "
            "white edge line while the cyan ribbon stays centered inside the real travel lane."
        )
    if req.context_text:
        lines.append("")
        lines.append(req.context_text)
        if "rear_closing=" in req.context_text or "rear_vehicle=" in req.context_text:
            lines.append(
                "REAR TRAFFIC NOTE: A vehicle is close or closing fast behind ego (verify REAR cameras). "
                "Do NOT choose `cautious_autopilot` merely to slow down in front of a fast-closing rear "
                "vehicle on an open lane; only slow/wake if a forward hazard or off-road risk requires it."
            )
    lines.append("")
    lines.append("Answer every question below with calibrated probabilities in [0.0, 1.0] (0.0 = definitely false, 1.0 = definitely true):")
    for qid, spec in req.questions.items():
        if spec.kind == "bool":
            lines.append(f"- `{qid}` (float 0..1): {spec.instructions}")
        elif spec.kind == "choice" and isinstance(spec.criteria, dict):
            lines.append(f"- `{qid}` (one of {list(spec.criteria.keys())}) and `{qid}_probs` (probabilities summing to ~1.0): {spec.instructions}")
            for ck, cv in spec.criteria.items():
                lines.append(f"  * `{ck}`: {cv}")
        elif spec.kind == "score":
            lines.append(f"- `{qid}` (number): {spec.instructions}")
    lines.append("")
    lines.append("Return ONLY the JSON object matching the schema. Be concise in `reason` (<= 20 words).")
    return "\n".join(lines)


def _extract_payload(stdout: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """Parse `agy --output-format json` stdout into `(structured_payload, usage_dict)`."""
    raw = stdout.strip()
    if not raw:
        raise RuntimeError("agy returned empty output")
    outer = json.loads(raw)
    usage = outer.get("usage") if isinstance(outer, dict) and isinstance(outer.get("usage"), dict) else {}
    if isinstance(outer, dict) and isinstance(outer.get("structured_output"), dict):
        return outer["structured_output"], usage
    resp = outer.get("response") if isinstance(outer, dict) else None
    if isinstance(resp, dict):
        return resp, usage
    if isinstance(resp, str):
        text = resp.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
        return json.loads(text), usage
    if isinstance(outer, dict):
        return outer, usage
    raise RuntimeError(f"unexpected agy JSON shape: {type(outer).__name__}")


def _clamp01(v: Any) -> float:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return 0.0
    if x != x:  # NaN
        return 0.0
    return max(0.0, min(1.0, x))


class AgyDecisionBackend:
    """Stateless multimodal System-1.5 watchdog backed by Antigravity CLI (`agy`)."""

    name = "agy_decision"
    # Self-reported JSON probabilities from Helium Low are conservative (~0.60-0.70 on clear wakes),
    # unlike gemini-decision-2 logprobs (calibrated for 0.75).
    default_thresholds: Dict[str, float] = {
        "wake_system2": 0.55,
        "cautious_autopilot": 0.50,
    }

    def __init__(
        self,
        model: str = "gemini-helium-low",
        cli: str = "agy",
        timeout_s: float = 45.0,
        max_concurrent: int = 8,
    ) -> None:
        self.model = model
        self.cli = cli
        self.timeout_s = float(timeout_s)
        if not shutil.which(self.cli):
            raise RuntimeError(f"{self.cli!r} is not on PATH")
        self._sem = threading.Semaphore(max(1, int(max_concurrent)))
        self._tls = threading.local()

    @property
    def last_usage(self) -> Dict[str, Any]:
        return dict(getattr(self._tls, "last_usage", None) or {})

    @property
    def last_reason(self) -> str:
        return str(getattr(self._tls, "last_reason", "") or "")

    def evaluate(self, req: DecisionRequest) -> Dict[str, DecisionAnswer]:
        schema = _build_json_schema(req.questions)
        with tempfile.TemporaryDirectory(prefix="reins-s15-") as td:
            root = Path(td).resolve()
            img_dir = root / "imgs"
            img_dir.mkdir()
            image_paths: List[tuple[str, Path, str]] = []
            for idx, img in enumerate(req.images):
                ext = ".png" if "png" in (img.mime_type or "").lower() else ".jpg"
                p = img_dir / f"cam_{idx}{ext}"
                p.write_bytes(img.data)
                res = img.resolution if img.resolution in ("low", "medium", "high") else "low"
                image_paths.append((img.label, p, res))

            settings = {
                "agentMode": "",
                "toolPermission": "request-review",
                "allowNonWorkspaceAccess": False,
                "enableTerminalSandbox": False,
                "disableSlashCommands": True,
                "trustedWorkspaces": [str(img_dir)],
                "permissions": {
                    "allow": [f"read_file({img_dir})"],
                    "deny": [
                        "command(*)", "unsandboxed(*)", "write_file(*)", "edit_file(*)",
                        "list_dir(*)", "grep_search(*)", "find_by_name(*)",
                        "read_url(*)", "execute_url(*)", "download_url(*)", "search_web(*)",
                        "invoke_subagent(*)", "run_workflow(*)", "swarm(*)",
                    ],
                },
            }
            settings_path = root / "settings.json"
            settings_path.write_text(json.dumps(settings))
            prompt = _build_prompt(req, image_paths)
            cmd = [
                self.cli,
                "--model", self.model,
                "--output-format", "json",
                "--json-schema", json.dumps(schema),
                "--disable-slash-commands",
                "--settings", str(settings_path),
                "-p", prompt,
            ]
            env = {k: v for k, v in os.environ.items() if k != "REINS_DECISION_API_KEY"}
            with self._sem:
                proc = subprocess.run(
                    cmd,
                    cwd=str(img_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_s,
                )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(f"agy_decision failed (rc={proc.returncode}): {err}")
            payload, usage = _extract_payload(proc.stdout)
            self._tls.last_usage = usage
            self._tls.last_reason = str(payload.get("reason") or "")

        out: Dict[str, DecisionAnswer] = {}
        for qid, spec in req.questions.items():
            if spec.kind == "bool":
                p = _clamp01(payload.get(qid, 0.0))
                out[qid] = DecisionAnswer(
                    kind="bool",
                    value=bool(p >= 0.5),
                    probability=p,
                    probabilities={"true": p, "false": 1.0 - p},
                    confidence=max(p, 1.0 - p),
                )
            elif spec.kind == "choice":
                choices = list(spec.criteria.keys()) if isinstance(spec.criteria, dict) else []
                raw_probs = payload.get(f"{qid}_probs")
                probs: Dict[str, float] = {}
                if isinstance(raw_probs, dict):
                    for c in choices:
                        probs[c] = _clamp01(raw_probs.get(c, 0.0))
                    s = sum(probs.values())
                    if s > 1e-6:
                        probs = {k: v / s for k, v in probs.items()}
                choice = str(payload.get(qid, ""))
                if choice not in choices:
                    choice = max(probs, key=probs.get) if probs else (choices[0] if choices else "")
                if not probs and choices:
                    probs = {c: (0.85 if c == choice else 0.15 / max(1, len(choices) - 1)) for c in choices}
                p_ch = float(probs.get(choice, 0.0))
                out[qid] = DecisionAnswer(
                    kind="choice",
                    value=choice,
                    probability=p_ch,
                    probabilities=probs,
                    confidence=p_ch,
                )
            elif spec.kind == "score":
                val = float(payload.get(qid, 0.0))
                out[qid] = DecisionAnswer(kind="score", value=val, probability=1.0, confidence=1.0)
        return out
