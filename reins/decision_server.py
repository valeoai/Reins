"""Standalone localhost HTTP microservice for System-1.5 multimodal decision watchdogs.

Security boundary: ONLY this process holds ``REINS_DECISION_API_KEY`` in its environment.
CARLA (`agent.py`), `run.py`, `code_runner`, and driving LLM agents never receive the key and
only talk to this service over localhost (`POST http://127.0.0.1:8786/decide`).

    set -a && source ~/.config/reins/secrets.env && set +a
    .venv-decision/bin/python -u reins/decision_server.py --backend gemini_decision --port 8786
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reins.decision import DecisionBackend, DecisionImage, DecisionRequest, create  # noqa: E402
from reins.decision.prompts import (  # noqa: E402
    DRIVING_WATCHDOG_QUESTIONS,
    evaluate_routing_policy,
    format_telemetry,
)


def make_handler(backend: DecisionBackend):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: Dict[str, Any]) -> None:
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, {
                    "ok": True,
                    "backend": backend.name,
                    "model": backend.model,
                    "questions": sorted(DRIVING_WATCHDOG_QUESTIONS),
                })
                return
            self._send(404, {"ok": False, "error": f"unknown path {self.path}"})

        def do_POST(self) -> None:
            if self.path != "/decide":
                self._send(404, {"ok": False, "error": f"unknown path {self.path}"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length))
                images: List[DecisionImage] = []
                for item in body.get("images") or []:
                    images.append(DecisionImage(
                        label=str(item.get("label", "camera")),
                        data=base64.b64decode(item["data_b64"]),
                        mime_type=str(item.get("mime_type", "image/jpeg")),
                        resolution=str(item.get("resolution", "medium")),
                    ))
                if not images:
                    self._send(400, {"ok": False, "error": "at least one image is required"})
                    return
                telemetry = dict(body.get("telemetry") or {})
                ctx = format_telemetry(telemetry)
                t0 = time.monotonic()
                answers = backend.evaluate(DecisionRequest(
                    images=images,
                    context_text=ctx,
                    questions=DRIVING_WATCHDOG_QUESTIONS,
                ))
                latency_ms = round((time.monotonic() - t0) * 1000.0, 1)
                eff_thresholds = dict(getattr(backend, "default_thresholds", None) or {})
                if isinstance(body.get("thresholds"), dict):
                    eff_thresholds.update(body["thresholds"])
                action, trigger, detail = evaluate_routing_policy(
                    answers, thresholds=eff_thresholds or None,
                )
                resp_body: Dict[str, Any] = {
                    "ok": True,
                    "action": action,
                    "trigger": trigger,
                    "detail": detail,
                    "answers": {k: v.to_dict() for k, v in answers.items()},
                    "latency_ms": latency_ms,
                    "backend": backend.name,
                    "model": backend.model,
                }
                usage = getattr(backend, "last_usage", None)
                if isinstance(usage, dict) and usage:
                    resp_body["usage"] = usage
                reason = getattr(backend, "last_reason", "")
                if reason:
                    resp_body["reason"] = str(reason)
                self._send(200, resp_body)
            except Exception as exc:
                self._send(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="gemini_decision", help="decision backend name (default: %(default)s)")
    ap.add_argument("--model", default="gemini-decision-2", help="decision model id (default: %(default)s)")
    ap.add_argument("--host", default="127.0.0.1", help="bind host (default: 127.0.0.1; keep localhost-only)")
    ap.add_argument("--port", type=int, default=8786, help="listen port (default: %(default)s)")
    args = ap.parse_args(argv)

    backend = create(args.backend, model=args.model)
    srv = ThreadingHTTPServer((args.host, args.port), make_handler(backend))
    print(f"decision_server ready on http://{args.host}:{args.port} [{backend.name}:{backend.model}]", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
