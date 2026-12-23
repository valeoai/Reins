"""Finalize a Tail2Drive session using Tail2Drive's own evidence and scoring modules.

    python -m reins.tail2drive_finalize SESSION_DIR --t2d-root PATH --route ID --rc VALUE

Writes ``report.json`` and ``scored.json`` into ``SESSION_DIR`` with the exact same pipeline as
Tail2Drive's ``tools/run_single_seed_baseline.py`` and ``tools/rescore_run.py``. Keeping the
adjudication inside Tail2Drive's own code ensures scores match the official release verbatim.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional


def _parse_rc(raw: str) -> Any:
    try:
        return int(raw)
    except ValueError:
        return raw


def _ensure_run_log(session: Path) -> None:
    """Tail2Drive's summarise() and missing_traffic_contacts() read run.log; Reins writes evaluator.log."""
    run_log = session / "run.log"
    eval_log = session / "evaluator.log"
    if run_log.exists() or run_log.is_symlink() or not eval_log.exists():
        return
    try:
        run_log.symlink_to("evaluator.log")
    except OSError:
        run_log.write_bytes(eval_log.read_bytes())


def _policy_name(session: Path) -> str:
    driver = session / "driver.json"
    if driver.is_file():
        try:
            d = json.loads(driver.read_text())
            name = d.get("agent")
            if name:
                return str(name)
        except (OSError, ValueError):
            pass
    return "reins"


def finalize(
    session: Path,
    t2d_root: Path,
    route_id: str,
    rc: Any,
    *,
    route_sha256: str = "",
    scenario_sha256: str = "",
    seed: int = 1,
    blocked_timeout_s: float = 60.0,
) -> Dict[str, Any]:
    session = session.resolve()
    t2d_root = t2d_root.resolve()
    _ensure_run_log(session)

    for sub in ("gates", "tools"):
        p = str(t2d_root / sub)
        if p not in sys.path:
            sys.path.insert(0, p)

    from evaluation_evidence import activation_evidence, adjudicate, invalid_attempt, load_traces  # type: ignore[import-not-found]
    from inventory import simlingo_outcome  # type: ignore[import-not-found]
    from run_gates import load_route_record, summarise  # type: ignore[import-not-found]

    report = summarise(str(session), rc)
    (session / "report.json").write_text(json.dumps(report, indent=2) + "\n")

    monitors = []
    for p in sorted(session.glob("corner_*.json")):
        try:
            monitors.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            pass
    primary = report.get("monitor") or {}
    oracle = primary.get("oracle")
    try:
        record = load_route_record(str(session))
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        record = None

    provenance: Dict[str, Any] = {
        "run_dir": str(session),
        "blocked_timeout_s": blocked_timeout_s,
    }
    if route_sha256:
        provenance["route_sha256"] = route_sha256
    if scenario_sha256:
        provenance["scenario_sha256"] = scenario_sha256

    raw: Dict[str, Any] = {
        "scenario": route_id,
        "policy": _policy_name(session),
        "tag": "rep1",
        "seed": seed,
        "status": report.get("status"),
        "hit": report.get("hit_hazard", False),
        "oracle": oracle,
        "monitors": monitors,
        "record": record,
        "collision_messages": report.get("collision_msgs") or [],
        "outcome": simlingo_outcome(
            report.get("status"),
            report.get("hit_hazard"),
            oracle,
            report.get("infractions"),
        ),
        "provenance": provenance,
    }

    samples, trace = load_traces(session)
    raw["activation"] = activation_evidence(raw, samples, session / "trace.txt")
    issue: Optional[str] = invalid_attempt(raw)
    if not issue and (report.get("skipped_scenario") or report.get("tracebacks")):
        issue = f"Evaluator reported an error: {report.get('status')}"
    score = None
    if not issue:
        score, violations = adjudicate(raw, samples, trace)
        if violations or score["adjusted_ds"] is None:
            issue = "; ".join(violations) if violations else "Incomplete Driving Score"

    payload = {"raw": raw, "score": score if not issue else None, "issue": issue}
    pending = session / "scored.pending"
    pending.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(pending, session / "scored.json")
    return payload


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--t2d-root", type=Path, required=True)
    ap.add_argument("--route", required=True)
    ap.add_argument("--rc", required=True)
    ap.add_argument("--route-sha256", default="")
    ap.add_argument("--scenario-sha256", default="")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--blocked-s", type=float, default=60.0)
    args = ap.parse_args(argv)
    try:
        payload = finalize(
            args.session,
            args.t2d_root,
            args.route,
            _parse_rc(args.rc),
            route_sha256=args.route_sha256,
            scenario_sha256=args.scenario_sha256,
            seed=args.seed,
            blocked_timeout_s=args.blocked_s,
        )
    except Exception as exc:  # noqa: BLE001 — still write a diagnostic scored.json on crash
        err = f"finalize error: {exc!r}"
        pending = args.session.resolve() / "scored.pending"
        pending.write_text(json.dumps({"raw": {"scenario": args.route}, "score": None, "issue": err}, indent=2) + "\n")
        os.replace(pending, args.session.resolve() / "scored.json")
        print(f"[tail2drive] {err}", flush=True)
        return 0
    if payload["issue"]:
        print(f"[tail2drive] unscored ({args.route}): {payload['issue']}", flush=True)
    else:
        sc = payload["score"]
        print(f"[tail2drive] {args.route}: {sc['outcome']} DS={sc['adjusted_ds']:.2f} RC={sc['completion']:.1f}%", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
