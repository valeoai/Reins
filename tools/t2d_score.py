#!/usr/bin/env python3
"""Score Reins probe sessions on Tail2Drive: SR, DS, HM, outcomes, and per-category breakdown.

    python tools/t2d_score.py sessions/t2d_*              # markdown tables
    python tools/t2d_score.py sessions/t2d_* --json       # machine-readable

Reads each session's ``scored.json`` (written by ``reins.tail2drive_finalize`` using Tail2Drive's
own ``evaluation_evidence.py`` and ``hazard_driving_score.py``), plus ``session.json`` and
``commands.jsonl`` for metadata and command counts.

Metrics follow Tail2Drive's release scoring (docs/scoring.md):
  SR (%)   share of scored scenarios with outcome ``ok`` (headline metric)
  DS       mean adjusted_ds (completion * Bench2Drive penalties * hazard factor; ``ok`` = 100% completion)
  HM       harmonic mean of DS and SR

Unscored or invalid sessions (missing ``scored.json``, crash, timeout, or missing hazard onset
evidence) are excluded from the scored denominator and reported separately alongside coverage.
Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
RELEASE_SIZE = 75
OUTCOME_ORDER = ("ok", "hit", "disobeyed", "collided", "unfinished", "unscored")


def _default_manifest() -> Path:
    root = Path(os.environ.get("TAIL2DRIVE_ROOT", REPO / "third_party/tail2drive"))
    return root / "release/tail2drive-75/manifest.json"


def load_manifest_index(manifest_path: Optional[Path] = None) -> Dict[str, Dict[str, str]]:
    """scenario id -> {town, category, title} from Tail2Drive's manifest.json, if present."""
    path = manifest_path or _default_manifest()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text())
        return {
            r["id"]: {
                "town": str(r.get("town") or ""),
                "category": str(r.get("category") or ""),
                "title": str(r.get("title") or ""),
            }
            for r in data.get("routes", [])
            if "id" in r
        }
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def harmonic_mean(ds: float, sr: float) -> float:
    return (2.0 * ds * sr / (ds + sr)) if (ds + sr) > 0 else 0.0


def _command_stats(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"commands": None, "advancing_commands": None, "wall_s": None}
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    cmds = [r for r in rows if "cmd" in r]
    t = [r["t_wall"] for r in rows if "t_wall" in r]
    return {
        "commands": len(cmds),
        "advancing_commands": sum(1 for r in cmds if r.get("advancing")),
        "wall_s": round(max(t) - min(t), 1) if len(t) >= 2 else 0.0,
    }


def _read_json(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        d = json.loads(path.read_text())
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def load_session(session: Path, manifest: Dict[str, Dict[str, str]]) -> Dict[str, Any]:
    meta = _read_json(session / "session.json") or {}
    scored = _read_json(session / "scored.json")
    stats = _command_stats(session / "commands.jsonl")
    benchmark = meta.get("benchmark")
    access = str(meta.get("access") or "unknown")
    scenario = str(meta.get("route") or ((scored or {}).get("raw") or {}).get("scenario") or session.name)
    info = manifest.get(scenario, {})
    row: Dict[str, Any] = {
        "session": session.name,
        "benchmark": str(benchmark) if benchmark is not None else None,
        "access": access,
        "scenario": scenario,
        "town": info.get("town") or None,
        "category": info.get("category") or None,
        "outcome": "unscored",
        "DS": None,
        "RC": None,
        "IS": None,
        "hazard_factor": None,
        "issue": None,
        **stats,
    }
    if scored is None:
        row["issue"] = "missing scored.json"
        return row
    issue = scored.get("issue")
    sc = scored.get("score")
    if issue or not isinstance(sc, dict) or sc.get("adjusted_ds") is None:
        row["issue"] = str(issue or "missing score")
        return row
    row.update(
        outcome=str(sc.get("outcome") or "unscored"),
        DS=float(sc["adjusted_ds"]),
        RC=float(sc["completion"]) if sc.get("completion") is not None else None,
        IS=float(sc["carla_penalty"]) if sc.get("carla_penalty") is not None else None,
        hazard_factor=float(sc["hazard_factor"]) if sc.get("hazard_factor") is not None else None,
    )
    return row


def _aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    scored = [r for r in rows if r["outcome"] != "unscored" and r["DS"] is not None]
    n = len(scored)
    if n == 0:
        return {"n": 0, "unscored": len(rows), "SR": None, "DS": None, "HM": None, "RC": None}
    sr = 100.0 * sum(1 for r in scored if r["outcome"] == "ok") / n
    ds = sum(r["DS"] for r in scored) / n
    rcs = [r["RC"] for r in scored if r["RC"] is not None]
    return {
        "n": n,
        "unscored": len(rows) - n,
        "SR": round(sr, 2),
        "DS": round(ds, 2),
        "HM": round(harmonic_mean(ds, sr), 2),
        "RC": round(sum(rcs) / len(rcs), 2) if rcs else None,
    }


def score_sessions(
    sessions: List[Path],
    manifest: Optional[Dict[str, Dict[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    idx = load_manifest_index() if manifest is None else manifest
    rows = [load_session(s, idx) for s in sessions if s.is_dir()]
    wrong = [r["session"] for r in rows if r["benchmark"] not in (None, "tail2drive")]
    if wrong:
        raise ValueError(f"Non-Tail2Drive session(s) passed to t2d_score.py: {', '.join(wrong)}")
    unique_scored = {r["scenario"] for r in rows if r["outcome"] != "unscored" and r["DS"] is not None}
    outcomes = Counter(r["outcome"] for r in rows)
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"] or "unknown"].append(r)
    categories = {cat: _aggregate(cat_rows) for cat, cat_rows in sorted(by_cat.items())}
    summary: Dict[str, Any] = {
        "coverage": {
            "unique_scored": len(unique_scored),
            "release_size": RELEASE_SIZE,
            "sessions_scored": sum(1 for r in rows if r["outcome"] != "unscored" and r["DS"] is not None),
            "sessions_unscored": sum(1 for r in rows if r["outcome"] == "unscored" or r["DS"] is None),
        },
        "overall": _aggregate(rows),
        "outcomes": {k: outcomes.get(k, 0) for k in OUTCOME_ORDER if outcomes.get(k, 0) or k != "unscored"}
        | ({"unscored": outcomes["unscored"]} if outcomes.get("unscored") else {}),
        "by_category": categories,
    }
    return rows, summary


def _fmt(val: Optional[float], digits: int = 2) -> str:
    return "-" if val is None else f"{val:.{digits}f}"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--manifest", type=Path, default=None, help="override Tail2Drive manifest.json path")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    manifest = load_manifest_index(args.manifest)
    try:
        rows, summary = score_sessions(args.sessions, manifest)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1
    if not rows:
        print("no session directories found", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps({"routes": rows, "summary": summary}, indent=2))
        return 0

    print("| session | scenario | town | category | outcome | DS | RC | IS | factor | cmds | wall s |")
    print("|---|---|---|---|---|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        cmds = "-" if r["commands"] is None else r["commands"]
        wall = "-" if r["wall_s"] is None else r["wall_s"]
        note = r["outcome"] if r["outcome"] != "unscored" else f"unscored ({r['issue']})"
        print(
            f"| {r['session']} | {r['scenario']} | {r['town'] or '-'} | {r['category'] or '-'} | "
            f"{note} | {_fmt(r['DS'])} | {_fmt(r['RC'], 1)} | {_fmt(r['IS'], 3)} | "
            f"{_fmt(r['hazard_factor'], 2)} | {cmds} | {wall} |"
        )
    cov = summary["coverage"]
    ov = summary["overall"]
    print()
    print(f"**Tail2Drive coverage:** {cov['unique_scored']}/{cov['release_size']} unique scored "
          f"({cov['sessions_scored']} scored, {cov['sessions_unscored']} unscored)")
    print(f"**Overall (n={ov['n']}):** SR {_fmt(ov['SR'])}% · DS {_fmt(ov['DS'])} · HM {_fmt(ov['HM'])} · RC {_fmt(ov['RC'], 1)}%")
    oc = ", ".join(f"{k}={v}" for k, v in summary["outcomes"].items())
    print(f"**Outcomes:** {oc}")
    if len(summary["by_category"]) > 1 or "unknown" not in summary["by_category"]:
        print("\n| category | n | unscored | SR % | DS | HM |")
        print("|---|---:|---:|---:|---:|---:|")
        for cat, m in summary["by_category"].items():
            print(f"| {cat} | {m['n']} | {m['unscored']} | {_fmt(m['SR'])} | {_fmt(m['DS'])} | {_fmt(m['HM'])} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
