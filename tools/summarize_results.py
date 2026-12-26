#!/usr/bin/env python3
"""Summarize probe sessions into a benchmark table.

    python tools/summarize_results.py sessions/*            # markdown table
    python tools/summarize_results.py sessions/* --json     # machine-readable

Per session directory it reads:
  result.json     leaderboard scoring: DS (score_composed), RC (score_route), IS (score_penalty),
                  status and infractions. Written by the evaluator when the route ends.
  session.json    launch metadata, including the benchmark (bench2drive | fail2drive | tail2drive |
                  longest6 | town13) and the access level (privileged | sensors).
  commands.jsonl  the daemon's command log: how many decisions the driver made and wall-clock time.

Sessions without a scored record (killed or crashed before scoring) are reported with DS 0 and
status "no result", so they count against the mean instead of silently disappearing. Means are
reported per benchmark and access level, never pooled across either: privileged and sensors-only
are different benchmarks, and so are Bench2Drive and Fail2Drive (different routes, route budgets
and success rules).

A Fail2Drive run is scored in Base/Generalization pairs, and the mean DS over a mixed bag of its
routes is not its headline number -- use tools/f2d_score.py for that. Stdlib only.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

UNFINISHED_STATUS = "Started"
UNSCORABLE_STATUSES = {
    "Failed - Agent couldn't be set up",
    "Failed - Agent's sensors were invalid",
}

# Infractions that change the driving score. min_speed_infractions are reported separately: they
# carry a percentage penalty but are logged many times per route.
_SCORED = (
    "collisions_pedestrian",
    "collisions_vehicle",
    "collisions_layout",
    "red_light",
    "stop_infraction",
    "outside_route_lanes",
    "yield_emergency_vehicle_infractions",
    "scenario_timeouts",
    "route_dev",
    "vehicle_blocked",
    "route_timeout",
)


def _is_finite_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _command_stats(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        return {"commands": None, "advancing_commands": None, "wall_s": None}
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    cmds = [r for r in rows if "cmd" in r]
    t = [r["t_wall"] for r in rows if _is_finite_number(r.get("t_wall"))]
    return {
        "commands": len(cmds),
        "advancing_commands": sum(1 for r in cmds if r.get("advancing")),
        "wall_s": round(max(t) - min(t), 1) if len(t) >= 2 else 0.0,
    }


def _meta(session: Path) -> Dict[str, str]:
    benchmark: Optional[str] = None
    access: Optional[str] = None
    meta = session / "session.json"
    if meta.is_file():
        try:
            d = json.loads(meta.read_text())
            if isinstance(d, dict):
                if d.get("benchmark"):
                    benchmark = str(d["benchmark"])
                if d.get("access"):
                    access = str(d["access"])
        except json.JSONDecodeError:
            pass
    if benchmark is None:
        result = session / "result.json"
        if result.is_file():
            try:
                rd = json.loads(result.read_text())
                if isinstance(rd, dict) and rd.get("benchmark"):
                    benchmark = str(rd["benchmark"])
            except json.JSONDecodeError:
                pass
    # Sessions launched before the benchmark selector existed are all Bench2Drive.
    return {"benchmark": benchmark or "bench2drive", "access": access or "unknown"}


def summarize(session: Path) -> List[Dict[str, Any]]:
    base = {"session": session.name, **_meta(session), **_command_stats(session / "commands.jsonl")}
    result = session / "result.json"
    records: List[Any] = []
    if result.is_file():
        try:
            data = json.loads(result.read_text())
            if isinstance(data, dict):
                cp = data.get("_checkpoint")
                if isinstance(cp, dict) and isinstance(cp.get("records"), list):
                    records = cp["records"]
        except json.JSONDecodeError:
            records = []
    if not records:
        return [{**base, "route_id": None, "town": None, "scenario": None, "status": "no result",
                 "DS": 0.0, "RC": 0.0, "IS": None, "infractions": {}, "min_speed_infractions": 0,
                 "duration_game_s": None, "excluded": False, "note": None}]
    rows = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        status = rec.get("status")
        inf = rec.get("infractions")
        if not isinstance(inf, dict):
            inf = {}
        meta = rec.get("meta")
        if not isinstance(meta, dict):
            meta = {}
        if status == UNFINISHED_STATUS:
            rows.append({
                **base,
                "route_id": rec.get("route_id"),
                "town": rec.get("town_name"),
                "scenario": rec.get("scenario_name"),
                "status": status,
                "DS": 0.0,
                "RC": 0.0,
                "IS": None,
                "infractions": {},
                "min_speed_infractions": 0,
                "duration_game_s": None,
                "excluded": False,
                "note": "route never scored (status 'Started'): counted as DS 0, IS omitted",
            })
            continue
        scores = rec.get("scores")
        if not isinstance(scores, dict):
            scores = {}
        ds, rc, pen = scores.get("score_composed"), scores.get("score_route"), scores.get("score_penalty")
        unscorable = (
            status in UNSCORABLE_STATUSES
            or not _is_finite_number(ds)
            or not _is_finite_number(rc)
            or not _is_finite_number(pen)
        )
        dur = meta.get("duration_game")
        rows.append({
            **base,
            "route_id": rec.get("route_id"),
            "town": rec.get("town_name"),
            "scenario": rec.get("scenario_name"),
            "status": status,
            "DS": float(ds) if _is_finite_number(ds) else None,
            "RC": float(rc) if _is_finite_number(rc) else None,
            "IS": float(pen) if _is_finite_number(pen) else None,
            "infractions": {k: len(inf.get(k, [])) for k in _SCORED if inf.get(k)},
            "min_speed_infractions": len(inf.get("min_speed_infractions") or []),
            "duration_game_s": float(dur) if _is_finite_number(dur) else None,
            "excluded": unscorable,
            "note": f"unscorable record ({status}): excluded from means" if unscorable else None,
        })
    if not rows:
        return [{**base, "route_id": None, "town": None, "scenario": None, "status": "no result",
                 "DS": 0.0, "RC": 0.0, "IS": None, "infractions": {}, "min_speed_infractions": 0,
                 "duration_game_s": None, "excluded": False, "note": None}]
    return rows


def _means(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    included = [r for r in rows if not r.get("excluded")]
    excluded_n = len(rows) - len(included)
    n = len(included)
    if n == 0:
        return {"n": 0, "excluded": excluded_n, "DS": None, "RC": None, "IS": None}
    scored_is = [r["IS"] for r in included if r["IS"] is not None]
    return {
        "n": n,
        "excluded": excluded_n,
        "DS": round(sum(r["DS"] for r in included) / n, 2),
        "RC": round(sum(r["RC"] for r in included) / n, 2),
        "IS": round(sum(scored_is) / len(scored_is), 3) if scored_is else None,
    }


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args(argv)

    rows = [row for s in args.sessions if s.is_dir() for row in summarize(s)]
    if not rows:
        print("no session directories found", file=sys.stderr)
        return 1
    alpasim = sorted({r["session"] for r in rows if r["benchmark"] == "alpasim"})
    if alpasim:
        print(f"ERROR: AlpaSim session(s) cannot be scored by summarize_results.py: {', '.join(alpasim)}",
              file=sys.stderr)
        print("       Use `python tools/alpasim_cost.py <sessions>` for AlpaSim sessions.", file=sys.stderr)
        return 1
    groups = sorted({(r["benchmark"], r["access"]) for r in rows})
    means = {f"{b}/{a}": _means([r for r in rows if (r["benchmark"], r["access"]) == (b, a)])
             for b, a in groups}
    if args.json:
        print(json.dumps({"routes": rows, "mean_by_benchmark_access": means}, indent=2, allow_nan=False))
        return 0

    print("| session | benchmark | access | route | town | status | DS | RC | IS | infractions | cmds | wall s |")
    print("|---|---|---|---|---|---|---:|---:|---:|---|---:|---:|")
    for r in rows:
        inf = ", ".join(f"{k}={v}" for k, v in r["infractions"].items()) or "-"
        ds_str = "-" if r["DS"] is None else f"{r['DS']:.2f}"
        rc_str = "-" if r["RC"] is None else f"{r['RC']:.2f}"
        is_str = "-" if r["IS"] is None else f"{r['IS']:.3f}"
        cmds = "-" if r["commands"] is None else r["commands"]
        wall = "-" if r["wall_s"] is None else r["wall_s"]
        status_str = f"{r['status']} (excluded)" if r.get("excluded") else str(r["status"])
        print(f"| {r['session']} | {r['benchmark']} | {r['access']} | {r['route_id'] or '-'} | {r['town'] or '-'} | "
              f"{status_str} | {ds_str} | {rc_str} | {is_str} | {inf} | {cmds} | {wall} |")
    print()
    for key, m in means.items():
        excl = f" ({m['excluded']} excluded: unscorable)" if m["excluded"] else ""
        print(f"**{key}: mean over {m['n']} route(s):** DS {m['DS']} · RC {m['RC']} · IS {m['IS']}{excl}")
    excluded_rows = [r for r in rows if r.get("excluded")]
    if excluded_rows:
        print("\nExcluded from means:")
        for r in excluded_rows:
            print(f"- `{r['session']}`: {r['note']}")
    if any(b == "fail2drive" for b, _ in groups):
        print("\nFail2Drive is scored in Base/Generalization pairs: "
              "`python tools/f2d_score.py <sessions>` for the drop.")
    if any(b == "tail2drive" for b, _ in groups):
        print("\nTail2Drive is scored by scenario oracle (SR, DS, HM): "
              "`python tools/t2d_score.py <sessions>`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
