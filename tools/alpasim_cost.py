#!/usr/bin/env python3
"""What one AlpaSim drive scored and cost: dollars, tokens, and where the wall time went.

    python tools/alpasim_cost.py SESSION_DIR... [--json]

The dollars are Claude Code's own total (API-equivalent; a subscription run is not invoiced). Wall
time splits into the simulator advancing (commands.jsonl: an advancing command to its advance_done)
and the driver: thinking, reading images, running scripts. Stdlib only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List


def _rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [r for r in out if isinstance(r, dict)]


def collect(s: Path) -> Dict[str, Any]:
    res = json.loads((s / "result.json").read_text()) if (s / "result.json").is_file() else {}
    m, t = res.get("metrics") or {}, res.get("timing") or {}
    out: Dict[str, Any] = {"session": s.name, "status": res.get("status"), "score": m.get("alpasim_score"),
                           "failure": m.get("alpasim_failure"), "timing": t}
    transcript = _rows(s / "driver_transcript.jsonl")
    final = next((r for r in reversed(transcript) if r.get("type") == "result"), None)
    if final:
        u = final.get("usage") or {}
        out.update(cost_usd=final.get("total_cost_usd"), turns=final.get("num_turns"),
                   driver_s=round(final.get("duration_ms", 0) / 1000), api_s=round(final.get("duration_api_ms", 0) / 1000),
                   tokens={"input": u.get("input_tokens"), "cache_read": u.get("cache_read_input_tokens"),
                           "cache_write": u.get("cache_creation_input_tokens"), "output": u.get("output_tokens")})
    advance, start = 0.0, None
    for r in _rows(s / "commands.jsonl"):
        if r.get("advancing"):
            start = r["t_wall"]
        elif r.get("event") == "advance_done" and start is not None:
            advance, start = advance + r["t_wall"] - start, None
    out["sim_advance_s"] = round(advance)
    out["decisions"] = sum(1 for r in _rows(s / "decisions.jsonl") if "why" in r)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    rows = [collect(s) for s in a.sessions]
    if a.json:
        print(json.dumps(rows, indent=1))
        return 0
    for r in rows:
        print(f"{r['session']}: {r['status']}, score {r['score']}{' (' + r['failure'] + ')' if r.get('failure') else ''}")
        if r.get("cost_usd") is not None:
            tok = r["tokens"]
            print(f"  ${r['cost_usd']:.2f}, {r['decisions']} decisions (${r['cost_usd'] / max(r['decisions'], 1):.2f} each), {r['turns']} turns; "
                  f"tokens: {tok['cache_read'] or 0:,} cache read, {tok['cache_write'] or 0:,} cache write, {tok['output'] or 0:,} output")
            print(f"  driver {r['driver_s']} s, of which the simulator advancing {r['sim_advance_s']} s")
        print(f"  simulator: {json.dumps(r['timing'])}")
    if len(rows) > 1:
        scores = [r["score"] for r in rows if isinstance(r.get("score"), (int, float))]
        done = sum(1 for r in rows if r.get("status") == "completed")
        mean = f"{sum(scores) / len(scores):.3f}" if scores else "n/a"
        costs = [r["cost_usd"] for r in rows if isinstance(r.get("cost_usd"), (int, float))]
        cost_str = f", mean ${sum(costs) / len(costs):.2f}" if costs else ""
        print(f"summary: {done}/{len(rows)} completed, mean score {mean} ({len(scores)} scored){cost_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
