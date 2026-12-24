#!/usr/bin/env python3
"""What one AlpaSim drive scored and cost: dollars, tokens, and where the wall time went.

    python tools/alpasim_cost.py SESSION_DIR... [--json]

The dollars are the agent CLI's reported total when available (e.g. Claude Code API-equivalent; a
subscription run is not invoiced). Wall time splits into the simulator advancing (commands.jsonl: an
advancing command to its advance_done) and the driver: thinking, reading images, running scripts.
Stdlib only.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _rows(path: Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    try:
        text = path.read_text()
    except OSError:
        return []
    for line in text.splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [r for r in out if isinstance(r, dict)]


def _parse_transcript(transcript: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract cost, turns, duration and token counts from Claude, Codex or Gemini JSONL transcripts."""
    # Claude Code: one or more rows with type == "result" (multiple in chunked-context mode)
    claude_rows = [r for r in transcript if r.get("type") == "result"]
    if claude_rows:
        cost_vals = [float(r["total_cost_usd"]) for r in claude_rows if _is_finite_number(r.get("total_cost_usd"))]
        turn_vals = [int(r["num_turns"]) for r in claude_rows if _is_finite_number(r.get("num_turns"))]
        dur_vals = [float(r["duration_ms"]) for r in claude_rows if _is_finite_number(r.get("duration_ms"))]
        api_vals = [float(r["duration_api_ms"]) for r in claude_rows if _is_finite_number(r.get("duration_api_ms"))]
        inp = cache_read = cache_write = out_tok = 0
        has_usage = False
        for r in claude_rows:
            u = r.get("usage") if isinstance(r.get("usage"), dict) else {}
            if u:
                has_usage = True
                inp += int(u.get("input_tokens") or 0)
                cache_read += int(u.get("cache_read_input_tokens") or 0)
                cache_write += int(u.get("cache_creation_input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
        return {
            "cost_usd": sum(cost_vals) if cost_vals else None,
            "turns": sum(turn_vals) if turn_vals else None,
            "driver_s": round(sum(dur_vals) / 1000) if dur_vals else None,
            "api_s": round(sum(api_vals) / 1000) if api_vals else None,
            "tokens": {
                "input": inp if has_usage else None,
                "cache_read": cache_read if has_usage else None,
                "cache_write": cache_write if has_usage else None,
                "output": out_tok if has_usage else None,
            },
        }

    # Codex CLI (`codex exec --json`): one or more rows with type == "turn.completed"
    codex_turns = [r for r in transcript if r.get("type") == "turn.completed"]
    if codex_turns:
        inp = cache_read = cache_write = out_tok = 0
        has_usage = False
        for r in codex_turns:
            u = r.get("usage") if isinstance(r.get("usage"), dict) else {}
            if u:
                has_usage = True
                inp += int(u.get("input_tokens") or 0)
                cache_read += int(u.get("cached_input_tokens") or u.get("cache_read_input_tokens") or 0)
                cache_write += int(u.get("cache_write_input_tokens") or u.get("cache_creation_input_tokens") or 0)
                out_tok += int(u.get("output_tokens") or 0)
        return {
            "cost_usd": None,
            "turns": len(codex_turns),
            "driver_s": None,
            "api_s": None,
            "tokens": {
                "input": inp if has_usage else None,
                "cache_read": cache_read if has_usage else None,
                "cache_write": cache_write if has_usage else None,
                "output": out_tok if has_usage else None,
            },
        }

    # Gemini / Antigravity CLI (`agy --output-format stream-json`): one or more rows with event == "result"
    gemini_rows = [r for r in transcript if r.get("event") == "result"]
    if gemini_rows:
        def _first(*vals):
            for v in vals:
                if v is not None:
                    return v
            return None

        cost_vals, dur_vals, api_vals, turn_vals = [], [], [], []
        inp = cache_read = cache_write = out_tok = 0
        has_inp = has_cr = has_cw = has_out = False
        for gemini in gemini_rows:
            res_obj = gemini.get("result") if isinstance(gemini.get("result"), dict) else {}
            u = (res_obj.get("usage") if isinstance(res_obj.get("usage"), dict) else None) or (
                gemini.get("usage") if isinstance(gemini.get("usage"), dict) else {}
            )
            stats = (res_obj.get("stats") if isinstance(res_obj.get("stats"), dict) else None) or (
                gemini.get("stats") if isinstance(gemini.get("stats"), dict) else {}
            )
            c = _first(res_obj.get("total_cost_usd"), gemini.get("total_cost_usd"), stats.get("total_cost_usd"))
            if _is_finite_number(c):
                cost_vals.append(float(c))
            dm = _first(res_obj.get("duration_ms"), gemini.get("duration_ms"), stats.get("duration_ms"))
            if _is_finite_number(dm):
                dur_vals.append(float(dm))
            am = _first(res_obj.get("duration_api_ms"), gemini.get("duration_api_ms"), stats.get("duration_api_ms"))
            if _is_finite_number(am):
                api_vals.append(float(am))
            nt = _first(res_obj.get("num_turns"), gemini.get("num_turns"), stats.get("num_turns"))
            if _is_finite_number(nt):
                turn_vals.append(int(nt))
            vi = _first(u.get("input_tokens"), u.get("prompt_tokens"), u.get("promptTokenCount"), stats.get("input_tokens"))
            if _is_finite_number(vi):
                inp += int(vi)
                has_inp = True
            vcr = _first(u.get("cache_read_tokens"), u.get("cache_read_input_tokens"), u.get("cached_tokens"),
                         u.get("cached_input_tokens"), u.get("cachedContentTokenCount"), stats.get("cached"))
            if _is_finite_number(vcr):
                cache_read += int(vcr)
                has_cr = True
            vcw = _first(u.get("cache_write_tokens"), u.get("cache_creation_input_tokens"), 0 if (u or stats) else None)
            if _is_finite_number(vcw):
                cache_write += int(vcw)
                has_cw = True
            vo = _first(u.get("output_tokens"), u.get("candidates_tokens"), u.get("candidatesTokenCount"), stats.get("output_tokens"))
            if _is_finite_number(vo):
                out_tok += int(vo)
                has_out = True

        turns = sum(turn_vals) if turn_vals else None
        if turns is None:
            tool_done = sum(
                1 for r in transcript
                if r.get("event") == "step_update"
                and isinstance(r.get("step_update"), dict)
                and r["step_update"].get("step_type") == "tool"
                and r["step_update"].get("state") == "DONE"
            )
            turns = tool_done or None
        return {
            "cost_usd": sum(cost_vals) if cost_vals else None,
            "turns": turns,
            "driver_s": round(sum(dur_vals) / 1000) if dur_vals else None,
            "api_s": round(sum(api_vals) / 1000) if api_vals else None,
            "tokens": {
                "input": inp if has_inp else None,
                "cache_read": cache_read if has_cr else None,
                "cache_write": cache_write if has_cw else None,
                "output": out_tok if has_out else None,
            },
        }

    return {}


def collect(s: Path) -> Dict[str, Any]:
    res: Dict[str, Any] = {}
    result_path = s / "result.json"
    if result_path.is_file():
        try:
            loaded = json.loads(result_path.read_text())
            if isinstance(loaded, dict):
                res = loaded
            else:
                res = {"status": "corrupt result.json"}
        except (json.JSONDecodeError, OSError):
            res = {"status": "corrupt result.json"}
    m = res.get("metrics") if isinstance(res.get("metrics"), dict) else {}
    t = res.get("timing") if isinstance(res.get("timing"), dict) else {}
    out: Dict[str, Any] = {"session": s.name, "status": res.get("status"), "score": m.get("alpasim_score"),
                           "failure": m.get("alpasim_failure"), "timing": t}
    transcript = _rows(s / "driver_transcript.jsonl")
    out.update(_parse_transcript(transcript))
    advance, start = 0.0, None
    for r in _rows(s / "commands.jsonl"):
        t_wall = r.get("t_wall")
        if not _is_finite_number(t_wall):
            continue
        if r.get("advancing"):
            start = float(t_wall)
        elif r.get("event") == "advance_done" and start is not None:
            if float(t_wall) >= start:
                advance += float(t_wall) - start
            start = None
    out["sim_advance_s"] = round(advance)
    out["decisions"] = sum(1 for r in _rows(s / "decisions.jsonl") if "why" in r)
    return out


def _valid_completed_score(r: Dict[str, Any]) -> Optional[float]:
    if r.get("status") != "completed":
        return None
    score = r.get("score")
    return float(score) if _is_finite_number(score) else None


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
        fail = f" ({r['failure']})" if r.get("failure") is not None and r.get("failure") != "" else ""
        print(f"{r['session']}: {r['status']}, score {r['score']}{fail}")
        tok = r.get("tokens")
        if r.get("cost_usd") is not None and _is_finite_number(r.get("cost_usd")):
            tok = tok or {}
            print(f"  ${r['cost_usd']:.2f}, {r['decisions']} decisions (${r['cost_usd'] / max(r['decisions'], 1):.2f} each), {r.get('turns')} turns; "
                  f"tokens: {tok.get('input') or 0:,} input, {tok.get('cache_read') or 0:,} cache read, "
                  f"{tok.get('cache_write') or 0:,} cache write, {tok.get('output') or 0:,} output")
            if r.get("driver_s") is not None:
                print(f"  driver {r['driver_s']} s, of which the simulator advancing {r['sim_advance_s']} s")
        elif tok is not None or r.get("turns") is not None:
            tok = tok or {}
            print(f"  {r['decisions']} decisions, {r.get('turns')} turns; "
                  f"tokens: {tok.get('input') or 0:,} input, {tok.get('cache_read') or 0:,} cache read, "
                  f"{tok.get('cache_write') or 0:,} cache write, {tok.get('output') or 0:,} output")
            if r.get("driver_s") is not None:
                print(f"  driver {r['driver_s']} s, of which the simulator advancing {r['sim_advance_s']} s")
        print(f"  simulator: {json.dumps(r['timing'])}")
    if len(rows) > 1:
        scores = [s for r in rows if (s := _valid_completed_score(r)) is not None]
        done = sum(1 for r in rows if r.get("status") == "completed")
        mean = f"{sum(scores) / len(scores):.3f}" if scores else "n/a"
        costs = [float(r["cost_usd"]) for r in rows if _is_finite_number(r.get("cost_usd"))]
        cost_str = f", mean ${sum(costs) / len(costs):.2f}" if costs else ""
        print(f"summary: {done}/{len(rows)} completed, mean score {mean} ({len(scores)} scored){cost_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
