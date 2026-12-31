"""Pure-geometry plan generator, evaluator, and map-edit CLI for Map-First drivers.

Zero perception models, zero GPU. Run via `run_script("lib/eval_plan.py", args=[...])` instead of
writing a new throwaway `plan_*.py` script on every decision tick:

    lib/eval_plan.py <frames_dir> --speed 6.0 --ticks 18 --mode auto
    lib/eval_plan.py <frames_dir> --wps "[[4,0],[9,-0.8],[15,-2.5],[22,-5.0]]" --speed 5.5 --ticks 16
    lib/eval_plan.py <frames_dir> --mode route --shifts 0,-0.5,0.5,-1.0,1.0 --speed 7.0 --ticks 20 \
        --checked "CAM_FRONT,CAM_FRONT_LEFT: clear right turn"

Outputs a compact ranked table of `m.check_plan(...)` results with copy-pasteable `wps=[[...]]`.
With `--overlay auto` (default), renders a single multi-plan camera overlay ONLY when the best
candidate has a `WARN`, tight curb margin (< 0.50 m), corridor drift (> 2.4 m), close object
(< 1.0 m), or missing lane.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from . import textmap
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from lib import textmap  # type: ignore


def _resample_polyline(pts: np.ndarray, step_m: float = 3.0, max_len_m: float = 42.0) -> np.ndarray:
    """Resample a 2D polyline at uniform arc-length `step_m`, starting ahead of ego (s >= 2.0 m)."""
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    keep = np.concatenate([[True], seg > 1e-3])
    pts = pts[keep]
    if len(pts) < 2:
        return np.zeros((0, 2), dtype=float)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(cum[-1])
    if total < 2.5:
        return np.zeros((0, 2), dtype=float)
    s_end = min(total, max_len_m)
    s_vals = np.arange(min(step_m, s_end), s_end + 1e-6, step_m)
    if len(s_vals) < 2:
        s_vals = np.linspace(max(1.5, total * 0.35), s_end, 3)
    xs = np.interp(s_vals, cum, pts[:, 0])
    ys = np.interp(s_vals, cum, pts[:, 1])
    return np.column_stack([xs, ys])


def _shift_waypoints(wps: np.ndarray, shift_left_m: float, blend_m: float = 8.0) -> np.ndarray:
    """Apply a smooth lateral shift (+ left, - right) ramping from 0 at ego to `shift_left_m` over `blend_m`."""
    if abs(shift_left_m) < 1e-3 or len(wps) < 2:
        return wps.copy()
    full = np.vstack([[[0.0, 0.0]], wps])
    d = np.diff(full, axis=0)
    seg = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
    t = d / seg[:, None]
    nrm = np.column_stack([-t[:, 1], t[:, 0]])
    cum = np.cumsum(seg)
    alpha = np.clip(cum / max(blend_m, 1.0), 0.0, 1.0)
    # Smoothstep ramp so curvature transitions cleanly without steering jerk.
    alpha = alpha * alpha * (3.0 - 2.0 * alpha)
    return wps + (shift_left_m * alpha)[:, None] * nrm


def _smooth_from_ego(raw_pts: Sequence[Sequence[float]], horizon_m: float, step_m: float = 3.0) -> Optional[np.ndarray]:
    """Turn a sparse ahead polyline into ego-tangent-friendly waypoints starting at (0, 0)."""
    pts = [np.asarray(p[:2], dtype=float) for p in raw_pts if len(p) >= 2 and math.hypot(p[0], p[1]) >= 1.5]
    pts = [p for p in pts if p[0] > -2.0]
    if not pts:
        return None
    arr = np.vstack([[[0.0, 0.0]], np.asarray(pts, dtype=float)])
    # If the first ahead point is far (> 10 m) or offset laterally, insert a gentle tangent lead-in
    # at ~3.5 m ahead so Hermite sampling doesn't snap sideways at ego.
    d0 = float(np.hypot(arr[1, 0], arr[1, 1]))
    if d0 > 10.0 and arr[1, 0] > 4.0:
        lead = np.array([[min(4.0, arr[1, 0] * 0.35), arr[1, 1] * 0.12]])
        arr = np.vstack([arr[:1], lead, arr[1:]])
    # Extend straight past the last point if shorter than requested horizon.
    if len(arr) >= 2:
        cum = float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=1)))
        if cum < horizon_m:
            v = arr[-1] - arr[-2]
            vn = float(np.hypot(v[0], v[1]))
            if vn > 1e-3:
                arr = np.vstack([arr, arr[-1] + (horizon_m - cum + 4.0) * (v / vn)])
    out = _resample_polyline(arr, step_m=step_m, max_len_m=horizon_m)
    return out if len(out) >= 2 else None


def _build_candidates(
    m: textmap.TextMap,
    mode: str,
    explicit_wps: Optional[List[List[float]]],
    shifts: List[float],
    horizon_m: float,
    step_m: float,
) -> Dict[str, List[List[float]]]:
    cands: Dict[str, List[List[float]]] = {}
    if explicit_wps is not None:
        base = np.asarray(explicit_wps, dtype=float)
        for sh in shifts:
            lbl = "wps" if abs(sh) < 1e-3 else f"wps_{sh:+.1f}".replace("+", "L").replace("-", "R")
            cands[lbl] = np.round(_shift_waypoints(base, sh), 2).tolist()
        return cands

    lane_path = (m.data.get("lane") or {}).get("path") or []
    route_pts = m.data.get("route") or []
    near_route = any(math.hypot(float(p[0]), float(p[1])) < 35.0 for p in route_pts if len(p) >= 2)

    bases: List[Tuple[str, np.ndarray]] = []
    if mode in ("auto", "lane") and len(lane_path) >= 2:
        lp = _smooth_from_ego(lane_path, horizon_m=horizon_m, step_m=step_m)
        if lp is not None:
            bases.append(("lane", lp))
    if mode in ("auto", "route") and len(route_pts) >= 2 and (mode == "route" or near_route or not bases):
        rp = _smooth_from_ego(route_pts, horizon_m=horizon_m, step_m=step_m)
        if rp is not None:
            bases.append(("route", rp))
    if not bases:
        # Straight ahead fallback
        s = np.arange(step_m, max(horizon_m, 20.0) + 1e-6, step_m)
        bases.append(("straight", np.column_stack([s, np.zeros_like(s)])))

    for bname, barr in bases:
        for sh in shifts:
            lbl = bname if abs(sh) < 1e-3 else f"{bname}_{sh:+.1f}".replace("+", "L").replace("-", "R")
            cands[lbl] = np.round(_shift_waypoints(barr, sh), 2).tolist()
    return cands


def _parse_check_metrics(line: str) -> Tuple[bool, float, float, float, float]:
    """Extract (is_ok, min_edge_m, obj_gap_m, corr_m, r_min_m) from `check_plan()` string."""
    is_ok = line.startswith("CHECK_PLAN OK")
    if "OFF-MASK" in line:
        min_edge = -1.0
    else:
        me = re.search(r"L=([0-9.]+)m R=([0-9.]+)m", line)
        min_edge = min(float(me.group(1)), float(me.group(2))) if me else 2.0
    mo = re.search(r"obj=[^|]*?(-?[0-9.]+)m", line)
    obj_gap = float(mo.group(1)) if mo else 99.0
    mc = re.search(r"corr=([0-9.]+)m", line)
    corr = float(mc.group(1)) if mc else 0.0
    mr = re.search(r"R_min=([0-9.]+)m", line)
    r_min = float(mr.group(1)) if mr else 999.0
    return is_ok, min_edge, obj_gap, corr, r_min


def _rank_key(item: Tuple[str, str, List[List[float]]]) -> Tuple[int, float, float, float]:
    _, chk, _ = item
    is_ok, min_edge, obj_gap, corr, _ = _parse_check_metrics(chk)
    off_mask = 1 if "OFF-MASK" in chk else 0
    # Prefer: OK > no OFF-MASK > safe object gap > comfortable road edge > small corridor drift.
    return (
        0 if is_ok else (1 + off_mask),
        -min(obj_gap, 3.0),
        -min(min_edge, 1.5),
        corr,
    )


def _apply_edits(m: textmap.TextMap, args: argparse.Namespace) -> None:
    for item in args.drop or []:
        if ":" in item:
            oid, why = item.split(":", 1)
            m.drop(oid.strip(), why.strip() or "camera check")
        else:
            m.drop(item.strip(), "camera check")
    for item in args.note or []:
        if ":" in item:
            oid, txt = item.split(":", 1)
            m.note(oid.strip(), txt.strip())
    for item in args.change or []:
        # Format: V1:speed_mps=0.0,cls=parking
        if ":" not in item:
            continue
        oid, kv_str = item.split(":", 1)
        kw: Dict[str, object] = {}
        for part in kv_str.split(","):
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            k, v = k.strip(), v.strip()
            try:
                kw[k] = float(v)
            except ValueError:
                kw[k] = v
        if kw:
            m.change(oid.strip(), **kw)
    if args.light:
        # Format: state,fwd,left,head description
        parts = [p.strip() for p in args.light.split(",", 3)]
        if len(parts) >= 3:
            m.light(parts[0], float(parts[1]), float(parts[2]), head=(parts[3] if len(parts) > 3 else ""))
    if args.say:
        m.say(args.say)


def _pick_diverse_top(
    evaluated: List[Tuple[str, str, List[List[float]]]],
    k: int = 3,
) -> List[Tuple[str, str, List[List[float]]]]:
    """Return top-k candidates while ensuring the best `route*` candidate is never hidden by straight `lane*`."""
    top = list(evaluated[:k])
    if any(name.startswith("route") for name, _, _ in top):
        return top
    best_route = next((item for item in evaluated if item[0].startswith("route")), None)
    if best_route is None:
        return top
    if len(top) < k:
        top.append(best_route)
    else:
        top[-1] = best_route
    return top


def _route_needs_wide_shifts(m: textmap.TextMap) -> bool:
    """True when the route turns sharply within 25 m (90-deg urban corner needing ±1.0 m wide-swing arcs)."""
    route_pts = m.data.get("route") or []
    for p in route_pts:
        if len(p) >= 2:
            fx, fy = float(p[0]), float(p[1])
            if 2.0 <= math.hypot(fx, fy) <= 26.0 and abs(fy) >= 3.5:
                return True
    return False


def evaluate_frame(
    frame_dir: str,
    speed: Optional[float] = None,
    ticks: int = 20,
    mode: str = "auto",
    shifts: Sequence[float] = (0.0, -0.5, 0.5),
    step_m: float = 3.0,
    overlay_mode: str = "auto",
    cam: str = "CAM_FRONT",
    overlay_out: Optional[str] = None,
) -> Dict[str, object]:
    """Pure-geometry candidate generator + check_plan + optional auto-overlay (called in-process by mcp_server)."""
    m = textmap.load(frame_dir)
    cur_v = float(m.data.get("speed_mps") or 6.0)
    eff_speed = float(speed) if speed is not None else max(3.5, min(30.0, cur_v))
    eff_ticks = max(2, int(ticks))
    horizon = max(22.0, eff_speed * eff_ticks * 0.05 + 16.0)
    eff_shifts = list(shifts) or [0.0]
    if _route_needs_wide_shifts(m):
        for sh in (-1.0, 1.0):
            if all(abs(sh - s) > 1e-3 for s in eff_shifts):
                eff_shifts.append(sh)
    cands = _build_candidates(m, mode, None, eff_shifts, horizon_m=horizon, step_m=step_m)
    evaluated: List[Tuple[str, str, List[List[float]]]] = []
    for name, wps in cands.items():
        chk = m.check_plan(wps, target_speed=eff_speed, ticks=eff_ticks)
        evaluated.append((name, chk, wps))
    evaluated.sort(key=_rank_key)
    shown = _pick_diverse_top(evaluated, k=3)

    lines = [f"PLAN_CANDIDATES (auto v={eff_speed:.1f}m/s ticks={eff_ticks}; pick or refine):"]
    for idx, (name, chk, wps) in enumerate(shown):
        tag = "*" if idx == 0 else " "
        lines.append(f"  {tag} {name}: {chk}")
        if idx < 2 or name.startswith("route"):
            lines.append(f"      wps={json.dumps(wps, separators=(',', ':'))}")

    best_name, best_chk, _ = evaluated[0]
    is_ok, min_edge, obj_gap, corr, r_min = _parse_check_metrics(best_chk)
    route_r_min = min(
        (_parse_check_metrics(chk)[4] for name, chk, _ in shown if name.startswith("route")),
        default=999.0,
    )
    lane_missing = not bool((m.data.get("lane") or {}).get("path"))
    hard_warn = (
        (not is_ok)
        or ("OFF-MASK" in best_chk)
        or (min_edge < 0.55)
        or (obj_gap < 1.2)
        or (corr > 2.2)
        or (min(r_min, route_r_min) < 35.0)
        or lane_missing
    )
    needs_overlay = (
        overlay_mode == "always"
        or (overlay_mode == "auto" and hard_warn)
    )
    ov_path: Optional[str] = None
    if needs_overlay and overlay_mode != "never":
        top_plans = {name: wps for name, _, wps in shown}
        try:
            ov_path = m.overlay(cam, out=overlay_out, plans=top_plans)
            lines.append(f"  OVERLAY: {os.path.basename(ov_path)} (in frames_dir — open in parallel with CAM_FRONT at MediaResolution=medium)")
        except Exception:
            ov_path = None
    else:
        lines.append(f"  OVERLAY: skipped (best={best_name} straight open road, safe margin)")
    return {"lines": lines, "overlay_path": ov_path, "best_ok": is_ok, "best_name": best_name}


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Fast pure-geometry plan evaluator over lib/textmap.py")
    p.add_argument("frame_dir", help="frames_dir from percept (or earlier map_*.json)")
    p.add_argument("--mode", choices=("auto", "lane", "route"), default="auto",
                   help="candidate source when --wps is omitted (default: auto)")
    p.add_argument("--wps", default="", help="explicit JSON waypoints [[fwd,left],...]")
    p.add_argument("--shifts", default="0,-0.5,0.5",
                   help="comma-separated lateral shifts in m (+ left, - right; default: 0,-0.5,0.5)")
    p.add_argument("--speed", type=float, default=None, help="target_speed in m/s (default: current speed)")
    p.add_argument("--ticks", type=int, default=20, help="even burst ticks (default: 20)")
    p.add_argument("--step", type=float, default=3.0, help="waypoint spacing in m (default: 3.0)")
    p.add_argument("--horizon", type=float, default=0.0, help="plan arc length in m (0 = auto from speed/ticks)")
    p.add_argument("--overlay", choices=("auto", "always", "never"), default="auto",
                   help="render CAM_FRONT overlay: auto (only on warn/tight margin), always, or never")
    p.add_argument("--cam", default="CAM_FRONT", help="camera for overlay (default: CAM_FRONT)")
    p.add_argument("--drop", action="append", default=[], help="drop object: ID:reason")
    p.add_argument("--note", action="append", default=[], help="note on object: ID:text")
    p.add_argument("--change", action="append", default=[], help="edit object: ID:field=val,...")
    p.add_argument("--light", default="", help="set own light: state,fwd,left,head")
    p.add_argument("--say", default="", help="add a map note via m.say()")
    p.add_argument("--checked", default="", help="if set, save refined map_<step>.txt with this checked text")
    a = p.parse_args(argv)

    m = textmap.load(a.frame_dir)
    _apply_edits(m, a)

    speed = float(a.speed) if a.speed is not None else max(3.0, float(m.data.get("speed_mps") or 6.0))
    ticks = max(2, int(a.ticks))
    horizon = float(a.horizon) if a.horizon > 0 else max(22.0, speed * ticks * 0.05 + 16.0)
    shifts = [float(x) for x in a.shifts.split(",") if x.strip()] or [0.0]
    explicit_wps = json.loads(a.wps) if a.wps.strip() else None

    cands = _build_candidates(m, a.mode, explicit_wps, shifts, horizon_m=horizon, step_m=a.step)
    evaluated: List[Tuple[str, str, List[List[float]]]] = []
    for name, wps in cands.items():
        chk = m.check_plan(wps, target_speed=speed, ticks=ticks)
        evaluated.append((name, chk, wps))
    evaluated.sort(key=_rank_key)

    for idx, (name, chk, wps) in enumerate(evaluated[:5]):
        tag = "*" if idx == 0 else " "
        print(f"{tag} {name}: {chk}")
        if idx == 0 or (idx == 1 and not evaluated[0][1].startswith("CHECK_PLAN OK")):
            print(f"    wps={json.dumps(wps, separators=(',', ':'))}")

    best_name, best_chk, _ = evaluated[0]
    is_ok, min_edge, obj_gap, corr, r_min = _parse_check_metrics(best_chk)
    if ticks > 16 and (not is_ok or r_min < 25.0):
        print(f"WARN_TICKS: reduce ticks to 14-16 for tight turn / warning (got ticks={ticks}, R_min={r_min:.1f}m)")
    if r_min < 30.0 and speed * speed / max(r_min, 0.5) > 3.8:
        safe_v = math.sqrt(3.5 * max(r_min, 1.0))
        print(f"WARN_SPEED: lat accel too high at v={speed:.1f}m/s for R={r_min:.1f}m; reduce target_speed <= {safe_v:.1f}m/s")
    lane_missing = not bool((m.data.get("lane") or {}).get("path"))
    needs_overlay = (
        a.overlay == "always"
        or (a.overlay == "auto" and (not is_ok or min_edge < 0.50 or obj_gap < 1.0 or corr > 2.4 or r_min < 25.0 or lane_missing))
    )
    if needs_overlay and a.overlay != "never":
        top_plans = {name: wps for name, _, wps in evaluated[:3]}
        ov_path = m.overlay(a.cam, plans=top_plans)
        print(f"OVERLAY: {ov_path} (inspect with read_file MediaResolution=medium)")
    else:
        print(f"OVERLAY: skipped (best={best_name} OK, safe margin)")

    if a.checked.strip():
        print(m.save(checked=a.checked.strip()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
