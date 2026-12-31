#!/usr/bin/env python3
"""A driver with no language model in the loop: the reference point an LLM driver is measured against.

    python -m reins.baseline_driver <ADDR> --policy route [--ticks 40] [--speed 5.0]

    route  the null driver: the sparse nav points handed straight to `apply_plan` at a constant
           speed, blind to traffic, lights and the scenario. Any driver scoring below this on a
           route did worse than not thinking at all.

It sends every driving command with a `why`, so decisions.jsonl records what it is. Run it by hand
against a session started with scripts/run_session.sh.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reins.client import ProbeClient  # noqa: E402

WHY = {
    "route": "baseline: follow the sparse nav points at a constant speed, blind to the scene",
    "tfv6": "baseline: pure closed-loop TransFuser v6 autopilot with no LLM in the loop",
    "flexfuser": "baseline: pure closed-loop FlexFuser-D1 autopilot with no LLM in the loop",
}


def _waypoints_for_nav(nav: Optional[Sequence[Sequence[float]]]) -> List[List[float]]:
    """Build a valid >=2-point plan from route_points_ego, continuing straight when <2 remain."""
    pts = [[float(p[0]), float(p[1])] for p in (nav or [])]
    if len(pts) >= 2:
        return pts
    if len(pts) == 1:
        x, y = pts[0]
        if math.hypot(x, y) >= 1.0 and x > 0.0:
            return [[round(x * 0.5, 2), round(y * 0.5, 2)], [x, y]]
    return [[2.0, 0.0], [5.0, 0.0]]


def run_driver(probe: ProbeClient, *, policy: str = "route", ticks: int = 40, speed: float = 5.0,
               replan_every: int = 1) -> int:
    status = probe.call("status")
    if not status.get("ok"):
        print(f"status refused: {status.get('error')}")
        return 1
    n = 0
    while True:
        if policy in ("tfv6", "flexfuser"):
            cmd_name = "flexfuser_cruise" if policy == "flexfuser" else "tfv6_cruise"
            reply = probe.call(
                cmd_name, max_ticks=1200, replan_every=replan_every,
                pure=(policy == "flexfuser"),
                creeping=True, wake_on_signal=False, wake_on_maneuver=False,
                wake_on_hazard=False, wake_on_emergency=False,
                max_speed_std=999.0, max_route_spread=999.0, stall_ticks=0,
                percept=False, why=WHY[policy],
            )
        else:
            percept = probe.call("percept")
            if not percept.get("ok"):
                print(f"percept refused: {percept.get('error')}")
                return 1
            nav = ((percept.get("observe") or {}).get("nav") or {}).get("route_points_ego")
            wps = _waypoints_for_nav(nav)
            reply = probe.call("apply_plan", waypoints=wps, ticks=ticks, target_speed=speed, why=WHY["route"])
        n += 1
        if not reply.get("ok"):
            print(f"command refused: {reply.get('error')}")
            return 1
        res = reply.get("result") or {}
        st = reply.get("status") or {}
        if policy in ("tfv6", "flexfuser") or n % 10 == 0:
            step_val = st.get("step")
            step_str = "-" if step_val is None else f"{step_val:>5}"
            print(f"cmd {n:>4}  step {step_str}  v={st.get('speed_mps')}  "
                  f"progress={(st.get('route') or {}).get('progress_pct')}%", flush=True)
        if res.get("reason") in ("route_end", "shutdown"):
            print(f"done: {res.get('reason')} after {n} commands")
            break
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("addr")
    ap.add_argument("--policy", choices=sorted(WHY), required=True)
    ap.add_argument("--ticks", type=int, default=40, help="ticks per command (default %(default)s)")
    ap.add_argument("--speed", type=float, default=5.0, help="route policy: target speed, m/s")
    ap.add_argument("--replan-every", type=int, default=1, help="tfv6/flexfuser policy: ticks between replans (1=native rate)")
    ap.add_argument("--wait", type=float, default=900.0)
    args = ap.parse_args(argv)

    probe = ProbeClient(args.addr, wait_s=args.wait)
    return run_driver(probe, policy=args.policy, ticks=args.ticks, speed=args.speed, replan_every=args.replan_every)


if __name__ == "__main__":
    raise SystemExit(main())
