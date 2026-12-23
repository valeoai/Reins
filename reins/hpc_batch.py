"""Routes or AlpaSim scenes driven side by side, their simulators in one job on an HPC cluster (docs/HPC.md).

    reins batch routes.txt --hpc-lanes 4 --out sessions/b2d --agent claude --config bev [--benchmark fail2drive]

Each of the lanes first-lane .. first-lane + hpc-lanes - 1 of the job drives one route at a time, with
`reins run --hpc-pool` (session OUT/<route>, its output in OUT/logs/). How many lanes share a GPU is set where
the job is submitted (scripts/hpc_pool.sbatch POOL LANES_PER_GPU). The same command again drives only the
routes without a scored result: a failed attempt is moved to OUT/failed/ first. A route the leaderboard scored
counts as done, whatever its score, and an AlpaSim scene that ran to its end. Needs HPC_HOST, HPC_CODE and HPC_POOL (or --hpc-pool among the run options).
"""

from __future__ import annotations

import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional

REPO = Path(__file__).resolve().parents[1]


def completed(session: Path) -> bool:
    """The leaderboard recorded the route (a failed route is scored too), or the AlpaSim scene ran to its end."""
    try:
        result = json.loads((session / "result.json").read_text())
        if result.get("benchmark") == "alpasim":
            return result["status"] == "completed"
        return bool(result["_checkpoint"]["records"])
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return False


def ssh(command: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", os.environ["HPC_HOST"], command],
                          stdin=subprocess.DEVNULL, capture_output=True, text=True)


def pool_lanes(pool: str) -> int:
    """How many lanes the job has (it writes POOL/pool.json once they are up)."""
    p = ssh(f"cat {shlex.quote(pool + '/pool.json')}")
    if p.returncode != 0:
        raise SystemExit(f"no {pool}/pool.json: is the job running? ({p.stderr.strip()[-200:]})")
    return int(json.loads(p.stdout)["lanes"])


def option(rest: List[str], name: str) -> Optional[str]:
    for i, a in enumerate(rest):
        if a == name and i + 1 < len(rest):
            return rest[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def run(routes: List[str], lanes: int, out: Path, rest: List[str], first_lane: int = 0, stop_pool: bool = False,
        first_port: int = 8800, stagger: float = 10.0) -> int:
    for name in ("--session", "--hpc-lane", "--probe-port"):
        if option(rest, name) is not None:
            raise SystemExit(f"{name} is set by the batch, one for each route")
    pool = option(rest, "--hpc-pool") or os.environ.get("HPC_POOL", "")
    if not pool or not os.environ.get("HPC_HOST") or not os.environ.get("HPC_CODE"):
        raise SystemExit("an HPC batch needs HPC_HOST, HPC_CODE and HPC_POOL (or --hpc-pool)")
    have = pool_lanes(pool)
    if lanes < 1 or first_lane < 0 or first_lane + lanes > have:
        raise SystemExit(f"lanes {first_lane} to {first_lane + lanes - 1} asked for, the job has {have}")
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    unique = list(dict.fromkeys(routes))
    if len(unique) < len(routes):
        print(f"warning: dropped {len(routes) - len(unique)} duplicate route(s)", flush=True)
    routes = unique
    todo: "queue.Queue[str]" = queue.Queue()
    for r in routes:
        if completed(out / r):
            print(f"{r}: done before", flush=True)
            continue
        if (out / r).exists():
            failed_dir = out / "failed"
            failed_dir.mkdir(exist_ok=True)
            stamp = time.strftime("%m%d_%H%M%S")
            dest = failed_dir / f"{r}_{stamp}"
            n = 1
            while dest.exists():
                dest = failed_dir / f"{r}_{stamp}_{n}"
                n += 1
            (out / r).rename(dest)
        todo.put(r)

    def worker(i: int) -> None:
        time.sleep(i * stagger)
        lane = first_lane + i
        while True:
            try:
                route = todo.get_nowait()
            except queue.Empty:
                return
            print(f"{time.strftime('%T')} lane {lane}: {route}", flush=True)
            (out / "logs").mkdir(exist_ok=True)
            with open(out / "logs" / f"{route}_{time.strftime('%m%d_%H%M%S')}.log", "w") as log:
                subprocess.run([sys.executable, "-u", "-m", "reins.run", route, *rest, "--hpc-pool", pool,
                                "--hpc-lane", str(lane), "--probe-port", str(first_port + lane), "--session", str(out / route)],
                               env={**os.environ, "PYTHONPATH": str(REPO)}, cwd=REPO,
                               stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
            print(f"{time.strftime('%T')} lane {lane}: {route} " + ("scored" if completed(out / route) else "NOT SCORED, see its log"),
                  flush=True)

    print(f"{todo.qsize()} routes on {lanes} of the job's {have} lanes", flush=True)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(lanes)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if stop_pool:
        p = ssh(f"touch {shlex.quote(pool + '/stop')}")
        if p.returncode != 0:
            print(f"warning: could not create {pool}/stop: {p.stderr.strip()[-200:]}", flush=True)
    done = [r for r in routes if completed(out / r)]
    print(f"BATCH_DONE {len(done)} of {len(routes)} routes scored", flush=True)
    if done:
        summary = "tools/alpasim_cost.py" if option(rest, "--benchmark") == "alpasim" else "tools/summarize_results.py"
        subprocess.run([sys.executable, str(REPO / summary), *(str(out / r) for r in done)])
    return 0 if len(done) == len(routes) else 1
