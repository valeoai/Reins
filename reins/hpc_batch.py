"""Routes or AlpaSim scenes driven side by side, their simulators in one job on an HPC cluster (docs/HPC.md).

    reins batch routes.txt --hpc-lanes 4 --out sessions/b2d --agent claude --config bev [--benchmark fail2drive|tail2drive|longest6|town13]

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
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, Optional, Set

from reins.hpc_mailbox import NAME

REPO = Path(__file__).resolve().parents[1]
STAGGER_S = 10.0
UNSCORED_CARLA_STATUSES = {
    "Started",
    "Failed - Agent couldn't be set up",
    "Failed - Agent's sensors were invalid",
    "Failed - Simulation crashed",
}


def completed(session: Path) -> bool:
    """The leaderboard recorded the route (a failed route is scored too), Tail2Drive wrote an unscored-free
    scored.json, or the AlpaSim scene ran to its end."""
    scored_path = session / "scored.json"
    if scored_path.is_file():
        try:
            scored = json.loads(scored_path.read_text())
            return bool(scored.get("score")) and not scored.get("issue")
        except (OSError, json.JSONDecodeError, TypeError, AttributeError):
            return False
    try:
        meta = json.loads((session / "session.json").read_text())
        if meta.get("benchmark") == "tail2drive":
            return False
    except (FileNotFoundError, json.JSONDecodeError, TypeError, AttributeError):
        pass
    try:
        result = json.loads((session / "result.json").read_text())
        if result.get("benchmark") == "alpasim":
            return result["status"] == "completed"
        records = result["_checkpoint"]["records"]
        if not records:
            return False
        return all(
            isinstance(rec, dict) and bool(rec.get("status")) and rec.get("status") not in UNSCORED_CARLA_STATUSES
            for rec in records
        )
    except (FileNotFoundError, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return False


def ssh(command: str) -> subprocess.CompletedProcess:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "--", os.environ["HPC_HOST"], command],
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
        first_port: int = 8800, stagger: Optional[float] = None) -> int:
    stagger_s = STAGGER_S if stagger is None else stagger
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
    bad_routes = [r for r in routes if not NAME.match(r)]
    if bad_routes:
        raise SystemExit(f"invalid HPC route name(s) {bad_routes!r}: use route ids/names (letters, digits, _ . -), not paths")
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

    todo_count = todo.qsize()
    stop_event = threading.Event()
    procs_lock = threading.Lock()
    active_procs: Set[subprocess.Popen] = set()
    interrupted = False

    def _kill_proc(proc: subprocess.Popen) -> None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            try:
                proc.terminate()
            except OSError:
                pass

    def _terminate_children() -> None:
        stop_event.set()
        with procs_lock:
            procs = list(active_procs)
        for proc in procs:
            _kill_proc(proc)

    def worker(i: int) -> None:
        if i > 0 and stagger_s > 0:
            if stop_event.wait(i * stagger_s):
                return
        lane = first_lane + i
        while not stop_event.is_set():
            try:
                route = todo.get_nowait()
            except queue.Empty:
                return
            print(f"{time.strftime('%T')} lane {lane}: {route}", flush=True)
            (out / "logs").mkdir(exist_ok=True)
            cmd = [sys.executable, "-u", "-m", "reins.run", route, *rest, "--hpc-pool", pool,
                   "--hpc-lane", str(lane), "--probe-port", str(first_port + lane), "--session", str(out / route)]
            with open(out / "logs" / f"{route}_{time.strftime('%m%d_%H%M%S')}.log", "w") as log:
                proc = subprocess.Popen(cmd, env={**os.environ, "PYTHONPATH": str(REPO)}, cwd=REPO,
                                        stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                        start_new_session=True)
                with procs_lock:
                    active_procs.add(proc)
                    if stop_event.is_set():
                        _kill_proc(proc)
                try:
                    proc.wait()
                finally:
                    with procs_lock:
                        active_procs.discard(proc)
            print(f"{time.strftime('%T')} lane {lane}: {route} " + ("scored" if completed(out / route) else "NOT SCORED, see its log"),
                  flush=True)

    n_workers = min(lanes, todo_count)
    print(f"{todo_count} routes on {n_workers} of the job's {have} lanes", flush=True)
    on_main = threading.current_thread() is threading.main_thread()
    prev_handlers = {}
    if on_main:
        def _on_signal(signum, _frame):
            nonlocal interrupted
            if interrupted:
                return
            interrupted = True
            stop_event.set()
        for sig in (signal.SIGINT, signal.SIGTERM):
            prev_handlers[sig] = signal.signal(sig, _on_signal)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_workers)]
    terminated = False
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            if interrupted and not terminated:
                _terminate_children()
                terminated = True
            for t in threads:
                if t.is_alive():
                    t.join(timeout=0.5)
                    if interrupted and not terminated:
                        _terminate_children()
                        terminated = True
    finally:
        if interrupted:
            _terminate_children()
        if on_main:
            for sig, prev in prev_handlers.items():
                signal.signal(sig, prev)
    if stop_pool:
        if interrupted:
            print("warning: skipping --stop-pool because batch was interrupted", flush=True)
        elif todo_count == 0:
            print("warning: skipping --stop-pool because no routes needed to be driven", flush=True)
        elif lanes < have:
            print(f"warning: skipping --stop-pool because batch used {lanes} of {have} lanes (pool may be shared)", flush=True)
        else:
            p = ssh(f"touch {shlex.quote(pool + '/stop')}")
            if p.returncode != 0:
                print(f"warning: could not create {pool}/stop: {p.stderr.strip()[-200:]}", flush=True)
    done = [r for r in routes if completed(out / r)]
    print(f"BATCH_DONE {len(done)} of {len(routes)} routes scored", flush=True)
    existing_sessions = [str(out / r) for r in routes if (out / r).is_dir()]
    if existing_sessions:
        bench = option(rest, "--benchmark")
        summary = ("tools/alpasim_cost.py" if bench == "alpasim"
                   else "tools/t2d_score.py" if bench == "tail2drive"
                   else "tools/summarize_results.py")
        subprocess.run([sys.executable, str(REPO / summary), *existing_sessions])
    if interrupted:
        return 130
    return 0 if len(done) == len(routes) else 1
