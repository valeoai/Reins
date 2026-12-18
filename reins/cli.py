"""reins: run frontier agents on closed-loop driving benchmarks.

    reins doctor                                  check the install (CARLA, benchmark, GPU, services, agent CLIs)
    reins check-agent claude --model claude-haiku-5-5   isolation preflight on a fake simulator (no CARLA, a few cents)
    reins run 2091 --agent codex --model gpt-6.2-sol --config bev        drive one route
    reins batch benchmark/routes/dev10.txt --agent claude --model claude-opus-5-5 --config depseg
    reins summarize sessions/*                    driving score, success rate, infractions
"""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def ok(flag, what, fix=""):
    print(f"  [{'ok' if flag else '!!'}] {what}" + ("" if flag or not fix else f"\n        -> {fix}"))
    return flag


def doctor(args):
    from reins import adapters as agents
    from reins.run import healthy, has_scene
    print("Reins doctor")
    good = True
    py = REPO / ".venv/bin/python"
    good &= ok(py.exists(), f"daemon interpreter {py}", "bash scripts/setup.sh")
    carla = Path(os.environ.get("CARLA_ROOT", Path.home() / "carla"))
    good &= ok((carla / "CarlaUE4.sh").exists(), f"CARLA 0.9.15 at {carla}", "bash scripts/setup_carla.sh (or set CARLA_ROOT)")
    good &= ok((REPO / "third_party/Bench2Drive/leaderboard").is_dir(), "Bench2Drive (patched)", "bash scripts/setup_bench2drive.sh")
    n = len(list((REPO / "routes/bench2drive220").glob("route_*.xml")))
    good &= ok(n == 220, f"Bench2Drive routes split ({n}/220)", "bash scripts/setup_bench2drive.sh")
    f2d = Path(os.environ.get("F2D_CARLA_ROOT", Path.home() / "f2d_carla"))
    ok((f2d / "CarlaUE4.sh").exists(), f"Fail2Drive CARLA at {f2d} (optional)", "bash scripts/setup_fail2drive.sh")
    lb2 = REPO / "third_party/lead/3rd_party/leaderboard/leaderboard"
    n_l6 = len(list((REPO / "third_party/lead/data/benchmark_routes/longest6").glob("*.xml")))
    n_t13 = len(list((REPO / "third_party/lead/data/benchmark_routes/Town13").glob("*.xml")))
    ok(lb2.is_dir() and n_l6 == 36 and n_t13 == 20,
       f"CARLA Leaderboard 2.0: Longest6 v2 ({n_l6}/36) + Town13 Val ({n_t13}/20) (optional)",
       "bash scripts/setup_leaderboard2.sh")
    gpu = shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    good &= ok(bool(gpu), "NVIDIA GPU visible", "CARLA renders on the GPU")
    for port in (int(os.environ.get("CARLA_PORT", 20000)), int(os.environ.get("PROBE_PORT", 8790))):
        with socket.socket() as s:
            free = s.connect_ex(("127.0.0.1", port)) != 0
        ok(free, f"port {port} free", "a previous session may still be running: bash scripts/clean_carla.sh")
    addr = os.environ.get("REINS_PERCEPTION_ADDR", "127.0.0.1:8795")
    up = healthy(addr)
    ok(up, f"perception service at {addr} (configs depseg, bev)", "bash scripts/run_perception_server.sh")
    if up:
        ok(has_scene(addr), "  with the BEV segmentation service (config bev)", "start it with --tfv6-addr")
    token = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    ok(bool(os.environ.get("HF_TOKEN")) or token.is_file(), "Hugging Face token (SAM 3 is gated; configs depseg, bev)",
       "a person must request access to facebook/sam3 on huggingface.co, then `hf auth login`")
    usable = []
    for name, cls in agents.AGENTS.items():
        a = cls()
        if ok(bool(a.available()), f"agent CLI {name} ({a.cli})", f"install {a.cli} to use --agent {name}"):
            if ok(a.logged_in(), f"  {name} credentials", f"a person must log in to {a.cli} (or set its API key)"):
                usable.append(name)
    good &= ok(bool(usable), "at least one agent family usable: " + (", ".join(usable) or "none"),
               "install and log in to claude, codex or agy")
    print("Ready to drive." if good else "Fix the items marked !! first.")
    return 0 if good else 1


def check_agent(args):
    from reins import adapters as agents
    from reins.drive import IsolationError, check_agent as run_check
    agent = agents.get(args.agent)
    if not agent.available():
        sys.exit(f"{agent.cli} is not on PATH")
    try:
        session = run_check(agent, args.model, args.effort)
    except (IsolationError, ValueError, OSError) as e:
        print(f"FAILED: {e}")
        return 1
    print(f"PASSED: {args.agent} connected to the carla MCP server, read the protocol, called status, "
          f"and used no other tool. Transcript: {session}/isolation_check.jsonl")
    return 0


def batch(args, rest):
    from reins import run
    routes = [l.split("#")[0].strip() for l in Path(args.routes).read_text().splitlines()]
    routes = [r for r in routes if r]
    for i, route in enumerate(routes, 1):
        print(f"--- {i}/{len(routes)}: route {route}")
        try:
            run.main([route, *rest])
        except SystemExit as e:  # one failed launch does not stop the batch; infra failures are rerun
            print(f"    route {route} did not complete: {e}")
    return 0


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0
    cmd, rest = argv[0], argv[1:]
    import argparse
    if cmd == "doctor":
        return doctor(None)
    if cmd == "check-agent":
        p = argparse.ArgumentParser(prog="reins check-agent")
        p.add_argument("agent")
        p.add_argument("--model", default="", help="default: the CLI's own default model")
        p.add_argument("--effort", default="")
        return check_agent(p.parse_args(rest))
    if cmd == "run":
        from reins import run
        return run.main(rest)
    if cmd == "batch":
        p = argparse.ArgumentParser(prog="reins batch")
        p.add_argument("routes", help="a file with one route per line")
        args, extra = p.parse_known_args(rest)
        return batch(args, extra)
    if cmd == "summarize":
        return subprocess.call([sys.executable, str(REPO / "tools/summarize_results.py"), *rest])
    if cmd == "mcp":
        from reins import mcp_server
        sys.argv = ["reins.mcp_server", *rest]
        return mcp_server.main()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
