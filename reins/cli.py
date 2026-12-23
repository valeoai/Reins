"""reins: run frontier agents on closed-loop driving benchmarks.

    reins doctor                                  check the install (CARLA, benchmark, GPU, services, agent CLIs)
    reins check-agent claude --model claude-haiku-5-5   isolation preflight on a fake simulator (no CARLA, a few cents)
    reins run 2091 --agent codex --model gpt-6.2-sol --config bev        drive one route
    reins batch benchmark/routes/dev10.txt --agent claude --model claude-opus-5-5 --config depseg
    reins batch routes.txt --hpc-lanes 4 --out sessions/b2d --agent claude --config bev   CARLA on an HPC cluster (docs/HPC.md)
    reins summarize sessions/*                    driving score, success rate, infractions
"""

from __future__ import annotations

import json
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
    from reins.run import healthy, has_scene, lidar_used
    print("Reins doctor")
    good = True
    venv_dir = Path(os.environ.get("VENV_DIR", REPO / ".venv"))
    py = venv_dir / "bin/python"
    good &= ok(py.exists(), f"daemon interpreter {py}", "bash scripts/setup.sh")
    carla = Path(os.environ.get("CARLA_ROOT", Path.home() / "carla"))
    carla_ok = ok((carla / "CarlaUE4.sh").exists(), f"CARLA 0.9.15 at {carla}", "bash scripts/setup_carla.sh (or set CARLA_ROOT)")
    good &= carla_ok
    if carla_ok:
        maps_sentinel = carla / "CarlaUE4/Content/Carla/Maps/Town12/Town12_Tile_5_5.uexp"
        good &= ok(maps_sentinel.is_file(), "  CARLA AdditionalMaps (Town11-15)", "bash scripts/setup_carla.sh")
    good &= ok((REPO / "third_party/Bench2Drive/.probe_patched").is_file(), "Bench2Drive (patched)", "bash scripts/setup_bench2drive.sh")
    n = len(list((REPO / "routes/bench2drive220").glob("route_*.xml")))
    good &= ok(n == 220, f"Bench2Drive routes split ({n}/220)", "bash scripts/setup_bench2drive.sh")
    f2d = Path(os.environ.get("F2D_CARLA_ROOT", Path.home() / "f2d_carla"))
    f2d_ok = ok((f2d / "CarlaUE4.sh").exists(), f"Fail2Drive CARLA at {f2d} (optional)", "bash scripts/setup_fail2drive.sh")
    if f2d_ok:
        sl_dir = REPO / "third_party/fail2drive/scenario_runner/speed_limits"
        n_sl = sum(1 for p in sl_dir.glob("*_speed_limits.npy") if p.is_file() and p.stat().st_size > 0)
        ok(n_sl >= 12, f"  Fail2Drive speed-limit maps ({n_sl}/12)", "bash scripts/setup_fail2drive.sh")
    t2d = Path(os.environ.get("TAIL2DRIVE_ROOT", REPO / "third_party/tail2drive"))
    t2d_carla = Path(os.environ.get("T2D_CARLA_ROOT", Path.home() / "carla-1.0"))
    t2d_bin = os.environ.get("T2D_CARLA_BIN", "")
    t2d_packs = Path(os.environ.get("CORNER_PACKS", t2d / "content-packs"))
    t2d_sim_ok = (Path(t2d_bin).is_file() if t2d_bin else (t2d_carla / "CarlaUnreal.sh").exists())
    ok((t2d / "release/tail2drive-75/manifest.json").is_file() and t2d_sim_ok
       and any(t2d_packs.glob("*/carla-pack.json")),
       f"Tail2Drive (checkout {t2d}, CARLA 1.0 {t2d_bin or t2d_carla}, packs {t2d_packs}) (optional)",
       "bash scripts/setup_tail2drive.sh")
    lb2 = REPO / "third_party/lead/3rd_party/leaderboard/leaderboard"
    n_l6 = len(list((REPO / "third_party/lead/data/benchmark_routes/longest6").glob("*.xml")))
    n_t13 = len(list((REPO / "third_party/lead/data/benchmark_routes/Town13").glob("*.xml")))
    ok(lb2.is_dir() and n_l6 == 36 and n_t13 == 20,
       f"CARLA Leaderboard 2.0: Longest6 v2 ({n_l6}/36) + Town13 Val ({n_t13}/20) (optional)",
       "bash scripts/setup_leaderboard2.sh")
    ok((REPO / "tools/controller_model.json").is_file(), "controller model tools/controller_model.json (configs map, map-lidar)",
       "restore tools/controller_model.json from the repository")
    gpu = shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0
    good &= ok(bool(gpu), "NVIDIA GPU visible", "CARLA renders on the GPU")
    carla_port = int(os.environ.get("CARLA_PORT", 20000))
    probe_port = int(os.environ.get("PROBE_PORT", 8790))
    for port, hint in (
        (carla_port, f"a previous session may still be running: bash scripts/clean_carla.sh {carla_port}"),
        (probe_port, f"another probe daemon or relay may be listening on :{probe_port}"),
    ):
        with socket.socket() as s:
            free = s.connect_ex(("127.0.0.1", port)) != 0
        good &= ok(free, f"port {port} free", hint)
    addr = os.environ.get("REINS_PERCEPTION_ADDR", "127.0.0.1:8795")
    up = healthy(addr)
    ok(up, f"perception service at {addr} (configs depseg, bev, map, map-lidar)", "bash scripts/start_perception.sh")
    if up:
        scene_up = ok(has_scene(addr), "  with the BEV segmentation service (configs bev, map, map-lidar)",
                      "BEV=1 bash scripts/run_perception_server.sh (or bash scripts/start_perception.sh)")
        if scene_up:
            used = lidar_used(addr)
            if used is True:
                ok(True, "  BEV checkpoint mode: LiDAR (config map-lidar; use visiononly_resnet34 for bev, map)")
            elif used is False:
                ok(True, "  BEV checkpoint mode: camera-only (configs bev, map; use noradar_resnet34 for map-lidar)")
    token = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "token"
    ok(bool(os.environ.get("HF_TOKEN")) or token.is_file(), "Hugging Face token (SAM 3 is gated; configs depseg, bev, map, map-lidar)",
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


def _session_benchmark(session: Path) -> str:
    for fname in ("session.json", "result.json", "driver.json"):
        p = session / fname
        if p.is_file():
            try:
                data = json.loads(p.read_text())
                if isinstance(data, dict) and data.get("benchmark"):
                    return str(data["benchmark"])
            except (OSError, json.JSONDecodeError):
                continue
    return "bench2drive"


def summarize(rest):
    kinds = set()
    for arg in rest:
        if arg.startswith("-"):
            continue
        p = Path(arg)
        if p.is_dir():
            kinds.add("alpasim" if _session_benchmark(p) == "alpasim" else "carla")
    if len(kinds) > 1:
        print("ERROR: cannot mix CARLA and AlpaSim sessions in one `reins summarize` call", file=sys.stderr)
        return 2
    tool = "tools/alpasim_cost.py" if kinds == {"alpasim"} else "tools/summarize_results.py"
    return subprocess.call([sys.executable, str(REPO / tool), *rest])


def batch(args, rest):
    from reins import run
    routes = [l.split("#")[0].strip() for l in Path(args.routes).read_text().splitlines()]
    routes = [r for r in routes if r]
    if args.hpc_lanes:
        from reins import hpc_batch
        return hpc_batch.run(routes, args.hpc_lanes, args.out, rest, first_lane=args.first_lane,
                             stop_pool=args.stop_pool, first_port=args.first_port)
    failed = 0
    for i, route in enumerate(routes, 1):
        print(f"--- {i}/{len(routes)}: route {route}")
        try:
            rc = run.main([route, *rest])
            if rc not in (None, 0):
                failed += 1
        except SystemExit as e:  # one failed launch does not stop the batch; infra failures are rerun
            if e.code not in (None, 0):
                failed += 1
            print(f"    route {route} did not complete: {e}")
    return 1 if failed else 0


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
        p.add_argument("--hpc-lanes", type=int, default=0,
                       help="drive this many routes at once in the --hpc-pool job (HPC_POOL), one per lane (docs/HPC.md)")
        p.add_argument("--first-lane", type=int, default=0, help="with --hpc-lanes: lanes first-lane, first-lane + 1...")
        p.add_argument("--first-port", type=int, default=8800, help="with --hpc-lanes: first local probe port (default 8800)")
        p.add_argument("--out", type=Path, help="with --hpc-lanes: one session per route here; run again to drive the rest")
        p.add_argument("--stop-pool", action="store_true", help="with --hpc-lanes: end the job once every drive is done")
        args, extra = p.parse_known_args(rest)
        if args.hpc_lanes and not args.out:
            p.error("--hpc-lanes needs --out")
        if not args.hpc_lanes and (args.first_lane or args.out or args.stop_pool or args.first_port != 8800):
            p.error("--first-lane, --first-port, --out and --stop-pool need --hpc-lanes")
        return batch(args, extra)
    if cmd == "summarize":
        return summarize(rest)
    if cmd == "mcp":
        from reins import mcp_server
        sys.argv = ["reins.mcp_server", *rest]
        return mcp_server.main()
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
