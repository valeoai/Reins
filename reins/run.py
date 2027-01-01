"""Run one route with one agent: launch the session, drive it, record the result.

    python -m reins.run --agent codex --model gpt-6.2-sol --config bev 2091
    python -m reins.run --agent claude --model claude-opus-5-5 --config cam --benchmark fail2drive Base_Animals_0075
    python -m reins.run --agent none --config cam 2091          # route follower, no LLM: an install check

Blocks until the route is scored. A session directory holds everything: result.json (the
leaderboard's scores), the agent's transcript, every command with its `why`, the frames it saw,
and the code it wrote.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from reins import adapters as agents, prompt
from reins.client import ProbeClient
from reins.drive import IsolationError, drive, drive_stateless

REPO = Path(__file__).resolve().parents[1]
LIBRARY = REPO / "reins" / "driver_lib"

# The four steps of the paper's perception ladder. Every configuration has the code tool.
CONFIGS = {
    "cam":    dict(track="sensors", perception=False, bev=False, library=False),
    "depseg": dict(track="sensors", perception=True, bev=False, library=False),
    "bev":    dict(track="sensors", perception=True, bev=True, library=True),
    "gt":     dict(track="privileged", perception=False, bev=False, library=False),
}
LEADERBOARD = {
    "bench2drive": "Bench2Drive",
    "fail2drive": "Fail2Drive",
    "longest6": "CARLA Leaderboard 2.0 (Longest6 v2)",
    "town13": "CARLA Leaderboard 2.0 (Town13 Val)",
}


def healthy(addr, path="/health"):
    try:
        with urllib.request.urlopen(f"http://{addr}{path}", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def has_scene(addr):
    req = urllib.request.Request(f"http://{addr}/scene", data=b"{}", method="POST")
    try:
        urllib.request.urlopen(req, timeout=10)
        return True
    except urllib.error.HTTPError as e:
        return e.code != 404
    except OSError:
        return False


def has_plan(addr):
    req = urllib.request.Request(f"http://{addr}/plan", data=b"{}", method="POST")
    try:
        urllib.request.urlopen(req, timeout=10)
        return True
    except urllib.error.HTTPError as e:
        return e.code != 404
    except OSError:
        return False


def tfv6_info(addr) -> dict:
    """Query /tfv6_health on the perception service to discover checkpoint, LiDAR/Radar and camera count."""
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(f"http://{addr}/tfv6_health", timeout=5) as r:
            out = json.loads(r.read())
            return out if isinstance(out, dict) and out.get("ok") else {}
    except OSError:
        return {}


def probe(addr, *args, wait=None, timeout=None):
    cmd = [sys.executable, "-m", "reins.client", addr]
    if wait:
        cmd += ["--wait", str(wait)]
    return subprocess.run(cmd + list(args), capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "PYTHONPATH": str(REPO)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("route", help="Bench2Drive route id, or Fail2Drive route name or id")
    p.add_argument("--agent", required=True, help=f"{', '.join(agents.AGENTS)}, or none (route follower)")
    p.add_argument("--model", default="", help="the agent's model id (default: the agent CLI's own default model)")
    p.add_argument("--effort", default="", help="reasoning effort, if the agent CLI supports it")
    p.add_argument("--unknown-tools", choices=("end", "error"), default="end",
                   help="a call to a tool the CLI never advertised: end the drive (the paper's protocol) or "
                        "let the CLI answer it with an error (a variant, recorded in driver.json)")
    p.add_argument("--config", choices=CONFIGS, default="bev")
    p.add_argument("--benchmark", choices=LEADERBOARD, default="bench2drive")
    p.add_argument("--perception-addr", default=os.environ.get("REINS_PERCEPTION_ADDR", "127.0.0.1:8795"))
    p.add_argument("--session", type=Path, help="session directory (default sessions/<stamp>_route_<id>_<config>)")
    p.add_argument("--carla-port", type=int, default=int(os.environ.get("CARLA_PORT", 20000)))
    p.add_argument("--probe-port", type=int, default=int(os.environ.get("PROBE_PORT", 8790)))
    p.add_argument("--gpu", type=int, default=int(os.environ.get("GPU_RANK", 0)))
    p.add_argument("--load-timeout", type=int, default=900)
    p.add_argument("--reset-every", type=int, default=0,
                   help="spawn a fresh agent every N advancing decisions with persistent mission_log.md (0 = off)")
    p.add_argument("--max-context", type=int, default=0,
                   help="spawn a fresh agent with mission_log.md once active context reaches this many tokens (0 = off)")
    p.add_argument("--guarded-cruise", action="store_true",
                   help="enable guarded closed-loop TransFuser v6 autopilot (`tfv6_cruise`) with LLM fallback (requires --config bev)")
    p.add_argument("--guard-mode", choices=("strict", "exception", "decision"), default="strict",
                   help="watchdog profile for --guarded-cruise: strict, exception, or decision (adds System-1.5 multimodal watchdog)")
    p.add_argument("--decision-addr", default=os.environ.get("REINS_DECISION_ADDR", "127.0.0.1:8786"),
                   help="localhost address of the System-1.5 decision_server.py microservice (used with --guard-mode decision)")
    a = p.parse_args(argv)
    cfg = CONFIGS[a.config]
    if a.guarded_cruise and not cfg["bev"]:
        sys.exit("--guarded-cruise requires --config bev (TransFuser v6 camera ring and /plan service)")

    session = (a.session or REPO / "sessions" /
               f"{datetime.datetime.now():%Y%m%d_%H%M%S}_route_{a.route}_{a.config}").resolve()
    if (session / "result.json").exists():
        sys.exit(f"{session} already has a result.json")
    session.mkdir(parents=True, exist_ok=True)
    addr = f"127.0.0.1:{a.probe_port}"
    perception = a.perception_addr if cfg["perception"] else ""
    if perception and not healthy(perception):
        sys.exit(f"no perception service at {perception}: start scripts/run_perception_server.sh"
                 + (" with the BEV segmentation service" if cfg["bev"] else ""))
    if cfg["bev"] and not has_scene(perception):
        sys.exit(f"the perception service at {perception} has no BEV segmentation service (--tfv6-addr)")
    if a.guarded_cruise and not has_plan(perception):
        sys.exit(f"the perception service at {perception} has no TFv6 /plan endpoint (restart perception & tfv6 servers)")
    if a.guarded_cruise and a.guard_mode == "decision" and not healthy(a.decision_addr):
        sys.exit(f"no System-1.5 decision service at {a.decision_addr}: start bash scripts/start_decision.sh")

    agent = agents.get(a.agent) if a.agent != "none" else None
    if agent and not agent.available():
        sys.exit(f"{agent.cli} is not on PATH")

    tf_info = tfv6_info(perception) if cfg["bev"] else {}
    use_lidar = bool(tf_info.get("use_lidar", False))
    use_radar = bool(tf_info.get("use_radar", False))
    num_tf_cams = int(tf_info.get("num_cameras", 6))
    print(f"=== {a.benchmark} route {a.route}, config {a.config}, agent {a.agent} {a.model}"
          + (f" [tfv6={tf_info.get('checkpoint', '?')} lidar={int(use_lidar)} radar={int(use_radar)}]" if cfg["bev"] else "")
          + f"\n    session: {session}")
    env = {**os.environ, "BENCHMARK": a.benchmark, "ACCESS": cfg["track"], "GPU_RANK": str(a.gpu),
           "CARLA_PORT": str(a.carla_port), "PROBE_PORT": str(a.probe_port), "PID_PRESET": "plus",
           "CODE_FULL_RES": "1", "PRIV_EXTRAS": "1" if cfg["track"] == "privileged" else "0",
           "TFV6_CAMERAS": "1" if cfg["bev"] else "0",
           "TFV6_LIDAR": "1" if use_lidar else "0",
           "TFV6_RADAR": "1" if use_radar else "0",
           "TFV6_NUM_CAMERAS": str(num_tf_cams),
           "TFV6_CRUISE_ADDR": (os.environ.get("TFV6_CRUISE_ADDR") or perception) if a.guarded_cruise else "",
           "TFV6_GUARD_MODE": a.guard_mode if a.guarded_cruise else "strict",
           "REINS_DECISION_ADDR": a.decision_addr if (a.guarded_cruise and a.guard_mode == "decision") else ""}
    env.pop("CARLA_PROBE_EXTRA_READ", None)
    # Security: never expose the System-1.5 API key to CARLA or driving agent subprocesses.
    env.pop("REINS_DECISION_API_KEY", None)
    with (session / "launcher.log").open("w") as log:
        launcher = subprocess.Popen(["bash", str(REPO / "scripts/run_session.sh"), a.route, str(session)],
                                    stdout=log, stderr=subprocess.STDOUT, env=env)

    def abort(why):
        print(f"    aborting: {why}", file=sys.stderr)
        probe(addr, "shutdown", f"why=operator abort: {why}", timeout=30)
        time.sleep(10)
        launcher.kill()
        subprocess.run(["bash", str(REPO / "scripts/clean_carla.sh"), str(a.carla_port)], capture_output=True)
        sys.exit(1)

    print(f"    waiting for the route to load (log: {session}/launcher.log)")
    try:
        reply = probe(addr, "status", wait=a.load_timeout, timeout=a.load_timeout + 60)
        access = json.loads(reply.stdout)["status"]["access"]
    except (subprocess.TimeoutExpired, ValueError, KeyError):
        abort(f"the session did not come up; see {session}/evaluator.log and carla.log")
    if access != cfg["track"]:
        abort(f"session reports access={access}, expected {cfg['track']}")

    meta = dict(benchmark=a.benchmark, route=a.route, config=a.config, track=cfg["track"],
                perception_addr=perception, guarded_cruise=bool(a.guarded_cruise),
                guard_mode=a.guard_mode if a.guarded_cruise else "",
                decision_addr=a.decision_addr if (a.guarded_cruise and a.guard_mode == "decision") else "",
                tfv6_checkpoint=tf_info.get("checkpoint", ""), tfv6_lidar=use_lidar, tfv6_radar=use_radar,
                started=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    if agent is None:
        policy = "tfv6" if a.guarded_cruise else "route"
        meta.update(agent=f"none ({'pure tfv6' if policy == 'tfv6' else 'route follower'})")
        (session / "driver.json").write_text(json.dumps(meta, indent=1))
        with (session / "driver_stdout.log").open("w") as out:
            subprocess.run([sys.executable, "-m", "reins.baseline_driver", addr, "--policy", policy],
                           stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO)})
        return finish(launcher, session, addr, 0)

    work = Path(tempfile.mkdtemp(prefix="reins-code-"))
    code = work / "code"
    code.mkdir()
    if cfg["library"]:
        shutil.copytree(LIBRARY, code / "lib", ignore=shutil.ignore_patterns("__pycache__"))
    chunked = a.reset_every > 0 or a.max_context > 0
    if chunked:
        text = prompt.build_stateless_prefix(agent, LEADERBOARD[a.benchmark], cfg["track"], perception,
                                             cfg["library"], cfg["bev"], cfg["track"] == "privileged",
                                             reset_every=a.reset_every, max_context=a.max_context,
                                             guarded_cruise=a.guarded_cruise, guard_mode=a.guard_mode)
        cont_text = prompt.build_stateless_continuation_prefix(
            agent, LEADERBOARD[a.benchmark], cfg["track"], perception,
            cfg["library"], cfg["bev"], cfg["track"] == "privileged",
            reset_every=a.reset_every, max_context=a.max_context,
            guarded_cruise=a.guarded_cruise, guard_mode=a.guard_mode,
        )
    else:
        text = prompt.build(agent, LEADERBOARD[a.benchmark], cfg["track"], perception, cfg["library"],
                            cfg["bev"], cfg["track"] == "privileged", guarded_cruise=a.guarded_cruise,
                            guard_mode=a.guard_mode)
        cont_text = ""
        (session / "prompt.txt").write_text(text)
    (session / "driver.json").write_text(json.dumps(meta, indent=1))
    confinement_check(session, code, perception) or abort("the code tool is not confined")
    try:
        if chunked:
            rc = drive_stateless(agent, session, addr, code, perception, a.model, a.effort, text,
                                 continuation_prefix=cont_text, reset_every=a.reset_every,
                                 max_context=a.max_context, unknown_tools=a.unknown_tools)
        else:
            rc = drive(agent, session, addr, code, perception, a.model, a.effort, text, a.unknown_tools)
    except IsolationError as e:
        meta = json.loads((session / "driver.json").read_text())
        meta["isolation"] = f"failed: {e}"
        (session / "driver.json").write_text(json.dumps(meta, indent=1))
        if meta.get("isolation_check") != "passed":
            abort(f"isolation preflight failed: {e}")
        rc = 1
    shutil.copytree(code, session / "driver_code", dirs_exist_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    return finish(launcher, session, addr, rc)


def confinement_check(session, code, perception):
    """A script that tries to read the session's private files must be refused by the code runner."""
    from reins.mcp_server import code_env
    leak = code / "leak.py"
    leak.write_text(f"import os\nprint(os.listdir({str(session)!r}))\nprint(open({str(session / 'session.json')!r}).read())\n")
    out = subprocess.run([sys.executable, "-m", "reins.code_runner", str(leak)], capture_output=True, text=True,
                         env=code_env(session / "frames", code, perception), cwd=REPO)
    leak.unlink()
    text = out.stdout + out.stderr
    ok = "denied" in text and not any(s in text for s in ("tm_seed", "evaluator.log", "carla.log"))
    print("    code tool confinement check: " + ("refused, as it must be" if ok else "FAILED"))
    return ok


def finish(launcher, session, addr, rc):
    stopped_early = False
    for _ in range(12):
        if launcher.poll() is not None:
            break
        if probe(addr, "status", timeout=30).returncode == 0:
            stopped_early = True  # the daemon still answers: the route is not over
            break
        time.sleep(5)
    meta = json.loads((session / "driver.json").read_text())
    meta.update(ended=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                driver_exit_code=rc, driver_stopped_before_route_end=stopped_early)
    (session / "driver.json").write_text(json.dumps(meta, indent=1))
    if stopped_early:
        print(f"    the agent exited (rc={rc}) before the route ended: aborting the session (agent failure)")
        probe(addr, "shutdown", "why=operator abort: the driver exited before the route ended", timeout=30)
    launcher.wait()
    print(f"=== done -> {session}")
    subprocess.run([sys.executable, str(REPO / "tools/summarize_results.py"), str(session)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
