"""Run one route with one agent: launch the session, drive it, record the result.

    python -m reins.run --agent codex --model gpt-6.2-sol --config bev 2091
    python -m reins.run --agent claude --model claude-opus-5-5 --config cam --benchmark fail2drive Base_Animals_0075
    python -m reins.run --agent none --config cam 2091          # route follower, no LLM: an install check
    python -m reins.run --agent claude --config bev --benchmark alpasim clipgt-<uuid>   # an AlpaSim scene (docs/ALPASIM.md)
    python -m reins.run --agent claude --config bev --hpc-pool POOL 2091   # CARLA in a job on an HPC cluster (docs/HPC.md)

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
from reins.drive import IsolationError, drive

REPO = Path(__file__).resolve().parents[1]
LIBRARY = REPO / "reins" / "driver_lib"
# On AlpaSim, FlexFuser takes TransFuser's place in the bev configuration: its scene module and lights.py
LIBRARY_ALPASIM = REPO / "reins" / "driver_lib_alpasim"

# The four steps of the paper's perception ladder. Every configuration has the code tool.
CONFIGS = {
    "cam":    dict(track="sensors", perception=False, bev=False, library=False),
    "depseg": dict(track="sensors", perception=True, bev=False, library=False),
    "bev":    dict(track="sensors", perception=True, bev=True, library=True),
    "gt":     dict(track="privileged", perception=False, bev=False, library=False),
}
LEADERBOARD = {"bench2drive": "Bench2Drive", "fail2drive": "Fail2Drive", "alpasim": "AlpaSim"}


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


def is_flexfuser(addr):
    """The scene service behind the perception service is reins/flexfuser_server.py: only its error names this field."""
    req = urllib.request.Request(f"http://{addr}/scene", data=b"{}", method="POST")
    try:
        urllib.request.urlopen(req, timeout=10)
        return False
    except urllib.error.HTTPError as e:
        return b"rig_to_centre_m" in e.read()
    except OSError:
        return False


def probe(addr, *args, wait=None, timeout=None):
    cmd = [sys.executable, "-m", "reins.client", addr]
    if wait:
        cmd += ["--wait", str(wait)]
    return subprocess.run(cmd + list(args), capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "PYTHONPATH": str(REPO)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("route", help="Bench2Drive route id, Fail2Drive route name or id, or AlpaSim scene (clipgt-<uuid>)")
    p.add_argument("--agent", required=True, help=f"{', '.join(agents.AGENTS)}, or none (route follower)")
    p.add_argument("--model", default="", help="the agent's model id (default: the agent CLI's own default model)")
    p.add_argument("--effort", default="", help="reasoning effort, if the agent CLI supports it")
    p.add_argument("--config", choices=CONFIGS, default="bev")
    p.add_argument("--benchmark", choices=LEADERBOARD, default="bench2drive")
    p.add_argument("--perception-addr", default=os.environ.get("REINS_PERCEPTION_ADDR", "127.0.0.1:8795"))
    p.add_argument("--session", type=Path, help="session directory (default sessions/<stamp>_route_<id>_<config>)")
    p.add_argument("--carla-port", type=int, default=int(os.environ.get("CARLA_PORT", 20000)))
    p.add_argument("--probe-port", type=int, default=int(os.environ.get("PROBE_PORT", 8790)))
    p.add_argument("--gpu", type=int, default=int(os.environ.get("GPU_RANK", 0)))
    p.add_argument("--load-timeout", type=int, help="seconds (default 900, or 3600 with --hpc-pool: the job may queue)")
    p.add_argument("--hpc-pool", default=os.environ.get("HPC_POOL", ""),
                   help="run CARLA in this pool of a job on an HPC cluster (docs/HPC.md); needs HPC_HOST and HPC_CODE")
    p.add_argument("--hpc-lane", type=int, default=int(os.environ.get("HPC_LANE", 0)), help="the pool's lane to use")
    a = p.parse_args(argv)
    if a.hpc_pool and not (os.environ.get("HPC_HOST") and os.environ.get("HPC_CODE")):
        sys.exit("--hpc-pool needs HPC_HOST (an ssh alias for the cluster) and HPC_CODE (this repository there)")
    load_timeout = (3600 if a.hpc_pool else 900) if a.load_timeout is None else a.load_timeout
    cfg = CONFIGS[a.config]
    alpasim = a.benchmark == "alpasim"
    if alpasim and cfg["track"] != "sensors":
        sys.exit("AlpaSim scenes are on the sensors track only: configs cam, depseg, bev")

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
    if cfg["bev"] and alpasim != is_flexfuser(perception):
        sys.exit(f"the scene service behind {perception} must be " + ("reins/flexfuser_server.py on AlpaSim"
                 if alpasim else "TransFuser (reins/tfv6_server.py) on CARLA, not FlexFuser"))

    agent = agents.get(a.agent) if a.agent != "none" else None
    if agent and not agent.available():
        sys.exit(f"{agent.cli} is not on PATH")

    print(f"=== {a.benchmark} route {a.route}, config {a.config}, agent {a.agent} {a.model}\n    session: {session}")
    env = {**os.environ, "BENCHMARK": a.benchmark, "ACCESS": cfg["track"], "GPU_RANK": str(a.gpu),
           "CARLA_PORT": str(a.carla_port), "PROBE_PORT": str(a.probe_port), "PID_PRESET": "plus",
           "CODE_FULL_RES": "1", "PRIV_EXTRAS": "1" if cfg["track"] == "privileged" else "0",
           "TFV6_CAMERAS": "1" if cfg["bev"] and not alpasim else "0", "FLEXFUSER": "1" if cfg["bev"] and alpasim else "0"}
    env.pop("CARLA_PROBE_EXTRA_READ", None)
    hpc_name = ""
    if a.hpc_pool:
        # The relay answers on the probe port as the daemon would. The session's own launcher.log comes back
        # from the cluster at the end, hence relay.log for the relay's.
        hpc_name = f"{session.name}_{datetime.datetime.now():%m%d%H%M%S}"
        env.update(HPC_POOL=a.hpc_pool, HPC_LANE=str(a.hpc_lane), HPC_NAME=hpc_name, PYTHONPATH=str(REPO))
        command, log_name = [sys.executable, "-u", "-m", "reins.hpc_relay", a.route, str(session)], "relay.log"
    else:
        script = "scripts/run_session_alpasim.sh" if alpasim else "scripts/run_session.sh"
        command, log_name = ["bash", str(REPO / script), a.route, str(session)], "launcher.log"
    with (session / log_name).open("w") as log:
        launcher = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    cwd=REPO if a.hpc_pool else None)

    def abort(why):
        print(f"    aborting: {why}", file=sys.stderr)
        if a.hpc_pool:
            from reins import hpc_relay
            shut = probe(addr, "shutdown", f"why=operator abort: {why}", timeout=30)
            if shut.returncode == 0 and launcher.poll() is None:
                try:
                    launcher.wait(timeout=60)   # let the relay pull back logs and result.json
                except subprocess.TimeoutExpired:
                    pass
            if launcher.poll() is None:
                hpc_relay.cancel(os.environ["HPC_HOST"], os.environ["HPC_CODE"].rstrip("/"),
                                 a.hpc_pool.rstrip("/"), a.hpc_lane, hpc_name)
                launcher.terminate()
                try:
                    launcher.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    launcher.kill()
        elif alpasim:
            probe(addr, "shutdown", f"why=operator abort: {why}", timeout=30)
            launcher.terminate()   # lets alpasim_session run env.close() -> stack.stop()
            try:
                launcher.wait(timeout=60)
            except subprocess.TimeoutExpired:
                launcher.kill()
        else:
            probe(addr, "shutdown", f"why=operator abort: {why}", timeout=30)
            time.sleep(10)
            launcher.kill()
            subprocess.run(["bash", str(REPO / "scripts/clean_carla.sh"), str(a.carla_port)], capture_output=True)
        sys.exit(1)

    print(f"    waiting for the route to load (log: {session}/{log_name})")
    deadline, access = time.monotonic() + load_timeout, None
    while access is None and time.monotonic() < deadline and launcher.poll() is None:
        try:   # in short waits, so that a session that dies while loading is seen at once
            reply = probe(addr, "status", wait=30, timeout=90)
            access = json.loads(reply.stdout)["status"]["access"]
        except (subprocess.TimeoutExpired, ValueError, KeyError):
            pass
    if access is None:
        logs = "alpasim/wizard.log and alpasim/runner.log" if alpasim else "evaluator.log and carla.log"
        abort(f"the session did not come up; see {session}/{log_name}, {logs}")
    if access != cfg["track"]:
        abort(f"session reports access={access}, expected {cfg['track']}")

    meta = dict(benchmark=a.benchmark, route=a.route, config=a.config, track=cfg["track"],
                perception_addr=perception, simulator=f"{os.environ['HPC_HOST']}:{a.hpc_pool}" if a.hpc_pool else "local",
                started=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    if agent is None:
        meta.update(agent="none (route follower)")
        (session / "driver.json").write_text(json.dumps(meta, indent=1))
        with (session / "driver_stdout.log").open("w") as out:
            subprocess.run([sys.executable, "-m", "reins.baseline_driver", addr, "--policy", "route"],
                           stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO)})
        return finish(launcher, session, addr, 0, alpasim)

    work = Path(tempfile.mkdtemp(prefix="reins-code-"))
    code = work / "code"
    code.mkdir()
    if cfg["library"]:
        shutil.copytree(LIBRARY, code / "lib", ignore=shutil.ignore_patterns("__pycache__"))
        if alpasim:
            install_alpasim_library(code / "lib")
    body = yaml_ego(session / "config.yaml") if alpasim else None
    text = prompt.build(agent, LEADERBOARD[a.benchmark], cfg["track"], perception, cfg["library"],
                        cfg["bev"], cfg["track"] == "privileged", alpasim_body=body)
    (session / "prompt.txt").write_text(text)
    (session / "driver.json").write_text(json.dumps(meta, indent=1))
    confinement_check(session, code, perception) or abort("the code tool is not confined")
    try:
        rc = drive(agent, session, addr, code, perception, a.model, a.effort, text)
    except IsolationError as e:
        meta = json.loads((session / "driver.json").read_text())
        meta["isolation"] = f"failed: {e}"
        (session / "driver.json").write_text(json.dumps(meta, indent=1))
        if meta.get("isolation_check") != "passed":
            abort(f"isolation preflight failed: {e}")
        rc = 1
    shutil.copytree(code, session / "driver_code", dirs_exist_ok=True)
    shutil.rmtree(work, ignore_errors=True)
    return finish(launcher, session, addr, rc, alpasim)


def install_alpasim_library(lib):
    """The CARLA library with FlexFuser's scene module in place of TransFuser's, lights.py, and their README part."""
    for f in LIBRARY_ALPASIM.glob("*.py"):
        shutil.copy(f, lib / f.name)
    readme = (lib / "README.md").read_text()
    cut = readme.find("\n## scene: ")
    (lib / "README.md").write_text((readme if cut < 0 else readme[:cut + 1]) + (LIBRARY_ALPASIM / "scene.md").read_text())


def yaml_ego(config):
    """The ego's body as the AlpaSim session wrote it into the session's config."""
    import yaml
    return yaml.safe_load(config.read_text())["ego"]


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


def finish(launcher, session, addr, rc, alpasim=False):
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
    summary = "tools/alpasim_cost.py" if alpasim else "tools/summarize_results.py"
    subprocess.run([sys.executable, str(REPO / summary), str(session)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
