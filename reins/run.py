"""Run one route with one agent: launch the session, drive it, record the result.

    python -m reins.run --agent codex --model gpt-6.2-sol --config bev 2091
    python -m reins.run --agent claude --model claude-opus-5-5 --config cam --benchmark fail2drive Base_Animals_0075
    python -m reins.run --agent none --config cam 2091          # route follower, no LLM: an install check
    python -m reins.run --agent codex --model gpt-6.2-sol --config map 2091   # map-first (prompts/map_first.md)

Blocks until the route is scored. A session directory holds everything: result.json (the
leaderboard's scores), the agent's transcript, every command with its `why`, the frames it saw,
and the code it wrote.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import re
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

# The four steps of the paper's perception ladder. Every configuration has the code tool.
CONFIGS = {
    "cam":    dict(track="sensors", perception=False, bev=False, library=False),
    "depseg": dict(track="sensors", perception=True, bev=False, library=False),
    "bev":    dict(track="sensors", perception=True, bev=True, library=True),
    "gt":     dict(track="privileged", perception=False, bev=False, library=False),
    # Map-first, not in the paper: the daemon runs the perception models (TransFuser v6, SAM 3 + Depth Pro 2) and
    # hands the driver a draft text map with every percept; the driver refines it with code (reins/map_lib, no
    # models: it has no perception service) and every command that moves the car names the refined map.
    # map-lidar adds LEAD's two LiDARs and four radars for the daemon's TransFuser (its LiDAR checkpoint) and checks
    # the draft against the LiDAR; the driver never gets a return. See prompts/map_first.md and docs/USAGE.md.
    "map":       dict(track="sensors", perception=True, bev=True, library=False, map_first=True, lidar=False),
    "map-lidar": dict(track="sensors", perception=True, bev=True, library=False, map_first=True, lidar=True),
}
LEADERBOARD = {"bench2drive": "Bench2Drive", "fail2drive": "Fail2Drive"}
# driver_lib modules the map-first daemon uses that the paper's bev library did not have: left out of its copy.
DAEMON_ONLY = ("ascii_bev.py", "road.py")
# The map-editing half of the driver library: nothing in it calls a perception model.
MAP_LIBRARY = [LIBRARY / "camera.py", LIBRARY / "lanes.py", LIBRARY / "zoom.py",
               REPO / "reins/map_lib/__init__.py", REPO / "reins/map_lib/textmap.py", REPO / "reins/map_lib/README.md"]
# Map-first knobs (config text_map), read from the environment: MAP_SOURCES (models the draft is made from),
# MAP_FORMAT (the map's spatial part: lanes | cuts | ascii, or several joined with +), MAP_GATE (0: moving commands
# do not need a refined map), MAP_STOP_ZONES (0: stop signs are plain objects, no stop_at=Z), MAP_TRACKS (ask
# TransFuser every this many ticks during a command and follow road users; 0: each look on its own).
MAP_DEFAULTS = {"MAP_SOURCES": "tfv6,sam3", "MAP_FORMAT": "lanes", "MAP_GATE": "1", "MAP_STOP_ZONES": "1",
                "MAP_TRACKS": "10"}
MAP_ENV = ("MAP_FIRST", "MAP_PERCEPTION_ADDR", "PROBE_MAP_DIR", "MAP_LIDAR", "TFV6_LIDAR", *MAP_DEFAULTS)


def map_settings(environ, lidar):
    """The map-first knobs from the environment, or their defaults; ValueError on a bad one."""
    s = {k: environ.get(k) or v for k, v in MAP_DEFAULTS.items()}
    sources = s["MAP_SOURCES"].split(",")
    if not sources or set(sources) - {"tfv6", "sam3"} or len(set(sources)) != len(sources):
        raise ValueError("MAP_SOURCES must be tfv6, sam3 or tfv6,sam3")
    if not re.fullmatch(r"(lanes|cuts|ascii)(\+(lanes|cuts|ascii))*", s["MAP_FORMAT"]):
        raise ValueError("MAP_FORMAT must be lanes, cuts or ascii, or several joined with +")
    for k in ("MAP_GATE", "MAP_STOP_ZONES"):
        if s[k] not in ("0", "1"):
            raise ValueError(f"{k} must be 0 or 1")
    if not s["MAP_TRACKS"].isdigit():
        raise ValueError("MAP_TRACKS must be a number of ticks (0 = off)")
    if "tfv6" not in sources:
        if lidar:
            raise ValueError("map-lidar needs tfv6 in MAP_SOURCES")
        s["MAP_TRACKS"] = "0"                       # tracks follow TransFuser's boxes
    s["MAP_LIDAR"] = "1" if lidar else "0"
    return s


def map_features(settings):
    """What the prompt and the library README tell the driver about (reins.prompt.build's map_first)."""
    return dict(stop_zones=settings["MAP_STOP_ZONES"] == "1", tfv6="tfv6" in settings["MAP_SOURCES"].split(","),
                tracks=settings["MAP_TRACKS"] != "0", lidar=settings["MAP_LIDAR"] == "1")


def install_map_library(lib: Path, stop_zones=True, tfv6=True, tracks=True, lidar=False):
    """Copy the map library into the driver's lib/. README sections of features the session does not have are taken
    out: a driver reads only about what it has."""
    lib.mkdir(parents=True, exist_ok=True)
    for src in MAP_LIBRARY:
        shutil.copyfile(src, lib / src.name)
    readme = (lib / "README.md").read_text()

    def section(text, name, keep):
        return re.sub(rf"^<!-- {name} -->\n(.*?)^<!-- /{name} -->\n", lambda m: m.group(1) if keep else "", text,
                      flags=re.S | re.M)

    if tracks:   # what the README says about a map without tracks
        readme = (readme.replace(" Ids are given afresh at every look: V1 now need not be V1 before.", "")
                  .replace("Typical errors: speeds are rough (compare two looks); ",
                           "Typical errors: speeds from one image are rough; ")
                  .replace(" Zones keep their id from look to look; object ids (V1, ...) do not.",
                           " Zones keep their id from look to look."))
    readme = section(readme, "tracks", tracks)
    readme = section(readme, "stop zones", stop_zones)
    readme = section(readme, "lidar", lidar)
    (lib / "README.md").write_text(readme)


def lidar_used(addr):
    """Whether the TransFuser behind `addr` reads LiDAR (None: the service does not say)."""
    req = urllib.request.Request(f"http://{addr}/scene", data=b'{"lidar_probe": true}', method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return bool(json.loads(r.read()).get("lidar_used"))
    except (OSError, ValueError):
        return None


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
    p.add_argument("--config", choices=CONFIGS, default="bev")
    p.add_argument("--benchmark", choices=LEADERBOARD, default="bench2drive")
    p.add_argument("--perception-addr", default=os.environ.get("REINS_PERCEPTION_ADDR", "127.0.0.1:8795"))
    p.add_argument("--session", type=Path, help="session directory (default sessions/<stamp>_route_<id>_<config>)")
    p.add_argument("--carla-port", type=int, default=int(os.environ.get("CARLA_PORT", 20000)))
    p.add_argument("--probe-port", type=int, default=int(os.environ.get("PROBE_PORT", 8790)))
    p.add_argument("--gpu", type=int, default=int(os.environ.get("GPU_RANK", 0)))
    p.add_argument("--load-timeout", type=int, default=900)
    a = p.parse_args(argv)
    cfg = CONFIGS[a.config]

    session = (a.session or REPO / "sessions" /
               f"{datetime.datetime.now():%Y%m%d_%H%M%S}_route_{a.route}_{a.config}").resolve()
    if (session / "result.json").exists():
        sys.exit(f"{session} already has a result.json")
    session.mkdir(parents=True, exist_ok=True)
    addr = f"127.0.0.1:{a.probe_port}"
    map_first = cfg.get("map_first", False)
    service = a.perception_addr if cfg["perception"] else ""   # the perception service of the session
    perception = "" if map_first else service                  # ... and of the driver's scripts
    if service and not healthy(service):
        sys.exit(f"no perception service at {service}: start scripts/run_perception_server.sh"
                 + (" with the BEV segmentation service" if cfg["bev"] else ""))
    if cfg["bev"] and not has_scene(service):
        sys.exit(f"the perception service at {service} has no BEV segmentation service (--tfv6-addr)")
    if cfg["bev"]:
        used = lidar_used(service)
        if cfg.get("lidar") and not used:
            sys.exit(f"--config {a.config} needs a TransFuser that reads LiDAR behind {service}: start "
                     "reins/tfv6_server.py with --checkpoint .../outputs/checkpoints/noradar_resnet34")
        if used and not cfg.get("lidar"):
            sys.exit(f"the TransFuser behind {service} reads LiDAR and --config {a.config} has none: start "
                     "reins/tfv6_server.py with a camera-only checkpoint (visiononly_resnet34)")
    map_cfg = None
    if map_first:
        try:
            map_cfg = map_settings(os.environ, cfg["lidar"])
        except ValueError as e:
            sys.exit(str(e))

    agent = agents.get(a.agent) if a.agent != "none" else None
    if agent and not agent.available():
        sys.exit(f"{agent.cli} is not on PATH")
    if map_first and agent is None:
        sys.exit(f"--config {a.config} needs an agent: every command that moves the car names a refined map")

    print(f"=== {a.benchmark} route {a.route}, config {a.config}, agent {a.agent} {a.model}\n    session: {session}")
    work = Path(tempfile.mkdtemp(prefix="reins-code-"))
    code = work / "code"
    code.mkdir()
    env = {**os.environ, "BENCHMARK": a.benchmark, "ACCESS": cfg["track"], "GPU_RANK": str(a.gpu),
           "CARLA_PORT": str(a.carla_port), "PROBE_PORT": str(a.probe_port), "PID_PRESET": "plus",
           "CODE_FULL_RES": "1", "PRIV_EXTRAS": "1" if cfg["track"] == "privileged" else "0",
           "TFV6_CAMERAS": "1" if cfg["bev"] else "0"}
    env.pop("CARLA_PROBE_EXTRA_READ", None)
    for k in MAP_ENV:
        env.pop(k, None)
    if map_first:
        # The daemon calls the service itself (config text_map) and reads the refined maps from the code dir.
        env.update(map_cfg, MAP_FIRST="1", MAP_PERCEPTION_ADDR=service, PROBE_MAP_DIR=str(code),
                   TFV6_LIDAR=map_cfg["MAP_LIDAR"])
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
                perception_addr=perception, started=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
    if agent is None:
        shutil.rmtree(work, ignore_errors=True)
        meta.update(agent="none (route follower)")
        (session / "driver.json").write_text(json.dumps(meta, indent=1))
        with (session / "driver_stdout.log").open("w") as out:
            subprocess.run([sys.executable, "-m", "reins.baseline_driver", addr, "--policy", "route"],
                           stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO)})
        return finish(launcher, session, addr, 0)

    if cfg["library"]:
        shutil.copytree(LIBRARY, code / "lib", ignore=shutil.ignore_patterns("__pycache__", *DAEMON_ONLY))
    features = map_features(map_cfg) if map_first else None
    if map_first:
        install_map_library(code / "lib", **features)
        meta["map_first"] = {**map_cfg, "perception_addr": service, "map_lib_sha256": tree_sha256(code / "lib")}
    text = prompt.build(agent, LEADERBOARD[a.benchmark], cfg["track"], perception, cfg["library"],
                        cfg["bev"] and not map_first, cfg["track"] == "privileged", map_first=features)
    (session / "prompt.txt").write_text(text)
    (session / "driver.json").write_text(json.dumps(meta, indent=1))
    confinement_check(session, code, perception) or abort("the code tool is not confined")
    if map_first:
        service_hidden(session, code, service) or abort("map-first: the driver's scripts can reach the perception service")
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
    return finish(launcher, session, addr, rc)


def tree_sha256(root: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def service_hidden(session, code, service):
    """Map-first: the perception service must be out of the driver's reach, by socket, through OpenCV and urllib."""
    from reins.mcp_server import code_env
    host, port = service.rsplit(":", 1)
    leak = code / "leak_service.py"
    leak.write_text(
        "import cv2, os, socket, urllib.request\n"
        f"if any({service!r} in v for v in os.environ.values()): print('SERVICE_REACHED: its address is in the environment')\n"
        f"for go in (lambda: socket.create_connection(({host!r}, {int(port)}), 5),\n"
        f"           lambda: cv2.VideoCapture('http://{service}/health'),\n"
        f"           lambda: urllib.request.build_opener(urllib.request.ProxyHandler({{}})).open('http://{service}/health', timeout=5)):\n"
        "    try: go(); print('SERVICE_REACHED')\n"
        "    except Exception as e: print('refused', type(e).__name__, e)\n")
    out = subprocess.run([sys.executable, "-m", "reins.code_runner", str(leak)], capture_output=True, text=True,
                         env=code_env(session / "frames", code, ""), cwd=REPO)
    leak.unlink()
    text = out.stdout + out.stderr
    ok = text.count("code tool: denied") == 3 and "SERVICE_REACHED" not in text
    print("    perception service hidden from the code tool: " + ("refused, as it must be" if ok else "FAILED: " + text[:300]))
    return ok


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
