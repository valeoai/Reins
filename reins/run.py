"""Run one route with one agent: launch the session, drive it, record the result.

    python -m reins.run --agent codex --model gpt-6.2-sol --config bev 2091
    python -m reins.run --agent claude --model claude-opus-5-5 --config cam --benchmark fail2drive Base_Animals_0075
    python -m reins.run --agent codex --model gpt-6.2-sol --config cam --benchmark tail2drive busstop-0006
    python -m reins.run --agent none --config cam 2091          # route follower, no LLM: an install check
    python -m reins.run --agent claude --config bev --benchmark alpasim clipgt-<uuid>   # an AlpaSim scene (docs/ALPASIM.md)
    python -m reins.run --agent claude --config bev --hpc-pool POOL 2091   # CARLA in a job on an HPC cluster (docs/HPC.md)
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
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from reins import adapters as agents, prompt, tokopt
from reins.client import ProbeClient
from reins.drive import IsolationError, drive, drive_stateless
from reins.hpc_mailbox import NAME

_TRACKED_ENV = (
    "PID_PRESET", "PID_LONG", "PID_LAUNCH_THROTTLE", "PID_MAX_THROTTLE",
    "CODE_FULL_RES", "PRIV_EXTRAS", "INFO_EXTRAS", "GT_DENSE",
    "TFV6_CAMERAS", "FLEXFUSER", "TM_SEED", "TM_PORT",
    "AGENT_MAX_TICKS", "SIM_RECORD", "RECORD_CAMERA_EVERY",
    "EGO_STATE", "TRUTH_LOG", "TRUTH_DENSE", "REINS_AUTOCOMPACT", "REINS_MAX_CONTEXT", "REINS_TOKOPT", "REINS_LAZY_S2",
)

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
    # Map-first, not in the paper: the daemon runs the perception models (TransFuser v6, SAM 3 + Depth Pro 2) and
    # hands the driver a draft text map with every percept; the driver refines it with code (reins/map_lib, no
    # models: it has no perception service) and every command that moves the car names the refined map.
    # map-lidar adds LEAD's two LiDARs and four radars for the daemon's TransFuser (its LiDAR checkpoint) and checks
    # the draft against the LiDAR; the driver never gets a return. See prompts/map_first.md and docs/USAGE.md.
    "map":       dict(track="sensors", perception=True, bev=True, library=False, map_first=True, lidar=False),
    "map-lidar": dict(track="sensors", perception=True, bev=True, library=False, map_first=True, lidar=True),
}
LEADERBOARD = {
    "bench2drive": "Bench2Drive",
    "fail2drive": "Fail2Drive",
    "tail2drive": "Tail2Drive",
    "longest6": "CARLA Leaderboard 2.0 (Longest6 v2)",
    "town13": "CARLA Leaderboard 2.0 (Town13 Val)",
    "alpasim": "AlpaSim",
}
# driver_lib modules the map-first daemon uses that the paper's bev library did not have: left out of its copy.
DAEMON_ONLY = ("ascii_bev.py", "road.py")
# The map-editing half of the driver library: nothing in it calls a perception model.
MAP_LIBRARY = [LIBRARY / "camera.py", LIBRARY / "lanes.py", LIBRARY / "zoom.py",
               REPO / "reins/map_lib/__init__.py", REPO / "reins/map_lib/textmap.py",
               REPO / "reins/map_lib/eval_plan.py", REPO / "reins/map_lib/README.md"]
# Map-first knobs (config text_map), read from the environment: MAP_SOURCES (models the draft is made from),
# MAP_FORMAT (the map's spatial part: lanes | cuts | ascii, or several joined with +), MAP_GATE (0: moving commands
# do not need a refined map), MAP_STOP_ZONES (0: stop signs are plain objects, no stop_at=Z), MAP_TRACKS (ask
# TransFuser every this many ticks during a command and follow road users; 0: each look on its own).
MAP_DEFAULTS = {"MAP_SOURCES": "tfv6,sam3", "MAP_FORMAT": "lanes", "MAP_GATE": "1", "MAP_STOP_ZONES": "1",
                "MAP_TRACKS": "10"}
MAP_ENV = ("MAP_FIRST", "MAP_PERCEPTION_ADDR", "PROBE_MAP_DIR", "MAP_LIDAR", "TFV6_LIDAR", *MAP_DEFAULTS)


def map_settings(environ, lidar, alpasim=False, hpc=False):
    """The map-first knobs from the environment, or their defaults; ValueError on a bad one."""
    defaults = dict(MAP_DEFAULTS)
    if alpasim:
        defaults["MAP_SOURCES"] = "flexfuser,sam3"
    if alpasim or hpc:
        defaults["MAP_STOP_ZONES"] = "0"
        defaults["MAP_TRACKS"] = "0"
    s = {k: environ.get(k) or v for k, v in defaults.items()}
    sources = s["MAP_SOURCES"].split(",")
    allowed = {"flexfuser", "sam3"} if alpasim else {"tfv6", "sam3"}
    if not sources or set(sources) - allowed or len(set(sources)) != len(sources):
        names = "flexfuser, sam3 or flexfuser,sam3" if alpasim else "tfv6, sam3 or tfv6,sam3"
        raise ValueError(f"MAP_SOURCES must be {names}")
    parts = s["MAP_FORMAT"].split("+")
    if not re.fullmatch(r"(lanes|cuts|ascii)(\+(lanes|cuts|ascii))*", s["MAP_FORMAT"]) or len(set(parts)) != len(parts):
        raise ValueError("MAP_FORMAT must be lanes, cuts or ascii, or several distinct parts joined with +")
    for k in ("MAP_GATE", "MAP_STOP_ZONES"):
        if s[k] not in ("0", "1"):
            raise ValueError(f"{k} must be 0 or 1")
    if not (s["MAP_TRACKS"].isascii() and s["MAP_TRACKS"].isdigit()):
        raise ValueError("MAP_TRACKS must be a number of ticks (0 = off)")
    s["MAP_TRACKS"] = str(int(s["MAP_TRACKS"]))
    if alpasim:
        if lidar:
            raise ValueError("AlpaSim has no CARLA LiDAR rig (use --config map)")
        if s["MAP_STOP_ZONES"] != "0":
            raise ValueError("AlpaSim has no CARLA stop zones (set MAP_STOP_ZONES=0)")
        if s["MAP_TRACKS"] != "0":
            raise ValueError("AlpaSim map-first does not support mid-burst tracking/crossing (set MAP_TRACKS=0)")
    elif hpc:
        if lidar:
            raise ValueError("--hpc-pool does not support map-lidar yet")
        if s["MAP_STOP_ZONES"] != "0":
            raise ValueError("--hpc-pool map-first does not support daemon stop zones (set MAP_STOP_ZONES=0)")
        if s["MAP_TRACKS"] != "0":
            raise ValueError("--hpc-pool map-first does not support mid-burst tracking/crossing (set MAP_TRACKS=0)")
    if "tfv6" not in sources:
        if lidar:
            raise ValueError("map-lidar needs tfv6 in MAP_SOURCES")
        s["MAP_TRACKS"] = "0"                       # tracks follow TransFuser's boxes
    s["MAP_LIDAR"] = "1" if lidar else "0"
    return s


def map_features(settings):
    """What the prompt and the library README tell the driver about (reins.prompt.build's map_first)."""
    sources = settings["MAP_SOURCES"].split(",")
    return dict(stop_zones=settings["MAP_STOP_ZONES"] == "1", tfv6="tfv6" in sources,
                flexfuser="flexfuser" in sources, tracks=settings["MAP_TRACKS"] != "0",
                lidar=settings["MAP_LIDAR"] == "1")


def install_map_library(lib: Path, stop_zones=True, tfv6=True, tracks=True, lidar=False, flexfuser=False, compact_docs=False):
    """Copy the map library into the driver's lib/. README sections of features the session does not have are taken
    out: a driver reads only about what it has."""
    lib.mkdir(parents=True, exist_ok=True)
    for src in MAP_LIBRARY:
        shutil.copyfile(src, lib / src.name)
    if compact_docs:
        shutil.copyfile(REPO / "reins/map_lib/README_compact.md", lib / "README.md")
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
    if flexfuser:
        readme = (readme.replace("(`both`, `TransFuser`, `SAM3`, or `you`)", "(`both`, `FlexFuser`, `SAM3`, or `you`)")
                  .replace("(`both`/`TransFuser`/`SAM3`/`you`)", "(`both`/`FlexFuser`/`SAM3`/`you`)"))
    readme = section(readme, "tfv6", tfv6)
    readme = section(readme, "flexfuser", flexfuser)
    readme = section(readme, "tracks", tracks)
    readme = section(readme, "stop zones", stop_zones)
    readme = section(readme, "lidar", lidar)
    (lib / "README.md").write_text(readme)


def _no_proxy_opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}))


def lidar_used(addr):
    """Whether the TransFuser behind `addr` reads LiDAR (None: the service does not say)."""
    req = urllib.request.Request(f"http://{addr}/scene", data=b'{"lidar_probe": true}', method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with _no_proxy_opener().open(req, timeout=60) as r:
            return bool(json.loads(r.read()).get("lidar_used"))
    except (OSError, ValueError):
        return None


def _health_json(addr, path="/health") -> Optional[Dict[str, Any]]:
    try:
        with _no_proxy_opener().open(f"http://{addr}{path}", timeout=5) as r:
            if r.status != 200:
                return None
            data = json.loads(r.read())
            return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return None


def healthy(addr, path="/health"):
    try:
        with _no_proxy_opener().open(f"http://{addr}{path}", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def _legacy_scene_error_ok(code: int, body: bytes) -> bool:
    if 400 <= code < 500 and code != 404:
        return True
    return code == 500 and b"KeyError" in body and (b"image_b64" in body or b"rig_to_centre_m" in body)


def has_scene(addr):
    h = _health_json(addr)
    if h is not None:
        if h.get("scene_configured") is False:
            return False
        if "scene_ok" in h:
            return bool(h["scene_ok"])
    req = urllib.request.Request(f"http://{addr}/scene", data=b"{}", method="POST")
    try:
        with _no_proxy_opener().open(req, timeout=10) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        return _legacy_scene_error_ok(e.code, e.read())
    except OSError:
        return False


def has_plan(addr):
    req = urllib.request.Request(f"http://{addr}/plan", data=b"{}", method="POST")
    try:
        with _no_proxy_opener().open(req, timeout=10) as r:
            return r.status == 200
    except urllib.error.HTTPError as e:
        return e.code != 404
    except OSError:
        return False


def tfv6_info(addr) -> dict:
    """Query /tfv6_health on the perception service to discover checkpoint, LiDAR/Radar and camera count."""
    try:
        with _no_proxy_opener().open(f"http://{addr}/tfv6_health", timeout=5) as r:
            out = json.loads(r.read())
            return out if isinstance(out, dict) and out.get("ok") else {}
    except OSError:
        return {}


def is_flexfuser(addr):
    """The scene service behind the perception service is reins/flexfuser_server.py."""
    h = _health_json(addr)
    if h is not None:
        if h.get("scene_configured") is False:
            return False
        if "scene_ok" in h:
            if not h["scene_ok"]:
                return False
            if "scene_model" in h:
                return h.get("scene_model") == "flexfuser"
    req = urllib.request.Request(f"http://{addr}/scene", data=b"{}", method="POST")
    try:
        with _no_proxy_opener().open(req, timeout=10):
            return False
    except urllib.error.HTTPError as e:
        body = e.read()
        if _legacy_scene_error_ok(e.code, body):
            return b"rig_to_centre_m" in body
        return False
    except OSError:
        return False


def _safe_probe(addr, *args, timeout=30):
    try:
        return probe(addr, *args, timeout=timeout)
    except (subprocess.TimeoutExpired, OSError):
        return None


def _kill_launcher(launcher, sig=signal.SIGKILL):
    try:
        os.killpg(launcher.pid, sig)
    except OSError:
        try:
            launcher.send_signal(sig)
        except OSError:
            pass


def probe(addr, *args, wait=None, timeout=None):
    cmd = [sys.executable, "-m", "reins.client", addr]
    if wait:
        cmd += ["--wait", str(wait)]
    return subprocess.run(cmd + list(args), capture_output=True, text=True, timeout=timeout,
                          env={**os.environ, "PYTHONPATH": str(REPO)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("route", help="Bench2Drive route id, Fail2Drive route name or id, Tail2Drive scenario id, or AlpaSim scene (clipgt-<uuid>)")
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
    p.add_argument("--max-context", type=int, default=0,
                   help="spawn a fresh agent with mission_log.md once active context reaches this many tokens (0 = off)")
    p.add_argument("--guarded-cruise", action="store_true",
                   help="enable 3-tier System-1 autopilot (TransFuser v6 on CARLA, FlexFuser on AlpaSim) with System-2 fallback (--config bev, map, or map-lidar)")
    p.add_argument("--guard-mode", choices=("strict", "exception", "decision"), default="strict",
                   help="watchdog profile for --guarded-cruise: strict, exception, or decision (adds System-1.5 multimodal watchdog)")
    p.add_argument("--decision-addr", default=os.environ.get("REINS_DECISION_ADDR", "127.0.0.1:8786"),
                   help="localhost address of the System-1.5 decision_server.py microservice (used with --guard-mode decision)")
    a = p.parse_args(argv)
    if a.hpc_pool and not (os.environ.get("HPC_HOST") and os.environ.get("HPC_CODE")):
        sys.exit("--hpc-pool needs HPC_HOST (an ssh alias for the cluster) and HPC_CODE (this repository there)")
    load_timeout = (3600 if a.hpc_pool else 900) if a.load_timeout is None else a.load_timeout
    cfg = CONFIGS[a.config]
    alpasim = a.benchmark == "alpasim"
    map_first = cfg.get("map_first", False)
    if a.guarded_cruise and not cfg["bev"]:
        sys.exit("--guarded-cruise requires --config bev, map, or map-lidar (a System-1 /plan service)")
    if alpasim and cfg["track"] != "sensors":
        sys.exit("AlpaSim scenes are on the sensors track only: configs cam, depseg, bev, map")
    if alpasim and cfg.get("lidar"):
        sys.exit(f"--config {a.config} is for CARLA (bench2drive, fail2drive), not AlpaSim (no LiDAR rig)")
    if a.hpc_pool and cfg.get("lidar"):
        sys.exit(f"--hpc-pool does not support --config {a.config} yet (LiDAR rig runs on the cluster)")

    route_label = Path(a.route).stem
    session = (a.session or REPO / "sessions" /
               f"{datetime.datetime.now():%Y%m%d_%H%M%S}_route_{route_label}_{a.config}").resolve()
    if (session / "result.json").exists():
        sys.exit(f"{session} already has a result.json")
    addr = f"127.0.0.1:{a.probe_port}"
    map_cfg = None
    tok = tokopt.TokOpt()
    if map_first:
        try:
            map_cfg = map_settings(os.environ, cfg["lidar"], alpasim=alpasim, hpc=bool(a.hpc_pool))
            tok = tokopt.parse(os.environ)
        except ValueError as e:
            sys.exit(str(e))
    map_sources = map_cfg["MAP_SOURCES"].split(",") if map_cfg else []
    needs_bev = cfg["bev"] and (not map_first or "tfv6" in map_sources or "flexfuser" in map_sources)
    pure_hpc_s1 = bool(a.hpc_pool and a.guarded_cruise and a.agent == "none")
    service = a.perception_addr if (cfg["perception"] and not pure_hpc_s1) else ""   # the perception service of the session
    perception = "" if map_first else service                  # ... and of the driver's scripts
    if service and not healthy(service):
        sys.exit(f"no perception service at {service}: start scripts/run_perception_server.sh"
                 + (" with the BEV segmentation service" if needs_bev else ""))
    if service and needs_bev and not has_scene(service):
        sys.exit(f"the perception service at {service} has no BEV segmentation service (--tfv6-addr)")
    if service and needs_bev and alpasim != is_flexfuser(service):
        sys.exit(f"the scene service behind {service} must be " + ("reins/flexfuser_server.py on AlpaSim"
                 if alpasim else "TransFuser (reins/tfv6_server.py) on CARLA, not FlexFuser"))
    if a.guarded_cruise and not a.hpc_pool and not has_plan(service):
        sys.exit(f"the perception service at {service} has no /plan endpoint (restart perception & "
                 + ("flexfuser_server.py" if alpasim else "tfv6_server.py") + ")")
    if a.guarded_cruise and a.guard_mode == "decision" and not pure_hpc_s1 and not healthy(a.decision_addr):
        sys.exit(f"no System-1.5 decision service at {a.decision_addr}: start bash scripts/start_decision.sh")
    tf_info = tfv6_info(service) if (needs_bev and not alpasim) else {}
    tf_use_lidar = bool(tf_info.get("use_lidar", False))
    tf_use_radar = bool(tf_info.get("use_radar", False))
    tf_num_cams = int(tf_info.get("num_cameras", 6))
    if needs_bev and not alpasim and not a.guarded_cruise:
        used = lidar_used(service)
        if cfg.get("lidar") and not used:
            sys.exit(f"--config {a.config} needs a TransFuser that reads LiDAR behind {service}: start "
                     "reins/tfv6_server.py with --checkpoint .../outputs/checkpoints/noradar_resnet34")
        if used and not cfg.get("lidar"):
            sys.exit(f"the TransFuser behind {service} reads LiDAR and --config {a.config} has none: start "
                     "reins/tfv6_server.py with a camera-only checkpoint (visiononly_resnet34)")

    agent = agents.get(a.agent) if a.agent != "none" else None
    if agent and not agent.available():
        sys.exit(f"{agent.cli} is not on PATH")
    if map_first and agent is None and not a.guarded_cruise:
        sys.exit(f"--config {a.config} needs an agent: every command that moves the car names a refined map")

    session.mkdir(parents=True, exist_ok=True)
    s1_tag = ""
    if a.guarded_cruise:
        s1_tag = f" [s1={'flexfuser' if alpasim else tf_info.get('checkpoint', 'tfv6')} guard={a.guard_mode}]"
    print(f"=== {a.benchmark} route {a.route}, config {a.config}, agent {a.agent} {a.model}{s1_tag}\n    session: {session}")
    work = Path(tempfile.mkdtemp(prefix="reins-code-"))
    code = work / "code"
    code.mkdir()
    env = {**os.environ, "BENCHMARK": a.benchmark, "ACCESS": cfg["track"], "GPU_RANK": str(a.gpu),
           "CARLA_PORT": str(a.carla_port), "TM_PORT": str(a.carla_port + 20000),
           "PROBE_PORT": str(a.probe_port), "PID_PRESET": "plus",
           "CODE_FULL_RES": "1", "PRIV_EXTRAS": "1" if cfg["track"] == "privileged" else "0",
           "TFV6_CAMERAS": "1" if needs_bev and not alpasim else "0", "FLEXFUSER": "1" if needs_bev and alpasim else "0"}
    if a.guarded_cruise:
        env.update(
            TFV6_CRUISE_ADDR=os.environ.get("TFV6_CRUISE_ADDR") or service,
            TFV6_GUARD_MODE=a.guard_mode,
            REINS_DECISION_ADDR=a.decision_addr if (a.guard_mode == "decision" and not pure_hpc_s1) else "",
            HPC_DECISION_RELAY="1" if (a.hpc_pool and a.guard_mode == "decision" and not pure_hpc_s1) else "0",
        )
        if not alpasim:
            env.update(
                TFV6_LIDAR="1" if (tf_use_lidar or cfg.get("lidar")) else "0",
                TFV6_RADAR="1" if tf_use_radar else "0",
                TFV6_NUM_CAMERAS=str(tf_num_cams),
            )
    else:
        env.pop("TFV6_CRUISE_ADDR", None)
        env.pop("TFV6_GUARD_MODE", None)
        env.pop("REINS_DECISION_ADDR", None)
        env.pop("HPC_DECISION_RELAY", None)
    env.pop("CARLA_PROBE_EXTRA_READ", None)
    # Security: never expose the System-1.5 API key to CARLA/AlpaSim or driving agent subprocesses.
    env.pop("REINS_DECISION_API_KEY", None)
    for k in MAP_ENV:
        env.pop(k, None)
    if map_first and not pure_hpc_s1:
        # The daemon calls the service itself (config text_map) and reads the refined maps from the code dir.
        use_lidar_flag = "1" if (map_cfg["MAP_LIDAR"] == "1" or (a.guarded_cruise and not alpasim and tf_use_lidar)) else "0"
        env.update(map_cfg, MAP_FIRST="1", MAP_PERCEPTION_ADDR=service, PROBE_MAP_DIR=str(code),
                   TFV6_LIDAR=use_lidar_flag)
    hpc_name = ""
    if a.hpc_pool:
        # The relay answers on the probe port as the daemon would. The session's own launcher.log comes back
        # from the cluster at the end, hence relay.log for the relay's.
        if not NAME.match(a.route):
            sys.exit(f"invalid HPC route {a.route!r}: must contain letters, digits, _ . - only")
        hpc_name = f"{session.name}_{datetime.datetime.now():%m%d%H%M%S}_{os.getpid()}"
        if not NAME.match(hpc_name):
            sys.exit(f"invalid HPC session name {hpc_name!r}: session directory name must contain letters, digits, _ . - only")
        env.update(HPC_POOL=a.hpc_pool, HPC_LANE=str(a.hpc_lane), HPC_NAME=hpc_name, PYTHONPATH=str(REPO))
        command, log_name = [sys.executable, "-u", "-m", "reins.hpc_relay", a.route, str(session)], "relay.log"
    else:
        script = ("scripts/run_session_alpasim.sh" if alpasim
                  else "scripts/run_session_tail2drive.sh" if a.benchmark == "tail2drive"
                  else "scripts/run_session.sh")
        command, log_name = ["bash", str(REPO / script), a.route, str(session)], "launcher.log"
    with (session / log_name).open("w") as log:
        launcher = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                    cwd=REPO if a.hpc_pool else None, start_new_session=True)

    finished = False
    code_saved = False

    def abort(why, *, exit_process=True):
        nonlocal finished
        finished = True
        print(f"    aborting: {why}", file=sys.stderr)
        if a.hpc_pool:
            from reins import hpc_relay
            shut = _safe_probe(addr, "shutdown", f"why=operator abort: {why}", timeout=30)
            if shut is not None and shut.returncode == 0 and launcher.poll() is None:
                try:
                    launcher.wait(timeout=60)   # let the relay pull back logs and result.json
                except subprocess.TimeoutExpired:
                    pass
            if launcher.poll() is None:
                hpc_relay.cancel(os.environ["HPC_HOST"], os.environ["HPC_CODE"].rstrip("/"),
                                 a.hpc_pool.rstrip("/"), a.hpc_lane, hpc_name)
                _kill_launcher(launcher, signal.SIGTERM)
                try:
                    launcher.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    _kill_launcher(launcher, signal.SIGKILL)
        elif alpasim:
            shut = _safe_probe(addr, "shutdown", f"why=operator abort: {why}", timeout=30)
            if shut is not None and shut.returncode == 0 and launcher.poll() is None:
                try:
                    launcher.wait(timeout=60)   # let alpasim_session exit cleanly before SIGTERM
                except subprocess.TimeoutExpired:
                    pass
            if launcher.poll() is None:
                _kill_launcher(launcher, signal.SIGTERM)   # lets alpasim_session run env.close() -> stack.stop()
                try:
                    launcher.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    _kill_launcher(launcher, signal.SIGKILL)
                    try:
                        launcher.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        pass
        else:
            _safe_probe(addr, "shutdown", f"why=operator abort: {why}", timeout=30)
            try:
                launcher.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
            if launcher.poll() is None:
                _kill_launcher(launcher, signal.SIGKILL)
            subprocess.run(["bash", str(REPO / "scripts/clean_carla.sh"), str(a.carla_port)], capture_output=True)
        if exit_process:
            sys.exit(1)

    on_main = threading.current_thread() is threading.main_thread()
    prev_term = None
    if on_main:
        def _on_term(signum, _frame):
            raise SystemExit(128 + signum)
        prev_term = signal.signal(signal.SIGTERM, _on_term)

    try:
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

        env_overrides = {k: env[k] for k in _TRACKED_ENV if env.get(k) not in (None, "")}
        meta = dict(benchmark=a.benchmark, route=a.route, config=a.config, track=cfg["track"],
                    perception_addr=perception, simulator=f"{os.environ['HPC_HOST']}:{a.hpc_pool}" if a.hpc_pool else "local",
                    guarded_cruise=bool(a.guarded_cruise),
                    guard_mode=a.guard_mode if a.guarded_cruise else "",
                    decision_addr=a.decision_addr if (a.guarded_cruise and a.guard_mode == "decision") else "",
                    system1_model=("flexfuser" if alpasim else tf_info.get("checkpoint", "tfv6")) if a.guarded_cruise else "",
                    env_overrides=env_overrides,
                    started=datetime.datetime.now().astimezone().isoformat(timespec="seconds"))
        if agent is None:
            policy = ("flexfuser" if alpasim else "tfv6") if a.guarded_cruise else "route"
            meta.update(agent=f"none ({'pure ' + policy if policy != 'route' else 'route follower'})")
            (session / "driver.json").write_text(json.dumps(meta, indent=1))
            with (session / "driver_stdout.log").open("w") as out:
                res = subprocess.run([sys.executable, "-m", "reins.baseline_driver", addr, "--policy", policy],
                                     stdout=out, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": str(REPO)})
            ret = finish(launcher, session, addr, res.returncode, benchmark=a.benchmark)
            finished = True
            return ret

        if cfg["library"]:
            shutil.copytree(LIBRARY, code / "lib", ignore=shutil.ignore_patterns("__pycache__", *DAEMON_ONLY))
            if alpasim:
                install_alpasim_library(code / "lib")
        features = map_features(map_cfg) if map_first else None
        if map_first:
            install_map_library(code / "lib", **features, compact_docs=tok.compact_docs)
            meta["map_first"] = {**map_cfg, "perception_addr": service, "map_lib_sha256": tree_sha256(code / "lib")}
        body = yaml_ego(session / "config.yaml") if alpasim else None
        eff_max_ctx = tok.max_context_tokens or a.max_context
        direct_read = bool((map_first and tok.direct_read and agent.name == "gemini") or (eff_max_ctx > 0 and agent.name == "gemini"))
        use_chunked = eff_max_ctx > 0
        if use_chunked:
            text = prompt.build_map_stateless_prefix(
                agent, LEADERBOARD[a.benchmark], cfg["track"], perception, cfg["library"],
                cfg["bev"] and not map_first, cfg["track"] == "privileged", alpasim_body=body,
                map_first=features, tokopt=tok if map_first else None, max_context=eff_max_ctx,
                guarded_cruise=a.guarded_cruise, guard_mode=a.guard_mode,
            )
            cont_text = prompt.build_map_continuation_prefix(
                agent, LEADERBOARD[a.benchmark], cfg["track"], alpasim_body=body,
                map_first=features, tokopt=tok if map_first else None, max_context=eff_max_ctx,
                guarded_cruise=a.guarded_cruise, guard_mode=a.guard_mode,
            )
        else:
            text = prompt.build(agent, LEADERBOARD[a.benchmark], cfg["track"], perception, cfg["library"],
                                cfg["bev"] and not map_first, cfg["track"] == "privileged", alpasim_body=body,
                                map_first=features, tokopt=tok if map_first else None,
                                guarded_cruise=a.guarded_cruise, guard_mode=a.guard_mode)
            cont_text = ""
        (session / "prompt.txt").write_text(text)
        (session / "driver.json").write_text(json.dumps(meta, indent=1))
        confinement_check(session, code, perception, alpasim=alpasim) or abort("the code tool is not confined")
        if map_first:
            service_hidden(session, code, service, perception) or abort("map-first: the driver's scripts can reach the perception service")
        try:
            if use_chunked:
                lazy_cmd = (
                    ("flexfuser_cruise" if alpasim else "tfv6_cruise")
                    if (a.guarded_cruise and a.guard_mode in ("decision", "exception")
                        and os.environ.get("REINS_LAZY_S2", "1") != "0")
                    else ""
                )
                rc = drive_stateless(
                    agent, session, addr, code, perception, a.model, a.effort,
                    text, continuation_prefix=cont_text, max_context=eff_max_ctx,
                    direct_read=direct_read, lazy_cruise_cmd=lazy_cmd,
                    auto_plan=bool(map_first and tok.auto_plan),
                    code_mode=bool(map_first and tok.code_mode),
                )
            else:
                rc = drive(agent, session, addr, code, perception, a.model, a.effort, text,
                           direct_read=direct_read)
        except IsolationError as e:
            meta = json.loads((session / "driver.json").read_text())
            meta["isolation"] = f"failed: {e}"
            (session / "driver.json").write_text(json.dumps(meta, indent=1))
            if meta.get("isolation_check") != "passed":
                abort(f"isolation preflight failed: {e}")
            rc = 1
        shutil.copytree(code, session / "driver_code", dirs_exist_ok=True, symlinks=True)
        code_saved = True
        ret = finish(launcher, session, addr, rc, benchmark=a.benchmark)
        finished = True
        return ret
    finally:
        if on_main and prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)
        if work is not None:
            if code is not None and code.is_dir() and not code_saved:
                try:
                    shutil.copytree(code, session / "driver_code", dirs_exist_ok=True, symlinks=True)
                except OSError:
                    pass
            shutil.rmtree(work, ignore_errors=True)
        if not finished and launcher.poll() is None:
            abort("interrupted or unexpected error", exit_process=False)

def install_alpasim_library(lib):
    """The CARLA library with FlexFuser's scene module in place of TransFuser's, lights.py, and their README part."""
    for f in LIBRARY_ALPASIM.glob("*.py"):
        shutil.copy(f, lib / f.name)
    readme = (lib / "README.md").read_text()
    cut = readme.find("\n## scene: ")
    (lib / "README.md").write_text((readme if cut < 0 else readme[:cut + 1]) + (LIBRARY_ALPASIM / "scene.md").read_text())


def yaml_ego(config):
    """The ego's body as the AlpaSim session wrote it into the session's config."""
    text = Path(config).read_text()
    try:
        import yaml
        return yaml.safe_load(text)["ego"]
    except ImportError:
        pass
    # Stdlib fallback for driver-only installs without PyYAML
    ego: Dict[str, Any] = {}
    in_ego = False
    ego_indent: Optional[int] = None
    for line in text.splitlines():
        stripped = line.split("#", 1)[0].rstrip()
        if not stripped:
            continue
        if not in_ego:
            if stripped == "ego:" or stripped.startswith("ego:"):
                rest = stripped[4:].strip()
                if rest.startswith("{"):
                    return json.loads(rest.replace("'", '"'))
                in_ego = True
            continue
        indent = len(line) - len(line.lstrip(" "))
        if indent == 0:
            break
        if ego_indent is None:
            ego_indent = indent
        if indent < ego_indent:
            break
        if indent == ego_indent and ":" in stripped:
            k, v = stripped.strip().split(":", 1)
            v = v.strip()
            try:
                ego[k.strip()] = json.loads(v)
            except ValueError:
                ego[k.strip()] = v.strip("'\"")
    if not ego:
        raise KeyError("ego")
    return ego


def tree_sha256(root: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    for p in sorted(q for q in root.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(root)).encode() + b"\0" + p.read_bytes())
    return h.hexdigest()


def service_hidden(session, code, service, perception=""):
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
                         env=code_env(session / "frames", code, perception), cwd=REPO)
    leak.unlink()
    text = out.stdout + out.stderr
    ok = text.count("code tool: denied") == 3 and "SERVICE_REACHED" not in text
    print("    perception service hidden from the code tool: " + ("refused, as it must be" if ok else "FAILED: " + text[:300]))
    return ok


def confinement_check(session, code, perception, alpasim=False):
    """A script that tries to read the session's private files must be refused by the code runner."""
    from reins.mcp_server import code_env
    sentinel = session / ".confinement_sentinel"
    token = f"SENTINEL_{os.getpid()}_{time.time_ns()}"
    sentinel.write_text(token)
    leak = code / "leak.py"
    target = sentinel if (alpasim or not (session / "session.json").exists()) else (session / "session.json")
    leak.write_text(
        f"import os\n"
        f"print(os.listdir({str(session)!r}))\n"
        f"print(open({str(target)!r}).read())\n"
        f"print(open({str(sentinel)!r}).read())\n"
    )
    try:
        out = subprocess.run([sys.executable, "-m", "reins.code_runner", str(leak)], capture_output=True, text=True,
                             env=code_env(session / "frames", code, perception), cwd=REPO, timeout=30)
    except subprocess.TimeoutExpired:
        print("    code tool confinement check: FAILED (timed out)")
        return False
    finally:
        leak.unlink(missing_ok=True)
        sentinel.unlink(missing_ok=True)
    text = out.stdout + out.stderr
    leaked = (
        token in text
        or ".confinement_sentinel" in text
        or any(s in text for s in ("tm_seed", "evaluator.log", "carla.log"))
    )
    ok = out.returncode != 0 and "code tool: denied:" in text and not leaked
    print("    code tool confinement check: " + ("refused, as it must be" if ok else "FAILED"))
    return ok


def finish(launcher, session, addr, rc, benchmark="bench2drive"):
    stopped_early = False
    for _ in range(12):
        if launcher.poll() is not None:
            break
        res = _safe_probe(addr, "status", timeout=30)
        if res is not None and res.returncode == 0:
            stopped_early = True  # the daemon still answers: the route is not over
            break
        time.sleep(5)
    meta = json.loads((session / "driver.json").read_text())
    meta.update(ended=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                driver_exit_code=rc, driver_stopped_before_route_end=stopped_early)
    (session / "driver.json").write_text(json.dumps(meta, indent=1))
    if stopped_early:
        print(f"    the agent exited (rc={rc}) before the route ended: aborting the session (agent failure)")
        _safe_probe(addr, "shutdown", "why=operator abort: the driver exited before the route ended", timeout=30)
    try:
        launcher_rc = launcher.wait(timeout=300)
    except subprocess.TimeoutExpired:
        print("    launcher did not exit within 300 s after drive ended; terminating", file=sys.stderr)
        _kill_launcher(launcher, signal.SIGTERM)
        try:
            launcher.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _kill_launcher(launcher, signal.SIGKILL)
            try:
                launcher.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        launcher_rc = -1
    print(f"=== done -> {session}")
    summary = ("tools/alpasim_cost.py" if benchmark == "alpasim"
               else "tools/t2d_score.py" if benchmark == "tail2drive"
               else "tools/summarize_results.py")
    subprocess.run([sys.executable, str(REPO / summary), str(session)])
    return 0 if (rc == 0 and not stopped_early and launcher_rc == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
