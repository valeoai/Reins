"""CARLA and AlpaSim sessions on an HPC cluster, driven from elsewhere over plain ssh commands (docs/HPC.md).

This is the cluster side; reins/hpc_relay.py is the other. No port is forwarded: a request is a file in
the session's relay/in/, its reply a file in relay/out/, both on the cluster's shared file system.

    in the SLURM job   lane POOL K            run the sessions handed to lane K, one after the other
    on a login node    start POOL K NAME      hand a session to lane K (its spec on stdin)
      (through ssh)    ready POOL NAME        wait until the session is loaded and paused
                       call POOL NAME ID      one daemon command (on stdin): its reply, then the new frames
                       finish POOL NAME       wait until the session has ended: its logs and result
                       cancel POOL K NAME     drop a queued or running session on lane K

The login-node commands write a tar on stdout, and can all be repeated: a request is known by its ID and is
handed to the daemon once, so a dropped connection never advances the car twice. They exit 75 when the answer
is not there yet: ask again.

Pure stdlib, Python >= 3.8: it runs in whatever python3 a login node has.
"""

from __future__ import annotations

import io
import json
import os
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tarfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

NOT_YET = 75                     # exit code: no answer yet
WAIT_S = 300.0                   # how long a login-node command waits before it exits NOT_YET
POLL_S = 0.1
IDLE_S = float(os.environ.get("RELAY_IDLE_S", 900))        # no command for this long: the driver is gone
LANE_IDLE_S = float(os.environ.get("RELAY_LANE_IDLE_S", 900))   # no session for this long: free the GPU
MIN_LEFT_S = float(os.environ.get("RELAY_MIN_LEFT_S", 2700))    # a route load and a drive: no new one later than this
LOAD_TIMEOUT_S = float(os.environ.get("RELAY_LOAD_TIMEOUT_S", 1800))  # abort hung simulator load after this long
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
REPO = Path(__file__).resolve().parents[1]
SESSION_SCRIPTS = {"bench2drive": REPO / "scripts" / "run_session.sh", "fail2drive": REPO / "scripts" / "run_session.sh",
                   "longest6": REPO / "scripts" / "run_session.sh", "town13": REPO / "scripts" / "run_session.sh",
                   "tail2drive": REPO / "scripts" / "run_session_tail2drive.sh",
                   "alpasim": REPO / "scripts" / "run_session_alpasim.sh"}
# What the driver's side may set for a session: the session scripts' own switches. Their values reach sed
# and the shell there, hence the short alphabet.
PASSED_ON = ("ACCESS", "CODE_FULL_RES", "TFV6_CAMERAS", "TFV6_LIDAR", "TFV6_RADAR", "TFV6_NUM_CAMERAS", "TFV6_GUARD_MODE", "HPC_DECISION_RELAY", "FLEXFUSER", "TM_SEED", "CORNER_BLOCKED_S", "PID_PRESET", "PID_LONG", "PID_LAUNCH_THROTTLE", "PID_MAX_THROTTLE", "INFO_EXTRAS", "PRIV_EXTRAS", "GT_DENSE",
             "RECORD_CAMERA_EVERY", "SIM_RECORD", "AGENT_MAX_TICKS", "EGO_STATE", "TRUTH_LOG", "TRUTH_DENSE")
VALUE = re.compile(r"[A-Za-z0-9_.-]{1,32}\Z")


def write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_exclusive(path: Path, text: str) -> bool:
    """Atomically create `path` only if it does not already exist. Returns True if created, False if already present."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        with open(tmp, "w") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        try:
            os.link(tmp, path)
            return True
        except FileExistsError:
            return False
        except OSError:
            # Filesystems without hard-link support: fall back to O_CREAT | O_EXCL
            try:
                fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
            except FileExistsError:
                return False
            with os.fdopen(fd, "w") as f:
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
            return True
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def read_json(path: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None


def wait_for(path: Path, timeout: float) -> Optional[Dict[str, Any]]:
    deadline = time.monotonic() + timeout
    while True:
        got = read_json(path)
        if got is not None or time.monotonic() >= deadline:
            return got
        time.sleep(POLL_S)


# ------------------------------------------------------------------ in the job
class Bridge:
    """Hands a session's requests to its daemon, one at a time."""

    def __init__(self, session: Path, port: int) -> None:
        self.session, self.port = session, port
        self.box = session / "relay"
        (self.box / "in").mkdir(parents=True, exist_ok=True)
        (self.box / "out").mkdir(exist_ok=True)
        self.sent: Dict[str, Tuple[int, int]] = {}
        self.sock: Optional[socket.socket] = None
        self._buf = bytearray()

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

    def ask(self, request: Dict[str, Any], *, check_cancel: bool = True, alive=None,
            timeout: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """The daemon's reply; None when it has closed the connection, been cancelled, or timed out."""
        if self.sock is None:
            return None
        deadline = None if timeout is None else time.monotonic() + timeout
        try:
            self.sock.sendall((json.dumps(request) + "\n").encode())
            while True:
                nl = self._buf.find(b"\n")
                if nl != -1:
                    line = bytes(self._buf[:nl + 1])
                    del self._buf[:nl + 1]
                    return json.loads(line.decode("utf-8"))
                if check_cancel and (self.box / "cancel").exists():
                    return None
                if alive is not None and not alive():
                    return None
                if deadline is not None and time.monotonic() >= deadline:
                    return None
                wait = 0.5
                if deadline is not None:
                    wait = min(wait, max(0.05, deadline - time.monotonic()))
                readable, _, _ = select.select([self.sock], [], [], wait)
                if not readable:
                    continue
                chunk = self.sock.recv(65536)
                if not chunk:
                    return None
                self._buf.extend(chunk)
        except (OSError, ValueError):
            return None

    def connect(self, alive, timeout: Optional[float] = None) -> bool:
        deadline = time.monotonic() + (LOAD_TIMEOUT_S if timeout is None else timeout)
        while alive():
            if (self.box / "cancel").exists():
                print("[mailbox] cancelled while waiting for daemon", flush=True)
                return False
            if time.monotonic() >= deadline:
                print("[mailbox] load timed out waiting for daemon", flush=True)
                return False
            try:
                self.sock = socket.create_connection(("127.0.0.1", self.port), timeout=5.0)
                self.sock.settimeout(None)
                self._buf = bytearray()
                return True
            except OSError:
                time.sleep(min(0.5, max(0.0, deadline - time.monotonic())))
        return False

    def new_files(self) -> List[str]:
        """The frames written or rewritten since the last call."""
        out = []
        frames = self.session / "frames"
        if not frames.is_dir():
            return out
        for f in sorted(frames.rglob("*")):
            try:
                if f.is_file():
                    st = f.stat()
                    rel, stamp = str(f.relative_to(self.session)), (st.st_mtime_ns, st.st_size)
                    if self.sent.get(rel) != stamp:
                        self.sent[rel] = stamp
                        out.append(rel)
            except OSError:
                continue
        return out

    def run(self, alive) -> bool:
        try:
            if not self.connect(alive):
                return False
            first = self.ask({"cmd": "status"}, alive=alive, timeout=LOAD_TIMEOUT_S)  # answered once the route is loaded
            if first is None:
                if (self.box / "cancel").exists():
                    print("[mailbox] cancelled during route load: shutting the session down", flush=True)
                    self.ask({"cmd": "shutdown", "why": "operator abort: cancelled"}, check_cancel=False, timeout=30.0)
                return False
            write_atomic(self.box / "ready.json", json.dumps({"status": first, "files": self.new_files()}))
            last = time.monotonic()
            while alive():
                if (self.box / "cancel").exists():
                    print("[mailbox] cancelled: shutting the session down", flush=True)
                    self.ask({"cmd": "shutdown", "why": "operator abort: cancelled"}, check_cancel=False, timeout=30.0)
                    return True
                pending = sorted((f for f in (self.box / "in").glob("*.json") if not (self.box / "out" / f.name).exists()),
                                 key=lambda f: f.name)
                if not pending:
                    if time.monotonic() - last > IDLE_S:
                        print(f"[mailbox] no command for {IDLE_S:.0f} s: shutting the session down", flush=True)
                        self.ask({"cmd": "shutdown", "why": "operator abort: the driver sent nothing for too long"},
                                 check_cancel=False, timeout=30.0)
                        return True
                    time.sleep(POLL_S)
                    continue
                request = read_json(pending[0])
                if request is None:
                    time.sleep(POLL_S)
                    continue
                t0 = time.monotonic()
                reply = self.ask(request, alive=alive)
                if reply is None and (self.box / "cancel").exists():
                    print("[mailbox] cancelled mid-command: shutting the session down", flush=True)
                    self.ask({"cmd": "shutdown", "why": "operator abort: cancelled"}, check_cancel=False, timeout=30.0)
                    return True
                write_atomic(self.box / "out" / pending[0].name, json.dumps(
                    {"reply": reply, "files": self.new_files(), "daemon_s": round(time.monotonic() - t0, 3)}))
                last = time.monotonic()
                if reply is None:
                    return True
            return True
        finally:
            self.close()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def session_env(spec: Dict[str, Any]) -> Dict[str, str]:
    """The switches the spec sets, checked: anything else is refused."""
    env = spec.get("env", {})
    if not isinstance(env, dict):
        raise ValueError(f"refused session settings {env!r}")
    bad = {k: v for k, v in env.items() if k not in PASSED_ON or not isinstance(v, str) or not VALUE.match(v)}
    if bad:
        raise ValueError(f"refused session settings {bad}")
    if spec.get("benchmark") == "alpasim" and env.get("ACCESS", "sensors") != "sensors":
        raise ValueError("AlpaSim sessions are on the sensors track only")
    return env


def carla_port(k: int) -> int:
    """A CARLA port for lane k whose neighbours are free too: CARLA takes it and the next two, the traffic
    manager +20000 (run_session.sh). Lane k searches its own 100 ports, so two lanes never pick the same."""
    for base in range(20000 + 100 * k, 20100 + 100 * k, 4):
        try:
            for q in (base, base + 1, base + 2, base + 20000):
                with socket.socket() as s:
                    s.bind(("127.0.0.1", q))
        except OSError:
            continue
        return base
    raise RuntimeError(f"no free CARLA port for lane {k}")


def run_one(pool: Path, spec: Dict[str, Any], k: int = 0) -> int:
    session = pool / "sessions" / spec["name"]
    session.mkdir(parents=True, exist_ok=True)
    write_atomic(session / "relay" / "started.json", json.dumps({"lane": k}))
    if (session / "relay" / "cancel").exists():
        write_atomic(session / "relay" / "ended.json", json.dumps({"rc": 1, "cancelled": True}))
        return 1
    benchmark = spec.get("benchmark", "bench2drive")
    port = free_port()
    try:
        env = {**os.environ, "ACCESS": "sensors", **session_env(spec), "PROBE_PORT": str(port), "BENCHMARK": benchmark}
        script = SESSION_SCRIPTS[benchmark]
    except (ValueError, KeyError) as e:
        print(f"[lane {k}] {spec['name']}: {e!r}", flush=True)
        write_atomic(session / "relay" / "ended.json", json.dumps({"rc": 2, "error": repr(e)}))
        return 2
    try:
        if benchmark != "alpasim":
            carla = carla_port(k)
            # GPU_RANK: the Vulkan device CARLA renders on, the lane's GPU counted among the job's (hpc_pool.sbatch)
            env.update(CARLA_PORT=str(carla), TM_PORT=str(carla + 20000), GPU_RANK=os.environ.get("LANE_GPU_INDEX", "0"))
        with open(session / "launcher.log", "w") as log:
            p = subprocess.Popen(["bash", str(script), spec["route"], str(session)],
                                 env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                clean = Bridge(session, port).run(lambda: p.poll() is None)
                if clean:
                    rc = p.wait(timeout=300)
                else:
                    rc = p.poll()
                    if rc is None:
                        rc = -1
            except subprocess.TimeoutExpired:
                rc = -1
            finally:
                if benchmark == "alpasim" and p.poll() is None:
                    # alpasim_session handles SIGTERM by calling env.close() -> stack.stop() on NRE's process group
                    try:
                        os.kill(p.pid, signal.SIGTERM)
                        p.wait(timeout=60)
                    except (ProcessLookupError, subprocess.TimeoutExpired):
                        pass
                try:
                    os.killpg(p.pid, signal.SIGKILL)     # whatever the session left running
                except ProcessLookupError:
                    pass
                p.wait()
    except BaseException as e:
        if isinstance(e, Exception):
            print(f"[lane {k}] {spec['name']}: {e!r}", flush=True)
            write_atomic(session / "relay" / "ended.json", json.dumps({"rc": 1, "error": repr(e)}))
            return 1
        if not (session / "relay" / "ended.json").exists():
            write_atomic(session / "relay" / "ended.json", json.dumps({"rc": -15, "error": repr(e)}))
        raise
    write_atomic(session / "relay" / "ended.json", json.dumps({"rc": rc}))
    if benchmark == "alpasim" and os.environ.get("RELAY_KEEP_ROLLOUTS", "0") != "1":
        # AlpaSim's rollout images (~350 MB) and staged ego-hood copies
        shutil.rmtree(session / "alpasim" / "rollouts", ignore_errors=True)
        shutil.rmtree(session / "alpasim" / "scene_root", ignore_errors=True)
    return rc


def time_left() -> float:
    """Seconds until SLURM ends this job."""
    end = os.environ.get("SLURM_JOB_END_TIME", "")
    return float(end) - time.time() if end.isdigit() else float("inf")


def lane(pool: Path, k: int) -> int:
    box = pool / "lanes" / str(k)
    box.mkdir(parents=True, exist_ok=True)
    running_slot = box / "running.json"
    running_slot.unlink(missing_ok=True)  # clear any leftover slot from a SIGKILLed previous job
    prev_term = None
    on_main = threading.current_thread() is threading.main_thread()
    if on_main:
        def _on_term(signum, _frame):
            raise SystemExit(128 + signum)
        prev_term = signal.signal(signal.SIGTERM, _on_term)
    last = time.monotonic()
    try:
        while True:
            if time_left() < MIN_LEFT_S:                              # what is waiting is for the next job on this pool
                print(f"[lane {k}] done: the job ends in {time_left() / 60:.0f} min", flush=True)
                return 0
            try:
                os.replace(box / "next.json", running_slot)
            except FileNotFoundError:
                if (pool / "stop").exists() or time.monotonic() - last > LANE_IDLE_S:
                    print(f"[lane {k}] done", flush=True)
                    return 0
                time.sleep(0.5)
                continue
            try:
                spec = read_json(running_slot)
                if spec is None:
                    continue
                print(f"[lane {k}] {time.strftime('%T')} {spec['name']} on {spec['route']}", flush=True)
                rc = run_one(pool, spec, k)
                print(f"[lane {k}] {time.strftime('%T')} {spec['name']} ended, exit code {rc}", flush=True)
            finally:
                running_slot.unlink(missing_ok=True)
            last = time.monotonic()
    finally:
        if on_main and prev_term is not None:
            signal.signal(signal.SIGTERM, prev_term)


# ------------------------------------------------------------------ on a login node
def send(session: Path, head: Dict[str, Any], files: List[str]) -> int:
    with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as tar:
        data = json.dumps(head).encode()
        info = tarfile.TarInfo("_reply.json")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
        for f in files:
            p = session / f
            try:
                if p.is_file():
                    tar.add(str(p), arcname=f)
            except OSError:
                continue
    return 0


def start(pool: Path, k: int, name: str) -> int:
    try:
        spec = json.loads(sys.stdin.read())
    except json.JSONDecodeError as e:
        print(f"bad spec JSON: {e}", file=sys.stderr)
        return 2
    if (not isinstance(spec, dict)
            or spec.get("name") != name
            or not isinstance(spec.get("route"), str)
            or not NAME.match(spec["route"])
            or spec.get("benchmark", "bench2drive") not in SESSION_SCRIPTS):
        print(f"invalid spec for {name}: {spec!r}", file=sys.stderr)
        return 2
    session = pool / "sessions" / name
    lane_dir = pool / "lanes" / str(k)
    slot, running_slot = lane_dir / "next.json", lane_dir / "running.json"
    relay = session / "relay"
    deadline = time.monotonic() + WAIT_S
    while not (relay / "queued").exists():
        if (relay / "started.json").exists() or (relay / "ended.json").exists():
            write_atomic(relay / "queued", "")
            break
        running = read_json(running_slot)
        if running is not None and running.get("name") == name:
            write_atomic(relay / "queued", "")
            break
        existing = read_json(slot)
        if existing is not None and existing.get("name") == name:
            write_atomic(relay / "queued", "")
            break
        if not lane_dir.is_dir() or existing is not None or running is not None or slot.exists() or running_slot.exists():   # job not started, or lane busy
            if time.monotonic() > deadline:
                return NOT_YET
            time.sleep(1.0)
            continue
        if not (relay / "spec.json").exists():
            write_atomic(relay / "spec.json", json.dumps(spec))
        if not write_exclusive(slot, json.dumps(spec)):
            if time.monotonic() > deadline:
                return NOT_YET
            time.sleep(1.0)
            continue
        write_atomic(relay / "queued", "")
    return send(session, {"started": True}, [])


def cancel(pool: Path, k: int, name: str) -> int:
    session, slot = pool / "sessions" / name, pool / "lanes" / str(k) / "next.json"
    relay = session / "relay"
    write_atomic(relay / "cancel", "")
    removed = False
    if not (relay / "started.json").exists():
        existing = read_json(slot)
        if existing is not None and existing.get("name") == name:
            try:
                slot.unlink()
                removed = True
            except FileNotFoundError:
                pass
    if removed and not (relay / "started.json").exists() and not (relay / "ended.json").exists():
        write_atomic(relay / "ended.json", json.dumps({"rc": 1, "cancelled": True}))
    return send(session, {"cancelled": True, "removed_from_queue": removed}, [])


def ready(pool: Path, name: str) -> int:
    session = pool / "sessions" / name
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        got = read_json(session / "relay" / "ready.json")
        if got is not None:
            return send(session, {"ready": True, "session": str(session.resolve())}, ["config.yaml", *got["files"]])
        if (session / "relay" / "ended.json").exists():
            return send(session, {"ready": False}, [])
        time.sleep(1.0)
    return NOT_YET


def call(pool: Path, name: str, request_id: str) -> int:
    session = pool / "sessions" / name
    box = session / "relay"
    request = sys.stdin.read()
    if not (box / "in" / f"{request_id}.json").exists():
        json.loads(request)                                       # a cut-off request must not reach the daemon
        write_atomic(box / "in" / f"{request_id}.json", request)
    deadline = time.monotonic() + WAIT_S
    while time.monotonic() < deadline:
        # ended.json first: the last reply is written before it
        ended = (box / "ended.json").exists()
        got = read_json(box / "out" / f"{request_id}.json")
        if got is not None:
            return send(session, {k: got.get(k) for k in ("reply", "daemon_s")}, got["files"])
        if ended:
            return send(session, {"reply": None}, [])
        time.sleep(POLL_S)
    return NOT_YET


def finish(pool: Path, name: str) -> int:
    session = pool / "sessions" / name
    ended = wait_for(session / "relay" / "ended.json", WAIT_S)
    if ended is None:
        return NOT_YET
    skip = ("frames/", "relay/", "alpasim/rollouts/", "alpasim/scene_root/", "carla_home/")   # sent already, ours, bulky logs / hoods / UE cache
    small: List[str] = []
    # Prune skipped subtrees during walk so concurrent NRE/Lustre teardown under scene_root cannot raise FileNotFoundError
    for root, dirnames, filenames in os.walk(session, onerror=lambda _e: None):
        rel_root = os.path.relpath(root, session)
        prefix = "" if rel_root == "." else rel_root.rstrip("/") + "/"
        dirnames[:] = sorted(d for d in dirnames if not (prefix + d + "/").startswith(skip))
        for fname in sorted(filenames):
            rel = prefix + fname
            if rel.startswith(skip):
                continue
            fpath = Path(root) / fname
            try:
                if fpath.is_symlink() or not fpath.is_file():
                    continue
                if fpath.stat().st_size < 50e6:
                    small.append(rel)
            except OSError:
                continue
    return send(session, {"rc": ended["rc"]}, small)


def main(argv: List[str]) -> int:
    if len(argv) < 3 or argv[0] not in ("lane", "start", "ready", "call", "finish", "cancel"):
        print(__doc__, file=sys.stderr)
        return 2
    what, pool = argv[0], Path(argv[1])
    if what in ("start", "call", "cancel") and len(argv) < 4:
        print(__doc__, file=sys.stderr)
        return 2
    if what in ("lane", "start", "cancel"):
        try:
            k = int(argv[2])
        except ValueError:
            print(f"bad lane in {argv}", file=sys.stderr)
            return 2
        if k < 0:
            print(f"bad lane in {argv}", file=sys.stderr)
            return 2
    if what == "lane":
        return lane(pool, k)
    name = argv[3] if what in ("start", "cancel") else argv[2]
    if not NAME.match(name) or (what == "call" and not NAME.match(argv[3])):
        print(f"bad name in {argv}", file=sys.stderr)
        return 2
    if what == "start":
        return start(pool, k, name)
    if what == "cancel":
        return cancel(pool, k, name)
    if what == "call":
        return call(pool, name, argv[3])
    return {"ready": ready, "finish": finish}[what](pool, name)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
