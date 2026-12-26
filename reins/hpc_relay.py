"""The driver's side of a CARLA or AlpaSim session that runs on an HPC cluster (docs/HPC.md).

    python -m reins.hpc_relay ROUTE SESSION_DIR

reins/run.py starts it in place of scripts/run_session.sh (or run_session_alpasim.sh) when --hpc-pool is given. It answers on
127.0.0.1:$PROBE_PORT as the probe daemon would, so the MCP server and the agent do not change. Each command becomes one ssh command (reins/hpc_mailbox.py on a login node), which returns the
reply and the photos it names; these land in SESSION_DIR and the reply's paths are rewritten to it. Exits when
the session has ended and its result.json is here, with the session's exit code.

Env: HPC_HOST (ssh alias, e.g. jz3)  HPC_POOL (the job's pool directory on the cluster)
     HPC_CODE (this repo on the cluster)  HPC_LANE (0)  PROBE_PORT (8790)
     HPC_NAME (SESSION_DIR's name): the session's on the cluster, new for each attempt
     BENCHMARK (bench2drive): bench2drive, fail2drive, tail2drive, longest6, town13 or alpasim
     hpc_mailbox.PASSED_ON (ACCESS, TFV6_CAMERAS, PID_PRESET...): passed on to the session
"""

from __future__ import annotations

import json
import os
import shlex
import socket
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional

from reins.hpc_mailbox import NAME, NOT_YET, PASSED_ON, WAIT_S
SSH_FAILED = 255
RETRY_WAITS_S = (2, 5, 15, 30, 60, 120)         # a dropped connection; then give up


def ssh_prefix(host: str, lane: int) -> List[str]:
    """One connection per few lanes, kept open between commands: sshd takes 10 sessions on each by default."""
    control = Path(tempfile.gettempdir()) / f"relay-{os.getuid()}"
    # Unix domain sockets cap at ~108 bytes; leave room for %C (40 hex) and OpenSSH's temp bind suffix.
    if len(f"{control}/" + "0" * 40 + f"-{lane // 6}") + 20 > 104:
        control = Path("/tmp") / f"relay-{os.getuid()}"
    control.mkdir(mode=0o700, exist_ok=True)
    st = control.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise PermissionError(f"control socket directory {control} is not a directory owned by uid {os.getuid()}")
    if st.st_mode & 0o077:
        os.chmod(control, 0o700)
    return ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=15",
            "-o", "ControlMaster=auto", "-o", "ControlPersist=120", "-o", f"ControlPath={control}/%C-{lane // 6}",
            "--", host]


def cancel(host: str, code: str, pool: str, lane: int, name: str, python: str = "python3") -> bool:
    """Best-effort cancellation of a queued or running remote session."""
    command = " ".join(shlex.quote(a) for a in (python, f"{code}/reins/hpc_mailbox.py", "cancel", pool, str(lane), name))
    try:
        p = subprocess.run([*ssh_prefix(host, lane), command], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
        return p.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def unpack(stream, dest: Path) -> Dict[str, Any]:
    """The tar hpc_mailbox.send wrote: its files into dest, its head returned. Regular files under dest only."""
    head: Optional[Dict[str, Any]] = None
    dest_resolved = dest.resolve()
    with tarfile.open(fileobj=stream, mode="r|") as tar:
        for m in tar:
            path = PurePosixPath(m.name)
            if not m.isreg() or not path.parts or path.is_absolute() or ".." in path.parts:
                raise ValueError(f"refused {m.name!r} from the cluster")
            extracted = tar.extractfile(m)
            if extracted is None:
                raise ValueError(f"refused {m.name!r} from the cluster")
            data = extracted.read()
            if head is None:
                if path.parts != ("_reply.json",):
                    raise ValueError(f"refused unexpected head member {m.name!r} from the cluster")
                head = json.loads(data)
                continue
            out = (dest_resolved / Path(*path.parts)).resolve()
            if out == dest_resolved or not out.is_relative_to(dest_resolved):
                raise ValueError(f"refused {m.name!r} from the cluster")
            out.parent.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(f".{out.name}.{os.getpid()}.part")
            tmp.write_bytes(data)
            os.replace(tmp, out)
    if head is None:
        raise ValueError("an empty answer from the cluster")
    return head


def rewrite(value: Any, old: str, new: str) -> Any:
    """The reply with the cluster's session directory replaced by ours."""
    if isinstance(value, str):
        return value.replace(old, new)
    if isinstance(value, list):
        return [rewrite(v, old, new) for v in value]
    if isinstance(value, dict):
        return {k: rewrite(v, old, new) for k, v in value.items()}
    return value


class Remote:
    def __init__(self, prefix: List[str], code: str, pool: str, name: str, session: Path, python: str = "python3") -> None:
        self.prefix, self.code, self.pool, self.name, self.session, self.python = prefix, code, pool, name, session, python
        self.retries = 0

    def run(self, what: str, *args: str, stdin: str = "") -> Dict[str, Any]:
        """One mailbox command, repeated until it answers. Safe to repeat: see hpc_mailbox."""
        command = " ".join(shlex.quote(a) for a in (self.python, f"{self.code}/reins/hpc_mailbox.py", what, self.pool, *args))
        waits = list(RETRY_WAITS_S)
        while True:
            with tempfile.TemporaryFile() as out:
                try:
                    p = subprocess.run([*self.prefix, command], input=stdin.encode(), stdout=out,
                                       stderr=subprocess.PIPE, timeout=WAIT_S + 60)
                except subprocess.TimeoutExpired:
                    error = f"ssh timed out after {WAIT_S + 60:.0f} s"
                else:
                    out.seek(0)
                    if p.returncode == 0:
                        try:
                            return unpack(out, self.session)
                        except (tarfile.TarError, EOFError, ValueError) as e:
                            if isinstance(e, ValueError) and str(e).startswith("refused "):
                                raise
                            error = f"cut-off answer: {e}"
                    elif p.returncode == NOT_YET:
                        waits = list(RETRY_WAITS_S)
                        continue
                    else:
                        error = f"exit {p.returncode}: {p.stderr.decode(errors='replace').strip()[-300:]}"
                        if p.returncode != SSH_FAILED:
                            raise RuntimeError(f"{what} failed on the cluster, {error}")
            if not waits:
                raise RuntimeError(f"{what}: the cluster does not answer, {error}")
            self.retries += 1
            wait = waits.pop(0)
            print(f"[relay] {what}: {error}; again in {wait} s", flush=True)
            time.sleep(wait)


class Relay:
    """Serves the daemon's JSON-lines protocol from a Remote until the session ends."""

    def __init__(self, remote: Remote, remote_dir: str, port: int, log) -> None:
        self.remote, self.remote_dir, self.log = remote, remote_dir, log
        self.server = socket.create_server(("127.0.0.1", port))
        self.count, self.lock, self.over = 0, threading.Lock(), threading.Event()
        self.error: Optional[Exception] = None

    def ask(self, request: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        self.count += 1
        t0 = time.monotonic()
        head = self.remote.run("call", self.remote.name, f"{self.count:06d}", stdin=json.dumps(request))
        reply, total = head["reply"], time.monotonic() - t0
        self.log.write(json.dumps({"n": self.count, "cmd": request.get("cmd"), "total_s": round(total, 3),
                                   "daemon_s": head.get("daemon_s"), "retries": self.remote.retries}) + "\n")
        self.log.flush()
        reason = ((reply or {}).get("result") or {})
        if reply is None or (isinstance(reason, dict) and reason.get("reason") in ("route_end", "shutdown")):
            self.over.set()
        return None if reply is None else rewrite(reply, self.remote_dir, str(self.remote.session))

    def client(self, conn: socket.socket) -> None:
        with conn, conn.makefile("r") as lines:
            for line in lines:
                with self.lock:
                    if self.over.is_set():
                        return
                    try:
                        reply = self.ask(json.loads(line))
                    except json.JSONDecodeError as e:
                        reply = {"ok": False, "error": f"bad JSON: {e}"}
                    except Exception as e:                 # the cluster is gone: say nothing, as a dead daemon would
                        self.error = e
                        self.over.set()
                        return
                    if reply is None:
                        return
                    try:
                        conn.sendall((json.dumps(reply) + "\n").encode())
                    except OSError:
                        return                             # the client left; the advance happened

    def serve(self) -> None:
        self.server.settimeout(0.5)
        while not self.over.is_set():
            try:
                conn, _ = self.server.accept()
            except socket.timeout:
                continue
            conn.settimeout(None)
            threading.Thread(target=self.client, args=(conn,), daemon=True).start()
        self.server.close()
        with self.lock:                                    # the last reply is on its way
            pass
        if self.error is not None:
            raise self.error


def main(argv: List[str]) -> int:
    route, session = argv[0], Path(argv[1]).resolve()
    e = os.environ
    lane, name = int(e.get("HPC_LANE", "0")), e.get("HPC_NAME", session.name)
    if not NAME.match(name):
        raise SystemExit(f"the session's name on the cluster takes letters, digits, _ . - only, not {name!r}")
    pool = e["HPC_POOL"].rstrip("/")
    remote = Remote(ssh_prefix(e["HPC_HOST"], lane), e["HPC_CODE"].rstrip("/"), pool, name, session,
                    python=e.get("HPC_PYTHON", "python3"))
    spec = {"name": name, "route": route, "benchmark": e.get("BENCHMARK", "bench2drive"),
            "env": {k: e[k] for k in PASSED_ON if k in e and e[k] != ""}}
    t0 = time.monotonic()
    remote.run("start", str(lane), name, stdin=json.dumps(spec))
    print(f"[relay] {route} handed to lane {lane} after {time.monotonic() - t0:.0f} s", flush=True)
    up = remote.run("ready", name)
    if up["ready"]:
        print(f"[relay] session ready after {time.monotonic() - t0:.0f} s", flush=True)
        with open(session / "relay.jsonl", "w") as log:
            Relay(remote, up["session"], int(e.get("PROBE_PORT", "8790")), log).serve()
    rc = int(remote.run("finish", name)["rc"])
    print(f"[relay] session ended with exit code {rc} after {time.monotonic() - t0:.0f} s, {remote.retries} ssh retries", flush=True)
    return 0 if rc == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
