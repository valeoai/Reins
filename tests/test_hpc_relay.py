"""The HPC relay end to end on one machine: `bash -c` stands in for ssh, a small fake for run_session.sh."""

import io
import json
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

import pytest

from reins import hpc_mailbox, hpc_relay
from reins.client import ProbeClient

REPO = Path(__file__).resolve().parents[1]
FAKE_SESSION = '''
import json, os, pathlib, socket, sys, time
out = pathlib.Path(sys.argv[2]); (out / "frames").mkdir(parents=True)
(out / "config.yaml").write_text("ego: {}"); (out / "frames" / "cameras.json").write_text("{}")
(out / "env.json").write_text(json.dumps({k: os.environ.get(k) for k in ("BENCHMARK", "ACCESS", "CARLA_PORT", "TM_PORT", "GPU_RANK", "TFV6_CAMERAS", "PID_PRESET")}))
(out / "argv.json").write_text(json.dumps(sys.argv[1:]))
time.sleep(0.5)
srv = socket.create_server(("127.0.0.1", int(os.environ["PROBE_PORT"])))
conn, _ = srv.accept(); lines = conn.makefile("r"); ticks = 0
def reply(**k): conn.sendall((json.dumps({"ok": True, **k}) + "\\n").encode())
for line in lines:
    cmd = json.loads(line)
    with open(out / "commands.jsonl", "a") as f: f.write(line)
    if cmd["cmd"] == "tick":
        ticks += cmd["n"]; d = out / "frames" / f"frame_{ticks:05d}"; d.mkdir()
        (d / "CAM_FRONT.jpg").write_bytes(b"\\xff\\xd8" + bytes(1000))
        reason = "route_end" if ticks >= 40 else "ticks"
        if reason == "route_end":
            (out / "result.json").write_text(json.dumps({"_checkpoint": {"records": [{"preset": os.environ.get("PID_PRESET")}]}}))
        reply(result={"reason": reason, "ticks": ticks}, percept={"frames_dir": str(d), "files": ["CAM_FRONT.jpg"]})
        if reason == "route_end": break
    elif cmd["cmd"] == "die": sys.exit(3)
    else: reply(status={"access": os.environ["ACCESS"], "ticks": ticks})
'''


def free_port():
    return hpc_mailbox.free_port()


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    """A pool with one lane whose sessions are FAKE_SESSION, on the lane's GPU 2."""
    (tmp_path / "fake.py").write_text(FAKE_SESSION)
    script = tmp_path / "session.sh"
    script.write_text(f'exec {sys.executable} {tmp_path}/fake.py "$@"\n')
    for benchmark in hpc_mailbox.SESSION_SCRIPTS:
        monkeypatch.setitem(hpc_mailbox.SESSION_SCRIPTS, benchmark, script)
    monkeypatch.setenv("LANE_GPU_INDEX", "2")
    pool = tmp_path / "pool"
    t = threading.Thread(target=hpc_mailbox.lane, args=(pool, 0), daemon=True)
    t.start()
    yield pool
    (pool / "stop").write_text("")
    t.join(timeout=10)
    assert not t.is_alive()


class Drive:
    """What hpc_relay.main does, with the ssh command replaced."""

    def __init__(self, pool, session, prefix=("bash", "-c"), benchmark="bench2drive", env=None, route="2091"):
        session.mkdir()
        self.benchmark, self.env, self.route = benchmark, {"ACCESS": "sensors", "PID_PRESET": "plus"} if env is None else env, route
        self.session, self.port, self.rc = session, free_port(), None
        self.remote = hpc_relay.Remote(list(prefix), str(REPO), str(pool), session.name, session, python=sys.executable)
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        self.remote.run("start", "0", self.session.name, stdin=json.dumps(
            {"name": self.session.name, "route": self.route, "benchmark": self.benchmark, "env": self.env}))
        up = self.remote.run("ready", self.session.name)
        if up["ready"]:
            with open(self.session / "relay.jsonl", "w") as log:
                hpc_relay.Relay(self.remote, up["session"], self.port, log).serve()
        self.rc = self.remote.run("finish", self.session.name)["rc"]

    def call(self, cmd, **kw):
        return ProbeClient(f"127.0.0.1:{self.port}", wait_s=30).call(cmd, **kw)     # a connection each, as the CLI


def commands(pool, name):
    return [json.loads(line)["cmd"] for line in open(pool / "sessions" / name / "commands.jsonl")]


def test_a_drive_through_the_relay(cluster, tmp_path):
    d = Drive(cluster, tmp_path / "drive1")
    assert d.call("status")["status"]["access"] == "sensors"
    assert (d.session / "config.yaml").is_file() and (d.session / "frames" / "cameras.json").is_file()
    r = d.call("tick", n=20)
    frames = Path(r["percept"]["frames_dir"])
    assert frames == d.session / "frames" / "frame_00020"                  # our path, and the photo is there
    assert (frames / "CAM_FRONT.jpg").stat().st_size == 1002
    assert d.call("tick", n=20)["result"]["reason"] == "route_end"
    d.thread.join(timeout=20)
    assert d.rc == 0
    assert json.loads((d.session / "result.json").read_text())["_checkpoint"]["records"] == [{"preset": "plus"}]
    with pytest.raises(OSError):                                           # run.py takes an answer for "not over"
        ProbeClient(f"127.0.0.1:{d.port}")


def test_the_lane_takes_the_next_session(cluster, tmp_path):
    for name in ("a", "b"):
        d = Drive(cluster, tmp_path / name)
        assert d.call("tick", n=40)["result"]["reason"] == "route_end"
        d.thread.join(timeout=20)
        assert d.rc == 0


def test_a_lost_answer_is_asked_again_and_the_car_advances_once(cluster, tmp_path, monkeypatch):
    monkeypatch.setattr(hpc_relay, "RETRY_WAITS_S", (0, 0, 0))
    # every first try of a command runs on the cluster, but its answer is lost on the way
    flaky = tmp_path / "flaky.sh"
    flaky.write_text(f'key=$(echo "$1" | md5sum | cut -c1-32); if [ -e {tmp_path}/$key ]; then exec bash -c "$1"; fi\n'
                     f'touch {tmp_path}/$key; bash -c "$1" | head -c 700; echo "connection lost" >&2; exit 255\n')
    d = Drive(cluster, tmp_path / "flaky_drive", prefix=("bash", str(flaky)))
    assert d.call("tick", n=20)["result"]["ticks"] == 20
    assert d.call("tick", n=20)["result"]["ticks"] == 40
    d.thread.join(timeout=20)
    assert d.remote.retries >= 4 and commands(cluster, "flaky_drive") == ["status", "tick", "tick"]


def test_a_session_that_dies_closes_the_connection(cluster, tmp_path):
    d = Drive(cluster, tmp_path / "dies")
    with pytest.raises(ConnectionError):
        d.call("die")
    d.thread.join(timeout=20)
    assert d.rc == 3


def test_a_silent_driver_frees_the_lane(cluster, tmp_path, monkeypatch):
    monkeypatch.setattr(hpc_mailbox, "IDLE_S", 0.5)
    d = Drive(cluster, tmp_path / "silent")
    deadline = time.monotonic() + 20
    while not (cluster / "sessions" / "silent" / "relay" / "ended.json").exists() and time.monotonic() < deadline:
        time.sleep(0.1)
    assert "shutdown" in commands(cluster, "silent")
    with pytest.raises(OSError):
        while True:                                                        # the next command ends the relay
            d.call("status")


def test_a_job_about_to_end_leaves_the_session_to_the_next_one(tmp_path, monkeypatch):
    hpc_mailbox.write_atomic(tmp_path / "lanes" / "0" / "next.json", json.dumps({"name": "a", "route": "2091"}))
    monkeypatch.setenv("SLURM_JOB_END_TIME", str(int(time.time()) + 600))
    assert hpc_mailbox.lane(tmp_path, 0) == 0
    assert (tmp_path / "lanes" / "0" / "next.json").exists() and not (tmp_path / "sessions").exists()


def test_an_answer_cannot_write_outside_the_session(tmp_path):
    for name in ("../evil", "/tmp/evil"):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            for n in ("_reply.json", name):
                info = tarfile.TarInfo(n)
                info.size = 2
                tar.addfile(info, io.BytesIO(b"{}"))
        buf.seek(0)
        with pytest.raises(ValueError):
            hpc_relay.unpack(buf, tmp_path)


def test_names_that_reach_a_shell_are_checked():
    for args in (
        ["call", "/tmp", "../x", "1"],
        ["start", "/tmp", "0"],
        ["call", "/tmp", "x"],
        ["cancel", "/tmp", "0"],
        ["lane", "/tmp", "-1"],
    ):
        p = subprocess.run([sys.executable, str(REPO / "reins" / "hpc_mailbox.py"), *args], capture_output=True)
        assert p.returncode == 2, args


def test_the_session_gets_the_lane_gpu_its_ports_and_the_switches(cluster, tmp_path):
    d = Drive(cluster, tmp_path / "carla1", benchmark="fail2drive", route="Base_Animals_0075",
              env={"ACCESS": "privileged", "TFV6_CAMERAS": "1", "CODE_FULL_RES": "1", "PID_PRESET": "plus"})
    assert d.call("status")["status"]["access"] == "privileged"
    assert d.call("tick", n=40)["result"]["reason"] == "route_end"
    d.thread.join(timeout=20)
    assert d.rc == 0
    got = json.loads((d.session / "env.json").read_text())
    port = int(got["CARLA_PORT"])
    assert got["BENCHMARK"] == "fail2drive" and got["GPU_RANK"] == "2" and got["TFV6_CAMERAS"] == "1"
    assert int(got["TM_PORT"]) == port + 20000 and 20000 <= port < 20100          # lane 0's ports
    assert json.loads((d.session / "argv.json").read_text())[0] == "Base_Animals_0075"


@pytest.mark.parametrize("benchmark, env", [
    ("bench2drive", {"LD_PRELOAD": "/x.so"}),                 # not a session switch
    ("bench2drive", {"PID_PRESET": "plus/; s/x/y/"}),         # reaches sed on the cluster
    ("bench2drive", {"TM_SEED": ""}),                         # empty value breaks session.json
    ("bench2drive", "not-a-dict"),                            # malformed env
    ("alpasim", {"ACCESS": "privileged"}),                    # sensors track only
    ("carla", {}),                                            # no such benchmark
])
def test_settings_the_cluster_refuses(tmp_path, benchmark, env):
    rc = hpc_mailbox.run_one(tmp_path, {"name": "x", "route": "2091", "benchmark": benchmark, "env": env})
    assert rc == 2
    assert json.loads((tmp_path / "sessions" / "x" / "relay" / "ended.json").read_text())["rc"] == 2


def test_agent_switches_are_passed_on():
    for key in ("EGO_STATE", "TRUTH_LOG", "TRUTH_DENSE", "FLEXFUSER"):
        assert key in hpc_mailbox.PASSED_ON


def test_finish_skips_alpasim_rollouts_and_scene_root(tmp_path, monkeypatch):
    s = tmp_path / "sessions" / "a1"
    for rel in ("result.json", "alpasim/rollouts/img.jpg", "alpasim/scene_root/nre-artifacts/ego-hoods/h.png"):
        p = s / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("x")
    hpc_mailbox.write_atomic(s / "relay" / "ended.json", json.dumps({"rc": 0}))
    out = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", type("S", (), {"buffer": out})())
    assert hpc_mailbox.finish(tmp_path, "a1") == 0
    out.seek(0)
    with tarfile.open(fileobj=out, mode="r|") as tar:
        names = [m.name for m in tar]
    assert "result.json" in names
    assert not any("rollouts" in n or "scene_root" in n for n in names)


def test_run_one_records_error_instead_of_killing_lane(tmp_path, monkeypatch):
    def boom(_k):
        raise RuntimeError("no free port")
    monkeypatch.setattr(hpc_mailbox, "carla_port", boom)
    rc = hpc_mailbox.run_one(tmp_path, {"name": "x", "route": "2091", "benchmark": "bench2drive", "env": {}})
    assert rc == 1
    ended = json.loads((tmp_path / "sessions" / "x" / "relay" / "ended.json").read_text())
    assert ended["rc"] == 1 and "no free port" in ended["error"]


def test_start_recovers_after_crash_before_next_json(tmp_path, monkeypatch):
    (tmp_path / "lanes" / "0").mkdir(parents=True)
    spec = {"name": "s1", "route": "2091", "benchmark": "bench2drive", "env": {}}
    hpc_mailbox.write_atomic(tmp_path / "sessions" / "s1" / "relay" / "spec.json", json.dumps(spec))
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(spec)))
    out = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", type("S", (), {"buffer": out})())
    assert hpc_mailbox.start(tmp_path, 0, "s1") == 0
    assert json.loads((tmp_path / "lanes" / "0" / "next.json").read_text())["name"] == "s1"
    assert (tmp_path / "sessions" / "s1" / "relay" / "queued").exists()


def test_cancel_removes_queued_session(tmp_path, monkeypatch):
    slot = tmp_path / "lanes" / "0" / "next.json"
    hpc_mailbox.write_atomic(slot, json.dumps({"name": "s1", "route": "2091"}))
    out = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", type("S", (), {"buffer": out})())
    assert hpc_mailbox.cancel(tmp_path, 0, "s1") == 0
    assert not slot.exists()
    assert (tmp_path / "sessions" / "s1" / "relay" / "cancel").exists()
    assert json.loads((tmp_path / "sessions" / "s1" / "relay" / "ended.json").read_text())["cancelled"] is True


def test_lanes_get_their_own_carla_ports():
    ports = [hpc_mailbox.carla_port(k) for k in range(12)]
    assert len(set(ports)) == 12 and all(p + 20000 < 65536 for p in ports)
    # one taken: the lane moves on in its own range
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", ports[3] + 1))
        assert ports[3] < hpc_mailbox.carla_port(3) < 20000 + 100 * 4


def test_reins_run_starts_the_relay_in_place_of_the_session(tmp_path, monkeypatch):
    from reins import run
    started = []

    def popen(cmd, **kw):
        started.append((cmd, kw["env"], kw.get("cwd")))
        raise RuntimeError("stop here")

    monkeypatch.setattr(run.subprocess, "Popen", popen)
    monkeypatch.delenv("HPC_HOST", raising=False)
    with pytest.raises(SystemExit, match="HPC_HOST"):
        run.main(["2091", "--agent", "none", "--config", "cam", "--hpc-pool", "/pool", "--session", str(tmp_path / "s0")])
    monkeypatch.setenv("HPC_HOST", "jz")
    monkeypatch.setenv("HPC_CODE", "/code")
    with pytest.raises(RuntimeError, match="stop here"):
        run.main(["2091", "--agent", "none", "--config", "cam", "--hpc-pool", "/pool", "--hpc-lane", "3",
                  "--session", str(tmp_path / "s1")])
    cmd, env, cwd = started[0]
    assert cmd[-3:] == ["reins.hpc_relay", "2091", str(tmp_path / "s1")]
    assert cwd == run.REPO
    assert (env["HPC_POOL"], env["HPC_LANE"], env["ACCESS"], env["PID_PRESET"]) == ("/pool", "3", "sensors", "plus")
    assert hpc_mailbox.NAME.match(env["HPC_NAME"]) and env["HPC_NAME"].startswith("s1_")
    assert (tmp_path / "s1" / "relay.log").exists() and not (tmp_path / "s1" / "launcher.log").exists()
    with pytest.raises(RuntimeError, match="stop here"):
        run.main(["relative/route.xml", "--agent", "none", "--config", "cam", "--session", str(tmp_path / "s2")])
    assert started[1][2] is None                                            # local runs keep caller's cwd
