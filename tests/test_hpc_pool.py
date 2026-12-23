"""Lanes per GPU: what the pool job starts, and what `reins batch --hpc-lanes` makes of it. No cluster, no GPU."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from reins import cli, hpc_batch

REPO = Path(__file__).resolve().parents[1]

# python, as the pool script calls it to start a lane (or resolve alpasim_garage.ports)
PYTHON = """#!/bin/bash
if [ "$1" = -m ] && [ "$2" = alpasim_garage.ports ]; then
    if [ -z "${3:-}" ]; then echo "$((LOCAL_RANK + 10))"; else echo "p${4}_${3}"; fi
    exit 0
fi
echo "$CUDA_VISIBLE_DEVICES $5 $LANE_GPU_INDEX ${ALPASIM_GARAGE_NODE_GPU:-} ${ALPASIM_GARAGE_PORTS:-}" >> "$OUT"
"""


def carla_install(root, files=("a", "maps/b", "CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"), unpacked=3):
    for f in files:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("")
    (root / ".unpacked").write_text(f"{unpacked}\n")


def run_pool(tmp_path, *args, gpus="0,1,2,3", site="CARLA_INSTALLS=\n"):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    for name, text in (("python", PYTHON), ("nvidia-smi", "#!/bin/bash\n")):
        (bin_ / name).write_text(text)
        (bin_ / name).chmod(0o755)
    (tmp_path / "GIT_HEAD_SHA").write_text("abc")
    (tmp_path / "scripts").symlink_to(REPO / "scripts")              # the job's repository is the submit dir
    (tmp_path / "site.sh").write_text(site.format(t=tmp_path))
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "OUT": str(tmp_path / "lanes.txt"), "CUDA_VISIBLE_DEVICES": gpus,
           "SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_JOB_ID": "1", "HPC_SITE": str(tmp_path / "site.sh")}
    env.pop("SLURM_JOB_END_TIME", None)
    p = subprocess.run(["bash", str(REPO / "scripts" / "hpc_pool.sbatch"), str(tmp_path / "pool"), *args],
                       env=env, capture_output=True, text=True, timeout=60)
    return p, tmp_path / "lanes.txt", tmp_path / "pool" / "pool.json"


@pytest.mark.parametrize("args, lanes", [((), 8), (("1",), 4), (("6",), 24)])
def test_lanes_per_gpu(tmp_path, args, lanes):
    p, started, pool = run_pool(tmp_path, *args)
    assert p.returncode == 0, p.stderr
    rows = sorted((line.split() for line in started.read_text().splitlines()), key=lambda r: int(r[1]))
    assert [int(r[1]) for r in rows] == list(range(lanes))
    assert [int(r[0]) for r in rows] == [k % 4 for k in range(lanes)]          # the first four on four GPUs
    assert [int(r[2]) for r in rows] == [k % 4 for k in range(lanes)]          # CARLA's -graphicsadapter
    assert json.loads(pool.read_text()) == {"lanes": lanes, "gpus": 4, "lanes_per_gpu": lanes // 4, "job": "1"}


def test_files_carla_writes_later_do_not_count(tmp_path):
    carla_install(tmp_path / "carla", files=("a", "maps/b", "CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping",
                                             "x/__pycache__/c.pyc", "CarlaUE4/Saved/Logs/l", "extra_stray.log"))
    p, started, pool = run_pool(tmp_path, "2", gpus="0", site="CARLA_INSTALLS={t}/carla/\n")
    assert p.returncode == 0, p.stderr
    assert json.loads(pool.read_text())["lanes"] == 2


def test_a_failing_lane_fails_the_pool_job(tmp_path):
    p, _, _ = run_pool(tmp_path, "1", gpus="0")
    assert p.returncode == 0
    bin_ = tmp_path / "bin"
    (bin_ / "python").write_text("#!/bin/bash\nexit 3\n")
    (tmp_path / "site.sh").write_text("CARLA_INSTALLS=\n")
    env = {**os.environ, "PATH": f"{bin_}:{os.environ['PATH']}", "CUDA_VISIBLE_DEVICES": "0",
           "SLURM_SUBMIT_DIR": str(tmp_path), "SLURM_JOB_ID": "2", "HPC_SITE": str(tmp_path / "site.sh")}
    env.pop("SLURM_JOB_END_TIME", None)
    p = subprocess.run(["bash", str(REPO / "scripts" / "hpc_pool.sbatch"), str(tmp_path / "pool2"), "1"],
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 1 and "a lane failed" in p.stdout


def test_a_purged_carla_stops_the_job(tmp_path):
    carla_install(tmp_path / "carla", files=("a", "CarlaUE4/Binaries/Linux/CarlaUE4-Linux-Shipping"))   # one file gone
    p, started, _ = run_pool(tmp_path, site="CARLA_INSTALLS={t}/carla\n")
    assert p.returncode == 1 and "setup_carla_hpc.sh" in p.stderr and not started.exists()


@pytest.mark.parametrize("bad", ["0", "26", "three", "-1"])
def test_a_wrong_number_stops_the_job(tmp_path, bad):
    p, started, _ = run_pool(tmp_path, bad)
    assert p.returncode == 1 and "1 to 25" in p.stderr and not started.exists()


@pytest.fixture
def batch(tmp_path, monkeypatch):
    """`reins batch --hpc-lanes` on a job of 8 lanes, the drives replaced: returns their command lines."""
    (tmp_path / "pool").mkdir()
    (tmp_path / "pool" / "pool.json").write_text('{"lanes": 8}')
    (tmp_path / "routes.txt").write_text("\n".join(str(2000 + i) for i in range(20)) + "\n# a comment\n")
    real_run, real_popen, runs, summaries = subprocess.run, subprocess.Popen, [], []

    def run(argv, **kw):
        if argv[0] == "ssh":
            return real_run(["bash", "-c", argv[-1]], **kw)
        if any("summarize_results.py" in str(a) or "alpasim_cost.py" in str(a) for a in argv):
            summaries.append(argv)
        return subprocess.CompletedProcess(argv, 0)

    class FakeProc:
        def __init__(self, argv):
            self.argv = argv
            self.pid = 99999

        def wait(self, timeout=None):
            return 0

        def terminate(self):
            pass

    def popen(argv, **kw):
        if "reins.run" in argv:
            runs.append(argv)
            if go.on_run is not None:
                go.on_run(argv)
            return FakeProc(argv)
        return real_popen(argv, **kw)

    monkeypatch.setattr(hpc_batch.subprocess, "run", run)
    monkeypatch.setattr(hpc_batch.subprocess, "Popen", popen)
    monkeypatch.setattr(hpc_batch, "STAGGER_S", 0.0)
    for k, v in (("HPC_HOST", "x"), ("HPC_CODE", "/code"), ("HPC_POOL", str(tmp_path / "pool"))):
        monkeypatch.setenv(k, v)

    def go(*args):
        monkeypatch.setattr(sys, "argv", ["reins", "batch", str(tmp_path / "routes.txt"), "--out", str(tmp_path / "out"),
                                          "--agent", "claude", "--config", "bev", *args])
        return cli.main(), runs
    go.summaries = summaries
    go.on_run = None
    return go


def opt(argv, name):
    return argv[argv.index(name) + 1]


def test_the_batch_gives_each_drive_a_lane_and_a_port(batch, tmp_path):
    rc, runs = batch("--hpc-lanes", "8")
    assert rc == 1                                                    # the fake drives score nothing
    assert len(runs) == 20 and {int(opt(r, "--hpc-lane")) for r in runs} <= set(range(8))
    assert all(int(opt(r, "--probe-port")) == 8800 + int(opt(r, "--hpc-lane")) for r in runs)
    assert all(opt(r, "--session") == str(tmp_path / "out" / r[r.index("reins.run") + 1]) for r in runs)
    assert all(opt(r, "--agent") == "claude" and opt(r, "--config") == "bev" for r in runs)


def test_the_batch_can_use_fewer_lanes_but_not_more(batch):
    _, runs = batch("--hpc-lanes", "2", "--first-lane", "3")
    assert {int(opt(r, "--hpc-lane")) for r in runs} == {3, 4}
    with pytest.raises(SystemExit, match="the job has 8"):
        batch("--hpc-lanes", "9")


def test_no_job_is_an_error(batch, monkeypatch):
    monkeypatch.setenv("HPC_POOL", "/nowhere")
    with pytest.raises(SystemExit, match="is the job running"):
        batch("--hpc-lanes", "2")


def test_a_scored_route_is_not_driven_again_and_a_failed_one_is_moved(batch, tmp_path):
    scored, failed = tmp_path / "out" / "2001", tmp_path / "out" / "2002"
    scored.mkdir(parents=True)
    failed.mkdir()
    (scored / "result.json").write_text(json.dumps({"_checkpoint": {"records": [{"status": "Failed - Agent timed out"}]}}))
    _, runs = batch("--hpc-lanes", "4")
    driven = [r[r.index("reins.run") + 1] for r in runs]
    assert "2001" not in driven and "2002" in driven and len(driven) == 19
    assert [p.name.split("_")[0] for p in (tmp_path / "out" / "failed").iterdir()] == ["2002"]


def test_run_options_the_batch_sets_are_refused(batch):
    with pytest.raises(SystemExit, match="--probe-port is set by the batch"):
        batch("--hpc-lanes", "2", "--probe-port", "9000")


def test_duplicate_routes_are_deduplicated(batch, tmp_path):
    (tmp_path / "routes.txt").write_text("2001\n2002\n2001\n")
    _, runs = batch("--hpc-lanes", "2")
    assert [r[r.index("reins.run") + 1] for r in runs] == ["2001", "2002"]


def test_failed_rename_handles_same_second_collision(batch, tmp_path, monkeypatch):
    monkeypatch.setattr(hpc_batch.time, "strftime", lambda fmt: "0101_000000")
    (tmp_path / "out" / "2001").mkdir(parents=True)
    (tmp_path / "out" / "failed" / "2001_0101_000000").mkdir(parents=True)
    (tmp_path / "routes.txt").write_text("2001\n")
    batch("--hpc-lanes", "1")
    assert sorted(p.name for p in (tmp_path / "out" / "failed").iterdir()) == ["2001_0101_000000", "2001_0101_000000_1"]


def test_hpc_batch_flags_require_hpc_lanes(tmp_path, monkeypatch):
    (tmp_path / "routes.txt").write_text("2001\n")
    for flag in (["--stop-pool"], ["--first-lane", "1"], ["--first-port", "9000"], ["--out", str(tmp_path / "out")]):
        monkeypatch.setattr(sys, "argv", ["reins", "batch", str(tmp_path / "routes.txt"), *flag])
        with pytest.raises(SystemExit):
            cli.main()


def test_alpasim_lanes_get_garage_ports(tmp_path):
    garage = tmp_path / "garage"
    garage.mkdir()
    (garage / "env.sh").write_text("# stub\n")
    p, started, _ = run_pool(tmp_path, "2", gpus="0,1", site=f"CARLA_INSTALLS=\nALPASIM_GARAGE={garage}\n")
    assert p.returncode == 0, p.stderr
    rows = sorted((line.split() for line in started.read_text().splitlines()), key=lambda r: int(r[1]))
    assert [(r[3], r[4]) for r in rows] == [("10", "p10_0"), ("11", "p11_0"), ("10", "p10_1"), ("11", "p11_1")]


def test_alpasim_completed_uses_status_field(tmp_path):
    done, crashed = tmp_path / "done", tmp_path / "crashed"
    done.mkdir()
    crashed.mkdir()
    (done / "result.json").write_text(json.dumps({"benchmark": "alpasim", "status": "completed"}))
    (crashed / "result.json").write_text(json.dumps({"benchmark": "alpasim", "status": "failed: crashed"}))
    assert hpc_batch.completed(done) is True
    assert hpc_batch.completed(crashed) is False


@pytest.mark.parametrize("status, expected", [
    ("Completed", True),
    ("Perfect", True),
    ("Failed - Agent timed out", True),
    ("Failed - Agent crashed", True),
    ("Started", False),
    ("Failed - Agent couldn't be set up", False),
    ("Failed - Agent's sensors were invalid", False),
    ("Failed - Simulation crashed", False),
    ("", False),
])
def test_carla_completed_rejects_unscored_statuses(tmp_path, status, expected):
    s = tmp_path / "s"
    s.mkdir()
    (s / "result.json").write_text(json.dumps({"_checkpoint": {"records": [{"status": status}]}}))
    assert hpc_batch.completed(s) is expected


def test_hpc_batch_refuses_invalid_route_names(batch, tmp_path):
    for bad in ("../evil", "/tmp/route.xml", "routes/route_2001.xml"):
        (tmp_path / "routes.txt").write_text(f"2001\n{bad}\n")
        with pytest.raises(SystemExit, match="invalid HPC route name"):
            batch("--hpc-lanes", "2")


def test_hpc_batch_first_port_option(batch, tmp_path):
    (tmp_path / "routes.txt").write_text("2001\n2002\n")
    _, runs = batch("--hpc-lanes", "2", "--first-lane", "1", "--first-port", "9100")
    assert len(runs) == 2
    assert {int(opt(r, "--hpc-lane")) for r in runs} <= {1, 2}
    assert all(int(opt(r, "--probe-port")) == 9100 + int(opt(r, "--hpc-lane")) for r in runs)


def test_hpc_batch_stop_pool_guards(batch, tmp_path):
    pool = tmp_path / "pool"
    (tmp_path / "routes.txt").write_text("2001\n")
    # Partial lanes (2 < 8): must NOT touch pool/stop
    batch("--hpc-lanes", "2", "--stop-pool")
    assert not (pool / "stop").exists()
    # All routes already completed (todo == 0): must NOT touch pool/stop
    done = tmp_path / "out" / "2001"
    done.mkdir(parents=True)
    (done / "result.json").write_text(json.dumps({"_checkpoint": {"records": [{"status": "Completed"}]}}))
    batch("--hpc-lanes", "8", "--stop-pool")
    assert not (pool / "stop").exists()
    # Full pool (8 == 8) with work done: MUST touch pool/stop
    (tmp_path / "routes.txt").write_text("2002\n")
    batch("--hpc-lanes", "8", "--stop-pool")
    assert (pool / "stop").exists()


def test_hpc_batch_summary_includes_failed_sessions(batch, tmp_path):
    (tmp_path / "routes.txt").write_text("2001\n2002\n")
    s1 = tmp_path / "out" / "2001"
    s2 = tmp_path / "out" / "2002"
    s1.mkdir(parents=True)
    (s1 / "result.json").write_text(json.dumps({"_checkpoint": {"records": [{"status": "Completed"}]}}))
    batch.on_run = lambda argv: Path(opt(argv, "--session")).mkdir(parents=True, exist_ok=True)
    rc, _ = batch("--hpc-lanes", "2")
    assert rc == 1
    assert batch.summaries, "summary tool should have been invoked"
    last_summary = batch.summaries[-1]
    assert str(s1) in last_summary and str(s2) in last_summary


def test_hpc_batch_signal_handling_is_lock_free_and_terminates_children(tmp_path):
    """Rapid double SIGINT/SIGTERM must not deadlock and must terminate spawned children cleanly."""
    import signal
    import time

    pool = tmp_path / "pool"
    pool.mkdir()
    (pool / "pool.json").write_text('{"lanes": 2}')
    child_pid_file = tmp_path / "child.pid"

    # Driver script runs hpc_batch.run() in a real process where fake reins.run sleeps 30s
    driver = tmp_path / "run_batch.py"
    driver.write_text(f"""
import os, subprocess, sys
from pathlib import Path
from reins import hpc_batch

pool = Path({str(pool)!r})
out = Path({str(tmp_path / "out")!r})
pid_file = Path({str(child_pid_file)!r})

real_popen = subprocess.Popen
def fake_popen(cmd, **kw):
    if "reins.run" in cmd:
        code = f"import os, pathlib, time; pathlib.Path({{str(pid_file)!r}}).write_text(str(os.getpid())); time.sleep(30)"
        return real_popen([sys.executable, "-c", code], **{{"stdout": kw.get("stdout"), "stderr": kw.get("stderr"), "stdin": kw.get("stdin"), "start_new_session": True}})
    return real_popen(cmd, **kw)

hpc_batch.subprocess.Popen = fake_popen
hpc_batch.pool_lanes = lambda _p: 2
hpc_batch.STAGGER_S = 0.0
os.environ["HPC_HOST"] = "x"
os.environ["HPC_CODE"] = "/code"
os.environ["HPC_POOL"] = str(pool)
sys.exit(hpc_batch.run(["2001", "2002"], 1, out, ["--agent", "claude", "--config", "cam"], stop_pool=True))
""")

    env = {**os.environ, "PYTHONPATH": str(REPO)}
    proc = subprocess.Popen([sys.executable, str(driver)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.monotonic() + 10.0
        while not child_pid_file.exists() and time.monotonic() < deadline:
            assert proc.poll() is None, f"driver exited early: {proc.stderr.read()}"
            time.sleep(0.05)
        assert child_pid_file.exists(), "fake child never started"
        child_pid = int(child_pid_file.read_text().strip())

        # Send rapid back-to-back SIGINT and SIGTERM (previously deadlocked on non-reentrant procs_lock)
        proc.send_signal(signal.SIGINT)
        proc.send_signal(signal.SIGTERM)
        proc.send_signal(signal.SIGINT)
        rc = proc.wait(timeout=10)
        assert rc == 130, f"expected 130 on interrupt, got {rc} (stderr={proc.stderr.read()})"
        assert not (pool / "stop").exists(), "--stop-pool must be skipped on interrupt"

        # Child process must also be dead
        time.sleep(0.1)
        alive = True
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            alive = False
        assert not alive, f"child {child_pid} was orphaned after SIGINT/SIGTERM"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_hpc_batch_worker_kills_child_spawned_after_stop_event(tmp_path, monkeypatch):
    """If stop_event is set between worker loop check and active_procs.add(proc), worker kills proc immediately."""
    import signal
    import time

    pool = tmp_path / "pool"
    pool.mkdir()
    (pool / "pool.json").write_text('{"lanes": 1}')
    killed = []

    class FakeProc:
        def __init__(self):
            self.pid = 424242

        def wait(self, timeout=None):
            return -15

        def terminate(self):
            killed.append(("terminate", self.pid))

    def fake_popen(cmd, **kw):
        if "reins.run" in cmd:
            # Simulate signal arriving right while Popen is running (before active_procs.add)
            os.kill(os.getpid(), signal.SIGTERM)
            time.sleep(0.1)
            return FakeProc()
        raise AssertionError(f"unexpected Popen {cmd}")

    def fake_killpg(pid, sig):
        killed.append(("killpg", pid, sig))

    monkeypatch.setattr(hpc_batch.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(hpc_batch.os, "killpg", fake_killpg)
    monkeypatch.setattr(hpc_batch, "pool_lanes", lambda _p: 1)
    monkeypatch.setattr(hpc_batch.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0))
    monkeypatch.setattr(hpc_batch, "STAGGER_S", 0.0)
    for k, v in (("HPC_HOST", "x"), ("HPC_CODE", "/code"), ("HPC_POOL", str(pool))):
        monkeypatch.setenv(k, v)

    rc = hpc_batch.run(["2001"], 1, tmp_path / "out", ["--agent", "claude", "--config", "cam"])
    assert rc == 130
    assert any(entry[0] == "killpg" and entry[1] == 424242 and entry[2] == signal.SIGTERM for entry in killed), (
        f"expected immediate killpg(SIGTERM) on newly spawned proc, got {killed}"
    )
