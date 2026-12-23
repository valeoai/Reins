"""Tests for reins.run, reins.cli, and shell scripts (run_session.sh, run_perception_server.sh, setup_fail2drive.sh, clean_carla.sh)."""

from __future__ import annotations

import builtins
import http.server
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from reins import cli, run

REPO = Path(__file__).resolve().parents[1]


def _start_http_server(health_payload, scene_status=200, scene_body=b'{"ok": true}'):
    state = {"health": health_payload, "scene_status": scene_status, "scene_body": scene_body}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path == "/health":
                raw = json.dumps(state["health"]).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            if length:
                self.rfile.read(length)
            if self.path == "/scene":
                body = state["scene_body"]
                self.send_response(state["scene_status"])
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    addr = f"127.0.0.1:{srv.server_address[1]}"
    return srv, addr, state


def test_has_scene_and_is_flexfuser_health_and_legacy_fallback(monkeypatch):
    # Ensure broken http_proxy env var does not interfere (ProxyHandler({}) must bypass it)
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")

    # 1. Modern server with /health scene_ok, scene_configured & scene_model
    srv, addr, state = _start_http_server({"ok": True, "scene_ok": True, "scene_model": "tfv6"})
    try:
        assert run.healthy(addr) is True
        assert run.has_scene(addr) is True
        assert run.is_flexfuser(addr) is False

        state["health"] = {"ok": True, "scene_ok": True, "scene_model": "flexfuser"}
        assert run.has_scene(addr) is True
        assert run.is_flexfuser(addr) is True

        state["health"] = {"ok": True, "scene_ok": False, "scene_model": "flexfuser"}
        assert run.has_scene(addr) is False
        assert run.is_flexfuser(addr) is False

        # scene_configured=False short-circuits to False even if /scene would return 200
        state["health"] = {"ok": True, "scene_configured": False}
        state["scene_status"] = 200
        state["scene_body"] = b'{"ok": true}'
        assert run.has_scene(addr) is False
        assert run.is_flexfuser(addr) is False

        # 2. Legacy server without scene_ok in /health:
        #    Real TFv6 / FlexFuser servers return HTTP 500 KeyError on empty {} payload
        state["health"] = {"ok": True}
        state["scene_status"] = 500
        state["scene_body"] = b'{"ok": false, "error": "KeyError: \'image_b64\'"}'
        assert run.has_scene(addr) is True
        assert run.is_flexfuser(addr) is False

        state["scene_body"] = b'{"ok": false, "error": "KeyError: \'rig_to_centre_m\'"}'
        assert run.has_scene(addr) is True
        assert run.is_flexfuser(addr) is True

        # Unreachable upstream / generic 500 MUST return False
        for body in (
            b'{"ok": false, "error": "URLError: <urlopen error [Errno 111] Connection refused>"}',
            b'{"ok": false, "error": "RuntimeError: boom"}',
            b'{"ok": false, "error": "KeyError: \'other\'"}',
            b'{"ok": false, "error": "rig_to_centre_m"}',
        ):
            state["scene_status"] = 500
            state["scene_body"] = body
            assert run.has_scene(addr) is False, f"unexpected 500 accepted: {body!r}"
            assert run.is_flexfuser(addr) is False, f"unexpected 500 flexfuser: {body!r}"

        # 404 / 502 / 503 MUST return False even if body mentions KeyError/rig_to_centre_m
        for code in (404, 502, 503):
            state["scene_status"] = code
            state["scene_body"] = b'{"ok": false, "error": "KeyError: \'rig_to_centre_m\'"}'
            assert run.has_scene(addr) is False, f"HTTP {code} must not be healthy"
            assert run.is_flexfuser(addr) is False, f"HTTP {code} must not report flexfuser"

        # Legacy server returning HTTP 400 validation error
        state["scene_status"] = 400
        state["scene_body"] = b'{"ok": false, "error": "missing rig_to_centre_m"}'
        assert run.has_scene(addr) is True
        assert run.is_flexfuser(addr) is True

        state["scene_body"] = b'{"ok": false, "error": "missing images"}'
        assert run.has_scene(addr) is True
        assert run.is_flexfuser(addr) is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_start_perception_is_ready_matches_legacy_and_health_checks(tmp_path):
    """scripts/start_perception.sh must use ProxyHandler({}) and match has_scene() legacy KeyError logic."""
    srv, addr, state = _start_http_server({"ok": True})
    port = addr.split(":")[1]
    script = (REPO / "scripts/start_perception.sh").read_text()
    # Extract everything up to `if is_ready;` so we can call is_ready() directly
    helper = script.split("if is_ready;", 1)[0] + "\nis_ready\n"
    helper_path = tmp_path / "check_ready.sh"
    helper_path.write_text(helper)

    def check(bev="1"):
        env = {**os.environ, "PERCEPTION_PORT": port, "BEV": bev,
               "http_proxy": "http://127.0.0.1:1", "HTTP_PROXY": "http://127.0.0.1:1"}
        env.pop("SCENE_ADDR", None)
        return subprocess.run(["bash", str(helper_path)], env=env, capture_output=True, text=True).returncode == 0

    try:
        # Legacy TFv6 KeyError 500 -> ready
        state["health"] = {"ok": True}
        state["scene_status"] = 500
        state["scene_body"] = b'{"ok": false, "error": "KeyError: \'image_b64\'"}'
        assert check("1") is True

        # Legacy FlexFuser KeyError 500 -> ready
        state["scene_body"] = b'{"ok": false, "error": "KeyError: \'rig_to_centre_m\'"}'
        assert check("1") is True

        # URLError 500 / 502 / 503 -> NOT ready when BEV=1, ready when BEV=0
        state["scene_body"] = b'{"ok": false, "error": "URLError: connection refused"}'
        assert check("1") is False
        assert check("0") is True

        for code in (404, 502, 503):
            state["scene_status"] = code
            state["scene_body"] = b'{"ok": false, "error": "KeyError: \'image_b64\'"}'
            assert check("1") is False

        # Modern /health scene_ok and scene_configured
        state["health"] = {"ok": True, "scene_ok": True}
        assert check("1") is True
        state["health"] = {"ok": True, "scene_ok": False}
        assert check("1") is False
        state["health"] = {"ok": True, "scene_configured": False}
        state["scene_status"] = 200
        assert check("1") is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_yaml_ego_stdlib_fallback_without_pyyaml(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "access: sensors\n"
        "ego:\n"
        "  front_m: 2.41  # bumper\n"
        "  rear_m: 2.41\n"
        "  half_width_m: 0.98\n"
        "other: 1\n"
    )
    real_import = builtins.__import__

    def no_yaml(name, *args, **kwargs):
        if name == "yaml":
            raise ImportError("no yaml")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_yaml)
    assert run.yaml_ego(cfg) == {"front_m": 2.41, "rear_m": 2.41, "half_width_m": 0.98}


def test_finish_returns_nonzero_on_failure_and_handles_probe_timeout(tmp_path, monkeypatch):
    session = tmp_path / "s"
    session.mkdir()
    (session / "driver.json").write_text(json.dumps({"route": "2091"}))

    class FakeLauncher:
        def __init__(self, rc):
            self.pid = 99999
            self.returncode = rc
            self._polls = 0

        def poll(self):
            self._polls += 1
            return None if self._polls == 1 else self.returncode

        def wait(self, timeout=None):
            return self.returncode

    def timeout_probe(*args, **kwargs):
        raise subprocess.TimeoutExpired(["reins.client"], 30)

    monkeypatch.setattr(run, "probe", timeout_probe)
    monkeypatch.setattr(run.time, "sleep", lambda _: None)
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0))

    assert run.finish(FakeLauncher(0), session, "127.0.0.1:8790", 0) == 0
    assert run.finish(FakeLauncher(0), session, "127.0.0.1:8790", 1) == 1
    assert run.finish(FakeLauncher(2), session, "127.0.0.1:8790", 0) == 1


def test_run_main_aborts_launcher_if_interrupted_during_finish(tmp_path, monkeypatch):
    """If SIGTERM/SystemExit interrupts finish(), finally: must still tear down a live launcher."""
    session = tmp_path / "sess_sig"
    killed = []

    class StillRunningLauncher:
        pid = 12345

        def __init__(self):
            self._alive = True

        def poll(self):
            return None if self._alive else -9

        def wait(self, timeout=None):
            if self._alive:
                raise subprocess.TimeoutExpired(["launcher"], timeout or 1)
            return -9

    launcher = StillRunningLauncher()

    def fake_popen(*args, **kwargs):
        return launcher

    def fake_probe(addr, *args, **kwargs):
        if args and args[0] == "status":
            return subprocess.CompletedProcess(args, 0, stdout=json.dumps({"status": {"access": "sensors"}}), stderr="")
        return subprocess.CompletedProcess(args, 0, stdout="", stderr="")

    def fake_kill_launcher(proc, sig=signal.SIGKILL):
        killed.append(sig)
        proc._alive = False

    def interrupted_finish(*args, **kwargs):
        raise SystemExit(128 + signal.SIGTERM)

    monkeypatch.setattr(run.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(run, "probe", fake_probe)
    monkeypatch.setattr(run, "_kill_launcher", fake_kill_launcher)
    monkeypatch.setattr(run, "finish", interrupted_finish)
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **kw: subprocess.CompletedProcess(a[0], 0))

    with pytest.raises(SystemExit) as exc:
        run.main(["2091", "--agent", "none", "--config", "cam", "--session", str(session)])
    assert exc.value.code == 128 + signal.SIGTERM
    assert killed, "launcher must be killed when finish() is interrupted"


def test_cli_summarize_dispatches_by_benchmark_and_refuses_mixed(tmp_path, monkeypatch):
    carla_s = tmp_path / "carla_s"
    alpa_s = tmp_path / "alpa_s"
    carla_s.mkdir()
    alpa_s.mkdir()
    (carla_s / "session.json").write_text(json.dumps({"benchmark": "bench2drive"}))
    (alpa_s / "session.json").write_text(json.dumps({"benchmark": "alpasim"}))

    called = []
    monkeypatch.setattr(cli.subprocess, "call", lambda cmd: (called.append(cmd), 0)[1])

    assert cli.summarize([str(carla_s)]) == 0
    assert called[-1][1].endswith("tools/summarize_results.py")

    assert cli.summarize([str(alpa_s)]) == 0
    assert called[-1][1].endswith("tools/alpasim_cost.py")

    assert cli.summarize([str(carla_s), str(alpa_s)]) == 2


def test_run_session_octal_route_parsing_and_env_validation(tmp_path):
    """P0-2: 0075 must resolve to *_0075.xml (not 0061), and 0008 must not fail octal parsing."""
    f2d_split = tmp_path / "f2d_split"
    f2d_split.mkdir()
    (f2d_split / "Base_Animals_0075.xml").write_text("<routes/>")
    (f2d_split / "Base_Animals_0061.xml").write_text("<routes/>")
    (f2d_split / "Base_Animals_0008.xml").write_text("<routes/>")

    script_text = (REPO / "scripts/run_session.sh").read_text()
    assert '10#$ROUTE_ARG' in script_text

    # Run the exact Fail2Drive route-resolution snippet from run_session.sh in bash
    snippet = """
set -euo pipefail
F2D_SPLIT="$1"
ROUTE_ARG="$2"
ROUTE_NUM="$(printf '%04d' "$((10#$ROUTE_ARG))")"
matches=("$F2D_SPLIT"/*_"$ROUTE_NUM".xml)
if [ "${#matches[@]}" -eq 1 ] && [ -f "${matches[0]}" ]; then
    echo "${matches[0]}"
else
    exit 1
fi
"""
    for arg, expected in (("0075", "Base_Animals_0075.xml"), ("75", "Base_Animals_0075.xml"), ("0008", "Base_Animals_0008.xml")):
        p = subprocess.run(["bash", "-c", snippet, "_", str(f2d_split), arg], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr
        assert Path(p.stdout.strip()).name == expected

    # Verify PID_LONG sed injection is rejected when run_session.sh runs with a stub env
    fake_route = tmp_path / "r.xml"
    fake_route.write_text("<routes/>")
    env = {
        **os.environ,
        "BENCHMARK": "bench2drive",
        "PROBE_BENCHMARK_ACTIVE": "bench2drive",
        "LEADERBOARD_ROOT": str(tmp_path),
        "PID_LONG": "pid; /bin/sh",
    }
    p = subprocess.run(["bash", str(REPO / "scripts/run_session.sh"), str(fake_route), str(tmp_path / "sess")],
                       env=env, capture_output=True, text=True)
    assert p.returncode != 0
    assert "invalid PID_LONG" in p.stderr


def test_run_perception_server_unset_device_and_clean_sigterm(tmp_path):
    """P0-10: BEV=1 with unset PERCEPTION_DEVICE must not crash, passes --device cuda:0, and SIGTERM stops both children."""
    fake_repo = tmp_path / "repo"
    (fake_repo / "scripts").mkdir(parents=True)
    (fake_repo / "scripts" / "run_perception_server.sh").write_text(
        (REPO / "scripts" / "run_perception_server.sh").read_text()
    )
    (fake_repo / ".venv-perception" / "bin").mkdir(parents=True)
    (fake_repo / ".venv-bev" / "bin").mkdir(parents=True)

    bev_log = tmp_path / "bev.log"
    perc_log = tmp_path / "perc.log"
    bev_pid_file = tmp_path / "bev.pid"
    perc_pid_file = tmp_path / "perc.pid"

    bev_py = fake_repo / ".venv-bev" / "bin" / "python"
    bev_py.write_text(
        f"#!/usr/bin/env bash\n"
        f"echo $$ > {str(bev_pid_file)!r}\n"
        f"printf 'CUDA=%s ARGS=%s\\n' \"${{CUDA_VISIBLE_DEVICES:-}}\" \"$*\" > {str(bev_log)!r}\n"
        f"exec sleep 60\n"
    )
    bev_py.chmod(0o755)

    perc_py = fake_repo / ".venv-perception" / "bin" / "python"
    perc_py.write_text(
        f"#!/usr/bin/env bash\n"
        f"echo $$ > {str(perc_pid_file)!r}\n"
        f"printf 'ARGS=%s\\n' \"$*\" > {str(perc_log)!r}\n"
        f"exec sleep 60\n"
    )
    perc_py.chmod(0o755)

    env = {k: v for k, v in os.environ.items() if k != "PERCEPTION_DEVICE"}
    env["BEV"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "2,3"
    proc = subprocess.Popen(
        ["bash", str(fake_repo / "scripts" / "run_perception_server.sh")],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        deadline = time.monotonic() + 5.0
        while (not bev_pid_file.exists() or not perc_pid_file.exists()) and time.monotonic() < deadline:
            assert proc.poll() is None, f"script exited early: {proc.stderr.read()}"
            time.sleep(0.05)
        assert bev_pid_file.exists() and perc_pid_file.exists()
        bev_info = bev_log.read_text()
        assert "CUDA=2,3" in bev_info, f"CUDA_VISIBLE_DEVICES was clobbered: {bev_info}"
        assert "--device cuda:0" in bev_info, f"missing --device cuda:0: {bev_info}"

        bev_pid = int(bev_pid_file.read_text().strip())
        perc_pid = int(perc_pid_file.read_text().strip())
        proc.send_signal(signal.SIGTERM)
        proc.wait(timeout=5)
        time.sleep(0.2)
        for pid in (bev_pid, perc_pid):
            alive = True
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                alive = False
            assert not alive, f"child process {pid} survived SIGTERM!"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_setup_fail2drive_refuses_rm_rf_without_marker(tmp_path):
    """P0-13: non-empty F2D_CARLA_ROOT without .f2d_extracting must abort without deleting files."""
    target = tmp_path / "my_existing_carla"
    target.mkdir()
    precious = target / "keep_me.txt"
    precious.write_text("important data")

    env = {**os.environ, "F2D_CARLA_ROOT": str(target), "F2D_STAGE_DIR": str(tmp_path / "stage")}
    p = subprocess.run(["bash", str(REPO / "scripts/setup_fail2drive.sh")], env=env, capture_output=True, text=True)
    assert p.returncode != 0
    assert "refusing to delete unknown contents" in p.stderr
    assert precious.exists() and precious.read_text() == "important data"


def test_clean_carla_rejects_non_numeric_port_and_anchors_patterns():
    p = subprocess.run(["bash", str(REPO / "scripts/clean_carla.sh"), "2000;evil"], capture_output=True, text=True)
    assert p.returncode == 2
    text = (REPO / "scripts/clean_carla.sh").read_text()
    assert "carla-rpc-port=${1}([[:space:]]|$)" in text
    assert "CarlaUE4-Linux-Shipping" in text
