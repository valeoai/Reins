"""reins run --benchmark alpasim: the session it launches, the library and the prompt it gives. No AlpaSim needed."""

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from reins import adapters, prompt, run

REPO = Path(__file__).resolve().parents[1]
BODY = {"front_m": 2.41, "rear_m": 2.41, "half_width_m": 0.98}


def test_the_alpasim_library_has_flexfuser_in_place_of_transfuser(tmp_path):
    lib = tmp_path / "lib"
    shutil.copytree(run.LIBRARY, lib, ignore=shutil.ignore_patterns("__pycache__"))
    run.install_alpasim_library(lib)
    assert "FlexFuser" in (lib / "scene.py").read_text().split('"""')[1]
    assert (lib / "lights.py").is_file() and (lib / "objects.py").is_file()
    readme = (lib / "README.md").read_text()
    assert "## scene: FlexFuser" in readme and "## lights:" in readme
    assert "TransFuser v6 perception" not in readme and "## objects:" in readme


def test_the_alpasim_prompt():
    agent = adapters.get("claude")
    text = prompt.build(agent, "AlpaSim", "sensors", "127.0.0.1:8795", True, True, alpasim_body=BODY)
    assert "NOT in CARLA" in text and "2.41 m ahead" in text and "0.98 m to each" in text
    assert "FlexFuser perception" in text and "TransFuser" not in text
    carla = prompt.build(agent, "Bench2Drive", "sensors", "127.0.0.1:8795", True, True)
    assert "TransFuser v6" in carla and "AlpaSim" not in carla


def test_alpasim_is_the_sensors_track_only(tmp_path):
    with pytest.raises(SystemExit, match="sensors track only"):
        run.main(["clipgt-1", "--agent", "none", "--config", "gt", "--benchmark", "alpasim", "--session", str(tmp_path / "s")])


@pytest.mark.parametrize("benchmark, flex, ok", [("alpasim", True, True), ("alpasim", False, False),
                                                  ("bench2drive", True, False), ("bench2drive", False, True)])
def test_bev_needs_the_scene_service_of_its_benchmark(tmp_path, monkeypatch, benchmark, flex, ok):
    started = []

    def popen(cmd, **kw):
        started.append((cmd, kw["env"]))
        raise RuntimeError("stop here")

    monkeypatch.setattr(run, "healthy", lambda addr: True)
    monkeypatch.setattr(run, "has_scene", lambda addr: True)
    monkeypatch.setattr(run, "is_flexfuser", lambda addr: flex)
    monkeypatch.setattr(run.subprocess, "Popen", popen)
    argv = ["clipgt-1" if benchmark == "alpasim" else "2091", "--agent", "none", "--config", "bev", "--benchmark", benchmark,
            "--session", str(tmp_path / "s")]
    if not ok:
        with pytest.raises(SystemExit, match="scene service"):
            run.main(argv)
        return
    with pytest.raises(RuntimeError, match="stop here"):
        run.main(argv)
    cmd, env = started[0]
    script = "run_session_alpasim.sh" if benchmark == "alpasim" else "run_session.sh"
    assert Path(cmd[1]).name == script
    assert (env["FLEXFUSER"], env["TFV6_CAMERAS"]) == (("1", "0") if benchmark == "alpasim" else ("0", "1"))


def test_the_session_hosts_the_daemon_of_this_repository():
    """alpasim_session subclasses reins.agent.ProbeAgent on stub CARLA modules: the hooks it overrides must exist."""
    code = ("from reins import alpasim_session as al\n"
            "al.install_stubs()\n"
            "A = al.make_agent_class()\n"
            "from reins.agent import ProbeAgent\n"
            "assert A.__mro__[1] is ProbeAgent\n"
            "own = [k for k, v in vars(A).items() if callable(v) and k.startswith('_') and not k.startswith('__')]\n"
            "missing = [k for k in own if not hasattr(ProbeAgent, k)]\n"
            "assert not missing, missing\n"
            "print(len(own))\n")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=REPO)
    assert p.returncode == 0, p.stderr
    assert int(p.stdout) >= 6


def test_run_session_alpasim_script_env_preservation_and_session_json(tmp_path):
    import json
    import os

    script = REPO / "scripts" / "run_session_alpasim.sh"
    garage = tmp_path / "garage"
    garage.mkdir()
    session = tmp_path / "session"

    # Missing env.sh must fail cleanly with a clear error
    env = {**os.environ, "ALPASIM_GARAGE": str(garage)}
    p = subprocess.run(["bash", str(script), "clipgt-1", str(session)], capture_output=True, text=True, env=env)
    assert p.returncode != 0 and "env.sh" in p.stderr

    # Fake env.sh that tries to clobber per-lane GPU/port vars and points `python` to a stub
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    probe_env = tmp_path / "captured_env.json"
    stub_py = bin_dir / "python"
    stub_py.write_text(
        f"#!/usr/bin/env python3\n"
        f"import json, os\n"
        f"open({str(probe_env)!r}, 'w').write(json.dumps({{\n"
        f"  'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES'),\n"
        f"  'GPU_RANK': os.environ.get('GPU_RANK'),\n"
        f"  'ALPASIM_GARAGE_PORTS': os.environ.get('ALPASIM_GARAGE_PORTS'),\n"
        f"  'PYTHONUNBUFFERED': os.environ.get('PYTHONUNBUFFERED'),\n"
        f"  'PROBE_TICK_BUDGET': os.environ.get('PROBE_TICK_BUDGET'),\n"
        f"}}))\n"
    )
    stub_py.chmod(0o755)
    (garage / "env.sh").write_text(
        f'export PATH="{bin_dir}:$PATH"\n'
        f'export CUDA_VISIBLE_DEVICES=99\n'
        f'export GPU_RANK=99\n'
        f'export ALPASIM_GARAGE_PORTS="clobbered"\n'
    )
    env.update(
        CUDA_VISIBLE_DEVICES="3",
        GPU_RANK="2",
        ALPASIM_GARAGE_PORTS="9001:9002",
        AGENT_MAX_TICKS="120",
    )
    p = subprocess.run(["bash", str(script), 'clipgt-"quoted"', str(session)], capture_output=True, text=True, env=env)
    assert p.returncode == 0, p.stderr
    meta = json.loads((session / "session.json").read_text())
    assert meta["route"] == 'clipgt-"quoted"' and meta["max_ticks"] == 120
    got = json.loads(probe_env.read_text())
    assert got == {
        "CUDA_VISIBLE_DEVICES": "3",
        "GPU_RANK": "2",
        "ALPASIM_GARAGE_PORTS": "9001:9002",
        "PYTHONUNBUFFERED": "1",
        "PROBE_TICK_BUDGET": "120",
    }
