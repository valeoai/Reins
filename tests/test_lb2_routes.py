"""CARLA Leaderboard 2.0 benchmarks (Longest6 v2 and Town13 Val): route sets and harness plumbing."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from reins import run as reins_run

REPO = Path(__file__).resolve().parents[1]
ROUTES = REPO / "benchmark" / "routes"
LEAD_ROUTES = REPO / "third_party/lead/data/benchmark_routes"


def read_set(name: str) -> list[str]:
    out = []
    for line in (ROUTES / name).read_text().splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            out.append(entry)
    return out


def test_longest6_and_town13_route_sets():
    l6 = read_set("longest6.txt")
    t13 = read_set("town13.txt")
    assert l6 == [f"{i:02d}" for i in range(36)]
    assert t13 == [str(i) for i in range(20)]
    if (LEAD_ROUTES / "longest6").is_dir():
        for r in l6:
            assert (LEAD_ROUTES / "longest6" / f"{r}.xml").is_file()
    if (LEAD_ROUTES / "Town13").is_dir():
        for r in t13:
            assert (LEAD_ROUTES / "Town13" / f"{r}.xml").is_file()


def test_reins_run_registers_lb2_benchmarks():
    assert "longest6" in reins_run.LEADERBOARD
    assert "town13" in reins_run.LEADERBOARD


def test_run_session_omits_gpu_rank_and_tick_cap_for_lb2():
    src = (REPO / "scripts" / "run_session.sh").read_text()
    assert 'case "$BENCHMARK" in bench2drive) PROBE_TICK_BUDGET=4000 ;; *) PROBE_TICK_BUDGET="" ;; esac' in src
    assert "bench2drive|fail2drive) GPU_RANK_ARGS=(--gpu-rank=" in src


@pytest.mark.parametrize("bench", ["longest6", "town13"])
def test_env_sh_switches_cleanly_to_lb2(bench):
    if not (REPO / "third_party/lead/3rd_party/leaderboard/leaderboard").is_dir():
        pytest.skip("third_party/lead not installed")
    cmd = (
        f'BENCHMARK=bench2drive source "{REPO}/scripts/env.sh" >/dev/null && '
        f'BENCHMARK={bench} source "{REPO}/scripts/env.sh" >/dev/null && '
        'printf "%s\\n%s\\n%s\\n" "$LEADERBOARD_ROOT" "$SCENARIO_RUNNER_ROOT" "$PYTHONPATH"'
    )
    out = subprocess.check_output(["bash", "-c", cmd], text=True)
    lb_root, sr_root, py_path = out.splitlines()[:3]
    assert lb_root.endswith("third_party/lead/3rd_party/leaderboard")
    assert sr_root.endswith("third_party/lead/3rd_party/scenario_runner")
    assert "third_party/Bench2Drive" not in py_path
    assert "third_party/fail2drive" not in py_path
