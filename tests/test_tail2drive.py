"""Tail2Drive benchmark integration tests. No CARLA or Tail2Drive checkout needed."""

from __future__ import annotations

import json
import sys
import tempfile
import types
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))

from reins import hpc_batch, hpc_mailbox, prompt, run, tail2drive_entry  # noqa: E402
import t2d_score  # noqa: E402


def _read_route_set(name: str) -> list[str]:
    out = []
    for line in (REPO / "benchmark/routes" / name).read_text().splitlines():
        entry = line.split("#", 1)[0].strip()
        if entry:
            out.append(entry)
    return out


def test_route_sets():
    full = _read_route_set("t2d_full.txt")
    smoke = _read_route_set("t2d_smoke.txt")
    assert len(full) == 75 and len(set(full)) == 75
    assert len(smoke) == 10 and len(set(smoke)) == 10
    assert smoke[0] == "busstop-0006"
    assert set(smoke) <= set(full)


def test_run_registers_tail2drive():
    assert run.LEADERBOARD["tail2drive"] == "Tail2Drive"
    assert hpc_mailbox.SESSION_SCRIPTS["tail2drive"].name == "run_session_tail2drive.sh"
    assert "CORNER_BLOCKED_S" in hpc_mailbox.PASSED_ON


def test_run_launches_tail2drive_script(monkeypatch=None):
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        started = []

        def popen(cmd, **kw):
            started.append((cmd, kw["env"]))
            raise RuntimeError("stop here")

        orig_popen = run.subprocess.Popen
        orig_healthy, orig_scene, orig_flex, orig_lidar = run.healthy, run.has_scene, run.is_flexfuser, run.lidar_used
        try:
            run.subprocess.Popen = popen
            run.healthy = lambda addr: True
            run.has_scene = lambda addr: True
            run.is_flexfuser = lambda addr: False
            run.lidar_used = lambda addr: False
            try:
                run.main(["busstop-0006", "--agent", "none", "--config", "bev",
                          "--benchmark", "tail2drive", "--session", str(tmp / "s")])
                raise AssertionError("expected RuntimeError")
            except RuntimeError as exc:
                assert str(exc) == "stop here"
        finally:
            run.subprocess.Popen = orig_popen
            run.healthy, run.has_scene, run.is_flexfuser, run.lidar_used = orig_healthy, orig_scene, orig_flex, orig_lidar

        cmd, env = started[0]
        assert Path(cmd[1]).name == "run_session_tail2drive.sh"
        assert cmd[2] == "busstop-0006"
        assert env["BENCHMARK"] == "tail2drive"
        assert env["ACCESS"] == "sensors"
        assert env["TFV6_CAMERAS"] == "1"
        assert env["FLEXFUSER"] == "0"


def test_tail2drive_prompt():
    from reins import adapters
    agent = adapters.get("claude")
    text = prompt.build(agent, "Tail2Drive", "sensors", "127.0.0.1:8795", True, True)
    assert "CARLA Tail2Drive benchmark" in text
    assert "TransFuser v6" in text
    assert "AlpaSim" not in text


def test_tail2drive_entry_patches_set_scenario():
    called = []

    class FakeAgent:
        def set_scenario(self, scenario):
            called.append(scenario)

    class FakeWrapper:
        def __init__(self, agent):
            self._agent = agent

    class FakeManager:
        def load_scenario(self, scenario, agent, rep):
            return "loaded"

    mod = types.SimpleNamespace(ScenarioManager=FakeManager)
    tail2drive_entry.patch_scenario_manager(mod)
    tail2drive_entry.patch_scenario_manager(mod)  # idempotent
    mgr = FakeManager()
    assert mgr.load_scenario("s1", FakeAgent(), 0) == "loaded"
    assert mgr.load_scenario("s2", FakeWrapper(FakeAgent()), 0) == "loaded"
    assert called == ["s1", "s2"]


def test_hpc_batch_completed_uses_scored_json():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        ok = tmp / "ok"
        ok.mkdir()
        (ok / "session.json").write_text(json.dumps({"benchmark": "tail2drive"}))
        (ok / "scored.json").write_text(json.dumps({"score": {"outcome": "ok", "adjusted_ds": 100.0}, "issue": None}))
        assert hpc_batch.completed(ok) is True

        bad = tmp / "bad"
        bad.mkdir()
        (bad / "session.json").write_text(json.dumps({"benchmark": "tail2drive"}))
        (bad / "scored.json").write_text(json.dumps({"score": None, "issue": "missing hazard onset"}))
        assert hpc_batch.completed(bad) is False

        pending = tmp / "pending"
        pending.mkdir()
        (pending / "session.json").write_text(json.dumps({"benchmark": "tail2drive"}))
        (pending / "result.json").write_text(json.dumps({"_checkpoint": {"records": [{"status": "Started"}]}}))
        assert hpc_batch.completed(pending) is False


def test_t2d_score_aggregates_and_separates_unscored():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        manifest = {
            "busstop-0006": {"town": "Town12", "category": "Anticipation and courtesy", "title": "Bus"},
            "flood-0001": {"town": "Town_C", "category": "Signals, closures and damaged roads", "title": "Flood"},
            "wheel-0001": {"town": "Town04", "category": "Objects falling from vehicles", "title": "Wheel"},
        }

        def make(name, route, scored_payload=None, benchmark="tail2drive"):
            d = tmp / name
            d.mkdir()
            (d / "session.json").write_text(json.dumps({"benchmark": benchmark, "access": "sensors", "route": route}))
            if scored_payload is not None:
                (d / "scored.json").write_text(json.dumps(scored_payload))
            return d

        s1 = make("s1", "busstop-0006", {"score": {"outcome": "ok", "adjusted_ds": 100.0, "completion": 100.0,
                                                   "carla_penalty": 1.0, "hazard_factor": 1.0}, "issue": None})
        s2 = make("s2", "flood-0001", {"score": {"outcome": "disobeyed", "adjusted_ds": 35.0, "completion": 50.0,
                                                 "carla_penalty": 1.0, "hazard_factor": 0.7}, "issue": None})
        s3 = make("s3", "wheel-0001", {"score": None, "issue": "crashed"})

        rows, summary = t2d_score.score_sessions([s1, s2, s3], manifest=manifest)
        assert len(rows) == 3
        assert summary["coverage"] == {
            "unique_scored": 2, "release_size": 75, "sessions_scored": 2, "sessions_unscored": 1,
        }
        ov = summary["overall"]
        assert ov["n"] == 2 and ov["unscored"] == 1
        assert ov["SR"] == 50.0
        assert ov["DS"] == 67.5
        assert ov["HM"] == round(2 * 67.5 * 50.0 / (67.5 + 50.0), 2)
        assert summary["outcomes"] == {"ok": 1, "hit": 0, "disobeyed": 1, "collided": 0, "unfinished": 0, "unscored": 1}
        assert summary["by_category"]["Anticipation and courtesy"]["SR"] == 100.0
        assert summary["by_category"]["Signals, closures and damaged roads"]["DS"] == 35.0
        assert summary["by_category"]["Objects falling from vehicles"]["n"] == 0

        s_wrong = make("wrong", "2091", benchmark="bench2drive")
        try:
            t2d_score.score_sessions([s_wrong], manifest=manifest)
            raise AssertionError("expected ValueError for non-tail2drive session")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok: {name}")
    print("ALL PASSED")
