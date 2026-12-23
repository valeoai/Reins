"""Offline tests for tools/summarize_results.py, tools/split_routes.py, and tools/make_video.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))

import make_video  # noqa: E402
import split_routes  # noqa: E402
import summarize_results as sr  # noqa: E402


# --------------------------------------------------------------------------- summarize_results.py
def _b2d_session(tmp_path: Path, name: str, *, record=None, benchmark="bench2drive", access="sensors",
                 result_raw=None, commands_lines=None):
    d = tmp_path / name
    d.mkdir()
    (d / "session.json").write_text(json.dumps({"benchmark": benchmark, "access": access}))
    if result_raw is not None:
        (d / "result.json").write_text(result_raw)
    elif record is not None:
        (d / "result.json").write_text(json.dumps({"_checkpoint": {"records": [record]}}))
    if commands_lines is not None:
        (d / "commands.jsonl").write_text("\n".join(commands_lines) + "\n")
    return d


def _rec(status="Completed", ds=80.0, rc=100.0, pen=0.8):
    return {
        "route_id": "RouteScenario_1_rep0",
        "town_name": "Town03",
        "scenario_name": "ParkingExit",
        "status": status,
        "scores": {"score_composed": ds, "score_route": rc, "score_penalty": pen},
        "infractions": {},
        "meta": {"duration_game": 25.0},
    }


def test_summarize_started_does_not_pollute_is_mean(tmp_path, capsys):
    s_ok = _b2d_session(tmp_path, "s_ok", record=_rec(status="Completed", ds=80.0, rc=100.0, pen=0.8))
    # CARLA initializes Started records with score_penalty=0.0; must set IS=None so mean IS stays 0.8.
    s_st = _b2d_session(tmp_path, "s_started", record=_rec(status="Started", ds=0.0, rc=0.0, pen=0.0))
    rc = sr.main(["--json", str(s_ok), str(s_st)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    rows = {r["session"]: r for r in out["routes"]}
    assert rows["s_started"]["DS"] == 0.0 and rows["s_started"]["RC"] == 0.0 and rows["s_started"]["IS"] is None
    mean = out["mean_by_benchmark_access"]["bench2drive/sensors"]
    assert mean["n"] == 2
    assert mean["DS"] == 40.0
    assert mean["IS"] == 0.8


@pytest.mark.parametrize("bad_status", [
    "Failed - Agent couldn't be set up",
    "Failed - Agent's sensors were invalid",
])
def test_summarize_excludes_setup_and_invalid_sensor_failures(tmp_path, capsys, bad_status):
    s_ok = _b2d_session(tmp_path, "s_ok", record=_rec(status="Completed", ds=90.0, rc=100.0, pen=0.9))
    s_bad = _b2d_session(tmp_path, "s_bad", record=_rec(status=bad_status, ds=0.0, rc=0.0, pen=1.0))
    rc = sr.main([str(s_ok), str(s_bad)])
    assert rc == 0
    text = capsys.readouterr().out
    assert "mean over 1 route(s):** DS 90.0" in text
    assert "1 excluded" in text
    assert "Excluded from means:" in text


def test_summarize_refuses_alpasim_sessions(tmp_path, capsys):
    s = _b2d_session(tmp_path, "alpa", benchmark="alpasim", result_raw=json.dumps({"benchmark": "alpasim", "status": "completed"}))
    rc = sr.main([str(s)])
    assert rc == 1
    err = capsys.readouterr().err
    assert "alpasim_cost.py" in err


def test_summarize_survives_truncated_json_and_bad_scores(tmp_path, capsys):
    s_trunc = _b2d_session(
        tmp_path, "s_trunc",
        result_raw='{"_checkpoint": {"records": [',  # truncated by kill -9
        commands_lines=[
            json.dumps({"cmd": "status", "t_wall": 100.0}),
            '{"cmd": "apply_plan", "t_wall": 105.0, "advancing": true}',
            '{"cmd": "apply_plan", "t_wall": ',  # truncated trailing JSONL line
        ],
    )
    s_none = _b2d_session(tmp_path, "s_none", record=_rec(status="Completed", ds=None, rc=50.0, pen=1.0))
    s_bool = _b2d_session(tmp_path, "s_bool", record=_rec(status="Completed", ds=True, rc=50.0, pen=1.0))
    rc = sr.main(["--json", str(s_trunc), str(s_none), str(s_bool)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    rows = {r["session"]: r for r in out["routes"]}
    assert rows["s_trunc"]["status"] == "no result"
    assert rows["s_trunc"]["commands"] == 2
    assert rows["s_trunc"]["wall_s"] == 5.0
    assert rows["s_none"]["excluded"] is True
    assert rows["s_bool"]["excluded"] is True


def test_summarize_handles_null_min_speed_and_non_finite_duration_game(tmp_path, capsys):
    rec_nan = _rec(status="Completed", ds=80.0, rc=100.0, pen=0.8)
    rec_nan["infractions"] = {"min_speed_infractions": None}
    rec_nan["meta"] = {"duration_game": float("nan")}
    rec_inf = _rec(status="Completed", ds=90.0, rc=100.0, pen=0.9)
    rec_inf["meta"] = {"duration_game": float("inf")}

    s_nan = _b2d_session(tmp_path, "s_nan", record=rec_nan)
    s_inf = _b2d_session(tmp_path, "s_inf", record=rec_inf)
    rc = sr.main(["--json", str(s_nan), str(s_inf)])
    assert rc == 0
    raw = capsys.readouterr().out
    assert "NaN" not in raw and "Infinity" not in raw

    def reject_const(tok):
        raise AssertionError(f"non-RFC-8259 JSON token: {tok}")

    out = json.loads(raw, parse_constant=reject_const)
    rows = {r["session"]: r for r in out["routes"]}
    assert rows["s_nan"]["min_speed_infractions"] == 0
    assert rows["s_nan"]["duration_game_s"] is None
    assert rows["s_inf"]["duration_game_s"] is None


# --------------------------------------------------------------------------- split_routes.py
def test_split_routes_list_missing_type_and_valid_split(tmp_path, capsys):
    xml = tmp_path / "routes.xml"
    xml.write_text(
        "<routes>"
        "<route id='10' town='Town01'><scenarios><scenario/><scenario type='HardBrake'/></scenarios></route>"
        "<route id='11' town='Town02'><scenarios/></route>"
        "</routes>"
    )
    assert split_routes.main([str(xml), "--list"]) == 0
    out = capsys.readouterr().out
    assert "10\tTown01\tHardBrake" in out
    assert "11\tTown02\t" in out

    out_dir = tmp_path / "out"
    assert split_routes.main([str(xml), str(out_dir)]) == 0
    assert (out_dir / "route_10.xml").is_file()
    assert (out_dir / "route_11.xml").is_file()


@pytest.mark.parametrize("bad_xml,expected_err", [
    ("<routes><route town='T'><scenarios/></route></routes>", "missing"),
    ("<routes><route id='../escape' town='T'/></routes>", "invalid route id"),
    ("<routes><route id='a/b' town='T'/></routes>", "invalid route id"),
    ("<routes><route id='5' town='T'/><route id='5' town='T'/></routes>", "duplicate route id"),
])
def test_split_routes_rejects_bad_and_duplicate_ids(tmp_path, capsys, bad_xml, expected_err):
    xml = tmp_path / "bad.xml"
    xml.write_text(bad_xml)
    rc = split_routes.main([str(xml), str(tmp_path / "out")])
    assert rc == 1
    assert expected_err in capsys.readouterr().err


# --------------------------------------------------------------------------- make_video.py
def test_make_video_handles_glob_metacharacters_and_numeric_order(tmp_path, monkeypatch):
    # Directory name containing glob metacharacters, spaces, quotes, and leading dash.
    sess = tmp_path / "-sess [test]*?'1'"
    cam = sess / "camera_log"
    cam.mkdir(parents=True)
    for step in (100000, 99999, 1):
        (cam / f"step_{step:05d}.jpg").write_bytes(b"\xff\xd8\xff")

    captured = {}

    def fake_run(cmd, check=False):
        captured["cmd"] = cmd
        i_idx = cmd.index("-i")
        list_file = Path(cmd[i_idx + 1])
        captured["list_text"] = list_file.read_text(encoding="utf-8")

    monkeypatch.setattr(make_video.shutil, "which", lambda name: "/usr/bin/ffmpeg")
    monkeypatch.setattr(make_video.subprocess, "run", fake_run)

    out_path = tmp_path / "nested" / "dir" / "drive.mp4"
    rc = make_video.main([str(sess), "--fps", "20", "--out", str(out_path)])
    assert rc == 0
    assert out_path.parent.is_dir()
    # Must use concat demuxer (no unescaped glob), with absolute paths never starting with '-'.
    assert "-pattern_type" not in captured["cmd"]
    assert "-f" in captured["cmd"] and "concat" in captured["cmd"]
    assert captured["cmd"][-1].startswith("/")
    # Frames must be ordered numerically: step_00001, step_99999, step_100000.
    file_lines = [line for line in captured["list_text"].splitlines() if line.startswith("file ")]
    assert "step_00001.jpg" in file_lines[0]
    assert "step_99999.jpg" in file_lines[1]
    assert "step_100000.jpg" in file_lines[2]
    assert "'\\''1'\\''" in file_lines[0]


@pytest.mark.parametrize("bad_fps", ["0", "-5", "nan", "inf"])
def test_make_video_rejects_invalid_fps(tmp_path, capsys, bad_fps):
    rc = make_video.main([str(tmp_path), "--fps", bad_fps])
    assert rc == 1
    assert "--fps" in capsys.readouterr().err
