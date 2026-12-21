"""Map-first and the Codex code mode in the shared runner: no simulator, no LLM."""

import os

import pytest

import reins.mcp_server as mcp
from reins import adapters as agents, prompt, run
from reins.adapters import codex


def test_map_settings_defaults_and_checks():
    s = run.map_settings({}, lidar=False)
    assert s == {"MAP_SOURCES": "tfv6,sam3", "MAP_FORMAT": "lanes", "MAP_GATE": "1", "MAP_STOP_ZONES": "1",
                 "MAP_TRACKS": "10", "MAP_LIDAR": "0"}
    assert run.map_settings({"MAP_SOURCES": "sam3"}, lidar=False)["MAP_TRACKS"] == "0"   # tracks follow TransFuser
    assert run.map_settings({}, lidar=True)["MAP_LIDAR"] == "1"
    with pytest.raises(ValueError):
        run.map_settings({"MAP_SOURCES": "sam3"}, lidar=True)                           # the LiDAR check needs TransFuser
    for bad in ({"MAP_SOURCES": "yolo"}, {"MAP_FORMAT": "grid"}, {"MAP_GATE": "yes"}, {"MAP_TRACKS": "-1"}):
        with pytest.raises(ValueError):
            run.map_settings(bad, lidar=False)


def test_map_library_has_no_model_and_only_this_sessions_sections(tmp_path):
    lib = tmp_path / "lib"
    run.install_map_library(lib, stop_zones=True, tfv6=True, tracks=False, lidar=False)
    assert sorted(p.name for p in lib.iterdir()) == ["README.md", "__init__.py", "camera.py", "lanes.py",
                                                     "textmap.py", "zoom.py"]
    readme = (lib / "README.md").read_text()
    assert "<!--" not in readme
    full = (run.REPO / "reins/map_lib/README.md").read_text()
    lidar_part = full[full.index("<!-- lidar -->\n") + 15:full.index("<!-- /lidar -->")]
    assert lidar_part.strip() and lidar_part not in readme
    assert "Ids are given afresh at every look" in readme            # no tracks: ids are not kept
    run.install_map_library(lib, stop_zones=True, tfv6=True, tracks=True, lidar=True)
    readme = (lib / "README.md").read_text()
    assert lidar_part in readme and "Ids are given afresh at every look" not in readme


def test_bev_library_is_the_papers():
    """road.py and ascii_bev.py serve the map-first daemon; the bev configuration's lib/ does not get them."""
    assert set(run.DAEMON_ONLY) <= {p.name for p in run.LIBRARY.iterdir()}
    assert not run.CONFIGS["map"]["library"] and run.CONFIGS["bev"]["library"]


def test_perception_service_is_hidden_from_the_drivers_scripts(tmp_path):
    import subprocess
    import sys
    (tmp_path / "frames").mkdir()
    code = tmp_path / "code"
    code.mkdir()
    (code / "cv.py").write_text("import cv2\nprint('cv2 ok')\n")
    out = subprocess.run([sys.executable, "-m", "reins.code_runner", str(code / "cv.py")], capture_output=True,
                         text=True, env=mcp.code_env(tmp_path / "frames", code, ""), cwd=run.REPO)
    if "cv2 ok" not in out.stdout:
        pytest.skip("OpenCV does not load in the confined runner here")
    (code / "cv.py").unlink()
    assert run.service_hidden(tmp_path, code, "127.0.0.1:8795")
    assert list(code.iterdir()) == []


def test_map_prompt_names_the_document_and_the_features():
    a = agents.get("codex")
    base = prompt.build(a, "Bench2Drive", "sensors", "", False, False, False)
    text = prompt.build(a, "Bench2Drive", "sensors", "", False, False, False,
                        map_first=dict(stop_zones=True, tfv6=True, tracks=True, lidar=False))
    assert text.startswith(base) and "map-first session (read map_first with carla.read)" in text
    assert "STOP ZONES" in text and "start_in" in text and "LiDAR scan" not in text
    assert "perception service at" not in text                       # the driver has no service
    text = prompt.build(a, "Bench2Drive", "sensors", "", False, False, False,
                        map_first=dict(stop_zones=False, tfv6=True, tracks=False, lidar=True))
    assert "STOP ZONES" not in text and "start_in" not in text and "LiDAR scan" in text
    assert mcp.DOCS["map_first"].is_file()


def test_map_reply_is_sent_as_text_and_refined_maps_are_readable(tmp_path, monkeypatch):
    (tmp_path / "frames").mkdir()
    code = tmp_path / "code"
    code.mkdir()
    (code / "map_00040.txt").write_text("MAP step=40 REFINED")
    d = mcp.DriverTools(tmp_path, "", code)
    assert d.call("read", {"path": "map_00040.txt"})[0]["text"] == "MAP step=40 REFINED"

    class Client:
        def __init__(self, addr):
            pass

        def call(self, command, **kw):
            return {"ok": True, "map": ["MAP step=40 DRAFT", "ROAD ..."]}

        def close(self):
            pass

    monkeypatch.setattr(mcp, "ProbeClient", Client)
    out = d.call("probe", {"command": "percept"})
    assert out[0]["text"] == '{"ok":true}' and out[1]["text"] == "MAP step=40 DRAFT\nROAD ..."


def test_attach_returns_the_replys_own_images_and_nothing_else(tmp_path, monkeypatch):
    frame = tmp_path / "frames" / "frame_00040"
    frame.mkdir(parents=True)
    for name in ("CAM_FRONT", "CAM_BACK", "TFV6_1", "TFV6_3", "CAM_FRONT_full"):
        (frame / f"{name}.jpg").write_bytes(name.encode())
    (tmp_path / "secret.jpg").write_bytes(b"private")
    (tmp_path / "code").mkdir()
    sent = []

    class Client:
        def __init__(self, addr):
            pass

        def call(self, command, **kw):
            sent.append(kw)
            return {"ok": True, "frames_dir": str(frame), "files": [p.name for p in frame.iterdir()],
                    "map": ["MAP step=40 DRAFT"]}

        def close(self):
            pass

    monkeypatch.setattr(mcp, "ProbeClient", Client)
    d = mcp.DriverTools(tmp_path, "", tmp_path / "code")
    out = d.call("probe", {"command": "apply_plan", "arguments": {"percept": True, "attach": True}})
    assert "attach" not in sent[-1]                                    # never reaches the daemon
    assert out[1]["text"] == "MAP step=40 DRAFT"
    images = [b for b in out if b["type"] == "image"]
    assert len(images) == 4 and [b["text"] for b in out if b.get("text", "").endswith(":")] == \
        ["CAM_FRONT:", "CAM_BACK:", "TFV6_1:", "TFV6_3:"]
    out = d.call("probe", {"command": "hold", "arguments": {"attach": ["CAM_FRONT_full", "../../secret", "LIDAR"]}})
    assert sum(b["type"] == "image" for b in out) == 1
    assert "not in this reply: ../../secret, LIDAR" in out[-1]["text"]


def test_codex_yield_line_only_for_codex_in_map_first():
    feats = dict(stop_zones=True, tfv6=True, tracks=True, lidar=False)
    codex_text = prompt.build(agents.get("codex"), "Bench2Drive", "sensors", "", map_first=feats)
    claude_text = prompt.build(agents.get("claude"), "Bench2Drive", "sensors", "", map_first=feats)
    assert '// @exec: {"yield_time_ms": 120000}' in codex_text and "@exec" not in claude_text
    assert "attach=true" in codex_text and "attach=true" in claude_text
    assert "@exec" not in prompt.build(agents.get("codex"), "Bench2Drive", "sensors", "127.0.0.1:8795", True, True)


def test_codex_code_mode_items_pass_and_other_tools_do_not():
    a = agents.get("codex")
    for tool in ("exec", "wait"):
        for kind in ("item.started", "item.completed"):
            assert list(a.events({"type": kind, "item": {"type": "tool_call", "tool": tool}})) == []
    for item in ({"type": "tool_call", "tool": "apply_patch"}, {"type": "file_change"}):
        assert [e.tool for e in a.events({"type": "item.completed", "item": item})] == [item["type"]]


def test_codex_path_reaches_node_outside_the_default_path(tmp_path, monkeypatch):
    """The npm launcher runs `#!/usr/bin/env node`; node outside the default PATH must be on Codex's PATH."""
    node_dir = tmp_path / "opt" / "node" / "bin"
    node_dir.mkdir(parents=True)
    monkeypatch.setattr(codex.shutil, "which", lambda name: str(node_dir / name) if name == "node" else None)
    parts = codex.codex_path("/opt/npm-global/bin/codex").split(os.pathsep)
    assert parts[:2] == ["/opt/npm-global/bin", str(node_dir)]
    assert set(os.defpath.split(os.pathsep)) - {""} <= set(parts) and len(parts) == len(set(parts))
