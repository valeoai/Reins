"""Unit tests for token-efficiency levers (REINS_TOKOPT) on map-first sessions."""

import json
from pathlib import Path

import pytest

import reins.mcp_server as mcp
from reins import adapters as agents, prompt, run, tokopt
from reins.map_lib import textmap


def test_tokopt_presets_and_parsing():
    off = tokopt.parse({})
    assert not off.active
    assert not any([off.codex_yield, off.compact_docs, off.delta_save, off.lean_probe,
                    off.attach, off.draft_fastpath, off.compact_map, off.selective_cams, off.adaptive_bursts])
    assert off.autocompact_limit == 0

    a = tokopt.parse({"REINS_TOKOPT": "A"})
    assert a.codex_yield and a.compact_docs and a.delta_save and a.lean_probe
    assert not a.attach and not a.draft_fastpath and not a.compact_map and a.autocompact_limit == 0

    b = tokopt.parse({"REINS_TOKOPT": "B"})
    assert b.codex_yield and b.compact_docs and b.delta_save and b.lean_probe
    assert b.attach and b.draft_fastpath and b.compact_map
    assert b.autocompact_limit == 0 and not b.selective_cams and not b.adaptive_bursts

    c = tokopt.parse({"REINS_TOKOPT": "C"})
    assert c.attach and c.draft_fastpath and c.compact_map and c.autocompact_limit == tokopt.DEFAULT_AUTOCOMPACT_TOKENS

    c2 = tokopt.parse({"REINS_TOKOPT": "C", "REINS_AUTOCOMPACT": "100000"})
    assert c2.autocompact_limit == 100000

    c3 = tokopt.parse({"REINS_TOKOPT": "B,autocompact=95000"})
    assert c3.attach and c3.autocompact_limit == 95000

    d1 = tokopt.parse({"REINS_TOKOPT": "D1"})
    assert d1.attach and d1.selective_cams and not d1.adaptive_bursts

    d2 = tokopt.parse({"REINS_TOKOPT": "D2"})
    assert d2.attach and d2.adaptive_bursts and not d2.selective_cams

    for bad in ("Z", "codex_yield,bogus", "autocompact=0", "autocompact=abc", "foo=1"):
        with pytest.raises(ValueError):
            tokopt.parse({"REINS_TOKOPT": bad})


def test_codex_prepare_writes_yield_and_autocompact_only_when_enabled(tmp_path, monkeypatch):
    a = agents.get("codex")
    monkeypatch.delenv("REINS_TOKOPT", raising=False)
    monkeypatch.delenv("REINS_AUTOCOMPACT", raising=False)
    a.prepare(tmp_path, tmp_path / "work", ["-m", "reins.mcp_server"], mcp.TOOLS)
    cfg = (tmp_path / ".codex/config.toml").read_text()
    assert "default_exec_yield_time_ms" not in cfg
    assert "model_auto_compact_token_limit" not in cfg

    monkeypatch.setenv("REINS_TOKOPT", "A")
    a.prepare(tmp_path, tmp_path / "work", ["-m", "reins.mcp_server"], mcp.TOOLS)
    cfg = (tmp_path / ".codex/config.toml").read_text()
    assert "[features.code_mode]" in cfg and "default_exec_yield_time_ms = 180000" in cfg
    assert "model_auto_compact_token_limit" not in cfg
    assert 'REINS_TOKOPT = "A"' in cfg

    monkeypatch.setenv("REINS_TOKOPT", "C")
    monkeypatch.setenv("REINS_AUTOCOMPACT", "90000")
    a.prepare(tmp_path, tmp_path / "work", ["-m", "reins.mcp_server"], mcp.TOOLS)
    cfg = (tmp_path / ".codex/config.toml").read_text()
    assert "model_auto_compact_token_limit = 90000" in cfg
    assert "default_exec_yield_time_ms = 180000" in cfg


def test_compact_docs_and_prompt_leave_paper_configs_untouched(tmp_path):
    codex_agent = agents.get("codex")
    claude_agent = agents.get("claude")
    feats = dict(stop_zones=True, tfv6=True, tracks=True, lidar=False)

    # Paper config (map_first=None) must be identical even if tokopt passed
    paper_base = prompt.build(codex_agent, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True)
    paper_with_tok = prompt.build(codex_agent, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True,
                                  tokopt=tokopt.parse({"REINS_TOKOPT": "B"}))
    assert paper_base == paper_with_tok
    assert "@exec" not in paper_base and "map_first_guide" not in paper_base

    # Baseline map-first (no tokopt) unchanged
    mf_base = prompt.build(codex_agent, "Bench2Drive", "sensors", "", map_first=feats)
    assert "driving_loop" in mf_base and "map_first_guide" not in mf_base

    # Preset A: compact docs + codex yield
    mf_a = prompt.build(codex_agent, "Bench2Drive", "sensors", "", map_first=feats,
                        tokopt=tokopt.parse({"REINS_TOKOPT": "A"}))
    assert "map_first_guide" in mf_a and "lib/README.md" in mf_a
    assert '// @exec: {"yield_time_ms": 180000}' in mf_a
    assert 'map: "draft"' not in mf_a and "attach: true" not in mf_a
    # Claude does not get Codex @exec yield line
    mf_a_claude = prompt.build(claude_agent, "Bench2Drive", "sensors", "", map_first=feats,
                               tokopt=tokopt.parse({"REINS_TOKOPT": "A"}))
    assert "@exec" not in mf_a_claude

    # Preset B: adds attach + draft fastpath
    mf_b = prompt.build(codex_agent, "Bench2Drive", "sensors", "", map_first=feats,
                        tokopt=tokopt.parse({"REINS_TOKOPT": "B"}))
    assert "attach: true" in mf_b and 'map: "draft"' in mf_b

    # Compact docs size stays well under Codex's 10K truncation cap
    guide = mcp.DOCS["map_first_guide"].read_text()
    assert len(guide) < 8500
    assert "Q1" in guide and "Q5" in guide and "OFF THE ROUTE" in guide and "Emergency" in guide

    lib = tmp_path / "lib"
    run.install_map_library(lib, stop_zones=True, tfv6=True, tracks=True, lidar=False, compact_docs=True)
    readme = (lib / "README.md").read_text()
    assert "<!--" not in readme and "LiDAR" not in readme
    assert len(readme) < 8000
    assert "crossing" in readme and "STOP ZONES" in readme and "YOUR LIGHT" in readme


def test_attach_in_mcp_server(tmp_path, monkeypatch):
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
    assert "attach" not in sent[-1]
    assert out[1]["text"] == "MAP step=40 DRAFT"
    images = [b for b in out if b["type"] == "image"]
    assert len(images) == 4
    assert [b["text"] for b in out if b.get("text", "").endswith(":")] == ["CAM_FRONT:", "CAM_BACK:", "TFV6_1:", "TFV6_3:"]

    out2 = d.call("probe", {"command": "hold", "arguments": {"attach": ["CAM_FRONT_full", "../../secret", "LIDAR"]}})
    assert sum(b["type"] == "image" for b in out2) == 1
    assert "not in this reply: ../../secret, LIDAR" in out2[-1]["text"]


def _sample_map_data(compact=False, save_delta=False):
    m = {
        "step": 40,
        "speed_mps": 6.2,
        "ego": textmap.EGO,
        "format": "lanes",
        "route": [[10, 0], [20, 0.2]],
        "next_command": {"command": "LANEFOLLOW", "distance_m": 40.0},
        "lane": {"width": 3.5, "path": [[-10.0, 0.0], [40.0, 0.0]], "end": "range",
                 "left_lanes": [{"direction": "oncoming"}], "right_lanes": []},
        "objects": [
            {"id": "V1", "cls": "vehicle", "fwd": 15.0, "left": 0.0, "length_m": 4.6, "width_m": 2.0,
             "yaw_rel_deg": 0.0, "speed_mps": 7.4, "by": "both",
             "track": {"n": 1, "known": True, "age_s": 2.5, "still_s": 0.0, "flow": False}},
            {"id": "T1", "cls": "traffic_light", "fwd": 8.0, "left": 0.0, "length_m": 1.0, "width_m": 2.0,
             "yaw_rel_deg": 0.0, "speed_mps": None, "by": "TransFuser"},
        ],
        "lights": [{"state": "red", "fwd": 8.0, "left": 0.0}],
        "stop_zones": [],
        "cuts": [],
        "grid": None,
        "doubts": ["V1: test doubt"],
        "errors": [],
        "notes": [],
        "edits": [],
    }
    if compact:
        m["compact"] = True
    if save_delta:
        m["save_delta"] = True
    return m


def test_delta_save_writes_full_file_and_prints_compact_and_alerts(tmp_path, monkeypatch):
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(tmp_path))
    m = textmap.TextMap(_sample_map_data(compact=False, save_delta=True))
    out = m.save(checked="CAM_FRONT, CAM_BACK: V1 confirmed")
    saved = (tmp_path / "map_00040.txt").read_text()
    assert "ROAD:" in saved and "OBJECTS" in saved and "LANES" in saved and "CHECKED: CAM_FRONT" in saved
    assert "OBJECTS" not in out and "LANES" not in out
    assert "MAP step=40 REFINED" in out and "EDITS: none, the draft stands" in out
    assert f"refined map saved: map={tmp_path / 'map_00040.txt'}" in out

    # light_doubt alert MUST still appear in delta output if red dropped without head=
    m2 = textmap.TextMap(_sample_map_data(compact=False, save_delta=True))
    m2.light("green", 18.0, 0.0)
    out2 = m2.save(checked="CAM_FRONT: looks green")
    assert "!! YOUR LIGHT:" in out2

    # m.lanes() edit includes updated ROAD/LANES in delta output
    m3 = textmap.TextMap(_sample_map_data(compact=False, save_delta=True))
    m3.lanes(centre=0.3, width=3.5, left=["oncoming"], right=[])
    out3 = m3.save(checked="CAM_FRONT: lane shifted")
    assert "ROAD:" in out3 and "LANES" in out3


def test_compact_map_rendering_is_smaller_and_lossless():
    full_txt = "\n".join(textmap.render(_sample_map_data(compact=False)))
    comp_txt = "\n".join(textmap.render(_sample_map_data(compact=True)))
    assert len(comp_txt) < len(full_txt)
    assert "V1" in comp_txt and "7.4m/s(2.5s)" in comp_txt
    assert "YOUR LIGHT" in comp_txt and "RED" in comp_txt
    assert "not a signal head, and not on the image: TransFuser marks here" not in comp_txt


def test_alpasim_compact_light_and_relay_draft_fastpath(tmp_path):
    from reins.hpc_relay import RelayMapLayer
    d = _sample_map_data(compact=True)
    d["alpasim"] = True
    d["objects"] = [o for o in d["objects"] if o["cls"] != "traffic_light"]
    d["lights"] = [{"state": "red", "fwd": 25.0, "left": -1.0, "up": 5.0, "bearing_deg": -2.0,
                    "source": "lights", "cam": "CAM_TELE", "state_conf": 0.92, "lamp_px": 18}]
    txt = "\n".join(textmap.render(d))
    assert "CAM_TELE" in txt and "TFv6 stop line" not in txt

    lib = tmp_path / "lib"
    run.install_map_library(lib, stop_zones=False, tfv6=False, tracks=False, lidar=False, flexfuser=True, compact_docs=True)
    assert "FlexFuser" in (lib / "README.md").read_text()

    class _FakeBuilder:
        zone_lines = []
        def tick(self, *a, **kw): pass
        def build(self, frame_dir, step, *a, **kw):
            (frame_dir / "map.json").write_text(json.dumps(d))
            return textmap.render(d)

    fdir = tmp_path / "frames" / "frame_00040"
    fdir.mkdir(parents=True)
    layer = RelayMapLayer(_FakeBuilder(), tmp_path, tmp_path / "code", gate=True, tok=tokopt.parse({"REINS_TOKOPT": "B"}))
    reply = {"ok": True, "frames_dir": str(fdir), "observe": {"step": 40, "sim_time": 2.0, "legend": "L"}}
    layer.after_ask({"cmd": "percept"}, reply)
    assert "legend" in reply["observe"]
    assert layer.before_ask({"cmd": "apply_plan", "map": "draft"}) is not None  # missing checked
    assert layer.before_ask({"cmd": "apply_plan", "map": "draft", "checked": "CAM_FRONT: clear"}) is None
    layer.after_ask({"cmd": "apply_plan"}, {"ok": True, "frames_dir": str(fdir), "observe": {"step": 40, "sim_time": 2.0, "legend": "L"}})
    assert "legend" not in reply["observe"] or (tmp_path / "maps" / "step_00040.txt").is_file()
    assert "CHECKED: CAM_FRONT: clear" in (tmp_path / "maps" / "step_00040.txt").read_text()


def test_tokopt_preset_e_and_max_context_parsing():
    e = tokopt.parse({"REINS_TOKOPT": "E"})
    assert e.active and e.max_context_tokens == tokopt.DEFAULT_MAX_CONTEXT_TOKENS and e.direct_read
    assert e.compact_docs and e.draft_fastpath and e.compact_map
    custom = tokopt.parse({"REINS_TOKOPT": "B,max_context=75000,direct_read"})
    assert custom.max_context_tokens == 75_000 and custom.direct_read
    env_only = tokopt.parse({"REINS_MAX_CONTEXT": "60000"})
    assert env_only.active and env_only.max_context_tokens == 60_000


def test_gemini_allowlist_direct_read_and_hook_isolation(tmp_path):
    import subprocess, sys
    from reins import adapters as agents, mcp_server

    session = tmp_path / "session"
    frames = session / "frames" / "frame_00000"
    frames.mkdir(parents=True)
    code = tmp_path / "code"
    code.mkdir()
    returned_jpg = frames / "CAM_FRONT.jpg"
    unreturned_jpg = frames / "UNRETURNED.jpg"
    returned_jpg.write_bytes(b"jpg")
    unreturned_jpg.write_bytes(b"jpg")
    code_png = code / "overlay.png"
    code_py = code / "refine.py"
    code_png.write_bytes(b"png")
    code_py.write_text("print(1)\n")
    secret = session / "session.json"
    secret.write_text('{"secret": 1}')

    allowlist = tmp_path / "image_allowlist.txt"
    dt = mcp_server.DriverTools(session, "127.0.0.1:1", code, image_allowlist=allowlist)
    dt.remember({"frames_dir": str(frames), "files": ["CAM_FRONT.jpg"]})

    home = tmp_path / "home"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    g = agents.get("gemini")
    argv = mcp_server.command(session, "127.0.0.1:1", code, image_allowlist=allowlist)
    g.prepare(home, work, argv, mcp_server.TOOLS_WITH_MISSION_LOG)

    hook = home / "pre_tool_hook.py"
    checks = [
        (str(returned_jpg), "allow"),
        (str(code_png), "allow"),
        (str(unreturned_jpg), "deny"),
        (str(code_py), "deny"),
        (str(secret), "deny"),
    ]
    for path, expected in checks:
        p = subprocess.run(
            [sys.executable, str(hook)],
            input=json.dumps({"toolCall": {"name": "read_file", "args": {"Path": path}}}),
            capture_output=True, text=True, check=True,
        )
        assert json.loads(p.stdout)["decision"] == expected, f"{path}: expected {expected}"

    # Verify Gemini adapter events() agrees with hook on every case
    for path, expected in checks:
        ev = list(g.events({"event": "step_update", "step_update": {
            "step_type": "tool", "state": "DONE", "tool_name": "read_file",
            "tool_info": {"parameters": {"Path": path}},
        }}))[0]
        assert ev.allowed_extra is (expected == "allow"), f"events() mismatch for {path}"

    # Verify usage() and context_tokens() for all 3 adapters
    assert g.context_tokens({"event": "step_update", "step_update": {
        "step_type": "agent_response", "state": "DONE",
        "usage": {"input_tokens": 5000, "cache_read_tokens": 80000},
    }}) == 85000
    assert g.usage({"event": "result", "result": {"usage": {"input_tokens": 5000, "output_tokens": 200}}}) == {
        "input_tokens": 5000, "output_tokens": 200
    }
    cl = agents.get("claude")
    assert cl.context_tokens({"type": "assistant", "message": {"usage": {"input_tokens": 100, "cache_read_input_tokens": 900}}}) == 1000
    cx = agents.get("codex")
    assert cx.context_tokens({"type": "turn.completed", "usage": {"input_tokens": 42000, "cached_input_tokens": 40000}}) == 42000


def test_mcp_max_context_mission_log_and_chunked_prompt(tmp_path):
    from reins import adapters as agents, mcp_server, prompt as prompt_mod
    from reins.fake_probe import FakeProbe

    fake = FakeProbe()
    try:
        session = tmp_path / "session"
        (session / "frames").mkdir(parents=True)
        code = tmp_path / "code"
        code.mkdir()
        ctx_file = tmp_path / "ctx.txt"
        ctx_file.write_text("95000")
        step_state = tmp_path / "step_state.json"

        dt = mcp_server.DriverTools(
            session, fake.addr, code,
            mission_log=True, max_context=90_000, context_file=ctx_file, step_state=step_state,
        )
        tool_names = {t["name"] for t in dt.tools()}
        assert "write_mission_log" in tool_names

        # Oversized mission log rejected; valid mission log written
        with pytest.raises(ValueError):
            dt.call("write_mission_log", {"content": "x" * (mcp_server.MAX_MISSION_LOG_BYTES + 1)})
        res = dt.call("write_mission_log", {"content": "## Maneuver\nCruising straight.\n"})
        assert "saved" in res[0]["text"]
        assert (code / "mission_log.md").read_text().startswith("## Maneuver")

        # Prompt builders format direct_read & draft map cleanly
        g = agents.get("gemini")
        e = tokopt.parse({"REINS_TOKOPT": "E"})
        feats = {"stop_zones": True, "tfv6": True, "flexfuser": False, "tracks": True, "lidar": False}
        p1 = prompt_mod.build_map_stateless_prefix(g, "Bench2Drive", "sensors", map_first=feats, tokopt=e, max_context=90_000)
        p2 = prompt_mod.build_map_continuation_prefix(g, "Bench2Drive", "sensors", map_first=feats, tokopt=e, max_context=90_000)
        assert "DIRECTLY with `read_file`" in p1 and "attach: true" not in p1.split("do NOT pass `attach: true`")[0]
        assert len(p2) < len(p1) or "continuing" in p2
        full, suffix = prompt_mod.build_map_stateless_tick(
            p2, 1,
            {"ok": True, "status": {"step": 120, "ticks_left": 3880}, "frames_dir": "/tmp/f", "files": ["CAM_FRONT.jpg"], "map": ["MAP step=120 DRAFT", "ROAD: lane 1"]},
            "## Maneuver\nStraight", [], ["refine.py"], code_dir=str(code),
        )
        assert "MAP step=120 DRAFT" in suffix and '"map"' not in suffix
    finally:
        fake.close()
