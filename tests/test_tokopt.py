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


def test_alpasim_compact_docs_prompt_cameras_and_direct_read(tmp_path, monkeypatch):
    g = agents.get("gemini")
    cx = agents.get("codex")
    ego = {"front_m": 2.41, "rear_m": 2.41, "half_width_m": 0.98}
    feats = {"stop_zones": False, "tfv6": False, "flexfuser": True, "tracks": False, "lidar": False}

    # Dedicated AlpaSim compact guide exists, is concise, and has zero CARLA-only leaks
    alpa_guide = mcp.DOCS["map_first_guide_alpasim"].read_text()
    assert len(alpa_guide) < 8500
    assert "AlpaSim" in alpa_guide and "FlexFuser" in alpa_guide and "lights_sheet.png" in alpa_guide
    assert "linear MPC" in alpa_guide and "4 m" in alpa_guide and "even" in alpa_guide
    assert "TFV6_1" not in alpa_guide and "4.9" not in alpa_guide and "60 s" not in alpa_guide

    # Preset E on Gemini + AlpaSim: Spawn #1 & Spawn #2+ prompts
    e = tokopt.parse({"REINS_TOKOPT": "E"})
    p1 = prompt.build_map_stateless_prefix(g, "AlpaSim", "sensors", alpasim_body=ego, map_first=feats, tokopt=e)
    p2 = prompt.build_map_continuation_prefix(g, "AlpaSim", "sensors", alpasim_body=ego, map_first=feats, tokopt=e)
    for p in (p1, p2):
        assert "CARLA AlpaSim" not in p
        assert "NOT in CARLA" in p and "FlexFuser" in p
        assert "CAM_FRONT_LEFT.jpg" in p and "CAM_FRONT_RIGHT.jpg" in p and "lights_sheet.png" in p
        assert "TFV6_1" not in p and "TFV6_3" not in p
        assert "2.41" in p and "0.98" in p
        assert "hunt band" not in p and "stop_at=Z1" not in p
        assert "DIRECTLY with `read_file`" in p
        # No contradiction from Gemini's default prompt_note
        assert "plus read_file on offloaded .system_generated/steps/ outputs" not in p
    assert "map_first_guide_alpasim" in p1

    # Preset B on Codex + AlpaSim uses AlpaSim attach camera list
    b = tokopt.parse({"REINS_TOKOPT": "B"})
    pb = prompt.build(cx, "AlpaSim", "sensors", alpasim_body=ego, map_first=feats, tokopt=b)
    assert "map_first_guide_alpasim" in pb and "NOT in CARLA" in pb
    assert "CAM_FRONT_LEFT" in pb and "lights_sheet.png" in pb and "TFV6_1" not in pb

    # Compact README on AlpaSim replaces TransFuser -> FlexFuser
    lib = tmp_path / "lib"
    run.install_map_library(lib, **feats, compact_docs=True)
    readme = (lib / "README.md").read_text()
    assert "(`both`/`FlexFuser`/`SAM3`/`you`)" in readme
    assert "TransFuser" not in readme

    # Compact textmap preserves lights_sheet notice and uses scene ego dims
    d = _sample_map_data(compact=True)
    d["alpasim"] = True
    d["ego"] = ego
    d["objects"] = [o for o in d["objects"] if o["cls"] != "traffic_light"]
    d["lights_sheet"] = "lights_sheet.png"
    d["lights"] = [{"state": "red", "fwd": 25.0, "left": -1.0, "up": 5.0, "bearing_deg": -2.0,
                    "source": "lights", "cam": "CAM_TELE", "state_conf": 0.92, "lamp_px": 18}]
    rendered = "\n".join(textmap.render(d))
    assert "lights_sheet.png" in rendered
    assert "ego -2.4..2.4" in rendered

    # mcp_server attach=true on AlpaSim attaches surround cams + lights_sheet.png with zero TFV6 errors
    frame = tmp_path / "frames" / "frame_00020"
    frame.mkdir(parents=True)
    for fname in ("CAM_FRONT.jpg", "CAM_FRONT_LEFT.jpg", "CAM_FRONT_RIGHT.jpg", "CAM_BACK.jpg", "lights_sheet.png"):
        (frame / fname).write_bytes(fname.encode())
    (tmp_path / "code").mkdir()
    allowlist = tmp_path / "image_allowlist.txt"

    class _AlpaClient:
        def __init__(self, addr): pass
        def call(self, command, **kw):
            return {"ok": True, "frames_dir": str(frame), "files": sorted(p.name for p in frame.iterdir()),
                    "map": ["MAP step=20 DRAFT"]}
        def close(self): pass

    monkeypatch.setattr(mcp, "ProbeClient", _AlpaClient)
    dt = mcp.DriverTools(tmp_path, "", tmp_path / "code", image_allowlist=allowlist)
    out = dt.call("probe", {"command": "percept", "arguments": {"attach": True}})
    labels = [blk["text"] for blk in out if blk.get("type") == "text" and blk.get("text", "").endswith(":")]
    assert labels == ["CAM_FRONT:", "CAM_FRONT_LEFT:", "CAM_FRONT_RIGHT:", "CAM_BACK:", "lights_sheet:"]
    assert not any("not in this reply" in blk.get("text", "") for blk in out if blk.get("type") == "text")
    # Allowlist also contains lights_sheet.png for Gemini direct_read
    al_lines = set(allowlist.read_text().splitlines())
    assert str((frame / "lights_sheet.png").resolve()) in al_lines
    assert str((frame / "CAM_FRONT_LEFT.jpg").resolve()) in al_lines


def test_relay_map_layer_reads_real_observe_ego_speed_and_alpasim_cost_gemini_multispawn(tmp_path):
    from reins.hpc_relay import RelayMapLayer
    import tools.alpasim_cost as alpasim_cost

    seen = {}

    class _SpyBuilder:
        zone_lines = []
        def tick(self, *a, **kw): pass
        def build(self, frame_dir, step, speed_mps, nav, t=0.0, route_nodes=()):
            seen.update(step=step, speed_mps=speed_mps, t=t)
            return [f"MAP step={step} DRAFT  v={speed_mps:.1f}m/s"]

    fdir = tmp_path / "frames" / "frame_00010"
    fdir.mkdir(parents=True)
    layer = RelayMapLayer(_SpyBuilder(), tmp_path, tmp_path / "code", gate=True, tok=tokopt.parse({"REINS_TOKOPT": "E"}))
    # Exact shape returned by real ProbeAgent._sensor_observe() + _status()
    reply = {
        "ok": True, "frames_dir": str(fdir), "files": ["CAM_FRONT.jpg"],
        "status": {"step": 10, "sim_time": 0.5, "speed_mps": 11.4},
        "observe": {"step": 10, "ego": {"speed_mps": 11.4, "accel_fwd_mps2": 0.1}, "nav": {"route_points_ego": []}, "legend": "L"},
    }
    layer.after_ask({"cmd": "percept"}, reply)
    assert seen["speed_mps"] == 11.4 and seen["t"] == 0.5

    # alpasim_cost sums multi-spawn Gemini results and reads agy 1.6+ cache_read_tokens
    parsed = alpasim_cost._parse_transcript([
        {"event": "result", "result": {"duration_ms": 10000, "usage": {"input_tokens": 3000, "cache_read_tokens": 40000, "output_tokens": 500}}},
        {"event": "result", "result": {"duration_ms": 12000, "usage": {"input_tokens": 2000, "cache_read_tokens": 30000, "output_tokens": 400}}},
    ])
    assert parsed["driver_s"] == 22
    assert parsed["tokens"] == {"input": 5000, "cache_read": 70000, "cache_write": 0, "output": 900}


def test_alpasim_general_improvements_corridor_cuts_and_apply_plan_validation(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from reins import map_builder, alpasim_session

    # 1. Continuation prompt explicitly names target_speed (never speed)
    gem = agents.get("gemini")
    ego = {"front_m": 2.4, "rear_m": 2.4, "half_width_m": 1.08}
    cont = prompt.build_map_continuation_prefix(
        gem, "AlpaSim", "sensors", alpasim_body=ego,
        map_first=dict(stop_zones=False, tfv6=False, tracks=False, lidar=False, flexfuser=True),
        tokopt=tokopt.parse({"REINS_TOKOPT": "B,direct_read,max_context=170000"}),
        max_context=170_000,
    )
    assert "target_speed" in cont and "never `speed`" in cont and "CAM_BACK" in cont

    # 2. flexfuser_cuts tracks a curving road past +-3 m when no straight centerline is under ego
    # Create a 64x64 BEV (ppm=1.0, fwd_min=0, left_min=-32) with a right-curving road from left=0 at f=0 to left=-12 at f=30
    lab = np.zeros((64, 64), dtype=np.int32)
    for f_idx in range(46):
        center_l = -0.4 * f_idx  # bends right to -18 m at f=45
        c_col = int(round(center_l + 32))
        lab[f_idx, max(0, c_col - 2):min(64, c_col + 3)] = 1  # class 1 = road
    s = {"labels": lab, "classes": ["background", "road", "walkway", "centerline"],
         "px_per_m": 1.0, "fwd_min": 0.0, "left_min": -32.0, "objects": []}
    cuts = map_builder.flexfuser_cuts(s, {"why": "no lane under you"})
    cut_by_f = {c["fwd"]: c["road"] for c in cuts}
    assert cut_by_f[10] is not None and cut_by_f[20] is not None and cut_by_f[30] is not None
    assert cut_by_f[30][0] < -10.0  # followed road well past -3 m

    # 3. TextMap.overlay projects waypoints and plans with +-half_width_m body edges
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(tmp_path / "code"))
    (tmp_path / "code").mkdir()
    frames = tmp_path / "frames"
    fdir = frames / "frame_00040"
    fdir.mkdir(parents=True)
    cam_spec = {"cameras": {"CAM_FRONT": {
        "mount": {"x": 1.5, "y": 0.0, "z": 1.5, "yaw": 0.0, "pitch": 0.0, "roll": 0.0},
        "intrinsics": {"full_jpg": {"fx": 400.0, "fy": 400.0, "cx": 320.0, "cy": 180.0, "width": 640, "height": 360}},
    }}}
    (frames / "cameras.json").write_text(json.dumps(cam_spec))
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    cv2.imwrite(str(fdir / "CAM_FRONT_full.jpg"), blank)
    d = _sample_map_data(compact=True)
    d["ego"] = ego
    d["cuts"] = [{"fwd": 10, "road": [-3.0, 3.0], "lines": [], "centres": []}]
    tm = textmap.TextMap(d, frame_dir=str(fdir))
    out_p = tm.overlay("CAM_FRONT", waypoints=[[4, -0.3], [8, -1.2], [12, -2.8]])
    assert Path(out_p).name == "plan_00040_CAM_FRONT.png"
    img = cv2.imread(out_p)
    assert img is not None and img.sum() > 0  # actually drew corridor & road edge ticks
    out_multi = tm.overlay("CAM_FRONT", plans={"tight": [[4, -0.5], [8, -2.0]], "wide": [[4, 0.0], [8, -0.5]]},
                           out=str(tmp_path / "code" / "cmp.png"))
    assert Path(out_multi).is_file() and cv2.imread(out_multi).sum() > img.sum()

    # 4. ProbeAgent.apply_plan rejects mistyped speed/points aliases instead of silently ignoring them
    alpasim_session.install_stubs()
    from reins import agent as agent_mod
    pa = agent_mod.ProbeAgent()
    pa._sensors_only = False
    pa._require_why = False
    pa._map_builder = None
    r1 = pa._dispatch({"cmd": "apply_plan", "waypoints": [[4, 0], [8, 0]], "ticks": 10, "speed": 3.0})
    assert not r1["ok"] and "target_speed" in r1["error"]
    r2 = pa._dispatch({"cmd": "apply_plan", "waypoints": [[4, 0], [8, 0]], "ticks": 10, "target_speed_mps": 3.0})
    assert not r2["ok"] and "target_speed" in r2["error"]
    r3 = pa._dispatch({"cmd": "apply_plan", "points": [[4, 0], [8, 0]], "ticks": 10, "target_speed": 3.0})
    assert not r3["ok"] and "waypoints" in r3["error"]

    # 5. RearTracker emits closing alert and fills speed_mps; flexfuser_edge_warn + check_plan catch tight curb
    rt = map_builder.RearTracker(ego_rear_m=2.6)
    o1 = [{"id": "V1", "cls": "vehicle", "fwd": -24.0, "left": 0.1, "length_m": 4.4, "width_m": 1.9, "speed_mps": None}]
    assert rt.update(o1, t=0.0, ego_speed=8.0) == []
    o2 = [{"id": "V2", "cls": "vehicle", "fwd": -17.0, "left": 0.0, "length_m": 4.4, "width_m": 1.9, "speed_mps": None}]
    alerts2 = rt.update(o2, t=1.0, ego_speed=8.0)
    assert len(alerts2) == 1 and alerts2[0]["closing_mps"] == 7.0 and alerts2[0]["ttc_s"] == 1.7
    assert o2[0]["speed_mps"] == 15.0
    # Narrow road [-1.2, +3.0] -> right margin 1.2 - 1.08 = 0.12 m < 0.35 m triggers edge_warn
    lab_edge = np.zeros((32, 64), dtype=np.int32)
    lab_edge[:, 31:36] = 1  # left in [-1.0, +4.0] at ppm=1, left_min=-32 -> -1.0 is col 31
    s_edge = {"labels": lab_edge, "classes": ["background", "road", "centerline"],
              "px_per_m": 1.0, "fwd_min": 0.0, "left_min": -32.0, "objects": []}
    ew = map_builder.flexfuser_edge_warn(s_edge, ego)
    assert ew is not None and "RIGHT" in ew
    np.savez_compressed(fdir / "drivable.npz", mask=(lab_edge == 1))
    d["objects"] = []
    d["drivable"] = {"file": "drivable.npz", "fwd_min": 0.0, "left_min": -32.0, "px_per_m": 1.0}
    tm2 = textmap.TextMap(d, frame_dir=str(fdir))
    chk_bad = tm2.check_plan([[3, -1.5], [6, -2.5], [9, -3.5]], target_speed=5.0, ticks=16)
    assert "WARN" in chk_bad and "OFF-MASK" in chk_bad
    lab_wide = np.zeros((32, 64), dtype=np.int32)
    lab_wide[:, 29:37] = 1  # left in [-3.0, +5.0]
    np.savez_compressed(fdir / "drivable.npz", mask=(lab_wide == 1))
    chk_ok = tm2.check_plan([[4, 0.2], [8, 0.3], [12, 0.3], [16, 0.3], [20, 0.3]], target_speed=5.0, ticks=16)
    assert "CHECK_PLAN OK" in chk_ok

    # 6. lights.py HSV-V sky check does not misclassify sunny blue sky as night
    from reins.driver_lib_alpasim import lights as alpa_lights
    blue_sky = np.full((60, 80, 3), (180, 100, 30), dtype=np.uint8)  # BGR blue: luma=73<75, HSV-V=180>=75
    assert float(np.median(blue_sky.max(axis=2))) >= alpa_lights.NIGHT_V

    # 7. check_plan warns when plan drifts > 2.8m from accumulated near goal corridor, silent when within or far-only
    d["route"] = [[5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [20.0, 0.0]]
    tm3 = textmap.TextMap(d, frame_dir=str(fdir))
    chk_drift = tm3.check_plan([[4, 1.5], [8, 2.8], [12, 3.3], [16, 3.3], [20, 3.3]], target_speed=5.0, ticks=16)
    assert "WARN" in chk_drift and "goal corridor" in chk_drift
    chk_aligned = tm3.check_plan([[4, 0.3], [8, 0.4], [12, 0.4], [16, 0.4], [20, 0.4]], target_speed=5.0, ticks=16)
    assert "goal corridor" not in chk_aligned and "corr=" in chk_aligned
    d["route"] = [[42.0, -4.0], [50.0, -6.0]]  # far-only initial 40-80m route: no corridor warning
    tm4 = textmap.TextMap(d, frame_dir=str(fdir))
    assert "goal corridor" not in tm4.check_plan([[4, 0.0], [8, 0.0], [12, 0.0], [16, 0.0]], target_speed=5.0, ticks=16)
