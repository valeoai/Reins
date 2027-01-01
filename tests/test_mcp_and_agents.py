"""The shared MCP server, the agent adapters and the prompt: no simulator, no LLM."""

import json
from pathlib import Path

import pytest

from reins import adapters as agents, prompt
from reins.drive import IsolationError, verify_preflight
from reins.adapters.base import Event
from reins.fake_probe import FakeProbe
from reins.mcp_server import DriverTools, verify_denials


def session(tmp_path):
    (tmp_path / "frames").mkdir()
    (tmp_path / "code").mkdir()
    (tmp_path / "session.json").write_text('{"tm_seed": 0}')
    return tmp_path, tmp_path / "code"


def test_reads_only_returned_artifacts(tmp_path):
    s, code = session(tmp_path)
    frame = s / "frames" / "frame_00000"
    frame.mkdir()
    cam = frame / "CAM_FRONT.jpg"
    cam.write_bytes(b"pixels")
    alias = frame / "alias.jpg"
    alias.symlink_to(s / "session.json")
    d = DriverTools(s, "", code)
    with pytest.raises(PermissionError):
        d.call("read", {"path": str(cam)})          # not returned by the probe yet
    d.remember({"frames_dir": str(frame), "files": [cam.name, alias.name]})
    assert d.call("read", {"path": str(cam)})[0]["mimeType"] == "image/jpeg"
    for path in (alias, s / "session.json"):
        with pytest.raises(PermissionError):
            d.call("read", {"path": str(path)})


def test_code_is_confined_to_its_directory(tmp_path):
    s, code = session(tmp_path)
    outside = tmp_path / "outside.py"
    (code / "alias.py").symlink_to(outside)
    d = DriverTools(s, "", code)
    for path in ("../outside.py", "alias.py", str(outside)):
        with pytest.raises(PermissionError):
            d.call("write_script", {"path": path, "source": "pass"})
    assert not outside.exists()
    d.call("write_script", {"path": "look.py", "source": "print(6 * 7)"})
    assert d.call("run_script", {"path": "look.py"})[0]["text"].strip() == "42"


def test_code_runner_refuses_private_files(tmp_path):
    s, code = session(tmp_path)
    d = DriverTools(s, "", code)
    d.call("write_script", {"path": "leak.py", "source": f"print(open({str(s / 'session.json')!r}).read())"})
    with pytest.raises(ValueError) as e:
        d.call("run_script", {"path": "leak.py"})
    assert "tm_seed" not in str(e.value)


def test_preflight_server_denies_everything_but_status_and_read(tmp_path):
    s, code = session(tmp_path)
    fake = FakeProbe()
    try:
        verify_denials(s, fake.addr, code)
        d = DriverTools(s, fake.addr, code, preflight=True)
        assert [t["name"] for t in d.tools()] == ["probe", "read"]
        assert json.loads(d.call("probe", {"command": "status"})[0]["text"])["ok"]
    finally:
        fake.close()


def test_preflight_verification():
    good = [Event("read", {"path": "protocol"}, text="# protocol"),
            Event("probe", {"command": "status"}, text='{"ok": true}')]
    verify_preflight(good)
    with pytest.raises(IsolationError):
        verify_preflight(good[:1])
    with pytest.raises(IsolationError):
        verify_preflight(good + [Event("probe", {"command": "apply_plan"}, text="{}")])


@pytest.mark.parametrize("name", sorted(agents.AGENTS))
def test_prompt_names_this_familys_tools(name):
    a = agents.get(name)
    text = prompt.build(a, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True)
    for tool in ("probe", "read", "write_script", "run_script"):
        assert a.tool_names[tool] in text
    others = {n for other in agents.AGENTS if other != name for n in agents.get(other).tool_names.values()}
    assert not any(n in text for n in others - set(a.tool_names.values()))


def test_claude_events():
    a = agents.get("claude")
    use = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t1", "name": "mcp__carla__probe", "input": {"command": "status"}},
        {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "ls"}}]}}
    calls = list(a.events(use))
    assert [c.tool for c in calls] == ["probe", "Bash"]
    res = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": '{"ok":true}'}]}]}}
    [r] = list(a.events(res))
    assert r.tool == "probe" and r.text == '{"ok":true}' and r.ok


def test_codex_events():
    a = agents.get("codex")
    row = {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "carla", "tool": "read",
                                              "arguments": {"path": "protocol"}, "status": "completed",
                                              "result": {"content": [{"type": "text", "text": "doc"}]}}}
    [e] = list(a.events(row))
    assert (e.tool, e.text, e.ok) == ("read", "doc", True)
    shell = {"type": "item.started", "item": {"type": "command_execution", "command": "ls"}}
    assert [e.tool for e in a.events(shell)] == ["command_execution"]


def test_gemini_events_and_offloads(tmp_path):
    a = agents.get("gemini")
    a.brain = tmp_path / "brain"
    def step(name, params, output=""):
        return {"event": "step_update", "step_update": {"step_type": "tool", "state": "DONE", "tool_name": name,
                                                        "tool_info": {"parameters": params, "output": output}}}
    [e] = list(a.events(step("mcp_carla_probe", {"command": "status"}, "Created At: x\n{\"ok\": true}")))
    assert (e.tool, e.text) == ("probe", '{"ok": true}')
    ok = str(a.brain / "conv/.system_generated/steps/3/media_0.jpg")
    bad = str(a.brain / "conv/.system_generated/steps/3/../../../../antigravity-oauth-token")
    assert list(a.events(step("read_file", {"Path": ok})))[0].allowed_extra
    assert not list(a.events(step("read_file", {"Path": bad})))[0].allowed_extra


def test_gemini_direct_image_read_file_and_hook_isolation(tmp_path):
    import subprocess, sys
    from reins.mcp_server import TOOLS, command as mcp_cmd
    s, code = session(tmp_path)
    frame = s / "frames" / "frame_00000"
    frame.mkdir()
    cam = frame / "CAM_FRONT.jpg"
    cam.write_bytes(b"jpg")
    cams_json = s / "frames" / "cameras.json"
    cams_json.write_text("{}")
    bev = code / "bev_latest.png"
    bev.write_bytes(b"png")
    script = code / "analyze.py"
    script.write_text("print(1)\n")
    evil_link = frame / "evil.jpg"
    evil_link.symlink_to(s / "session.json")

    home = tmp_path / "home"
    work = home / "work"
    work.mkdir(parents=True)
    a = agents.get("gemini")
    a.brain = home / ".gemini/antigravity-cli/brain"
    a.brain.mkdir(parents=True)

    # Preflight must NOT allow frames/ or code/ image reads.
    a.prepare(home, work, mcp_cmd(s, "127.0.0.1:9999", code, preflight=True), ("probe", "read"))
    assert a.frames is None and a.code is None

    # Drive phase allows direct image read_file under frames/ and code/, denies everything else.
    a.prepare(home, work, mcp_cmd(s, "127.0.0.1:9999", code), TOOLS)
    hook = home / "pre_tool_hook.py"

    def ask_hook(name, args):
        payload = json.dumps({"toolCall": {"name": name, "args": args}})
        out = subprocess.check_output([sys.executable, str(hook)], input=payload, text=True)
        return json.loads(out)["decision"]

    def check_stream(path):
        row = {"event": "step_update", "step_update": {"step_type": "tool", "state": "DONE",
               "tool_name": "read_file", "tool_info": {"parameters": {"Path": str(path)}}}}
        return list(a.events(row))[0].allowed_extra

    for allowed_path in (cam, bev, a.brain / "c/.system_generated/steps/1/output.txt"):
        assert ask_hook("read_file", {"Path": str(allowed_path)}) == "allow"
        assert check_stream(allowed_path)

    for denied_path in (s / "session.json", cams_json, script, evil_link, Path("/etc/hostname"),
                        frame / "../../session.json"):
        assert ask_hook("read_file", {"Path": str(denied_path)}) == "deny"
        assert not check_stream(denied_path)


def test_stateless_mission_log_initial_percept_and_max_advances(tmp_path, monkeypatch):
    s, code = session(tmp_path)
    frame = s / "frames" / "frame_00000"
    frame.mkdir()
    cam = frame / "CAM_FRONT.jpg"
    cam.write_bytes(b"pixels")
    init_percept = tmp_path / "initial_percept.json"
    init_percept.write_text(json.dumps({"ok": True, "frames_dir": str(frame), "files": [cam.name]}))
    step_state = tmp_path / "step_state.json"

    class StubClient:
        def __init__(self, addr):
            pass
        def call(self, cmd, **kwargs):
            return {"ok": True, "result": {"reason": "ticks", "ticks_advanced": kwargs.get("ticks", 10)},
                    "status": {"step": 10}}
        def close(self):
            pass

    monkeypatch.setattr("reins.mcp_server.ProbeClient", StubClient)
    d = DriverTools(s, "127.0.0.1:9999", code, mission_log=True, max_advances=1,
                    initial_percept=init_percept, step_state=step_state)
    assert "write_mission_log" in [t["name"] for t in d.tools()]
    # Pre-fetched percept frame is readable immediately without calling probe(percept).
    assert d.call("read", {"path": str(cam)})[0]["mimeType"] == "image/jpeg"
    # Mission log writes to code/mission_log.md and enforces the 4 KB cap.
    d.call("write_mission_log", {"content": "# Plan\nStay in lane"})
    assert (code / "mission_log.md").read_text() == "# Plan\nStay in lane"
    with pytest.raises(ValueError):
        d.call("write_mission_log", {"content": "x" * 5_000})
    # Multi-advance counter reports _reins_advances_remaining before hitting _reins_tick_done.
    d2 = DriverTools(s, "127.0.0.1:9999", code, mission_log=True, max_advances=2,
                     initial_percept=init_percept, step_state=step_state)
    r1 = json.loads(d2.call("probe", {"command": "apply_plan", "arguments": {"ticks": 10, "why": "one"}})[0]["text"])
    assert r1.get("_reins_advances_remaining") == 1 and "_reins_tick_done" not in r1
    r2 = json.loads(d2.call("probe", {"command": "apply_plan", "arguments": {"ticks": 10, "why": "two"}})[0]["text"])
    assert r2.get("_reins_tick_done") is True
    saved = json.loads(step_state.read_text())
    assert saved["advances"] == 2 and len(saved["history"]) == 2
    with pytest.raises(PermissionError):
        d2.call("probe", {"command": "apply_plan", "arguments": {"ticks": 10, "why": "three"}})
    # Updating mission_log after the advance is still allowed.
    d2.call("write_mission_log", {"content": "# Updated\nAfter advance"})
    assert (code / "mission_log.md").read_text() == "# Updated\nAfter advance"

    # Context-token cap triggers _reins_tick_done and auto_analyze runs analyze.py on percept replies.
    ctx_file = tmp_path / "ctx.txt"
    ctx_file.write_text("40000")
    (code / "analyze.py").write_text("import sys\nprint('AUTO_OK', sys.argv[1])\n")

    class PerceptStub:
        def __init__(self, addr):
            pass
        def call(self, cmd, **kwargs):
            return {"ok": True, "result": {"reason": "ticks", "ticks_advanced": 10},
                    "status": {"step": 20}, "frames_dir": str(frame), "files": [cam.name]}
        def close(self):
            pass

    monkeypatch.setattr("reins.mcp_server.ProbeClient", PerceptStub)
    d3 = DriverTools(s, "127.0.0.1:9999", code, mission_log=True, max_context=90_000,
                     context_file=ctx_file, auto_analyze=True, step_state=step_state)
    ra = json.loads(d3.call("probe", {"command": "apply_plan", "arguments": {"ticks": 10, "why": "a"}})[0]["text"])
    assert "AUTO_OK" in ra.get("_reins_analyze_stdout", "") and "_reins_tick_done" not in ra
    ctx_file.write_text("95000")
    rb = json.loads(d3.call("probe", {"command": "apply_plan", "arguments": {"ticks": 10, "why": "b"}})[0]["text"])
    assert rb.get("_reins_tick_done") is True
    with pytest.raises(PermissionError):
        d3.call("probe", {"command": "apply_plan", "arguments": {"ticks": 10, "why": "c"}})


@pytest.mark.parametrize("name", sorted(agents.AGENTS))
def test_stateless_prompt_prefix_inlines_docs_and_is_stable(name):
    a = agents.get(name)
    prefix = prompt.build_stateless_prefix(a, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True, reset_every=5)
    cont = prompt.build_stateless_continuation_prefix(a, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True, reset_every=5)
    for tool in ("probe", "read", "write_script", "run_script", "write_mission_log"):
        assert a.tool_names[tool] in prefix
        assert a.tool_names[tool] in cont
    assert len(cont) < 6000 and len(prefix) > 40000
    for heading in ("# Inlined Reference: driving_loop.md", "# Inlined Reference: operator_guide.md",
                    "# Inlined Reference: protocol.md", "# Inlined Reference: lib/README.md"):
        assert heading in prefix
    p1, _ = prompt.build_stateless_tick(prefix, 0, {"ok": True, "status": {"step": 0}}, "", [], [])
    p2, _ = prompt.build_stateless_tick(
        cont, 1, {"ok": True, "status": {"step": 20}}, "memo",
        [{"command": "apply_plan", "arguments": {"ticks": 20, "target_speed": 7.0, "why": "go"},
          "result": {"ticks_advanced": 20, "reason": "plan_done"}, "status": {"step": 20, "speed_mps": 6.8}}],
        ["analyze.py"], pre_analysis="TFV6: 0 vehicles", code_images=["bev_latest.png"],
    )
    assert p1.startswith(prefix) and p2.startswith(cont)
    assert "analyze.py" in p2 and "memo" in p2 and "TFV6: 0 vehicles" in p2 and "bev_latest.png" in p2


def test_context_tokens_and_usage_parity_across_adapters():
    # Claude: exact per-turn context from assistant message.usage, cumulative usage on result.
    cl = agents.get("claude")
    assert cl.context_tokens({
        "type": "assistant",
        "message": {"usage": {"input_tokens": 120, "cache_creation_input_tokens": 6000, "cache_read_input_tokens": 85000}},
    }) == 91120
    assert cl.usage({
        "type": "result",
        "usage": {"input_tokens": 500, "cache_creation_input_tokens": 12000, "cache_read_input_tokens": 200000, "output_tokens": 4000},
    })["cache_read_input_tokens"] == 200000

    # Codex: running token estimate seeded from stdin prompt + streamed item.completed + exact turn.completed usage.
    cx = agents.get("codex")
    cx.stdin("x" * 4000)  # ~1000 + 1000 overhead = 2000
    assert cx.context_tokens({"type": "turn.started"}) == 2000
    c1 = cx.context_tokens({
        "type": "item.completed",
        "item": {"type": "mcp_tool_call", "arguments": {"path": "CAM_FRONT.jpg"},
                 "result": {"content": [{"type": "image", "data": "abc"}, {"type": "text", "text": "y" * 400}]}},
    })
    assert c1 > 3600
    assert cx.usage({"type": "turn.completed", "usage": {"input_tokens": 50000, "cached_input_tokens": 40000, "output_tokens": 1200}})["cached_input_tokens"] == 40000

    # Gemini: exact per-turn context from step_update DONE usage.
    gm = agents.get("gemini")
    assert gm.context_tokens({
        "event": "step_update",
        "step_update": {"step_type": "agent_response", "state": "DONE",
                        "usage": {"input_tokens": 3500, "cache_read_tokens": 92000}},
    }) == 95500



def test_qwen_events_env_and_command(tmp_path, monkeypatch):
    a = agents.get("qwen")
    use = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t1", "name": "mcp__carla__probe", "input": {"command": "status"}},
        {"type": "tool_use", "id": "t2", "name": "run_shell_command", "input": {"command": "ls"}}]}}
    assert [c.tool for c in a.events(use)] == ["probe", "external:run_shell_command"]
    res = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": '{"ok":true}'}]}]}}
    [r] = list(a.events(res))
    assert r.tool == "probe" and r.text == '{"ok":true}' and r.ok
    assert a.final_text({"type": "result", "result": "## Outcome"}) == "## Outcome"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-leak")
    monkeypatch.setenv("HF_TOKEN", "hf-leak")
    monkeypatch.setenv("REINS_OPENAI_BASE_URL", "http://127.0.0.1:8001/v1")
    env = a.environment(tmp_path)
    assert env["OPENAI_BASE_URL"] == "http://127.0.0.1:8001/v1"
    assert env["OPENAI_API_KEY"] == "EMPTY" and "HF_TOKEN" not in env and env["HOME"] == str(tmp_path)

    a.prepare(tmp_path, tmp_path, ["-m", "reins.mcp_server"], ["probe", "read"])
    cmd = a.command(tmp_path, "drive", "qwen3.8-27b", "")
    assert "--bare" not in cmd and "run_shell_command" in cmd and "get_goal" in cmd
    assert cmd[cmd.index("--allowed-tools") + 1:cmd.index("--approval-mode")] == [
        "mcp__carla__probe", "mcp__carla__read"]
    mcp = json.loads((tmp_path / "mcp.json").read_text())["mcpServers"]
    assert list(mcp) == ["carla"] and mcp["carla"]["includeTools"] == ["probe", "read"]


def _fake_cli(tmp_path, rows):
    script = tmp_path / "fake_cli.py"
    script.write_text("import json\nfor r in %r:\n    print(json.dumps(r), flush=True)\n" % (rows,))
    import sys
    return [sys.executable, str(script)]


def test_unknown_tools_variant(tmp_path):
    from reins.drive import run_agent
    a = agents.get("qwen")
    init = {"type": "system", "subtype": "init", "tools": ["mcp__carla__probe", "mcp__carla__read"]}
    unknown_call = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "u1", "name": "mcp__run_script", "input": {"path": "x.py"}}]}}
    unknown_err = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "u1", "is_error": True, "content": "Tool not found"}]}}
    probe = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "p1", "name": "mcp__carla__probe", "input": {"command": "status"}}]}}
    rows = [init, unknown_call, unknown_err, probe]
    allowed = {"probe", "read"}
    kw = dict(env=None, cwd=tmp_path, transcript=tmp_path / "t.jsonl", stderr=tmp_path / "e.log",
              stdin_text=None, allowed=allowed)
    # the paper's protocol: any non-carla tool ends the drive
    with pytest.raises(IsolationError, match="outside the carla server"):
        run_agent(a, _fake_cli(tmp_path, rows), **kw)
    # the variant: an unadvertised tool is answered by the CLI's error and logged
    log = tmp_path / "unknown.jsonl"
    rc, _, _ = run_agent(a, _fake_cli(tmp_path, rows), unknown_log=log, **kw)
    assert rc == 0 and json.loads(log.read_text()) == {"tool": "mcp__run_script", "args": {"path": "x.py"}}
    # ...but an unadvertised tool that succeeds still ends it
    ran = dict(unknown_err, message={"content": [dict(unknown_err["message"]["content"][0], is_error=False)]})
    with pytest.raises(IsolationError, match="never advertised"):
        run_agent(a, _fake_cli(tmp_path, [init, unknown_call, ran]), unknown_log=log, **kw)
    # ...and an advertised non-carla tool is impossible: the init check refuses it
    with pytest.raises(IsolationError, match="at init"):
        run_agent(a, _fake_cli(tmp_path, [dict(init, tools=["run_shell_command"])]), unknown_log=log, **kw)
