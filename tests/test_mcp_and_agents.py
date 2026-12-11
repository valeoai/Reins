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
