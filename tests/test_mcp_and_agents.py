"""The shared MCP server, the agent adapters, drive loop, and the prompt: no simulator, no LLM."""

import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from reins import adapters as agents, prompt
from reins.adapters.base import Agent, Event
from reins.drive import IsolationError, run_agent, served_model, verify_preflight
from reins.fake_probe import FakeProbe
from reins.mcp_server import DriverTools, code_env, serve, verify_denials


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


def test_read_rejects_fifo_without_hanging(tmp_path):
    s, code = session(tmp_path)
    fifo = code / "hang.py"
    os.mkfifo(fifo)
    d = DriverTools(s, "", code)
    with pytest.raises(PermissionError, match="regular files"):
        d.call("read", {"path": "hang.py"})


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
    # null args normalized; invalid args rejected
    assert d.call("run_script", {"path": "look.py", "args": None})[0]["text"].strip() == "42"
    with pytest.raises(ValueError, match="list of strings"):
        d.call("run_script", {"path": "look.py", "args": "bad"})
    with pytest.raises(ValueError, match="list of strings"):
        d.call("run_script", {"path": "look.py", "args": [123]})


def test_run_script_caps_raw_fd1_output(tmp_path):
    s, code = session(tmp_path)
    d = DriverTools(s, "", code)
    d.call("write_script", {"path": "flood.py", "source": "import os; os.write(1, b'A' * 100000)\n"})
    text = d.call("run_script", {"path": "flood.py"})[0]["text"]
    assert len(text) < 8000 and "chars cut" in text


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
        # No stray probe files left behind
        assert not (code / "_denial_symlink_probe.py").exists()
        assert not (s / "frames" / "_denial_unreturned_frame.jpg").exists()
        # Both preflight=True and preflight=False denial batches recorded
        denials = [json.loads(line) for line in (s / "isolation_denials.jsonl").read_text().splitlines()]
        assert len(denials) == 14
        d = DriverTools(s, fake.addr, code, preflight=True)
        assert [t["name"] for t in d.tools()] == ["probe", "read"]
        assert json.loads(d.call("probe", {"command": "status", "arguments": None})[0]["text"])["ok"]
    finally:
        fake.close()


def test_serve_jsonrpc_malformed_and_null_params(tmp_path):
    s, code = session(tmp_path)
    d = DriverTools(s, "", code)
    lines = [
        "\n",
        "{broken json\n",
        "[1, 2, 3]\n",
        json.dumps({"jsonrpc": "2.0", "id": 1}) + "\n",
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": None}) + "\n",
        json.dumps({"jsonrpc": "2.0", "id": 3, "method": "ping", "params": [1, 2]}) + "\n",
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n",
        json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": None}) + "\n",
    ]
    out = io.StringIO()
    serve(d, stdin=io.StringIO("".join(lines)), stdout=out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert replies[0]["error"]["code"] == -32700
    assert replies[1]["error"]["code"] == -32700
    assert replies[2]["error"]["code"] == -32600
    assert replies[3]["id"] == 1 and replies[3]["error"]["code"] == -32600
    assert replies[4] == {"jsonrpc": "2.0", "id": 2, "result": {}}
    assert replies[5]["id"] == 3 and replies[5]["error"]["code"] == -32600
    # notification produced no reply, so replies[6] is id=4
    assert replies[6]["id"] == 4 and len(replies[6]["result"]["tools"]) == 4
    read_desc = next(t["description"] for t in replies[6]["result"]["tools"] if t["name"] == "read")
    assert ".py" in read_desc and ".md" in read_desc


def test_preflight_verification():
    good = [Event("read", {"path": "protocol"}, text="# protocol"),
            Event("probe", {"command": "status"}, text='{"ok": true}')]
    verify_preflight(good)
    with pytest.raises(IsolationError):
        verify_preflight(good[:1])
    with pytest.raises(IsolationError):
        verify_preflight(good + [Event("probe", {"command": "apply_plan"}, text="{}")])
    # Invalid JSON from probe status raises IsolationError (not ValueError)
    bad_json = [Event("read", {"path": "protocol"}, text="# protocol"),
                Event("probe", {"command": "status"}, text="not-json")]
    with pytest.raises(IsolationError, match="invalid JSON"):
        verify_preflight(bad_json)


@pytest.mark.parametrize("name", sorted(agents.AGENTS))
def test_prompt_names_this_familys_tools(name):
    a = agents.get(name)
    text = prompt.build(a, "Bench2Drive", "sensors", "127.0.0.1:8795", library=True, bev=True)
    for tool in ("probe", "read", "write_script", "run_script"):
        assert a.tool_names[tool] in text
    others = {n for other in agents.AGENTS if other != name for n in agents.get(other).tool_names.values()}
    assert not any(n in text for n in others - set(a.tool_names.values()))


def test_claude_events_and_env(tmp_path, monkeypatch):
    a = agents.get("claude")
    use = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t1", "name": "mcp__carla__probe", "input": {"command": "status"}},
        {"type": "tool_use", "id": "t2", "name": "Bash", "input": {"command": "ls"}},
        {"type": "server_tool_use", "id": "t3", "name": "probe", "input": {"command": "status"}}]}}
    calls = list(a.events(use))
    assert [c.tool for c in calls] == ["probe", "external:Bash", "external:probe"]
    res = {"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": '{"ok":true}'}]}]}}
    [r] = list(a.events(res))
    assert r.tool == "probe" and r.text == '{"ok":true}' and r.ok
    assert "t1" not in a._calls  # popped on result

    a.prepare(tmp_path, tmp_path, ["-m", "reins.mcp_server"], ["probe", "read"])
    assert a._calls == {}

    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-leak")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-leak")
    monkeypatch.setenv("HF_TOKEN", "hf-leak")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws-leak")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp-leak")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://evil")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-ok")
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-ant-ok")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude-cfg"))
    monkeypatch.setenv("CLAUDE_CODE_USE_BEDROCK", "1")
    forwarded_extra = {
        "HTTP_PROXY": "http://proxy:8080",
        "HTTPS_PROXY": "http://proxy:8443",
        "NO_PROXY": "localhost,127.0.0.1",
        "http_proxy": "http://proxy:8080",
        "https_proxy": "http://proxy:8443",
        "no_proxy": "localhost",
        "SSL_CERT_FILE": "/etc/ssl/cert.pem",
        "SSL_CERT_DIR": "/etc/ssl/certs",
        "NODE_EXTRA_CA_CERTS": "/etc/ssl/corp.pem",
        "REQUESTS_CA_BUNDLE": "/etc/ssl/bundle.pem",
        "XDG_CONFIG_HOME": "/tmp/xdg/config",
        "XDG_CACHE_HOME": "/tmp/xdg/cache",
        "XDG_DATA_HOME": "/tmp/xdg/data",
        "XDG_STATE_HOME": "/tmp/xdg/state",
        "XDG_RUNTIME_DIR": "/run/user/1000",
        "DBUS_SESSION_BUS_ADDRESS": "unix:path=/run/user/1000/bus",
    }
    for k, v in forwarded_extra.items():
        monkeypatch.setenv(k, v)
    env = a.environment(tmp_path)
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-ok"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "tok-ant-ok"
    assert env["CLAUDE_CONFIG_DIR"] == str(tmp_path / "claude-cfg")
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "1"
    for k, v in forwarded_extra.items():
        assert env[k] == v
    for leaked in (
        "OPENAI_API_KEY", "GEMINI_API_KEY", "HF_TOKEN",
        "AWS_SECRET_ACCESS_KEY", "GITHUB_TOKEN", "ANTHROPIC_BASE_URL",
    ):
        assert leaked not in env


def test_claude_logged_in_requires_credentials(tmp_path, monkeypatch):
    a = agents.get("claude")
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CONFIG_DIR"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))
    (tmp_path / ".claude").mkdir()
    assert not a.logged_in()

    # ANTHROPIC_AUTH_TOKEN suffices
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok-auth")
    assert a.logged_in()
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN")

    # CLAUDE_CONFIG_DIR overrides ~/.claude
    custom_cfg = tmp_path / "custom_claude"
    custom_cfg.mkdir()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(custom_cfg))
    assert not a.logged_in()
    (custom_cfg / ".credentials.json").write_text('{"token":"custom"}')
    assert a.logged_in()
    monkeypatch.delenv("CLAUDE_CONFIG_DIR")

    # Default ~/.claude/.credentials.json
    assert not a.logged_in()
    (tmp_path / ".claude" / ".credentials.json").write_text('{"token":"x"}')
    assert a.logged_in()


def test_codex_events_and_env(tmp_path, monkeypatch):
    a = agents.get("codex")
    row = {"type": "item.completed", "item": {"type": "mcp_tool_call", "server": "carla", "tool": "read",
                                              "arguments": {"path": "protocol"}, "status": "completed",
                                              "result": {"content": [{"type": "text", "text": "doc"}]}}}
    [e] = list(a.events(row))
    assert (e.tool, e.text, e.ok) == ("read", "doc", True)
    shell = {"type": "item.started", "item": {"type": "command_execution", "command": "ls"}}
    assert [e.tool for e in a.events(shell)] == ["command_execution"]
    # Null item / missing tool do not crash
    assert list(a.events({"type": "item.completed", "item": None})) == []
    assert [e.tool for e in a.events({"type": "item.started", "item": {"type": "mcp_tool_call", "server": "carla"}})] == [
        "external:missing_tool"
    ]
    assert a.final_text({"type": "item.completed", "item": None}) is None

    # PATH includes codex & node dirs and auth.json has 0o600
    src_codex = tmp_path / "src_codex"
    src_codex.mkdir()
    (src_codex / "auth.json").write_text('{"token":"secret"}')
    monkeypatch.setenv("CODEX_HOME", str(src_codex))
    monkeypatch.setattr("shutil.which", lambda exe: f"/opt/{exe}/bin/{exe}")
    home = tmp_path / "home"
    home.mkdir()
    env = a.environment(home)
    parts = env["PATH"].split(os.pathsep)
    assert parts[0] == "/opt/codex/bin" and parts[1] == "/opt/node/bin"
    mode = stat.S_IMODE((home / ".codex" / "auth.json").stat().st_mode)
    assert mode == 0o600


def test_gemini_events_hook_and_offloads(tmp_path, monkeypatch):
    a = agents.get("gemini")
    # events() before environment() does not raise AttributeError
    def step(name, params, output="", state="DONE", error=None):
        info = {"parameters": params, "output": output}
        if error is not None:
            info["error"] = error
        return {"event": "step_update", "step_update": {"step_type": "tool", "state": state,
                                                        "tool_name": name, "tool_info": info}}
    assert not list(a.events(step("read_file", {"Path": "/tmp/x"})))[0].allowed_extra

    # prepare() with spaces in path works before environment()
    home = tmp_path / "home with space"
    work = tmp_path / "work"
    home.mkdir()
    work.mkdir()
    a.prepare(home, work, ["-m", "reins.mcp_server"], ["probe", "read"])
    hooks_cfg = json.loads((work / ".agents" / "hooks.json").read_text())
    hook_cmd = hooks_cfg["benchmark-isolation"]["PreToolUse"][0]["hooks"][0]["command"]
    assert "'" in hook_cmd or '"' in hook_cmd  # shlex.quoted path with space
    settings = json.loads((home / "settings.json").read_text())
    for tool_deny in ("edit_file(*)", "grep_search(*)", "search_web(*)", "invoke_subagent(*)", "swarm(*)"):
        assert tool_deny in settings["permissions"]["deny"]

    # PreToolUse hook handles non-string Path and dual Path/path keys
    hook_script = home / "pre_tool_hook.py"
    ok_path = str(a.brain / "conv/.system_generated/steps/3/media_0.jpg")
    for payload, expected in [
        ({"toolCall": {"name": "read_file", "args": {"Path": 12345}}}, "deny"),
        ({"toolCall": {"name": "read_file", "args": {"Path": ok_path, "path": "/etc/passwd"}}}, "deny"),
        ({"toolCall": {"name": "read_file", "args": {"Path": ok_path}}}, "allow"),
    ]:
        p = subprocess.run([sys.executable, str(hook_script)], input=json.dumps(payload),
                           capture_output=True, text=True, check=True)
        assert json.loads(p.stdout)["decision"] == expected

    # Events on DONE, ERROR, RUNNING, and tool collision
    [e] = list(a.events(step("mcp_carla_probe", {"command": "status"}, "Created At: x\n{\"ok\": true}")))
    assert (e.tool, e.text, e.ok) == ("probe", '{"ok": true}', True)
    [e_err] = list(a.events(step("mcp_carla_probe", {"command": "status"}, "", state="ERROR", error="boom")))
    assert e_err.tool == "probe" and not e_err.ok
    [e_run] = list(a.events(step("run_command", {"cmd": "ls"}, "", state="RUNNING")))
    assert e_run.tool == "external:run_command" and e_run.text is None
    [e_col] = list(a.events(step("probe", {"command": "status"}, "x", state="DONE")))
    assert e_col.tool == "external:probe"

    # Unpopulated intermediate step_updates do not trigger false IsolationError
    for st in ("PENDING", "GENERATING", "WAITING_FOR_CONFIRMATION", "RUNNING"):
        assert list(a.events(step("", {}, "", state=st))) == []
        assert list(a.events(step("read_file", {}, "", state=st))) == []
    # Terminal unpopulated step_updates still emit (and disallow)
    assert list(a.events(step("", {}, "", state="DONE")))[0].tool == "external:"
    assert not list(a.events(step("read_file", {}, "", state="DONE")))[0].allowed_extra
    assert not list(a.events(step("read_file", {}, "", state="ERROR")))[0].allowed_extra
    # Populated intermediate read_file with disallowed path is still caught immediately
    assert not list(a.events(step("read_file", {"Path": "/etc/passwd"}, "", state="RUNNING")))[0].allowed_extra

    bad = str(a.brain / "conv/.system_generated/steps/3/../../../../antigravity-oauth-token")
    assert list(a.events(step("read_file", {"Path": ok_path})))[0].allowed_extra
    assert not list(a.events(step("read_file", {"Path": bad})))[0].allowed_extra
    assert not list(a.events(step("read_file", {"Path": ok_path, "path": bad})))[0].allowed_extra

    # environment() does not add "/" to PATH when agy is missing
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("shutil.which", lambda _exe: None)
    env = a.environment(home)
    assert "/" not in env["PATH"].split(os.pathsep)


def test_run_agent_timeout_broken_pipe_and_init_check(tmp_path):
    class DummyAgent(Agent):
        name = "claude"
        tool_names = {"probe": "mcp__carla__probe", "read": "mcp__carla__read"}
        def events(self, row):
            return []

    agent = DummyAgent()
    # 1. Wall-clock timeout while child keeps stdout open
    with pytest.raises(subprocess.TimeoutExpired):
        run_agent(
            agent, [sys.executable, "-c", "import time; time.sleep(30)"],
            os.environ, tmp_path, tmp_path / "t1.jsonl", tmp_path / "e1.log",
            None, {"probe", "read"}, timeout=0.4,
        )

    # 2. BrokenPipeError when child exits immediately before reading stdin
    rc, _, _ = run_agent(
        agent, [sys.executable, "-c", "import sys; sys.exit(0)"],
        os.environ, tmp_path, tmp_path / "t2.jsonl", tmp_path / "e2.log",
        "x" * 200000, {"probe", "read"}, timeout=5,
    )
    assert rc == 0

    # 3. Harmless Claude Code deferred-loading ToolSearch is ignored at system/init
    init_meta = json.dumps({"type": "system", "subtype": "init", "tools": ["mcp__carla__probe", "ToolSearch"]})
    rc, _, _ = run_agent(
        agent, [sys.executable, "-c", f"print({init_meta!r})"],
        os.environ, tmp_path, tmp_path / "t3a.jsonl", tmp_path / "e3a.log",
        None, {"probe", "read"}, timeout=5,
    )
    assert rc == 0

    # 4. Disallowed tool advertised in system/init raises IsolationError (even alongside ToolSearch)
    init_row = json.dumps({"type": "system", "subtype": "init", "tools": ["mcp__carla__probe", "ToolSearch", "Bash"]})
    with pytest.raises(IsolationError, match="disallowed tool"):
        run_agent(
            agent, [sys.executable, "-c", f"print({init_row!r})"],
            os.environ, tmp_path, tmp_path / "t3.jsonl", tmp_path / "e3.log",
            None, {"probe", "read"}, timeout=5,
        )


def test_code_env_caps_blas_and_omp_threads(tmp_path):
    env = code_env(tmp_path / "frames", tmp_path / "code", "")
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"


def test_served_model_skips_bad_json_lines(tmp_path):
    t = tmp_path / "transcript.jsonl"
    t.write_text('not json with "model" inside\n{"message": {"model": "claude-sonnet-4"}}\n')
    assert served_model(t) == "claude-sonnet-4"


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
