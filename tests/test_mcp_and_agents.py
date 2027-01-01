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
