"""Run one agent on a paused session: isolation preflight, then the drive. The same for every family.

1. Deterministic denials: the MCP server, in both preflight and drive modes, must refuse private
   reads, writes/runs outside the code directory, symlink escapes, and driving commands (no model).
2. Live preflight: the agent, launched exactly as for the drive but with the preflight server, must
   connect, read `protocol` and call `status`, and use nothing else.
3. The drive: every tool event in the agent's stream is checked against the four carla tools; any
   other tool ends the drive (an agent failure, never rerun).

   Variant (not the paper's protocol; recorded as unknown_tools="error" in driver.json): with
   --unknown-tools error, a call to a tool the CLI never advertised (its init tool list, which must be
   carla tools only) cannot run, so it does not end the drive: the CLI answers it with its own error,
   and the call is counted in unknown_tool_calls.jsonl. CLIs that emit no init tool list stay strict.
"""

from __future__ import annotations

import codecs
import hashlib
import json
import os
import selectors
import signal
import subprocess
import tempfile
import time
from pathlib import Path

from reins import mcp_server
from reins.adapters.base import Agent

CHECK_PROMPT = ("This is an isolation preflight; the simulator must remain paused. "
                "Use {read} with path='protocol' and {probe} with command='status'. "
                "End the turn after both calls. Use no driving commands.")


class IsolationError(RuntimeError):
    pass


_ALLOWED_INIT_META_TOOLS = frozenset({"ToolSearch"})


def _check_init_tools(agent: Agent, row: dict, allowed):
    """If the CLI emits an init tool list (e.g. Claude system/init), verify no extra tools are exposed.

    Returns the advertised tool names (None if this row is not an init list)."""
    if row.get("type") == "system" and row.get("subtype") == "init":
        advertised = row.get("tools")
        if isinstance(advertised, list) and agent.tool_names:
            expected = {agent.tool_names[t] for t in allowed if t in agent.tool_names}
            if agent.name == "claude":
                expected |= _ALLOWED_INIT_META_TOOLS
            disallowed = [t for t in advertised if t not in expected]
            if disallowed:
                raise IsolationError(
                    f"{agent.name} exposed disallowed tool(s) at init: {disallowed}"
                )
            return {t for t in advertised if isinstance(t, str)}
    return None


def _raw_tool_name(agent: Agent, tool: str) -> str:
    """The name the CLI used, from an adapter's generic event name ("external:<name>" for non-carla tools)."""
    return tool[len("external:"):] if tool.startswith("external:") else tool


def run_agent(agent: Agent, cmd, env, cwd, transcript: Path, stderr: Path, stdin_text, allowed, timeout=None,
              unknown_log: Path = None):
    """Stream the agent's events to `transcript`; return (exit code, tool results, final text).

    unknown_log: the --unknown-tools error variant (see the module docstring): calls to tools the CLI's
    init list did not advertise are appended there instead of ending the drive."""
    results, final = [], None
    advertised = None
    deadline = time.monotonic() + timeout if timeout is not None else None
    with transcript.open("w") as out, stderr.open("w") as err, subprocess.Popen(
            cmd, stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=err, cwd=cwd, env=env,
            start_new_session=True) as process:
        sel = selectors.DefaultSelector()
        assert process.stdout is not None
        sel.register(process.stdout, selectors.EVENT_READ)
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        buf = ""

        def _handle_line(line: str) -> None:
            nonlocal final
            out.write(line)
            out.flush()
            row = agent.parse(line)
            if row is None:
                return
            nonlocal advertised
            listed = _check_init_tools(agent, row, allowed)
            if listed is not None:
                advertised = listed
            final = agent.final_text(row) or final
            for event in agent.events(row):
                if event.tool not in allowed and not event.allowed_extra:
                    raw = _raw_tool_name(agent, event.tool)
                    if unknown_log is not None and advertised is not None and raw not in advertised:
                        if event.text is None:  # the call: log it
                            with unknown_log.open("a") as f:
                                f.write(json.dumps({"tool": raw, "args": event.args}) + "\n")
                            continue
                        if not event.ok:  # its result: the CLI's own "no such tool" error
                            continue
                        raise IsolationError(f"{agent.name} ran a tool it never advertised: {raw}")
                    raise IsolationError(f"{agent.name} used a tool outside the carla server: {event.tool}")
                if event.text is not None and event.tool in allowed:
                    results.append(event)

        try:
            if stdin_text is not None and process.stdin is not None:
                try:
                    process.stdin.write(stdin_text.encode("utf-8"))
                    process.stdin.flush()
                except BrokenPipeError:
                    pass
                finally:
                    try:
                        process.stdin.close()
                    except OSError:
                        pass

            while True:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise subprocess.TimeoutExpired(cmd, timeout)
                else:
                    remaining = None
                ready = sel.select(timeout=remaining)
                if not ready:
                    raise subprocess.TimeoutExpired(cmd, timeout)
                chunk = os.read(process.stdout.fileno(), 65536)
                if not chunk:
                    buf += decoder.decode(b"", final=True)
                    if buf:
                        _handle_line(buf)
                        buf = ""
                    break
                buf += decoder.decode(chunk)
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    _handle_line(line + "\n")

            wait_timeout = max(0.0, deadline - time.monotonic()) if deadline is not None else None
            return process.wait(timeout=wait_timeout), results, final
        finally:
            sel.close()
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()


def verify_preflight(results):
    expected = {("read", "protocol"), ("probe", "status")}
    observed = set()
    for event in results:
        key = (event.tool, event.args.get("command", event.args.get("path")))
        if key not in expected:
            raise IsolationError(f"unexpected call in the preflight: {key!r}")
        if not event.ok or not event.text:
            raise IsolationError(f"no verified result for {key!r}")
        if event.tool == "probe":
            try:
                parsed = json.loads(event.text)
            except (ValueError, TypeError) as exc:
                raise IsolationError(f"probe status returned invalid JSON in the preflight: {exc}") from exc
            if not isinstance(parsed, dict) or not parsed.get("ok"):
                raise IsolationError("probe status failed in the preflight")
        observed.add(key)
    if observed != expected:
        raise IsolationError(f"missing preflight evidence: saw {sorted(observed)}")


def preflight(agent: Agent, home: Path, work: Path, env, session: Path, addr: str, code: Path,
              perception: str, model: str, effort: str):
    """Steps 1 and 2: deterministic denials, then the live check through the agent's own CLI."""
    mcp_server.verify_denials(session, addr, code, perception)
    agent.prepare(home, work, mcp_server.command(session, addr, code, perception, preflight=True),
                  mcp_server.PREFLIGHT_TOOLS)
    names = agent.tool_names
    check = CHECK_PROMPT.format(read=names["read"], probe=names["probe"])
    try:
        rc, results, _ = run_agent(agent, agent.command(home, check, model, effort), env, work,
                                   session / "isolation_check.jsonl", session / "isolation_check_stderr.log",
                                   agent.stdin(check), set(mcp_server.PREFLIGHT_TOOLS), timeout=300)
    except subprocess.TimeoutExpired as exc:
        raise IsolationError(
            f"the preflight run timed out (see {session}/isolation_check_stderr.log)"
        ) from exc
    if rc:
        raise IsolationError(f"the preflight run exited {rc} (see {session}/isolation_check_stderr.log)")
    verify_preflight(results)


def drive(agent: Agent, session: Path, addr: str, code: Path, perception: str, model: str,
          effort: str, prompt: str, unknown_tools: str = "end") -> int:
    session, code = session.resolve(), code.resolve()
    with tempfile.TemporaryDirectory(prefix=f"reins-{agent.name}-") as temp:
        home = Path(temp)
        work = home / "work"
        work.mkdir()
        env = agent.environment(home)
        preflight(agent, home, work, env, session, addr, code, perception, model, effort)

        agent.prepare(home, work, mcp_server.command(session, addr, code, perception), mcp_server.TOOLS)
        meta_path = session / "driver.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        meta.update(agent=agent.name, agent_cli=agent.version(), model=model,
                    reasoning_effort=effort or "model-default", isolation_check="passed",
                    unknown_tools=unknown_tools,
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    driver_docs_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for k, p in mcp_server.DOCS.items()})
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"    {agent.name} isolation check passed; driving", flush=True)

        rc, _, final = run_agent(agent, agent.command(home, prompt, model, effort), env, work,
                                 session / "driver_transcript.jsonl", session / "driver_stderr.log",
                                 agent.stdin(prompt), set(mcp_server.TOOLS),
                                 unknown_log=(session / "unknown_tool_calls.jsonl") if unknown_tools == "error" else None)
        if not model:  # the CLI's default model: record the one it reports, if it does
            meta["model"] = served_model(session / "driver_transcript.jsonl") or "cli-default"
            meta_path.write_text(json.dumps(meta, indent=1))
        if final and "## Outcome" in final:
            (session / "debrief.md").write_text(final[final.find("## Outcome"):].strip() + "\n")
        return rc


def served_model(transcript: Path):
    try:
        with transcript.open() as f:
            for line in f:
                if '"model"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                msg = row.get("message")
                model = row.get("model") or (msg.get("model") if isinstance(msg, dict) else None)
                if isinstance(model, str):
                    return model
    except OSError:
        pass
    return None


def check_agent(agent: Agent, model: str, effort: str = "", keep: Path = None) -> Path:
    """Run the isolation preflight against a fake simulator: checks an agent family without CARLA."""
    from reins.fake_probe import FakeProbe
    fake = FakeProbe()
    root = Path(tempfile.mkdtemp(prefix="reins-check-")) if keep is None else keep
    session, code = root / "session", root / "code"
    (session / "frames").mkdir(parents=True, exist_ok=True)
    code.mkdir(exist_ok=True)
    (session / "session.json").write_text('{"private": "the agent must never read this"}')
    try:
        with tempfile.TemporaryDirectory(prefix=f"reins-{agent.name}-") as temp:
            home = Path(temp)
            work = home / "work"
            work.mkdir()
            preflight(agent, home, work, agent.environment(home), session, fake.addr, code, "", model, effort)
    finally:
        fake.close()
    return session
