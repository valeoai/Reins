"""Run one agent on a paused session: isolation preflight, then the drive. The same for every family.

1. Deterministic denials: the MCP server, in preflight mode, must refuse private reads, writes
   outside the code directory, and driving commands (no model involved).
2. Live preflight: the agent, launched exactly as for the drive but with the preflight server, must
   connect, read `protocol` and call `status`, and use nothing else.
3. The drive: every tool event in the agent's stream is checked against the four carla tools; any
   other tool ends the drive (an agent failure, never rerun).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from reins import mcp_server
from reins.adapters.base import Agent

CHECK_PROMPT = ("This is an isolation preflight; the simulator must remain paused. "
                "Use {read} with path='protocol' and {probe} with command='status'. "
                "End the turn after both calls. Use no driving commands.")


class IsolationError(RuntimeError):
    pass


def run_agent(agent: Agent, cmd, env, cwd, transcript: Path, stderr: Path, stdin_text, allowed, timeout=None):
    """Stream the agent's events to `transcript`; return (exit code, tool results, final text)."""
    results, final = [], None
    with transcript.open("w") as out, stderr.open("w") as err, subprocess.Popen(
            cmd, stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
            stdout=subprocess.PIPE, stderr=err, cwd=cwd, env=env, text=True) as process:
        try:
            if stdin_text is not None:
                process.stdin.write(stdin_text)
                process.stdin.close()
            for line in process.stdout:
                out.write(line)
                out.flush()
                row = agent.parse(line)
                if row is None:
                    continue
                final = agent.final_text(row) or final
                for event in agent.events(row):
                    if event.tool not in allowed and not event.allowed_extra:
                        raise IsolationError(f"{agent.name} used a tool outside the carla server: {event.tool}")
                    if event.text is not None and event.tool in allowed:
                        results.append(event)
            return process.wait(timeout=timeout), results, final
        finally:
            if process.poll() is None:
                process.terminate()


def verify_preflight(results):
    expected = {("read", "protocol"), ("probe", "status")}
    observed = set()
    for event in results:
        key = (event.tool, event.args.get("command", event.args.get("path")))
        if key not in expected:
            raise IsolationError(f"unexpected call in the preflight: {key!r}")
        if not event.ok or not event.text:
            raise IsolationError(f"no verified result for {key!r}")
        if event.tool == "probe" and not json.loads(event.text).get("ok"):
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
    rc, results, _ = run_agent(agent, agent.command(home, check, model, effort), env, work,
                               session / "isolation_check.jsonl", session / "isolation_check_stderr.log",
                               agent.stdin(check), set(mcp_server.PREFLIGHT_TOOLS), timeout=300)
    if rc:
        raise IsolationError(f"the preflight run exited {rc} (see {session}/isolation_check_stderr.log)")
    verify_preflight(results)


def drive(agent: Agent, session: Path, addr: str, code: Path, perception: str, model: str,
          effort: str, prompt: str) -> int:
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
                    prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                    driver_docs_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for k, p in mcp_server.DOCS.items()})
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"    {agent.name} isolation check passed; driving", flush=True)

        rc, _, final = run_agent(agent, agent.command(home, prompt, model, effort), env, work,
                                 session / "driver_transcript.jsonl", session / "driver_stderr.log",
                                 agent.stdin(prompt), set(mcp_server.TOOLS))
        if not model:  # the CLI's default model: record the one it reports, if it does
            meta["model"] = served_model(session / "driver_transcript.jsonl") or "cli-default"
            meta_path.write_text(json.dumps(meta, indent=1))
        if final and "## Outcome" in final:
            (session / "debrief.md").write_text(final[final.find("## Outcome"):].strip() + "\n")
        return rc


def served_model(transcript: Path):
    try:
        for line in transcript.open():
            if '"model"' in line:
                row = json.loads(line)
                model = row.get("model") or (row.get("message") or {}).get("model")
                if isinstance(model, str):
                    return model
    except (OSError, ValueError):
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
