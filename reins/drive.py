"""Run one agent on a paused session: isolation preflight, then the drive. The same for every family.

1. Deterministic denials: the MCP server, in both preflight and drive modes, must refuse private
   reads, writes/runs outside the code directory, symlink escapes, and driving commands (no model).
2. Live preflight: the agent, launched exactly as for the drive but with the preflight server, must
   connect, read `protocol` and call `status`, and use nothing else.
3. The drive: every tool event in the agent's stream is checked against the four carla tools; any
   other tool ends the drive (an agent failure, never rerun).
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

from reins import mcp_server, prompt as prompt_mod
from reins.adapters.base import Agent
from reins.client import ProbeClient

CHECK_PROMPT = ("This is an isolation preflight; the simulator must remain paused. "
                "Use {read} with path='protocol' and {probe} with command='status'. "
                "End the turn after both calls. Use no driving commands.")


class IsolationError(RuntimeError):
    pass


_ALLOWED_INIT_META_TOOLS = frozenset({"ToolSearch"})


def _check_init_tools(agent: Agent, row: dict, allowed) -> None:
    """If the CLI emits an init tool list (e.g. Claude system/init), verify no extra tools are exposed."""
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


def run_agent(agent: Agent, cmd, env, cwd, transcript: Path, stderr: Path, stdin_text, allowed, timeout=None,
              usage_out=None, context_file: Path | None = None):
    """Stream the agent's events to `transcript`; return (exit code, tool results, final text)."""
    results, final = [], None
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
            _check_init_tools(agent, row, allowed)
            final = agent.final_text(row) or final
            if context_file is not None:
                ctx = agent.context_tokens(row)
                if ctx:
                    tmp_cf = context_file.with_suffix(".tmp")
                    tmp_cf.write_text(str(ctx))
                    os.replace(tmp_cf, context_file)
            if usage_out is not None:
                u = agent.usage(row)
                if u:
                    usage_out.update(u)
            for event in agent.events(row):
                if event.tool not in allowed and not event.allowed_extra:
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
          effort: str, prompt: str, direct_read: bool = False) -> int:
    session, code = session.resolve(), code.resolve()
    with tempfile.TemporaryDirectory(prefix=f"reins-{agent.name}-") as temp:
        home = Path(temp)
        work = home / "work"
        work.mkdir()
        env = agent.environment(home)
        env.pop("REINS_DECISION_API_KEY", None)
        preflight(agent, home, work, env, session, addr, code, perception, model, effort)

        allowlist = (home / "image_allowlist.txt") if (direct_read and agent.name == "gemini") else None
        agent.prepare(home, work, mcp_server.command(session, addr, code, perception, image_allowlist=allowlist),
                      mcp_server.TOOLS)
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


def _list_user_code(code: Path) -> list[str]:
    files = []
    for p in sorted(code.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(code)
        if rel.parts[0] in ("lib", "__pycache__") or rel.name == mcp_server.MISSION_LOG_FILE:
            continue
        files.append(rel.as_posix())
    return files


def _probe_call(addr: str, command: str, **kwargs):
    client = ProbeClient(addr)
    try:
        return client.call(command, **kwargs)
    except (OSError, EOFError, ValueError):
        return None
    finally:
        client.close()


def _fetch_percept(addr: str):
    return _probe_call(addr, "percept")


def _probe_alive(addr: str) -> bool:
    reply = _probe_call(addr, "status")
    return bool(reply and reply.get("ok"))


def drive_stateless(agent: Agent, session: Path, addr: str, code: Path, perception: str, model: str,
                    effort: str, prefix: str, continuation_prefix: str = "", max_context: int = 90_000,
                    direct_read: bool = False, max_spawns: int = 200,
                    lazy_cruise_cmd: str = "", auto_plan: bool = False,
                    code_mode: bool = False) -> int:
    """Drive a map-first route by respawning a fresh agent whenever context reaches max_context.

    When `lazy_cruise_cmd` is set (e.g. "flexfuser_cruise" or "tfv6_cruise" under --guarded-cruise
    with decision/exception guard modes), System 1 + System 1.5 drive from step 0 first; System 2
    (and its preflight) is spawned lazily ONLY if a guard wakes it before route_end.
    """
    session, code = session.resolve(), code.resolve()
    ticks_dir = session / "ticks"
    logs_dir = session / "mission_logs"
    ticks_dir.mkdir(exist_ok=True)
    logs_dir.mkdir(exist_ok=True)
    cont_prefix = continuation_prefix or prefix
    (session / "prompt_static_prefix.txt").write_text(prefix)
    (session / "prompt_continuation_prefix.txt").write_text(cont_prefix)
    combined_transcript = session / "driver_transcript.jsonl"
    combined_stderr = session / "driver_stderr.log"
    combined_transcript.write_text("")
    combined_stderr.write_text("")

    meta_path = session / "driver.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    recent_history: list[dict] = []
    cached_percept = None
    if lazy_cruise_cmd:
        while True:
            cruise_reply = _probe_call(
                addr, lazy_cruise_cmd, max_ticks=1800, percept=True,
                why="initial guarded S1+S1.5 cruise (lazy System-2 spawn)",
            )
            if cruise_reply is None or not cruise_reply.get("ok"):
                meta.update(
                    agent=agent.name, agent_cli=agent.version(), model=model or "lazy-skipped",
                    reasoning_effort=effort or "model-default", isolation_check="skipped_s2_not_needed",
                    mode="map_chunked_context", max_context=max_context,
                    direct_read=bool(direct_read and agent.name == "gemini"),
                    lazy_s2_spawn=True, lazy_s2_skipped=True,
                    num_spawns=0, token_usage={}, per_spawn_usage=[],
                    prompt_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                    continuation_prefix_sha256=hashlib.sha256(cont_prefix.encode()).hexdigest(),
                    driver_docs_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for k, p in mcp_server.DOCS.items()},
                )
                meta_path.write_text(json.dumps(meta, indent=1))
                return 0
            recent_history = (recent_history + [{
                "command": lazy_cruise_cmd,
                "arguments": {"max_ticks": 1800, "percept": True, "why": "initial guarded S1+S1.5 cruise"},
                "result": cruise_reply.get("result"),
                "status": cruise_reply.get("status"),
            }])[-3:]
            reason = (cruise_reply.get("result") or {}).get("reason")
            if reason == "route_end":
                meta.update(
                    agent=agent.name, agent_cli=agent.version(), model=model or "lazy-skipped",
                    reasoning_effort=effort or "model-default", isolation_check="skipped_s2_not_needed",
                    mode="map_chunked_context", max_context=max_context,
                    direct_read=bool(direct_read and agent.name == "gemini"),
                    lazy_s2_spawn=True, lazy_s2_skipped=True,
                    num_spawns=0, token_usage={}, per_spawn_usage=[],
                    prompt_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                    continuation_prefix_sha256=hashlib.sha256(cont_prefix.encode()).hexdigest(),
                    driver_docs_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                        for k, p in mcp_server.DOCS.items()},
                )
                meta_path.write_text(json.dumps(meta, indent=1))
                print(f"    {lazy_cruise_cmd} reached route_end without waking System 2 (0 S2 tokens)", flush=True)
                return 0
            if reason == "ticks":
                continue
            if cruise_reply.get("frames_dir"):
                cached_percept = {k: v for k, v in cruise_reply.items()
                                  if k not in ("result", "_reins_tick_done", "_reins_handoff")}
            tc = (cruise_reply.get("result") or {}).get("tfv6_cruise") or {}
            print(f"    {lazy_cruise_cmd} woke System 2 ({reason}: {tc.get('trigger_detail', '')[:120]})", flush=True)
            break

    with tempfile.TemporaryDirectory(prefix=f"reins-{agent.name}-") as temp:
        home = Path(temp)
        work = home / "work"
        work.mkdir()
        env = agent.environment(home)
        env.pop("REINS_DECISION_API_KEY", None)
        preflight(agent, home, work, env, session, addr, code, perception, model, effort)

        initial_percept_path = home / "initial_percept.json"
        step_state_path = home / "step_state.json"
        context_file_path = home / "context_tokens.txt"
        allowlist = (home / "image_allowlist.txt") if (direct_read and agent.name == "gemini") else None
        use_code_mode = bool(code_mode and "exec" in agent.tool_names)
        mcp_argv = mcp_server.command(
            session, addr, code, perception,
            mission_log=True, max_context=max_context, context_file=context_file_path,
            initial_percept=initial_percept_path, step_state=step_state_path,
            image_allowlist=allowlist, auto_plan=auto_plan, code_mode=use_code_mode,
        )
        tools_tuple = (*mcp_server.TOOLS_WITH_MISSION_LOG, "exec") if use_code_mode else mcp_server.TOOLS_WITH_MISSION_LOG
        allowed = set(tools_tuple)
        agent.prepare(home, work, mcp_argv, tools_tuple)

        meta.update(
            agent=agent.name, agent_cli=agent.version(), model=model,
            reasoning_effort=effort or "model-default", isolation_check="passed",
            mode="map_chunked_context", max_context=max_context, direct_read=bool(allowlist),
            auto_plan=bool(auto_plan), code_mode=use_code_mode,
            lazy_s2_spawn=bool(lazy_cruise_cmd), lazy_s2_skipped=False,
            prompt_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
            continuation_prefix_sha256=hashlib.sha256(cont_prefix.encode()).hexdigest(),
            driver_docs_sha256={k: hashlib.sha256(p.read_bytes()).hexdigest()
                                for k, p in mcp_server.DOCS.items()},
        )
        meta_path.write_text(json.dumps(meta, indent=1))
        print(f"    {agent.name} isolation check passed; driving (chunked max_context={max_context}, direct_read={bool(allowlist)}, auto_plan={bool(auto_plan)}, code_mode={use_code_mode})",
              flush=True)

        no_advance_streak = 0
        reminder = ""
        tot_usage: dict[str, int] = {}
        per_spawn_usage: list[dict] = []
        last_rc = 0
        final_debrief = None

        for spawn_idx in range(max_spawns):
            percept_reply = cached_percept if (isinstance(cached_percept, dict) and cached_percept.get("frames_dir")) else _fetch_percept(addr)
            cached_percept = None
            if percept_reply is None or not percept_reply.get("ok"):
                last_rc = 0
                break
            if auto_plan:
                percept_reply = mcp_server.augment_percept_with_auto_plan(percept_reply)
            initial_percept_path.write_text(json.dumps(percept_reply, separators=(",", ":")))
            if step_state_path.exists():
                step_state_path.unlink()
            context_file_path.write_text("0")

            mission_path = code / mcp_server.MISSION_LOG_FILE
            mission_text = mission_path.read_text() if mission_path.is_file() else ""
            active_prefix = prefix if spawn_idx == 0 else cont_prefix
            full_prompt, suffix = prompt_mod.build_map_stateless_tick(
                active_prefix, spawn_idx, percept_reply, mission_text, recent_history,
                _list_user_code(code), code_dir=str(code), reminder=reminder,
            )
            (ticks_dir / f"spawn_{spawn_idx:03d}_suffix.txt").write_text(suffix)

            t_jsonl = ticks_dir / f"spawn_{spawn_idx:03d}.jsonl"
            t_stderr = ticks_dir / f"spawn_{spawn_idx:03d}_stderr.log"
            spawn_usage: dict[str, int] = {}
            rc, _, final = run_agent(
                agent, agent.command(home, full_prompt, model, effort), env, work,
                t_jsonl, t_stderr, agent.stdin(full_prompt), allowed,
                usage_out=spawn_usage, context_file=context_file_path,
            )
            last_rc = rc
            with combined_transcript.open("a") as ct:
                ct.write(t_jsonl.read_text())
            with combined_stderr.open("a") as ce:
                ce.write(t_stderr.read_text())

            if mission_path.is_file():
                (logs_dir / f"spawn_{spawn_idx:03d}.md").write_text(mission_path.read_text())

            for k, v in spawn_usage.items():
                tot_usage[k] = tot_usage.get(k, 0) + v
            step_num = (percept_reply.get("status") or {}).get("step")
            per_spawn_usage.append({"spawn": spawn_idx, "sim_step": step_num, "rc": rc, **spawn_usage})

            if final and "## Outcome" in final:
                final_debrief = final[final.find("## Outcome"):].strip() + "\n"

            state = json.loads(step_state_path.read_text()) if step_state_path.is_file() else None
            if state and state.get("advances", 0) > 0:
                no_advance_streak = 0
                reminder = ""
                hist = state.get("history") or [{
                    "command": state.get("command"),
                    "arguments": state.get("arguments"),
                    "result": (state.get("reply") or {}).get("result"),
                    "status": (state.get("reply") or {}).get("status"),
                }]
                recent_history = (recent_history + hist)[-3:]
                closing_reply = state.get("reply") or {}
                reason = (closing_reply.get("result") or {}).get("reason")
                if reason == "route_end":
                    last_rc = 0
                    break
                if closing_reply.get("frames_dir"):
                    cached_percept = {k: v for k, v in closing_reply.items()
                                      if k not in ("result", "_reins_tick_done", "_reins_handoff")}
            else:
                if not _probe_alive(addr):
                    last_rc = 0
                    break
                no_advance_streak += 1
                if no_advance_streak >= 3:
                    print(f"    chunk spawn {spawn_idx} failed to advance 3 times in a row (rc={rc}); aborting",
                          flush=True)
                    last_rc = rc or 1
                    break
                reminder = ("Your previous spawn ended without issuing an advancing command. "
                            "You MUST call an advancing probe command (e.g. apply_plan or hold) this turn.")

        if not model:
            meta["model"] = served_model(combined_transcript) or "cli-default"
        meta["num_spawns"] = len(per_spawn_usage)
        meta["token_usage"] = tot_usage
        meta["per_spawn_usage"] = per_spawn_usage
        meta_path.write_text(json.dumps(meta, indent=1))
        if final_debrief:
            (session / "debrief.md").write_text(final_debrief)
        return last_rc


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
