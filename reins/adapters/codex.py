"""OpenAI Codex CLI (`codex exec`), shell disabled, read-only sandbox, the `carla` MCP server only."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from reins.adapters.base import Agent, Event
from reins.mcp_server import REPO


class Codex(Agent):
    name = "codex"
    cli = "codex"
    tool_names = {t: "carla." + t for t in ("probe", "read", "write_script", "run_script", "write_mission_log")}

    def __init__(self):
        self._est_ctx_tokens = 0
        self._prompt_tokens = 0

    def logged_in(self):
        home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        return bool(os.environ.get("OPENAI_API_KEY")) or (home / "auth.json").is_file()

    def environment(self, home):
        codex_home = home / ".codex"
        codex_home.mkdir(exist_ok=True)
        source = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
        if source.is_file():
            shutil.copyfile(source, codex_home / "auth.json")
            (codex_home / "auth.json").chmod(0o600)
        env = {"HOME": str(home), "CODEX_HOME": str(codex_home), "PATH": os.defpath,
               "TMPDIR": str(home), "LANG": "C.UTF-8"}
        if os.environ.get("OPENAI_API_KEY"):
            env["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"]
        return env

    def prepare(self, home, work, mcp_argv, allowed):
        # JSON strings and string arrays are also valid TOML for these values. Tool restriction is
        # enforced by the server itself (preflight mode exposes only probe status and read).
        (home / ".codex").mkdir(exist_ok=True)
        (home / ".codex/config.toml").write_text(f"""web_search = "disabled"
cli_auth_credentials_store = "file"
suppress_unstable_features_warning = true

[agents]
enabled = false

[features]
shell_tool = false
unified_exec = false
multi_agent_v2 = false
apps = false
skip_host_skill_discovery = true

[mcp_servers.carla]
command = {json.dumps(sys.executable)}
args = {json.dumps(mcp_argv)}
required = true
default_tools_approval_mode = "approve"
tool_timeout_sec = 300

[mcp_servers.carla.env]
PYTHONPATH = {json.dumps(str(REPO))}
PYTHONDONTWRITEBYTECODE = "1"
""")

    def command(self, home, prompt, model, effort):
        cmd = [shutil.which(self.cli) or self.cli, "-a", "never", "exec", "--sandbox", "read-only",
               "--ephemeral", "--skip-git-repo-check", "--ignore-rules", "--strict-config",
               "--cd", str(home / "work"), *(["--model", model] if model else []), "--json", "-"]
        if effort:
            cmd[1:1] = ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
        return cmd

    def stdin(self, prompt):
        # Seed running context estimate (codex exec --json only emits exact usage at turn.completed).
        self._prompt_tokens = max(1, len(prompt) // 4) + 1000
        self._est_ctx_tokens = self._prompt_tokens
        return prompt

    def events(self, row):
        if row.get("type") not in {"item.started", "item.completed"}:
            return
        item = row.get("item", {})
        if item.get("type") in {"agent_message", "reasoning", "error"}:
            return
        if item.get("type") != "mcp_tool_call" or item.get("server") != "carla":
            yield Event(item.get("type", "unknown"))
            return
        args = item.get("arguments") or {}
        if row["type"] == "item.started":
            yield Event(item["tool"], args)
            return
        result = item.get("result") or {}
        texts = [b.get("text", "") for b in result.get("content", []) if b.get("type") == "text"]
        yield Event(item["tool"], args, text="".join(texts),
                    ok=item.get("status") == "completed" and not result.get("isError"))

    def final_text(self, row):
        item = row.get("item", {})
        if row.get("type") == "item.completed" and item.get("type") == "agent_message":
            return item.get("text")
        return None

    def usage(self, row):
        if row.get("type") == "turn.completed":
            u = row.get("usage")
            if isinstance(u, dict) and u:
                return {
                    "input_tokens": int(u.get("input_tokens", 0) or 0),
                    "cached_input_tokens": int(u.get("cached_input_tokens", 0) or 0),
                    "output_tokens": int(u.get("output_tokens", 0) or 0),
                    "reasoning_output_tokens": int(u.get("reasoning_output_tokens", 0) or 0),
                }
        return None

    def context_tokens(self, row):
        rtype = row.get("type")
        if rtype in {"thread.started", "turn.started"}:
            self._est_ctx_tokens = self._prompt_tokens
            return self._est_ctx_tokens or None
        # Prefer exact per-step usage if a Codex CLI version emits it mid-turn.
        u = row.get("usage")
        if isinstance(u, dict) and rtype not in {"turn.completed"}:
            exact = int(u.get("input_tokens", 0) or 0)
            if exact > 0:
                self._est_ctx_tokens = exact
                return exact
        if rtype == "item.completed":
            item = row.get("item") or {}
            itype = item.get("type")
            delta = 0
            if itype in {"agent_message", "reasoning"}:
                delta += len(str(item.get("text") or "")) // 4
            elif itype == "mcp_tool_call":
                delta += len(json.dumps(item.get("arguments") or {})) // 4
                for block in (item.get("result") or {}).get("content") or []:
                    if not isinstance(block, dict):
                        continue
                    btype = block.get("type")
                    if btype == "text":
                        delta += len(str(block.get("text") or "")) // 4
                    elif btype == "image":
                        delta += 1600
            if delta > 0:
                self._est_ctx_tokens += delta
                return self._est_ctx_tokens
        return None
