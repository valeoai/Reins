"""OpenAI Codex CLI (`codex exec`), shell disabled, read-only sandbox, the `carla` MCP server only."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from reins import tokopt
from reins.adapters.base import Agent, Event, copy_secret
from reins.mcp_server import REPO, TOOLS

# Codex CLI 0.178 runs some models (GPT-6.2 Sol) in "code mode": the model writes JavaScript for an `exec` tool,
# which calls the session's tools. That JavaScript has no imports, no fetch and no file access (checked 2026-12-21:
# "unsupported import in exec", "fetch is not defined"), and every tool it calls is reported as its own item, which
# the checks see like any other. So an `exec` item itself is allowed, and so is `wait` (code mode's wait for a
# running exec to finish); what they call is checked.
CODE_MODE_TOOLS = {"exec", "wait"}


def codex_path(executable):
    """The default PATH, plus the directories of the codex launcher and of node: the npm launcher starts with
    `#!/usr/bin/env node`, and node is often outside the default PATH (/opt/node/bin in some images). The shell
    is off, so the PATH only serves that launcher."""
    node = shutil.which("node")
    dirs = [os.path.dirname(p) for p in (executable, node) if p] + os.defpath.split(os.pathsep)
    return os.pathsep.join(dict.fromkeys(d for d in dirs if d))


class Codex(Agent):
    name = "codex"
    cli = "codex"
    tool_names = {t: "carla." + t for t in ("probe", "read", "write_script", "run_script", "write_mission_log")}

    def logged_in(self):
        home = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))
        return bool(os.environ.get("OPENAI_API_KEY")) or (home / "auth.json").is_file()

    def environment(self, home):
        codex_home = home / ".codex"
        codex_home.mkdir(exist_ok=True)
        source = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "auth.json"
        if source.is_file():
            copy_secret(source, codex_home / "auth.json")
        env = {"HOME": str(home), "CODEX_HOME": str(codex_home), "PATH": codex_path(shutil.which(self.cli)),
               "TMPDIR": str(home), "LANG": "C.UTF-8"}
        if os.environ.get("OPENAI_API_KEY"):
            env["OPENAI_API_KEY"] = os.environ["OPENAI_API_KEY"]
        return env

    def prepare(self, home, work, mcp_argv, allowed):
        # JSON strings and string arrays are also valid TOML for these values. Tool restriction is
        # enforced by the server itself (preflight mode exposes only probe status and read).
        (home / ".codex").mkdir(exist_ok=True)
        tok = tokopt.parse()
        extra_top = ""
        if tok.autocompact_limit > 0:
            extra_top += f"model_auto_compact_token_limit = {tok.autocompact_limit}\n"
        extra_features = ""
        if tok.codex_yield:
            extra_features += f"\n[features.code_mode]\ndefault_exec_yield_time_ms = {tokopt.DEFAULT_CODEX_YIELD_MS}\n"
        extra_env = ""
        if tok.spec:
            extra_env += f"REINS_TOKOPT = {json.dumps(tok.spec)}\n"
        (home / ".codex/config.toml").write_text(f"""web_search = "disabled"
cli_auth_credentials_store = "file"
suppress_unstable_features_warning = true
{extra_top}
[agents]
enabled = false

[features]
shell_tool = false
unified_exec = false
multi_agent_v2 = false
apps = false
skip_host_skill_discovery = true
view_image = false
image_generation = false
sleep_tool = false
goals = false
{extra_features}
[mcp_servers.carla]
command = {json.dumps(sys.executable)}
args = {json.dumps(mcp_argv)}
required = true
default_tools_approval_mode = "approve"
tool_timeout_sec = 300

[mcp_servers.carla.env]
PYTHONPATH = {json.dumps(str(REPO))}
PYTHONDONTWRITEBYTECODE = "1"
{extra_env}""")

    def command(self, home, prompt, model, effort):
        cmd = [shutil.which(self.cli) or self.cli, "-a", "never", "exec", "--sandbox", "read-only",
               "--ephemeral", "--skip-git-repo-check", "--ignore-rules", "--strict-config",
               "--cd", str(home / "work"), *(["--model", model] if model else []), "--json", "-"]
        if effort:
            cmd[1:1] = ["-c", f"model_reasoning_effort={json.dumps(effort)}"]
        return cmd

    def stdin(self, prompt):
        return prompt

    def events(self, row):
        if row.get("type") not in {"item.started", "item.completed"}:
            return
        item = row.get("item")
        if not isinstance(item, dict):
            return
        item_type = item.get("type")
        if item_type in {"agent_message", "reasoning", "error"}:
            return
        if item_type == "tool_call" and item.get("tool") in CODE_MODE_TOOLS:
            return
        if item_type != "mcp_tool_call" or item.get("server") != "carla":
            label = item_type if isinstance(item_type, str) and item_type else "unknown"
            if label == "tool_call" and isinstance(item.get("tool"), str) and item.get("tool"):
                label = f"tool_call:{item['tool']}"
            elif label in TOOLS:
                label = f"external:{label}"
            yield Event(label)
            return
        tool = item.get("tool")
        if not isinstance(tool, str) or not tool:
            yield Event("external:missing_tool")
            return
        raw_args = item.get("arguments")
        args = raw_args if isinstance(raw_args, dict) else {}
        if row["type"] == "item.started":
            yield Event(tool, args)
            return
        raw_result = item.get("result")
        result = raw_result if isinstance(raw_result, dict) else {}
        blocks = result.get("content") or []
        texts = [b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text"]
        yield Event(tool, args, text="".join(texts),
                    ok=item.get("status") == "completed" and not result.get("isError"))

    def final_text(self, row):
        item = row.get("item")
        if isinstance(item, dict) and row.get("type") == "item.completed" and item.get("type") == "agent_message":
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
        if row.get("type") == "turn.completed":
            u = row.get("usage")
            if isinstance(u, dict):
                ctx = int(u.get("input_tokens", 0) or 0)
                if ctx > 0:
                    return ctx
        return None
