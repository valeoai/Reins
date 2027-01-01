"""Qwen Code (`qwen -p`) against an OpenAI-compatible endpoint (e.g. a local vLLM), the `carla` MCP server only.

Qwen Code is the Qwen team's own agent CLI, the open-weights counterpart of Claude Code / Codex /
Antigravity. Built-in tools are excluded, startup auto-discovery is off (--bare), and only the
`carla` server's tools are allowed; anything else is declined by the non-interactive default
approval mode and ends the drive in drive.py.

Endpoint: REINS_OPENAI_BASE_URL (default http://127.0.0.1:8000/v1) and REINS_OPENAI_API_KEY
(default "EMPTY"). --model is the served model name (e.g. qwen3.8-27b).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

from reins.adapters.base import Agent, Event
from reins.mcp_server import REPO

PREFIX = "mcp__carla__"
DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"

# Qwen Code's built-in tools (registry names), all excluded.
BUILTIN_TOOLS = (
    "run_shell_command", "read_file", "read_many_files", "write_file", "edit", "replace", "glob",
    "grep_search", "search_file_content", "list_directory", "web_fetch", "web_search", "google_web_search",
    "save_memory", "todo_write", "get_goal", "update_goal", "task", "agent", "exit_plan_mode", "skill", "lsp", "ask_user_question",
)


class Qwen(Agent):
    name = "qwen"
    cli = "qwen"
    tool_names = {t: PREFIX + t for t in ("probe", "read", "write_script", "run_script")}

    def __init__(self):
        self._calls = {}
        self._allowed = []

    @staticmethod
    def base_url() -> str:
        return os.environ.get("REINS_OPENAI_BASE_URL", DEFAULT_BASE_URL)

    def logged_in(self):
        return True  # a local endpoint needs no login; `reins check-agent qwen` checks it answers

    def environment(self, home):
        path_parts = []
        for exe in (self.cli, "node"):
            found = shutil.which(exe)
            if found and str(Path(found).parent) not in path_parts:
                path_parts.append(str(Path(found).parent))
        path_parts.append(os.defpath)
        return {
            "HOME": str(home), "PATH": os.pathsep.join(path_parts), "TMPDIR": str(home), "LANG": "C.UTF-8",
            "OPENAI_API_KEY": os.environ.get("REINS_OPENAI_API_KEY", "EMPTY"),
            "OPENAI_BASE_URL": self.base_url(),
            "QWEN_CODE_DISABLE_TELEMETRY": "1", "NO_COLOR": "1",
        }

    def prepare(self, home, work, mcp_argv, allowed):
        self._calls.clear()
        self._allowed = [PREFIX + t for t in allowed]
        (home / ".qwen").mkdir(exist_ok=True)
        (home / ".qwen/settings.json").write_text(json.dumps({
            "security": {"auth": {"selectedType": "openai"}, "folderTrust": {"enabled": False}},
            "privacy": {"usageStatisticsEnabled": False},
            "telemetry": {"enabled": False},
            "general": {"checkpointing": {"enabled": False}, "disableAutoUpdate": True},
            "tools": {"exclude": list(BUILTIN_TOOLS)},
            "context": {"fileName": "__reins_no_context_file__.md"},
        }, indent=1))
        (home / "mcp.json").write_text(json.dumps({"mcpServers": {"carla": {
            "command": sys.executable, "args": mcp_argv, "cwd": str(REPO),
            "env": {"PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"},
            "timeout": 300000, "trust": True, "includeTools": list(allowed)}}}, indent=1))

    def command(self, home, prompt, model, effort):
        return [self.cli, "--bare", *(["--model", model] if model else []), "--auth-type", "openai",
                "--openai-base-url", self.base_url(),
                "--output-format", "stream-json", "--mcp-config", str(home / "mcp.json"),
                "--allowed-mcp-server-names", "carla", "--exclude-tools", *BUILTIN_TOOLS,
                "--allowed-tools", *self._allowed, "--approval-mode", "default",
                "--chat-recording", "false", "--prompt", prompt]

    def events(self, row):
        message = row.get("message")
        if not isinstance(message, dict):
            return
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "tool_use":
                name = str(block.get("name") or "")
                tool = name[len(PREFIX):] if name.startswith(PREFIX) else f"external:{name}"
                args = block.get("input") if isinstance(block.get("input"), dict) else {}
                if block.get("id") is not None:
                    self._calls[block["id"]] = (tool, args)
                yield Event(tool, args)
            elif btype == "tool_result":
                call_id = block.get("tool_use_id")
                if call_id in self._calls:
                    tool, args = self._calls.pop(call_id)
                    body = block.get("content")
                    if isinstance(body, list):
                        body = "".join(b.get("text", "") for b in body if isinstance(b, dict))
                    yield Event(tool, args, text=str(body or ""), ok=not block.get("is_error"))

    def final_text(self, row):
        return row.get("result") if row.get("type") == "result" else None
