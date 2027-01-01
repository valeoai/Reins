"""Qwen Code (`qwen -p`) against an OpenAI-compatible endpoint (e.g. a local vLLM), the `carla` MCP server only.

Qwen Code is the Qwen team's own agent CLI, the open-weights counterpart of Claude Code / Codex /
Antigravity. Built-in tools are excluded, HOME is a fresh temporary directory, and only the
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
DEFAULT_CONTEXT_WINDOW = 196608  # must match the server's --max-model-len

# Qwen Code's built-in tools (registry names), all excluded.
BUILTIN_TOOLS = (
    "run_shell_command", "read_file", "read_many_files", "write_file", "edit", "replace", "glob",
    "grep_search", "search_file_content", "list_directory", "web_fetch", "web_search", "google_web_search",
    "save_memory", "todo_write", "get_goal", "update_goal",
    "cron_list", "cron_create", "cron_delete", "loop_wakeup", "read_mcp_resource", "list_agents", "send_message",
    "report_findings", "record_artifact", "task_stop", "enter_worktree", "exit_worktree", "search_memory",
    "manage_memory", "tool_call", "tool_search", "prune_tool_result", "get_context_remaining", "task", "agent", "exit_plan_mode", "skill", "lsp", "ask_user_question",
)


class Qwen(Agent):
    name = "qwen"
    cli = "qwen"
    tool_names = {t: PREFIX + t for t in ("probe", "read", "write_script", "run_script", "write_mission_log")}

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
            # no background side-queries to the model (memory extraction / consolidation / skills)
            "memory": {"enableManagedAutoMemory": False, "enableManagedAutoDream": False,
                       "enableAutoSkill": False},
            "telemetry": {"enabled": False},
            "general": {"checkpointing": {"enabled": False}, "disableAutoUpdate": True},
            # Qwen Code's model table (models.dev snapshot) may not know a locally served name, and it
            # then replaces every image with a text placeholder: declare vision and the served context.
            "model": {"generationConfig": {
                "modalities": {"image": True}, "splitToolMedia": True,
                # A local server may queue a request while another drive holds the KV cache: wait for
                # it rather than time out (the default idle guard ends a queued stream).
                "timeout": 1_800_000, "streamIdleTimeoutMs": 1_200_000, "maxRetries": 10,
                "contextWindowSize": int(os.environ.get("REINS_CONTEXT_WINDOW", DEFAULT_CONTEXT_WINDOW))}},
            # Deliver documents and probe replies whole, as the other families get them (the default
            # persists outputs over 25k characters to a file the agent may not read).
            "tools": {"exclude": list(BUILTIN_TOOLS), "truncateToolOutputThreshold": -1,
                      "toolOutputBatchBudget": -1},
            "context": {"fileName": "__reins_no_context_file__.md"},
        }, indent=1))
        (home / "mcp.json").write_text(json.dumps({"mcpServers": {"carla": {
            "command": sys.executable, "args": mcp_argv, "cwd": str(REPO),
            "env": {"PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"},
            "timeout": 300000, "trust": True, "includeTools": list(allowed)}}}, indent=1))

    def command(self, home, prompt, model, effort):
        # No --bare: it also skips ~/.qwen/settings.json (vision, context, truncation). HOME is a fresh
        # temporary directory, so there is nothing else to discover; the preflight checks the tools.
        log_dir = os.environ.get("REINS_QWEN_LOG_DIR")  # debugging: record the raw API requests
        logging = ["--openai-logging", "--openai-logging-dir", log_dir] if log_dir else []
        return [self.cli, *(["--model", model] if model else []), "--auth-type", "openai", *logging,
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

    # Token accounting for the stateless mission-log mode (--max-context): Qwen Code reports the turn's
    # prompt size on the first assistant row of a turn and cumulative totals on the result row.
    def usage(self, row):
        if row.get("type") == "result":
            u = row.get("usage")
            if isinstance(u, dict) and u:
                return {
                    "input_tokens": int(u.get("input_tokens", 0) or 0),
                    "cache_read_input_tokens": int(u.get("cache_read_input_tokens", 0) or 0),
                    "output_tokens": int(u.get("output_tokens", 0) or 0),
                }
        return None

    def context_tokens(self, row):
        if row.get("type") == "assistant":
            u = (row.get("message") or {}).get("usage") or {}
            ctx = int(u.get("input_tokens", 0) or 0) + int(u.get("cache_read_input_tokens", 0) or 0)
            if ctx > 0:
                return ctx
        return None
