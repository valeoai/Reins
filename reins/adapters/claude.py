"""Claude Code (`claude -p`), with every built-in tool disabled and the `carla` MCP server only."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from reins.adapters.base import Agent, Event
from reins.mcp_server import REPO

PREFIX = "mcp__carla__"


class Claude(Agent):
    name = "claude"
    cli = "claude"
    tool_names = {t: PREFIX + t for t in ("probe", "read", "write_script", "run_script", "write_mission_log")}

    def __init__(self):
        self._calls = {}

    def logged_in(self):
        return bool(os.environ.get("ANTHROPIC_API_KEY")) or (Path.home() / ".claude").is_dir()

    def environment(self, home):
        # Claude Code keeps its login under the real HOME; isolation comes from the flags in command():
        # no built-in tools, no settings, CLAUDE.md or memory from anywhere, and only this MCP server.
        env = dict(os.environ)
        env.update(TMPDIR=str(home), LANG="C.UTF-8")
        return env

    def prepare(self, home, work, mcp_argv, allowed):
        self._allowed = [PREFIX + t for t in allowed]
        config = {"mcpServers": {"carla": {
            "type": "stdio", "command": sys.executable, "args": mcp_argv,
            "env": {"PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}}}}
        (home / "mcp.json").write_text(json.dumps(config, indent=1))

    def command(self, home, prompt, model, effort):
        # --setting-sources "" is load-bearing: it also stops CLAUDE.md and memory from being loaded.
        cmd = [self.cli, "-p", prompt, *(["--model", model] if model else []), "--output-format", "stream-json", "--verbose",
               "--mcp-config", str(home / "mcp.json"), "--strict-mcp-config",
               "--setting-sources", "", "--tools", "",
               "--allowedTools", ",".join(self._allowed), "--permission-mode", "dontAsk",
               "--disable-slash-commands", "--no-session-persistence"]
        if effort:
            cmd.extend(["--effort", effort])
        if os.environ.get("REINS_AUTOCOMPACT"):
            cmd.extend(["--autocompact", os.environ["REINS_AUTOCOMPACT"]])
        return cmd

    def events(self, row):
        message = row.get("message")
        if not isinstance(message, dict):
            return
        for block in message.get("content") or []:
            if not isinstance(block, dict):
                continue
            if block.get("type") == "tool_use":
                name = block.get("name", "")
                tool = name[len(PREFIX):] if name.startswith(PREFIX) else name
                self._calls[block.get("id")] = (tool, block.get("input") or {})
                yield Event(tool, block.get("input") or {})
            elif block.get("type") == "tool_result" and block.get("tool_use_id") in self._calls:
                tool, args = self._calls[block["tool_use_id"]]
                body = block.get("content")
                if isinstance(body, list):
                    body = "".join(b.get("text", "") for b in body if isinstance(b, dict))
                yield Event(tool, args, text=str(body or ""), ok=not block.get("is_error"))

    def final_text(self, row):
        return row.get("result") if row.get("type") == "result" else None

    def usage(self, row):
        if row.get("type") == "result":
            u = row.get("usage")
            if isinstance(u, dict) and u:
                return {
                    "input_tokens": int(u.get("input_tokens", 0) or 0),
                    "cache_creation_input_tokens": int(u.get("cache_creation_input_tokens", 0) or 0),
                    "cache_read_input_tokens": int(u.get("cache_read_input_tokens", 0) or 0),
                    "output_tokens": int(u.get("output_tokens", 0) or 0),
                }
        return None

    def context_tokens(self, row):
        if row.get("type") == "assistant":
            u = (row.get("message") or {}).get("usage") or {}
            ctx = (
                int(u.get("input_tokens", 0) or 0)
                + int(u.get("cache_creation_input_tokens", 0) or 0)
                + int(u.get("cache_read_input_tokens", 0) or 0)
            )
            if ctx > 0:
                return ctx
        return None
