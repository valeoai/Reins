"""Claude Code (`claude -p`), with every built-in tool disabled and the `carla` MCP server only."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from reins.adapters.base import Agent, Event
from reins.mcp_server import REPO

PREFIX = "mcp__carla__"
_TOOL_USE_TYPES = ("tool_use", "server_tool_use", "mcp_tool_use")


class Claude(Agent):
    name = "claude"
    cli = "claude"
    tool_names = {t: PREFIX + t for t in ("probe", "read", "write_script", "run_script", "write_mission_log")}

    def __init__(self):
        self._calls = {}
        self._allowed = []

    def logged_in(self):
        if (
            os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("CLAUDE_CODE_OAUTH_TOKEN")
        ):
            return True
        cfg_dir = os.environ.get("CLAUDE_CONFIG_DIR")
        claude_dir = Path(cfg_dir).expanduser() if cfg_dir else (Path.home() / ".claude")
        for cred in (claude_dir / ".credentials.json", claude_dir / "credentials.json"):
            try:
                if cred.is_file() and cred.stat().st_size > 0:
                    return True
            except OSError:
                pass
        claude_json = (claude_dir / ".claude.json") if cfg_dir else (Path.home() / ".claude.json")
        if claude_json.is_file():
            try:
                data = json.loads(claude_json.read_text())
                if isinstance(data, dict) and data.get("oauthAccount"):
                    return True
            except (OSError, ValueError):
                pass
        return False

    def environment(self, home):
        # Claude Code keeps its login under the real HOME; build a minimal allowlisted environment
        # rather than forwarding os.environ (which would leak unrelated API keys and tokens).
        env = {
            "HOME": os.environ.get("HOME", str(Path.home())),
            "PATH": os.environ.get("PATH", os.defpath),
            "TMPDIR": str(home),
            "LANG": "C.UTF-8",
        }
        for key in (
            "TERM", "USER", "LOGNAME",
            "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CONFIG_DIR",
            "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
            "http_proxy", "https_proxy", "no_proxy",
            "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE",
            "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
            "XDG_RUNTIME_DIR", "DBUS_SESSION_BUS_ADDRESS",
        ):
            val = os.environ.get(key)
            if val:
                env[key] = val
        for key, val in os.environ.items():
            if (key.startswith("LC_") or key.startswith("CLAUDE_CODE_")) and val:
                env[key] = val
        return env

    def prepare(self, home, work, mcp_argv, allowed):
        self._calls.clear()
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
            btype = block.get("type")
            if btype in _TOOL_USE_TYPES:
                name = block.get("name") or ""
                if not isinstance(name, str):
                    name = str(name)
                tool = name[len(PREFIX):] if name.startswith(PREFIX) else f"external:{name}"
                raw_input = block.get("input")
                args = raw_input if isinstance(raw_input, dict) else {}
                call_id = block.get("id")
                if call_id is not None:
                    self._calls[call_id] = (tool, args)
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
            msg = row.get("message")
            u = (msg.get("usage") if isinstance(msg, dict) else None) or {}
            if isinstance(u, dict):
                ctx = (
                    int(u.get("input_tokens", 0) or 0)
                    + int(u.get("cache_creation_input_tokens", 0) or 0)
                    + int(u.get("cache_read_input_tokens", 0) or 0)
                )
                if ctx > 0:
                    return ctx
        return None
