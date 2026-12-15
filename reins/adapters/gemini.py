"""Google Antigravity CLI (`agy -p`), built-in tools denied, the `carla` MCP server only.

Antigravity offloads MCP images and long outputs to files under its own brain directory and hands
the agent a path; the agent must then open that path with read_file. So read_file is allowed, but
only on those offloaded step outputs, enforced three times: in agy's permission settings, in a
PreToolUse hook, and by this adapter on every streamed event.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
from pathlib import Path

from reins.adapters.base import Agent, Event
from reins.mcp_server import REPO

PREFIX = "mcp_carla_"
AUTH_FILES = ("antigravity-oauth-token", "installation_id", "jetski_state.pbtxt")
OFFLOAD_RE = re.compile(r"^[^/]+/\.system_generated/steps/\d+/(?:media_\d+\.(?:jpg|jpeg|png)|output\.txt)$")

HOOK = r'''import json, re, sys
from pathlib import Path
ALLOWED = set(%(allowed)s)
BRAIN = %(brain)s
OFFLOAD = re.compile(%(pattern)s)
tc = (json.load(sys.stdin).get("toolCall") or {})
name, args = tc.get("name", ""), tc.get("args") or {}
ok = name in ALLOWED
if name == "read_file" and BRAIN:
    try:
        ok = bool(OFFLOAD.fullmatch(Path(args.get("Path") or args.get("path") or "").resolve()
                                    .relative_to(Path(BRAIN).resolve()).as_posix()))
    except (OSError, ValueError):
        ok = False
print(json.dumps({"decision": "allow"} if ok else
                 {"decision": "deny", "reason": "only the carla MCP tools are allowed"}))
'''


def offload_ok(raw, brain):
    try:
        return bool(OFFLOAD_RE.fullmatch(Path(raw).resolve().relative_to(Path(brain).resolve()).as_posix()))
    except (OSError, ValueError):
        return False


def strip_header(text):
    lines = text.splitlines()
    while lines and lines[0].startswith(("Created At:", "Completed At:")):
        lines.pop(0)
    return "\n".join(lines).strip()


class Gemini(Agent):
    name = "gemini"
    cli = "agy"
    tool_names = {t: PREFIX + t for t in ("probe", "read", "write_script", "run_script", "write_mission_log")}
    prompt_note = (
        "When mcp_carla_read offloads an image or truncates a long document to a file under "
        ".system_generated/steps/, open that offloaded path with read_file to view the full image or text. "
        "Use only the mcp_carla_* tools plus read_file on offloaded .system_generated/steps/ outputs "
        "(all other built-in shell, file, web, and subagent tools are denied).")

    def logged_in(self):
        source = Path(os.environ.get("AGY_HOME", Path.home() / ".gemini/antigravity-cli"))
        return bool(os.environ.get("GEMINI_API_KEY")) or any((source / n).is_file() for n in AUTH_FILES)

    def environment(self, home):
        agy = home / ".gemini/antigravity-cli"
        agy.mkdir(parents=True, exist_ok=True)
        source = Path(os.environ.get("AGY_HOME", Path.home() / ".gemini/antigravity-cli"))
        copied = 0
        for name in AUTH_FILES:
            if (source / name).is_file():
                shutil.copyfile(source / name, agy / name)
                (agy / name).chmod(0o600)
                copied += 1
        if not copied and not os.environ.get("GEMINI_API_KEY"):
            raise ValueError(f"no Antigravity auth files in {source} and GEMINI_API_KEY is unset")
        self.brain = agy / "brain"
        env = {"HOME": str(home), "PATH": os.pathsep.join([str(Path(shutil.which(self.cli) or "/").parent), os.defpath]),
               "TMPDIR": str(home), "LANG": "C.UTF-8"}
        if os.environ.get("GEMINI_API_KEY"):
            env["GEMINI_API_KEY"] = os.environ["GEMINI_API_KEY"]
        return env

    def prepare(self, home, work, mcp_argv, allowed):
        allowed = sorted(allowed)
        agents = work / ".agents"
        agents.mkdir(parents=True, exist_ok=True)
        settings = {
            "agentMode": "", "toolPermission": "request-review", "allowNonWorkspaceAccess": False,
            "enableTerminalSandbox": False, "disableSlashCommands": True, "trustedWorkspaces": [str(work)],
            "permissions": {
                "allow": ["mcp(carla/*)", f"read_file({self.brain.resolve()})"],
                "deny": ["command(*)", "unsandboxed(*)", "write_file(*)", "read_url(*)",
                         "execute_url(*)", "download_url(*)"]}}
        (home / "settings.json").write_text(json.dumps(settings, indent=2))
        hook = home / "pre_tool_hook.py"
        hook.write_text(HOOK % {"allowed": json.dumps([PREFIX + t for t in allowed]),
                                "brain": json.dumps(str(self.brain.resolve())),
                                "pattern": json.dumps(OFFLOAD_RE.pattern)})
        (agents / "hooks.json").write_text(json.dumps({"benchmark-isolation": {"PreToolUse": [
            {"matcher": "*", "hooks": [{"type": "command", "command": f"{sys.executable} {hook}", "timeout": 10}]}]}}))
        (agents / "mcp_config.json").write_text(json.dumps({"mcpServers": {"carla": {
            "command": sys.executable, "args": mcp_argv, "cwd": str(REPO),
            "env": {"PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"},
            "timeoutSeconds": 300, "enabledTools": allowed,
            "tools": {name: {"eager": True} for name in allowed}}}}, indent=2))

    def command(self, home, prompt, model, effort):
        cmd = [self.cli, "-p", prompt, *(["--model", model] if model else []), "--output-format", "stream-json",
               "--disable-slash-commands", "--settings", str(home / "settings.json")]
        if effort:
            cmd.extend(["--effort", effort])
        return cmd

    def events(self, row):
        if row.get("event") != "step_update":
            return
        su = row.get("step_update") or {}
        if su.get("step_type") != "tool" or su.get("state") != "DONE":
            return
        info = su.get("tool_info") or {}
        name = su.get("tool_name") or info.get("name") or ""
        args = info.get("parameters") or {}
        if name == "read_file":
            raw = args.get("Path") or args.get("path") or ""
            yield Event("read_file", args, text="", allowed_extra=offload_ok(raw, self.brain))
            return
        tool = name[len(PREFIX):] if name.startswith(PREFIX) else name
        yield Event(tool, args, text=strip_header(info.get("output") or ""))

    def final_text(self, row):
        if row.get("event") == "result":
            return (row.get("result") or {}).get("response")
        return None

    def usage(self, row):
        if row.get("event") == "result":
            u = (row.get("result") or {}).get("usage")
            if isinstance(u, dict):
                return {k: int(v) for k, v in u.items() if isinstance(v, (int, float))}
        return None
