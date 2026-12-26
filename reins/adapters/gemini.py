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
import shlex
import shutil
import sys
from pathlib import Path
from typing import Optional

from reins.adapters.base import Agent, Event, copy_secret
from reins.mcp_server import REPO

PREFIX = "mcp_carla_"
AUTH_FILES = (
    "antigravity-oauth-token",
    "antigravity-oauth-token-unified",
    "antigravity-oauth-token-unified-session",
    "installation_id",
    "jetski_state.pbtxt",
    "antigravity_state.pbtxt",
)
OFFLOAD_RE = re.compile(r"^[^/]+/\.system_generated/steps/\d+/(?:media_\d+\.(?:jpg|jpeg|png)|output\.txt)$")
_ERROR_STATES = frozenset({"ERROR", "FAILED", "DENIED", "CANCELLED"})

HOOK = r'''import json, re, sys
from pathlib import Path
ALLOWED = set(%(allowed)s)
BRAIN = %(brain)s
OFFLOAD = re.compile(%(pattern)s)
try:
    payload = json.load(sys.stdin)
except Exception:
    payload = {}
tc = (payload.get("toolCall") if isinstance(payload, dict) else None) or {}
name = tc.get("name", "") if isinstance(tc, dict) else ""
args = tc.get("args") if isinstance(tc, dict) else {}
if not isinstance(args, dict):
    args = {}
ok = name in ALLOWED
if name == "read_file" and BRAIN:
    if "Path" in args and "path" in args:
        ok = False
    else:
        raw = args.get("Path") if "Path" in args else args.get("path", "")
        try:
            if not isinstance(raw, str) or not raw:
                ok = False
            else:
                ok = bool(OFFLOAD.fullmatch(Path(raw).resolve()
                                            .relative_to(Path(BRAIN).resolve()).as_posix()))
        except (OSError, ValueError, TypeError):
            ok = False
print(json.dumps({"decision": "allow"} if ok else
                 {"decision": "deny", "reason": "only the carla MCP tools are allowed"}))
'''


def offload_ok(raw, brain):
    if not brain or not isinstance(raw, str) or not raw:
        return False
    try:
        return bool(OFFLOAD_RE.fullmatch(Path(raw).resolve().relative_to(Path(brain).resolve()).as_posix()))
    except (OSError, ValueError, TypeError):
        return False


def strip_header(text):
    lines = text.splitlines()
    while lines and lines[0].startswith(("Created At:", "Completed At:")):
        lines.pop(0)
    return "\n".join(lines).strip()


class Gemini(Agent):
    name = "gemini"
    cli = "agy"
    tool_names = {t: PREFIX + t for t in ("probe", "read", "write_script", "run_script")}
    prompt_note = (
        "When mcp_carla_read offloads an image or truncates a long document to a file under "
        ".system_generated/steps/, open that offloaded path with read_file to view the full image or text. "
        "Use only the mcp_carla_* tools plus read_file on offloaded .system_generated/steps/ outputs "
        "(all other built-in shell, file, web, and subagent tools are denied).")

    def __init__(self):
        self.brain: Optional[Path] = None

    @staticmethod
    def _brain_dir(home: Path) -> Path:
        return home / ".gemini/antigravity-cli/brain"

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
                copy_secret(source / name, agy / name)
                copied += 1
        if not copied and not os.environ.get("GEMINI_API_KEY"):
            raise ValueError(f"no Antigravity auth files in {source} and GEMINI_API_KEY is unset")
        self.brain = self._brain_dir(home)
        found = shutil.which(self.cli)
        path_parts = [str(Path(found).parent)] if found else []
        path_parts.append(os.defpath)
        env = {"HOME": str(home), "PATH": os.pathsep.join(path_parts),
               "TMPDIR": str(home), "LANG": "C.UTF-8"}
        if os.environ.get("GEMINI_API_KEY"):
            env["GEMINI_API_KEY"] = os.environ["GEMINI_API_KEY"]
        return env

    def prepare(self, home, work, mcp_argv, allowed):
        allowed = sorted(allowed)
        brain = self.brain or self._brain_dir(home)
        self.brain = brain
        agents = work / ".agents"
        agents.mkdir(parents=True, exist_ok=True)
        settings = {
            "agentMode": "", "toolPermission": "request-review", "allowNonWorkspaceAccess": False,
            "enableTerminalSandbox": False, "disableSlashCommands": True, "trustedWorkspaces": [str(work)],
            "permissions": {
                "allow": ["mcp(carla/*)", f"read_file({brain.resolve()})"],
                "deny": [
                    "command(*)", "unsandboxed(*)", "write_file(*)", "edit_file(*)",
                    "list_dir(*)", "grep_search(*)", "find_by_name(*)",
                    "read_url(*)", "execute_url(*)", "download_url(*)", "search_web(*)",
                    "invoke_subagent(*)", "run_workflow(*)", "swarm(*)",
                ]}}
        (home / "settings.json").write_text(json.dumps(settings, indent=2))
        hook = home / "pre_tool_hook.py"
        hook.write_text(HOOK % {"allowed": json.dumps([PREFIX + t for t in allowed]),
                                "brain": json.dumps(str(brain.resolve())),
                                "pattern": json.dumps(OFFLOAD_RE.pattern)})
        hook_cmd = f"{shlex.quote(sys.executable)} {shlex.quote(str(hook))}"
        (agents / "hooks.json").write_text(json.dumps({"benchmark-isolation": {"PreToolUse": [
            {"matcher": "*", "hooks": [{"type": "command", "command": hook_cmd, "timeout": 10}]}]}}))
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
        su = row.get("step_update")
        if not isinstance(su, dict) or su.get("step_type") != "tool":
            return
        state = su.get("state") or ""
        info = su.get("tool_info")
        if not isinstance(info, dict):
            info = {}
        name = su.get("tool_name") or info.get("name") or ""
        if not isinstance(name, str):
            name = str(name)
        raw_args = info.get("parameters")
        args = raw_args if isinstance(raw_args, dict) else {}
        is_done = state == "DONE"
        is_terminal = is_done or state in _ERROR_STATES
        if not is_terminal:
            if not name:
                return
            if name == "read_file" and "Path" not in args and "path" not in args:
                return
        is_error = bool(info.get("is_error") or info.get("error") or state in _ERROR_STATES)
        ok = is_done and not is_error

        if name == "read_file":
            if "Path" in args and "path" in args:
                allowed_extra = False
            else:
                raw = args.get("Path") if "Path" in args else args.get("path", "")
                allowed_extra = offload_ok(raw, self.brain)
            yield Event("read_file", args, text="" if is_done else None, ok=ok, allowed_extra=allowed_extra)
            return

        tool = name[len(PREFIX):] if name.startswith(PREFIX) else f"external:{name}"
        if is_done:
            text = strip_header(str(info.get("output") or ""))
        elif is_error:
            text = strip_header(str(info.get("output") or info.get("error") or ""))
        else:
            text = None
        yield Event(tool, args, text=text, ok=ok)

    def final_text(self, row):
        if row.get("event") == "result":
            res = row.get("result")
            return res.get("response") if isinstance(res, dict) else None
        return None
