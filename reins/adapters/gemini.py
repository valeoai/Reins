"""Google Antigravity CLI (`agy -p`), built-in tools denied, the `carla` MCP server only.

Antigravity offloads MCP images and long outputs to files under its own brain directory and hands
the agent a path; routing images through mcp_carla_read therefore forces a wasted two-hop
(mcp_carla_read -> read_file) round-trip on every decision. So read_file is allowed directly on
image files under the session's frames/ and code/ directories (plus offloaded step outputs under
brain/), enforced three times: in agy's permission settings, in a PreToolUse hook, and by this
adapter on every streamed event.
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
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png"})

HOOK = r'''import json, re, sys
from pathlib import Path
ALLOWED = set(%(allowed)s)
BRAIN = %(brain)s
IMAGE_DIRS = %(image_dirs)s
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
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
if name == "read_file":
    if "Path" in args and "path" in args:
        ok = False
    else:
        raw = args.get("Path") if "Path" in args else args.get("path", "")
        try:
            if not isinstance(raw, str) or not raw:
                ok = False
            else:
                target = Path(raw).resolve()
                if BRAIN:
                    try:
                        ok = bool(OFFLOAD.fullmatch(target.relative_to(Path(BRAIN).resolve()).as_posix()))
                    except (OSError, ValueError, TypeError):
                        ok = False
                if not ok and target.suffix.lower() in IMAGE_EXTS:
                    for d in IMAGE_DIRS:
                        root = Path(d).resolve()
                        if root in target.parents:
                            ok = True
                            break
        except (OSError, ValueError, TypeError):
            ok = False
print(json.dumps({"decision": "allow"} if ok else
                 {"decision": "deny", "reason": "only the carla MCP tools and scoped image/offload read_file are allowed"}))
'''


def read_file_ok(raw, brain, frames=None, code=None):
    if not isinstance(raw, str) or not raw:
        return False
    try:
        target = Path(raw).resolve()
    except (OSError, ValueError, TypeError):
        return False
    if brain:
        try:
            if OFFLOAD_RE.fullmatch(target.relative_to(Path(brain).resolve()).as_posix()):
                return True
        except (OSError, ValueError):
            pass
    if target.suffix.lower() in IMAGE_EXTS:
        for root in (frames, code):
            if root:
                try:
                    if Path(root).resolve() in target.parents:
                        return True
                except OSError:
                    pass
    return False


def offload_ok(raw, brain):
    return read_file_ok(raw, brain)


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
        "For camera frames returned by percept (<frames_dir>/*.jpg) and PNG/JPEG images in your "
        "code directory, open them DIRECTLY with read_file in one step (do NOT pass image paths to "
        "mcp_carla_read, which offloads them and wastes an extra turn). Use mcp_carla_read for "
        "text documents (driving_loop, driving_guide, protocol, .py/.md/.json); if mcp_carla_read "
        "truncates a long document to .system_generated/steps/.../output.txt, open that path with "
        "read_file. Use only the mcp_carla_* tools plus scoped read_file on images and offloaded "
        "outputs (all other built-in shell, file, web, and subagent tools are denied).")

    def __init__(self):
        self.brain: Optional[Path] = None
        self.frames: Optional[Path] = None
        self.code: Optional[Path] = None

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
        is_preflight = "--preflight" in mcp_argv
        self.frames = None
        self.code = None
        image_dirs = []
        if not is_preflight:
            if len(mcp_argv) >= 3 and mcp_argv[0] == "-m" and mcp_argv[1] == "reins.mcp_server":
                self.frames = (Path(mcp_argv[2]) / "frames").resolve()
                image_dirs.append(str(self.frames))
            if "--code" in mcp_argv:
                idx = mcp_argv.index("--code")
                if idx + 1 < len(mcp_argv):
                    self.code = Path(mcp_argv[idx + 1]).resolve()
                    image_dirs.append(str(self.code))
        allow_rules = ["mcp(carla/*)", f"read_file({self.brain.resolve()})"]
        for d in image_dirs:
            allow_rules.append(f"read_file({d})")
        settings = {
            "agentMode": "", "toolPermission": "request-review", "allowNonWorkspaceAccess": False,
            "enableTerminalSandbox": False, "disableSlashCommands": True, "trustedWorkspaces": [str(work)],
            "permissions": {
                "allow": allow_rules,
                "deny": [
                    "command(*)", "unsandboxed(*)", "write_file(*)", "edit_file(*)",
                    "list_dir(*)", "grep_search(*)", "find_by_name(*)",
                    "read_url(*)", "execute_url(*)", "download_url(*)", "search_web(*)",
                    "invoke_subagent(*)", "run_workflow(*)", "swarm(*)",
                ]}}
        (home / "settings.json").write_text(json.dumps(settings, indent=2))
        hook = home / "pre_tool_hook.py"
        hook.write_text(HOOK % {"allowed": json.dumps([PREFIX + t for t in allowed]),
                                "brain": json.dumps(str(self.brain.resolve())),
                                "image_dirs": json.dumps(image_dirs),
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
                allowed_extra = read_file_ok(raw, self.brain, self.frames, self.code)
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

    def usage(self, row):
        if row.get("event") == "result":
            u = (row.get("result") or {}).get("usage")
            if isinstance(u, dict):
                return {k: int(v) for k, v in u.items() if isinstance(v, (int, float))}
        return None

    def context_tokens(self, row):
        if row.get("event") == "step_update":
            su = row.get("step_update") or {}
            if su.get("step_type") == "agent_response" and su.get("state") == "DONE":
                u = su.get("usage") or {}
                ctx = int(u.get("input_tokens", 0) or 0) + int(u.get("cache_read_tokens", 0) or 0)
                if ctx > 0:
                    return ctx
        return None
