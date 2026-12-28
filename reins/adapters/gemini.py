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
IMAGE_EXTS = frozenset({".jpg", ".jpeg", ".png"})
_ERROR_STATES = frozenset({"ERROR", "FAILED", "DENIED", "CANCELLED"})

HOOK = r'''import json, re, sys
from pathlib import Path
ALLOWED = set(%(allowed)s)
BRAIN = %(brain)s
CODE_DIR = %(code_dir)s
ALLOWLIST = %(allowlist)s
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
reason = "only the carla MCP tools are allowed"
if name == "read_file":
    if "Path" in args and "path" in args:
        ok = False
    else:
        raw = args.get("Path") if "Path" in args else args.get("path", "")
        try:
            if not isinstance(raw, str) or not raw:
                ok = False
            else:
                raw_path = Path(raw)
                target = raw_path.resolve()
                if BRAIN:
                    try:
                        ok = bool(OFFLOAD.fullmatch(target.relative_to(Path(BRAIN).resolve()).as_posix()))
                    except ValueError:
                        ok = False
                if not ok and target.suffix.lower() in IMAGE_EXTS:
                    if CODE_DIR:
                        try:
                            if Path(CODE_DIR).resolve() in target.parents:
                                ok = True
                        except OSError:
                            pass
                    if not ok and ALLOWLIST:
                        try:
                            p = Path(ALLOWLIST)
                            if p.is_file():
                                allowed_imgs = {ln.strip() for ln in p.read_text().splitlines() if ln.strip()}
                                ok = str(target) in allowed_imgs
                        except OSError:
                            pass
                if (not ok and target.suffix.lower() in IMAGE_EXTS
                        and not raw_path.is_symlink() and not target.is_symlink() and not target.exists()):
                    reason = ("read_file denied: image path does not exist or is not in allowlist; "
                              "check exact path from probe/run_script output")
        except (OSError, ValueError, TypeError):
            ok = False
print(json.dumps({"decision": "allow"} if ok else {"decision": "deny", "reason": reason}))
'''


def read_file_ok(raw, brain, code_dir=None, image_allowlist=None):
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
        except (OSError, ValueError, TypeError):
            pass
    if target.suffix.lower() in IMAGE_EXTS:
        if code_dir:
            try:
                if Path(code_dir).resolve() in target.parents:
                    return True
            except (OSError, ValueError, TypeError):
                pass
        if image_allowlist:
            try:
                p = Path(image_allowlist)
                if p.is_file():
                    allowed_imgs = {ln.strip() for ln in p.read_text().splitlines() if ln.strip()}
                    if str(target) in allowed_imgs:
                        return True
            except (OSError, ValueError, TypeError):
                pass
    return False


def offload_ok(raw, brain):
    return read_file_ok(raw, brain)


def _missing_image_path(raw) -> bool:
    """True when `raw` names a nonexistent image file (not a symlink): a harmless path typo
    that PreToolUse denies cleanly rather than an isolation escape."""
    if not isinstance(raw, str) or not raw:
        return False
    try:
        raw_path = Path(raw)
        if raw_path.is_symlink():
            return False
        target = raw_path.resolve()
        if target.suffix.lower() not in IMAGE_EXTS:
            return False
        return not target.is_symlink() and not target.exists()
    except (OSError, ValueError, TypeError):
        return False


def _benign_read_file_denial(raw, code_dir: Optional[Path] = None,
                             image_allowlist: Optional[Path] = None) -> bool:
    """True when a denied (ok=False) `read_file` call targeted a harmless sandbox path that
    PreToolUse already blocks cleanly (nonexistent image typo, own code-dir script, or an unallowlisted
    camera image inside the session's frames/ dir such as a previous spawn's frame or CAM_TELE_full.jpg)."""
    if _missing_image_path(raw):
        return True
    if not isinstance(raw, str) or not raw:
        return False
    try:
        raw_path = Path(raw)
        if raw_path.is_symlink():
            return False
        target = raw_path.resolve()
        if target.is_symlink():
            return False
        if code_dir is not None:
            try:
                target.relative_to(code_dir.resolve())
                return True
            except ValueError:
                pass
        if image_allowlist is not None and target.suffix.lower() in IMAGE_EXTS and image_allowlist.is_file():
            frames_roots = set()
            for line in image_allowlist.read_text(errors="replace").splitlines():
                line = line.strip()
                if not line:
                    continue
                p = Path(line).resolve()
                # Allowlist entries are .../frames/frame_XXXXX/<img.jpg> -> frames root is p.parent.parent
                if p.parent.name.startswith("frame_") and p.parent.parent.name == "frames":
                    frames_roots.add(p.parent.parent)
            for froot in frames_roots:
                try:
                    rel = target.relative_to(froot)
                    if len(rel.parts) == 2 and rel.parts[0].startswith("frame_"):
                        return True
                except ValueError:
                    pass
        return False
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
    tool_names = {t: PREFIX + t for t in ("probe", "read", "write_script", "run_script", "write_mission_log", "exec")}
    prompt_note = (
        "When mcp_carla_read offloads an image or truncates a long document to a file under "
        ".system_generated/steps/, open that offloaded path with read_file to view the full image or text. "
        "Use only the mcp_carla_* tools plus read_file on offloaded .system_generated/steps/ outputs "
        "(all other built-in shell, file, web, and subagent tools are denied).")

    def __init__(self):
        self.brain: Optional[Path] = None
        self.code_dir: Optional[Path] = None
        self.image_allowlist: Optional[Path] = None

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
        self.code_dir = None
        self.image_allowlist = None
        allow_rules = ["mcp(carla/*)", f"read_file({brain.resolve()})"]
        if "--preflight" not in mcp_argv and "--image-allowlist" in mcp_argv:
            al_idx = mcp_argv.index("--image-allowlist")
            if al_idx + 1 < len(mcp_argv):
                self.image_allowlist = Path(mcp_argv[al_idx + 1]).resolve()
                if len(mcp_argv) >= 3 and mcp_argv[0] == "-m" and mcp_argv[1] == "reins.mcp_server":
                    frames_dir = (Path(mcp_argv[2]) / "frames").resolve()
                    allow_rules.append(f"read_file({frames_dir})")
            if "--code" in mcp_argv:
                c_idx = mcp_argv.index("--code")
                if c_idx + 1 < len(mcp_argv):
                    self.code_dir = Path(mcp_argv[c_idx + 1]).resolve()
                    allow_rules.append(f"read_file({self.code_dir})")
        agents = work / ".agents"
        agents.mkdir(parents=True, exist_ok=True)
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
        hook.write_text(HOOK % {
            "allowed": json.dumps([PREFIX + t for t in allowed]),
            "brain": json.dumps(str(brain.resolve())),
            "code_dir": json.dumps(str(self.code_dir) if self.code_dir else ""),
            "allowlist": json.dumps(str(self.image_allowlist) if self.image_allowlist else ""),
            "pattern": json.dumps(OFFLOAD_RE.pattern),
        })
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
                allowed_extra = read_file_ok(raw, self.brain, self.code_dir, self.image_allowlist)
                if not allowed_extra and not ok and _benign_read_file_denial(raw, self.code_dir, self.image_allowlist):
                    allowed_extra = True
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
            res = row.get("result")
            u = res.get("usage") if isinstance(res, dict) else None
            if isinstance(u, dict) and u:
                return {k: int(v) for k, v in u.items() if isinstance(v, (int, float))}
        return None

    def context_tokens(self, row):
        if row.get("event") == "step_update":
            su = row.get("step_update")
            if isinstance(su, dict) and su.get("step_type") == "agent_response" and su.get("state") == "DONE":
                u = su.get("usage")
                if isinstance(u, dict):
                    ctx = int(u.get("input_tokens", 0) or 0) + int(u.get("cache_read_tokens", 0) or 0)
                    if ctx > 0:
                        return ctx
        return None
