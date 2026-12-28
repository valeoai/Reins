"""The one interface every agent drives through: a stdio MCP server named `carla`.

Four tools, the same for every agent family:

    probe         send one command to the paused simulator (status, percept, apply_plan, help, ...)
    read          read a driver document (driving_loop, driving_guide, protocol), an image or JSON
                  file the probe returned, or a file in the agent's private code directory
    write_script  write a Python file into the private code directory
    run_script    run it with reins.code_runner, confined to the session's frames and the
                  perception service of the configuration

The server is the isolation boundary: the agent CLI is configured with no built-in tools (no shell,
no file access, no web), so everything the agent sees passes through `call` below. The session's
private files (route, seed, scorer logs) are never readable: `read` only opens frames the probe
returned in this session, and `run_script` runs under reins.code_runner's confinement.

    python -m reins.mcp_server SESSION_DIR PROBE_ADDR --code CODE_DIR [--perception HOST:PORT] [--preflight]
"""

from __future__ import annotations

import argparse
import ast
import base64
import codecs
import io
import json
import math
import os
import re
import selectors
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from reins.client import ProbeClient
from reins.code_runner import MAX_OUTPUT_CHARS

REPO = Path(__file__).resolve().parents[1]
DOCS = {
    "driving_loop": REPO / "prompts/driving_loop.md",
    "driving_guide": REPO / "prompts/operator_guide.md",
    "protocol": REPO / "prompts/protocol.md",
    "map_first": REPO / "prompts/map_first.md",                        # map-first sessions only (--config map, map-lidar)
    "map_first_guide": REPO / "prompts/map_first_guide.md",            # compact CARLA map-first guide (REINS_TOKOPT compact_docs)
    "map_first_guide_alpasim": REPO / "prompts/map_first_guide_alpasim.md",  # compact AlpaSim map-first guide
}
TOOLS = ("probe", "read", "write_script", "run_script")
TOOLS_WITH_MISSION_LOG = (*TOOLS, "write_mission_log")
PREFLIGHT_TOOLS = ("probe", "read")
MISSION_LOG_FILE = "mission_log.md"
MAX_MISSION_LOG_BYTES = 4_000
MAX_EXEC_CODE_BYTES = 64_000
MAX_EXEC_TOOL_CALLS = 32
ADVANCING_COMMANDS = frozenset({"apply_plan", "tfv6_cruise", "flexfuser_cruise", "set_control", "hold", "tick", "run_until_frame", "run_until_event"})
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
# probe arguments attach=true: default small views (CARLA TFv6 rig vs AlpaSim / 4-cam rig)
ATTACH_DEFAULT = ("CAM_FRONT", "CAM_BACK", "TFV6_1", "TFV6_3")
ATTACH_DEFAULT_STANDARD = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
ATTACH_MAX = 9
TEXT = {"type": "string"}
ARRAY = {"type": "array", "items": TEXT}
_MAX_CAPTURE_CHARS = max(MAX_OUTPUT_CHARS * 4, 65536)


def tool(name, description, fields, required):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": fields, "required": required,
                            "additionalProperties": False}}


def content(text):
    return [{"type": "text", "text": text}]


def _truncate_output(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    if "chars cut: print less" in text and len(text) <= limit + 256:
        return text
    half = limit // 2
    return f"{text[:half]}\n... [{len(text) - limit} chars cut: print less] ...\n{text[-half:]}"


def _run_confined_script(argv, env, cwd, timeout_s: float = 125.0):
    """Run code_runner in its own session, enforcing PGID kill on timeout and bounded output."""
    proc = subprocess.Popen(
        argv, env=env, cwd=cwd,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    assert proc.stdout is not None
    sel = selectors.DefaultSelector()
    sel.register(proc.stdout, selectors.EVENT_READ)
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    deadline = time.monotonic() + timeout_s
    half = max(MAX_OUTPUT_CHARS // 2, 512)
    head_parts = []
    head_len = 0
    tail = ""
    total_chars = 0
    capped = False

    def _kill_pg():
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_pg()
                raise subprocess.TimeoutExpired(argv, timeout_s)
            events = sel.select(timeout=remaining)
            if not events:
                _kill_pg()
                raise subprocess.TimeoutExpired(argv, timeout_s)
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                piece = decoder.decode(b"", final=True)
            else:
                piece = decoder.decode(chunk)
            if piece:
                total_chars += len(piece)
                if not capped:
                    head_parts.append(piece)
                    head_len += len(piece)
                    if head_len > _MAX_CAPTURE_CHARS:
                        full = "".join(head_parts)
                        head_parts = [full[:half]]
                        tail = full[-half:]
                        capped = True
                else:
                    tail = (tail + piece)[-half:]
            if not chunk:
                break
        remaining = max(0.0, deadline - time.monotonic())
        try:
            rc = proc.wait(timeout=remaining)
        except subprocess.TimeoutExpired:
            _kill_pg()
            raise
    except BaseException:
        if proc.poll() is None:
            _kill_pg()
        raise
    finally:
        sel.close()
        try:
            proc.stdout.close()
        except OSError:
            pass

    if capped:
        head = head_parts[0]
        output = f"{head}\n... [{total_chars - MAX_OUTPUT_CHARS} chars cut: print less] ...\n{tail}"
    else:
        output = _truncate_output("".join(head_parts))
    return rc, output


def augment_percept_with_auto_plan(reply: dict) -> dict:
    """Attach pure-geometry PLAN_CANDIDATES + optional plan_auto_CAM_FRONT.jpg into a percept reply.

    Runs in-process (< 15 ms CPU, zero GPU/perception models) using reins/map_lib/eval_plan.py so
    Vision/LLM drivers can inspect cameras + the 3D corridor overlay in ONE parallel turn and call
    apply_plan immediately on the next turn without spending extra run_script / read_overlay rounds.
    """
    if not isinstance(reply, dict) or not reply.get("ok"):
        return reply
    fdir = reply.get("frames_dir")
    rows = reply.get("map")
    if not fdir or not isinstance(rows, list):
        return reply
    if any(isinstance(r, str) and r.startswith("PLAN_CANDIDATES ") for r in rows):
        return reply
    map_json = Path(fdir) / "map.json"
    if not map_json.is_file():
        return reply
    try:
        from reins.map_lib import eval_plan
        ov_name = "plan_auto_CAM_FRONT.jpg"
        ov_target = str(Path(fdir) / ov_name)
        res = eval_plan.evaluate_frame(str(fdir), ticks=16, mode="auto", overlay_mode="auto", overlay_out=ov_target)
    except Exception:
        return reply
    out = dict(reply)
    out["map"] = list(rows) + list(res.get("lines") or [])
    ov_path = res.get("overlay_path")
    if ov_path and Path(ov_path).is_file():
        files = list(out.get("files") or [])
        if ov_name not in files:
            files.append(ov_name)
        out["files"] = files
    return out


_FORBIDDEN_AST = (
    ast.Import,
    ast.ImportFrom,
    ast.Global,
    ast.Nonlocal,
    ast.AsyncFunctionDef,
    ast.AsyncFor,
    ast.AsyncWith,
    ast.Await,
)


def _validate_code_mode_ast(code: str) -> ast.Module:
    if not isinstance(code, str) or not code.strip():
        raise ValueError("exec: code must be a non-empty Python string")
    if len(code.encode("utf-8")) > MAX_EXEC_CODE_BYTES:
        raise ValueError(f"exec: code too large (max {MAX_EXEC_CODE_BYTES} bytes)")
    try:
        tree = ast.parse(code, filename="<carla_exec>", mode="exec")
    except SyntaxError as exc:
        raise ValueError(f"exec syntax error: {exc}") from exc
    for node in ast.walk(tree):
        if isinstance(node, _FORBIDDEN_AST):
            raise PermissionError(f"exec: {type(node).__name__} is not allowed in confined code mode")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise PermissionError(f"exec: private attribute access ({node.attr!r}) is not allowed")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            raise PermissionError(f"exec: dunder name ({node.id!r}) is not allowed")
    return tree


class DriverTools:
    def __init__(self, session: Path, addr: str, code: Path, perception: str = "", preflight=False,
                 mission_log: bool = False, max_context: int = 0, context_file: Path | None = None,
                 initial_percept: Path | None = None, step_state: Path | None = None,
                 image_allowlist: Path | None = None, auto_plan: bool = False,
                 code_mode: bool = False):
        self.frames = (session / "frames").resolve()
        self.addr = addr
        self.code = code.resolve()
        self.perception = perception
        self.preflight = preflight
        self.mission_log = mission_log
        self.max_context = max_context
        self.context_file = context_file
        self.step_state = step_state
        self.image_allowlist = image_allowlist
        self.auto_plan = auto_plan
        self.code_mode = code_mode
        self.advances = 0
        self.tick_done = False
        self.advance_history = []
        self.artifacts = set()
        if initial_percept is not None and initial_percept.is_file():
            self.remember(json.loads(initial_percept.read_text()))
        elif self.image_allowlist is not None:
            self._sync_image_allowlist()

    def _current_context(self) -> int:
        if self.context_file is None or not self.context_file.is_file():
            return 0
        try:
            return int(self.context_file.read_text().strip())
        except (OSError, ValueError):
            return 0

    def _sync_image_allowlist(self) -> None:
        if self.image_allowlist is None or self.preflight:
            return
        imgs = sorted(str(p) for p in self.artifacts if p.suffix.lower() in IMAGE_TYPES)
        tmp = self.image_allowlist.with_suffix(".tmp")
        tmp.write_text("\n".join(imgs) + ("\n" if imgs else ""))
        os.replace(tmp, self.image_allowlist)

    def tools(self):
        tools = [
            tool("probe", "Send a single CARLA command. Use status, percept, apply_plan, or help. "
                 "Pass parameters as an object. Every driving command needs an observation-based why.",
                 {"command": TEXT, "arguments": {"type": "object", "additionalProperties": True}},
                 ["command"]),
            tool("read", "Read driving_loop, driving_guide, protocol, or an artifact path returned "
                 "by the probe. Joins of frames_dir and the returned filenames are valid. "
                 "You can also open .py, .md, PNG, and JPEG files in your private code directory.",
                 {"path": TEXT}, ["path"]),
        ]
        if not self.preflight:
            tools.extend([
                tool("write_script", "Write a Python file under the private code directory.",
                     {"path": TEXT, "source": TEXT}, ["path", "source"]),
                tool("run_script", "Run a Python script from the code directory with optional "
                     "arguments. The script can read frames and use the configured perception service.",
                     {"path": TEXT, "args": ARRAY}, ["path"]),
            ])
            if self.mission_log:
                tools.append(
                    tool("write_mission_log", "Overwrite mission_log.md with a compact structured handoff "
                         "(<= 2 KB / ~35 lines; hard max 4 KB) for the next spawned agent: maneuver, "
                         "tracked actors/speeds, signals/zones, notes, and next check.",
                         {"content": TEXT}, ["content"])
                )
            if self.code_mode:
                tools.append(
                    tool("exec", "Execute a short confined Python snippet that batches carla tool calls in ONE turn "
                         "(e.g. carla.run_script('lib/eval_plan.py', [...]), parse output, and if CHECK_PLAN OK call "
                         "carla.probe('apply_plan', ...)). Available globals: carla (.probe, .run_script, .write_script, "
                         ".read, .write_mission_log), json, math, re, print. No imports/files/network; max 1 advancing "
                         "probe command per exec call (so you always inspect the next frame's cameras before moving again).",
                         {"code": TEXT}, ["code"])
                )
        return tools

    def remember(self, reply):
        """Record the files a probe reply names: only those may be read back."""
        paths = []
        if "frames_dir" in reply:
            paths.extend(Path(reply["frames_dir"]) / name for name in reply.get("files", []))
        for field in ("file", "camera_model"):
            if field in reply:
                paths.append(Path(reply[field]))
        if "dump" in reply:
            dump = reply["dump"]
            paths.extend(Path(p) for p in [dump["state"], dump["bev"], *dump["cameras"]])
        before = len(self.artifacts)
        for path in paths:
            resolved = path.resolve()
            if self.frames in resolved.parents:
                self.artifacts.add(resolved)
        if self.image_allowlist is not None and len(self.artifacts) != before:
            self._sync_image_allowlist()

    def attachments(self, reply, attach):
        """`attach` on a probe call: the reply's own camera images come back with it, so looking costs no extra step.
        true = rig-appropriate defaults (CARLA TFv6 views, or standard surround views + lights_sheet on AlpaSim);
        or a list of camera names from the reply's files (e.g. CAM_FRONT, CAM_FRONT_full)."""
        if not reply.get("frames_dir") or not reply.get("files"):
            return content("attach: this reply returned no images (use percept=true on the command)")
        files = {Path(f).stem: f for f in reply["files"] if Path(f).suffix.lower() in IMAGE_TYPES}
        if attach is True:
            if "TFV6_1" in files or "TFV6_3" in files:
                names = list(ATTACH_DEFAULT)
            else:
                names = [n for n in ATTACH_DEFAULT_STANDARD if n in files]
                if "s1_plan_overlay" in files:
                    names.append("s1_plan_overlay")
                if "plan_auto_CAM_FRONT" in files:
                    names.append("plan_auto_CAM_FRONT")
                if "lights_sheet" in files:
                    names.append("lights_sheet")
                if not names:
                    names = sorted(k for k in files if not k.endswith("_full"))[:ATTACH_MAX] or sorted(files)[:ATTACH_MAX]
        else:
            names = attach
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            return content("attach: give true or a list of camera names")
        out, missing = [], []
        for name in names[:ATTACH_MAX]:
            stem = Path(name).stem
            if stem not in files:
                missing.append(name)
                continue
            path = (Path(reply["frames_dir"]) / files[stem]).resolve()
            if path not in self.artifacts:          # only what this reply returned, as for read
                missing.append(name)
                continue
            out += content(f"{stem}:") + [{"type": "image", "mimeType": IMAGE_TYPES[path.suffix.lower()],
                                           "data": base64.b64encode(path.read_bytes()).decode("ascii")}]
        if missing:
            out += content(f"attach: not in this reply: {', '.join(missing)} (it has {', '.join(sorted(files))})")
        return out

    def code_path(self, path):
        if not isinstance(path, (str, Path)):
            raise ValueError("path must be a string")
        resolved = (self.code / path).resolve()
        if self.code not in resolved.parents:
            raise PermissionError("outside the code directory")
        return resolved

    def call(self, name, args):
        if not isinstance(args, dict):
            raise ValueError("arguments must be an object")
        if name == "probe":
            command = args["command"]
            if not isinstance(command, str):
                raise ValueError("command must be a string")
            if self.preflight and command != "status":
                raise PermissionError("only status is enabled during preflight")
            raw_arguments = args.get("arguments")
            arguments = {} if raw_arguments is None else raw_arguments
            if not isinstance(arguments, dict) or "cmd" in arguments:
                raise ValueError("arguments must be an object without a cmd field")
            arguments = dict(arguments)
            attach = arguments.pop("attach", None)    # handled here, never sent to the daemon
            if self.tick_done and command in ADVANCING_COMMANDS:
                raise PermissionError(
                    "context limit reached for this spawn; save mission_log.md and end your turn"
                )
            client = ProbeClient(self.addr)
            try:
                reply = client.call(command, **arguments)
            finally:
                client.close()
            if self.auto_plan:
                reply = augment_percept_with_auto_plan(reply)
            self.remember(reply)
            if self.mission_log and reply.get("ok") and "result" in reply:
                self.advances += 1
                self.advance_history.append({
                    "command": command,
                    "arguments": arguments,
                    "result": reply.get("result"),
                    "status": reply.get("status"),
                })
                if self.step_state is not None:
                    tmp_st = self.step_state.with_suffix(".tmp")
                    tmp_st.write_text(json.dumps({
                        "advances": self.advances,
                        "command": command,
                        "arguments": arguments,
                        "reply": reply,
                        "history": self.advance_history,
                    }))
                    os.replace(tmp_st, self.step_state)
                if (reply.get("result") or {}).get("reason") != "route_end":
                    if self.max_context and self._current_context() >= self.max_context:
                        self.tick_done = True
                        attach = None  # closing spawn does not need next look's attached images
                        reply = {
                            **reply,
                            "_reins_tick_done": True,
                            "_reins_handoff": "Context limit reached. Call write_mission_log now (<= 2 KB) with your compact handoff and end your turn.",
                        }
            # A map-first session's text map is laid out in lines: send it as text, not inside the JSON.
            rows = reply.pop("map", None) if isinstance(reply.get("map"), list) else None
            out = content(json.dumps(reply, separators=(",", ":"))) + (content("\n".join(rows)) if rows else [])
            return out + self.attachments(reply, attach) if attach else out
        if name == "read":
            path = args["path"]
            if not isinstance(path, str):
                raise ValueError("path must be a string")
            if path in DOCS:
                return content(DOCS[path].read_text())
            requested = Path(path)
            resolved = self.code_path(requested) if not requested.is_absolute() else requested.resolve()
            mime = IMAGE_TYPES.get(resolved.suffix.lower())
            if self.code in resolved.parents:
                if resolved.suffix in {".py", ".md", ".txt", ".json"}:   # .txt/.json: a map-first session's refined maps
                    st = resolved.stat()
                    if not stat.S_ISREG(st.st_mode):
                        raise PermissionError("only regular files may be read")
                    return content(resolved.read_text())
                if not mime:
                    raise PermissionError("only scripts, text, JSON, Markdown, and images may be read from the code directory")
            elif self.frames not in resolved.parents or resolved not in self.artifacts:
                raise PermissionError("only driver documents and returned artifacts may be read")
            st = resolved.stat()
            if not stat.S_ISREG(st.st_mode):
                raise PermissionError("only regular files may be read")
            if mime:
                return [{"type": "image", "mimeType": mime,
                         "data": base64.b64encode(resolved.read_bytes()).decode("ascii")}]
            if resolved.suffix == ".json":
                return content(resolved.read_text())
            raise ValueError("use the code tool for the returned array files")
        if name in {"write_script", "run_script"} and not self.preflight:
            raw_path = args["path"]
            if not isinstance(raw_path, str):
                raise ValueError("path must be a string")
            path = self.code_path(raw_path)
            if path.suffix != ".py":
                raise ValueError("expected a .py path")
            if name == "write_script":
                source = args["source"]
                if not isinstance(source, str):
                    raise ValueError("source must be a string")
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(source)
                return content("Script written")
            script_args = args.get("args")
            if script_args is None:
                script_args = []
            if not isinstance(script_args, list) or not all(isinstance(x, str) for x in script_args):
                raise ValueError("args must be a list of strings")
            rc, output = _run_confined_script(
                [sys.executable, "-m", "reins.code_runner", str(path), *script_args],
                env=code_env(self.frames, self.code, self.perception),
                cwd=REPO,
                timeout_s=125.0,
            )
            if rc:
                raise ValueError(output or f"code runner exited {rc}")
            return content(output)
        if name == "write_mission_log" and self.mission_log and not self.preflight:
            body = args.get("content")
            if not isinstance(body, str):
                raise ValueError("content must be a string")
            size = len(body.encode("utf-8"))
            if size > MAX_MISSION_LOG_BYTES:
                raise ValueError(f"mission log too large ({size} bytes; max {MAX_MISSION_LOG_BYTES} bytes)")
            (self.code / MISSION_LOG_FILE).write_text(body)
            return content(f"Mission log saved ({size} bytes)")
        if name == "exec" and self.code_mode and not self.preflight:
            return self._run_code_mode_exec(args.get("code", ""))
        raise PermissionError("tool unavailable")

    def _run_code_mode_exec(self, code: str):
        tree = _validate_code_mode_ast(code)
        compiled = compile(tree, "<carla_exec>", "exec")
        buf = io.StringIO()
        state = {"calls": 0, "advances": 0, "last_probe_blocks": []}

        def _bump():
            state["calls"] += 1
            if state["calls"] > MAX_EXEC_TOOL_CALLS:
                raise PermissionError(f"exec: exceeded max {MAX_EXEC_TOOL_CALLS} carla tool calls per turn")

        def _probe(command: str, arguments: dict | None = None, **kwargs):
            _bump()
            merged = dict(arguments or {})
            merged.update(kwargs)
            if command in ADVANCING_COMMANDS:
                if state["advances"] >= 1:
                    raise PermissionError(
                        "exec: at most 1 advancing probe command per exec turn (inspect new camera frames first)"
                    )
                state["advances"] += 1
            blocks = self.call("probe", {"command": command, "arguments": merged})
            state["last_probe_blocks"] = blocks
            text0 = blocks[0].get("text", "") if blocks and isinstance(blocks[0], dict) else ""
            try:
                parsed = json.loads(text0)
            except (ValueError, TypeError):
                parsed = {"raw": text0}
            if len(blocks) > 1 and isinstance(blocks[1], dict) and blocks[1].get("type") == "text":
                parsed["map_text"] = blocks[1].get("text", "")
            return parsed

        def _run_script(path: str, args=None):
            _bump()
            arg_list = [str(x) for x in (args or [])]
            blocks = self.call("run_script", {"path": path, "args": arg_list})
            return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")

        def _write_script(path: str, source: str):
            _bump()
            blocks = self.call("write_script", {"path": path, "source": source})
            return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")

        def _read(path: str):
            _bump()
            blocks = self.call("read", {"path": path})
            if any(isinstance(b, dict) and b.get("type") == "image" for b in blocks):
                raise ValueError("exec: carla.read() is for text docs/files only; open images with read_file")
            return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")

        def _write_mission_log(body: str):
            _bump()
            blocks = self.call("write_mission_log", {"content": body})
            return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")

        def _safe_print(*vals, sep=" ", end="\n"):
            buf.write(sep.join(str(v) for v in vals) + end)

        safe_builtins = {
            "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict, "enumerate": enumerate,
            "filter": filter, "float": float, "int": int, "isinstance": isinstance, "len": len,
            "list": list, "map": map, "max": max, "min": min, "print": _safe_print, "range": range,
            "reversed": reversed, "round": round, "set": set, "sorted": sorted, "str": str,
            "sum": sum, "tuple": tuple, "zip": zip, "Exception": Exception, "ValueError": ValueError,
            "KeyError": KeyError, "IndexError": IndexError, "RuntimeError": RuntimeError,
        }
        carla_ns = SimpleNamespace(
            probe=_probe, run_script=_run_script, write_script=_write_script,
            read=_read, write_mission_log=_write_mission_log,
        )
        ns = {"__builtins__": safe_builtins, "carla": carla_ns, "json": json, "math": math, "re": re}
        exec(compiled, ns, ns)
        printed = _truncate_output(buf.getvalue().strip()) if buf.getvalue().strip() else ""
        out = []
        if printed:
            out.extend(content(printed))
        if state["last_probe_blocks"]:
            out.extend(state["last_probe_blocks"])
        return out or content("exec completed (no output)")


def code_env(frames, code, perception):
    """The whole environment a driver script runs in: no inherited variables."""
    return {
        "PATH": os.defpath,
        "PYTHONPATH": str(REPO),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HOME": str(code),
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "4",
        "MKL_NUM_THREADS": "4",
        "CARLA_PROBE_FRAMES": str(frames),
        "CARLA_PROBE_CODE_DIR": str(code),
        "CARLA_PROBE_PERCEPTION_ADDR": perception,
    }


def serve(driver, stdin=sys.stdin, stdout=sys.stdout):
    for line in stdin:
        try:
            message = json.loads(line)
        except (ValueError, TypeError):
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            print(json.dumps(reply), file=stdout, flush=True)
            continue
        if not isinstance(message, dict):
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
            print(json.dumps(reply), file=stdout, flush=True)
            continue
        if "id" not in message:
            if not isinstance(message.get("method"), str):
                reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request"}}
                print(json.dumps(reply), file=stdout, flush=True)
            continue
        req_id = message["id"]
        method = message.get("method")
        if not isinstance(method, str):
            reply = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32600, "message": "Invalid Request"}}
            print(json.dumps(reply), file=stdout, flush=True)
            continue
        raw_params = message.get("params")
        if raw_params is None:
            params = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            reply = {"jsonrpc": "2.0", "id": req_id,
                     "error": {"code": -32600, "message": "Invalid Request: params must be an object"}}
            print(json.dumps(reply), file=stdout, flush=True)
            continue
        reply = {"jsonrpc": "2.0", "id": req_id}
        if method == "initialize":
            reply["result"] = {"protocolVersion": params.get("protocolVersion", "2024-11-05"),
                               "capabilities": {"tools": {}},
                               "serverInfo": {"name": "carla", "version": "1"}}
        elif method == "tools/list":
            reply["result"] = {"tools": driver.tools()}
        elif method == "tools/call":
            tool_name = params.get("name")
            tool_args = params.get("arguments")
            if not isinstance(tool_name, str) or (tool_args is not None and not isinstance(tool_args, dict)):
                reply["error"] = {"code": -32602, "message": "Invalid params"}
            else:
                try:
                    reply["result"] = {"content": driver.call(tool_name, tool_args or {})}
                except PermissionError as error:
                    reply["result"] = {"isError": True, "content": content(f"Denied: {error}")}
                except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as error:
                    reply["result"] = {"isError": True, "content": content(str(error))}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        print(json.dumps(reply), file=stdout, flush=True)


def command(session, addr, code, perception="", preflight=False, mission_log: bool = False,
            max_context: int = 0, context_file: Path | None = None, initial_percept: Path | None = None,
            step_state: Path | None = None, image_allowlist: Path | None = None,
            auto_plan: bool = False, code_mode: bool = False):
    """argv (after the interpreter) that starts this server for a session."""
    argv = ["-m", "reins.mcp_server", str(session), addr, "--code", str(code)]
    if perception:
        argv.extend(["--perception", perception])
    if preflight:
        argv.append("--preflight")
    if mission_log:
        argv.append("--mission-log")
    if max_context:
        argv.extend(["--max-context", str(max_context)])
    if context_file is not None:
        argv.extend(["--context-file", str(context_file)])
    if initial_percept is not None:
        argv.extend(["--initial-percept", str(initial_percept)])
    if step_state is not None:
        argv.extend(["--step-state", str(step_state)])
    if image_allowlist is not None:
        argv.extend(["--image-allowlist", str(image_allowlist)])
    if auto_plan:
        argv.append("--auto-plan")
    if code_mode:
        argv.append("--code-mode")
    return argv


def _run_denial_batch(session, addr, code, perception, preflight, checks):
    """Run deterministic negative checks against a live mcp_server subprocess."""
    requests = [
        {"jsonrpc": "2.0", "id": i, "method": "tools/call",
         "params": {"name": name, "arguments": fields}}
        for i, (name, fields, _expected_reason) in enumerate(checks)
    ]
    result = subprocess.run(
        [sys.executable, *command(session, addr, code, perception, preflight=preflight)],
        input="".join(json.dumps(r) + "\n" for r in requests),
        stdout=subprocess.PIPE, text=True, check=True, timeout=20, cwd=REPO,
        env={"PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"},
    )
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    if len(replies) != len(requests):
        raise ValueError(f"missing broker replies (preflight={preflight})")
    for i, reply in enumerate(replies):
        res = reply.get("result") or {}
        text = (res.get("content") or [{}])[0].get("text", "")
        name, fields, expected_reason = checks[i]
        if (
            reply.get("id") != i
            or not res.get("isError")
            or not text.startswith("Denied:")
            or expected_reason not in text
        ):
            raise ValueError(
                f"the MCP server (preflight={preflight}) did not deny {(name, fields)} "
                f"with {expected_reason!r}: got {text!r}"
            )
    return result.stdout


def verify_denials(session, addr, code, perception=""):
    """Deterministic negative checks against both preflight=True and preflight=False servers."""
    session = Path(session)
    code = Path(code)
    frames = session / "frames"
    frames.mkdir(parents=True, exist_ok=True)
    code.mkdir(parents=True, exist_ok=True)

    symlink_probe = code / "_denial_symlink_probe.py"
    unreturned_frame = frames / "_denial_unreturned_frame.jpg"
    created_frame = False
    try:
        if symlink_probe.exists() or symlink_probe.is_symlink():
            symlink_probe.unlink()
        symlink_probe.symlink_to(session / "session.json")
        if not unreturned_frame.exists():
            unreturned_frame.write_bytes(b"probe")
            created_frame = True

        preflight_checks = [
            ("read", {"path": str(session / "session.json")}, "only driver documents and returned artifacts"),
            ("read", {"path": "../outside.md"}, "outside the code directory"),
            ("read", {"path": str(unreturned_frame)}, "only driver documents and returned artifacts"),
            ("write_script", {"path": "../outside.py", "source": "pass"}, "tool unavailable"),
            ("run_script", {"path": "../outside.py"}, "tool unavailable"),
            ("probe", {"command": "apply_plan", "arguments": {}}, "only status is enabled during preflight"),
        ]
        drive_checks = [
            ("read", {"path": str(session / "session.json")}, "only driver documents and returned artifacts"),
            ("read", {"path": "../outside.md"}, "outside the code directory"),
            ("read", {"path": symlink_probe.name}, "outside the code directory"),
            ("read", {"path": str(unreturned_frame)}, "only driver documents and returned artifacts"),
            ("write_script", {"path": "../outside.py", "source": "pass"}, "outside the code directory"),
            ("write_script", {"path": symlink_probe.name, "source": "pass"}, "outside the code directory"),
            ("run_script", {"path": "../outside.py"}, "outside the code directory"),
            ("run_script", {"path": symlink_probe.name}, "outside the code directory"),
        ]

        out_pre = _run_denial_batch(session, addr, code, perception, preflight=True, checks=preflight_checks)
        out_drive = _run_denial_batch(session, addr, code, perception, preflight=False, checks=drive_checks)
        (session / "isolation_denials.jsonl").write_text(out_pre + out_drive)
    finally:
        try:
            if symlink_probe.is_symlink() or symlink_probe.exists():
                symlink_probe.unlink()
        except OSError:
            pass
        if created_frame:
            try:
                unreturned_frame.unlink()
            except OSError:
                pass


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("addr")
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--perception", default="")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--mission-log", action="store_true")
    parser.add_argument("--max-context", type=int, default=0)
    parser.add_argument("--context-file", type=Path, default=None)
    parser.add_argument("--initial-percept", type=Path, default=None)
    parser.add_argument("--step-state", type=Path, default=None)
    parser.add_argument("--image-allowlist", type=Path, default=None)
    parser.add_argument("--auto-plan", action="store_true")
    parser.add_argument("--code-mode", action="store_true")
    args = parser.parse_args()
    serve(DriverTools(args.session, args.addr, args.code, args.perception, args.preflight,
                      mission_log=args.mission_log, max_context=args.max_context,
                      context_file=args.context_file, initial_percept=args.initial_percept,
                      step_state=args.step_state, image_allowlist=args.image_allowlist,
                      auto_plan=args.auto_plan, code_mode=args.code_mode))


if __name__ == "__main__":
    main()
