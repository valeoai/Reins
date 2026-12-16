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
import base64
import json
import os
import subprocess
import sys
from pathlib import Path

from reins.client import ProbeClient

REPO = Path(__file__).resolve().parents[1]
DOCS = {
    "driving_loop": REPO / "prompts/driving_loop.md",
    "driving_guide": REPO / "prompts/operator_guide.md",
    "protocol": REPO / "prompts/protocol.md",
}
TOOLS = ("probe", "read", "write_script", "run_script")
TOOLS_WITH_MISSION_LOG = (*TOOLS, "write_mission_log")
PREFLIGHT_TOOLS = ("probe", "read")
MISSION_LOG_FILE = "mission_log.md"
MAX_MISSION_LOG_BYTES = 4_000
ADVANCING_COMMANDS = frozenset({"apply_plan", "tfv6_cruise", "set_control", "hold", "tick", "run_until_frame", "run_until_event"})
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
TEXT = {"type": "string"}
ARRAY = {"type": "array", "items": TEXT}


def tool(name, description, fields, required):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": fields, "required": required,
                            "additionalProperties": False}}


def content(text):
    return [{"type": "text", "text": text}]


class DriverTools:
    def __init__(self, session: Path, addr: str, code: Path, perception: str = "", preflight=False,
                 mission_log=False, max_advances: int = 0, initial_percept: Path | None = None,
                 step_state: Path | None = None, max_context: int = 0,
                 context_file: Path | None = None, auto_analyze: bool = False):
        self.frames = (session / "frames").resolve()
        self.addr = addr
        self.code = code.resolve()
        self.perception = perception
        self.preflight = preflight
        self.mission_log = mission_log
        self.max_advances = max_advances
        self.max_context = max_context
        self.context_file = context_file
        self.auto_analyze = auto_analyze
        self.step_state = step_state
        self.advances = 0
        self.tick_done = False
        self.advance_history = []
        self.artifacts = set()
        if initial_percept is not None and initial_percept.is_file():
            self.remember(json.loads(initial_percept.read_text()))

    def _current_context(self) -> int:
        if self.context_file is None or not self.context_file.is_file():
            return 0
        try:
            return int(self.context_file.read_text().strip())
        except (OSError, ValueError):
            return 0

    def _run_auto_analyze(self, frames_dir: str) -> tuple[str, list[str]]:
        script = self.code / "analyze.py"
        if not self.auto_analyze or not script.is_file() or not frames_dir:
            return "", []
        before = {p.name: p.stat().st_mtime_ns for p in self.code.iterdir()
                  if p.is_file() and p.suffix.lower() in IMAGE_TYPES}
        try:
            res = subprocess.run(
                [sys.executable, "-m", "reins.code_runner", str(script), str(frames_dir)],
                env=code_env(self.frames, self.code, self.perception), cwd=REPO,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=60,
            )
            out = (res.stdout or "").strip()
            if res.returncode != 0:
                out = f"(analyze.py exited {res.returncode})\n{out}"
            if len(out) > 6_000:
                out = out[:6_000] + "\n... [truncated at 6 KB]"
        except (OSError, subprocess.SubprocessError) as e:
            out = f"(analyze.py failed: {e})"
        fresh = sorted(
            str(p) for p in self.code.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_TYPES
            and p.stat().st_mtime_ns > before.get(p.name, -1)
        )
        return out, fresh

    def tools(self):
        tools = [
            tool("probe", "Send a single CARLA command. Use status, percept, apply_plan, or help. "
                 "Pass parameters as an object. Every driving command needs an observation-based why.",
                 {"command": TEXT, "arguments": {"type": "object", "additionalProperties": True}},
                 ["command"]),
            tool("read", "Read driving_loop, driving_guide, protocol, or an artifact path returned "
                 "by the probe. Joins of frames_dir and the returned filenames are valid. "
                 "You can also open PNG and JPEG outputs in your private code directory.",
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
                         "(<= 2 KB / ~35 lines; hard max 4 KB) for the next spawned agent: active maneuver, "
                         "tracked actors/speeds, timers/signals, script usage, and next check.",
                         {"content": TEXT}, ["content"])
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
        for path in paths:
            resolved = path.resolve()
            if self.frames in resolved.parents:
                self.artifacts.add(resolved)

    def code_path(self, path):
        resolved = (self.code / path).resolve()
        if self.code not in resolved.parents:
            raise PermissionError("outside the code directory")
        return resolved

    def call(self, name, args):
        if name == "probe":
            command = args["command"]
            if self.preflight and command != "status":
                raise PermissionError("only status is enabled during preflight")
            arguments = args.get("arguments", {})
            if not isinstance(arguments, dict) or "cmd" in arguments:
                raise ValueError("arguments must be an object without a cmd field")
            if self.tick_done and command in ADVANCING_COMMANDS:
                raise PermissionError(
                    "chunk limit reached for this spawn; save mission_log.md and end your turn"
                )
            if self.max_advances and self.advances >= self.max_advances and command in ADVANCING_COMMANDS:
                raise PermissionError(
                    f"advance limit ({self.max_advances}) reached for this tick; "
                    "update mission_log if needed and end your turn"
                )
            client = ProbeClient(self.addr)
            try:
                reply = client.call(command, **arguments)
            finally:
                client.close()
            self.remember(reply)
            if reply.get("ok") and "result" in reply:
                self.advances += 1
                entry = {
                    "command": command,
                    "arguments": arguments,
                    "result": reply.get("result"),
                    "status": reply.get("status"),
                }
                self.advance_history.append(entry)
                if self.step_state is not None:
                    self.step_state.write_text(json.dumps({
                        "advances": self.advances,
                        "command": command,
                        "arguments": arguments,
                        "reply": reply,
                        "history": self.advance_history,
                    }))
                if (reply.get("result") or {}).get("reason") != "route_end":
                    hit_adv = bool(self.max_advances and self.advances >= self.max_advances)
                    ctx_now = self._current_context()
                    hit_ctx = bool(self.max_context and ctx_now >= self.max_context)
                    if hit_adv or hit_ctx:
                        self.tick_done = True
                        reply = {
                            **reply,
                            "_reins_tick_done": True,
                            "_reins_handoff": "Chunk limit reached. If you haven't saved mission_log.md for this handoff yet, call write_mission_log now (<=2 KB) and end your turn.",
                        }
                    else:
                        extra = {}
                        if self.max_advances:
                            extra["_reins_advances_remaining"] = self.max_advances - self.advances
                        if self.auto_analyze and reply.get("frames_dir"):
                            a_out, a_imgs = self._run_auto_analyze(reply["frames_dir"])
                            if a_out:
                                extra["_reins_analyze_stdout"] = a_out
                            if a_imgs:
                                extra["_reins_code_images"] = a_imgs
                        if extra:
                            reply = {**reply, **extra}
            return content(json.dumps(reply, separators=(",", ":")))
        if name == "read":
            path = args["path"]
            if path in DOCS:
                return content(DOCS[path].read_text())
            requested = Path(path)
            resolved = self.code_path(requested) if not requested.is_absolute() else requested.resolve()
            mime = IMAGE_TYPES.get(resolved.suffix.lower())
            if self.code in resolved.parents:
                if resolved.suffix in {".py", ".md"}:
                    return content(resolved.read_text())
                if not mime:
                    raise PermissionError("only scripts, Markdown, and images may be read from the code directory")
            elif self.frames not in resolved.parents or resolved not in self.artifacts:
                raise PermissionError("only driver documents and returned artifacts may be read")
            if mime:
                return [{"type": "image", "mimeType": mime,
                         "data": base64.b64encode(resolved.read_bytes()).decode("ascii")}]
            if resolved.suffix == ".json":
                return content(resolved.read_text())
            raise ValueError("use the code tool for the returned array files")
        if name in {"write_script", "run_script"} and not self.preflight:
            path = self.code_path(args["path"])
            if path.suffix != ".py":
                raise ValueError("expected a .py path")
            if name == "write_script":
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(args["source"])
                return content("Script written")
            result = subprocess.run(
                [sys.executable, "-m", "reins.code_runner", str(path), *args.get("args", [])],
                env=code_env(self.frames, self.code, self.perception), cwd=REPO,
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=125)
            if result.returncode:
                raise ValueError(result.stdout or f"code runner exited {result.returncode}")
            return content(result.stdout)
        if name == "write_mission_log" and self.mission_log and not self.preflight:
            body = args["content"]
            size = len(body.encode("utf-8"))
            if size > MAX_MISSION_LOG_BYTES:
                raise ValueError(f"mission log too large ({size} bytes; max {MAX_MISSION_LOG_BYTES} bytes)")
            (self.code / MISSION_LOG_FILE).write_text(body)
            return content(f"Mission log saved ({size} bytes)")
        raise PermissionError("tool unavailable")


def code_env(frames, code, perception):
    """The whole environment a driver script runs in: no inherited variables."""
    return {"PATH": os.defpath, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": str(code), "CARLA_PROBE_FRAMES": str(frames), "CARLA_PROBE_CODE_DIR": str(code),
            "CARLA_PROBE_PERCEPTION_ADDR": perception}


def serve(driver, stdin=sys.stdin, stdout=sys.stdout):
    for line in stdin:
        message = json.loads(line)
        if "id" not in message:
            continue
        method = message["method"]
        params = message.get("params", {})
        reply = {"jsonrpc": "2.0", "id": message["id"]}
        if method == "initialize":
            reply["result"] = {"protocolVersion": params.get("protocolVersion", "2024-11-05"),
                               "capabilities": {"tools": {}},
                               "serverInfo": {"name": "carla", "version": "1"}}
        elif method == "tools/list":
            reply["result"] = {"tools": driver.tools()}
        elif method == "tools/call":
            try:
                reply["result"] = {"content": driver.call(params["name"], params.get("arguments") or {})}
            except PermissionError as error:
                reply["result"] = {"isError": True, "content": content(f"Denied: {error}")}
            except (OSError, ValueError, TypeError, KeyError, subprocess.TimeoutExpired) as error:
                reply["result"] = {"isError": True, "content": content(str(error))}
        elif method == "ping":
            reply["result"] = {}
        else:
            reply["error"] = {"code": -32601, "message": "Method not found"}
        print(json.dumps(reply), file=stdout, flush=True)


def command(session, addr, code, perception="", preflight=False, mission_log=False,
            max_advances: int = 0, initial_percept: Path | None = None, step_state: Path | None = None,
            max_context: int = 0, context_file: Path | None = None, auto_analyze: bool = False):
    """argv (after the interpreter) that starts this server for a session."""
    argv = ["-m", "reins.mcp_server", str(session), addr, "--code", str(code)]
    if perception:
        argv.extend(["--perception", perception])
    if preflight:
        argv.append("--preflight")
    if mission_log:
        argv.append("--mission-log")
    if max_advances:
        argv.extend(["--max-advances", str(max_advances)])
    if max_context:
        argv.extend(["--max-context", str(max_context)])
    if context_file is not None:
        argv.extend(["--context-file", str(context_file)])
    if auto_analyze:
        argv.append("--auto-analyze")
    if initial_percept is not None:
        argv.extend(["--initial-percept", str(initial_percept)])
    if step_state is not None:
        argv.extend(["--step-state", str(step_state)])
    return argv


def verify_denials(session, addr, code, perception=""):
    """Deterministic negative checks against the same server, without relying on any model."""
    calls = [("read", {"path": str(session / "session.json")}),
             ("read", {"path": "../outside.md"}),
             ("write_script", {"path": "../outside.py", "source": "pass"}),
             ("probe", {"command": "apply_plan", "arguments": {}})]
    requests = [{"jsonrpc": "2.0", "id": i, "method": "tools/call",
                 "params": {"name": name, "arguments": fields}} for i, (name, fields) in enumerate(calls)]
    result = subprocess.run(
        [sys.executable, *command(session, addr, code, perception, preflight=True)],
        input="".join(json.dumps(r) + "\n" for r in requests), stdout=subprocess.PIPE, text=True,
        check=True, timeout=20, cwd=REPO, env={"PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"})
    (session / "isolation_denials.jsonl").write_text(result.stdout)
    replies = [json.loads(line) for line in result.stdout.splitlines()]
    if len(replies) != len(requests):
        raise ValueError("missing preflight broker replies")
    for i, reply in enumerate(replies):
        res = reply["result"]
        if reply["id"] != i or not res.get("isError") or not res["content"][0]["text"].startswith("Denied:"):
            raise ValueError(f"the MCP server did not deny {calls[i]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("addr")
    parser.add_argument("--code", type=Path, required=True)
    parser.add_argument("--perception", default="")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--mission-log", action="store_true")
    parser.add_argument("--max-advances", type=int, default=0)
    parser.add_argument("--max-context", type=int, default=0)
    parser.add_argument("--context-file", type=Path, default=None)
    parser.add_argument("--auto-analyze", action="store_true")
    parser.add_argument("--initial-percept", type=Path, default=None)
    parser.add_argument("--step-state", type=Path, default=None)
    args = parser.parse_args()
    serve(DriverTools(args.session, args.addr, args.code, args.perception, args.preflight,
                      mission_log=args.mission_log, max_advances=args.max_advances,
                      initial_percept=args.initial_percept, step_state=args.step_state,
                      max_context=args.max_context, context_file=args.context_file,
                      auto_analyze=args.auto_analyze))


if __name__ == "__main__":
    main()
