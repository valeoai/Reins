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
    "map_first": REPO / "prompts/map_first.md",      # map-first sessions only (--config map, map-lidar)
}
TOOLS = ("probe", "read", "write_script", "run_script")
PREFLIGHT_TOOLS = ("probe", "read")
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
# probe arguments attach=true: the small views map-first drivers opened most (Sol dev10 transcripts, 2026-12-21)
ATTACH_DEFAULT = ("CAM_FRONT", "CAM_BACK", "TFV6_1", "TFV6_3")
ATTACH_MAX = 8
TEXT = {"type": "string"}
ARRAY = {"type": "array", "items": TEXT}


def tool(name, description, fields, required):
    return {"name": name, "description": description,
            "inputSchema": {"type": "object", "properties": fields, "required": required,
                            "additionalProperties": False}}


def content(text):
    return [{"type": "text", "text": text}]


class DriverTools:
    def __init__(self, session: Path, addr: str, code: Path, perception: str = "", preflight=False):
        self.frames = (session / "frames").resolve()
        self.addr = addr
        self.code = code.resolve()
        self.perception = perception
        self.preflight = preflight
        self.artifacts = set()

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

    def attachments(self, reply, attach):
        """`attach` on a probe call: the reply's own camera images come back with it, so looking costs no extra step.
        true = ATTACH_DEFAULT; or a list of camera names from the reply's files (e.g. CAM_FRONT, CAM_FRONT_full)."""
        if not reply.get("frames_dir") or not reply.get("files"):
            return content("attach: this reply returned no images (use percept=true on the command)")
        names = list(ATTACH_DEFAULT) if attach is True else attach
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            return content("attach: give true or a list of camera names")
        files = {Path(f).stem: f for f in reply["files"] if Path(f).suffix.lower() in IMAGE_TYPES}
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
            arguments = dict(arguments)
            attach = arguments.pop("attach", None)    # handled here, never sent to the daemon
            client = ProbeClient(self.addr)
            try:
                reply = client.call(command, **arguments)
            finally:
                client.close()
            self.remember(reply)
            # A map-first session's text map is laid out in lines: send it as text, not inside the JSON.
            rows = reply.pop("map", None) if isinstance(reply.get("map"), list) else None
            out = content(json.dumps(reply, separators=(",", ":"))) + (content("\n".join(rows)) if rows else [])
            return out + self.attachments(reply, attach) if attach else out
        if name == "read":
            path = args["path"]
            if path in DOCS:
                return content(DOCS[path].read_text())
            requested = Path(path)
            resolved = self.code_path(requested) if not requested.is_absolute() else requested.resolve()
            mime = IMAGE_TYPES.get(resolved.suffix.lower())
            if self.code in resolved.parents:
                if resolved.suffix in {".py", ".md", ".txt", ".json"}:   # .txt: a map-first session's refined maps
                    return content(resolved.read_text())
                if not mime:
                    raise PermissionError("only scripts, text, JSON, Markdown, and images may be read from the code directory")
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


def command(session, addr, code, perception="", preflight=False):
    """argv (after the interpreter) that starts this server for a session."""
    argv = ["-m", "reins.mcp_server", str(session), addr, "--code", str(code)]
    if perception:
        argv.extend(["--perception", perception])
    if preflight:
        argv.append("--preflight")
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
    args = parser.parse_args()
    serve(DriverTools(args.session, args.addr, args.code, args.perception, args.preflight))


if __name__ == "__main__":
    main()
