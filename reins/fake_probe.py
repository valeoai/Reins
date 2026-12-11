"""A stand-in for the simulator's probe socket, for checking an agent family without CARLA.

It answers `status` like a paused session and refuses everything else. `reins.doctor --agent`
uses it to run the real isolation preflight: the agent CLI must start, connect to the carla MCP
server, read `protocol`, call `status`, and use no other tool.
"""

from __future__ import annotations

import json
import socket
import threading

STATUS = {"ok": True, "status": {"step": 0, "ticks_left": 4000, "access": "sensors", "mode": "paused",
                                 "speed_mps": 0.0, "note": "fake probe: no simulator is running"}}


class FakeProbe:
    def __init__(self, host="127.0.0.1", port=0):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind((host, port))
        self.sock.listen(4)
        self.addr = f"{host}:{self.sock.getsockname()[1]}"
        self.commands = []
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self._client, args=(conn,), daemon=True).start()

    def _client(self, conn):
        with conn, conn.makefile("rw") as f:
            for line in f:
                try:
                    cmd = json.loads(line).get("cmd")
                except json.JSONDecodeError:
                    cmd = None
                self.commands.append(cmd)
                reply = STATUS if cmd == "status" else {"ok": False, "error": f"fake probe: {cmd} unavailable"}
                f.write(json.dumps(reply) + "\n")
                f.flush()

    def close(self):
        self.sock.close()
