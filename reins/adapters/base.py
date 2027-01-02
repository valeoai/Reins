"""What an agent family must provide to drive in Reins.

Every family drives through the same MCP server (reins.mcp_server) with the same prompt and
documents. An adapter only answers four questions about its command-line harness:

  1. How is it launched headless, with the `carla` MCP server as its ONLY tools?   -> prepare(), command()
  2. What environment does it need (auth, home directory)?                          -> environment()
  3. How do its streamed events name tool calls and their results?                  -> events()
  4. What does it call the four tools, so the prompt can name them?                 -> tool_names

To add a family, subclass Agent in a new module and register it in reins/adapters/__init__.py.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from reins.mcp_server import TOOLS


def copy_secret(src: Path, dst: Path) -> None:
    """Copy a credential file atomically with mode 0o600 (no permissive umask window)."""
    data = src.read_bytes()
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.chmod(fd, 0o600)
        with os.fdopen(fd, "wb") as f:
            fd = -1
            f.write(data)
    finally:
        if fd >= 0:
            os.close(fd)


@dataclass
class Event:
    """One tool event from an agent's stream, with the tool named generically.

    tool: one of reins.mcp_server.TOOLS, or the family's own name for anything else (always refused).
    text: the tool's output when the event carries it (None for a call whose result comes later).
    """
    tool: str
    args: Dict = field(default_factory=dict)
    text: Optional[str] = None
    ok: bool = True
    allowed_extra: bool = False  # a family-specific read the adapter has itself checked (see Gemini)


class Agent:
    name = "base"
    cli = ""                      # executable that must be on PATH
    tool_names: Dict[str, str] = {}  # generic tool -> the name the agent sees
    prompt_note = ""              # extra sentences the family needs in its prompt (e.g. how images arrive)

    def available(self) -> Optional[str]:
        return shutil.which(self.cli)

    def version(self) -> str:
        import subprocess
        try:
            return subprocess.check_output(
                [self.cli, "--version"], text=True, stderr=subprocess.PIPE, timeout=15
            ).strip()
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    def logged_in(self) -> bool:
        """Whether credentials for the CLI are present (a person must log in otherwise)."""
        return True

    def environment(self, home: Path) -> Dict[str, str]:
        raise NotImplementedError

    def prepare(self, home: Path, work: Path, mcp_argv: List[str], allowed: Iterable[str]) -> None:
        """Write the family's config so that only the `carla` server's `allowed` tools are usable."""
        raise NotImplementedError

    def command(self, home: Path, prompt: str, model: str, effort: str) -> List[str]:
        raise NotImplementedError

    def stdin(self, prompt: str) -> Optional[str]:
        """Text sent on stdin (None: the prompt is passed on the command line)."""
        return None

    def events(self, row: Dict) -> Iterable[Event]:
        raise NotImplementedError

    def final_text(self, row: Dict) -> Optional[str]:
        """The agent's closing message, if this row carries it."""
        return None

    def usage(self, row: Dict) -> Optional[Dict[str, int]]:
        """Token usage dict reported on this streamed row, if any."""
        return None

    def context_tokens(self, row: Dict) -> Optional[int]:
        """Active context size (input + cache_read) reported on an intermediate turn, if any."""
        return None

    # helpers -----------------------------------------------------------------------------------------
    @staticmethod
    def parse(line: str) -> Optional[Dict]:
        line = line.strip()
        if not line:
            return None
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return None
        return row if isinstance(row, dict) else None
