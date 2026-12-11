"""Agent families. Each one is an adapter (see base.py); all of them drive through reins.mcp_server."""

from reins.adapters.claude import Claude
from reins.adapters.codex import Codex
from reins.adapters.gemini import Gemini

AGENTS = {cls.name: cls for cls in (Claude, Codex, Gemini)}


def get(name):
    try:
        return AGENTS[name]()
    except KeyError:
        raise SystemExit(f"unknown agent {name!r}; one of {', '.join(AGENTS)}") from None
