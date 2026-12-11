"""Agent families. Each one is an adapter (see base.py); all of them drive through reins.mcp_server."""

from reins.agents.claude import Claude
from reins.agents.codex import Codex
from reins.agents.gemini import Gemini

AGENTS = {cls.name: cls for cls in (Claude, Codex, Gemini)}


def get(name):
    try:
        return AGENTS[name]()
    except KeyError:
        raise SystemExit(f"unknown agent {name!r}; one of {', '.join(AGENTS)}") from None
