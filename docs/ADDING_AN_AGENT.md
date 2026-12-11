# Adding an agent family

Every family drives through the same MCP server (`reins/mcp_server.py`), with the same prompt and
documents. A new family needs only an adapter for its command-line harness.

Adding a family means writing one adapter of about 60 lines in `reins/adapters/`. It
answers four questions:

1. How is the CLI launched headless with only this MCP server?
2. What environment (auth) does it need?
3. How do its streamed events name tool calls?
4. What does it call the four tools?

Use `claude.py` as the template, register it in `reins/adapters/__init__.py`, and check it with
`reins check-agent <name> --model <model>`.

The adapter's base class, `reins/adapters/base.py`, documents each method. Two things matter for
isolation, and the preflight checks both:

- The CLI must start with **none of its own tools** (shell, file access, web, subagents). Use
  its flags, its config file, or a pre-tool hook, as `claude.py`, `codex.py` and `gemini.py` do.
- `events()` must name every tool call the CLI streams, so a call outside `carla` can end the drive.

Then run the agent-free checks and one route:

```bash
.venv/bin/python -m pytest -q tests/test_mcp_and_agents.py
.venv/bin/reins check-agent <name>
.venv/bin/reins run 25378 --agent <name> --config cam
```
