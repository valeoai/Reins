# AGENTS.md: setting up and running Reins (for coding agents and people)

You are probably here to install Reins and drive a route with some agent. Follow these steps in
order. Each step has a check; do not go on until it passes.

## 1. Install

```bash
bash scripts/setup.sh          # add --perception, --bev or --fail2drive for those configurations
.venv/bin/reins doctor
```

`doctor` prints `[ok]` or `[!!]` with the fix for each item. CARLA needs an NVIDIA GPU and
~30 GB. If `setup_carla.sh` fails on the download, set `CARLA_DOWNLOAD_BASE` to a mirror.

## 2. Check the simulator, without an LLM

```bash
.venv/bin/reins run 25378 --agent none --config cam
```

Route 25378 is a short Town03 route (no large map). This takes 2–5 minutes. It passes when `sessions/<...>/result.json` exists and the summary
prints a driving score. A route follower that ignores traffic is expected to score below 100. If
the route never loads, read `sessions/<...>/evaluator.log` and `carla.log`, run
`bash scripts/clean_carla.sh`, and retry.

## 3. Check the agent CLI, without CARLA

```bash
.venv/bin/reins check-agent <claude|codex|gemini> --model <model id>
```

It passes when it prints `PASSED`. A failure names the tool the agent tried to use, or the
missing evidence. The transcript path is printed.

## 4. Drive

```bash
.venv/bin/reins run <route> --agent <family> --model <model id> --config <cam|depseg|bev|gt>
```

A Bench2Drive route takes 5–30 minutes and 2–20 M tokens depending on the model. Run routes in
parallel only with distinct ports: `--carla-port` (stride ≥ 10), `--probe-port` and `--gpu`.

## Rules you must keep

- **Never read a session's private files while it runs** (`session.json`, `config.yaml`,
  `evaluator.log`, the route XML). The driving agent is isolated from them, and you must not
  pass them to it.
- **Do not edit `prompts/` or `reins/prompt.py`** to make a run work. They define the
  benchmark condition. If you change them, say so next to every result.
- **Rerun infrastructure failures, never driving failures.** A crash before the route loaded is
  infrastructure. A collision, timeout or bad decision is the agent's result.
- **Bench2Drive and Fail2Drive are evaluation sets.** Do not tune prompts, tools or libraries
  on their routes.

## Layout and where to change what

| To change | Edit |
|---|---|
| support a new agent CLI | add `reins/adapters/<name>.py` (copy `claude.py`), register it in `reins/adapters/__init__.py`, then `reins check-agent` |
| the tools the agent sees | `reins/mcp_server.py` (all families at once) |
| the configurations | `CONFIGS` in `reins/run.py` |
| simulator-side commands | `reins/agent.py` (runs inside the leaderboard process; `help` lists commands) |
| the car's controller | `reins/pid.py`, `reins/config.yaml` |

Tests: `.venv/bin/python -m pytest -q` (no CARLA needed).
