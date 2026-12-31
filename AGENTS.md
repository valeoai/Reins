# AGENTS.md: set up Reins and drive

If you were asked to "set up this repo", this file is the whole procedure. Do the steps in order.
Each step has a check. Do not go on until it passes. At the end, report in the format of
[step 7](#7-report).

**Ground rules**

- **Do not edit this repository** (code, prompts, scripts) to get past a failure. Stop and
  report the failure and the fix you would make. The prompt and the documents in `prompts/`
  define the benchmark, and patches made on the fly make results incomparable.
- **Ask a person, do not work around it**, when a step needs one:
  - an agent CLI login;
  - a Hugging Face token with access to the gated `facebook/sam3`;
  - GPU or disk you do not have;
  - sudo.
- **Never read a running session's private files** (`session.json`, `config.yaml`,
  `evaluator.log`, route XMLs), and never pass them to a driving agent.
- **Infrastructure failures are rerun; driving failures never are.** A crash or a route that
  never loads is infrastructure. A collision, timeout or bad decision is the agent's result.

## 0. Requirements (check before installing)

Check these with `nvidia-smi`, `df -h` and `command -v`:

- Linux x86-64.
- An NVIDIA GPU with ≥ 24 GB, or two smaller GPUs.
- ~40 GB of free disk.
- `git`, `wget`, `curl` and `uv`. If `uv` is missing, install it with
  `curl -LsSf https://astral.sh/uv/install.sh | sh`.
- At least one agent CLI, installed and logged in: `claude`, `codex` or `agy`. Missing logins
  are reported in step 2. Only a person can fix them.

## 1. Install

```bash
bash scripts/setup.sh --bev
```

This installs everything: CARLA 0.9.15, Bench2Drive (pinned and patched), the daemon's
environment, Depth Pro 2 + SAM 3, and the BEV segmentation service (TransFuser v6 from LEAD).

- An existing CARLA 0.9.15 is reused if one is found, or if `CARLA_ROOT` points to it.
  Otherwise it is downloaded to `~/carla`.
- **Export the `CARLA_ROOT` it prints** in every shell that runs `reins`.
- Add `--fail2drive` only if Fail2Drive was asked for.
- If you have too little GPU memory for the perception tools, use plain `bash scripts/setup.sh`.
  Only the `cam` and `gt` configurations will then be available. Say so in the report.

Check: the script ends with `==> done`.

## 2. Doctor

```bash
.venv/bin/reins doctor
```

Check:

- Every line is `[ok]`, except the optional Fail2Drive line and the perception service, which
  starts in step 4.
- Each `[!!]` line prints its fix.
- Lines about a login or a Hugging Face token need a person: report them and continue with what
  works.

## 3. The simulator, without an LLM

```bash
.venv/bin/reins run 25378 --agent none --config cam
```

A route follower drives a short Town03 route in 2–5 minutes.

Check: the summary prints a driving score, and `sessions/<...>/result.json` exists. The score
is not expected to be 100: the follower ignores traffic.

If the route never loads, read `sessions/<...>/evaluator.log` and `carla.log`, run
`bash scripts/clean_carla.sh`, and retry once.

## 4. Perception tools

```bash
bash scripts/start_perception.sh
```

Check: it prints `perception service up`, and `reins doctor` now shows the perception service and
the BEV segmentation service as `[ok]`. Skip this step if step 1 installed without perception.

## 5. Each agent CLI, without CARLA

For every family that `doctor` lists as usable:

```bash
.venv/bin/reins check-agent <claude|codex|gemini>
```

This runs the isolation preflight against a fake simulator, with the CLI's default model. It
costs a few cents. Add `--model <id>` only if a model was asked for.

Check: `PASSED`. A failure names the tool the agent tried to use, or the evidence that was
missing.

## 6. One real drive per usable family

```bash
.venv/bin/reins run 25378 --agent <family> --config cam
.venv/bin/reins run 25381 --agent <family> --config bev      # if step 4 passed
```

Each route takes 5–30 minutes and 2–20 M tokens.

Check: `result.json` exists, and the summary prints DS, RC and infractions. Any score is a
valid result. Only a crash or a route that never loads is a failure.

To run more, list routes in a file and use `.venv/bin/reins batch <file> --agent ... --config ...`.
`benchmark/routes/dev10.txt` holds the paper's ten development routes. If you run in parallel,
give each run its own `--carla-port` (stride ≥ 10), `--probe-port` and `--gpu`.

## 7. Report

```
Machine:      GPU(s), CARLA_ROOT, which configurations are installed
Steps 1-6:    passed / failed (exact error, and the fix you would make) / skipped (why)
Drives:       route, agent, model (from sessions/<...>/driver.json), config, DS, RC, tokens if known
Needs a person: logins, tokens, hardware
```

## Where to change what (only when asked to develop Reins)

| To change | Edit |
|---|---|
| support a new agent CLI | add `reins/adapters/<name>.py` (copy `claude.py`), register it in `reins/adapters/__init__.py`, then `reins check-agent <name>` |
| the tools the agent sees | `reins/mcp_server.py` (all families at once) |
| the configurations | `CONFIGS` in `reins/run.py` |
| simulator-side commands | `reins/agent.py` (runs inside the leaderboard process; `help` lists commands) |
| the car's controller | `reins/pid.py`, `reins/config.yaml` |
| the map-first draft map | `reins/map_builder.py` (daemon side: calls the models), `reins/map_lib/` (what the agent gets: never a model call), config `text_map` |

Tests: `.venv/bin/python -m pytest -q` (no CARLA needed).
