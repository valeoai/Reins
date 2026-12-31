# Using Reins

The step-by-step setup, with a check at each step, is [AGENTS.md](../AGENTS.md). This page is the
reference: commands, configurations, agent families, and the rules for comparable results.

## Commands

You need Linux, an NVIDIA GPU (CARLA renders on it), ~40 GB of disk, [uv](https://docs.astral.sh/uv/),
and the CLI of at least one agent family, logged in.

```bash
git clone https://github.com/valeoai/Reins && cd Reins
bash scripts/setup.sh --bev           # CARLA 0.9.15 (reused if found), Bench2Drive (pinned + patched), perception tools
.venv/bin/reins doctor                # what is installed, what is missing, how to fix it

# 1. Check the simulator stack, without an LLM: a route follower drives one route.
.venv/bin/reins run 25378 --agent none --config cam

# 2. Check your agent CLI, without CARLA: the isolation preflight on a fake simulator (costs cents).
.venv/bin/reins check-agent claude     # the CLI's default model; --model to choose one

# 3. Start the perception tools in the background (configs depseg, bev, map, map-lidar), then drive.
bash scripts/start_perception.sh
.venv/bin/reins run 25378 --agent claude --model claude-opus-5-5 --config cam
.venv/bin/reins batch benchmark/routes/dev10.txt --agent codex --model gpt-6.2-sol --config cam
.venv/bin/reins summarize sessions/*
```

To drive AlpaSim scenes (real drives, reconstructed) instead of CARLA routes, see [ALPASIM.md](ALPASIM.md)
(`reins run --benchmark alpasim`). To run CARLA in a job on an HPC cluster while the agent stays on your
machine, see [HPC.md](HPC.md) (`reins run --hpc-pool`, `reins batch --hpc-lanes`).

## Configurations

The paper's perception ladder. Every configuration has the code tool: the agent writes Python
that reads the camera frames and calls the perception tools of its configuration.

| `--config` | The agent gets | Extra setup |
|---|---|---|
| `cam` | the cameras | none |
| `depseg` | + metric depth (Depth Pro 2) and instance segmentation (SAM 3), as a service its scripts call | `bash scripts/setup.sh --perception`, then `bash scripts/start_perception.sh` |
| `bev` | + a BEV segmentation tool (TransFuser v6, vision only): road users as 3D boxes and a bird's-eye map, plus a small perception library | `bash scripts/setup.sh --bev`, then `bash scripts/start_perception.sh` |
| `gt` | the simulator's ground truth (privileged track: every actor, lane, light and sign), as a reference | none |

Add `--benchmark fail2drive` for Fail2Drive (after `bash scripts/setup.sh --fail2drive`).
Fail2Drive is scored in pairs. See `benchmark/FAIL2DRIVE.md`.

Add `--benchmark tail2drive` for Tail2Drive (requires CARLA 1.0 + AdditionalMaps 1.0; setup with
`bash scripts/setup.sh --tail2drive`). Tail2Drive is scored by scenario oracle (`tools/t2d_score.py`).
See `benchmark/TAIL2DRIVE.md`.

Add `--benchmark longest6` (36 routes in `benchmark/routes/longest6.txt`) or `--benchmark town13`
(20 routes in `benchmark/routes/town13.txt`) for official CARLA Leaderboard 2.0 long-horizon
benchmarks (after `bash scripts/setup.sh --leaderboard2` or `--bev`). Both use stock CARLA 0.9.15
with official Leaderboard 2.0 rules (200 m route spacing, 180 s blocked timeout, no 4000-tick cap).

### Map-first (not in the paper)

| `--config` | The agent gets | Extra setup |
|---|---|---|
| `map` | a draft **text map** with every percept, made by the daemon from TransFuser v6 and SAM 3 + Depth Pro 2 (road, lanes, road users with their gaps, lights, stop zones, doubts); a library to refine it with code (`reins/map_lib`, no models); **no perception service** of its own | as `bev` |
| `map-lidar` | the same, with LEAD's two LiDARs and four radars for the daemon's TransFuser (its LiDAR checkpoint), and the draft checked against the LiDAR. The agent never gets a return | `bash scripts/setup_bev.sh --lidar`, then `BEV_CHECKPOINT=third_party/lead/outputs/checkpoints/noradar_resnet34 bash scripts/start_perception.sh` |

Every decision has three steps: the daemon's draft, the agent's refined map (written by its own
code), and a command that names the refined map (`map=`). The daemon refuses a moving command
without one. The agent reads `prompts/map_first.md` and `lib/README.md`. To cross moving traffic,
`crossing` gives start times and `apply_plan start_in=` sets off at one; `apply_plan stop_at=`
brakes to a stop zone or a point.

Knobs (environment, defaults in brackets): `MAP_SOURCES` (`tfv6,sam3`), `MAP_FORMAT`
(`lanes`; or `cuts`, `ascii`), `MAP_GATE` (1), `MAP_STOP_ZONES` (1), `MAP_TRACKS` (10: follow road
users from look to look; 0 = off). They are recorded in `driver.json`. The paper's configurations
keep their prompt, documents and library: `lib/scene.py` only gains an optional `lidar` argument,
which their drivers have no use for.

Sensors-track eligibility: the LiDARs and radars are SENSORS-track sensors, and only the daemon's
TransFuser reads them. Runs with and without the LiDAR are different measurements.

## Agent families

| `--agent` | CLI | Auth |
|---|---|---|
| `claude` | [Claude Code](https://docs.claude.com/en/docs/claude-code) (`claude`) | your `claude` login, or `ANTHROPIC_API_KEY` |
| `codex` | [Codex CLI](https://github.com/openai/codex) (`codex`, >= 0.178) | `$CODEX_HOME/auth.json` (`~/.codex/auth.json`), or `OPENAI_API_KEY` |
| `gemini` | Antigravity CLI (`agy`) | `$AGY_HOME` (`~/.gemini/antigravity-cli`), or `GEMINI_API_KEY` |

**How it works for any family.** The agent's CLI starts with **all of its built-in tools
disabled** (no shell, no file access, no web) and one MCP server, `carla`
(`../reins/mcp_server.py`), with four tools:

- `probe`: one command to the paused simulator (`status`, `percept`, `apply_plan`, ...).
- `read`: the driver documents (`driving_loop`, `driving_guide`, `protocol`, and `map_first`), an image the probe returned, or a `.txt`/`.json` file in your code directory.
- `write_script` and `run_script`: Python in a private code directory, run confined to the
  session's frames and the configuration's perception service.

Before every drive, an isolation preflight runs the agent's real CLI against the same server.
The agent must connect, read the protocol and call `status`, and use nothing else. During the
drive, any tool outside `carla` ends the run.

**Adding a family**: see [ADDING_AN_AGENT.md](ADDING_AN_AGENT.md).

## Rules for comparable results

- **Same prompt and documents.** The prompt (`reins/prompt.py`) and the three documents in
  `prompts/` are what the agent knows. Changing them makes results non-comparable: record any
  change next to the result.
- **One attempt per route.** Driving failures are never rerun. Infrastructure failures (CARLA
  crash, the route never loaded) are rerun.
- **Do not tune on the benchmark.** Bench2Drive and Fail2Drive routes are evaluation data.

## What is in this repository

```
reins/                  the daemon (agent.py runs inside the leaderboard and pauses the simulation),
                        the probe client, the MCP server, the code runner, the perception services,
                        AlpaSim session bridge (alpasim_session.py), and HPC relay/mailbox/batch (hpc_*.py)
reins/adapters/         one adapter per agent family
reins/driver_lib/       the perception library given to the agent in the CARLA bev configuration
reins/driver_lib_alpasim/ FlexFuser scene & lights library for AlpaSim bev runs
reins/map_lib/          the map library of the map-first configurations (map_builder.py makes the drafts)
prompts/                what the agent reads: driving_loop.md, operator_guide.md, protocol.md (and map_first.md)
benchmark/              route lists (dev10, smoke, Fail2Drive sets) and Fail2Drive scoring notes
patches/                minimal patches applied to Bench2Drive at setup
scripts/                setup and launch scripts (local CARLA, AlpaSim, perception, HPC pool)
third_party/            the vendored Fail2Drive leaderboard (MIT); everything else is fetched at setup
tools/                  scoring and summaries
```

CARLA and Bench2Drive are not vendored. CARLA is a ~20 GB binary, and Bench2Drive's license
(CC BY-NC-ND 4.0) does not allow redistributing a modified copy. `scripts/setup_bench2drive.sh`
clones a pinned commit and applies `patches/bench2drive-0.0.4-probe.patch`.

## Licenses of what setup fetches

| Component | License | Notes |
|---|---|---|
| CARLA 0.9.15 | MIT (code), CC-BY (assets) | |
| Bench2Drive | CC BY-NC-ND 4.0 | fetched and patched locally, never redistributed |
| Fail2Drive | MIT | vendored in `third_party/fail2drive` |
| Depth Pro 2 | research use only (model weights) | config `depseg` |
| SAM 3 | gated on Hugging Face | needs a token with access to `facebook/sam3` |
| TransFuser v6 ([LEAD](https://github.com/kesai-labs/lead), branch `cvpr2026`) | see upstream | config `bev`; pinned commit and checkpoint in `scripts/setup_bev.sh` |
