# Tail2Drive

Everything specific to the `tail2drive` benchmark: what it measures, how its simulator and runtime
differ from Bench2Drive and Fail2Drive, and how results are reported.

**This file is operator-facing and the driver must not read it.** Tail2Drive is a held-out long-tail
benchmark; its scenario definitions, assets, and oracles must never be exposed to a driving agent or
used to tune one.

## What it is

[Tail2Drive](https://github.com/valeoai/tail2drive) (Apache-2.0, `arXiv:2612.29206`): 75 rare,
closed-loop long-tail driving scenarios in **CARLA 1.0** (Unreal Engine 5), each paired with a
scenario oracle that judges the behavior the situation calls for (hazard contact, holds, directing,
or scenario-specific rules).

| | `bench2drive` (default) | `tail2drive` |
|---|---|---|
| what it measures | 220 standard routes across 44 scenarios | 75 rare long-tail scenarios across 10 categories |
| headline number | mean DS | **Success rate (SR)**; also reports DS and HM |
| simulator | stock CARLA 0.9.15 (`CarlaUE4.sh`) | **CARLA 1.0 + AdditionalMaps 1.0** (`CarlaUnreal.sh`) + v1.0.1 content packs |
| runtime | patched `third_party/Bench2Drive` | Tail2Drive's pinned `carla_garage` runtime (`CORNER_RUNTIME`) + `gates/lb_entry.py` |
| python env | `.venv` (`carla==0.9.15`) | `.venv-tail2drive` (`carla==1.0`, `shapely==1.8.5.post1` built from source) |
| route id | numeric (`2091`) | scenario id (`busstop-0006`; XML `<route id=...>` is not unique) |
| seed | default `0` | release seed **`1`** |
| route budget | hard cap of 4000 ticks | no tick cap (removed by `standalone-runtime.patch`) |
| blocked timeout | 60 s (`min_speed=0.1`) | 60 s (`CORNER_BLOCKED_S=60`, `min_displacement=2.0 m`) |
| sensors / infractions | Bench2Drive SENSORS track | same sensors, route format, and infraction rules (`gnss_to_legacy` maps 1.0 GNSS back to 0.9.15) |
| report with | `tools/summarize_results.py` | `tools/t2d_score.py` (reads `scored.json` produced by Tail2Drive's own adjudicator) |

Tail2Drive **cannot** run against CARLA 0.9.15: the content packs and maps (`Town_C`, `Eixample`,
`_Opt` classic maps) exist only in CARLA 1.0. `scripts/run_session_tail2drive.sh` checks for
`CarlaUnreal.sh` and mounted `carla-pack.json` packs and refuses to fall back to 0.9.15.

## Setup

```bash
T2D_CARLA_ROOT=$HOME/carla-1.0 bash scripts/setup_tail2drive.sh
```

Or via `bash scripts/setup.sh --tail2drive`. This clones `valeoai/tail2drive` (pinned) into
`third_party/tail2drive`, verifies the 75-route manifest, installs the pinned `carla_garage`
runtime, downloads and SHA-256 checks the v1.0.1 content packs, and creates `.venv-tail2drive`.

Tail2Drive recommends Docker (`carlasim/carla:1.0` + AdditionalMaps 1.0 + NVIDIA Vulkan ICD).
Inside that container, set `T2D_CARLA_ROOT=/workspace`, `T2D_PYTHON=python3`, `CORNER_PACKS=/packs`,
and `CORNER_RUNTIME=/opt/tail2drive/.runtime/carla-garage/Bench2Drive`.

## Route sets

| set | file | routes | purpose |
|---|---|---:|---|
| t2d_smoke | `benchmark/routes/t2d_smoke.txt` | 10 | one route per category (`busstop-0006` first); plumbing check only |
| t2d_full | `benchmark/routes/t2d_full.txt` | 75 | the pinned `2026-12-17-75-routes` release |

## Running

```bash
.venv/bin/reins run busstop-0006 --benchmark tail2drive --agent none --config cam
.venv/bin/reins run busstop-0006 --benchmark tail2drive --agent codex --model gpt-6.2-sol --config bev
.venv/bin/reins batch benchmark/routes/t2d_smoke.txt --benchmark tail2drive --agent codex --model gpt-6.2-sol --config bev
.venv/bin/reins batch benchmark/routes/t2d_full.txt --benchmark tail2drive --hpc-lanes 4 --out sessions/t2d --agent codex --model gpt-6.2-sol --config bev
```

## How scoring works

`scripts/run_session_tail2drive.sh` wraps the evaluator with `reins/tail2drive_entry.py` (which
chains onto Tail2Drive's `gates/lb_entry.py` for the `Town_C`/`Eixample` fixes and
`CORNER_SCORE_TRACE=1`, plus hooks `set_scenario` for Reins). It monitors `corner_*.json` and stops
the evaluator 10 s after `contact: true` or `oracle.decided: true` (matching `gates/run_gates.py`),
then calls `reins/tail2drive_finalize.py` to write `report.json` and `scored.json` using Tail2Drive's
own `evaluation_evidence.py`, `hazard_driving_score.py`, and `inventory.py`.

Each session directory is also directly compatible with Tail2Drive's own `tools/rescore_run.py`
(`run.log` is symlinked to `evaluator.log`).

## Reporting

Report from `tools/t2d_score.py`: coverage (`n/75 unique scored`, plus any unscored count), **SR %**,
**DS**, **HM**, outcome counts (`ok`, `hit`, `disobeyed`, `collided`, `unfinished`, `unscored`), and
the per-category breakdown. Record the track, model, repo commit, Tail2Drive revision, seed (`1`),
and `CORNER_BLOCKED_S` (`60`).
