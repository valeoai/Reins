"""The canonical driver prompt. One text for every agent family; only the tool names differ.

Changing it makes results non-comparable: record the change next to any result.
"""

from __future__ import annotations

from pathlib import Path

from reins.mcp_server import DOCS, REPO

LIBRARY_README = REPO / "reins" / "driver_lib" / "README.md"

BASE = """You are the driver in a CARLA {leaderboard} benchmark run on the {track} track. A probe session for
one route is already running and paused, waiting for your commands.

Send commands with {probe}, one command per tool call. Use its arguments object for command
parameters. Camera and BEV commands return image paths; open them with {read}. Every driving
command must include why saying what you observed and why this command follows from it; it is logged
for review. {only}

Before your first command, read driving_loop (skip its section 1 "Launch": the session is already
up; also skip the summarize step in section 4), then driving_guide and protocol with {read}, and
follow them. Map shell and file-reading examples in those documents to the carla tools.

Drive the route until an advance returns route_end. If the daemon closes the connection without a
reply, stop and report an unknown outcome. Then reply with a short account of the drive.
Write that account as a debrief for the people improving this harness and for future drivers, under
exactly these headings, concrete (numbers, commands, moments) and under 450 words:
## Outcome (the result you believe you got, and anything scored against you)
## What worked
## What did not work (mistakes, near misses, wasted time)
## Surprises (anything about the car, controller, daemon, tools or scenario that differed from what
the guide or the replies led you to expect)
## What would have helped (information, tools or guide changes; general lessons, not route tactics)
## One-line lesson
"""

CODE = """
This session has the code tool (driving_guide §8b). Write Python files with {write_script}
and execute them with {run_script}, using paths relative to your private code directory.
A script may read the frames a percept returns and the camera model at <frames_dir>/../cameras.json.
Use it for anything measurable: distances, gaps, clearances.
Open script-generated PNG and JPEG files in your private code directory with {read}.
"""

PERCEPTION = """Your scripts may also call the perception service at http://{addr} (metric depth and
segmentation from a camera image; OPERATOR_GUIDE.md §8c).
"""

LIBRARY = "A perception library is already installed at lib: read its README.md before driving.\n"

BEV = """This session also runs TransFuser v6 perception: lib/scene.py (see the README) gives road users as
boxes and a bird's-eye map of road, lane markings and traffic lights.
"""

PRIVILEGED = """
This session has the privileged extras (OPERATOR_GUIDE.md §8e): every actor's type and how it
treats you, the scorer's rules with its live state, the scenarios ahead, and the predict and
plan_check commands for where your own car will go.
"""


def build(agent, leaderboard: str, track: str, perception_addr: str = "", library=False, bev=False,
          privileged=False) -> str:
    n = agent.tool_names
    only = agent.prompt_note or "Use only the carla tools."
    text = BASE.format(leaderboard=leaderboard, track=track, probe=n["probe"], read=n["read"], only=only)
    if privileged:
        text += PRIVILEGED
    text += CODE.format(write_script=n["write_script"], run_script=n["run_script"], read=n["read"])
    if perception_addr:
        text += PERCEPTION.format(addr=perception_addr)
    if library:
        text += LIBRARY
    if bev:
        text += BEV
    return text


STATELESS_BASE = """You are the driver in a CARLA {leaderboard} benchmark run on the {track} track, running in
stateless-tick mode: a fresh agent is spawned every {step_phrase} to eliminate long-context cache reads.
A probe session for one route is already running and paused, waiting for your command.

Send commands with {probe}, one command per tool call. Use its arguments object for command
parameters. Camera and BEV paths returned by the pre-fetched percept (or probe) can be opened with
{read}. Every driving command must include why saying what you observed and why this command follows
from it; it is logged for review. {only}

All reference documents (driving_loop, driving_guide, protocol{lib_ref}) are INLINED below — do NOT
waste tool calls reading them again. Skip section 1 ("Launch") and the summarize step in section 4
of driving_loop. Map shell and file-reading examples in those documents to the carla tools.

## Stateless-Tick Workflow (follow every spawn)
1. **Fresh percept is already fetched:** At the bottom of this prompt you are given the current
   paused step's `percept` JSON (`frames_dir`, `files`, `observe`, `status`). Do NOT call `percept`
   again unless you specifically need extra cameras/points not already returned. Its image files are
   already authorized for {read} and readable from scripts in your private code directory.
2. **Persistent code directory:** Your private code directory persists across all ticks of the route.
   Reuse scripts you already wrote (listed in the dynamic section below) instead of rewriting them!
   On the first tick, write a clean reusable analysis script (e.g. `analyze.py`) with {write_script}.
3. **Persistent memory (`mission_log.md`):** Because the next tick starts a fresh agent with no
   chat history, your ONLY conversational memory across ticks is `mission_log.md`. Before committing
   your driving command, call {write_mission_log} to save a concise, structured handoff (<= 16 KB)
   containing everything the next tick needs:
   - Active maneuver & goal (e.g. lane change left around construction, unprotected left turn, stop-sign hold)
   - Tracked dynamic actors (positions, headings, speeds, closing/yielding trends across ticks)
   - Timers & state (e.g. ticks already stopped at a stop sign or red light, emergency vehicle status)
   - Reusable script names & CLI arguments in your code directory
   - Exact hazards/checks the next tick must verify first
4. **Commit exactly {step_limit_phrase}:** Call {probe} with your advancing command (`apply_plan`,
   `hold`, `set_control`, etc.). Do NOT pass `percept: true` on the advancing command (the harness
   fetches the next tick's percept automatically). After the advance returns:
   - If `reason == "route_end"`, stop and reply with a short debrief under these headings (under 450
     words): `## Outcome`, `## What worked`, `## What did not work`, `## Surprises`,
     `## What would have helped`, `## One-line lesson`.
   - Otherwise, end your turn immediately (do NOT issue another driving command; you may call
     {write_mission_log} once more only if the advance outcome surprised you).
"""


def build_stateless_prefix(agent, leaderboard: str, track: str, perception_addr: str = "", library=False,
                           bev=False, privileged=False, reset_every: int = 1) -> str:
    """Byte-identical static prompt prefix shared across every tick spawn of a route."""
    n = agent.tool_names
    only = agent.prompt_note or "Use only the carla tools."
    step_phrase = "decision" if reset_every == 1 else f"{reset_every} decisions"
    step_limit_phrase = "ONE advancing decision" if reset_every == 1 else f"up to {reset_every} advancing decisions"
    lib_ref = ", and lib/README.md" if library else ""
    text = STATELESS_BASE.format(
        leaderboard=leaderboard, track=track, step_phrase=step_phrase,
        step_limit_phrase=step_limit_phrase, lib_ref=lib_ref,
        probe=n["probe"], read=n["read"], write_script=n["write_script"],
        write_mission_log=n["write_mission_log"], only=only,
    )
    if privileged:
        text += PRIVILEGED
    text += CODE.format(write_script=n["write_script"], run_script=n["run_script"], read=n["read"])
    if perception_addr:
        text += PERCEPTION.format(addr=perception_addr)
    if library:
        text += "A perception library is already installed at lib (its README.md is inlined below).\n"
    if bev:
        text += BEV

    # Inline all static reference docs in a deterministic order so prefix caching hits across spawns.
    sections = [
        ("driving_loop.md", DOCS["driving_loop"]),
        ("operator_guide.md", DOCS["driving_guide"]),
        ("protocol.md", DOCS["protocol"]),
    ]
    if library and LIBRARY_README.is_file():
        sections.append(("lib/README.md", LIBRARY_README))
    for title, path in sections:
        text += f"\n---\n# Inlined Reference: {title}\n\n{path.read_text().strip()}\n"
    return text


def build_stateless_tick(prefix: str, tick_idx: int, percept_reply: dict, mission_log: str,
                         prev_step: dict | None, code_files: list[str], reminder: str = "") -> tuple[str, str]:
    """Build (full_prompt, dynamic_suffix) for one tick spawn."""
    import json
    status = percept_reply.get("status") or {}
    step = status.get("step", "?")
    ticks_left = status.get("ticks_left", "?")
    parts = [
        f"\n---\n# Current Tick State (Spawn #{tick_idx + 1}, sim step {step}, ticks_left={ticks_left})\n",
        "## Persistent Code Directory Files\n" + (
            ", ".join(code_files) if code_files else "(none yet — write a reusable script such as analyze.py)"
        ),
    ]
    if prev_step:
        prev_cmd = prev_step.get("command")
        prev_args = prev_step.get("arguments") or {}
        prev_reply = prev_step.get("reply") or {}
        compact_prev = {
            "command": prev_cmd,
            "arguments": prev_args,
            "result": prev_reply.get("result"),
            "status": prev_reply.get("status"),
        }
        parts.append("## Previous Decision & Outcome\n```json\n" + json.dumps(compact_prev, separators=(",", ":")) + "\n```")
    else:
        parts.append("## Previous Decision & Outcome\n(first decision of the route)")
    parts.append("## Mission Log (mission_log.md from previous tick)\n" + (
        mission_log.strip() if mission_log.strip() else "(empty — first decision of the route)"
    ))
    parts.append("## Current Pre-fetched Percept (already called at this paused step)\n```json\n" +
                 json.dumps(percept_reply, separators=(",", ":")) + "\n```")
    if reminder:
        parts.append(f"## IMPORTANT\n{reminder}")
    suffix = "\n\n".join(parts) + "\n"
    return prefix + suffix, suffix
