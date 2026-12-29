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

GUARDED_CRUISE = """
## Dual-System Guarded Autopilot (`tfv6_cruise`)
This session provides a fast System-1 closed-loop autopilot command: `tfv6_cruise` (powered by the
3-model TransFuser v6 ensemble running at 5 Hz on live cameras + speedometer + sparse GPS route).
- **Use `tfv6_cruise` by default for routine driving** (straight/curved lane following, normal car
  following, cruising between events): e.g.
  `probe(command="tfv6_cruise", arguments={"max_ticks": 200, "percept": true, "why": "..."})`.
  Optional parameters: `max_ticks` (1–600, default 200 = 10 s), `max_speed` (default 10.0 m/s cap),
  `wake_on_signal` (default true), `wake_on_maneuver` (default true), `wake_on_hazard` (default true),
  `max_speed_std` (default 1.8 m/s), `max_route_spread` (default 1.2 m), `stall_ticks` (default 40).
- **Automatic System-2 fallback:** `tfv6_cruise` monitors sensors-only watchdogs every 4 ticks (0.2 s) and
  immediately pauses and returns control (`reason: "tfv6_guard:<trigger>"` plus `result.tfv6_cruise`)
  whenever it detects:
  - `hazard_ahead`: pedestrian, cyclist, cone/obstacle, emergency vehicle (`special`), or stopped lane-blocker.
  - `signal_ahead`: red traffic light or stop sign within 24 m.
  - `ensemble_uncertain`: the 3 TransFuser checkpoints disagree on speed or path.
  - `maneuver_ahead`: upcoming non-lane-follow route command (`LEFT`/`RIGHT`/`CHANGELANE*`) within 22 m.
  - `stalled`: speed < 0.3 m/s for 40 cruise ticks (2 s).
- **Waiting at red lights (`hold(..., wake_on_green=true)`):** Once stopped cleanly before a red
  traffic light, do NOT poll `hold(ticks=60)` twenty times! Instead call
  `probe(command="hold", arguments={"ticks": 1500, "wake_on_green": true, "percept": true, "why": "..."})`.
  It holds full brake, polls TransFuser v6 every 1.0 s, and immediately wakes you
  (`reason: "tfv6_guard:signal_green"` or `"tfv6_guard:hazard_ahead"`) the moment the light turns
  green or an emergency vehicle appears.
- **How to combine System 1 & System 2:** When `tfv6_cruise` wakes you on a guard trigger, inspect the
  scene and handle the non-routine event yourself with `apply_plan` or `hold` (red lights, stop signs,
  tight turns, blocked-lane overtakes, yielding to pedestrians/emergency vehicles; when woken on
  `ensemble_uncertain` with a fast vehicle closing from behind, check `CAM_BACK` for flashing police
  or ambulance lights; when passing curbside parked vehicles with occluded pedestrian or door-opening
  risk, pass manually at <= 5 m/s or cap `tfv6_cruise(max_speed=5.0)`). Once clear and back in routine
  lane-following, delegate back to `tfv6_cruise` instead of micromanaging open road with short 20-tick `apply_plan` bursts. If you just cleared a
  stop sign or want TFv6 to finish a gentle maneuver without re-triggering, drive 15–25 ticks past it
  with `apply_plan` (or pass `wake_on_signal=false` / `wake_on_maneuver=false` for a short 30–50 tick burst).
"""

GUARDED_CRUISE_SHORT = """- **Guarded Autopilot (`tfv6_cruise` & `hold(wake_on_green=true)`):** Delegate routine lane/car following to `tfv6_cruise(max_ticks=200, percept=true, why=...)` instead of short `apply_plan` bursts. Once stopped at a red light, use `hold(ticks=1500, wake_on_green=true, percept=true, why=...)` instead of polling 60 ticks at a time (it wakes automatically on green or emergency vehicles). Handle tricky moments with `apply_plan`/`hold`, then return to `tfv6_cruise` once clear.
"""

GUARDED_CRUISE_EXCEPTION = """
## Dual-System Autopilot with Exception Fallback (`tfv6_cruise`)
This session provides a high-capability System-1 closed-loop autopilot command: `tfv6_cruise` (powered
by the full 3-seed TransFuser v6 LiDAR+Radar+camera ensemble running at **20 Hz** with LEAD's native
controller, sequential route planner, and stop-sign post-processor). It autonomously handles lane
following, car following, traffic lights, stop signs, turns, merges, and highway speeds with **no
artificial speed cap** — and is significantly safer and smoother than open-loop manual `apply_plan`
in routine moving traffic.
- **Default to `tfv6_cruise` immediately:** Whenever the current scene is normal (including at the start
  of the route or after a `ticks` wakeup on an open road), call:
  `probe(command="tfv6_cruise", arguments={"max_ticks": 600, "percept": true, "why": "..."})`.
  - **Do NOT cap `max_speed`** unless actively inching around a tight obstacle (leaving `max_speed` unset
    lets the autopilot match highway/interurban traffic flow cleanly).
  - **Do NOT override `wake_on_signal`, `wake_on_maneuver`, or `wake_on_hazard` to `true`** — let
    System 1 handle routine lights, stop signs, turns, and normal traffic autonomously.
  - **Defer writing `analyze.py` until needed:** On routine starts you do NOT need to write/run
    `analyze.py` before launching `tfv6_cruise` — inspect `CAM_FRONT.jpg` (and `CAM_BACK.jpg` if
    relevant) and engage `tfv6_cruise(max_ticks=600, percept=true)`. Only write/run scripts when an
    exception wakes you and you need quantitative geometry for a manual maneuver.
- **Automatic exception-only System-2 fallback:** `tfv6_cruise` monitors sensors-only exception watchdogs
  at 20 Hz and immediately pauses and returns control (`reason: "tfv6_guard:<trigger>"` plus
  `result.tfv6_cruise`) ONLY when System 1 needs human-level reasoning:
  - `hazard_ahead` (emergency/`special` vehicle within 40 m front or rear — System 1 stays in lane and
    cannot pull over; you must yield cleanly into the right lane/shoulder until it passes!).
  - `route_uncertain` (the 3 TransFuser checkpoints disagree sharply on path, >= 2.5 m — e.g. an
    ambiguous highway fork or sharp turn; check `nav.route_points_ego` and guide cleanly onto the
    intended fork, then hand right back!).
  - `ensemble_uncertain` (the 3 TransFuser checkpoints disagree on speed or path).
  - `stalled` (speed < 0.3 m/s for 3 s without a red light ahead, or 30 s at a red light — e.g. blocked
    lane behind a double-parked car/construction or yield deadlock).
- **How to resolve an exception (1-shot surgical intervention + immediate handback):**
  1. First check `CAM_FRONT.jpg` and **`CAM_BACK.jpg`** to verify whether a genuine exception exists.
     **If the wake was a false alarm in normal moving traffic (no emergency vehicle, no OOD obstacle,
     no blocked lane, no wrong fork), do NOT switch to manual `apply_plan` — immediately resume
     `tfv6_cruise(max_ticks=600, percept=true)`!**
  2. If an emergency vehicle is approaching, yield decisively into the adjacent right lane/shoulder
     with `apply_plan` / `hold` until it passes, then immediately resume `tfv6_cruise`.
  3. If `stalled` behind a lane blocker (double-parked car, cones, accident), use `lib/scene.py` /
     `lib/lanes.py` to check oncoming clearance and overtake manually with `apply_plan`, then hand back
     to `tfv6_cruise(max_ticks=600, percept=true)` the moment you are back in the driving lane.
  4. If woken on `route_uncertain` at a fork or turn, compare `CAM_FRONT` with `nav.route_points_ego`,
     issue ONE clean guiding `apply_plan` onto the correct branch if needed, and hand right back to
     `tfv6_cruise(max_ticks=600, percept=true)`.
  5. **Never chain multi-turn manual `apply_plan` bursts through open traffic, intersections, or curves**
     after the specific exception has cleared — System 1 at 20 Hz tracks moving traffic and lane
     geometry far more reliably than open-loop manual plans.
"""

GUARDED_CRUISE_EXCEPTION_SHORT = """- **Exception-Only Autopilot (`tfv6_cruise`):** Default immediately to `tfv6_cruise(max_ticks=600, percept=true, why=...)` with NO `max_speed` cap. System 1 runs at 20 Hz with native stop-sign/traffic handling and is safer than manual `apply_plan` in moving traffic. On any wake (`hazard_ahead`, `route_uncertain`, `ensemble_uncertain`, `stalled`), check `CAM_FRONT` + `CAM_BACK`: if no genuine exception exists, immediately resume `tfv6_cruise`; otherwise resolve ONLY that exception and hand back to `tfv6_cruise(max_ticks=600, percept=true)` on the very first clear tick.
"""

GUARDED_CRUISE_DECISION = """
## 3-Tier Event-Driven Autopilot (`tfv6_cruise` + System-1.5 Watchdog)
This session provides a 3-tier driving stack:
- **System 1 (`tfv6_cruise`):** Full 3-seed TransFuser v6 LiDAR+Radar+camera ensemble running at **20 Hz**
  with LEAD's native controller, sequential route planner, sharp-turn lateral-acceleration speed protection,
  and 20 Hz TTC protective yield braking. It handles lane following, car following, traffic lights, stop
  signs, turns, merges, and highway speeds far more reliably than open-loop manual `apply_plan` in moving
  traffic.
- **System 1.5 (Multimodal Watchdog):** Monitors `CAM_FRONT` + `CAM_BACK` at 1 Hz (plus immediate checks on
  moving emergency vehicles, ensemble uncertainty, or persistent TTC conflicts). It trims excessive speed in
  tight corridors without waking you, lets System 1 complete standard moving roadwork/accident overtakes, and
  wakes you (`reason: "tfv6_guard:decision_wake"`) ONLY for high-confidence semantic exceptions (active
  approaching emergency vehicles, OOD obstacles/animals, physically blocked lanes once slowed/stalled, or
  unusual detour/road-closed message boards). Local 20 Hz guards also wake you on `stalled` (stopped >= 12 s
  without a red light, or 45 s at a red light) or `off_route` (missed turn or wrong fork). During manual
  `apply_plan` and forward `set_control`, a 5 Hz safety shield (`plan_guard:ttc_hazard`,
  `plan_guard:pedestrian_hazard`, `plan_guard:lead_vehicle_hazard`) brakes before impact, and single
  `apply_plan` horizons are capped to `<= 40` ticks (`<= 25` ticks at `>= 8 m/s`) so perception refreshes.

### Hard Operating Rules (CRITICAL)
1. **ALWAYS default to long, event-driven `tfv6_cruise(max_ticks=1800, percept=true)`:**
   - **NEVER shorten `max_ticks` to 100–250 ticks to "check in" before intersections, red lights, stop signs,
     turns, or merges!** System 1 and System 1.5 already monitor continuously at 20 Hz / 1 Hz. Passing short
     `max_ticks` wastes tokens and causes unnecessary manual takeovers.
   - **Do NOT cap `max_speed`** for routine driving (leave `max_speed` unset so highway speeds match traffic).
   - **Do NOT override `wake_on_signal`, `wake_on_maneuver`, or `wake_on_hazard` to `true`.**
   - **Defer writing `analyze.py` until an exception wakes you:** On routine starts, inspect `CAM_FRONT.jpg`
     (and `CAM_BACK.jpg` if relevant) and engage `tfv6_cruise(max_ticks=1800, percept=true)` immediately.
2. **On a routine `reason="ticks"` wakeup (no guard trigger):**
   - **Do NOT switch to manual `apply_plan`, `set_control`, or `hold` for normal intersections, stop signs,
     red lights, or routine traffic!** Immediately call `tfv6_cruise(max_ticks=1800, percept=true)` unless
     there is an unmistakable emergency vehicle, OOD/static lane blocker, or off-route error (`|lateral_offset_m| > 8 m`).
3. **On a guard wake — match the tool to the hazard (Static/OOD vs. Dynamic Traffic):**
   - First check `CAM_FRONT.jpg` and **`CAM_BACK.jpg`** to verify `trigger_detail`. If it is a false alarm in
     normal moving traffic, immediately resume `tfv6_cruise(max_ticks=1800, percept=true)`.
   - **Static / OOD / Blocked-Lane / Emergency-Yield exceptions** (animals, walls, debris, stalled behind a
     double-parked car/construction zone, or yielding to a flashing approaching emergency vehicle):
     - Ignore **parked** police/fire/ambulance vehicles at roadworks unless your lane is actually stalled/blocked.
     - Before crossing into an **opposing lane** to pass a blocked lane or roadwork zone, verify oncoming
       clearance (`>= 60 m` clear on rural/high-speed two-lane roads!), wait with `hold` if an oncoming car is
       closing, pass cones/roadworks at **`<= 6 m/s`** with short `apply_plan` segments (`20–40` ticks), wait
       until the **last cone or obstacle is behind ego (`fwd < -3.0 m`)** before curving back right into your
       lane (to prevent clipping cones with ego's rear-right body), and hand straight back to
       `tfv6_cruise(max_ticks=1800, percept=true)` the very first tick you clear the blockage!
     - If `plan_guard:*` aborts an `apply_plan`, **NEVER bypass it with raw `set_control(throttle > 0)`**
       (raw throttle is also shielded and causes collisions) and **NEVER reverse in an opposing lane** —
       instead `hold` to let traffic clear or replan calmly at low speed.
     - Before launching any manual `apply_plan` through a signalized intersection, confirm the traffic light
       is green in `CAM_FRONT.jpg`.
   - **Moving dynamic traffic** (unprotected turns, busy 4-way stops, merging cars): **NEVER chain multi-turn
     manual `apply_plan` or raw `set_control` through moving vehicles!** Instead use a brief `hold(ticks=20..40)`
     to let a fast conflict pass, or a temporary speed-capped `tfv6_cruise(max_ticks=200, max_speed=5.0)`,
     then return to unconstrained `tfv6_cruise(max_ticks=1800, percept=true)`.
   - **Off-route (`off_route`) or physically wedged recovery:** Check `nav.route_points_ego` and cameras,
     rejoin the route cleanly, and hand straight back to `tfv6_cruise(max_ticks=1800, percept=true)`.
     **Never use raw `set_control` at speed (`> 1 m/s`)**, and **NEVER use `set_control(..., reverse=true)` in
     an opposing lane or to escape oncoming traffic** (reversing in traffic causes collisions and fatal
     `route_dev`; reverse is speed-capped at `2.0 m/s` with `raw_guard:off_route_reverse`). Use `reverse=true`
     ONLY at speed ≈ 0 when wedged nose-first against a static barrier/curb/dead-end for 15–30 ticks.
"""

GUARDED_CRUISE_DECISION_SHORT = """- **3-Tier Event-Driven Autopilot (`tfv6_cruise` + System-1.5 Watchdog):** Always use `tfv6_cruise(max_ticks=1800, percept=true, why=...)` with NO `max_speed` cap — **NEVER shorten `max_ticks` to 100–250 to check in before turns/lights/stop signs**. On routine `reason="ticks"` wakeups, immediately resume `tfv6_cruise(max_ticks=1800, percept=true)` unless there is an unmistakable OOD/static blocker, active approaching emergency vehicle, or off-route error. On guard wakes (`decision_wake`, `stalled`, `off_route`, `plan_guard:ttc_hazard`), verify `CAM_FRONT` + `CAM_BACK`: wait for clear oncoming lane (`>= 60 m`) before overtaking blocked lanes, pass cones/roadworks at `<= 6 m/s` and wait until the last obstacle is behind ego (`fwd < -3.0 m`) before merging back right, confirm green light in `CAM_FRONT` before manual turns, **NEVER bypass `plan_guard` with raw `set_control(throttle > 0)` and NEVER use `set_control(..., reverse=true)` in an opposing lane or to escape oncoming traffic** (use `reverse=true` ONLY at speed ≈ 0 when wedged against a static barrier, 15–30 ticks, capped at 2 m/s), never chain manual plans in moving traffic (use short `hold` or temporary `tfv6_cruise(max_speed=5.0)`), and hand straight back to `tfv6_cruise(max_ticks=1800, percept=true)` immediately once clear.
"""

PRIVILEGED = """
This session has the privileged extras (OPERATOR_GUIDE.md §8e): every actor's type and how it
treats you, the scorer's rules with its live state, the scenarios ahead, and the predict and
plan_check commands for where your own car will go.
"""


def build(agent, leaderboard: str, track: str, perception_addr: str = "", library=False, bev=False,
          privileged=False, guarded_cruise=False, guard_mode: str = "strict") -> str:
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
    if guarded_cruise:
        if guard_mode == "decision":
            text += GUARDED_CRUISE_DECISION
        elif guard_mode == "exception":
            text += GUARDED_CRUISE_EXCEPTION
        else:
            text += GUARDED_CRUISE
    return text


STATELESS_BASE = """You are the driver in a CARLA {leaderboard} benchmark run on the {track} track, running in
chunked-context mode: a fresh agent is spawned every {step_phrase} to bound context growth.
A probe session for one route is already running and paused, waiting for your commands.

Send commands with {probe}, one command per tool call. Use its arguments object for command
parameters. Camera and BEV paths returned by the pre-fetched percept (or probe) can be opened with
{read}. Every driving command must include why saying what you observed and why this command follows
from it; it is logged for review. {only}

All reference documents (driving_loop, driving_guide, protocol{lib_ref}) are INLINED below — do NOT
waste tool calls reading them again. Skip section 1 ("Launch") and the summarize step in section 4
of driving_loop. Map shell and file-reading examples in those documents to the carla tools.

## Chunked-Context Workflow
1. **Fresh percept is already fetched:** At the bottom of this prompt you have the current paused
   step's `percept` JSON (`frames_dir`, `files`, `observe`, `status`). Do NOT call `percept` again on
   the first decision of a spawn unless you need extra cameras/points. Its image files are already
   authorized for {read} and readable from scripts in your private code directory.
2. **Write a reusable `analyze.py` on Spawn #1:** Your private code directory persists across all
   spawns. Save your primary scene-analysis script as `analyze.py` taking `<frames_dir>` as its first
   CLI argument (`sys.argv[1]`) and printing concise metric ego-frame tables (TFv6 boxes/velocities,
   lane fit, clearances) AND saving **one compact tiled composite PNG** (`scene_view.png`: `CAM_FRONT`
   on top + downscaled `CAM_BACK` and BEV below) so you only need to view **1 image** per routine step.
   The harness **automatically runs `analyze.py <frames_dir>`** both before every subsequent spawn AND
   inside every intermediate `apply_plan(..., percept=true)` reply (`_reins_analyze_stdout` and
   `_reins_code_images`) — do NOT manually re-run `analyze.py` on a frame that was already analyzed!
3. **Driving loop within this spawn ({step_limit_phrase}):**
   {multi_step_note}
   - Each advancing reply includes `_reins_advances_remaining` (or `_reins_tick_done: true` on the
     final advance of the spawn).
   - If `reason == "route_end"`, stop and reply with a short debrief under these headings (under 450
     words): `## Outcome`, `## What worked`, `## What did not work`, `## Surprises`,
     `## What would have helped`, `## One-line lesson`.
4. **Compact handoff (`mission_log.md`, <= 2 KB / ~35 lines):** Because the next spawn has no chat
   history, your ONLY conversational memory across spawns is `mission_log.md`. {handoff_timing}
   Keep it terse and structured under these exact headings (NO essays):
   - `## Maneuver`: current goal, lane target, speed plan
   - `## Tracked Actors`: key dynamic actors with (fwd, left, speed, trend)
   - `## Timers & Signals`: stop-sign hold ticks, traffic light state, emergency vehicle status
   - `## Scripts`: how to invoke `analyze.py` and any helper scripts
   - `## Next Check`: the 1–2 concrete things the next spawn must verify first
"""

CONTINUATION_BASE = """You are continuing a CARLA {leaderboard} benchmark run on the {track} track
(chunked-context mode: fresh agent every {step_phrase}). You drove the previous chunk moments ago;
your persistent `code/` directory, `mission_log.md`, last-3-decisions telemetry, fresh `percept`,
and pre-run `analyze.py` output are all attached below.

## Quick Reference (full docs were provided on Spawn #1; still readable via {read} if ever needed)
- **Tools:** {probe} (one CARLA command/call; every driving command needs observation-based `why`),
  {read} (images from percept or PNG/JPG in code dir), {write_script}, {run_script},
  {write_mission_log} (<= 2 KB compact handoff, hard cap 4 KB). {only}
- **Frames & Body:** Ego frame is `[fwd, left]` in metres (`+left` = left, `-left` = right). Ego body
  extends `+2.44 m` fwd, `-2.45 m` back, `±0.92 m` side — always subtract half-extents for clearance.
- **Speed & Control (`apply_plan`):** Answer Q1–Q5 in `why` (Q1 unknown/hazard? Q2 obstacle/lane-change?
  Q3 intersection/sign/light? Q4 curved/narrow? Q5 following?). Plus PID controller (`target_speed`
  in m/s, `waypoints` spaced ~2.5–5 m out to 20–30 m, `ticks` at 20 Hz, typically 15–30 ticks; use
  shorter 10–15 ticks near hazards/turns/pedestrians). Avoid target speeds in `[5.0, 6.7]` m/s unless
  needed; stop completely (`hold` or `target_speed=0`) before stop lines and red lights.
- **Perception (`lib/`):** `lib/scene.py` runs TransFuser v6 (`boxes` + 1 m BEV grid), `lib/lanes.py`
  fits lane edges, `lib/objects.py` calls Depth Pro 2 + SAM 3 at `http://{addr}`, `lib/zoom.py` crops.

## Anti-Paranoia & Efficiency Rules (IMPORTANT)
- **Trust your prior self & auto-run `analyze.py`:** The `mission_log.md`, kinematic tail, and
  pre-run `analyze.py` output below (and `_reins_analyze_stdout` / `_reins_code_images` returned on
  intermediate `apply_plan(percept=true)` replies) are fresh from THIS exact paused step. Do NOT
  re-run `analyze.py` on the same frame or re-read static docs.
- **Lean single-image visual check:** If `analyze.py` generated a tiled `scene_view.png` (listed in
  `_reins_code_images`), open ONLY that 1 image with `read_file`; otherwise open `CAM_FRONT.jpg` first.
  Skip opening separate side/rear cameras or zoom crops unless `analyze.py` or `mission_log` flags
  a rear/lateral hazard, lane change, emergency vehicle, or ambiguous light/sign.
- **Drive {step_limit_phrase}:** {multi_step_note}
- **Handoff:** {handoff_timing} Keep `mission_log.md` <= 2 KB (compact bullets: Maneuver, Tracked
  Actors, Timers & Signals, Scripts, Next Check). When `_reins_tick_done` is returned (or `route_end`),
  stop issuing driving commands and end your turn.
"""


def _chunk_notes(reset_every: int, write_mission_log: str, max_context: int = 0) -> tuple[str, str]:
    if reset_every == 1 and not max_context:
        return (
            "Issue ONE advancing command (`apply_plan`/`hold`/`set_control`) without `percept: true` (the harness fetches the next percept automatically).",
            f"Call `{write_mission_log}` right before committing your single advancing command (you may update it once more after if surprised).",
        )
    if reset_every > 1:
        ctx_note = f" (or earlier if context reaches {max_context // 1000}k tokens)" if max_context else ""
        return (
            f"You have up to {reset_every} advancing decisions in this spawn{ctx_note}. Pass `percept: true` on `apply_plan` — the harness automatically runs `analyze.py` on each new frame and attaches `_reins_analyze_stdout` + `_reins_code_images` directly to the reply. On the final decision (`_reins_advances_remaining == 1`), you may omit `percept: true`.",
            f"Do NOT call `{write_mission_log}` on intermediate decisions. Call `{write_mission_log}` ONCE when `_reins_tick_done: true` is returned (or right before your final decision), then end your turn.",
        )
    return (
        f"Drive continuously with `apply_plan(..., percept=true)` until the harness returns `_reins_tick_done: true` (when context reaches ~{max_context // 1000}k tokens). The harness automatically runs `analyze.py` on each new frame and attaches `_reins_analyze_stdout` + `_reins_code_images` directly to the reply.",
        f"Do NOT call `{write_mission_log}` on intermediate decisions. When `_reins_tick_done: true` is returned, call `{write_mission_log}` ONCE (<= 2 KB) and end your turn.",
    )


def build_stateless_prefix(agent, leaderboard: str, track: str, perception_addr: str = "", library=False,
                           bev=False, privileged=False, reset_every: int = 1, max_context: int = 0,
                           guarded_cruise: bool = False, guard_mode: str = "strict") -> str:
    """Full Spawn #1 prompt prefix with all reference docs inlined."""
    n = agent.tool_names
    only = agent.prompt_note or "Use only the carla tools."
    if reset_every == 1 and not max_context:
        step_phrase, step_limit_phrase = "decision", "ONE advancing decision"
    elif reset_every > 1:
        step_phrase = f"{reset_every} decisions" + (f" or {max_context // 1000}k tokens" if max_context else "")
        step_limit_phrase = f"up to {reset_every} advancing decisions"
    else:
        step_phrase = f"~{max_context // 1000}k context tokens"
        step_limit_phrase = "decisions until `_reins_tick_done: true`"
    lib_ref = ", and lib/README.md" if library else ""
    multi_note, handoff_timing = _chunk_notes(reset_every, n["write_mission_log"], max_context=max_context)
    text = STATELESS_BASE.format(
        leaderboard=leaderboard, track=track, step_phrase=step_phrase,
        step_limit_phrase=step_limit_phrase, lib_ref=lib_ref,
        multi_step_note=multi_note, handoff_timing=handoff_timing,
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
    if guarded_cruise:
        if guard_mode == "decision":
            text += GUARDED_CRUISE_DECISION
        elif guard_mode == "exception":
            text += GUARDED_CRUISE_EXCEPTION
        else:
            text += GUARDED_CRUISE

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


def build_stateless_continuation_prefix(agent, leaderboard: str, track: str, perception_addr: str = "",
                                        library=False, bev=False, privileged=False, reset_every: int = 1,
                                        max_context: int = 0, guarded_cruise: bool = False,
                                        guard_mode: str = "strict") -> str:
    """Slim prompt prefix for spawns >= 2 (avoids re-paying 30k uncached doc tokens per spawn)."""
    n = agent.tool_names
    only = agent.prompt_note or "Use only the carla tools."
    if reset_every == 1 and not max_context:
        step_phrase, step_limit_phrase = "decision", "ONE advancing decision"
    elif reset_every > 1:
        step_phrase = f"{reset_every} decisions" + (f" or {max_context // 1000}k tokens" if max_context else "")
        step_limit_phrase = f"up to {reset_every} advancing decisions"
    else:
        step_phrase = f"~{max_context // 1000}k context tokens"
        step_limit_phrase = "decisions until `_reins_tick_done: true`"
    multi_note, handoff_timing = _chunk_notes(reset_every, n["write_mission_log"], max_context=max_context)
    text = CONTINUATION_BASE.format(
        leaderboard=leaderboard, track=track, step_phrase=step_phrase,
        step_limit_phrase=step_limit_phrase,
        multi_step_note=multi_note, handoff_timing=handoff_timing,
        probe=n["probe"], read=n["read"], write_script=n["write_script"],
        run_script=n["run_script"], write_mission_log=n["write_mission_log"],
        only=only, addr=perception_addr or "127.0.0.1:8795",
    )
    if guarded_cruise:
        if guard_mode == "decision":
            text += GUARDED_CRUISE_DECISION_SHORT
        elif guard_mode == "exception":
            text += GUARDED_CRUISE_EXCEPTION_SHORT
        else:
            text += GUARDED_CRUISE_SHORT
    if privileged:
        text += PRIVILEGED
    return text


def _format_history_lines(history: list[dict]) -> str:
    if not history:
        return "(first decision of the route)"
    lines = []
    for h in history[-3:]:
        cmd = h.get("command", "?")
        args = h.get("arguments") or {}
        res = h.get("result") or {}
        st = h.get("status") or {}
        rt = st.get("route") or {}
        spd = st.get("speed_mps")
        lat = rt.get("lateral_offset_m")
        rem = rt.get("distance_remaining_m")
        why = str(args.get("why") or "").replace("\n", " ")[:180]
        tgt = f" tgt_v={args['target_speed']}" if "target_speed" in args else ""
        req_t = args.get("ticks", args.get("max_ticks", "?"))
        tc = res.get("tfv6_cruise") or {}
        detail = f" [{tc['trigger_detail']}]" if tc.get("trigger_detail") else ""
        lines.append(
            f"- {cmd}{tgt} req_ticks={req_t} -> adv={res.get('ticks_advanced', '?')} "
            f"({res.get('reason', '?')}{detail}), end_step={st.get('step', '?')}, v={spd} m/s, "
            f"lat={lat} m, rem={rem} m | why: {why}"
        )
    return "\n".join(lines)


def build_stateless_tick(prefix: str, tick_idx: int, percept_reply: dict, mission_log: str,
                         recent_history: list[dict], code_files: list[str],
                         pre_analysis: str = "", code_images: list[str] | None = None,
                         code_dir: str = "", reminder: str = "") -> tuple[str, str]:
    """Build (full_prompt, dynamic_suffix) for one spawn."""
    import json
    status = percept_reply.get("status") or {}
    step = status.get("step", "?")
    ticks_left = status.get("ticks_left", "?")
    code_hdr = f"## Persistent Code Directory Files{f' ({code_dir})' if code_dir else ''}\n"
    parts = [
        f"\n---\n# Current Spawn State (Spawn #{tick_idx + 1}, sim step {step}, ticks_left={ticks_left})\n",
        code_hdr + (
            ", ".join(code_files) if code_files else "(none yet — save your reusable script as analyze.py)"
        ),
        "## Recent Decisions & Kinematic Outcomes (last 3)\n" + _format_history_lines(recent_history),
        "## Mission Log (mission_log.md from previous spawn)\n" + (
            mission_log.strip() if mission_log.strip() else "(empty — first spawn of the route)"
        ),
        "## Current Pre-fetched Percept (already called at this paused step)\n```json\n" +
        json.dumps(percept_reply, separators=(",", ":")) + "\n```",
    ]
    if pre_analysis:
        img_note = ""
        if code_images:
            img_paths = [str(Path(code_dir) / name) if code_dir else name for name in code_images]
            img_note = "\nGenerated images in code dir: " + ", ".join(img_paths)
        parts.append("## Pre-run `analyze.py` Output (already executed on this frame)\n```\n" +
                     pre_analysis.strip() + "\n```" + img_note)
    if reminder:
        parts.append(f"## IMPORTANT\n{reminder}")
    suffix = "\n\n".join(parts) + "\n"
    return prefix + suffix, suffix
