"""The canonical driver prompt. One text for every agent family; only the tool names differ.

Changing it makes results non-comparable: record the change next to any result.
"""

from __future__ import annotations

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
  Optional parameters: `max_ticks` (1–1200, default 200 = 10 s), `max_speed` (default 10.0 m/s cap),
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
  lane-following, delegate back to `tfv6_cruise` instead of micromanaging open road with short 20-tick
  `apply_plan` bursts. If you just cleared a stop sign or want TFv6 to finish a gentle maneuver without
  re-triggering, drive 15–25 ticks past it with `apply_plan` (or pass `wake_on_signal=false` /
  `wake_on_maneuver=false` for a short 30–50 tick burst).
"""

GUARDED_CRUISE_EXCEPTION = """
## Dual-System Autopilot with Exception Fallback (`tfv6_cruise`)
This session provides a high-capability System-1 closed-loop autopilot command: `tfv6_cruise` (powered
by the full 3-seed TransFuser v6 ensemble running at 5 Hz on live sensors + speedometer + sparse GPS).
It autonomously handles lane following, car following, traffic lights, stop signs, turns, merges, and
highway speeds with **no artificial speed cap**.
- **Default to `tfv6_cruise` immediately:** Whenever the current scene is normal (including at the start
  of the route or after a `ticks` wakeup on an open road), call:
  `probe(command="tfv6_cruise", arguments={"max_ticks": 600, "percept": true, "why": "..."})`.
  - **Do NOT cap `max_speed`** unless actively inching around a tight obstacle (leaving `max_speed` unset
    lets the autopilot match highway/interurban traffic flow cleanly).
  - **Do NOT override `wake_on_signal`, `wake_on_maneuver`, or `wake_on_hazard` to `true`** — let
    System 1 handle routine lights, stop signs, turns, and normal traffic autonomously.
  - **Defer writing scripts until needed:** On routine starts you do NOT need to write/run custom
    analysis scripts before launching `tfv6_cruise` — inspect `CAM_FRONT.jpg` (and `CAM_BACK.jpg` if
    relevant) and engage `tfv6_cruise(max_ticks=600, percept=true)`. Only write/run scripts when an
    exception wakes you and you need quantitative geometry for a manual maneuver.
- **Automatic exception-only System-2 fallback:** `tfv6_cruise` monitors sensors-only exception watchdogs
  at 5 Hz and immediately pauses and returns control (`reason: "tfv6_guard:<trigger>"` plus
  `result.tfv6_cruise`) ONLY when System 1 needs human-level reasoning:
  - `hazard_ahead` (emergency/`special` vehicle within 40 m front or rear — System 1 stays in lane and
    cannot pull over; you must yield cleanly into the right lane/shoulder until it passes!).
  - `ensemble_uncertain` (the 3 TransFuser checkpoints significantly disagree on speed or path — common
    when an emergency vehicle is closing rapidly from behind, at a high-conflict unprotected turn/merge,
    or near an unusual obstacle).
  - `stalled` (speed < 0.3 m/s for 3 s without a red light ahead, or 30 s at a red light — e.g. blocked
    lane behind a double-parked car/construction or yield deadlock).
- **How to resolve an exception (System 2):**
  1. First check `CAM_FRONT.jpg` and **`CAM_BACK.jpg`** (especially on `ensemble_uncertain` or
     `special` triggers — look for flashing police/ambulance lights approaching from behind!).
  2. If an emergency vehicle is approaching, yield decisively into the adjacent right lane/shoulder
     with `apply_plan` / `hold` until it clears, then return to `tfv6_cruise`.
  3. If `stalled` behind a lane blocker (double-parked car, cones, accident), use `lib/scene.py` /
     `lib/lanes.py` to check oncoming clearance and overtake manually with `apply_plan`, then hand back
     to `tfv6_cruise(max_ticks=600, percept=true)` once back in lane.
  4. If woken on `ensemble_uncertain` at a high-conflict merge/turn or near an unusual hazard, judge the
     gap carefully with `apply_plan` (or `hold(ticks=1500, wake_on_green=true)` if stopped at a red
     light), then hand back to `tfv6_cruise(max_ticks=600, percept=true)` immediately once clear!
  5. If `ensemble_uncertain` was a brief harmless hesitation on an open road with no emergency vehicle
     and no conflict, simply resume `tfv6_cruise(max_ticks=600, percept=true)`.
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
        text += GUARDED_CRUISE_EXCEPTION if guard_mode == "exception" else GUARDED_CRUISE
    return text
