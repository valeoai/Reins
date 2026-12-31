"""The canonical driver prompt. One text for every agent family; only the tool names differ.

Changing it makes results non-comparable: record the change next to any result.
"""

from __future__ import annotations

from reins import tokopt as _tokopt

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

FLEXFUSER = """This session also runs FlexFuser perception: lib/scene.py (see the README) gives the road users ahead
as boxes and a bird's-eye map of road and lane centrelines. It sees no traffic lights: lib/lights.py
finds those.
"""

# AlpaSim (docs/ALPASIM.md): what differs from CARLA, with the body of this scene's car
ALPASIM = """
This run is NOT in CARLA: it is AlpaSim, a reconstruction of a real drive seen through the car's
cameras, with the recorded traffic replayed (other road users do not react to you). The commands and
guides apply as written, except:
- The route is a clip of about 18 s (status.ticks_left counts it down). There is no destination to
  reach: keep driving along the route until an advance returns route_end. You start at the recorded
  car's speed.
- Only the route from 40 to 80 m ahead is announced. Its points tell you where to go, not how the road
  gets there: never steer straight at a far point. When the list is empty, keep following your road.
- You are scored on progress along the recorded drive. An at-fault collision, leaving the road, or
  going more than 4 m sideways from the recorded path fails the scene.
- Your body reaches {front_m:.2f} m ahead of the ego origin, {rear_m:.2f} m behind it and {half_width_m:.2f} m to each
  side; use these numbers instead of the guide's.
- Plans are tracked by AlpaSim's own controller, not the guide's PID. Prefer apply_plan to set_control.
- The views are resampled from the car's real cameras: black areas were seen by none of them.
"""

MAP_FIRST = """
This is a map-first session (read map_first with {read}). You drive from a text map, in three steps at
every decision:
1. MAP. Every percept reply carries `map`: a draft text map of the scene (road, lanes, road users,
   lights, doubts), made by perception models from this tick's cameras before you see anything.
2. REFINE. Open the camera images, compare, and correct the draft with code: move, add or drop objects,
   fix the lane, and write in what the models cannot say (what a thing is, what it is doing, which
   light is yours, who goes first). Write whatever code helps; lib/textmap.py does the bookkeeping. You
   have no perception models (no segmentation, depth or detection service): your eyes, the camera
   geometry and your code are the check on the draft.
3. DECIDE. Read the refined map and choose the plan from it. Every command that moves the car needs
   map=<path of the refined map of this look>; `why` names what on the map the decision rests on.
Read lib/README.md before driving. Use percept=true on driving commands, so that each reply brings
the next draft.
"""

MAP_FIRST_COMPACT_BASE = """You are the driver in a {sim_prefix}{leaderboard} benchmark run on the {track} track (map-first session).
A probe session for one route is already running and paused, waiting for your commands.

Send commands with {probe}, one command per tool call, passing parameters in arguments. Every driving
command requires `why` starting with `Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y` + what on the map supports it. {only}

Before your first driving command, read ONLY `{guide_doc}` and `lib/README.md` with {read} (do NOT
re-read driving_loop, driving_guide, protocol, or map_first — everything for this session is in those two
docs). Write Python scripts in your code dir with {write_script} and run them with {run_script}.

Drive until an advance returns route_end (or if the daemon closes, report unknown outcome). Then write a
concise debrief (< 450 words) under these exact headings:
## Outcome
## What worked
## What did not work
## Surprises
## What would have helped
## One-line lesson
"""

MAP_CODEX_YIELD = """Start every exec that sends a driving command or `crossing` with the line
// @exec: {"yield_time_ms": 180000}
so that its reply comes back in the same step without `wait` polls.
"""

MAP_ATTACH = """Pass `attach: true` on `percept` and on every driving command with `percept: true`: the same
reply carries the next look's camera images (`CAM_FRONT`, `CAM_BACK`, `TFV6_1`, `TFV6_3`), so no separate
{read} turn is needed for them. Use `attach: [...]` to pick specific cameras when needed.
"""

MAP_ATTACH_ALPASIM = """Pass `attach: true` on `percept` and on every driving command with `percept: true`: the same
reply carries the next look's camera images (`CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`,
`CAM_BACK_LEFT`, `CAM_BACK_RIGHT`, plus `s1_plan_overlay.jpg` / `lights_sheet.png` when present), so no separate
{read} turn is needed for them. Use `attach: [...]` to pick specific cameras when needed (e.g.
`attach: ["CAM_FRONT", "CAM_FRONT_LEFT"]` on consecutive mid-turn ticks with no `REAR:` alert).
"""

MAP_ATTACH_SELECTIVE = """Pass `attach` on `percept` and driving commands with `percept: true`: use
`attach: ["CAM_FRONT", "CAM_BACK"]` on clear straight road, and `attach: true` (all 4 views including
`TFV6_1`, `TFV6_3`) at junctions, merges, turns, lane changes, or when `DOUBTS` flag them. Use
`zoom.crop(...)` for distant lights/signs rather than opening whole full-res frames.
"""

MAP_ATTACH_SELECTIVE_ALPASIM = """Pass `attach` on `percept` and driving commands with `percept: true`: use
`attach: ["CAM_FRONT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"]` on clear straight road, and `attach: true`
(all surround views `CAM_FRONT`, `CAM_FRONT_LEFT`, `CAM_FRONT_RIGHT`, `CAM_BACK_LEFT`, `CAM_BACK_RIGHT`,
plus `lights_sheet.png` when present) at junctions, merges, turns, lane changes, or when `DOUBTS`/lights
appear. Use `zoom.crop(...)` on `CAM_TELE_full.jpg` for distant lights rather than opening whole full-res frames.
"""

MAP_DIRECT_READ_GEMINI = """Open camera frames returned by percept using their absolute paths (`<frames_dir>/CAM_FRONT.jpg`,
`<frames_dir>/CAM_BACK.jpg`, `<frames_dir>/TFV6_1.jpg`, `<frames_dir>/TFV6_3.jpg`) and any
PNG/JPEG plots saved in your code directory (`<code_dir>/*.png`) DIRECTLY with `read_file` in one
parallel step (do NOT pass `attach: true` on `probe`, and do NOT pass image paths to {read}).
Always set `ImageOptions={{"MediaResolution": "medium"}}` on `CAM_FRONT.jpg` and `plan_*.png`, and
`ImageOptions={{"MediaResolution": "low"}}` on flank/rear views (`CAM_BACK.jpg`, `TFV6_1.jpg`, `TFV6_3.jpg`).
Use `"high"` ONLY for zoomed crops (`zoom_*.png`). Use {read} only for text docs (`{guide_doc}`, `lib/README.md`, `.py`/`.md`/`.json`).
"""

MAP_DIRECT_READ_GEMINI_ALPASIM = """Open camera frames returned by percept using their absolute paths (`<frames_dir>/CAM_FRONT.jpg`,
`<frames_dir>/CAM_FRONT_LEFT.jpg`, `<frames_dir>/CAM_FRONT_RIGHT.jpg`, `<frames_dir>/CAM_BACK_LEFT.jpg`,
`<frames_dir>/CAM_BACK_RIGHT.jpg`, `<frames_dir>/s1_plan_overlay.jpg`, `<frames_dir>/plan_auto_CAM_FRONT.jpg`,
and `<frames_dir>/lights_sheet.png` whenever listed in `files`) plus any PNG/JPEG plots in `<code_dir>/*.png`
DIRECTLY with `read_file` in ONE parallel step (do NOT pass `attach: true` on `probe`, and do NOT pass image paths to {read}).
**Image resolution budget (REQUIRED):**
- Always pass `ImageOptions={{"MediaResolution": "medium"}}` for `CAM_FRONT.jpg`, `s1_plan_overlay.jpg`,
  `plan_auto_CAM_FRONT.jpg`, and `plan_*.png`.
- Always pass `ImageOptions={{"MediaResolution": "low"}}` for peripheral views (`CAM_FRONT_LEFT.jpg`,
  `CAM_FRONT_RIGHT.jpg`, `CAM_BACK_LEFT.jpg`, `CAM_BACK_RIGHT.jpg`).
- Use `ImageOptions={{"MediaResolution": "high"}}` ONLY for `lights_sheet.png` or `zoom_*.png`.
- On **consecutive mid-turn/corridor `apply_plan` ticks** (continuing an active maneuver with no `REAR:` alert
  and no lane change or junction cross-traffic), open ONLY `CAM_FRONT.jpg` (`medium`) + `plan_auto_CAM_FRONT.jpg`
  (`medium`, if listed in `files`) + the turn-side flank (`CAM_FRONT_LEFT.jpg` or `CAM_FRONT_RIGHT.jpg`, `low`)
  in ONE parallel turn instead of all 5 cameras.
Use {read} only for text docs (`{guide_doc}`, `lib/README.md`, `.py`/`.md`/`.json`).
"""

MAP_AUTO_PLAN_NOTE = """
## Pre-Computed `PLAN_CANDIDATES` & 2-Turn Driving Loop
Every draft map already includes a `PLAN_CANDIDATES` block (auto-evaluated `lane`/`route` ±0.5 m
splines with `check_plan` margins and copy-pasteable `wps=[[...]]`), and whenever a turn/edge is
tight it pre-renders **`plan_auto_CAM_FRONT.jpg`** directly into `frames_dir` (listed in `files`).
- **Turn 1:** Open `CAM_FRONT.jpg` (`medium`), relevant flank (`low`), AND `plan_auto_CAM_FRONT.jpg`
  (`medium`, if listed in `files`) in **ONE parallel `read_file` call**.
- **Turn 2:** If one of the pre-verified candidates looks clean on the cameras/overlay, call
  `apply_plan(waypoints=..., map="draft", checked=..., ...)` **IMMEDIATELY** — ZERO `run_script`
  and ZERO extra `read_overlay` turn needed!
"""

MAP_CODE_MODE_NOTE = """
## Confined Code-Mode Batching (`{exec_tool}`)
When none of the pre-computed `PLAN_CANDIDATES` fits and you need custom waypoints, lateral shifts,
or map edits (`--drop`/`--note`/`--light`), batch `eval_plan.py` + `apply_plan` in **ONE**
`{exec_tool}` Python call (globals: `carla.run_script`, `carla.probe`, `carla.write_script`,
`carla.read`, `carla.write_mission_log`, `json`, `math`, `re`, `print`; no imports/files; max 1
advancing `probe` per `exec` call):
```python
out = carla.run_script("lib/eval_plan.py", [fdir, "--wps", json.dumps(wps), "--speed", "7.0", "--ticks", "20", "--shifts", "0,-0.5,0.5", "--overlay", "auto"])
print(out)
first = out.splitlines()[0]
if "OVERLAY: skipped" in out and not any(k in first for k in ("OFF-MASK", "high lat accel", "close to", "drifts")):
    carla.probe("apply_plan", waypoints=wps, target_speed=7.0, ticks=20, percept=True, map="draft", checked="...", why="...")
```
Whenever `eval_plan.py` prints `OVERLAY: <path>` (any curve `R < 35 m`, tight curb/edge margin, or
warning), do **NOT** blind-commit `apply_plan` inside `{exec_tool}` — return so you can inspect the
rendered 3D corridor overlay PNG with `read_file` BEFORE committing `apply_plan` (FlexFuser's BEV mask
can miss real curbs on ramps and turns). And hand back to `flexfuser_cruise(max_ticks=1800, percept=true)`
promptly once centered in a clear lane (especially on fast open highways `v >= 14 m/s`).
"""

GEMINI_DIRECT_READ_NOTE = (
    "Use only the mcp_carla_* tools plus read_file on returned frame images, code-dir images, and "
    "any offloaded .system_generated/steps/ outputs (all other built-in shell, file, web, and "
    "subagent tools are denied)."
)

MAP_DRAFT_FASTPATH = """Fast path & zero-boilerplate plan checks:
- When the draft needs NO edits and your path is straightforward, skip {run_script} and pass `map: "draft"`
  and `checked: "<views opened, what you found>"` directly on `apply_plan`, `hold`, or `crossing`.
- When checking turn/curb clearance, sweeping lateral offsets, or making quick edits/saves, call the
  built-in pure-geometry helper `{run_script}(path="lib/eval_plan.py", args=[frames_dir, "--speed", ...,
  "--ticks", ..., "--mode", "auto"])` (or pass `--wps "[[...]]"`, `--shifts`, `--drop`, `--note`, `--light`,
  `--checked`) in ONE turn instead of writing a new throwaway `plan_*.py` script every tick! Only open its
  overlay PNG (`MediaResolution="medium"`) if `eval_plan.py` prints `OVERLAY: <path>`.
"""

MAP_ADAPTIVE_BURSTS = """On clear straight road with all-no Q1-Q5 (> 35 m clear ahead, no junction within
50 m), use `ticks: 40` (up to 50) instead of 20. While waiting at a steady red light with no cross-traffic
conflict, `ticks: 30` to `40` is fine. Keep `ticks <= 20` whenever any of Q2-Q4 is yes.
"""

MAP_STOP_ZONES = """For stop signs the map has a STOP ZONES part, measured and remembered for you: where the stop counts and
whether you still owe it. It stays as it is in your refined map. apply_plan stop_at=Z1 stops there and
stop_at=<metres> at any other point. The README's section on stop signs replaces Q3 of the guide for them.
"""

MAP_STOP_AT = """apply_plan stop_at=<metres> brakes to a point by itself (README, section on stop signs). This session's map has no
STOP ZONES part: watch for stop signs on the cameras.
"""

MAP_TRACKS = """Road users keep their number from look to look, and the map says how each speed was obtained. To cross or join moving
traffic, ask `crossing` for a start time and go with apply_plan start_in= (README, section on crossing).
"""

MAP_LIDAR = """The draft is also checked against a LiDAR scan of the same tick: what that changes is marked LiDAR (README, section on the LiDAR check).
"""

MAP_ALPASIM = """On AlpaSim the draft is made by FlexFuser (ahead only, 0 to 62 m, lane centrelines) and SAM 3 + Depth Pro 2
(surround objects, plus traffic lights on CAM_TELE and CAM_LIGHTS with an enlarged lights_sheet.png in frames_dir
when any are found — open it to decide which head is yours).
"""

PRIVILEGED = """
This session has the privileged extras (OPERATOR_GUIDE.md §8e): every actor's type and how it
treats you, the scorer's rules with its live state, the scenarios ahead, and the predict and
plan_check commands for where your own car will go.
"""


def _agent_only_note(agent, tok: _tokopt.TokOpt) -> str:
    if tok.direct_read and agent.name == "gemini":
        return GEMINI_DIRECT_READ_NOTE
    return agent.prompt_note or "Use only the carla tools."


def _media_instructions(agent, tok: _tokopt.TokOpt, alpasim_body, guide_doc: str) -> str:
    n = agent.tool_names
    if tok.direct_read and agent.name == "gemini":
        tmpl = MAP_DIRECT_READ_GEMINI_ALPASIM if alpasim_body else MAP_DIRECT_READ_GEMINI
        return tmpl.format(read=n["read"], guide_doc=guide_doc)
    if tok.attach:
        if tok.selective_cams:
            return MAP_ATTACH_SELECTIVE_ALPASIM if alpasim_body else MAP_ATTACH_SELECTIVE
        tmpl = MAP_ATTACH_ALPASIM if alpasim_body else MAP_ATTACH
        return tmpl.format(read=n["read"])
    return ""


GUARDED_CRUISE = """
## Guarded Closed-Loop Autopilot (`{cruise_cmd}`)
You have a sensors-only closed-loop System-1 autopilot (`{cruise_cmd}` using {s1_name}):
- Call `{cruise_cmd}(max_ticks=200, percept=true, why=...)` on routine stretches; it drives closed-loop and
  stops early (`reason: "tfv6_guard:..."`) on hazards, signals, maneuvers, ensemble uncertainty, or stalls.
- On wake, inspect the cameras{s2_inspect} and resolve exceptions surgically before handing back to `{cruise_cmd}`.
"""

GUARDED_CRUISE_EXCEPTION = """
## 2-Tier Exception-Driven Autopilot (`{cruise_cmd}` — Exception Fallback)
You have a closed-loop System-1 autopilot (`{cruise_cmd}` using {s1_name}) with exception-only wakes:
- Default to `{cruise_cmd}(max_ticks=1800, percept=true, why=...)`. **Do NOT cap `max_speed`** on routine stretches.
- On routine `reason="ticks"` wakeups, verify `{front_cam}`{back_cams} and resume `{cruise_cmd}(max_ticks=1800, percept=true)`.
- On guard wakes (`hazard_ahead`, `ensemble_uncertain`, `stalled`, `off_route`), resolve static/OOD/blocked-lane/
  emergency/off-route exceptions{s2_action} and hand straight back to `{cruise_cmd}(max_ticks=1800, percept=true)` once clear.
"""

GUARDED_CRUISE_DECISION = """
## 3-Tier Event-Driven Autopilot (`{cruise_cmd}` + System-1.5 Watchdog + {s2_label})
This session provides a 3-tier driving stack:
- **System 1 (`{cruise_cmd}`):** {s1_desc}
- **System 1.5 (Multimodal Watchdog):** Monitors `{front_cam}`{back_cams} at 1 Hz (plus immediate checks on
  uncertainty or persistent TTC conflicts). It trims excessive speed in tight corridors without waking you,
  and wakes you (`reason: "tfv6_guard:decision_wake"`) ONLY for high-confidence semantic exceptions (emergency
  vehicles, OOD obstacles/animals, physically blocked lanes, or unusual detour/road-closed message boards).
  Local guards also wake you on `hazard_ahead` (close emergency vehicle), `stalled` (stopped >= 12 s without
  a red light, or >= 45 s at a red light), or `off_route` (missed turn or wrong fork).
- **System 2 ({s2_label}):** {s2_desc}

### Hard Operating Rules (CRITICAL)
1. **ALWAYS default to long, event-driven `{cruise_cmd}(max_ticks=1800, percept=true)`:**
   - **NEVER shorten `max_ticks` to 100–250 ticks** to "check in" before intersections, red lights, stop signs,
     turns, or merges — System 1 and System 1.5 already monitor continuously.
   - **Do NOT cap `max_speed`** for routine driving (leave `max_speed` unset so speeds match traffic).
   - **Do NOT override `wake_on_signal`, `wake_on_maneuver`, or `wake_on_hazard` to `true`.**
   - `{cruise_cmd}` does **NOT** require `map=`: you can engage or resume it directly after inspecting the cameras.
2. **On a routine `reason="ticks"` wakeup (no guard trigger):**
   - Draft-map generation is skipped on routine `ticks` wakeups to keep handbacks instant.
   - **Do NOT switch to manual `apply_plan`, `set_control`, or `hold` for normal intersections, stop signs,
     red lights, or routine traffic!** Verify `{front_cam}`{back_cams} and immediately call
     `{cruise_cmd}(max_ticks=1800, percept=true)` unless there is an unmistakable emergency vehicle, OOD/static
     lane blocker, or off-route error (if you spot one, call `percept` to get the full draft map).
3. **On a guard wake (`decision_wake`, `hazard_ahead`, `stalled`, `off_route`):**
   - {s2_verify_rule}
   - **Static / OOD / Blocked-Lane / Emergency-Yield exceptions** (animals, walls, debris, stalled behind a
     double-parked car/construction zone, or yielding to a flashing emergency vehicle): {s2_static_rule}
     and hand straight back to `{cruise_cmd}(max_ticks=1800, percept=true)` {s2_handback_cond}
   - {s2_dynamic_rule}
   - **Off-route (`off_route`) or physically wedged recovery:** Check `nav.route_points_ego` and cameras,
     rejoin the route cleanly, and hand straight back to `{cruise_cmd}(max_ticks=1800, percept=true)` {s2_handback_cond}
     **Never use raw `set_control` at speed (`> 1 m/s`)**; use `set_control(..., reverse=true)` ONLY at
     speed ≈ 0 if wedged nose-first against a curb/pole/barrier to back out cleanly in 15–30 ticks.
"""

GUARDED_CRUISE_SHORT = """- **Guarded Autopilot (`{cruise_cmd}`):** Use `{cruise_cmd}(max_ticks=200, percept=true, why=...)` on routine stretches; resolve guard wakes{s2_short_action} and hand back to `{cruise_cmd}`.
"""

GUARDED_CRUISE_EXCEPTION_SHORT = """- **Exception-Only Autopilot (`{cruise_cmd}`):** Default to `{cruise_cmd}(max_ticks=1800, percept=true)` with NO `max_speed` cap (needs no `map=`). On routine `ticks`, resume immediately; on guard wakes, resolve surgically{s2_short_action} and hand straight back.
"""

GUARDED_CRUISE_DECISION_SHORT = """- **3-Tier Event-Driven Autopilot (`{cruise_cmd}` + System-1.5 Watchdog + {s2_label}):** Always default to `{cruise_cmd}(max_ticks=1800, percept=true, why=...)` with NO `max_speed` cap (needs no `map=`) — **NEVER shorten `max_ticks` to 100–250 to check in before turns/lights/stop signs**. On routine `reason="ticks"` wakeups, verify `{front_cam}`{back_cams} and immediately resume `{cruise_cmd}(max_ticks=1800, percept=true)` unless there is an unmistakable OOD/static blocker, emergency vehicle, or off-route error. On guard wakes (`decision_wake`, `hazard_ahead`, `stalled`, `off_route`), {s2_short_wake} and hand straight back to `{cruise_cmd}(max_ticks=1800, percept=true)` immediately once clear.
"""


def _guarded_cruise_block(guard_mode: str, *, alpasim: bool = False, map_first: bool = False, short: bool = False) -> str:
    cruise_cmd = "flexfuser_cruise" if alpasim else "tfv6_cruise"
    s1_name = "FlexFuser-D1" if alpasim else "TransFuser v6"
    s1_desc = (
        "FlexFuser-D1 running closed-loop at **10 Hz** on AlpaSim's linear MPC with sharp-turn curvature "
        "speed protection and 10 Hz TTC protective yield braking. It handles routine lane following, car "
        "following, curves, merges, and arterial speeds smoothly."
        if alpasim else
        "Full 3-seed TransFuser v6 ensemble running at **20 Hz** with LEAD's native controller, sequential "
        "route planner, sharp-turn lateral-acceleration speed protection, and 20 Hz TTC protective yield "
        "braking. It handles lane following, car following, traffic lights, stop signs, turns, merges, and "
        "highway speeds far more reliably than open-loop manual `apply_plan` in moving traffic."
    )
    front_cam = "CAM_FRONT"
    back_cams = " + `CAM_BACK_LEFT`/`CAM_BACK_RIGHT`" if alpasim else " + `CAM_BACK`"
    back_cams_bold = "**`CAM_BACK_LEFT` / `CAM_BACK_RIGHT`**" if alpasim else "**`CAM_BACK`**"
    if map_first:
        s2_label = "Map-First System 2"
        s2_desc = (
            "Whenever a guard wakes you, the daemon has ALREADY built a fresh fused **draft text map** "
            "(FlexFuser + SAM 3 + Depth Pro 2 + `LANES`/`CUTS`/`DOUBTS`) — zero perception scripting needed. "
            "Use `lib/textmap.py` (including `TextMap.overlay()` for 3D camera-projected corridor verification) "
            "or `map=\"draft\"` + `checked=...` for surgical maneuvers."
            if alpasim else
            "Whenever a guard wakes you, the daemon has ALREADY built a fresh fused **draft text map** "
            "(TransFuser v6 + SAM 3 + Depth Pro 2 + `LANES`/`CUTS`/`STOP ZONES`/`DOUBTS`) — zero perception "
            "scripting needed. Use `lib/textmap.py` (including `TextMap.overlay()` and `crossing`) or "
            "`map=\"draft\"` + `checked=...` for surgical maneuvers."
        )
        s2_inspect = " and the fused draft text map"
        s2_action = " using the pre-built draft text map (`lib/textmap.py` / `TextMap.overlay()`)"
        s2_static_rule = (
            "read the **already-attached fused draft text map** (objects, gaps, `LANES`, `CUTS`, `DOUBTS`), "
            "verify tight bypass/turn clearance with `TextMap.overlay()` if needed, execute clean surgical "
            "`apply_plan(..., map=...)` steps (or `hold` while yielding) — and on tight turns, ramps, "
            "roundabouts, or curb-clipping/corridor-drift recoveries, keep driving with `apply_plan` until "
            "fully through the turn exit and centered in a straight/open lane before handing back,"
            if alpasim else
            "read the **already-attached fused draft text map** (objects, gaps, `LANES`, `CUTS`, `DOUBTS`), "
            "verify tight bypass clearance with `TextMap.overlay()` if needed, execute a clean surgical "
            "`apply_plan(..., map=...)` (or `hold` while yielding),"
        )
        s2_short_action = " using the attached draft text map"
        s2_short_wake = (
            f"verify `{front_cam}`{back_cams} (plus `s1_plan_overlay.jpg` if present) against the **attached fused draft "
            "text map**; drive through sharp turns, curb/median clips, cut-ins, braking traffic, corridor drift, or tight "
            "parked-car corridors with Map-First `apply_plan(..., map=...)` (verifying tight turns with `TextMap.overlay()`) "
            "until the turn is exited, headway is >= 1.5 s / >= 10 m, and `|lateral_offset_m| <= 1.0 m` before handing back"
            if alpasim else
            f"verify `{front_cam}`{back_cams} against the **attached fused draft text map**, use `apply_plan(..., map=...)` "
            "(with `TextMap.overlay()` on tight static/OOD/blocked-lane bypasses, or `set_control(..., reverse=true)` "
            "ONLY at speed ≈ 0 if wedged), never chain manual plans in moving traffic (use short `hold` or temporary "
            f"`{cruise_cmd}(max_ticks=200, max_speed=5.0)`),"
        )
    else:
        s2_label = "Reins Perception Agent"
        s2_desc = "Full perception/code agent (`lib/scene.py`, `lib/lanes.py`, Depth Pro 2, SAM 3) for surgical recovery."
        s2_inspect = ""
        s2_action = " using `lib/scene.py` / `lib/lanes.py`"
        s2_static_rule = (
            "inspect clearance with `lib/scene.py` / `lib/lanes.py`, execute a clean surgical `apply_plan` "
            "(or `hold` while yielding),"
        )
        s2_short_action = ""
        s2_short_wake = (
            f"verify `{front_cam}`{back_cams}: use `apply_plan` ONLY for static/OOD/blocked-lane/emergency-yield/"
            "off-route recovery (and `set_control(..., reverse=true)` ONLY at speed ≈ 0 if wedged), never chain "
            f"manual plans in moving traffic (use short `hold` or temporary `{cruise_cmd}(max_ticks=200, max_speed=5.0)`),"
        )
    if alpasim:
        s2_verify_rule = (
            f"First inspect `{front_cam}`, {back_cams_bold}, and **`s1_plan_overlay.jpg`** (when present — it shows "
            "System 1's actual cyan trajectory ribbon that triggered the wake). Do **NOT** dismiss a `decision_wake` "
            "citing curb/median clipping, cutting-in/braking traffic, or tight corridors with zero S2 control unless "
            "`s1_plan_overlay.jpg` unmistakably shows the cyan ribbon centered on wide-open asphalt with no encroaching "
            "curbs or vehicles; never wave away an S1.5-flagged obstacle or lane obstruction in a dark shadow or "
            "underpass as a \"NuRec smear/artifact\" just because FlexFuser/SAM 3 missed it — slow down or keep "
            "lateral clearance until clear of the shadow. Only if genuinely clear, resume "
            "`flexfuser_cruise(max_ticks=1800, percept=true)`."
        )
        s2_handback_cond = (
            "once the turn/corridor/hazard is **completely** cleared (centered on a straight/open lane with "
            "`|lateral_offset_m| <= 1.0 m` and `>= 1.5 s` / `>= 10 m` safe headway)!"
        )
        s2_dynamic_rule = (
            "**Sharp turns, cut-ins, braking traffic, merges, and tight corridors:** Do **NOT** rush back to "
            "`flexfuser_cruise` after a single 0.5–1.0 s burst while a conflict is still unfolding (e.g., a cutting-in "
            "or braking vehicle still `< 1.5 s` / `< 10 m` ahead, a tight parked-car/oncoming corridor not yet passed, "
            "or a turn/ramp not yet straightened out). Keep driving smoothly with Map-First `apply_plan(..., map=...)` "
            "until the hazard is completely resolved, then hand back to `flexfuser_cruise(max_ticks=1800, percept=true)`. "
            "If `REAR:` flags a close or fast-closing vehicle behind/flanking you, maintain lane-appropriate speed and "
            "keep slight right-of-center clearance rather than braking sharply or crawling into its overtaking path."
        )
    else:
        s2_verify_rule = (
            f"First check `{front_cam}` and {back_cams_bold} to verify `trigger_detail`. If it is a false alarm in "
            f"normal moving traffic, immediately resume `{cruise_cmd}(max_ticks=1800, percept=true)`."
        )
        s2_handback_cond = "the very first tick you are clear!"
        s2_dynamic_rule = (
            "**Moving dynamic traffic** (unprotected turns, busy junctions, merging cars): **NEVER chain multi-turn "
            "manual `apply_plan` or raw `set_control` through moving vehicles!** Use a brief `hold(ticks=20..40)` "
            f"to let a fast conflict pass, or a temporary speed-capped `{cruise_cmd}(max_ticks=200, max_speed=5.0)`, "
            f"then return to unconstrained `{cruise_cmd}(max_ticks=1800, percept=true)`."
        )
    ctx = dict(
        cruise_cmd=cruise_cmd, s1_name=s1_name, s1_desc=s1_desc,
        front_cam=front_cam, back_cams=back_cams, back_cams_bold=back_cams_bold,
        s2_label=s2_label, s2_desc=s2_desc, s2_inspect=s2_inspect,
        s2_verify_rule=s2_verify_rule, s2_handback_cond=s2_handback_cond, s2_dynamic_rule=s2_dynamic_rule,
        s2_action=s2_action, s2_static_rule=s2_static_rule,
        s2_short_action=s2_short_action, s2_short_wake=s2_short_wake,
    )
    if short:
        tpl = (GUARDED_CRUISE_DECISION_SHORT if guard_mode == "decision"
               else GUARDED_CRUISE_EXCEPTION_SHORT if guard_mode == "exception"
               else GUARDED_CRUISE_SHORT)
    else:
        tpl = (GUARDED_CRUISE_DECISION if guard_mode == "decision"
               else GUARDED_CRUISE_EXCEPTION if guard_mode == "exception"
               else GUARDED_CRUISE)
    return tpl.format(**ctx)


def build(agent, leaderboard: str, track: str, perception_addr: str = "", library=False, bev=False,
          privileged=False, alpasim_body=None, map_first=None, tokopt=None,
          guarded_cruise: bool = False, guard_mode: str = "strict") -> str:
    """alpasim_body: the car's front_m, rear_m and half_width_m on an AlpaSim scene, where FlexFuser takes
    TransFuser's place in the bev configuration.
    map_first: None, or the map-first session's features {"stop_zones", "tfv6", "tracks", "lidar"} (reins.run).
    tokopt: optional TokOpt (only applied when map_first is not None; paper configs untouched)."""
    n = agent.tool_names
    tok = tokopt if (map_first is not None and tokopt is not None) else _tokopt.TokOpt()
    only = _agent_only_note(agent, tok)
    guide_doc = "map_first_guide_alpasim" if alpasim_body else "map_first_guide"
    if map_first is not None and tok.compact_docs:
        text = MAP_FIRST_COMPACT_BASE.format(
            sim_prefix="" if alpasim_body else "CARLA ",
            leaderboard=leaderboard, track=track, guide_doc=guide_doc,
            probe=n["probe"], read=n["read"],
            write_script=n["write_script"], run_script=n["run_script"], only=only,
        )
        if alpasim_body:
            text += ALPASIM.format(**alpasim_body)
            text += "\n" + MAP_ALPASIM
        if tok.codex_yield and agent.name == "codex":
            text += "\n" + MAP_CODEX_YIELD
        media = _media_instructions(agent, tok, alpasim_body, guide_doc)
        if media:
            text += "\n" + media
        if tok.draft_fastpath:
            text += "\n" + MAP_DRAFT_FASTPATH.format(run_script=n["run_script"])
        if tok.auto_plan:
            text += "\n" + MAP_AUTO_PLAN_NOTE
        if tok.code_mode and "exec" in n:
            text += "\n" + MAP_CODE_MODE_NOTE.format(exec_tool=n["exec"])
        if tok.adaptive_bursts:
            text += "\n" + MAP_ADAPTIVE_BURSTS
        if map_first["stop_zones"]:
            text += "\n" + (MAP_STOP_ZONES if map_first["tfv6"] else MAP_STOP_AT)
        if map_first["tracks"]:
            text += MAP_TRACKS
        if map_first["lidar"]:
            text += MAP_LIDAR
        if guarded_cruise:
            text += "\n" + _guarded_cruise_block(guard_mode, alpasim=bool(alpasim_body), map_first=True, short=False)
        return text
    text = BASE.format(leaderboard=leaderboard, track=track, probe=n["probe"], read=n["read"], only=only)
    if privileged:
        text += PRIVILEGED
    text += CODE.format(write_script=n["write_script"], run_script=n["run_script"], read=n["read"])
    if perception_addr:
        text += PERCEPTION.format(addr=perception_addr)
    if library:
        text += LIBRARY
    if bev:
        text += FLEXFUSER if alpasim_body else BEV
    if alpasim_body:
        text += ALPASIM.format(**alpasim_body)
    if map_first is not None:
        text += MAP_FIRST.format(read=n["read"])
        if alpasim_body:
            text += MAP_ALPASIM
        if tok.codex_yield and agent.name == "codex":
            text += MAP_CODEX_YIELD
        media = _media_instructions(agent, tok, alpasim_body, "driving_guide")
        if media:
            text += media
        if tok.draft_fastpath:
            text += MAP_DRAFT_FASTPATH.format(run_script=n["run_script"])
        if tok.adaptive_bursts:
            text += MAP_ADAPTIVE_BURSTS
        if map_first["stop_zones"]:
            text += MAP_STOP_ZONES if map_first["tfv6"] else MAP_STOP_AT
        if map_first["tracks"]:
            text += MAP_TRACKS
        if map_first["lidar"]:
            text += MAP_LIDAR
    if guarded_cruise:
        text += _guarded_cruise_block(guard_mode, alpasim=bool(alpasim_body), map_first=(map_first is not None), short=False)
    return text


MAP_CHUNKED_SPAWN1_NOTE = """
## Chunked-Context Mode (adaptive reset at ~{max_ctx_k}k tokens)
- **Pre-fetched percept:** The current paused step's `percept` JSON and fresh draft text map are ALREADY
  attached at the bottom of this prompt — do NOT call `percept` again for this step.
- **Drive continuously** with `apply_plan(..., percept=true)` / `hold(..., percept=true)` until either
  `route_end` or the harness returns `_reins_tick_done: true` (when context reaches ~{max_ctx_k}k tokens).
- **Compact handoff (`mission_log.md`, <= 2 KB):** Do NOT call `{write_mission_log}` on intermediate
  decisions. When `_reins_tick_done: true` is returned, call `{write_mission_log}` ONCE with terse
  bullets (`## Maneuver`, `## Tracked Actors`, `## Signals & Zones`, `## Notes`, `## Next Check`),
  then end your turn without issuing another driving command.
"""

MAP_CHUNKED_CONTINUATION = """You are continuing a {sim_prefix}{leaderboard} benchmark run on the {track} track
(map-first session, adaptive chunked-context mode resetting at ~{max_ctx_k}k tokens). You drove the
previous chunk moments ago; your persistent code dir, `mission_log.md`, last 3 decisions, and the
current paused step's `percept` JSON + fresh draft text map are all attached below.

## Quick Reference (full docs were read on Spawn #1; still readable via {read} if ever needed)
- **Tools:** {probe} (one command/call; every driving command needs `why` starting with
  `Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y` + map evidence), {read} (docs/text), {write_script},
  {run_script}, {write_mission_log} (<= 2 KB compact handoff, hard max 4 KB). {only}
- **Driving commands:** `apply_plan(waypoints=[[fwd,left],...], target_speed=<m/s>, ticks=<n>, percept=true, map=..., why=...)`
  and `hold(ticks=<n>, percept=true, map=..., why=...)`. Always name `target_speed` explicitly (never `speed`).
- **Ego frame & body:** `fwd` ahead, `left` left (`-` right); body `+{front_m:.2f} m` front, `-{rear_m:.2f} m` rear,
  `±{half_width_m:.2f} m` half-width. Object spans/gaps on the map are already body-to-body.
- **Q1–Q5 speed rule:** {speed_rule}
- **Workflow:** Do NOT re-read static docs or re-call `percept` for the pre-fetched step below.
  Inspect cameras, refine with `lib/textmap.py` if needed (or pass `map: "draft"` + `checked` if no
  edits needed), then drive continuously with `percept: true` until `route_end` (write the standard
  `< 450`-word debrief) or `_reins_tick_done: true` (call `{write_mission_log}` ONCE and end turn).
"""

_CARLA_SPEED_RULE = (
    "Q1 urban/near junction (<= 7 m/s) · Q2 follow lead (`4 + 0.25*v` m) · "
    "Q3 red/amber for YOUR lane or owed stop sign (`stop_at=Z1` or `<m>`) · Q4 path conflict in 2 s (stop) · "
    "Q5 stationary blockage with ~64 m oncoming clear (overtake <= 11 m/s; Q4 still applies). Avoid "
    "`[5.0, 6.7]` m/s hunt band (use `4.9` or `6.8`). Short bursts `<= 20` ticks when any of Q2–Q4 is yes."
)
_ALPASIM_SPEED_RULE = (
    "Q1 tight turn/roundabout/busy junction entry (slow to 4–7 m/s ~25–35 m before entry, NOT 50–80 m "
    "early on green/clear approaches) · Q2 follow lead (`4 + 0.25*v` m) · Q3 red/amber for YOUR lane "
    "(check `lights_sheet.png`; roll to ~2–3 m before stop line) or stop sign · Q4 path conflict in 2 s "
    "(stop; replayed cars do NOT brake for you — obey `REAR:` closing alerts and check `CAM_BACK_LEFT`/"
    "`CAM_BACK_RIGHT`; recover briskly to `v0` / arterial flow speed on clear open roads) · Q5 stationary "
    "blockage with clear room (< 4 m lateral offset). Always use even `ticks` (14–16 in tight turns/"
    "roundabouts or close conflicts, 20–24 on turn exits/moderate curves, 24–40 open road); prefer "
    "`run_script('lib/eval_plan.py', ...)` over writing new `plan_*.py` scripts each tick."
)


def build_map_stateless_prefix(agent, leaderboard: str, track: str, perception_addr: str = "", library=False,
                               bev=False, privileged=False, alpasim_body=None, map_first=None,
                               tokopt=None, max_context: int = 90_000,
                               guarded_cruise: bool = False, guard_mode: str = "strict") -> str:
    """Spawn #1 map-first (or chunked bev) prompt with adaptive chunked-context instructions."""
    base = build(agent, leaderboard, track, perception_addr, library, bev, privileged,
                 alpasim_body=alpasim_body, map_first=map_first, tokopt=tokopt,
                 guarded_cruise=guarded_cruise, guard_mode=guard_mode)
    n = agent.tool_names
    return base + MAP_CHUNKED_SPAWN1_NOTE.format(
        max_ctx_k=max(1, max_context // 1000),
        write_mission_log=n["write_mission_log"],
    )


def build_map_continuation_prefix(agent, leaderboard: str, track: str, alpasim_body=None,
                                  map_first=None, tokopt=None, max_context: int = 90_000,
                                  guarded_cruise: bool = False, guard_mode: str = "strict") -> str:
    """Slim Spawn #2+ continuation prefix for map-first chunked-context mode."""
    n = agent.tool_names
    tok = tokopt if (map_first is not None and tokopt is not None) else _tokopt.TokOpt()
    only = _agent_only_note(agent, tok)
    body = alpasim_body or {"front_m": 2.44, "rear_m": 2.45, "half_width_m": 0.92}
    guide_doc = "map_first_guide_alpasim" if alpasim_body else "map_first_guide"
    text = MAP_CHUNKED_CONTINUATION.format(
        sim_prefix="" if alpasim_body else "CARLA ",
        leaderboard=leaderboard, track=track, max_ctx_k=max(1, max_context // 1000),
        probe=n["probe"], read=n["read"], write_script=n["write_script"],
        run_script=n["run_script"], write_mission_log=n["write_mission_log"], only=only,
        front_m=body["front_m"], rear_m=body["rear_m"], half_width_m=body["half_width_m"],
        speed_rule=_ALPASIM_SPEED_RULE if alpasim_body else _CARLA_SPEED_RULE,
    )
    if alpasim_body:
        text += ALPASIM.format(**alpasim_body)
        text += MAP_ALPASIM
    if tok.codex_yield and agent.name == "codex":
        text += "\n" + MAP_CODEX_YIELD
    media = _media_instructions(agent, tok, alpasim_body, guide_doc)
    if media:
        text += "\n" + media
    if tok.draft_fastpath:
        text += "\n" + MAP_DRAFT_FASTPATH.format(run_script=n["run_script"])
    if tok.auto_plan:
        text += "\n" + MAP_AUTO_PLAN_NOTE
    if tok.code_mode and "exec" in n:
        text += "\n" + MAP_CODE_MODE_NOTE.format(exec_tool=n["exec"])
    if map_first and map_first.get("stop_zones"):
        text += "\n" + (MAP_STOP_ZONES if map_first.get("tfv6") else MAP_STOP_AT)
    if map_first and map_first.get("tracks"):
        text += MAP_TRACKS
    if map_first and map_first.get("lidar"):
        text += MAP_LIDAR
    if guarded_cruise:
        text += "\n" + _guarded_cruise_block(guard_mode, alpasim=bool(alpasim_body), map_first=(map_first is not None), short=True)
    return text


def build_stateless_prefix(agent, leaderboard: str, track: str, perception_addr: str = "", library=False,
                           bev=False, privileged=False, reset_every: int = 1, max_context: int = 90_000,
                           guarded_cruise: bool = False, guard_mode: str = "strict",
                           alpasim_body=None, map_first=None, tokopt=None) -> str:
    """Chunked-context Spawn #1 prompt (compatible with both bev and map-first System 2)."""
    del reset_every
    return build_map_stateless_prefix(
        agent, leaderboard, track, perception_addr, library=library, bev=bev, privileged=privileged,
        alpasim_body=alpasim_body, map_first=map_first, tokopt=tokopt, max_context=max_context or 90_000,
        guarded_cruise=guarded_cruise, guard_mode=guard_mode,
    )


def build_stateless_continuation_prefix(agent, leaderboard: str, track: str, perception_addr: str = "", library=False,
                                        bev=False, privileged=False, reset_every: int = 1, max_context: int = 90_000,
                                        guarded_cruise: bool = False, guard_mode: str = "strict",
                                        alpasim_body=None, map_first=None, tokopt=None) -> str:
    """Chunked-context Spawn #2+ continuation prompt (compatible with both bev and map-first System 2)."""
    del perception_addr, library, bev, privileged, reset_every
    return build_map_continuation_prefix(
        agent, leaderboard, track, alpasim_body=alpasim_body, map_first=map_first, tokopt=tokopt,
        max_context=max_context or 90_000, guarded_cruise=guarded_cruise, guard_mode=guard_mode,
    )


def _format_history_lines(history: list) -> str:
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
        trig = ""
        if tc.get("trigger") or tc.get("trigger_detail"):
            trig = f" | wake={tc.get('trigger', '')}: {str(tc.get('trigger_detail') or '')[:220]}"
        lines.append(
            f"- {cmd}{tgt} req_ticks={req_t} -> adv={res.get('ticks_advanced', '?')} "
            f"({res.get('reason', '?')}), end_step={st.get('step', '?')}, v={spd} m/s, "
            f"lat={lat} m, rem={rem} m{trig} | why: {why}"
        )
    return "\n".join(lines)


def build_map_stateless_tick(prefix: str, spawn_idx: int, percept_reply: dict, mission_log: str,
                             recent_history: list, code_files: list, code_dir: str = "",
                             reminder: str = "") -> tuple:
    """Build (full_prompt, dynamic_suffix) for one map-first chunk spawn."""
    import json
    reply_copy = dict(percept_reply)
    rows = reply_copy.pop("map", None) if isinstance(reply_copy.get("map"), list) else None
    status = reply_copy.get("status") or {}
    step = status.get("step", "?")
    ticks_left = status.get("ticks_left", "?")
    code_hdr = f"## Persistent Code Directory Files{f' ({code_dir})' if code_dir else ''}\n"
    parts = [
        f"\n---\n# Current Spawn State (Spawn #{spawn_idx + 1}, sim step {step}, ticks_left={ticks_left})\n",
        code_hdr + (", ".join(code_files) if code_files else "(none yet)"),
        "## Recent Decisions & Kinematic Outcomes (last 3)\n" + _format_history_lines(recent_history),
        "## Mission Log (mission_log.md from previous spawn)\n" + (
            mission_log.strip() if mission_log.strip() else "(empty — first spawn of the route)"
        ),
        "## Current Pre-fetched Percept (already called at this paused step)\n```json\n"
        + json.dumps(reply_copy, separators=(",", ":")) + "\n```",
    ]
    if rows:
        parts.append("## Current Draft Text Map (already built for this paused step)\n```\n"
                     + "\n".join(rows) + "\n```")
    if reminder:
        parts.append(f"## IMPORTANT\n{reminder}")
    suffix = "\n\n".join(parts) + "\n"
    return prefix + suffix, suffix
