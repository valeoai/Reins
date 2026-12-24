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

MAP_FIRST_COMPACT_BASE = """You are the driver in a CARLA {leaderboard} benchmark run on the {track} track (map-first session).
A probe session for one route is already running and paused, waiting for your commands.

Send commands with {probe}, one command per tool call, passing parameters in arguments. Every driving
command requires `why` starting with `Q1:n/y Q2:n/y Q3:n/y Q4:n/y Q5:n/y` + what on the map supports it. {only}

Before your first driving command, read ONLY `map_first_guide` and `lib/README.md` with {read} (do NOT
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

MAP_ATTACH_SELECTIVE = """Pass `attach` on `percept` and driving commands with `percept: true`: use
`attach: ["CAM_FRONT", "CAM_BACK"]` on clear straight road, and `attach: true` (all 4 views including
`TFV6_1`, `TFV6_3`) at junctions, merges, turns, lane changes, or when `DOUBTS` flag them. Use
`zoom.crop(...)` for distant lights/signs rather than opening whole full-res frames.
"""

MAP_DRAFT_FASTPATH = """Fast path when the draft needs NO edits: after inspecting the camera images, skip
{run_script} and pass `map: "draft"` and `checked: "<views opened, what you found>"` directly on
`apply_plan`, `hold`, or `crossing`. When edits ARE needed (move/add/drop/change/lanes/light), run
`refine.py` via {run_script} and issue the `probe` command in the same exec turn when possible.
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


def build(agent, leaderboard: str, track: str, perception_addr: str = "", library=False, bev=False,
          privileged=False, alpasim_body=None, map_first=None, tokopt=None) -> str:
    """alpasim_body: the car's front_m, rear_m and half_width_m on an AlpaSim scene, where FlexFuser takes
    TransFuser's place in the bev configuration.
    map_first: None, or the map-first session's features {"stop_zones", "tfv6", "tracks", "lidar"} (reins.run).
    tokopt: optional TokOpt (only applied when map_first is not None; paper configs untouched)."""
    n = agent.tool_names
    only = agent.prompt_note or "Use only the carla tools."
    tok = tokopt if (map_first is not None and tokopt is not None) else _tokopt.TokOpt()
    if map_first is not None and tok.compact_docs:
        text = MAP_FIRST_COMPACT_BASE.format(
            leaderboard=leaderboard, track=track, probe=n["probe"], read=n["read"],
            write_script=n["write_script"], run_script=n["run_script"], only=only,
        )
        if tok.codex_yield and agent.name == "codex":
            text += "\n" + MAP_CODEX_YIELD
        if tok.attach:
            text += "\n" + (MAP_ATTACH_SELECTIVE if tok.selective_cams else MAP_ATTACH.format(read=n["read"]))
        if tok.draft_fastpath:
            text += "\n" + MAP_DRAFT_FASTPATH.format(run_script=n["run_script"])
        if tok.adaptive_bursts:
            text += "\n" + MAP_ADAPTIVE_BURSTS
        if map_first["stop_zones"]:
            text += "\n" + (MAP_STOP_ZONES if map_first["tfv6"] else MAP_STOP_AT)
        if map_first["tracks"]:
            text += MAP_TRACKS
        if map_first["lidar"]:
            text += MAP_LIDAR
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
        if tok.attach:
            text += MAP_ATTACH_SELECTIVE if tok.selective_cams else MAP_ATTACH.format(read=n["read"])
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
    return text
