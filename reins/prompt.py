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
the next draft. Add attach=true as well and the same reply carries the next look's camera views
(CAM_FRONT, CAM_BACK, TFV6_1, TFV6_3), so you need no separate {read} for them; attach=[...] names
other cameras of the reply instead, e.g. ["CAM_FRONT_full", "CAM_BACK"].
"""

# Codex CLI code mode: a command takes 20-30 s, and an exec that yields earlier costs one `wait` step per poll.
MAP_CODEX_YIELD = """Start every exec that sends a driving command or `crossing` with the line
// @exec: {"yield_time_ms": 120000}
so that its reply comes back in the same step.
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

PRIVILEGED = """
This session has the privileged extras (OPERATOR_GUIDE.md §8e): every actor's type and how it
treats you, the scorer's rules with its live state, the scenarios ahead, and the predict and
plan_check commands for where your own car will go.
"""


def build(agent, leaderboard: str, track: str, perception_addr: str = "", library=False, bev=False,
          privileged=False, map_first=None) -> str:
    """map_first: None, or the map-first session's features {"stop_zones", "tfv6", "tracks", "lidar"} (reins.run)."""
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
    if map_first is not None:
        text += MAP_FIRST.format(read=n["read"])
        if agent.name == "codex":
            text += MAP_CODEX_YIELD
        if map_first["stop_zones"]:
            text += MAP_STOP_ZONES if map_first["tfv6"] else MAP_STOP_AT
        if map_first["tracks"]:
            text += MAP_TRACKS
        if map_first["lidar"]:
            text += MAP_LIDAR
    return text
