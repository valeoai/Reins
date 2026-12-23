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
          privileged=False, alpasim_body=None, map_first=None) -> str:
    """alpasim_body: the car's front_m, rear_m and half_width_m on an AlpaSim scene, where FlexFuser takes
    TransFuser's place in the bev configuration.
    map_first: None, or the map-first session's features {"stop_zones", "tfv6", "tracks", "lidar"} (reins.run)."""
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
        text += FLEXFUSER if alpasim_body else BEV
    if alpasim_body:
        text += ALPASIM.format(**alpasim_body)
    if map_first is not None:
        text += MAP_FIRST.format(read=n["read"])
        if alpasim_body:
            text += MAP_ALPASIM
        if map_first["stop_zones"]:
            text += MAP_STOP_ZONES if map_first["tfv6"] else MAP_STOP_AT
        if map_first["tracks"]:
            text += MAP_TRACKS
        if map_first["lidar"]:
            text += MAP_LIDAR
    return text
