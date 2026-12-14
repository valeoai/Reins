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
