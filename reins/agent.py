"""CARLA probe daemon: a Bench2Drive leaderboard agent driven over a JSON-lines socket.

The leaderboard runs CARLA in synchronous mode and calls ``run_step`` every tick; the world only
advances when it returns. This agent blocks inside ``run_step`` waiting for commands, so while it
waits the ENTIRE simulation is frozen: a client (Claude, or a human) can inspect the scene for
minutes at zero sim-time cost, then advance time in controlled steps. The route is scored exactly as
any other agent's.

There is no built-in driving policy. The client IS the driver. Control modes:
  hold  brake to a standstill (the initial mode)
  plan  track a client plan (ego-frame waypoints) with a PID controller   <- apply_plan
  raw   apply fixed steer/throttle/brake                                  <- set_control

Access levels (config ``access``), enforced here so a client cannot bypass them:
  privileged  ground-truth scene: actors, lanes, lights, stop signs, speed limit, live score
  sensors     Bench2Drive SENSORS-track inputs only: cameras, speedometer, IMU, GNSS and the
              leaderboard's route plan. Ego pose is estimated from GNSS + compass.

A time-advancing command gets ONE response, sent when the sim pauses again. If the route ends
mid-advance, the response comes from ``destroy`` with reason ``route_end``. Command reference:
``help`` and docs/OPERATOR_GUIDE.md. Launch with scripts/run_session.sh.
"""

# carla, leaderboard and srunner only exist in the simulation environment.
# pyright: reportMissingImports=false
from __future__ import annotations

import json
import math
import os
import re
import sys
import threading
import time
import traceback
from collections import Counter, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import carla
import cv2
import numpy as np
import yaml
from leaderboard.autoagents import autonomous_agent
from srunner.scenariomanager.carla_data_provider import CarlaDataProvider

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reins import crossing as xing  # noqa: E402
from reins import geometry as geo  # noqa: E402
from reins import tokopt  # noqa: E402
from reins.map_lib import textmap  # noqa: E402
from reins.bev import box_polygon, lanes_to_polys, render_bev  # noqa: E402
from reins.gt_dense import DenseRig, camera_model  # noqa: E402
from reins import lidar as lidar_rig  # noqa: E402
from reins import privileged_extras as px  # noqa: E402
from reins.motion_model import MotionModel, box_corners, poly_distance  # noqa: E402
from reins.pid import PIDController  # noqa: E402
from reins.server import CommandServer  # noqa: E402
from reins.stopping import StopPoint, brake_distance  # noqa: E402
from reins import tfv6_control, tfv6_guard, tfv6_sensors  # noqa: E402

# dense = the sensors view plus ground-truth depth + instance segmentation arrays (reins/gt_dense.py).
# Not Bench2Drive-eligible: an upper bound for pixel-level perception, its own result bucket.
ACCESS_LEVELS = ("privileged", "sensors", "dense")
_ACTOR_PREFIXES = ("vehicle.", "walker.", "static.")
# Level (baked-into-the-map) vehicles: invisible to world.get_actors() but solid.
_PARKED_LABELS = ("Car", "Truck", "Bus", "Motorcycle", "Bicycle")
_LANE_OPTIONS = ("LANEFOLLOW", "VOID")
# The ego footprint lives in config.yaml under `ego:` -- it is reported to the driver, so it is a
# knob, not a constant. It used to be hardcoded here as (2.45, 1.05), which was the MKZ *2017*'s
# half-width against a MKZ 2020 hero: 0.13 m too wide per side, in every sensors-only BEV.
# RunningStopTest.point_inside_boundingbox scales stop trigger volumes by this: mirrored, not tuned.
_STOP_BOX_MULTIPLIER = 1.2

HELP: Dict[str, str] = {
    "status": "session summary (also attached to every reply)",
    "help": "this table",
    "tick n [stop_on_collision]": "advance n ticks in the current mode",
    "run_until_frame frame": "advance until step >= frame",
    "run_until_event event [max_ticks]": "event = stopped | plan_done | collision* | infraction*",
    "get_state": "full state (privileged: world + ego frame scene; sensors: raw ego sensors + pose estimate)",
    "get_score*": "live driving-score estimate with every infraction event",
    "percept [cams] [k]": "THE per-decision view, and the only one: the driving state plus a "
                                  "JPG from every camera for this tick, in "
                                  "ONE round trip. percept=true on a driving command returns the next "
                                  "one with its result. Open the JPGs you need with your file reader",
    "clearance points [waypoints]": "how close your BODY comes to points you believe are at "
        "ego-frame [[fwd,left],...] -- now, and over a path (the one given, else the plan in "
        "flight). Every distance in a reply is to the ego ORIGIN, not the bodywork; this does the "
        "subtraction. Also available as points= on percept, in the same round trip as looking",
    "predict waypoints [target_speed] [ticks]": "privileged extras: where the ego will be, tick by tick, if it "
        "runs this plan -- the measured controller model (tools/controller_model.json): speed, pose and a "
        "sideways uncertainty band_m. Nothing moves",
    "plan_check* waypoints [target_speed] [ticks] [obstacles]": "predict, plus the closest body-to-body "
        "clearance over the burst (others extrapolated at constant velocity), the worst case once the band is "
        "subtracted, which side binds and which way to move. Privileged extras: against every nearby actor and "
        "parked car. Camera tracks with info extras: against obstacles=[[fwd,left,length,width(,v_fwd,v_left(,yaw))],...] "
        "you estimate yourself",
    "render_bev": "top-down PNG (privileged: lanes, actors, lights; sensors: route + plan only)",
    "dump_frame": "state.json + cameras + bev.png into frames/frame_<step>/",
    "apply_plan waypoints ticks [target_speed] [stop_on_collision]":
        "track ego-frame [[fwd,left],...] (>=2 pts, plan_interval_s apart) for ticks",
    "tfv6_cruise [max_ticks] [max_speed] [wake_on_signal] [wake_on_maneuver] [wake_on_hazard] [max_speed_std] [max_route_spread] [stall_ticks]":
        "guarded closed-loop System-1 autopilot (TransFuser v6 on CARLA, FlexFuser on AlpaSim); stops early and wakes System 2 on hazards, signals, maneuvers, uncertainty, or stall",
    "flexfuser_cruise [max_ticks] [max_speed] [stall_ticks]":
        "AlpaSim alias for tfv6_cruise: guarded closed-loop FlexFuser-D1 System-1 autopilot",
    "set_control steer throttle brake ticks [reverse] [stop_on_collision]": "raw control for ticks (reverse=true engages reverse gear)",
    "hold [ticks] [wake_on_green]": "brake; with ticks, also advance (with wake_on_green=true under --guarded-cruise, polls BEV every 1 s and wakes as soon as a red light turns green or an emergency vehicle appears)",
    "record on [every]": "toggle camera frame logging to camera_log/ (for tools/make_video.py)",
    "shutdown": "abort the route (scored as an agent failure)",
    "why": "justification string, REQUIRED on every driving command (apply_plan, tfv6_cruise, flexfuser_cruise, set_control, hold, tick, "
           "run_until_*, shutdown): what you observed and why this command follows from it",
}
_PRIVILEGED_EVENTS = ("collision", "infraction")
# Commands that decide what the ego does. With require_justification they must carry why="...", and
# every accepted one is logged to decisions.jsonl / decisions.txt with its outcome.
_DRIVING_COMMANDS = ("apply_plan", "tfv6_cruise", "flexfuser_cruise", "set_control", "hold", "tick", "run_until_frame", "run_until_event", "shutdown")
# In a map-first session (config text_map) these need map=<path of the refined map of this look>.
# System-1 cruise commands (tfv6_cruise / flexfuser_cruise) are intentionally exempt so routine handbacks need no map edit.
_MOVING_COMMANDS = ("apply_plan", "set_control", "hold", "tick", "run_until_frame", "run_until_event")
_MAP_HELP = {
    "map (on percept replies)": "the DRAFT text map of this look, made from perception models; also "
        "frames_dir/map.json. Refine it with code before you decide (prompts/map_first.md)",
    "map=<path>": "REQUIRED on every command that moves the car: the refined map of the CURRENT step, a text "
        "file in your code dir that starts with `MAP step=<n>` and has a `CHECKED:` line (lib/textmap.py save())",
}
_STOP_HELP = {
    "apply_plan ... stop_at=<Z1 | metres>": "brake so that the car comes to rest at a point of the plan: a stop zone "
        "of the map by its id (it stops where the stop counts), or the distance ahead of you along the plan where your "
        "FRONT BUMPER shall be. target_speed is the speed of the approach. If the burst ends before the point, "
        "status.stop_at says how much is left: give the command again. Once the car has stood there for "
        "1.5 s the burst ends by itself (reason stopped_at)",
    "STOP ZONES (part of the map)": "measured and fixed: the refined map must have these lines unchanged (save() does it)",
}
_CROSSING_HELP = {
    "crossing waypoints target_speed [map]": "when to set off along this path, from standstill, to get through moving traffic: "
        "start times that clear every road user of the map (pass map=<your refined map>: what you added, moved or dropped "
        "counts), how much room each leaves, what had to be assumed, and until when you could still stop. Nothing moves",
    "apply_plan ... start_in=<ticks>": "wait that many ticks at a standstill, then drive the plan; `ticks` counts from the start. The "
        "traffic is checked again while you wait and drive: if a car is now predicted to come closer than abort_below metres "
        "(default 0.2; 0 = never stop) and the car would stand safer than it drives, it brakes and the reply says reason=aborted and why",
}
OFF_LANE_M = 1.1                       # a crossing that ends farther than this beside the route line may end in another lane
NEARLY_M, NEARLY_TICKS = 3.0, 50       # stop_at: this near the point the burst goes on, for at most this long, until the car has stopped
_MAP_MAX_BYTES = 100_000
_ADVANCE_EVENTS = ("stopped", "plan_done") + _PRIVILEGED_EVENTS



# LEAD's TransFuser v6 camera ring (lead/common/config_base.py, CARLA_LEADERBOARD2_6CAMERAS): CARLA
# vehicle frame (x forward, y right, z up), yaw + = right. Order matters: the model sees them stitched.
_TFV6_RING = [((0.0, -0.3, 2.25), -57.5), ((0.25, 0.0, 2.25), 0.0), ((0.0, 0.3, 2.25), 57.5),
              ((-0.30, 0.3, 2.25), 180 - 57.5), ((-0.55, 0.0, 2.25), 180.0), ((-0.30, -0.3, 2.25), -180 + 57.5)]
TFV6_CAMERAS = [{"id": f"TFV6_{i + 1}", "x": p[0], "y": p[1], "z": p[2], "roll": 0.0, "pitch": 0.0, "yaw": yaw,
                 "width": 384, "height": 384, "fov": 60} for i, (p, yaw) in enumerate(_TFV6_RING)]

class _ShutdownRequested(Exception):
    pass


def get_entry_point() -> str:
    return "ProbeAgent"


def _vec(v) -> List[float]:
    return [round(float(v.x), 3), round(float(v.y), 3), round(float(v.z), 3)]


def _rot(r) -> List[float]:
    return [round(float(r.roll), 3), round(float(r.pitch), 3), round(float(r.yaw), 3)]


def _r(x: float, nd: int = 2) -> float:
    return round(float(x), nd)


def _event_key(ev: Dict[str, Any]) -> Tuple[Any, ...]:
    return ev["type"], ev["frame"], ev["message"]


def _new_events(events: List[Dict[str, Any]], already: "Counter[Tuple[Any, ...]]") -> List[Dict[str, Any]]:
    """Events not accounted for by ``already``. Criteria events are concatenated per criterion, so a
    new event can land BEFORE older ones: diff by identity, not by index."""
    seen = Counter(already)
    new = []
    for ev in events:
        key = _event_key(ev)
        if seen[key] > 0:
            seen[key] -= 1
        else:
            new.append(ev)
    return new


def _resolve_config_path(raw: str) -> str:
    """The leaderboard appends '+<save_name>' to --agent-config per route, and a path may itself
    contain '+', so take the longest '+'-joined prefix that is an existing file."""
    parts = (raw or "").split("+")
    for i in range(len(parts), 0, -1):
        candidate = "+".join(parts[:i])
        if candidate and os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f"probe config not found in --agent-config {raw!r}")


_TICK_S = 0.05   # the leaderboard's fixed simulation step


class ProbeAgent(autonomous_agent.AutonomousAgent):
    # ------------------------------------------------------------------ lifecycle
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._collisions_lock = threading.Lock()

    def _coll_lock(self) -> threading.Lock:
        return self.__dict__.setdefault("_collisions_lock", threading.Lock())

    def setup(self, path_to_conf_file: str) -> None:
        self.track = autonomous_agent.Track.SENSORS
        with open(_resolve_config_path(path_to_conf_file)) as f:
            cfg = yaml.safe_load(f)
        # Every knob is read eagerly with cfg["key"]: a missing key fails HERE, not mid-session.
        self._access = str(cfg["access"])
        assert self._access in ACCESS_LEVELS, f"access must be one of {ACCESS_LEVELS}, got {self._access!r}"
        # dense sees exactly what sensors sees through every builder; it only adds the GT arrays.
        self._sensors_only = self._access in ("sensors", "dense")
        self._out = Path(cfg["output_dir"]).resolve()
        self._out.mkdir(parents=True, exist_ok=True)
        self._state_radius = float(cfg["state_radius_m"])
        self._nearest_k = int(cfg["observe_nearest_actors"])
        self._lookahead = [float(d) for d in cfg["route_lookahead_m"]]
        self._route_window = int(cfg["route_search_window"])
        self._stopped_speed = float(cfg["stopped_speed_mps"])
        self._stopped_min_ticks = int(cfg["stopped_min_ticks"])
        # The collision sensor is not a Bench2Drive-eligible sensor: never attached in sensors access.
        self._want_collision_sensor = bool(cfg["collision_sensor"]) and not self._sensors_only
        self._gnss_gain = float(cfg["gnss_position_gain"])
        self._gnss_filter = str(cfg["gnss_filter"]).strip().lower()
        assert self._gnss_filter in ("blend", "dr_offset", "dr_trend"), \
            f"gnss_filter must be 'blend', 'dr_offset' or 'dr_trend', got {self._gnss_filter!r}"
        # Window in SAMPLES. The leaderboard runs a fixed 20 Hz, which is also what the sensor
        # specs below assume (`sensor_tick: 0.05`); a short window is harmless if that ever changes,
        # since the fit only needs the samples to be evenly spaced, not to be 50 ms apart.
        self._gnss_window = deque(maxlen=max(1, int(float(cfg["gnss_offset_window_s"]) / _TICK_S)))
        self._dr_xy: Optional[Tuple[float, float]] = None
        # How an active plan is tracked between re-plans (sensors access only; under privileged the
        # pose is ground truth, so re-projecting through it is exact and the knob is ignored).
        self._plan_tracking = str(cfg["plan_tracking"]).strip().lower()
        assert self._plan_tracking in ("gnss", "dead_reckon"), \
            f"plan_tracking must be 'gnss' or 'dead_reckon', got {self._plan_tracking!r}"
        self._dead_reckon_plan = self._plan_tracking == "dead_reckon" and self._sensors_only
        self._plan_interval_s = float(cfg["plan_interval_s"])
        # Privileged extras (privileged_extras.py): actor types and behaviours, the scorer's rules, the
        # route's scenarios, and predict / plan_check. Off unless asked for, so a stock privileged
        # run stays the run the 2026-11-18 corpus was scored with.
        self._extras = self._access == "privileged" and bool(cfg["privileged_extras"]["enabled"])
        self._scenario_lookahead = float(cfg["privileged_extras"]["scenario_lookahead_m"])
        # Info extras (camera tracks): the static scorer rules text plus predict / plan_check on
        # obstacles the driver supplies -- never route-XML scenarios or ground-truth world state.
        self._info_extras = self._sensors_only and bool((cfg.get("info_extras") or {}).get("enabled", False))
        self._motion: Optional[MotionModel] = None
        self._next_notices: List[str] = []
        self._prev_shown_ids: set = set()
        if self._extras or self._info_extras:
            self._motion = self._motion_model(cfg)
        self._pred_log = None
        self._bev = {k: cfg["bev"][k] for k in ("forward_m", "back_m", "side_m", "px_per_m", "draw_lanes",
                                                "lane_step_m", "lane_max_nodes")}
        self._record_traj = bool(cfg["record"]["trajectory"])
        self._record_cam_id = str(cfg["record"]["camera_id"])
        self._record_every = int(cfg["record"]["camera_every_n_ticks"])
        self._ego_body = {k: float(cfg["ego"][k]) for k in ("front_m", "rear_m", "half_width_m")}
        self._cameras = [dict(c) for c in cfg["cameras"]]
        # TFV6_CAMERAS=1: TransFuser v6's own 6-camera ring (LEAD, CARLA_LEADERBOARD2_6CAMERAS), for
        # the TransFuser perception service (reins/tfv6_server.py). The leaderboard allows at
        # most 8 RGB cameras, so the ring REPLACES CAM_FRONT_LEFT / CAM_FRONT_RIGHT: the driver keeps
        # CAM_FRONT and CAM_BACK and gets the six ring cameras as views of its own (TFV6_1 front-left,
        # TFV6_3 front-right by default; the others on request). Each percept also writes the ring
        # stitched left to right as TFV6_rgb.jpg (JPEG quality 90, as LEAD's own agent does).
        # EGO_STATE=1 (camera tracks): each percept also writes ego.json next to the images -- the ego's
        # own sensor state at that tick (step, sim time, speed, IMU incl. gyro and compass, GNSS, the
        # GNSS + compass pose estimate), the same fields `get_state` returns, so a driver's scripts can
        # relate one look to the next (ego motion between frames). Sensors-eligible: nothing privileged.
        self._ego_state_file = os.environ.get("EGO_STATE", "0") == "1"
        # TRUTH_LOG=1 (training drives): with every percept, write the ground
        # truth to <session>/truth/frame_<step>/ (truth.json: true ego pose, lane, lights, stop signs,
        # actors and parked cars in the TRUE ego frame, the dense route; plus exact depth and instance
        # arrays per camera unless TRUTH_DENSE=0), and every tick a line of truth/trajectory_true.jsonl.
        # Outside frames/: the driver's permissions do not reach it. For the post-drive review only.
        self._truth_log = os.environ.get("TRUTH_LOG", "0") == "1"
        self._truth_dense = self._truth_log and os.environ.get("TRUTH_DENSE", "1") == "1"
        self._truth_rig = None
        self._truth_rig_step = -1
        self._truth_traj = None
        self._tfv6_lidar = os.environ.get("TFV6_LIDAR", "0") == "1"
        self._tfv6_radar = os.environ.get("TFV6_RADAR", "1" if self._tfv6_lidar else "0") == "1"
        self._tfv6_num_cams = int(os.environ.get("TFV6_NUM_CAMERAS", "3" if (self._tfv6_lidar and self._tfv6_radar) else "6"))
        if os.environ.get("TFV6_CAMERAS", "0") == "1":
            self._tfv6_cameras = (
                [dict(c) for c in tfv6_sensors.TFV6_3CAMERAS]
                if self._tfv6_num_cams == 3
                else [dict(c) for c in TFV6_CAMERAS]
            )
        else:
            self._tfv6_cameras = []
        self._tfv6_cruise_addr = os.environ.get("TFV6_CRUISE_ADDR", "").strip()
        _gmode = os.environ.get("TFV6_GUARD_MODE", "strict").strip().lower()
        self._tfv6_guard_mode = _gmode if _gmode in tfv6_guard.GUARD_MODES else "strict"
        self._decision_addr = os.environ.get("REINS_DECISION_ADDR", "").strip()
        self._hpc_decision_relay = os.environ.get("HPC_DECISION_RELAY", "0") == "1"
        self._tfv6_state: Optional[Dict[str, Any]] = None
        self._tfv6_ego_wps: Optional[np.ndarray] = None
        self._tfv6_route_planner: Optional[tfv6_control.LeadRoutePlanner] = None
        self._tfv6_ctrl: Optional[tfv6_control.LeadClosedLoopController] = (
            tfv6_control.LeadClosedLoopController(
                enable_stop_sign=os.environ.get("TFV6_STOP_SIGN", "0") == "1",
                enable_creeping=os.environ.get("TFV6_CREEPING", "0") == "1",
            )
            if self._tfv6_cruise_addr
            else None
        )
        if self._tfv6_cameras:
            self._cameras = [c for c in self._cameras if c["id"] in ("CAM_FRONT", "CAM_BACK")] + \
                [dict(c) for c in self._tfv6_cameras]
        # TFV6_LIDAR=1: LEAD's two LiDARs and four radars, used by map-lidar (noradar_resnet34) and/or
        # System-1 tfv6_cruise (tfv6_regnety032). SENSORS-track sensors, daemon-side only.
        self._lidar_rig = (
            (list(tfv6_sensors.LIDAR_SPECS) + (list(tfv6_sensors.RADAR_SPECS) if self._tfv6_radar else []))
            if self._tfv6_lidar
            else []
        )
        self._lidar: Optional[lidar_rig.LidarRing] = None
        self._lidar_buf: Optional[tfv6_sensors.LidarRadarBuffer] = None
        self._percept_cams = list(cfg["percept"]["cams"])
        if self._tfv6_cameras:
            self._percept_cams = ["CAM_FRONT", "TFV6_1", "TFV6_3", "CAM_BACK"]
        # Map-first sessions: the daemon, not the driver, runs the perception models (map_builder.py).
        tm = cfg["text_map"]
        self._map_builder = None
        self._map_gate = bool(tm["enabled"]) and bool(tm["gate"])
        self._map_rows: Tuple[int, List[str]] = (-1, [])
        self._map_accepted: Optional[Dict[str, str]] = None       # the refined map of the command being run
        self._tok = tokopt.parse() if tm["enabled"] else tokopt.TokOpt()
        self._legend_sent = False
        if tm["enabled"]:
            assert self._access == "sensors", "text_map needs access: sensors"
            assert self._tfv6_cameras or "tfv6" not in tm["sources"], "text_map source tfv6 needs TFV6_CAMERAS=1"
            assert os.environ.get("FLEXFUSER", "0") == "1" or "flexfuser" not in tm["sources"], \
                "text_map source flexfuser needs FLEXFUSER=1"
            from reins.map_builder import MapBuilder
            ids = [c["id"] for c in self._cameras]
            sam_cams = [c for c in tm["sam3_cams"]] or [
                c for c in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "TFV6_1", "TFV6_3",
                            "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT") if c in ids]
            assert set(sam_cams) <= set(ids), f"text_map.sam3_cams: {sam_cams} not all in {ids}"
            self._map_cams = sam_cams if "CAM_FRONT" in sam_cams else ["CAM_FRONT", *sam_cams]
            alpasim_map = os.environ.get("FLEXFUSER", "0") == "1" or "flexfuser" in tm["sources"]
            self._map_builder = MapBuilder({**tm, "sam3_cams": sam_cams, "alpasim": alpasim_map}, self._ego_body, self._out / "maps")
            # Where the driver's refined maps are: its code dir (PROBE_MAP_DIR, set by reins.run). Nothing outside it is read.
            self._map_dir = Path(os.environ.get("PROBE_MAP_DIR") or self._out / "frames" / "refined").resolve()
            self._map_dir.mkdir(parents=True, exist_ok=True)
        assert not tm["lidar_refine"] or self._lidar_rig, "text_map.lidar_refine needs TFV6_LIDAR=1"
        if self._lidar_rig:
            if self._map_builder is not None and "tfv6" in self._map_builder.sources and tm["lidar_refine"]:
                margin = float(tm["lidar_ego_margin_m"])
                self._lidar = lidar_rig.LidarRing(max(self._ego_body["front_m"], self._ego_body["rear_m"]) + margin,
                                                  self._ego_body["half_width_m"] + margin)
            if self._tfv6_cruise_addr or self._lidar is None:
                self._lidar_buf = tfv6_sensors.LidarRadarBuffer(use_radar=self._tfv6_radar)
        self._stop: Optional[StopPoint] = None                    # the stop_at of the plan in flight
        self._stop_stand = int(round(float(tm["stop_stand_s"]) / _TICK_S)) + 2          # long enough for a stop zone to count as done
        self._stop_wait = int(round(float(tm["stop_at_wait_s"]) / _TICK_S))
        # crossing / start_in: the measured launch of this controller setting (tools/controller_model.json)
        self._pid_cfg = cfg["pid"]
        self._start: Optional[Dict[str, Any]] = None              # the timed start in flight
        self._launch: Optional[MotionModel] = None
        if self._map_builder is not None and self._map_builder.tracker is not None:
            self._launch = self._motion_model(cfg)
        self._percept_scale = float(cfg["percept"]["scale"])
        self._percept_on_advance = bool(cfg["percept"]["on_advance"])
        # the map's models and the driver's overlay work on the full-size images
        self._full_res_frames = bool(cfg["code"]["full_res_frames"]) or self._map_builder is not None
        self._gt_dense_scale = float(cfg["gt_dense"]["scale"])
        # dense REQUIRES the arrays; privileged may opt in; sensors never gets them.
        self._want_gt_dense = self._access == "dense" or (self._access == "privileged" and bool(cfg["gt_dense"]["enabled"]))
        self._dense_rig = None
        self._dense_rig_step = -1
        self._truth_step = float(cfg["route_truth"]["step_m"])
        self._truth_reach = float(cfg["route_truth"]["reach_m"])
        self._require_why = bool(cfg["require_justification"])
        self.pid = PIDController(cfg["pid"])
        # The route's tick budget, for `status.ticks_left` only. AGENT_MAX_TICKS is the analysis
        # override the leaderboard itself reads; PROBE_TICK_BUDGET is the stock
        # budget of the benchmark being run, which run_session.sh knows and the agent does not
        # (Bench2Drive caps hard at 4000, Fail2Drive has NO tick cap). Neither set -> no budget,
        # and `ticks_left` is null rather than a 4000 that does not exist.
        _budget = os.environ.get("AGENT_MAX_TICKS") or os.environ.get("PROBE_TICK_BUDGET") or ""
        self._max_ticks = int(_budget) if _budget else None

        self.step = -1
        self._sim_time = 0.0
        self._frame = -1
        self._decision_i = 0
        self._pending_decision: Optional[int] = None
        self._logged_events: "Counter[Tuple[Any, ...]]" = Counter()
        self._ego: Optional[Dict[str, float]] = None
        self._last_input: Optional[dict] = None
        self._mode = "hold"
        self._plan_world: Optional[np.ndarray] = None
        self._plan_start_world: Optional[np.ndarray] = None
        self._plan_spacing_speed: Optional[float] = None
        self._plan_seg = 0
        # dead_reckon: the pose the plan is tracked from, seeded from the believed pose at the
        # re-plan and carried by speed + compass alone. None whenever `gnss` tracking is in use.
        self._track_pose: Optional[Dict[str, float]] = None
        self._plan_speed: Optional[float] = None
        self._plan_done = False
        self._raw = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}
        self._last_control = {"steer": 0.0, "throttle": 0.0, "brake": 1.0}
        self._advance: Optional[Dict[str, Any]] = None
        self._collisions: List[Dict[str, Any]] = []
        self._collisions_lock = threading.Lock()
        self._collision_sensor = None
        self._stopped_run = 0
        self._scenario = None
        self._route: Optional[np.ndarray] = None
        self._route_options: List[str] = []
        self._route_cum: Optional[np.ndarray] = None
        self._route_idx, self._route_s, self._route_lat = 0, 0.0, 0.0
        self._truth_route: Optional[np.ndarray] = None
        self._truth_route_cum: Optional[np.ndarray] = None
        self._lat_ref, self._lon_ref = 0.0, 0.0
        self._last_t: Optional[float] = None
        if getattr(self, "_dense_world_plan", None) is not None:
            self._build_route()

        self._cmd_log = open(self._out / "commands.jsonl", "a")
        self._traj_log = open(self._out / "trajectory.jsonl", "a") if self._record_traj else None
        self._decisions_jsonl = open(self._out / "decisions.jsonl", "a")
        self._decisions_txt = open(self._out / "decisions.txt", "a")
        # Analysis only, both access levels: never read back into a reply (see _record_score_events).
        self._score_log = open(self._out / "score_events.jsonl", "a")
        host = os.environ.get("PROBE_HOST", str(cfg["host"]))
        port = int(os.environ.get("PROBE_PORT", cfg["port"]))
        self._server = CommandServer(host, port)
        if self._extras or self._info_extras:
            # One row per plan: the predicted poses, to be scored against trajectory.jsonl offline.
            self._pred_log = open(self._out / "predictions.jsonl", "a")
        # The camera model a script needs to turn pixels into metres. The agent's own declared rig, so
        # Bench2Drive-eligible on every track; it sits in frames/, the one place a driver may read.
        (self._out / "frames").mkdir(parents=True, exist_ok=True)
        self._camera_model_path = (self._out / "frames" / "cameras.json").resolve()
        self._camera_model_path.write_text(json.dumps(camera_model(
            self._cameras, self._percept_scale, self._gt_dense_scale if self._want_gt_dense else 0.0,
            self._full_res_frames), indent=1))
        print(f"[PROBE] session ready (access={self._access}): the sim pauses on the first tick until a "
              "command arrives", flush=True)

    @staticmethod
    def _motion_model(cfg: Dict[str, Any]) -> MotionModel:
        pid_cfg = cfg["pid"]
        name = ("plus" if list(pid_cfg["avoid_speed_band"] or []) and float(pid_cfg["launch_throttle"]) >= 0.99
                and abs(float(pid_cfg["speed_scale"]) - 0.5) < 1e-6
                else "lead" if str(pid_cfg["long_mode"]).lower() == "lead"
                else "pid100" if float(pid_cfg["max_throttle"]) >= 0.99
                else "boost" if float(pid_cfg["launch_throttle"]) >= 0.99 else "pid075")
        table = Path(cfg["privileged_extras"]["controller_model"])
        if not table.is_absolute():
            table = Path(__file__).resolve().parents[1] / table
        return MotionModel.load(table, name, float(pid_cfg["brake_speed"]), float(pid_cfg["brake_ratio"]),
                                cruise_target=PIDController(pid_cfg).cruise_target)

    def sensors(self) -> list:
        specs = [
            {"type": "sensor.camera.rgb", "id": c["id"], "x": c["x"], "y": c["y"], "z": c["z"],
             "roll": c["roll"], "pitch": c["pitch"], "yaw": c["yaw"],
             "width": c["width"], "height": c["height"], "fov": c["fov"]}
            for c in self._cameras
        ]
        specs += [
            {"type": "sensor.other.imu", "id": "IMU", "x": 0.0, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": 0.05},
            {"type": "sensor.other.gnss", "id": "GPS", "x": 0.0, "y": 0.0, "z": 0.0,
             "roll": 0.0, "pitch": 0.0, "yaw": 0.0, "sensor_tick": 0.01},
            {"type": "sensor.speedometer", "id": "SPEED", "reading_frequency": 20},
        ]
        specs += [dict(s) for s in self._lidar_rig]
        return specs

    def set_global_plan(self, global_plan_gps, global_plan_world_coord) -> None:
        # Both evaluators call this BEFORE setup (the access level is not known yet), so the
        # route is built by whichever of the two runs last.
        super().set_global_plan(global_plan_gps, global_plan_world_coord)
        self._dense_world_plan = global_plan_world_coord
        if hasattr(self, "_access"):
            self._build_route()

    def _build_route(self) -> None:
        pts: List[Tuple[float, float]] = []
        opts: List[str] = []
        if self._sensors_only:
            # Only what a SENSORS-track agent is given: the base class's downsampled GPS plan --
            # a point at most every `sample_factor` metres, which is the benchmark's own choice
            # (Bench2Drive 50 m, Fail2Drive 200 m). The
            # town geo reference comes from its first point, which the leaderboard provides in both
            # GPS and world form; the route is then projected through the SAME conversion as the
            # ego's GNSS so both live in one frame.
            first_loc = self._global_plan_world_coord[0][0].location
            first_gps = self._global_plan[0][0]
            self._lat_ref, self._lon_ref = geo.solve_geo_reference(first_loc.x, first_loc.y, first_gps["lat"], first_gps["lon"])
            source = [(geo.gps_to_world(g["lat"], g["lon"], self._lat_ref, self._lon_ref), o) for g, o in self._global_plan]
        else:
            # Privileged: the DENSE world-coordinate route, identical on both benchmarks (only the
            # base class's own copy is downsampled).
            source = [((float(t.location.x), float(t.location.y)), o) for t, o in self._dense_world_plan]
        for p, option in source:
            if pts and math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) < 0.05:
                continue
            pts.append((float(p[0]), float(p[1])))
            opts.append(getattr(option, "name", str(option)))
        if len(pts) >= 2:
            self._route = np.asarray(pts, dtype=np.float64)
            self._route_options = opts
            self._route_cum = geo.cumulative_arclength(self._route)
            if self._tfv6_cruise_addr:
                self._tfv6_route_planner = tfv6_control.LeadRoutePlanner(self._route, self._route_options)

    def set_scenario(self, scenario) -> None:
        """Called by the patched evaluator before the first tick: enables the live score."""
        self._scenario = scenario

    def destroy(self, results=None) -> None:
        # Guarded: may run on a partially constructed agent if setup failed.
        server = getattr(self, "_server", None)
        if getattr(self, "_advance", None) is not None and server is not None:
            self._finish_advance("route_end")
        try:
            if getattr(self, "_score_log", None) is not None:
                self._record_score_events()  # events the criteria added while terminating
        except Exception as e:
            print(f"[PROBE] could not record final score events: {e!r}", flush=True)
        try:
            done = {"t_wall": time.time(), "status": self._status() if getattr(self, "_ego", None) else None,
                    "record": results.to_json() if hasattr(results, "to_json") else None}
            (self._out / "probe_done.json").write_text(json.dumps(done, indent=2, default=str))
        except Exception as e:  # never mask the evaluator's own teardown
            print(f"[PROBE] could not write probe_done.json: {e!r}", flush=True)
        sensor = getattr(self, "_collision_sensor", None)
        if sensor is not None and sensor.is_alive:  # the evaluator's cleanup may have destroyed it already
            try:
                sensor.stop()
                sensor.destroy()
            except RuntimeError:
                pass
            self._collision_sensor = None
        for attr in ("_dense_rig", "_truth_rig"):
            rig = getattr(self, attr, None)
            if rig is not None:
                rig.destroy()
                setattr(self, attr, None)
        mb = getattr(self, "_map_builder", None)
        if mb is not None:
            try:
                mb.log_zones()
            except Exception:
                pass
            if getattr(mb, "_pool", None) is not None:
                mb._pool.shutdown(wait=False, cancel_futures=True)
        for f in (getattr(self, "_cmd_log", None), getattr(self, "_traj_log", None), getattr(self, "_decisions_jsonl", None),
                  getattr(self, "_decisions_txt", None), getattr(self, "_score_log", None),
                  getattr(self, "_pred_log", None), getattr(self, "_truth_traj", None)):
            if f is not None:
                f.close()
        if server is not None:
            server.close()

    # ------------------------------------------------------------------ per tick
    def run_step(self, input_data: dict, timestamp) -> "carla.VehicleControl":
        self.step += 1
        self._sim_time = float(timestamp)
        self._last_input = input_data
        self._frame = int(input_data["SPEED"][0])  # the CARLA frame this tick's sensor data belongs to
        speed = float(input_data["SPEED"][1]["speed"])
        if not math.isfinite(speed):
            speed = float(self._ego["speed"]) if self._ego is not None else 0.0
        self._record_score_events()
        if self._sensors_only:
            self._ego = self._estimate_pose(input_data, speed)
        else:
            # getattr, not attribute access: Bench2Drive's base class resolves hero_actor in
            # __init__ so it always exists, Fail2Drive's never sets it at all.
            if getattr(self, "hero_actor", None) is None:
                self.get_hero()
            tf = self.hero_actor.get_transform()
            self._ego = {"x": float(tf.location.x), "y": float(tf.location.y), "yaw": float(tf.rotation.yaw), "speed": speed}
            self._ensure_collision_sensor()
            self._check_ego_body()
        if self._want_gt_dense and self._dense_rig is None:
            self._start_dense_rig()
        self._advance_track_pose(speed)
        dt = 0.0 if self._last_t is None else self._sim_time - self._last_t
        if self._lidar_buf is not None:
            self._lidar_buf.update(input_data, speed, self._ego["yaw"], dt)
        if self._map_builder is not None:
            self._map_builder.tick(speed, self._ego["yaw"], dt)
            if self._lidar is not None:            # every tick: the model sees 5 consecutive ones
                self._lidar.push(self.step, input_data, self._map_builder.odo.pose)
            if self._stop is not None:
                self._stop.tick(speed, dt)
        self._last_t = self._sim_time
        self._update_route_progress()
        self._stopped_run = self._stopped_run + 1 if speed < self._stopped_speed else 0

        if self._advance is not None:
            self._advance["ticks"] += 1
            reason = self._advance_reason()
            if reason is not None:
                self._finish_advance(reason)
            elif self._map_builder is not None and self._map_builder.every and self._advance["kind"] not in ("tfv6", "tfv6_wait"):
                new = self._map_builder.poll()
                # a timed start looks twice as often, and at every result whether the way is still clear
                if self._advance["ticks"] % max(1, self._map_builder.every // (2 if self._start else 1)) == 0:
                    self._map_builder.burst(self._tfv6_jpeg(), self.step, self._sim_time, **self._lidar_look())
                    new = True
                if self._start is not None:
                    self._watch_start(new)

        # Paused: serve commands until one advances time. THIS is the daemon.
        if self._advance is None and self._traj_log is not None:
            self._traj_log.flush()
        while self._advance is None:
            cmd = self._server.recv()
            try:
                reply = self._dispatch(cmd)
            except _ShutdownRequested:
                self._log_decision(cmd, {"reason": "shutdown"})
                self._log({**cmd, "advancing": False, "ok": True})
                raise RuntimeError("probe shutdown requested by client (route scored as an agent failure)")
            except Exception:
                reply = {"ok": False, "error": traceback.format_exc(limit=5)}
            try:
                if cmd.get("cmd") in _DRIVING_COMMANDS and (reply is None or reply.get("ok")):
                    self._log_decision(cmd, None if reply is None else reply.get("result", {"mode": self._mode}))
                self._log({**cmd, "advancing": reply is None, "ok": None if reply is None else bool(reply.get("ok"))})
                if reply is not None:
                    try:
                        reply.setdefault("status", self._status())
                    except Exception as exc:
                        reply.setdefault("status_error", repr(exc)[:200])
                    self._server.send(reply)
            except Exception:
                self._advance = None
                err_reply = {"ok": False, "error": traceback.format_exc(limit=5)}
                try:
                    self._server.send(err_reply)
                except Exception as exc:
                    print(f"[PROBE] failed to send reply: {exc!r}", flush=True)

        control = self._compute_control()
        self._last_control = {"steer": _r(control.steer, 3), "throttle": _r(control.throttle, 3), "brake": _r(control.brake, 3)}
        self._record_tick()
        return control

    def _estimate_pose(self, input_data: dict, speed: float) -> Dict[str, float]:
        """Ego pose from GNSS + IMU compass only (sensors access), in the CARLA world frame."""
        lat, lon = float(input_data["GPS"][1][0]), float(input_data["GPS"][1][1])
        meas: Optional[Tuple[float, float]] = None
        if math.isfinite(lat) and math.isfinite(lon) and abs(lat) < 89.9:
            cand = geo.gps_to_world(lat, lon, self._lat_ref, self._lon_ref)
            if math.isfinite(cand[0]) and math.isfinite(cand[1]):
                meas = cand
        compass = float(input_data["IMU"][1][-1])
        prev = self._ego
        yaw = (prev["yaw"] if (not math.isfinite(compass) and prev)
               else geo.compass_to_yaw_deg(0.0 if not math.isfinite(compass) else compass))
        dt = 0.0 if self._last_t is None else self._sim_time - self._last_t
        if self._gnss_filter in ("dr_offset", "dr_trend"):
            x, y = self._dr_anchor_estimate(meas, speed, yaw, dt)
        elif meas is None:
            if prev is not None:
                r = math.radians(yaw)
                x = prev["x"] + speed * dt * math.cos(r)
                y = prev["y"] + speed * dt * math.sin(r)
            else:
                x, y = 0.0, 0.0
        else:
            x, y = geo.predict_blend(None if prev is None else (prev["x"], prev["y"]),
                                     speed, yaw, dt, meas, self._gnss_gain)
        return {"x": x, "y": y, "yaw": yaw, "speed": speed}

    def _dr_anchor_estimate(self, meas: Optional[Tuple[float, float]], speed: float, yaw: float,
                            dt: float) -> Tuple[float, float]:
        """Dead-reckon the path, and use GNSS only for the one thing dead reckoning cannot supply.

        The leaderboard adds noise to the GNSS but not to the compass or the speedometer, so
        integrating those two reproduces the true path's SHAPE essentially exactly. All GNSS has to
        supply is where that shape sits -- two numbers for the whole run, not two numbers every
        tick. Fitting that offset over a window therefore drives the position error down as
        1/sqrt(N), instead of the complementary filter's sqrt(gain/(2-gain)) floor: at 20 Hz a 5 s
        window is 100 samples, so ~0.56 m per-sample noise becomes ~6 cm.

        Dead reckoning is not drift-free, though, which is what the two modes differ over. The
        speedometer reports the FORWARD component of the velocity, so along-track integration is
        exact; what it cannot see is the sideways component, and in a turn with a slip angle the
        dead-reckoned path slides laterally at v*sin(beta).

          dr_offset  fit a constant over the window. Cheapest, lowest noise (sigma/sqrt(N)) -- but a
                     steady drift is only ever half-corrected, leaving a lag of about rate*window/2.
          dr_trend   fit a line and read it at the current sample, so a steady drift is removed
                     rather than lagged. The endpoint of a line fit costs 2x the noise of its mean,
                     which a longer window pays back.
        """
        if self._dr_xy is None:
            self._dr_xy = (0.0, 0.0)
        else:
            r = math.radians(yaw)
            self._dr_xy = (self._dr_xy[0] + speed * dt * math.cos(r),
                           self._dr_xy[1] + speed * dt * math.sin(r))
        if meas is not None:
            self._gnss_window.append((meas[0] - self._dr_xy[0], meas[1] - self._dr_xy[1]))
        if not self._gnss_window:
            return self._dr_xy
        res = np.asarray(self._gnss_window, dtype=np.float64)   # (n, 2) GNSS minus dead reckoning
        n = len(res)
        if self._gnss_filter == "dr_trend" and n >= 4:
            tc = np.arange(n, dtype=np.float64)
            tc -= tc.mean()
            off = res.mean(axis=0) + (tc @ res) / float(tc @ tc) * tc[-1]
        else:
            off = res.mean(axis=0)
        return self._dr_xy[0] + float(off[0]), self._dr_xy[1] + float(off[1])

    def _advance_track_pose(self, speed: float) -> None:
        """Carry the plan-tracking pose forward by one tick (``plan_tracking: dead_reckon``).

        Tracking a plan means converting the driver's ego-frame waypoints to world with the pose
        believed when the plan was issued, then back to the ego frame with the pose believed now.
        Under `gnss` both poses are GNSS-blended estimates, so the estimator's wander between those
        two instants lands in the controller as tracked lateral error -- and because the loop closes
        on the estimate, the car steers that wander into the road. Dead reckoning carries the anchor
        forward with the speedometer and the compass instead, neither of which the leaderboard adds
        noise to, so nothing GNSS-borne reaches the controller within a plan. GNSS still fixes the
        anchor at every re-plan, so this cannot drift: it is strictly less information, not more.
        """
        if self._track_pose is None or self._ego is None:
            return
        dt = 0.0 if self._last_t is None else self._sim_time - self._last_t
        yaw = math.radians(self._ego["yaw"])
        self._track_pose = {"x": self._track_pose["x"] + speed * dt * math.cos(yaw),
                            "y": self._track_pose["y"] + speed * dt * math.sin(yaw),
                            "yaw": self._ego["yaw"]}

    # ------------------------------------------------------------------ advancing
    def _validate_percept_args(self, cmd: Dict[str, Any], check_waypoints: bool = True) -> None:
        """Validate percept arguments upfront before starting an advance or mutating state."""
        ids = [c["id"] for c in self._cameras]
        if "cams" in cmd and cmd["cams"] is not None:
            cams = cmd["cams"]
            if isinstance(cams, str):
                cams = [cams]
            else:
                assert isinstance(cams, (list, tuple)), "cams must be a camera id or list of camera ids"
                cams = list(cams)
            for cam in cams:
                assert isinstance(cam, str) and cam in ids, f"unknown camera {cam!r} (have {ids})"
        if "k" in cmd and cmd["k"] is not None:
            k = int(cmd["k"])
            assert k >= 0, "percept: k must be >= 0"
        if cmd.get("points") is not None:
            pts = np.asarray(cmd["points"], dtype=np.float64)
            if pts.size:
                assert pts.ndim == 2 and pts.shape[1] == 2 and np.all(np.isfinite(pts)), \
                    "points must be finite [[fwd,left], ...]"
        if check_waypoints and cmd.get("waypoints") is not None:
            wps = np.asarray(cmd["waypoints"], dtype=np.float64)
            if wps.size:
                assert wps.ndim == 2 and wps.shape[1] == 2 and np.all(np.isfinite(wps)), \
                    "waypoints must be finite [[fwd,left], ...]"

    def _start_advance(self, kind: str, cmd: Dict[str, Any], **extra: Any) -> None:
        with self._coll_lock():
            coll0 = len(self._collisions)
        self._archive_map()
        self._advance = {
            "kind": kind,
            "ticks": 0,
            "coll0": coll0,
            "inf0": Counter(_event_key(ev) for ev in self._infraction_events()),
            "stop_on_collision": bool(cmd.get("stop_on_collision", False)),
            # percept.on_advance decides the default; percept=true/false on the command overrides.
            "percept": dict(cmd) if cmd.get("percept", self._percept_on_advance) else None,
            "notices": self._next_notices,
            **extra,
        }
        self._next_notices = []

    def _advance_reason(self) -> Optional[str]:
        a = self._advance
        assert a is not None
        with self._coll_lock():
            n_coll = len(self._collisions)
        if a["stop_on_collision"] and n_coll > a["coll0"]:
            return "collision"
        start = getattr(self, "_start", None)
        stop = getattr(self, "_stop", None)
        if start is not None and start["aborted"] and self._ego["speed"] < self._stopped_speed:
            return "aborted"
        if ((a.get("to_stop") or a.get("event") == "plan_done") and stop is not None and stop.braking
                and self._stopped_run >= self._stop_wait):
            return "stopped_at"
        if start is not None and stop is None and self._mode == "plan" and self._plan_done and self._ego["speed"] > 1.0:
            return "plan_end"                              # out of the crossing and rolling: the next plan comes before it brakes in the lane
        if a["kind"] == "ticks":
            if (a["ticks"] >= a["n"] and a.get("to_stop") and stop is not None and self._mode == "plan"
                    and (stop.braking or stop.remaining_m < NEARLY_M) and a["ticks"] < a["n"] + NEARLY_TICKS):
                # a step or two before the stop point: it stops there first, as a car that still rolls can do nothing else next
                return "stopped_at" if stop.braking and self._stopped_run >= self._stop_stand else None
            return "ticks" if a["ticks"] >= a["n"] else None
        if a["kind"] == "tfv6":
            return self._tfv6_step_reason(a)
        if a["kind"] == "tfv6_wait":
            return self._tfv6_wait_reason(a)
        if a["kind"] == "frame":
            return "frame" if self.step >= a["target"] else None
        if a.get("max_ticks") and a["ticks"] >= a["max_ticks"]:
            return "max_ticks"
        event = a["event"]
        if event == "collision" and n_coll > a["coll0"]:
            return "collision"
        if event == "stopped" and self._stopped_run >= self._stopped_min_ticks:
            return "stopped"
        if event == "infraction" and len(self._infraction_events()) > sum(a["inf0"].values()):
            return "infraction"
        if event == "plan_done" and (self._mode != "plan" or self._plan_done):
            return "plan_done"
        return None

    def _finish_advance(self, reason: str) -> None:
        a = self._advance
        assert a is not None
        try:
            result: Dict[str, Any] = {"reason": reason, "ticks_advanced": a["ticks"]}
            was_cruise = a["kind"] in ("tfv6", "tfv6_wait")
            if was_cruise and self._tfv6_state is not None:
                st = self._tfv6_state
                result["tfv6_cruise"] = {
                    "replan_calls": st["replan_calls"],
                    "min_speed_mps": _r(st["min_speed"], 2),
                    "max_speed_mps": _r(st["max_speed"], 2),
                    "last_target_speed_mps": _r(st["last_target_speed"], 2),
                    "last_brake_prob": _r(st["last_brake_prob"], 3),
                    "max_speed_std_mps": _r(st["max_speed_std"], 2),
                    "max_route_spread_m": _r(st["max_route_spread"], 2),
                    "trigger": st.get("trigger"),
                    "trigger_detail": st.get("trigger_detail", ""),
                    "decision_calls": st.get("decision_calls", 0),
                    "decision_cautious_hits": st.get("decision_cautious_hits", 0),
                    "decision_suppressed_uncertain": st.get("decision_suppressed_uncertain", 0),
                    "ttc_brake_ticks": st.get("ttc_brake_ticks", 0),
                    "curvature_cap_ticks": st.get("curvature_cap_ticks", 0),
                    "bev_offroad_m": st.get("bev_offroad_m"),
                    "planned_turn_deg": st.get("planned_turn_deg"),
                    "rear_closing": st.get("rear_closing"),
                    "cruise_stall_ticks": st.get("cruise_stall_ticks", 0),
                    "planned_waypoints_ego": (
                        [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in getattr(self, "_tfv6_ego_wps", None)]
                        if getattr(self, "_tfv6_ego_wps", None) is not None and len(getattr(self, "_tfv6_ego_wps", None)) >= 2
                        else []
                    ),
                    "ego_half_width_m": round(float(self._ego_body["half_width_m"]), 3),
                }
                self._tfv6_state = None
                self._mode = "hold"
            if was_cruise and self._map_builder is not None and a["ticks"] > 20:
                self._map_builder.reset_after_cruise()
            if a.get("notices"):
                result["notices"] = a["notices"]
            if self._start is not None and self._start["aborted"]:
                result["aborted"] = self._start["aborted"]
            if reason == "plan_end":
                result["what_now"] = "the crossing is driven and the car still rolls: give the next plan along this lane now, at the speed of its traffic. Without one it brakes, and the cars behind drive into it"
            if not self._sensors_only:
                score = self._live_score(detail=True)
                with self._coll_lock():
                    result["collisions_during"] = list(self._collisions[a["coll0"]:])
                result["new_infractions"] = _new_events(score["events"] if score else [], a["inf0"])
            reply: Dict[str, Any] = {"ok": True, "result": result}
            try:
                reply["status"] = self._status()
            except Exception as exc:
                reply["status_error"] = repr(exc)[:200]
            # Not on route_end: that call comes from `destroy`, mid-teardown, where a privileged
            # `_observe` would touch hero_actor / the map / level bounding boxes the evaluator may
            # already have torn down -- and the percept would be useless anyway, the route is over.
            if a["percept"] is not None and reason != "route_end":
                # On routine 90s ticks wakeups in exception/decision mode, skip heavy MapBuilder
                # (SAM 3 + Depth Pro 2) so System 2 can verify cameras and immediately re-engage
                # System 1 in < 1 s. Guard wakes always build the full fused draft text map.
                skip_map = (
                    self._map_builder is not None
                    and a["kind"] == "tfv6"
                    and reason == "ticks"
                    and self._tfv6_guard_mode in ("exception", "decision")
                )
                try:
                    reply.update(self._percept(a["percept"], skip_map=skip_map))
                except Exception:
                    reply["percept_error"] = traceback.format_exc(limit=5)
            # Flush trajectory logs BEFORE sending the reply so clients reading trajectory.jsonl
            # immediately upon receiving the reply see every tick of the completed advance.
            if self._traj_log is not None:
                self._traj_log.flush()
            if self._truth_traj is not None:
                self._truth_traj.flush()
            self._server.send(reply)
            if self._pending_decision is not None:
                self._write_decision_result(self._pending_decision, {"reason": reason, "ticks_advanced": a["ticks"]})
                self._pending_decision = None
            self._log({"event": "advance_done", "reason": reason, "ticks": a["ticks"]})
            if reason == "aborted":
                self._start = None
                self._stop = None
                self._plan_world = None
                self._mode = "hold"
        finally:
            self._advance = None

    # ------------------------------------------------------------------ dispatch
    def _denied(self, name: str, cmd: Dict[str, Any]) -> Optional[str]:
        """What a sensors-only session may not request. Checked BEFORE a command changes any state."""
        if not self._sensors_only:
            return None
        if name == "get_score":
            return "get_score"
        if name == "plan_check" and not self._info_extras:
            return "plan_check"
        if cmd.get("stop_on_collision"):
            return "stop_on_collision"
        if name == "run_until_event" and cmd.get("event") in _PRIVILEGED_EVENTS:
            return f"event={cmd['event']}"
        return None

    def _dispatch(self, cmd: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Execute one command. Returns the reply, or None when the reply is deferred to the tick
        where the sim pauses again (time-advancing commands)."""
        name = str(cmd["cmd"])
        denied = self._denied(name, cmd)
        if denied is not None:
            return {"ok": False, "error": f"{denied} needs privileged access; this session is access={self._access}"}
        if name in _DRIVING_COMMANDS and self._require_why and not str(cmd.get("why") or "").strip():
            return {"ok": False, "error": f'{name} needs why="...": what you observed and why this command follows '
                                          "from it (every driving command is logged with its justification)"}
        if self._map_builder is not None and name in _MOVING_COMMANDS and not (name == "hold" and not cmd.get("ticks")):
            refused = self._check_map(name, cmd.get("map"), checked=cmd.get("checked"))     # with the gate off, only to archive a good one
            if refused is not None and self._map_gate:
                return {"ok": False, "error": refused}
        if name == "status":
            return {"ok": True}
        if name == "help":
            return {"ok": True, "access": self._access, "commands": {**HELP, **(_MAP_HELP if self._map_builder else {}),
                                                                     **(_STOP_HELP if self._stop_at_on() else {}),
                                                                     **(_CROSSING_HELP if self._launch is not None else {})},
                    "privileged_only": "items marked * and the stop_on_collision flag",
                    "advance_events": [e for e in _ADVANCE_EVENTS if not (self._sensors_only and e in _PRIVILEGED_EVENTS)]}
        if name == "tick":
            n = int(cmd["n"])
            assert n >= 1, "tick: n must be >= 1"
            assert not (cmd.get("stop_on_collision") and not self._want_collision_sensor), \
                "collision_sensor is off in config"
            if cmd.get("percept", self._percept_on_advance):
                self._validate_percept_args(cmd)
            self._start_advance("ticks", cmd, n=n)
            return None
        if name == "run_until_frame":
            target = int(cmd["frame"])
            if self.step >= target:
                return {"ok": True, "result": {"reason": "already_at_frame"}}
            assert not (cmd.get("stop_on_collision") and not self._want_collision_sensor), \
                "collision_sensor is off in config"
            if cmd.get("percept", self._percept_on_advance):
                self._validate_percept_args(cmd)
            self._start_advance("frame", cmd, target=target)
            return None
        if name == "run_until_event":
            event = str(cmd["event"])
            assert event in _ADVANCE_EVENTS, f"event must be one of {_ADVANCE_EVENTS}"
            assert not ((event == "collision" or cmd.get("stop_on_collision")) and not self._want_collision_sensor), \
                "collision_sensor is off in config"
            raw_max = cmd.get("max_ticks")
            max_ticks = None
            if raw_max is not None:
                max_ticks = int(raw_max)
                assert max_ticks >= 1, "run_until_event: max_ticks must be >= 1"
            if cmd.get("percept", self._percept_on_advance):
                self._validate_percept_args(cmd)
            self._start_advance("event", cmd, event=event, max_ticks=max_ticks)
            return None
        if name == "get_state":
            return {"ok": True, "state": self._sensor_state() if self._sensors_only else self._extract_state()}
        if name == "get_score":
            return {"ok": True, "score": self._live_score(detail=True)}
        if name == "percept":
            self._validate_percept_args(cmd)
            return {"ok": True, **self._percept(cmd)}
        if name == "crossing":
            try:
                return {"ok": True, "crossing": self._crossing(cmd)}
            except ValueError as err:
                return {"ok": False, "error": f"crossing: {err}"}
        if name == "clearance":
            return {"ok": True, "clearance": self._clearance(cmd)}
        if name in ("predict", "plan_check"):
            if not (self._extras or self._info_extras) or self._motion is None:
                return {"ok": False, "error": f"{name} needs privileged_extras or info_extras (this session runs without them)"}
            return {"ok": True, name: self._predict(cmd, check=(name == "plan_check"))}
        if name == "render_bev":
            return {"ok": True, "file": self._render_bev()}
        if name == "dump_frame":
            return {"ok": True, "dump": self._dump_frame()}
        if name == "apply_plan":
            if "waypoints" not in cmd:
                for alias in ("points", "path"):
                    if alias in cmd:
                        return {"ok": False, "error": f"apply_plan: unknown argument {alias!r}; use 'waypoints'"}
            if "target_speed" not in cmd:
                for alias in ("speed", "target_speed_mps", "speed_mps", "v", "v_target"):
                    if alias in cmd:
                        return {"ok": False, "error": f"apply_plan: unknown argument {alias!r}; use 'target_speed' (m/s)"}
            wps = np.asarray(cmd["waypoints"], dtype=np.float64)
            assert wps.ndim == 2 and wps.shape[1] == 2 and len(wps) >= 2, "waypoints must be [[fwd,left], ...] with >= 2 points"
            assert np.all(np.isfinite(wps)), "apply_plan: waypoints must be finite"
            ticks = int(cmd["ticks"])
            assert ticks >= 1, "apply_plan: ticks must be >= 1"
            assert not (cmd.get("stop_on_collision") and not self._want_collision_sensor), \
                "collision_sensor is off in config"
            ts = cmd.get("target_speed")
            plan_speed = None if ts is None else float(ts)
            if plan_speed is not None:
                assert math.isfinite(plan_speed), "apply_plan: target_speed must be finite"
            if cmd.get("percept", self._percept_on_advance):
                self._validate_percept_args(cmd, check_waypoints=False)
            e = self._ego
            assert e is not None
            stop = None
            if cmd.get("stop_at") is not None:
                try:
                    stop, wps = self._stop_point(cmd["stop_at"], wps, cmd.get("target_speed"))
                except ValueError as err:
                    return {"ok": False, "error": f"stop_at: {err}"}
            start = None
            if cmd.get("start_in") is not None:
                try:
                    start = self._timed_start(cmd)
                except ValueError as err:
                    return {"ok": False, "error": f"start_in: {err}"}
            if stop is None and start is None:
                ticks = self._clamp_apply_plan_ticks(wps, plan_speed, ticks)
            pred = None
            if self._pred_log is not None and self._motion is not None:
                pred = self._motion.predict(wps, e["speed"], plan_speed, self._plan_interval_s, ticks)
            plan_world = geo.ego_to_world((e["x"], e["y"]), e["yaw"], wps)
            spacing = float(np.linalg.norm(np.diff(wps, axis=0), axis=1).sum())
            spacing_speed = spacing / (self._plan_interval_s * (len(wps) - 1))
            # All validation succeeded: commit state mutations atomically.
            self._plan_world = plan_world
            self._plan_start_world = np.array([[e["x"], e["y"]]], dtype=np.float64)
            self._plan_spacing_speed = spacing_speed
            self._plan_seg = 0
            self._track_pose = {"x": e["x"], "y": e["y"], "yaw": e["yaw"]} if self._dead_reckon_plan else None
            self._plan_speed = plan_speed
            if self._plan_speed is not None:
                clamped_ts = min(max(self._plan_speed, 0.0), self.pid.max_speed)
                eff = float(self.pid.cruise_target(clamped_ts))
                if abs(eff - clamped_ts) > 0.05:
                    self._next_notices.append(
                        f"target_speed {self._plan_speed:g} m/s is inside the band where the automatic gearbox hunts "
                        f"(pid.avoid_speed_band); the controller cruises at {eff:.2f} m/s instead")
            if pred is not None and self._pred_log is not None:
                self._pred_log.write(json.dumps({"step": self.step, "decision": self._decision_i + 1, "ticks": ticks,
                                                 "ego_world": [e["x"], e["y"], e["yaw"]], "poses": pred["poses"]}) + "\n")
                self._pred_log.flush()
            if self._tfv6_ctrl is not None:
                self._tfv6_ctrl.reset_lateral()
            self._plan_done = False
            self._tfv6_state = None
            self._mode = "plan"
            self._stop = stop
            if stop is not None and stop.remaining_m < brake_distance(e["speed"]) - 0.3:
                self._next_notices.append(
                    f"stop_at={stop.label}: too late to stop there from {e['speed']:.1f} m/s. Braking at once, the car comes to "
                    f"rest about {brake_distance(e['speed']) - stop.remaining_m:.1f} m past the point")
            self._start = start
            self._start_advance("ticks", cmd, n=ticks + (start["wait"] if start else 0), to_stop=stop is not None)
            return None
        if name in ("tfv6_cruise", "flexfuser_cruise"):
            if not self._cruise_enabled():
                return {"ok": False, "error": f"{name} is not enabled in this session (requires --guarded-cruise with --config bev, map, or map-lidar)"}
            is_exc = self._tfv6_guard_mode in ("exception", "decision")
            default_ticks = 1800 if is_exc else 200
            max_cap = 2400 if is_exc else 1200
            max_ticks = max(1, min(max_cap, int(cmd.get("max_ticks", default_ticks))))
            if cmd.get("max_speed") is None:
                max_speed = None if is_exc else 10.0
            else:
                max_speed = max(0.0, float(cmd["max_speed"]))
            if cmd.get("percept", self._percept_on_advance):
                self._validate_percept_args(cmd)
            pure_cruise = bool(cmd.get("pure", False))
            gcfg = dict(tfv6_guard.GUARD_MODES.get(self._tfv6_guard_mode, tfv6_guard.DEFAULT_GUARD_CFG))
            if not pure_cruise:
                gcfg.update(self._cruise_guard_overrides())
            else:
                gcfg.update(
                    wake_on_signal=False, wake_on_maneuver=False, wake_on_hazard=False, wake_on_emergency=False,
                    max_speed_std=999.0, max_route_spread=999.0, hard_route_spread=0.0,
                    stall_ticks=0, stall_ticks_red=0, off_route_lat_m=0.0, bev_offroad_m=0.0,
                    ttc_brake_s=0.0, curvature_max_lat_accel=0.0, cautious_speed_cap_enabled=False,
                    decision_every_ticks=0, vet_uncertainty=False,
                )
            for k in ("wake_on_signal", "wake_on_maneuver", "wake_on_hazard", "wake_on_emergency", "vet_uncertainty"):
                if k in cmd and cmd[k] is not None:
                    gcfg[k] = bool(cmd[k])
            for k in ("signal_dist_m", "maneuver_dist_m", "hazard_dist_m", "emergency_dist_m", "max_speed_std", "max_route_spread", "cautious_speed_mps"):
                if k in cmd and cmd[k] is not None:
                    gcfg[k] = float(cmd[k])
            for k in ("stall_ticks", "stall_ticks_red", "decision_every_ticks", "cautious_hold_ticks"):
                if k in cmd and cmd[k] is not None:
                    gcfg[k] = max(0, int(cmd[k]))
            spd0 = float((self._ego or {}).get("speed", 0.0))
            default_replan = max(1, int(os.environ.get("TFV6_REPLAN_EVERY", "1")))
            if self._tfv6_ctrl is not None and bool(cmd.get("creeping", False)) and self._tfv6_ctrl.force_move is None:
                self._tfv6_ctrl.force_move = tfv6_control.LeadForceMovePostProcessor()
            state: Dict[str, Any] = {
                "guard_cfg": gcfg,
                "pure": pure_cruise,
                "max_speed_cap": max_speed,
                "replan_every": max(1, int(cmd.get("replan_every", default_replan))),
                "replan_calls": 0,
                "min_speed": spd0,
                "max_speed": spd0,
                "cruise_stall_ticks": max(0, int(cmd.get("init_stall_ticks", 0))),
                "off_route_ticks": 0,
                "bev_offroad_ticks": 0,
                "bev_offroad_detail": "",
                "bev_offroad_m": None,
                "sharp_turn_ticks": 0,
                "sharp_turn_detail": "",
                "planned_turn_deg": None,
                "last_sharp_turn_vet_tick": -10_000,
                "vet_skip_until_tick": max(0, int(cmd.get("vet_cooldown_ticks", 0))),
                "vet_skip_kind": str(cmd.get("vet_cooldown_kind", "")),
                "ttc_consec_ticks": 0,
                "ttc_brake_ticks": 0,
                "ttc_detail": "",
                "curvature_cap_ticks": 0,
                "last_tp_curr": [20.0, 0.0],
                "tp_dist_prev": None,
                "tp_dist_min": None,
                "max_speed_std": 0.0,
                "max_route_spread": 0.0,
                "last_target_speed": 0.0,
                "last_brake_prob": 0.0,
                "trigger": None,
                "trigger_detail": "",
                "cautious_until_tick": 0,
                "last_decision_tick": 0,
                "decision_calls": 0,
                "decision_cautious_hits": 0,
                "decision_suppressed_uncertain": 0,
                "last_nav_cmd": "LANEFOLLOW",
            }
            self._tfv6_replan(state)
            self._tfv6_state = state
            self._stop = self._start = None
            self._mode = "tfv6"
            self._start_advance("tfv6", cmd, max_ticks=max_ticks)
            return None
        if name == "set_control":
            raw: Dict[str, Any] = {k: float(cmd[k]) for k in ("steer", "throttle", "brake")}
            assert all(math.isfinite(v) for v in raw.values()), "set_control: steer/throttle/brake must be finite"
            ticks = int(cmd["ticks"])
            assert ticks >= 1, "set_control: ticks must be >= 1"
            assert not (cmd.get("stop_on_collision") and not self._want_collision_sensor), \
                "collision_sensor is off in config"
            if cmd.get("percept", self._percept_on_advance):
                self._validate_percept_args(cmd)
            if raw["throttle"] < 0:
                self._next_notices.append(
                    "throttle below 0 is applied as 0 (no reverse via negative throttle); "
                    "pass reverse=true with positive throttle to engage reverse gear")
            raw["reverse"] = bool(cmd.get("reverse", False))
            if self._tfv6_ctrl is not None:
                self._tfv6_ctrl.reset_lateral()
            self._raw, self._mode, self._tfv6_state = raw, "raw", None
            self._stop = self._start = None
            self._start_advance("ticks", cmd, n=ticks)
            return None
        if name == "hold":
            raw_ticks = cmd.get("ticks")
            ticks = None
            if raw_ticks is not None:
                ticks = int(raw_ticks)
                assert ticks >= 1, "hold: ticks must be >= 1"
                if self._tok.adaptive_bursts and ticks > tokopt.MAX_HOLD_TICKS and not bool(cmd.get("wake_on_green", False)):
                    self._next_notices.append(
                        f"hold ticks={ticks} capped at {tokopt.MAX_HOLD_TICKS} (5.0 s): re-check the scene rather than holding indefinitely"
                    )
                    ticks = tokopt.MAX_HOLD_TICKS
                assert not (cmd.get("stop_on_collision") and not self._want_collision_sensor), \
                    "collision_sensor is off in config"
                if cmd.get("percept", self._percept_on_advance):
                    self._validate_percept_args(cmd)
            if self._tfv6_ctrl is not None:
                self._tfv6_ctrl.reset_lateral()
            self._mode, self._plan_world, self._plan_speed, self._tfv6_state = "hold", None, None, None
            self._plan_start_world, self._plan_spacing_speed, self._plan_seg = None, None, 0
            self._track_pose = self._stop = self._start = None
            if ticks is not None:
                if bool(cmd.get("wake_on_green", False)):
                    if not self._cruise_enabled():
                        return {"ok": False, "error": "hold(wake_on_green=true) requires --guarded-cruise"}
                    spd0 = float((self._ego or {}).get("speed", 0.0))
                    self._tfv6_state = {
                        "replan_every": max(5, int(cmd.get("poll_every", 20))),
                        "signal_dist_m": float(cmd.get("signal_dist_m", 30.0)),
                        "replan_calls": 0,
                        "min_speed": spd0,
                        "max_speed": spd0,
                        "last_target_speed": 0.0,
                        "last_brake_prob": 1.0,
                        "max_speed_std": 0.0,
                        "max_route_spread": 0.0,
                        "trigger": None,
                        "trigger_detail": "",
                    }
                    self._start_advance("tfv6_wait", cmd, max_ticks=ticks)
                    return None
                self._start_advance("ticks", cmd, n=ticks)
                return None
            return {"ok": True}
        if name == "record":
            on = bool(cmd["on"])
            self._record_every = max(1, int(cmd.get("every", self._record_every or 2))) if on else 0
            return {"ok": True, "camera_every_n_ticks": self._record_every, "camera_id": self._record_cam_id}
        if name == "shutdown":
            self._server.send({"ok": True, "result": {"reason": "shutdown"}, "status": self._status()})
            raise _ShutdownRequested()
        return {"ok": False, "error": f"unknown command {name!r} (try 'help')"}

    def _clamp_apply_plan_ticks(self, wps: np.ndarray, plan_speed: Optional[float], ticks: int) -> int:
        """Hook for benchmark-specific open-loop burst clamping (no-op on CARLA)."""
        return ticks

    def _stop_at_on(self) -> bool:
        return self._map_builder is not None and self._map_builder.zones is not None

    def _stop_point(self, given: Any, wps: np.ndarray, target_speed: Any) -> Tuple[StopPoint, np.ndarray]:
        """(where to stop, the plan lengthened past it) for apply_plan's stop_at. Raises ValueError."""
        if not self._stop_at_on():
            raise ValueError("not available in this session")
        if target_speed is None or not (float(target_speed) >= 0.5):
            raise ValueError("give target_speed, the speed of the approach (at least 0.5 m/s): the braking at the point is automatic. "
                             "To stop right now use hold")
        # The plan as driven from here: past waypoints (behind ego) are skipped as the controller does, and it goes on
        # straight beyond its last point, so that it never runs out before the stop.
        i0 = int(np.argmin(np.linalg.norm(wps, axis=1)))
        while i0 + 1 < len(wps) and wps[i0, 0] <= 0.0:
            i0 += 1
        pts = np.vstack([np.zeros((1, 2)), wps[i0:]])
        pts = pts[np.concatenate([[True], np.linalg.norm(np.diff(pts, axis=0), axis=1) > 1e-3])]
        if len(pts) < 2:
            raise ValueError("the waypoints do not lead anywhere")
        zones = self._map_builder.zones
        zid = str(given).strip().upper()
        if re.fullmatch(r"Z\d+", zid):
            z = zones.get(zid)
            if z is None:
                raise ValueError(f"no stop zone {zid} (known: {[v['id'] for v in zones.view()] or 'none'}). Metres work too: stop_at=12.5 "
                                 "puts your front bumper 12.5 m ahead along the plan")
            if z["state"] == "passed":
                raise ValueError(f"{zid} is behind you ({z['fwd']:.1f} m) and there is no reverse: nothing more to do for it, drive on as traffic allows")
            target, back = np.array([z["fwd"], z["left"]]), zones.aim_m
        else:
            try:
                metres = float(given)
            except (TypeError, ValueError):
                raise ValueError(f"{given!r} is neither a stop zone of the map (Z1) nor a distance in metres") from None
            if not 0.0 < metres <= 80.0:
                raise ValueError(f"{metres:g} m: give the distance ahead of your origin, along the plan, where your front bumper shall be")
            target, back, zid = None, self._ego_body["front_m"], f"{metres:g} m"
        d = (pts[-1] - pts[-2]) / np.linalg.norm(pts[-1] - pts[-2])
        pts = np.vstack([pts, pts[-1] + 60.0 * d])
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        if target is not None:
            t = np.clip(np.einsum("ij,ij->i", target - pts[:-1], np.diff(pts, axis=0)) / seg ** 2, 0.0, 1.0)
            off = np.linalg.norm(pts[:-1] + t[:, None] * np.diff(pts, axis=0) - target, axis=1)
            i = int(np.argmin(off))
            if off[i] > zones.done_m - 0.3:
                raise ValueError(f"{zid} is not on your plan: the waypoints pass {off[i]:.1f} m beside its centre (fwd {target[0]:.1f}, left {target[1]:+.1f}). "
                                 "If it belongs to another lane or road, ignore it; if the plan is off your lane, correct the plan")
            # standing beside the line of the zone costs distance too: stop nearer to level with it
            back = min(back, math.sqrt(max(0.0, (zones.done_m - 0.6) ** 2 - off[i] ** 2)))
            metres = float(cum[i] + t[i] * seg[i])
        # Close points: the controller starts from the nearest one, and with a long last segment that is far
        # behind the car, so that it would aim behind itself.
        return StopPoint(metres - back, zid), np.vstack([wps, wps[-1] + np.arange(2.0, 61.0, 2.0)[:, None] * d])

    # ------------------------------------------------------------------ timed starts into traffic (crossing.py)
    def _crossing_inputs(self, cmd: Dict[str, Any], name: str) -> Tuple[np.ndarray, float, Dict[str, Any], List[int], Dict[int, float]]:
        """(waypoints, target speed, the map, track numbers the driver took off it)."""
        if self._launch is None:
            raise ValueError("not available in this session (it needs tracking)")
        if self._ego["speed"] > 0.3:
            raise ValueError(f"only from standstill, and the car does {self._ego['speed']:.1f} m/s")
        wps = np.asarray(cmd.get("waypoints"), dtype=np.float64)
        if wps.ndim != 2 or wps.shape[1:] != (2,) or len(wps) < 2 or not np.isfinite(wps).all():
            raise ValueError("waypoints must be [[fwd,left], ...] with >= 2 points: the path you want to drive")
        target = float(cmd.get("target_speed") or 0.0)
        if not 1.0 <= target <= 20.0:
            raise ValueError("give target_speed, the speed of the crossing (1 to 20 m/s)")
        if self._map_rows[0] != self.step:
            raise ValueError("percept first: it needs the traffic of this step")
        if self._map_builder.seen_t < self._sim_time - 1e-6:
            raise ValueError("TransFuser did not answer at this look, so road users are missing from its map: hold ticks=4 percept=true and try again")
        found = json.loads((self._out / "frames" / f"frame_{self.step:05d}" / "map.json").read_text())
        drafted, draft = found, found["objects"]
        if cmd.get("map"):
            refused = self._check_map(name, cmd["map"], checked=cmd.get("checked"))
            data = (self._map_accepted or {}).get(".json")
            if name == "crossing":
                self._map_accepted = None                  # nothing moves: nothing to archive
            if refused is not None:
                raise ValueError(refused)
            if data is None:
                raise ValueError("it reads the .json that save() of lib/textmap.py writes beside your .txt, and there is none: correct the map with textmap and save() it")
            try:
                found = json.loads(data)
            except ValueError as e:
                raise ValueError(f"refined map .json is not valid JSON: {e}") from None
            if not isinstance(found, dict) or found.get("step") != self.step:
                raise ValueError(f"refined map .json does not match step {self.step}: re-save with textmap.save()")
            if self._map_builder.zones is not None:
                found["stop_zones"] = drafted.get("stop_zones") or []
        kept = {(o.get("track") or {}).get("n") for o in found["objects"]}
        dropped = [o["track"]["n"] for o in draft if o.get("track") and o["track"]["n"] not in kept]
        still = {r["n"] for r in found.get("remembered") or []}
        gone = {r["n"]: self._map_builder.seen_t for r in drafted.get("remembered") or [] if r["n"] not in still}
        return wps, target, found, dropped, gone

    def _crossing(self, cmd: Dict[str, Any]) -> List[str]:
        wps, target, found, dropped, gone = self._crossing_inputs(cmd, "crossing")
        b = self._map_builder
        others = b.others(found["objects"], [*dropped, *gone])
        holds = [f"your map shows a {d['state'].upper()} light. If it is for your lane, do not go, whatever the times below say."
                 for d in found.get("lights") or [] if str(d["state"]).lower() in ("red", "yellow", "amber")][:1]
        holds += [f"{z['id']} is NOT DONE: stop there first (stop_at={z['id']}), then ask again from there."
                  for z in (found.get("stop_zones") or [])
                  if z["state"] == "owed" and z["fwd"] > 0.0 and not (z.get("off_route_m") or 0.0) > 4.0][:1]
        advice = xing.advise(wps, target, others, self._ego_body,
                             lambda w, v: xing.own_motion(w, 0.0, v, self._pid_cfg, self._launch, self._plan_interval_s))
        moving = sorted((o for o in advice["asked"]["check"].others if o.speed > 3.0 and o.source != "unseen"), key=lambda o: math.hypot(o.x, o.y))
        rows = xing.describe(advice, {o.id: b.headways(o) for o in moving}, holds, self._where_it_ends(wps))
        short = lambda o: o and {"waypoints": np.round(o["waypoints"], 2).tolist(), "target": o["target"], "windows": o["found"]["windows"],
                                 "best": o["found"]["best"] and {k: o["found"]["best"][k] for k in ("wait", "m", "worst_m")}, "wait_at": o["found"]["wait_at"]}
        place = short(advice.get("place"))
        if place:
            # the place the answer names (checked against the passing cars), not the farther one the path proposed
            place.update(wait_at=advice.get("wait_at"), proposed_at=place["wait_at"])
        self._log_crossing({"step": self.step, "asked": short(advice["asked"]), "other": short(advice["other"]), "place": place,
                            "wait_at": advice.get("wait_at"), "beyond": advice.get("beyond"), "in_the_way": advice.get("in_the_way"), "text": rows})
        return rows

    def _where_it_ends(self, wps: np.ndarray) -> Optional[str]:
        """Is the end of a crossing beside the route? The line joins points up to 50 m apart, so it follows the lane only where the
        road between them is straight: nothing is said where the next stretch bends away, or none tells."""
        if self._route is None or len(wps) < 2:
            return None
        x, y = geo.ego_to_world((self._ego["x"], self._ego["y"]), self._ego["yaw"], wps[-1:])[0]
        i, _, off = geo.project_on_route(self._route, (x, y), self._route_idx, 200)
        r = self._route
        if abs(off) < OFF_LANE_M or abs(off) > 8.0:
            return None
        if i + 2 < len(r):
            a, b = r[i + 1] - r[i], r[i + 2] - r[i + 1]
            if abs(math.degrees(math.atan2(a[0] * b[1] - a[1] * b[0], float(a @ b)))) > 8.0:
                return None
        elif float(np.hypot(*(r[i + 1] - r[i]))) > 30.0:
            return None
        return (f"{abs(off):.1f} m to the {'LEFT' if off > 0 else 'RIGHT'} of your route line, which is straight there and runs along the lane to take"
                + (": that may be the lane of the cars that come out of that road" if off > 0 else ": that may be beside the road or in the next lane")
                + ". Measure the lane lines of the exit road on the cameras before you go; what the paint shows counts.")

    def _log_crossing(self, row: Dict[str, Any]) -> None:
        with open(self._out / "maps" / "crossings.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")

    def _timed_start(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        wait = int(cmd["start_in"])
        if not 0 <= wait <= 100:
            raise ValueError("0 to 100 ticks")
        wps, target, found, dropped, gone = self._crossing_inputs({**cmd, "map": cmd.get("map")}, "apply_plan")
        below = 0.2 if cmd.get("abort_below") is None else float(cmd["abort_below"])
        # What only the driver knows, and those whose speed it corrected: not followed, so taken as on its map all along.
        # Where it corrected the box of a road user that is followed, the correction goes along.
        fixed, moved = [], {}
        pose = self._map_builder.odo.pose
        for o in found["objects"]:
            if o["cls"] in ("stop_sign", "traffic_light"):
                continue
            at, k, mine = pose.to_world(float(o["fwd"]), float(o["left"])), o.get("track"), set(o.get("mine") or ())
            if not k or mine & {"speed_mps", "yaw_rel_deg"}:
                fixed.append((o, at))
                dropped += [k["n"]] if k else []
            elif mine:
                was = pose.to_world(k["fwd"], k["left"])
                moved[k["n"]] = {"shift": (at[0] - was[0], at[1] - was[1]) if mine & {"fwd", "left"} else None,
                                 "size": (float(o["length_m"]), float(o["width_m"])) if mine & {"length_m", "width_m"} else None}
        return {"length": xing.length(wps), "path": [pose.to_world(*map(float, q)) for q in wps], "driven0": pose.driven, "at": self.step + wait, "wait": wait, "target": target, "below": below, "fixed": fixed, "h": pose.h, "t": self._sim_time,
                "dropped": dropped, "gone": gone, "moved": moved, "aborted": None}

    def _watch_start(self, new: bool) -> None:
        """While waiting for a timed start, and then at every result until the crossing is over: is the way still clear? If
        not, the car stops, unless it would stand worse than it drives: there is no reverse, and the cars of a lane drive
        into one that stands there (both collisions of the CARLA test of 2026-12-10 followed a stop on the way)."""
        s = self._start
        if s["aborted"] or s["below"] <= 0.0:
            return
        b = self._map_builder
        pose, v0 = b.odo.pose, float(self._ego["speed"])
        left = s["length"] - (pose.driven - s["driven0"])
        if self._stop is not None:                         # it ends at the stop point: nothing beyond that matters
            left = min(left, self._stop.remaining_m)
            if self._stop.braking:
                return
        if left < 0.3:
            return
        blind = self._sim_time - b.seen_t
        if blind > max(1.2, 1.5 * b.every * 0.05) and v0 < 2.0:
            s["aborted"] = {"because_of": f"no answer from TransFuser for {blind:.1f} s", "when": "while waiting" if self.step < s["at"] else "after setting off",
                            "what_now": "the car brakes and stays: nobody watches the traffic. Look again"}
            self._log_crossing({"step": self.step, "watch": True, "blind_s": _r(blind), "aborted": True})
            return
        if not (new or self.step == s["at"]):
            return
        plan = np.array([pose.to_ego(*q) for q in s["path"]])          # in the frame the others are followed in, without the GNSS
        i0 = min(int(np.argmin(np.linalg.norm(plan, axis=1))), len(plan) - 2)
        while i0 < len(plan) - 2 and plan[i0][0] <= 0.0 and plan[i0 + 1][0] > 0.0:
            i0 += 1
        fixed = []
        for o, (x, y) in s["fixed"]:
            dt, v, yaw = self._sim_time - s["t"], float(o.get("speed_mps") or 0.0), math.radians(float(o.get("yaw_rel_deg") or 0.0)) + s["h"]
            f, l = pose.to_ego(x + v * dt * math.cos(yaw), y + v * dt * math.sin(yaw))
            fixed.append({**o, "fwd": f, "left": l, "yaw_rel_deg": None if o.get("yaw_rel_deg") is None else math.degrees(yaw - pose.h)})
        own = xing.own_motion(plan[i0:], v0, s["target"], self._pid_cfg, self._launch, self._plan_interval_s, curvature=b.odo.curvature)
        check = xing.Check(own, b.live(fixed, s["dropped"], self._sim_time, s["moved"], s["gone"]), self._ego_body, left)
        wait = max(0, s["at"] - self.step)
        r = check.start(wait)
        # What reaches the car before its brakes would help (a car passing the nose just now) is no reason to brake.
        soon = v0 / 6.0 if wait == 0 and v0 > 0.5 else 0.0
        rows = [q for q in r["rows"] if not q["unseen"]]
        worst = next((q for q in rows if q["t"] >= soon or q["still"]), None)
        log = {"step": self.step, "watch": True, "wait": wait, "v": _r(v0), "closest": worst}
        if worst is not None and worst["m"] < s["below"]:
            room, stay = 99.0, True
            if wait == 0 and v0 > 0.5 and pose.driven - s["driven0"] > 0.5:    # else it stands where it stood before
                room, stay = check.standing_room()
            if not stay:
                # Past the last place to stop at, it drives on whatever is predicted. Against the recorded true cars all 7 aborts of a rolling car on
                # 2026-12-10 were false alarms (driving on would have kept 0.26 to 1.1 m), and 3 of them ended
                # with a car of the lane driving into ours.
                self._log_crossing({**log, "stop_would_leave_m": _r(room), "drives_on": True})
                return
            s["aborted"] = {"because_of": worst["id"], "predicted_m": worst["m"], "its_speed_mps": _r(worst["speed"], 1),
                            "when": "while waiting" if wait > 0 else "after setting off",
                            "what_now": "the car brakes and stays; look again and ask for a new crossing"}
        self._log_crossing({**log, "aborted": bool(s["aborted"])})

    # ------------------------------------------------------------------ control
    def _compute_control(self) -> "carla.VehicleControl":
        control = carla.VehicleControl()
        e = self._ego
        assert e is not None
        if self._mode == "raw":
            control.steer = float(np.clip(self._raw["steer"], -1.0, 1.0))
            control.throttle = float(np.clip(self._raw["throttle"], 0.0, 1.0))
            control.brake = float(np.clip(self._raw["brake"], 0.0, 1.0))
            control.reverse = bool(self._raw.get("reverse", False))
            return control
        if self._mode not in ("plan", "tfv6") or self._plan_world is None:
            control.brake = 1.0
            return control
        if self._mode == "tfv6" and self._tfv6_ctrl is not None:
            if self._tfv6_ego_wps is not None and len(self._tfv6_ego_wps) >= 2:
                plan_ego = self._tfv6_ego_wps
            else:
                p = self._track_pose or e
                plan_ego = geo.world_to_ego((p["x"], p["y"]), p["yaw"], self._plan_world)
            if len(plan_ego) < 2:
                control.brake = 1.0
                return control
            latest_lidar = self._lidar_buf.latest_lidar_xyz() if self._lidar_buf is not None else None
            ts = float(self._plan_speed) if self._plan_speed is not None else 0.0
            steer, throttle, brake = self._tfv6_ctrl.step(plan_ego, ts, e["speed"], latest_lidar_xyz=latest_lidar)
            control.steer, control.throttle, control.brake = steer, throttle, brake
            return control
        if self._mode == "tfv6" and self._plan_speed is not None and self._plan_speed < 0.05:
            control.brake = 1.0
            return control

        if self._start is not None and (self._start["aborted"] or self.step < self._start["at"]):
            control.brake = 1.0
            return control
        p = self._track_pose or e
        plan_ego = geo.world_to_ego((p["x"], p["y"]), p["yaw"], self._plan_world)
        if self._plan_start_world is not None:
            start_ego = geo.world_to_ego((p["x"], p["y"]), p["yaw"], self._plan_start_world)
            track_ego = np.vstack([start_ego, plan_ego])
        else:
            track_ego = plan_ego
        a, b = track_ego[:-1], track_ego[1:]
        ab = b - a
        len2 = np.sum(ab * ab, axis=1)
        seg_lens = np.sqrt(len2)
        cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        lo = min(max(0, self._plan_seg - 1), len(seg_lens) - 1)
        hi = max(lo + 1, min(len(seg_lens), self._plan_seg + 3))
        denom = np.maximum(len2[lo:hi], 1e-12)
        t = np.clip(np.sum(-a[lo:hi] * ab[lo:hi], axis=1) / denom, 0.0, 1.0)
        proj = a[lo:hi] + t[:, None] * ab[lo:hi]
        k = int(np.argmin(np.sum(proj * proj, axis=1)))
        seg = lo + k
        self._plan_seg = seg
        s_ego = float(cum[seg] + t[k] * seg_lens[seg])
        remaining_s = float(cum[-1] - s_ego)
        on_final_seg = seg >= len(track_ego) - 2
        last = plan_ego[-1]
        if self._stop is None and (remaining_s < 1.5 or (on_final_seg and float(np.hypot(last[0], last[1])) < 1.5)):
            self._plan_done = True                          # with stop_at the plan ends at the stop instead
        if self._plan_done:
            control.brake = 1.0
            return control
        if self.pid.steer_mode == "fixed":
            i0 = min(int(np.argmin(np.linalg.norm(plan_ego, axis=1))), len(plan_ego) - 2)
            if self._stop is not None:
                # The approach is slow, so the lookahead is short: start from the first point ahead, or the walk
                # along the plan begins behind the car and can end there too.
                while i0 < len(plan_ego) - 2 and plan_ego[i0][0] <= 0.0 and plan_ego[i0 + 1][0] > 0.0:
                    i0 += 1
            pid_plan = plan_ego[i0:]
            plan_spd = self._plan_speed
        else:
            # Slice from ego's current projected segment (never creating a backward segment).
            pid_plan = track_ego[seg:]
            plan_spd = self._plan_speed if self._plan_speed is not None else self._plan_spacing_speed
        if self._stop is not None:
            allowed = self._stop.allowed_speed(e["speed"])
            if allowed <= 0.0:
                control.brake = 1.0
                return control
            plan_spd = allowed if plan_spd is None else min(plan_spd, allowed)
        steer, throttle, brake, _meta = self.pid.control(pid_plan, e["speed"], plan_spd, self._plan_interval_s)
        control.steer, control.throttle, control.brake = steer, throttle, brake
        gear = self.pid.gear(_meta["desired_speed"], e["speed"])
        if gear is not None:
            control.manual_gear_shift, control.gear = True, gear
        return control

    # ------------------------------------------------------------------ guarded System-1 cruise
    def _cruise_enabled(self) -> bool:
        return bool(self._tfv6_cruise_addr and self._tfv6_cameras)

    def _cruise_guard_overrides(self) -> Dict[str, Any]:
        return {}

    def _check_cruise_off_route(self, st: Dict[str, Any], gcfg: Dict[str, Any]) -> Optional[str]:
        tp_d_now = st.get("tp_dist_prev")
        tp_d_min = st.get("tp_dist_min")
        tp_increasing = (
            tp_d_now is not None
            and tp_d_min is not None
            and float(tp_d_now) > float(tp_d_min) + 2.0
        )
        return tfv6_guard.check_off_route(
            self._route_lat, st.get("last_tp_curr") or [20.0, 0.0], gcfg, tp_dist_increasing=tp_increasing,
        )

    def _encode_tfv6_jpeg(self) -> bytes:
        return self._tfv6_jpeg()

    def _encode_camera_jpeg(self, cam_id: str, max_width: int = 800) -> Optional[bytes]:
        if self._last_input is None or cam_id not in self._last_input:
            return None
        img = np.ascontiguousarray(self._last_input[cam_id][1][:, :, :3])
        h, w = img.shape[:2]
        if max_width > 0 and w > max_width:
            nh = max(1, int(round(h * max_width / w)))
            img = cv2.resize(img, (max_width, nh), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
        return buf.tobytes() if ok else None

    def _decision_images(self) -> Tuple[Optional[bytes], Optional[bytes], List[Tuple[str, bytes]]]:
        """Unstitched camera JPEGs for the System-1.5 watchdog: (front, back, extra_labeled)."""
        front = self._encode_camera_jpeg("CAM_FRONT")
        back = self._encode_camera_jpeg("CAM_BACK")
        extra: List[Tuple[str, bytes]] = []
        if back is None:
            for cid, label in (("CAM_BACK_LEFT", "REAR_LEFT (CAM_BACK_LEFT)"),
                               ("CAM_BACK_RIGHT", "REAR_RIGHT (CAM_BACK_RIGHT)")):
                jpg = self._encode_camera_jpeg(cid)
                if jpg is not None:
                    extra.append((label, jpg))
        return front, back, extra

    def _tfv6_lidar_radar_b64(self) -> Tuple[Optional[str], Optional[str]]:
        if self._lidar_buf is None:
            return None, None
        lidar_f16, radar_f32 = self._lidar_buf.accumulated()
        return tfv6_sensors.encode_npy_b64(lidar_f16), (
            tfv6_sensors.encode_npy_b64(radar_f32) if self._tfv6_radar else None
        )

    def _tfv6_replan(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Run one sensors-only TFv6 /plan query and update the active local plan."""
        e = self._ego
        assert e is not None
        if self._tfv6_route_planner is not None:
            tp_prev, tp_curr, tp_next, cmd, next_cmd = self._tfv6_route_planner.select_target_points(
                (e["x"], e["y"]), e["yaw"],
            )
        else:
            tp_prev, tp_curr, tp_next, cmd, next_cmd = tfv6_guard.select_target_points(
                self._route, self._route_options, self._route_cum, self._route_s,
                (e["x"], e["y"]), e["yaw"],
            )
        lidar_b64, radar_b64 = self._tfv6_lidar_radar_b64()
        resp = tfv6_guard.request_plan(
            self._tfv6_cruise_addr, self._encode_tfv6_jpeg(), e["speed"],
            tp_prev, tp_curr, tp_next, cmd, next_cmd,
            lidar_npy_b64=lidar_b64, radar_npy_b64=radar_b64,
        )
        wps = np.asarray(resp.get("waypoints") or [], dtype=np.float64)
        if wps.ndim == 2 and wps.shape[1] == 2 and len(wps) >= 2:
            self._tfv6_ego_wps = wps
            self._plan_world = geo.ego_to_world((e["x"], e["y"]), e["yaw"], wps)
            self._track_pose = {"x": e["x"], "y": e["y"], "yaw": e["yaw"]} if self._sensors_only else None
            self._plan_done = False
        if self._tfv6_ctrl is not None:
            self._tfv6_ctrl.ingest_plan_boxes(resp.get("boxes") or [])
        gcfg = state["guard_cfg"]
        ts = float(resp.get("target_speed_mps", 0.0))
        if state["max_speed_cap"] is not None:
            ts = min(ts, state["max_speed_cap"])
        curv_a = float(gcfg.get("curvature_max_lat_accel", 0.0))
        if curv_a > 0.0 and self._tfv6_ego_wps is not None and len(self._tfv6_ego_wps) >= 3:
            v_curv = tfv6_control.curvature_speed_limit(
                self._tfv6_ego_wps,
                max_lat_accel=curv_a,
                min_curvature=float(gcfg.get("curvature_min_kappa", 0.045)),
                min_speed_mps=float(gcfg.get("curvature_min_speed_mps", 4.5)),
            )
            if v_curv is not None and ts > v_curv:
                ts = v_curv
                state["curvature_cap_ticks"] = int(state.get("curvature_cap_ticks", 0)) + 1
        cur_tick = int((self._advance or {}).get("ticks", 0))
        if cur_tick < int(state.get("cautious_until_tick", 0)):
            ts = tfv6_guard.apply_cautious_cap(ts, gcfg)
        ttc_hit = tfv6_guard.predict_ttc_hazard(self._tfv6_ego_wps, float(e["speed"]), resp.get("boxes") or [], gcfg)
        if ttc_hit is not None:
            ts = 0.0
            state["ttc_consec_ticks"] = int(state.get("ttc_consec_ticks", 0)) + 1
            state["ttc_brake_ticks"] = int(state.get("ttc_brake_ticks", 0)) + 1
            state["ttc_detail"] = ttc_hit[1]
            state["ttc_min_s"] = float(ttc_hit[0])
        else:
            state["ttc_consec_ticks"] = 0
            state["ttc_detail"] = ""
            state["ttc_min_s"] = None
        self._plan_speed = max(0.0, ts)
        state["last_nav_cmd"] = cmd
        state["last_tp_curr"] = list(tp_curr)
        tp_d = math.hypot(float(tp_curr[0]), float(tp_curr[1]))
        prev_d = state.get("tp_dist_prev")
        if prev_d is None or abs(tp_d - float(prev_d)) > 10.0:
            state["tp_dist_min"] = tp_d
        else:
            state["tp_dist_min"] = min(float(state.get("tp_dist_min", tp_d)), tp_d)
        state["tp_dist_prev"] = tp_d
        state["replan_calls"] += 1
        state["last_target_speed"] = self._plan_speed
        state["last_brake_prob"] = float(resp.get("brake_prob", 0.0))
        state["max_speed_std"] = max(state["max_speed_std"], float(resp.get("speed_std_mps", 0.0)))
        state["max_route_spread"] = max(state["max_route_spread"], float(resp.get("route_spread_m", 0.0)))
        state["rear_closing"] = tfv6_guard.find_rear_closing(
            resp.get("boxes") or [],
            float(e["speed"]),
            ego_rear_m=float((getattr(self, "_ego_body", None) or {}).get("rear_m", 2.45)),
        )
        return resp

    def _tfv6_step_reason(self, a: Dict[str, Any]) -> Optional[str]:
        """Tick update & sensors-only watchdog check during System-1 guarded cruise."""
        st = self._tfv6_state
        if st is None:
            return "ticks"
        spd = float((self._ego or {}).get("speed", 0.0))
        st["min_speed"] = min(st["min_speed"], spd)
        st["max_speed"] = max(st["max_speed"], spd)
        st["cruise_stall_ticks"] = st["cruise_stall_ticks"] + 1 if spd < 0.3 else 0

        if a["ticks"] >= a["max_ticks"]:
            return "ticks"
        if a["ticks"] % st["replan_every"] != 0:
            return None

        try:
            resp = self._tfv6_replan(st)
        except Exception as e:
            st["trigger"] = "server_error"
            st["trigger_detail"] = f"{type(e).__name__}: {e}"
            self._mode = "hold"
            return "tfv6_guard:server_error"

        if st.get("pure"):
            return None

        gcfg = st["guard_cfg"]
        nav_maneuver = (
            tfv6_guard.next_maneuver_ahead(
                self._route_options, self._route_cum, self._route_s,
                route_idx=self._route_idx, max_dist_m=float(gcfg.get("maneuver_dist_m", 22.0)),
            )
            if gcfg.get("wake_on_maneuver", True)
            else None
        )
        trigger, detail = tfv6_guard.evaluate_guards(
            resp, speed_mps=spd, cruise_stall_ticks=st["cruise_stall_ticks"],
            nav_maneuver=nav_maneuver, cfg=gcfg,
        )
        off_det = self._check_cruise_off_route(st, gcfg)
        if off_det is not None:
            st["off_route_ticks"] = int(st.get("off_route_ticks", 0)) + 1
        else:
            st["off_route_ticks"] = 0
        off_lim = int(gcfg.get("off_route_ticks", 0))
        off_min = int(gcfg.get("off_route_min_ticks", 40))
        need_off_route_vet = False
        if off_lim > 0 and a["ticks"] >= off_min and st["off_route_ticks"] >= off_lim:
            off_vet_mps = float(gcfg.get("off_route_vet_fast_mps", 0.0))
            off_vet_max_lat = float(gcfg.get("off_route_vet_fast_max_lat_m", 4.5))
            lat_abs = abs(float(getattr(self, "_alpasim_lat", 0.0) or 0.0))
            if (
                off_vet_mps > 0.0
                and spd >= off_vet_mps
                and lat_abs < off_vet_max_lat
                and self._tfv6_guard_mode == "decision"
            ):
                need_off_route_vet = True
                st["off_route_detail"] = off_det or f"lateral_offset={self._route_lat:+.1f}m"
            else:
                st["trigger"] = "off_route"
                st["trigger_detail"] = off_det or f"lateral_offset={self._route_lat:+.1f}m"
                return "tfv6_guard:off_route"

        bev_det = tfv6_guard.check_bev_offroad(resp, gcfg)
        if bev_det is not None:
            st["bev_offroad_ticks"] = int(st.get("bev_offroad_ticks", 0)) + 1
            st["bev_offroad_detail"] = bev_det
            st["bev_offroad_m"] = (resp.get("bev_hazards") or {}).get("first_offroad_m")
        else:
            st["bev_offroad_ticks"] = 0
            st["bev_offroad_detail"] = ""
            st["bev_offroad_m"] = None
        bev_lim = int(gcfg.get("bev_offroad_ticks", 0))
        need_bev_vet = bev_lim > 0 and st["bev_offroad_ticks"] >= bev_lim
        # Imminent BEV off-road while moving (<= bev_offroad_hard_m): hard-wake S2 immediately without S1.5 latency.
        if need_bev_vet and tfv6_guard.is_bev_offroad_hard(resp, spd, gcfg):
            st["trigger"] = "bev_offroad"
            st["trigger_detail"] = st.get("bev_offroad_detail") or "bev_offroad"
            return "tfv6_guard:bev_offroad"

        turn_val = (resp.get("bev_hazards") or {}).get("planned_turn_deg")
        if turn_val is not None:
            st["planned_turn_deg"] = float(turn_val)
        turn_det = tfv6_guard.check_sharp_turn(resp, spd, gcfg)
        if turn_det is not None:
            st["sharp_turn_ticks"] = int(st.get("sharp_turn_ticks", 0)) + 1
            st["sharp_turn_detail"] = turn_det
        else:
            st["sharp_turn_ticks"] = 0
            st["sharp_turn_detail"] = ""
        turn_lim = int(gcfg.get("sharp_turn_ticks", 0))
        turn_cd = int(gcfg.get("sharp_turn_cooldown_ticks", 40))
        need_turn_vet = (
            turn_lim > 0
            and st["sharp_turn_ticks"] >= turn_lim
            and (a["ticks"] - int(st.get("last_sharp_turn_vet_tick", -10_000))) >= turn_cd
        )
        # Hard-wake S2 directly on sharp turns when configured (e.g. AlpaSim FlexFuser-D1).
        if need_turn_vet and bool(gcfg.get("sharp_turn_hard_wake", False)):
            st["last_sharp_turn_vet_tick"] = a["ticks"]
            st["trigger"] = "sharp_turn"
            st["trigger_detail"] = st.get("sharp_turn_detail") or "sharp_turn"
            return "tfv6_guard:sharp_turn"

        # Hard-wake S2 immediately on imminent TTC collision (<= ttc_hard_s); never allow S1.5 to suppress.
        ttc_hard_s = float(gcfg.get("ttc_hard_s", 0.0))
        ttc_now = st.get("ttc_min_s")
        if ttc_hard_s > 0.0 and ttc_now is not None and float(ttc_now) <= ttc_hard_s and int(st.get("ttc_consec_ticks", 0)) >= 2:
            st["trigger"] = "ttc_hazard"
            st["trigger_detail"] = st.get("ttc_detail") or f"ttc={float(ttc_now):.2f}s"
            return "tfv6_guard:ttc_hazard"

        if trigger is not None and trigger != "ensemble_uncertain":
            st["trigger"] = trigger
            st["trigger_detail"] = detail
            return f"tfv6_guard:{trigger}"

        ttc_vet = int(gcfg.get("ttc_vet_ticks", 0))
        need_ttc_vet = (
            ttc_vet > 0
            and int(st.get("ttc_consec_ticks", 0)) >= ttc_vet
            and (a["ticks"] - int(st.get("last_decision_tick", 0))) >= ttc_vet
        )
        # Honor per-kind soft-vet cooldown passed across HPC relay chunks.
        skip_until = int(st.get("vet_skip_until_tick", 0))
        skip_kind = str(st.get("vet_skip_kind", ""))
        if a["ticks"] < skip_until:
            if skip_kind in ("vet_off_route", "all"):
                need_off_route_vet = False
            if skip_kind in ("vet_bev_offroad", "all"):
                need_bev_vet = False
            if skip_kind in ("vet_sharp_turn", "all"):
                need_turn_vet = False
            if skip_kind in ("vet_ttc", "all"):
                need_ttc_vet = False

        # In HPC relay decision mode, the relay host (with internet) runs System 1.5 on soft-vet events.
        if self._hpc_decision_relay and self._tfv6_guard_mode == "decision" and not self._decision_addr:
            min_dec_ticks = int(gcfg.get("decision_min_ticks", 0))
            if a["ticks"] >= min_dec_ticks:
                if need_ttc_vet:
                    st["trigger"] = "vet_ttc"
                    st["trigger_detail"] = st.get("ttc_detail") or "ttc_conflict"
                    return "tfv6_guard:vet_ttc"
                if need_off_route_vet:
                    st["trigger"] = "vet_off_route"
                    st["trigger_detail"] = st.get("off_route_detail") or "off_route"
                    return "tfv6_guard:vet_off_route"
                if need_bev_vet:
                    st["trigger"] = "vet_bev_offroad"
                    st["trigger_detail"] = st.get("bev_offroad_detail") or "bev_offroad"
                    return "tfv6_guard:vet_bev_offroad"
                if need_turn_vet:
                    st["last_sharp_turn_vet_tick"] = a["ticks"]
                    st["trigger"] = "vet_sharp_turn"
                    st["trigger_detail"] = st.get("sharp_turn_detail") or "sharp_turn"
                    return "tfv6_guard:vet_sharp_turn"
                if trigger == "ensemble_uncertain" and bool(gcfg.get("vet_uncertainty", True)):
                    st["trigger"] = "vet_uncertain"
                    st["trigger_detail"] = detail
                    return "tfv6_guard:vet_uncertain"
            return None

        use_decision = self._tfv6_guard_mode == "decision" and bool(self._decision_addr)
        if use_decision:
            dec_every = int(gcfg.get("decision_every_ticks", 20))
            min_dec_ticks = int(gcfg.get("decision_min_ticks", 0))
            need_vet = (
                (trigger == "ensemble_uncertain" and bool(gcfg.get("vet_uncertainty", True)))
                or need_ttc_vet
                or need_off_route_vet
                or need_bev_vet
                or need_turn_vet
            )
            need_poll = dec_every > 0 and (a["ticks"] - int(st.get("last_decision_tick", 0))) >= dec_every
            if a["ticks"] < min_dec_ticks:
                if need_vet:
                    st["decision_suppressed_uncertain"] = int(st.get("decision_suppressed_uncertain", 0)) + 1
                return None
            if need_vet or need_poll:
                if need_turn_vet:
                    st["last_sharp_turn_vet_tick"] = a["ticks"]
                front_jpg, back_jpg, extra_imgs = self._decision_images()
                if front_jpg is not None:
                    telem = {
                        "speed_mps": round(spd, 2),
                        "nav_command": st.get("last_nav_cmd", "LANEFOLLOW"),
                        "tfv6_target_speed_mps": round(float(resp.get("target_speed_mps", 0.0)), 2),
                        "tfv6_member_speeds_mps": resp.get("member_speeds_mps") or [],
                        "stall_s": round(st["cruise_stall_ticks"] / 20.0, 2),
                    }
                    if getattr(self, "_alpasim_lat", None) is not None:
                        telem["lateral_offset_m"] = round(float(self._alpasim_lat), 2)
                    if st.get("bev_offroad_m") is not None:
                        telem["bev_offroad_m"] = round(float(st["bev_offroad_m"]), 2)
                    if st.get("planned_turn_deg") is not None:
                        telem["planned_turn_deg"] = round(float(st["planned_turn_deg"]), 1)
                    if st.get("rear_closing") is not None:
                        telem["rear_closing"] = st["rear_closing"]
                    if need_ttc_vet and st.get("ttc_detail"):
                        telem["uncertain_trigger"] = f"ttc_conflict: {st['ttc_detail']}"
                    elif need_off_route_vet and st.get("off_route_detail"):
                        telem["uncertain_trigger"] = f"off_route: {st['off_route_detail']}"
                    elif need_bev_vet and st.get("bev_offroad_detail"):
                        telem["uncertain_trigger"] = f"bev_offroad: {st['bev_offroad_detail']}"
                    elif need_turn_vet and st.get("sharp_turn_detail"):
                        telem["uncertain_trigger"] = f"sharp_turn: {st['sharp_turn_detail']}"
                    elif need_vet and detail:
                        telem["uncertain_trigger"] = detail
                    try:
                        dresp = tfv6_guard.request_decision(
                            self._decision_addr, front_jpg, back_jpg, telem, extra_images=extra_imgs,
                        )
                        st["decision_calls"] = int(st.get("decision_calls", 0)) + 1
                        st["last_decision_tick"] = a["ticks"]
                        action = str(dresp.get("action", "keep"))
                        d_detail = str(dresp.get("detail", ""))
                        if action == "wake":
                            st["trigger"] = "decision_wake"
                            st["trigger_detail"] = f"{d_detail} [vetted {detail}]" if need_vet else d_detail
                            return "tfv6_guard:decision_wake"
                        if action == "cautious":
                            st["decision_cautious_hits"] = int(st.get("decision_cautious_hits", 0)) + 1
                            hold_t = int(gcfg.get("cautious_hold_ticks", 20))
                            st["cautious_until_tick"] = max(int(st.get("cautious_until_tick", 0)), a["ticks"] + hold_t)
                            if self._plan_speed is not None:
                                self._plan_speed = tfv6_guard.apply_cautious_cap(self._plan_speed, gcfg)
                            if need_vet:
                                st["decision_suppressed_uncertain"] = int(st.get("decision_suppressed_uncertain", 0)) + 1
                            return None
                        if need_vet:
                            st["decision_suppressed_uncertain"] = int(st.get("decision_suppressed_uncertain", 0)) + 1
                        return None
                    except Exception as exc:
                        if need_vet:
                            st["trigger"] = trigger
                            st["trigger_detail"] = f"{detail} (decision_err={type(exc).__name__})"
                            return f"tfv6_guard:{trigger}"

        if trigger is not None:
            st["trigger"] = trigger
            st["trigger_detail"] = detail
            return f"tfv6_guard:{trigger}"
        if need_bev_vet and not use_decision:
            st["trigger"] = "bev_offroad"
            st["trigger_detail"] = st.get("bev_offroad_detail") or "bev_offroad"
            return "tfv6_guard:bev_offroad"
        return None

    def _tfv6_wait_reason(self, a: Dict[str, Any]) -> Optional[str]:
        """Sensors-only red-light/hazard watcher while stopped in `hold(..., wake_on_green=True)`."""
        st = self._tfv6_state
        if st is None:
            return "ticks"
        spd = float((self._ego or {}).get("speed", 0.0))
        st["min_speed"] = min(st["min_speed"], spd)
        st["max_speed"] = max(st["max_speed"], spd)
        if a["ticks"] >= a["max_ticks"]:
            return "ticks"
        if a["ticks"] % st["replan_every"] != 0:
            return None
        e = self._ego
        assert e is not None
        try:
            if self._tfv6_route_planner is not None:
                tp_prev, tp_curr, tp_next, cmd, next_cmd = self._tfv6_route_planner.select_target_points(
                    (e["x"], e["y"]), e["yaw"],
                )
            else:
                tp_prev, tp_curr, tp_next, cmd, next_cmd = tfv6_guard.select_target_points(
                    self._route, self._route_options, self._route_cum, self._route_s,
                    (e["x"], e["y"]), e["yaw"],
                )
            lidar_b64, radar_b64 = self._tfv6_lidar_radar_b64()
            resp = tfv6_guard.request_plan(
                self._tfv6_cruise_addr, self._encode_tfv6_jpeg(), spd,
                tp_prev, tp_curr, tp_next, cmd, next_cmd,
                lidar_npy_b64=lidar_b64, radar_npy_b64=radar_b64,
            )
        except Exception as exc:
            st["trigger"] = "server_error"
            st["trigger_detail"] = f"{type(exc).__name__}: {exc}"
            return "tfv6_guard:server_error"
        st["replan_calls"] += 1
        st["last_target_speed"] = float(resp.get("target_speed_mps", 0.0))
        st["last_brake_prob"] = float(resp.get("brake_prob", 1.0))
        st["max_speed_std"] = max(st["max_speed_std"], float(resp.get("speed_std_mps", 0.0)))
        st["max_route_spread"] = max(st["max_route_spread"], float(resp.get("route_spread_m", 0.0)))
        trigger, detail = tfv6_guard.evaluate_wait_guards(resp, signal_dist_m=st["signal_dist_m"])
        if trigger is not None:
            st["trigger"] = trigger
            st["trigger_detail"] = detail
            return f"tfv6_guard:{trigger}"
        if need_bev_vet and not use_decision:
            st["trigger"] = "bev_offroad"
            st["trigger_detail"] = st.get("bev_offroad_detail") or "bev_offroad"
            return "tfv6_guard:bev_offroad"
        return None

    # ------------------------------------------------------------------ route + score
    def _update_route_progress(self) -> None:
        if self._route is None or self._ego is None:
            return
        hint = self._route_idx
        max_ahead = 150.0
        if self._tfv6_route_planner is not None:
            head = self._tfv6_route_planner.head_idx
            if abs(hint - head) > 2:
                hint = head
            max_ahead = 60.0
        self._route_idx, self._route_s, self._route_lat = geo.project_on_route(
            self._route, (self._ego["x"], self._ego["y"]),
            hint_idx=hint, window=self._route_window,
            max_ahead_m=max_ahead, max_behind_m=30.0, cum=self._route_cum,
        )

    def _route_ahead_distance(self, xy: Tuple[float, float], yaw_deg: Optional[float], max_offset_m: float) -> Optional[float]:
        """Arclength from the ego to ``xy`` along the route, if ``xy`` lies on the route ahead within
        ``max_offset_m`` (true distance, so points beyond either route end don't count) and (when
        ``yaw_deg`` is given) its lane heading runs the same way as the route."""
        if self._route is None:
            return None
        seg, s, _lat = geo.project_on_route(self._route, xy, hint_idx=self._route_idx, window=self._route_window)
        ahead = s - self._route_s
        on_route = geo.point_at_arclength(self._route, s)
        if math.hypot(on_route[0] - xy[0], on_route[1] - xy[1]) > max_offset_m or ahead < -1.0:
            return None
        if yaw_deg is not None and abs(geo.wrap_deg(yaw_deg - geo.route_heading_deg(self._route, seg))) > 90.0:
            return None
        return _r(ahead, 1)

    def _route_stop_ahead(self, center: Tuple[float, float], extent: Tuple[float, float]) -> Optional[float]:
        """Arclength from the ego to where the route enters a stop sign's trigger box, matching
        CARLA RunningStopTest (unrotated world axis-aligned box, max(0.5, |extent|) x1.2)."""
        if self._route is None:
            return None
        half = (_STOP_BOX_MULTIPLIER * max(0.5, abs(extent[0])),
                _STOP_BOX_MULTIPLIER * max(0.5, abs(extent[1])))
        s = geo.route_box_entry_s(self._route, center, half, self._route_s - 1.0,
                                  hint_idx=self._route_idx, window=self._route_window)
        return None if s is None else _r(max(s - self._route_s, 0.0), 1)

    def _scenario_events(self) -> Optional[Tuple[float, float, List[Dict[str, Any]]]]:
        """(route_completed, penalty, events) from the running scenario's criteria, mirroring the
        leaderboard's compute_route_statistics; None before set_scenario. Access-agnostic ON PURPOSE:
        in sensors sessions its output may only go to the write-only score_events.jsonl."""
        if self._scenario is None:
            return None
        try:
            from leaderboard.utils.statistics_manager import PENALTY_NAME_DICT, PENALTY_PERC_DICT, PENALTY_VALUE_DICT
            from srunner.scenariomanager.traffic_events import TrafficEventType
        except ImportError:
            return None
        penalty, route_completed = 1.0, 0.0
        events: List[Dict[str, Any]] = []
        for node in self._scenario.get_criteria():
            for ev in node.events:
                etype = ev.get_type()
                data = ev.get_dict() or {}
                if etype == TrafficEventType.ROUTE_COMPLETION:
                    route_completed = float(data.get("route_completed", 0.0))
                    continue
                if etype in PENALTY_VALUE_DICT:
                    penalty *= PENALTY_VALUE_DICT[etype]
                elif etype in PENALTY_PERC_DICT:
                    value, kind = PENALTY_PERC_DICT[etype]
                    pct = float(data.get("percentage", 0.0))
                    if kind == "decreases":
                        penalty *= 1 - (1 - value) * (1 - pct / 100)
                    elif kind == "increases":
                        penalty *= 1 - (1 - value) * pct / 100
                events.append({"type": PENALTY_NAME_DICT.get(etype, getattr(etype, "name", str(etype))),
                               "frame": ev.get_frame(), "message": ev.get_message()})
        return route_completed, penalty, events

    def _live_score(self, detail: bool) -> Optional[Dict[str, Any]]:
        """The live score estimate for replies; result.json (written at route end) is authoritative.
        Never available with sensors access."""
        if self._sensors_only:
            return None
        scenario_events = self._scenario_events()
        if scenario_events is None:
            return None
        route_completed, penalty, events = scenario_events
        counts: Dict[str, int] = {}
        for ev in events:
            counts[ev["type"]] = counts.get(ev["type"], 0) + 1
        out: Dict[str, Any] = {
            "driving_score": _r(max(route_completed * penalty, 0.0), 2),
            "route_completion": _r(route_completed, 2),
            "infraction_penalty": _r(penalty, 4),
            "infractions": counts,
        }
        if detail:
            out["events"] = events
        return out

    def _record_score_events(self) -> None:
        """Append criteria events that appeared since the last tick to score_events.jsonl, with the
        step and CARLA frame at which the daemon saw them (the event's own ``frame`` is exact).
        Both access levels; write-only, never read back into a reply."""
        scenario_events = self._scenario_events()
        if scenario_events is None:
            return
        for ev in _new_events(scenario_events[2], self._logged_events):
            self._logged_events[_event_key(ev)] += 1
            self._score_log.write(json.dumps({"step": self.step, "t": _r(self._sim_time, 2), "frame_seen": self._frame,
                                              **ev}, default=str) + "\n")
        self._score_log.flush()

    def _log_decision(self, cmd: Dict[str, Any], result: Optional[Dict[str, Any]]) -> None:
        """Log an accepted driving command with its justification; ``result`` None = pending advance."""
        self._decision_i += 1
        i = self._decision_i
        name = str(cmd.get("cmd"))
        args = {k: v for k, v in cmd.items() if k not in ("cmd", "why")}
        why = str(cmd.get("why") or "").strip()
        self._decisions_jsonl.write(json.dumps({"i": i, "step": self.step, "t": _r(self._sim_time, 2), "frame": self._frame,
                                                "cmd": name, "args": args, "why": why}) + "\n")
        arg_text = " ".join(f"{k}={json.dumps(v)}" for k, v in args.items())
        self._decisions_txt.write(f"[{i}] step {self.step} (t={self._sim_time:.2f} s, frame {self._frame}): {name} {arg_text}\n"
                                  f"    why: {why or '(none given)'}\n")
        if result is None:
            self._pending_decision = i
        else:
            self._write_decision_result(i, result)
        self._decisions_jsonl.flush()
        self._decisions_txt.flush()

    def _write_decision_result(self, i: int, result: Dict[str, Any]) -> None:
        e = self._ego or {}
        self._decisions_jsonl.write(json.dumps({"i": i, "result": result, "step": self.step, "t": _r(self._sim_time, 2),
                                                "frame": self._frame, "speed_mps": _r(e.get("speed", 0.0))}) + "\n")
        outcome = ", ".join(f"{k}={v}" for k, v in result.items())
        self._decisions_txt.write(f"    -> {outcome}; now step {self.step}, speed {e.get('speed', 0.0):.2f} m/s\n")
        self._decisions_jsonl.flush()
        self._decisions_txt.flush()

    def _infraction_events(self) -> List[Dict[str, Any]]:
        score = self._live_score(detail=True)
        return score["events"] if score else []

    # ------------------------------------------------------------------ inspection (both levels)
    def _status(self) -> Dict[str, Any]:
        e = self._ego or {}
        route = None
        if self._route_cum is not None:
            total = float(self._route_cum[-1])
            route = {
                "progress_pct": _r(100.0 * self._route_s / max(total, 1e-6), 1),
                "distance_remaining_m": _r(total - self._route_s, 1),
                "lateral_offset_m": _r(self._route_lat, 2),
            }
        status: Dict[str, Any] = {
            "step": self.step,
            "sim_time": _r(self._sim_time, 2),
            "ticks_left": None if self._max_ticks is None else self._max_ticks - max(self.step, 0),
            "access": self._access,
            "mode": self._mode,
            "plan_done": self._plan_done if self._mode == "plan" else None,
            "speed_mps": _r(e.get("speed", 0.0), 2),
            "control": self._last_control,
            "route": route,
            "stopped_run_ticks": self._stopped_run,
        }
        if self._stop is not None:
            status["stop_at"] = {"point": self._stop.label, "to_go_m": _r(self._stop.remaining_m, 1),
                                 "braking": self._stop.braking, "standing": self._stopped_run > 0}
        if self._start is not None:
            status["start_in"] = {"ticks_to_start": max(0, self._start["at"] - self.step), "aborted": bool(self._start["aborted"])}
        if not self._sensors_only:
            hero = self.hero_actor
            try:
                status["speed_limit_mps"] = _r(hero.get_speed_limit() / 3.6, 1) if hero is not None else None
            except RuntimeError:
                status["speed_limit_mps"] = None
            with self._coll_lock():
                status["collision_contacts"] = len(self._collisions)
            status["score"] = self._live_score(detail=False)
        return status

    def _ego_frame(self, x: float, y: float) -> Tuple[float, float]:
        e = self._ego
        assert e is not None
        p = geo.world_to_ego((e["x"], e["y"]), e["yaw"], np.array([[x, y]]))[0]
        return float(p[0]), float(p[1])

    def _yaw_rel_ccw(self, yaw_deg: float) -> float:
        """World yaw -> heading relative to the ego, degrees, positive toward the ego's LEFT."""
        return geo.wrap_deg(-(yaw_deg - self._ego["yaw"]))

    def _route_nodes(self, back_m: float = 15.0, ahead_m: float = 50.0, apart_m: float = 5.0) -> List[List[float]]:
        """[fwd, left] of the route plan's own points from back_m behind to ahead_m ahead along the route, at least apart_m
        apart. On the sensors track the plan has a point every 50 m (Bench2Drive) or 200 m (Fail2Drive), and the nav
        route points between two lie on the straight line from one to the next, metres inside a curve; the plan's points
        lie on the route's lane. For the map's OFF THE ROUTE reading (map_builder.beside_route), not in the driver's view."""
        if self._route is None or self._route_cum is None:
            return []
        keep: List[int] = []
        for i in np.nonzero(np.abs(self._route_cum - self._route_s) <= max(back_m, ahead_m))[0]:
            ahead = float(self._route_cum[i]) - self._route_s
            if -back_m <= ahead <= ahead_m and (not keep or float(self._route_cum[i] - self._route_cum[keep[-1]]) >= apart_m):
                keep.append(int(i))
        if not keep:
            return []
        e = self._ego
        return [[_r(p[0], 1), _r(p[1], 1)] for p in geo.world_to_ego((e["x"], e["y"]), e["yaw"], self._route[keep])]

    def _nav(self) -> Optional[Dict[str, Any]]:
        if self._route is None or self._route_cum is None:
            return None
        e = self._ego
        pts = geo.route_points_ahead(self._route, self._route_s, self._lookahead)
        pts_ego = geo.world_to_ego((e["x"], e["y"]), e["yaw"], pts)
        next_cmd = None
        for i in range(self._route_idx, len(self._route_options)):
            ahead = float(self._route_cum[i]) - self._route_s
            if ahead > 120.0:
                break
            if ahead >= 0.0 and self._route_options[i] not in _LANE_OPTIONS:
                next_cmd = {"command": self._route_options[i], "distance_m": _r(ahead, 1)}
                break
        total = float(self._route_cum[-1])
        return {
            "route_points_ego": [[_r(p[0], 1), _r(p[1], 1)] for p in pts_ego],
            "route_points_at_m": self._lookahead,
            "next_command": next_cmd,
            "progress_pct": _r(100.0 * self._route_s / max(total, 1e-6), 1),
            "distance_remaining_m": _r(total - self._route_s, 1),
            "lateral_offset_m": _r(self._route_lat, 2),
        }

    def _write_cameras(self, out_dir: Path, cams: Optional[List[str]], scale: float, suffix: str = "") -> List[str]:
        assert self._last_input is not None
        ids = [c["id"] for c in self._cameras]
        if isinstance(cams, str):
            cams = [cams]
        cams = list(cams) if cams else ids
        out_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for cam in cams:
            assert cam in ids, f"unknown camera {cam!r} (have {ids})"
            img = np.ascontiguousarray(self._last_input[cam][1][:, :, :3])
            if scale != 1.0:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            path = out_dir / f"{cam}{suffix}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 95] if suffix else [])
            files.append(str(path.resolve()))
        return files

    def _write_tfv6(self, out_dir: Path) -> None:
        """TransFuser's cameras stitched left to right (its training order), plus accumulated LiDAR/Radar
        when TFV6_LIDAR=1, for the TransFuser perception service. Not listed in the percept's files."""
        (out_dir / "TFV6_rgb.jpg").write_bytes(self._tfv6_jpeg())
        if self._lidar_buf is not None:
            lidar_f16, radar_f32 = self._lidar_buf.accumulated()
            np.savez_compressed(out_dir / "TFV6_lidar.npz", lidar=lidar_f16, radar=radar_f32)

    def _tfv6_jpeg(self) -> bytes:
        assert self._last_input is not None
        imgs = [np.ascontiguousarray(self._last_input[c["id"]][1][:, :, :3]) for c in self._tfv6_cameras]
        ok, buf = cv2.imencode(".jpg", np.concatenate(imgs, axis=1), [cv2.IMWRITE_JPEG_QUALITY, 90])
        assert ok
        return buf.tobytes()

    def _lidar_look(self) -> Dict[str, lidar_rig.LidarLook]:
        """This tick's LiDAR for a TransFuser call (build / burst keyword), in memory only. Without LiDAR nothing: the
        calls are what they were."""
        if self._lidar is None:
            return {}
        try:
            return {"lidar": self._lidar.look()}
        except Exception as e:                     # a look without it: the map says what is missing, the drive goes on
            print(f"[PROBE] LiDAR look failed: {e!r}", flush=True)
            return {"lidar": None}

    def _write_ego_state(self, out_dir: Path) -> None:
        st = self._sensor_state()
        ego = {k: st[k] for k in ("step", "sim_time", "ego_status", "pose_estimate")}
        ego["legend"] = ("ego sensors at this frame's tick (one tick = 0.05 s). imu_raw is CARLA's sensor frame: "
                         "x forward, y RIGHT, z up; gyroscope z > 0 = turning RIGHT. pose_estimate is GNSS + compass "
                         "in the CARLA world frame (left-handed, yaw clockwise), noisy (~0.5 m).")
        (out_dir / "ego.json").write_text(json.dumps(ego, indent=1))

    def _write_truth(self) -> None:
        """Ground truth for the post-drive review (TRUTH_LOG=1). Never in frames/."""
        if getattr(self, "hero_actor", None) is None:
            self.get_hero()
        tdir = self._out / "truth" / f"frame_{self.step:05d}"
        tdir.mkdir(parents=True, exist_ok=True)
        if self._sensors_only:
            # On sensors sessions, self._ego is the noisy GNSS estimate and self._route is the
            # sparse GPS plan. Temporarily compute _extract_state() against the TRUE hero transform
            # and dense world plan, then restore everything cleanly.
            tf = self.hero_actor.get_transform()
            vel = self.hero_actor.get_velocity()
            true_ego = {"x": float(tf.location.x), "y": float(tf.location.y),
                        "yaw": float(tf.rotation.yaw), "speed": float(math.hypot(vel.x, vel.y))}
            if self._truth_route is None and getattr(self, "_dense_world_plan", None):
                pts: List[Tuple[float, float]] = []
                for t_wp, _o in self._dense_world_plan:
                    p = (float(t_wp.location.x), float(t_wp.location.y))
                    if pts and math.hypot(p[0] - pts[-1][0], p[1] - pts[-1][1]) < 0.05:
                        continue
                    pts.append(p)
                if len(pts) >= 2:
                    self._truth_route = np.asarray(pts, dtype=np.float64)
                    self._truth_route_cum = geo.cumulative_arclength(self._truth_route)
            saved = (self._ego, self._route, self._route_cum, self._route_idx, self._route_s, self._route_lat)
            try:
                self._ego = true_ego
                if self._truth_route is not None:
                    self._route = self._truth_route
                    self._route_cum = self._truth_route_cum
                    self._route_idx, self._route_s, self._route_lat = geo.project_on_route(
                        self._truth_route, (true_ego["x"], true_ego["y"]), hint_idx=0, window=-1)
                st = self._extract_state()
            finally:
                self._ego, self._route, self._route_cum, self._route_idx, self._route_s, self._route_lat = saved
        else:
            st = self._extract_state()
        truth = {k: st[k] for k in ("step", "sim_time", "ego", "ego_body", "lane", "traffic_lights", "stop_signs",
                                    "actors", "parked_vehicles", "route_truth", "collisions")}
        if not truth.get("route_truth"):
            truth["route_truth"] = self._dense_route_true()
        truth["legend"] = ("ground truth at this tick. Ego frame = the TRUE pose: fwd metres ahead, left metres to "
                           "the left. ego.loc / ego.rot are CARLA world (left-handed, yaw clockwise). route_truth is "
                           "the dense route ahead in the true ego frame.")
        (tdir / "truth.json").write_text(json.dumps(truth, indent=1, default=str))
        if self._truth_dense:
            if self._truth_rig is None:
                self._truth_rig = DenseRig(CarlaDataProvider.get_world(), self.hero_actor, self._cameras, self._gt_dense_scale)
                self._truth_rig_step = self.step
            elif self.step > self._truth_rig_step:
                self._truth_rig.write(tdir, [c["id"] for c in self._cameras], self._frame)

    def _dense_route_true(self, step_m: float = 2.0, reach_m: float = 60.0) -> List[List[float]]:
        """The leaderboard's DENSE route ahead of the TRUE pose, in the true ego frame (training truth
        only: on the sensors track the driving view never sees the dense plan)."""
        plan = getattr(self, "_dense_world_plan", None)
        if not plan:
            return []
        tf = self.hero_actor.get_transform()
        xy = np.array([[p[0].location.x, p[0].location.y] for p in plan], dtype=float)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        cum = np.concatenate([[0.0], np.cumsum(seg)])
        i = int(np.argmin(np.hypot(xy[:, 0] - tf.location.x, xy[:, 1] - tf.location.y)))
        targets = cum[i] + step_m * np.arange(1, int(reach_m / step_m) + 1)
        targets = targets[targets <= cum[-1]]
        pts = [(float(np.interp(d, cum, xy[:, 0])), float(np.interp(d, cum, xy[:, 1]))) for d in targets]
        ego = geo.world_to_ego((tf.location.x, tf.location.y), tf.rotation.yaw, pts)
        return [[_r(float(q[0]), 2), _r(float(q[1]), 2)] for q in ego]

    def _record_truth_tick(self) -> None:
        if getattr(self, "hero_actor", None) is None:
            self.get_hero()
        if self._truth_traj is None:
            (self._out / "truth").mkdir(exist_ok=True)
            self._truth_traj = open(self._out / "truth" / "trajectory_true.jsonl", "a")
        tf = self.hero_actor.get_transform()
        v = self.hero_actor.get_velocity()
        self._truth_traj.write(json.dumps({
            "step": self.step, "t": _r(self._sim_time, 2), "x": _r(tf.location.x, 3), "y": _r(tf.location.y, 3),
            "yaw": _r(tf.rotation.yaw, 2), "speed": _r(math.hypot(v.x, v.y), 3), **self._last_control}) + "\n")
        if self.step % 20 == 0:
            self._truth_traj.flush()

    def _start_dense_rig(self) -> None:
        """Spawn the GT depth + instance-seg clones (reins/gt_dense.py). The hero is resolved
        here only to ATTACH sensors to it; nothing read off it reaches a reply. The clones deliver
        from the NEXT tick on, so the percept of the tick that spawned them carries no arrays."""
        if getattr(self, "hero_actor", None) is None:
            self.get_hero()
        self._dense_rig = DenseRig(CarlaDataProvider.get_world(), self.hero_actor, self._cameras, self._gt_dense_scale)
        self._dense_rig_step = self.step

    # ------------------------------------------------------------------ the ego's own body
    def _check_ego_body(self) -> None:
        """Once per privileged run, confirm config's `ego:` is the car actually spawned.

        The footprint is now quoted to the driver and used for clearance arithmetic, so a stale
        config is worse than no config: it would be confidently wrong. Only a privileged session
        can read the real bounding box, and a sensors session inherits the guarantee because the
        leaderboard spawns the same hero at both levels. Warn rather than fail -- losing a scored
        route to a 2 cm discrepancy is the worse trade -- and never let this reach a reply.
        """
        if getattr(self, "_body_checked", False):
            return
        self._body_checked = True
        bb = self.hero_actor.bounding_box
        real = {"front_m": bb.location.x + bb.extent.x, "rear_m": bb.extent.x - bb.location.x,
                "half_width_m": bb.extent.y}
        off = {k: round(real[k] - self._ego_body[k], 3) for k in real}
        if max(abs(v) for v in off.values()) > 0.05:
            msg = (f"config ego: {self._ego_body} does not match the spawned "
                   f"{self.hero_actor.type_id} {({k: round(v, 3) for k, v in real.items()})} "
                   f"(off by {off}); clearances reported to the driver will be wrong by that much")
            print(f"WARNING: {msg}", flush=True)
        self._log({"event": "ego_body_check", "type_id": self.hero_actor.type_id,
                   "config": self._ego_body, "measured": {k: round(v, 4) for k, v in real.items()},
                   "off_m": off})

    def _footprint(self) -> Dict[str, Any]:
        """How big the car is and where its cameras sit. Identical at both access levels.

        This is not world state: it is the vehicle the driver is driving, known before the route
        starts, and a human driver would be told it by sitting in the car. Withholding it is what
        made every distance in a reply ambiguous -- they are all measured from the ego ORIGIN, and
        a driver that believes it is a point spends its own bodywork as clearance.
        """
        b = self._ego_body
        return {
            **{k: _r(v, 2) for k, v in b.items()},
            "corners_ego": [[_r(f, 2), _r(l, 2)] for f, l in
                            geo.footprint_corners(b["front_m"], b["rear_m"], b["half_width_m"])],
            "note": ("every ego-frame distance in a reply is to the ego ORIGIN, not to the "
                     "bodywork: subtract the extent on that side before calling it clearance"),
            "cameras": [{"id": c["id"], "x": c["x"], "y": c["y"], "yaw_deg": c["yaw"], "fov_deg": c["fov"]}
                        for c in self._cameras],
            "camera_frame": "CARLA vehicle frame: x forward, y RIGHT, yaw clockwise (ego bearing = -yaw)",
        }

    def _plan_ego(self) -> Optional[np.ndarray]:
        """The plan in flight, expressed in the CURRENT ego frame, or None if nothing is running."""
        if self._mode != "plan" or self._plan_world is None or self._ego is None:
            return None
        e = self._ego
        return geo.world_to_ego((e["x"], e["y"]), e["yaw"], self._plan_world)

    def _clearance(self, cmd: Dict[str, Any]) -> Dict[str, Any]:
        """Body-to-point clearance for points the DRIVER supplies, now and over a path.

        Access-safe by construction, and it must stay that way: every input is either the driver's
        own estimate of where something is or the ego's own dimensions from config. Nothing here
        reads `hero_actor`, the world, the map or the scenario, so it tells a sensors session
        nothing it did not already believe -- it only does the arithmetic correctly. Do NOT be
        tempted to snap the points to real actors on a privileged run: the two levels would then
        answer differently and the number would stop being comparable across a benchmark.
        """
        b = self._ego_body
        f, r, w = b["front_m"], b["rear_m"], b["half_width_m"]
        raw_pts = cmd.get("points") or []
        pts = np.asarray(raw_pts, dtype=np.float64).reshape(-1, 2)
        assert len(pts) == 0 or np.all(np.isfinite(pts)), "clearance: points must be finite"
        given = cmd.get("waypoints")
        if given is not None:
            path, source = np.asarray(given, dtype=np.float64).reshape(-1, 2), "given"
            assert len(path) == 0 or np.all(np.isfinite(path)), "clearance: waypoints must be finite"
        else:
            path, source = self._plan_ego(), "in_flight"
        if path is None or len(path) < 1:
            path, source = None, None

        out: Dict[str, Any] = {"ego_body": {k: _r(v, 2) for k, v in b.items()}, "plan": source,
                               "points": []}
        for pt in pts:
            entry: Dict[str, Any] = {"point_ego": [_r(pt[0], 2), _r(pt[1], 2)],
                                     "now_m": _r(geo.point_clearance(f, r, w, pt), 2)}
            if path is not None:
                sw = geo.sweep_clearance(f, r, w, path, pt)
                entry["along_plan"] = {"min_m": _r(sw["min_m"], 2),
                                       "at_station_m": _r(sw["at_station_m"], 1)}
            out["points"].append(entry)
        if path is not None:
            out["swept"] = {k: _r(v, 2) for k, v in geo.swept_bounds(f, r, w, path).items()}
        out["legend"] = ("clearance is from the BODYWORK: 0 is touching and negative means the "
                         "point is inside the car. `now_m` is at the current pose; `along_plan` is "
                         "the closest the body comes while following the path, which is what "
                         "catches a rear corner swinging into something the nose has passed. The "
                         "path is the one asked for, not the one the controller will track (it "
                         "lags ~0.2 m), so leave margin.")
        return out

    def _percept(self, cmd: Dict[str, Any], *, skip_map: bool = False) -> Dict[str, Any]:
        """One round trip's worth of perception: the observation plus this tick's camera images.

        Purely a composition of the existing access-correct builders -- `_sensor_observe` vs
        `_observe`, and cameras, which are Bench2Drive-eligible at both levels -- so it cannot widen
        what a sensors session sees. Keep it that way: anything added here must be routed through a
        builder that already branches on `_sensors_only`, never read off `hero_actor` or the world.
        """
        cams = cmd.get("cams", self._percept_cams)
        if isinstance(cams, str):
            cams = [cams]
        elif cams is not None:
            cams = list(cams)
        # Image scale is NOT a driver argument: it is the harness's cost/detail control, and a
        # driver-supplied value silently overrode whatever the config asked for, so it could not be
        # varied experimentally at all. Set it in config.yaml; a `scale` in the command is ignored.
        scale = self._percept_scale
        k = int(cmd.get("k", self._nearest_k))
        out_dir = self._out / "frames" / f"frame_{self.step:05d}"
        files = self._write_cameras(out_dir, cams, scale)
        names = [Path(f).name for f in files]
        if self._full_res_frames:
            full_names = [Path(f).name for f in self._write_cameras(out_dir, cams, 1.0, suffix="_full")]
            if not self._tok.selective_cams:
                names += full_names
        if self._dense_rig is not None and self.step > self._dense_rig_step:
            names += self._dense_rig.write(out_dir, cams or [c["id"] for c in self._cameras], self._frame)
        if self._tfv6_cameras:
            self._write_tfv6(out_dir)
        names += self._write_extra_percept(out_dir)
        draft: Optional[List[str]] = None
        if self._map_builder is not None and not skip_map:
            draft = self._draft_map(out_dir)
            if (out_dir / "lights_sheet.png").is_file() and "lights_sheet.png" not in names:
                names.append("lights_sheet.png")
        if self._ego_state_file and self._sensors_only:
            self._write_ego_state(out_dir)
        if self._truth_log:
            try:
                self._write_truth()
            except Exception:  # never break the driver's look over the hidden log; say why
                print(f"[PROBE] truth log failed at step {self.step}:\n{traceback.format_exc(limit=4)}", flush=True)
        # The directory once, then bare filenames. Absolute paths repeated per camera cost ~115
        # tokens a reply and, on a track where nothing is evicted, are re-read on every later turn;
        # this is ~45. The driver joins dir + name, which its file reader needs anyway because its
        # working directory is not the session.
        out = {
            "observe": self._sensor_observe() if self._sensors_only else self._observe(k),
            "frames_dir": str(out_dir.resolve()),
            "files": names,
            "camera_model": str(self._camera_model_path),
        }
        if draft is not None:
            out["map"] = draft                       # a list of lines: one per row of the JSON reply
        elif self._map_builder is not None and skip_map:
            out["map_skipped"] = (
                "Draft map skipped on routine ticks wakeup; inspect cameras and resume autopilot cruise, "
                "or call percept for a full fused draft text map."
            )
        # Looking IS the moment a clearance belief is formed, so answering it here costs no extra
        # round trip. Same builder, same access guarantees; it reads only driver-supplied points.
        if cmd.get("points"):
            out["clearance"] = self._clearance(cmd)
        return out

    # ------------------------------------------------------------------ map-first sessions (config text_map)
    def _write_extra_percept(self, out_dir: Path) -> List[str]:
        """Hook for subclasses (AlpaSim) to write extra per-frame inputs before map building."""
        return []

    def _draft_map(self, out_dir: Path) -> List[str]:
        """The draft text map of this tick, from the session's own cameras. Built once per tick."""
        if self._map_rows[0] != self.step:
            missing = [c for c in self._map_cams if not (out_dir / f"{c}_full.jpg").exists()]
            if missing:
                self._write_cameras(out_dir, missing, 1.0, suffix="_full")
            assert self._ego is not None
            rows = self._map_builder.build(out_dir, self.step, self._ego["speed"], self._nav(), self._sim_time,
                                           route_nodes=self._route_nodes(), **self._lidar_look())
            self._map_rows = (self.step, rows)
        return self._map_rows[1]

    def _check_map(self, name: str, given: Any, checked: Any = None) -> Optional[str]:
        """Why a moving command may not run yet, or None. It needs the driver's refined map of the
        current tick, which needs a look at this tick."""
        self._map_accepted = None
        how = ("percept, compare its `map` with the camera images, correct it with code (lib/textmap.py), save() it, "
               "read it, and pass its path as map=...")
        if not str(given or "").strip():
            return f"{name} needs map=<path of your refined map of step {self.step}>. First: {how}"
        if self._map_rows[0] != self.step:
            return f"{name}: you have not looked at step {self.step} yet, so there is no map of it to refine. First: {how}"
        if self._tok.draft_fastpath and str(given).strip().lower() == "draft":
            chk = " ".join(str(checked or "").split())
            if not chk:
                return (f'{name}: map="draft" requires checked="...": say which camera views you compared the draft '
                        "with and what you found")
            draft_path = self._out / "frames" / f"frame_{self.step:05d}" / "map.json"
            if not draft_path.is_file():
                return f"{name}: draft map.json missing for step {self.step}"
            data = json.loads(draft_path.read_text(errors="replace"))
            tm = textmap.TextMap(data)
            tm.data["checked"] = chk
            rendered = tm.text() + "\n"
            self._map_accepted = {".txt": rendered, ".json": json.dumps(tm.data, indent=1)}
            return None
        path = Path(str(given))
        path = (path if path.is_absolute() else self._map_dir / path).resolve()
        if self._map_dir not in path.parents:
            return f"map={given} is not in your code dir ({self._map_dir})"
        if not path.is_file() or path.stat().st_size > _MAP_MAX_BYTES:
            return f"map={given}: no such file, or larger than {_MAP_MAX_BYTES} bytes"
        text = path.read_text(errors="replace")
        head = re.match(r"\s*MAP step=(\d+)\b", text)
        if head is None:
            return f"map={given} does not start with `MAP step=<n>`: is it the text map (.txt) that textmap's save() wrote?"
        if int(head.group(1)) != self.step:
            return (f"map={given} is of step {int(head.group(1))} and the car is now at step {self.step}: the scene has "
                    f"moved on. Look again: {how}")
        if not re.search(r"^CHECKED:\s*\S", text, re.M):
            return (f"map={given} is a draft: it has no `CHECKED: ...` line saying which camera views you compared it with "
                    "and what you found (save(checked=...) writes it)")
        rows = {" ".join(row.split()) for row in text.splitlines()}
        gone = [z for z in self._map_builder.zone_lines if " ".join(z.split()) not in rows]
        if gone:
            return (f"map={given}: the STOP ZONES part was changed or left out. Those places are measured and fixed; a refined map keeps "
                    f"these lines as they are, and what you disagree with goes in a note. Missing: {' | '.join(g.strip() for g in gone)}")
        self._map_accepted = {".txt": text}
        data = path.with_suffix(".json")
        if data.is_file() and data.resolve().parent == path.parent and data.stat().st_size <= 10 * _MAP_MAX_BYTES:
            self._map_accepted[".json"] = data.read_text(errors="replace")
        return None

    def _archive_map(self) -> None:
        """Keep the refined map a command really ran with, as maps/step_<n>.txt and .json."""
        for suffix, text in (self._map_accepted or {}).items():
            (self._out / "maps" / f"step_{self.step:05d}{suffix}").write_text(text)
        self._map_accepted = None

    # ------------------------------------------------------------------ sensors-only views
    def _sensor_state(self) -> Dict[str, Any]:
        """Raw Bench2Drive-eligible ego sensors plus what is derived from them. Nothing else."""
        inp = self._last_input
        assert inp is not None and self._ego is not None
        lat, lon, alt = (float(v) for v in inp["GPS"][1][:3])
        imu = [float(v) for v in inp["IMU"][1]]
        return {
            "step": self.step,
            "sim_time": _r(self._sim_time, 2),
            "ego_status": {
                "speed_mps": _r(self._ego["speed"], 3),
                "accel_fwd_mps2": _r(imu[0], 3),
                "accel_left_mps2": _r(-imu[1], 3),  # IMU frame is CARLA's: y points RIGHT
                "imu_raw": {"accelerometer_xyz": [_r(v, 4) for v in imu[0:3]],
                            "gyroscope_xyz_rad_s": [_r(v, 4) for v in imu[3:6]],
                            "compass_rad": _r(imu[6], 5),
                            "frame": "CARLA sensor frame: x forward, y right, z up"},
                "gnss": {"lat": lat, "lon": lon, "alt": _r(alt, 2)},
            },
            "pose_estimate": {
                "x": _r(self._ego["x"], 2), "y": _r(self._ego["y"], 2), "yaw_deg": _r(self._ego["yaw"], 2),
                "source": "GNSS + compass (noisy), CARLA world frame: left-handed, yaw clockwise",
            },
            "nav": self._nav(),
            "ego_body": self._footprint(),
            "cameras": [c["id"] for c in self._cameras],
        }

    def _sensor_observe(self) -> Dict[str, Any]:
        st = self._sensor_state()
        es = st["ego_status"]
        obs: Dict[str, Any] = {
            "step": st["step"],
            "ego": {"speed_mps": es["speed_mps"], "accel_fwd_mps2": es["accel_fwd_mps2"],
                    "accel_left_mps2": es["accel_left_mps2"]},
            "nav": st["nav"],
            "cameras": st["cameras"],
            **(self._info_view() if self._info_extras else {}),
        }
        if not (self._tok.lean_probe and self._legend_sent):
            obs["legend"] = ("sensors access: the scene is only in the cameras (percept). Route points are in the "
                             "ego frame (fwd ahead, left to the LEFT), from the leaderboard's sparse GPS plan and a "
                             "noisy GNSS pose estimate, so treat them as approximate. Distances are to the ego "
                             f"ORIGIN: your body reaches {self._ego_body['front_m']:.2f} m ahead of it, "
                             f"{self._ego_body['rear_m']:.2f} m behind and {self._ego_body['half_width_m']:.2f} m "
                             "each side, so subtract that before calling a distance clearance "
                             "(`clearance points=[[fwd,left],...]`, or points= on percept)")
            self._legend_sent = True
        return obs

    # ------------------------------------------------------------------ privileged views
    def _lane_info(self) -> Optional[Dict[str, Any]]:
        world_map = CarlaDataProvider.get_map()
        wp = world_map.get_waypoint(self.hero_actor.get_location(), project_to_road=True, lane_type=carla.LaneType.Driving)
        if wp is None:
            return None

        def same_direction_driving(other) -> bool:
            return other is not None and other.lane_type == carla.LaneType.Driving and other.lane_id * wp.lane_id > 0

        wtf = wp.transform
        e = self._ego
        offset = geo.world_to_ego((wtf.location.x, wtf.location.y), wtf.rotation.yaw, np.array([[e["x"], e["y"]]]))[0]
        return {
            "road_id": wp.road_id,
            "lane_id": wp.lane_id,
            "is_junction": bool(wp.is_junction),
            "lane_width_m": _r(wp.lane_width),
            "offset_from_center_m": _r(offset[1]),  # + = ego is left of the lane centre
            "heading_error_deg": _r(self._yaw_rel_ccw(wtf.rotation.yaw) * -1.0, 1),  # + = ego rotated left of lane
            "lane_change_allowed": str(wp.lane_change),
            "left_lane_same_direction": same_direction_driving(wp.get_left_lane()),
            "right_lane_same_direction": same_direction_driving(wp.get_right_lane()),
        }

    def _actors(self, radius: float) -> List[Dict[str, Any]]:
        world = CarlaDataProvider.get_world()
        hero = self.hero_actor
        hero_loc = hero.get_location()
        e = self._ego
        out = []
        behaviours = px.actor_behaviours(self._scenario) if self._extras else {}
        for actor in world.get_actors():
            tid = actor.type_id
            if actor.id == hero.id or not tid.startswith(_ACTOR_PREFIXES):
                continue
            tf = actor.get_transform()
            dist = tf.location.distance(hero_loc)
            if dist > radius:
                continue
            fwd, left = self._ego_frame(tf.location.x, tf.location.y)
            vel = actor.get_velocity()
            v_fwd, v_left = geo.vec_world_to_ego(e["yaw"], (vel.x, vel.y))
            ext = actor.bounding_box.extent
            out.append({
                "id": int(actor.id),
                "type_id": tid,
                "kind": "vehicle" if tid.startswith("vehicle.") else "walker" if tid.startswith("walker.") else "static",
                "distance_m": _r(dist, 1),
                "ego": {"fwd": _r(fwd, 1), "left": _r(left, 1), "v_fwd": _r(v_fwd, 1), "v_left": _r(v_left, 1),
                        "yaw_rel_deg": _r(self._yaw_rel_ccw(tf.rotation.yaw), 0)},
                "speed_mps": _r(math.hypot(vel.x, vel.y), 1),
                "length_m": _r(2 * ext.x, 1),
                "width_m": _r(2 * ext.y, 1),
                "loc": _vec(tf.location),
                "rot": _rot(tf.rotation),
                "velocity": _vec(vel),
                **({"about": px.describe_actor(actor, behaviours)} if self._extras else {}),
            })
        return sorted(out, key=lambda a: a["distance_m"])

    def _parked_vehicles(self, radius: float, actors: List[Dict[str, Any]]) -> List[Tuple[float, float, float, float, float]]:
        """Level (map-baked) vehicle boxes near the ego as (fwd, left, yaw_rel_ccw_deg, half_len, half_wid).
        get_level_bbs also returns spawned actors, so boxes that coincide with a live actor (or the
        ego) are dropped. The radius is 3D like _actors', which drops scenario actors parked
        underground (z ~ -500) before they trigger."""
        world = CarlaDataProvider.get_world()
        hero_loc = self.hero_actor.get_location()
        live = np.array([[a["loc"][0], a["loc"][1]] for a in actors] + [[hero_loc.x, hero_loc.y]])
        out = []
        for name in _PARKED_LABELS:
            label = getattr(carla.CityObjectLabel, name, None)
            if label is None:
                continue
            try:
                boxes = world.get_level_bbs(label)
            except RuntimeError:
                continue
            for bb in boxes:
                loc = bb.location
                if loc.distance(hero_loc) > radius:
                    continue
                if np.min(np.hypot(live[:, 0] - loc.x, live[:, 1] - loc.y)) < 1.5:
                    continue
                fwd, left = self._ego_frame(loc.x, loc.y)
                out.append((fwd, left, self._yaw_rel_ccw(bb.rotation.yaw), float(bb.extent.x), float(bb.extent.y)))
        return out

    def _traffic_lights(self, radius: float) -> List[Dict[str, Any]]:
        world = CarlaDataProvider.get_world()
        hero = self.hero_actor
        hero_loc = hero.get_location()
        affecting = hero.get_traffic_light()
        out = []
        for tl in world.get_actors().filter("*traffic_light*"):
            if not isinstance(tl, carla.TrafficLight):
                continue
            loc = tl.get_transform().location
            dist = loc.distance(hero_loc)
            if dist > radius:
                continue
            fwd, left = self._ego_frame(loc.x, loc.y)
            stop_line, on_route = None, None
            for swp in tl.get_stop_waypoints():
                sl = swp.transform.location
                ahead = self._route_ahead_distance((sl.x, sl.y), swp.transform.rotation.yaw, max_offset_m=2.5)
                if ahead is not None and (on_route is None or ahead < on_route):
                    on_route = ahead
                    stop_line = [_r(v, 1) for v in self._ego_frame(sl.x, sl.y)]
            out.append({
                "id": int(tl.id),
                "state": str(tl.state),
                "distance_m": _r(dist, 1),
                "ego": {"fwd": _r(fwd, 1), "left": _r(left, 1)},
                "affects_ego": affecting is not None and affecting.id == tl.id,
                "stop_line_on_route_ahead_m": on_route,
                "stop_line_ego": stop_line,
            })
        return sorted(out, key=lambda t: t["distance_m"])

    def _stop_signs(self, radius: float) -> List[Dict[str, Any]]:
        world = CarlaDataProvider.get_world()
        hero_loc = self.hero_actor.get_location()
        out = []
        for sign in world.get_actors().filter("*stop*"):
            tf = sign.get_transform()
            dist = tf.location.distance(hero_loc)
            if dist > radius:
                continue
            trigger = tf.transform(sign.trigger_volume.location)
            ext = sign.trigger_volume.extent
            fwd, left = self._ego_frame(tf.location.x, tf.location.y)
            out.append({
                "id": int(sign.id),
                "distance_m": _r(dist, 1),
                "ego": {"fwd": _r(fwd, 1), "left": _r(left, 1)},
                "trigger_ego": [_r(v, 1) for v in self._ego_frame(trigger.x, trigger.y)],
                "trigger_on_route_ahead_m": self._route_stop_ahead((trigger.x, trigger.y), (ext.x, ext.y)),
            })
        return sorted(out, key=lambda s: s["distance_m"])

    def _extract_state(self) -> Dict[str, Any]:
        hero = self.hero_actor
        tf = hero.get_transform()
        actors = self._actors(self._state_radius)
        parked = self._parked_vehicles(self._state_radius, actors)
        return {
            "step": self.step,
            "sim_time": _r(self._sim_time, 2),
            "ego": {
                "loc": _vec(tf.location),
                "rot": _rot(tf.rotation),
                "velocity": _vec(hero.get_velocity()),
                "acceleration": _vec(hero.get_acceleration()),
                "speed_mps": _r(self._ego["speed"]),
                "speed_limit_mps": _r(hero.get_speed_limit() / 3.6, 1),
                "length_m": _r(2 * hero.bounding_box.extent.x, 1),
                "width_m": _r(2 * hero.bounding_box.extent.y, 1),
            },
            "ego_body": self._footprint(),
            "lane": self._lane_info(),
            "nav": self._nav(),
            "traffic_lights": self._traffic_lights(self._state_radius),
            "stop_signs": self._stop_signs(self._state_radius),
            "actors": actors,
            "parked_vehicles": [
                {"ego": {"fwd": _r(f, 1), "left": _r(l, 1), "yaw_rel_deg": _r(y, 0)}, "length_m": _r(2 * hl, 1), "width_m": _r(2 * hw, 1)}
                for f, l, y, hl, hw in parked
            ],
            "collisions": self._recent_collisions(5),
            "score": self._live_score(detail=False),
            "route_truth": self._route_truth(),
        }

    def _route_truth(self) -> Optional[List[List[float]]]:
        """The DENSE route ahead in the ego frame, sampled every `route_truth.step_m` out to
        `reach_m`: [[fwd, left], ...].

        Privileged only, and deliberately not part of the driving view -- it exists to LABEL what
        the road actually does, so a run can be scored on whether it saw the geometry. The sparse
        `nav.route_points_ego` is what a driver reasons from on either track; this is the answer
        sheet. `_build_route` already keeps the dense plan when privileged (the sensors track only
        ever has the downsampled GPS one), so there is nothing to compute beyond resampling it.
        """
        if self._sensors_only or self._route is None or self._route_cum is None:
            return None
        e = self._ego
        assert e is not None
        n = int(self._truth_reach / self._truth_step)
        dists = [self._truth_step * (i + 1) for i in range(n)]
        pts = geo.route_points_ahead(self._route, self._route_s, dists)
        pts_ego = geo.world_to_ego((e["x"], e["y"]), e["yaw"], pts)
        return [[_r(float(p[0]), 2), _r(float(p[1]), 2)] for p in pts_ego]

    def _observe(self, k: int) -> Dict[str, Any]:
        """The compact per-decision view: everything needed for the next plan, nothing else."""
        st = self._extract_state()
        lights = [
            {key: t[key] for key in ("state", "affects_ego", "stop_line_on_route_ahead_m", "stop_line_ego")}
            for t in st["traffic_lights"] if t["affects_ego"] or t["stop_line_on_route_ahead_m"] is not None
        ]
        signs = [
            {"trigger_on_route_ahead_m": s["trigger_on_route_ahead_m"], "trigger_ego": s["trigger_ego"]}
            for s in st["stop_signs"] if s["trigger_on_route_ahead_m"] is not None
        ]
        actors = [
            {"id": a["id"], "kind": a["kind"], **a["ego"], "len": a["length_m"], "wid": a["width_m"],
             **(a.get("about") or {})}
            for a in st["actors"][:k]
        ]
        shown = {a["id"] for a in actors}
        present = {a["id"] for a in st["actors"]}
        left_list = [{"id": i, "why": ("still present, now beyond the k nearest (raise k to see it)" if i in present
                                       else "no longer within range: it left or was removed")}
                     for i in sorted(self._prev_shown_ids - shown)]
        self._prev_shown_ids = shown
        parked = sorted(st["parked_vehicles"], key=lambda p: math.hypot(p["ego"]["fwd"], p["ego"]["left"]))[:k]
        return {
            "step": st["step"],
            "ego": {key: st["ego"][key] for key in ("speed_mps", "speed_limit_mps", "length_m", "width_m")},
            "lane": st["lane"],
            "nav": st["nav"],
            "traffic_lights_relevant": lights,
            "stop_signs_on_route": signs,
            "actors_nearest": actors,
            "actors_beyond_k": max(0, len(st["actors"]) - len(actors)),
            **({"left_the_list": left_list} if left_list else {}),
            **(self._extras_view(st) if self._extras else {}),
            "parked_nearest": [p["ego"] | {"len": p["length_m"], "wid": p["width_m"]} for p in parked],
            "legend": "ego frame: fwd = metres ahead, left = metres to the LEFT, v_* in m/s, yaw_rel_deg + = turned left",
        }

    # ------------------------------------------------------------------ privileged extras
    def _extras_view(self, st: Dict[str, Any]) -> Dict[str, Any]:
        """rules + scenarios for the observe reply; a failure here is reported, never raised."""
        out: Dict[str, Any] = {}
        for key, fn in (("rules", lambda: self._rules(st)), ("scenarios", self._scenarios)):
            try:
                out[key] = fn()
            except Exception as exc:  # noqa: BLE001
                out[key] = {"error": repr(exc)[:200]}
        return out

    def _rules(self, st: Dict[str, Any]) -> Dict[str, Any]:
        """The scorer's rules, with the live state it is judging you on."""
        stops = [s for s in st["stop_signs"] if s["trigger_on_route_ahead_m"] is not None]
        nearest = min(stops, key=lambda s: s["trigger_on_route_ahead_m"]) if stops else None
        stop = {"rule": px.RULES_TEXT["stop_sign"], "scorer_state": px.stop_check(self._scenario)}
        if nearest is not None:
            tx, ty = nearest["trigger_ego"]
            stop["next_on_route"] = {"trigger_ego": nearest["trigger_ego"], "trigger_ahead_m": nearest["trigger_on_route_ahead_m"],
                                     "origin_to_trigger_m": _r(math.hypot(tx, ty), 1),
                                     "inside_counting_radius": math.hypot(tx, ty) <= 4.0}
        emergency = [{"id": a["id"], "type": a["type_id"], **{k: a["ego"][k] for k in ("fwd", "left", "v_fwd")},
                      "same_lane": abs(a["ego"]["left"]) < 1.8}
                     for a in st["actors"] if (a.get("about") or {}).get("emergency")]
        return {"stop_sign": stop, "traffic_light": {"rule": px.RULES_TEXT["traffic_light"]},
                "emergency_vehicle": {"rule": px.RULES_TEXT["emergency_vehicle"], "nearby": emergency},
                "collisions": px.RULES_TEXT["collisions"]}

    def _info_view(self) -> Dict[str, Any]:
        """Camera tracks with info_extras: static scorer rules text only. No live scorer state,
        no private route-XML scenarios and nothing about other actors: those are privileged."""
        rules = {key: px.RULES_TEXT[key] for key in ("stop_sign", "traffic_light", "emergency_vehicle", "collisions", "min_speed")}
        return {"rules": rules}

    def _scenarios(self) -> List[Dict[str, Any]]:
        def ahead(xy, yaw=None):
            return self._route_ahead_distance(xy, yaw, max_offset_m=40.0)
        try:
            return px.scenarios_on_route(self._scenario, ahead, self._scenario_lookahead)
        except Exception as exc:  # never let a reporting aid break a drive
            return [{"error": repr(exc)[:200]}]

    def _predict(self, cmd: Dict[str, Any], check: bool) -> Dict[str, Any]:
        wps = np.asarray(cmd["waypoints"], dtype=np.float64)
        assert wps.ndim == 2 and wps.shape[1] == 2 and len(wps) >= 2, "waypoints must be [[fwd,left], ...] with >= 2 points"
        assert np.all(np.isfinite(wps)), "waypoints must be finite"
        ticks = int(cmd.get("ticks", 40))
        assert 1 <= ticks <= 200, "ticks must be 1..200"
        ts = cmd.get("target_speed")
        ts_val = None if ts is None else float(ts)
        if ts_val is not None:
            assert math.isfinite(ts_val), "target_speed must be finite"
        e = self._ego
        pred = self._motion.predict(wps, e["speed"], ts_val, self._plan_interval_s, ticks)
        out = {k: v for k, v in pred.items() if k != "poses"}
        every = max(1, ticks // 10)
        out["poses"] = [p for i, p in enumerate(pred["poses"]) if (i + 1) % every == 0 or i == len(pred["poses"]) - 1]
        out["legend"] = ("predicted from the measured controller model: fwd/left in the ego frame NOW; band_m is the "
                         "95th-percentile sideways tracking error measured at that speed and curvature. It covers "
                         "SIDEWAYS error only: on tight arcs the real heading can diverge well beyond the plan's")
        out["warnings"] = self._plan_warnings(wps, pred)
        if not check:
            return out
        b = self._ego_body
        if self._sensors_only:
            # Camera tracks: the obstacles are the driver's own estimates; nothing comes from ground truth.
            obs = cmd.get("obstacles")
            assert obs, ("plan_check on this track needs obstacles=[[fwd,left,length,width],...] or "
                         "[[fwd,left,length,width,v_fwd,v_left,yaw_rel_deg],...] from your own perception")
            others = []
            for i, o in enumerate(obs):
                o = [float(v) for v in o]
                assert len(o) in (4, 6, 7), "each obstacle is [fwd,left,length,width] (+ [v_fwd,v_left] (+ yaw_rel_deg))"
                assert all(math.isfinite(v) for v in o), "obstacle entries must be finite"
                assert o[2] > 0.0 and o[3] > 0.0, "obstacle length and width must be > 0"
                vf, vl = (o[4], o[5]) if len(o) >= 6 else (0.0, 0.0)
                yaw = o[6] if len(o) == 7 else 0.0
                others.append((i, "your obstacle", "unknown", o[0], o[1], vf, vl, yaw, o[2] / 2, o[3] / 2))
        else:
            st = self._extract_state()
            others = [(a["id"], a.get("about", {}).get("type", a["type_id"]), a.get("about", {}).get("reacts_to_you", ""),
                       a["ego"]["fwd"], a["ego"]["left"], a["ego"]["v_fwd"], a["ego"]["v_left"], a["ego"]["yaw_rel_deg"],
                       a["length_m"] / 2, a["width_m"] / 2) for a in st["actors"] if a["distance_m"] <= 60]
            others += [(None, "parked vehicle", "n/a", p["ego"]["fwd"], p["ego"]["left"], 0.0, 0.0, p["ego"]["yaw_rel_deg"],
                        p["length_m"] / 2, p["width_m"] / 2) for p in st["parked_vehicles"]
                       if math.hypot(p["ego"]["fwd"], p["ego"]["left"]) <= 60]
        rows = []
        t0_pose = {"t": 0.0, "fwd": 0.0, "left": 0.0, "yaw_rel_deg": 0.0, "speed": e["speed"], "band_m": 0.0}
        check_poses = [t0_pose] + list(pred["poses"])
        t_first = 0.0
        for oid, typ, reacts, f0, l0, vf, vl, yaw, hl, hw in others:
            best = (math.inf, math.inf, None, 0.0, None)  # (worst_case, raw_d, t, band_m, pose)
            for p in check_poses:
                ego_box = box_corners(p["fwd"], p["left"], p["yaw_rel_deg"], b["front_m"], b["half_width_m"], rear=b["rear_m"])
                oth = box_corners(f0 + vf * p["t"], l0 + vl * p["t"], yaw, hl, hw)
                d = poly_distance(ego_box, oth)
                wc = d - p["band_m"]
                if wc < best[0] - 1e-9 or (abs(wc - best[0]) <= 1e-9 and d < best[1]):
                    best = (wc, d, p["t"], p["band_m"], p)
            if best[2] is None:
                continue
            p = best[4]
            # where the other is, seen from the ego's predicted pose at the closest moment
            dx, dy = f0 + vf * p["t"] - p["fwd"], l0 + vl * p["t"] - p["left"]
            h = math.radians(p["yaw_rel_deg"])
            rf, rl = dx * math.cos(h) + dy * math.sin(h), -dx * math.sin(h) + dy * math.cos(h)
            side = ("left" if rl > 0 else "right") if abs(rl) > b["half_width_m"] else ("ahead" if rf > 0 else "behind")
            rows.append({"id": oid, "type": typ, "reacts_to_you": reacts, "min_clearance_m": _r(best[1], 2),
                         "at_t_s": best[2], "worst_case_m": _r(best[0], 2), "side": side,
                         "trend": "closest now, opening" if best[2] <= t_first + 1e-6 else "closing"})
        rows.sort(key=lambda r: r["worst_case_m"])
        out["clearances"] = rows[:12]
        out["worst_case_m"] = rows[0]["worst_case_m"] if rows else None
        out["binding"] = self._binding(rows)
        out["check_legend"] = ("body-to-body clearance over the burst, others extrapolated at their current velocity "
                               "(which a vehicle that reacts to you will not keep); worst_case_m subtracts your band_m. "
                               "Below 0 means the measured tracking error alone could make contact. side = where it is "
                               "from your predicted pose at the closest moment; trend 'closest now' means the minimum "
                               "is at the first step and the gap only grows")
        return out

    @staticmethod
    def _binding(rows: List[Dict[str, Any]]) -> Optional[str]:
        """One line on which constraint binds and which way to move, from plan_check rows."""
        tight = [r for r in rows if r["worst_case_m"] < 0.5]
        if not tight:
            return None
        r = tight[0]
        sides = {t["side"] for t in tight}
        if {"left", "right"} <= sides:
            return (f"pinched: worst_case under 0.5 m on BOTH sides ({len(tight)} constraints); no sideways shift "
                    "clears both -- change the timing or speed, or wait for one to move")
        move = {"left": "shift the path RIGHT", "right": "shift the path LEFT",
                "ahead": "slow down or stop earlier", "behind": "keep moving or speed up"}[r["side"]]
        label = r["type"] if r["id"] is None else f"{r['type']} {r['id']}"
        return f"{label} on your {r['side']} binds (worst_case {r['worst_case_m']} m at {r['at_t_s']} s): {move}"

    def _plan_warnings(self, wps: np.ndarray, pred: Dict[str, Any]) -> List[str]:
        out = []
        if pred.get("beyond_measured"):
            out.append("beyond_measured: this plan is tighter than any arc the controller was measured on, so band_m "
                       "is an extrapolation and probably too small")
        poses = pred["poses"]
        if poses:
            end_yaw = poses[-1]["yaw_rel_deg"]
            d = np.diff(np.vstack([[0.0, 0.0], wps]), axis=0)
            plan_end = math.degrees(math.atan2(d[-1][1], d[-1][0]))
            if not pred.get("reaches_plan_end") and abs(geo.wrap_deg(end_yaw - plan_end)) > 10:
                out.append(f"the burst ends mid-manoeuvre, turned {end_yaw:.0f} deg while the plan ends at "
                           f"{plan_end:.0f} deg: use more ticks, or a plan whose early points already straighten")
            pts = np.vstack([[0.0, 0.0], wps])
            hd = np.arctan2(np.diff(pts[:, 1]), np.diff(pts[:, 0]))
            seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            for j in range(1, len(seg)):
                dh = abs(math.atan2(math.sin(hd[j] - hd[j - 1]), math.cos(hd[j] - hd[j - 1])))
                r = ((seg[j] + seg[j - 1]) / 2) / max(dh, 1e-6)
                if dh > math.radians(5) and r < 8.0:
                    out.append(f"tight arc (radius ~{r:.1f} m): below ~8 m the real heading has overshot the plan by "
                               "2x (route 3514: 9.5 deg predicted, 20.4 deg actual); leave extra room")
                    break
        return out

    # ------------------------------------------------------------------ BEV + frame dump
    def _local_lanes(self, reach: float):
        """Driving-lane rectangles around the ego, by bounded graph expansion from the ego's lane
        (next/previous/left/right), so large maps never need a full waypoint generation."""
        world_map = CarlaDataProvider.get_map()
        hero_loc = self.hero_actor.get_location()
        step = float(self._bev["lane_step_m"])
        start = world_map.get_waypoint(hero_loc, project_to_road=True, lane_type=carla.LaneType.Driving)
        if start is None:
            return []
        seen = set()
        queue = deque([start])
        centers, yaws, widths, junction = [], [], [], []
        while queue and len(centers) < int(self._bev["lane_max_nodes"]):
            w = queue.popleft()
            key = (w.road_id, w.section_id, w.lane_id, int(round(w.s / step)))
            if key in seen:
                continue
            seen.add(key)
            loc = w.transform.location
            if loc.distance(hero_loc) > reach:
                continue
            centers.append((loc.x, loc.y))
            yaws.append(w.transform.rotation.yaw)
            widths.append(w.lane_width)
            junction.append(w.is_junction)
            queue.extend(w.next(step))
            queue.extend(w.previous(step))
            for side in (w.get_left_lane(), w.get_right_lane()):
                if side is not None and side.lane_type == carla.LaneType.Driving:
                    queue.append(side)
        if not centers:
            return []
        e = self._ego
        centers_ego = geo.world_to_ego((e["x"], e["y"]), e["yaw"], np.asarray(centers))
        yaws_rel = np.radians([self._yaw_rel_ccw(y) for y in yaws])
        return lanes_to_polys(centers_ego, yaws_rel, np.asarray(widths), step, np.asarray(junction))

    def _render_bev(self, out_path: Optional[Path] = None) -> str:
        e = self._ego
        assert e is not None, "advance at least one tick before render_bev"
        b = self._bev
        reach = math.hypot(max(b["forward_m"], b["back_m"]), b["side_m"]) + 5.0
        ego_xy = (e["x"], e["y"])

        route_ego, route_pts = None, None
        if self._route is not None:
            route_ego = geo.world_to_ego(ego_xy, e["yaw"], self._route)
            route_pts = geo.world_to_ego(ego_xy, e["yaw"], geo.route_points_ahead(self._route, self._route_s, self._lookahead))
        plan = None
        if self._mode == "plan" and self._plan_world is not None:
            plan = geo.world_to_ego(ego_xy, e["yaw"], self._plan_world)

        lanes, footprints, lights, signs = [], [], [], []
        header = f"step {self.step} t={self._sim_time:.1f}s {self._mode} v={e['speed']:.1f}m/s access={self._access}"
        if self._sensors_only:
            # NOT `b`: that is the bev config above and is read again below.
            body = self._ego_body
            # box_polygon takes a symmetric half-length about its centre; the origin sits 6 mm off
            # the body's middle on this vehicle, which is invisible at BEV resolution.
            ego_poly = box_polygon((body["front_m"] - body["rear_m"]) / 2.0, 0.0, 0.0,
                                   (body["front_m"] + body["rear_m"]) / 2.0, body["half_width_m"])
        else:
            hero = self.hero_actor
            actors = self._actors(reach)
            world = CarlaDataProvider.get_world()
            for a in actors:
                actor = world.get_actor(a["id"])
                if actor is None:
                    continue
                verts = actor.bounding_box.get_world_vertices(actor.get_transform())
                poly = geo.world_to_ego(ego_xy, e["yaw"], np.array([[v.x, v.y] for v in verts]))
                footprints.append((a["kind"], geo.order_footprint(poly)))
            for fwd, left, yaw, hl, hw in self._parked_vehicles(reach, actors):
                footprints.append(("parked", box_polygon(fwd, left, math.radians(yaw), hl, hw)))
            ego_verts = hero.bounding_box.get_world_vertices(hero.get_transform())
            ego_poly = geo.order_footprint(geo.world_to_ego(ego_xy, e["yaw"], np.array([[v.x, v.y] for v in ego_verts])))
            lanes = self._local_lanes(reach) if b["draw_lanes"] else []
            lights = [(t["state"], t["ego"]["fwd"], t["ego"]["left"]) for t in self._traffic_lights(reach)]
            signs = [tuple(s["trigger_ego"]) for s in self._stop_signs(reach)]
            score = self._live_score(detail=False)
            header += f" lim={hero.get_speed_limit() / 3.6:.1f}" + (f" DS~{score['driving_score']}" if score else "")

        return render_bev(
            out_path or (self._out / "frames" / f"frame_{self.step:05d}" / "bev.png"),
            forward_m=float(b["forward_m"]), back_m=float(b["back_m"]), side_m=float(b["side_m"]),
            px_per_m=float(b["px_per_m"]),
            lanes=lanes,
            route=route_ego,
            actors=footprints,
            traffic_lights=lights,
            stop_signs=signs,
            route_points=route_pts,
            plan=plan,
            ego_poly=ego_poly,
            header=header,
        )

    def _dump_frame(self) -> Dict[str, Any]:
        frame_dir = self._out / "frames" / f"frame_{self.step:05d}"
        frame_dir.mkdir(parents=True, exist_ok=True)
        state_path = frame_dir / "state.json"
        state = self._sensor_state() if self._sensors_only else self._extract_state()
        state_path.write_text(json.dumps({"status": self._status(), "state": state}, indent=2))
        manifest = {
            "dir": str(frame_dir.resolve()),
            "step": self.step,
            "state": str(state_path.resolve()),
            "cameras": self._write_cameras(frame_dir / "cameras", None, 1.0),
            "bev": self._render_bev(frame_dir / "bev.png"),
        }
        (frame_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        return manifest

    # ------------------------------------------------------------------ logging + sensors
    def _log(self, row: Dict[str, Any]) -> None:
        self._cmd_log.write(json.dumps({"t_wall": _r(time.time(), 3), "step": self.step, **row}) + "\n")
        self._cmd_log.flush()

    def _record_tick(self) -> None:
        if self._truth_log:
            self._record_truth_tick()
        e = self._ego
        if self._traj_log is not None:
            self._traj_log.write(json.dumps({
                "step": self.step, "t": _r(self._sim_time, 2), "frame": self._frame, "x": _r(e["x"], 3), "y": _r(e["y"], 3),
                "yaw": _r(e["yaw"], 2), "speed": _r(e["speed"], 3), "mode": self._mode,
                "pose": "gnss_estimate" if self._sensors_only else "ground_truth", **self._last_control,
            }) + "\n")
        if self._record_every > 0 and self.step % self._record_every == 0 and self._last_input is not None:
            cam_dir = self._out / "camera_log"
            cam_dir.mkdir(exist_ok=True)
            img = self._last_input[self._record_cam_id][1][:, :, :3]
            cv2.imwrite(str(cam_dir / f"step_{self.step:05d}.jpg"), np.ascontiguousarray(img))

    def _recent_collisions(self, n: int) -> List[Dict[str, Any]]:
        with self._coll_lock():
            return list(self._collisions[-n:])

    def _ensure_collision_sensor(self) -> None:
        if not self._want_collision_sensor or self._collision_sensor is not None:
            return
        world = CarlaDataProvider.get_world()
        bp = world.get_blueprint_library().find("sensor.other.collision")
        sensor = world.spawn_actor(bp, carla.Transform(), attach_to=self.hero_actor)

        def _on_collision(event) -> None:
            other_type, other_id = "unknown", None
            try:
                other = event.other_actor
                if other is not None:
                    other_type = str(other.type_id)
                    other_id = int(other.id)
            except RuntimeError:
                pass
            try:
                imp = event.normal_impulse
                impulse = _r(math.sqrt(imp.x ** 2 + imp.y ** 2 + imp.z ** 2), 1)
            except RuntimeError:
                impulse = 0.0
            row = {
                "frame": int(event.frame),
                "step": self.step,
                "other_type": other_type,
                "other_id": other_id,
                "impulse": impulse,
            }
            with self._coll_lock():
                self._collisions.append(row)

        sensor.listen(_on_collision)
        self._collision_sensor = sensor
