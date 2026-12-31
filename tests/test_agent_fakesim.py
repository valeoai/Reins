"""End-to-end tests of the probe agent against a FAKE simulator (no CARLA needed).

``carla``, ``leaderboard`` and ``srunner`` are replaced by minimal stubs, a toy kinematic vehicle
stands in for physics, and the real agent is driven over its real socket by the real client, once per
access level. This covers dispatch, pause/advance semantics, plan tracking, access enforcement,
inspection outputs, recording and shutdown. It says nothing about CARLA API fidelity: that needs a
live smoke run (benchmark/routes/smoke.txt).
"""

import fnmatch
import json
import math
import socket
import sys
import threading
import types
from pathlib import Path

import cv2

import numpy as np
import pytest
import yaml

from reins import geometry as geo

REPO = Path(__file__).resolve().parents[1]
_STUBBED = ("carla", "leaderboard", "leaderboard.autoagents", "leaderboard.autoagents.autonomous_agent",
            "srunner", "srunner.scenariomanager", "srunner.scenariomanager.carla_data_provider", "reins.agent",
            "leaderboard.utils", "leaderboard.utils.statistics_manager", "srunner.scenariomanager.traffic_events")
GEO_REF = (1.5, 2.5)
_DRIVING = ("apply_plan", "set_control", "hold", "tick", "run_until_frame", "run_until_event", "shutdown")  # a non-zero town geo reference, to exercise the solver


# ----------------------------------------------------------------------------- fake world
class V:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = float(x), float(y), float(z)

    def distance(self, o):
        return math.dist((self.x, self.y, self.z), (o.x, o.y, o.z))


class Rot:
    def __init__(self, yaw=0.0):
        self.roll = self.pitch = 0.0
        self.yaw = float(yaw)


class TF:
    def __init__(self, loc, rot):
        self.location, self.rotation = loc, rot

    def transform(self, local):
        return V(self.location.x + local.x, self.location.y + local.y, self.location.z + local.z)


class BB:
    def __init__(self, ex, ey, lx=0.0):
        # `location` is the box centre relative to the ACTOR origin, and it is not zero on a real
        # vehicle -- which is why config's ego: splits front_m from rear_m instead of a half-length.
        self.extent, self.location = V(ex, ey, 0.8), V(lx, 0.0, 0.0)

    def get_world_vertices(self, tf):
        c, s = math.cos(math.radians(tf.rotation.yaw)), math.sin(math.radians(tf.rotation.yaw))
        out = []
        for lx in (-self.extent.x, self.extent.x):
            for ly in (-self.extent.y, self.extent.y):
                for z in (0.0, 1.6):  # forward (c, s), right (-s, c): CARLA left-handed
                    out.append(V(tf.location.x + lx * c - ly * s, tf.location.y + lx * s + ly * c, z))
        return out


class Actor:
    def __init__(self, aid, type_id, x, y, yaw, ex=2.3, ey=1.0, lx=0.0):
        self.id, self.type_id = aid, type_id
        self.tf = TF(V(x, y), Rot(yaw))
        self.vel = V()
        self.bounding_box = BB(ex, ey, lx)
        self.speed = 0.0

    def get_transform(self):
        return self.tf

    def get_location(self):
        return self.tf.location

    def get_velocity(self):
        return self.vel

    def get_acceleration(self):
        return V()

    def get_speed_limit(self):
        return 36.0  # km/h

    def get_traffic_light(self):
        return None


class ActorList(list):
    def filter(self, pattern):
        return ActorList(a for a in self if fnmatch.fnmatch(a.type_id, pattern))


class FakeSensor:
    is_alive = True

    def listen(self, cb):
        self.cb = cb

    def stop(self):
        pass

    def destroy(self):
        pass


class World:
    def __init__(self, hero, others):
        self.hero, self.actors = hero, [hero] + others
        self.spawned = 0
        self.level_bbs = {}

    def get_actors(self):
        return ActorList(self.actors)

    def get_actor(self, aid):
        return next((a for a in self.actors if a.id == aid), None)

    def get_level_bbs(self, label):
        return self.level_bbs.get(label, [])

    def get_blueprint_library(self):
        return types.SimpleNamespace(find=lambda _name: None)

    def spawn_actor(self, *_a, **_k):
        self.spawned += 1
        return FakeSensor()


class RoadOption:
    def __init__(self, name):
        self.name = name


class TrafficEvent:
    def __init__(self, etype, frame, message, data=None):
        self.etype, self.frame, self.message, self.data = etype, frame, message, data

    def get_type(self):
        return self.etype

    def get_dict(self):
        return self.data

    def get_frame(self):
        return self.frame

    def get_message(self):
        return self.message


class Scenario:
    """Live criteria in the leaderboard's order: each node keeps its own event list."""

    def __init__(self):
        self.route = types.SimpleNamespace(events=[TrafficEvent("ROUTE_COMPLETION", 0, "", {"route_completed": 0.0})])
        self.min_speed = types.SimpleNamespace(events=[])
        self.collisions = types.SimpleNamespace(events=[])
        self.scheduled = []  # (step, node, event): criteria only record events while ticking

    def fire(self, step):
        for item in [it for it in self.scheduled if it[0] == step]:
            item[1].events.append(item[2])
            self.scheduled.remove(item)

    def get_criteria(self):
        return [self.route, self.min_speed, self.collisions]


# ----------------------------------------------------------------------------- stubs + session
def _install_stubs(world):
    carla = types.ModuleType("carla")

    class VehicleControl:
        def __init__(self):
            self.steer = self.throttle = self.brake = 0.0

    class TrafficLight:
        pass

    carla.VehicleControl = VehicleControl
    carla.TrafficLight = TrafficLight
    carla.LaneType = types.SimpleNamespace(Driving=2)
    carla.CityObjectLabel = types.SimpleNamespace(Car="Car", Truck="Truck")
    carla.Transform = lambda *a, **k: None

    aa = types.ModuleType("leaderboard.autoagents.autonomous_agent")

    class AutonomousAgent:
        def __init__(self, carla_host, carla_port, debug=False):
            self.hero_actor = None

        def set_global_plan(self, gps, world_coord):  # the real base class also downsamples
            self._global_plan = gps
            self._global_plan_world_coord = world_coord

        def get_hero(self):
            self.hero_actor = world.hero

    aa.AutonomousAgent = AutonomousAgent
    aa.Track = types.SimpleNamespace(SENSORS="SENSORS")

    cdp = types.ModuleType("srunner.scenariomanager.carla_data_provider")
    cdp.CarlaDataProvider = types.SimpleNamespace(get_world=lambda: world,
                                                  get_map=lambda: types.SimpleNamespace(get_waypoint=lambda *a, **k: None))
    stats = types.ModuleType("leaderboard.utils.statistics_manager")
    stats.PENALTY_VALUE_DICT = {"COLLISION": 0.6}
    stats.PENALTY_PERC_DICT = {"MIN_SPEED": (0.7, "unused")}
    stats.PENALTY_NAME_DICT = {"COLLISION": "collisions_vehicle", "MIN_SPEED": "min_speed_infractions"}
    events = types.ModuleType("srunner.scenariomanager.traffic_events")
    events.TrafficEventType = types.SimpleNamespace(ROUTE_COMPLETION="ROUTE_COMPLETION")
    sys.modules.update({
        "leaderboard.utils": types.ModuleType("leaderboard.utils"),
        "leaderboard.utils.statistics_manager": stats,
        "srunner.scenariomanager.traffic_events": events,
        "carla": carla,
        "leaderboard": types.ModuleType("leaderboard"),
        "leaderboard.autoagents": types.ModuleType("leaderboard.autoagents"),
        "leaderboard.autoagents.autonomous_agent": aa,
        "srunner": types.ModuleType("srunner"),
        "srunner.scenariomanager": types.ModuleType("srunner.scenariomanager"),
        "srunner.scenariomanager.carla_data_provider": cdp,
    })
    return TrafficLight


@pytest.fixture
def make_session(tmp_path, monkeypatch):
    saved = {k: sys.modules.get(k) for k in _STUBBED}
    sessions = []

    def _make(access, gnss_noise=0.0, hero_extent=None, **cfg_overrides):
        """``gnss_noise`` (m, per axis, seeded) makes the fake GNSS behave like the leaderboard's,
        which is the only way to tell the position filters apart: with a clean fix they all return
        the truth. ``cfg_overrides`` sets top-level config keys. ``hero_extent`` is
        ``(extent_x, extent_y, bbox_offset_x)`` for the ego's bounding box, for the footprint check.
        """
        # Give each session its own subdirectory so two sessions in one test never share
        # trajectory.jsonl or config.yaml.
        session_dir = tmp_path / f"session_{len(sessions)}"
        session_dir.mkdir(parents=True, exist_ok=True)
        # The real Bench2Drive hero, measured off the blueprint: a Lincoln MKZ 2020. Using its
        # actual box means config's `ego:` is exercised against the vehicle it claims to describe.
        ex, ey, lx = hero_extent or (2.4462, 0.9184, -0.0063)
        hero = Actor(1, "vehicle.lincoln.mkz", 0.0, 0.0, 90.0, ex=ex, ey=ey, lx=lx)  # heading world +y
        lead = Actor(2, "vehicle.audi.tt", -5.0, 20.0, 90.0)     # 20 m ahead, 5 m to the ego's RIGHT
        world = World(hero, [lead])
        # Like CARLA 0.9.15, get_level_bbs also returns SPAWNED actors: the ego's own box, and a
        # scenario actor parked 500 m underground until triggered. Only the map-baked car is parked.
        level_bb = lambda x, y, z=0.0: types.SimpleNamespace(location=V(x, y, z), extent=V(2.2, 0.9, 0.8), rotation=Rot(90.0))
        world.level_bbs = {"Car": [level_bb(0.0, 0.0), level_bb(4.0, 30.0)], "Truck": [level_bb(0.0, -20.0, -500.0)]}
        TrafficLight = _install_stubs(world)

        class FakeTL(TrafficLight, Actor):
            def __init__(self, aid, x, y, stop_x, stop_y, stop_yaw):
                Actor.__init__(self, aid, "traffic.traffic_light", x, y, 0.0)
                self.state = "Red"
                self.stop = TF(V(stop_x, stop_y), Rot(stop_yaw))

            def get_stop_waypoints(self):
                return [types.SimpleNamespace(transform=self.stop)]

        def stop_sign(aid, x, y, ex, ey):
            sign = Actor(aid, "traffic.stop", x, y, 0.0)
            sign.trigger_volume = types.SimpleNamespace(location=V(), extent=V(ex, ey, 1.0))
            return sign

        # The route runs x=0, y=0..200 (+y). Only the first light and the first sign apply to it; the
        # others are behind the route start or govern the opposite lane (x ~ +3, heading -y).
        world.actors += [FakeTL(3, 4.0, 62.0, 0.0, 60.0, 90.0), FakeTL(4, 4.0, -28.0, 0.0, -30.0, 90.0),
                         FakeTL(5, -4.0, 72.0, 0.5, 70.0, -90.0),
                         stop_sign(6, 0.0, 40.0, 1.5, 1.0), stop_sign(7, 0.5, -68.0, 2.0, 3.0),
                         stop_sign(8, 3.0, 50.0, 1.0, 1.5)]
        sys.modules.pop("reins.agent", None)
        from reins.agent import ProbeAgent

        cfg = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())
        cfg["output_dir"] = str(session_dir)
        cfg["access"] = access
        cfg.update(cfg_overrides)
        for cam in cfg["cameras"]:
            cam["width"], cam["height"] = 64, 32
        cfg_path = session_dir / "config.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        monkeypatch.setenv("PROBE_PORT", str(port))

        agent = ProbeAgent("localhost", 20000, False)
        ys = list(range(0, 201))
        world_plan = [(TF(V(0.0, float(y)), Rot(90.0)), RoadOption("LEFT" if y == 100 else "LANEFOLLOW")) for y in ys]
        gps_plan = [({"lat": ll[0], "lon": ll[1], "z": 0.0}, o)
                    for (t, o), ll in zip(world_plan, (geo.world_to_gps(0.0, float(y), *GEO_REF) for y in ys))]
        # Bench2Drive's evaluator order: set_global_plan BEFORE setup, which gets '+<save_name>' appended.
        agent.set_global_plan(gps_plan, world_plan)
        agent.setup(f"{cfg_path}+RouteScenario_0_rep0")
        scenario = Scenario()
        agent.set_scenario(scenario)  # the patched evaluator does this before the first tick

        state = {"error": None}
        # LiDAR and radar the rig declares (TFV6_LIDAR=1): a few fixed returns each tick, in each sensor's own frame
        lidars = [x["id"] for x in agent.sensors() if x["type"] == "sensor.lidar.ray_cast"]
        radars = [x["id"] for x in agent.sensors() if x["type"] == "sensor.other.radar"]
        trail = []                                   # the true (x, y, yaw_deg) at each step, as the agent got it

        def sim():
            t = 0.0
            rng = np.random.default_rng(0)
            try:
                for i in range(5000):
                    scenario.fire(i)
                    gx, gy = hero.tf.location.x, hero.tf.location.y
                    if gnss_noise:
                        gx += rng.normal(0.0, gnss_noise)
                        gy += rng.normal(0.0, gnss_noise)
                    lat, lon = geo.world_to_gps(gx, gy, *GEO_REF)
                    compass = math.radians(hero.tf.rotation.yaw + 90.0) % (2 * math.pi)
                    inputs = {"SPEED": (0, {"speed": hero.speed}), "GPS": (0, [lat, lon, 0.0]),
                              "IMU": (0, [0.0, 0.0, 9.81, 0.0, 0.0, 0.0, compass])}
                    for cam in agent._cameras:               # the rig in use (TFV6_CAMERAS=1 changes it)
                        inputs[cam["id"]] = (0, np.zeros((32, 64, 4), dtype=np.uint8))
                    for k, name in enumerate(lidars):        # x, y, z, intensity
                        inputs[name] = (0, np.array([[10.0, 0.5 * k, -2.0, 0.3], [4.0, 6.0, -1.0, 0.5], [-8.0, -3.0, 0.5, 0.9]], np.float32))
                    for name in radars:                      # depth, altitude, azimuth, velocity (the leaderboard's flip)
                        inputs[name] = (0, np.array([[20.0, 0.0, 0.1, -1.0], [35.0, 0.01, -0.2, 0.0]], np.float32))
                    trail.append((hero.tf.location.x, hero.tf.location.y, hero.tf.rotation.yaw))
                    ctl = agent.run_step(inputs, t)
                    dt = 0.05
                    hero.speed = max(0.0, hero.speed + (4.0 * ctl.throttle - 8.0 * ctl.brake) * dt)
                    if hero.speed > 0.0:
                        hero.tf.rotation.yaw += 40.0 * ctl.steer * dt
                    yaw = math.radians(hero.tf.rotation.yaw)
                    hero.tf.location.x += hero.speed * math.cos(yaw) * dt
                    hero.tf.location.y += hero.speed * math.sin(yaw) * dt
                    hero.vel = V(hero.speed * math.cos(yaw), hero.speed * math.sin(yaw))
                    t += dt
            except RuntimeError as e:
                state["error"] = str(e)
            finally:
                agent.destroy(None)

        thread = threading.Thread(target=sim, daemon=True)
        thread.start()

        from reins.client import ProbeClient
        client = ProbeClient(f"127.0.0.1:{port}", wait_s=10)
        client._sock.settimeout(60)
        raw_call = client.call

        def call(cmd, **kw):
            # Every driving command must be justified: supply a why unless the test passes why=None
            # to check the rejection.
            if cmd in _DRIVING and "why" not in kw:
                kw["why"] = f"test: {cmd}"
            if kw.get("why", "") is None:
                kw.pop("why")
            return raw_call(cmd, **kw)

        client.call = call
        sess = types.SimpleNamespace(c=client, hero=hero, world=world, out=session_dir, thread=thread, state=state,
                                     scenario=scenario, agent=agent, trail=trail)
        sessions.append(sess)
        return sess

    yield _make

    for sess in sessions:
        try:
            if sess.thread.is_alive():
                sess.c.call("shutdown")
                sess.thread.join(timeout=5)
        except Exception:
            pass
        try:
            sess.c.close()
        except Exception:
            pass
    for k, mod in saved.items():
        if mod is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = mod


def _finish(s):
    assert s.c.call("shutdown")["result"]["reason"] == "shutdown"
    s.thread.join(timeout=10)
    assert "shutdown" in (s.state["error"] or "")
    assert (s.out / "probe_done.json").is_file()


# ----------------------------------------------------------------------------- privileged
def test_privileged_session(make_session):
    s = make_session("privileged")
    c, hero, out = s.c, s.hero, s.out

    r = c.call("status")
    assert r["ok"] and r["status"]["step"] == 0 and r["status"]["mode"] == "hold"
    assert r["status"]["access"] == "privileged"
    assert r["status"]["speed_limit_mps"] == pytest.approx(10.0)
    assert "apply_plan waypoints ticks [target_speed] [stop_on_collision]" in c.call("help")["commands"]

    obs = c.call("percept")["observe"]
    lead = next(a for a in obs["actors_nearest"] if a["id"] == 2)
    assert [(p["fwd"], p["left"]) for p in obs["parked_nearest"]] == [(pytest.approx(30.0), pytest.approx(4.0))]
    assert (lead["fwd"], lead["left"]) == (pytest.approx(20.0), pytest.approx(-5.0))
    assert obs["nav"]["next_command"] == {"command": "LEFT", "distance_m": pytest.approx(100.0)}
    assert obs["nav"]["route_points_ego"][0] == [pytest.approx(5.0), pytest.approx(0.0)]
    assert len(obs["traffic_lights_relevant"]) == 1
    light = obs["traffic_lights_relevant"][0]
    assert obs["stop_signs_on_route"] == [{"trigger_on_route_ahead_m": pytest.approx(38.8), "trigger_ego": [40.0, 0.0]}]
    assert light["state"] == "Red" and light["stop_line_on_route_ahead_m"] == pytest.approx(60.0)

    r = c.call("apply_plan", waypoints=[[3, 0], [6, 0], [9, 0], [12, 0]], target_speed=4, ticks=20)
    assert r["ok"] and r["result"]["reason"] == "ticks" and r["result"]["ticks_advanced"] == 20
    assert "collisions_during" in r["result"] and "new_infractions" in r["result"]
    assert r["status"]["step"] == 20 and r["status"]["mode"] == "plan" and r["status"]["speed_mps"] > 1.0
    assert abs(hero.tf.location.x) < 0.2 and hero.tf.location.y > 0.5  # went straight along +y
    assert r["status"]["route"]["progress_pct"] > 0.0
    assert s.world.spawned == 1  # the collision sensor

    _bev = c.call("render_bev")
    assert "file" in _bev, _bev
    assert Path(_bev["file"]).is_file()
    dump = c.call("dump_frame")["dump"]
    # route_truth: the dense route ahead in the ego frame -- the label a route-perception score
    # needs, and deliberately NOT part of the driving view the sparse nav points give.
    truth = c.call("get_state")["state"]["route_truth"]
    cfg = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["route_truth"]
    assert len(truth) == int(cfg["reach_m"] / cfg["step_m"])
    assert truth[0][0] == pytest.approx(cfg["step_m"], abs=0.5)   # first sample one step ahead
    assert truth[-1][0] > truth[0][0]                             # ordered by distance ahead

    assert Path(dump["state"]).is_file() and Path(dump["bev"]).is_file() and len(dump["cameras"]) == 4
    # percept is the ONLY view: observe and get_camera are gone, so there is one way to see.
    assert c.call("get_camera", cams=["CAM_FRONT"])["ok"] is False
    assert c.call("observe")["ok"] is False
    assert len(c.call("percept", cams=["CAM_FRONT"])["files"]) == 1
    # scale is the harness's control: a driver-supplied value is ignored, not honoured.
    def _front(**kw):
        r = c.call("percept", cams=["CAM_FRONT"], **kw)
        return cv2.imread(str(Path(r["frames_dir"]) / r["files"][0])).shape[:2]
    assert _front(scale=1.0) == _front()

    r = c.call("percept", cams=["CAM_FRONT", "CAM_BACK"])
    # The directory once, bare names after: cheaper to repeat, and still absolute when joined.
    assert r["ok"] and r["files"] == ["CAM_FRONT.jpg", "CAM_BACK.jpg"]
    assert Path(r["frames_dir"]).is_absolute() and (Path(r["frames_dir"]) / r["files"][0]).is_file()
    assert r["observe"].keys() == obs.keys() and r["status"]["step"] == c.call("status")["status"]["step"]
    assert len(c.call("percept")["files"]) == 4  # config default (cams: []): every camera
    # ... and attached to a driving command on request, so a decision costs ONE round trip, not
    # three. Off unless asked for: an unwanted percept is tokens the driver cannot evict.
    r = c.call("tick", n=2, percept=True, why="test: percept rides along")
    assert r["result"]["reason"] == "ticks" and r["observe"]["step"] == r["status"]["step"]
    assert Path(r["frames_dir"]).name == f"frame_{r['status']['step']:05d}"
    assert "observe" not in c.call("tick", n=1, why="test: no percept asked for")

    # Live score: criteria events are concatenated per criterion, so a new event can land BEFORE an
    # already-reported one. new_infractions must report each event exactly once.
    step = c.call("status")["status"]["step"]
    s.scenario.scheduled.append((step + 1, s.scenario.collisions, TrafficEvent("COLLISION", 30, "collided")))
    r = c.call("tick", n=1)
    assert [e["type"] for e in r["result"]["new_infractions"]] == ["collisions_vehicle"]
    assert r["status"]["score"]["infraction_penalty"] == pytest.approx(0.6)
    s.scenario.scheduled.append((step + 3, s.scenario.min_speed, TrafficEvent("MIN_SPEED", 31, "slow")))
    r = c.call("run_until_event", event="infraction", max_ticks=5)
    assert r["result"]["reason"] == "infraction"
    assert [e["type"] for e in r["result"]["new_infractions"]] == ["min_speed_infractions"]
    assert c.call("tick", n=1)["result"]["new_infractions"] == []

    r = c.call("run_until_event", event="plan_done", max_ticks=400)
    assert r["result"]["reason"] == "plan_done" and r["status"]["plan_done"] is True

    r = c.call("run_until_event", event="stopped", max_ticks=400)
    assert r["result"]["reason"] == "stopped" and r["status"]["speed_mps"] < 0.1

    r = c.call("set_control", steer=0.0, throttle=0.5, brake=0.0, ticks=5)
    assert r["status"]["mode"] == "raw" and r["status"]["control"]["throttle"] == 0.5

    assert c.call("bogus")["ok"] is False
    assert c.call("tick", n=0)["ok"] is False
    assert c.call("run_until_frame", frame=0)["result"]["reason"] == "already_at_frame"

    assert c.call("record", on=True, every=1)["camera_every_n_ticks"] == 1
    c.call("hold", ticks=3)
    assert len(list((out / "camera_log").glob("step_*.jpg"))) >= 3

    # Unjustified driving commands are refused before they change anything.
    r = c.call("tick", n=5, why=None)
    assert r["ok"] is False and "why" in r["error"]
    before = r["status"]["step"]
    assert c.call("hold", ticks=2, why="  ")["ok"] is False and c.call("status")["status"]["step"] == before
    r = c.call("hold", ticks=2, why="light ahead is red; stopping")
    assert r["result"]["reason"] == "ticks"

    _finish(s)
    decisions = (out / "decisions.txt").read_text()
    assert "why: light ahead is red; stopping" in decisions and "-> reason=ticks, ticks_advanced=2" in decisions
    assert "why: test: shutdown" in decisions
    rows = [json.loads(line) for line in (out / "decisions.jsonl").read_text().splitlines()]
    hold = next(r for r in rows if r.get("why") == "light ahead is red; stopping")
    assert hold["cmd"] == "hold" and hold["args"] == {"ticks": 2}
    assert next(r for r in rows if r.get("i") == hold["i"] and "result" in r)["step"] == hold["step"] + 2
    assert not any(r.get("why", "x").strip() == "" for r in rows if "cmd" in r)  # refused ones are not logged
    events = [json.loads(line) for line in (out / "score_events.jsonl").read_text().splitlines()]
    assert [e["type"] for e in events] == ["collisions_vehicle", "min_speed_infractions"]
    assert all(isinstance(e["step"], int) and "frame_seen" in e for e in events)
    assert len((out / "commands.jsonl").read_text().splitlines()) >= 15
    assert len((out / "trajectory.jsonl").read_text().splitlines()) > 100


# ----------------------------------------------------------------------------- sensors only
_PRIVILEGED_WORDS = ("actors", "traffic_lights", "stop_signs", "lane", "parked", "speed_limit", "score",
                     "collision", "infraction", "loc", "rot", "velocity", "route_truth")


def _keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _keys(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _keys(v)


def test_sensors_session(make_session):
    s = make_session("sensors")
    c, hero = s.c, s.hero

    r = c.call("status")
    st = r["status"]
    assert st["access"] == "sensors"
    assert not {"speed_limit_mps", "collision_contacts", "score"} & set(st)
    assert s.world.spawned == 0  # no collision sensor
    # The default rig: cameras, IMU, GNSS, speedometer. No LiDAR or radar unless TFV6_LIDAR=1 (LIDAR=1).
    assert [x["type"] for x in s.agent.sensors()] == ["sensor.camera.rgb"] * 4 + [
        "sensor.other.imu", "sensor.other.gnss", "sensor.speedometer"]

    obs = c.call("percept")["observe"]
    state = c.call("get_state")["state"]
    for payload in (obs, state):
        leaked = [k for k in _keys(payload) if any(k.startswith(w) for w in _PRIVILEGED_WORDS)]
        assert not leaked, leaked
    # Route and pose come from GNSS through the solved geo reference: they match ground truth here
    # because the fake GNSS is noise-free.
    assert state["pose_estimate"]["x"] == pytest.approx(0.0, abs=1e-3)
    assert state["pose_estimate"]["y"] == pytest.approx(0.0, abs=1e-3)
    assert state["pose_estimate"]["yaw_deg"] == pytest.approx(90.0, abs=1e-6)
    assert obs["nav"]["next_command"] == {"command": "LEFT", "distance_m": pytest.approx(100.0)}
    assert obs["nav"]["route_points_ego"][1] == [pytest.approx(10.0), pytest.approx(0.0)]

    # Privileged requests are refused BEFORE they change anything.
    for bad in (
        {"cmd": "get_score"},
        {"cmd": "run_until_event", "event": "collision"},
        {"cmd": "run_until_event", "event": "infraction"},
        {"cmd": "apply_plan", "waypoints": [[3, 0], [6, 0]], "ticks": 5, "stop_on_collision": True},
        {"cmd": "tick", "n": 5, "stop_on_collision": True},
    ):
        name = bad.pop("cmd")
        resp = c.call(name, **bad)
        assert resp["ok"] is False and "access=sensors" in resp["error"], (name, resp)
        assert resp["status"]["mode"] == "hold" and resp["status"]["step"] == 0
    assert "event=collision" not in str(c.call("help")["advance_events"])

    # The ego is told how big it is. Not world state -- it is the car it is driving -- so it is
    # reported at both levels, and it is the thing whose absence made every distance ambiguous.
    body = state["ego_body"]
    assert (body["front_m"], body["rear_m"], body["half_width_m"]) == (2.44, 2.45, 0.92)
    assert body["corners_ego"] == [[2.44, 0.92], [2.44, -0.92], [-2.45, -0.92], [-2.45, 0.92]]
    assert [cam["id"] for cam in body["cameras"]] == [
        "CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK"]
    # The mount comes from config.
    front = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["cameras"][0]
    assert body["cameras"][0] == {"id": "CAM_FRONT", "x": front["x"], "y": front["y"],
                                  "yaw_deg": front["yaw"], "fov_deg": front["fov"]}
    assert "ORIGIN" in obs["legend"] and "2.44" in obs["legend"]

    # clearance is from the BODYWORK. A point 3 m from the origin is 0.56 m from the bumper, and
    # spending the 3 m is how the driver hit things it had correctly located.
    cl = c.call("clearance", points=[[3.0, 0.0], [0.0, 1.0], [0.0, 0.0]])["clearance"]
    assert [pt["now_m"] for pt in cl["points"]] == [pytest.approx(0.56), pytest.approx(0.08),
                                                    pytest.approx(-0.92)]
    assert cl["plan"] is None and "along_plan" not in cl["points"][0]
    assert not [k for k in _keys(cl) if any(k.startswith(w) for w in _PRIVILEGED_WORDS)]

    # ...and over a path, which is what catches a corner swinging into something already passed.
    swept = c.call("clearance", points=[[3.5, -1.4]], waypoints=[[4.0, 0.0], [8.0, 4.0]])["clearance"]
    assert swept["plan"] == "given"
    assert swept["points"][0]["now_m"] == pytest.approx(1.16, abs=0.02)      # clear right now
    assert swept["points"][0]["along_plan"]["min_m"] == pytest.approx(-0.28, abs=0.05)  # not after
    assert swept["swept"]["corridor_width_m"] > 2 * body["half_width_m"]

    # Asking while looking costs no extra round trip, and must not widen what percept returns.
    with_points = c.call("percept", points=[[3.0, 0.0]])
    assert with_points["clearance"]["points"][0]["now_m"] == pytest.approx(0.56)
    assert not [k for k in _keys(with_points) if any(k.startswith(w) for w in _PRIVILEGED_WORDS)]

    # percept composes the same access-correct builders, so it must leak nothing either -- checked
    # at both entry points, standalone and attached to a driving command.
    standalone = c.call("percept")
    attached = c.call("tick", n=2, percept=True)
    for payload in (standalone, attached):
        assert payload["ok"] and payload["observe"].keys() == obs.keys()
        assert payload["files"] == [
            "CAM_FRONT.jpg", "CAM_FRONT_LEFT.jpg", "CAM_FRONT_RIGHT.jpg", "CAM_BACK.jpg"]
        assert Path(payload["camera_model"]) == Path(payload["frames_dir"]).parent / "cameras.json"
        intrinsics = json.loads(Path(payload["camera_model"]).read_text())["cameras"]["CAM_FRONT"]["intrinsics"]
        assert set(intrinsics) == {"jpg"}
        assert intrinsics["jpg"]["fx"] > 0
        leaked = [k for k in _keys(payload) if any(k.startswith(w) for w in _PRIVILEGED_WORDS)]
        assert not leaked, leaked

    r = c.call("apply_plan", waypoints=[[3, 0], [6, 0], [9, 0], [12, 0]], target_speed=4, ticks=20)
    assert r["result"] == {"reason": "ticks", "ticks_advanced": 20}
    assert abs(hero.tf.location.x) < 0.2 and hero.tf.location.y > 0.5
    est = c.call("get_state")["state"]["pose_estimate"]
    assert (est["x"], est["y"]) == (pytest.approx(hero.tf.location.x, abs=0.2), pytest.approx(hero.tf.location.y, abs=0.2))

    _bev = c.call("render_bev")
    assert "file" in _bev, _bev
    assert Path(_bev["file"]).is_file()
    dump = c.call("dump_frame")["dump"]
    # The dense plan does not exist on this track, so the label is absent rather than approximated.
    assert "route_truth" not in c.call("get_state")["state"]

    assert "ego_status" in Path(dump["state"]).read_text()
    assert c.call("run_until_event", event="plan_done", max_ticks=400)["result"]["reason"] == "plan_done"

    # Scoring events are logged for analysis on the sensors track too, but never reach a reply.
    step = c.call("status")["status"]["step"]
    s.scenario.scheduled.append((step + 1, s.scenario.collisions, TrafficEvent("COLLISION", 99, "collided")))
    r = c.call("tick", n=3)
    assert not [k for k in _keys(r) if any(k.startswith(w) for w in _PRIVILEGED_WORDS)], r
    assert "collided" not in json.dumps(r) and "collided" not in json.dumps(c.call("get_state"))

    _finish(s)
    events = [json.loads(line) for line in (s.out / "score_events.jsonl").read_text().splitlines()]
    assert [(e["type"], e["step"]) for e in events] == [("collisions_vehicle", step + 1)]
    assert "why: test: apply_plan" in (s.out / "decisions.txt").read_text()


# --------------------------------------------------------------- position filters and plan tracking
# The leaderboard noises the GNSS but not the compass or the speedometer (agent_wrapper.py sets
# noise_lat/lon/alt on the GNSS, accel/gyro on the IMU, and CARLA has no compass noise attribute at
# all). Everything below exists because of that asymmetry, so every test here runs with a noisy fix.
GNSS_SD = 0.56   # m per axis per sample, the leaderboard's 5e-6 deg at this latitude


def _traj(s, since):
    """Trajectory rows this session appended. The fixture reuses one tmp_path and the daemon opens
    trajectory.jsonl in APPEND mode, so two sessions in one test share the file -- read the whole
    thing and you are scoring the previous variant as well as this one."""
    rows = [json.loads(l) for l in (s.out / "trajectory.jsonl").read_text().splitlines() if l.strip()]
    return rows[since:]


def _traj_len(s):
    f = s.out / "trajectory.jsonl"
    return len(f.read_text().splitlines()) if f.exists() else 0


def _drive_straight(s, plans=14, ticks=20):
    """Drive the fake route, sampling the believed pose against the truth at each re-plan."""
    errs = []
    for _ in range(plans):
        s.c.call("apply_plan", waypoints=[[5, 0], [10, 0], [20, 0], [40, 0]], ticks=ticks, target_speed=6.0)
        est = s.c.call("get_state")["state"]["pose_estimate"]
        errs.append(math.hypot(est["x"] - s.hero.tf.location.x, est["y"] - s.hero.tf.location.y))
    return errs[len(errs) // 2:]   # drop the warm-up: every filter starts at the raw fix


def test_dead_reckoning_filters_beat_the_blend(make_session):
    """dr_offset / dr_trend exist to stop discarding old fixes, so they must localise better than
    the complementary filter on the same three sensors. Relative, not absolute: the fake bicycle is
    not CARLA, but the ordering is the whole point of the change."""
    rms = {}
    for mode in ("blend", "dr_offset", "dr_trend"):
        s = make_session("sensors", gnss_noise=GNSS_SD, gnss_filter=mode)
        try:
            e = _drive_straight(s)
            rms[mode] = math.sqrt(sum(v * v for v in e) / len(e))
        finally:
            _finish(s)
    assert rms["dr_offset"] < 0.6 * rms["blend"], rms
    assert rms["dr_trend"] < rms["blend"], rms


def test_dead_reckon_plan_tracking_steadies_the_steering(make_session):
    """plan_tracking: dead_reckon keeps GNSS noise out of the tracking transform, so the steer
    command must stop chattering. Measured the way the wheel is felt: mean |change| per tick."""
    def chatter(**over):
        s = make_session("sensors", gnss_noise=GNSS_SD, **over)
        try:
            n0 = _traj_len(s)
            _drive_straight(s, plans=10)
            st = [r["steer"] for r in _traj(s, n0) if r.get("speed", 0) > 1.0]
            return sum(abs(b - a) for a, b in zip(st, st[1:])) / max(len(st) - 1, 1)
        finally:
            _finish(s)

    assert chatter(plan_tracking="dead_reckon") < 0.5 * chatter(plan_tracking="gnss")


def test_plan_tracking_is_ignored_under_privileged(make_session):
    """The privileged pose is ground truth, so the world round trip is already exact and dead
    reckoning could only add error. The knob must be inert there -- identical steering, tick for
    tick, not merely similar."""
    def steers(tracking):
        s = make_session("privileged", plan_tracking=tracking)
        try:
            n0 = _traj_len(s)
            for _ in range(6):
                s.c.call("apply_plan", waypoints=[[5, 0], [10, 1], [20, 2], [40, 2]], ticks=20, target_speed=6.0)
            rows = _traj(s, n0)
            assert len(rows) == 120
            return [r["steer"] for r in rows]
        finally:
            _finish(s)

    assert steers("dead_reckon") == steers("gnss")


def test_the_footprint_is_checked_against_the_car_that_was_actually_spawned(make_session, capsys):
    """The footprint is quoted to the driver and used for clearance arithmetic, so a stale config
    is worse than none: it would be confidently wrong. Only a privileged session can read the real
    bounding box; a sensors session inherits the guarantee because the same hero is spawned."""
    s = make_session("privileged", hero_extent=(2.0, 1.4, 0.0))     # not the MKZ 2020
    try:
        s.c.call("tick", n=1, why="settle")
        assert "does not match the spawned" in capsys.readouterr().out
        logged = [json.loads(l) for l in (s.out / "commands.jsonl").read_text().splitlines()
                  if '"ego_body_check"' in l]
        assert logged and logged[-1]["off_m"]["half_width_m"] == pytest.approx(0.48)  # measured - config
        # ...and it warns without changing what is reported: config stays the source of truth.
        assert s.c.call("get_state")["state"]["ego_body"]["half_width_m"] == 0.92
    finally:
        _finish(s)


def test_the_real_vehicle_passes_the_footprint_check(make_session, capsys):
    s = make_session("privileged")                                   # the measured MKZ 2020 box
    try:
        s.c.call("tick", n=1, why="settle")
        assert "does not match the spawned" not in capsys.readouterr().out
    finally:
        _finish(s)


def test_clearance_reads_the_plan_in_flight_when_none_is_given(make_session):
    s = make_session("sensors")
    try:
        s.c.call("apply_plan", waypoints=[[4.0, 0.0], [8.0, 4.0]], ticks=1, why="turn out")
        cl = s.c.call("clearance", points=[[3.5, -1.4]])["clearance"]
        assert cl["plan"] == "in_flight"
        assert cl["points"][0]["along_plan"]["min_m"] < 0.0
    finally:
        _finish(s)


# ----------------------------------------------------------------------------- dense
def test_dense_session(make_session, monkeypatch):
    """dense = the sensors view, exactly, plus GT depth + instance arrays written into the frame dir.
    Everything sensors refuses, dense refuses; nothing privileged reaches a reply."""
    import reins.gt_dense as gd
    started = []

    class FakeRig:
        def __init__(self, world, hero, cameras, scale):
            started.append((len(cameras), scale))

        def write(self, out_dir, cams, frame):
            for cam in cams:
                np.save(out_dir / f"{cam}_depth.npy", np.zeros((2, 2), np.float16))
            return [f"{cam}_depth.npy" for cam in cams]

        def destroy(self):
            pass

    monkeypatch.setattr(gd, "DenseRig", FakeRig)
    s = make_session("dense")
    c = s.c
    st = c.call("status")["status"]
    assert st["access"] == "dense"
    assert not {"speed_limit_mps", "collision_contacts", "score"} & set(st)

    first = c.call("percept")
    assert started == [(4, 0.5)]
    assert not any(f.endswith("_depth.npy") for f in first["files"]), "the rig spawned this tick has no images yet"
    for payload in (first["observe"], c.call("get_state")["state"]):
        leaked = [k for k in _keys(payload) if any(k.startswith(w) for w in _PRIVILEGED_WORDS)]
        assert not leaked, leaked
    for bad in ({"cmd": "get_score"}, {"cmd": "run_until_event", "event": "collision"},
                {"cmd": "tick", "n": 5, "stop_on_collision": True}):
        name = bad.pop("cmd")
        resp = c.call(name, **bad)
        assert resp["ok"] is False and "access=dense" in resp["error"], (name, resp)

    c.call("hold", ticks=1)
    later = c.call("percept")
    assert "CAM_FRONT_depth.npy" in later["files"]
    frames = Path(later["frames_dir"])
    assert (frames / "CAM_FRONT_depth.npy").is_file()
    model = json.loads((frames.parent / "cameras.json").read_text())
    assert set(model["cameras"]["CAM_FRONT"]["intrinsics"]) == {"jpg", "depth_npy", "inst_png"}
    _finish(s)


def test_sensors_session_writes_a_camera_model_but_no_dense_files(make_session):
    s = make_session("sensors", code={"full_res_frames": True})
    r = s.c.call("percept")
    assert "CAM_FRONT_full.jpg" in r["files"] and not any("depth" in f for f in r["files"])
    model = json.loads((Path(r["frames_dir"]).parent / "cameras.json").read_text())
    assert set(model["cameras"]["CAM_BACK"]["intrinsics"]) == {"jpg", "full_jpg"}
    _finish(s)


# ----------------------------------------------------------------------------- privileged extras
def _extras_cfg(tmp_path):
    import json as _json
    t = np.arange(120) * 0.05
    table = {"configs": {"pid075": {"launch": {str(v): list(np.minimum(v, 2.0 * t)) for v in (3.0, 6.0, 9.0)},
                                    "brake": {str(v): list(np.maximum(0.0, v - 8.0 * t)) for v in (5.0, 9.0)},
                                    "offset": [], "arc": [{"speed": 3.0, "curvature": 0.0, "p95": 0.2},
                                                          {"speed": 9.0, "curvature": 0.03, "p95": 0.8}]}}}
    p = tmp_path / "controller_model.json"
    p.write_text(_json.dumps(table))
    return {"enabled": True, "scenario_lookahead_m": 150.0, "controller_model": str(p)}


def test_privileged_extras(make_session, tmp_path):
    s = make_session("privileged", privileged_extras=_extras_cfg(tmp_path))
    c = s.c
    obs = c.call("percept")["observe"]
    a = obs["actors_nearest"][0]
    assert {"type", "role", "emergency"} <= set(a), a
    assert {"stop_sign", "traffic_light", "emergency_vehicle", "collisions"} <= set(obs["rules"])
    assert "4 m" in obs["rules"]["stop_sign"]["rule"]
    assert isinstance(obs["scenarios"], list)

    pred = c.call("predict", waypoints=[[5, 0], [10, 0], [20, 0]], target_speed=6, ticks=40)
    assert pred["ok"], pred
    p = pred["predict"]
    assert p["poses"] and p["poses"][-1]["fwd"] > 0 and "band_m" in p["poses"][-1] and "clearances" not in p

    chk = c.call("plan_check", waypoints=[[5, 0], [10, 0], [20, 0], [30, 0]], target_speed=6, ticks=60)
    assert chk["ok"], chk
    cl = chk["plan_check"]["clearances"]
    lead = next(r for r in cl if r["id"] == 2)          # the fake lead car: 20 m ahead, 5 m to the right
    assert lead["min_clearance_m"] > 0 and lead["worst_case_m"] <= lead["min_clearance_m"]

    c.call("apply_plan", waypoints=[[5, 0], [10, 0], [20, 0]], ticks=5, target_speed=4)
    rows = [json.loads(l) for l in (s.out / "predictions.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and len(rows[0]["poses"]) == 5
    _finish(s)


def test_extras_are_off_by_default_and_never_reach_sensors(make_session, tmp_path):
    s = make_session("privileged")
    obs = s.c.call("percept")["observe"]
    assert "rules" not in obs and "type" not in obs["actors_nearest"][0]
    assert s.c.call("predict", waypoints=[[5, 0], [10, 0]])["ok"] is False
    _finish(s)
    s = make_session("sensors", privileged_extras=_extras_cfg(tmp_path))
    obs = s.c.call("percept")["observe"]
    assert "rules" not in obs and "scenarios" not in obs
    r = s.c.call("plan_check", waypoints=[[5, 0], [10, 0]])
    assert r["ok"] is False and "access=sensors" in r["error"]
    assert s.c.call("predict", waypoints=[[5, 0], [10, 0]])["ok"] is False
    _finish(s)


def test_info_extras_on_camera_tracks(make_session, tmp_path):
    ex = _extras_cfg(tmp_path)
    s = make_session("sensors", privileged_extras={**ex, "enabled": False}, info_extras={"enabled": True})
    # Populate private RouteScenario XML configs on s.scenario to prove info_extras NEVER leaks them.
    s.scenario.config = types.SimpleNamespace(scenario_configs=[
        types.SimpleNamespace(type="ParkingCrossingPedestrian", name="Scen_1",
                              trigger_points=[TF(V(0.0, 25.0), Rot(90.0))], other_parameters={"speed": 5}),
    ])
    c = s.c
    obs = c.call("percept")["observe"]
    assert {"stop_sign", "traffic_light", "min_speed"} <= set(obs["rules"])
    assert "scenarios" not in obs and "scenarios_legend" not in obs
    assert isinstance(obs["rules"]["stop_sign"], str)            # text only: no live scorer state
    assert c.call("predict", waypoints=[[5, 0], [10, 0], [20, 0]], target_speed=6, ticks=40)["ok"]
    r = c.call("plan_check", waypoints=[[5, 0], [10, 0], [20, 0]], target_speed=6, ticks=40)
    assert r["ok"] is False and "obstacles" in r["error"]       # nothing from ground truth
    # an obstacle 2 m to the left of the path binds; the advice is to move right
    chk = c.call("plan_check", waypoints=[[5, 0], [10, 0], [20, 0]], target_speed=6, ticks=120,
                 obstacles=[[12, 2.0, 4.0, 1.8]])
    assert chk["ok"], chk
    pc = chk["plan_check"]
    row = pc["clearances"][0]
    assert row["side"] == "left" and row["trend"] == "closing"
    assert pc["binding"] and "RIGHT" in pc["binding"], pc["clearances"]
    pinch = c.call("plan_check", waypoints=[[5, 0], [10, 0], [20, 0]], target_speed=6, ticks=120,
                   obstacles=[[12, 2.0, 4.0, 1.8], [12, -2.0, 4.0, 1.8]])["plan_check"]
    assert pinch["binding"].startswith("pinched")
    _finish(s)


def test_straight_plan_waypoint_passing_no_swerve_e2e(make_session):
    """End-to-end P0-1 regression: driving past [5, 0] and [10, 0] on a straight plan without
    re-planning must stay dead straight (never slamming steer=+1.0)."""
    base_pid = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["pid"]
    plus_pid = {**base_pid, "avoid_speed_band": [5.0, 6.7], "launch_throttle": 1.0,
                "cruise_brake_ratio": 1.25, "cruise_brake": 0.4, "speed_scale": 0.5,
                "speed_offset": 2.0, "lookahead_min": 2.0, "lookahead_max": 8.0}
    s = make_session("privileged", pid=plus_pid)
    try:
        r = s.c.call("apply_plan", waypoints=[[5, 0], [10, 0], [20, 0], [40, 0]], target_speed=5.0, ticks=120)
        assert r["ok"] and r["result"]["reason"] == "ticks"
        rows = _traj(s, 0)
        assert len(rows) == 120
        assert max(abs(row["steer"]) for row in rows) < 1e-4
        assert abs(s.hero.tf.location.x) < 0.05 and s.hero.tf.location.y > 15.0
    finally:
        _finish(s)


def test_uturn_plan_does_not_abort_on_tick_zero(make_session):
    """Regression for P1-8: a U-turn plan whose final waypoint has fwd < 0 must NOT abort at tick 0."""
    s = make_session("privileged")
    try:
        r = s.c.call("apply_plan", waypoints=[[5, 0], [8, 4], [4, 8], [-2, 8]], target_speed=4.0, ticks=25)
        assert r["ok"] and r["result"]["reason"] == "ticks"
        assert r["status"]["plan_done"] is False
        assert s.hero.tf.location.y > 1.0
    finally:
        _finish(s)


def test_dispatch_validation_and_nan_rejection(make_session):
    """Regression for P1-3, P1-7, P2-15, P2-16: invalid args/NaN rejected BEFORE mutating state;
    string cams works; percept_error handled gracefully."""
    s = make_session("privileged")
    try:
        c = s.c
        # String cams must work without splitting into characters
        r = c.call("percept", cams="CAM_FRONT")
        assert r["ok"] and r["files"] == ["CAM_FRONT.jpg"]
        # Bad cams on apply_plan(percept=True) rejected BEFORE changing mode
        bad = c.call("apply_plan", waypoints=[[5, 0], [10, 0]], ticks=5, percept=True, cams=["NO_SUCH_CAM"])
        assert bad["ok"] is False and bad["status"]["mode"] == "hold" and bad["status"]["step"] == 0
        # NaN in apply_plan and set_control rejected before mutating state/notices
        assert c.call("apply_plan", waypoints=[[float("nan"), 0], [5, 0]], ticks=5)["ok"] is False
        assert c.call("set_control", steer=0.0, throttle=-0.5, brake=0.0, ticks=0)["ok"] is False
        # Failed set_control(throttle=-0.5, ticks=0) must NOT have leaked a notice onto the next command
        ok_r = c.call("hold", ticks=1)
        assert ok_r["ok"] and "notices" not in ok_r["result"]
        # Invalid hold ticks=0 / -5 and run_until_event max_ticks=0 rejected
        assert c.call("hold", ticks=0)["ok"] is False
        assert c.call("hold", ticks=-5)["ok"] is False
        assert c.call("run_until_event", event="stopped", max_ticks=0)["ok"] is False
    finally:
        _finish(s)


def test_truth_log_on_sensors_uses_true_hero_pose(make_session, monkeypatch):
    """Regression for P1-6: TRUTH_LOG=1 on a noisy sensors session must write truth.json in the
    TRUE hero pose, not offset by GNSS noise."""
    monkeypatch.setenv("TRUTH_LOG", "1")
    monkeypatch.setenv("TRUTH_DENSE", "0")
    s = make_session("sensors", gnss_noise=5.0)
    try:
        s.c.call("percept")
        truth = json.loads((s.out / "truth" / "frame_00000" / "truth.json").read_text())
        lead = next(a for a in truth["actors"] if a["id"] == 2)
        # Hero is at (0, 0, yaw=90), lead is at (-5, 20) -> exact ego coords are fwd=20.0, left=-5.0
        assert lead["ego"]["fwd"] == pytest.approx(20.0, abs=0.1)
        assert lead["ego"]["left"] == pytest.approx(-5.0, abs=0.1)
    finally:
        _finish(s)


def test_scenarios_lookahead_around_turn_and_filter_none(make_session, tmp_path):
    """Regression for P1-5: _scenarios() passes trigger yaw (not ego yaw) and filters ahead=None."""
    s = make_session("privileged", privileged_extras=_extras_cfg(tmp_path))
    try:
        # Build a route that turns 180 deg: north along x=0 (y=0..40), east (x=0..10, y=40), south (x=10, y=40..0)
        pts = np.array([[0.0, 0.0], [0.0, 40.0], [10.0, 40.0], [10.0, 0.0]], dtype=float)
        s.agent._route = pts
        s.agent._route_cum = geo.cumulative_arclength(pts)
        s.agent._route_idx, s.agent._route_s = 0, 0.0
        s.scenario.config = types.SimpleNamespace(scenario_configs=[
            # Trigger on the southbound leg (yaw=-90, >90 deg from ego yaw=+90), ~60 m ahead along route
            types.SimpleNamespace(type="DynamicObjectCrossing", name="AfterTurn",
                                  trigger_points=[TF(V(10.0, 30.0), Rot(-90.0))], other_parameters={}),
            # Trigger far off route -> ahead is None -> MUST be filtered out when lookahead_m is set
            types.SimpleNamespace(type="ControlLoss", name="OffRoute",
                                  trigger_points=[TF(V(500.0, 500.0), Rot(90.0))], other_parameters={}),
        ])
        scens = s.agent._scenarios()
        assert [sc["name"] for sc in scens] == ["AfterTurn"]
        assert scens[0]["trigger_ahead_m"] == pytest.approx(60.0, abs=0.5)
    finally:
        _finish(s)


def test_map_first_session(make_session, tmp_path, monkeypatch):
    """The daemon drafts the map; no moving command runs without the driver's refined map of this look."""
    from test_text_map import FakeService, box
    service = FakeService([box("vehicle", 20.0, 0.0)])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["sam3"]})
    c, code = s.c, tmp_path / "code"
    plan = dict(waypoints=[[3, 0], [6, 0], [9, 0]], target_speed=4, ticks=5)

    r = c.call("apply_plan", **plan)
    assert r["ok"] is False and "map=" in r["error"] and r["status"]["step"] == 0
    assert c.call("hold")["ok"]                                       # braking without advancing needs no map
    (code / "blind.txt").write_text("MAP step=0\nCHECKED: nothing\n")
    assert "not looked at step 0" in c.call("apply_plan", map="blind.txt", **plan)["error"]   # no look, no map
    p = c.call("percept")
    assert isinstance(p["map"], list) and p["map"][0].startswith("MAP step=0 DRAFT")
    assert service.addr not in json.dumps(p) and "map.json" not in p["files"]
    n = len(service.calls)
    assert c.call("percept")["map"] == p["map"] and len(service.calls) == n   # one draft per tick
    leaked = [k for k in _keys(p) if any(k.startswith(w) for w in _PRIVILEGED_WORDS)]
    assert not leaked, leaked

    draft = "\n".join(p["map"])
    (code / "m.txt").write_text(draft)
    assert "CHECKED" in c.call("apply_plan", map="m.txt", **plan)["error"]     # the draft itself will not do
    (code / "m.txt").write_text("CHECKED: CAM_FRONT\n" + draft)
    assert "MAP step" in c.call("apply_plan", map="m.txt", **plan)["error"]
    (tmp_path / "outside.txt").write_text(draft + "\nCHECKED: CAM_FRONT")
    (code / "link.txt").symlink_to(tmp_path / "outside.txt")
    for outside in (str(tmp_path / "outside.txt"), "../outside.txt", "link.txt"):
        assert "not in your code dir" in c.call("apply_plan", map=outside, **plan)["error"]
    assert "no such file" in c.call("apply_plan", map="nope.txt", **plan)["error"]

    (code / "m.txt").write_text(draft + "\nCHECKED: CAM_FRONT, nothing on the road\n")
    assert (s.out / "frames" / "frame_00000" / "CAM_FRONT_full.jpg").is_file()   # whatever code.full_res_frames says
    assert "full_jpg" in (s.out / "frames" / "cameras.json").read_text()
    bad = c.call("apply_plan", map="m.txt", waypoints=[[3, 0]], ticks=5)
    assert bad["ok"] is False and not list((s.out / "maps").glob("step_*"))      # archived only when it ran
    r = c.call("apply_plan", map=str(code / "m.txt"), percept=True, **plan)
    assert r["ok"] and r["map"][0].startswith("MAP step=5 DRAFT")     # the next draft comes with the result
    c.call("percept")
    stale = c.call("tick", n=2, map="m.txt")
    assert stale["ok"] is False and "of step 0 and the car is now at step 5" in stale["error"]
    assert (s.out / "maps" / "step_00000.txt").read_text().startswith("MAP step=0")
    assert "map=<path>" in c.call("help")["commands"]
    service.fail = {"/segment"}                                       # a dead model never blocks the look
    (code / "m.txt").write_text(draft.replace("step=0", "step=5") + "\nCHECKED: CAM_FRONT\n")
    r = c.call("tick", n=1, map="m.txt", percept=True)
    assert r["ok"] and any(row.startswith("!! SAM 3") for row in r["map"])
    _finish(s)                                                        # shutdown needs no map
    service.srv.shutdown()


def _lead_past_pose(now, then):
    """LEAD's BaseAgent.ego_past_positions / ego_past_yaws for one past tick, from true CARLA poses (x, y, yaw_deg)."""
    yaw_now, yaw_then = math.radians(now[2]), math.radians(then[2])
    rot = np.array([[math.cos(-yaw_now), -math.sin(-yaw_now)], [math.sin(-yaw_now), math.cos(-yaw_now)]])
    dx, dy = (np.array(then[:2]) - np.array(now[:2])) @ rot.T
    return dx, dy, (yaw_then - yaw_now + math.pi) % (2 * math.pi) - math.pi


@pytest.mark.parametrize("refine", [False, True])
def test_map_first_lidar_session(make_session, tmp_path, monkeypatch, refine):
    """LIDAR=1: LEAD's LiDARs and radars on the rig, their last ticks in every TransFuser call -- looks and bursts --
    with the car's motion between them as LEAD's own agent computes it, and nothing of them for the driver.
    MAP_LIDAR=1 on top (refine): every result, looks and bursts, is checked against the cloud of its tick."""
    from test_text_map import FakeService, box
    from reins import tfv6_server
    service = FakeService([box("vehicle", 20.0, 0.0)])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    monkeypatch.setenv("TFV6_LIDAR", "1")
    code = tmp_path / "code"
    monkeypatch.setenv("PROBE_MAP_DIR", str(code))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    # the fake sim's LiDARs give 3 returns each: a real tick has thousands, so the check would refuse them as a fault
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"], "gate": False,
                                          "lidar_refine": refine, "lidar_min_points": 1})
    c = s.c
    specs = s.agent.sensors()
    lidars = [x for x in specs if x["type"] == "sensor.lidar.ray_cast"]
    radars = [x for x in specs if x["type"] == "sensor.other.radar"]
    assert [(x["id"], x["x"], x["y"], x["z"], x["roll"], x["pitch"], x["yaw"]) for x in lidars] == [
        ("lidar1", 0.0, 0.0, 2.5, 0.0, 0.0, -90.0), ("lidar2", 0.0, 0.0, 2.5, 0.0, 0.0, -270.0)]
    assert [(x["id"], x["x"], x["z"], x["yaw"], x["horizontal_fov"], x["vertical_fov"]) for x in radars] == [
        ("radar1", 2.6, 0.6, -45.0, 90, 0.1), ("radar2", 2.6, 0.6, 45.0, 90, 0.1),
        ("radar3", -2.6, 0.6, 135.0, 90, 0.1), ("radar4", -2.6, 0.6, 225.0, 90, 0.1)]
    assert all(math.sqrt(x["x"] ** 2 + x["y"] ** 2 + x["z"] ** 2) <= 3.0 for x in lidars + radars)   # the leaderboard's limit
    assert sum(x["type"] == "sensor.camera.rgb" for x in specs) == 8

    p = c.call("percept")
    first = service.bodies[-1]["lidar"]
    assert [(t["i"], t["step"], t["dx"], t["dy"], t["dyaw"]) for t in first["ticks"]] == [(0, 0, 0.0, 0.0, 0.0)]
    pts = tfv6_server.decode_f32(first["ticks"][0]["lidar"]["lidar1"])        # the float32 run_step got, x y z
    assert np.array_equal(pts, np.array([[10.0, 0.0, -2.0], [4.0, 6.0, -1.0], [-8.0, -3.0, 0.5]], np.float32))
    assert tfv6_server.decode_f32(first["ticks"][0]["radar"]["radar4"]).shape == (2, 4)
    n = len(service.bodies)
    r = c.call("apply_plan", waypoints=[[3, 0], [6, 1], [9, 3], [12, 6]], target_speed=5, ticks=30, percept=True)
    assert r["ok"] and r["status"]["step"] == 30
    calls = [b for path, b in zip(service.calls[n:], service.bodies[n:]) if path == "/scene"]
    assert len(calls) >= 3                                       # bursts at 10 and 20, the look at 30
    for b in calls:                                              # every call: the last ticks, newest first, none skipped
        ticks = b["lidar"]["ticks"]
        now = ticks[0]["step"]
        assert [t["step"] for t in ticks] == list(range(now, now - 10, -1)) and [t["i"] for t in ticks] == list(range(10))
        assert all("lidar" in t for t in ticks)                  # the older 5 too: their radar is filtered with it
        assert tfv6_server.payload_ticks(b["lidar"]) and b["lidar"]["key"] == first["key"]
    ticks = calls[-1]["lidar"]["ticks"]
    assert ticks[0]["step"] == 30
    for t in ticks:                                              # the motion as LEAD's agent has it, from the true poses
        dx, dy, dyaw = _lead_past_pose(s.trail[30], s.trail[t["step"]])
        assert (t["dx"], t["dy"]) == (pytest.approx(dx, abs=0.25), pytest.approx(dy, abs=0.25)), t["i"]
        assert t["dyaw"] == pytest.approx(dyaw, abs=1e-6)
    assert ticks[9]["dx"] < -1.0 and ticks[9]["dyaw"] > 0.02     # it drove forward, turning left: + in LEAD's sense

    # Nothing of it for the driver: not in a reply, not in the rig it is told about, not in frames/ or its code dir.
    for reply in (p, r, c.call("get_state"), c.call("status")):
        text = json.dumps(reply).replace(str(tmp_path), "<session>").lower()      # this test's own name has the word in it
        for word in ("lidar", "radar"):
            assert word not in text, text[max(0, text.find(word) - 300):text.find(word) + 50]
    assert [cam["id"] for cam in c.call("get_state")["state"]["ego_body"]["cameras"]] == [
        "CAM_FRONT", "CAM_BACK"] + [f"TFV6_{i}" for i in range(1, 7)]
    for root in (s.out / "frames", code):
        for f in root.rglob("*"):
            assert "lidar" not in f.name.lower() and "radar" not in f.name.lower(), f
            if f.suffix in (".json", ".txt"):
                text = f.read_text().replace(str(tmp_path), "<session>").lower()
                assert "lidar" not in text and "radar" not in text, f
    log = s.out / "maps" / "lidar.jsonl"
    if refine:
        # the box at 20 m has no returns, and neither has the road around it: the beams did not get there, so it stays
        rows = [json.loads(x) for x in log.read_text().splitlines()]
        assert [(x["step"], x["look"]) for x in rows if x["step"] in (0, 10, 20, 30)] == [(0, True), (10, False), (20, False), (30, True)]
        assert all(x["ok"] and x["unsure"] and x["unsure"][0][0] == "vehicle" for x in rows), rows
        assert {x["unsure"][0][3] for x in rows} == {"not reached"} and not any(x["dropped"] for x in rows)
        assert p["map"][0].startswith("MAP step=0 DRAFT") and not [ln for ln in p["map"] + r["map"] if ln.startswith("!!")]
    else:
        assert not log.exists()
    _finish(s)
    service.srv.shutdown()


def test_map_first_without_the_gate_still_keeps_the_maps(make_session, tmp_path, monkeypatch):
    from test_text_map import FakeService
    service = FakeService([])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["sam3"], "gate": False})
    draft = "\n".join(s.c.call("percept")["map"])
    (tmp_path / "code" / "m.txt").write_text(draft + "\nCHECKED: CAM_FRONT\n")
    assert s.c.call("tick", n=1, map="m.txt")["ok"] and s.c.call("tick", n=1)["ok"]
    assert [p.name for p in (s.out / "maps").glob("step_*")] == ["step_00000.txt"]
    _finish(s)
    service.srv.shutdown()


def test_stop_zone_is_remembered_locked_and_stopped_at(make_session, tmp_path, monkeypatch):
    """A stop sign from first sight to a counted stop: the zone keeps its place on the road, the driver cannot
    move it, stop_at brakes to it whatever the burst length, and the map says when the stop is made."""
    from test_text_map import FakeService, box
    service = FakeService([])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    code = tmp_path / "code"
    monkeypatch.setenv("PROBE_MAP_DIR", str(code))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", gnss_noise=0.5, text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"],
                                                          "track_every_ticks": 0})     # the fake boxes do not move during a burst
    c, hero, ZONE = s.c, s.hero, 25.0                                 # the zone's centre, on the car's line
    plan = dict(waypoints=[[4, 0], [8, 0]], target_speed=5)           # far too short a plan: stop_at lengthens it

    def look(seen=True, **kw):
        service.boxes = [box("stop_sign", ZONE - hero.tf.location.y, 0.0, 3.0, 3.0)] if seen else []
        return c.call("percept", **kw)["map"]

    def refine(rows, change=lambda t: t):
        (code / "m.txt").write_text(change("\n".join(rows)) + "\nCHECKED: CAM_FRONT\n")
        return "m.txt"

    def zone(rows):
        return next((r for r in rows if r.startswith("  Z1 ")), None)

    rows = look()
    assert "centre at fwd 25.0, left +0.0; seen in 1 look; NOT DONE" in zone(rows) and not any(r.startswith("  S") for r in rows)
    r = c.call("apply_plan", map=refine(rows, lambda t: t.replace("fwd 25.0", "fwd 31.0")), stop_at="Z1", ticks=20, **plan)
    assert r["ok"] is False and "STOP ZONES part was changed" in r["error"] and r["status"]["step"] == 0
    assert "stop zone Z7" in c.call("apply_plan", map=refine(rows), stop_at="Z7", ticks=20, **plan)["error"]
    assert "target_speed" in c.call("apply_plan", map="m.txt", stop_at="Z1", ticks=20, waypoints=[[4, 0], [8, 0]])["error"]
    assert "not on your plan" in c.call("apply_plan", map="m.txt", stop_at="Z1", ticks=20, target_speed=5, waypoints=[[3, 3], [4, 9]])["error"]
    assert "metres" in c.call("apply_plan", map="m.txt", stop_at="there", ticks=20, **plan)["error"]

    r = c.call("apply_plan", map="m.txt", stop_at="Z1", ticks=40, **plan)     # a burst that ends on the way
    assert r["result"]["reason"] == "ticks" and r["status"]["plan_done"] is False
    assert 5.0 < r["status"]["stop_at"]["to_go_m"] < 23.5 and r["status"]["speed_mps"] > 3.0
    rows = look(seen=False)                                           # not detected on this look: still known
    assert "not in this one" in zone(rows)
    assert float(zone(rows).split("fwd ")[1].split(",")[0]) == pytest.approx(ZONE - hero.tf.location.y, abs=0.3)
    r = c.call("apply_plan", map=refine(rows), stop_at="z1", ticks=400, **plan)
    assert r["result"]["reason"] == "stopped_at" and r["result"]["ticks_advanced"] < 250   # ended by itself
    assert hero.speed == 0.0 and ZONE - hero.tf.location.y == pytest.approx(1.5, abs=0.6)
    assert abs(hero.tf.location.x) < 0.6 and abs(hero.tf.rotation.yaw - 90.0) < 8.0        # and in its lane
    rows = look(seen=False)
    assert "DONE: you stood still 1." in zone(rows) and "NOT DONE" not in zone(rows)
    assert c.call("tick", n=10, map=refine(rows))["result"]["ticks_advanced"] == 10        # waiting on is a plain tick

    rows = look(seen=False)                                           # metres: the front bumper at that distance
    y0 = hero.tf.location.y
    r = c.call("apply_plan", map=refine(rows), stop_at=12.0, ticks=400, **plan)
    assert r["result"]["reason"] == "stopped_at" and r["status"]["stop_at"]["point"] == "12 m"
    assert hero.tf.location.y - y0 + 2.44 == pytest.approx(12.0, abs=0.6)
    assert zone(look(seen=False)) is None                             # left behind
    closed = [json.loads(x) for x in (s.out / "maps" / "stop_zones.jsonl").read_text().splitlines()]
    assert [(z["id"], z["done"]) for z in closed] == [("Z1", True)]
    rows = look(seen=False)                                           # too late to stop there: say so
    refine(rows)
    c.call("apply_plan", map="m.txt", ticks=40, waypoints=[[5, 0], [30, 0]], target_speed=6)
    r = c.call("apply_plan", map=refine(look(seen=False)), stop_at=3.0, ticks=100, **plan)
    assert any("too late" in n for n in r["result"]["notices"]) and r["result"]["reason"] == "stopped_at"
    assert "stop_at" not in c.call("hold")["status"]

    turn = [[3 + 7 * math.sin(a), 7 - 7 * math.cos(a)] for a in np.linspace(0.0, math.radians(110), 10)]   # past 90 degrees
    r = c.call("apply_plan", map=refine(look(seen=False)), stop_at=14.0, ticks=400, waypoints=[[1.5, 0]] + turn, target_speed=3.5)
    assert r["result"]["reason"] == "stopped_at" and r["result"]["ticks_advanced"] > 40 and r["status"]["stop_at"]["to_go_m"] < 1.0
    c.call("apply_plan", map=refine(look(seen=False)), stop_at=8.0, ticks=5, **plan)
    r = c.call("run_until_event", event="plan_done", max_ticks=900, map=refine(look(seen=False)))
    assert r["result"]["reason"] == "stopped_at"                      # a plan with a stop ends at the stop
    _finish(s)
    service.srv.shutdown()


def test_tracking_asks_during_a_burst_and_keeps_ids(make_session, tmp_path, monkeypatch):
    """TransFuser is also asked every track_every_ticks of a command; ids last, speeds come from movement, and a
    failed call in between costs nothing but that sample."""
    from test_text_map import FakeService, box
    service = FakeService([box("vehicle", 20.0, 0.0, speed=7.0), box("vehicle", 12.0, 3.5, yaw=180.0, speed=5.0)])     # it says they drive
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"], "gate": False})
    c = s.c
    rows = c.call("percept")["map"]
    ids = {r.split()[0] for r in rows if " vehicle;" in r}
    assert len(ids) == 2 and all("a guess from one image" in r for r in rows if " vehicle;" in r)
    n = len(service.calls)
    rows = c.call("hold", ticks=40, percept=True)["map"]
    assert len(service.calls) - n == 4                                 # at ticks 10, 20 and 30, and the look at 40
    assert {r.split()[0] for r in rows if " vehicle;" in r} == ids
    assert all("standing still for 2 s" in r for r in rows if " vehicle;" in r), rows
    service.fail = {"/scene"}                                          # the call at tick 50 is made and fails
    c.call("hold", ticks=15)
    while len(service.calls) - n < 5:
        pass
    service.fail = set()
    rows = c.call("percept")["map"]
    assert {r.split()[0] for r in rows if " vehicle;" in r} == ids and not any(r.startswith("!!") for r in rows)
    log = [json.loads(x) for x in (s.out / "maps" / "tracks.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [0, 10, 20, 30, 40, 50, 55] and [r["ok"] for r in log] == [True] * 5 + [False, True]
    assert not list((s.out / "frames").glob("**/_burst"))             # nothing of it in the driver's frames
    _finish(s)
    service.srv.shutdown()


def test_crossing_names_a_start_and_the_timed_start_is_watched(make_session, tmp_path, monkeypatch):
    """Oncoming cars 27 m apart at 11 m/s in the next lane: `crossing` finds a start, start_in drives it without contact, and
    a car that is suddenly faster makes the car brake before it is in the lane."""
    from reins import map_builder
    from test_text_map import FakeService, box
    service = FakeService([])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    real = map_builder.MapBuilder.burst
    monkeypatch.setattr(map_builder.MapBuilder, "burst", lambda self, *a: (real(self, *a), self.collect()))      # the fake world moves on meanwhile
    cfg = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())
    pid = {**cfg["pid"], "launch_throttle": 1.0, "speed_scale": 0.5, "speed_offset": 1.2, "lookahead_min": 2.2, "cruise_brake_ratio": 1.25,
           "cruise_brake": 0.4, "avoid_speed_band": [5.0, 6.7]}
    s = make_session("sensors", pid=pid, text_map={**cfg["text_map"], "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"], "gate": False})
    c, hero, V = s.c, s.hero, {"v": 11.0, "t0": 0.0, "x0": 60.0}
    agent_t = lambda: c_agent._sim_time
    import gc
    from reins.agent import ProbeAgent
    c_agent = next(o for o in gc.get_objects() if isinstance(o, ProbeAgent))

    def cars():                                                       # world: the ego starts at (0, 0) heading +y, its left is +x
        y = [V["x0"] + 27.0 * i - V["v"] * (agent_t() - V["t0"]) for i in range(-6, 60)]
        h = math.radians(hero.tf.rotation.yaw - 90.0)
        out = []
        for q in y:
            dx, dy = 3.5 - hero.tf.location.x, q - hero.tf.location.y
            f, l = dy * math.cos(h) - dx * math.sin(h), dx * math.cos(h) + dy * math.sin(h)
            if -25.0 < f < 60.0:
                out.append(box("vehicle", f, l, yaw=180.0 + math.degrees(h), speed=8.0))       # the single image reads 3 m/s low
        return out

    service.boxes = cars
    turn = [[x, 0.0] for x in (1.5, 3.0)] + [[3 + 6.5 * math.sin(a), 6.5 - 6.5 * math.cos(a)] for a in np.linspace(0.1, math.pi / 2, 8)] + [[9.5, 8], [9.5, 10], [9.5, 12], [9.5, 14]]
    ask = dict(waypoints=turn, target_speed=9.0)
    assert "percept first" in c.call("crossing", **ask)["error"]
    c.call("hold", ticks=160, percept=True)                          # the traffic gets measured
    got = None
    for _ in range(12):
        text = "\n".join(c.call("crossing", **ask)["crossing"])
        rows = [json.loads(x) for x in (s.out / "maps" / "crossings.jsonl").read_text().splitlines()]
        got = rows[-1]["asked"]["best"]
        if got:
            break
        c.call("hold", ticks=7, percept=True)
    assert got and f"start_in={got['wait']}" in text, text
    assert c.call("status")["status"]["speed_mps"] == 0.0

    r = c.call("apply_plan", start_in=got["wait"], ticks=10, **ask)
    assert r["ok"] and r["result"]["ticks_advanced"] == got["wait"] + 10 and r["status"]["start_in"] == {"ticks_to_start": 0, "aborted": False}
    r = c.call("tick", n=45)
    assert r["result"]["reason"] in ("ticks", "aborted", "plan_end") and hero.tf.location.y > 1.0 and hero.tf.location.x >= 0.0      # (the fake car is slower than a real one)

    _finish(s)
    service.srv.shutdown()


def test_a_timed_start_is_aborted_when_the_way_closes(make_session, tmp_path, monkeypatch):
    from reins import map_builder
    from test_text_map import FakeService, box
    service = FakeService([])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    real = map_builder.MapBuilder.burst
    monkeypatch.setattr(map_builder.MapBuilder, "burst", lambda self, *a: (real(self, *a), self.collect()))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"], "gate": False})
    c, hero = s.c, s.hero
    ahead = [[float(x), 0.0] for x in range(2, 31, 2)]
    c.call("hold", ticks=30, percept=True)
    assert "start_in=0" in "\n".join(c.call("crossing", waypoints=ahead, target_speed=5)["crossing"])       # nobody there
    service.boxes = lambda: [box("vehicle", 9.0 - hero.tf.location.y, 0.0, 4.6, 2.0, yaw=90.0)]             # now somebody stands across the road
    r = c.call("apply_plan", waypoints=ahead, target_speed=5, start_in=20, ticks=60)
    assert r["result"]["reason"] == "aborted" and r["result"]["aborted"]["when"] == "while waiting" and hero.tf.location.y < 0.5
    assert r["result"]["ticks_advanced"] < 20
    c.call("percept")
    r = c.call("apply_plan", waypoints=ahead, target_speed=5, start_in=0, ticks=12, abort_below=0)           # the driver may switch it off
    assert r["result"]["reason"] == "ticks" and r["status"]["speed_mps"] > 0.5
    # the path is driven to its end long before the ticks are over: the burst ends there, with the car still rolling
    r = c.call("tick", n=400)
    assert r["result"]["reason"] == "plan_end" and r["result"]["ticks_advanced"] < 390 and r["status"]["speed_mps"] > 2.0 and "next plan" in r["result"]["what_now"]
    c.call("percept")
    assert "only from standstill" in c.call("crossing", waypoints=ahead, target_speed=5)["error"]
    assert "only from standstill" in c.call("apply_plan", waypoints=ahead, target_speed=5, start_in=5, ticks=5)["error"]
    _finish(s)
    service.srv.shutdown()


def test_the_guard_of_a_timed_start_uses_the_map_and_needs_eyes(make_session, tmp_path, monkeypatch):
    """What the driver corrected counts in the guard too; without answers from TransFuser nobody sets off; a map without the
    .json of save() is refused; a red light on the map comes first in the answer."""
    from reins import map_builder
    from reins.map_lib import textmap
    from test_text_map import FakeService, box
    service = FakeService([box("vehicle", 12.0, -1.6, 4.6, 2.0)])                        # a parked car, its box too far into the way
    code = tmp_path / "code"
    for k, v in (("CARLA_PROBE_PERCEPTION_ADDR", ""), ("TFV6_CAMERAS", "1"), ("PROBE_MAP_DIR", str(code)), ("CARLA_PROBE_CODE_DIR", str(code))):
        monkeypatch.setenv(k, v)
    code.mkdir(exist_ok=True)
    real = map_builder.MapBuilder.burst
    monkeypatch.setattr(map_builder.MapBuilder, "burst", lambda self, *a: (real(self, *a), self.collect()))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"]})
    c, hero = s.c, s.hero
    service.boxes = lambda: [box("vehicle", 12.0 - hero.tf.location.y, -1.6, 4.6, 2.0)]
    ask = dict(waypoints=[[float(x), 0.0] for x in range(2, 23, 2)], target_speed=5)

    def refined(edit=lambda m: None):
        r = c.call("percept")
        m = textmap.load(r["frames_dir"])
        edit(m)
        m.save(checked="CAM_FRONT")
        return str(code / f"map_{r['status']['step']:05d}.txt")

    r = c.call("percept")
    m = textmap.load(r["frames_dir"]); m.save(checked="CAM_FRONT")
    c.call("hold", ticks=40, percept=True, map=str(code / f"map_{r['status']['step']:05d}.txt"))
    assert "NO START" in "\n".join(c.call("crossing", map=refined(), **ask)["crossing"])
    right = refined(lambda m: m.move(m.objects[0]["id"], 12.0, -2.7, note="it stands at the kerb"))
    assert "start_in=0" in "\n".join(c.call("crossing", map=right, **ask)["crossing"])
    r = c.call("apply_plan", map=right, start_in=8, ticks=6, **ask)
    assert r["result"]["reason"] == "ticks" and r["result"]["ticks_advanced"] == 14, r       # not aborted because of the box as TransFuser draws it
    c.call("hold", ticks=30, map=refined())

    red = refined(lambda m: m.light("red", 9.0, 2.0))
    assert "FIRST: your map shows a RED light" in "\n".join(c.call("crossing", map=red, **ask)["crossing"])
    by_hand = code / "mine.txt"
    by_hand.write_text(Path(red).read_text())
    assert "save() of lib/textmap.py writes" in c.call("crossing", map=str(by_hand), **ask)["error"]

    right = refined(lambda m: m.move(m.objects[0]["id"], m.objects[0]["fwd"], -2.7))
    service.fail = {"/scene"}                                                               # from now on no answers
    r = c.call("apply_plan", map=right, start_in=60, ticks=20, **ask)
    assert r["result"]["reason"] == "aborted" and "no answer from TransFuser" in r["result"]["aborted"]["because_of"]
    assert r["result"]["ticks_advanced"] < 40
    c.call("percept")
    assert "TransFuser did not answer" in c.call("crossing", **ask)["error"]
    _finish(s)
    service.srv.shutdown()


def test_a_light_set_beside_a_stop_zone_is_accepted(make_session, tmp_path, monkeypatch):
    from reins.map_lib import textmap
    from test_text_map import FakeService, box
    service = FakeService([box("stop_sign", 12.0, 0.0, 3.0, 3.0)])
    code = tmp_path / "code"
    for k, v in (("CARLA_PROBE_PERCEPTION_ADDR", ""), ("TFV6_CAMERAS", "1"), ("PROBE_MAP_DIR", str(code)), ("CARLA_PROBE_CODE_DIR", str(code))):
        monkeypatch.setenv(k, v)
    code.mkdir(exist_ok=True)
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"]})
    r = s.c.call("percept")
    m = textmap.load(r["frames_dir"])
    m.light("red", 14.0, -3.0)
    text = m.save(checked="CAM_FRONT")
    assert "the map also shows a light at Z1" in text
    r = s.c.call("hold", ticks=2, map=str(code / f"map_{r['status']['step']:05d}.txt"))
    assert r["ok"], r
    ask = dict(waypoints=[[float(x), 0.0] for x in range(2, 23, 2)], target_speed=5)
    s.c.call("percept")
    assert "FIRST: Z1 is NOT DONE" in "\n".join(s.c.call("crossing", **ask)["crossing"])
    _finish(s)
    service.srv.shutdown()


def test_a_passed_stop_zone_cannot_hold_the_car(make_session, tmp_path, monkeypatch):
    from test_text_map import FakeService, box
    service = FakeService([box("stop_sign", 9.0, 0.0, 3.0, 3.0)])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"], "gate": False})
    c = s.c
    c.call("percept")
    service.boxes = []
    while s.hero.tf.location.y < 11.5:
        c.call("apply_plan", waypoints=[[4, 0], [8, 0], [12, 0], [16, 0]], target_speed=3, ticks=3)
    c.call("hold", ticks=20)
    row = next(r for r in c.call("percept")["map"] if r.startswith("  Z1 "))
    assert "PASSED: it is behind you" in row and "stop_at" not in row
    r = c.call("apply_plan", waypoints=[[4, 0], [8, 0]], target_speed=3, ticks=3, stop_at="Z1")
    assert r["ok"] is False and "behind you" in r["error"]
    _finish(s)
    service.srv.shutdown()


def test_stop_at_belongs_to_sessions_with_stop_zones(make_session):
    s = make_session("sensors")
    r = s.c.call("apply_plan", waypoints=[[3, 0], [6, 0]], target_speed=4, ticks=5, stop_at=5)
    assert r["ok"] is False and "not available" in r["error"] and not any("stop_at" in k for k in s.c.call("help")["commands"])
    _finish(s)


def test_map_first_is_off_by_default_and_sensors_only(make_session):
    s = make_session("sensors")
    assert "map" not in s.c.call("percept") and "map=<path>" not in s.c.call("help")["commands"]
    assert s.c.call("tick", n=1)["ok"]
    _finish(s)
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    with pytest.raises(AssertionError, match="sensors"):
        make_session("privileged", text_map={**tm, "enabled": True, "perception_addr": "127.0.0.1:1", "sources": ["sam3"]})


def test_notices_for_speed_band_and_negative_throttle(make_session, tmp_path):
    s = make_session("privileged", pid={**yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["pid"], "avoid_speed_band": [5.0, 6.7]})
    c = s.c
    r = c.call("apply_plan", waypoints=[[5, 0], [10, 0], [20, 0]], ticks=2, target_speed=6.0, why="t")
    assert any("gearbox" in n for n in r["result"].get("notices", [])), r["result"]
    r = c.call("set_control", steer=0.0, throttle=-0.5, brake=0.0, ticks=1, why="t")
    assert any("no reverse" in n for n in r["result"].get("notices", [])), r["result"]
    r = c.call("set_control", steer=0.0, throttle=0.2, brake=0.0, ticks=1, why="t")
    assert "notices" not in r["result"]
    _finish(s)


def test_behaviour_reader_survives_nested_actor_lists():
    import types as _t
    from reins import privileged_extras as px
    a1 = _t.SimpleNamespace(id=11, type_id="vehicle.audi.tt")
    a2 = _t.SimpleNamespace(id=12, type_id="static.prop.constructioncone")

    class ActorFlow:                         # name matters: the reader keys on the node class
        def __init__(self):
            self._actor_list = [[a1], [a2, None]]
            self._is_constant_velocity_active = True

    class Tree:
        def iterate(self):
            yield ActorFlow()

    sc = _t.SimpleNamespace(config=_t.SimpleNamespace(type="ConstructionObstacleTwoWays"), behavior_tree=Tree(),
                            other_actors=[[a2]])
    beh = px.actor_behaviours(_t.SimpleNamespace(list_scenarios=[sc]))
    assert beh[11]["reacts_to_you"].startswith("no") and 12 in beh
    assert px.actor_behaviours(_t.SimpleNamespace(list_scenarios=[_t.SimpleNamespace(behavior_tree=1 / 1)])) == {}


def test_uturn_final_segment_and_tight_return_leg_do_not_abort(make_session):
    """Regression for BLOCKER 3:
    (a) Entering the final segment of a U-turn while heading still lags >90 deg behind `last`
        (`last[0] < 0`, `remaining_s > 1.5`) must NOT abort or slam full brake.
    (b) Tight U-turn with close return leg must NOT jump `_plan_seg` unboundedly from 0 -> 3."""
    s = make_session("privileged")
    try:
        # Install a U-turn plan directly in world coords (ego starts at (0, 0, yaw=90 -> +y is fwd, -x is left)):
        # ego waypoints [[5,0],[8,4],[4,8],[-2,8]] -> world: (0,5), (-4,8), (-8,4), (-8,-2)
        ag = s.agent
        ag._mode = "plan"
        ag._plan_start_world = np.array([[0.0, 0.0]], dtype=float)
        ag._plan_world = np.array([[0.0, 5.0], [-4.0, 8.0], [-8.0, 4.0], [-8.0, -2.0]], dtype=float)
        ag._plan_speed = 4.0
        ag._plan_done = False
        ag._track_pose = None

        # (a) Place ego just past (-8, 4) heading +85 deg (nearly +y, so final waypoint (-8, -2) is behind in ego x)
        ag._plan_seg = 3  # on final segment (-8, 4) -> (-8, -2)
        ag._ego = {"x": -8.0, "y": 3.8, "yaw": 85.0, "speed": 3.0}
        ctrl = ag._compute_control()
        assert ag._plan_done is False
        assert ctrl.brake < 0.99

        # Once ego actually reaches within 1.5 m of the final waypoint (-8, -2), it finishes cleanly
        ag._ego = {"x": -8.0, "y": -1.0, "yaw": -90.0, "speed": 2.0}
        ctrl_end = ag._compute_control()
        assert ag._plan_done is True
        assert ctrl_end.brake == 1.0

        # (b) Tight U-turn with return leg ~3.5 m away: world coords along +x (yaw=0):
        # track_ego starts at (0,0) -> (5,0) -> (7,1.75) -> (5,3.5) -> (0,3.5)
        ag._plan_start_world = np.array([[0.0, 0.0]], dtype=float)
        ag._plan_world = np.array([[5.0, 0.0], [7.0, 1.75], [5.0, 3.5], [0.0, 3.5]], dtype=float)
        ag._plan_seg = 0
        ag._plan_done = False
        # Ego at (3.5, 1.8) heading 30 deg: closer to return leg seg 3 (1.7 m) than seg 0 (1.8 m)
        ag._ego = {"x": 3.5, "y": 1.8, "yaw": 30.0, "speed": 3.0}
        ctrl_tight = ag._compute_control()
        assert ag._plan_seg < 3, f"jumped to return leg seg={ag._plan_seg}"
        assert ag._plan_done is False
        assert ctrl_tight.brake < 0.99
    finally:
        _finish(s)


def test_scenarios_on_route_retains_active_scenario_past_trigger(make_session, tmp_path):
    """Regression for BLOCKER 4: an active/running scenario whose trigger is >1 m behind ego
    (ahead is None) must be retained, while unstarted and finished scenarios with ahead=None are dropped."""
    s = make_session("privileged", privileged_extras=_extras_cfg(tmp_path))
    try:
        pts = np.array([[0.0, 0.0], [0.0, 100.0]], dtype=float)
        s.agent._route = pts
        s.agent._route_cum = geo.cumulative_arclength(pts)
        # Ego is at y=20 (20 m along route)
        s.agent._route_idx, s.agent._route_s = 0, 20.0

        cfg_active = types.SimpleNamespace(
            type="ConstructionObstacleTwoWays", name="ActivePastTrigger",
            trigger_points=[TF(V(0.0, 5.0), Rot(90.0))], other_parameters={"speed": 5},
        )
        cfg_done = types.SimpleNamespace(
            type="DynamicObjectCrossing", name="FinishedPastTrigger",
            trigger_points=[TF(V(0.0, 2.0), Rot(90.0))], other_parameters={},
        )
        cfg_unstarted = types.SimpleNamespace(
            type="ControlLoss", name="UnstartedPastTrigger",
            trigger_points=[TF(V(0.0, 10.0), Rot(90.0))], other_parameters={},
        )
        cfg_ahead = types.SimpleNamespace(
            type="ParkingCrossingPedestrian", name="Upcoming",
            trigger_points=[TF(V(0.0, 50.0), Rot(90.0))], other_parameters={},
        )
        s.scenario.config = types.SimpleNamespace(
            scenario_configs=[cfg_active, cfg_done, cfg_unstarted, cfg_ahead]
        )
        s.scenario.list_scenarios = [
            types.SimpleNamespace(config=cfg_active, behavior_tree=types.SimpleNamespace(status="RUNNING")),
            types.SimpleNamespace(config=cfg_done, behavior_tree=types.SimpleNamespace(status="SUCCESS")),
        ]

        scens = s.agent._scenarios()
        names = [sc["name"] for sc in scens]
        assert names == ["ActivePastTrigger", "Upcoming"], scens
        active_row = scens[0]
        assert active_row["started"] is True and active_row["trigger_ahead_m"] is None
        assert active_row["task"] != "" and active_row["parameters"] == {"speed": 5}
    finally:
        _finish(s)


def test_route_stop_ahead_matches_carla_running_stop_test(make_session):
    """Regression for BLOCKER 5: _route_stop_ahead uses unrotated extent clamped at max(0.5, |ext|) x 1.2,
    matching CARLA RunningStopTest (atomic_criteria.py)."""
    s = make_session("privileged")
    try:
        # Route runs north along x=0 from y=0 to y=50
        pts = np.array([[0.0, 0.0], [0.0, 50.0]], dtype=float)
        s.agent._route = pts
        s.agent._route_cum = geo.cumulative_arclength(pts)
        s.agent._route_idx, s.agent._route_s = 0, 0.0

        # Asymmetric stop trigger extent (0.1, 2.0):
        # Unrotated + max(0.5, |ext|) * 1.2 -> half = (0.6, 2.4).
        # Center at (0.5, 20.0): x-dist 0.5 <= 0.6 -> hits at y = 20.0 - 2.4 = 17.6 m!
        # (A rotated extent at yaw=90 would have half=(2.4, 0.12) or un-clamped x-half=0.12 -> miss.)
        d_hit = s.agent._route_stop_ahead((0.5, 20.0), (0.1, 2.0))
        assert d_hit == pytest.approx(17.6, abs=0.1)

        # Center at (1.5, 20.0): x-dist 1.5 > 0.6 -> must NOT trigger (rotated box would false-positive!)
        d_miss = s.agent._route_stop_ahead((1.5, 20.0), (0.1, 2.0))
        assert d_miss is None
    finally:
        _finish(s)


def test_percept_accepts_empty_waypoints_and_log_failure_clears_advance(make_session):
    """Regression for MINORs:
    (a) _validate_percept_args allows empty waypoints=[] (matching points=[] and _clearance).
    (b) If _log raises after _start_advance sets self._advance, _advance is cleared so no second
        reply is sent later and TCP framing stays intact."""
    s = make_session("privileged")
    try:
        # (a) percept with waypoints=[] succeeds (both with empty points and with points for clearance)
        r0 = s.c.call("percept", waypoints=[], points=[])
        assert r0["ok"], r0
        r = s.c.call("percept", waypoints=[], points=[[5.0, 0.0]])
        assert r["ok"], r
        assert r["clearance"]["plan"] is None and len(r["clearance"]["points"]) == 1

        # (b) Inject one-shot failure in _log during an advancing command (hold ticks=2)
        orig_log = s.agent._log
        boom = {"done": False}

        def flaky_log(rec):
            if not boom["done"] and rec.get("cmd") == "hold":
                boom["done"] = True
                raise OSError("disk full")
            return orig_log(rec)

        s.agent._log = flaky_log
        r_err = s.c.call("hold", ticks=2, why="test log failure")
        assert r_err["ok"] is False and "disk full" in r_err["error"]
        assert s.agent._advance is None

        # Subsequent command must receive its own cleanly framed reply (not a stale advance reply)
        r_next = s.c.call("status")
        assert r_next["ok"] is True and "status" in r_next and "result" not in r_next
    finally:
        _finish(s)


def test_a_stop_that_is_nearly_made_is_made(make_session, tmp_path, monkeypatch):
    """Both Opus drives of 2026-12-10: the ticks of `stop_at` ran out a metre before the point, the car rolled, and `crossing`
    wants a standstill."""
    from test_text_map import FakeService
    service = FakeService([])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"], "gate": False})
    c, ahead = s.c, [[float(x), 0.0] for x in range(2, 31, 2)]
    c.call("percept")
    for n in range(20, 200, 4):                                      # the number of ticks that ends the burst just before the point
        r = c.call("apply_plan", waypoints=ahead, stop_at=8.0, target_speed=3, ticks=n)
        assert r["ok"], r
        if r["result"]["reason"] == "stopped_at" or r["status"]["stop_at"]["to_go_m"] < 3.0:
            break
    assert r["result"]["reason"] == "stopped_at" and r["status"]["speed_mps"] < 0.1, r
    assert r["result"]["ticks_advanced"] <= n + 41
    c.call("apply_plan", waypoints=ahead, target_speed=4, ticks=40)
    r = c.call("apply_plan", waypoints=ahead, stop_at=20.0, target_speed=4, ticks=10)                        # far from the point: as asked
    assert r["result"]["reason"] == "ticks" and r["result"]["ticks_advanced"] == 10
    _finish(s)
    service.srv.shutdown()


def test_a_path_that_ends_beside_the_route_is_called_that(make_session):
    s = make_session("sensors")
    import gc
    from reins.agent import ProbeAgent
    a = next(o for o in gc.get_objects() if isinstance(o, ProbeAgent) and o._ego is not None)
    s.c.call("percept")
    ends = lambda left: a._where_it_ends(np.array([[4.0, 0.0], [12.0, left]]))
    assert ends(0.0) is None and ends(0.8) is None
    assert "to the LEFT of your route line" in ends(2.0)
    assert "to the RIGHT of your route line" in ends(-2.0)
    a._route = np.array([[0.0, 0.0], [0.0, 10.0], [20.0, 40.0], [60.0, 60.0]])           # the road bends behind the next point: no word
    assert ends(2.0) is None and ends(-2.0) is None
    _finish(s)


def test_tokopt_agent_levers(make_session, tmp_path, monkeypatch):
    """Verify lean_probe, draft_fastpath, selective_cams, and adaptive_bursts end-to-end against FakeService."""
    from test_text_map import FakeService
    service = FakeService([])
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    monkeypatch.setenv("TFV6_CAMERAS", "1")
    monkeypatch.setenv("PROBE_MAP_DIR", str(tmp_path / "code"))
    monkeypatch.setenv("REINS_TOKOPT", "B,selective_cams,adaptive_bursts")
    tm = yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"]
    s = make_session("sensors", text_map={**tm, "enabled": True, "perception_addr": service.addr, "sources": ["tfv6"], "gate": True})
    try:
        # 1. lean_probe: legend present on first percept, omitted on second; selective_cams: _full.jpg omitted from files but exists on disk
        r1 = s.c.call("percept")
        assert r1["ok"] and "legend" in r1["observe"], r1
        assert all("_full" not in f for f in r1["files"]), r1["files"]
        assert (Path(r1["frames_dir"]) / "CAM_FRONT_full.jpg").is_file()
        assert any("MAP step=0 DRAFT" in line and "v=" in line for line in r1["map"]), r1["map"]

        # 2. draft_fastpath: map="draft" without checked is refused; with checked succeeds and archives full map
        r_bad = s.c.call("hold", ticks=2, percept=True, map="draft", why="Q1:n Q2:n Q3:n Q4:n Q5:n test")
        assert not r_bad["ok"] and "checked=" in r_bad["error"], r_bad
        r2 = s.c.call("hold", ticks=2, percept=True, map="draft", checked="CAM_FRONT, CAM_BACK: clear",
                      why="Q1:n Q2:n Q3:n Q4:n Q5:n test")
        assert r2["ok"], r2
        assert "legend" not in r2["observe"]
        archived = s.out / "maps" / "step_00000.txt"
        assert archived.is_file() and "CHECKED: CAM_FRONT, CAM_BACK: clear" in archived.read_text()

        # 3. adaptive_bursts: hold ticks > 100 capped at 100 with notice
        r3 = s.c.call("hold", ticks=250, percept=True, map="draft", checked="CAM_FRONT: still waiting",
                      why="Q1:n Q2:n Q3:y Q4:n Q5:n wait")
        assert r3["ok"] and r3["result"]["ticks_advanced"] == 100, r3
        assert any("capped at 100" in n for n in (r3.get("result") or {}).get("notices") or []), r3
    finally:
        _finish(s)
        service.srv.shutdown()
