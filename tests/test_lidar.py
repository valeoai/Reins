"""The LiDAR session's daemon side (reins/lidar.py) and tfv6_server.py's handling of its payload.

LEAD's formulas are copied here from lead/common (base_agent.py ego_past_positions, ego_past_yaws, accumulate_lidar;
common_utils.py align_lidar, euler_deg_to_mat, preprocess_compass), so that the frame and sign checks run without
LEAD. The part that needs LEAD itself skips when it cannot be imported (it never can in the daemon's venv).
The map check's Occupancy (MAP_LIDAR=1) is tested on ray-cast ticks of simple scenes (scan()).
"""
import base64
import math

import numpy as np
import pytest

from reins import lidar, tfv6_server
from reins.odometry import Odometry, Pose


def lead_align(pc, translation, yaw):
    """common_utils.align_lidar."""
    r = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    return (r.T @ (pc - translation).T).T


def lead_past(now, then):
    """ego_past_positions / ego_past_yaws for one past tick. Poses in CARLA's world (x, y, yaw in radians)."""
    rot = np.array([[np.cos(-now[2]), -np.sin(-now[2])], [np.sin(-now[2]), np.cos(-now[2])]])
    dx, dy = (np.array(then[:2]) - np.array(now[:2])) @ rot.T
    return dx, dy, (then[2] - now[2] + np.pi) % (2 * np.pi) - np.pi


def odometry_pose(carla, yaw0):
    """The daemon odometry's pose of a CARLA world pose, for a drive whose first compass reading was yaw0: x ahead and
    y left of the start, h + = left (Odometry.tick integrates exactly this)."""
    x, y, yaw = carla
    c, s = math.cos(yaw0), math.sin(yaw0)
    return Pose(c * x + s * y, s * x - c * y, yaw0 - yaw)


def rot2(a):
    return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])


# ------------------------------------------------------------------------------ the motion between ticks
def test_relative_pose_is_leads_past_pose():
    rng = np.random.default_rng(3)
    for _ in range(200):
        now = (rng.uniform(-300, 300), rng.uniform(-300, 300), rng.uniform(-math.pi, math.pi))
        then = (now[0] + rng.uniform(-5, 5), now[1] + rng.uniform(-5, 5), now[2] + rng.uniform(-0.6, 0.6))
        yaw0 = rng.uniform(-math.pi, math.pi)
        got = lidar.relative_pose(odometry_pose(now, yaw0), odometry_pose(then, yaw0))
        assert got == pytest.approx(lead_past(now, then), abs=1e-9)


def test_relative_pose_by_hand():
    """The car drove to (1, 1) of where it was and turned 90 degrees left. Its old place is 1 m behind and 1 m to
    its LEFT, so dy (to the right) is -1, and its heading then minus now is +90 degrees in CARLA's clockwise sense."""
    dx, dy, dyaw = lidar.relative_pose(Pose(1.0, 1.0, math.pi / 2), Pose(0.0, 0.0, 0.0))
    assert (dx, dy, dyaw) == (pytest.approx(-1.0), pytest.approx(-1.0), pytest.approx(math.pi / 2))
    # What the car saw 5 m straight ahead then is now 1 m behind and 4 m to the right: the exact move R(dyaw) p + d.
    exact = rot2(dyaw) @ np.array([5.0, 0.0]) + np.array([dx, dy])
    assert exact == pytest.approx([-1.0, 4.0])
    # LEAD moves points with align_lidar(pc, [-dx, -dy, 0], -dyaw) = R(dyaw) (p + d): its approximation, off by
    # (R - I) d, which is centimetres over its 0.25 s and which the model was trained with.
    lead = lead_align(np.array([[5.0, 0.0, 0.0]]), np.array([-dx, -dy, 0.0]), -dyaw)[0]
    assert lead[:2] == pytest.approx(rot2(dyaw) @ (np.array([5.0, 0.0]) + [dx, dy]))
    small = lidar.relative_pose(Pose(2.5, 0.1, math.radians(-4.0)), Pose(0.0, 0.0, 0.0))        # 0.25 s at 10 m/s
    lead = lead_align(np.array([[20.0, 3.0, 0.0]]), np.array([-small[0], -small[1], 0.0]), -small[2])[0]
    assert lead[:2] == pytest.approx(rot2(small[2]) @ [20.0, 3.0] + small[:2], abs=0.2)


def test_a_left_turn_through_the_odometry():
    """Driven through Odometry.tick as the agent drives it (CARLA yaw decreasing = turning left): the past places are
    behind and to the left (dy < 0) and the heading then is clockwise of now (dyaw > 0), as LEAD has it."""
    odo = Odometry()
    poses = []
    for k in range(10):
        odo.tick(8.0, 90.0 - 3.0 * k, 0.05)
        poses.append(odo.pose)
    dx, dy, dyaw = lidar.relative_pose(poses[-1], poses[0])
    assert dx < -3.0 and dy < 0.0 and dyaw == pytest.approx(math.radians(27.0))


# ------------------------------------------------------------------------------ the ring and its payload
def sweep(step, k):
    return np.array([[10.0 + step, k, -2.0, 0.1], [-4.25, 7.5, 0.0, 0.2]], np.float32)


def inputs(step):
    d = {s["id"]: (step, sweep(step, k)) for k, s in enumerate(lidar.LIDARS)}
    d.update({s["id"]: (step, np.array([[30.0 + step, 0.0, 0.1 * k, -2.0]], np.float32)) for k, s in enumerate(lidar.RADARS)})
    return d


def test_sweeps_go_as_the_float32_run_step_gets():
    """Bit for bit: LEAD rounds to 0.1 m only after moving the points, so a sweep rounded on the way (to centimetres,
    or float16) would put some returns in the next 0.25 m cell of the raster."""
    pts = np.array([[84.996, -0.004, -2.5, 0.7], [-32.1234, 40.0, 9.87, 0.0], [12.35, 7.05, 0.15, 1.0]], np.float32)
    enc = lidar.encode_f32(pts[:, :3])
    assert enc["shape"] == [3, 3]
    assert np.frombuffer(base64.b64decode(enc["f32_b64"]), dtype="<f4").tobytes() == pts[:, :3].tobytes()
    back = tfv6_server.decode_f32(enc)
    assert back.dtype == np.float32 and np.array_equal(back, pts[:, :3])
    radar = np.array([[12.5, 0.01, -0.3, 4.0]], np.float32)
    assert np.array_equal(tfv6_server.decode_f32(lidar.encode_f32(radar)), radar)


def test_ring_keeps_10_ticks_of_lidar_and_radar_with_poses():
    ring = lidar.LidarRing(2.75, 1.22)
    for step in range(3):                                            # the start of a session: what there is
        ring.push(step, inputs(step), Pose(0.5 * step, 0.0, 0.0))
    p = ring.payload()
    assert [t["step"] for t in p["ticks"]] == [2, 1, 0] and all("lidar" in t for t in p["ticks"])
    for step in range(3, 12):
        ring.push(step, inputs(step), Pose(0.5 * step, 0.0, 0.0))
    p = ring.payload()
    assert (p["key"], p["lidar_ticks"], p["radar_ticks"]) == (ring.key, 5, 10)
    assert [t["i"] for t in p["ticks"]] == list(range(10)) and [t["step"] for t in p["ticks"]] == list(range(11, 1, -1))
    # every tick with its LiDAR: LEAD filters a radar tick by the ground found in that tick's LiDAR and radar together
    assert all(set(t["lidar"]) == {"lidar1", "lidar2"} for t in p["ticks"])
    assert all(set(t["radar"]) == {"radar1", "radar2", "radar3", "radar4"} for t in p["ticks"])
    assert [t["dx"] for t in p["ticks"]] == pytest.approx([-0.5 * i for i in range(10)])
    assert all(t["dy"] == pytest.approx(0.0) and t["dyaw"] == pytest.approx(0.0) for t in p["ticks"])
    for t in p["ticks"]:                                             # each tick's own sweeps, in its sensor frame
        assert np.array_equal(tfv6_server.decode_f32(t["lidar"]["lidar2"]), sweep(t["step"], 1)[:, :3])
    assert tfv6_server.decode_f32(p["ticks"][9]["radar"]["radar3"])[0, 0] == pytest.approx(32.0)
    assert [t["step"] for t in tfv6_server.payload_ticks(p)] == list(range(11, 1, -1))
    assert lidar.LidarRing(1, 1).key != ring.key


def test_payload_ticks_refuses_a_gap_or_a_missing_sweep():
    ring = lidar.LidarRing(2.75, 1.22)
    for step in range(10):
        ring.push(step, inputs(step), Pose())
    p = ring.payload()
    with pytest.raises(tfv6_server.BadRequest, match="ages"):
        tfv6_server.payload_ticks({**p, "ticks": p["ticks"][:2] + p["ticks"][3:]})
    no_sweep = [dict(t) for t in p["ticks"]]
    del no_sweep[8]["lidar"]                                         # a radar-only tick too: it could not be ground-filtered
    with pytest.raises(tfv6_server.BadRequest, match="no LiDAR"):
        tfv6_server.payload_ticks({**p, "ticks": no_sweep})


class StubLead(tfv6_server.LeadLidar):
    """LeadLidar's bookkeeping without LEAD: _tick tags what it returns with the tick's step."""

    def __init__(self):
        import threading
        from collections import OrderedDict
        from types import SimpleNamespace
        self.ex, self.cache, self.lock, self.ticked = SimpleNamespace(use_radars=True), OrderedDict(), threading.Lock(), []

    def _tick(self, t):
        self.ticked.append(t["step"])
        return np.full((1, 3), t["step"], np.float32), np.full((1, 3), -t["step"], np.float32)


def test_every_radar_tick_is_the_one_its_lidar_filtered():
    """With bursts every 10 ticks (MAP_TRACKS=10), no tick of a call was sent before: the 5 older radar ticks still go
    through LEAD's tick with their own LiDAR, never merged unfiltered. A tick is processed once."""
    ring, m = lidar.LidarRing(2.75, 1.22), StubLead()
    for step in range(25):
        ring.push(step, inputs(step), Pose(0.5 * step, 0.0, 0.0))
        if step in (14, 24):
            lidar_q, radar_q, info = m._queues(ring.payload())
            assert [int(q[0][0, 0]) for q in lidar_q] == list(range(step, step - 5, -1))
            assert [int(-q[0][0, 0]) for q in radar_q] == list(range(step, step - 10, -1))
            assert info == {"processed": 10}
            assert [q[1] for q in radar_q] == pytest.approx([-0.5 * i for i in range(10)])
    _, _, info = m._queues(ring.payload())                           # the same tick asked again: all from the cache
    assert info == {"processed": 0} and m.ticked == list(range(14, 4, -1)) + list(range(24, 14, -1))


def test_the_answer_changes_only_where_lidar_is_involved():
    """A camera-only checkpoint asked without LiDAR adds nothing (flags off: what the driver's scripts see is what it
    was); sent one, it says it did not use it; a LiDAR checkpoint asked without one refuses with the reason."""
    assert tfv6_server.lidar_note("/ckpt/visiononly_resnet34/", False, None) == {}
    assert tfv6_server.lidar_note("/ckpt/visiononly_resnet34", False, {"ticks": []})["lidar_used"] is False
    assert tfv6_server.lidar_note("/ckpt/noradar_resnet34", True, {"ticks": []}) == {"lidar_used": True}
    with pytest.raises(tfv6_server.BadRequest, match="noradar_resnet34 reads LiDAR"):
        tfv6_server.lidar_note("/ckpt/noradar_resnet34/", True, None)


# ------------------------------------------------------------------------------ the cloud the map keeps
def to_sensor(spec, client_xyz):
    """A point of the client ego frame (x forward, y LEFT, z up from the origin) in a LiDAR's own frame."""
    x, y_left, z = client_xyz
    vehicle = np.array([x, -y_left, z]) - [spec["x"], spec["y"], spec["z"]]
    return lidar._rotation(spec["roll"], spec["pitch"], spec["yaw"]).T @ vehicle


def test_cloud_frame_and_a_true_ego_box():
    l1, l2 = lidar.LIDARS
    # LEAD mounts lidar1 at yaw -90: its own x axis looks to the car's LEFT, lidar2's to the right.
    cloud = lidar.ego_cloud({"lidar1": np.array([[10.0, 0.0, 0.0, 0.5]], np.float32),
                             "lidar2": np.array([[10.0, 0.0, -2.5, 0.5]], np.float32)}, 2.75, 1.22)
    assert cloud.tolist() == [pytest.approx([0.0, 10.0, 2.5], abs=1e-5), pytest.approx([0.0, -10.0, 0.0], abs=1e-5)]
    inside = [(1.0, 0.5, 1.0), (-2.7, -1.2, 0.3)]                    # the car's own body: dropped
    outside = [(5.0, 0.2, 0.5),                                      # in the lane ahead: LEAD's AND cut would drop it
               (1.0, 3.0, 0.5), (-6.0, 0.0, 1.0), (2.76, 0.0, 0.5), (0.0, 1.23, 0.5)]
    sweeps = {l1["id"]: np.array([[*to_sensor(l1, p), 0.0] for p in inside + outside[:3]], np.float32),
              l2["id"]: np.array([[*to_sensor(l2, p), 0.0] for p in outside[3:]], np.float32)}
    cloud = lidar.ego_cloud(sweeps, 2.75, 1.22)
    assert cloud.dtype == np.float32 and cloud.shape == (5, 3)
    assert cloud == pytest.approx(np.array(outside), abs=1e-5)
    ring = lidar.LidarRing(2.75, 1.22)
    ring.push(7, {**inputs(7), **{k: (7, v) for k, v in sweeps.items()}}, Pose())
    look = ring.look()
    assert look.step == 7 and look.cloud == pytest.approx(cloud) and look.payload["ticks"][0]["step"] == 7


# ------------------------------------------------------------------------------ the draft map's check (MAP_LIDAR=1)
def scan(boxes=(), slope=0.0, seed=0):
    """One tick of both LiDARs as cloud() gives it (client frame), ray-cast: the leaderboard's 64 beams from -30 to
    +10 deg, 0.38 deg apart all around, from 2.5 m above the vehicle origin, 85 m, 45 % of returns dropped (its
    dropoff_general_rate), the car's own box taken out. The road is z = slope * fwd; boxes (fwd, left, length,
    width, height[, base]) stand on it, square to the car, from `base` above it (0: on the road) up to `height`."""
    el = np.radians(np.linspace(-30.0, 10.0, 64))
    az = np.radians(np.arange(0.0, 360.0, 360.0 / 947))
    e, a = np.meshgrid(el, az, indexing="ij")
    d = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3)
    o = np.array([0.0, 0.0, 2.5])
    down = d[:, 2] - slope * d[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(down < -1e-9, -o[2] / down, np.inf)
        for f, l, length, width, height, *base in boxes:
            lo = np.array([f - length / 2, l - width / 2, slope * f + (base[0] if base else 0.0)])
            hi = np.array([f + length / 2, l + width / 2, slope * f + height])
            t1, t2 = (lo - o) / d, (hi - o) / d
            near, far = np.nanmax(np.minimum(t1, t2), axis=1), np.nanmin(np.maximum(t1, t2), axis=1)
            t = np.where((near <= far) & (far > 0) & (near < t), np.maximum(near, 0.0), t)
    keep = (t <= 85.0) & (np.random.default_rng(seed).random(len(t)) > 0.45)
    p = o + d[keep] * t[keep, None]
    return p[~((np.abs(p[:, 0]) <= 2.75) & (np.abs(p[:, 1]) <= 1.22))].astype(np.float32)


def occupancy(cloud):
    return lidar.Occupancy(cloud, 0.5, 4.0, 0.3, 2.5, 2)


def car(fwd, left, length=4.6, width=2.0, yaw=0.0):
    return {"fwd": fwd, "left": left, "length_m": length, "width_m": width, "yaw_rel_deg": yaw}


@pytest.mark.parametrize("slope", [0.0, 0.08])
def test_the_road_is_found_on_a_slope(slope):
    """The road from the low returns of each 4 m cell. Out to 40 m on an 8 % grade nothing of the road stands 0.3 m
    above it (where far rings are 5 m apart a cell's road can read up to 0.3 m high: the safe side), and a car's top
    is found 1.5 m above it."""
    o = occupancy(scan([(20.0, -3.5, 4.6, 2.0, 1.5)], slope=slope))
    near = np.hypot(o.xy[:, 0], o.xy[:, 1]) < 40.0
    body = lidar.in_box(o.xy, car(20.0, -3.5), 0.05)
    assert o.h[near & ~body].max() < 0.15 and o.h[near & ~body].min() > -0.35 and not (o.band & near & ~body).any()
    assert o.returns(car(20.0, -3.5), 0.3) == (pytest.approx(70, abs=25), pytest.approx(1.5, abs=0.2))


def test_only_what_stands_on_the_road_counts():
    flat = np.stack(np.meshgrid(np.arange(5.0, 30.0, 0.5), np.arange(-10.0, 10.0, 0.5), [0.0], indexing="ij"), -1).reshape(-1, 3)
    kerb, body, crown = [(10.0, 4.0, 0.15)] * 5, [(12.0, -2.0, 1.0)] * 5, [(14.0, 0.0, 4.0)] * 5     # m above the road
    o = occupancy(np.concatenate([flat, kerb, body, crown]))
    assert o.returns(car(10.0, 4.0, 1.0, 1.0), 0.0)[0] == 0 and o.returns(car(14.0, 0.0, 1.0, 1.0), 0.0)[0] == 0
    assert o.returns(car(12.0, -2.0, 1.0, 1.0), 0.0) == (5, pytest.approx(1.0))
    assert o.occupied.sum() == 1


def test_a_box_counts_its_own_returns_turned_as_it_is():
    o = occupancy(np.array([[20.0, 1.5, 1.0]] * 4 + [[20.0, -1.5, 1.0]] * 2, np.float32))
    across = car(20.0, 0.0, 4.0, 1.0, yaw=90.0)                       # 4 m long across the road: both clumps in it
    assert o.returns(across, 0.0)[0] == 6 and o.returns(car(20.0, 0.0, 4.0, 1.0), 0.0)[0] == 0
    assert o.returns(car(20.0, 0.0, 4.0, 1.0), 1.1)[0] == 6          # grown by 1.1 m on every side


def test_what_hides_behind_what():
    o = occupancy(scan([(15.0, 0.0, 4.6, 2.0, 1.5)]))
    assert not o.clear([(30.0, 0.0)], 0.5)                           # behind the car
    assert o.clear([(30.0, 8.0)], 0.5) and o.clear([(12.0, 0.0)], 0.5)   # beside it, and in front of it
    behind = car(30.0, 0.0)
    assert o.returns(behind, 0.3)[0] == 0 and o.reached(behind, 3.3) >= 3      # the road around it is seen past the car


def test_clusters_are_whole_things():
    o = occupancy(scan([(20.0, -3.5, 4.6, 2.0, 1.5), (18.0, 2.5, 0.8, 0.8, 1.0), (55.0, 0.0, 4.6, 2.0, 1.5)]))
    found = sorted(o.clusters(40.0), key=lambda c: c["left0"])
    assert len(found) == 2                                           # the car at 55 m is beyond reach
    side, box = found
    # the car shows its back and its near side (a grazing view, returns a metre apart): one group
    assert side["fwd0"] == pytest.approx(17.5) and side["fwd1"] >= 21.5 and side["left1"] == pytest.approx(-2.0)
    assert side["n"] > 50 and side["top"] == pytest.approx(1.5, abs=0.1)
    assert (box["fwd0"], box["left0"]) == (pytest.approx(17.5), pytest.approx(2.0)) and box["n"] >= 5


# Signs and people as boxes (dfwd, dleft, length, width, height, base) around where they stand. A stop sign: a post 0.08 m
# wide up to 1.5 m, an octagon plate 0.75 m wide from 1.5 to 2.25 m, facing the car or turned across it; a speed sign:
# a 0.6 m plate from 1.6 to 2.2 m. Both are lower than lidar_pole_top_m, as the signs taken for obstacles in dev10 were.
SIGNS = {
    "stop sign": [(0, 0, 0.08, 0.08, 1.5, 0), (0, 0, 0.05, 0.75, 2.25, 1.5)],
    "stop sign, turned": [(0, 0, 0.08, 0.08, 1.5, 0), (0, 0, 0.75, 0.05, 2.25, 1.5)],
    "speed sign": [(0, 0, 0.08, 0.08, 1.6, 0), (0, 0, 0.05, 0.6, 2.2, 1.6)],
}
PEOPLE = {
    "adult": [(0, 0, 0.5, 0.5, 1.8, 0)],
    "adult, legs": [(0, 0.12, 0.15, 0.15, 0.85, 0), (0, -0.12, 0.15, 0.15, 0.85, 0), (0, 0, 0.3, 0.45, 1.5, 0.85),
                    (0, 0, 0.2, 0.2, 1.8, 1.5)],
    "tall adult": [(0, 0, 0.55, 0.55, 1.95, 0)],
    "child": [(0, 0, 0.4, 0.4, 1.1, 0)],
    "cyclist": [(0, 0, 1.7, 0.15, 1.0, 0), (0, 0, 0.3, 0.35, 0.9, 0.4), (0, 0, 0.5, 0.4, 1.75, 0.9)],
    "cyclist, across": [(0, 0, 0.15, 1.7, 1.0, 0), (0, 0, 0.35, 0.3, 0.9, 0.4), (0, 0, 0.4, 0.5, 1.75, 0.9)],
    # slim and tall: at 18-25 m the beams can fall between its legs, and its few returns start at 0.9-1.15 m, as a plate's
    "slim tall walker": [(0, 0.1, 0.12, 0.12, 0.95, 0), (0, -0.1, 0.12, 0.12, 0.95, 0), (0, 0, 0.25, 0.42, 1.65, 0.95),
                         (0, 0, 0.18, 0.18, 1.95, 1.65)],
}


def placed(parts, fwd, left):
    return [(fwd + df, left + dl, length, width, height, base) for df, dl, length, width, height, base in parts]


def test_a_group_keeps_the_heights_of_its_returns():
    """A sign has most of its returns on its plate, up high; a person has them from the knees to the head."""
    o = occupancy(scan(placed(SIGNS["stop sign"], 12.0, 3.0) + placed(PEOPLE["adult"], 12.0, -3.0)))
    person, sign = sorted(o.clusters(40.0), key=lambda c: c["left0"])
    for c in (person, sign):
        assert len(c["h"]) == len(c["xy"]) == c["n"] and list(c["h"]) == sorted(c["h"]) and c["h"][-1] == pytest.approx(c["top"])
        low = c["xy"][c["h"] < 1.0]                                  # where they are, in the same order
        assert np.all(np.abs(low[:, 1] - (3.0 if c is sign else -3.0)) < 0.5)
    assert (sign["h"] >= 1.5).mean() > 0.75 and (sign["h"] < 1.0).mean() < 0.2
    assert (person["h"] >= 1.5).mean() < 0.3 and (person["h"] < 1.0).mean() > 0.3


# ------------------------------------------------------------------------------ the raster, with LEAD itself
def test_lead_raster_from_the_payload():
    pytest.importorskip("lead.common.ransac")
    from lead.training.config_training import TrainingConfig
    m = tfv6_server.LeadLidar(TrainingConfig({}))
    ring = lidar.LidarRing(2.75, 1.22)
    l1, l2 = lidar.LIDARS
    ys, zs = np.meshgrid(np.linspace(2.0, 6.0, 40), np.linspace(0.5, 2.5, 12))
    wall = [(20.0, y, z) for y, z in zip(ys.ravel(), zs.ravel())]   # 20 m ahead, 2-6 m to the RIGHT (client y < 0)
    ground = [(x, y, 0.0) for x in np.linspace(-30, 60, 60) for y in np.linspace(-30, 30, 30)]
    for step in range(10):
        d = inputs(step)
        d[l1["id"]] = (step, np.array([[*to_sensor(l1, (x, -y, z)), 0.0] for x, y, z in ground], np.float32))
        d[l2["id"]] = (step, np.array([[*to_sensor(l2, (x, -y, z)), 0.0] for x, y, z in wall], np.float32))
        ring.push(step, d, Pose())
    r, info = m.raster(ring.payload())
    assert r.shape == (1, 1, 320, 384) and r.dtype == np.float32 and 0.0 <= r.min() <= r.max() <= 1.0
    assert info["ticks"] == 5 and info["radar_ticks"] == 10 and info["processed"] == 10
    rows, cols = np.nonzero(r[0, 0] > 0)
    at_wall = (abs(cols - (20 + 32) * 4) <= 2) & (rows >= (2 + 40) * 4 - 2) & (rows <= (6 + 40) * 4 + 2)
    assert at_wall.any()                                             # rows run to the right, columns forward
    _, again = m.raster(ring.payload())
    assert again["processed"] == 0                                   # the next call reuses what was processed
