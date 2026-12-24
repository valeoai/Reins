"""Following road users between perception results (reins/tracks.py), without a simulator."""
import math

import numpy as np
import pytest

from reins import map_builder
from reins.map_lib import textmap
from reins.odometry import Odometry, Pose
from reins.tracks import Tracker


def box(fwd, left, speed, yaw=180.0, cls="vehicle"):
    return {"cls": cls, "fwd": fwd, "left": left, "yaw_rel_deg": yaw, "speed_mps": speed}


def test_odometry_round_trip():
    o = Odometry()
    o.tick(0.0, 90.0, 0.0)
    for k in range(40):
        o.tick(5.0, 90.0 - k, 0.05)                         # CARLA yaw falls: turning left
    p = o.pose
    assert p.driven == pytest.approx(9.875, abs=0.01) and p.h == pytest.approx(math.radians(39), abs=1e-6) and p.y > 1.0
    assert p.to_ego(*p.to_world(12.0, -3.0)) == pytest.approx((12.0, -3.0))
    assert Pose(h=math.pi / 2).turn(0.0, 2.0) == pytest.approx((2.0, 0.0))


@pytest.mark.parametrize("true,read", [(11.1, 9.1), (9.0, 13.0), (7.0, 7.0)])
def test_a_flow_is_followed_with_its_true_speed(true, read):
    """Oncoming cars 25 m apart, boxes off by 0.35 m, the single image wrong by up to 4 m/s: one number per car and the true speed."""
    rng, tr, seen, err = np.random.default_rng(0), Tracker(), {}, []
    for k in range(40):
        t = 0.5 * k
        cars = [(i, 60.0 + 25.0 * i - true * t) for i in range(30)]
        vis = [(i, f) for i, f in cars if -20.0 < f < 50.0 and rng.random() > 0.05]      # a miss now and then
        boxes = [box(f + rng.normal(0, 0.35), 3.5 + rng.normal(0, 0.2), read) for _, f in vis]
        for (i, f), track in zip(vis, tr.update(t, boxes, Pose())):
            seen.setdefault(i, set()).add(track.n)
            info = track.info(Pose())
            if info["known"]:
                err.append(info["speed_mps"] - true)
                assert info["v_fwd"] < 0
    assert all(len(n) == 1 for n in seen.values()), seen       # never swapped, never lost
    assert len(err) > 40 and abs(np.median(err)) < 0.25 and np.percentile(np.abs(err), 90) < 1.2


def test_standing_and_setting_off():
    tr, rng = Tracker(), np.random.default_rng(1)
    for k in range(12):                                          # the single image says it drives
        info = tr.update(0.5 * k, [box(15.0 + rng.normal(0, 0.2), -4.0, 8.3, yaw=90.0)], Pose())[0].info(Pose())
    assert info["still_s"] >= 4.0 and info["speed_mps"] == 0.0
    f = 15.0
    for k in range(12, 18):
        f -= 2.0
        info = tr.update(0.5 * k, [box(f, -4.0, 0.0)], Pose())[0].info(Pose())
    assert info["still_s"] == 0.0 and info["speed_mps"] == pytest.approx(4.0, abs=0.8)


def test_own_motion_does_not_move_what_stands():
    tr, odo = Tracker(), Odometry()
    odo.tick(0.0, 0.0, 0.0)
    for k in range(60):
        odo.tick(6.0, -0.5 * k, 0.05)                            # driving through a left bend
        if k % 10 == 0:
            f, l = odo.pose.to_ego(30.0, -3.0)
            info = tr.update(0.05 * k, [box(f, l, 2.0, yaw=0.0)], odo.pose)[0].info(odo.pose)
    assert info["n"] == 1 and info["still_s"] >= 1.5


def test_lost_tracks_get_a_new_number():
    tr = Tracker()
    tr.update(0.0, [box(10, 0, 0.0)], Pose())
    assert tr.update(1.0, [box(10, 0, 0.0)], Pose())[0].n == 1
    assert tr.update(4.0, [box(10, 0, 0.0)], Pose())[0].n == 2
    assert tr.update(4.5, [{"cls": "traffic_light", "fwd": 5, "left": 5}], Pose()) == [None]


def test_names_and_speeds_on_the_map():
    k = {"n": 12, "known": True, "speed_mps": 11.2, "still_s": 0.0, "age_s": 2.5}
    obj = lambda cls, f, **kw: {"cls": cls, "fwd": f, "left": 3.0, "length_m": 4.6, "width_m": 2.0, "yaw_rel_deg": 180.0, "speed_mps": 9.0,
                                "score": 0.9, "by": "both", **kw}
    objs = [obj("vehicle", 20.0, track=k, speed_mps=11.2), obj("vehicle", 30.0, by="SAM3", speed_mps=None), obj("vehicle", 12.0, by="SAM3", speed_mps=None),
            obj("vehicle", 40.0, track={**k, "n": 14, "known": False}), obj("parking", 45.0, track={**k, "n": 3, "still_s": 4.2, "age_s": 9.0}, speed_mps=0.0)]
    map_builder.number(objs, textmap.EGO, tracked=True)
    by = {o["fwd"]: o for o in objs}
    assert [by[f]["id"] for f in (20.0, 12.0, 30.0, 40.0, 45.0)] == ["V12", "Va", "Vb", "V14", "P3"]
    assert textmap.speed_text(by[20.0]) == "11.2 m/s (measured over 2.5 s)" and "guess from one image" in textmap.speed_text(by[40.0])
    assert textmap.speed_text(by[45.0]) == "standing still for 4 s" and textmap.speed_text(by[12.0]) == ""
    m = textmap.TextMap({"step": 1, "objects": objs, "lane": {}, "tracked": True})
    assert m.add("vehicle", 50, 0) == "Vc"
    m.change("V14", speed_mps=3.0)
    assert textmap.speed_text(m.get("V14")) == "3.0 m/s"
    assert [textmap.letters(i) for i in (0, 25, 26, 701, 702)] == ["a", "z", "aa", "zz", "aaa"]


def test_places_where_cars_halt_are_remembered():
    t, p = Tracker(), Pose(0.0, 0.0, 0.0, 0.0)
    box = lambda f, l, yaw, v: {"cls": "vehicle", "fwd": f, "left": l, "yaw_rel_deg": yaw, "speed_mps": v, "length_m": 4.7, "width_m": 2.0, "score": 0.8}
    for i in range(6):
        t.update(i * 0.5, [box(10.0, 12.0, -90.0, 0.0)], p)                       # it waits at a side road's line
    assert t.halt_ahead(10.2, 20.0, math.radians(-90)) == pytest.approx(8.0, abs=0.3)
    assert t.halt_ahead(10.2, 20.0, math.radians(90)) is None and t.halt_ahead(14.0, 20.0, math.radians(-90)) is None
    assert t.halt_ahead(10.0, 12.2, math.radians(-90)) is None                    # the car that stands there itself
    for i in range(6, 250):
        t.update(i * 0.5, [], p)
    assert t.halt_ahead(10.2, 20.0, math.radians(-90)) is None


def test_dead_reckoning_through_a_turn():
    """The rear axle follows the heading, the centre does not: 90 degrees at a 6.5 m radius, seen from the centre."""
    odo, v, r, back = Odometry(), 6.0, 6.5, 0.97
    n = int(round(math.pi / 2 * r / (v * 0.05)))
    odo.tick(v, 0.0, 0.0)
    for i in range(1, n + 1):
        odo.tick(v, -90.0 * i / n, 0.05)
    p = odo.pose
    assert p.h == pytest.approx(math.pi / 2)
    # the axle: a quarter circle from (-back, 0); the centre: back metres ahead of it along the heading
    assert (p.x, p.y) == (pytest.approx(-back + r, abs=0.05), pytest.approx(r + back, abs=0.05))
    assert odo.curvature == pytest.approx(1 / r, abs=0.01)
    odo.tick(0.0, -90.0, 0.05)
    assert odo.curvature == 0.0


def test_a_parked_car_stays_where_it_was_seen_to_stand():
    tr, at = Tracker(), Pose(0.0, 0.0, 0.0, 0.0)
    box = dict(cls="vehicle", fwd=7.4, left=15.4, yaw_rel_deg=-92.0, speed_mps=0.0, length_m=4.7, width_m=1.9)
    for i in range(12):
        k = tr.update(0.5 * i, [box], at)[0]
    k = tr.update(5.75, [{**box, "fwd": 6.7, "left": 14.9}], at)[0]                 # one look 0.9 m off, our own car in a turn
    i = k.info(at)
    assert abs(i["fwd"] - 7.4) < 0.1 and abs(i["left"] - 15.4) < 0.1 and i["speed_mps"] < 1.5
    for j in range(1, 5):                                                            # and one that really pulls off
        k = tr.update(5.75 + 0.25 * j, [{**box, "left": 15.4 - 0.8 * j}], at)[0]
        flagged = k.info(at)["sets_off"] if j <= 2 else flagged or k.info(at)["sets_off"]
    assert flagged and k.info(at)["left"] < 13.5


def test_a_remembered_car_is_listed_and_can_be_dropped(tmp_path):
    """Only where TransFuser does miss cars; on the map as "not in this image", and off it when the driver says so."""
    from types import SimpleNamespace
    b = object.__new__(map_builder.MapBuilder)
    b.tracker, b.odo, b.lidar = Tracker(), SimpleNamespace(pose=Pose()), None      # no LiDAR check
    for i in range(6):                                           # two cars at 10 m/s, 12 and 34 m away in the end
        b.tracker.update(0.5 * i, [box(37.0 - 5.0 * i, 3.5, 10.0), box(59.0 - 5.0 * i, 7.5, 10.0)], Pose())
    b.tracker.update(3.0, [], Pose())                            # the next image shows neither
    b.seen_t = 3.0
    lost = b._remembered([])
    assert len(lost) == 1 and lost[0]["fwd"] == pytest.approx(29.0, abs=2.0)
    n = lost[0]["track"]["n"]
    assert b._remembered([], [n]) == [] and [o for o in b.others([], [n]) if o.id == f"V{n}"] == []
    assert [o.doubt[:14] for o in b.others([]) if o.id == f"V{n}"] == ["the last image"]
    m = textmap.TextMap({"step": 5, "objects": [], "remembered": [{"id": f"V{n}", "n": n, "fwd": 29.0, "left": 7.5, "speed_mps": 10.0, "seen_s_ago": 0.5}]})
    assert any("NOT IN THIS IMAGE" in r for r in textmap.render(m.data))
    m.drop(f"V{n}", "it turned into the side road")
    assert m.data["remembered"] == [] and "dropped" in m.data["edits"][0] and not any("NOT IN THIS IMAGE" in r for r in textmap.render(m.data))


def test_a_dropped_memory_counts_again_once_it_is_seen():
    from types import SimpleNamespace
    b = object.__new__(map_builder.MapBuilder)
    b.tracker, b.odo, b.lidar = Tracker(), SimpleNamespace(pose=Pose()), None      # no LiDAR check
    look = lambda t, *boxes: (b.tracker.update(t, list(boxes), Pose()), setattr(b, "seen_t", t))
    for i in range(6):
        look(0.5 * i, box(59.0 - 5.0 * i, 3.5, 10.0))
    look(3.0)                                                    # not in this image; the driver: "gone"
    n = b.tracker.tracks[0].n
    ids = lambda t, **k: [o.id for o in b.live([], [], t, **k)]
    assert ids(3.0) == [f"V{n}"] and ids(3.0, gone={n: 3.0}) == []
    look(3.25, box(26.5, 3.5, 10.0))
    assert ids(3.25, gone={n: 3.0}) == [f"V{n}"]


def test_a_near_car_is_not_lost_while_transfuser_is_silent():
    from types import SimpleNamespace
    b = object.__new__(map_builder.MapBuilder)
    b.tracker, b.odo, b.lidar = Tracker(), SimpleNamespace(pose=Pose()), None      # no LiDAR check
    for i in range(6):
        b.tracker.update(0.5 * i, [box(40.0 - 5.0 * i, 3.5, 10.0)], Pose())
    b.seen_t = 2.5                                               # the last answer shows it, 15 m away; then two answers fail
    assert len(b.live([], [], 3.25)) == 1
    b.seen_t = 2.75                                              # an image that does not show it: gone 0.6 s after it was seen
    assert len(b.live([], [], 3.0)) == 1 and b.live([], [], 3.25) == []


def test_exiting_past_far_m_archives_trail_and_stale_halts_and_spacings_expire():
    tr = Tracker()
    for step in range(1, 8):
        tr.update(step * 0.5, [box(25.0 + step * 2.0, 0.0, 4.0, yaw=0.0)], Pose())
    assert len(tr.tracks[0].trail) >= 5 and len(tr.gone) == 0
    tr.update(4.0, [box(42.0, 0.0, 4.0, yaw=0.0)], Pose())      # single sighting past FAR_M
    assert len(tr.gone) == 1 and len(tr.gone[0][1]) >= 5
    # Stale halt cleared once moving traffic flows past it
    tr2 = Tracker()
    for i in range(6):
        tr2.update(i * 0.5, [box(10.0, 3.5, 0.0, yaw=0.0)], Pose())
    assert tr2.halt_ahead(0.0, 3.5, 0.0) == pytest.approx(10.0, abs=0.5)
    for i in range(6, 12):
        tr2.update(i * 0.5, [box(4.0 + (i - 6) * 2.5, 3.5, 5.0, yaw=0.0)], Pose())
    assert tr2.halt_ahead(0.0, 3.5, 0.0) is None
    # Spacings ignore distant corridors (> 80 m away)
    tr2.spacing[(1, 2)] = (10.0, 150.0, 3.5, 0.0, 20.0, 10.0)
    assert tr2.spacings(0.0, 3.5, 0.0) == []
