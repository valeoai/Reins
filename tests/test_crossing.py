"""Start times into moving traffic (reins/crossing.py), without a simulator."""
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from reins import crossing as X
from reins.map_lib import textmap
from reins.motion_model import MotionModel
from reins.pid import PIDController

REPO = Path(__file__).resolve().parents[1]
PID = {**yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["pid"], "launch_throttle": 1.0, "speed_scale": 0.5, "speed_offset": 1.2,
       "lookahead_min": 2.2, "cruise_brake_ratio": 1.25, "cruise_brake": 0.4, "avoid_speed_band": [5.0, 6.7]}          # PID_PRESET=plus
MODEL = MotionModel.load(REPO / "tools" / "controller_model.json", "plus", 0.4, 1.1, PIDController(PID).cruise_target)
EGO = {"front_m": 2.44, "rear_m": 2.45, "half_width_m": 0.92}


def drive(w, v):
    return X.own_motion(w, 0.0, v, PID, MODEL, 0.5)


def flow(first, spacing=27.0, n=3, speed=11.0, left=3.5, source="steady"):
    """Oncoming cars in the next lane, the first at `first` m ahead."""
    return [X.Other(f"V{i}", first + i * spacing, left, math.pi, speed, 4.8, 2.0, source) for i in range(n)]


TURN = X.tighter(np.array([[2, 0], [6, 3], [9.5, 8], [9.5, 12], [9.5, 16]]), 6.5)          # a left turn across that lane


def test_the_car_moves_as_measured():
    o = drive(np.array([[float(x), 0.0] for x in range(2, 31, 2)]), 6.8)
    for t, m in ((0.5, 0.15), (1.0, 1.3), (1.5, 3.9), (2.0, 7.4), (3.0, 14.1)):                 # medians of 66 recorded launches
        assert o[int(t / X.DT), 0] == pytest.approx(m, abs=0.2)
    assert abs(o[:, 1]).max() < 0.01


def test_gaps_agree_with_the_map_library():
    rng = np.random.default_rng(0)
    for _ in range(200):
        a = np.array([[0.0, 0.0, 0.0]])
        b = np.array([[rng.uniform(-8, 8), rng.uniform(-6, 6), rng.uniform(-3, 3)]])
        want = textmap.gap({"fwd": b[0, 0], "left": b[0, 1], "yaw_rel_deg": math.degrees(b[0, 2]), "length_m": 4.8, "width_m": 2.0}, EGO)
        got = X.gaps(a, b, EGO, 4.8, 2.0)[0]
        assert got == pytest.approx(want, abs=0.3) if want < 3.0 else 0 < got <= want + 0.3      # beyond 3 m a lower bound will do


@pytest.mark.parametrize("first", [4.0, 9.0, 14.0, 22.0])
def test_the_start_it_names_is_clear_and_the_obvious_one_is_not(first):
    """27 m at 11 m/s = 2.45 s between cars: too little for a start once a car is alongside, enough for one before."""
    cars = flow(first)
    check = X.Check(drive(TURN, 9.0), cars, EGO, X.length(TURN))
    found = X.scan(check)
    best = found["best"]
    assert best is not None
    for c in cars:                                              # moved forward by hand, with the other distance function
        for k in range(0, check.last, 1):
            p = check.own[k]
            x = c.x - c.speed * X.DT * (k + best["wait"])
            dx, dy = x - p[0], c.y - p[1]
            o = {"fwd": dx * math.cos(p[2]) + dy * math.sin(p[2]), "left": -dx * math.sin(p[2]) + dy * math.cos(p[2]), "yaw_rel_deg": math.degrees(math.pi - p[2]),
                 "length_m": 4.8, "width_m": 2.0}
            assert textmap.gap(o, EGO) > 0.3, (c.id, k)
    late = int(round((first + 2.4) / 11.0 / X.DT))               # when the first car's tail passes our middle
    assert not check.start(late)["clear"]


def test_dense_traffic_has_no_start_and_a_free_road_has_one_now():
    dense = X.scan(X.Check(drive(TURN, 9.0), flow(5.0, spacing=16.0, n=6), EGO, X.length(TURN)))
    assert dense["best"] is None and dense["windows"] == []
    free = X.scan(X.Check(drive(TURN, 9.0), [], EGO, X.length(TURN)))
    assert free["windows"][0][0] == 0


def test_the_lane_beyond_the_last_car_counts_as_full():
    last = flow(6.0, n=1)
    assert X.scan(X.Check(drive(TURN, 9.0), last, EGO, X.length(TURN)))["windows"][-1][1] >= 50
    cars = last + X.unseen(last, [], {"V0": [26.0, 27.0, 28.0]})
    assert len(cars) == 2 and cars[1].source == "unseen" and 30.0 < cars[1].x < 45.0
    found = X.scan(X.Check(drive(TURN, 9.0), cars, EGO, X.length(TURN)))
    assert not found["windows"] or found["windows"][-1][1] < 35


def test_a_start_counts_only_if_the_whole_crossing_was_looked_at():
    long = np.array([[float(x), 0.0] for x in range(3, 70, 3)])
    check = X.Check(drive(long, 6.8), [], EGO, X.length(long))
    assert check.start(0)["clear"] is False and check.last >= check.n - 1


def test_place_to_wait_and_followers():
    far = np.vstack([[[x, 0.0] for x in np.arange(1.5, 12.0, 1.5)], TURN + [12.0, 0.0]])
    advice = X.advise(far, 6.8, flow(5.0, spacing=11.0, n=9) + [X.Other("V9", -7.0, 0.1, 0.0, 4.0, 4.8, 2.0, "measured")], EGO, drive)
    assert "V9" not in [o.id for o in advice["asked"]["check"].others]            # it waits behind us
    text = "\n".join(X.describe(advice, {"V1": [1.8, 1.8, 1.9]}))
    assert "NO START" in text and "MOVE UP FIRST" in text and "stop_at=" in text and "every 1.8 to 1.9 s (3 measured)" in text
    wait_at = advice["place"]["found"]["wait_at"]
    pose = advice["place"]["check"].own[int(np.searchsorted(advice["place"]["check"].cum, wait_at))]
    nose = pose[1] + 2.44 * math.sin(pose[2]) + 0.92 * math.cos(pose[2])
    assert 5.0 < wait_at < 25.0 and nose <= 3.5 - 1.0 - X.NOSE_M + 0.25
    edge = X.waiting_point.__globals__["RUN_UP_M"]                              # and a run-up before that
    assert edge >= 1.5 and "a run-up: no closer" in text


def test_moving_up_waits_for_who_crosses_the_way_there():
    far = np.vstack([[[x, 0.0] for x in np.arange(1.5, 12.0, 1.5)], TURN + [12.0, 0.0]])
    cars = flow(5.0, spacing=11.0, n=9)
    free = X.advise(far, 6.8, cars, EGO, drive)
    assert free["place"] is not None and free["in_the_way"] is None
    side = X.Other("V7", 8.0, -9.0, math.pi / 2, 2.6, 4.8, 2.0, "measured")            # from the right, across our way up
    busy = X.advise(far, 6.8, cars + [side], EGO, drive)
    assert busy["in_the_way"] == "V7" and "NOT YET: V7" in "\n".join(X.describe(busy, {}))


def test_it_proposes_a_tighter_path_when_the_wide_one_has_no_start():
    wide = np.array([[2 + 14 * math.sin(a), 14 - 14 * math.cos(a)] for a in np.linspace(0.05, math.pi / 2, 14)] + [[16, 16], [16, 18], [16, 20], [16, 22]])
    cars = flow(8.0)
    assert X.scan(X.Check(drive(wide, 6.8), cars, EGO, X.length(wide)))["best"] is None
    advice = X.advise(wide, 6.8, cars, EGO, drive)
    o = advice["other"]
    assert o is not None and "radius" in o["name"]
    assert o["waypoints"][-1][0] == pytest.approx(16.0, abs=0.5) and o["waypoints"][-1][1] > 12      # the same exit
    text = "\n".join(X.describe(advice, {}))
    assert "THIS ONE WORKS" in text and "start_in=" in text and "waypoints=[[" in text


def test_last_moment_to_stop():
    check = X.Check(drive(TURN, 9.0), flow(6.0, n=2), EGO, X.length(TURN))
    stop = check.abort_until(0)
    assert 0.5 < stop < 2.0
    k = int(stop / X.DT)
    j = int(np.searchsorted(check.cum, check.cum[k] + X.brake_distance(check.own[k, 3])))
    p = check.own[j]
    assert p[1] + 2.44 * math.sin(p[2]) + 0.92 * math.cos(p[2]) < 2.5          # stopped short of the lane's cars


def test_ways_follow_the_cars_before():
    bend = np.array([[40 - 2 * i, 8.0 * math.exp(-((i / 10.0) ** 2)) + 3.0] for i in range(25)], float)
    way = X.way_ahead(50.0, 11.5, math.radians(172), [bend])                  # begins ahead of the far car
    assert way is not None and way[-1] == pytest.approx(bend[-1])
    assert X.way_ahead(50.0, 25.0, math.radians(180), [bend]) is None
    mid = X.way_ahead(bend[8][0], bend[8][1] + 0.4, math.atan2(*(bend[9] - bend[8])[::-1]), [bend])
    assert len(mid) < 20 and mid[-1] == pytest.approx(bend[-1])


# ---- what the review of 2026-12-10 found: the helper must not be more sure than the map is
LANE = np.array([[38.0 - 2 * i, 3.5] for i in range(30)])                  # a car that came along the oncoming lane


def starts(others, w=TURN, v=9.0):
    return X.scan(X.Check(drive(w, v), others, EGO, X.length(w)))["windows"]


def car(oid="V1", fwd=26.0, left=3.5, yaw=180.0, speed=11.0, **more):
    return {"id": oid, "cls": "vehicle", "fwd": fwd, "left": left, "yaw_rel_deg": yaw, "speed_mps": speed, "length_m": 4.8, "width_m": 2.0, "by": "TransFuser", "notes": [], **more}


def test_a_lane_that_had_traffic_is_not_empty_because_nobody_shows():
    pace = lambda way: (11.0, 0.5, 5)
    more = X.unseen([], [LANE, LANE + 0.2, LANE - 0.1], {}, pace)
    assert len(more) == 1 and more[0].source == "unseen" and 34.0 < more[0].x < 46.0 and more[0].speed == 11.0
    hidden = [t[t[:, 0] < 17.0] for t in (LANE, LANE + 0.2, LANE - 0.1)]      # they come out from behind something 16 m away
    near = X.unseen([], hidden, {}, pace)
    assert len(near) == 1 and 14.0 < near[0].x < 20.0
    assert starts(near) == [] or starts(near)[-1][1] < 10
    assert X.unseen([], [LANE], {}, lambda way: None) == []                    # no steady traffic measured there


def test_a_car_going_the_other_way_does_not_end_the_lane():
    last, away = flow(16.0, n=1), X.Other("V8", 45.0, 0.2, 0.0, 9.0, 4.8, 2.0, "measured")
    for others in (last, last + [away]):
        more = X.unseen(others, [], {"V0": [27.0, 27.0]})
        assert [o.id for o in more if "V0" in o.id], len(others)


def test_cars_from_behind_in_the_lane_we_join_count():
    join = np.array([[1.5, 0.1], [3, 0.4], [5, 1.2], [7, 2.1], [9, 2.7], [11, 2.8], [13, 2.8], [15, 2.8], [17, 2.8]])
    behind = X.Other("V1", -25.0, 2.8, 0.0, 11.0, 4.8, 2.0, "measured")
    assert all(a > 0 for a, _ in starts([behind], join, 6.8))                   # not now: it would be in our back
    assert X.Check(drive(join, 6.8), [X.Other("V2", -9.0, 0.2, 0.0, 3.0, 4.8, 2.0, "measured")], EGO, X.length(join)).others == []


def test_joining_in_front_of_a_faster_car_needs_room_after_the_path():
    right = X.tighter(np.array([[2, 0], [6, -3], [9.5, -8], [9.5, -12], [9.5, -16]]), 6.5)
    def at(y):                                                                  # from the left along the road we turn into
        c = X.Check(drive(right, 6.8), [X.Other("V1", 9.5, y, -math.pi / 2, 11.0, 4.8, 2.0, "steady")], EGO, X.length(right))
        return c.start(0)
    close, far = at(31.0), at(60.0)
    assert close["rows"][0]["joins"] and not close["clear"] and far["clear"]
    ok = next(at(float(y)) for y in range(32, 60) if at(float(y))["clear"])
    assert ok["rows"][0]["joins"]["room_m"] > 3.0
    c = X.Check(drive(right, 6.8), [X.Other("V1", 9.5, 42.0, -math.pi / 2, 11.0, 4.8, 2.0, "steady")], EGO, X.length(right))
    text = "\n".join(X.describe({"asked": {"name": "", "waypoints": right, "target": 6.8, "check": c, "found": X.scan(c)}, "other": None}, {}))
    assert "behind you in the same lane and does 11 m/s" in text


def test_unknown_speed_is_not_standing():
    pace = lambda way: (11.0, 0.5, 5)
    trails = [LANE, LANE + 0.1, LANE - 0.1]
    for o in (car(speed=None, yaw=None, by="SAM 3"), car(speed=None, by="you"), car(yaw=None, speed=11.0, by="you"), car(speed=0.0, track={"n": 4, "known": False, "flow": False, "still_s": 0.0})):
        q = X.from_map([o], trails, pace)[0]
        assert q.speed == pytest.approx(11.0) and abs(abs(math.degrees(q.heading)) - 180) < 5 and q.doubt, o
        assert starts([q]) == starts(X.from_map([car(speed=11.0, by="you")], trails, pace))[:len(starts([q]))] or starts([q]) == [] or starts([q])[0][0] > 0
    alone = X.from_map([car(speed=None, yaw=None, by="SAM 3")], [], pace)[0]     # no traffic known there: said, not hidden
    assert alone.speed == 0.0 and "not known" in alone.doubt
    parked = X.from_map([car(speed=0.0, by="you"), car("V2", speed=0.0, track={"n": 2, "known": True, "flow": False, "still_s": 4.0, "fwd": 26.0, "left": 3.5, "v_fwd": 0, "v_left": 0})], trails, pace)
    assert [(q.speed, q.doubt) for q in parked] == [(0.0, ""), (0.0, "")]        # told, or measured


def test_only_what_the_driver_corrected_is_the_drivers():
    track = {"n": 7, "known": False, "flow": False, "still_s": 4.0, "speed_mps": 0.0, "fwd": 26.0, "left": 3.5, "v_fwd": 0.0, "v_left": 0.0, "age_s": 5.0}
    m = textmap.TextMap({"step": 1, "speed_mps": 0.0, "format": "lanes", "objects": [car("V7", speed=0.0, track=dict(track)), car("V8", fwd=34.0, speed=7.0, track={**track, "n": 8, "still_s": 0.0})],
                         "lane": {}, "cuts": [], "route": [], "tracked": True})
    m.change("V7", speed_mps=5)                                                  # it sees the car setting off
    m.move("V8", 34.0, 3.2)                                                      # and puts another half a metre aside
    a, b = X.from_map(m.objects, [])
    assert a.source == "you" and a.speed == 5.0
    assert b.source == "image" and b.y == 3.2 and "a guess from one image" in textmap.speed_text(m.get("V8"))
    assert textmap.speed_text(m.get("V7")) == "5.0 m/s"


def test_a_slow_walker_walks():
    walker = {**car("W3", 9.5, 12.0, -90.0, 1.1), "cls": "walker", "length_m": 0.5, "width_m": 0.5}
    assert X.from_map([walker], [])[0].speed == 1.1 and X.from_map([car(speed=1.1, track={"n": 1, "known": True, "still_s": 0.0, "fwd": 26.0, "left": 3.5, "v_fwd": -1.1, "v_left": 0})], [])[0].speed == 0.0


def test_what_stands_in_the_way_up_is_not_waited_for():
    far = np.vstack([[[x, 0.0] for x in np.arange(1.5, 12.0, 1.5)], TURN + [12.0, 0.0]])
    cars = flow(5.0, spacing=11.0, n=9)
    beside = X.Other("P3", 5.0, -0.92 - 1.0 - 0.4, 0.0, 0.0, 4.6, 2.0, "measured")            # 0.4 m from our flank: enough for what stands
    assert X.advise(far, 6.8, cars + [beside], EGO, drive)["in_the_way"] is None
    ahead = X.advise(far, 6.8, cars + [X.Other("V5", 9.0, 0.0, 0.0, 0.0, 4.6, 2.0, "measured")], EGO, drive)
    if ahead.get("in_the_way"):
        text = "\n".join(X.describe(ahead, {}))
        assert "V5 stands in that way" in text and "pass first" not in text
    held = X.describe(X.advise(far, 6.8, cars, EGO, drive), {}, ["your map shows a RED light."])
    assert held[1].strip() == "FIRST: your map shows a RED light." and not any("MOVE UP" in r for r in held)


def test_a_path_longer_than_the_check_is_called_that():
    slow = np.array([[float(x), 0.0] for x in range(2, 45, 2)])
    text = "\n".join(X.describe(X.advise(slow, 3.0, [], EGO, drive), {}))
    assert "longer than the 10 s" in text and "NO START" not in text


def test_a_harmless_car_does_not_make_a_stop_unsafe():
    cars = flow(6.0, n=2)
    far = X.Other("V9", 58.0, 1.3, math.pi, 6.0, 4.8, 2.0, "image")                             # one image, its box too near our lane
    plain, more = (X.Check(drive(TURN, 9.0), c, EGO, X.length(TURN)).abort_until(0) for c in (cars, cars + [far]))
    assert plain is not None and more == plain


def test_a_far_car_not_yet_measured_may_be_metres_nearer():
    """2026-12-10, route 4468: the next car was drawn at 37 m and stood at 34; the start it was given ended in it."""
    track = {"n": 25, "flow": True, "still_s": 0.0, "fwd": 37.0, "left": 3.5, "v_fwd": -11.0, "v_left": 0.0}
    lane = lambda way: (11.0, 0.5, 5)
    new, known = (X.from_map([car(fwd=37.0, track={**track, "known": k})], [LANE], lane)[0] for k in (False, True))
    assert 1.6 < new.slack < 3.0 and known.slack < 0.8 * new.slack and X.from_map([car(fwd=10.0, track={**track, "fwd": 10.0, "known": True})], [LANE], lane)[0].slack < 0.4
    early, late = new.poses(40, 1), new.poses(40, -1)
    assert early[0, 0] == pytest.approx(37.0 - new.slack, abs=0.1) and late[0, 0] == pytest.approx(37.0, abs=0.1) and late[-1, 0] - early[-1, 0] > 2 * new.slack
    a, b = (X.Check(drive(TURN, 9.0), [q], EGO, X.length(TURN)) for q in (new, known))
    assert all(a.start(w)["worst_m"] <= b.start(w)["worst_m"] + 1e-6 for w in range(0, 40, 4))


def test_a_slow_car_stops_where_the_cars_before_it_stood():
    t = {"n": 5, "known": True, "flow": False, "still_s": 0.0, "fwd": 6.0, "left": 22.0, "v_fwd": 0.0, "v_left": -4.0}
    side = lambda **k: X.from_map([car("V5", 6.0, 22.0, -90.0, 4.0, track={**t, **k})], [], None, lambda x, y, h, n, at: 9.0)[0]      # it rolls up to a line at left 13
    assert side().halt == 9.0 and side().poses(200)[-1, 1] == pytest.approx(13.0) and "taken to stop 9 m farther on" in side().doubt
    assert X.Check(drive(TURN, 9.0), [side()], EGO, X.length(TURN)).start(0)["clear"]
    fast = X.from_map([car("V5", 6.0, 22.0, -90.0, 9.0, track={**t, "v_left": -9.0})], [], None, lambda x, y, h, n, at: 9.0)[0]
    late = X.from_map([car("V5", 6.0, 22.0, -90.0, 4.0, track=t)], [], None, lambda x, y, h, n, at: 1.4)[0]
    assert fast.halt is None and late.halt is None                               # through traffic; too late to brake


def test_a_car_that_stood_and_is_setting_off_does_not_count_as_standing():
    """2026-12-10, route 28210: the first of the queue opposite read 4 m/s in two images, the tracker said standing, and the
    start it was given ended, aborted, with the nose in a lane."""
    from reins.odometry import Pose
    from reins.tracks import Tracker
    tr, box = Tracker(), dict(cls="vehicle", fwd=7.5, left=18.4, yaw_rel_deg=-113.0, length_m=5.6, width_m=2.1)
    for i in range(12):
        k = tr.update(0.5 * i, [{**box, "speed_mps": 0.0}], Pose(0.0, 0.0, 0.0, 0.0))[0]
    assert k.info(Pose(0.0, 0.0, 0.0, 0.0))["still_s"] > 1 and not k.info(Pose(0.0, 0.0, 0.0, 0.0))["sets_off"]
    k = tr.update(6.0, [{**box, "speed_mps": 4.2}], Pose(0.0, 0.0, 0.0, 0.0))[0]
    i = k.info(Pose(0.0, 0.0, 0.0, 0.0))
    o = X.from_map([car("V14", 7.5, 18.4, -113.0, i["speed_mps"], track=i)], [])[0]
    assert i["sets_off"] and o.speed == X.SETS_OFF_MPS and o.source == "image" and "setting off" in o.doubt
    told = X.from_map([{**car("V14", 7.5, 18.4, -113.0, 0.0, track=i), "mine": ["speed_mps"]}], [])[0]
    assert told.speed == 0.0                                                     # the driver sees that it stays


def test_standing_in_a_lane_is_said():
    coming = X.Other("V63", 1.4 + 2.44, -18.0, math.pi / 2, 9.0, 4.8, 2.0, "measured")
    past = X.Other("V63", 1.6 + 2.44 + 1.0, -18.0, math.pi / 2, 9.0, 4.8, 2.0, "measured")
    say = lambda o: "\n".join(X.describe(X.advise(TURN, 9.0, [o], EGO, drive), {}))
    assert "YOU STAND IN THE WAY: if you stay, V63 passes 0.4 m" in say(coming)
    assert "YOU STAND IN THE WAY" not in say(past)


def test_a_car_passing_the_nose_does_not_hide_the_next_one():
    passing, coming = X.Other("V24", -2.5, 1.95, math.pi, 10.0, 4.8, 2.0, "measured"), X.Other("V25", 29.0, 3.5, math.pi, 11.5, 4.8, 2.0, "measured")
    own = X.own_motion(TURN, 1.0, 9.0, PID, MODEL, 0.5)
    check = X.Check(own, [passing, coming], EGO, X.length(TURN))
    rows = {r["id"]: r for r in check.start(0)["rows"]}
    assert rows["V24"]["m"] < 0.2 and rows["V24"]["t"] < 0.2 and rows["V25"]["m"] == 0.0 and rows["V25"]["t"] > 0.5
    assert check.standing_room()[1]                                              # it has passed by the time the car stands


def test_the_wheels_stand_as_they_are_when_the_guard_looks_ahead():
    """In the middle of a turn the prediction begins with the turn, not with the wheels straight ahead."""
    arc = np.array([[6.5 * math.sin(a), 6.5 * (1 - math.cos(a))] for a in np.linspace(0.2, 1.4, 8)])
    straight, turning = (X.own_motion(arc, 7.0, 9.0, PID, MODEL, 0.5, curvature=c) for c in (0.0, 1 / 6.5))
    assert turning[10, 2] > straight[10, 2] + 0.03
    assert np.allclose(X.own_motion(arc, 0.0, 9.0, PID, MODEL, 0.5), X.own_motion(arc, 0.0, 9.0, PID, MODEL, 0.5, curvature=0.0))


def test_no_place_to_stay_in_a_lane_with_traffic():
    """2026-12-10, route 4468: braked at 7.7 m/s in the lane for a standing car that one look had put half a metre nearer. The
    car that came along the lane was not counted, as it was on its way to where our car was then anyway."""
    coming = X.Other("V68", 22.0, 1.5, math.pi, 11.0, 4.8, 2.0, "steady")          # our path has brought us into its lane
    own = X.own_motion(TURN, 6.0, 9.0, PID, MODEL, 0.5)
    room, stay = X.Check(own, [coming], EGO, X.length(TURN)).standing_room()
    assert room == 0.0 and not stay
    hidden = X.Other("an unseen car behind V68", 34.0, 1.5, math.pi, 11.0, 4.8, 2.0, "unseen")
    assert not X.Check(own, [hidden], EGO, X.length(TURN)).standing_room()[1]
    clear = X.own_motion(TURN, 1.0, 9.0, PID, MODEL, 0.5)
    assert X.Check(clear, flow(22.0, n=1), EGO, X.length(TURN)).standing_room()[1]      # barely set off: it stands short of the lane


def test_a_car_gathering_speed_stops_later():
    check = X.Check(X.own_motion(TURN, 6.0, 9.0, PID, MODEL, 0.5), flow(60.0, n=1), EGO, X.length(TURN))
    wall = X.Other("V1", 8.6, 1.0, 0.0, 0.0, 4.8, 2.0, "measured")
    c = X.Check(X.own_motion(np.array([[float(x), 0.0] for x in range(2, 31, 2)]), 7.7, 9.0, PID, MODEL, 0.5), [wall], EGO, 20.0)
    near = c._stands_at(0, 0, int(np.searchsorted(c.cum, X.brake_distance(7.7))), 7.7, False)[0]
    assert c.stop_gap(0, 0)[0] < near and check.n


def test_a_gap_longer_than_any_before_is_first_taken_for_a_missed_car():
    """2026-12-10, route 4468: cars 27 m apart, one at 7 m and the next reported at 54; the one at 34 was there and hit us."""
    front, far = X.Other("V47", 7.0, 2.5, math.pi, 11.0, 4.8, 2.0, "steady"), X.Other("V59", 54.0, 2.5, math.pi, 11.0, 4.8, 2.0, "steady")
    more = X.unseen([front, far], [], {"V47": [26.0, 27.0, 28.0], "V59": [26.0, 27.0, 28.0]})
    between = [o for o in more if "missed" in o.id]
    assert len(between) == 1 and between[0].x == pytest.approx(35.0, abs=0.5) and between[0].source == "unseen"
    assert not X.Check(drive(TURN, 9.0), [front, far, *more], EGO, X.length(TURN)).start(0)["clear"]
    assert not [o for o in X.unseen([front, far], [], {"V47": [26.0, 27.0, 48.0]}) if "missed" in o.id]        # such gaps do happen here
    assert not [o for o in X.unseen([front, far], [], {"V47": [26.0, 27.0]}) if "missed" in o.id]              # too little known
    last = X.unseen([front], [], {"V47": [26.0, 27.0, 28.0]})[0]
    assert last.x == pytest.approx(35.0, abs=1.1)                                # not pushed out to where it would surely be seen


def test_the_place_to_wait_when_the_lane_to_cross_runs_beside_ours():
    """Route 2091: the oncoming lane passes 0.7 to 0.9 m beside our body all along, which read as 'there already', 8 to 10 m too early."""
    far = np.array([[float(x), 0.0] for x in range(2, 11, 2)] + [[12.5, 1.0], [14.5, 3.5], [15.0, 7.0], [15.0, 11.0], [15.0, 15.0]])
    cars = flow(40.0, n=3, speed=11.0, left=2.55)                                # 2.55 - 0.92 - 1.0 = 0.63 m beside us
    place = X.waiting_point(X.Check(drive(far, 6.8), cars, EGO, X.length(far)))
    assert place is not None and 4.0 < place < 9.0


def test_other_exits_are_tried_when_the_usual_paths_have_no_start():
    path = np.array([[2, 0], [6, 1.5], [8.6, 5], [9.0, 9], [9.0, 13], [9.0, 16]], float)
    plain, deep, swing = X.tighter(path, 5.5), X.tighter(path, 5.5, deeper=0.5), X.tighter(path, 5.5, swing=0.4)
    assert deep[-1][0] == pytest.approx(plain[-1][0] + 0.5, abs=0.05) and swing[-1][0] == pytest.approx(plain[-1][0], abs=0.05)
    assert min(p[1] for p in swing) < -0.2 and min(p[1] for p in plain) >= 0.0
    right = X.tighter(path * [1, -1], 5.5, swing=0.4)
    assert right is not None and np.allclose(right, swing * [1, -1], atol=1e-6)
    queue = X.Other("V39", 6.2, 12.0, math.radians(-90), 0.0, 4.9, 2.0, "measured")          # beside the exit, too near the usual line
    advice = X.advise(path, 6.8, [queue], EGO, drive)
    assert advice["asked"]["found"]["best"] is not None or advice["other"] is not None


def test_a_car_creeping_up_to_the_line_stops_there():
    t = {"n": 5, "known": True, "flow": False, "still_s": 0.0, "fwd": 6.0, "left": 14.0, "v_fwd": 0.0, "v_left": -1.6, "sets_off": False}
    asked = []
    at = lambda x, y, h, n, line: asked.append((n, line)) or 0.4
    o = X.from_map([car("V5", 6.0, 14.0, -90.0, 1.6, track=t)], [], None, at)[0]
    assert asked == [(5, True)] and o.halt == 0.4 and o.poses(100)[-1, 1] == pytest.approx(13.6, abs=0.05)
    X.from_map([car("V5", 6.0, 14.0, -90.0, 1.6, track={**t, "sets_off": True})], [], None, at)
    assert asked[-1] == (5, False)                                               # it has just left its place: it may drive on


def test_a_place_to_wait_is_named_though_the_oncoming_way_grazes_our_car():
    """Opus on route 2091: the predicted way of an oncoming car touched our standing car, 18 m before the exit, and for 200
    ticks no place to wait at was named."""
    far = np.array([[float(x), 0.0] for x in range(2, 11, 2)] + [[12.5, 1.0], [14.5, 3.5], [15.0, 7.0], [15.0, 11.0], [15.0, 15.0]])
    grazing = [X.Other("V10", 42.0, -2.0, math.radians(175), 11.0, 4.8, 2.0, "lane"), X.Other("V5", 11.0, 2.0, math.radians(175), 11.0, 4.8, 2.0, "measured")]
    check = X.Check(drive(far, 6.8), grazing, EGO, X.length(far))
    assert X.lane_gaps(check.own[:1], grazing[0].way, grazing[0].cum, EGO, 150.0)[1][0, -1] < 0.3
    place = X.waiting_point(check)
    assert place is not None and 4.0 < place < 9.0
    right = X.waiting_point(X.Check(drive(far * [1, -1], 6.8), [X.Other(o.id, o.x, -o.y, -o.heading, o.speed, o.length, o.width, o.source) for o in grazing], EGO, X.length(far)))
    assert right == pytest.approx(place, abs=0.3)                                # the same mirrored


def test_waiting_is_not_advised_where_no_gap_is_long_enough():
    wide = np.array([[2, 0], [8, 0.8], [14, 5.0], [17, 12], [17.5, 18], [17.5, 24]], float)
    cars = flow(20.0, n=4, spacing=27.0)
    say = lambda h: "\n".join(X.describe({**X.advise(wide, 5.0, cars, EGO, drive), "other": None}, h))
    ask = X.advise(wide, 5.0, cars, EGO, drive)
    assert ask["asked"]["found"]["best"] is None
    text = say({"V1": [2.4, 2.4, 2.5]})
    assert "WAITING DOES NOT HELP HERE: this path is in the lane of V1 for" in text and "tighter turn" in text
    assert "WAITING DOES NOT HELP" not in say({"V1": [2.4, 2.5, 30.0]}) and "WAITING DOES NOT HELP" not in say({"V1": [2.4]})


def test_where_the_path_ends_is_said():
    text = "\n".join(X.describe(X.advise(TURN, 9.0, [], EGO, drive), {}, end="1.6 m to the LEFT of your route line"))
    assert "WHERE IT ENDS: 1.6 m to the LEFT" in text


def _walk(check, d):
    """Our pose d metres along the path."""
    return check.own[int(np.searchsorted(check.cum, d))][None, :3]


@pytest.mark.parametrize("second", [9.0, 12.0])
def test_no_place_is_named_beyond_a_lane_the_nose_is_at(second):
    """Review of 2026-12-11: with the nose at a crossing lane, the place came from the next one, in the middle of the first."""
    straight = np.array([[float(x), 0.0] for x in range(2, 30, 2)])
    from_left = lambda x, oid: X.Other(oid, x, 20.0, -math.pi / 2, 10.0, 4.8, 2.0, "measured")
    check = X.Check(drive(straight, 6.8), [from_left(3.4, "V1"), from_left(second, "V2")], EGO, X.length(straight))
    assert X.waiting_point(check) is None
    alone = X.waiting_point(X.Check(drive(straight, 6.8), [from_left(second + 4.0, "V2")], EGO, X.length(straight)))
    assert alone is not None and alone + 2.44 < second + 4.0 - 1.0 - 0.7


@pytest.mark.parametrize("heading", [176.0, 180.0, 184.0, 186.0, 188.0])
def test_the_place_stays_short_of_the_near_lane_when_a_heading_is_read_wrong(heading):
    turn = np.array([[float(x), 0.0] for x in range(2, 15, 2)] + [[16.5, 1.5], [18.0, 4.0], [18.5, 8.0], [18.5, 12.0], [18.5, 17.0]])
    cars = [X.Other("V1", 46.0, 3.2, math.radians(heading), 11.0, 4.8, 2.0, "lane"), X.Other("V2", 30.0, 6.7, math.pi, 11.0, 4.8, 2.0, "measured")]
    check = X.Check(drive(turn, 6.8), cars, EGO, X.length(turn))
    place = X.waiting_point(check)
    if place is not None:
        true = np.array([[60.0, 3.2], [-60.0, 3.2]])
        assert X.lane_gaps(_walk(check, place), true, np.array([0.0, 120.0]), EGO, 120.0)[1][0, -1] > 0.5


def test_a_car_that_turns_across_our_front_is_a_lane_to_cross():
    straight = np.array([[float(x), 0.0] for x in range(2, 30, 2)])
    bend = np.array([[20.0, 3.5], [14.0, 3.4], [9.0, 2.6], [5.5, 1.0], [4.2, -1.5], [4.0, -6.0], [4.0, -14.0]])
    turner = X.Other("V1", 20.0, 3.5, math.pi, 8.0, 4.8, 2.0, "measured", bend)
    far = X.Other("V2", 14.0, 25.0, -math.pi / 2, 10.0, 4.8, 2.0, "measured")
    assert X.waiting_point(X.Check(drive(straight, 6.8), [turner, far], EGO, X.length(straight))) is None


def test_too_long_speaks_only_of_lanes_to_wait_for():
    """Review of 2026-12-11: a way that grazes us where we stand, and cars that go our way, made it say that waiting is useless."""
    far = np.array([[float(x), 0.0] for x in range(2, 11, 2)] + [[12.5, 1.0], [14.5, 3.5], [15.0, 7.0], [15.0, 11.0], [15.0, 15.0]])
    grazing = X.Other("V10", 42.0, -2.0, math.radians(175), 11.0, 4.8, 2.0, "lane")
    ahead = X.Other("V0", 9.0, 0.0, 0.0, 6.0, 4.8, 2.0, "measured")
    check = X.Check(drive(far, 6.8), [grazing, ahead], EGO, X.length(far))
    assert X._too_long(check, {"V10": [2.4, 2.6, 3.3]}) is None and X._too_long(check, {"V0": [1.9, 2.0, 2.2]}) is None
    assert "in the lane of V10 for 1." in X._too_long(check, {"V10": [1.4, 1.5, 1.5]})


def test_standing_close_beside_a_lane_is_no_trap():
    """2026-12-11, route 2091: 0.33 m from the passing cars, where a start wants 0.5 m to everyone: none came in 88 asks."""
    cars = flow(4.0, spacing=27.0, n=3, left=0.92 + 1.0 + 0.33)
    ahead = X.tighter(np.array([[2, 0], [6, 3], [9.5, 8], [9.5, 12], [9.5, 16]]), 5.5)
    check = X.Check(drive(ahead, 9.0), cars, EGO, X.length(ahead))
    found = X.scan(check)
    assert found["best"] is not None
    rows = {r["id"]: r for r in check.start(found["best"]["wait"])["rows"]}
    assert min(r["m"] for r in rows.values()) >= X.GOOD_M
    row = next(r for w in range(0, 60, 2) for r in check.start(w)["rows"] if r["beside"] is not None)
    assert 0.2 < row["beside"] < 0.4 and "about as it would if you stayed" in X._row(row)
    # the car that comes when ours is on its way keeps the full distance: too late a start is still none
    assert any(r["m"] < X.GOOD_M and not r["behind_it"] for w in range(0, 60, 2) for r in check.start(w)["rows"])
    # and one that our first metre brings us nearer to is not excused
    nudge = np.array([[0.8, 0.3], [1.6, 0.8], [2.6, 1.8], [3.4, 3.2], [4.0, 5.0], [4.0, 9.0], [4.0, 13.0]])
    lean = X.Check(drive(nudge, 6.8), flow(8.0, n=1, left=0.92 + 1.0 + 0.33), EGO, X.length(nudge))
    assert lean.start(0)["rows"][0]["m"] < 0.3


def test_cars_in_the_lane_beside_ours_are_not_called_a_danger_to_us():
    """Both Opus drives of 2026-12-10 were told that they stand in the way by cars that passed in the next lane."""
    say = lambda o: "\n".join(X.describe(X.advise(TURN, 9.0, [o], EGO, drive), {}))
    beside = X.Other("V1", 20.0, 0.92 + 1.0 + 0.3, math.pi, 11.0, 4.8, 2.0, "measured")
    assert "YOU STAND IN THE WAY" not in say(beside)
    assert "YOU STAND IN THE WAY" in say(X.Other("V1", 20.0, 0.92 + 1.0 + 0.05, math.pi, 11.0, 4.8, 2.0, "measured"))


# Route 2091, scripted LiDAR test of 2026-12-15 (session x_2091): what went into `crossing` at steps 274 and 384, as
# _crossing_inputs and MapBuilder.others made it (tracker replayed from tracks.jsonl, objects of that step's map.json), rounded.
# (id, fwd, left, heading deg, speed, length, width, source, way or None, slack, halt)
WAY_274 = [[1.5, -0.1], [3.0, -0.2], [4.5, -0.2], [6.0, -0.2], [7.5, 0.0], [8.9, 0.4], [10.3, 1.0], [11.6, 1.7], [12.8, 2.6], [13.8, 3.7], [14.7, 4.9],
           [15.5, 6.2], [16.0, 7.6], [16.4, 9.0], [16.6, 10.5], [16.8, 12.0], [16.8, 13.5], [16.9, 15.0], [17.0, 16.5], [17.0, 18.0], [17.1, 19.5]]
LANE_274 = [[2.8, 2.4], [-2.6, 2.7], [-8.1, 3.0], [-13.5, 3.3], [-19.3, 3.5]]          # the oncoming cars curve towards us, as measured
AT_274 = [
    ("V13", 12.6, 2.0, 177.9, 11.1, 5.00, 1.88, "steady", [[12.6, 2.0], [5.2, 2.3], *LANE_274], 0.3, None),
    ("V1", -15.8, 0.5, -2.9, 0.0, 4.72, 1.96, "measured", None, 0.0, None),
    ("V10", -15.7, 3.3, 178.9, 10.8, 4.31, 1.99, "measured", None, 0.4, None),
    ("V6", 13.9, 12.6, -94.8, 4.0, 4.69, 1.86, "image", None, 0.5, None),
    ("V8", 15.7, -17.3, 87.6, 4.8, 5.59, 2.17, "measured", None, 0.7, None),
    ("V7", -26.2, 1.0, -1.4, 0.0, 4.69, 2.09, "measured", None, 0.0, None),
    ("V9", 14.5, 23.7, -92.0, 4.0, 4.72, 1.94, "image", [[14.5, 23.7], [14.2, 20.2], [14.3, 17.8], [14.1, 15.3], [14.1, 13.9], [13.9, 12.6]], 0.9, 8.7),
    ("V12", 14.9, -34.2, 85.9, 2.8, 5.00, 1.98, "measured", [[14.9, -34.2], [15.0, -28.9], [15.3, -25.3], [15.4, -22.9], [15.5, -20.6], [15.5, -18.6], [15.5, -17.6],
                                                             [15.6, -15.7], [15.9, -13.0], [16.0, -11.3], [15.9, -9.7]], 1.4, 7.9),
    ("V11", 14.7, 34.9, -90.5, 4.0, 4.75, 1.98, "image", [[14.7, 34.9], [14.4, 22.1], [14.2, 20.2], [14.3, 17.8], [14.1, 15.3], [14.1, 13.9], [13.9, 12.6]], 1.4, 10.6),
    ("V14", 40.5, 0.8, 178.1, 11.0, 4.91, 1.97, "steady", [[40.4, 0.8], [31.8, 1.5], [26.7, 1.5], [21.3, 1.8], [15.6, 2.1], [10.1, 2.3], [5.2, 2.3], *LANE_274], 2.2, None),
    ("V11 (far, not measured)", 14.7, 34.9, -90.5, 10.8, 4.75, 1.98, "unseen", [[14.7, 34.9], [14.4, 22.1], [14.2, 20.2], [14.3, 17.8], [14.1, 15.3], [14.1, 13.9], [13.9, 12.6],
                                                                              [-18.9, -184.7]], 0.0, None),
    ("an unseen car behind V14", 68.8, -0.2, 178.1, 11.0, 4.80, 2.00, "unseen", [[68.8, -0.2], [31.8, 1.5], [26.7, 1.5], [21.3, 1.8], [15.6, 2.1], [10.1, 2.3], [5.2, 2.3],
                                                                                *LANE_274], 0.0, None),
]
WAY_384 = [[1.5, -0.2], [3.0, 0.1], [4.4, 0.6], [5.7, 1.3], [7.0, 2.1], [8.0, 3.2], [9.0, 4.3], [9.8, 5.6], [10.4, 6.9], [10.8, 8.4], [11.1, 9.8], [11.4, 11.3],
           [11.5, 12.8], [11.6, 14.3], [11.8, 15.8], [11.9, 17.3], [12.0, 18.8]]
LANE_384 = [[22.4, 0.3], [16.7, 0.8], [11.3, 1.1], [5.8, 1.6], [0.4, 2.3], [-5.1, 2.9], [-10.6, 3.2], [-16.1, 3.8], [-21.5, 4.2], [-26.9, 4.8]]
AT_384 = [
    ("V15", 1.7, 2.2, 171.7, 11.1, 4.94, 1.98, "steady", [[1.7, 2.2], *LANE_384[5:]], 0.3, None),
    ("V8", 9.6, -11.8, 85.2, 4.0, 5.59, 2.17, "image", None, 0.3, None),
    ("V1", -16.8, 1.0, -3.8, 4.0, 4.72, 1.87, "image", None, 0.4, None),
    ("V9", 8.8, 14.2, -95.0, 0.0, 4.66, 1.82, "measured", None, 0.0, None),
    ("V14", -25.6, 4.8, 174.7, 10.9, 4.91, 2.14, "measured", None, 0.9, None),
    ("V7", -26.5, 2.0, -4.3, 4.0, 4.75, 2.08, "image", [[-26.5, 2.0], [-25.7, 1.8], [-24.5, 1.6], [-23.5, 1.5], [-22.4, 1.4], [-21.2, 1.3], [-20.2, 1.2], [-18.1, 1.3],
                                                       [-17.0, 1.0]], 0.9, 9.3),
    ("V11", 9.7, 24.0, -95.9, 0.0, 4.16, 2.00, "measured", None, 0.0, None),
    ("V12", 8.0, -26.7, 84.2, 4.0, 5.62, 2.20, "image", [[8.0, -26.7], [8.3, -23.4], [8.5, -21.2], [8.6, -19.2], [8.7, -18.2], [8.8, -16.2], [9.3, -13.6], [9.4, -11.9],
                                                        [9.5, -10.3]], 0.9, 10.4),
    ("V16", 28.2, -0.2, 175.6, 10.9, 5.34, 2.05, "steady", [[28.2, -0.2], *LANE_384], 1.0, None),
    ("V17", 7.3, -37.2, 85.9, 1.3, 4.81, 1.96, "measured", [[7.3, -37.2], [7.5, -32.5], [7.7, -29.4], [8.1, -25.9], [8.3, -23.4], [8.5, -21.2], [8.6, -19.2], [8.7, -18.2],
                                                           [8.8, -16.2], [9.3, -13.6], [9.4, -11.9], [9.5, -10.3]], 1.4, 10.5),
    ("V18", 10.7, 36.6, -95.5, 1.5, 5.47, 2.16, "measured", [[10.7, 36.6], [9.4, 21.5], [9.2, 19.6], [9.1, 17.2], [8.8, 14.7], [8.8, 13.4], [8.5, 12.1], [8.1, 10.6]], 1.5, 2.8),
    ("V19", 54.7, -2.8, 175.5, 11.1, 4.91, 1.91, "steady", [[54.7, -2.8], [32.8, -0.4], [27.5, 0.0], *LANE_384], 2.9, None),
    ("an unseen car behind V19", 81.2, -4.8, 175.5, 11.1, 4.80, 2.00, "unseen", [[81.2, -4.8], [54.7, -2.8], [32.8, -0.4], [27.5, 0.0], *LANE_384, [-225.8, 25.6]], 0.0, None),
]


def _logged(rows):
    return [X.Other(i, x, y, math.radians(h), v, n, w, s, None if way is None else np.array(way), "", sl, ha) for i, x, y, h, v, n, w, s, way, sl, ha in rows]


def _old_place(way, cars):
    """What the helper named before 2026-12-16: the place of the tightest turn at 9 m/s, and nobody in the way up to it."""
    up = X.tighter(np.array(way), 5.5)
    at = X.scan(X.Check(drive(up, 9.0), cars, EGO, X.length(up)))["wait_at"]
    go = X.Check(drive(up, X.MOVE_UP_MPS), cars, EGO, at)
    return at, [r["id"] for r in go.start(0)["rows"] if not r["unseen"] and r["m"] < (X.STILL_M if r["still"] else X.GOOD_M)], go


def test_no_place_to_wait_where_the_oncoming_cars_curve_into_it_route_2091():
    """Step 274: the helper said MOVE UP FIRST (5.9 m) with nobody in the way. The car stood there 5 degrees askew, the oncoming
    cars passed 0.1 to 0.3 m into its body line, and the next MOVE UP ended head-on."""
    cars = _logged(AT_274)
    at, in_the_way, go = _old_place(WAY_274, cars)
    assert at == pytest.approx(5.9, abs=0.1) and in_the_way == []                  # the old answer: go
    k = int(np.searchsorted(go.cum, at))
    lane = [o for o in go.others if o.speed > 3.0]
    askew, who, straight = X.room_at(go.own[k], k, lane, EGO)
    assert straight < X.GOOD_M and askew < 0.1                                    # straight 0.3 m, askew 0.0 m
    advice = X.advise(np.array(WAY_274), 6.8, cars, EGO, drive)
    assert advice.get("place") is None and advice["beyond"][0] in ("V14", "an unseen car behind V14")
    text = "\n".join(X.describe(advice, {}))
    assert "MOVE UP FIRST" not in text and "DO NOT MOVE UP: farther along this path" in text and "degrees askew" in text and "Wait here" in text


def test_standing_in_the_way_it_is_not_sent_farther_into_it_route_2091():
    """Step 384, after the first move: YOU STAND IN THE WAY, and the helper said MOVE UP 2.8 m along the oncoming cars' way."""
    cars = _logged(AT_384)
    at, in_the_way, _ = _old_place(WAY_384, cars)
    assert at == pytest.approx(2.8, abs=0.1) and in_the_way == []
    advice = X.advise(np.array(WAY_384), 6.8, cars, EGO, drive)
    text = "\n".join(X.describe(advice, {}))
    assert "YOU STAND IN THE WAY" in text and "MOVE UP FIRST" not in text
    assert "DO NOT MOVE UP" in text and "No place ahead is safer than where you stand" in text
    assert "hold, ask again at once, and take the first start that leaves room" in text            # no start is listed: nothing to "leave by"


def _converging(near):
    """Oncoming cars 11 m apart, 0.95 m beside our body where we stand, closing in to `near` m left of our line from 16 m on."""
    trail = np.array([[120.0, near], [16.0, near], [4.0, 2.95], [-60.0, 2.95]])
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(trail, axis=0).T))])
    at = lambda s: np.array([np.interp(s, cum, trail[:, 0]), np.interp(s, cum, trail[:, 1])])
    s0 = float(np.interp(-5.0, -trail[:, 0], cum))
    out = []
    for i, s in enumerate(s0 - 11.0 * np.arange(9)):
        p, q = at(s), at(s + 1.0)
        out.append(X.Other(f"V{i}", float(p[0]), float(p[1]), math.atan2(q[1] - p[1], q[0] - p[0]), 11.0, 4.8, 2.0, "steady", np.vstack([p, trail[cum > s + 0.5]])))
    return out


def test_the_place_to_wait_stops_short_of_where_the_lane_closes_in():
    far = np.vstack([[[x, 0.0] for x in np.arange(1.5, 12.0, 1.5)], TURN + [12.0, 0.0]])
    cars = _converging(2.4)
    advice = X.advise(far, 6.8, cars, EGO, drive)
    p = advice["place"]
    assert p["found"]["wait_at"] > 10.5 and 4.0 < advice["wait_at"] < 8.0              # the place by the lane geometry alone, and the one kept
    go = X.Check(drive(p["waypoints"], X.MOVE_UP_MPS), cars, EGO, p["found"]["wait_at"])
    k = int(np.searchsorted(go.cum, advice["wait_at"]))
    assert X.room_at(go.own[k], k, go.others, EGO)[0] >= X.GOOD_M                    # 5 degrees askew included
    text = "\n".join(X.describe(advice, {}))
    assert f"MOVE UP FIRST. Standing {advice['wait_at']:.1f} m farther on, the passing cars keep 0.5 m from your body. No farther" in text


def test_moving_up_waits_for_a_car_that_passes_close_on_the_way():
    """The move takes seconds: a car of the lane beside ours that passes 0.35 m from the flank meanwhile is a reason to wait,
    though it would pass as near if the car stayed."""
    far = np.vstack([[[x, 0.0] for x in np.arange(1.5, 12.0, 1.5)], TURN + [12.0, 0.0]])
    cars = flow(5.0, spacing=11.0, n=9)
    beside = X.Other("V20", -8.0, -(0.92 + 1.0 + 0.35), 0.0, 9.0, 4.8, 2.0, "measured")
    assert X.advise(far, 6.8, cars, EGO, drive)["in_the_way"] is None
    busy = X.advise(far, 6.8, cars + [beside], EGO, drive)
    assert busy["place"] is not None and busy["in_the_way"] == "V20" and "NOT YET: V20" in "\n".join(X.describe(busy, {}))


def test_a_short_move_beside_a_lane_is_still_named():
    """The heading drifts with the distance moved (5 degrees after 5.9 m on route 2091): a move of 1.5 m beside a lane whose
    cars pass 0.65 m from the body is named; standing a full 5 degrees askew there would leave only about 0.3 m."""
    way = np.array([[x, 0.0] for x in np.arange(1.5, 20.0, 1.5)])
    cars = flow(30.0, spacing=20.0, n=4, left=EGO["half_width_m"] + 1.0 + 0.65)
    option = {"found": {"wait_at": 1.5}, "waypoints": way}
    got = X.waiting_place(option, cars, EGO, drive)
    assert got["at"] == pytest.approx(1.5) and got["beyond"] is None
    go, k = got["go"], got["tick"]
    lane = [o for o in go.others if o.speed > 3.0]
    assert X.room_at(go.own[k], k, lane, EGO, X.SWING_DEG)[0] < X.GOOD_M                       # what a fixed 5 degrees said
    assert X.room_at(go.own[k], k, lane, EGO, X._swing(1.5))[0] >= X.GOOD_M
    assert X._move_room(go, k, lane) is None
    assert X._swing(0.0) == 0.0 and X._swing(X.SWING_AFTER_M) == X._swing(20.0) == X.SWING_DEG


def test_copies_of_a_guessed_way_stay_guessed():
    """'V10 (far, not measured)' takes the straight line of V10, which was drawn on from one heading: it is as much a guess
    (xres3, route 4468, step 120: the place was refused because of that line, 50 m away)."""
    v10 = X.Other("V10", 53.7, 1.5, math.pi, 7.5, 4.8, 2.0, "image")
    far = X.unseen([v10], [], {})
    assert len(far) == 1 and len(far[0].way) == 4 and X._guess(v10) and X._guess(far[0])
    seen = X.Other("V1", 40.0, 3.5, math.pi, 11.0, 4.8, 2.0, "measured", np.array([[40.0, 3.5], [20.0, 3.5], [0.0, 3.5]]))
    assert not X._guess(seen) and not any(X._guess(o) for o in X.unseen([seen], [], {}))
    # its line, taken as true, would pass 0.38 m from the body standing at the place: the place is named all the same
    v10 = X.Other("V10", 53.7, EGO["half_width_m"] + 1.0 + 0.38, math.pi, 7.5, 4.8, 2.0, "image")
    option = {"found": {"wait_at": 4.0}, "waypoints": np.array([[x, 0.0] for x in np.arange(1.5, 20.0, 1.5)])}
    assert X.waiting_place(option, [v10, *X.unseen([v10], [], {})], EGO, drive)["at"] == pytest.approx(4.0)


def test_start_checks_standstill_wait_and_unseen_merge_is_not_masked():
    # A car hitting ego while ego waits 2 s at standstill must not be marked clear
    straight = np.array([[float(x), 0.0] for x in range(2, 22, 2)])
    hitter = X.Other("V1", 10.0, 0.0, math.pi, 10.0, 4.8, 2.0, "steady")
    res = X.Check(drive(straight, 6.8), [hitter], EGO, 16.0).start(wait=40)
    assert not res["clear"] and res["m"] < X.BARE_M
    # Gentle merge into an unseen stream that has already reached the merge point must not be masked to 99 m
    merge = np.array([[2.0, 0.0], [5.0, 0.8], [9.0, 2.0], [14.0, 3.0], [20.0, 3.4], [26.0, 3.5], [34.0, 3.5]])
    stream = X.Other("unseen", -5.0, 3.5, 0.0, 12.0, 4.8, 2.0, "unseen", np.array([[-5.0, 3.5], [40.0, 3.5]]))
    c = X.Check(drive(merge, 7.0), [stream], EGO, 30.0)
    assert not c.start(wait=0)["clear"]


def test_sets_off_not_overwritten_to_steady_and_waiting_place_capped():
    t = {"n": 3, "known": True, "flow": False, "still_s": 0.0, "sets_off": True, "fwd": 20.0, "left": 3.5, "v_fwd": -0.5, "v_left": 0.0}
    lane = np.array([[40.0, 3.5], [0.0, 3.5]])
    o = X.from_map([car("V3", 20.0, 3.5, 180.0, 0.5, track=t)], [lane], lambda w: (11.0, 0.2, 5))[0]
    assert o.speed == X.SETS_OFF_MPS and o.source == "image"
    parked = X.from_map([{**car("V4", 20.0, 3.5, 180.0, 0.5, track=t), "cls": "parking"}], [lane])[0]
    assert parked.speed == 0.0
    # waiting_place caps at go.cum[-1]
    far_way = np.array([[float(x), 0.0] for x in range(2, 60, 2)])
    got = X.waiting_place({"found": {"wait_at": 45.0}, "waypoints": far_way}, [], EGO, drive)
    assert got["at"] <= float(got["go"].cum[-1]) + 1e-6
