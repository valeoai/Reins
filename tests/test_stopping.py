"""Stop zones and stop_at (reins/stopping.py), without a simulator."""
import math

import pytest

from reins.map_lib import textmap
from reins.stopping import StopPoint, StopZones, brake_distance

DT = 0.05


def zones():
    return StopZones(done_m=2.5, aim_m=1.5, stand_s=0.5)


class Car:
    """Drives a StopZones' odometry; world frame: x ahead of the start, y left, yaw in CARLA's sense."""

    def __init__(self, z):
        self.z, self.x, self.y, self.yaw = z, 0.0, 0.0, 10.0
        z.tick(0.0, self.yaw, 0.0)

    def go(self, metres, turn_deg=0.0, v=5.0):
        n = int(round(metres / v / DT))
        for _ in range(n):
            self.yaw -= turn_deg / n                    # + = left, CARLA's yaw is clockwise
            h = -math.radians(self.yaw - 10.0)
            self.x, self.y = self.x + v * DT * math.cos(h), self.y + v * DT * math.sin(h)
            self.z.tick(v, self.yaw, DT)

    def stand(self, s):
        for _ in range(int(round(s / DT))):
            self.z.tick(0.0, self.yaw, DT)

    def see(self, wx, wy, step=0, df=0.0, score=0.8):
        h = -math.radians(self.yaw - 10.0)
        dx, dy = wx - self.x, wy - self.y
        self.z.look(step, [{"fwd": dx * math.cos(h) + dy * math.sin(h) + df, "left": -dx * math.sin(h) + dy * math.cos(h), "score": score}])


def test_a_zone_keeps_its_place_through_a_bend_and_without_being_seen():
    z = zones()
    car = Car(z)
    car.see(30.0, 12.0)
    car.go(15.0, turn_deg=35.0)
    car.see(30.0, 12.0, 1)
    car.go(8.0, turn_deg=-20.0)
    v, = z.view(2)
    h = -math.radians(car.yaw - 10.0)
    dx, dy = 30.0 - car.x, 12.0 - car.y
    assert v["id"] == "Z1" and v["looks"] == 2 and not v["seen_now"]
    assert v["fwd"] == pytest.approx(dx * math.cos(h) + dy * math.sin(h), abs=0.25)
    assert v["left"] == pytest.approx(-dx * math.sin(h) + dy * math.cos(h), abs=0.25)


def test_near_looks_count_most_and_one_wild_look_does_not_move_it():
    z = zones()
    car = Car(z)
    for k, err in enumerate((1.5, 0.3, -0.2, 2.9, 0.1)):
        car.see(40.0, 0.0, k, df=err)
        car.go(6.0)
    assert len(z.view()) == 1 and z.view()[0]["fwd"] + car.x == pytest.approx(40.0, abs=0.5)


def test_looks_from_one_place_count_once():
    z = zones()
    car = Car(z)
    car.see(12.0, 0.0, 0)
    car.go(8.0)
    for k in range(1, 20):                                # standing close, reading 1 m short every time
        car.see(12.0, 0.0, k, df=-1.0)
    assert z.view()[0]["looks"] == 2


def test_a_stop_counts_only_close_enough_and_long_enough():
    z = zones()
    car = Car(z)
    car.see(20.0, 0.0)
    car.go(16.0)                                          # 4 m short: what every punished stop looked like
    car.stand(3.0)
    v, = z.view()
    assert v["state"] == "owed" and v["closest_stop_m"] == pytest.approx(4.0, abs=0.2)
    car.go(2.5)
    car.stand(0.2)
    assert z.view()[0]["state"] == "owed"                 # close enough, but only for an instant
    car.stand(0.5)
    v, = z.view()
    assert v["state"] == "done" and v["closest_stop_m"] == pytest.approx(1.5, abs=0.2) and v["stood_s"] == pytest.approx(0.7, abs=0.1)
    car.go(4.0)
    assert z.view()[0]["state"] == "done"                 # it stays done while driving off
    car.go(8.0)
    assert z.view() == [] and [(c["id"], c["done"]) for c in z.closed] == [("Z1", True)]


def test_ghosts_go_and_two_zones_stay_two():
    z = zones()
    car = Car(z)
    car.see(22.0, 0.0)
    car.go(8.0)
    for k in range(3):
        z.look(k + 1, [])
    assert len(z.view()) == 1                             # three misses from one spot are one
    for k in range(3):
        car.go(1.5)
        z.look(k + 4, [])
    assert z.view() == [] and z.get("Z1") is None
    car.see(22.0, 0.0, 8)
    assert [v["id"] for v in z.view(8)] == ["Z1"]         # seen again: the same zone, the same id
    car.go(20.0)
    z.look(9, [{"fwd": 15.0, "left": 0.0, "score": 0.9}, {"fwd": 15.5, "left": 0.3, "score": 0.4}, {"fwd": 32.0, "left": 0.0, "score": 0.9}])
    assert [(v["id"], v["fwd"]) for v in z.view(9)] == [("Z2", 15.0), ("Z3", 32.0)]      # ids are never reused
    for k in range(10, 14):
        z.look(k, [{"fwd": 15.0, "left": 0.0}, {"fwd": 32.0, "left": 0.0}])
    assert len(z.view()) == 2


def test_the_zone_is_not_lost_while_the_car_creeps_up_to_it():
    z = zones()                                           # B5 3178: seen once at 10 m, then missed at every look
    car = Car(z)
    car.see(10.5, 0.0)
    car.go(5.0)
    z.look(1, [])
    car.go(2.0)
    for k in range(5):
        car.stand(1.0)
        z.look(2 + k, [])
        car.go(0.25)
    assert z.view()[0]["id"] == "Z1" and z.view()[0]["state"] in ("owed", "done")


def test_boxes_of_one_stop_line_become_one_zone():
    z = zones()                                           # B5 26456: far off, one line was reported two or three times
    car = Car(z)
    for k in range(4):
        d = 50.0 - car.x
        z.look(k, [{"fwd": d, "left": 0.0, "score": 0.8}, {"fwd": d + 3.1, "left": 0.1, "score": 0.5}, {"fwd": d + 4.5, "left": 0.0, "score": 0.4}])
        car.go(6.0)
    while car.x < 46.0:
        car.go(2.0)
        car.see(50.0, 0.0, 9)
    car.go(48.6 - car.x)
    car.stand(1.0)
    assert [(v["id"], v["state"]) for v in z.view()] == [("Z1", "done")]


def test_a_traffic_light_at_the_zone_takes_over():
    z = zones()
    Car(z)
    z.look(0, [{"fwd": 20.0, "left": 0.0, "score": 0.8}], [{"fwd": 21.0, "left": 0.4, "score": 0.7}])
    assert z.view()[0]["state"] == "light"
    z.look(1, [{"fwd": 20.0, "left": 0.0, "score": 0.8}], [])
    assert z.view()[0]["state"] == "light"                # remembered as well
    z.look(2, [{"fwd": 40.0, "left": 0.0, "score": 0.8}], [{"fwd": 21.0, "left": 0.4, "score": 0.7}])
    assert z.get("Z2")["state"] == "owed"


def test_a_zone_behind_the_car_is_over():
    z = zones()
    car = Car(z)
    car.see(20.0, 0.0)
    car.see(20.0, 0.0)
    car.go(22.8)
    car.stand(2.0)
    assert z.view()[0]["state"] == "passed" and z.view()[0]["closest_stop_m"] == pytest.approx(2.8, abs=0.2)
    z.look(1, [{"fwd": 15.0, "left": -20.0, "score": 0.8}])
    car.go(17.0)
    assert z.view() == []                                 # level with the car but far to the side: another road's


def test_a_zone_hidden_by_a_queue_stays_on_the_map():
    z = zones()                                           # B5 2164: three good looks, then a car stands on it
    car = Car(z)
    for k in range(3):
        car.see(25.0, 0.0, k, score=0.7)
        car.go(3.0)
    for k in range(4):
        z.look(3 + k, [])
        assert z.get("Z1") is not None
        car.go(1.5)
    assert z.get("Z1")["state"] == "lost"
    car.see(25.0, 0.0, 9, score=0.7)
    assert z.get("Z1")["state"] == "owed"


def test_a_ghost_in_front_cannot_serve_or_remove_the_real_zone():
    z = zones()                                           # B5 3666: two early boxes 4.7 m short of the line
    car = Car(z)
    for k in range(2):
        car.see(17.0, 0.0, k, score=0.5)
        car.go(1.5)
    for k in range(4):
        car.see(21.8, 0.0, 2 + k, score=0.85)
        car.go(2.5)
    car.go(16.5 - car.x)
    car.stand(2.0)                                        # a queue: standing at the ghost
    for k in range(3):
        car.see(21.8, 0.0, 10 + k, score=0.85)
    real = [v for v in z.view() if abs(v["fwd"] + car.x - 21.8) < 1.0]
    assert len(real) == 1 and real[0]["state"] == "owed"


def test_a_light_seen_before_the_zone_counts():
    z = zones()
    z.tick(0.0, 0.0, 0.0)
    z.look(0, [], [{"fwd": 30.0, "left": 1.0, "score": 0.7}])
    z.look(1, [{"fwd": 29.0, "left": 0.0, "score": 0.7}], [])
    assert z.view()[0]["state"] == "light"


def test_far_ahead_is_not_beside_the_route():
    m = {"route": [[5, 0], [10, 0], [20, 0], [40, 0]]}
    assert textmap.off_route(m, {"fwd": 55.0, "left": 0.3}) == pytest.approx(0.3, abs=0.06)
    assert textmap.off_route(m, {"fwd": 55.0, "left": 12.0}) == pytest.approx(12.0, abs=0.1)
    z = {"id": "Z1", "fwd": 18.0, "left": 0.2, "looks": 1, "seen_now": True, "state": "owed", "closest_stop_m": None, "stood_s": 0.0,
         "need_m": 2.5, "off_route_m": 0.2}
    near, far = ({"stop_zones": [z], "lights": [{"state": "green", "fwd": f, "left": 0.5}]} for f in (18.5, 40.0))
    assert "no stop on green" in textmap.zone_lines(near)[2] and len(textmap.zone_lines(far)) == 2
    assert textmap.zone_lines(near)[1] == textmap.zone_lines(far)[1]               # the fixed line does not depend on the lights


def test_standing_at_the_start_is_no_stop_unless_in_the_zone():
    for at, want in ((10.0, (None, "owed")), (1.5, (1.5, "done"))):
        z = zones()
        car = Car(z)
        car.see(at, 0.0)
        car.stand(2.0)
        assert (z.view()[0]["closest_stop_m"], z.view()[0]["state"]) == want


def test_a_weak_single_sighting_is_only_a_doubt():
    z = zones()
    car = Car(z)
    car.see(20.0, 0.0, score=0.34)
    assert z.view()[0]["state"] == "doubt"
    car.go(3.0)
    car.see(20.0, 0.0, 1, score=0.36)
    assert z.view()[0]["state"] == "owed"


def test_zone_lines_tell_what_to_do():
    z = {"id": "Z1", "fwd": 8.2, "left": 0.2, "looks": 4, "seen_now": True, "state": "owed", "closest_stop_m": None, "stood_s": 0.0,
         "need_m": 2.5, "off_route_m": 0.3}
    say = lambda **k: textmap.zone_lines({"stop_zones": [{**z, **k}]})[1]
    assert "seen in 4 looks; NOT DONE: you have not stopped there yet. stop_at=Z1" in say()
    assert "closest stop was 3.6 m" in say(closest_stop_m=3.6, stood_s=2.0) and "Move up" in say(closest_stop_m=3.6, stood_s=2.0)
    assert "DONE: you stood still 1.6 s, 1.4 m" in say(state="done", closest_stop_m=1.4, stood_s=1.6)
    assert "another road" in say(off_route_m=9.0) and "another road" not in say()
    assert "another road" in say(off_route_m=42.0, fwd=-1.0, left=-42.0)          # level with the car too
    for s in (say(state="passed", fwd=-2.8, closest_stop_m=2.8), say(state="light"), say(state="doubt", looks=1), say(off_route_m=9.0)):
        assert "stop_at" not in s and "NOT DONE" not in s                          # nothing to obey there
    assert "Nothing more to do" in say(state="passed", fwd=-2.8) and "the light alone decides" in say(state="light")
    assert textmap.zone_lines({}) == [] and textmap.zone_lines({"stop_zones": []}) == []


def test_the_driver_cannot_move_a_zone_but_can_disagree(tmp_path, monkeypatch):
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(tmp_path))
    zone = {"id": "Z1", "fwd": 8.2, "left": 0.2, "looks": 4, "seen_now": True, "state": "owed", "closest_stop_m": None, "stood_s": 0.0,
            "need_m": 2.5, "off_route_m": 0.3}
    m = textmap.TextMap({"step": 80, "speed_mps": 3.9, "format": "lanes", "objects": [], "lane": {}, "cuts": [], "route": [], "stop_zones": [zone]})
    before = textmap.zone_lines(m.data)
    for wrong in (lambda: m.move("Z1", 14.8, -2.7), lambda: m.change("Z1", fwd=14.8), lambda: m.drop("Z1", "no")):
        with pytest.raises(ValueError, match="stop zone"):
            wrong()
    m.note("Z1", "the pole stands\nfarther on, right of the road")
    m.add("stop_sign", 14.8, -2.7, note="the pole")
    text = m.save(checked="CAM_FRONT")
    assert all(row in text.splitlines() for row in before) and "about Z1: the pole stands farther on" in text


@pytest.mark.parametrize("v0,target,travel", [(0.0, 5.0, 20.0), (7.0, 7.0, 25.0), (3.0, 3.5, 8.0), (0.0, 2.0, 1.5), (9.0, 9.0, 30.0)])
def test_stop_point_brakes_in_time(v0, target, travel):
    """A car that brakes as measured (distance 0.168 v + 0.034 v^2) and holds its target speed."""
    p, v, x = StopPoint(travel, "Z1"), v0, 0.0
    for _ in range(2000):
        allowed = min(target, p.allowed_speed(v))
        if allowed <= 0.0:
            x += brake_distance(v)
            break
        v = min(allowed, v + 5.5 * DT) if v < allowed else max(allowed, v - 4.0 * DT)
        x += v * DT
        p.tick(v, DT)
    assert p.braking and x == pytest.approx(travel, abs=0.35)
    assert p.allowed_speed(0.0) == 0.0                    # it stays there


def test_stop_point_already_reached_brakes_at_once():
    assert StopPoint(-1.0, "Z1").allowed_speed(4.0) == 0.0 and StopPoint(0.3, "x").allowed_speed(4.0) == 0.0


def test_creeping_accumulates_distinct_zone_looks():
    z = StopZones(done_m=3.5, aim_m=2.0, stand_s=0.5)
    for step in range(1, 12):
        for _ in range(10):
            z.tick(1.5, 0.0, 0.05)                           # 0.75 m per look (< SAME_SPOT_M = 1.0)
        z.look(step, [{"fwd": 20.0 - z.odo.pose.driven, "left": 0.0, "score": 0.9}])
    v, = z.view(11)
    assert v["looks"] >= 4


def test_real_stop_zone_ahead_of_done_ghost_is_not_deleted():
    z = StopZones(done_m=3.5, aim_m=2.0, stand_s=0.5)
    z.look(1, [{"fwd": 5.0, "left": 0.0, "score": 0.9}])
    for _ in range(100):
        z.tick(1.0, 0.0, 0.05)
    for _ in range(20):
        z.tick(0.0, 0.0, 0.05)                               # Z1 is now done
    for step in (2, 3):
        z.look(step, [{"fwd": 4.5, "left": 0.0, "score": 0.95}])
    assert any(v["state"] == "owed" and v["fwd"] == pytest.approx(4.5, abs=0.3) for v in z.view(3))
