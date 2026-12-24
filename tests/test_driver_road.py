"""lib/road.py on synthetic TransFuser maps (no service, no CARLA)."""
import numpy as np
import pytest

pytest.importorskip("cv2")
from reins.driver_lib import road, scene  # noqa: E402

CLASSES = ["unlabeled", "road", "lane_markers", "vehicle", "traffic_green"]


def make_map(lines, edges, curve=0.0, upto=64.0, junction_from=None):
    """Map with marking lines at left offsets `lines` and road between `edges` (left offsets at fwd 0),
    all shifted sideways by curve * fwd^2. junction_from: from that fwd on, road 30 m wide, no paint."""
    lab = np.zeros((320, 384), np.int8)
    rows, cols = lab.shape
    left = -(np.arange(rows) + 0.5) / scene.PX_PER_M - scene.MIN_RIGHT
    fwd = (np.arange(cols) + 0.5) / scene.PX_PER_M + scene.MIN_FWD
    for c, f in enumerate(fwd):
        if f > upto:
            continue
        if junction_from is not None and f >= junction_from:
            lab[np.abs(left) <= 15, c] = 1
            continue
        sh = curve * max(f, 0.0) ** 2
        lab[(left >= edges[0] + sh) & (left <= edges[1] + sh), c] = 1
        for ln in lines:
            lab[np.abs(left - (ln + sh)) <= 0.15, c] = 2
    return {"labels": lab, "classes": CLASSES, "objects": []}


THREE = dict(lines=[-5.25, -1.75, 1.75, 5.25], edges=(-5.4, 5.4))


def test_straight_three_lanes_centred():
    r = road.lanes(make_map(**THREE))
    assert r["found"] and r["end"] is None and r["followed_m"] >= 40
    assert (r["lane_no"], r["n_lanes"]) == (2, 3)
    assert r["width"] == pytest.approx(3.5, abs=0.3)
    assert abs(r["centre_left"]) < 0.15 and abs(r["heading_deg"]) < 0.5 and r["radius_m"] is None
    assert len(r["left_lanes"]) == 1 and len(r["right_lanes"]) == 1
    t = road.text(make_map(**THREE))
    assert "lane 2 of 3" in t and "centred" in t


def test_offset_is_reported_with_the_right_side():
    m = make_map(lines=[x - 0.6 for x in THREE["lines"]], edges=(-6.0, 4.8))   # lanes moved 0.6 m right
    r = road.lanes(m)
    assert r["centre_left"] == pytest.approx(-0.6, abs=0.15)
    assert "you are 0.6" in road.text(m) and "LEFT of centre" in road.text(m)
    wps = road.plan(m, target_speed=5)
    assert wps[0][0] == 2.5 and all(b[0] - a[0] == pytest.approx(2.5) for a, b in zip(wps, wps[1:]))
    assert wps[-1][0] >= 20 and all(abs(p[1] + 0.6) < 0.2 for p in wps)


def test_left_curve():
    k = 0.004                                              # lateral shift k f^2: radius 1 / (2k) = 125 m
    r = road.lanes(make_map(**THREE, curve=k))
    assert r["turns"] == "left" and r["radius_m"] == pytest.approx(125, rel=0.25)
    assert r["centre_at"][20] == pytest.approx(k * 400, abs=0.3)


def test_markings_end_at_a_junction():
    r = road.lanes(make_map(**THREE, junction_from=22.0))
    assert r["found"] and r["end"] == "markings" and 18 <= r["followed_m"] <= 24
    assert "markings end" in road.text(make_map(**THREE, junction_from=22.0))


def test_in_a_junction():
    m = make_map(**THREE, junction_from=-40.0)
    r = road.lanes(m)
    assert not r["found"] and r["end"] == "junction"
    assert "junction" in road.text(m)


def test_directions_from_boxes():
    m = make_map(**THREE)
    car = dict(length_m=4.5, width_m=1.9, speed_mps=5.0, braking=False, score=0.9)
    m["objects"] = [dict(car, **{"class": "vehicle", "fwd": 15.0, "left": 3.5, "yaw_rel_deg": 179.0}),
                    dict(car, **{"class": "vehicle", "fwd": 12.0, "left": -3.5, "yaw_rel_deg": 2.0}),
                    dict(car, **{"class": "vehicle", "fwd": 20.0, "left": 0.1, "yaw_rel_deg": -1.0, "near_fwd": 17.8})]
    r = road.lanes(m)
    assert r["left_lanes"][0]["direction"] == "oncoming" and r["right_lanes"][0]["direction"] == "your way"
    assert r["ahead_in_lane"]["fwd"] == pytest.approx(17.8)
    t = road.text(m)
    assert "oncoming traffic" in t and "In your lane ahead: vehicle at 17.8 m" in t


def test_a_vehicle_over_the_paint_does_not_end_the_lane():
    m = make_map(**THREE)
    lab = m["labels"]
    r0, c0 = scene._cell(np.array([16.0, 22.0]), np.array([3.0, -3.0]))    # a car-sized vehicle patch
    lab[r0[0]:r0[1], c0[0]:c0[1]] = 3
    r = road.lanes(m)
    assert r["end"] is None and r["followed_m"] >= 40


def test_steep_heading_does_not_crash_or_flatten():
    # Straight lane at ~30 deg heading offset (slope ~0.58)
    lab = np.zeros((320, 384), np.int8)
    rows, cols = lab.shape
    left = -(np.arange(rows) + 0.5) / scene.PX_PER_M - scene.MIN_RIGHT
    fwd = (np.arange(cols) + 0.5) / scene.PX_PER_M + scene.MIN_FWD
    for c, f in enumerate(fwd):
        sh = 0.58 * f
        lab[(left >= -5.4 + sh) & (left <= 5.4 + sh), c] = 1
        for ln in THREE["lines"]:
            lab[np.abs(left - (ln + sh)) <= 0.15, c] = 2
    r = road.lanes({"labels": lab, "classes": CLASSES, "objects": []})
    assert r["found"] and abs(r["heading_deg"]) > 20.0
