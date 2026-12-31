import numpy as np

from reins.driver_lib import ascii_bev, scene


def _fake_tfv6_scene():
    classes = [
        "unlabeled", "road", "lane_markers", "stop_signs", "vehicle", "walker",
        "obstacle", "parking_vehicle", "special_vehicle", "biker",
        "traffic_green", "traffic_red_normal", "traffic_red_not_normal",
    ]
    # Standard TFv6 raster shape: 80m wide x 96m long at 4 px/m -> (320, 384)
    lab = np.zeros((320, 384), dtype=np.uint8)
    # Paint road across left in [-2, +8] m and fwd in [-16, +60] m
    rr, cc = scene._cell(np.array([-16.0, 60.0]), np.array([8.0, -2.0]))
    lab[rr[0]:rr[1], cc[0]:cc[1]] = classes.index("road")
    # Paint lane markings at left = -1.5m and +1.5m
    for lv in (-1.5, 1.5):
        r, _ = scene._cell(0.0, lv)
        lab[r:r + 1, cc[0]:cc[1]] = classes.index("lane_markers")

    objects = [
        {
            "class": "obstacle", "fwd": 24.0, "left": -0.5, "near_fwd": 21.5, "near_left": -0.5,
            "yaw_rel_deg": 0.0, "length_m": 5.0, "width_m": 2.0, "speed_mps": 0.0, "braking": False, "score": 0.85,
        },
        {
            "class": "vehicle", "fwd": 10.0, "left": 3.0, "near_fwd": 7.6, "near_left": 2.0,
            "yaw_rel_deg": 0.0, "length_m": 4.8, "width_m": 2.0, "speed_mps": 12.0, "braking": False, "score": 0.92,
        },
    ]
    lanes_info = {
        "cam": "TransFuser map",
        "n_lines": 2,
        "lines": [
            {"left0": -1.5, "left_at_10": -1.5, "slope": 0.0, "curvature": 0.0, "colour": "white", "coverage": 1.0},
            {"left0": 1.5, "left_at_10": 1.5, "slope": 0.0, "curvature": 0.0, "colour": "white", "coverage": 1.0},
        ],
        "centre_left": 0.0,
        "width": 3.0,
        "heading_deg": 0.0,
    }
    return {
        "objects": objects,
        "lanes": lanes_info,
        "lights": [{"state": "green", "fwd": 42.0, "left": 0.0, "cells": 12}],
        "labels": lab,
        "classes": classes,
    }


def test_body_gap_and_box_bounds():
    # Box directly ahead from fwd 10..15, left -0.5..+0.5 -> gap = 10 - 2.44 = 7.56
    assert ascii_bev.body_gap(10.0, 15.0, -0.5, 0.5) == 7.56
    # Box beside ego at fwd -1..+1, left 2.0..4.0 -> gap = 2.0 - 0.92 = 1.08
    assert ascii_bev.body_gap(-1.0, 1.0, 2.0, 4.0) == 1.08
    # Overlapping ego -> 0.0
    assert ascii_bev.body_gap(-1.0, 3.0, -0.5, 0.5) == 0.0

    # Rotated 90 deg box swaps length/width extents
    fmin, fmax, lmin, lmax = ascii_bev.scene_box_bounds(
        {"fwd": 10.0, "left": 0.0, "length_m": 4.0, "width_m": 2.0, "yaw_rel_deg": 90.0}
    )
    assert abs(fmin - 9.0) < 1e-6 and abs(fmax - 11.0) < 1e-6
    assert abs(lmin - (-2.0)) < 1e-6 and abs(lmax - 2.0) < 1e-6


def test_from_scene():
    s = _fake_tfv6_scene()
    route = [[5.0, 0.0], [10.0, 0.0], [20.0, 0.0], [40.0, 0.0]]
    out = ascii_bev.from_scene(s, route=route)
    assert "TFV6 OBJECTS (2" in out
    assert "ASCII BEV (" in out
    assert "@" in out
    assert "*" in out
    assert "V" in out
    assert "X" in out
    assert "|" in out
    assert "#" in out
    assert "lights ahead: green at fwd=42.0m" in out
    # Nearest by body gap should be the vehicle at (10, +3) before obstacle at (24, -0.5)
    idx_veh = out.index("[ 0] vehicle")
    idx_obs = out.index("[ 1] obstacle")
    assert idx_veh < idx_obs
    # Must stay compact (well under agy's 10 KB tool truncation limit)
    assert len(out) < 5000


def test_from_objects_without_tfv6():
    objs = [
        {
            "label": "car", "cam": "CAM_FRONT", "near_fwd": 12.0, "near_left": 0.2,
            "fwd_min": 12.0, "fwd_max": 16.5, "left_min": -0.8, "left_max": 1.1,
            "depth_fwd": 14.0, "depth_left": 0.1, "agree_m": 0.4, "truncated": False,
        },
        {
            "label": "pedestrian", "cam": "CAM_FRONT_RIGHT", "near_fwd": 6.0, "near_left": -2.5,
            "fwd_min": 5.8, "fwd_max": 6.4, "left_min": -2.8, "left_max": -2.2,
            "depth_fwd": 6.1, "depth_left": -2.5, "agree_m": 0.2, "truncated": False,
        },
    ]
    lane_info = {
        "cam": "CAM_FRONT",
        "n_lines": 2,
        "lines": [
            {"left0": -1.6, "left_at_10": -1.6, "slope": 0.0, "curvature": 0.0, "colour": "white", "coverage": 0.9},
            {"left0": 1.6, "left_at_10": 1.6, "slope": 0.0, "curvature": 0.0, "colour": "yellow", "coverage": 0.9},
        ],
        "centre_left": 0.0,
        "width": 3.2,
        "heading_deg": 0.0,
    }
    out = ascii_bev.from_objects(objs, lane_info=lane_info, route=[[5.0, 0.0], [15.0, 0.0]])
    assert "OBJECT FOOTPRINTS (2" in out
    assert "[ 0] pedestrian" in out  # closer body gap than car
    assert "[ 1] car" in out
    assert "@" in out and "W" in out and "V" in out and "|" in out and "*" in out
    assert len(out) < 5000


def test_from_objects_uses_half_curvature_and_handles_none_yaw():
    # curvature = 2*c2 = 0.02 -> at f=20m, lateral shift is 0.5*0.02*400 = +4.0 m (NOT +8.0 m)
    lane_info = {
        "cam": "CAM_FRONT", "n_lines": 1, "centre_left": 0.0, "width": 3.5, "heading_deg": 0.0,
        "lines": [{"left0": 0.0, "left_at_10": 1.0, "slope": 0.0, "curvature": 0.02, "colour": "white", "coverage": 0.9}],
    }
    out = ascii_bev.from_objects([], lane_info=lane_info, ahead_m=24.0, back_m=0.0, left_m=10.0, right_m=10.0, fwd_step=2.0, left_step=1.0)
    row_20 = [r for r in out.splitlines() if r.startswith(" +20m |")][0]
    body = row_20.split(" | ", 1)[1]
    bar_idx = body.index("|")                                # column 0 = +10m, step 1m -> +4m is col 6 (NOT col 2)
    assert 5 <= bar_idx <= 7
    b = ascii_bev.scene_box_bounds({"fwd": 10.0, "left": 0.0, "length_m": 4.0, "width_m": 2.0, "yaw_rel_deg": None})
    assert all(abs(a - e) < 1e-6 for a, e in zip(b, (8.0, 12.0, -1.0, 1.0)))
