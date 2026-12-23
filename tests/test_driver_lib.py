"""Unit tests for CARLA driver_lib, baseline_driver, and scripted_driver.

No simulator, GPU, or network required. Tests requiring OpenCV (cv2) are skipped cleanly
only if cv2 is not installed locally, and run in full when cv2 is available.
"""

from __future__ import annotations

import base64
import io
import json
import math
import urllib.error
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from reins import baseline_driver, scripted_driver
from reins.driver_lib import camera, lanes, objects, scene, zoom

try:
    import cv2
except ImportError:
    cv2 = None  # type: ignore[assignment]

requires_cv2 = pytest.mark.skipif(cv2 is None, reason="cv2 not installed")


def _cam_spec(*, x=0.0, y=0.0, z=1.7, roll=0.0, pitch=0.0, yaw=0.0, width=800, height=450,
              fx=400.0, fy=400.0, include_full=True):
    intr: Dict[str, Any] = {
        "jpg": {"width": width // 2, "height": height // 2, "fx": fx / 2, "fy": fy / 2,
                "cx": width / 4, "cy": height / 4},
    }
    if include_full:
        intr["full_jpg"] = {"width": width, "height": height, "fx": fx, "fy": fy,
                            "cx": width / 2.0, "cy": height / 2.0}
    return {"mount": {"x": x, "y": y, "z": z, "roll": roll, "pitch": pitch, "yaw": yaw},
            "intrinsics": intr}


# --------------------------------------------------------------------------- camera.py
def test_camera_roll_orthonormal_and_roundtrip():
    cam = camera.Camera("TEST", _cam_spec(x=1.5, y=-0.2, z=2.0, roll=25.0, pitch=-10.0, yaw=30.0))
    # Rotation matrix must be proper orthonormal (R^T R = I, det = +1).
    assert np.allclose(cam.R.T @ cam.R, np.eye(3), atol=1e-12)
    assert math.isclose(float(np.linalg.det(cam.R)), 1.0, abs_tol=1e-12)
    # Roundtrip rays -> 3D point -> to_pixels.
    us = np.array([150.0, 400.0, 650.0])
    vs = np.array([120.0, 225.0, 350.0])
    zs = np.array([5.0, 12.0, 25.0])
    pts = cam.point_at_depth(us, vs, zs)
    uvz = cam.to_pixels(pts)
    assert np.allclose(uvz[:, 0], us, atol=1e-9)
    assert np.allclose(uvz[:, 1], vs, atol=1e-9)
    assert np.allclose(uvz[:, 2], zs, atol=1e-9)


def test_camera_roll_90_banked_right():
    # Banked +90 deg right (CARLA): image +x points down, image top (-y) points right (left=-1).
    cam = camera.Camera("ROLL90", _cam_spec(x=0.0, y=0.0, z=0.0, roll=90.0, pitch=0.0, yaw=0.0))
    uv = cam.to_pixel(fwd=10.0, left=-1.0, up=0.0)
    assert uv is not None
    u, v = uv
    assert math.isclose(u, 400.0, abs_tol=1e-6)
    assert v < 225.0  # point to ego's right appears in the top half of a +90 deg rolled camera


def test_camera_missing_full_jpg_clear_error():
    spec = _cam_spec(include_full=False)
    with pytest.raises(KeyError, match="full_jpg.*size='half'"):
        camera.Camera("CAM_FRONT", spec, size="full")
    cam_half = camera.Camera("CAM_FRONT", spec, size="half")
    assert cam_half.width == 400


# --------------------------------------------------------------------------- lanes.py
def test_lanes_atan_heading_and_cam_back_describe():
    paint = np.zeros((len(lanes.FWD), len(lanes.LEFT)), dtype=bool)
    yellow = np.zeros_like(paint)
    # Two parallel markings slanted at +12 deg over fwd 4..10 m (delta_left ~ 1.27 m inside the +-0.7 m band).
    angle_deg = 12.0
    slope = math.tan(math.radians(angle_deg))
    for left0 in (-1.75, 1.75):
        for i, f in enumerate(lanes.FWD):
            if f > 10.0:
                continue
            l_val = left0 + slope * f
            j = lanes.lanes_left_idx(l_val)
            if 2 <= j < len(lanes.LEFT) - 2:
                paint[i, j - 2:j + 3] = True
    m = lanes.lines_from_paint(paint, yellow, "CAM_FRONT")
    assert m["heading_deg"] is not None
    # Allow for 5 cm grid discretization on the synthetic paint raster; describe() below checks
    # atan(slope) vs raw radians directly at 30 deg (30.0 vs 33.1 deg).
    assert abs(m["heading_deg"] - angle_deg) < 0.5

    # Verify describe() uses atan(slope) and labels CAM_BACK as "at -10 m".
    m_steep = {
        "cam": "CAM_BACK",
        "n_lines": 1,
        "lines": [{"left0": 0.0, "left_at_10": 5.77, "slope": math.tan(math.radians(30.0)),
                   "colour": "white", "coverage": 0.5, "curvature": 0.0}],
        "centre_left": None,
        "width": None,
        "heading_deg": None,
    }
    desc = lanes.describe(m_steep)
    assert "at -10 m" in desc
    assert "+30.0 deg" in desc  # raw degrees(0.5774) would have been +33.1 deg


def test_lanes_degenerate_horizontal_stripe_no_crash():
    paint = np.zeros((len(lanes.FWD), len(lanes.LEFT)), dtype=bool)
    yellow = np.zeros_like(paint)
    # Single row (horizontal crosswalk bar): only 1 unique fwd value, must not crash polyfit.
    paint[10, 50:120] = True
    m = lanes.lines_from_paint(paint, yellow, "CAM_FRONT")
    assert isinstance(m["lines"], list)


def test_lane_tracker_jacobian_recentre_wrap_and_dup_step(tmp_path):
    state_file = tmp_path / "tracker.json"
    # Recover cleanly from corrupt JSON.
    state_file.write_text("{corrupt")
    t = lanes.LaneTracker(path=str(state_file))
    assert t.s == {}

    est0 = t.update({"centre_left": 0.0, "heading_deg": 0.0, "width": 3.5}, step=10, speed_mps=10.0, yaw_deg=0.0)
    assert est0["status"] == "initialised"
    std0 = est0["std_m"]

    # Duplicate step must NOT double-fuse or shrink covariance.
    P_before = np.array(t.s["P"]).copy()
    est_dup = t.update({"centre_left": 0.0, "heading_deg": 0.0, "width": 3.5}, step=10, speed_mps=10.0, yaw_deg=0.0)
    assert "duplicate" in est_dup["status"]
    assert np.allclose(np.array(t.s["P"]), P_before)

    # Coast without measurement (5 m): F @ P @ F.T must populate off-diagonal P[0, 1] and grow std_m.
    est_coast = t.update({"centre_left": None, "heading_deg": None}, step=20, speed_mps=10.0, yaw_deg=0.0)
    P_coast = np.array(t.s["P"])
    assert P_coast[0, 1] > 0.0
    assert est_coast["std_m"] > std0

    # Two disagreeing frames in a row (within 12 m coast limit) re-centre, reset since_m to 0.0, and update width.
    est_rej = t.update({"centre_left": 3.4, "heading_deg": 0.0, "width": 3.2}, step=25, speed_mps=10.0, yaw_deg=0.0)
    assert "outlier" in est_rej["status"]
    assert t.s["since_m"] > 0.0
    est_lc = t.update({"centre_left": 3.5, "heading_deg": 0.0, "width": 3.2}, step=30, speed_mps=10.0, yaw_deg=0.0)
    assert "lane change" in est_lc["status"] or "re-initialised" in est_lc["status"]
    assert t.s["since_m"] == 0.0
    assert math.isclose(t.s["width"], 3.2, abs_tol=1e-6)

    # Large yaw delta must wrap/clamp x[1] away from +-pi/2 so tan(x[1]) never explodes.
    est_turn = t.update({"centre_left": None, "heading_deg": None}, step=40, speed_mps=5.0, yaw_deg=90.0)
    assert abs(t.s["x"][1]) <= lanes.MAX_HEADING_RAD
    assert math.isfinite(est_turn["centre_left"])
    assert all(math.isfinite(v) for v in t.centre_left_at([5.0, 10.0]))


@requires_cv2
def test_lanes_paint_white_requires_near_road():
    # Road patch right in front of car (fwd 4-6 m, |left| < 1 m) is dark asphalt (BGR 60,60,60).
    # Far off-road verge (left > 5 m) is bright green grass (BGR 40,180,40) with a bright white fence stripe.
    bev = np.full((len(lanes.FWD), len(lanes.LEFT), 3), (40, 180, 40), dtype=np.uint8)
    valid = np.ones((len(lanes.FWD), len(lanes.LEFT)), dtype=bool)
    l_lo, l_hi = lanes.lanes_left_idx(-2.0), lanes.lanes_left_idx(2.0)
    bev[:, l_lo:l_hi] = (60, 60, 60)  # road
    # Bright white stripe far off-road on the verge (left ~ +6 m)
    off_j = lanes.lanes_left_idx(6.0)
    bev[:, off_j:off_j + 2] = (255, 255, 255)
    paint, _ = lanes._paint(bev, valid)
    assert not paint[:, off_j:off_j + 2].any()


# --------------------------------------------------------------------------- objects.py
def test_objects_is_ego_preserves_pedestrians_and_cones_and_drops_bonnet():
    near_bumper = {"near_fwd": 2.65, "near_left": 0.0, "fwd_min": 2.6, "fwd_max": 2.8}
    beside_door = {"near_fwd": 1.0, "near_left": 1.1, "fwd_min": 0.8, "fwd_max": 1.2}
    ego_bonnet = {"near_fwd": 1.8, "near_left": 0.0, "fwd_min": 1.2, "fwd_max": 2.4}

    # Pedestrians and cones are NEVER dropped as ego.
    assert objects._is_ego(near_bumper, "pedestrian") is False
    assert objects._is_ego(near_bumper, "traffic cone") is False
    assert objects._is_ego(beside_door, "pedestrian") is False
    assert objects._is_ego(ego_bonnet, "pedestrian") is False
    # Adjacent car outside tighter ego margins is preserved.
    assert objects._is_ego(beside_door, "car") is False
    # Ego's own bonnet (labeled car, inside ego bounds) is dropped.
    assert objects._is_ego(ego_bonnet, "car") is True


def test_objects_default_cams_and_scan_camera_json_serializable(tmp_path, monkeypatch):
    # TFV6 (--config bev) frame dir: has CAM_FRONT, CAM_BACK, TFV6_1..6, no CAM_FRONT_LEFT/RIGHT.
    bev_dir = tmp_path / "bev_frame"
    bev_dir.mkdir()
    for name in ("CAM_FRONT", "CAM_BACK", "TFV6_1", "TFV6_2", "TFV6_3", "TFV6_4", "TFV6_5", "TFV6_6"):
        (bev_dir / f"{name}_full.jpg").write_bytes(b"")
    assert objects._default_cams(str(bev_dir)) == ["CAM_FRONT", "TFV6_1", "TFV6_3", "CAM_BACK"]

    # Standard 4-cam frame dir.
    std_dir = tmp_path / "std_frame"
    std_dir.mkdir()
    for name in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK"):
        (std_dir / f"{name}_full.jpg").write_bytes(b"")
    assert objects._default_cams(str(std_dir)) == ["CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT", "CAM_BACK"]

    # Empty frame dir with no *_full.jpg raises FileNotFoundError on default scan().
    empty_dir = tmp_path / "empty_frame"
    empty_dir.mkdir()
    with pytest.raises(FileNotFoundError, match="_full.jpg"):
        objects.scan(str(empty_dir))

    # scan_camera() must strip internal numpy 'centre' so output is JSON-serializable.
    (tmp_path / "cameras.json").write_text(json.dumps({"cameras": {"CAM_FRONT": _cam_spec()}}))

    class FakeClient:
        def segment(self, path, prompts):
            lab = np.zeros((450, 800), dtype=np.int32)
            # Object below horizon (v=300..360, u=360..440)
            lab[300:360, 360:440] = 1
            return lab, [{"id": 1, "label": "pedestrian", "score": 0.9, "bbox": [360, 300, 440, 360]}]

        def depth(self, path, f_px):
            return np.full((450, 800), 10.0, dtype=np.float32)

    monkeypatch.setattr(objects, "_client", lambda: FakeClient())
    res = objects.scan_camera(str(std_dir), "CAM_FRONT")
    assert len(res) == 1
    assert "centre" not in res[0]
    json.dumps(res)  # must not raise TypeError


# --------------------------------------------------------------------------- scene.py
def test_scene_cell_floor_and_is_road_bounds():
    # Just below MIN_FWD (-32.0) and just above MAX_LEFT (+40.0): must floor to -1, NOT truncate to 0.
    r, c = scene._cell(-32.1, 40.1)
    assert int(r) == -1 and int(c) == -1

    lab = np.ones((320, 384), dtype=np.uint8)  # all road
    s = {"labels": lab, "classes": ["bg", "road"]}
    assert scene.is_road(s, 0.0, 0.0) is True
    assert scene.is_road(s, -32.1, 0.0) is False
    assert scene.is_road(s, 0.0, 40.1) is False
    assert scene.is_road({"labels": None, "classes": []}, 0.0, 0.0) is False


def test_scene_read_handles_bev_none(tmp_path, monkeypatch):
    monkeypatch.setattr(scene, "_post", lambda fd, sm: {"ok": True, "boxes": [], "bev": None})
    out = scene.read(str(tmp_path))
    assert out["labels"] is None and out["lights"] == [] and out["lanes"]["n_lines"] == 0


def test_scene_post_handles_non_json_http_error(tmp_path, monkeypatch):
    # Non-JSON HTTP error body from _post raises RuntimeError, not JSONDecodeError.
    (tmp_path / "TFV6_rgb.jpg").write_bytes(b"fake")
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "127.0.0.1:1")

    class FakeOpener:
        def open(self, req, timeout=120):
            raise urllib.error.HTTPError(
                req.full_url, 502, "Bad Gateway", hdrs=None, fp=io.BytesIO(b"<html>502 Bad Gateway</html>")
            )

    monkeypatch.setattr(scene.urllib.request, "build_opener", lambda *a, **k: FakeOpener())
    with pytest.raises(RuntimeError, match="HTTP 502"):
        scene._post(str(tmp_path), 0.3)


@requires_cv2
def test_scene_read_multi_cluster_traffic_lights_and_render_crop_guard(tmp_path, monkeypatch):
    # BEV grid: rows=320 (left +40..-40), cols=384 (fwd -32..+64), 4 px/m.
    lab = np.zeros((320, 384), dtype=np.uint8)
    classes = ["bg", "road", "lane_markers", "traffic_red_normal"]
    red_id = 3

    # 1) Single-cell noise blip very close at (fwd=1, left=30) -> should be filtered out.
    rn, cn = scene._cell(1.0, 30.0)
    lab[int(rn), int(cn)] = red_id

    # 2) Cross-street red light cluster at (fwd=12, left=-12) (2x3 cells).
    rc, cc = scene._cell(12.0, -12.0)
    lab[int(rc):int(rc) + 3, int(cc):int(cc) + 2] = red_id

    # 3) Ego-lane red light cluster at (fwd=20, left=0) (4x2 cells).
    re, ce = scene._cell(20.0, 0.0)
    lab[int(re) - 2:int(re) + 2, int(ce):int(ce) + 2] = red_id

    # 4) Behind-ego red light cluster at (fwd=-10, left=0) -> must be ignored.
    rb, cb = scene._cell(-10.0, 0.0)
    lab[int(rb):int(rb) + 3, int(cb):int(cb) + 3] = red_id

    buf = io.BytesIO()
    np.save(buf, lab)
    b64 = base64.b64encode(buf.getvalue()).decode()
    monkeypatch.setattr(
        scene, "_post",
        lambda fd, sm: {"ok": True, "boxes": [], "bev": {"labels_npy_b64": b64, "classes": classes}},
    )
    s = scene.read(str(tmp_path))
    assert len(s["lights"]) == 2
    assert any(abs(lt["fwd"] - 12.0) <= 0.5 and abs(lt["left"] - (-12.0)) <= 1.0 for lt in s["lights"])
    assert any(abs(lt["fwd"] - 20.0) <= 0.5 and abs(lt["left"] - 0.0) <= 1.0 for lt in s["lights"])
    assert all(lt["cells"] in (6, 8) for lt in s["lights"])

    # Empty render crop bounds must raise ValueError cleanly instead of cv2.error.
    with pytest.raises(ValueError, match="empty render crop"):
        scene.render(s, out=str(tmp_path / "bev.png"), back_m=-50.0, ahead_m=-60.0, side_m=10.0)


# --------------------------------------------------------------------------- zoom.py
def test_zoom_around_side_camera_does_not_collapse(tmp_path, monkeypatch):
    # 90 deg left-facing camera (CARLA yaw = -90 deg).
    frame = tmp_path / "f"
    frame.mkdir()
    (tmp_path / "cameras.json").write_text(json.dumps({
        "cameras": {"CAM_LEFT": _cam_spec(x=0.0, y=0.0, z=1.5, yaw=-90.0)},
    }))
    captured = {}

    def fake_crop(frame_dir, cam, box, **kw):
        captured["box"] = box
        return str(tmp_path / "out.png")

    monkeypatch.setattr(zoom, "crop", fake_crop)
    res = zoom.around(str(frame), "CAM_LEFT", fwd=0.0, left=15.0, size_m=6.0, height_m=3.0)
    assert res is not None
    x0, y0, x1, y1 = captured["box"]
    # With all 8 corners projected, 6 m along fwd at 15 m distance subtends ~160 px (not a 1 px slit).
    assert (x1 - x0) > 100.0
    assert (y1 - y0) > 50.0


@requires_cv2
def test_zoom_crop_missing_empty_and_brighten(tmp_path):
    with pytest.raises(FileNotFoundError):
        zoom.crop(str(tmp_path), "CAM_MISSING", (0, 0, 10, 10))

    img = np.full((100, 200, 3), 80, dtype=np.uint8)
    cv2.imwrite(str(tmp_path / "CAM_FRONT_full.jpg"), img)
    # Inverted / empty crop returns None instead of raising cv2.error.
    assert zoom.crop(str(tmp_path), "CAM_FRONT", (50, 50, 20, 20)) is None
    assert zoom.crop(str(tmp_path), "CAM_FRONT", (300, 300, 400, 400)) is None
    # brighten <= 1.0 must not crash (e.g. negative brighten should not call CLAHE with negative clipLimit).
    out = zoom.crop(str(tmp_path), "CAM_FRONT", (10, 10, 50, 50), scale=2.0, brighten=-1.0,
                    out=str(tmp_path / "z.png"))
    assert out is not None and Path(out).is_file()


# --------------------------------------------------------------------------- baseline_driver.py
def test_baseline_driver_continues_on_short_nav_and_handles_none_step():
    class FakeProbe:
        def __init__(self):
            self.calls: List[tuple] = []
            self.step = 0

        def call(self, cmd, **kw):
            self.calls.append((cmd, kw))
            if cmd == "status":
                return {"ok": True}
            if cmd == "percept":
                # Emit 0 points, 1 point, and >=2 points across 10 commands before route_end.
                if self.step == 0:
                    nav = []
                elif self.step == 1:
                    nav = [[8.0, 1.0]]
                else:
                    nav = [[5.0, 0.0], [10.0, 0.0]]
                return {"ok": True, "observe": {"nav": {"route_points_ego": nav}}}
            if cmd == "apply_plan":
                self.step += 1
                assert len(kw["waypoints"]) >= 2
                reason = "route_end" if self.step == 10 else "ticks"
                return {
                    "ok": True,
                    "result": {"reason": reason},
                    "status": {"step": None, "speed_mps": 5.0, "route": {"progress_pct": 100}},
                }
            raise AssertionError(cmd)

    probe = FakeProbe()
    rc = baseline_driver.run_driver(probe, ticks=20, speed=5.0)
    assert rc == 0
    apply_calls = [kw for cmd, kw in probe.calls if cmd == "apply_plan"]
    assert len(apply_calls) == 10
    assert apply_calls[0]["waypoints"] == [[2.0, 0.0], [5.0, 0.0]]
    assert apply_calls[1]["waypoints"] == [[4.0, 0.5], [8.0, 1.0]]


def test_baseline_driver_checks_percept_ok():
    class FailingProbe:
        def call(self, cmd, **kw):
            if cmd == "status":
                return {"ok": True}
            return {"ok": False, "error": "disconnected"}

    assert baseline_driver.run_driver(FailingProbe()) == 1


# --------------------------------------------------------------------------- scripted_driver.py
def test_scripted_driver_base_path_90deg_turn_and_uturn():
    drv = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    # 90-degree left turn where two consecutive route points share fwd=10.0 (previously exploded to +-10,000 m).
    nav_90 = {"route_points_ego": [[10.0, 0.0], [10.0, 5.0], [10.0, 10.0], [10.0, 20.0]]}
    fs, ls, _ = drv.base_path(nav_90, {})
    assert all(abs(l) <= 25.0 for l in ls)
    assert all(math.isfinite(f) and math.isfinite(l) for f, l in zip(fs, ls))

    # U-turn where fwd goes up then back down: polyline order must be preserved, not scrambled by fwd sort.
    nav_u = {"route_points_ego": [[5.0, 0.0], [10.0, 2.0], [10.0, 7.0], [5.0, 9.0], [0.0, 9.0]]}
    fs_u, ls_u, _ = drv.base_path(nav_u, {})
    # Left should increase monotonically along the U-turn (never jumping between 0 and 9 due to sorting).
    assert ls_u[0] < ls_u[3] <= ls_u[-1]


def test_scripted_driver_apply_plan_refusal_and_zero_ticks(tmp_path):
    log_path = tmp_path / "drv.jsonl"

    class RefusingProbe:
        def __init__(self):
            self.percept_calls = 0

        def call(self, cmd, **kw):
            if cmd == "status":
                return {"ok": True}
            if cmd == "percept":
                self.percept_calls += 1
                return {
                    "ok": True,
                    "status": {"sim_time": 1.0, "speed_mps": 5.0, "step": 1},
                    "observe": {"nav": {"route_points_ego": [[5.0, 0.0], [10.0, 0.0]]}},
                    "frames_dir": "",
                }
            if cmd == "apply_plan":
                return {"ok": False, "error": "bad plan"}
            raise AssertionError(cmd)

    probe = RefusingProbe()
    drv = scripted_driver.ScriptedDriver(probe, str(log_path))
    drv.look = lambda fd: {"objects": [], "lanes": {}, "lights": [], "labels": None}  # type: ignore[method-assign]
    rc = drv.run()
    assert rc == 1
    assert probe.percept_calls == 1  # must NOT call percept again to overwrite ok=False
    assert drv.odo == 0.0
    assert drv.log is None  # closed in finally


def test_scripted_driver_stuck_creep_preserves_red_light():
    drv = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    drv.t = 60.0
    drv.stopped_since = 0.0  # stuck for 60 s > STUCK_CREEP_S (45 s)
    # Red light 10 m ahead in ego lane + crossing vehicle triggering Q4 conflict.
    s = {
        "objects": [{
            "class": "vehicle", "fwd": 8.0, "left": -4.0, "near_fwd": 7.0, "near_left": -3.0,
            "yaw_rel_deg": 90.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 4.0,
        }],
        "lanes": {},
        "lights": [{"state": "red", "fwd": 10.0, "left": 0.0, "cells": 8}],
        "labels": None,
    }
    drv.look = lambda fd: s  # type: ignore[method-assign]
    rep = {
        "status": {"sim_time": 60.0, "speed_mps": 0.0, "step": 1200},
        "observe": {"nav": {"route_points_ego": [[5.0, 0.0], [15.0, 0.0], [30.0, 0.0]]}},
        "frames_dir": "",
    }
    d = drv.decide(rep)
    assert d["q"]["Q3"] == "y"
    assert d["target_speed"] == 0.0  # red light stop_at must NOT be wiped by stuck-creep!


def test_scripted_driver_decide_again_reuses_scene_and_stop_sign_wait():
    drv = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    drv._last_ticks = 10  # 0.5 s
    look_calls = 0
    s = {
        "objects": [
            {"class": "stop_sign", "fwd": 3.0, "left": -2.0, "near_fwd": 2.8, "near_left": -2.0,
             "yaw_rel_deg": 0.0, "length_m": 0.5, "width_m": 0.5, "speed_mps": 0.0},
            {"class": "parking", "fwd": 15.0, "left": 0.0, "near_fwd": 12.5, "near_left": 0.0,
             "yaw_rel_deg": 0.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0},
        ],
        "lanes": {},
        "lights": [],
        "labels": None,
    }

    def fake_look(fd):
        nonlocal look_calls
        look_calls += 1
        return s

    drv.look = fake_look  # type: ignore[method-assign]
    rep = {
        "status": {"sim_time": 10.0, "speed_mps": 0.0, "step": 200},
        "observe": {"nav": {"route_points_ego": [[5.0, 0.0], [15.0, 0.0], [30.0, 0.0]]}},
        "frames_dir": "",
    }
    drv.decide(rep)
    # Triggering a pass invokes decide_again; look() must run only ONCE and stop_sign_wait must advance only ONCE.
    assert look_calls == 1
    assert math.isclose(drv.stop_sign_wait, 0.5, abs_tol=1e-9)


def test_scripted_driver_first_conflict_uses_oriented_extents():
    drv = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    fs = [2.5, 5.0, 10.0, 20.0]
    ls = [0.0, 0.0, 0.0, 0.0]
    # 10 m bus oriented perpendicular (yaw_rel_deg = -90 deg), crossing slowly (1 m/s toward right)
    # from (fwd=10, left=7.0). At t=2.0 s ego is at fwd=10 and bus centre is at left=5.0:
    # oriented lateral half-extent is 5.0 m (BODY_HALF_W+5.0+0.6 = 6.52 m > 5.0 m -> CONFLICT!).
    # Unoriented code used width_m/2 = 1.25 m (0.92+1.25+0.6 = 2.77 m < 5.0 m -> missed the T-bone!).
    bus = {
        "class": "vehicle", "fwd": 10.0, "left": 7.0, "near_fwd": 9.0, "near_left": 2.0,
        "yaw_rel_deg": -90.0, "length_m": 10.0, "width_m": 2.5, "speed_mps": 1.0,
    }
    conflict = drv.first_conflict([bus], fs, ls, v_plan=5.0, lead=None)
    assert conflict is not None
    assert conflict[0] is bus


def test_scripted_driver_stuck_creep_preserves_prior_stops():
    rep = {
        "status": {"sim_time": 60.0, "speed_mps": 0.0, "step": 1200},
        "observe": {"nav": {"route_points_ego": [[5.0, 0.0], [15.0, 0.0], [30.0, 0.0]]}},
        "frames_dir": "",
    }
    crosser = {
        "class": "vehicle", "fwd": 8.0, "left": -4.0, "near_fwd": 7.0, "near_left": -3.0,
        "yaw_rel_deg": 90.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 4.0,
    }

    # 1) Moving walker in path + crossing vehicle while stuck > 45 s: must NOT creep into walker.
    drv_w = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    drv_w.t, drv_w.stopped_since = 60.0, 0.0
    walker = {
        "class": "walker", "fwd": 6.0, "left": 0.0, "near_fwd": 5.5, "near_left": 0.0,
        "yaw_rel_deg": 0.0, "length_m": 0.6, "width_m": 0.6, "speed_mps": 1.0,
    }
    drv_w.look = lambda fd: {"objects": [walker, crosser], "lanes": {}, "lights": [], "labels": None}  # type: ignore[method-assign]
    d_w = drv_w.decide(rep)
    assert d_w["q"]["Q3"] == "n"
    assert d_w["target_speed"] == 0.0

    # 2) Unpassable blocker + crossing vehicle while stuck > 45 s: must NOT creep into blocker.
    drv_b = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    drv_b.t, drv_b.stopped_since = 60.0, 0.0
    blocker = {
        "class": "parking", "fwd": 6.0, "left": 0.0, "near_fwd": 4.5, "near_left": 0.0,
        "yaw_rel_deg": 0.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0,
    }
    side_l = {
        "class": "vehicle", "fwd": 6.0, "left": 3.5, "near_fwd": 4.5, "near_left": 2.5,
        "yaw_rel_deg": 0.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0,
    }
    side_r = {
        "class": "vehicle", "fwd": 6.0, "left": -3.5, "near_fwd": 4.5, "near_left": -2.5,
        "yaw_rel_deg": 0.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0,
    }
    drv_b.look = lambda fd: {"objects": [blocker, side_l, side_r, crosser], "lanes": {}, "lights": [], "labels": None}  # type: ignore[method-assign]
    d_b = drv_b.decide(rep)
    assert d_b["q"]["Q3"] == "n"
    assert d_b["target_speed"] == 0.0

    # 3) Pure Q4 crossing conflict with no prior stop while stuck > 45 s: still allowed to creep.
    drv_c = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    drv_c.t, drv_c.stopped_since = 60.0, 0.0
    drv_c.look = lambda fd: {"objects": [crosser], "lanes": {}, "lights": [], "labels": None}  # type: ignore[method-assign]
    d_c = drv_c.decide(rep)
    assert d_c["q"]["Q4"] == "y"
    assert d_c["target_speed"] == 2.0


def test_scripted_driver_decide_again_does_not_double_step_lat_target():
    drv = scripted_driver.ScriptedDriver(probe=None, log_path=None)  # type: ignore[arg-type]
    drv.lat_target = 0.0
    drv.lat_pending = None
    # Single-frame lateral outlier (+0.8 m > 0.3 m) alongside a passable blocker that triggers decide_again().
    s = {
        "objects": [
            {"class": "parking", "fwd": 15.0, "left": 0.0, "near_fwd": 12.5, "near_left": 0.0,
             "yaw_rel_deg": 0.0, "length_m": 4.5, "width_m": 2.0, "speed_mps": 0.0},
        ],
        "lanes": {"centre_left": 0.8, "width": 3.5},
        "lights": [],
        "labels": None,
    }
    drv.look = lambda fd: s  # type: ignore[method-assign]
    rep = {
        "status": {"sim_time": 10.0, "speed_mps": 5.0, "step": 200},
        "observe": {"nav": {"route_points_ego": [[5.0, 0.0], [15.0, 0.0], [30.0, 0.0]]}},
        "frames_dir": "",
    }
    drv.decide(rep)
    assert drv.pass_state is not None  # confirms decide_again() ran
    assert drv.lat_target == 0.0       # must NOT self-confirm the single-frame outlier in one tick
    assert drv.lat_pending == 0.8
