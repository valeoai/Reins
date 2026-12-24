"""Map-first sessions: the text map (map_lib/textmap.py) and the daemon's builder (map_builder.py)."""
import base64
import io
import json
import math
import re
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest
import yaml

from reins import map_builder
from reins.driver_lib import scene
from reins.map_lib import textmap

REPO = Path(__file__).resolve().parents[1]
CLASSES = ["unlabeled", "road", "lane_markers", "stop_signs", "vehicle", "walker", "obstacle", "parking_vehicle",
           "special_vehicle", "biker", "traffic_green", "traffic_red_normal", "traffic_red_not_normal"]
EGO = {"front_m": 2.44, "rear_m": 2.45, "half_width_m": 0.92}


def labels(lines=(-1.75, 1.75, 5.25), road=(-2.0, 5.5)):
    """A straight two-lane road: your lane, and one lane to your left."""
    lab = np.zeros((320, 384), np.int8)
    rr, _ = scene._cell(np.zeros(2), np.array([road[1], road[0]]))
    lab[rr[0]:rr[1]] = CLASSES.index("road")
    for x in lines:
        r, _ = scene._cell(0.0, x)
        lab[int(r)] = CLASSES.index("lane_markers")
    return lab


def box(cls, fwd, left, length=4.6, width=2.0, yaw=0.0, speed=0.0, score=0.9):
    return {"class": cls, "fwd": fwd, "left": left, "length_m": length, "width_m": width, "yaw_rel_deg": yaw,
            "speed_mps": speed, "braking": False, "score": score}


class FakeService:
    """The perception service's HTTP protocol: /scene (TransFuser), /segment (SAM 3), /depth."""

    def __init__(self, boxes, lab=None, masks=()):
        self.boxes, self.lab, self.masks, self.fail, self.calls = boxes, labels() if lab is None else lab, masks, set(), []
        self.bodies = []                                   # the request bodies, in order, beside their paths in calls
        outer = self

        def npy(a):
            buf = io.BytesIO()
            np.save(buf, a)
            return base64.b64encode(buf.getvalue()).decode()

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.calls.append(self.path)
                outer.bodies.append(body)
                if self.path in outer.fail:
                    out = {"ok": False, "error": "out of memory"}
                elif self.path == "/scene":
                    out = {"ok": True, "boxes": [dict(b) for b in (outer.boxes() if callable(outer.boxes) else outer.boxes)],
                           "bev": {"classes": CLASSES, "labels_npy_b64": npy(outer.lab)}}
                else:
                    import cv2
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(body["image_b64"]), np.uint8), 1)
                    h, w = img.shape[:2]
                    if self.path == "/depth":
                        out = {"ok": True, "depth_npy_b64": npy(np.full((h, w), 12.0, np.float16))}
                    else:
                        seg, segs = np.zeros((h, w), np.int16), []
                        for i, (label, x0, y0, x1, y1) in enumerate(outer.masks, 1):
                            if label in body["prompts"]:
                                seg[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = i
                                segs.append({"id": i, "label": label, "score": 0.8, "area": 1, "bbox": [0, 0, 1, 1]})
                        out = {"ok": True, "labels_npy_b64": npy(seg), "segments": segs}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.addr = f"127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")        # restored afterwards: the builder sets it
    made = []

    def make(*a, **k):
        made.append(FakeService(*a, **k))
        return made[-1]
    yield make
    for s in made:
        s.srv.shutdown()


def frame(tmp_path, cams=("CAM_FRONT",)):
    import cv2
    d = tmp_path / "frames" / "frame_00040"
    d.mkdir(parents=True)
    f = 512 / np.tan(np.radians(55.0))
    spec = {c: {"mount": {"x": -1.5, "y": 0.0, "z": 2.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "intrinsics": {
        "full_jpg": {"fx": f, "fy": f, "cx": 512.0, "cy": 256.0, "width": 1024, "height": 512}}} for c in cams}
    for c in cams:
        cv2.imwrite(str(d / f"{c}_full.jpg"), np.full((512, 1024, 3), 90, np.uint8))
    cv2.imwrite(str(d / "TFV6_rgb.jpg"), np.zeros((8, 8, 3), np.uint8))
    (d.parent / "cameras.json").write_text(json.dumps({"cameras": spec}))
    return d


# The LiDAR check's thresholds as configured (config.yaml says why); lidar_refine is the builder's argument.
LIDAR_CFG = {k: v for k, v in yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"].items()
             if k.startswith("lidar_") and k != "lidar_refine"}


def builder(tmp_path, addr, sources=("tfv6",), fmt="lanes", tracks=0, lidar=False):
    return map_builder.MapBuilder({"perception_addr": addr, "sources": list(sources), "format": fmt, "keep_m": 60.0,
                                   "sam3_prompts": ["car", "pedestrian", "traffic cone"], "sam3_cams": ["CAM_FRONT"],
                                   "stop_zones": True, "stop_done_m": 2.5, "stop_aim_m": 1.5, "stop_stand_s": 0.5, "track_every_ticks": tracks,
                                   "lidar_refine": lidar, **LIDAR_CFG},
                                  EGO, tmp_path / "maps")


NAV = {"route_points_ego": [[5.0, 0.0], [10.0, 0.0], [20.0, 0.0], [40.0, 0.0]], "next_command": None}


# ------------------------------------------------------------------------------ geometry
def test_gap_is_between_bodies():
    ahead = {"fwd": 12.44, "left": 0.0, "length_m": 4.0, "width_m": 2.0, "yaw_rel_deg": 0.0}
    assert textmap.gap(ahead) == pytest.approx(8.0, abs=0.01)
    beside = {**ahead, "fwd": 0.0, "left": 2.92}
    assert textmap.gap(beside) == pytest.approx(1.0, abs=0.01)
    assert textmap.gap({**ahead, "fwd": 2.0}) == 0.0
    # a box turned by 45 deg reaches you with a corner, not with its bounding rectangle's edge
    turned = {**ahead, "fwd": 6.0, "left": 4.0, "yaw_rel_deg": 45.0}
    f0, f1, l0, l1 = textmap.spans(turned)
    assert textmap.gap(turned) > np.hypot(max(0, f0 - 2.44), max(0, l0 - 0.92)) + 0.2


def test_along_agrees_with_a_dense_sweep():
    objs = [{"id": "V1", "cls": "vehicle", "fwd": 15.0, "left": 2.4, "length_m": 4.6, "width_m": 2.0, "yaw_rel_deg": 10.0},
            {"id": "S1", "cls": "stop_sign", "fwd": 10.0, "left": 0.0, "length_m": 1.0, "width_m": 1.0, "yaw_rel_deg": 0.0}]
    m = textmap.TextMap({"step": 1, "objects": objs, "ego": EGO})
    assert m.along([[5, 0], [25, 0]]) == [(pytest.approx(0.1, abs=0.15), "V1")]      # a stop sign is not a body
    assert m.along([[5, 1.0], [10, 2.4], [25, 2.4]])[0][0] == 0.0


# ------------------------------------------------------------------------------ the builder
def test_builder_tfv6(tmp_path, service):
    s = service([box("vehicle", 20.0, 0.1, speed=3.0), box("vehicle", 12.0, 3.5, yaw=180.0, speed=6.0),
                 box("walker", 9.0, -4.0, 0.6, 0.6), box("vehicle", 80.0, 0.0)])
    b = builder(tmp_path, s.addr)
    d = frame(tmp_path)
    rows = b.build(d, 40, 4.0, NAV)
    text = "\n".join(rows)
    assert rows[0].startswith("MAP step=40 DRAFT")
    assert "you are in lane 1 of 2" in text and "you are centred in it" in text
    data = json.loads((d / "map.json").read_text())                  # plain JSON: no numpy scalars left in it
    ids = {o["id"]: o for o in data["objects"]}
    assert set(ids) == {"V1", "V2", "W1"}                            # 80 m away: beyond keep_m
    assert ids["V1"]["left"] == 3.5                                  # V1 is the smaller gap, not the list order
    lanes = [r for r in rows if "YOUR LANE" in r or "left lane 1 (" in r]
    assert "V1 9.7..14.3" in lanes[0] and "oncoming" in lanes[0]
    assert re.search(r"YOUR LANE .*clear -25\.\.18 \| V2 17\.7\.\.22\.3 \| clear 22\.\.45", lanes[1])
    assert "in none of these (verge, side road, or a lane the map missed): W1" in text
    assert "NOT CROSS-CHECKED: only TransFuser" in text
    log = json.loads((tmp_path / "maps" / "builds.jsonl").read_text())
    assert log["ok"] is True and log["step"] == 40


@pytest.mark.parametrize("fmt,needle", [("cuts", "CUTS"), ("ascii", "GRID"), ("lanes+cuts", "LANES")])
def test_formats_show_the_same_objects(tmp_path, service, fmt, needle):
    s = service([box("vehicle", 20.0, 0.1), box("vehicle", 12.0, 3.5, yaw=180.0)])
    rows = builder(tmp_path, s.addr, fmt=fmt).build(frame(tmp_path), 40, 4.0, NAV)
    body = "\n".join(rows[next(i for i, r in enumerate(rows) if r.startswith(needle)):])
    assert "V1" in body and "V2" in body
    if fmt == "ascii":
        grid = [r for r in rows if re.match(r"\s+[-+]\d+\.\d ", r)]
        assert len({len(r) for r in grid}) == 1                      # aligned
        at20 = next(r for r in grid if r.strip().startswith("+20.0"))
        assert at20.split()[1:][10] == "V2"                          # column left=0


def test_builder_fuses_and_doubts(tmp_path, service):
    # SAM 3 sees a car where TransFuser has one (bottom edge ~ 12 m ahead), and a cone TransFuser missed
    cam_h, fy, cy = 2.0, 512 / np.tan(np.radians(55)), 256
    row = lambda fwd: (cy + fy * cam_h / (fwd + 1.5)) / 512
    s = service([box("vehicle", 14.5, 0.0), box("vehicle", 25.0, 3.5)],
                masks=[("car", 0.45, 0.4, 0.55, row(12.2)), ("traffic cone", 0.62, 0.5, 0.64, row(8.0))])
    d = frame(tmp_path)
    rows = builder(tmp_path, s.addr, ("tfv6", "sam3")).build(d, 40, 4.0, NAV)
    by = {o["id"]: o["by"] for o in json.loads((d / "map.json").read_text())["objects"]}
    assert by == {"X1": "SAM3", "V1": "both", "V2": "TransFuser"}
    doubts = "\n".join(rows[rows.index("DOUBTS (check these on the cameras first):"):])
    assert "X1: only SAM 3 reports it, on CAM_FRONT" in doubts and "V2: only TransFuser reports it" in doubts
    assert "V1:" not in doubts and "NOT CROSS-CHECKED" not in doubts


def test_a_failed_model_is_said_and_never_breaks_the_look(tmp_path, service):
    s = service([box("vehicle", 20.0, 0.1)])
    s.fail = {"/scene", "/segment"}
    d = frame(tmp_path)
    rows = builder(tmp_path, s.addr, ("tfv6", "sam3")).build(d, 40, 4.0, NAV)
    assert rows[0].startswith("MAP step=40 DRAFT")
    assert any(r.startswith("!! TransFuser failed") for r in rows) and any(r.startswith("!! SAM 3") for r in rows)
    assert s.calls.count("/scene") == 2 and s.calls.count("/segment") == 2    # each tried twice, on THIS service
    assert json.loads((tmp_path / "maps" / "builds.jsonl").read_text())["ok"] is False
    assert textmap.load(str(d)).data["step"] == 40                   # still a map the driver can fill in


def test_the_lidar_goes_with_the_transfuser_call_and_only_there(tmp_path, service):
    """A LiDAR session's look and burst carry the ring's payload in the /scene body, in memory; the cloud is kept for
    the map; without LiDAR the body is what it always was."""
    from reins.lidar import LidarLook
    s = service([box("vehicle", 20.0, 0.1)])
    b = builder(tmp_path, s.addr, tracks=10)                         # with tracking, so that it bursts
    d = frame(tmp_path)
    b.build(d, 40, 4.0, NAV)
    assert set(s.bodies[-1]) == {"image_b64", "score_min"} and b.lidar_cloud is None
    cloud = np.array([[5.0, 1.0, 0.5]], np.float32)
    look = LidarLook(41, {"key": "k", "lidar_ticks": 5, "radar_ticks": 10, "ticks": []}, cloud)
    b.build(d, 41, 4.0, NAV, lidar=look)
    assert s.bodies[-1]["lidar"] == look.payload and b.lidar_step == 41 and b.lidar_cloud is cloud
    b.burst(b"jpeg", 42, 2.1, lidar=look._replace(step=42))
    b.collect()
    assert s.bodies[-1]["lidar"] == look.payload and b.lidar_step == 42
    b.burst(b"jpeg", 43, 2.15)
    b.collect()
    assert "lidar" not in s.bodies[-1] and b.lidar_cloud is None
    assert not [f for f in tmp_path.rglob("*") if "lidar" in f.name or "radar" in f.name]
    assert "lidar" not in (d / "map.json").read_text()


# ------------------------------------------------------------------------------ the LiDAR check (MAP_LIDAR=1)
def look(step, *things, slope=0.0):
    """The LiDAR of a look: a ray-cast tick of the scene (things: fwd, left, length, width, height)."""
    from reins.lidar import LidarLook
    from test_lidar import scan
    return LidarLook(step, {"key": "k", "lidar_ticks": 5, "radar_ticks": 10, "ticks": []}, scan(things, slope=slope))


def lidar_rows(tmp_path):
    return [json.loads(r) for r in (tmp_path / "maps" / "lidar.jsonl").read_text().splitlines()]


def test_lidar_confirms_takes_off_and_keeps_boxes(tmp_path, service):
    """A car the LiDAR sees says so; a box empty in clear view is taken off (and the map says so); an empty box behind
    another car, or beyond 40 m, stays as it was."""
    s = service([box("vehicle", 15.0, 0.0), box("vehicle", 25.0, 4.5), box("vehicle", 30.0, 0.0), box("vehicle", 50.0, 0.0)])
    d = frame(tmp_path)
    rows = builder(tmp_path, s.addr, lidar=True).build(d, 40, 4.0, NAV, lidar=look(40, (15.0, 0.0, 4.6, 2.0, 1.5)))
    objs = {o["id"]: o for o in json.loads((d / "map.json").read_text())["objects"]}
    assert {i: (o["fwd"], o["by"]) for i, o in objs.items()} == {
        "V1": (15.0, "TransFuser, LiDAR"), "V2": (30.0, "TransFuser"), "V3": (50.0, "TransFuser")}
    text = "\n".join(rows)
    assert "[TransFuser, LiDAR]" in text and not any(r.startswith("!!") for r in rows)
    assert "the LiDAR shows nothing where TransFuser drew a vehicle at fwd 25.0, left +4.5 (25 m away, in clear view)" in text
    (row,) = lidar_rows(tmp_path)
    assert row["ok"] and row["look"] and row["step"] == 40 and row["points"] > 10000
    assert [c[:3] for c in row["confirmed"]] == [["vehicle", 15.0, 0.0]] and row["confirmed"][0][3] > 20
    assert row["dropped"] == [["vehicle", 25.0, 4.5, 25.4]]
    assert row["unsure"] == [["vehicle", 30.0, 0.0, "hidden"], ["vehicle", 50.0, 0.0, "far"]] and row["added"] == []


def test_lidar_only_obstacle_on_the_road(tmp_path, service):
    """Something on the road that no model reports gets a box and a doubt; a pole at the kerb and a wall off the road do not,
    nor a lamp post or a fence standing on TransFuser's road."""
    from reins import crossing
    s = service([box("vehicle", 30.0, 3.5)])
    d = frame(tmp_path)
    scene_ = look(40, (18.0, 0.5, 0.8, 0.8, 1.0), (20.0, 5.4, 0.3, 0.3, 4.0), (20.0, -6.0, 30.0, 0.5, 2.0), (30.0, 3.5, 4.6, 2.0, 1.5),
                  (12.0, 3.0, 0.3, 0.3, 5.0), (24.0, 1.75, 0.3, 6.0, 1.0))
    rows = builder(tmp_path, s.addr, lidar=True).build(d, 40, 4.0, NAV, lidar=scene_)
    objs = {o["id"]: o for o in json.loads((d / "map.json").read_text())["objects"]}
    assert set(objs) == {"X1", "V1"} and objs["V1"]["by"] == "TransFuser, LiDAR"
    x = objs["X1"]
    assert (x["cls"], x["by"], x["yaw_rel_deg"], x["speed_mps"], x["score"]) == ("obstacle", "LiDAR", None, None, None)
    assert x["fwd"] == pytest.approx(18.0, abs=0.5) and x["left"] == pytest.approx(0.5, abs=0.5) and x["length_m"] <= 1.5
    text = "\n".join(rows)
    assert re.search(r"X1  obstacle; fwd 1\d\.\d\.\.1\d\.\d; .*; \[LiDAR\]", text)
    assert re.search(r"  - X1: only LiDAR reports it \(\d+ returns up to (0\.9|1\.0) m high\); no camera model sees it", text)
    (row,) = lidar_rows(tmp_path)
    assert len(row["added"]) == 1
    # it goes through the driver's library and the crossing check like any obstacle
    m = textmap.load(str(d))
    assert "X1  obstacle" in m.text()
    assert [(o.id, o.speed) for o in crossing.from_map(m.data["objects"], [])] == [("X1", 0.0), ("V1", 0.0)]
    m.drop("X1", "a cardboard box, flat")
    assert [o["id"] for o in m.data["objects"]] == ["V1"]


ROAD_ALL_ROUND = {"classes": CLASSES, "labels": np.full((320, 384), CLASSES.index("road"), np.int8)}


def lidar_added(cloud, rules=None, objects=()):
    """lidar_only on one ray-cast tick, all of TransFuser's map road (its road is tested above)."""
    r = rules or RULES
    occ = map_builder.Occupancy(cloud, r.cell_m, r.ground_cell_m, r.min_h, r.max_h, r.cell_returns)
    return map_builder.lidar_only(occ, r, ROAD_ALL_ROUND, list(objects), EGO)


def added_at(added, fwd, left):
    return [o for o in added if np.hypot(o["fwd"] - fwd, o["left"] - left) < 2.0]


@pytest.mark.parametrize("name", ["stop sign", "stop sign, turned", "speed sign", "adult", "adult, legs", "tall adult", "child",
                                  "cyclist", "cyclist, across", "slim tall walker"])
def test_lidar_tells_a_sign_from_a_person(name):
    """A sign lower than lidar_pole_top_m is told by where its returns are: most on the plate, few on the post and under
    the plate. No person of these shapes, alone on a flat road, is taken for one at any range: what the LiDAR alone would
    show of them it still shows. Within lidar_sign_range_m a sign is no obstacle in most ticks; with fewer than
    lidar_sign_returns it is not judged, and a plate turned edge on to the car looks like a post. (A sweep every 0.5 m
    from 6 to 25 m, bearings 5, 20 and 40 degrees, 4 seeds, 2026-12-16: 88 % of stop sign ticks, 73 % of speed sign
    ticks, 39 % of stop signs turned across the car. Without the floor on returns it was 98 %, 94 % and 48 %, and a
    slim walker on a slope was taken for a sign in 4 of 436 ticks.)"""
    from test_lidar import PEOPLE, SIGNS, placed, scan
    no_rule = RULES._replace(sign_m=0.0)
    caught = []
    for rng in (6.0, 9.0, 12.5, 16.0, 19.5, 22.0, 24.5, 30.0, 35.0):
        for bearing in (5.0, 30.0):
            f, l = rng * np.cos(np.radians(bearing)), rng * np.sin(np.radians(bearing))
            for seed in range(3):
                cloud = scan(placed({**SIGNS, **PEOPLE}[name], f, l), seed=seed)
                without, with_ = (added_at(lidar_added(cloud, rules), f, l) for rules in (no_rule, RULES))
                if name in PEOPLE:
                    assert with_ == without, (rng, bearing, seed)
                elif rng <= RULES.sign_range_m and not (name == "stop sign, turned" and bearing == 5.0):
                    caught.append(with_ == [])
                elif rng > RULES.sign_range_m:
                    assert with_ == without                     # too few returns to tell: as before
    if name in SIGNS:          # these ranges are the worst for a plate 0.6 m high: at 16-22 m it gets two rows of beams
        assert sum(caught) >= (0.9 if name == "stop sign" else 0.65) * len(caught), f"{sum(caught)} of {len(caught)}"


def test_lidar_keeps_a_person_whose_legs_are_hidden():
    """Behind a car only a person's upper body shows, as a sign's plate would: where the view to its foot is blocked it is
    never taken for a sign."""
    from test_lidar import PEOPLE, placed, scan
    any_count = RULES._replace(sign_returns=0)
    like_a_sign = []
    for fwd in (17.0, 20.0):
        for seed in range(3):
            cloud = scan([(12.0, 0.0, 4.6, 2.0, 1.5)] + placed(PEOPLE["adult"], fwd, 0.0), seed=seed)
            for rules in (RULES, any_count):
                assert len(added_at(lidar_added(cloud, rules, objects=[car(12.0, 0.0)]), fwd, 0.0)) == 1
            occ = map_builder.Occupancy(cloud, RULES.cell_m, RULES.ground_cell_m, RULES.min_h, RULES.max_h, RULES.cell_returns)
            (c,) = [c for c in occ.clusters(RULES.trust_m) if c["fwd0"] > fwd - 1.5]
            like_a_sign.append(map_builder.sign_like(c, any_count))
    assert any(like_a_sign)                    # its returns alone, however few, would have said sign


def test_lidar_skips_a_car_cut_off_by_the_back_edge():
    """A car 33.5 m behind has only its front 1.7 m on TransFuser's grid (it starts at fwd -32 m): no box, it would be
    metres short. One 28 m behind gets its box."""
    from test_lidar import scan
    for seed in range(3):
        cloud = scan([(-33.5, 0.0, 4.6, 2.0, 1.5), (-28.0, 4.0, 4.6, 2.0, 1.5)], seed=seed)
        occ = map_builder.Occupancy(cloud, RULES.cell_m, RULES.ground_cell_m, RULES.min_h, RULES.max_h, RULES.cell_returns)
        assert [c["n"] >= RULES.cluster_returns for c in occ.clusters(RULES.trust_m) if c["fwd0"] < -31.0] == [True]
        added = lidar_added(cloud)
        assert added and all(o["fwd"] > -29.0 and o["left"] == pytest.approx(4.0, abs=1.0) for o in added)


@pytest.mark.parametrize("f, l, slope", [(18.8, 6.8, 0.08), (24.7, 1.3, -0.08), (12.0, 2.0, 0.08), (20.0, -3.0, -0.08)])
def test_lidar_keeps_a_slim_walker_on_a_slope(f, l, slope):
    """A slim, tall walker on an 8 % grade: its legs can fall between the beams, and its 7-9 returns then start at 0.9 m,
    with as many up high as a plate gives. A group with fewer than lidar_sign_returns is never taken for a sign."""
    from test_lidar import PEOPLE, placed, scan
    for seed in range(12):
        cloud = scan(placed(PEOPLE["slim tall walker"], f, l), slope=slope, seed=seed)
        assert added_at(lidar_added(cloud), f, l) == added_at(lidar_added(cloud, RULES._replace(sign_m=0.0)), f, l), seed


@pytest.mark.parametrize("sign", ["stop sign", "speed sign"])
def test_lidar_keeps_a_person_beside_a_sign(sign):
    """A person waiting at the kerb beside a sign, 0.5 to 1.3 m from its post, is one group with it: the plate's returns
    lift the share up high, but the legs stand apart from the post under the plate."""
    from test_lidar import PEOPLE, SIGNS, placed, scan
    for gap in (0.5, 1.0, 1.3):
        for rng in (10.0, 18.0, 22.0):
            for seed in range(4):
                cloud = scan(placed(SIGNS[sign], rng, 3.0) + placed(PEOPLE["adult, legs"], rng, 3.0 - gap), seed=seed)
                assert added_at(lidar_added(cloud), rng, 3.0 - gap / 2), (gap, rng, seed)


def test_lidar_keeps_a_person_just_past_the_stop_line():
    """Standing at a stop line, a person stepping onto the crossing 1 to 5 m ahead of the bumper is shown, whatever stop
    zone the car remembers there (a rule that took small groups at a remembered zone for its sign hid them)."""
    from test_lidar import PEOPLE, placed, scan
    for name in ("adult, legs", "child", "cyclist, across"):
        for f in (3.5, 5.0, 8.0):
            for seed in range(3):
                assert added_at(lidar_added(scan(placed(PEOPLE[name], f, 0.0), seed=seed)), f, 0.0), (name, f, seed)


@pytest.mark.parametrize("still_there", [True, False])
def test_lidar_on_a_remembered_car(tmp_path, service, still_there):
    """TransFuser misses a car it showed half a second before. Where the LiDAR still sees it, the map says so. Where its
    predicted place is empty in clear view it is remembered all the same, in the map, in `crossing` and in a timed
    start: a car that braked or turned is short of or beside its prediction, and dropping it early is the unsafe side."""
    s = service([box("vehicle", 18.0, 0.0, speed=8.0)])
    d = frame(tmp_path)
    b = builder(tmp_path, s.addr, tracks=10, lidar=True)
    b.build(d, 40, 0.0, NAV, t=0.0, lidar=look(40, (18.0, 0.0, 4.6, 2.0, 1.5)))
    s.boxes = []
    rows = b.build(d, 50, 0.0, NAV, t=0.5, lidar=look(50, *([(22.0, 0.0, 4.6, 2.0, 1.5)] if still_there else [])))
    data = json.loads((d / "map.json").read_text())
    text = "\n".join(rows)
    row = lidar_rows(tmp_path)[-1]
    assert [(r["id"], r["fwd"]) for r in data["remembered"]] == [("V1", 22.0)] and data["objects"] == []
    assert ("V1 (NOT IN THIS IMAGE): the LiDAR still has returns where it should be now" in text) == still_there
    assert row["remembered_seen"] == (["V1"] if still_there else []) and row["remembered_empty"] == ([] if still_there else ["V1"])
    assert [o.id for o in b.others(data["objects"]) if o.source != "unseen"] == ["V1"]
    assert [o.id for o in b.live([], [], 0.6)] == ["V1"]


RULES = map_builder.LidarRules.of(LIDAR_CFG)


def lidar_box(cls, fwd, left, length, width, yaw=0.0):
    return {"cls": cls, "fwd": fwd, "left": left, "length_m": length, "width_m": width, "yaw_rel_deg": yaw}


@pytest.mark.parametrize("body, drawn", [
    ((38.0, 0.0, 2.0, 4.6, 1.5), lidar_box("vehicle", 35.5, 0.0, 4.6, 2.0, -90.0)),   # a crossing car drawn 2.5 m short
    ((25.0, 3.5, 4.6, 2.0, 1.5), lidar_box("vehicle", 25.0, 6.0, 4.6, 2.0)),          # a car drawn 2.5 m to its left
    ((15.0, 1.0, 0.6, 0.6, 1.8), lidar_box("walker", 14.0, 1.0, 0.6, 0.6)),           # a pedestrian drawn 1 m short
])
def test_a_misplaced_box_of_a_real_body_is_not_taken_off(body, drawn):
    """A box drawn behind the real body is hidden by it; one drawn short of it or beside it is in clear view and empty,
    and the body's returns are just outside it. Within TransFuser's position error of returns, it stays."""
    from test_lidar import scan
    for seed in range(3):
        occ = map_builder.Occupancy(scan([body], seed=seed), RULES.cell_m, RULES.ground_cell_m, RULES.min_h, RULES.max_h,
                                    RULES.cell_returns)
        says, why, n, _ = map_builder.lidar_says(occ, RULES, drawn, RULES.grow_m)
        assert (says, why, n) == (None, "returns near it", 0)
        kept, row = map_builder.lidar_boxes([dict(drawn)], occ, RULES)
        assert len(kept) == 1 and row["dropped"] == []
    empty = map_builder.Occupancy(scan([], seed=0), RULES.cell_m, RULES.ground_cell_m, RULES.min_h, RULES.max_h, RULES.cell_returns)
    assert map_builder.lidar_says(empty, RULES, drawn, RULES.grow_m)[0] is False         # with nothing there it goes


def test_an_empty_walker_box_beyond_20_m_stays():
    """A child can fall between the beams with no return at all from about 22 m on: an empty walker's or biker's box is
    taken off only nearer than lidar_trust_small_m, a vehicle's out to lidar_trust_m."""
    from test_lidar import scan
    occ = map_builder.Occupancy(scan([], seed=0), RULES.cell_m, RULES.ground_cell_m, RULES.min_h, RULES.max_h, RULES.cell_returns)
    for cls in ("walker", "biker"):
        assert map_builder.lidar_says(occ, RULES, lidar_box(cls, 25.0, 1.0, 0.8, 0.8), RULES.grow_m)[:2] == (None, "far")
        assert map_builder.lidar_says(occ, RULES, lidar_box(cls, 18.0, 1.0, 0.8, 0.8), RULES.grow_m)[0] is False
    assert map_builder.lidar_says(occ, RULES, lidar_box("vehicle", 35.0, 1.0, 4.6, 2.0), RULES.grow_m)[0] is False


def test_lidar_checks_the_bursts_before_tracking(tmp_path, service):
    """Between looks, too: an empty box in clear view never starts a track."""
    s = service([box("vehicle", 15.0, 0.0), box("vehicle", 25.0, 4.5)])
    b = builder(tmp_path, s.addr, tracks=10, lidar=True)
    b.burst(b"jpeg", 42, 2.1, lidar=look(42, (15.0, 0.0, 4.6, 2.0, 1.5)))
    b.collect()
    assert [k.n for k in b.tracker.tracks] == [1] and b.tracker.tracks[0].s[0] == pytest.approx(15.0, abs=0.5)
    (row,) = lidar_rows(tmp_path)
    assert row["ok"] and not row["look"] and row["dropped"] == [["vehicle", 25.0, 4.5, 25.4]] and len(row["confirmed"]) == 1


def test_a_missing_or_failed_lidar_never_breaks_the_look(tmp_path, service):
    s = service([box("vehicle", 25.0, 4.5)])
    d = frame(tmp_path)
    b = builder(tmp_path, s.addr, lidar=True)
    for lidar, why in ((None, "no LiDAR cloud came with this look"), (look(41)._replace(cloud=np.zeros((10, 3), np.float32)),
                                                                        "the LiDAR gave 10 returns, too few to trust")):
        rows = b.build(d, 41, 4.0, NAV, lidar=lidar)
        assert f"!! the LiDAR check failed ({why}): this map is not checked against the LiDAR" in rows
        assert [o["by"] for o in textmap.load(str(d)).data["objects"]] == ["TransFuser"]      # the box stays, unchecked
        assert lidar_rows(tmp_path)[-1]["ok"] is False
    assert b.occ is None


def test_without_lidar_refine_the_map_is_what_it_was(tmp_path, service):
    s = service([box("vehicle", 15.0, 0.0), box("vehicle", 25.0, 4.5)])
    maps = []
    for name, lidar in (("plain", None), ("lidar", look(40, (15.0, 0.0, 4.6, 2.0, 1.5)))):
        d = frame(tmp_path / name)
        rows = builder(tmp_path / name, s.addr).build(d, 40, 4.0, NAV, lidar=lidar)
        maps.append((rows, (d / "map.json").read_text()))
        assert not (tmp_path / name / "maps" / "lidar.jsonl").exists()
    assert maps[0] == maps[1] and "LiDAR" not in maps[0][1]


def two_lanes(*objs, start=-20.0, end=40.0, centre=0.0):
    side = {"width": 3.5, "direction": "oncoming"}
    for i, o in enumerate(objs, 1):
        o.update(id=f"V{i}", cls="vehicle", notes=[], by="TransFuser")
    return {"step": 1, "objects": list(objs), "ego": EGO, "route": [],
            "lane": {"width": 3.5, "path": [[start, centre], [end, centre]], "left_lanes": [side], "right_lanes": [], "end": None}}


def car(fwd, left, length=4.6, width=2.0, yaw=0.0):
    return {"fwd": fwd, "left": left, "length_m": length, "width_m": width, "yaw_rel_deg": yaw}


def lane_row(m, name):
    return next(r for r in textmap.lane_lines(m) if r.strip().startswith(name))


def test_a_lane_is_never_clear_where_a_body_reaches_into_it():
    # a bus in the left lane turned towards you: its middle is there, its nose is across your centre line
    m = two_lanes(car(20, 4.2, 12.0, 2.5, yaw=-35.0))
    assert {k for k, _ in textmap.lanes_of(m, m["objects"][0])} == {0, 1}
    assert "V1" in lane_row(m, "YOUR LANE") and "V1" in lane_row(m, "left lane 1")
    # bodies whose centre is past the end, or before the start, of the known lane
    m = two_lanes(car(26, 0.0, 12.0), car(-0.5, 3.5), start=0.0, end=25.0)
    assert "V1 20.0..32.0" in lane_row(m, "YOUR LANE") and "V2 -2.8..1.8" in lane_row(m, "left lane 1")
    # and one that does not reach it at all has no lane
    m = two_lanes(car(40, 0.0), end=25.0)
    assert textmap.lanes_of(m, m["objects"][0]) is None
    # a car across the road is in both lanes, whole
    m = two_lanes(car(15, 1.75, yaw=90.0))
    assert "only" not in lane_row(m, "YOUR LANE") and "V1" in lane_row(m, "left lane 1")


def test_unknown_is_said_not_guessed(tmp_path):
    m = textmap.TextMap(two_lanes(car(20, 3.5)))
    m.change("V1", speed_mps=3)
    m.change("V1", speed_mps=None, yaw_rel_deg=None)
    assert "heading unknown" in m.text() and "m/s; gap" not in m.text()
    n = len(m.data["edits"])
    with pytest.raises((TypeError, ValueError)):
        m.change("V1", fwd=None)
    assert len(m.data["edits"]) == n                                 # no edit is logged that did not happen
    # lane points read off the front camera start ahead of you: your place in the lane still follows
    m.lanes(centre=[[5, 1.4], [20, 1.4], [40, 1.4]])
    assert "you are 1.40 m right of its centre" in m.text() and "YOUR LANE (centre +1.4)" in m.text()
    assert "estimated: your lane points start 5 m ahead" in m.text()
    # on a bend (80 m radius, car centred) they are extended along the bend, and not behind you
    m = textmap.TextMap(two_lanes(car(-8, 0.0)))
    m.lanes(centre=[[10, 0.63], [20, 2.54], [30, 5.84]])
    assert abs(textmap.lane_centre(m.data, 0.0)) < 0.15 and textmap.lanes_of(m.data, m.get("V1")) is None
    m.lanes(centre=[[20, 0], [40, 0]])                               # too far ahead to say anything beside you
    assert "your position in it is not known" in m.text()
    data = two_lanes(start=5.0, centre=1.4)
    text = "\n".join(textmap.render(data))
    assert "your position in it is not known" in text and "centred" not in text and "centre not known beside you" in text
    sam = {"label": "car", "score": 0.9, "cam": "CAM_FRONT", "near_fwd": 20.0, "near_left": 3.5, "fwd_min": 20.0, "fwd_max": 20.4,
           "left_min": 2.6, "left_max": 4.4, "truncated": False}
    assert map_builder.sam_objects([sam])[0]["yaw_rel_deg"] is None


def test_neighbour_lanes_keep_their_own_place_and_width():
    # the line between the two lanes on your left is missing: one 7 m lane, with a car in its far half
    lab = labels(lines=(-1.75, 1.75, 8.75), road=(-2.0, 9.0))
    s = {"objects": [box("vehicle", 20.0, 7.0, yaw=180.0)], "labels": lab, "classes": CLASSES, "lights": []}
    lane = map_builder.tfv6_lane(s)
    m = {"step": 1, "ego": EGO, "lane": lane, "objects": map_builder.tfv6_objects(s)}
    map_builder.number(m["objects"], EGO)
    row = lane_row(m, "left lane 1")
    assert "V1 17.7..22.3" in row and "a line is probably missing" in row and "centre +5." in row
    # corrected by hand, the two lanes lie side by side again
    t = textmap.TextMap(m)
    t.lanes(left=["your way", "oncoming"])
    assert "V1" in lane_row(t.data, "left lane 2") and "V1" not in lane_row(t.data, "left lane 1")


def test_a_lane_seen_only_under_the_car_is_no_lane():
    m = textmap.TextMap({"step": 1, "ego": EGO, "objects": [], "lane": {"width": 3.5, "path": [[0.0, -0.1]], "left_lanes": [],
                                                                       "right_lanes": [], "end": None}})
    m.lanes(centre=0.3)
    assert "you are 0.30 m right of its centre" in m.text()


def test_camera_lane_counts_lanes_not_lines():
    line = lambda x: {"left0": x, "slope": 0.0, "curvature": 0.0}
    b = [line(-1.75), line(1.75)]
    m = {"centre_left": 0.0, "width": 3.5, "bounds": b, "lines": b + [line(5.25), line(5.85), line(-2.3)]}
    ln = map_builder.camera_lane(m)
    assert len(ln["left_lanes"]) == 1 and ln["right_lanes"] == []     # a double line and an edge line are no lanes
    text = "\n".join(textmap.render({"step": 1, "objects": [], "ego": EGO, "lane": ln}))
    assert "looks no farther" in text and "junction" not in text


def test_fusion_keeps_the_car_in_your_lane():
    tf = [{"cls": "vehicle", **car(22, 3.5), "score": 0.9, "by": "TransFuser"}]
    sam = lambda near, l0, l1: {"label": "car", "score": 0.9, "cam": "CAM_FRONT", "near_fwd": near[0], "near_left": near[1],
                                "fwd_min": near[0], "fwd_max": near[0] + 0.3, "left_min": l0, "left_max": l1, "truncated": False}
    apart = map_builder.fuse(tf, map_builder.sam_objects([sam((19.7, 0.0), -0.9, 0.9)]))["objects"]
    assert [o["by"] for o in apart] == ["TransFuser", "SAM3"]
    far = map_builder.fuse(tf, map_builder.sam_objects([sam((17.2, 3.0), 2.5, 4.0)]))["objects"]
    assert [o["by"] for o in far] == ["both"]                        # 2.5 m short along the line of sight: the same car


def test_a_smeared_mask_is_reduced_to_its_nearest_point():
    # a distant queue seen as one car, 36 m long and reaching across three lanes
    queue = {"label": "car", "score": 0.9, "cam": "CAM_FRONT", "near_fwd": 23.8, "near_left": 5.0, "fwd_min": 23.8, "fwd_max": 60.0,
             "left_min": 0.6, "left_max": 13.7, "truncated": False, "agree_m": 9.0}
    objs = map_builder.fuse([], map_builder.sam_objects([queue, {**queue, "label": "bus", "fwd_max": 35.0, "left_min": 3.0,
                                                                 "left_max": 6.0, "near_fwd": 23.8}]))["objects"]
    assert textmap.spans(objs[0]) == pytest.approx((23.8, 28.4, 4.0, 6.0))
    assert "outline is unclear" in objs[0]["doubt"] and "outline" not in objs[1]["doubt"]
    assert objs[1]["length_m"] == pytest.approx(11.2)                # a bus may be that long


def test_ascii_grid_draws_every_line_and_whole_ids():
    for dx in (-0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75):
        lab = labels(lines=[x + dx for x in (-1.75, 1.75, 5.25)], road=(-2.0 + dx, 5.5 + dx))
        g = map_builder.tfv6_grid({"labels": lab, "classes": CLASSES, "objects": []})
        assert all(row.count("|") == 3 for row in g["rows"]), (dx, g["rows"][0])
    m = two_lanes(*[car(5 + 3 * i, -8.0, 1.0, 1.0) for i in range(11)])
    m["grid"] = g
    rows = [r for r in textmap.ascii_lines(m)[2:]]
    assert len({len(r) for r in rows}) == 1
    assert sum("V1 " in r + " " for r in rows) <= 2 and any("V10" in r for r in rows) and any("V11" in r for r in rows)


def test_car_outside_the_followed_lane_is_said():
    m = {"step": 1, "objects": [], "ego": EGO, "lane": {"width": 3.0, "path": [[0.0, 2.1], [10.0, 2.1], [20.0, 2.1]],
                                                        "left_lanes": [], "right_lanes": [], "end": None}}
    text = "\n".join(textmap.render(m))
    assert "NOT inside it" in text and "2.10 m to your left" in text and "YOUR LANE" not in text


# ------------------------------------------------------------------------------ refining
def test_edit_and_save(tmp_path, service, monkeypatch):
    s = service([box("vehicle", 20.0, 0.1), box("vehicle", 12.0, 3.5)])
    d = frame(tmp_path)
    builder(tmp_path, s.addr).build(d, 40, 4.0, NAV)
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(code))
    m = textmap.load(str(d))
    m.move("V2", fwd=18.0, left=0.3)
    m.change("V2", speed_mps=0, cls="parking")
    cone = m.add("obstacle", fwd=8, left=-1.0, note="cone")
    m.drop("V1", "reflection")
    assert m.add("vehicle", fwd=30, left=0) not in ("V1", "V2")     # a dropped id is never given again
    m.say("my light is red")
    with pytest.raises(KeyError):
        m.note("V9", "nothing there")
    with pytest.raises(ValueError):
        m.change("V2", colour="red")
    with pytest.raises(ValueError):
        m.save(checked=" ")
    text = m.save(checked="CAM_FRONT:\nboth cars checked")
    path = text.splitlines()[-1].split("map=")[1]
    saved = Path(path).read_text()
    assert Path(path).parent == code and saved.startswith("MAP step=40 REFINED")
    assert "\nCHECKED: CAM_FRONT: both cars checked\n" in saved       # one line, whatever was passed
    assert "dropped V1 (reflection)" in saved and "my light is red" in saved and f"added {cone}" in saved
    assert "V1 " not in saved.split("EDITS:")[0]
    assert textmap.load(path[:-4] + ".json").get("V2")["fwd"] == 18.0
    png = m.overlay("CAM_FRONT")
    assert Path(png).parent == code and Path(png).stat().st_size > 0


def test_lanes_lights_and_names(tmp_path, service):
    s = service([box("vehicle", 20.0, 0.1), box("traffic_light", 30.0, -4.0, 0.5, 0.5)])
    d = frame(tmp_path)
    builder(tmp_path, s.addr).build(d, 40, 4.0, NAV)
    m = textmap.load(str(d))
    assert "V1 vehicle".split() == m.text().split("OBJECTS")[1].split("\n")[1].replace(";", "").split()[:2]
    # the lane was one to the left of where the draft put it: every object's lane follows
    m.lanes(centre=3.5, left=["oncoming"], right=["your way"])
    text = m.text()
    assert "in right lane 1" in text and "left lane 1 (centre +7.0, oncoming)" in text
    m.lanes(centre=[[0, 0], [20, 0], [40, 2]], width=3.2, left=[], right=[])
    assert textmap.lane_centre(m.data, 30.0) == pytest.approx(1.0) and "3.2 m wide" in m.text()
    for bad in (dict(left="oncoming"), dict(right=["sideways"]), dict(centre=[[0, 0]])):
        with pytest.raises(ValueError):
            m.lanes(**bad)
    m.light("red", 30, -4)
    assert not [o for o in m.objects if o["cls"] == "traffic_light"] and "light: red at fwd 30.0" in m.text()
    b = m.add("cyclist", fwd=10, left=-2, yaw=90, speed=2)
    assert m.get(b)["cls"] == "biker" and "across, nose to your left" in m.text()
    with pytest.raises(ValueError):
        m.add("dragon", fwd=1, left=1)
    m.move("V1", 21, 0)
    m.change("V1", speed_mps=1)
    assert m.get("V1")["by"] == "TransFuser, corrected by you"
    empty = textmap.TextMap({"step": 1, "objects": [], "lane": {"why": "junction"}, "ego": EGO})
    with pytest.raises(ValueError):
        empty.lanes(width=3.5)
    empty.lanes(centre=0.5)
    assert "you are 0.50 m right of its centre" in empty.text()


def test_map_library_works_in_the_code_tool_without_any_service(tmp_path, service):
    """What reins.run --config map installs, used as the driver uses it: through the confined runner."""
    s = service([box("vehicle", 20.0, 0.1)])
    d = frame(tmp_path)
    builder(tmp_path, s.addr).build(d, 40, 4.0, NAV)
    lib = tmp_path / "code" / "lib"
    lib.mkdir(parents=True)
    for name in ("driver_lib/camera.py", "driver_lib/lanes.py", "driver_lib/zoom.py", "map_lib/textmap.py", "map_lib/__init__.py"):
        (lib / Path(name).name).write_text((REPO / "reins" / name).read_text())

    def run(src):
        (tmp_path / "code" / "s.py").write_text(src)
        env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(REPO), "CARLA_PROBE_FRAMES": str(tmp_path / "frames"),
               "CARLA_PROBE_CODE_DIR": str(tmp_path / "code"), "CARLA_PROBE_PERCEPTION_ADDR": ""}
        return subprocess.run([sys.executable, "-m", "reins.code_runner", str(tmp_path / "code" / "s.py"), str(d)],
                              env=env, cwd=tmp_path, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout

    out = run("import sys\nfrom lib import textmap, camera, zoom, lanes\nm = textmap.load(sys.argv[1])\n"
              "m.overlay('CAM_FRONT')\nprint(m.along([[5,0],[10,0]]))\nprint(m.save(checked='CAM_FRONT: ok'))\n")
    assert "MAP step=40 REFINED" in out and "refined map saved: map=" in out, out
    before = len(s.calls)
    out = run("import sys\nfrom reins.driver_lib import scene\nprint(scene.read(sys.argv[1]))\n")
    assert ("no perception service" in out or "code tool: denied" in out) and len(s.calls) == before
    out = run("import os, sys\nos.environ['CARLA_PROBE_PERCEPTION_ADDR'] = '%s'\nfrom reins.driver_lib import scene\n"
              "print(scene.read(sys.argv[1]))\n" % s.addr)
    assert "code tool: denied" in out and len(s.calls) == before


# ------------------------------------------------------------------------------ off the route (route 25378: 78 m on the shoulder)
def test_route_side_reads_the_route_at_the_plans_own_points():
    straight = {"lane": {"path": [[0.0, 0.0], [40.0, 0.0]], "width": 3.5}}
    side = lambda nodes, m=straight: textmap.route_side(m, nodes)
    assert side([[12.0, 3.3]]) == pytest.approx(3.3)                         # one point of a sparse plan, on a straight lane
    assert side([[-6.0, -3.0], [44.0, -3.0]]) == pytest.approx(-3.0)         # just behind you: the lane taken straight on
    assert side([[48.0, 3.3]]) is None                                       # beyond what is read
    # turned 21 degrees from the lane (route 25378, step 192): across the lane, not its left at the point
    t = math.tan(math.radians(21.0))
    turned = {"lane": {"path": [[0.0, 0.0], [30.0, 30.0 * t]], "width": 3.5}}
    assert side([[8.1, 3.3 / math.cos(math.radians(21.0)) + 8.1 * t]], turned) == pytest.approx(3.3, abs=0.05)
    # no lane known: only a dense plan (three points or more, on one line along your heading) says where the route runs
    assert side([[5, 3.3], [10, 3.3], [20, 3.3]], {}) == pytest.approx(3.3)
    assert side([[5, 0.0], [10, 1.0], [20, 6.0]], {}) is None                # it bends: the line follows no lane
    assert side([[4, 3.0], [7, 7.0], [12, 14.0]], {}) is None                # in a turn, across your heading
    assert side([[5, 3.0], [20, 3.0]], {}) is None                           # two points of a sparse plan: a chord


def test_route_side_on_a_curve_where_the_plan_cuts_inside():
    """Bench2Drive's plan has a point every 50 m and the nav points between two lie on the chord: on a left curve of 60 m
    radius those read up to 5 m left of a car that is on its lane's centre. The plan's own points lie on the lane."""
    r = 60.0
    arc = lambda s: [r * math.sin(s / r), r * (1.0 - math.cos(s / r))]       # the lane centre, the car on it at s = 0
    lane = {"lane": {"path": [arc(s) for s in np.arange(0.0, 46.0, 3.0)], "width": 3.5}}
    a, b = np.array(arc(-15.0)), np.array(arc(35.0))                         # the plan's points before and after the car
    chord = [a + (b - a) * (15.0 + d) / 50.0 for d in (5.0, 10.0, 20.0)]     # about where the nav points are
    assert max(p[1] - textmap.lane_centre(lane, p[0]) for p in chord) > 2.8  # a lane to the left of the car's lane
    assert abs(textmap.route_side(lane, [list(a), list(b)])) < 0.3            # 33 m on, along the lane's bend
    assert textmap.route_side(lane, [list(a)]) is None                       # 15 m behind: too far to take the lane straight


def test_off_the_route_after_two_readings_where_no_turn_is_due(tmp_path, service, monkeypatch):
    s = service([box("vehicle", 20.0, 3.5)])
    d = frame(tmp_path)
    b = builder(tmp_path, s.addr)
    nav = {**NAV, "route_points_ego": [[5.0, 3.3], [10.0, 3.3], [20.0, 3.3], [40.0, 3.3]], "lateral_offset_m": -3.32}
    text = lambda nodes=([12.0, 3.3],), n=nav: "\n".join(b.build(d, 40, 4.0, n, route_nodes=nodes))
    assert "OFF THE ROUTE" not in text()                                     # one reading can be a lane change
    assert "OFF THE ROUTE" not in text(())                                   # no plan point near: no reading, the count stays
    second = text()
    assert ("!! OFF THE ROUTE: the route runs 3.3 m to your LEFT (measured 2 times in a row) and no turn is "
            "due: you are not in the route's lane.") in second
    assert second.index("OFF THE ROUTE") < second.index("ROAD:")             # above everything else
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(code))
    assert "!! OFF THE ROUTE" in textmap.load(str(d)).save(checked="CAM_FRONT")   # the refined map keeps it
    # a turn or a lane change is due: the route may leave the lane on purpose, and the count starts again
    assert "OFF THE ROUTE" not in text(n={**nav, "next_command": {"command": "LEFT", "distance_m": 30.0}})
    assert "OFF THE ROUTE" not in text()
    # 2.5 m beside you is less than 0.8 of the 3.5 m lane: GNSS and a car off centre, not another lane
    assert not any("OFF THE ROUTE" in text(([12.0, -2.5],)) for i in range(3))
    assert not any("OFF THE ROUTE" in text(([12.0, 0.2],), NAV) for i in range(3))


# ------------------------------------------------------------------------------ your light (route 27494: the cross road's head)
def light_labels(state="traffic_red_normal", fwd=1.0, left=-0.5):
    lab = labels()
    r, c = scene._cell(np.array([fwd, fwd + 0.5]), np.array([left, left]))
    lab[r[0], c[0]:c[1] + 1] = CLASSES.index(state)
    return lab


def test_only_the_light_box_that_lies_most_in_your_lane_is_yours():
    """TransFuser draws one box per lane at its stop line (route 28198, frame 0): the box of the lane to your right reached
    0.2 m into yours and was called YOUR LIGHT too, beside your own."""
    tl = lambda i, left: {"id": i, "cls": "traffic_light", "fwd": 26.5, "left": left, "length_m": 3.0, "width_m": 3.0,
                          "yaw_rel_deg": 0.0, "by": "TransFuser"}
    lane = {"width": 3.5, "path": [[-25.0, 0.0], [45.0, 0.0]], "left_lanes": [{"width": 3.4, "offset": 3.4}],
            "right_lanes": [{"width": 3.4, "offset": -3.5}]}
    ta, tb = tl("Ta", -3.05), tl("Tb", 0.2)
    m = {"lane": lane, "objects": [ta, tb], "lights": [], "route": [[5.0, 0.0], [10.0, 0.0]]}
    assert textmap.lanes_of(m, ta) == [(-1, pytest.approx(2.8)), (0, pytest.approx(0.2))]
    assert not textmap.own_light(m, ta) and textmap.own_light(m, tb)
    rows = textmap.object_lines(m)
    assert sum("YOUR LIGHT" in r for r in rows) == 1 and any(r.startswith("  Tb  YOUR LIGHT") for r in rows)
    assert textmap.draft_light(m) == {"state": "RED or AMBER", "where": "its stop line at fwd 25.0..28.0, in your lane"}
    # alone, the box of the lane beside yours is still not yours; two boxes mostly in your lane: the one more in it
    assert not textmap.own_light({**m, "objects": [ta]}, ta)
    tc = tl("Tc", 1.0)
    m2 = {**m, "objects": [tc, tb]}
    assert textmap.own_light(m2, tb) and not textmap.own_light(m2, tc)
    assert textmap.own_light({**m, "objects": [tc]}, tc)


def test_transfusers_light_box_in_your_lane_is_your_light(tmp_path, service, monkeypatch):
    s = service([box("traffic_light", 2.9, -0.2, 3.0, 3.0), box("traffic_light", 12.0, 9.0, 0.5, 0.5)],
                lab=light_labels())
    d = frame(tmp_path)
    draft = "\n".join(builder(tmp_path, s.addr).build(d, 40, 0.0, NAV))
    own = [r for r in draft.splitlines() if r.startswith("  T") and "YOUR LIGHT" in r]
    assert len(own) == 1 and "YOUR LIGHT, as TransFuser reads it: RED; where your lane stops for it: fwd 1.4..4.4" in own[0]
    assert "not a signal head, and not on the image" in draft
    assert "light: red at fwd 1.0, left -0.5, in your lane (a stop line on TransFuser's road map: not a signal head)" in draft
    assert "traffic light; fwd 11.8..12.2" in draft                         # one beside the road stays what it was
    assert "!! YOUR LIGHT" not in draft
    code = tmp_path / "code"
    code.mkdir()
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(code))

    def refined(**light):
        m = textmap.load(str(d))
        if light:
            m.light(**light)
        return m.save(checked="CAM_FRONT")

    assert "!! YOUR LIGHT" not in refined()                                  # the draft's red stands
    assert "!! YOUR LIGHT" not in refined(state="red", fwd=30, left=-4)
    green = refined(state="green", fwd=9, left=-6)
    assert ("!! YOUR LIGHT: the draft read RED for your lane (its stop line at fwd 1.4..4.4, in your lane) and this map says "
            "green. Your head hangs over YOUR lane or faces you square-on; a head you see side-on, or on the near corner for "
            "the cross road, is not yours.") in green
    assert "MAP step=40 REFINED" in green and "light: green at fwd 9.0, left -6.0 (set by you)" in green   # a warning, not a refusal
    named = refined(state="green", fwd=30, left=1, head="far-side mast arm, over my lane")
    assert "!! YOUR LIGHT" not in named and "(set by you: far-side mast arm, over my lane)" in named
    m = textmap.load(str(d))
    m.data["lights"] = []
    m.drop(own[0].split()[0], "the mast head above")
    assert "this map has no light" in m.save(checked="CAM_FRONT")
    # a later look, its draft with no light of yours: nothing to say
    s.boxes, s.lab = [], labels()
    builder(tmp_path, s.addr).build(d, 41, 0.0, NAV)
    m = textmap.load(str(d))
    m.light("green", 30, 1)
    assert "!! YOUR LIGHT" not in m.save(checked="CAM_FRONT")


def test_light_doubt_ignores_cross_road_green_and_own_light_ignores_behind_ego():
    lane = {"width": 3.5, "path": [[-20.0, 0.0], [50.0, 0.0]], "left_lanes": [], "right_lanes": []}
    t_ahead = {"id": "T1", "cls": "traffic_light", "fwd": 10.0, "left": 0.2, "length_m": 3.0, "width_m": 3.0, "yaw_rel_deg": 0.0, "by": "TransFuser"}
    t_behind = {"id": "T2", "cls": "traffic_light", "fwd": -8.0, "left": 0.0, "length_m": 3.2, "width_m": 3.2, "yaw_rel_deg": 0.0, "by": "TransFuser"}
    t_far = {"id": "T3", "cls": "traffic_light", "fwd": 42.0, "left": 0.0, "length_m": 3.2, "width_m": 3.2, "yaw_rel_deg": 0.0, "by": "TransFuser"}
    m = {"step": 1, "ego": textmap.EGO, "lane": lane, "objects": [t_ahead, t_behind, t_far],
         "lights": [{"fwd": 18.0, "left": 8.0, "state": "green"}], "checked": "confirmed T1 red"}
    assert textmap.own_light(m, t_ahead) and not textmap.own_light(m, t_behind) and not textmap.own_light(m, t_far)
    m["draft_light"] = textmap.draft_light(m)
    assert m["draft_light"] is not None and textmap.light_doubt(m) is None


def test_lidar_only_detects_obstacle_on_stop_line_and_lidar_confirmed_clears_tf_doubt():
    from reins import lidar as L
    gnd = np.array([[x, y, 0.0] for x in np.linspace(4, 16, 25) for y in np.linspace(-6, 6, 25)])
    ped = np.array([[10.0 + dx, dy, z] for dx in np.linspace(-0.5, 0.5, 5) for dy in np.linspace(-0.5, 0.5, 5) for z in (0.35, 0.8, 1.3)])
    occ = L.Occupancy(np.vstack([gnd, ped]), cell_m=0.5, ground_cell_m=4.0, min_h=0.25, max_h=2.5, cell_returns=2)
    rules = map_builder.LidarRules.of(yaml.safe_load((Path(__file__).resolve().parents[1] / "reins/config.yaml").read_text())["text_map"])
    s_road = {"labels": np.full((256, 256), 1, dtype=np.uint8), "classes": ["background", "road", "stop_signs"]}
    s_stop = {**s_road, "labels": np.full((256, 256), 2, dtype=np.uint8)}
    stop_box = {"cls": "stop_sign", "fwd": 10.0, "left": 0.0, "length_m": 3.0, "width_m": 3.0, "yaw_rel_deg": 0.0}
    assert len(map_builder.lidar_only(occ, rules, s_road, [stop_box], textmap.EGO)) == 1
    assert len(map_builder.lidar_only(occ, rules, s_stop, [], textmap.EGO)) == 1
    # LiDAR-confirmed TransFuser box must not emit "only TransFuser reports it"
    tf = [{"cls": "vehicle", "fwd": 15.0, "left": 0.0, "length_m": 4.5, "width_m": 2.0, "yaw_rel_deg": 0.0,
           "speed_mps": 0.0, "score": 0.5, "by": "TransFuser", "lidar_n": 12}]
    fused = map_builder.fuse(tf, [])["objects"]
    assert not fused[0].get("doubt")


def test_save_invalid_format_does_not_mutate_map(tmp_path, monkeypatch):
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(tmp_path))
    m = textmap.TextMap({"step": 1, "speed_mps": 0.0, "format": "lanes", "objects": [], "lane": {}, "cuts": [], "route": []})
    with pytest.raises(ValueError, match="unknown format"):
        m.save(checked="CAM_FRONT", fmt="bogus")
    assert not m.data.get("checked") and m.data["format"] == "lanes"
