"""AlpaSim + FlexFuser map-first and HPC relay map-first: unit and end-to-end tests (no GPU, no LLM)."""
from __future__ import annotations

import base64
import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from reins import adapters, hpc_mailbox, hpc_relay, map_builder, prompt, run
from reins.client import ProbeClient
from reins.map_lib import textmap

REPO = Path(__file__).resolve().parents[1]
FF_CLASSES = ["background", "road", "walkway", "centerline", "obstacle", "vehicle", "walker"]
EGO = {"front_m": 2.41, "rear_m": 2.41, "half_width_m": 0.98}
LIDAR_CFG = {k: v for k, v in yaml.safe_load((REPO / "reins" / "config.yaml").read_text())["text_map"].items()
             if k.startswith("lidar_") and k != "lidar_refine"}


def _ff_labels(centres=(0.0, 3.5), road=(-2.0, 5.5), fwd_min=-2.0, left_min=-32.0, ppm=4.0):
    """FlexFuser [fwd, left] BEV semantic map with straight lane centrelines."""
    nf, nl = int(64 * ppm), int(64 * ppm)
    lab = np.zeros((nf, nl), np.int8)
    c0 = int(round((road[0] - left_min) * ppm))
    c1 = int(round((road[1] - left_min) * ppm))
    lab[:, c0:c1] = FF_CLASSES.index("road")
    for lv in centres:
        c = int(round((lv - left_min) * ppm))
        lab[:, c] = FF_CLASSES.index("centerline")
    return lab


def _npy_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode()


def _make_alpasim_frame(root: Path, step: int = 40, with_light_spot: bool = True) -> Path:
    d = root / "frames" / f"frame_{step:05d}"
    d.mkdir(parents=True, exist_ok=True)
    f_front = 512 / np.tan(np.radians(55.0))
    f_tele = 800 / np.tan(np.radians(14.0))
    f_lights = 800 / np.tan(np.radians(45.0))
    spec = {
        "CAM_FRONT": {"mount": {"x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                      "intrinsics": {"full_jpg": {"fx": f_front, "fy": f_front, "cx": 512.0, "cy": 256.0, "width": 1024, "height": 512}}},
        "CAM_BACK": {"mount": {"x": -1.5, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 180.0},
                     "intrinsics": {"full_jpg": {"fx": f_front, "fy": f_front, "cx": 512.0, "cy": 256.0, "width": 1024, "height": 512}}},
        "CAM_TELE": {"mount": {"x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                     "intrinsics": {"full_jpg": {"fx": f_tele, "fy": f_tele, "cx": 800.0, "cy": 450.0, "width": 1600, "height": 900}}},
        "CAM_LIGHTS": {"mount": {"x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 12.0, "yaw": 0.0},
                       "intrinsics": {"full_jpg": {"fx": f_lights, "fy": f_lights, "cx": 800.0, "cy": 450.0, "width": 1600, "height": 900}}},
    }
    for name, info in spec.items():
        w, h = info["intrinsics"]["full_jpg"]["width"], info["intrinsics"]["full_jpg"]["height"]
        img = np.full((h, w, 3), 140, np.uint8)
        if name == "CAM_TELE" and with_light_spot:
            # Draw a dark traffic light housing with a bright red lamp inside it, upper center
            img[200:260, 780:804] = 30
            cv2.circle(img, (792, 215), 6, (40, 40, 235), -1)
        cv2.imwrite(str(d / f"{name}_full.jpg"), img)
    (d / "scene_input.json").write_text(json.dumps({"session": "", "images": [], "egomotion": [], "time_us": 1000, "rig_to_centre_m": 1.4}))
    (d.parent / "cameras.json").write_text(json.dumps({"cameras": spec}))
    return d


class FakeFlexService:
    """Fake perception service serving FlexFuser /scene + SAM 3 /segment + Depth Pro /depth."""

    def __init__(self, boxes, lab=None, light_bbox=None, back_mask=None):
        self.boxes = boxes
        self.lab = _ff_labels() if lab is None else lab
        self.light_bbox = light_bbox
        self.back_mask = back_mask
        self.calls = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/health":
                    data = json.dumps({"ok": True, "scene_configured": True, "scene_ok": True, "scene_model": "flexfuser"}).encode()
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                else:
                    self.send_response(404)
                    self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.calls.append((self.path, body.get("prompts")))
                if self.path == "/scene":
                    out = {
                        "ok": True,
                        "boxes": [dict(b) for b in outer.boxes],
                        "bev": {
                            "classes": FF_CLASSES,
                            "fwd_min": -2.0,
                            "left_min": -32.0,
                            "px_per_m": 4.0,
                            "labels_npy_b64": _npy_b64(outer.lab),
                        },
                    }
                else:
                    img = cv2.imdecode(np.frombuffer(base64.b64decode(body["image_b64"]), np.uint8), 1)
                    h, w = img.shape[:2]
                    if self.path == "/depth":
                        out = {"ok": True, "depth_npy_b64": _npy_b64(np.full((h, w), 35.0, np.float16))}
                    else:
                        seg = np.zeros((h, w), np.int16)
                        segs = []
                        prompts = body.get("prompts") or []
                        if "traffic light" in prompts and w == 1600 and outer.light_bbox is not None and img[215, 792, 2] > 200:
                            x0, y0, x1, y1 = outer.light_bbox
                            seg[y0:y1 + 1, x0:x1 + 1] = 1
                            segs.append({"id": 1, "label": "traffic light", "score": 0.92, "area": (x1 - x0) * (y1 - y0),
                                         "bbox": [x0, y0, x1, y1]})
                        elif "car" in prompts and w == 1024 and outer.back_mask is not None:
                            x0, y0, x1, y1 = outer.back_mask
                            seg[y0:y1, x0:x1] = 1
                            segs.append({"id": 1, "label": "car", "score": 0.85, "area": (x1 - x0) * (y1 - y0),
                                         "bbox": [x0, y0, x1, y1]})
                        out = {"ok": True, "labels_npy_b64": _npy_b64(seg), "segments": segs}
                data = json.dumps(out).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.addr = f"127.0.0.1:{self.srv.server_port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()


@pytest.fixture
def flex_service(monkeypatch):
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "")
    made = []

    def make(*a, **k):
        made.append(FakeFlexService(*a, **k))
        return made[-1]
    yield make
    for s in made:
        s.srv.shutdown()


def test_flexfuser_map_builder_lanes_objects_lights_and_sheet(tmp_path, monkeypatch, flex_service):
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(tmp_path))
    boxes = [
        {"class": "vehicle", "fwd": 20.0, "left": 0.1, "length_m": 4.5, "width_m": 2.0,
         "yaw_rel_deg": 0.0, "speed_mps": 6.5, "score": 0.91},
        {"class": "vehicle", "fwd": 25.0, "left": 3.5, "length_m": 4.5, "width_m": 2.0,
         "yaw_rel_deg": 178.0, "speed_mps": 10.0, "score": 0.88},
    ]
    svc = flex_service(boxes, light_bbox=(780, 200, 804, 260), back_mask=(460, 290, 560, 380))
    frame_dir = _make_alpasim_frame(tmp_path, step=40, with_light_spot=True)
    mb = map_builder.MapBuilder({
        "perception_addr": svc.addr, "sources": ["flexfuser", "sam3"], "format": "lanes+cuts+ascii",
        "keep_m": 60.0, "sam3_prompts": ["car", "pedestrian"], "sam3_cams": ["CAM_BACK"],
        "stop_zones": False, "stop_done_m": 2.5, "stop_aim_m": 1.5, "stop_stand_s": 0.5,
        "track_every_ticks": 0, "lidar_refine": False, "alpasim": True, **LIDAR_CFG,
    }, EGO, tmp_path / "maps")
    nav = {"route_points_ego": [[40.0, 0.0], [50.0, 0.0], [60.0, 0.0]], "next_command": None}
    rows = mb.build(frame_dir, step=40, speed_mps=8.0, nav=nav, t=2.0, route_nodes=nav["route_points_ego"])
    text = "\n".join(rows)
    assert "MAP step=40 DRAFT" in text
    assert "ROUTE (40-80 m ahead announced, exact):" in text
    assert "left lane 1" in text and "oncoming" in text
    assert "[FlexFuser]" in text
    assert "FlexFuser looks ahead only" in text
    assert "lights_sheet.png" in text and (frame_dir / "lights_sheet.png").is_file()
    assert "light: red" in text and "none is marked as yours" in text
    assert "stop line on TransFuser" not in text
    assert "centre +0.1" in text and ": lane centreline" in text
    assert "STOP ZONES" not in text

    # Refining with m.light("green", ...) should NOT trigger TransFuser's stop-line light_doubt
    m = textmap.load(str(frame_dir))
    assert m.data["draft_light"] is None
    m.light("green", 35.0, 0.0, head="far-side over my lane")
    out = m.save(checked="CAM_FRONT, lights_sheet.png checked")
    assert "!! YOUR LIGHT" not in out


def test_alpasim_map_settings_library_and_prompt(tmp_path):
    s = run.map_settings({}, lidar=False, alpasim=True, hpc=True)
    assert s == {"MAP_SOURCES": "flexfuser,sam3", "MAP_FORMAT": "lanes", "MAP_GATE": "1",
                 "MAP_STOP_ZONES": "0", "MAP_TRACKS": "0", "MAP_LIDAR": "0"}
    for bad in ({"MAP_SOURCES": "tfv6,sam3"}, {"MAP_STOP_ZONES": "1"}, {"MAP_TRACKS": "10"}):
        with pytest.raises(ValueError):
            run.map_settings(bad, lidar=False, alpasim=True, hpc=False)
    with pytest.raises(ValueError):
        run.map_settings({}, lidar=True, alpasim=True, hpc=False)

    feats = run.map_features(s)
    assert feats == {"stop_zones": False, "tfv6": False, "flexfuser": True, "tracks": False, "lidar": False}

    lib = tmp_path / "lib"
    run.install_map_library(lib, **feats)
    readme = (lib / "README.md").read_text()
    assert "<!--" not in readme
    assert "## FlexFuser & traffic lights (AlpaSim)" in readme
    assert "## Your traffic light" not in readme
    assert "STOP ZONES" not in readme
    assert "LiDAR check" not in readme
    assert "(`both`, `FlexFuser`, `SAM3`, or `you`)" in readme

    agent = adapters.get("codex")
    p = prompt.build(agent, "AlpaSim", "sensors", "", False, False, False, alpasim_body=EGO, map_first=feats)
    assert "NOT in CARLA" in p and "map-first session" in p and "FlexFuser (ahead only" in p
    assert "STOP ZONES" not in p and "start_in" not in p and "LiDAR" not in p


def test_run_allows_alpasim_map_and_refuses_map_lidar(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="no LiDAR rig"):
        run.main(["clipgt-1", "--agent", "codex", "--config", "map-lidar", "--benchmark", "alpasim",
                  "--session", str(tmp_path / "s")])

    started = []

    def popen(cmd, **kw):
        started.append((cmd, kw["env"]))
        raise RuntimeError("stop here")

    monkeypatch.setattr(run, "healthy", lambda addr: True)
    monkeypatch.setattr(run, "has_scene", lambda addr: True)
    monkeypatch.setattr(run, "is_flexfuser", lambda addr: True)
    monkeypatch.setattr(run.subprocess, "Popen", popen)
    monkeypatch.setenv("HPC_HOST", "jz1")
    monkeypatch.setenv("HPC_CODE", "/cluster/reins")

    with pytest.raises(RuntimeError, match="stop here"):
        run.main(["clipgt-1", "--agent", "codex", "--model", "gpt-6.2-sol", "--config", "map",
                  "--benchmark", "alpasim", "--hpc-pool", "/cluster/pool", "--session", str(tmp_path / "s2")])
    cmd, env = started[0]
    assert cmd[2:4] == ["-m", "reins.hpc_relay"]
    assert env["BENCHMARK"] == "alpasim" and env["FLEXFUSER"] == "1" and env["TFV6_CAMERAS"] == "0"
    assert env["MAP_FIRST"] == "1" and env["MAP_SOURCES"] == "flexfuser,sam3"
    assert env["MAP_STOP_ZONES"] == "0" and env["MAP_TRACKS"] == "0"


FAKE_ALPASIM_SESSION = '''
import json, os, pathlib, socket, sys, time
import cv2, numpy as np
out = pathlib.Path(sys.argv[2]); (out / "frames").mkdir(parents=True)
(out / "config.yaml").write_text("ego:\\n  front_m: 2.41\\n  rear_m: 2.41\\n  half_width_m: 0.98\\ncameras:\\n  - {id: CAM_FRONT}\\n  - {id: CAM_BACK}\\n")
f_front = 512 / np.tan(np.radians(55.0))
f_tele = 800 / np.tan(np.radians(14.0))
f_lights = 800 / np.tan(np.radians(45.0))
spec = {
    "CAM_FRONT": {"mount": {"x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                  "intrinsics": {"full_jpg": {"fx": f_front, "fy": f_front, "cx": 512.0, "cy": 256.0, "width": 1024, "height": 512}}},
    "CAM_BACK": {"mount": {"x": -1.5, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 180.0},
                 "intrinsics": {"full_jpg": {"fx": f_front, "fy": f_front, "cx": 512.0, "cy": 256.0, "width": 1024, "height": 512}}},
    "CAM_TELE": {"mount": {"x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                 "intrinsics": {"full_jpg": {"fx": f_tele, "fy": f_tele, "cx": 800.0, "cy": 450.0, "width": 1600, "height": 900}}},
    "CAM_LIGHTS": {"mount": {"x": 0.0, "y": 0.0, "z": 1.6, "roll": 0.0, "pitch": 12.0, "yaw": 0.0},
                   "intrinsics": {"full_jpg": {"fx": f_lights, "fy": f_lights, "cx": 800.0, "cy": 450.0, "width": 1600, "height": 900}}},
}
(out / "frames" / "cameras.json").write_text(json.dumps({"cameras": spec}))
assert os.environ.get("MAP_FIRST") is None, "MAP_FIRST must stay on the relay side, not the cluster"
assert os.environ.get("FLEXFUSER") == "1"
time.sleep(0.2)
srv = socket.create_server(("127.0.0.1", int(os.environ["PROBE_PORT"])))
conn, _ = srv.accept(); lines = conn.makefile("r"); step = 0
def write_frame(s):
    d = out / "frames" / f"frame_{s:05d}"; d.mkdir(exist_ok=True)
    for name, info in spec.items():
        w, h = info["intrinsics"]["full_jpg"]["width"], info["intrinsics"]["full_jpg"]["height"]
        img = np.full((h, w, 3), 140, np.uint8)
        if name == "CAM_TELE":
            img[200:260, 780:804] = 30
            cv2.circle(img, (792, 215), 6, (40, 40, 235), -1)
        cv2.imwrite(str(d / f"{name}_full.jpg"), img)
    (d / "scene_input.json").write_text(json.dumps({"session": "", "images": [], "egomotion": [], "time_us": 1000, "rig_to_centre_m": 1.4}))
    return d
def obs(s):
    return {"step": s, "sim_time": s * 0.05, "ego_status": {"speed_mps": 8.0},
            "pose_estimate": {"x": s * 0.4, "y": 0.0, "yaw_deg": 0.0},
            "nav": {"route_points_ego": [[40.0, 0.0], [50.0, 0.0]]}}
def send(d): conn.sendall((json.dumps(d) + "\\n").encode())
for line in lines:
    cmd = json.loads(line)
    with open(out / "commands.jsonl", "a") as f: f.write(line)
    c = cmd["cmd"]
    if c == "status":
        send({"ok": True, "status": {"access": "sensors", "step": step}})
    elif c == "help":
        send({"ok": True, "commands": {"percept": "look"}, "status": {"access": "sensors", "step": step}})
    elif c == "percept":
        d = write_frame(step)
        send({"ok": True, "observe": obs(step), "frames_dir": str(d), "files": ["CAM_FRONT_full.jpg"], "status": {"access": "sensors", "step": step}})
    elif c == "apply_plan":
        step += int(cmd.get("ticks", 20))
        if step >= 40:
            (out / "result.json").write_text(json.dumps({"benchmark": "alpasim", "status": "completed", "metrics": {"alpasim_score": 1.0}}))
            send({"ok": True, "result": {"reason": "route_end", "ticks_advanced": 20}, "status": {"access": "sensors", "step": step}})
            break
        d = write_frame(step)
        send({"ok": True, "result": {"reason": "ticks", "ticks_advanced": 20}, "observe": obs(step),
              "frames_dir": str(d), "files": ["CAM_FRONT_full.jpg"], "status": {"access": "sensors", "step": step}})
'''


def test_hpc_relay_map_first_alpasim_end_to_end(tmp_path, monkeypatch, flex_service):
    boxes = [{"class": "vehicle", "fwd": 18.0, "left": 0.0, "length_m": 4.5, "width_m": 2.0,
              "yaw_rel_deg": 0.0, "speed_mps": 5.0, "score": 0.9}]
    svc = flex_service(boxes, light_bbox=(780, 200, 804, 260))

    (tmp_path / "fake.py").write_text(FAKE_ALPASIM_SESSION)
    script = tmp_path / "session.sh"
    script.write_text(f'exec {sys.executable} {tmp_path}/fake.py "$@"\n')
    monkeypatch.setitem(hpc_mailbox.SESSION_SCRIPTS, "alpasim", script)

    pool = tmp_path / "pool"
    lane_t = threading.Thread(target=hpc_mailbox.lane, args=(pool, 0), daemon=True)
    lane_t.start()

    session = tmp_path / "local_session"
    session.mkdir()
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    port = hpc_mailbox.free_port()
    remote = hpc_relay.Remote(["bash", "-c"], str(REPO), str(pool), "alpasim_map_test", session, python=sys.executable)
    rc_box = {}

    def run_relay():
        remote.run("start", "0", "alpasim_map_test", stdin=json.dumps({
            "name": "alpasim_map_test", "route": "clipgt-test", "benchmark": "alpasim",
            "env": {"ACCESS": "sensors", "CODE_FULL_RES": "1", "FLEXFUSER": "1"},
        }))
        up = remote.run("ready", "alpasim_map_test")
        assert up["ready"]
        map_layer = hpc_relay.RelayMapLayer.from_env(session, {
            "MAP_FIRST": "1", "MAP_PERCEPTION_ADDR": svc.addr, "MAP_SOURCES": "flexfuser,sam3",
            "MAP_FORMAT": "lanes", "MAP_GATE": "1", "PROBE_MAP_DIR": str(code_dir), "BENCHMARK": "alpasim",
        })
        with open(session / "relay.jsonl", "w") as log:
            hpc_relay.Relay(remote, up["session"], port, log, map_layer=map_layer).serve()
        rc_box["rc"] = remote.run("finish", "alpasim_map_test")["rc"]

    relay_t = threading.Thread(target=run_relay, daemon=True)
    relay_t.start()
    try:
        cli = ProbeClient(f"127.0.0.1:{port}", wait_s=30)
        assert cli.call("status")["status"]["step"] == 0
        h = cli.call("help")
        assert "map=<path>" in h["commands"]

        # Moving without a percept / refined map is refused on the relay side (never sent to cluster)
        refused = cli.call("apply_plan", waypoints=[[5, 0], [10, 0]], target_speed=5, ticks=20, why="test")
        assert not refused["ok"] and "needs map=" in refused["error"]

        # Percept builds the draft map + lights_sheet.png locally on the relay
        p0 = cli.call("percept")
        assert p0["ok"] and isinstance(p0.get("map"), list)
        assert "MAP step=0 DRAFT" in "\n".join(p0["map"])
        assert "lights_sheet.png" in p0["files"]
        assert (Path(p0["frames_dir"]) / "lights_sheet.png").is_file()

        # Refine and save in local code_dir
        monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(code_dir))
        m0 = textmap.load(p0["frames_dir"])
        m0.save(checked="CAM_FRONT, lights_sheet.png checked")

        # Advance 1: accepted, archived as step_00000, returns new draft map for step 20
        r1 = cli.call("apply_plan", waypoints=[[5, 0], [10, 0]], target_speed=5, ticks=20,
                      percept=True, map="map_00000.txt", why="go")
        assert r1["ok"] and "MAP step=20 DRAFT" in "\n".join(r1["map"])
        assert (session / "maps" / "step_00000.txt").is_file()

        # Reusing step 0 map at step 20 is refused on the relay
        stale = cli.call("apply_plan", waypoints=[[5, 0], [10, 0]], target_speed=5, ticks=20,
                         map="map_00000.txt", why="stale")
        assert not stale["ok"] and "is of step 0 and the car is now at step 20" in stale["error"]

        # Refine step 20 and finish
        m20 = textmap.load(r1["frames_dir"])
        m20.save(checked="CAM_FRONT checked")
        r2 = cli.call("apply_plan", waypoints=[[5, 0], [10, 0]], target_speed=5, ticks=20,
                      percept=True, map="map_00020.txt", why="finish")
        assert r2["ok"] and r2["result"]["reason"] == "route_end"

        relay_t.join(timeout=20)
        assert rc_box["rc"] == 0
        assert (session / "maps" / "step_00020.txt").is_file()
        assert json.loads((session / "result.json").read_text())["metrics"]["alpasim_score"] == 1.0
        # Cluster never saw the refused apply_plan calls
        cmds = [json.loads(line)["cmd"] for line in (pool / "sessions" / "alpasim_map_test" / "commands.jsonl").read_text().splitlines()]
        assert cmds == ["status", "status", "help", "percept", "apply_plan", "apply_plan"]
    finally:
        (pool / "stop").write_text("")
        lane_t.join(timeout=10)


def test_eval_plan_cli_modes_overlay_and_save(tmp_path, monkeypatch, capsys):
    from reins.map_lib import eval_plan
    from reins import run as run_mod

    # 1. install_map_library installs eval_plan.py alongside textmap.py
    lib_dir = tmp_path / "lib"
    run_mod.install_map_library(lib_dir, stop_zones=False, tfv6=False, tracks=False, flexfuser=True, compact_docs=True)
    assert (lib_dir / "eval_plan.py").is_file()
    assert "eval_plan.py" in (lib_dir / "README.md").read_text()

    # 2. Build a synthetic frame dir with wide drivable mask + lane + route + dummy camera/image
    fdir = tmp_path / "frame_00010"
    fdir.mkdir()
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    monkeypatch.setenv("CARLA_PROBE_CODE_DIR", str(code_dir))

    # Drivable mask: fwd 0..60 m, left -16..+16 m at 4 px/m; road open in left -4..+4 m
    mask = np.zeros((240, 128), dtype=np.uint8)
    # left_min=-16, ppm=4 -> col = (left - (-16)) * 4; left=-4..+4 -> col 48..80
    mask[:, 48:80] = 1
    np.savez_compressed(fdir / "drivable.npz", mask=mask)
    img = np.full((450, 800, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(fdir / "CAM_FRONT_full.jpg"), img)
    (tmp_path / "cameras.json").write_text(json.dumps({
        "cameras": {
            "CAM_FRONT": {
                "mount": {"x": 1.5, "y": 0.0, "z": 1.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                "intrinsics": {"full_jpg": {"fx": 400.0, "fy": 400.0, "cx": 400.0, "cy": 225.0,
                                            "width": 800, "height": 450}},
            }
        }
    }))
    mdata = {
        "step": 10, "speed_mps": 6.0, "alpasim": True, "compact": True, "save_delta": True,
        "ego": {"front_m": 2.4, "rear_m": 2.4, "half_width_m": 0.95},
        "lane": {"width": 3.5, "path": [[float(x), 0.0] for x in range(0, 45, 5)],
                 "left_lanes": [], "right_lanes": [], "end": "range"},
        "route": [[10.0, 0.0], [20.0, 0.0], [30.0, 0.0], [40.0, 0.0]],
        "objects": [{"id": "V1", "cls": "vehicle", "fwd": 25.0, "left": 3.5,
                     "length_m": 4.5, "width_m": 2.0, "yaw_rel_deg": 0.0, "speed_mps": 0.0, "by": "SAM3"}],
        "lights": [], "cuts": [],
        "drivable": {"file": "drivable.npz", "px_per_m": 4.0, "fwd_min": 0.0, "left_min": -16.0},
    }
    (fdir / "map.json").write_text(json.dumps(mdata))

    # Safe straight plan -> skips overlay in --overlay auto mode
    rc = eval_plan.main([str(fdir), "--speed", "6.0", "--ticks", "20", "--mode", "auto",
                         "--drop", "V1:parked off road", "--checked", "CAM_FRONT: open straight"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "CHECK_PLAN OK" in out
    assert "OVERLAY: skipped" in out
    assert "refined map saved: map=" in out
    assert (code_dir / "map_00010.txt").is_file()

    # Off-mask / tight explicit wps -> triggers automatic overlay PNG
    rc2 = eval_plan.main([str(fdir), "--wps", "[[4,0],[10,2.5],[16,4.2],[22,4.5]]",
                          "--shifts", "0", "--speed", "6.0", "--ticks", "16", "--overlay", "auto"])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "OVERLAY: " in out2 and "skipped" not in out2
    assert (code_dir / "plan_00010_CAM_FRONT.png").is_file()


def test_drive_stateless_lazy_s2_spawn_skips_routine_and_wakes_on_guard(tmp_path, monkeypatch):
    from reins import drive as drive_mod, prompt as prompt_mod, tokopt as tokopt_mod
    from reins.adapters.gemini import Gemini

    session = tmp_path / "sess"
    (session / "frames" / "frame_00006").mkdir(parents=True)
    code = tmp_path / "code"
    code.mkdir()
    agent = Gemini()
    monkeypatch.setattr(agent, "version", lambda: "agy-test")
    monkeypatch.setattr(agent, "environment", lambda home: {})
    monkeypatch.setattr(agent, "prepare", lambda home, work, argv, allowed: None)
    monkeypatch.setattr(agent, "command", lambda home, prompt, model, effort: ["true"])
    monkeypatch.setattr(agent, "stdin", lambda prompt: None)

    preflight_calls = []
    monkeypatch.setattr(drive_mod, "preflight", lambda *a, **kw: preflight_calls.append(a))

    # Case 1: routine scene reaches route_end -> 0 preflights, 0 spawns, 0 S2 tokens
    monkeypatch.setattr(drive_mod, "_probe_call", lambda addr, cmd, **kw: {
        "ok": True,
        "result": {"reason": "route_end", "ticks_advanced": 358, "tfv6_cruise": {"decision_calls": 4}},
        "status": {"step": 358, "ticks_left": 0, "speed_mps": 9.5},
    })
    rc = drive_mod.drive_stateless(
        agent, session, "127.0.0.1:9999", code, "", "gemini-helium-high", "high",
        "PREFIX", max_context=100_000, direct_read=True, lazy_cruise_cmd="flexfuser_cruise",
    )
    assert rc == 0
    assert len(preflight_calls) == 0
    meta = json.loads((session / "driver.json").read_text())
    assert meta["lazy_s2_skipped"] is True
    assert meta["num_spawns"] == 0
    assert meta["token_usage"] == {}

    # Case 2: guard wakes S2 at step 6 -> 1 preflight, spawn_000 starts at wake step with trigger_detail
    session2 = tmp_path / "sess2"
    f6 = session2 / "frames" / "frame_00006"
    f6.mkdir(parents=True)
    (f6 / "s1_plan_overlay.jpg").write_bytes(b"jpg")
    monkeypatch.setattr(drive_mod, "_probe_call", lambda addr, cmd, **kw: {
        "ok": True,
        "frames_dir": str(f6),
        "files": ["CAM_FRONT.jpg", "s1_plan_overlay.jpg"],
        "map": ["MAP step=6 DRAFT", "ROAD: test"],
        "result": {
            "reason": "tfv6_guard:decision_wake",
            "ticks_advanced": 6,
            "tfv6_cruise": {"trigger": "decision_wake", "trigger_detail": "Cyan ribbon cuts right curb"},
        },
        "status": {"step": 6, "ticks_left": 354, "speed_mps": 6.5},
    })

    def fake_run_agent(ag, cmd, env, cwd, transcript, stderr, stdin_text, allowed,
                       timeout=None, usage_out=None, context_file=None):
        transcript.write_text("")
        stderr.write_text("")
        if usage_out is not None:
            usage_out["input_tokens"] = 1234
        # Simulate spawn finishing route_end via step_state.json
        step_state = Path(cwd).parent / "step_state.json"
        step_state.write_text(json.dumps({
            "advances": 1, "command": "apply_plan", "arguments": {"ticks": 16},
            "reply": {"ok": True, "result": {"reason": "route_end", "ticks_advanced": 16}},
        }))
        return 0, [], None

    monkeypatch.setattr(drive_mod, "run_agent", fake_run_agent)
    rc2 = drive_mod.drive_stateless(
        agent, session2, "127.0.0.1:9999", code, "", "gemini-helium-high", "high",
        "PREFIX", max_context=100_000, direct_read=True, lazy_cruise_cmd="flexfuser_cruise",
    )
    assert rc2 == 0
    assert len(preflight_calls) == 1
    suffix = (session2 / "ticks" / "spawn_000_suffix.txt").read_text()
    assert "sim step 6" in suffix
    assert "Cyan ribbon cuts right curb" in suffix
    assert "s1_plan_overlay.jpg" in suffix
    meta2 = json.loads((session2 / "driver.json").read_text())
    assert meta2["lazy_s2_spawn"] is True
    assert meta2["lazy_s2_skipped"] is False
    assert meta2["num_spawns"] == 1

    # Case 3: Gemini direct_read AlpaSim prompt includes MediaResolution tiers + eval_plan.py
    tok = tokopt_mod.parse({"REINS_TOKOPT": "E"})
    p = prompt_mod.build(
        agent, "AlpaSim", "sensors", alpasim_body={"front_m": 2.4, "rear_m": 2.4, "half_width_m": 0.95},
        map_first={"stop_zones": False, "tfv6": False, "flexfuser": True, "tracks": False, "lidar": False},
        tokopt=tok, guarded_cruise=True, guard_mode="decision",
    )
    assert '"MediaResolution": "medium"' in p
    assert '"MediaResolution": "low"' in p
    assert "lib/eval_plan.py" in p


def test_alpasim_burst_clamp_auto_plan_and_code_mode_exec(tmp_path, monkeypatch):
    from reins import alpasim_session, mcp_server, prompt as prompt_mod, tokopt as tokopt_mod
    from reins.adapters.gemini import Gemini

    # 1. AlpaSim soft burst clamp on tight turns & high speed
    alpasim_session.install_stubs()
    AgentCls = alpasim_session.make_agent_class()
    ag = AgentCls()
    ag._ego = {"x": 0.0, "y": 0.0, "yaw": 0.0, "speed": 9.0}
    ag._next_notices = []
    # Tight right turn (R ~ 10 m): ticks=46 -> clamped to 16
    tight_wps = np.array([[4.0, -0.4], [8.0, -2.0], [11.0, -5.0], [13.0, -9.0]], dtype=float)
    assert ag._clamp_apply_plan_ticks(tight_wps, 9.0, 46) == 16
    assert any("clamped 46 -> 16" in n for n in ag._next_notices)
    # High-speed straight/gentle curve (v=21 m/s): ticks=36 -> clamped to 24
    ag._next_notices = []
    fast_wps = np.array([[5.0, 0.0], [12.0, -0.2], [20.0, -0.6], [30.0, -1.2]], dtype=float)
    assert ag._clamp_apply_plan_ticks(fast_wps, 21.0, 36) == 24
    assert any("clamped 36 -> 24" in n for n in ag._next_notices)
    # Moderate-speed straight (v=8 m/s): ticks=30 -> untouched
    ag._next_notices = []
    straight_wps = np.array([[5.0, 0.0], [10.0, 0.0], [15.0, 0.0], [25.0, 0.0]], dtype=float)
    assert ag._clamp_apply_plan_ticks(straight_wps, 8.0, 30) == 30
    assert ag._next_notices == []

    # 2. Option 1: augment_percept_with_auto_plan attaches PLAN_CANDIDATES + plan_auto_CAM_FRONT.jpg on tight turn
    sess = tmp_path / "sess"
    fdir = sess / "frames" / "frame_00012"
    fdir.mkdir(parents=True)
    code_dir = tmp_path / "code"
    code_dir.mkdir()
    mask = np.zeros((240, 128), dtype=np.uint8)
    mask[:, 56:72] = 1  # narrow 4 m corridor -> tight turn will warn and trigger auto overlay
    np.savez_compressed(fdir / "drivable.npz", mask=mask)
    cv2.imwrite(str(fdir / "CAM_FRONT_full.jpg"), np.full((450, 800, 3), 120, dtype=np.uint8))
    (sess / "frames" / "cameras.json").write_text(json.dumps({
        "cameras": {
            "CAM_FRONT": {
                "mount": {"x": 1.5, "y": 0.0, "z": 1.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                "intrinsics": {"full_jpg": {"fx": 400.0, "fy": 400.0, "cx": 400.0, "cy": 225.0,
                                            "width": 800, "height": 450}},
            }
        }
    }))
    (fdir / "map.json").write_text(json.dumps({
        "step": 12, "speed_mps": 7.0, "alpasim": True, "compact": True, "save_delta": True,
        "ego": {"front_m": 2.4, "rear_m": 2.4, "half_width_m": 0.95},
        "lane": {"width": 3.2, "path": [[0.0, 0.0], [6.0, -0.5], [12.0, -3.5], [18.0, -9.0]],
                 "left_lanes": [], "right_lanes": [], "end": "road"},
        "route": [[6.0, -0.5], [12.0, -3.5], [18.0, -9.0]],
        "objects": [], "lights": [], "cuts": [],
        "drivable": {"file": "drivable.npz", "px_per_m": 4.0, "fwd_min": 0.0, "left_min": -16.0},
    }))
    rep = {"ok": True, "frames_dir": str(fdir), "files": ["CAM_FRONT.jpg"], "map": ["MAP step=12 DRAFT"]}
    aug = mcp_server.augment_percept_with_auto_plan(rep)
    assert any(ln.startswith("PLAN_CANDIDATES ") for ln in aug["map"])
    assert "plan_auto_CAM_FRONT.jpg" in aug["files"]
    assert (fdir / "plan_auto_CAM_FRONT.jpg").is_file()

    # 3. Option 2B: confined mcp_carla_exec sandbox
    dt_pre = mcp_server.DriverTools(sess, "127.0.0.1:1", code_dir, preflight=True, code_mode=True)
    with pytest.raises(PermissionError, match="tool unavailable"):
        dt_pre.call("exec", {"code": "print(1)"})

    dt = mcp_server.DriverTools(sess, "127.0.0.1:1", code_dir, preflight=False, auto_plan=True, code_mode=True)
    assert any(t["name"] == "exec" for t in dt.tools())

    for bad in ("import os", "from pathlib import Path", "x = ().__class__.__mro__", "open('/etc/passwd')"):
        with pytest.raises((PermissionError, NameError)):
            dt.call("exec", {"code": bad})

    # Batched script + single apply_plan succeeds; 2nd advancing probe inside same exec is refused
    probe_calls = []

    class FakeClient:
        def __init__(self, addr): pass
        def call(self, command, **kwargs):
            probe_calls.append((command, kwargs))
            return {"ok": True, "result": {"reason": "ticks", "ticks_advanced": 16},
                    "frames_dir": str(fdir), "files": ["CAM_FRONT.jpg"], "map": ["MAP step=28 DRAFT"],
                    "status": {"step": 28}}
        def close(self): pass

    monkeypatch.setattr(mcp_server, "ProbeClient", FakeClient)
    (code_dir / "helper.py").write_text("print('CHECK_PLAN OK')\n")
    out_blocks = dt.call("exec", {"code": (
        "res = carla.run_script('helper.py')\n"
        "print('got:', res.strip())\n"
        "if 'CHECK_PLAN OK' in res:\n"
        "    r = carla.probe('apply_plan', waypoints=[[5,0],[10,0]], target_speed=6.0, ticks=16, map='draft', why='ok')\n"
        "    print('next_step:', r['status']['step'])\n"
    )})
    joined = "\n".join(b.get("text", "") for b in out_blocks)
    assert "got: CHECK_PLAN OK" in joined
    assert "next_step: 28" in joined
    assert "PLAN_CANDIDATES" in joined
    assert len(probe_calls) == 1

    with pytest.raises(PermissionError, match="at most 1 advancing"):
        dt.call("exec", {"code": (
            "carla.probe('apply_plan', waypoints=[[5,0],[10,0]], target_speed=6.0, ticks=16, map='draft', why='1')\n"
            "carla.probe('apply_plan', waypoints=[[5,0],[10,0]], target_speed=6.0, ticks=16, map='draft', why='2')\n"
        )})

    # 4. Prompt wires both auto_plan and code_mode notes for Gemini
    tok = tokopt_mod.parse({"REINS_TOKOPT": "B,direct_read,auto_plan,code_mode,max_context=100000"})
    assert tok.auto_plan and tok.code_mode
    p = prompt_mod.build(
        Gemini(), "AlpaSim", "sensors", alpasim_body={"front_m": 2.4, "rear_m": 2.4, "half_width_m": 0.95},
        map_first={"stop_zones": False, "tfv6": False, "flexfuser": True, "tracks": False, "lidar": False},
        tokopt=tok, guarded_cruise=True, guard_mode="decision",
    )
    assert "PLAN_CANDIDATES" in p and "plan_auto_CAM_FRONT.jpg" in p and "mcp_carla_exec" in p
    assert "--overlay\", \"auto\"" in p and "OVERLAY: skipped" in p


def test_v10a_highway_speed_and_queue_stall_guards(tmp_path):
    """v10a: evaluate_frame preserves highway speed > 14 m/s & renders curve overlay; stall_ticks_queue distinguishes traffic queues from empty-road phantom stalls."""
    from reins import tfv6_guard
    from reins.map_lib import eval_plan

    # 1. Highway speed (> 14 m/s) is NOT capped down to 14.0 m/s in evaluate_frame
    fdir = tmp_path / "frame_00020"
    fdir.mkdir()
    mask = np.zeros((240, 128), dtype=np.uint8)
    mask[:, 48:80] = 1
    np.savez_compressed(fdir / "drivable.npz", mask=mask)
    cv2.imwrite(str(fdir / "CAM_FRONT_full.jpg"), np.full((450, 800, 3), 120, dtype=np.uint8))
    (tmp_path / "cameras.json").write_text(json.dumps({
        "cameras": {
            "CAM_FRONT": {
                "mount": {"x": 1.5, "y": 0.0, "z": 1.5, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
                "intrinsics": {"full_jpg": {"fx": 400.0, "fy": 400.0, "cx": 400.0, "cy": 225.0,
                                            "width": 800, "height": 450}},
            }
        }
    }))
    (fdir / "map.json").write_text(json.dumps({
        "step": 20, "speed_mps": 24.0, "alpasim": True, "compact": True, "save_delta": True,
        "ego": {"front_m": 2.4, "rear_m": 2.4, "half_width_m": 0.95},
        "lane": {"width": 3.5, "path": [[float(x), 0.0] for x in range(0, 60, 5)],
                 "left_lanes": [], "right_lanes": [], "end": "range"},
        "route": [[10.0, 0.0], [30.0, 0.0], [55.0, 0.0]],
        "objects": [], "lights": [], "cuts": [],
        "drivable": {"file": "drivable.npz", "px_per_m": 4.0, "fwd_min": 0.0, "left_min": -16.0},
    }))
    res = eval_plan.evaluate_frame(str(fdir), ticks=16, overlay_mode="auto")
    assert "auto v=24.0m/s" in res["lines"][0]
    assert res["overlay_path"] is None

    # 2. stall_ticks_queue: stopped behind a real lead car does NOT wake at 60 ticks; empty-road stall DOES wake at 60 ticks
    cfg = {**tfv6_guard.DECISION_GUARD_CFG, **tfv6_guard.ALPASIM_GUARD_OVERRIDES}
    lead_car = {"class": "vehicle", "fwd": 8.0, "left": 0.2, "length_m": 4.5, "width_m": 1.9, "speed_mps": 0.0, "score": 0.85}
    trig_q, _ = tfv6_guard.evaluate_guards({"boxes": [lead_car], "bev_hazards": {}}, speed_mps=0.05, cruise_stall_ticks=120, nav_maneuver=None, cfg=cfg)
    assert trig_q is None
    trig_empty, _ = tfv6_guard.evaluate_guards({"boxes": [], "bev_hazards": {}}, speed_mps=0.05, cruise_stall_ticks=60, nav_maneuver=None, cfg=cfg)
    assert trig_empty == "stalled"

    # 3. v10b: 90-deg turn keeps best route* candidate even when straight lane* sorts first, and adds ±1.0 m wide shifts
    fdir2 = tmp_path / "frame_00030"
    fdir2.mkdir()
    np.savez_compressed(fdir2 / "drivable.npz", mask=mask)
    cv2.imwrite(str(fdir2 / "CAM_FRONT_full.jpg"), np.full((450, 800, 3), 120, dtype=np.uint8))
    (fdir2 / "map.json").write_text(json.dumps({
        "step": 30, "speed_mps": 5.0, "alpasim": True, "compact": True, "save_delta": True,
        "ego": {"front_m": 2.4, "rear_m": 2.4, "half_width_m": 1.05},
        "lane": {"width": 3.5, "path": [[float(x), 0.0] for x in range(0, 40, 5)],
                 "left_lanes": [], "right_lanes": [], "end": "range"},
        "route": [[8.0, -0.5], [14.0, -4.5], [16.0, -12.0], [16.0, -22.0]],
        "objects": [], "lights": [], "cuts": [],
        "drivable": {"file": "drivable.npz", "px_per_m": 4.0, "fwd_min": 0.0, "left_min": -16.0},
    }))
    res2 = eval_plan.evaluate_frame(str(fdir2), ticks=16, overlay_mode="auto")
    joined2 = "\n".join(res2["lines"])
    assert any("route" in ln for ln in res2["lines"][1:]), f"route hidden: {joined2}"
    assert res2["overlay_path"] is not None

    # 4. v10b: predict_ttc_hazard uses actual ego_half_w=1.08 on AlpaSim and catches parked car sideswipes
    parked = {"class": "parking", "fwd": 5.0, "left": 1.98, "length_m": 4.4, "width_m": 1.90, "speed_mps": 0.0, "yaw_rel_deg": 0.0, "score": 0.85}
    wps = np.array([[2.0, 0.0], [6.0, 0.0], [12.0, 0.0]])
    hit_wide = tfv6_guard.predict_ttc_hazard(wps, 6.0, [parked], cfg, ego_half_l=2.69, ego_half_w=1.08)
    assert hit_wide is not None

    # 5. v10d: bev_offroad routes through S1.5 vet (no hard-wake on night scaffolding noise), and highway off_route vets via S1.5
    from reins import hpc_relay
    assert cfg["bev_offroad_hard_m"] == 0.0
    assert not tfv6_guard.is_bev_offroad_hard({"bev_hazards": {"first_offroad_m": 4.0}}, 11.4, cfg)
    assert cfg["off_route_vet_fast_mps"] == 18.0
    assert "tfv6_guard:vet_off_route" in hpc_relay._SOFT_VET_REASONS
    # Tight 90-deg turn flags < 0.75 m road edge margin so wider arcs rank first
    from reins.map_lib import textmap
    m2 = textmap.load(str(fdir2))
    # Place tight curb at right edge 0.55 m away from a tight turn
    tight_cuts = [{"fwd": float(x), "road": [-1.55, 6.0]} for x in range(2, 24, 2)]
    m2.data["drivable"] = None
    m2.data["cuts"] = tight_cuts
    chk_tight = m2.check_plan([[3.0, -0.3], [6.0, -1.5], [8.5, -4.0], [10.0, -7.5], [10.5, -12.0]], target_speed=4.5, ticks=16)
    assert "tight road edge margin" in chk_tight



