"""FlexFuser on AlpaSim: the driver's scene module and the message recorder, without the model."""

import importlib.util
import types
from pathlib import Path

import numpy as np
import pytest

from reins import alpasim_session as al

SCENE = Path(al.__file__).parent / "driver_lib_alpasim" / "scene.py"
CLASSES = ["background", "road", "walkway", "centerline", "obstacle", "vehicle", "walker"]


@pytest.fixture
def scene():
    spec = importlib.util.spec_from_file_location("flex_scene", SCENE)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _map():
    """Road from 8 m right to 4 m left of the ego, a centreline 1 m to the left and one 2.6 m to the right."""
    s = {"labels": np.zeros((256, 256), np.int8), "classes": CLASSES, "fwd_min": -1.5, "left_min": -32.0, "px_per_m": 4.0, "objects": []}
    col = lambda left: int((left + 32.0) * 4)  # noqa: E731
    s["labels"][:, col(-8):col(4)] = 1
    s["labels"][:, col(1.0)] = 3
    s["labels"][:, col(-2.6)] = 3
    return s


def test_map_rows_run_forward_and_columns_to_the_left(scene):
    s = _map()
    assert scene.is_road(s, 10, 3) and scene.is_road(s, 10, -7)
    assert not scene.is_road(s, 10, 7) and not scene.is_road(s, -5, 0) and not scene.is_road(s, 100, 0)


def test_your_lane_is_the_nearest_centreline(scene):
    lane = scene.centrelines(_map())
    assert lane["n_lines"] == 2
    assert lane["centre_left"] == pytest.approx(1.1, abs=0.15) and abs(lane["heading_deg"]) < 0.5


def test_nearest_point_of_a_car_alongside(scene):
    o = {"fwd": 0.0, "left": 3.5, "yaw_rel_deg": 0.0, "length_m": 4.6, "width_m": 2.0}
    assert scene._nearest_point(o) == (0.0, 2.5)


def _msg(t, kind):
    raw = types.SimpleNamespace(SerializeToString=lambda: f"{kind}{t}".encode())
    if kind == "img":
        raw.camera_image = types.SimpleNamespace(logical_id=al.FRONT, frame_end_us=t)
    else:
        raw.trajectory = types.SimpleNamespace(poses=[types.SimpleNamespace(timestamp_us=t)])
    return raw


def test_scene_input_has_the_frame_one_second_back_and_no_future_pose():
    import base64
    r = al.Recorder()
    for t in range(0, 5_000_001, 100_000):
        r._image(_msg(t, "img"))
        r._egomotion(_msg(t, "ego"))
    out = r.scene_input(4_900_000, 4_900_000, 1.4)
    assert [base64.b64decode(i) for i in out["images"]] == [b"img3900000", b"img4900000"]
    ego = [base64.b64decode(i) for i in out["egomotion"]]
    assert ego[-1] == b"ego4900000" and len(ego) < 30
    assert "route" not in out


def test_centrelines_quadratic_fit_on_gentle_curve_and_rejects_y_fork(scene):
    # Gentle R=50 m curve with ego dead-centre and aligned (left=0, heading=0 at fwd=0).
    s = {"labels": np.zeros((256, 256), np.int8), "classes": CLASSES,
         "fwd_min": -1.5, "left_min": -32.0, "px_per_m": 4.0, "objects": []}
    for r in range(256):
        f = (r + 0.5) / 4.0 - 1.5
        if 1.0 <= f <= 26.0:
            left = 50.0 - (50.0 ** 2 - f ** 2) ** 0.5
            c = int((left + 32.0) * 4.0)
            s["labels"][r, c] = 3
    lane = scene.centrelines(s)
    assert lane["centre_left"] is not None
    assert abs(lane["centre_left"]) < 0.25
    assert abs(lane["heading_deg"]) < 3.0

    # Y-fork junction merging two diverging branches into one 8-connected component -> rejected by RMSE.
    fork = {"labels": np.zeros((256, 256), np.int8), "classes": CLASSES,
            "fwd_min": -1.5, "left_min": -32.0, "px_per_m": 4.0, "objects": []}
    for r in range(256):
        f = (r + 0.5) / 4.0 - 1.5
        if 2.0 <= f <= 10.0:
            fork["labels"][r, int(32.0 * 4.0)] = 3
        elif 10.0 < f <= 25.0:
            dl = 0.35 * (f - 10.0)
            fork["labels"][r, int((dl + 32.0) * 4.0)] = 3
            fork["labels"][r, int((-dl + 32.0) * 4.0)] = 3
    assert scene.centrelines(fork)["n_lines"] == 0

    # Missing centerline class does not crash.
    no_cl = {**s, "classes": ["background", "road"]}
    assert scene.centrelines(no_cl)["n_lines"] == 0


def test_centrelines_far_field_uses_linear_fit_not_quadratic(scene):
    # Far-field only (fwd 10..24 m, e.g. occluded by lead car) with 0.25 m quantization noise.
    # Quadratic extrapolation back to fwd=0 would blow up left0; linear fallback must be used.
    s = {"labels": np.zeros((256, 256), np.int8), "classes": CLASSES,
         "fwd_min": -1.5, "left_min": -32.0, "px_per_m": 4.0, "objects": []}
    rng = np.random.default_rng(7)
    for r in range(256):
        f = (r + 0.5) / 4.0 - 1.5
        if 10.0 <= f <= 24.0:
            left = 0.0 + float(rng.normal(0.0, 0.15))
            c = int((left + 32.0) * 4.0)
            s["labels"][r, c] = 3
    lane = scene.centrelines(s)
    assert lane["n_lines"] == 1
    assert lane["lines"][0]["fwd_from"] >= 10.0
    assert lane["lines"][0]["curvature"] == 0.0
    assert abs(lane["lines"][0]["left0"]) < 0.35


def test_scene_post_guards_missing_input_and_non_dict(scene, tmp_path, monkeypatch):
    assert scene.HTTP_TIMEOUT_S < 120
    monkeypatch.setenv("CARLA_PROBE_PERCEPTION_ADDR", "127.0.0.1:9")
    with pytest.raises(RuntimeError, match="scene_input.json"):
        scene._post(str(tmp_path), 0.3)
    (tmp_path / "scene_input.json").write_text("[1, 2, 3]")
    with pytest.raises(RuntimeError, match="JSON object"):
        scene._post(str(tmp_path), 0.3)


def test_flexfuser_server_config_safety_box_names_vram_clear_and_http(tmp_path, monkeypatch):
    import base64
    import contextlib
    import http.client
    import io
    import json
    import sys
    import threading
    from http.server import ThreadingHTTPServer

    from reins import flexfuser_server as ff

    # 1. _load_config checks existence upfront, rejects ${...}, escapes Hydra overrides,
    # and passes overrides to BOTH compose() and finalize_evaluation()
    missing = tmp_path / "missing.pth"
    with pytest.raises(FileNotFoundError):
        ff._load_config(str(missing))

    weird_dir = tmp_path / "dir'with\\and,brackets[1]"
    weird_dir.mkdir()
    ckpt = weird_dir / "model.pth"
    ckpt.write_bytes(b"ckpt")
    with pytest.raises(FileNotFoundError, match="sensor_rig_nurec.yaml"):
        ff._load_config(str(ckpt))
    rig = weird_dir / "sensor_rig_nurec.yaml"
    rig.write_text("rig: test\n")

    seen_compose_overrides = []
    seen_finalize_overrides = []
    fake_cfg = types.SimpleNamespace(policy_config=types.SimpleNamespace(
        evaluation_checkpoint_files=[], evaluation_sensor_rig_file="",
    ))

    def fake_compose(config_name, overrides=None):
        seen_compose_overrides.append(list(overrides or []))
        return fake_cfg

    def fake_finalize(cfg, schema, ov):
        seen_finalize_overrides.append(list(ov or []))
        assert ov, "finalize_evaluation must receive non-empty overrides so config.yaml cannot clobber paths"
        return cfg

    monkeypatch.setitem(sys.modules, "hydra", types.SimpleNamespace(
        compose=fake_compose,
        initialize_config_dir=lambda config_dir, version_base=None: contextlib.nullcontext(),
    ))
    monkeypatch.setitem(sys.modules, "py123d_garage", types.ModuleType("py123d_garage"))
    monkeypatch.setitem(sys.modules, "py123d_garage.common", types.ModuleType("py123d_garage.common"))
    monkeypatch.setitem(sys.modules, "py123d_garage.common.config_help", types.SimpleNamespace(
        CONFIG_PATH="/fake",
        register_schema=lambda name, schema: None,
        finalize_evaluation=fake_finalize,
    ))
    monkeypatch.setitem(sys.modules, "py123d_garage.config", types.ModuleType("py123d_garage.config"))
    monkeypatch.setitem(sys.modules, "py123d_garage.config.schema", types.ModuleType("py123d_garage.config.schema"))
    monkeypatch.setitem(sys.modules, "py123d_garage.config.schema.evaluation", types.ModuleType("py123d_garage.config.schema.evaluation"))
    monkeypatch.setitem(sys.modules, "py123d_garage.config.schema.evaluation.alpasim_config", types.SimpleNamespace(
        AlpasimBenchmarkConfig=object,
    ))

    got_ckpt, got_cfg = ff._load_config(str(ckpt))
    assert got_ckpt == ckpt.resolve()
    assert got_cfg is fake_cfg
    expected_ckpt_q = "'" + str(ckpt.resolve()).replace("\\", "\\\\").replace("'", "\\'") + "'"
    expected_rig_q = "'" + str(rig.resolve()).replace("\\", "\\\\").replace("'", "\\'") + "'"
    expected_overrides = [
        f"policy_config.evaluation_checkpoint_files=[{expected_ckpt_q}]",
        f"policy_config.evaluation_sensor_rig_file={expected_rig_q}",
    ]
    assert "\\'" in expected_ckpt_q and "\\\\" in expected_ckpt_q
    assert seen_compose_overrides == [expected_overrides]
    assert seen_finalize_overrides == [expected_overrides]

    interp_dir = tmp_path / "${oc.env:HOME}"
    interp_dir.mkdir()
    interp_ckpt = interp_dir / "model.pth"
    interp_ckpt.write_bytes(b"x")
    (interp_dir / "sensor_rig_nurec.yaml").write_text("rig: x\n")
    with pytest.raises(ValueError, match="OmegaConf interpolation"):
        ff._load_config(str(interp_ckpt))

    # 2. FlexFuser.scene() handles unknown class ID, score_min: null, labels.T/-d, and clears _predictions
    class FakeTensor:
        def __init__(self, arr):
            self._arr = arr

        def argmax(self, axis):
            return FakeTensor(self._arr.argmax(axis=axis))

        def to(self, _dev):
            return self

        def numpy(self):
            return self._arr

    class FakeMsg:
        def __init__(self, session_uuid=""):
            self.session_uuid = session_uuid

        @classmethod
        def FromString(cls, b):
            return cls()

    pb = types.SimpleNamespace(
        DriveSessionRequest=FakeMsg,
        RolloutEgoTrajectory=FakeMsg,
        RolloutCameraImage=FakeMsg,
        DriveSessionCloseRequest=FakeMsg,
    )
    monkeypatch.setitem(sys.modules, "alpasim_grpc", types.ModuleType("alpasim_grpc"))
    monkeypatch.setitem(sys.modules, "alpasim_grpc.v0", types.ModuleType("alpasim_grpc.v0"))
    monkeypatch.setitem(sys.modules, "alpasim_grpc.v0.egodriver_pb2", pb)

    srv = ff.FlexFuser.__new__(ff.FlexFuser)
    srv.name = "model.pth"
    srv.lock = threading.Lock()
    srv._predictions = None
    srv.grid = types.SimpleNamespace(bev_pixels_per_meter=4.0, bev_min_x_m=0.0, bev_min_y_m=-32.0)
    srv.offsets = [0]
    srv.policy = object()

    logits = np.zeros((1, 7, 6, 8), dtype=np.float32)  # [B, C, left=6, fwd=8]
    logits[0, 3, 2, 5] = 10.0                          # centerline at left_idx=2, fwd_idx=5
    rows = np.array([[40.0, 128.0, 16.0, 8.0, 0.0, 5.0, 99.0, 0.9]], dtype=np.float32)

    class FakeDriver:
        def start_session(self, req, ctx): pass
        def submit_egomotion_observation(self, req, ctx): pass
        def submit_image_observation(self, req, ctx): pass
        def _get_session(self, sid, ctx): return types.SimpleNamespace(ego_pose_local=None)
        def close_session(self, req, ctx): pass

        def _replan(self, policy, session, sid, pose, t_us, offsets):
            srv._predictions = types.SimpleNamespace(
                current_frame=lambda: types.SimpleNamespace(
                    boxes=types.SimpleNamespace(pred_bounding_box_image_system=[rows]),
                    bev_semantic=[FakeTensor(logits[0])],
                )
            )

    srv.driver = FakeDriver()
    b64 = base64.b64encode(b"x").decode()
    out = srv.scene({"session": b64, "egomotion": [b64], "images": [b64], "time_us": 100,
                     "rig_to_centre_m": 1.5, "score_min": None})
    assert srv._predictions is None                           # GPU tensors released
    assert out["boxes"][0]["class"] == "99"                   # BOX_NAMES.get fallback
    assert out["boxes"][0]["fwd"] == pytest.approx(8.5)       # 40/4 + 0 - 1.5
    labels = np.load(io.BytesIO(base64.b64decode(out["bev"]["labels_npy_b64"])), allow_pickle=False)
    assert labels.shape == (8, 6) and labels[5, 2] == 3       # transposed to [fwd, left]

    # 2b. FlexFuser.scene() sets thread-local CUDA device on worker threads when device == "cuda:N"
    cuda_events = []
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(set_device=lambda dev: cuda_events.append((threading.get_ident(), "set_device", dev)))
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    orig_replan = srv.driver._replan

    def recording_replan(*a, **kw):
        cuda_events.append((threading.get_ident(), "replan", srv.device))
        return orig_replan(*a, **kw)

    srv.driver._replan = recording_replan
    srv.device = "cuda:1"
    worker_tid = []

    def _run_in_worker():
        worker_tid.append(threading.get_ident())
        srv.scene({"session": b64, "egomotion": [b64], "images": [b64], "time_us": 100, "rig_to_centre_m": 1.5})

    wt = threading.Thread(target=_run_in_worker)
    wt.start()
    wt.join()
    assert cuda_events == [(worker_tid[0], "set_device", "cuda:1"), (worker_tid[0], "replan", "cuda:1")]
    srv.device = ""
    srv.driver._replan = orig_replan

    # 3. HTTP handler checks: /health, path validation, Content-Length bounds, empty {} KeyError compat
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), ff.make_handler(srv))
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/health")
        r = conn.getresponse()
        health = json.loads(r.read())
        assert r.status == 200 and health["ok"] is True and health["model"] == "flexfuser"

        conn.request("POST", "/badpath", body=b"{}", headers={"Content-Length": "2"})
        r = conn.getresponse(); r.read()
        assert r.status == 404

        conn.request("POST", "/scene", body=b"{}", headers={"Content-Length": "notanint"})
        r = conn.getresponse(); r.read()
        assert r.status == 400

        conn.request("POST", "/scene", headers={"Content-Length": str(ff.MAX_BODY_BYTES + 1)})
        r = conn.getresponse(); r.read()
        assert r.status == 413

        conn.request("POST", "/scene", body=b"{}", headers={"Content-Length": "2"})
        r = conn.getresponse()
        err = r.read()
        assert r.status == 500 and b"rig_to_centre_m" in err
        conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
