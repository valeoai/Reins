"""Unit tests for reins/perception_server.py, reins/tfv6_server.py, and reins/perception_client.py.

Uses lightweight stubs for torch, cv2, and lead.* so the HTTP handlers, health contract, proxy
error codes, input validation, segmentation masking, and client error handling can all be verified
without a GPU or heavy ML dependencies.
"""
from __future__ import annotations

import base64
import contextlib
import enum
import http.client
import io
import json
import socket
import sys
import threading
import types
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest

from reins.perception_client import PerceptionClient


def _fake_tensor_cls():
    class FakeTensor:
        def __init__(self, arr):
            self._arr = np.asarray(arr)

        def cpu(self):
            return self

        def float(self):
            return FakeTensor(self._arr.astype(np.float32))

        def to(self, *_a, **_k):
            return self

        def numpy(self):
            return self._arr

        def argmax(self, axis=0):
            return FakeTensor(np.argmax(self._arr, axis=axis))

        def tolist(self):
            return self._arr.tolist()

        def clone(self):
            return FakeTensor(self._arr.copy())

        def clamp(self, min=None, max=None):
            a = self._arr
            if min is not None:
                a = np.maximum(a, min)
            if max is not None:
                a = np.minimum(a, max)
            return FakeTensor(a)

        def __getitem__(self, idx):
            v = self._arr[idx]
            return FakeTensor(v) if isinstance(v, np.ndarray) else v

        def __setitem__(self, idx, val):
            self._arr[idx] = val

        def __float__(self):
            return float(self._arr)

        def __len__(self):
            return len(self._arr)

    return FakeTensor


def _install_ml_stubs(monkeypatch=None, bf16_supported=True, cuda_available=True):
    FakeTensor = _fake_tensor_cls()
    torch_mod = types.ModuleType("torch")
    torch_mod.int8 = np.int8
    torch_mod.float32 = np.float32
    torch_mod.float16 = "float16"
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.inference_mode = lambda: (lambda fn: fn)
    torch_mod.device = lambda d: d
    torch_mod.zeros = lambda shape, device=None: FakeTensor(np.zeros(shape, dtype=np.float32))
    torch_mod.tensor = lambda data, dtype=None, device=None: FakeTensor(np.asarray(data, dtype=np.float32))
    torch_mod.argsort = lambda t, descending=False: FakeTensor(
        np.argsort(np.asarray(t._arr if isinstance(t, FakeTensor) else t))[::-1 if descending else 1]
    )
    autocast_calls = []

    def _autocast(dev_type, dtype=None):
        autocast_calls.append((dev_type, dtype))
        return contextlib.nullcontext()

    torch_mod.autocast = _autocast
    torch_mod._autocast_calls = autocast_calls
    cuda_ns = types.SimpleNamespace(
        is_available=lambda: cuda_available,
        is_bf16_supported=lambda: bf16_supported,
        is_initialized=lambda: False,
        device=lambda d: contextlib.nullcontext(),
        empty_cache=lambda: None,
    )
    torch_mod.cuda = cuda_ns

    cv2_mod = types.ModuleType("cv2")
    cv2_mod.IMREAD_COLOR = 1
    cv2_mod.COLOR_BGR2RGB = 4

    def _imdecode(arr, _flag):
        raw = bytes(arr.tolist() if hasattr(arr, "tolist") else arr)
        if raw.startswith(b"VALIDIMG:"):
            parts = raw.decode().split(":")
            h, w = int(parts[1]), int(parts[2])
            return np.zeros((h, w, 3), dtype=np.uint8)
        return None

    cv2_mod.imdecode = _imdecode
    cv2_mod.cvtColor = lambda img, _code: img[..., ::-1].copy()

    class _BoxClass(enum.Enum):
        CAR = 0
        PEDESTRIAN = 1

    class _BevClass(enum.Enum):
        NONE = 0
        ROAD = 1
        VEHICLE = 2

    lead_mod = types.ModuleType("lead")
    lead_common = types.ModuleType("lead.common")
    lead_common.common_utils = types.SimpleNamespace(fov_crop=lambda x, *_a, **_k: x)
    lead_const = types.ModuleType("lead.common.constants")
    lead_const.TransfuserBoundingBoxClass = _BoxClass
    lead_const.TransfuserBEVSemanticClass = _BevClass
    lead_inf = types.ModuleType("lead.inference")
    lead_ol_cfg = types.ModuleType("lead.inference.config_open_loop")
    lead_ol_cfg.OpenLoopConfig = lambda **k: types.SimpleNamespace(**k)
    lead_ol = types.ModuleType("lead.inference.open_loop_inference")
    lead_ol.OpenLoopInference = object
    lead_tr = types.ModuleType("lead.training")
    lead_tr_cfg = types.ModuleType("lead.training.config_training")
    lead_tr_cfg.TrainingConfig = lambda d: types.SimpleNamespace(**d)

    mods = {
        "torch": torch_mod,
        "cv2": cv2_mod,
        "lead": lead_mod,
        "lead.common": lead_common,
        "lead.common.constants": lead_const,
        "lead.inference": lead_inf,
        "lead.inference.config_open_loop": lead_ol_cfg,
        "lead.inference.open_loop_inference": lead_ol,
        "lead.training": lead_tr,
        "lead.training.config_training": lead_tr_cfg,
    }
    saved = {k: sys.modules.get(k) for k in list(mods) + ["reins.perception_server", "reins.tfv6_server"]}
    sys.modules.update(mods)
    sys.modules.pop("reins.perception_server", None)
    sys.modules.pop("reins.tfv6_server", None)
    return saved, FakeTensor, torch_mod


def _restore_mods(saved):
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


def _start_server(handler_cls):
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    addr = f"127.0.0.1:{srv.server_address[1]}"
    return srv, addr


def _unused_addr():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"127.0.0.1:{s.getsockname()[1]}"


def _http_req(addr, method, path, body=None, headers=None):
    host, port = addr.split(":")
    conn = http.client.HTTPConnection(host, int(port), timeout=5)
    conn.request(method, path, body=body, headers=headers or {})
    resp = conn.getresponse()
    raw = resp.read()
    conn.close()
    return resp.status, json.loads(raw)


def _valid_img_b64(h=8, w=12):
    return base64.b64encode(f"VALIDIMG:{h}:{w}".encode()).decode()


def test_tfv6_health_scene_and_validation():
    saved, FakeTensor, _torch = _install_ml_stubs()
    try:
        import reins.tfv6_server as tfv6

        class FakeModel:
            checkpoint = "/tmp/checkpoints/visiononly_resnet34/"
            lock = threading.Lock()

            def scene(self, bgr, score_min=0.3):
                assert bgr.shape == (8, 12, 3)
                assert score_min == pytest.approx(0.4)
                return {
                    "boxes": [{"class": "car", "fwd": 10.0, "left": 0.0, "yaw_rel_deg": 0.0,
                               "length_m": 4.5, "width_m": 2.0, "speed_mps": 3.0, "braking": False, "score": 0.9}],
                    "bev": {"classes": tfv6.BEV_NAMES, "shape": [4, 4],
                            "labels_npy_b64": tfv6._npy_b64(np.zeros((4, 4), dtype=np.int8))},
                }

        srv, addr = _start_server(tfv6.make_handler(FakeModel()))
        try:
            code, health = _http_req(addr, "GET", "/health")
            assert code == 200
            assert health["ok"] is True and health["model"] == "tfv6"
            assert health["checkpoint"] == "visiononly_resnet34"

            payload = json.dumps({"image_b64": _valid_img_b64(), "score_min": 0.4}).encode()
            code, out = _http_req(addr, "POST", "/scene", body=payload,
                                  headers={"Content-Type": "application/json", "Content-Length": str(len(payload))})
            assert code == 200 and out["ok"] is True and len(out["boxes"]) == 1

            # Undecodable image -> 400
            bad_img = json.dumps({"image_b64": base64.b64encode(b"not-an-image").decode()}).encode()
            code, err = _http_req(addr, "POST", "/scene", body=bad_img,
                                  headers={"Content-Type": "application/json", "Content-Length": str(len(bad_img))})
            assert code == 400 and err["ok"] is False

            # Non-finite score_min -> 400
            bad_sc = json.dumps({"image_b64": _valid_img_b64(), "score_min": "nan"}).encode()
            code, err = _http_req(addr, "POST", "/scene", body=bad_sc,
                                  headers={"Content-Type": "application/json", "Content-Length": str(len(bad_sc))})
            assert code == 400 and err["ok"] is False

            # Negative / oversized Content-Length -> 400 / 413
            code, _ = _http_req(addr, "POST", "/scene", body=b"", headers={"Content-Length": "-5"})
            assert code == 400
            code, _ = _http_req(addr, "POST", "/scene", body=b"",
                                headers={"Content-Length": str(tfv6.MAX_BODY_BYTES + 1)})
            assert code == 413
        finally:
            srv.shutdown()
            srv.server_close()

        # TFv6.scene holds self.lock while calling _rgb() and inf.forward()
        lock_states = []
        inst = object.__new__(tfv6.TFv6)
        inst.device = "cpu"
        inst.cfg = types.SimpleNamespace(horizontal_fov_reduction=0, num_used_cameras=6,
                                         num_available_cameras=6, used_cameras=[True] * 6,
                                         num_radar_sensors=1, num_radar_points_per_sensor=1)
        inst.lock = threading.Lock()
        orig_rgb = inst._rgb

        def checked_rgb(bgr):
            lock_states.append(("rgb", inst.lock.locked()))
            return orig_rgb(bgr)

        inst._rgb = checked_rgb
        inst.inf = types.SimpleNamespace(forward=lambda _d: (
            lock_states.append(("forward", inst.lock.locked())),
            types.SimpleNamespace(pred_bounding_box_vehicle_system=[], pred_bev_semantic=None),
        )[1])
        inst.scene(np.zeros((4, 6, 3), dtype=np.uint8))
        assert lock_states == [("rgb", True), ("forward", True)]
    finally:
        _restore_mods(saved)


def test_tfv6_cuda_visible_devices_bounds_check(monkeypatch):
    saved, _, _ = _install_ml_stubs()
    try:
        import reins.tfv6_server as tfv6
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
        assert tfv6._resolve_cuda_visible_devices("cuda:1") == "cuda:0"
        assert tfv6.os.environ["CUDA_VISIBLE_DEVICES"] == "5"

        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
        with pytest.raises(SystemExit):
            tfv6._resolve_cuda_visible_devices("cuda:2")
    finally:
        _restore_mods(saved)


def test_perception_server_health_scene_proxy_and_client(tmp_path):
    saved, _, _ = _install_ml_stubs()
    try:
        import reins.perception_server as ps
        import reins.tfv6_server as tfv6

        class FakeModels:
            depth_model_name = "test/depth"
            segment_model_name = "facebook/sam3"
            open_vocab = True

            def depth(self, rgb, f_px=None):
                return np.full(rgb.shape[:2], 12.5, dtype=np.float32)

            def segment(self, rgb, prompts):
                lab = np.zeros(rgb.shape[:2], dtype=np.int32)
                lab[1:4, 2:5] = 1
                return lab, [{"id": 1, "label": (prompts or ["car"])[0], "score": 0.9, "area": 9, "bbox": [2, 1, 4, 3]}]

        class FakeTFv6:
            checkpoint = "/tmp/ckpt_tfv6"
            lock = threading.Lock()

            def scene(self, bgr, score_min=0.3):
                return {"boxes": [], "bev": None}

        # 1. No tfv6 configured: scene_configured=False, /scene returns 404
        p_srv1, p_addr1 = _start_server(ps.make_handler(FakeModels(), tfv6_addr=""))
        try:
            code, h = _http_req(p_addr1, "GET", "/health")
            assert code == 200 and h["ok"] is True and h["scene_configured"] is False
            assert "scene_ok" not in h
            code, err = _http_req(p_addr1, "POST", "/scene", body=b"{}", headers={"Content-Length": "2"})
            assert code == 404 and err["ok"] is False

            # Test PerceptionClient end-to-end (depth, segment, info, and HTTPError surfacing)
            img_file = tmp_path / "img.jpg"
            img_file.write_bytes(b"VALIDIMG:8:12")
            pc = PerceptionClient(addr=p_addr1)
            assert pc.info()["depth_model"] == "test/depth"
            d = pc.depth(str(img_file), f_px=500.0)
            assert d.shape == (8, 12) and float(d[0, 0]) == pytest.approx(12.5)
            lab, segs = pc.segment(str(img_file), prompts=["car"])
            assert lab.shape == (8, 12) and segs[0]["label"] == "car"

            # Too many prompts -> 400, PerceptionClient surfaces the server JSON error message!
            with pytest.raises(RuntimeError, match="too many prompts"):
                pc.segment(str(img_file), prompts=["car"] * (ps.MAX_PROMPTS + 1))

            # Bad Content-Length -> 400 / 413
            code, _ = _http_req(p_addr1, "POST", "/depth", body=b"", headers={"Content-Length": "-1"})
            assert code == 400
            code, _ = _http_req(p_addr1, "POST", "/depth", body=b"",
                                headers={"Content-Length": str(ps.MAX_BODY_BYTES + 1)})
            assert code == 413
        finally:
            p_srv1.shutdown()
            p_srv1.server_close()

        # 2. Live tfv6 backend: health reports scene_ok=True, scene_model="tfv6"; /scene returns 200
        t_srv, t_addr = _start_server(tfv6.make_handler(FakeTFv6()))
        p_srv2, p_addr2 = _start_server(ps.make_handler(FakeModels(), tfv6_addr=t_addr))
        try:
            code, h = _http_req(p_addr2, "GET", "/health")
            assert code == 200 and h["scene_configured"] is True
            assert h["scene_ok"] is True and h["scene_model"] == "tfv6"
            body = json.dumps({"image_b64": _valid_img_b64()}).encode()
            code, out = _http_req(p_addr2, "POST", "/scene", body=body, headers={"Content-Length": str(len(body))})
            assert code == 200 and out["ok"] is True
        finally:
            p_srv2.shutdown()
            p_srv2.server_close()
            t_srv.shutdown()
            t_srv.server_close()

        # 3. Dead tfv6 backend: health reports scene_ok=False, scene_model=None; /scene returns 502 (not 500)
        dead_addr = _unused_addr()
        p_srv3, p_addr3 = _start_server(ps.make_handler(FakeModels(), tfv6_addr=dead_addr))
        try:
            code, h = _http_req(p_addr3, "GET", "/health")
            assert code == 200 and h["scene_configured"] is True
            assert h["scene_ok"] is False and h["scene_model"] is None
            code, err = _http_req(p_addr3, "POST", "/scene", body=b"{}", headers={"Content-Length": "2"})
            assert code == 502 and err["ok"] is False
        finally:
            p_srv3.shutdown()
            p_srv3.server_close()
    finally:
        _restore_mods(saved)


def test_models_no_silent_sam3_downgrade_and_segment_masking():
    saved, FakeTensor, torch_mod = _install_ml_stubs(bf16_supported=False, cuda_available=True)
    try:
        import reins.perception_server as ps

        # 1. Refusal to silently downgrade SAM 3 -> Mask2Former under segmenter="auto"
        fake_tf = types.ModuleType("transformers")

        class _DummyDepth:
            @classmethod
            def from_pretrained(cls, _name):
                return cls()

            def to(self, _d):
                return self

            def eval(self):
                return self

        class _FailingSam3:
            @classmethod
            def from_pretrained(cls, _name):
                raise OSError("401 gated repo")

        fake_tf.AutoImageProcessor = _DummyDepth
        fake_tf.AutoModelForDepthEstimation = _DummyDepth
        fake_tf.Sam3Processor = _FailingSam3
        fake_tf.Sam3Model = _FailingSam3
        old_tf = sys.modules.get("transformers")
        sys.modules["transformers"] = fake_tf
        try:
            with pytest.raises(RuntimeError, match="Refusing to silently downgrade"):
                ps.Models("cpu", "auto")
        finally:
            if old_tf is None:
                sys.modules.pop("transformers", None)
            else:
                sys.modules["transformers"] = old_tf

        # 2. Models.segment SAM3 path masks against labels==0 and sorts by descending score
        m = object.__new__(ps.Models)
        m.lock = threading.Lock()
        m.device = "cpu"
        m.open_vocab = True

        mask_low = np.zeros((4, 4), dtype=bool); mask_low[0:2, 0:2] = True
        mask_high = np.zeros((4, 4), dtype=bool); mask_high[0:2, 0:2] = True  # identical overlap, higher score

        class _FakeSamProc:
            def __call__(self, **kw):
                return types.SimpleNamespace(to=lambda _d: {})

            def post_process_instance_segmentation(self, *a, **k):
                return [{
                    "masks": [FakeTensor(mask_low), FakeTensor(mask_high)],
                    "scores": FakeTensor([0.6, 0.95]),
                }]

        m.sam_proc = _FakeSamProc()
        m.sam = lambda **kw: None
        labels, segs = m.segment(np.zeros((4, 4, 3), dtype=np.uint8), ["car"])
        # Only the higher-scoring mask claims those pixels; the fully occluded lower-scoring mask
        # must NOT emit a phantom segment!
        assert len(segs) == 1
        assert segs[0]["score"] == pytest.approx(0.95) and segs[0]["area"] == 4
        assert int((labels == 1).sum()) == 4

        # 3. Models.segment panoptic path skips empty masks without ValueError
        m2 = object.__new__(ps.Models)
        m2.lock = threading.Lock()
        m2.device = "cpu"
        m2.open_vocab = False

        class _FakePan:
            config = types.SimpleNamespace(id2label={1: "car", 2: "person"})

            def __call__(self, **kw):
                return None

        class _FakePanProc:
            def __call__(self, **kw):
                return types.SimpleNamespace(to=lambda _d: {})

            def post_process_panoptic_segmentation(self, *a, **k):
                return [{
                    "segmentation": FakeTensor(np.full((4, 4), 10, dtype=np.int32)),
                    "segments_info": [
                        {"id": 99, "label_id": 1, "score": 0.9},   # empty mask (no pixels == 99)
                        {"id": 10, "label_id": 2, "score": 0.8},   # full 4x4 mask
                    ],
                }]

        m2.pan = _FakePan()
        m2.pan_proc = _FakePanProc()
        labels2, segs2 = m2.segment(np.zeros((4, 4, 3), dtype=np.uint8), [])
        assert len(segs2) == 1 and segs2[0]["label"] == "person" and segs2[0]["area"] == 16

        # 4. StrongModels._sam_autocast falls back to float16 when bf16 unsupported, nullcontext on CPU
        sm = object.__new__(ps.StrongModels)
        sm.segment_device = "cuda:0"
        with sm._sam_autocast():
            pass
        assert torch_mod._autocast_calls[-1] == ("cuda", "float16")
        sm.segment_device = "cpu"
        prev_n = len(torch_mod._autocast_calls)
        with sm._sam_autocast():
            pass
        assert len(torch_mod._autocast_calls) == prev_n  # nullcontext, no torch.autocast("cuda") call
    finally:
        _restore_mods(saved)


def test_http_404_and_400_validation_without_empty_cache():
    """Regression for perception_server & tfv6_server MINORs:
    - Unknown POST paths return 404 even without Content-Length.
    - Invalid JSON, missing image_b64, invalid base64, and undecodable image all return 400 (not 500)
      and do NOT trigger torch.cuda.empty_cache()."""
    saved, _, torch_mod = _install_ml_stubs()
    empty_cache_calls = []
    torch_mod.cuda.empty_cache = lambda: empty_cache_calls.append(1)
    try:
        import reins.perception_server as ps
        import reins.tfv6_server as tfv6

        class FakeModels:
            depth_model_name = "test/depth"
            segment_model_name = "facebook/sam3"
            open_vocab = True

            def depth(self, rgb, f_px=None):
                return np.ones(rgb.shape[:2], dtype=np.float32)

            def segment(self, rgb, prompts):
                return np.zeros(rgb.shape[:2], dtype=np.int32), []

        class FakeTFv6:
            checkpoint = "/tmp/ckpt"
            lock = threading.Lock()

            def scene(self, bgr, score_min=0.3):
                return {"boxes": [], "bev": None}

        p_srv, p_addr = _start_server(ps.make_handler(FakeModels(), tfv6_addr=""))
        t_srv, t_addr = _start_server(tfv6.make_handler(FakeTFv6()))
        try:
            for addr, valid_path in ((p_addr, "/depth"), (p_addr, "/segment"), (t_addr, "/scene")):
                # Unknown path WITHOUT Content-Length -> 404 (not 400)
                code, err = _http_req(addr, "POST", "/nonexistent", body=None, headers={})
                assert code == 404 and err["ok"] is False, (addr, code, err)

                # Invalid JSON -> 400
                bad_json = b"{not-json"
                code, err = _http_req(addr, "POST", valid_path, body=bad_json,
                                      headers={"Content-Length": str(len(bad_json))})
                assert code == 400 and err["ok"] is False, (addr, valid_path, code, err)

                # Missing image_b64 -> 400
                no_img = b"{}"
                code, err = _http_req(addr, "POST", valid_path, body=no_img,
                                      headers={"Content-Length": str(len(no_img))})
                assert code == 400 and err["ok"] is False, (addr, valid_path, code, err)

                # Invalid base64 -> 400
                bad_b64 = json.dumps({"image_b64": "!!!not-base64!!!"}).encode()
                code, err = _http_req(addr, "POST", valid_path, body=bad_b64,
                                      headers={"Content-Length": str(len(bad_b64))})
                assert code == 400 and err["ok"] is False, (addr, valid_path, code, err)

                # Valid base64 but undecodable image -> 400 (not 500!)
                bad_img = json.dumps({"image_b64": base64.b64encode(b"garbage-bytes").decode()}).encode()
                code, err = _http_req(addr, "POST", valid_path, body=bad_img,
                                      headers={"Content-Length": str(len(bad_img))})
                assert code == 400 and err["ok"] is False, (addr, valid_path, code, err)

            # None of those 400/404 client errors should have triggered CUDA empty_cache()
            assert empty_cache_calls == []
        finally:
            p_srv.shutdown()
            p_srv.server_close()
            t_srv.shutdown()
            t_srv.server_close()
    finally:
        _restore_mods(saved)


def test_strong_models_segment_queries_bf16_on_target_device():
    """Regression for MINOR: StrongModels.segment must query is_bf16_supported() inside
    self._sam_device() so heterogeneous multi-GPU setups pick the target GPU's dtype."""
    saved, FakeTensor, torch_mod = _install_ml_stubs(bf16_supported=True, cuda_available=True)
    active_device = ["cuda:0"]
    bf16_queried_on = []

    @contextlib.contextmanager
    def _fake_cuda_device(d):
        prev = active_device[0]
        active_device[0] = d
        try:
            yield
        finally:
            active_device[0] = prev

    def _fake_bf16():
        bf16_queried_on.append(active_device[0])
        return active_device[0] == "cuda:0"  # cuda:0 has bf16, cuda:1 does NOT

    torch_mod.cuda.device = _fake_cuda_device
    torch_mod.cuda.is_bf16_supported = _fake_bf16

    fake_pil = types.ModuleType("PIL")
    fake_pil_image = types.ModuleType("PIL.Image")
    fake_pil_image.fromarray = lambda arr: arr
    fake_pil.Image = fake_pil_image
    old_pil = sys.modules.get("PIL")
    old_pil_img = sys.modules.get("PIL.Image")
    sys.modules["PIL"] = fake_pil
    sys.modules["PIL.Image"] = fake_pil_image

    try:
        import reins.perception_server as ps

        sm = object.__new__(ps.StrongModels)
        sm.lock = threading.Lock()
        sm.segment_device = "cuda:1"

        class _FakeSamProc:
            def set_image(self, _img):
                return {}

            def reset_all_prompts(self, _state):
                pass

            def set_text_prompt(self, prompt, state):
                return {"scores": FakeTensor([]), "masks": FakeTensor(np.zeros((0, 1, 4, 4), dtype=bool))}

        sm.sam_proc = _FakeSamProc()
        labels, segs = sm.segment(np.zeros((4, 4, 3), dtype=np.uint8), ["car"])
        assert labels.shape == (4, 4) and segs == []
        assert bf16_queried_on == ["cuda:1"]
        assert torch_mod._autocast_calls[-1] == ("cuda", "float16")
    finally:
        if old_pil is None:
            sys.modules.pop("PIL", None)
        else:
            sys.modules["PIL"] = old_pil
        if old_pil_img is None:
            sys.modules.pop("PIL.Image", None)
        else:
            sys.modules["PIL.Image"] = old_pil_img
        _restore_mods(saved)
