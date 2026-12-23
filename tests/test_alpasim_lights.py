"""lib/lights.py on drawn lights: colours, what must stay unknown, and the filters. No SAM 3 or Depth Pro."""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

import reins

ROOT = Path(reins.__file__).parent
RED, AMBER, GREEN = (40, 40, 235), (30, 170, 245), (150, 225, 40)         # BGR


@pytest.fixture
def lights():
    """lights.py inside a package with the CARLA library, as reins run installs it."""
    saved = {k: v for k, v in sys.modules.items() if k == "flexlib" or k.startswith("flexlib.")}
    pkg = types.ModuleType("flexlib")
    pkg.__path__ = [str(ROOT / "driver_lib_alpasim"), str(ROOT / "driver_lib")]
    sys.modules["flexlib"] = pkg
    import importlib
    yield importlib.import_module("flexlib.lights")
    for k in [k for k in sys.modules if k == "flexlib" or k.startswith("flexlib.")]:
        del sys.modules[k]
    sys.modules.update(saved)


def _light(colour=None, slot=0, size=(60, 24)):
    """A dark housing on a grey sky, one lamp lit."""
    h, w = size
    img = np.full((h + 20, w + 20, 3), 150, np.uint8)
    img[10:10 + h, 10:10 + w] = 35
    if colour:
        cv2.circle(img, (10 + w // 2, 10 + h // 6 + slot * h // 3), w // 4, colour, -1)
    mask = np.zeros(img.shape[:2], bool)
    mask[10:10 + h, 10:10 + w] = True
    return img, mask


@pytest.mark.parametrize("colour, slot, state", [(RED, 0, "red"), (AMBER, 1, "amber"), (GREEN, 2, "green")])
def test_the_lit_lamp_gives_the_state(lights, colour, slot, state):
    out = lights.lamp_state(*_light(colour, slot))
    assert out["state"] == state and out["state_conf"] > 0.9


def test_an_unlit_light_is_unknown(lights):
    assert lights.lamp_state(*_light())["state"] == "unknown"


def test_leaves_behind_a_light_seen_from_the_side_are_not_a_lamp(lights):
    img, mask = _light()
    img[10:70, 20:34] = (30, 150, 170)               # half the mask is yellow foliage
    assert lights.lamp_state(img, mask)["state"] == "unknown"


def test_a_yellow_frame_around_an_unlit_light_is_not_amber(lights):
    img, mask = _light()
    img[10:70, 10:13] = img[10:70, 31:34] = (30, 170, 220)
    img[10:13, 10:34] = img[67:70, 10:34] = (30, 170, 220)
    assert lights.lamp_state(img, mask)["state"] == "unknown"


def test_at_night_the_core_wins_over_another_lights_haze(lights):
    img = np.full((14, 14, 3), (70, 60, 150), np.uint8)                   # red haze
    cv2.circle(img, (7, 7), 3, (200, 235, 120), -1)                       # a green lamp, nearly blown out
    assert lights.glow_state(img)["state"] == "green"


def _scan(lights, monkeypatch, tmp_path, segs, depth_m, sky):
    import json
    cam = {"mount": {"x": 0.0, "y": 0.0, "z": 1.4, "roll": 0, "pitch": 0, "yaw": 0},
           "intrinsics": {"full_jpg": {"width": 1600, "height": 900, "fx": 3200.0, "fy": 3200.0, "cx": 800.0, "cy": 450.0}}}
    frame = tmp_path / "frame_00000"
    frame.mkdir()
    (tmp_path / "cameras.json").write_text(json.dumps({"cameras": {c: cam for c in lights.CAMS}}))
    img = np.full((900, 1600, 3), sky, np.uint8)
    for _, (x0, y0, x1, y1), colour in segs:
        img[y0:y1 + 1, x0:x1 + 1] = 30
        cv2.circle(img, ((x0 + x1) // 2, (y0 + y1) // 2), (x1 - x0) // 3, colour, -1)
    for c in lights.CAMS:
        cv2.imwrite(str(frame / f"{c}_full.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 100])

    class Service:
        prompts = []

        def segment(self, path, prompts):
            Service.prompts = prompts
            labels, out = np.zeros((900, 1600), np.int32), []
            if "CAM_TELE" in path:
                for i, (label, (x0, y0, x1, y1), _) in enumerate(segs, 1):
                    labels[y0:y1 + 1, x0:x1 + 1] = i
                    out.append({"id": i, "label": label, "score": 0.8, "bbox": [x0, y0, x1, y1]})
            return labels, out

        def depth(self, path, f_px):
            return np.full((900, 1600), depth_m, np.float32)
    monkeypatch.setattr(lights._objects, "_client", lambda: Service())
    return lights.scan(str(frame)), Service


def test_scan_places_a_light_and_drops_tail_lights(lights, monkeypatch, tmp_path):
    up, low = (600, 150, 630, 180), (900, 460, 930, 490)
    found, service = _scan(lights, monkeypatch, tmp_path, [("traffic light", up, RED), ("traffic light", low, RED)], 50.0, 190)
    assert len(found) == 1 and service.prompts == ["traffic light"]
    o = found[0]
    assert o["state"] == "red" and o["fwd"] == pytest.approx(50, abs=1) and o["left"] > 2 and 4 < o["up"] < 7 and o["bearing_deg"] > 0


def test_at_night_a_far_light_survives_a_height_that_depth_got_wrong(lights, monkeypatch, tmp_path):
    found, service = _scan(lights, monkeypatch, tmp_path, [("red light", (600, 150, 615, 165), RED)], 150.0, 25)
    assert "green light" in service.prompts
    assert [o["state"] for o in found] == ["red"] and found[0]["up"] > lights.MAX_UP_M


def test_nothing_found_is_not_reported_as_no_lights(lights):
    assert "not proof" in lights.describe([])
