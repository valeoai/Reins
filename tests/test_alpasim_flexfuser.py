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


def test_a_missing_hood_stops_the_session(tmp_path, monkeypatch):
    monkeypatch.setenv("ALPASIM_PAI_ROOT", str(tmp_path))
    with pytest.raises(RuntimeError, match="hood"):
        al.check_hood()
