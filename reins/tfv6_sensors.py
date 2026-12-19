"""Sensors-only LiDAR + Radar + 3-camera rig & preprocessing for full TransFuser v6 (LEAD).

All sensor specifications and coordinate transforms match LEAD's `BaseAgent` / `SensorAgent`
(CARLA_LEADERBOARD2_3CAMERAS + 2x LiDAR + 4x Radar), strictly within Bench2Drive and CARLA
Leaderboard 2.0 SENSORS-track limits (8 RGB, 2 LiDAR, 4 Radar).

Pure NumPy (no carla/torch imports) so it runs in both the simulator daemon and unit tests.
"""
from __future__ import annotations

import base64
import io
import math
from collections import deque
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# LEAD CARLA_LEADERBOARD2_3CAMERAS (tfv6_regnety032 / tfv6_resnet34).
_TFV6_3CAM_RING = [
    ((0.10, -0.35, 2.25), -54.5),
    ((0.35, 0.00, 2.25), 0.0),
    ((0.10, 0.35, 2.25), 54.5),
]
TFV6_3CAMERAS = [
    {"id": f"TFV6_{i + 1}", "x": p[0], "y": p[1], "z": p[2], "roll": 0.0, "pitch": 0.0, "yaw": yaw,
     "width": 384, "height": 384, "fov": 60}
    for i, (p, yaw) in enumerate(_TFV6_3CAM_RING)
]

# LEAD dual-LiDAR setup (2 <= 2 SENSORS limit).
TFV6_LIDAR_CALIB = [
    {"id": "TFV6_LIDAR_1", "pos": [0.0, 0.0, 2.5], "rot": [0.0, 0.0, -90.0]},
    {"id": "TFV6_LIDAR_2", "pos": [0.0, 0.0, 2.5], "rot": [0.0, 0.0, -270.0]},
]
TFV6_LIDAR_SPECS = [
    {"type": "sensor.lidar.ray_cast", "id": c["id"],
     "x": c["pos"][0], "y": c["pos"][1], "z": c["pos"][2],
     "roll": c["rot"][0], "pitch": c["rot"][1], "yaw": c["rot"][2]}
    for c in TFV6_LIDAR_CALIB
]

# LEAD 4-Radar setup (4 <= 4 SENSORS limit).
TFV6_RADAR_CALIB = [
    {"id": "TFV6_RADAR_1", "pos": [2.6, 0.0, 0.6], "rot": [0.0, 0.0, -45.0], "horz_fov": 90, "vert_fov": 0.1},
    {"id": "TFV6_RADAR_2", "pos": [2.6, 0.0, 0.6], "rot": [0.0, 0.0, 45.0], "horz_fov": 90, "vert_fov": 0.1},
    {"id": "TFV6_RADAR_3", "pos": [-2.6, 0.0, 0.6], "rot": [0.0, 0.0, 135.0], "horz_fov": 90, "vert_fov": 0.1},
    {"id": "TFV6_RADAR_4", "pos": [-2.6, 0.0, 0.6], "rot": [0.0, 0.0, 225.0], "horz_fov": 90, "vert_fov": 0.1},
]
TFV6_RADAR_SPECS = [
    {"type": "sensor.other.radar", "id": c["id"],
     "x": c["pos"][0], "y": c["pos"][1], "z": c["pos"][2],
     "roll": c["rot"][0], "pitch": c["rot"][1], "yaw": c["rot"][2],
     "horizontal_fov": c["horz_fov"], "vertical_fov": c["vert_fov"]}
    for c in TFV6_RADAR_CALIB
]

# Constants matching LEAD ExpertConfig.
EGO_EXTENT_X = 2.4508416652679443
EGO_EXTENT_Y = 1.0641621351242065
MIN_X_M, MAX_X_M = -32.0, 64.0
MIN_Y_M, MAX_Y_M = -40.0, 40.0
MIN_Z_M, MAX_Z_M = -4.0, 10.0
DUP_RADAR_RADIUS = 32.0
DUP_RADAR_FACTOR = 5
RADAR_POINTS_PER_SENSOR = 75


def euler_deg_to_mat(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Aerospace Rz(yaw) @ Ry(pitch) @ Rx(roll), matching lead.common.common_utils.euler_deg_to_mat."""
    r, p, y = math.radians(roll), math.radians(pitch), math.radians(yaw)
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return Rz @ Ry @ Rx


def lidar_to_ego(raw_pts: np.ndarray, pos: Sequence[float], rot: Sequence[float]) -> np.ndarray:
    """Transform CARLA LiDAR points (N, >=3) to TFv6 vehicle frame [x_fwd, y_right, z_up]."""
    arr = np.asarray(raw_pts, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    R = euler_deg_to_mat(rot[0], rot[1], rot[2]).astype(np.float32)
    t = np.asarray(pos, dtype=np.float32)
    pts = (R @ arr[:, :3].T).T + t
    pts[:, 2] -= float(pos[2]) / 2.0  # matches lead.common.common_utils.lidar_to_ego_coordinate
    return pts


def radar_to_ego(raw_radar: np.ndarray, pos: Sequence[float], rot: Sequence[float]) -> np.ndarray:
    """Transform CARLA radar detections (N, 4) [depth, alt, az, vel] -> (N, 4) [x, y, z, vel] in ego frame."""
    arr = np.asarray(raw_radar, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32)
    r, alt, az, vel = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
    x = r * np.cos(az) * np.cos(alt)
    y = r * np.sin(az) * np.cos(alt)
    z = r * np.sin(alt)
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    R = euler_deg_to_mat(rot[0], rot[1], rot[2]).astype(np.float32)
    t = np.asarray(pos, dtype=np.float32).reshape(1, 3)
    pts_ego = (R @ pts.T).T + t
    pts_ego[:, 2] -= float(pos[2]) / 2.0  # matches lead.common.common_utils.radar_points_to_ego
    return np.concatenate([pts_ego, vel.reshape(-1, 1)], axis=1)


def align_lidar(pts: np.ndarray, translation: Sequence[float], yaw_rad: float) -> np.ndarray:
    """Inverse transform points from a past ego frame into the current ego frame (matches LEAD align_lidar)."""
    if len(pts) == 0:
        return pts
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    t = np.asarray(translation, dtype=np.float32)
    return (R.T @ (pts - t).T).T


def preprocess_radar_tensor(radars_ego: Sequence[np.ndarray]) -> np.ndarray:
    """Pack 4 ego-frame radar arrays into LEAD's (300, 5) float32 tensor [x, y, z, vel, sensor_id]."""
    chunks = []
    for idx in range(4):
        arr = radars_ego[idx] if idx < len(radars_ego) else np.zeros((0, 4), dtype=np.float32)
        if len(arr) > 0:
            mask = (
                (arr[:, 0] >= MIN_X_M) & (arr[:, 0] <= MAX_X_M)
                & (arr[:, 1] >= MIN_Y_M) & (arr[:, 1] <= MAX_Y_M)
            )
            arr = arr[mask]
        out = np.zeros((RADAR_POINTS_PER_SENSOR, 4), dtype=np.float32)
        n = min(len(arr), RADAR_POINTS_PER_SENSOR)
        if n > 0:
            out[:n] = arr[:n, :4]
        sid = np.full((RADAR_POINTS_PER_SENSOR, 1), float(idx), dtype=np.float32)
        chunks.append(np.concatenate([out, sid], axis=1))
    return np.concatenate(chunks, axis=0)


def encode_npy_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    np.save(buf, arr, allow_pickle=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def decode_npy_b64(text: str) -> np.ndarray:
    return np.load(io.BytesIO(base64.b64decode(text)), allow_pickle=False)


class LidarRadarBuffer:
    """Maintains LEAD-compatible 5-step LiDAR + 10-step Radar temporal accumulation via dead-reckoning."""

    def __init__(self, stack_size: int = 5) -> None:
        self.stack_size = stack_size
        self._lidar_q: deque[Tuple[np.ndarray, float, float, float]] = deque(maxlen=stack_size)
        self._radar_q: deque[Tuple[np.ndarray, float, float, float]] = deque(maxlen=2 * stack_size)
        self._latest_radar: np.ndarray = np.zeros((4 * RADAR_POINTS_PER_SENSOR, 5), dtype=np.float32)
        self._dr_x = 0.0
        self._dr_y = 0.0
        self._last_t: Optional[float] = None

    def push(
        self,
        lidar1_raw: Optional[np.ndarray],
        lidar2_raw: Optional[np.ndarray],
        radars_raw: Sequence[Optional[np.ndarray]],
        speed_mps: float,
        yaw_deg: float,
        sim_time: float,
    ) -> None:
        """Ingest one tick of raw CARLA LiDAR + Radar scans and advance dead-reckoned pose."""
        yaw_rad = math.radians(yaw_deg)
        dt = 0.0 if self._last_t is None else max(0.0, sim_time - self._last_t)
        self._dr_x += speed_mps * dt * math.cos(yaw_rad)
        self._dr_y += speed_mps * dt * math.sin(yaw_rad)
        self._last_t = sim_time

        parts = []
        for raw, cal in ((lidar1_raw, TFV6_LIDAR_CALIB[0]), (lidar2_raw, TFV6_LIDAR_CALIB[1])):
            if raw is not None and len(raw) > 0:
                parts.append(lidar_to_ego(raw, cal["pos"], cal["rot"]))
        lidar = np.concatenate(parts, axis=0) if parts else np.zeros((0, 3), dtype=np.float32)
        if len(lidar) > 0:
            # Match LEAD BaseAgent.tick ego-box mask.
            lidar = lidar[(np.abs(lidar[:, 0]) > EGO_EXTENT_X) & (np.abs(lidar[:, 1]) > EGO_EXTENT_Y)]

        radars_ego: List[np.ndarray] = []
        radar_xyz_parts: List[np.ndarray] = []
        for idx, cal in enumerate(TFV6_RADAR_CALIB):
            raw = radars_raw[idx] if idx < len(radars_raw) else None
            r_ego = radar_to_ego(raw, cal["pos"], cal["rot"]) if (raw is not None and len(raw) > 0) else np.zeros((0, 4), dtype=np.float32)
            radars_ego.append(r_ego)
            if len(r_ego) > 0:
                radar_xyz_parts.append(r_ego[:, :3])

        self._latest_radar = preprocess_radar_tensor(radars_ego)
        radar_xyz = np.concatenate(radar_xyz_parts, axis=0) if radar_xyz_parts else np.zeros((0, 3), dtype=np.float32)

        # Fold radar xyz (plus 5x near-ego duplication) into lidar scan, matching BaseAgent.tick.
        if len(radar_xyz) > 0:
            near = radar_xyz[np.linalg.norm(radar_xyz[:, :2], axis=1) < DUP_RADAR_RADIUS]
            extra = [lidar, radar_xyz] + ([near] * DUP_RADAR_FACTOR if len(near) > 0 else [])
            lidar = np.concatenate(extra, axis=0)

        if len(lidar) > 0:
            inside = (
                (lidar[:, 0] >= MIN_X_M) & (lidar[:, 0] <= MAX_X_M)
                & (lidar[:, 1] >= MIN_Y_M) & (lidar[:, 1] <= MAX_Y_M)
                & (lidar[:, 2] >= MIN_Z_M) & (lidar[:, 2] <= MAX_Z_M)
            )
            lidar = lidar[inside]

        self._lidar_q.append((lidar.astype(np.float16), self._dr_x, self._dr_y, yaw_rad))
        self._radar_q.append((radar_xyz.astype(np.float16), self._dr_x, self._dr_y, yaw_rad))

    def latest_lidar_xyz(self) -> Optional[np.ndarray]:
        """Return the most recent single-tick ego-frame LiDAR cloud as float32 (N, 3)."""
        if not self._lidar_q:
            return None
        return self._lidar_q[-1][0].astype(np.float32)

    def accumulated(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return ``(lidar_xyz_float16 [M, 3], radar_float32 [300, 5])`` aligned to the latest tick."""
        if not self._lidar_q:
            return np.zeros((0, 3), dtype=np.float16), self._latest_radar.copy()

        _, x_now, y_now, yaw_now = self._lidar_q[-1]
        c_now, s_now = math.cos(-yaw_now), math.sin(-yaw_now)
        R_w2c = np.array([[c_now, -s_now], [s_now, c_now]], dtype=np.float64)

        def _rel(x_p: float, y_p: float, yaw_p: float) -> Tuple[float, float, float]:
            d = R_w2c @ np.array([x_p - x_now, y_p - y_now], dtype=np.float64)
            dyaw = (yaw_p - yaw_now + math.pi) % (2.0 * math.pi) - math.pi
            return float(d[0]), float(d[1]), float(dyaw)

        clouds: List[np.ndarray] = []
        for pts_f16, xp, yp, yawp in reversed(self._lidar_q):
            if len(pts_f16) == 0:
                continue
            dx, dy, dyaw = _rel(xp, yp, yawp)
            clouds.append(align_lidar(pts_f16.astype(np.float32), (-dx, -dy, 0.0), -dyaw))

        for pts_f16, xp, yp, yawp in reversed(self._radar_q):
            if len(pts_f16) == 0:
                continue
            dx, dy, dyaw = _rel(xp, yp, yawp)
            rp = align_lidar(pts_f16.astype(np.float32), (-dx, -dy, 0.0), -dyaw)
            clouds.append(rp)
            near = rp[np.linalg.norm(rp[:, :2], axis=1) < DUP_RADAR_RADIUS]
            if len(near) > 0:
                clouds.extend([near] * DUP_RADAR_FACTOR)

        if not clouds:
            return np.zeros((0, 3), dtype=np.float16), self._latest_radar.copy()
        merged = np.concatenate(clouds, axis=0)
        inside = (
            (merged[:, 0] >= MIN_X_M) & (merged[:, 0] <= MAX_X_M)
            & (merged[:, 1] >= MIN_Y_M) & (merged[:, 1] <= MAX_Y_M)
            & (merged[:, 2] >= MIN_Z_M) & (merged[:, 2] <= MAX_Z_M)
        )
        return merged[inside].astype(np.float16), self._latest_radar.copy()
