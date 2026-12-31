"""LiDAR for TransFuser's LiDAR checkpoint (reins.run --config map-lidar, which sets TFV6_LIDAR=1 for the agent).

The rig is LEAD's own (lead/common/sensor_setup.py, config_base.py): two LiDARs at the same point, turned
180 degrees apart, and four radars. Each LiDAR returns half a turn per 20 Hz tick, so the two together see
all around in every tick. The radars are part of the rig because LEAD merges their returns into the LiDAR
raster that noradar_resnet34 was trained on ("noradar" only takes the radar away from its planner).

The model sees 5 consecutive ticks of LiDAR and 10 of radar, each moved into the car's frame of now. So
the daemon keeps EVERY tick here (run_step pushes it), tagged with the car's pose from its own odometry,
and sends the raw sweeps with the motion between them. tfv6_server.py, in LEAD's interpreter, does the
rest with LEAD's own functions. Daemon side only: nothing here reaches frames/ or the driver, and
map_lib/ and driver_lib/ never import this module.

payload(): the "lidar" field of the TransFuser request (POST /scene), JSON:
  {"key": <hex string, this ring = this session>, "lidar_ticks": 5, "radar_ticks": 10,
   "ticks": [                        newest first, one per tick, none skipped
     {"i": 0,                        age in ticks (0 = this tick)
      "step": 1234,                  the daemon's step of that tick (the server caches by key and step)
      "dx": m, "dy": m,              where the car was at that tick, in the car's frame NOW: x forward,
                                     y RIGHT (LEAD's vehicle frame; BaseAgent.ego_past_positions)
      "dyaw": rad,                   its heading then minus now, wrapped to [-pi, pi), clockwise + seen
                                     from above (CARLA's yaw; BaseAgent.ego_past_yaws). LEAD moves that
                                     tick's points with align_lidar(pc, [-dx, -dy, 0], -dyaw)
      "lidar": {"lidar1": {"shape": [N, 3], "f32_b64": ...}, "lidar2": {...}},
      "radar": {"radar1": {"shape": [M, 4], "f32_b64": ...}, ..., "radar4": {...}}}]}
  LiDAR on every tick: the model sees 5 ticks of it, and the 5 older ticks of radar need theirs too,
  because LEAD removes the ground from each tick's LiDAR and radar together (BaseAgent.tick). LiDAR:
  x, y, z of each return in the sensor's own frame (CARLA: x forward, y right, z up), exactly the
  float32 run_step gets, little-endian, row-major, base64. LEAD rounds to 0.1 m only after moving the
  points; rounding here first would put some of them in the next cell of the raster. The intensity
  column is dropped: LEAD does not use it. Radar: the array run_step gets (the leaderboard has already
  flipped it to depth, altitude, azimuth, velocity), float32 little-endian, base64. About 5 MB of JSON
  a call (10 ticks of 2 x ~16 000 returns); each tick is encoded once, however many calls send it.

cloud(): this tick's 360-degree cloud (both LiDARs) in the CLIENT ego frame -- x forward, y LEFT, z up
from the vehicle origin, metres -- with the car's own returns taken out by a true box. The map builder
keeps it for checking the draft map. It is not the cloud TransFuser gets: LEAD's own ego cut keeps only
points with |x| > 2.45 AND |y| > 1.06, which also throws away a 2.1 m wide corridor straight ahead and
behind (the car in your lane), and the server reproduces that because the model was trained on it.

Occupancy(cloud, ...): the map builder's check of the draft (MAP_LIDAR=1): the road's height from the low returns
of coarse cells (not LEAD's RANSAC, which also cuts the low parts of bodies), the returns standing on it counted on
a grid, how many are in a box, whether the beams got around it, whether the view to it is clear, and the groups of
standing returns. Pure numpy, in the client frame.
"""
from __future__ import annotations

import base64
import math
import os
import warnings
from collections import deque
from typing import Any, Deque, Dict, List, NamedTuple, Sequence, Tuple

import numpy as np

from reins.odometry import Pose

# LEAD's rig, CARLA vehicle frame (x forward, y right, z up; yaw + = to the right), as the leaderboard takes it.
# The leaderboard fixes everything else about a LiDAR (85 m, 10 Hz, 64 channels, +10/-30 deg) and a radar (100 m).
LIDARS = [{"type": "sensor.lidar.ray_cast", "id": f"lidar{i + 1}", "x": 0.0, "y": 0.0, "z": 2.5,
           "roll": 0.0, "pitch": 0.0, "yaw": yaw} for i, yaw in enumerate((-90.0, -270.0))]
_RADAR_MOUNTS = [((2.6, 0.0, 0.60), -45.0), ((2.6, 0.0, 0.60), 45.0), ((-2.6, 0.0, 0.60), 135.0), ((-2.6, 0.0, 0.60), 225.0)]
RADARS = [{"type": "sensor.other.radar", "id": f"radar{i + 1}", "x": p[0], "y": p[1], "z": p[2],
           "roll": 0.0, "pitch": 0.0, "yaw": yaw, "horizontal_fov": 90, "vertical_fov": 0.1}
          for i, (p, yaw) in enumerate(_RADAR_MOUNTS)]
LIDAR_TICKS = 5                        # LEAD's lidar_stack_size
RADAR_TICKS = 10                       # its radar queue, 2 * lidar_stack_size


class LidarLook(NamedTuple):
    """What one TransFuser call takes from the ring: the request's "lidar" and the cloud the map keeps."""
    step: int
    payload: Dict[str, Any]
    cloud: np.ndarray


def relative_pose(now: Pose, then: Pose) -> Tuple[float, float, float]:
    """Where the car was at `then`, as LEAD gives a past pose: (dx forward, dy RIGHT) in the car's frame at
    `now`, and dyaw = its heading then minus now, clockwise +, wrapped as LEAD wraps it. The odometry's h
    turns the other way (+ = left), so CARLA's yaw is -h up to a constant."""
    fwd, left = now.to_ego(then.x, then.y)
    dyaw = (now.h - then.h + math.pi) % (2 * math.pi) - math.pi
    return fwd, -left, dyaw


def encode_f32(a: np.ndarray) -> Dict[str, Any]:
    a = np.ascontiguousarray(a, dtype="<f4")
    return {"shape": list(a.shape), "f32_b64": base64.b64encode(a.tobytes()).decode()}


def _rotation(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """LEAD's euler_deg_to_mat (Rz @ Ry @ Rx, degrees): from a sensor's frame to the vehicle's."""
    r, p, y = np.radians([roll, pitch, yaw])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


def ego_cloud(sweeps: Dict[str, np.ndarray], ex: float, ey: float) -> np.ndarray:
    """Both LiDARs of one tick in the client ego frame (x forward, y LEFT, z up from the vehicle origin, m),
    float32 (N, 3). Returns inside the box |x| <= ex and |y| <= ey are the car's own and are dropped."""
    parts = []
    for s in LIDARS:
        p = np.asarray(sweeps[s["id"]], np.float64)[:, :3]
        parts.append(p @ _rotation(s["roll"], s["pitch"], s["yaw"]).T + np.array([s["x"], s["y"], s["z"]]))
    p = np.concatenate(parts, axis=0)
    p[:, 1] = -p[:, 1]                 # CARLA's y is to the right, the client's to the left
    return p[~((np.abs(p[:, 0]) <= ex) & (np.abs(p[:, 1]) <= ey))].astype(np.float32)


class LidarRing:
    """The last RADAR_TICKS ticks of raw LiDAR and radar, each with the car's pose at that tick."""

    def __init__(self, ego_x_m: float, ego_y_m: float) -> None:
        self.key = os.urandom(8).hex()             # tells this session's ticks apart in the server's cache
        self.ex, self.ey = float(ego_x_m), float(ego_y_m)
        self._ticks: Deque[Dict[str, Any]] = deque(maxlen=RADAR_TICKS)

    def push(self, step: int, input_data: Dict[str, Any], pose: Pose) -> None:
        """One tick of run_step's input. Every tick: the model's 5 ticks are consecutive."""
        self._ticks.append({"step": int(step), "pose": pose, "lidar_enc": None, "radar_enc": None,
                            "lidar": {s["id"]: input_data[s["id"]][1] for s in LIDARS},
                            "radar": {s["id"]: input_data[s["id"]][1] for s in RADARS}})

    def payload(self) -> Dict[str, Any]:
        now = self._ticks[-1]["pose"]
        ticks: List[Dict[str, Any]] = []
        for i, t in enumerate(reversed(self._ticks)):
            dx, dy, dyaw = relative_pose(now, t["pose"])
            if t["lidar_enc"] is None:         # a tick is encoded once, however many calls send it
                t["lidar_enc"] = {k: encode_f32(np.asarray(v)[:, :3]) for k, v in t["lidar"].items()}
                t["radar_enc"] = {k: encode_f32(v) for k, v in t["radar"].items()}
            ticks.append({"i": i, "step": t["step"], "dx": dx, "dy": dy, "dyaw": dyaw,
                          "lidar": t["lidar_enc"], "radar": t["radar_enc"]})
        return {"key": self.key, "lidar_ticks": LIDAR_TICKS, "radar_ticks": RADAR_TICKS, "ticks": ticks}

    def cloud(self) -> np.ndarray:
        """This tick's 360-degree cloud in the client ego frame, the car's own box (ex, ey) taken out."""
        return ego_cloud(self._ticks[-1]["lidar"], self.ex, self.ey)

    def look(self) -> LidarLook:
        return LidarLook(self._ticks[-1]["step"], self.payload(), self.cloud())


# ------------------------------------------------------------------------------ the draft map's check (MAP_LIDAR=1)
# What stands on the road, from one cloud(): the map builder confirms or drops TransFuser's boxes with it, finds
# what no camera model reports, and asks whether a car the last image missed is still where it should be.
BEV = (-32.0, 64.0, -40.0, 40.0)       # fwd min, fwd max, left min, left max (m): TransFuser's bird's-eye map
GROUND_LOW = 10                        # percentile of a coarse cell's heights taken as its road: low enough for a cell
                                       # half filled by a car's side, above the odd stray return below the road
GROUND_POINTS = 5                      # fewer returns than this in a coarse cell say nothing about its road
GROUND_STEP_M = 0.5                    # a coarse cell's road is at most this much above its neighbours' (a 12 % grade
                                       # over 4 m); higher, its low returns are a truck's side or a tree crown


def _around(g: np.ndarray, fn) -> np.ndarray:
    """fn (np.nanmedian, np.nanmean) over each cell and its 8 neighbours, NaN = unknown, NaN where all are."""
    p = np.pad(g, 1, constant_values=np.nan)
    n, m = g.shape
    stack = np.stack([p[1 + a:n + 1 + a, 1 + b:m + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1)])
    with warnings.catch_warnings():                # an all-NaN neighbourhood is expected: it stays NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        return fn(stack, axis=0)


def _shape(cell_m: float) -> Tuple[int, int]:
    return int(round((BEV[1] - BEV[0]) / cell_m)), int(round((BEV[3] - BEV[2]) / cell_m))


def _cells(xy: np.ndarray, cell_m: float) -> Tuple[np.ndarray, np.ndarray]:
    nx, ny = _shape(cell_m)
    return (np.clip(np.floor((xy[:, 0] - BEV[0]) / cell_m).astype(int), 0, nx - 1),
            np.clip(np.floor((xy[:, 1] - BEV[2]) / cell_m).astype(int), 0, ny - 1))


def ground(p: np.ndarray, cell_m: float) -> np.ndarray:
    """The road's height (m above the vehicle origin) at the centre of each coarse cell of BEV, (nx, ny), from points
    already inside BEV. Each cell's low percentile, held down to its neighbours' (slopes are allowed, a truck's side
    is not), and cells with no road seen filled from their neighbours, else the road under the car (0)."""
    nx, ny = _shape(cell_m)
    g = np.full(nx * ny, np.nan)
    if len(p):
        ix, iy = _cells(p, cell_m)
        flat = ix * ny + iy
        order = np.lexsort((p[:, 2], flat))
        cells, start, count = np.unique(flat[order], return_index=True, return_counts=True)
        low = p[order, 2][start + (count - 1) * GROUND_LOW // 100]
        ok = count >= GROUND_POINTS
        g[cells[ok]] = low[ok]
    g = g.reshape(nx, ny)
    med = _around(g, np.nanmedian)
    g = np.where(g > med + GROUND_STEP_M, med, g)
    for _ in range(max(nx, ny)):
        if not np.isnan(g).any():
            break
        g = np.where(np.isnan(g), _around(g, np.nanmean), g)
    g = np.nan_to_num(g, nan=0.0)
    # On a slope a cell's low returns are its downhill side: its centre is higher by about this much (exact for a
    # uniform slope along one axis; without it the road of a 12 % grade read 0.2 m low, with it within 0.1 m).
    gx, gy = np.gradient(g) if min(nx, ny) > 1 else (np.zeros_like(g), np.zeros_like(g))
    return g + (0.5 - GROUND_LOW / 100) * np.hypot(gx, gy)


def road_height(g: np.ndarray, cell_m: float, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """ground() at points, bilinear between the cell centres: a slope does not step at the cells' edges."""
    fx = np.clip((x - BEV[0]) / cell_m - 0.5, 0.0, g.shape[0] - 1.0)
    fy = np.clip((y - BEV[2]) / cell_m - 0.5, 0.0, g.shape[1] - 1.0)
    i, j = np.minimum(fx.astype(int), g.shape[0] - 2), np.minimum(fy.astype(int), g.shape[1] - 2)
    tx, ty = fx - i, fy - j
    return (g[i, j] * (1 - tx) * (1 - ty) + g[i + 1, j] * tx * (1 - ty)
            + g[i, j + 1] * (1 - tx) * ty + g[i + 1, j + 1] * tx * ty)


def in_box(xy: np.ndarray, box: Dict[str, Any], grow: float) -> np.ndarray:
    """Which points (fwd, left) lie in a map object's box (as textmap.corners: centre, length along yaw_rel_deg,
    + = turned left) grown by `grow` on every side."""
    th = math.radians(float(box.get("yaw_rel_deg") or 0.0))
    c, s = math.cos(th), math.sin(th)
    dx, dy = xy[:, 0] - float(box["fwd"]), xy[:, 1] - float(box["left"])
    return ((np.abs(dx * c + dy * s) <= float(box["length_m"]) / 2 + grow)
            & (np.abs(-dx * s + dy * c) <= float(box["width_m"]) / 2 + grow))


class Occupancy:
    """One cloud() as what stands on the road: the returns min_h..max_h above the local road (ground()), counted on
    a grid of cell_m over BEV. A cell with cell_returns of them or more is occupied: it blocks the view."""

    def __init__(self, cloud: np.ndarray, cell_m: float, ground_cell_m: float, min_h: float, max_h: float,
                 cell_returns: int) -> None:
        p = np.asarray(cloud, np.float64).reshape(-1, 3)
        p = p[(p[:, 0] >= BEV[0]) & (p[:, 0] < BEV[1]) & (p[:, 1] >= BEV[2]) & (p[:, 1] < BEV[3])]
        self.cell = float(cell_m)
        self.road = ground(p, ground_cell_m)
        self.xy = p[:, :2]                                           # every return, the road too: where the beams got to
        self.h = p[:, 2] - road_height(self.road, ground_cell_m, p[:, 0], p[:, 1])
        self.band = (self.h >= min_h) & (self.h <= max_h)           # the returns of something standing there
        ix, iy = _cells(self.xy[self.band], self.cell)
        self._band_cell = ix * _shape(self.cell)[1] + iy             # the cell of each standing return, for clusters()
        self.counts = np.zeros(_shape(self.cell), int)
        np.add.at(self.counts, (ix, iy), 1)
        self.top = np.zeros(_shape(self.cell))
        np.maximum.at(self.top, (ix, iy), self.h[self.band])
        self.occupied = self.counts >= cell_returns
        # the highest return of any height per cell: a pole or a sign rises far above anything that walks
        ia, ja = _cells(self.xy, self.cell)
        self.top_any = np.zeros(_shape(self.cell))
        np.maximum.at(self.top_any, (ia, ja), np.clip(self.h, 0.0, 20.0))

    def returns(self, box: Dict[str, Any], grow: float) -> Tuple[int, float]:
        """(how many, how high the highest) of the standing returns in a box grown by `grow`."""
        inside = in_box(self.xy, box, grow) & self.band
        return int(inside.sum()), float(self.h[inside].max()) if inside.any() else 0.0

    def reached(self, box: Dict[str, Any], grow: float) -> int:
        """Returns of any height (the road too) in a box grown by `grow`. None: the beams did not get there (behind a
        crest, between far rings), and an empty box says nothing."""
        return int(in_box(self.xy, box, grow).sum())

    def clear(self, targets: Sequence[Sequence[float]], skip_m: float) -> bool:
        """Is the line from the LiDARs (above the vehicle origin) to every target point free of occupied cells? The
        last skip_m before a target are its own."""
        step = self.cell / 2
        for x, y in targets:
            d = math.hypot(x, y)
            t = np.arange(step, d - skip_m, step) / max(d, 1e-6)
            if len(t):
                i, j = _cells(np.stack([t * x, t * y], axis=1), self.cell)
                if self.occupied[i, j].any():
                    return False
        return True

    def clusters(self, reach_m: float) -> List[Dict[str, Any]]:
        """Cells within reach_m with standing returns, grouped when at most one empty cell lies between them; each group
        as its extent (fwd0, fwd1, left0, left1), its returns n, the height of its highest, the highest return of any
        height (above), the heights of its standing returns (h, sorted) and where they are (xy, in that order): a sign is
        a thin post with most of its returns on the plate up high, a person has them from the knees to the head. Any
        return counts, not only occupied cells, and gaps of a cell are bridged: a car's side seen at a grazing angle has
        its returns a metre apart, and would break into pieces."""
        nx, ny = self.counts.shape
        cx = BEV[0] + (np.arange(nx) + 0.5) * self.cell
        cy = BEV[2] + (np.arange(ny) + 0.5) * self.cell
        occ = (self.counts > 0) & (np.hypot(cx[:, None], cy[None, :]) <= reach_m)
        seen = np.zeros_like(occ)
        out = []
        for i0, j0 in zip(*np.nonzero(occ)):
            if seen[i0, j0]:
                continue
            seen[i0, j0] = True
            todo, cells = [(i0, j0)], []
            while todo:
                i, j = todo.pop()
                cells.append((i, j))
                for a in range(i - 2, i + 3):
                    for b in range(j - 2, j + 3):
                        if 0 <= a < nx and 0 <= b < ny and occ[a, b] and not seen[a, b]:
                            seen[a, b] = True
                            todo.append((a, b))
            c = np.array(cells)
            mine = np.isin(self._band_cell, c[:, 0] * ny + c[:, 1])
            order = np.argsort(self.h[self.band][mine], kind="stable")
            out.append({"fwd0": BEV[0] + c[:, 0].min() * self.cell, "fwd1": BEV[0] + (c[:, 0].max() + 1) * self.cell,
                        "left0": BEV[2] + c[:, 1].min() * self.cell, "left1": BEV[2] + (c[:, 1].max() + 1) * self.cell,
                        "n": int(self.counts[c[:, 0], c[:, 1]].sum()), "top": float(self.top[c[:, 0], c[:, 1]].max()),
                        "above": float(self.top_any[c[:, 0], c[:, 1]].max()),
                        "h": self.h[self.band][mine][order], "xy": self.xy[self.band][mine][order]})
        return out
