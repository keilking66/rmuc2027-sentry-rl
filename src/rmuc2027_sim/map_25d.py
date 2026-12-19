"""RMUC 2027 2.5D navigation and line-of-sight (LOS) map module.

Generates and loads a 5 cm resolution (300 x 560) 2.5D arena map from
``field_meshes.npz`` (RMUC 2027 official CAD export):
- Ground-level physical occupancy (filtering out overhead structures/braces so
  tunnels and passages remain open while side baffles and walls are solid).
- Square-body inflated navigation grid (default ``body_half_extent_m = 0.32``).
- 2.5D heightfield (``height_m``) for 3D line-of-sight raycasting.
- ``can_move(p0, p1)``, ``line_of_sight_3d(p0, p1, z_eye=0.45)``, and
  ``astar_path(p0, p1)`` helpers.
"""

from __future__ import annotations

import heapq
import json
import math
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

_DIAGONAL_COST = math.sqrt(2.0)
_NEIGHBORS = (
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, _DIAGONAL_COST), (-1, 1, _DIAGONAL_COST),
    (1, -1, _DIAGONAL_COST), (1, 1, _DIAGONAL_COST),
)
_NEIGHBORS_BY_MASK = tuple(
    tuple(neighbor for bit, neighbor in enumerate(_NEIGHBORS) if mask & (1 << bit))
    for mask in range(256)
)

# Passage mouths from the existing CAD navigation landmarks, in world meters.
# Bounds are (min x, max x, min y, max y).
TUNNEL_BOUNDS = (
    (-1.50, -0.40, 7.20, 8.00),
    (-0.60, 0.60, 8.15, 8.95),
    (0.40, 1.50, -4.75, -3.95),
    (-0.60, 0.60, -5.70, -4.90),
    (4.15, 4.95, 6.20, 7.50),
    (-4.95, -4.15, -4.30, -3.00),
)

# 3-step stair bridges connecting Trapezoid Highland (0.20m) to Highground 制高点 (0.40m).
# Symmetric around (0.0, 1.6243434); passable by climbing-capable Heavy Robot in V8.
HEAVY_STAIRS_BOUNDS = (
    (-11.95, -10.35, 5.55, 7.15),  # Red 3-step stairs
    (10.35, 11.95, -3.90, -2.30),  # Blue 3-step stairs
)

# 2-step stairways directly in front of Red/Blue Fortresses connecting floor (0.00m)
# -> Step 1 (0.20m) -> Central Highland (0.30m). Symmetric around (0.0, 1.6243434).
CENTRAL_STAIRS_BOUNDS = (
    (-5.15, -3.65, 0.67, 2.58),  # Red fortress-front 2-step stairs
    (3.65, 5.15, 0.67, 2.58),    # Blue fortress-front 2-step stairs
)

# 1-step stairways (200mm step) directly in front of the Bumpy Road (起伏路段) leading up
# onto the 0.20m highway deck -> Central Highland ramp. Symmetric around (0.0, 1.6243434).
ONE_STEP_STAIRS_BOUNDS = (
    (-6.05, -5.55, -4.15, -3.45),  # Red 1-step stair before bumpy road
    (5.55, 6.05, 6.70, 7.40),      # Blue 1-step stair before bumpy road
)

# Official RMUC 2027 §4.4.1 Bumpy Road (起伏路段): 70mm periodic ridges (240mm pitch) on the
# 0.20m highway deck between supply/ramp and the highway corridor. Symmetric around (0.0, 1.6243434).
BUMPY_ROAD_BOUNDS = (
    (-8.75, -6.35, -5.85, -3.80),  # Red bumpy road
    (6.35, 8.75, 7.05, 9.10),      # Blue bumpy road
)

# Official RMUC 2027 §4.2.7 Fortresses (堡垒, 20° ramp, octagonal pad, z_max ~= 0.163m, r_elev <= 1.12m).
# Symmetric around (0.0, 1.6243434). Blocked for IMCA sentry when >=20° ramps are forbidden.
FORTRESS_CENTERS = (
    (-7.43, 1.6243434),  # Red fortress (20° ramp)
    (7.43, 1.6243434),   # Blue fortress (20° ramp)
)
FORTRESS_ELEVATED_RADIUS_M = 1.12
FORTRESS_NAV_BLOCK_RADIUS_M = 1.32

# Official RMUC 2027 §4.3.1 Trapezoid Highlands (梯形高地, 23° ramp, z = 0.20m).
# Symmetric around (0.0, 1.6243434). Covers BOTH the rear supply-flank pad (|x|>=7.90) AND the
# full mid-field 23° Trapezoid/Ladder Highland extension out to |x|=1.80 (y>=4.40 Red / y<=-1.15 Blue)
# while preserving the 0.00m flat floor and tunnels. Blocked for IMCA sentry when >=20° ramps are forbidden.
TRAPEZOID_HIGHLAND_BOUNDS = (
    (-13.60, -7.90, 1.82, 8.95),     # Red trapezoid highland (west wing, 23° ramp)
    (-13.60, -1.80, 4.40, 8.95),     # Red trapezoid/ladder highland (full north 23° ramp + plateau)
    (7.90, 13.60, -5.70, 1.43),      # Blue trapezoid highland (east wing, central-symmetric mirror)
    (1.80, 13.60, -5.70, -1.15),     # Blue trapezoid/ladder highland (full south 23° ramp + plateau)
)

# Official RMUC 2027 competition rectangle (28.0 m x 15.0 m)
DEFAULT_X_MIN = -14.0
DEFAULT_X_MAX = 14.0
DEFAULT_Y_MIN = -5.8756566
DEFAULT_Y_MAX = 9.1243434
DEFAULT_RESOLUTION_M = 0.05  # 5 cm -> 300 rows (Y) x 560 cols (X)
DEFAULT_BODY_HALF_EXTENT_M = 0.32

# Vertical band (meters above local walkable surface z_walkable) for 2.5D terrain & obstacle extraction.
# - Walkable surfaces (|n_z| > 0.75, slope < ~41 deg) within [-0.05, +0.45] m above floor_z
#   define the driveable ground/ramp/highland surface z_walkable(x, y).
# - Steep / non-walkable triangles (|n_z| <= 0.75) that intersect the robot lower-body
#   clearance band [z_walkable + 0.06 m, z_walkable + 0.22 m] mark occupancy_raw.
#   Measured tunnel anti-tipping crossbars start at >= 0.235 m above their walkable surface,
#   so they are cleanly excluded while all grounded side baffles, walls, and curbs are solid.
DEFAULT_WALKABLE_NZ_MIN = 0.75
DEFAULT_WALKABLE_Z_MIN_M = -0.05
DEFAULT_WALKABLE_Z_MAX_M = 0.45
DEFAULT_OBS_Z_MIN_M = 0.06
DEFAULT_OBS_Z_MAX_M = 0.22
DEFAULT_LOS_Z_MAX_M = 2.40


def _rasterize_floor_z(
    vertices: np.ndarray,
    faces: np.ndarray,
    x_min: float,
    y_min: float,
    res: float,
    rows: int,
    cols: int,
) -> np.ndarray:
    """Compute local floor Z (meters) on the (rows, cols) grid from p00000."""
    # Evaluate floor Z as a function of Y from top-surface vertices of p00000.
    # The RMUC 2027 floor slopes symmetrically from the centerline (y ~= 1.6243)
    # toward the two long sides. Using per-row max Z of p00000 vertices + linear
    # interpolation across rows gives an exact, noise-free floor profile.
    v = vertices
    y_idx = np.floor((v[:, 1] - y_min) / res).astype(np.int32)
    valid = (y_idx >= 0) & (y_idx < rows)
    y_idx = y_idx[valid]
    z_vals = v[valid, 2]

    row_z = np.full(rows, -np.inf, dtype=np.float64)
    np.maximum.at(row_z, y_idx, z_vals)

    known = np.isfinite(row_z)
    if not np.any(known):
        raise ValueError("Floor mesh p00000 has no vertices within arena Y bounds.")
    all_rows = np.arange(rows, dtype=np.float64)
    row_z_interp = np.interp(all_rows, all_rows[known], row_z[known])
    floor_z = np.broadcast_to(row_z_interp[:, None], (rows, cols)).astype(np.float32).copy()
    return floor_z


def _rasterize_walkable_large(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    x_min: float,
    y_min: float,
    res: float,
    rows: int,
    cols: int,
    floor_z: np.ndarray,
    walkable_z_min: float,
    walkable_z_max: float,
    los_z_max: float,
    z_walkable: np.ndarray,
    height_all: np.ndarray,
) -> None:
    """Rasterize large upward-facing / walkable triangles into z_walkable and height_all."""
    for i in range(v0.shape[0]):
        a, b, c = v0[i], v1[i], v2[i]
        min_x = min(a[0], b[0], c[0])
        max_x = max(a[0], b[0], c[0])
        min_y = min(a[1], b[1], c[1])
        max_y = max(a[1], b[1], c[1])

        c0 = max(0, int(math.floor((min_x - x_min) / res)))
        c1 = min(cols - 1, int(math.floor((max_x - x_min) / res)))
        r0 = max(0, int(math.floor((min_y - y_min) / res)))
        r1 = min(rows - 1, int(math.floor((max_y - y_min) / res)))
        if c0 > c1 or r0 > r1:
            continue

        v0x, v0y = b[0] - a[0], b[1] - a[1]
        v1x, v1y = c[0] - a[0], c[1] - a[1]
        denom = v0x * v1y - v1x * v0y
        if abs(denom) < 1e-10:
            continue

        xs = x_min + (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * res
        ys = y_min + (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * res
        gx, gy = np.meshgrid(xs, ys)

        inv_denom = 1.0 / denom
        dx = gx - a[0]
        dy = gy - a[1]
        u = (dx * v1y - v1x * dy) * inv_denom
        v = (v0x * dy - dx * v0y) * inv_denom
        inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
        if not np.any(inside):
            continue

        rr_rel, cc_rel = np.nonzero(inside)
        rr = rr_rel + r0
        cc = cc_rel + c0
        z_interp = a[2] + u[inside] * (b[2] - a[2]) + v[inside] * (c[2] - a[2])
        h = z_interp - floor_z[rr, cc]

        walk_m = (h >= walkable_z_min) & (h <= walkable_z_max)
        if np.any(walk_m):
            np.maximum.at(z_walkable, (rr[walk_m], cc[walk_m]), np.maximum(0.0, h[walk_m]).astype(np.float32))

        los_m = (h >= 0.06) & (h <= los_z_max)
        if np.any(los_m):
            np.maximum.at(height_all, (rr[los_m], cc[los_m]), h[los_m].astype(np.float32))


def _rasterize_steep_large(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    x_min: float,
    y_min: float,
    res: float,
    rows: int,
    cols: int,
    floor_z: np.ndarray,
    z_walkable: np.ndarray,
    obs_z_min: float,
    obs_z_max: float,
    los_z_max: float,
    occupancy_raw: np.ndarray,
    height_all: np.ndarray,
) -> None:
    """Rasterize large steep/non-walkable triangles against the lower-body clearance band."""
    for i in range(v0.shape[0]):
        a, b, c = v0[i], v1[i], v2[i]
        min_x = min(a[0], b[0], c[0])
        max_x = max(a[0], b[0], c[0])
        min_y = min(a[1], b[1], c[1])
        max_y = max(a[1], b[1], c[1])

        c0 = max(0, int(math.floor((min_x - x_min) / res)))
        c1 = min(cols - 1, int(math.floor((max_x - x_min) / res)))
        r0 = max(0, int(math.floor((min_y - y_min) / res)))
        r1 = min(rows - 1, int(math.floor((max_y - y_min) / res)))
        if c0 > c1 or r0 > r1:
            continue

        v0x, v0y = b[0] - a[0], b[1] - a[1]
        v1x, v1y = c[0] - a[0], c[1] - a[1]
        denom = v0x * v1y - v1x * v0y
        if abs(denom) < 1e-10:
            # Vertical or degenerate triangle in XY: sample along its longest 2D edge
            d_ab = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
            d_ac = (c[0] - a[0]) ** 2 + (c[1] - a[1]) ** 2
            d_bc = (c[0] - b[0]) ** 2 + (c[1] - b[1]) ** 2
            if d_ab >= d_ac and d_ab >= d_bc:
                p_start, p_end = a, b
            elif d_ac >= d_bc:
                p_start, p_end = a, c
            else:
                p_start, p_end = b, c
            dist = math.hypot(p_end[0] - p_start[0], p_end[1] - p_start[1])
            n_steps = max(2, int(math.ceil(dist / (res * 0.5))) + 1)
            ts = np.linspace(0.0, 1.0, n_steps)
            px = p_start[0] + ts * (p_end[0] - p_start[0])
            py = p_start[1] + ts * (p_end[1] - p_start[1])
            pz_min = min(a[2], b[2], c[2])
            pz_max = max(a[2], b[2], c[2])
            cc = np.floor((px - x_min) / res).astype(np.int32)
            rr = np.floor((py - y_min) / res).astype(np.int32)
            m = (cc >= 0) & (cc < cols) & (rr >= 0) & (rr < rows)
            rr, cc = rr[m], cc[m]
            if rr.size == 0:
                continue
            fz = floor_z[rr, cc]
            zw = z_walkable[rr, cc]
            h_min = pz_min - fz
            h_max = pz_max - fz
            hit = (h_max >= zw + obs_z_min) & (h_min <= zw + obs_z_max)
            if np.any(hit):
                occupancy_raw[rr[hit], cc[hit]] = True
            los_m = (h_max >= 0.06) & (h_max <= los_z_max)
            if np.any(los_m):
                np.maximum.at(height_all, (rr[los_m], cc[los_m]), h_max[los_m].astype(np.float32))
            continue

        xs = x_min + (np.arange(c0, c1 + 1, dtype=np.float64) + 0.5) * res
        ys = y_min + (np.arange(r0, r1 + 1, dtype=np.float64) + 0.5) * res
        gx, gy = np.meshgrid(xs, ys)

        inv_denom = 1.0 / denom
        dx = gx - a[0]
        dy = gy - a[1]
        u = (dx * v1y - v1x * dy) * inv_denom
        v = (v0x * dy - dx * v0y) * inv_denom
        inside = (u >= -1e-4) & (v >= -1e-4) & (u + v <= 1.0 + 1e-4)
        if not np.any(inside):
            continue

        rr_rel, cc_rel = np.nonzero(inside)
        rr = rr_rel + r0
        cc = cc_rel + c0
        z_interp = a[2] + u[inside] * (b[2] - a[2]) + v[inside] * (c[2] - a[2])
        h = z_interp - floor_z[rr, cc]
        zw = z_walkable[rr, cc]

        hit = (h >= zw + obs_z_min) & (h <= zw + obs_z_max)
        if np.any(hit):
            occupancy_raw[rr[hit], cc[hit]] = True

        los_m = (h >= 0.06) & (h <= los_z_max)
        if np.any(los_m):
            np.maximum.at(height_all, (rr[los_m], cc[los_m]), h[los_m].astype(np.float32))


@dataclass
class ArenaMap25D:
    """2.5D navigation and line-of-sight map for RMUC 2027."""

    x_min: float
    x_max: float
    y_min: float
    y_max: float
    resolution_m: float
    body_half_extent_m: float
    floor_z_m: np.ndarray        # (rows, cols) float32
    occupancy_raw: np.ndarray    # (rows, cols) bool
    nav_blocked: np.ndarray      # (rows, cols) bool
    height_m: np.ndarray         # (rows, cols) float32
    metadata: dict[str, Any]

    @property
    def rows(self) -> int:
        return int(self.occupancy_raw.shape[0])

    @property
    def cols(self) -> int:
        return int(self.occupancy_raw.shape[1])

    def in_bounds(self, x: float, y: float) -> bool:
        return self.x_min <= x < self.x_max and self.y_min <= y < self.y_max

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        c = int(math.floor((x - self.x_min) / self.resolution_m))
        r = int(math.floor((y - self.y_min) / self.resolution_m))
        return r, c

    def grid_to_world(self, r: int, c: int) -> Tuple[float, float]:
        x = self.x_min + (c + 0.5) * self.resolution_m
        y = self.y_min + (r + 0.5) * self.resolution_m
        return float(x), float(y)

    def is_navigable(self, x: float, y: float) -> bool:
        r, c = self.world_to_grid(x, y)
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return False
        return not bool(self.nav_blocked[r, c])

    def is_in_tunnel(self, x: float, y: float) -> bool:
        """Whether a robot center is in one of the six CAD tunnel passages."""
        for xmin, xmax, ymin, ymax in TUNNEL_BOUNDS:
            if ymin <= y <= ymax and xmin <= x <= xmax:
                return True
        return False

    def is_on_heavy_stairs(self, x: float, y: float) -> bool:
        """Whether a robot center is on one of the two 3-step stair bridges to 制高点."""
        for xmin, xmax, ymin, ymax in HEAVY_STAIRS_BOUNDS:
            if ymin <= y <= ymax and xmin <= x <= xmax:
                return True
        return False

    def is_on_central_stairs(self, x: float, y: float) -> bool:
        """Whether a robot center is on one of the two fortress-front 2-step stairs to Central Highland."""
        for xmin, xmax, ymin, ymax in CENTRAL_STAIRS_BOUNDS:
            if ymin <= y <= ymax and xmin <= x <= xmax:
                return True
        return False

    def is_on_one_step_stairs(self, x: float, y: float) -> bool:
        """Whether a robot center is on one of the two 1-step stairs in front of the bumpy road."""
        for xmin, xmax, ymin, ymax in ONE_STEP_STAIRS_BOUNDS:
            if ymin <= y <= ymax and xmin <= x <= xmax:
                return True
        return False

    def is_on_bumpy_road(self, x: float, y: float) -> bool:
        """Whether a robot center is on one of the two §4.4.1 Bumpy Roads (起伏路段)."""
        for xmin, xmax, ymin, ymax in BUMPY_ROAD_BOUNDS:
            if ymin <= y <= ymax and xmin <= x <= xmax:
                return True
        return False

    def is_on_inclined_slope(self, x: float, y: float) -> bool:
        """Whether (x, y) is physically on an inclined ramp/slope (>= ~9°, excluding flat plateau/fortress tops)."""
        r, c = self.world_to_grid(x, y)
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        z0 = float(self.height_m[r, c])
        step = 4  # 0.20m offset
        for dr, dc in ((step, 0), (-step, 0), (0, step), (0, -step)):
            rr, cc = r + dr, c + dc
            if 0 <= rr < self.rows and 0 <= cc < self.cols and not self.nav_blocked[rr, cc]:
                if abs(float(self.height_m[rr, cc]) - z0) >= 0.032:
                    return True
        return False

    def is_on_slope_or_ramp(self, x: float, y: float) -> bool:
        """Whether (x, y) is on any inclined ramp/slope (>= ~9°) or elevated >=20° platform (Fortress/Trapezoid)."""
        if self.is_on_steep_ramp_ge_20deg(x, y):
            return True
        return self.is_on_inclined_slope(x, y)

    def with_restricted_circle(self, cx: float, cy: float, radius_m: float) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view with a circular restricted zone masked out of nav_blocked."""
        key = (round(float(cx), 3), round(float(cy), 3), round(float(radius_m), 3))
        cache = self.__dict__.setdefault("_restricted_circle_views", {})
        cached = cache.get(key)
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        xs_grid = self.x_min + (np.arange(self.cols) + 0.5) * self.resolution_m
        ys_grid = self.y_min + (np.arange(self.rows) + 0.5) * self.resolution_m
        dx2 = (xs_grid - float(cx)) ** 2
        dy2 = (ys_grid - float(cy)) ** 2
        mask = (dy2[:, None] + dx2[None, :]) <= (float(radius_m) ** 2)
        new_nav |= mask
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "restricted_circle": key},
        )
        cache[key] = view
        return view

    def with_tunnels_blocked(self) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view with all six CAD tunnels masked out of nav_blocked."""
        cached = self.__dict__.get("_tunnels_blocked_view")
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        xs_grid = self.x_min + (np.arange(self.cols) + 0.5) * self.resolution_m
        ys_grid = self.y_min + (np.arange(self.rows) + 0.5) * self.resolution_m
        for xmin, xmax, ymin, ymax in TUNNEL_BOUNDS:
            mask = ((xs_grid >= xmin) & (xs_grid <= xmax))[None, :] & ((ys_grid >= ymin) & (ys_grid <= ymax))[:, None]
            new_nav |= mask
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "tunnels_blocked": True},
        )
        self.__dict__["_tunnels_blocked_view"] = view
        return view

    def with_stairs_blocked(self) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view with all 1-step, 2-step, and 3-step stairs masked out."""
        cached = self.__dict__.get("_stairs_blocked_view")
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        xs_grid = self.x_min + (np.arange(self.cols) + 0.5) * self.resolution_m
        ys_grid = self.y_min + (np.arange(self.rows) + 0.5) * self.resolution_m
        for bounds_group in (CENTRAL_STAIRS_BOUNDS, ONE_STEP_STAIRS_BOUNDS, HEAVY_STAIRS_BOUNDS):
            for xmin, xmax, ymin, ymax in bounds_group:
                mask = ((xs_grid >= xmin) & (xs_grid <= xmax))[None, :] & ((ys_grid >= ymin) & (ys_grid <= ymax))[:, None]
                new_nav |= mask
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "stairs_blocked": True},
        )
        self.__dict__["_stairs_blocked_view"] = view
        return view

    def is_on_steep_ramp_ge_20deg(self, x: float, y: float) -> bool:
        """Whether (x, y) lies on an elevated >=20° ramp/platform (§4.2.7 20° Fortress or §4.3.1 23° Trapezoid Highland)."""
        for fx, fy in FORTRESS_CENTERS:
            if math.hypot(x - fx, y - fy) <= FORTRESS_ELEVATED_RADIUS_M:
                return True
        r, c = self.world_to_grid(x, y)
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return False
        z_val = float(self.height_m[r, c])
        for xmin, xmax, ymin, ymax in TRAPEZOID_HIGHLAND_BOUNDS:
            if xmin <= x <= xmax and ymin <= y <= ymax and z_val >= 0.03:
                return True
        return False

    def with_bumpy_road_blocked(self) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view with both Red/Blue §4.4.1 Bumpy Roads masked out."""
        cached = self.__dict__.get("_bumpy_road_blocked_view")
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        xs_grid = self.x_min + (np.arange(self.cols) + 0.5) * self.resolution_m
        ys_grid = self.y_min + (np.arange(self.rows) + 0.5) * self.resolution_m
        for xmin, xmax, ymin, ymax in BUMPY_ROAD_BOUNDS:
            # V12.7: Add 0.35m safety pad around Bumpy Road so snapped Sentry goals stay well clear of the ridge lip
            mask = (
                ((xs_grid >= xmin - 0.35) & (xs_grid <= xmax + 0.35))[None, :]
                & ((ys_grid >= ymin - 0.35) & (ys_grid <= ymax + 0.35))[:, None]
            )
            new_nav |= mask
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "bumpy_road_blocked": True},
        )
        self.__dict__["_bumpy_road_blocked_view"] = view
        return view

    def with_steep_ramps_blocked(self) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view masking out all >=20° ramps (20° Fortresses + 23° Trapezoid Highlands).

        Preserves 11° highway ramps, 12°/14° Central Highland ramps, 15° outpost tunnel ramps, and 0° flat tunnels.
        """
        cached = self.__dict__.get("_steep_ramps_blocked_view")
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        xs_grid = self.x_min + (np.arange(self.cols) + 0.5) * self.resolution_m
        ys_grid = self.y_min + (np.arange(self.rows) + 0.5) * self.resolution_m
        for fx, fy in FORTRESS_CENTERS:
            d2 = (xs_grid[None, :] - fx) ** 2 + (ys_grid[:, None] - fy) ** 2
            new_nav |= d2 <= (FORTRESS_NAV_BLOCK_RADIUS_M ** 2)
        for xmin, xmax, ymin, ymax in TRAPEZOID_HIGHLAND_BOUNDS:
            mask = (
                ((xs_grid >= xmin - 0.15) & (xs_grid <= xmax + 0.15))[None, :]
                & ((ys_grid >= ymin - 0.15) & (ys_grid <= ymax + 0.15))[:, None]
                & (self.height_m >= 0.02)
            )
            new_nav |= mask
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "steep_ramps_ge_20deg_blocked": True},
        )
        self.__dict__["_steep_ramps_blocked_view"] = view
        return view

    def with_central_stairs_nav(self) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view with the two fortress-front 2-step stairs passable."""
        cached = self.__dict__.get("_central_stairs_nav_view")
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        h = self.height_m
        central_mask = np.zeros_like(new_nav, dtype=bool)
        for xmin, xmax, ymin, ymax in CENTRAL_STAIRS_BOUNDS:
            # Include 0.20m flat floor apron outside stair foot (x=±5.15..±5.35) so robot body-inflation
            # on the 20cm riser does not leave a 1-cell nav seam blocking straight stair approaches/run-ups.
            apron_xmin = xmin - 0.20 if xmin < 0 else xmin
            apron_xmax = xmax + 0.20 if xmax > 0 else xmax
            r0, c0 = self.world_to_grid(apron_xmin, ymin)
            r1, c1 = self.world_to_grid(apron_xmax, ymax)
            r0, r1 = max(0, min(r0, r1)), min(self.rows - 1, max(r0, r1))
            c0, c1 = max(0, min(c0, c1)), min(self.cols - 1, max(c0, c1))
            for r in range(r0, r1 + 1):
                wy = self.y_min + (r + 0.5) * self.resolution_m
                if not (ymin <= wy <= ymax):
                    continue
                for c in range(c0, c1 + 1):
                    wx = self.x_min + (c + 0.5) * self.resolution_m
                    if xmin <= wx <= xmax and h[r, c] <= 0.45:
                        new_nav[r, c] = False
                        central_mask[r, c] = True
                    elif apron_xmin <= wx <= apron_xmax and h[r, c] <= 0.12:
                        new_nav[r, c] = False
                        central_mask[r, c] = True
        # Seal ONLY sheer floor-to-highland cliff edges around the Central Highland perimeter
        # (|x| < 5.5, y in [-2.9, 6.1], outside CENTRAL_STAIRS_BOUNDS and TUNNEL_BOUNDS) where
        # flat floor (h < 0.12m) jumps directly to the 0.30-0.36m plateau (|dh| > 0.23m).
        # This preserves the side tunnels, central assembly platform, and outer B3/R3 approaches.
        cliff = np.zeros_like(new_nav, dtype=bool)
        free = ~new_nav
        ys_grid = self.y_min + (np.arange(self.rows) + 0.5) * self.resolution_m
        xs_grid = self.x_min + (np.arange(self.cols) + 0.5) * self.resolution_m
        central_zone = ((np.abs(xs_grid) < 5.5)[None, :]) & ((ys_grid >= -2.9) & (ys_grid <= 6.1))[:, None]
        for tx0, tx1, ty0, ty1 in TUNNEL_BOUNDS:
            in_t = ((xs_grid >= tx0) & (xs_grid <= tx1))[None, :] & ((ys_grid >= ty0) & (ys_grid <= ty1))[:, None]
            central_zone &= ~in_t
        for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
            r0_s = slice(0, self.rows - dr)
            r1_s = slice(dr, self.rows)
            if dc >= 0:
                c0_s, c1_s = slice(0, self.cols - dc), slice(dc, self.cols)
            else:
                c0_s, c1_s = slice(-dc, self.cols), slice(0, self.cols + dc)
            h0, h1 = h[r0_s, c0_s], h[r1_s, c1_s]
            in_cz = central_zone[r0_s, c0_s] | central_zone[r1_s, c1_s]
            jump = (
                in_cz
                & free[r0_s, c0_s]
                & free[r1_s, c1_s]
                & (np.abs(h1 - h0) > 0.23)
                & (np.minimum(h0, h1) < 0.12)
                & (np.maximum(h0, h1) >= 0.25)
            )
            lower0 = jump & (h0 < h1) & (~central_mask[r0_s, c0_s])
            lower1 = jump & (h1 <= h0) & (~central_mask[r1_s, c1_s])
            cliff[r0_s, c0_s] |= lower0
            cliff[r1_s, c1_s] |= lower1
        new_nav |= cliff
        # Seal tiny unreachable wall-top / behind-wall pockets (<500 cells) while preserving
        # the main arena floor and both Highground (制高点) decks (~1,100 cells each).
        from scipy.ndimage import label as _cc_label

        cc_labels, n_cc = _cc_label(~new_nav)
        if n_cc > 1:
            sizes = np.bincount(cc_labels.ravel())
            for cid in range(1, n_cc + 1):
                if sizes[cid] < 500:
                    new_nav[cc_labels == cid] = True
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "central_stairs_passable": True},
        )
        self.__dict__["_central_stairs_nav_view"] = view
        return view

    def with_heavy_stairs_nav(self) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view with the 3-step stair bridges passable for Heavy Robot."""
        cached = self.__dict__.get("_heavy_stairs_nav_view")
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        for xmin, xmax, ymin, ymax in HEAVY_STAIRS_BOUNDS:
            r0, c0 = self.world_to_grid(xmin, ymin)
            r1, c1 = self.world_to_grid(xmax, ymax)
            r0, r1 = max(0, min(r0, r1)), min(self.rows, max(r0, r1) + 1)
            c0, c1 = max(0, min(c0, c1)), min(self.cols, max(c0, c1) + 1)
            sub_h = self.height_m[r0:r1, c0:c1]
            sub_nav = new_nav[r0:r1, c0:c1]
            sub_nav[sub_h <= 1.0] = False
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "heavy_stairs_passable": True},
        )
        self.__dict__["_heavy_stairs_nav_view"] = view
        return view

    def with_doghole_yaw_aligned_clearance(self) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view aligning the two narrow highway doghole interiors
        to real-vehicle `27sentry_ws` (`yaw_follow_only` 600mm folded chassis inside 750mm CAD tunnel)
        3-cell (~0.15m, ±7.5cm) centerline clearance instead of the 1-cell (0.05m) square-inflation pinch.

        Strictly preserves `occupancy_raw` walls (>=0.30m raw wall clearance), flat tunnel floor (`z<=0.15m`),
        and downstream `with_tunnels_blocked()` / dead-corpse blocking semantics.
        """
        cached = self.__dict__.get("_doghole_yaw_aligned_view")
        if cached is not None:
            return cached
        new_nav = self.nav_blocked.copy()
        # North highway doghole: CAD wall-to-wall free x in [4.325, 5.025], center x=4.675, y in [6.30, 7.45]
        # South highway doghole: CAD wall-to-wall free x in [-5.025, -4.325], center x=-4.675, y in [-4.20, -3.05]
        corridor_boxes = (
            (4.620, 4.730, 6.30, 7.45),
            (-4.730, -4.620, -4.20, -3.05),
        )
        for xmin, xmax, ymin, ymax in corridor_boxes:
            r0, c0 = self.world_to_grid(xmin, ymin)
            r1, c1 = self.world_to_grid(xmax, ymax)
            r0, r1 = max(0, min(r0, r1)), min(self.rows, max(r0, r1) + 1)
            c0, c1 = max(0, min(c0, c1)), min(self.cols, max(c0, c1) + 1)
            sub_raw = self.occupancy_raw[r0:r1, c0:c1]
            sub_z = self.floor_z_m[r0:r1, c0:c1]
            sub_nav = new_nav[r0:r1, c0:c1]
            # Highway doghole floor ramps smoothly 0.00m -> 0.20m highway deck; walls have occupancy_raw=True.
            sub_nav[(~sub_raw) & (sub_z <= 0.25)] = False
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=self.height_m,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=new_nav,
            metadata={**dict(self.metadata), "doghole_yaw_aligned_clearance": True},
        )
        self.__dict__["_doghole_yaw_aligned_view"] = view
        return view

    def can_move(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        step_m: Optional[float] = None,
        *,
        max_step_m: Optional[float] = None,
    ) -> bool:
        """Return True if the straight-line segment p0 -> p1 is collision-free on nav_blocked."""
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        if max_step_m is None:
            if not self.is_navigable(x0, y0) or not self.is_navigable(x1, y1):
                return False
        else:
            prev_r, prev_c = self.world_to_grid(x0, y0)
            end_r, end_c = self.world_to_grid(x1, y1)
            if not (0 <= prev_r < self.rows and 0 <= end_r < self.rows
                    and 0 <= prev_c < self.cols and 0 <= end_c < self.cols):
                return False
            if self.nav_blocked[prev_r, prev_c] or self.nav_blocked[end_r, end_c]:
                return False
            row_delta, col_delta = end_r - prev_r, end_c - prev_c
            if row_delta == col_delta == 0:
                return True
            edges = self._step_edges(max_step_m)
            if abs(row_delta) + abs(col_delta) == 1:
                return bool(edges[row_delta + 1, col_delta + 1, prev_r, prev_c])

        dist = math.hypot(x1 - x0, y1 - y0)
        if dist == 0.0:
            return True

        step = step_m if step_m is not None else self.resolution_m * 0.5
        if max_step_m is not None:
            step = min(step, self.resolution_m / 3)
            n = max(1, math.ceil(dist / step))
            edge_mv_cache = self.__dict__.setdefault("_step_edges_mv_by_limit", {})
            edges_mv = edge_mv_cache.get(max_step_m)
            if edges_mv is None:
                edges_mv = memoryview(np.ascontiguousarray(edges, dtype=np.uint8).ravel())
                edge_mv_cache[max_step_m] = edges_mv
            inv_res = 1.0 / self.resolution_m
            x_min = self.x_min
            y_min = self.y_min
            rows = self.rows
            cols = self.cols
            rc_size = rows * cols
            dx = (x1 - x0) / n
            dy = (y1 - y0) / n
            for i in range(1, n + 1):
                r = int(math.floor((y0 + dy * i - y_min) * inv_res))
                c = int(math.floor((x0 + dx * i - x_min) * inv_res))
                dr, dc = r - prev_r, c - prev_c
                if dr or dc:
                    if not edges_mv[((dr + 1) * 3 + (dc + 1)) * rc_size + prev_r * cols + prev_c]:
                        return False
                prev_r, prev_c = r, c
            return True
        n_steps = max(1, int(math.ceil(dist / step)))
        inv_res = 1.0 / self.resolution_m
        x_min = self.x_min
        y_min = self.y_min
        rows = self.rows
        cols = self.cols
        nav_flat = self.__dict__.get("_nav_blocked_mv")
        if nav_flat is None:
            nav_flat = memoryview(np.ascontiguousarray(self.nav_blocked, dtype=np.uint8).ravel())
            self.__dict__["_nav_blocked_mv"] = nav_flat
        dx = (x1 - x0) / n_steps
        dy = (y1 - y0) / n_steps
        for i in range(n_steps + 1):
            c = int(math.floor((x0 + dx * i - x_min) * inv_res))
            r = int(math.floor((y0 + dy * i - y_min) * inv_res))
            if r < 0 or r >= rows or c < 0 or c >= cols or nav_flat[r * cols + c]:
                return False
        return True

    def _step_edges(self, limit_m: float) -> np.ndarray:
        cache = self.__dict__.setdefault("_step_edges_by_limit", {})
        if limit_m in cache:
            return cache[limit_m]

        free = ~self.nav_blocked
        # On navigable cells inside tunnels, height_m can store the 0.35-0.45m overhead
        # tunnel crossbar roof rather than the flat 0.00/0.20m tunnel floor underneath.
        # Floor-level tunnel cells are strictly continuous for ground robots passing through.
        floor = self.height_m.copy()
        for xmin, xmax, ymin, ymax in TUNNEL_BOUNDS:
            r0_t, c0_t = self.world_to_grid(xmin, ymin)
            r1_t, c1_t = self.world_to_grid(xmax, ymax)
            r0_t, r1_t = max(0, min(r0_t, r1_t)), min(self.rows - 1, max(r0_t, r1_t))
            c0_t, c1_t = max(0, min(c0_t, c1_t)), min(self.cols - 1, max(c0_t, c1_t))
            sub_free = free[r0_t : r1_t + 1, c0_t : c1_t + 1]
            sub_h = floor[r0_t : r1_t + 1, c0_t : c1_t + 1]
            low_cells = sub_h[sub_free & (sub_h <= 0.25)]
            if low_cells.size > 0:
                tun_floor = float(np.median(low_cells))
                overhead = sub_free & (sub_h > 0.25)
                if np.any(overhead):
                    sub_h[overhead] = tun_floor
        edges = np.zeros((3, 3, self.rows, self.cols), dtype=bool)
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                r0 = slice(max(0, -dr), self.rows - max(0, dr))
                c0 = slice(max(0, -dc), self.cols - max(0, dc))
                r1 = slice(max(0, dr), self.rows - max(0, -dr))
                c1 = slice(max(0, dc), self.cols - max(0, -dc))
                origin, dest = (r0, c0), (r1, c1)
                allowed = free[origin] & free[dest] & (np.abs(floor[dest] - floor[origin]) <= limit_m)
                if dr and dc:
                    for corner in ((r1, c0), (r0, c1)):
                        allowed &= free[corner]
                        allowed &= np.abs(floor[corner] - floor[origin]) <= limit_m
                        allowed &= np.abs(floor[dest] - floor[corner]) <= limit_m
                edges[dr + 1, dc + 1, r0, c0] = allowed
        cache[limit_m] = edges
        return edges

    def _step_route_index(self, limit_m: float) -> tuple[np.ndarray, np.ndarray, bytes]:
        cache = self.__dict__.setdefault("_step_route_indexes", {})
        if limit_m in cache:
            return cache[limit_m]

        edges = self._step_edges(limit_m).copy()
        edges[1, 1] = False
        dr, dc, r, c = np.nonzero(edges)
        origin = r * self.cols + c
        dest = (r + dr - 1) * self.cols + c + dc - 1
        cost = np.where((dr == 1) | (dc == 1), 1.0, math.sqrt(2.0))
        size = self.rows * self.cols
        graph = csr_matrix((cost, (origin, dest)), shape=(size, size))
        _, labels = connected_components(graph, directed=False)

        # Landmark distances tighten A*'s lower bound around walls and cliffs.
        largest = int(np.bincount(labels).argmax())
        cells = np.flatnonzero(labels == largest)
        landmarks = [int(cells[0])]
        distances = []
        for _ in range(min(8, len(cells))):
            distances.append(dijkstra(graph, indices=landmarks[-1]))
            farthest = np.min(np.asarray(distances)[:, cells], axis=0).argmax()
            landmarks.append(int(cells[farthest]))
        neighbor_mask = np.zeros((self.rows, self.cols), dtype=np.uint8)
        for bit, (dr, dc, _) in enumerate(_NEIGHBORS):
            neighbor_mask[edges[dr + 1, dc + 1]] |= 1 << bit
        index = (labels.reshape(self.rows, self.cols),
                 np.asarray(distances).reshape(-1, self.rows, self.cols), neighbor_mask.tobytes())
        cache[limit_m] = index
        return index

    def with_central_obstacle_los_height(self, min_height_m: float = 2.2) -> "ArenaMap25D":
        """Return a cached ArenaMap25D view whose central rune/pillar blocked cells enforce LOS occlusion height.

        Fixes the CAD heightfield gap where the diagonal central obstacle box is marked
        ``nav_blocked=True`` but only 2 pillar pixels had height > 1.0 m while 3715 blocked
        cells sat at 0.0-0.4 m (allowing shots at z+0.55 m to pass through the obstacle).
        """
        key = float(min_height_m)
        cache = self.__dict__.setdefault("_central_los_views", {})
        cached = cache.get(key)
        if cached is not None:
            return cached
        new_h = self.height_m.copy()
        cy = 0.5 * (self.y_min + self.y_max)
        r0, c0 = self.world_to_grid(-2.2, cy - 2.0)
        r1, c1 = self.world_to_grid(2.2, cy + 2.0)
        r0, r1 = max(0, min(r0, r1)), min(self.rows, max(r0, r1) + 1)
        c0, c1 = max(0, min(c0, c1)), min(self.cols, max(c0, c1) + 1)
        sub_mask = self.nav_blocked[r0:r1, c0:c1]
        sub_h = new_h[r0:r1, c0:c1]
        sub_h[sub_mask] = np.maximum(sub_h[sub_mask], key)
        view = ArenaMap25D(
            x_min=self.x_min,
            x_max=self.x_max,
            y_min=self.y_min,
            y_max=self.y_max,
            resolution_m=self.resolution_m,
            body_half_extent_m=self.body_half_extent_m,
            floor_z_m=self.floor_z_m,
            height_m=new_h,
            occupancy_raw=self.occupancy_raw,
            nav_blocked=self.nav_blocked,
            metadata={**dict(self.metadata), "central_obstacle_min_los_height_m": key},
        )
        cache[key] = view
        return view

    def line_of_sight_3d(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        z_eye: float = 0.45,
        z_target: Optional[float] = None,
    ) -> bool:
        """3D line-of-sight raycast against the 2.5D heightfield ``height_m``.

        ``p0`` and ``p1`` may be 2D ``(x, y)`` (using ``z_eye`` / ``z_target``
        above local floor) or 3D ``(x, y, z)`` (where ``z`` is height above
        local floor).
        """
        x0, y0 = float(p0[0]), float(p0[1])
        x1, y1 = float(p1[0]), float(p1[1])
        z0 = float(p0[2]) if len(p0) >= 3 else float(z_eye)
        z1 = float(p1[2]) if len(p1) >= 3 else (float(z_target) if z_target is not None else float(z_eye))

        x0, x1 = (x0 - self.x_min) / self.resolution_m, (x1 - self.x_min) / self.resolution_m
        y0, y1 = (y0 - self.y_min) / self.resolution_m, (y1 - self.y_min) / self.resolution_m
        if not (0 <= x0 < self.cols and 0 <= x1 < self.cols
                and 0 <= y0 < self.rows and 0 <= y1 < self.rows):
            return False
        height_flat = self.__dict__.get("_height_mv")
        if height_flat is None:
            height_flat = memoryview(np.ascontiguousarray(self.height_m, dtype=np.float64).ravel())
            self.__dict__["_height_mv"] = height_flat
        cols = self.cols
        rows = self.rows
        cx, cy = int(x0), int(y0)
        ex, ey = int(x1), int(y1)
        if height_flat[cy * cols + cx] >= z0 or height_flat[ey * cols + ex] >= z1:
            return False
        if cx == ex and cy == ey:
            return True

        # Exact grid-boundary DDA traversal: every nonzero interval lies in one cell.
        dx = x1 - x0
        dy = y1 - y0
        dz = z1 - z0
        dz_nonneg = dz >= 0.0
        if dx > 0.0:
            step_x = 1
            t_max_x = (cx + 1.0 - x0) / dx
            t_delta_x = 1.0 / dx
        elif dx < 0.0:
            step_x = -1
            t_max_x = (cx - x0) / dx
            t_delta_x = -1.0 / dx
        else:
            step_x = 0
            t_max_x = math.inf
            t_delta_x = math.inf

        if dy > 0.0:
            step_y = 1
            t_max_y = (cy + 1.0 - y0) / dy
            t_delta_y = 1.0 / dy
        elif dy < 0.0:
            step_y = -1
            t_max_y = (cy - y0) / dy
            t_delta_y = -1.0 / dy
        else:
            step_y = 0
            t_max_y = math.inf
            t_delta_y = math.inf

        t_cur = 0.0
        while True:
            t_next = t_max_x if t_max_x < t_max_y else t_max_y
            if t_next > 1.0:
                t_next = 1.0
            if t_next > t_cur:
                lowest_ray_z = z0 + dz * (t_cur if dz_nonneg else t_next)
                if height_flat[cy * cols + cx] >= lowest_ray_z:
                    return False
            if t_next >= 1.0:
                return True
            t_cur = t_next
            if t_max_x <= t_next:
                cx += step_x
                t_max_x += t_delta_x
            if t_max_y <= t_next:
                cy += step_y
                t_max_y += t_delta_y
            if cx < 0 or cx >= cols or cy < 0 or cy >= rows:
                return True

    def astar_path(
        self,
        p0: Sequence[float],
        p1: Sequence[float],
        *,
        max_step_m: Optional[float] = None,
        heuristic_weight: float = 1.0,
        blocked_disks: Sequence[Tuple[float, float, float]] = (),
    ) -> Optional[list[Tuple[float, float]]]:
        """8-connected A* path on ``nav_blocked``.

        Returns a list of ``(x, y)`` world coordinates from ``p0`` to ``p1``,
        or ``None`` if either endpoint is blocked or no path exists.
        A heuristic weight above 1 trades shortest-path optimality for speed.
        Optional ``blocked_disks`` = ``((cx, cy, radius_m), ...)`` temporarily masks
        robot-occupied chokepoints during stall detour replanning with zero overhead
        when empty.
        """
        sr, sc = self.world_to_grid(float(p0[0]), float(p0[1]))
        gr, gc = self.world_to_grid(float(p1[0]), float(p1[1]))

        if not (0 <= sr < self.rows and 0 <= sc < self.cols):
            return None
        if not (0 <= gr < self.rows and 0 <= gc < self.cols):
            return None
        if self.nav_blocked[sr, sc] or self.nav_blocked[gr, gc]:
            return None
        if (sr, sc) == (gr, gc):
            return [self.grid_to_world(sr, sc)]

        blocked = self.nav_blocked
        landmark_flat = None
        neighbor_mask = None
        if max_step_m is not None:
            labels, distances, neighbor_mask = self._step_route_index(max_step_m)
            if labels[sr, sc] != labels[gr, gc]:
                return None
            to_goal = distances[:, gr, gc]
            if np.isfinite(to_goal).all():
                first, second = np.argsort(np.abs(distances[:, sr, sc] - to_goal))[-2:]
                landmark_h = np.maximum(np.abs(distances[first] - to_goal[first]),
                                        np.abs(distances[second] - to_goal[second]))
                landmark_flat = memoryview(np.ascontiguousarray(landmark_h, dtype=np.float64).ravel())
        rows, cols = self.rows, self.cols

        g_score = array("d", [math.inf]) * (rows * cols)
        start_cell = sr * cols + sc
        g_score[start_cell] = 0.0
        came_from: dict[Tuple[int, int], Tuple[int, int]] = {}
        closed = bytearray(rows * cols)
        if blocked_disks:
            res = float(self.resolution_m)
            inv_res = 1.0 / res
            goal_cell = gr * cols + gc
            for dcx, dcy, dr_m in blocked_disks:
                cr, cc = self.world_to_grid(float(dcx), float(dcy))
                r_cells = int(math.ceil(float(dr_m) * inv_res))
                r2 = float(dr_m) * float(dr_m)
                r_lo = max(0, cr - r_cells)
                r_hi = min(rows - 1, cr + r_cells)
                c_lo = max(0, cc - r_cells)
                c_hi = min(cols - 1, cc + r_cells)
                for rr in range(r_lo, r_hi + 1):
                    wy = self.y_min + (rr + 0.5) * res
                    dy2 = (wy - float(dcy)) ** 2
                    row_off = rr * cols
                    for cc_i in range(c_lo, c_hi + 1):
                        wx = self.x_min + (cc_i + 0.5) * res
                        if (wx - float(dcx)) ** 2 + dy2 <= r2:
                            cid = row_off + cc_i
                            if cid != start_cell and cid != goal_cell:
                                closed[cid] = 1
        diag_extra = _DIAGONAL_COST - 2.0
        heappop = heapq.heappop
        heappush = heapq.heappush

        dr0 = abs(sr - gr)
        dc0 = abs(sc - gc)
        h0 = (dr0 + dc0) + diag_extra * (dr0 if dr0 < dc0 else dc0)
        if landmark_flat is not None:
            lh0 = landmark_flat[start_cell]
            if lh0 > h0:
                h0 = lh0
        open_heap: list[Tuple[float, float, int, int]] = [(heuristic_weight * h0, 0.0, sr, sc)]

        expansions = 0
        max_expansions = 16000 if blocked_disks else 0
        while open_heap:
            _, g_cur, r, c = heappop(open_heap)
            cell = r * cols + c
            if closed[cell]:
                continue
            closed[cell] = 1
            if max_expansions:
                expansions += 1
                if expansions > max_expansions:
                    return None

            if r == gr and c == gc:
                path_cells: list[Tuple[int, int]] = [(r, c)]
                cur = (r, c)
                while cur in came_from:
                    cur = came_from[cur]
                    path_cells.append(cur)
                path_cells.reverse()
                return [self.grid_to_world(pr, pc) for pr, pc in path_cells]

            neighbors = _NEIGHBORS if neighbor_mask is None else _NEIGHBORS_BY_MASK[neighbor_mask[cell]]
            for dr, dc, step_cost in neighbors:
                nr, nc = r + dr, c + dc
                if neighbor_mask is None:
                    if nr < 0 or nr >= rows or nc < 0 or nc >= cols or blocked[nr, nc]:
                        continue
                    if dr and dc and (blocked[r + dr, c] or blocked[r, c + dc]):
                        continue
                next_cell = nr * cols + nc
                if closed[next_cell]:
                    continue
                tentative_g = g_cur + step_cost
                if tentative_g < g_score[next_cell]:
                    g_score[next_cell] = tentative_g
                    came_from[(nr, nc)] = (r, c)
                    hdr = abs(nr - gr)
                    hdc = abs(nc - gc)
                    h_val = (hdr + hdc) + diag_extra * (hdr if hdr < hdc else hdc)
                    if landmark_flat is not None:
                        lh = landmark_flat[next_cell]
                        if lh > h_val:
                            h_val = lh
                    heappush(open_heap, (tentative_g + heuristic_weight * h_val, tentative_g, nr, nc))

        return None

    def save(self, npz_path: Path | str, json_path: Optional[Path | str] = None) -> None:
        npz_path = Path(npz_path)
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            npz_path,
            floor_z_m=self.floor_z_m.astype(np.float32),
            occupancy_raw=self.occupancy_raw.astype(np.uint8),
            nav_blocked=self.nav_blocked.astype(np.uint8),
            height_m=self.height_m.astype(np.float32),
            bounds=np.array(
                [self.x_min, self.x_max, self.y_min, self.y_max, self.resolution_m, self.body_half_extent_m],
                dtype=np.float64,
            ),
        )
        if json_path is not None:
            json_path = Path(json_path)
            json_path.parent.mkdir(parents=True, exist_ok=True)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(self.metadata, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, npz_path: Path | str, json_path: Optional[Path | str] = None) -> "ArenaMap25D":
        npz_path = Path(npz_path)
        data = np.load(npz_path)
        bounds = data["bounds"]
        x_min, x_max, y_min, y_max, res, half_ext = [float(v) for v in bounds]

        meta: dict[str, Any] = {}
        if json_path is None:
            candidate = npz_path.with_suffix(".json")
            if candidate.exists():
                json_path = candidate
        if json_path is not None and Path(json_path).exists():
            with open(json_path, "r", encoding="utf-8") as f:
                meta = json.load(f)

        return cls(
            x_min=x_min,
            x_max=x_max,
            y_min=y_min,
            y_max=y_max,
            resolution_m=res,
            body_half_extent_m=half_ext,
            floor_z_m=data["floor_z_m"].astype(np.float32),
            occupancy_raw=data["occupancy_raw"].astype(bool),
            nav_blocked=data["nav_blocked"].astype(bool),
            height_m=data["height_m"].astype(np.float32),
            metadata=meta,
        )


def build_map_25d(
    mesh_npz_path: Path | str,
    output_npz_path: Optional[Path | str] = None,
    output_json_path: Optional[Path | str] = None,
    x_min: float = DEFAULT_X_MIN,
    x_max: float = DEFAULT_X_MAX,
    y_min: float = DEFAULT_Y_MIN,
    y_max: float = DEFAULT_Y_MAX,
    resolution_m: float = DEFAULT_RESOLUTION_M,
    body_half_extent_m: float = DEFAULT_BODY_HALF_EXTENT_M,
    obs_z_min_m: float = DEFAULT_OBS_Z_MIN_M,
    obs_z_max_m: float = DEFAULT_OBS_Z_MAX_M,
    walkable_nz_min: float = DEFAULT_WALKABLE_NZ_MIN,
    walkable_z_min_m: float = DEFAULT_WALKABLE_Z_MIN_M,
    walkable_z_max_m: float = DEFAULT_WALKABLE_Z_MAX_M,
    los_z_max_m: float = DEFAULT_LOS_Z_MAX_M,
) -> ArenaMap25D:
    """Build the 2.5D navigation & LOS map from ``field_meshes.npz``."""
    mesh_npz_path = Path(mesh_npz_path)
    cols = int(round((x_max - x_min) / resolution_m))
    rows = int(round((y_max - y_min) / resolution_m))

    data = np.load(mesh_npz_path)
    part_ids = sorted({k.split("_")[0] for k in data.files if k.endswith("_vertices")})

    if "p00000" not in part_ids:
        raise ValueError("Expected floor mesh part 'p00000' in field_meshes.npz.")

    floor_z = _rasterize_floor_z(
        data["p00000_vertices"],
        data["p00000_faces"],
        x_min,
        y_min,
        resolution_m,
        rows,
        cols,
    )

    z_walkable = np.zeros((rows, cols), dtype=np.float32)
    occupancy_raw = np.zeros((rows, cols), dtype=bool)
    height_all = np.zeros((rows, cols), dtype=np.float32)

    parts_processed = 0
    large_tris_total = 0

    # Cache per-part triangle arrays for the two geometry passes
    active_parts: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for pid in part_ids:
        if pid == "p00000":
            continue
        verts = data[f"{pid}_vertices"]
        faces = data[f"{pid}_faces"]
        if verts.size == 0 or faces.size == 0:
            continue

        # Quick AABB reject against arena XY bounds
        vmin = verts.min(axis=0)
        vmax = verts.max(axis=0)
        if vmax[0] < x_min or vmin[0] > x_max or vmax[1] < y_min or vmin[1] > y_max:
            continue

        parts_processed += 1
        v0 = verts[faces[:, 0]]
        v1 = verts[faces[:, 1]]
        v2 = verts[faces[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        norm_len = np.linalg.norm(normals, axis=1)
        abs_nz = np.abs(normals[:, 2] / np.maximum(norm_len, 1e-12))
        active_parts.append((v0, v1, v2, abs_nz))

    # Pass 1: Compute walkable ground/ramp/highland surface z_walkable(x, y)
    # from upward/flat triangles (|n_z| > walkable_nz_min) within [walkable_z_min_m, walkable_z_max_m].
    for v0, v1, v2, abs_nz in active_parts:
        walk_mask = abs_nz > walkable_nz_min
        if not np.any(walk_mask):
            continue
        w0, w1, w2 = v0[walk_mask], v1[walk_mask], v2[walk_mask]

        # Fast vectorized centroid rasterization for small triangles
        cen = (w0 + w1 + w2) / 3.0
        cc = np.floor((cen[:, 0] - x_min) / resolution_m).astype(np.int32)
        rr = np.floor((cen[:, 1] - y_min) / resolution_m).astype(np.int32)
        in_xy = (cc >= 0) & (cc < cols) & (rr >= 0) & (rr < rows)
        if np.any(in_xy):
            rr_v, cc_v = rr[in_xy], cc[in_xy]
            h_v = cen[in_xy, 2] - floor_z[rr_v, cc_v]
            wm = (h_v >= walkable_z_min_m) & (h_v <= walkable_z_max_m)
            if np.any(wm):
                np.maximum.at(z_walkable, (rr_v[wm], cc_v[wm]), np.maximum(0.0, h_v[wm]).astype(np.float32))
            lm = (h_v >= 0.06) & (h_v <= los_z_max_m)
            if np.any(lm):
                np.maximum.at(height_all, (rr_v[lm], cc_v[lm]), h_v[lm].astype(np.float32))

        span_x = np.maximum(np.maximum(w0[:, 0], w1[:, 0]), w2[:, 0]) - np.minimum(np.minimum(w0[:, 0], w1[:, 0]), w2[:, 0])
        span_y = np.maximum(np.maximum(w0[:, 1], w1[:, 1]), w2[:, 1]) - np.minimum(np.minimum(w0[:, 1], w1[:, 1]), w2[:, 1])
        large = (span_x > resolution_m) | (span_y > resolution_m)
        if np.any(large):
            large_tris_total += int(np.count_nonzero(large))
            _rasterize_walkable_large(
                w0[large], w1[large], w2[large],
                x_min, y_min, resolution_m, rows, cols,
                floor_z, walkable_z_min_m, walkable_z_max_m, los_z_max_m,
                z_walkable, height_all,
            )

    # Pass 2: Compute occupancy_raw ONLY from steep / non-walkable triangles (|n_z| <= walkable_nz_min)
    # that intersect the robot lower-body vertical clearance band [z_walkable + obs_z_min_m, z_walkable + obs_z_max_m].
    for v0, v1, v2, abs_nz in active_parts:
        steep_mask = abs_nz <= walkable_nz_min
        if not np.any(steep_mask):
            continue
        s0, s1, s2 = v0[steep_mask], v1[steep_mask], v2[steep_mask]

        # Fast vectorized rasterization for small steep triangles
        cen = (s0 + s1 + s2) / 3.0
        cc = np.floor((cen[:, 0] - x_min) / resolution_m).astype(np.int32)
        rr = np.floor((cen[:, 1] - y_min) / resolution_m).astype(np.int32)
        in_xy = (cc >= 0) & (cc < cols) & (rr >= 0) & (rr < rows)
        if np.any(in_xy):
            rr_v, cc_v = rr[in_xy], cc[in_xy]
            fz = floor_z[rr_v, cc_v]
            zw = z_walkable[rr_v, cc_v]
            z_min = np.minimum(np.minimum(s0[in_xy, 2], s1[in_xy, 2]), s2[in_xy, 2]) - fz
            z_max = np.maximum(np.maximum(s0[in_xy, 2], s1[in_xy, 2]), s2[in_xy, 2]) - fz
            hit = (z_max >= zw + obs_z_min_m) & (z_min <= zw + obs_z_max_m)
            if np.any(hit):
                occupancy_raw[rr_v[hit], cc_v[hit]] = True
            lm = (z_max >= 0.06) & (z_max <= los_z_max_m)
            if np.any(lm):
                np.maximum.at(height_all, (rr_v[lm], cc_v[lm]), z_max[lm].astype(np.float32))

        span_x = np.maximum(np.maximum(s0[:, 0], s1[:, 0]), s2[:, 0]) - np.minimum(np.minimum(s0[:, 0], s1[:, 0]), s2[:, 0])
        span_y = np.maximum(np.maximum(s0[:, 1], s1[:, 1]), s2[:, 1]) - np.minimum(np.minimum(s0[:, 1], s1[:, 1]), s2[:, 1])
        large = (span_x > resolution_m) | (span_y > resolution_m)
        if np.any(large):
            large_tris_total += int(np.count_nonzero(large))
            _rasterize_steep_large(
                s0[large], s1[large], s2[large],
                x_min, y_min, resolution_m, rows, cols,
                floor_z, z_walkable, obs_z_min_m, obs_z_max_m, los_z_max_m,
                occupancy_raw, height_all,
            )

    # 2.5D heightfield for 3D LOS:
    # Keep full height_all on ground-connected obstacles, and terrain z_walkable
    # on walkable platforms/ramps/floor so overhead tunnel crossbars do not block LOS.
    height_m = np.where(occupancy_raw, height_all, z_walkable).astype(np.float32)

    # Square-body inflation for navigation grid
    inflate_cells = int(math.ceil(body_half_extent_m / resolution_m))
    kernel_size = 2 * inflate_cells + 1
    nav_blocked = maximum_filter(occupancy_raw, size=kernel_size, mode="constant", cval=True)

    # Also enforce perimeter boundary margin so the full robot envelope stays in bounds
    if inflate_cells > 0:
        nav_blocked[:inflate_cells, :] = True
        nav_blocked[-inflate_cells:, :] = True
        nav_blocked[:, :inflate_cells] = True
        nav_blocked[:, -inflate_cells:] = True

    metadata: dict[str, Any] = {
        "schema": "rmuc2027.arena_25d.v1",
        "source_mesh_npz": str(mesh_npz_path),
        "bounds_m": {"x_min": x_min, "x_max": x_max, "y_min": y_min, "y_max": y_max},
        "grid_shape": [rows, cols],
        "resolution_m": resolution_m,
        "body_half_extent_m": body_half_extent_m,
        "inflate_cells": inflate_cells,
        "walkable_nz_min": walkable_nz_min,
        "walkable_z_band_m": [walkable_z_min_m, walkable_z_max_m],
        "obs_z_band_m": [obs_z_min_m, obs_z_max_m],
        "los_z_max_m": los_z_max_m,
        "parts_processed": parts_processed,
        "large_triangles_rasterized": large_tris_total,
        "stats": {
            "total_cells": int(rows * cols),
            "raw_occupied_cells": int(np.count_nonzero(occupancy_raw)),
            "raw_occupied_ratio": round(float(np.mean(occupancy_raw)), 4),
            "nav_free_cells": int(np.count_nonzero(~nav_blocked)),
            "nav_free_ratio": round(float(np.mean(~nav_blocked)), 4),
            "height_max_m": round(float(np.max(height_m)), 4),
            "height_p95_occupied_m": round(
                float(np.percentile(height_m[occupancy_raw], 95)) if np.any(occupancy_raw) else 0.0,
                4,
            ),
        },
    }

    arena = ArenaMap25D(
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        resolution_m=resolution_m,
        body_half_extent_m=body_half_extent_m,
        floor_z_m=floor_z,
        occupancy_raw=occupancy_raw,
        nav_blocked=nav_blocked,
        height_m=height_m,
        metadata=metadata,
    )

    if output_npz_path is not None:
        arena.save(output_npz_path, output_json_path)

    return arena


if __name__ == "__main__":
    base = Path(__file__).resolve().parents[2] / "assets" / "rmuc2027"
    arena = build_map_25d(
        mesh_npz_path=base / "field_meshes.npz",
        output_npz_path=base / "arena_25d_v1.npz",
        output_json_path=base / "arena_25d_v1.json",
    )
    print(json.dumps(arena.metadata, indent=2, ensure_ascii=False))
