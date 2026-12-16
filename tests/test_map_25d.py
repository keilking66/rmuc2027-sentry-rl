"""Unit tests for the RMUC 2027 2.5D navigation & LOS map module."""

from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import label

from rmuc2027_sim.map_25d import ArenaMap25D

ASSETS_DIR = Path(__file__).resolve().parents[1] / "assets" / "rmuc2027"
MAP_NPZ = ASSETS_DIR / "arena_25d_v1.npz"
MAP_JSON = ASSETS_DIR / "arena_25d_v1.json"


@pytest.fixture(scope="module")
def arena() -> ArenaMap25D:
    assert MAP_NPZ.exists(), f"Missing generated map artifact: {MAP_NPZ}"
    assert MAP_JSON.exists(), f"Missing generated map metadata: {MAP_JSON}"
    return ArenaMap25D.load(MAP_NPZ, MAP_JSON)


def test_map_shape_and_bounds(arena: ArenaMap25D) -> None:
    assert (arena.rows, arena.cols) == (300, 560)
    assert arena.resolution_m == pytest.approx(0.05)
    assert arena.body_half_extent_m == pytest.approx(0.32)
    assert arena.x_min == pytest.approx(-14.0)
    assert arena.x_max == pytest.approx(14.0)
    assert arena.y_min == pytest.approx(-5.8756566)
    assert arena.y_max == pytest.approx(9.1243434)
    assert arena.occupancy_raw.shape == (300, 560)
    assert arena.nav_blocked.shape == (300, 560)
    assert arena.height_m.shape == (300, 560)
    # Inflation must be a superset of raw occupancy
    assert np.all(arena.nav_blocked[arena.occupancy_raw])


def test_navigation_connectivity_and_astar(arena: ArenaMap25D) -> None:
    free = ~arena.nav_blocked
    free_count = int(np.count_nonzero(free))
    assert free_count > 50_000

    labels, num_cc = label(free)
    assert num_cc >= 1
    sizes = np.bincount(labels.ravel())[1:]
    largest_cc_id = int(np.argmax(sizes)) + 1
    assert sizes[largest_cc_id - 1] / free_count > 0.90

    # Pick a navigable point on the Red side (x < -10) and Blue side (x > 10) in the main component
    rr_red, cc_red = np.nonzero((labels == largest_cc_id) & (np.arange(arena.cols)[None, :] < 80))
    rr_blue, cc_blue = np.nonzero((labels == largest_cc_id) & (np.arange(arena.cols)[None, :] > 480))
    assert rr_red.size > 0 and rr_blue.size > 0

    p_red = arena.grid_to_world(int(rr_red[len(rr_red) // 2]), int(cc_red[len(cc_red) // 2]))
    p_blue = arena.grid_to_world(int(rr_blue[len(rr_blue) // 2]), int(cc_blue[len(cc_blue) // 2]))

    path = arena.astar_path(p_red, p_blue)
    assert path is not None
    assert len(path) > 100
    # Every waypoint along the A* path must be navigable
    for wp in path:
        assert arena.is_navigable(wp[0], wp[1])

    # Short step along the path must pass can_move
    assert arena.can_move(path[0], path[min(5, len(path) - 1)])
    # Out-of-bounds move must fail can_move
    assert not arena.can_move(path[0], (-15.0, 0.0))


def test_central_highland_and_six_tunnels_passable(arena: ArenaMap25D) -> None:
    # 1. A* path can traverse from the Red side onto the Central Highland
    path_highland = arena.astar_path((-8.0, 1.5), (2.0, 2.0))
    assert path_highland is not None and len(path_highland) > 50
    for wp in path_highland:
        assert arena.is_navigable(wp[0], wp[1])

    # 2. All 6 tunnels (狗洞) are passable in nav_blocked while their side baffles remain blocked
    tunnels = [
        ("top_left", (-1.5, 7.60), (-0.4, 7.60), (-0.95, 8.05)),
        ("top_mid", (-0.6, 8.55), (0.6, 8.55), (0.0, 8.10)),
        ("bot_right", (0.4, -4.35), (1.5, -4.35), (0.95, -4.80)),
        ("bot_mid", (-0.6, -5.30), (0.6, -5.30), (0.0, -4.85)),
        ("upper_right", (4.55, 6.20), (4.55, 7.50), (5.05, 6.90)),
        ("lower_left", (-4.55, -4.30), (-4.55, -3.00), (-5.05, -3.65)),
    ]
    for name, p0, p1, baffle_pt in tunnels:
        path = arena.astar_path(p0, p1)
        assert path is not None, f"Tunnel {name} should be passable from {p0} to {p1}"
        assert not arena.is_navigable(baffle_pt[0], baffle_pt[1]), (
            f"Tunnel {name} side baffle at {baffle_pt} should remain blocked"
        )


def test_los_3d_distinguishes_high_and_low_cover(arena: ArenaMap25D) -> None:
    # 1. Find a high-cover cell (height_m >= 0.80m) with clear low cells on opposite sides
    high_cells = np.argwhere(arena.height_m >= 0.80)
    assert high_cells.shape[0] > 0

    found_high_case = False
    for r, c in high_cells[::25]:
        if c - 15 >= 0 and c + 15 < arena.cols:
            if arena.height_m[r, c - 15] < 0.20 and arena.height_m[r, c + 15] < 0.20:
                p0 = arena.grid_to_world(int(r), int(c - 15))
                p1 = arena.grid_to_world(int(r), int(c + 15))
                # Blocked at sentry eye height (0.45 m)
                assert not arena.line_of_sight_3d(p0, p1, z_eye=0.45)
                # Clear when looking from well above the cover (2.50 m)
                assert arena.line_of_sight_3d(p0, p1, z_eye=2.50)
                found_high_case = True
                break
    assert found_high_case, "Could not find a high-cover test pair"

    # 2. Find a low-cover / platform cell (0.15m <= height_m <= 0.35m) with no tall obstacles nearby
    low_mask = (arena.height_m >= 0.15) & (arena.height_m <= 0.35)
    low_cells = np.argwhere(low_mask)
    assert low_cells.shape[0] > 0

    found_low_case = False
    for r, c in low_cells[::50]:
        if c - 10 >= 0 and c + 10 < arena.cols:
            strip = arena.height_m[r, c - 10 : c + 11]
            if float(np.max(strip)) <= 0.35:
                p0 = arena.grid_to_world(int(r), int(c - 10))
                p1 = arena.grid_to_world(int(r), int(c + 10))
                # Sentry at z_eye=0.45 m CAN see over <= 0.35 m low cover
                assert arena.line_of_sight_3d(p0, p1, z_eye=0.45)
                # But a very low ray (z_eye=0.10 m) IS blocked by that same low cover
                assert not arena.line_of_sight_3d(p0, p1, z_eye=0.10)
                found_low_case = True
                break
    assert found_low_case, "Could not find a low-cover test pair"


def test_replay_ray_is_blocked_by_thin_cad_cover(arena: ArenaMap25D) -> None:
    # Sentry shot at 4.84 s in the V4 seed-221000 replay.
    blue = (2.537595, 6.446257, 0.848737)
    red = (0.357268, 0.373565, 0.982194)
    assert not arena.line_of_sight_3d(blue, red)
    assert not arena.line_of_sight_3d(red, blue)
    assert arena.line_of_sight_3d((*blue[:2], 2.5), (*red[:2], 2.5))
