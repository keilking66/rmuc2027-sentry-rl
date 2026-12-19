"""Layered 2.5D tactical sentry environment for RMUC 2027 (V1.0.0 rules)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import copy
from enum import Enum, IntEnum
import math
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable
import weakref

import numpy as np

from .capability_profile import (
    AlignedPhysicsSpec,
    CapabilityPriorConfig,
    MatchCapabilityProfile,
    SENTRY_AUTO_SPEC,
    aligned_robot_physics_spec,
    estimate_speed_from_power_w,
    infantry_stats_for_level,
    level_from_xp,
    sample_match_capability_profiles,
)
from .map_25d import ArenaMap25D, BUMPY_ROAD_BOUNDS, CENTRAL_STAIRS_BOUNDS, ONE_STEP_STAIRS_BOUNDS, TUNNEL_BOUNDS
from .semantic_queue import (
    SEMANTIC_OBS_DIM,
    SEMANTIC_PAIR_OBS_DIM,
    RadarQueueDirector,
    SemanticQueue,
    encode_semantic_context,
    encode_semantic_pair,
)
from .sentry27_nav import (
    BodyDriveState27,
    RouteSwitchMemory27,
    Sentry27NavParams,
    SpeedProfile27,
    align_waypoints_to_doghole_corridor,
    build_speed_profile_27,
    compute_doghole_aligned_velocity,
    detect_active_doghole_corridor,
    path_length as _path_length_27,
    reverses_route as _reverses_route_27,
)

DEFAULT_ARENA_NPZ = Path(__file__).resolve().parents[2] / "assets" / "rmuc2027" / "arena_25d_v1.npz"
SUPPLY_HEAL_RADIUS_M: float = 2.20

# Module-level cache for loaded ArenaMap25D (landmark & A* caches live on arena.__dict__ to avoid id() leak/aliasing)
_DEFAULT_ARENA_CACHE: Optional[ArenaMap25D] = None
_LANDMARK_CACHE: Dict[int, Dict[str, Dict[str, Tuple[float, float]]]] = {}
_ASTAR_CACHE: Dict[int, Dict[Tuple[int, int, int, int], List[Tuple[float, float]]]] = {}

# Precomputed observation channel index groups for Sim2Real Gaussian observation noise (99-dim obs)
_OBS_HP_IDX = np.array([2, 14, 15, 16, 17, 48, 59, 70, 81, 92], dtype=np.int64)
_OBS_VEL_IDX = np.array([6, 7], dtype=np.int64)
_OBS_POS_XY_IDX = np.array(
    [20 + 3 * i + k for i in range(8) for k in (0, 1)]
    + [44 + 11 * u + k for u in range(5) for k in (1, 2)],
    dtype=np.int64,
)
_OBS_POS_Z_IDX = np.array(
    [5] + [20 + 3 * i + 2 for i in range(8)] + [44 + 11 * u + 3 for u in range(5)],
    dtype=np.int64,
)


def load_default_arena() -> Union[ArenaMap25D, "SyntheticArena25D"]:
    """Load the cached RMUC 2027 2.5D CAD arena map (fallback to SyntheticArena25D)."""
    global _DEFAULT_ARENA_CACHE
    if _DEFAULT_ARENA_CACHE is not None:
        return _DEFAULT_ARENA_CACHE
    if DEFAULT_ARENA_NPZ.exists():
        _DEFAULT_ARENA_CACHE = ArenaMap25D.load(DEFAULT_ARENA_NPZ)
        return _DEFAULT_ARENA_CACHE
    return SyntheticArena25D()


@runtime_checkable
class Arena25D(Protocol):
    """Protocol for 2.5D arena geometry and line-of-sight queries."""

    width_m: float
    height_m: float

    def elevation_at(self, x: float, y: float) -> float:
        """Return terrain elevation z (meters) at (x, y)."""
        ...

    def is_passable(self, x: float, y: float, z: Optional[float] = None) -> bool:
        """Return True if a ground robot can occupy (x, y[, z])."""
        ...

    def has_los(
        self,
        x1: float,
        y1: float,
        z1: float,
        x2: float,
        y2: float,
        z2: float,
    ) -> bool:
        """Return True if unobstructed 2.5D line of sight exists between two 3D points."""
        ...


class SyntheticArena25D:
    """Lightweight synthetic 2.5D arena fallback for unit tests and fast prototyping."""

    def __init__(self, width_m: float = 28.0, height_m: float = 15.0) -> None:
        self.width_m = float(width_m)
        self.height_m = float(height_m)
        self.x_min = 0.0
        self.x_max = self.width_m
        self.y_min = 0.0
        self.y_max = self.height_m
        self._center_x = 0.5 * self.width_m
        self._center_y = 0.5 * self.height_m

    def elevation_at(self, x: float, y: float) -> float:
        dx = abs(x - self._center_x)
        dy = abs(y - self._center_y)
        if dx <= 0.08 * self.width_m and dy <= 0.12 * self.height_m:
            return 0.6
        if self._in_pillar(x, y):
            return 1.8
        if dx <= 0.12 * self.width_m and dy <= 0.18 * self.height_m:
            return 0.3
        return 0.0

    def _in_pillar(self, x: float, y: float) -> bool:
        for px, py in (
            (0.32 * self.width_m, 0.30 * self.height_m),
            (0.68 * self.width_m, 0.70 * self.height_m),
        ):
            if abs(x - px) <= 0.025 * self.width_m and abs(y - py) <= 0.06 * self.height_m:
                return True
        return False

    def is_passable(self, x: float, y: float, z: Optional[float] = None) -> bool:
        if x < 0.4 or x > self.width_m - 0.4 or y < 0.4 or y > self.height_m - 0.4:
            return False
        if self._in_pillar(x, y):
            return False
        return True

    def has_los(
        self,
        x1: float,
        y1: float,
        z1: float,
        x2: float,
        y2: float,
        z2: float,
    ) -> bool:
        dist = math.hypot(x2 - x1, y2 - y1)
        if dist < 1e-6:
            return True
        steps = max(4, int(dist / 0.35))
        for i in range(1, steps):
            t = i / steps
            xs = x1 + (x2 - x1) * t
            ys = y1 + (y2 - y1) * t
            zs = z1 + (z2 - z1) * t
            if self.elevation_at(xs, ys) > zs + 0.05:
                return False
        return True


ArenaLike = Union[ArenaMap25D, SyntheticArena25D, Arena25D]


def _arena_dims(arena: ArenaLike) -> Tuple[float, float]:
    if isinstance(arena, ArenaMap25D):
        return (arena.x_max - arena.x_min, arena.y_max - arena.y_min)
    return (float(arena.width_m), float(arena.height_m))


def _arena_elevation(arena: ArenaLike, x: float, y: float) -> float:
    if isinstance(arena, ArenaMap25D):
        r, c = arena.world_to_grid(x, y)
        if 0 <= r < arena.rows and 0 <= c < arena.cols:
            return float(arena.height_m[r, c])
        return 0.0
    return float(arena.elevation_at(x, y))


def _arena_is_passable(arena: ArenaLike, x: float, y: float) -> bool:
    if isinstance(arena, ArenaMap25D):
        return arena.is_navigable(x, y)
    return bool(arena.is_passable(x, y))


def _arena_has_los(
    arena: ArenaLike,
    x1: float,
    y1: float,
    z1: float,
    x2: float,
    y2: float,
    z2: float,
) -> bool:
    if isinstance(arena, ArenaMap25D):
        return arena.line_of_sight_3d((x1, y1, z1), (x2, y2, z2))
    return bool(arena.has_los(x1, y1, z1, x2, y2, z2))


def _snap_to_navigable(arena: ArenaLike, x: float, y: float) -> Tuple[float, float]:
    """Snap (x, y) to the nearest valid navigable cell."""
    if _arena_is_passable(arena, x, y):
        return (float(x), float(y))

    if isinstance(arena, ArenaMap25D):
        r0, c0 = arena.world_to_grid(x, y)
        r0 = max(0, min(arena.rows - 1, r0))
        c0 = max(0, min(arena.cols - 1, c0))
        for rad in range(1, 60):
            for dr in range(-rad, rad + 1):
                for dc in (-rad, rad):
                    rr, cc = r0 + dr, c0 + dc
                    if 0 <= rr < arena.rows and 0 <= cc < arena.cols and not arena.nav_blocked[rr, cc]:
                        return arena.grid_to_world(rr, cc)
            for dc in range(-rad + 1, rad):
                for dr in (-rad, rad):
                    rr, cc = r0 + dr, c0 + dc
                    if 0 <= rr < arena.rows and 0 <= cc < arena.cols and not arena.nav_blocked[rr, cc]:
                        return arena.grid_to_world(rr, cc)
        return (0.0, 1.6243)

    # SyntheticArena25D fallback spiral
    for rad in range(1, 20):
        step = 0.35 * rad
        for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step), (step, step), (-step, -step)):
            if _arena_is_passable(arena, x + dx, y + dy):
                return (float(x + dx), float(y + dy))
    w, h = _arena_dims(arena)
    return (0.5 * w, 0.5 * h)


def _build_arena_landmarks(arena: ArenaLike) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Build and cache snapped semantic landmarks for both teams."""
    if hasattr(arena, "__dict__"):
        cached = arena.__dict__.get("_rmuc_landmarks_cache")
        if cached is not None:
            return cached
    else:
        cached = _LANDMARK_CACHE.get(id(arena))
        if cached is not None:
            return cached

    if isinstance(arena, ArenaMap25D):
        # Official RMUC 2027 CAD frame: x in [-14, 14], y in [-5.876, 9.124], center = (0.0, 1.6243)
        cy = 0.5 * (arena.y_min + arena.y_max)  # ~1.6243434
        # Blue side (x > 0), Red side (x < 0), point-symmetric around (0.0, cy)
        blue_raw: Dict[str, Tuple[float, float]] = {
            "base": (11.2, cy),
            "fortress": (7.43, cy),
            "outpost": (4.00, 5.50),
            "highground": (12.00, -2.75),
            "central_highland": (0.0, cy),
            "central_buff": (0.0, cy),
            "supply": (11.8, 6.75),
            "mining_zone": (11.8, 6.75),
            "resource_pickup": (5.5, 5.5),
            "workbench": (12.40, 6.80),
            "dart_launch": (13.225, -4.00),
            "tunnel_choke": (4.55, 6.85),
            "tunnel_top_left": (-0.95, 7.60),
            "tunnel_top_mid": (0.0, 8.55),
            "tunnel_bot_right": (0.95, -4.35),
            "tunnel_bot_mid": (0.0, -5.30),
            "tunnel_upper_right": (4.55, 6.85),
            "tunnel_lower_left": (-4.55, -3.65),
            "enemy_base": (-11.2, cy),
            "enemy_fortress": (-7.43, cy),
            "enemy_outpost": (-4.00, 2.0 * cy - 5.50),
            "enemy_highground": (-12.00, 2.0 * cy - (-2.75)),
            "enemy_supply": (-11.8, 2.0 * cy - 6.75),
            "enemy_mining_zone": (-11.8, 2.0 * cy - 6.75),
            "enemy_workbench": (-12.40, 2.0 * cy - 6.80),
            "enemy_dart_launch": (-13.225, 2.0 * cy - (-4.00)),
        }
        red_raw: Dict[str, Tuple[float, float]] = {
            k: (-px, 2.0 * cy - py) for k, (px, py) in blue_raw.items()
        }
        # Tunnel midpoints are fixed world landmarks
        for tk in (
            "tunnel_top_left",
            "tunnel_top_mid",
            "tunnel_bot_right",
            "tunnel_bot_mid",
            "tunnel_upper_right",
            "tunnel_lower_left",
        ):
            red_raw[tk] = blue_raw[tk]
        red_raw["tunnel_choke"] = (-4.55, -3.65)
    else:
        w, h = _arena_dims(arena)
        anchors_norm: Dict[str, Tuple[float, float]] = {
            "base": (0.08, 0.50),
            "fortress": (0.18, 0.50),
            "supply": (0.12, 0.20),
            "mining_zone": (0.12, 0.20),
            "resource_pickup": (0.38, 0.22),
            "workbench": (0.15, 0.28),
            "outpost": (0.28, 0.72),
            "highground": (0.08, 0.80),
            "tunnel_choke": (0.42, 0.78),
            "central_highland": (0.50, 0.50),
            "central_buff": (0.50, 0.50),
            "dart_launch": (0.08, 0.85),
            "tunnel_top_left": (0.46, 0.90),
            "tunnel_top_mid": (0.50, 0.94),
            "tunnel_bot_right": (0.54, 0.10),
            "tunnel_bot_mid": (0.50, 0.06),
            "tunnel_upper_right": (0.66, 0.85),
            "tunnel_lower_left": (0.34, 0.15),
            "enemy_base": (0.92, 0.50),
            "enemy_fortress": (0.82, 0.50),
            "enemy_supply": (0.88, 0.80),
            "enemy_mining_zone": (0.88, 0.80),
            "enemy_workbench": (0.85, 0.72),
            "enemy_outpost": (0.72, 0.28),
            "enemy_highground": (0.92, 0.20),
            "enemy_dart_launch": (0.92, 0.15),
        }
        blue_raw = {k: (nx * w, ny * h) for k, (nx, ny) in anchors_norm.items()}
        red_raw = {k: ((1.0 - nx) * w, (1.0 - ny) * h) for k, (nx, ny) in anchors_norm.items()}

    snapped = {
        "blue": {k: _snap_to_navigable(arena, px, py) for k, (px, py) in blue_raw.items()},
        "red": {k: _snap_to_navigable(arena, px, py) for k, (px, py) in red_raw.items()},
    }
    if hasattr(arena, "__dict__"):
        arena.__dict__["_rmuc_landmarks_cache"] = snapped
    else:
        _LANDMARK_CACHE[id(arena)] = snapped
    return snapped


def _semantic_anchor(arena: ArenaLike, name: str, team: str) -> Tuple[float, float]:
    """Return snapped team-symmetric semantic landmark coordinate."""
    return _build_arena_landmarks(arena)[team][name]


def _objective_physical_center(arena: ArenaLike, kind: str, team: str) -> Tuple[float, float]:
    """Return exact physical CAD structure center for outpost/base targeting & distance checks."""
    if isinstance(arena, ArenaMap25D):
        cy = 0.5 * (arena.y_min + arena.y_max)
        if kind == "outpost":
            return (3.09, 5.50) if team == "blue" else (-3.09, -2.25)
        if kind == "base":
            return (11.65, cy) if team == "blue" else (-11.65, cy)
    return _semantic_anchor(arena, kind, team)


def _heavy_lob_spots(arena: ArenaLike, team: str) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float]]:
    """Return confirmed 3 heavy base-lobbing spots (R1-R3 / B1-B3, center-symmetric)."""
    if isinstance(arena, ArenaMap25D):
        if team == "red":
            return ((-4.20, -1.55), (-3.65, 5.05), (-12.00, 6.00))
        return ((4.20, 4.80), (3.65, -1.80), (12.00, -2.75))
    w, h = _arena_dims(arena)
    if team == "blue":
        return ((0.35 * w, 0.25 * h), (0.37 * w, 0.75 * h), (0.08 * w, 0.80 * h))
    return ((0.65 * w, 0.75 * h), (0.63 * w, 0.25 * h), (0.92 * w, 0.20 * h))


def _resource_station_point(arena: ArenaLike, team: str) -> Tuple[float, float]:
    """Official RMUC 2027 §4.2.6 Resource Station inside Supply Zone (single ore pickup)."""
    if isinstance(arena, ArenaMap25D):
        cy = 0.5 * (arena.y_min + arena.y_max)
        raw = (12.20, 7.80) if team == "blue" else (-12.20, 2.0 * cy - 7.80)
        return _snap_to_navigable(arena, *raw)
    return _semantic_anchor(arena, "supply", team)


def _assembly_core_point(arena: ArenaLike, team: str) -> Tuple[float, float]:
    """Official RMUC 2027 §4.3.2.1 Assembly Zone / Tech Core under Central Energy Mechanism."""
    if isinstance(arena, ArenaMap25D):
        cy = 0.5 * (arena.y_min + arena.y_max)
        raw = (0.80, 0.80) if team == "blue" else (-0.80, 2.0 * cy - 0.80)
        return _snap_to_navigable(arena, *raw)
    return _semantic_anchor(arena, "central_highland", team)


def _tunnel_guard_target(arena: ArenaLike, team: str) -> Tuple[float, float]:
    """Guard outside the CAD tunnel while preserving landmark observations."""
    if isinstance(arena, ArenaMap25D):
        # Independently checked sides: 0.60 m clearance from each tunnel box.
        return (4.55, 5.60) if team == "blue" else (-4.55, -2.40)
    return _semantic_anchor(arena, "tunnel_choke", team)


class HeroEngineerPhase(str, Enum):
    """3-phase lifecycle for the merged RMUC 2027 Heavy Robot (重装机器人)."""

    MINING = "mining"
    MOUNTING_BARREL = "mounting_barrel"
    COMBAT = "combat"


class SentryPosture(IntEnum):
    """RMUC 2027 Sentry Posture System (姿态系统)."""

    MOVE = 0
    ATTACK = 1
    DEFENSE = 2


def apply_goal_logit_hysteresis(
    goal_logits: np.ndarray,
    prev_goal: Optional[int],
    margin: float = 0.30,
) -> int:
    """Schmitt-trigger logit hysteresis for tactical goal selection (zero latency on urgent spikes, zero tie jitter).

    Keeps `prev_goal` unless the best alternative beats `goal_logits[prev_goal]` by at least `margin`.
    """
    arr = np.asarray(goal_logits, dtype=np.float32).reshape(-1)
    best = int(np.argmax(arr))
    if prev_goal is None or not (0 <= int(prev_goal) < arr.size) or best == int(prev_goal):
        return best
    if float(arr[best]) >= float(arr[int(prev_goal)]) + float(margin):
        return best
    return int(prev_goal)


class TacticalAction(IntEnum):
    """High-level 2 Hz discrete tactical + posture actions for the sentry."""

    CONTEST_CENTRAL_BUFF = 0
    ESCORT_MINING_ROUTE = 1
    HARASS_ENEMY_MINER = 2
    HOLD_TUNNEL_CHOKE = 3
    SUPPORT_ALLY = 4
    RETREAT_TO_SUPPLY = 5
    DEFEND_OUTPOST = 6
    DEFEND_BASE = 7
    SWITCH_POSTURE_ATTACK = 8
    SWITCH_POSTURE_DEFENSE = 9
    SWITCH_POSTURE_MOVE = 10


class EventInterrupt(str, Enum):
    """Event interrupts that can preempt a 2 Hz decision interval."""

    NONE = "none"
    SIGNIFICANT_DAMAGE = "significant_damage"
    TARGET_KILLED = "target_killed"
    TARGET_SPOTTED = "target_spotted"
    PHASE_CHANGE = "phase_change"


@dataclass
class MatchConfig:
    """Parameterized RMUC 2027 V1.0.0 match timing, rules, and physics configuration."""

    physics_dt: float = 0.04  # 25 Hz
    decision_dt: float = 0.50  # 2 Hz (12-13 physics substeps)
    match_duration_s: float = 420.0

    # Merged Heavy Robot (重装机器人) RMUC 2027 V1.0.0 rules
    heavy_unlock_base_s: float = 300.0
    heavy_assembly_level_duration_s: float = 30.0
    heavy_mount_duration_s: float = 15.0
    heavy_early_defense_duration_s: float = 180.0
    # V8 realistic single-trip workflow: 1x Resource Station pickup -> 1x Central Tech Core exchange -> ~20s Workbench barrel mount
    heavy_single_trip_assembly: bool = False
    heavy_pickup_duration_s: float = 4.0
    heavy_pickup_min_s: Optional[float] = None
    heavy_pickup_max_s: Optional[float] = None
    heavy_single_exchange_duration_s: float = 12.0
    # V9 full human-operator realism & official rules (§5.3.2 respawn, §5.6.4.7 invuln, §5.7.3 dart blindness, R57 assembly, Utility NPC)
    heavy_use_total_mining_target: bool = False
    heavy_single_total_mean_s: float = 180.0
    heavy_single_total_jitter_s: float = 10.0
    heavy_assembly_invuln_per_level_s: float = 45.0
    enable_assembly_restricted_zone: bool = False
    restricted_assembly_radius_m: float = 1.15
    enable_teammate_respawn: bool = False
    enable_sentry_respawn: bool = False
    sentry_death_penalty: float = 2.0
    enable_dart_blindness: bool = False
    dart_blindness_hit_prob_mult: float = 0.35
    dart_launch_probability_per_gate: float = 0.80
    enable_utility_npc_ai: bool = False
    npc_archetype_blue: Optional[str] = None
    npc_archetype_red: Optional[str] = None
    # V9 per-role inter-robot hard collision volumes (tangential slide + mass-weighted depenetration)
    enable_robot_collision: bool = False
    heavy_collision_radius_m: float = 0.36
    heavy_uninstalled_collision_radius_m: float = 0.32
    sentry_collision_radius_m: float = 0.28
    infantry_collision_radius_m: float = 0.28
    # V13 independent switches (keep physics, chase semantics, and active-push shaping separable for ablation)
    enable_v13_aligned_physics: bool = False
    enable_v13_tactical_chase: bool = False
    enable_v13_active_push_reward: bool = False
    # Optional explicit time overrides (primarily for fast unit tests)
    mining_end_s: Optional[float] = None
    mounting_barrel_end_s: Optional[float] = None

    # Sentry Posture System (RMUC 2027 V1.0.0)
    posture_switch_cooldown_s: float = 5.0
    posture_reinforced_budget_s: float = 15.0
    posture_degrade_threshold_s: float = 180.0

    # Battlefield Control (RMUC 2027 V1.0.0)
    capture_duration_s: float = 5.0
    outpost_control_rate_per_s: float = 1.0
    base_control_rate_per_s: float = 3.0

    # Restricted zone radii (R56 Base, R57 Supply/Assembly, R64 Dart Launch)
    restricted_base_radius_m: float = 1.6
    restricted_supply_radius_m: float = 1.6
    restricted_dart_radius_m: float = 1.5

    # Event interrupt thresholds
    significant_damage_threshold: float = 35.0

    # Combat / weapon parameters (RMUC 2027 V1.0.0)
    sentry_fire_rate_hz: float = 10.0  # 8-10 Hz
    standard_fire_rate_hz: float = 8.0
    hero_combat_fire_rate_hz: float = 2.0
    sensor_height_m: float = 0.55
    engagement_range_m: float = 6.5  # Infantry / hero-engineer combat range.
    sentry_target_range_m: float = 6.5
    sentry_lock_probability: float = 0.90

    # Objective HP (RMUC 2027 V1.0.0: Base 10000, Outpost 1000)
    outpost_max_hp: float = 1000.0
    base_max_hp: float = 10000.0

    # Supply zone healing economy & anti-camping constraints (V4 legacy vs V9 official §5.3.1)
    supply_heal_cooldown_s: float = 20.0
    supply_heal_cap_per_visit: float = 120.0
    supply_camp_penalty_per_s: float = 0.08
    enable_official_sentry_supply_heal: bool = False
    sentry_respawn_heal_target_ratio: float = 0.85

    # Adjacent 5 cm CAD cells: provisional chassis limits for ascent and descent.
    sentry_step_limit_m: float = 0.06
    red_sentry_step_limit_m: float = 0.40
    red_sentry_step_probability: float = 0.50
    red_sentry_bumpy_probability: float = 0.10
    sentry_block_all_stairs: bool = False
    sentry_block_bumpy_road: bool = False
    red_sentry_forbid_tunnels_when_climbing: bool = False
    non_sentry_step_limit_m: Optional[float] = None
    enable_central_stairs_nav: bool = False
    central_stairs_speed_mult: float = 0.75
    # V9 §5.6.4.5 Terrain Leap Buffs (高地/公路/隧道跨越增益 + 双类型50%叠加升级 + PPO拿增益打架引导)
    enable_terrain_leap_buffs: bool = False
    terrain_leap_acquire_reward: float = 0.30
    terrain_leap_upgrade_reward: float = 0.55
    terrain_leap_acquire_reward_cooldown_s: float = 20.0
    terrain_leap_combat_bonus_per_dmg: float = 0.008

    # Dual infantry & opening small power rune (RMUC 2027 V1.0.0 §5.6.3; enabled in V5)
    enable_second_infantry: bool = False
    opening_rune_probability: float = 0.90
    opening_rune_window_s: float = 20.0
    opening_rune_channel_s: float = 5.0
    small_rune_defense_buff: float = 0.25
    small_rune_duration_s: float = 45.0
    # Official RMUC 2027 §5.6.3 + RMUC 2026 148-team open-source calibration:
    # longer, team-strength-dependent floating channeling durations (strong teams fast, weak teams slow/may timeout).
    enable_realistic_rune_duration: bool = False
    opening_rune_trigger_deadline_s: float = 40.0
    small_rune_channel_range_s: Tuple[float, float] = (5.5, 16.5)
    large_rune_channel_range_s: Tuple[float, float] = (8.0, 22.0)
    # V13.1 slightly stronger healthy combat-engagement desire (more active skirmishing/chasing, still survival-safe)
    enable_v13_1_combat_aggression: bool = False
    enable_v13_2_midgame_outpost: bool = False
    enable_v13_3_calibrated_ballistics: bool = False
    sentry_outpost_min_range_m: float = 0.0

    # Radar Semantic Task Queue (hierarchical decision-making: queue -> model -> waypoint)
    enable_semantic_queue: bool = False
    semantic_alignment_bonus: float = 0.15
    semantic_misalignment_penalty: float = 0.05
    semantic_offset_max_m: float = 2.5
    semantic_task_completion_bonus: float = 0.0
    semantic_low_hp_override_ratio: float = 0.0
    semantic_offset_smooth_coef: float = 0.0

    # V8 Realistic Arena Physics & Combat Rules
    enforce_central_obstacle_los_height: bool = False
    central_obstacle_min_los_height_m: float = 2.2
    fix_non_sentry_navigation: bool = False
    use_v8_dynamic_hit_model: bool = False
    close_range_hit_prob: float = 0.75  # 1m-3m stationary hit probability for all roles
    hit_target_moving_mult: float = 0.78
    hit_shooter_moving_mult: float = 0.80
    hit_both_moving_extra_mult: float = 0.88
    hit_irregular_penalty_max: float = 0.30
    enable_outpost_attack: bool = False
    outpost_max_range_m: float = 5.5
    outpost_armor_height_m: float = 1.62  # RMUC 2027 rotating outpost armor center elevation
    outpost_max_pitch_deg: float = 36.0   # Sentry & infantry max elevation pitch
    heavy_outpost_max_pitch_deg: float = 39.0  # Heavy robot max elevation pitch (39 deg)
    outpost_hit_prob: float = 0.85  # All roles have 85% base hit rate vs rotating outpost
    outpost_fire_rate_mult: float = 0.5  # Half fire rate (2x interval) when timing outpost armor

    # V8 Asymmetric 3D Gun->Armor LOS & Elevation Pitch Limits (CAD fence heights)
    use_asymmetric_3d_los: bool = False
    sentry_gun_height_m: float = 0.45
    sentry_armor_height_m: float = 0.22
    sentry_pitch_down_deg: float = -20.0
    infantry_gun_height_m: float = 0.42
    infantry_armor_height_m: float = 0.20
    infantry_pitch_down_deg: float = -22.0
    heavy_gun_height_m: float = 0.55
    heavy_armor_height_m: float = 0.28
    heavy_pitch_down_deg: float = -20.0

    # V8 Heavy Robot Base-Lobbing (50% teams, 3 spots R1-R3/B1-B3, +10% upgraded hit curve)
    enable_heavy_base_lob: bool = False
    heavy_lob_probability: float = 0.50
    heavy_lob_hit_bonus: float = 0.10
    heavy_stairs_speed_mult: float = 0.55
    base_closed_flat_hit_mult: float = 0.35
    require_base_open_for_flat_attack: bool = False

    # V8 Bidirectional Fortress Capture & Base Armor Opening (§5.6.4.9)
    enable_fortress_mechanics: bool = False
    fortress_attack_unlock_s: float = 180.0
    fortress_attack_capture_s: float = 10.0
    fortress_attack_grace_s: float = 3.0
    fortress_attack_vuln_buff: float = 1.00
    fortress_defend_defense_buff: float = 0.50
    fortress_radius_m: float = 1.5

    # V8 Large Power Rune (§5.6.3: 3:00 / 4:15 / 5:30)
    enable_large_rune: bool = False
    large_rune_trigger_times_s: Tuple[float, ...] = (180.0, 255.0, 330.0)
    large_rune_channel_s: float = 6.5
    large_rune_window_s: float = 20.0

    # V8 Radar Comms Dropout (Option A: 80% full radar comms, 20% local <=6.5m LOS enemy vision)
    enable_comms_dropout: bool = False
    radar_comms_probability: float = 0.80

    # V8 Official RMUC 2027 §5.4 Gold Economy & Ammo Purchasing (Tables 5-6, 5-7, 5-12)
    enable_gold_economy: bool = False
    initial_team_gold: float = 800.0
    natural_gold_schedule: Tuple[Tuple[float, float], ...] = (
        (60.0, 100.0),
        (120.0, 100.0),
        (180.0, 100.0),
        (240.0, 100.0),
        (300.0, 100.0),
        (360.0, 300.0),
    )
    ammo_17mm_team_buy_cap: int = 1000
    ammo_42mm_team_buy_cap: int = 100
    sentry_free_supply_ammo_interval_s: float = 60.0
    sentry_free_supply_ammo_amount: int = 100
    remote_ammo_delay_s: float = 6.0

    # Domain randomization (sim-to-real robustness)
    domain_randomization: bool = False
    obs_noise_std: float = 0.0
    # V9 win-aligned reward shaping (prevents long-match alignment/respawn-churn reward hacking)
    v9_win_reward_shaping: bool = False
    v9_aggressive_combat_reward: bool = False
    # Seed-deterministic per-robot/team Capability Profile system (terrain, spin/anti-spin, §5.5.2 pre-match builds, power->speed)
    enable_capability_profiles: bool = False
    capability_prior: Optional[CapabilityPriorConfig] = None
    # V10 upgrades: IMCA vs non-IMCA empirical calibration, §5.7.4 radar electromagnetic wave (info-wave + key counter),
    # and 100% real-robot compliant 144+32=176-dim observation vector (default False so V1-V9 baselines stay bit-identical).
    enable_v10_empirical_profiles: bool = False
    enable_radar_electromagnetic_wave: bool = False
    use_v10_compliant_obs: bool = False
    # V11 upgrades: >=20° steep-ramp blocking for Blue Sentry (20° Fortresses + 23° Trapezoid Highlands),
    # upgraded IMCA 2026->2027 Sentry progression band, 156+32=188-dim compliant situational awareness obs,
    # opening <20s enemy below-central invasion + nearest-free-heal + dual-infantry support, and survival-balanced reward.
    sentry_block_steep_ramps_ge_20deg: bool = False
    enable_v11_upgraded_imca_sentry: bool = False
    use_v11_situational_obs: bool = False
    enable_v11_tactical_actions: bool = False
    enable_v11_tactical_reward: bool = False
    strict_terrain_leap_crossing: bool = False
    # V12: Official §4.2.1 Base Starting Zone spawn + 192-dim OOC/Pre-Heal obs + RL Autonomous Pre-Heal decision head
    enable_official_starting_zone_spawn: bool = False
    use_v12_preheal_obs: bool = False
    enable_v12_preheal_action: bool = False
    # V12.3 Realism upgrades: robot ballistic occlusion + friendly fire, gimbal tracking fire-control gate,
    # proactive local obstacle avoidance, bidirectional full stair crossing + ascent run-up velocity requirement.
    enable_robot_ballistic_occlusion: bool = False
    friendly_fire_reaction_window_s: float = 0.08
    enable_gimbal_tracking_gate: bool = False
    gimbal_align_tolerance_deg: float = 5.5
    enable_proactive_local_avoidance: bool = False
    enable_strict_stair_physics: bool = False
    stair_climb_min_speed_mps: float = 0.90
    # V12.6: 50W dual-arm Heavy realistic speed (1.15 m/s) -> proportionally lower stair run-up threshold.
    heavy_stair_climb_min_speed_mps: float = 0.50
    # V12.4 Team realism: 50W dual-arm Blue Heavy never charges deep into enemy base/fortress
    blue_heavy_no_deep_push: bool = False
    # V12.5 Realism & real-robot speed calibration:
    # - Forbid firing while physically crossing terrain (inclined slopes, stairs, tunnels, bumpy road)
    # - Enforce firmware referee heat limit (stop at 1.0x max_heat instead of self-overheating into 15s lockout)
    # - Calibrate Blue Sentry speed to real field test (~17.5s Blue Base -> Red Rune/Highway Tunnel ≈ 1.25 m/s)
    forbid_firing_on_terrain_crossing: bool = False
    enforce_firmware_heat_limit: bool = False
    blue_sentry_speed_mps: Optional[float] = None
    red_sentry_speed_mps: Optional[float] = None
    # V12.9: Port real-vehicle `27sentry_ws` 2D planning & motion effects (SpeedProfile curvature+passage
    # staging, RouteSwitchMemory + reversesRoute, 68.7ms delay + tau_xy 4-omni response, passage lock/fold).
    enable_sentry27_nav_model: bool = False
    # V13.1 IMCA tactical & physical upgrades (all independently toggleable, default False for V1-V13 parity):
    # 1) Blue team darts never target enemy Outpost (100% reserved for enemy Base targets)
    # 2) Distance/elevation-calibrated Outpost ballistics (6.3m max range; 5-6m lob-spot ~80%; close/elevated ~97%)
    # 3) Dead robots remain solid immovable obstacles until respawn (collision, avoidance, detour, ballistic occlusion)
    # 4) Five distinct semantic opening presets (central_control, rush_outpost, defend_counter, anti_heavy, blitz_base)
    blue_dart_never_target_outpost: bool = False
    enable_v13_1_outpost_ballistics: bool = False
    dead_robots_remain_solid_obstacles: bool = False
    enable_v13_1_opening_presets: bool = False

    @classmethod
    def v8_realistic(cls, **overrides: Any) -> "MatchConfig":
        """Factory for full RMUC 2027 V8 realistic rules (all physics, economy & combat fixes enabled)."""
        defaults: Dict[str, Any] = dict(
            enable_second_infantry=True,
            opening_rune_probability=0.90,
            enable_semantic_queue=True,
            semantic_alignment_bonus=0.06,
            semantic_misalignment_penalty=0.03,
            semantic_task_completion_bonus=0.60,
            semantic_low_hp_override_ratio=0.30,
            semantic_offset_smooth_coef=0.025,
            enforce_central_obstacle_los_height=True,
            fix_non_sentry_navigation=True,
            use_v8_dynamic_hit_model=True,
            enable_outpost_attack=True,
            hero_combat_fire_rate_hz=1.0 / 0.7,  # Heavy robot 42mm: 700ms per shot (~1.43 Hz)
            use_asymmetric_3d_los=True,
            enable_heavy_base_lob=True,
            enable_fortress_mechanics=True,
            enable_large_rune=True,
            enable_comms_dropout=True,
            enable_gold_economy=True,
            heavy_single_trip_assembly=True,
            heavy_mount_duration_s=20.0,
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def v9_realistic(cls, **overrides: Any) -> "MatchConfig":
        """Factory for full RMUC 2027 V9 human-operator & complete rulebook simulation."""
        v9_defaults: Dict[str, Any] = dict(
            heavy_use_total_mining_target=True,
            heavy_single_total_mean_s=180.0,
            heavy_single_total_jitter_s=10.0,
            heavy_pickup_duration_s=35.0,
            heavy_pickup_min_s=30.0,
            heavy_pickup_max_s=40.0,
            heavy_assembly_invuln_per_level_s=45.0,
            enable_assembly_restricted_zone=True,
            restricted_assembly_radius_m=1.15,
            enable_teammate_respawn=True,
            enable_sentry_respawn=True,
            sentry_death_penalty=4.5,
            enable_official_sentry_supply_heal=True,
            sentry_respawn_heal_target_ratio=0.90,
            enable_dart_blindness=True,
            dart_blindness_hit_prob_mult=0.35,
            dart_launch_probability_per_gate=0.80,
            enable_utility_npc_ai=True,
            enable_robot_collision=True,
            enable_central_stairs_nav=True,
            enable_terrain_leap_buffs=True,
            # Our sentry cannot climb ANY stairs and is forbidden from §4.4.1 Bumpy Road (tunnels + continuous ramps only).
            # Enemy sentry: 10% stairs_only (no tunnels, no bumpy road), 10% bumpy_only (bumpy road + ramps;
            # no tunnels, no stairs), 80% tunnel_only (no stairs, no bumpy road).
            sentry_step_limit_m=0.06,
            red_sentry_step_limit_m=0.23,
            red_sentry_step_probability=0.10,
            red_sentry_bumpy_probability=0.10,
            sentry_block_all_stairs=True,
            sentry_block_bumpy_road=True,
            red_sentry_forbid_tunnels_when_climbing=True,
            non_sentry_step_limit_m=None,
            heavy_lob_probability=0.70,
            require_base_open_for_flat_attack=True,
            enable_capability_profiles=True,
            v9_win_reward_shaping=True,
            v9_aggressive_combat_reward=True,
            semantic_alignment_bonus=0.025,
            semantic_misalignment_penalty=0.04,
            semantic_low_hp_override_ratio=0.35,
        )
        if (
            "heavy_pickup_duration_s" in overrides
            and "heavy_pickup_min_s" not in overrides
            and "heavy_pickup_max_s" not in overrides
        ):
            v9_defaults["heavy_pickup_min_s"] = None
            v9_defaults["heavy_pickup_max_s"] = None
        v9_defaults.update(overrides)
        return cls.v8_realistic(**v9_defaults)

    @classmethod
    def v10_imca_selfplay(cls, **overrides: Any) -> "MatchConfig":
        """Factory for V10 IMCA-vs-Non-IMCA empirical calibration, §5.7.4 radar info-wave/jamming,
        and 100% real-robot compliant 176-dim observation + decoupled tactical/posture control."""
        v10_defaults: Dict[str, Any] = dict(
            enable_v10_empirical_profiles=True,
            enable_radar_electromagnetic_wave=True,
            use_v10_compliant_obs=True,
        )
        v10_defaults.update(overrides)
        return cls.v9_realistic(**v10_defaults)

    @classmethod
    def v11_imca_tactical(cls, **overrides: Any) -> "MatchConfig":
        """Factory for V11 IMCA real-hardware (<20° slopes only), upgraded 2027 sentry progression,
        188-dim situational awareness obs, opening <20s enemy below-central invasion, smart retreat & posture reward."""
        v11_defaults: Dict[str, Any] = dict(
            sentry_block_steep_ramps_ge_20deg=True,
            enable_v11_upgraded_imca_sentry=True,
            use_v11_situational_obs=True,
            enable_v11_tactical_actions=True,
            enable_v11_tactical_reward=True,
            strict_terrain_leap_crossing=True,
            sentry_death_penalty=6.5,
            terrain_leap_combat_bonus_per_dmg=0.006,
            semantic_low_hp_override_ratio=0.40,
        )
        v11_defaults.update(overrides)
        return cls.v10_imca_selfplay(**v11_defaults)

    @classmethod
    def v12_imca_preheal(cls, **overrides: Any) -> "MatchConfig":
        """Factory for V12 IMCA: official Base Starting Zone spawn (§4.2.1), strict §5.3.2 weakened lock &
        strict 6s OOC, 192-dim OOC/Pre-Heal obs, and single-model 14-dim RL autonomous Pre-Heal decision head."""
        v12_defaults: Dict[str, Any] = dict(
            enable_official_starting_zone_spawn=True,
            use_v12_preheal_obs=True,
            enable_v12_preheal_action=True,
            supply_camp_penalty_per_s=0.60,
            # V12.3: Use authentic official RMUC 2027 3D CAD heightfield directly (disable legacy V8 hack
            # that falsely extruded 3840 inflated nav_blocked cells into 2.2m phantom walls on Central Highland).
            enforce_central_obstacle_los_height=False,
            enable_robot_ballistic_occlusion=True,
            enable_gimbal_tracking_gate=True,
            enable_proactive_local_avoidance=True,
            enable_strict_stair_physics=True,
            stair_climb_min_speed_mps=0.90,
            heavy_stair_climb_min_speed_mps=0.50,
            blue_heavy_no_deep_push=True,
            forbid_firing_on_terrain_crossing=True,
            enforce_firmware_heat_limit=True,
            # V12.9: Port `27sentry_ws` real-vehicle 2D speed profile (open straightaway 1.65 m/s + curvature
            # cornering a_lat=2.0 + passage prepare 2.75m -> entry 1.10 m/s + 0.5s align/settle -> 1.45 m/s
            # cruise + 68.7ms delay & tau=[0.0999,0.1937]s response -> ~16.5-17.5s Blue Base->Red Rune!).
            enable_sentry27_nav_model=True,
            blue_sentry_speed_mps=1.72,
            red_sentry_speed_mps=1.82,
        )
        v12_defaults.update(overrides)
        return cls.v11_imca_tactical(**v12_defaults)

    @classmethod
    def v13_imca_aligned(cls, **overrides: Any) -> "MatchConfig":
        """Factory for V13 IMCA: Commit A fixes + RMUL/RMUC aligned physics + toggleable chase & active push."""
        v13_defaults: Dict[str, Any] = dict(
            enable_v13_aligned_physics=True,
            enable_v13_tactical_chase=True,
            enable_v13_active_push_reward=True,
        )
        v13_defaults.update(overrides)
        return cls.v12_imca_preheal(**v13_defaults)

    @classmethod
    def v13_1_imca_openings(cls, **overrides: Any) -> "MatchConfig":
        """Factory for V13.1 IMCA: V13 + Blue darts never hit Outpost + 6.3m/80%-97% Outpost ballistics +
        solid dead-robot obstacles + 5 distinct pre-match opening presets (incl. blitz_base rear raid)."""
        v13_1_defaults: Dict[str, Any] = dict(
            blue_dart_never_target_outpost=True,
            enable_v13_1_outpost_ballistics=True,
            outpost_max_range_m=6.3,
            dead_robots_remain_solid_obstacles=True,
            enable_v13_1_opening_presets=True,
            enable_realistic_rune_duration=True,
            opening_rune_channel_s=8.5,
            large_rune_channel_s=11.5,
            enable_v13_1_combat_aggression=True,
            enable_v13_2_midgame_outpost=True,
            enable_v13_3_calibrated_ballistics=True,
            engagement_range_m=9.0,
            sentry_target_range_m=9.0,
            sentry_outpost_min_range_m=3.0,
            heavy_lob_hit_bonus=0.0,
            outpost_fire_rate_mult=0.80,
        )
        v13_1_defaults.update(overrides)
        return cls.v13_imca_aligned(**v13_1_defaults)


@dataclass
class RobotState:
    """State of a single robot in the 2.5D arena."""

    robot_id: str
    team: str  # "blue" (ego) or "red" (opponent)
    role: str  # "sentry", "hero_engineer", "standard"
    x: float
    y: float
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    prev_vx: float = 0.0
    prev_vy: float = 0.0
    irregular_motion_score: float = 0.0
    hp: float = 400.0
    max_hp: float = 400.0
    heat: float = 0.0
    max_heat: float = 260.0
    cooling_per_s: float = 30.0
    ammo: int = 300
    max_ammo: int = 300
    speed_mps: float = 2.6
    fire_cooldown_s: float = 0.0
    fire_interval_s: float = 0.10
    damage_per_shot: float = 20.0
    heat_per_shot: float = 10.0
    phase: HeroEngineerPhase = HeroEngineerPhase.MINING
    alive: bool = True
    target_xy: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    waypoints: List[Tuple[float, float]] = field(default_factory=list)
    planned_goal_xy: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    requested_goal_xy: Tuple[float, float] = field(default_factory=lambda: (0.0, 0.0))
    recent_damage_events: Deque[Tuple[float, float]] = field(default_factory=deque)
    navigation_stall_s: float = 0.0
    navigation_replans: int = 0
    stall_anchor_xy: Optional[Tuple[float, float]] = None
    # P1a (V12.8): Short-horizon (3.5s) blocked-disk detour memory to stop A* dual-exit ping-pong around stalled robots
    detour_blocked_disks: List[Tuple[float, float, float, float]] = field(default_factory=list)
    _avoid_side: int = 0
    _avoid_side_until_s: float = -1e9
    # V12.9: Real-vehicle `27sentry_ws` 2D navigation & drive state (SpeedProfile, RouteSwitchMemory, BodyDrive)
    speed_profile_27: Optional[SpeedProfile27] = None
    body_drive_27: Optional[BodyDriveState27] = None
    route_switch_27: Optional[RouteSwitchMemory27] = None
    universal_idle_s: float = 0.0
    universal_idle_anchor_xy: Optional[Tuple[float, float]] = None
    locked_target_id: Optional[str] = None

    # Heavy Robot (重装机器人) state
    assembly_level: int = 0
    assembly_progress_s: float = 0.0
    mounting_progress_s: float = 0.0
    launcher_unlocked: bool = False
    mining_shuttle_leg: str = "deliver"  # "pickup" (resource_pickup) or "deliver" (supply)
    mining_shuttle_timer_s: float = 0.0
    carrying_energy_unit: bool = False
    last_damaged_time_s: float = -1e9
    last_fired_time_s: float = -1e9
    assembly_invuln_used_s: float = 0.0
    assembly_exchange_start_s: Optional[float] = None

    # V9 §5.3.2 Respawn & Weakened state (non-sentry robots)
    respawn_progress_s: float = 0.0
    respawn_required_s: float = 0.0
    respawn_count: int = 0
    weakened: bool = False
    respawn_invuln_remaining_s: float = 0.0
    respawn_invuln_elapsed_s: float = 0.0
    needs_supply_heal: bool = False

    # Sentry Posture System (姿态系统) state
    posture: SentryPosture = SentryPosture.MOVE
    posture_cooldown_s: float = 0.0
    posture_time_s: Dict[SentryPosture, float] = field(
        default_factory=lambda: {
            SentryPosture.MOVE: 0.0,
            SentryPosture.ATTACK: 0.0,
            SentryPosture.DEFENSE: 0.0,
        }
    )
    reinforced_remaining_s: Dict[SentryPosture, float] = field(
        default_factory=lambda: {
            SentryPosture.MOVE: 15.0,
            SentryPosture.ATTACK: 15.0,
            SentryPosture.DEFENSE: 15.0,
        }
    )

    # Supply zone healing cap & cooldown state (V4)
    supply_heal_remaining: float = 120.0
    supply_cooldown_until_s: float = 0.0
    fire_block_reason: Optional[str] = None
    # V9 §5.6.4.5 Terrain Leap Buffs (高地/公路/隧道跨越临时增益)
    terrain_leap_def_buff: float = 0.0
    terrain_leap_def_remaining_s: float = 0.0
    terrain_leap_cool_mult: float = 1.0
    terrain_leap_cool_remaining_s: float = 0.0
    terrain_leap_active_kinds: List[str] = field(default_factory=list)
    terrain_leap_highway_cd_until_s: float = -1e9
    _leap_highland_low_t: float = -1e9
    _leap_highway_low_t: float = -1e9
    _leap_highland_side: int = 0
    _leap_highland_start_t: float = -1e9
    _leap_highland_mid_seen: bool = False
    _leap_highway_side: int = 0
    _leap_highway_start_t: float = -1e9
    _stair_runup_cd_until_s: float = -1e9
    _stair_runup_until_s: float = -1e9
    _stair_runup_fail_count: int = 0
    _stair_runup_fail_t: float = -1e9
    # V12.3 Gimbal tracking & friendly line-of-fire state
    gimbal_yaw_rad: float = 0.0
    gimbal_pitch_rad: float = 0.0
    _friendly_block_id: Optional[str] = None
    _friendly_block_since_s: float = -1e9
    _friendly_block_last_t: float = -1e9
    # V12.4 Goal-distance net-progress monitor (prevents orbiting a stationary teammate for >1.2s)
    _goal_prog_anchor_d: float = 1e9
    _goal_prog_stall_s: float = 0.0
    _leap_tunnel_start_t: float = -1e9
    _leap_tunnel_start_xy: Tuple[float, float] = (0.0, 0.0)
    _leap_tunnel_was_inside: bool = False
    _leap_tunnel_idx: int = -1
    _leap_tunnel_entry_side: int = 0
    _leap_last_tunnel_idx: int = -1
    _leap_last_tunnel_exit_t: float = -1e9
    _leap_reward_cd_until_s: float = -1e9
    # Pending remote ammo delivery (RMUC 2027 §5.4.2: 6s delay)
    pending_remote_ammo: int = 0
    pending_remote_ammo_eta_s: float = -1.0
    # Seed-sampled Capability Profile & §5.5.1/§5.5.2 Leveling + Spinning state
    terrain_mode: str = "all_terrain"
    post_barrel_terrain_mode: str = "stairs_only"
    chassis_type: str = "hp"
    launcher_type: str = "cooling"
    vision_tier: str = "mid"
    anti_spin_hit_mult: float = 1.0
    non_spin_hit_mult: float = 1.0
    spin_tendency: float = 0.55
    is_spinning: bool = False
    level: int = 1
    xp: float = 0.0
    chassis_power_w: float = 60.0
    mass_kg: float = 18.0
    respawn_power_boost_s: float = 0.0
    terrain_xp_claimed: set[str] = field(default_factory=set)
    # §5.1.1 / §5.4.2: 42mm firing & death timestamps for 42mm damage shielding
    last_42mm_fire_time_s: float = -1e9
    death_time_s: float = -1e9
    # §5.3.1 / §5.3.2: Pending remote HP exchange (6s delay), last order timestamp & cumulative buyback count
    pending_remote_heal_eta_s: float = -1.0
    last_remote_heal_order_t: float = -1e9
    buyback_count: int = 0
    # §5.7.4: Radar marking progress P in [0, 150] (preserved on respawn) & step increment x (reset on respawn)
    radar_mark_p: float = 0.0
    radar_mark_x: float = 0.0
    # §5.1.3: RMUC 2027 overheat launcher lock (Q1 > Q0 locks until Q1 == 0; Q1 > Q2 locks permanently for match)
    heat_locked: bool = False
    heat_perm_locked: bool = False


class RMUC2027SentryEnv:
    """Layered 2.5D tactical sentry RL environment with RMUC 2027 V1.0.0 rules.

    - Real 2.5D CAD arena (`ArenaMap25D`) by default, with `SyntheticArena25D` supported.
    - Cached A* waypoint following + 3D LOS (`line_of_sight_3d`).
    - Merged Heavy Robot (重装机器人): Assembly 1->2->3->4, 50% early defense,
      42mm unlock formula `max(0, 300 - M/50 - 2*N/3)`, 15s mounting at Workbench, 42mm combat.
    - 2027 Sentry: 400 HP, 260 heat, 30/s cooling, 300 ammo (20 dmg, +10 heat),
      Posture System (Attack/Defense/Move, 5s cooldown, 15s Reinforced budget).
    - Battlefield Control (Outpost & Base Positions, 5s capture, +1/+3 Control/s,
      Full Outpost Control -> Base 100% defense).
    - Restricted Zone Hard Safety Shield (R56/R57/R64) -> 0 violations.
    """

    NUM_ACTIONS = len(TacticalAction)

    def __init__(
        self,
        arena: Optional[ArenaLike] = None,
        config: Optional[MatchConfig] = None,
        opponent_policy: Optional[Callable[[Dict[str, Any]], int]] = None,
        seed: int = 0,
    ) -> None:
        raw_arena: ArenaLike = arena if arena is not None else load_default_arena()
        self.config: MatchConfig = config if config is not None else MatchConfig()
        if (
            self.config.enforce_central_obstacle_los_height
            and isinstance(raw_arena, ArenaMap25D)
        ):
            self.arena = raw_arena.with_central_obstacle_los_height(
                self.config.central_obstacle_min_los_height_m
            )
        else:
            self.arena = raw_arena
        if (
            self.config.enable_central_stairs_nav
            and isinstance(self.arena, ArenaMap25D)
        ):
            self.arena = self.arena.with_central_stairs_nav()
        if (
            self.config.enable_sentry27_nav_model
            and isinstance(self.arena, ArenaMap25D)
        ):
            self.arena = self.arena.with_doghole_yaw_aligned_clearance()
        self._heavy_nav_arena: ArenaLike = (
            self.arena.with_heavy_stairs_nav()
            if (self.config.enable_heavy_base_lob and isinstance(self.arena, ArenaMap25D))
            else self.arena
        )
        # Specialized sentry nav arenas enforcing mutually exclusive chassis terrain rules:
        # - Non-stair-climbing sentries (our sentry + 90% enemy): all stairs blocked, tunnels open.
        # - Stair-climbing enemy sentries (10%): 1-step & 2-step stairs open, all tunnels blocked.
        self._sentry_no_stairs_arena: ArenaLike = (
            self.arena.with_stairs_blocked()
            if (self.config.sentry_block_all_stairs and isinstance(self.arena, ArenaMap25D))
            else self.arena
        )
        self._sentry_no_tunnels_arena: ArenaLike = (
            self.arena.with_tunnels_blocked()
            if (
                (self.config.red_sentry_forbid_tunnels_when_climbing or self.config.enable_capability_profiles)
                and isinstance(self.arena, ArenaMap25D)
            )
            else self.arena
        )
        self._heavy_no_tunnels_arena: ArenaLike = (
            self._heavy_nav_arena.with_tunnels_blocked()
            if (self.config.enable_capability_profiles and isinstance(self._heavy_nav_arena, ArenaMap25D))
            else self._heavy_nav_arena
        )
        self._flat_only_arena: ArenaLike = (
            self.arena.with_tunnels_blocked().with_stairs_blocked()
            if (self.config.enable_capability_profiles and isinstance(self.arena, ArenaMap25D))
            else self.arena
        )
        # Sentry-specific bumpy-road-masked views: our sentry (blue) and non-bumpy enemy sentries
        # (80% tunnel_only, 10% stairs_only) are forbidden from §4.4.1 Bumpy Road, while enemy 10%
        # bumpy_only sentries use _flat_only_arena (bumpy road open, tunnels & stairs blocked).
        self._sentry_no_stairs_no_bumpy_arena: ArenaLike = (
            self._sentry_no_stairs_arena.with_bumpy_road_blocked()
            if (self.config.sentry_block_bumpy_road and isinstance(self._sentry_no_stairs_arena, ArenaMap25D))
            else self._sentry_no_stairs_arena
        )
        self._sentry_no_tunnels_no_bumpy_arena: ArenaLike = (
            self._sentry_no_tunnels_arena.with_bumpy_road_blocked()
            if (self.config.sentry_block_bumpy_road and isinstance(self._sentry_no_tunnels_arena, ArenaMap25D))
            else self._sentry_no_tunnels_arena
        )
        self._sentry_no_stairs_no_bumpy_no_steep_arena: ArenaLike = (
            self._sentry_no_stairs_no_bumpy_arena.with_steep_ramps_blocked()
            if (
                self.config.sentry_block_steep_ramps_ge_20deg
                and isinstance(self._sentry_no_stairs_no_bumpy_arena, ArenaMap25D)
            )
            else self._sentry_no_stairs_no_bumpy_arena
        )
        # Per-team nav arenas that mask out enemy R57 Assembly Restricted Zone so A* naturally
        # routes around it instead of deadlocking at the restricted zone boundary.
        self._team_nav_arena: Dict[str, ArenaLike] = {"blue": self.arena, "red": self.arena}
        self._team_heavy_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._heavy_nav_arena,
            "red": self._heavy_nav_arena,
        }
        self._team_heavy_no_tunnels_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._heavy_no_tunnels_arena,
            "red": self._heavy_no_tunnels_arena,
        }
        self._team_flat_only_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._flat_only_arena,
            "red": self._flat_only_arena,
        }
        self._team_sentry_no_stairs_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._sentry_no_stairs_arena,
            "red": self._sentry_no_stairs_arena,
        }
        self._team_sentry_no_tunnels_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._sentry_no_tunnels_arena,
            "red": self._sentry_no_tunnels_arena,
        }
        self._team_sentry_no_stairs_no_bumpy_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._sentry_no_stairs_no_bumpy_arena,
            "red": self._sentry_no_stairs_no_bumpy_arena,
        }
        self._team_sentry_no_tunnels_no_bumpy_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._sentry_no_tunnels_no_bumpy_arena,
            "red": self._sentry_no_tunnels_no_bumpy_arena,
        }
        self._team_sentry_no_stairs_no_bumpy_no_steep_nav_arena: Dict[str, ArenaLike] = {
            "blue": self._sentry_no_stairs_no_bumpy_no_steep_arena,
            "red": self._sentry_no_stairs_no_bumpy_no_steep_arena,
        }
        if self.config.enable_assembly_restricted_zone and isinstance(self.arena, ArenaMap25D):
            r_mask = float(self.config.restricted_assembly_radius_m) + 0.08
            for team in ("blue", "red"):
                enemy = "red" if team == "blue" else "blue"
                ax, ay = _assembly_core_point(self.arena, enemy)
                self._team_nav_arena[team] = self.arena.with_restricted_circle(ax, ay, r_mask)
                if isinstance(self._heavy_nav_arena, ArenaMap25D):
                    self._team_heavy_nav_arena[team] = self._heavy_nav_arena.with_restricted_circle(
                        ax, ay, r_mask
                    )
                if isinstance(self._heavy_no_tunnels_arena, ArenaMap25D):
                    self._team_heavy_no_tunnels_nav_arena[team] = self._heavy_no_tunnels_arena.with_restricted_circle(
                        ax, ay, r_mask
                    )
                if isinstance(self._flat_only_arena, ArenaMap25D):
                    self._team_flat_only_nav_arena[team] = self._flat_only_arena.with_restricted_circle(
                        ax, ay, r_mask
                    )
                if isinstance(self._sentry_no_stairs_arena, ArenaMap25D):
                    self._team_sentry_no_stairs_nav_arena[team] = self._sentry_no_stairs_arena.with_restricted_circle(
                        ax, ay, r_mask
                    )
                if isinstance(self._sentry_no_tunnels_arena, ArenaMap25D):
                    self._team_sentry_no_tunnels_nav_arena[team] = self._sentry_no_tunnels_arena.with_restricted_circle(
                        ax, ay, r_mask
                    )
                if isinstance(self._sentry_no_stairs_no_bumpy_arena, ArenaMap25D):
                    self._team_sentry_no_stairs_no_bumpy_nav_arena[team] = self._sentry_no_stairs_no_bumpy_arena.with_restricted_circle(
                        ax, ay, r_mask
                    )
                if isinstance(self._sentry_no_tunnels_no_bumpy_arena, ArenaMap25D):
                    self._team_sentry_no_tunnels_no_bumpy_nav_arena[team] = self._sentry_no_tunnels_no_bumpy_arena.with_restricted_circle(
                        ax, ay, r_mask
                    )
                if isinstance(self._sentry_no_stairs_no_bumpy_no_steep_arena, ArenaMap25D):
                    self._team_sentry_no_stairs_no_bumpy_no_steep_nav_arena[team] = (
                        self._sentry_no_stairs_no_bumpy_no_steep_arena.with_restricted_circle(ax, ay, r_mask)
                    )
        self.match_capability_profile: Optional[MatchCapabilityProfile] = None
        self.last_substep_hit_events: List[Dict[str, Any]] = []
        self._step_ego_direct_dmg: float = 0.0
        self._step_ego_direct_kills: int = 0
        self._step_ego_attack_posture_dmg: float = 0.0
        self._step_ego_def_turtle_s: float = 0.0
        self.opponent_policy = opponent_policy
        self._base_seed = int(seed)

        self.match_time_s: float = 0.0
        self._substep_residual: float = 0.0
        self.robots: Dict[str, RobotState] = {}
        self._robot_rngs: Dict[str, np.random.Generator] = {}
        self._target_lock_rngs: Dict[str, np.random.Generator] = {}
        self._robot_order: List[str] = [
            "blue_sentry",
            "blue_hero_engineer",
            "blue_standard",
            *(["blue_standard_2"] if self.config.enable_second_infantry else []),
            "red_sentry",
            "red_hero_engineer",
            "red_standard",
            *(["red_standard_2"] if self.config.enable_second_infantry else []),
        ]
        self.team_opening_rune_enabled: Dict[str, bool] = {"blue": False, "red": False}
        self.rune_channel_progress_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.rune_activated: Dict[str, bool] = {"blue": False, "red": False}
        self.rune_buff_remaining_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.small_rune_window_remaining_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.small_rune_expired: Dict[str, bool] = {"blue": False, "red": False}
        self.small_rune_target_channel_s: Dict[str, float] = {
            "blue": float(self.config.opening_rune_channel_s),
            "red": float(self.config.opening_rune_channel_s),
        }
        self.large_rune_target_channel_s: Dict[str, float] = {
            "blue": float(self.config.large_rune_channel_s),
            "red": float(self.config.large_rune_channel_s),
        }
        self._small_rune_rng: np.random.Generator = np.random.default_rng(self._base_seed)
        self.team_heavy_lob_enabled: Dict[str, bool] = {"blue": False, "red": False}
        self.team_heavy_lob_spot_idx: Dict[str, int] = {"blue": 1, "red": 1}
        self.team_heavy_lob_harass_count: Dict[str, int] = {"blue": 0, "red": 0}
        self.team_heavy_lob_harass_last_t: Dict[str, float] = {"blue": -1e9, "red": -1e9}
        self._ego_goal_history: List[Tuple[float, int]] = []
        self.team_has_radar_comms: Dict[str, bool] = {"blue": True, "red": True}
        self.base_armor_open: Dict[str, bool] = {"blue": False, "red": False}
        self.fortress_attack_progress_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.fortress_attack_grace_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.fortress_defender_id: Dict[str, Optional[str]] = {"blue": None, "red": None}
        self.fortress_reserve_ammo: Dict[str, int] = {"blue": 0, "red": 0}
        self.fortress_reserve_granted: Dict[str, int] = {"blue": 0, "red": 0}
        self._fortress_attackers: set[str] = set()
        self.base_min_hp: Dict[str, float] = {
            "blue": self.config.base_max_hp,
            "red": self.config.base_max_hp,
        }
        self.large_rune_tokens: Dict[str, int] = {"blue": 0, "red": 0}
        self.large_rune_granted_idx: int = 0
        self.large_rune_window_remaining_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.large_rune_channel_progress_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.large_rune_buff_remaining_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.large_rune_atk_mult: Dict[str, float] = {"blue": 1.0, "red": 1.0}
        self.large_rune_def_buff: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.large_rune_cool_mult: Dict[str, float] = {"blue": 1.0, "red": 1.0}
        self._large_rune_rng: np.random.Generator = np.random.default_rng(self._base_seed)
        self.team_gold: Dict[str, float] = {"blue": self.config.initial_team_gold, "red": self.config.initial_team_gold}
        self.team_gold_earned: Dict[str, float] = {"blue": self.config.initial_team_gold, "red": self.config.initial_team_gold}
        self.team_assembly_gold_per_10s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.team_assembly_def_buff: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self._assembly_gold_timer_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self._natural_gold_idx: int = 0
        self.team_17mm_bought: Dict[str, int] = {"blue": 0, "red": 0}
        self.team_42mm_bought: Dict[str, int] = {"blue": 0, "red": 0}
        self.sentry_free_ammo_claimed: Dict[str, int] = {"blue": 0, "red": 0}
        self.semantic_directors: Dict[str, RadarQueueDirector] = {}
        self.current_semantic_context: Dict[str, Optional[Dict[str, str]]] = {"blue": None, "red": None}
        self._custom_semantic_queues: Dict[str, Optional[SemanticQueue]] = {"blue": None, "red": None}

        # Objective & Battlefield Control states
        self.central_buff_owner: int = 0  # +1 blue, -1 red, 0 neutral
        self.blue_outpost_hp: float = self.config.outpost_max_hp
        self.red_outpost_hp: float = self.config.outpost_max_hp
        self.blue_base_hp: float = self.config.base_max_hp
        self.red_base_hp: float = self.config.base_max_hp
        self.blue_mining_score: float = 0.0
        self.red_mining_score: float = 0.0

        # Battlefield Control Positions:
        # owner: "blue" or "red"; full_control: True while initial owner never lost it
        self.position_owner: Dict[str, str] = {}
        self.position_full_control: Dict[str, bool] = {}
        self.position_capture_progress_s: Dict[str, float] = {}
        # §5.6.1 Outpost rebuild owner & rotating armor state per pedestal ("blue_outpost_pos" / "red_outpost_pos")
        self.outpost_owner: Dict[str, str] = {"blue_outpost_pos": "blue", "red_outpost_pos": "red"}
        self.outpost_spinning: Dict[str, bool] = {"blue_outpost_pos": True, "red_outpost_pos": True}
        # §5.7.4 Radar vulnerability marking & Double Vulnerability state
        self.team_radar_vuln_accum_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.team_radar_double_vuln_chances: Dict[str, int] = {"blue": 0, "red": 0}
        self.team_radar_double_vuln_used: Dict[str, int] = {"blue": 0, "red": 0}
        self.team_radar_double_vuln_remaining_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.team_radar_double_vuln_ready_s: Dict[str, float] = {"blue": -1.0, "red": -1.0}
        self._radar_tick_accum_s: float = 0.0
        self._radar_rng: np.random.Generator = np.random.default_rng(self._base_seed)
        self.blue_control_score: float = 0.0
        self.red_control_score: float = 0.0
        # §5.8 Tiebreaker #3: cumulative team attack damage dealt (robots + outpost + base + dart shock)
        self.team_total_damage_dealt: Dict[str, float] = {"blue": 0.0, "red": 0.0}

        # Max historical deficits M (base HP) and N (control score) per team
        self.max_base_hp_deficit: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.max_control_deficit: Dict[str, float] = {"blue": 0.0, "red": 0.0}

        # Restricted zone violation counter (must stay 0 under Hard Safety Shield)
        self.restricted_zone_violations: int = 0
        self._step_supply_camp_penalty: float = 0.0

        # Episode-level domain randomization multipliers & Sim2Real obs noise
        self._episode_hit_prob_mult: float = 1.0
        self._episode_assembly_speed_mult: float = 1.0
        self._episode_obs_noise_std: float = 0.0
        self._obs_noise_rng: np.random.Generator = np.random.default_rng(self._base_seed)

        self._last_spotted_enemies: set[str] = set()
        self._last_ego_action: int = int(TacticalAction.CONTEST_CENTRAL_BUFF)
        self._last_opp_action: int = int(TacticalAction.CONTEST_CENTRAL_BUFF)
        self._last_nav_action: Dict[str, int] = {
            "blue": int(TacticalAction.CONTEST_CENTRAL_BUFF),
            "red": int(TacticalAction.CONTEST_CENTRAL_BUFF),
        }
        self.done: bool = False

        self.reset(seed=seed)

    @property
    def observation_dim(self) -> int:
        return int(self._build_observation_for_team("blue", apply_noise=False).shape[0])

    @property
    def landmarks(self) -> Dict[str, Dict[str, Tuple[float, float]]]:
        """Return snapped semantic landmarks for both teams."""
        return _build_arena_landmarks(self.arena)

    def get_robot_rng(self, robot_id: str) -> np.random.Generator:
        """Return the isolated RNG stream for a specific robot."""
        return self._robot_rngs[robot_id]

    def reset(
        self,
        seed: Optional[int] = None,
        opponent_policy: Optional[Callable[[Dict[str, Any]], int]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self._base_seed = int(seed)
        if opponent_policy is not None:
            self.opponent_policy = opponent_policy

        if self.config.enable_capability_profiles:
            self.match_capability_profile = sample_match_capability_profiles(
                seed=self._base_seed,
                prior=self.config.capability_prior,
                domain_randomization=self.config.domain_randomization,
                enable_second_infantry=self.config.enable_second_infantry,
                enemy_sentry_stairs_prob_override=self.config.red_sentry_step_probability,
                enemy_sentry_bumpy_prob_override=self.config.red_sentry_bumpy_probability,
                heavy_lob_prob_override=self.config.heavy_lob_probability,
                blue_archetype_override=self.config.npc_archetype_blue,
                red_archetype_override=self.config.npc_archetype_red,
                use_empirical_imca_split=self.config.enable_v10_empirical_profiles,
                upgrade_blue_sentry_2027=self.config.enable_v11_upgraded_imca_sentry,
            )
            self.red_sentry_can_cross_steps = (
                self.match_capability_profile.robot("red_sentry").terrain_mode == "stairs_only"
            )
        else:
            self.match_capability_profile = None
            terrain_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9197]))
            self.red_sentry_can_cross_steps = bool(
                terrain_rng.random() < self.config.red_sentry_step_probability
            )
        rune_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9203]))
        self._small_rune_rng = rune_rng
        self.team_opening_rune_enabled = {
            "blue": bool(self.config.enable_second_infantry and rune_rng.random() < self.config.opening_rune_probability),
            "red": bool(self.config.enable_second_infantry and rune_rng.random() < self.config.opening_rune_probability),
        }
        self.rune_channel_progress_s = {"blue": 0.0, "red": 0.0}
        self.rune_activated = {"blue": False, "red": False}
        self.rune_buff_remaining_s = {"blue": 0.0, "red": 0.0}
        self.small_rune_window_remaining_s = {"blue": 0.0, "red": 0.0}
        self.small_rune_expired = {"blue": False, "red": False}
        lob_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9217]))
        if self.match_capability_profile is not None:
            self.team_heavy_lob_enabled = {
                t: bool(
                    self.config.enable_heavy_base_lob
                    and self.match_capability_profile.robot(f"{t}_hero_engineer").heavy_doctrine == "lob"
                )
                for t in ("blue", "red")
            }
        else:
            self.team_heavy_lob_enabled = {
                "blue": bool(self.config.enable_heavy_base_lob and lob_rng.random() < self.config.heavy_lob_probability),
                "red": bool(self.config.enable_heavy_base_lob and lob_rng.random() < self.config.heavy_lob_probability),
            }
        if self.config.blue_heavy_no_deep_push and self.config.enable_heavy_base_lob:
            self.team_heavy_lob_enabled["blue"] = True
        self.team_heavy_lob_spot_idx = {}
        self.team_heavy_lob_harass_count = {"blue": 0, "red": 0}
        self.team_heavy_lob_harass_last_t = {"blue": -1e9, "red": -1e9}
        self._ego_goal_history = []
        for t in ("blue", "red"):
            can_climb_b3 = True
            if self.match_capability_profile is not None:
                can_climb_b3 = (
                    self.match_capability_profile.robot(f"{t}_hero_engineer").post_barrel_terrain_mode
                    != "flat_only"
                )
            if self.config.enable_v12_preheal_action:
                # V12.7: Default to highest-accuracy lobbing spot B2/R2 (idx=1, 15.7m, ~76-82%);
                # dynamically switch B2 -> B1 -> B3 only if harassed by enemies!
                self.team_heavy_lob_spot_idx[t] = 1
            else:
                self.team_heavy_lob_spot_idx[t] = int(lob_rng.integers(0, 3 if can_climb_b3 else 2))
        comms_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9227]))
        self.team_has_radar_comms = {
            "blue": bool((not self.config.enable_comms_dropout) or (comms_rng.random() < self.config.radar_comms_probability)),
            "red": bool((not self.config.enable_comms_dropout) or (comms_rng.random() < self.config.radar_comms_probability)),
        }
        self.base_armor_open = {"blue": False, "red": False}
        self.fortress_attack_progress_s = {"blue": 0.0, "red": 0.0}
        self.fortress_attack_grace_s = {"blue": 0.0, "red": 0.0}
        self.fortress_defender_id = {"blue": None, "red": None}
        self.fortress_reserve_ammo = {"blue": 0, "red": 0}
        self.fortress_reserve_granted = {"blue": 0, "red": 0}
        self._fortress_attackers = set()
        self.base_min_hp = {"blue": self.config.base_max_hp, "red": self.config.base_max_hp}
        self.large_rune_tokens = {"blue": 0, "red": 0}
        self.large_rune_granted_idx = 0
        self.large_rune_window_remaining_s = {"blue": 0.0, "red": 0.0}
        self.large_rune_channel_progress_s = {"blue": 0.0, "red": 0.0}
        self.large_rune_buff_remaining_s = {"blue": 0.0, "red": 0.0}
        self.large_rune_atk_mult = {"blue": 1.0, "red": 1.0}
        self.large_rune_def_buff = {"blue": 0.0, "red": 0.0}
        self.large_rune_cool_mult = {"blue": 1.0, "red": 1.0}
        self._large_rune_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9221]))
        self.small_rune_target_channel_s = {
            t: self._sample_rune_channel_duration_s(t, is_large=False) for t in ("blue", "red")
        }
        self.large_rune_target_channel_s = {
            t: self._sample_rune_channel_duration_s(t, is_large=True) for t in ("blue", "red")
        }
        self.team_gold = {"blue": float(self.config.initial_team_gold), "red": float(self.config.initial_team_gold)}
        self.team_gold_earned = {"blue": float(self.config.initial_team_gold), "red": float(self.config.initial_team_gold)}
        self.team_assembly_gold_per_10s = {"blue": 0.0, "red": 0.0}
        self.team_assembly_def_buff = {"blue": 0.0, "red": 0.0}
        self._assembly_gold_timer_s = {"blue": 0.0, "red": 0.0}
        self._natural_gold_idx = 0
        self.team_17mm_bought = {"blue": 0, "red": 0}
        self.team_42mm_bought = {"blue": 0, "red": 0}
        self.sentry_free_ammo_claimed = {"blue": 0, "red": 0}
        self.last_substep_hit_events = []
        self._step_ego_direct_dmg = 0.0
        self._step_ego_direct_kills = 0
        self._step_ego_attack_posture_dmg = 0.0
        self._step_ego_def_turtle_s = 0.0
        self._step_ego_lob_heavy_dmg = 0.0
        self._step_ego_lob_heavy_kills = 0
        self._step_ego_long_range_miss_pen = 0.0
        self._step_ego_tunnel_pingpong_pen = 0.0
        self._step_ego_preheal_ordered_cost = 0.0
        self._step_ego_preheal_ordered_imminent = False
        self._step_ego_preheal_ordered_wasted_spot = False
        self._step_ego_preheal_landed = False
        self._step_ego_preheal_actual_hp = 0.0
        self._step_ego_preheal_clutch_hp = 0.0
        self._episode_ego_preheal_orders = 0
        self._episode_ego_preheal_clutch_hits = 0
        self._episode_ego_preheal_effective_hp = 0.0
        mining_time_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9229]))
        jitter = max(0.0, float(self.config.heavy_single_total_jitter_s))
        mean_t = float(self.config.heavy_single_total_mean_s)
        self.heavy_mining_target_total_s = {
            "blue": float(mining_time_rng.uniform(mean_t - jitter, mean_t + jitter)),
            "red": float(mining_time_rng.uniform(mean_t - jitter, mean_t + jitter)),
        }
        if self.config.enable_v10_empirical_profiles and self.match_capability_profile is not None:
            for t in ("blue", "red"):
                tp = self.match_capability_profile.teams[t]
                base_t = self.heavy_mining_target_total_s[t] / max(0.75, float(tp.heavy_assembly_speed_mult))
                if int(tp.heavy_target_level) <= 2:
                    base_t *= 0.78
                self.heavy_mining_target_total_s[t] = float(np.clip(base_t, 115.0, 225.0))
        if self.config.heavy_pickup_min_s is not None and self.config.heavy_pickup_max_s is not None:
            p_lo = float(min(self.config.heavy_pickup_min_s, self.config.heavy_pickup_max_s))
            p_hi = float(max(self.config.heavy_pickup_min_s, self.config.heavy_pickup_max_s))
            self.heavy_pickup_target_s = {
                "blue": float(mining_time_rng.uniform(p_lo, p_hi)),
                "red": float(mining_time_rng.uniform(p_lo, p_hi)),
            }
        else:
            p_dur = float(self.config.heavy_pickup_duration_s)
            self.heavy_pickup_target_s = {"blue": p_dur, "red": p_dur}
        # V9 §5.7.3 Dart System & Operator Blindness Debuff state
        self.team_dart_blind_remaining_s = {"blue": 0.0, "red": 0.0}
        self.team_dart_buff_suppressed_s = {"blue": 0.0, "red": 0.0}
        self.team_outpost_buff_disabled_s = {"blue": 0.0, "red": 0.0}
        self.team_base_buff_disabled_s = {"blue": 0.0, "red": 0.0}
        self.team_darts_remaining = {"blue": 4, "red": 4}
        self.team_dart_hits_taken = {"blue": 0, "red": 0}
        self.dart_events: List[Dict[str, Any]] = []
        # Table 5-12 team level cap (5 until assembly L2, 7 until L3, then 10) & §5.6.3 small-rune XP bonus ledger
        self.team_level_cap: Dict[str, int] = {"blue": 5, "red": 5}
        self.team_small_rune_bonus_xp: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self.terrain_leap_events: List[Dict[str, Any]] = []
        self._step_ego_terrain_buff_reward: float = 0.0
        self._step_ego_buffed_dmg: float = 0.0
        self._step_ego_sentry_deaths: int = 0
        self._step_enemy_sentry_deaths: int = 0
        # V10 §5.7.4 Radar electromagnetic wave (info-wave + 3-level interference-wave key counter)
        self.team_jam_difficulty: Dict[str, int] = {"blue": 1, "red": 1}
        self.team_radar_key_parses: Dict[str, int] = {"blue": 0, "red": 0}
        self.team_radar_info_wave_active: Dict[str, bool] = {"blue": False, "red": False}
        self.team_radar_counter_time_s: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self._radar_wave_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9527]))
        self._radar_wave_window_accum_s: float = 0.0
        self._radar_key_parse_schedule: Dict[str, List[float]] = {"blue": [], "red": []}
        self._observed_special_terrain: Dict[str, Dict[str, bool]] = {"blue": {}, "red": {}}
        # V11 survival & opening invasion episode trackers
        self._v11_low_hp_flagged: bool = False
        self._v11_recovery_cd_until_s: float = -1e9
        self._v11_opening_invasion_awarded: bool = False
        self._v11_recent_ego_dmg_taken: float = 0.0
        self._v11_backline_idle_s: float = 0.0
        self._v11_rear_camp_s: float = 0.0
        self._v12_home_camp_s: float = 0.0
        self._sentry27_params: Sentry27NavParams = Sentry27NavParams()
        self._blue_outpost_last_dmg_t: float = -1e9
        self._outpost_last_dmg_t_by_owner: Dict[str, float] = {"blue": -1e9, "red": -1e9}
        self._step_outpost_dmg_to_enemy: Dict[str, float] = {"blue": 0.0, "red": 0.0}
        self._outpost_owner_flip_events: List[Dict[str, Any]] = []
        self._team_has_preheal_head: Dict[str, bool] = {
            "blue": bool(self.config.enable_v12_preheal_action),
            "red": False,
        }
        self._step_ego_lob_heavy_dmg: float = 0.0
        self._step_ego_lob_heavy_kills: int = 0
        self._step_ego_long_range_miss_pen: float = 0.0
        self._step_ego_tunnel_pingpong_pen: float = 0.0
        self.friendly_fire_hits: int = 0
        self.friendly_fire_damage: float = 0.0
        if self.config.enable_radar_electromagnetic_wave:
            for t in ("blue", "red"):
                tp = self.match_capability_profile.teams.get(t) if self.match_capability_profile is not None else None
                has_iw = bool(tp.radar_has_info_wave) if tp is not None else True
                parse_rate = float(tp.radar_parse_rate) if tp is not None else 0.8
                self.team_radar_info_wave_active[t] = bool(self.team_has_radar_comms.get(t, True) and has_iw)
                if has_iw and parse_rate > 0.0:
                    times: List[float] = []
                    p1 = min(1.0, parse_rate)
                    if float(self._radar_wave_rng.random()) < p1:
                        # Strong parsers (rate~2.0) solve L1 key around 28-75s; weaker around 65-160s
                        lo1 = 28.0 if parse_rate >= 1.5 else 55.0
                        hi1 = 80.0 if parse_rate >= 1.5 else 155.0
                        t1 = float(self._radar_wave_rng.uniform(lo1, hi1))
                        times.append(t1)
                        p2 = min(1.0, max(0.0, parse_rate - 1.0))
                        if p2 > 0.0 and float(self._radar_wave_rng.random()) < p2:
                            t2 = t1 + float(self._radar_wave_rng.uniform(55.0, 145.0))
                            if t2 < self.config.match_duration_s - 20.0:
                                times.append(t2)
                    self._radar_key_parse_schedule[t] = times

        self._dart_schedule: List[Dict[str, Any]] = []
        if self.config.enable_dart_blindness:
            dart_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9231]))
            for shooter_team in ("blue", "red"):
                victim_team = "red" if shooter_team == "blue" else "blue"
                tp_s = (
                    self.match_capability_profile.teams.get(shooter_team)
                    if (self.config.enable_v10_empirical_profiles and self.match_capability_profile is not None)
                    else None
                )
                launch_p = float(tp_s.dart_launch_prob) if tp_s is not None else float(self.config.dart_launch_probability_per_gate)
                # Two official gate openings: >=30s (gate 1) and >=240s (gate 2), 2 darts per gate (4 total)
                for gate_idx, (t_lo, t_hi) in enumerate(((45.0, 95.0), (252.0, 295.0))):
                    if dart_rng.random() >= launch_p:
                        continue
                    t_open = float(dart_rng.uniform(t_lo, t_hi))
                    for dart_i in range(2):
                        t_hit = t_open + 7.0 + dart_i * float(dart_rng.uniform(3.5, 6.0))
                        u = float(dart_rng.random())
                        skip_outpost_dart = bool(
                            self.config.blue_dart_never_target_outpost and shooter_team == "blue"
                        )
                        if tp_s is not None:
                            if gate_idx == 0:
                                if skip_outpost_dart:
                                    t_kind = "base_random_fixed" if u < 0.60 else "base_fixed"
                                    hit_p = float(tp_s.dart_stationary_hit_prob) * (0.95 if t_kind == "base_random_fixed" else 1.05)
                                else:
                                    t_kind = "outpost" if u < 0.65 else "base_random_fixed"
                                    hit_p = float(tp_s.dart_stationary_hit_prob) * (1.10 if t_kind == "outpost" else 0.95)
                            else:
                                rdm_p = float(tp_s.dart_target_rdmove_prob)
                                if u < rdm_p:
                                    t_kind = "base_random_moving"
                                    hit_p = float(tp_s.dart_rdmove_hit_prob)
                                elif u < rdm_p + 0.55 * (1.0 - rdm_p):
                                    t_kind = "base_random_fixed"
                                    hit_p = float(tp_s.dart_stationary_hit_prob)
                                else:
                                    t_kind = "base_fixed"
                                    hit_p = float(tp_s.dart_stationary_hit_prob) * 1.05
                            hit_p = float(min(0.88, max(0.05, hit_p)))
                        else:
                            # Gate 1 usually targets outpost or base_random_fixed; Gate 2 targets base_random_fixed / base_random_moving
                            if gate_idx == 0:
                                if skip_outpost_dart:
                                    t_kind = "base_random_fixed" if u < 0.60 else "base_fixed"
                                    hit_p = 0.55 if t_kind == "base_random_fixed" else 0.60
                                else:
                                    t_kind = "outpost" if u < 0.65 else "base_random_fixed"
                                    hit_p = 0.72 if t_kind == "outpost" else 0.55
                            else:
                                t_kind = "base_random_fixed" if u < 0.60 else ("base_random_moving" if u < 0.88 else "base_fixed")
                                hit_p = 0.60 if t_kind != "base_random_moving" else 0.42
                        self._dart_schedule.append(
                            {
                                "t": t_hit,
                                "shooter": shooter_team,
                                "victim": victim_team,
                                "target_kind": t_kind,
                                "will_hit": bool(dart_rng.random() < hit_p),
                                "fired": False,
                            }
                        )
            self._dart_schedule.sort(key=lambda e: e["t"])

        # V9 Utility AI + Behavior Tree NPC controllers
        self.npc_controllers: Dict[str, Any] = {}
        self.team_npc_archetype: Dict[str, str] = {"blue": "legacy_script", "red": "legacy_script"}
        if self.config.enable_utility_npc_ai:
            from .npc_controller import TEAM_ARCHETYPES, SquadNPCController

            for idx_t, t in enumerate(("blue", "red")):
                npc_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9241, idx_t]))
                override_arch = self.config.npc_archetype_blue if t == "blue" else self.config.npc_archetype_red
                if override_arch:
                    arch = str(override_arch)
                elif self.match_capability_profile is not None:
                    arch = str(self.match_capability_profile.teams[t].archetype)
                else:
                    arch = str(npc_rng.choice(TEAM_ARCHETYPES))
                self.team_npc_archetype[t] = arch
                self.npc_controllers[t] = SquadNPCController(team=t, archetype=arch, rng=npc_rng)
        self.match_time_s = 0.0
        self._substep_residual = 0.0
        self.done = False
        self.central_buff_owner = 0
        self.blue_outpost_hp = self.config.outpost_max_hp
        self.red_outpost_hp = self.config.outpost_max_hp
        self.blue_base_hp = self.config.base_max_hp
        self.red_base_hp = self.config.base_max_hp
        self.blue_mining_score = 0.0
        self.red_mining_score = 0.0

        self.position_owner = {
            "blue_outpost_pos": "blue",
            "red_outpost_pos": "red",
            "blue_base_pos": "blue",
            "red_base_pos": "red",
        }
        self.position_full_control = {
            "blue_outpost_pos": True,
            "red_outpost_pos": True,
            "blue_base_pos": True,
            "red_base_pos": True,
        }
        self.position_capture_progress_s = {k: 0.0 for k in self.position_owner}
        self.outpost_owner = {
            "blue_outpost_pos": "blue",
            "red_outpost_pos": "red",
        }
        self.outpost_spinning = {
            "blue_outpost_pos": True,
            "red_outpost_pos": True,
        }
        self.team_radar_vuln_accum_s = {"blue": 0.0, "red": 0.0}
        self.team_radar_double_vuln_chances = {"blue": 0, "red": 0}
        self.team_radar_double_vuln_used = {"blue": 0, "red": 0}
        self.team_radar_double_vuln_remaining_s = {"blue": 0.0, "red": 0.0}
        self.team_radar_double_vuln_ready_s = {"blue": -1.0, "red": -1.0}
        self._radar_tick_accum_s = 0.0
        self._radar_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9274]))
        self.blue_control_score = 0.0
        self.red_control_score = 0.0
        self.team_total_damage_dealt = {"blue": 0.0, "red": 0.0}
        self.max_base_hp_deficit = {"blue": 0.0, "red": 0.0}
        self.max_control_deficit = {"blue": 0.0, "red": 0.0}
        self.restricted_zone_violations = 0
        self._step_supply_camp_penalty = 0.0

        self._last_ego_action = int(TacticalAction.CONTEST_CENTRAL_BUFF)
        self._last_opp_action = int(TacticalAction.CONTEST_CENTRAL_BUFF)
        self._last_nav_action = {
            "blue": int(TacticalAction.CONTEST_CENTRAL_BUFF),
            "red": int(TacticalAction.CONTEST_CENTRAL_BUFF),
        }

        self._robot_rngs = {
            rid: np.random.default_rng(np.random.SeedSequence([self._base_seed, idx]))
            for idx, rid in enumerate(self._robot_order)
        }

        # Acquisition must not consume the independent shot-hit RNG streams.
        self._target_lock_rngs = {
            rid: np.random.default_rng(np.random.SeedSequence([self._base_seed, 18293, idx]))
            for idx, rid in enumerate(self._robot_order)
            if rid.endswith("_sentry")
        }

        dr_rng: Optional[np.random.Generator] = None
        if self.config.domain_randomization:
            dr_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 999]))
            self._episode_hit_prob_mult = float(dr_rng.uniform(0.85, 1.15))
            self._episode_assembly_speed_mult = float(dr_rng.uniform(0.80, 1.20))
        else:
            self._episode_hit_prob_mult = 1.0
            self._episode_assembly_speed_mult = 1.0

        if self.config.obs_noise_std > 0.0:
            self._episode_obs_noise_std = float(self.config.obs_noise_std)
        elif self.config.domain_randomization:
            self._episode_obs_noise_std = 0.015
        else:
            self._episode_obs_noise_std = 0.0
        self._obs_noise_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 1001]))

        def _official_starting_zone_hex(team: str) -> List[Tuple[float, float]]:
            # Official RMUC 2027 §4.2.1 Fig 4-9 (p.36) hexagonal Starting Zone around Base pedestal:
            # Red wall = -14.0m: back=0.770m (width 2.385m), mid=2.208m (width 4.045m), front=4.245m (width 1.692m).
            cy_h = 0.5 * (self.arena.y_min + self.arena.y_max)
            red_hex = [
                (-14.0 + 0.770, cy_h + 1.1925),
                (-14.0 + 2.208, cy_h + 2.0225),
                (-14.0 + 4.245, cy_h + 0.8460),
                (-14.0 + 4.245, cy_h - 0.8460),
                (-14.0 + 2.208, cy_h - 2.0225),
                (-14.0 + 0.770, cy_h - 1.1925),
            ]
            if team == "red":
                return red_hex
            return [(-hx, 2.0 * cy_h - hy) for (hx, hy) in red_hex]

        def _hex_inward_margin(px: float, py: float, poly: List[Tuple[float, float]]) -> float:
            n_v = len(poly)
            cx_p = sum(p[0] for p in poly) / n_v
            cy_p = sum(p[1] for p in poly) / n_v
            min_d = 1e9
            for i_v in range(n_v):
                x1, y1 = poly[i_v]
                x2, y2 = poly[(i_v + 1) % n_v]
                ex, ey = x2 - x1, y2 - y1
                L = math.hypot(ex, ey)
                nx, ny = ey / L, -ex / L
                if (cx_p - x1) * nx + (cy_p - y1) * ny < 0.0:
                    nx, ny = -nx, -ny
                min_d = min(min_d, (px - x1) * nx + (py - y1) * ny)
            return min_d

        def _maybe_jitter(team: str, x: float, y: float, inside_hex: bool = False) -> Tuple[float, float]:
            if dr_rng is None:
                return (x, y)
            poly = _official_starting_zone_hex(team) if inside_hex else None
            j_span = 0.25 if inside_hex else 0.6
            for _ in range(10):
                jx = x + float(dr_rng.uniform(-j_span, j_span))
                jy = y + float(dr_rng.uniform(-j_span, j_span))
                sx, sy = _snap_to_navigable(self.arena, jx, jy)
                if self.is_in_restricted_zone(team, sx, sy):
                    continue
                if poly is not None and _hex_inward_margin(sx, sy, poly) < 0.32:
                    continue
                return (sx, sy)
            return (x, y)

        self.robots = {}
        for team in ("blue", "red"):
            if self.config.enable_official_starting_zone_spawn and isinstance(self.arena, ArenaMap25D):
                # RMUC 2027 §4.2.1 Fig 4-9 (p.36): ALL 4 ground robots strictly inside the official
                # white hexagonal Starting Zone (>=0.35m inward margin from all 6 edges, clear of Base pedestal):
                #   Sentry  : front-outpost/tunnel corner (Blue (+10.15, +2.27), Red (-10.15, +0.98))
                #   Heavy   : supply/resource-side vertex (Blue (+11.80, +3.22), Red (-11.80, +0.03))
                #   Std 1   : front-midfield corner       (Blue (+10.15, +0.97), Red (-10.15, +2.28))
                #   Std 2   : rune-side vertex            (Blue (+11.80, +0.02), Red (-11.80, +3.23))
                cy_s = 0.5 * (self.arena.y_min + self.arena.y_max)
                if team == "blue":
                    s_raw = (10.15, cy_s + 0.65)
                    h_raw = (11.80, cy_s + 1.60)
                    i1_raw = (10.15, cy_s - 0.65)
                    i2_raw = (11.80, cy_s - 1.60)
                else:
                    s_raw = (-10.15, cy_s - 0.65)
                    h_raw = (-11.80, cy_s - 1.60)
                    i1_raw = (-10.15, cy_s + 0.65)
                    i2_raw = (-11.80, cy_s + 1.60)
                bx, by = _maybe_jitter(team, *_snap_to_navigable(self.arena, *s_raw), inside_hex=True)
                mx, my = _maybe_jitter(team, *_snap_to_navigable(self.arena, *h_raw), inside_hex=True)
                ox, oy = _maybe_jitter(team, *_snap_to_navigable(self.arena, *i1_raw), inside_hex=True)
                ox2_init, oy2_init = _maybe_jitter(team, *_snap_to_navigable(self.arena, *i2_raw), inside_hex=True)
            else:
                bx, by = _maybe_jitter(team, *_semantic_anchor(self.arena, "base", team))
                mx, my = _maybe_jitter(team, *_semantic_anchor(self.arena, "supply", team))
                ox, oy = _maybe_jitter(team, *_semantic_anchor(self.arena, "outpost", team))
                ox2_init, oy2_init = _snap_to_navigable(self.arena, ox + (0.6 if team == "blue" else -0.6), oy)

            # 2027 Autonomous Sentry: 400 HP, 260 heat, 30/s cooling, 300 ammo, 20 dmg, +10 heat
            self.robots[f"{team}_sentry"] = RobotState(
                robot_id=f"{team}_sentry",
                team=team,
                role="sentry",
                x=bx,
                y=by,
                z=_arena_elevation(self.arena, bx, by),
                hp=400.0,
                max_hp=400.0,
                max_heat=260.0,
                cooling_per_s=30.0,
                ammo=300,
                max_ammo=300,
                speed_mps=2.8,
                fire_interval_s=1.0 / self.config.sentry_fire_rate_hz,
                damage_per_shot=20.0,
                heat_per_shot=10.0,
                target_xy=(bx, by),
                planned_goal_xy=(bx, by),
                posture=SentryPosture.MOVE,
                posture_cooldown_s=0.0,
                reinforced_remaining_s={
                    SentryPosture.MOVE: self.config.posture_reinforced_budget_s,
                    SentryPosture.ATTACK: self.config.posture_reinforced_budget_s,
                    SentryPosture.DEFENSE: self.config.posture_reinforced_budget_s,
                },
                supply_heal_remaining=self.config.supply_heal_cap_per_visit,
                supply_cooldown_until_s=0.0,
            )
            # 2027 Merged Heavy Robot: starts 400 HP -> 450 -> 500 -> 600; 42mm in combat
            self.robots[f"{team}_hero_engineer"] = RobotState(
                robot_id=f"{team}_hero_engineer",
                team=team,
                role="hero_engineer",
                x=mx,
                y=my,
                z=_arena_elevation(self.arena, mx, my),
                hp=400.0,
                max_hp=400.0,
                max_heat=300.0,
                cooling_per_s=100.0,
                ammo=60,
                max_ammo=60,
                speed_mps=2.1,
                fire_interval_s=1.0 / self.config.hero_combat_fire_rate_hz,
                damage_per_shot=200.0,
                heat_per_shot=100.0,
                phase=HeroEngineerPhase.MINING,
                target_xy=(mx, my),
                planned_goal_xy=(mx, my),
                assembly_level=0,
                assembly_progress_s=0.0,
                mounting_progress_s=0.0,
                launcher_unlocked=False,
                mining_shuttle_leg="pickup" if self.config.heavy_single_trip_assembly else "deliver",
            )
            # Standard infantry
            self.robots[f"{team}_standard"] = RobotState(
                robot_id=f"{team}_standard",
                team=team,
                role="standard",
                x=ox,
                y=oy,
                z=_arena_elevation(self.arena, ox, oy),
                hp=250.0,
                max_hp=250.0,
                max_heat=220.0,
                cooling_per_s=40.0,
                ammo=250,
                max_ammo=250,
                speed_mps=3.0,
                fire_interval_s=1.0 / self.config.standard_fire_rate_hz,
                damage_per_shot=20.0,
                heat_per_shot=10.0,
                target_xy=(ox, oy),
                planned_goal_xy=(ox, oy),
            )
            if self.config.enable_second_infantry:
                ox2, oy2 = ox2_init, oy2_init
                self.robots[f"{team}_standard_2"] = RobotState(
                    robot_id=f"{team}_standard_2",
                    team=team,
                    role="standard",
                    x=ox2,
                    y=oy2,
                    z=_arena_elevation(self.arena, ox2, oy2),
                    hp=250.0,
                    max_hp=250.0,
                    max_heat=220.0,
                    cooling_per_s=40.0,
                    ammo=250,
                    max_ammo=250,
                    speed_mps=3.0,
                    fire_interval_s=1.0 / self.config.standard_fire_rate_hz,
                    damage_per_shot=20.0,
                    heat_per_shot=10.0,
                    target_xy=(ox2, oy2),
                    planned_goal_xy=(ox2, oy2),
                )

            # Under RMUC 2027 §5.4 Gold Economy: sentry starts with 300 17mm (+free 100/min at supply),
            # infantry start with 0 and buy opening 100 rounds each from initial 800 Gold, heavy starts with 0 42mm.
            init_yaw = math.pi if team == "blue" else 0.0
            for rk in (f"{team}_sentry", f"{team}_hero_engineer", f"{team}_standard", f"{team}_standard_2"):
                rr = self.robots.get(rk)
                if rr is not None:
                    rr.gimbal_yaw_rad = init_yaw
                    rr.gimbal_pitch_rad = 0.0
            if self.config.enable_gold_economy:
                self.robots[f"{team}_sentry"].max_ammo = 750
                self.robots[f"{team}_hero_engineer"].ammo = 0
                self.robots[f"{team}_hero_engineer"].max_ammo = 100
                for std_key in (f"{team}_standard", f"{team}_standard_2"):
                    sr = self.robots.get(std_key)
                    if sr is not None:
                        sr.max_ammo = 350
                        sr.ammo = 0
                        # Opening buff-zone purchase of 100 x 17mm (100 Gold) per infantry
                        if self.team_gold[team] >= 100.0 and self.team_17mm_bought[team] + 100 <= self.config.ammo_17mm_team_buy_cap:
                            self.team_gold[team] -= 100.0
                            self.team_17mm_bought[team] += 100
                            sr.ammo = 100

            # Apply seed-sampled Capability Profile & official §5.5.2 power/HP/heat/cooling/speed specs
            if self.match_capability_profile is not None:
                for rid_t, prof in self.match_capability_profile.teams[team].robots.items():
                    rob = self.robots.get(rid_t)
                    if rob is None:
                        continue
                    rob.terrain_mode = prof.terrain_mode
                    rob.post_barrel_terrain_mode = prof.post_barrel_terrain_mode
                    rob.chassis_type = prof.chassis_type
                    rob.launcher_type = prof.launcher_type
                    rob.vision_tier = prof.vision_tier
                    rob.anti_spin_hit_mult = float(prof.anti_spin_hit_mult)
                    rob.non_spin_hit_mult = float(prof.non_spin_hit_mult)
                    rob.spin_tendency = float(prof.spin_tendency)
                    rob.is_spinning = False
                    rob.level = 1
                    rob.xp = 0.0
                    rob.respawn_power_boost_s = 0.0
                    rob.terrain_xp_claimed.clear()
                    if rob.role == "standard":
                        st_lv1 = infantry_stats_for_level(prof.chassis_type, prof.launcher_type, level=1)
                        rob.max_hp = st_lv1["max_hp"]
                        rob.hp = st_lv1["max_hp"]
                        rob.chassis_power_w = st_lv1["chassis_power_w"]
                        if self.config.enable_v13_aligned_physics:
                            spec = aligned_robot_physics_spec("standard", rob.chassis_power_w)
                            rob.speed_mps = spec.nominal_speed_mps
                            rob.mass_kg = spec.mass_kg
                        else:
                            rob.speed_mps = st_lv1["speed_mps"]
                        rob.max_heat = st_lv1["max_heat"]
                        rob.cooling_per_s = st_lv1["cooling_per_s"]
                    elif rob.role == "sentry":
                        s_hp, s_pow, s_heat, s_cool = SENTRY_AUTO_SPEC
                        rob.max_hp = s_hp
                        rob.hp = s_hp
                        rob.chassis_power_w = s_pow
                        rob.mass_kg = 22.0
                        if self.config.enable_sentry27_nav_model:
                            rob.body_drive_27 = BodyDriveState27()
                            rob.route_switch_27 = RouteSwitchMemory27(
                                penalty_m=self._sentry27_params.path_switch_abs_m,
                                memory_sec=self._sentry27_params.route_switch_memory_sec,
                            )
                            rob.speed_profile_27 = None
                        if rob.team == "blue" and self.config.blue_sentry_speed_mps is not None:
                            base_s_spd = float(self.config.blue_sentry_speed_mps)
                            if self.config.domain_randomization:
                                # Tight real-robot speed DR around 17.5s cross-field test (~1.10..1.45 m/s)
                                spd_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9227]))
                                base_s_spd *= float(spd_rng.uniform(0.88, 1.16))
                            rob.speed_mps = round(base_s_spd, 3)
                        elif rob.team == "red" and self.config.red_sentry_speed_mps is not None:
                            base_r_spd = float(self.config.red_sentry_speed_mps)
                            if self.config.domain_randomization:
                                # Competitor autonomous Nav2 speed DR (~1.25..1.80 m/s)
                                spd_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9229]))
                                base_r_spd *= float(spd_rng.uniform(0.86, 1.24))
                            rob.speed_mps = round(base_r_spd, 3)
                        else:
                            rob.speed_mps = estimate_speed_from_power_w("sentry", s_pow)
                        rob.max_heat = s_heat
                        rob.cooling_per_s = s_cool
                    elif rob.role == "hero_engineer":
                        rob.chassis_power_w = 50.0
                        if self.config.enable_v13_aligned_physics:
                            spec_he = aligned_robot_physics_spec(
                                "hero_engineer",
                                50.0,
                                barrel_installed=(rob.phase == HeroEngineerPhase.COMBAT),
                            )
                            rob.speed_mps = spec_he.nominal_speed_mps
                            rob.mass_kg = spec_he.mass_kg
                        else:
                            rob.speed_mps = estimate_speed_from_power_w("hero_engineer", 50.0)

        self._last_spotted_enemies = self._currently_spotted_enemies("blue")
        self._prev_ego_offset: Tuple[float, float] = (0.0, 0.0)
        self._prev_blue_completed_count: int = 0
        self.semantic_directors = {}
        self.current_semantic_context = {"blue": None, "red": None}
        if self.config.enable_semantic_queue:
            for team in ("blue", "red"):
                custom_tpl = self._custom_semantic_queues.get(team)
                cloned_q = self._clone_semantic_queue(custom_tpl) if custom_tpl is not None else None
                director = RadarQueueDirector(team=team, queue=cloned_q)
                self.semantic_directors[team] = director
                self.current_semantic_context[team] = director.step(self)
            blue_events = self.semantic_directors["blue"].queue.events
            self._prev_blue_completed_count = sum(1 for e in blue_events if e.get("state") == "completed")

        obs = self._build_observation()
        info = {
            "match_time_s": self.match_time_s,
            "interrupt": EventInterrupt.NONE.value,
            "substeps_executed": 0,
            "hero_phase": self.robots["blue_hero_engineer"].phase.value,
            "sentry_posture": self.robots["blue_sentry"].posture.name.lower(),
            "blue_control_score": self.blue_control_score,
            "red_control_score": self.red_control_score,
            "restricted_zone_violations": self.restricted_zone_violations,
            "blue_has_radar_comms": self.team_has_radar_comms["blue"],
            "blue_heavy_lob_enabled": self.team_heavy_lob_enabled["blue"],
            "red_heavy_lob_enabled": self.team_heavy_lob_enabled["red"],
            "blue_base_armor_open": self.base_armor_open["blue"],
            "red_base_armor_open": self.base_armor_open["red"],
            "blue_gold": self.team_gold["blue"],
            "red_gold": self.team_gold["red"],
        }
        if self.config.enable_semantic_queue:
            blue_q = self.semantic_directors["blue"].queue
            info["semantic_context"] = self.current_semantic_context["blue"]
            info["next_semantic_context"] = blue_q.next_context()
            info["semantic_item_id"] = blue_q.current_item_id()
            info["next_semantic_item_id"] = blue_q.next_item_id()
            info["semantic_queue_status"] = blue_q.status
            info["semantic_generation"] = blue_q.generation
            info["sentry_goal_xy_m"] = list(self.robots["blue_sentry"].target_xy)
        return obs, info

    @property
    def obs_dim(self) -> int:
        """Observation vector dimension: 99 base + 32 semantic queue (current + next) when enabled."""
        return 99 + SEMANTIC_PAIR_OBS_DIM if self.config.enable_semantic_queue else 99

    @staticmethod
    def _clone_semantic_queue(queue: SemanticQueue) -> SemanticQueue:
        """Clone a SemanticQueue definition cleanly so repeated env.reset() never leaks state."""
        cloned = SemanticQueue(
            context_validator=queue.validate_context,
            profile=queue.profile,
            generation_callback=queue.generation_callback,
        )
        if queue.items and queue.queue_id is not None and queue.fallback is not None:
            cloned.replace(
                queue.queue_id,
                copy.deepcopy(queue.items),
                copy.deepcopy(queue.fallback),
                expected_revision=0,
            )
        return cloned

    def _effective_semantic_context(self, team: str) -> Optional[Dict[str, str]]:
        """Single source of truth for active semantic context, strictly returning None under comms dropout."""
        if self.config.enable_comms_dropout and not self.team_has_radar_comms.get(team, True):
            return None
        return self.current_semantic_context.get(team)

    def set_semantic_queue(self, team: str, queue: SemanticQueue) -> None:
        """Inject an external SemanticQueue (e.g., from radar module) for `team`."""
        if team not in ("blue", "red"):
            raise ValueError(f"team must be 'blue' or 'red', got {team!r}")
        self._custom_semantic_queues[team] = self._clone_semantic_queue(queue)
        if team in self.semantic_directors:
            live_q = self._clone_semantic_queue(queue)
            self.semantic_directors[team].queue = live_q
            if self.config.enable_comms_dropout and not self.team_has_radar_comms.get(team, True):
                self.current_semantic_context[team] = None
            else:
                self.current_semantic_context[team] = live_q.current_context()

    def radar_replace_queue(
        self,
        team: str,
        queue_id: str,
        items: List[Dict[str, Any]],
        fallback: Dict[str, str],
    ) -> None:
        """Replace `team`'s live SemanticQueue atomically from an external radar source."""
        if team not in self.semantic_directors:
            raise RuntimeError("Semantic queue is not enabled; set MatchConfig(enable_semantic_queue=True).")
        q = self.semantic_directors[team].queue
        q.replace(queue_id, items, fallback, expected_revision=q.revision)
        if self.config.enable_comms_dropout and not self.team_has_radar_comms.get(team, True):
            self.current_semantic_context[team] = None
        else:
            self.current_semantic_context[team] = q.current_context()

    def radar_edit_queue(self, team: str, operations: List[Dict[str, Any]]) -> None:
        """Atomically edit pending items in `team`'s live SemanticQueue."""
        if team not in self.semantic_directors:
            raise RuntimeError("Semantic queue is not enabled; set MatchConfig(enable_semantic_queue=True).")
        q = self.semantic_directors[team].queue
        q.edit(operations, expected_revision=q.revision)
        if self.config.enable_comms_dropout and not self.team_has_radar_comms.get(team, True):
            self.current_semantic_context[team] = None
        else:
            self.current_semantic_context[team] = q.current_context()

    def get_semantic_queue_snapshot(self, team: str = "blue") -> Optional[Dict[str, Any]]:
        """Return full read-only snapshot of `team`'s SemanticQueue for replay or UI."""
        director = self.semantic_directors.get(team)
        return director.queue.snapshot() if director is not None else None

    def _semantic_alignment_reward(self, action_id: int, context: Optional[Dict[str, str]]) -> float:
        """Shaping reward encouraging the policy to execute the active radar semantic task."""
        if context is None:
            return 0.0
        act = TacticalAction(int(action_id))
        tactic = context["tactic"]
        priority = context["priority"]
        if tactic == "retreat":
            aligned = {
                TacticalAction.RETREAT_TO_SUPPLY,
                TacticalAction.SWITCH_POSTURE_DEFENSE,
                TacticalAction.SWITCH_POSTURE_MOVE,
            }
        elif tactic == "hold":
            if priority == "base":
                aligned = {TacticalAction.DEFEND_BASE, TacticalAction.SWITCH_POSTURE_DEFENSE}
            elif priority == "outpost":
                aligned = {
                    TacticalAction.DEFEND_OUTPOST,
                    TacticalAction.HOLD_TUNNEL_CHOKE,
                    TacticalAction.SWITCH_POSTURE_DEFENSE,
                }
            else:
                aligned = {
                    TacticalAction.HOLD_TUNNEL_CHOKE,
                    TacticalAction.CONTEST_CENTRAL_BUFF,
                    TacticalAction.DEFEND_OUTPOST,
                    TacticalAction.SWITCH_POSTURE_DEFENSE,
                }
        elif tactic == "support":
            if priority == "central_buff":
                aligned = {
                    TacticalAction.CONTEST_CENTRAL_BUFF,
                    TacticalAction.SUPPORT_ALLY,
                    TacticalAction.HOLD_TUNNEL_CHOKE,
                }
            else:
                aligned = {TacticalAction.SUPPORT_ALLY, TacticalAction.ESCORT_MINING_ROUTE}
        elif tactic in ("push", "engage"):
            if priority == "heavy_disrupt":
                aligned = {
                    TacticalAction.HARASS_ENEMY_MINER,
                    TacticalAction.SWITCH_POSTURE_ATTACK,
                }
                if not self.config.enable_v13_1_opening_presets:
                    aligned.add(TacticalAction.CONTEST_CENTRAL_BUFF)
            elif priority == "central_buff":
                aligned = {
                    TacticalAction.CONTEST_CENTRAL_BUFF,
                    TacticalAction.HOLD_TUNNEL_CHOKE,
                    TacticalAction.SWITCH_POSTURE_ATTACK,
                }
                if (
                    self.config.enable_v11_tactical_actions
                    and (not self.config.enable_v13_1_opening_presets)
                    and self.match_time_s <= 25.0
                ):
                    aligned.add(TacticalAction.HARASS_ENEMY_MINER)
            elif self.config.enable_v13_1_opening_presets and priority in ("base", "outpost"):
                aligned = {
                    TacticalAction.HARASS_ENEMY_MINER,
                    TacticalAction.SWITCH_POSTURE_ATTACK,
                    TacticalAction.SWITCH_POSTURE_MOVE,
                }
            else:
                aligned = {
                    TacticalAction.CONTEST_CENTRAL_BUFF,
                    TacticalAction.HARASS_ENEMY_MINER,
                    TacticalAction.SUPPORT_ALLY,
                    TacticalAction.SWITCH_POSTURE_ATTACK,
                }
        else:  # patrol / regroup
            aligned = {
                TacticalAction.HOLD_TUNNEL_CHOKE,
                TacticalAction.CONTEST_CENTRAL_BUFF,
                TacticalAction.SUPPORT_ALLY,
                TacticalAction.DEFEND_OUTPOST,
                TacticalAction.SWITCH_POSTURE_MOVE,
            }
        return self.config.semantic_alignment_bonus if act in aligned else -self.config.semantic_misalignment_penalty

    def compute_heavy_unlock_time(self, team: str) -> float:
        """RMUC 2027 V1.0.0 42mm unlock time: max(0, 300 - M/50 - 2*N/3)."""
        if self.config.mining_end_s is not None:
            return float(self.config.mining_end_s)
        m_def = self.max_base_hp_deficit[team]
        n_def = self.max_control_deficit[team]
        return max(0.0, self.config.heavy_unlock_base_s - m_def / 50.0 - (2.0 * n_def) / 3.0)

    def set_sentry_posture(self, team: str, posture: SentryPosture) -> bool:
        """Switch sentry posture if off cooldown. Returns True if switched."""
        sentry = self.robots[f"{team}_sentry"]
        if not sentry.alive or sentry.posture == posture:
            return False
        if sentry.posture_cooldown_s > 0.0:
            return False
        sentry.posture = posture
        sentry.posture_cooldown_s = self.config.posture_switch_cooldown_s
        return True

    def _safe_central_point(self, team: str) -> Tuple[float, float]:
        """Central Highland contesting anchor guaranteed outside both R57 Assembly Restricted Zones."""
        if self.config.enable_assembly_restricted_zone and isinstance(self.arena, ArenaMap25D):
            cache = self.__dict__.get("_safe_central_points")
            if cache is None:
                cy = 0.5 * (self.arena.y_min + self.arena.y_max)
                cache = {
                    "blue": _snap_to_navigable(self.arena, 2.20, 2.40),
                    "red": _snap_to_navigable(self.arena, -2.20, 2.0 * cy - 2.40),
                }
                self.__dict__["_safe_central_points"] = cache
            return cache[team]
        return _semantic_anchor(self.arena, "central_highland", team)

    def _segment_avoids_restricted(self, team: str, p0: Tuple[float, float], p1: Tuple[float, float]) -> bool:
        """Sample segment p0->p1 to ensure straight-line shortcuts never cut through enemy R57 restricted zones."""
        if not self.config.enable_assembly_restricted_zone:
            return True
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        steps = max(2, int(math.ceil(dist / 0.35)))
        for k in range(1, steps + 1):
            frac = k / steps
            sx = p0[0] + (p1[0] - p0[0]) * frac
            sy = p0[1] + (p1[1] - p0[1]) * frac
            if self.is_in_restricted_zone(team, sx, sy):
                return False
        return True

    def is_in_restricted_zone(self, team: str, x: float, y: float) -> bool:
        """Check R56 (enemy base), R57 (enemy supply/workbench/assembly), and R64 (dart launch)."""
        zones_by_team = self.__dict__.get("_restricted_zones_cache")
        if zones_by_team is None:
            lm = _build_arena_landmarks(self.arena)
            r_base_sq = self.config.restricted_base_radius_m ** 2
            r_sup_sq = self.config.restricted_supply_radius_m ** 2
            r_dart_sq = self.config.restricted_dart_radius_m ** 2
            r_asm_sq = self.config.restricted_assembly_radius_m ** 2
            zones_by_team = {}
            for t in ("blue", "red"):
                other = "red" if t == "blue" else "blue"
                zlist: List[Tuple[float, float, float]] = [
                    (*lm[t]["enemy_base"], r_base_sq),
                    (*lm[t]["enemy_supply"], r_sup_sq),
                    (*lm[t]["enemy_workbench"], r_sup_sq),
                    (*lm[t]["dart_launch"], r_dart_sq),
                    (*lm[t]["enemy_dart_launch"], r_dart_sq),
                ]
                if self.config.enable_assembly_restricted_zone:
                    zlist.append((*_assembly_core_point(self.arena, other), r_asm_sq))
                zones_by_team[t] = tuple(zlist)
            self.__dict__["_restricted_zones_cache"] = zones_by_team
        for zx, zy, r_sq in zones_by_team[team]:
            dx = x - zx
            dy = y - zy
            if dx * dx + dy * dy < r_sq:
                return True
        return False

    def _apply_safety_shield(self, team: str, tx: float, ty: float) -> Tuple[float, float]:
        """Hard Safety Shield: redirect any target inside a restricted zone to safe ground."""
        if not self.is_in_restricted_zone(team, tx, ty):
            return (tx, ty)
        # Pull target toward safe central highland until outside restricted zone & navigable
        cx, cy = self._safe_central_point(team)
        dx, dy = cx - tx, cy - ty
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return (cx, cy)
        ux, uy = dx / dist, dy / dist
        for step in (2.0, 3.0, 4.0, 5.5):
            nx, ny = tx + ux * step, ty + uy * step
            if not self.is_in_restricted_zone(team, nx, ny) and _arena_is_passable(self.arena, nx, ny):
                return (nx, ny)
        return (cx, cy)

    def _robot_active_terrain_mode(self, robot: RobotState) -> str:
        """Return effective terrain traversal mode ('tunnel_only' | 'stairs_only' | 'bumpy_only' | 'flat_only' | 'all_terrain')."""
        if not self.config.enable_capability_profiles:
            if robot.role == "sentry":
                if robot.team == "red" and self.red_sentry_can_cross_steps and self.config.red_sentry_forbid_tunnels_when_climbing:
                    return "stairs_only"
                if self.config.sentry_block_all_stairs:
                    return "tunnel_only"
            return "all_terrain"
        if robot.robot_id == "red_sentry":
            # Honor runtime test toggles of env.red_sentry_can_cross_steps while preserving bumpy_only
            if self.red_sentry_can_cross_steps:
                return "stairs_only"
            if str(robot.terrain_mode) == "bumpy_only":
                return "bumpy_only"
            return "tunnel_only"
        if robot.role == "hero_engineer" and robot.phase == HeroEngineerPhase.COMBAT:
            return str(robot.post_barrel_terrain_mode)
        return str(robot.terrain_mode)

    def _step_limit(self, robot: RobotState) -> Optional[float]:
        if not isinstance(self.arena, ArenaMap25D):
            return None
        if self.config.enable_capability_profiles:
            mode = self._robot_active_terrain_mode(robot)
            if mode in ("tunnel_only", "flat_only", "bumpy_only"):
                return 0.06
            if robot.role == "hero_engineer" and robot.phase == HeroEngineerPhase.COMBAT and mode == "stairs_only":
                return None  # Post-barrel stair-capable Heavy climbs 1/2/3-step stairs on _heavy_no_tunnels_arena
            return 0.23
        if robot.role != "sentry":
            return self.config.non_sentry_step_limit_m
        if robot.team == "red" and self.red_sentry_can_cross_steps:
            return self.config.red_sentry_step_limit_m
        return self.config.sentry_step_limit_m

    def _active_detour_disks(self, robot: RobotState) -> Tuple[Tuple[float, float, float], ...]:
        """Prune expired or cleared blocked-disk detour memories and return active (cx, cy, radius_m) tuples."""
        if not robot.detour_blocked_disks:
            return ()
        now = float(self.match_time_s)
        kept = [
            d for d in robot.detour_blocked_disks
            if d[3] > now and math.hypot(d[0] - robot.x, d[1] - robot.y) <= 3.5
        ]
        robot.detour_blocked_disks = kept
        return tuple((d[0], d[1], d[2]) for d in kept)

    def _corpse_blocked_disks(
        self,
        robot: RobotState,
        goal: Optional[Tuple[float, float]] = None,
    ) -> Tuple[Tuple[float, float, float], ...]:
        """Persistent obstacle disks for dead robots sealing narrow passages (active until respawn).

        In open areas, dead corpses are enforced by solid circle collision + proactive local avoidance
        (and tight stall detour disks if needed) without over-inflating 1.5m lanes in global A*.
        Inside a 4cm-slit narrow tunnel/doghole, a persistent 0.24m disk cleanly seals the slit until
        the corpse respawns while leaving adjacent roads and supply exits 100% unobstructed.
        """
        if not (self.config.dead_robots_remain_solid_obstacles and self.config.enable_robot_collision):
            return ()
        from .sentry27_nav import NARROW_DOGHOLE_CORRIDORS

        disks: List[Tuple[float, float, float]] = []
        for oid in self._robot_order:
            if oid == robot.robot_id:
                continue
            o = self.robots[oid]
            if o.alive:
                continue
            in_pass_or_mouth = self._is_passage_point(o.x, o.y) or any(
                abs(o.x - cx) <= 0.45 and (y_lo - 0.50 <= o.y <= y_hi + 0.50)
                for cx, y_lo, y_hi, _, _ in NARROW_DOGHOLE_CORRIDORS
            )
            if not in_pass_or_mouth:
                continue
            d_robot = math.hypot(o.x - robot.x, o.y - robot.y)
            d_goal = math.hypot(o.x - goal[0], o.y - goal[1]) if goal is not None else 99.0
            rad = min(0.36, max(0.14, d_robot - 0.08), max(0.14, d_goal - 0.08))
            if d_robot <= 0.16 or d_goal <= 0.16:
                continue
            disks.append((float(o.x), float(o.y), float(rad)))
        return tuple(disks)

    @staticmethod
    def _segment_hits_disks(
        p0: Tuple[float, float],
        p1: Tuple[float, float],
        disks: Tuple[Tuple[float, float, float], ...],
    ) -> bool:
        """True iff straight segment p0->p1 intersects any (cx, cy, r) obstacle disk."""
        if not disks:
            return False
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        len2 = dx * dx + dy * dy
        for cx, cy, rad in disks:
            if len2 <= 1e-9:
                if math.hypot(p0[0] - cx, p0[1] - cy) <= rad:
                    return True
                continue
            u = max(0.0, min(1.0, ((cx - p0[0]) * dx + (cy - p0[1]) * dy) / len2))
            px = p0[0] + u * dx
            py = p0[1] + u * dy
            if math.hypot(px - cx, py - cy) <= rad:
                return True
        return False

    def _plan_height_aware_path(
        self, robot: RobotState, goal: Tuple[float, float], limit: float
    ) -> List[Tuple[float, float]]:
        arena = self._nav_arena_for_robot(robot)
        assert isinstance(arena, ArenaMap25D)
        start = (robot.x, robot.y)
        if not arena.is_navigable(*start):
            start = _snap_to_navigable(arena, *start)
        if not arena.is_navigable(*goal):
            goal = _snap_to_navigable(arena, *goal)
        temp_disks = self._active_detour_disks(robot)
        corpse_disks = self._corpse_blocked_disks(robot, goal=goal)
        all_disks = corpse_disks + temp_disks
        if (
            (not all_disks)
            and arena.can_move(start, goal, max_step_m=limit)
            and self._segment_avoids_restricted(robot.team, start, goal)
        ):
            return [goal]
        if all_disks:
            raw_det = arena.astar_path(
                start, goal, max_step_m=limit, heuristic_weight=1.5, blocked_disks=all_disks
            )
            if (not raw_det) and temp_disks and corpse_disks:
                # Drop only transient live-robot disks; keep persistent corpse disks intact
                raw_det = arena.astar_path(
                    start, goal, max_step_m=limit, heuristic_weight=1.5, blocked_disks=corpse_disks
                )
            if raw_det:
                pts_det: List[Tuple[float, float]] = []
                for idx in range(4, len(raw_det) - 1, 4):
                    pts_det.append(raw_det[idx])
                pts_det.append(goal)
                if (self.config.enable_sentry27_nav_model or self.config.enable_v13_aligned_physics) and pts_det:
                    pts_det = align_waypoints_to_doghole_corridor(
                        start,
                        pts_det,
                        lambda a, b: arena.can_move(a, b, max_step_m=limit)
                        and not self._segment_hits_disks(a, b, corpse_disks),
                    )
                return pts_det
            if corpse_disks:
                # Goal is completely sealed behind a dead corpse: wait cleanly outside passage instead of ping-ponging!
                if self._is_passage_point(robot.x, robot.y):
                    supply_fb = _semantic_anchor(self.arena, "supply", robot.team)
                    exit_pt = self._find_local_tunnel_exit(robot, supply_fb)
                    if math.hypot(exit_pt[0] - robot.x, exit_pt[1] - robot.y) > 0.25:
                        raw_ex = arena.astar_path(
                            start, exit_pt, max_step_m=limit, heuristic_weight=1.5, blocked_disks=corpse_disks
                        )
                        if raw_ex:
                            pts_ex = [raw_ex[idx] for idx in range(4, len(raw_ex) - 1, 4)] + [exit_pt]
                            return pts_ex
                return []

        # Reuse routes between nearby positions with clear access to the same grid anchors.
        def anchor(point: Tuple[float, float]) -> Tuple[int, int]:
            row, col = arena.world_to_grid(*point)
            candidate = (min(row // 20 * 20 + 10, arena.rows - 1),
                         min(col // 20 * 20 + 10, arena.cols - 1))
            if arena.can_move(point, arena.grid_to_world(*candidate), max_step_m=limit):
                return candidate
            candidate = (min(row // 10 * 10 + 5, arena.rows - 1),
                         min(col // 10 * 10 + 5, arena.cols - 1))
            if arena.can_move(point, arena.grid_to_world(*candidate), max_step_m=limit):
                return candidate
            return row, col

        start_cell = anchor(start)
        goal_cell = anchor(goal)
        key = (limit, start_cell, goal_cell)
        cache = arena.__dict__.setdefault("_sentry_path_cache", {})
        if key not in cache:
            if len(cache) >= 8192:
                cache.clear()
            raw = arena.astar_path(
                arena.grid_to_world(*start_cell), arena.grid_to_world(*goal_cell),
                max_step_m=limit, heuristic_weight=1.5,
            )
            points = []
            if raw:
                if len(raw) == 1:
                    points.append(raw[0])
                index = 0
                while index < len(raw) - 1:
                    stride = min(64, len(raw) - 1 - index)
                    while stride > 1 and not arena.can_move(
                        raw[index], raw[index + stride], max_step_m=limit
                    ):
                        stride //= 2
                    index += stride
                    points.append(raw[index])
            cache[key] = points
        points = list(cache[key])
        if not points:
            return []
        if not arena.can_move(start, points[0], max_step_m=limit):
            points.insert(0, arena.grid_to_world(*start_cell))
        approach = points[-2] if len(points) > 1 else start
        if arena.can_move(approach, goal, max_step_m=limit):
            points[-1] = goal
        elif points[-1] != goal:
            points.append(goal)
        if self.config.enable_assembly_restricted_zone:
            points = [
                self._apply_safety_shield(robot.team, wx, wy)
                if self.is_in_restricted_zone(robot.team, wx, wy)
                else (wx, wy)
                for wx, wy in points
            ]
        if (self.config.enable_sentry27_nav_model or self.config.enable_v13_aligned_physics) and points:
            points = align_waypoints_to_doghole_corridor(
                start,
                points,
                lambda a, b: arena.can_move(a, b, max_step_m=limit),
            )
        return points

    def is_outpost_alive_for_owner(self, side: str, expected_owner: str) -> bool:
        """Single source of truth: True iff pedestal `side` has HP > 0 AND is currently owned by `expected_owner`."""
        hp = self.blue_outpost_hp if side == "blue" else self.red_outpost_hp
        owner = self.outpost_owner.get(f"{side}_outpost_pos", side)
        return bool(hp > 0.0 and owner == expected_owner)

    def is_enemy_outpost_active(self, team: str) -> bool:
        """True iff the enemy's initial outpost pedestal is still alive and owned by the enemy."""
        enemy = "red" if team == "blue" else "blue"
        return self.is_outpost_alive_for_owner(enemy, enemy)

    def is_enemy_outpost_neutralized(self, team: str) -> bool:
        """True iff the enemy's initial outpost is destroyed OR has been rebuilt under `team`'s ownership."""
        return not self.is_enemy_outpost_active(team)

    def _available_outpost_heal_sites(self, team: str) -> List[Tuple[float, float]]:
        """All outpost buff pads (blue or red side) currently legally healing `team`."""
        if not (self.config.enable_teammate_respawn or self.config.enable_official_sentry_supply_heal):
            return []
        lm_op = _build_arena_landmarks(self.arena)
        sites: List[Tuple[float, float]] = []
        for op_side in ("blue", "red"):
            op_pos = f"{op_side}_outpost_pos"
            if (
                self.team_outpost_buff_disabled_s.get(op_side, 0.0) <= 0.0
                and self.position_owner.get(op_pos) == team
                and self.position_full_control.get(op_pos, False)
            ):
                sites.append(lm_op[op_side]["outpost"])
        return sites

    def _is_in_free_heal_zone(self, robot: RobotState) -> bool:
        """Unified free-heal zone predicate (own Supply <2.2m OR any controlled+full-control outpost pad <=2.2m)."""
        sx, sy = _semantic_anchor(self.arena, "supply", robot.team)
        if math.hypot(robot.x - sx, robot.y - sy) < SUPPLY_HEAL_RADIUS_M:
            return True
        for ox_h, oy_h in self._available_outpost_heal_sites(robot.team):
            if math.hypot(robot.x - ox_h, robot.y - oy_h) <= SUPPLY_HEAL_RADIUS_M:
                return True
        return False

    def _is_passage_point(self, x: float, y: float) -> bool:
        """True iff `(x, y)` lies inside a registered northern/southern highway tunnel passage."""
        if not isinstance(self.arena, ArenaMap25D):
            return False
        return bool((y >= 6.20 or y <= -3.00) and self.arena.is_in_tunnel(x, y))

    def _is_enemy_pos_known(self, team: str, enemy: RobotState) -> bool:
        """Field-level visibility: whether `team` currently knows `enemy`'s position (comms or direct local vision)."""
        if not enemy.alive:
            return False
        if (not self.config.enable_comms_dropout) or self.team_has_radar_comms.get(team, True):
            return True
        own_s = self.robots.get(f"{team}_sentry")
        if own_s is None or not own_s.alive:
            return False
        d = math.hypot(enemy.x - own_s.x, enemy.y - own_s.y)
        return bool(d <= self.config.sentry_target_range_m and self._has_sensor_vision(own_s, enemy))

    def _is_enemy_detail_known(self, team: str, enemy: RobotState) -> bool:
        """Field-level visibility: whether `team` knows `enemy`'s HP/status/equipment (radar info-wave or direct LOS)."""
        if not enemy.alive:
            return False
        own_s = self.robots.get(f"{team}_sentry")
        if own_s is not None and own_s.alive:
            d = math.hypot(enemy.x - own_s.x, enemy.y - own_s.y)
            if d <= self.config.sentry_target_range_m and self._has_sensor_vision(own_s, enemy):
                return True
        if self.config.enable_comms_dropout and not self.team_has_radar_comms.get(team, True):
            return False
        if self.config.enable_radar_electromagnetic_wave:
            return bool(self.team_radar_info_wave_active.get(team, False))
        return True

    def _record_robot_damage_event(self, robot: RobotState, applied_dmg: float, event_t: Optional[float] = None) -> None:
        """Record actual HP deducted at simulation time `event_t` for symmetric 0.5s focus-fire slot 147."""
        if applied_dmg <= 0.0:
            return
        t_now = float(self.match_time_s if event_t is None else event_t)
        robot.recent_damage_events.append((t_now, float(applied_dmg)))
        cutoff = t_now - 1.0
        while robot.recent_damage_events and robot.recent_damage_events[0][0] < cutoff:
            robot.recent_damage_events.popleft()

    def _recent_robot_damage_sum(self, robot: RobotState, window_s: float = 0.5) -> float:
        """Sum actual HP damage taken by `robot` over the past `window_s` simulation seconds."""
        t_now = float(self.match_time_s)
        cutoff = t_now - float(window_s) - 1e-9
        while robot.recent_damage_events and robot.recent_damage_events[0][0] < t_now - 1.0:
            robot.recent_damage_events.popleft()
        return sum(d for ts, d in robot.recent_damage_events if ts >= cutoff)

    def _reset_robot_nav_state(self, robot: RobotState, *, clear_damage_history: bool = False) -> None:
        """Clear waypoints, 27sentry_ws drive/passage lock, speed profile, route-switch memory, and stall trackers."""
        robot.waypoints = []
        robot.speed_profile_27 = None
        robot.navigation_stall_s = 0.0
        robot.stall_anchor_xy = (robot.x, robot.y)
        robot._goal_prog_stall_s = 0.0
        robot._goal_prog_anchor_d = 1e9
        robot._stair_runup_until_s = -1e9
        robot._stair_runup_fail_count = 0
        robot._stair_runup_fail_t = -1e9
        robot.planned_goal_xy = (robot.x, robot.y)
        robot.requested_goal_xy = (robot.x, robot.y)
        robot.target_xy = (robot.x, robot.y)
        if robot.body_drive_27 is not None:
            robot.body_drive_27.reset()
        if robot.route_switch_27 is not None:
            robot.route_switch_27.reset()
        if clear_damage_history:
            robot.recent_damage_events.clear()

    def _find_local_tunnel_exit(
        self,
        r: RobotState,
        fallback: Tuple[float, float],
    ) -> Tuple[float, float]:
        """Find nearest reachable non-tunnel local exit from inside a tunnel (fallback to supply only if unreachable)."""
        from .sentry27_nav import NARROW_DOGHOLE_CORRIDORS

        nav_a = self._nav_arena_for_robot(r)
        step_lim = self._step_limit(r)
        candidates: List[Tuple[float, Tuple[float, float]]] = []
        # Prioritize exact unobstructed centerline mouths for registered narrow dogholes
        for cx, y_lo, y_hi, y_app_lo, y_app_hi in NARROW_DOGHOLE_CORRIDORS:
            if abs(r.x - cx) <= 1.0 and (y_lo - 0.5 <= r.y <= y_hi + 0.5):
                for my in (y_app_lo, y_app_hi):
                    if _arena_is_passable(nav_a, cx, my) and not self.is_in_restricted_zone(r.team, cx, my):
                        y_min_seg = min(r.y, my) - 0.25
                        y_max_seg = max(r.y, my) + 0.25
                        mouth_blocked = any(
                            oid != r.robot_id
                            and (o.alive or self.config.dead_robots_remain_solid_obstacles)
                            and abs(o.x - cx) <= 0.55
                            and (y_min_seg <= o.y <= y_max_seg)
                            for oid, o in self.robots.items()
                        )
                        dist_pen = 50.0 if mouth_blocked else 0.0
                        candidates.append((math.hypot(cx - r.x, my - r.y) + dist_pen, (float(cx), float(my))))
        for r_m in (0.9, 1.4, 2.0, 2.6, 3.2):
            for ang_idx in range(16):
                ang = (2.0 * math.pi * ang_idx) / 16.0
                px = r.x + r_m * math.cos(ang)
                py = r.y + r_m * math.sin(ang)
                if self._is_passage_point(px, py):
                    continue
                if self.is_in_restricted_zone(r.team, px, py):
                    continue
                if not _arena_is_passable(nav_a, px, py):
                    continue
                if (
                    r.role == "sentry"
                    and r.team == "blue"
                    and self.config.sentry_block_steep_ramps_ge_20deg
                    and isinstance(self.arena, ArenaMap25D)
                    and self.arena.is_on_steep_ramp_ge_20deg(px, py)
                ):
                    continue
                candidates.append((r_m, (float(px), float(py))))
        candidates.sort(key=lambda item: item[0])
        if isinstance(nav_a, ArenaMap25D):
            p0 = (r.x, r.y) if nav_a.is_navigable(r.x, r.y) else _snap_to_navigable(nav_a, r.x, r.y)
            corpse_disks = self._corpse_blocked_disks(r)
            for _, cand in candidates[:12]:
                p1 = cand if nav_a.is_navigable(*cand) else _snap_to_navigable(nav_a, *cand)
                if step_lim is not None:
                    route = nav_a.astar_path(
                        p0, p1, max_step_m=step_lim, heuristic_weight=1.5, blocked_disks=corpse_disks
                    )
                else:
                    route = nav_a.astar_path(p0, p1, heuristic_weight=1.5, blocked_disks=corpse_disks)
                if route:
                    return cand
        elif candidates:
            return candidates[0][1]
        return self._ensure_non_tunnel_final_target(r.team, fallback, fallback, nav_a)

    def _ensure_non_tunnel_final_target(
        self,
        team: str,
        cand: Tuple[float, float],
        fallback: Tuple[float, float],
        snap_arena: ArenaLike,
    ) -> Tuple[float, float]:
        """Ensure a Sentry final endpoint never lands inside a tunnel passage (intermediate waypoints stay allowed)."""
        if not self._is_passage_point(cand[0], cand[1]):
            return cand
        if (not self._is_passage_point(fallback[0], fallback[1])) and (
            not self.is_in_restricted_zone(team, fallback[0], fallback[1])
        ):
            return fallback
        # Search a small ring outside the tunnel for a legal navigable point on the same side
        for r_m in (0.6, 1.0, 1.5, 2.0, 2.6):
            for ang_idx in range(12):
                ang = (2.0 * math.pi * ang_idx) / 12.0
                px = cand[0] + r_m * math.cos(ang)
                py = cand[1] + r_m * math.sin(ang)
                if self._is_passage_point(px, py):
                    continue
                if self.is_in_restricted_zone(team, px, py):
                    continue
                if _arena_is_passable(snap_arena, px, py):
                    if not (
                        team == "blue"
                        and self.config.sentry_block_steep_ramps_ge_20deg
                        and isinstance(self.arena, ArenaMap25D)
                        and self.arena.is_on_steep_ramp_ge_20deg(px, py)
                    ):
                        return (float(px), float(py))
        sx, sy = _semantic_anchor(self.arena, "supply", team)
        return self._apply_safety_shield(team, sx, sy)

    def _compute_terrain_fire_block_reason(
        self,
        r: RobotState,
        x_before: float,
        y_before: float,
        z_before: float,
        cad_arena: ArenaMap25D,
        ordinary_step_limit: float,
    ) -> Optional[str]:
        """Compute terrain-based firing ban (union of pre-move and current position; never overrides heat/weakened)."""
        in_tunnel_now = (r.y >= 6.20 or r.y <= -3.00) and cad_arena.is_in_tunnel(r.x, r.y)
        in_tunnel_prev = (y_before >= 6.20 or y_before <= -3.00) and cad_arena.is_in_tunnel(x_before, y_before)
        if in_tunnel_now or ((r.vx or r.vy) and in_tunnel_prev):
            return "tunnel"
        if abs(r.z - z_before) > ordinary_step_limit and not cad_arena.can_move(
            (x_before, y_before), (r.x, r.y), max_step_m=ordinary_step_limit
        ):
            return "terrain_step"
        if self.config.forbid_firing_on_terrain_crossing:
            for px, py in ((r.x, r.y), (x_before, y_before)):
                if (
                    cad_arena.is_on_inclined_slope(px, py)
                    or cad_arena.is_on_one_step_stairs(px, py)
                    or cad_arena.is_on_central_stairs(px, py)
                    or cad_arena.is_on_heavy_stairs(px, py)
                    or cad_arena.is_on_bumpy_road(px, py)
                    or cad_arena.is_in_tunnel(px, py)
                ):
                    return "terrain_crossing"
        return None

    def _sentry_uses_stairs_mode(self, robot: RobotState) -> bool:
        """Whether this robot is a stair-climbing enemy sentry (10% teams: stairs allowed, tunnels forbidden)."""
        return bool(robot.role == "sentry" and robot.team == "red" and self.red_sentry_can_cross_steps)

    def _nav_arena_for_robot(self, robot: RobotState) -> ArenaLike:
        """Return team- and chassis-specific nav arena (R57 mask; Heavy 3-step stairs; per-robot stairs/tunnel/bumpy mode)."""
        if self.config.enable_capability_profiles:
            mode = self._robot_active_terrain_mode(robot)
            if mode in ("flat_only", "bumpy_only"):
                return self._team_flat_only_nav_arena.get(robot.team, self._flat_only_arena)
            if robot.role == "hero_engineer" and robot.phase == HeroEngineerPhase.COMBAT and self.config.enable_heavy_base_lob:
                if mode == "stairs_only":
                    return self._team_heavy_no_tunnels_nav_arena.get(robot.team, self._heavy_no_tunnels_arena)
                return self._team_heavy_nav_arena.get(robot.team, self._heavy_nav_arena)
            if robot.role == "sentry" and self.config.sentry_block_bumpy_road:
                if mode == "tunnel_only":
                    if robot.team == "blue" and self.config.sentry_block_steep_ramps_ge_20deg:
                        return self._team_sentry_no_stairs_no_bumpy_no_steep_nav_arena.get(
                            robot.team, self._sentry_no_stairs_no_bumpy_no_steep_arena
                        )
                    return self._team_sentry_no_stairs_no_bumpy_nav_arena.get(
                        robot.team, self._sentry_no_stairs_no_bumpy_arena
                    )
                if mode == "stairs_only":
                    return self._team_sentry_no_tunnels_no_bumpy_nav_arena.get(
                        robot.team, self._sentry_no_tunnels_no_bumpy_arena
                    )
            if mode == "tunnel_only":
                return self._team_sentry_no_stairs_nav_arena.get(robot.team, self._sentry_no_stairs_arena)
            if mode == "stairs_only":
                return self._team_sentry_no_tunnels_nav_arena.get(robot.team, self._sentry_no_tunnels_arena)
            return self._team_nav_arena.get(robot.team, self.arena)
        if robot.role == "hero_engineer" and self.config.enable_heavy_base_lob:
            return self._team_heavy_nav_arena.get(robot.team, self._heavy_nav_arena)
        if robot.role == "sentry":
            if self._sentry_uses_stairs_mode(robot) and self.config.red_sentry_forbid_tunnels_when_climbing:
                if self.config.sentry_block_bumpy_road:
                    return self._team_sentry_no_tunnels_no_bumpy_nav_arena.get(
                        robot.team, self._sentry_no_tunnels_no_bumpy_arena
                    )
                return self._team_sentry_no_tunnels_nav_arena.get(robot.team, self._sentry_no_tunnels_arena)
            if self.config.sentry_block_all_stairs:
                if self.config.sentry_block_bumpy_road:
                    return self._team_sentry_no_stairs_no_bumpy_nav_arena.get(
                        robot.team, self._sentry_no_stairs_no_bumpy_arena
                    )
                return self._team_sentry_no_stairs_nav_arena.get(robot.team, self._sentry_no_stairs_arena)
        return self._team_nav_arena.get(robot.team, self.arena)

    def _recover_stalled_navigation(self, robot: RobotState, dt: float) -> None:
        """Replan a stationary CAD robot from its actual cell after sustained stall."""
        limit = self._step_limit(robot)
        if limit is None and not self.config.fix_non_sentry_navigation:
            return
        if (
            robot.role == "hero_engineer"
            and robot.phase == HeroEngineerPhase.MOUNTING_BARREL
            and (
                self.config.mounting_barrel_end_s is not None
                or math.hypot(
                    robot.x - _semantic_anchor(self.arena, "workbench", robot.team)[0],
                    robot.y - _semantic_anchor(self.arena, "workbench", robot.team)[1],
                )
                < (1.2 if self.config.heavy_single_trip_assembly else 2.0)
            )
        ):
            robot.navigation_stall_s = 0.0
            return
        tol = 0.12 if (self.config.enable_sentry27_nav_model and robot.role == "sentry") else (0.005 if limit is not None else 0.35)
        dist_to_target = math.hypot(robot.target_xy[0] - robot.x, robot.target_xy[1] - robot.y)
        if dist_to_target <= tol:
            robot.navigation_stall_s = 0.0
            robot.stall_anchor_xy = (robot.x, robot.y)
            return
        if self.config.fix_non_sentry_navigation:
            # Net-progress stall detection: catches wall-scraping axis-slide jitter AND orbiting around a blocking robot
            if robot.stall_anchor_xy is None:
                robot.stall_anchor_xy = (robot.x, robot.y)
            ax, ay = robot.stall_anchor_xy
            progress_thresh = 0.18 if limit is not None else 0.25
            spat_moved = math.hypot(robot.x - ax, robot.y - ay) >= progress_thresh
            orbit_stalled = False
            if self.config.enable_proactive_local_avoidance and self.config.enable_robot_collision:
                if dist_to_target < robot._goal_prog_anchor_d - 0.35 or dist_to_target > robot._goal_prog_anchor_d + 2.5:
                    robot._goal_prog_anchor_d = dist_to_target
                    robot._goal_prog_stall_s = 0.0
                else:
                    near_blk_orb = any(
                        oid != robot.robot_id
                        and (self.robots[oid].alive or self.config.dead_robots_remain_solid_obstacles)
                        and math.hypot(self.robots[oid].x - robot.x, self.robots[oid].y - robot.y) < 1.25
                        for oid in self._robot_order
                    )
                    if near_blk_orb:
                        robot._goal_prog_stall_s += dt
                        if robot._goal_prog_stall_s >= 1.1:
                            orbit_stalled = True
                            robot._goal_prog_stall_s = 0.0
                            robot._goal_prog_anchor_d = dist_to_target
                    else:
                        robot._goal_prog_stall_s = 0.0
                        robot._goal_prog_anchor_d = dist_to_target
            if spat_moved and (not orbit_stalled):
                robot.stall_anchor_xy = (robot.x, robot.y)
                robot.navigation_stall_s = 0.0
                return
            if orbit_stalled:
                robot.navigation_stall_s = 10.0
        elif math.hypot(robot.vx, robot.vy) > 1e-6:
            robot.navigation_stall_s = 0.0
            return
        robot.navigation_stall_s += dt
        stall_thresh = 1.0 if limit is not None else 0.8
        if self.config.enable_proactive_local_avoidance:
            if not robot.waypoints and dist_to_target > 0.50:
                stall_thresh = 0.8 if self._corpse_blocked_disks(robot, goal=robot.target_xy) else 0.0
            elif self.config.enable_robot_collision:
                has_close_neighbor = any(
                    oid != robot.robot_id
                    and (self.robots[oid].alive or self.config.dead_robots_remain_solid_obstacles)
                    and math.hypot(self.robots[oid].x - robot.x, self.robots[oid].y - robot.y) < 1.15
                    for oid in self._robot_order
                )
                if has_close_neighbor:
                    stall_thresh = min(stall_thresh, 0.45)
        if robot.navigation_stall_s < stall_thresh:
            return
        robot.navigation_stall_s = 0.0
        robot.stall_anchor_xy = (robot.x, robot.y)
        robot.navigation_replans += 1
        nav_arena = self._nav_arena_for_robot(robot)
        assert isinstance(nav_arena, ArenaMap25D)
        goal = robot.target_xy
        # Fast O(1) lateral escape step when stalled right beside a blocking teammate/enemy (< 1.05 m)
        # without ever rebuilding ArenaMap25D landmark indexes (keeps full ~380 sps PPO speed).
        escape_pt: Optional[Tuple[float, float]] = None
        if self.config.enable_robot_collision:
            nearest_blk = None
            nearest_d = 1.15
            for oid in self._robot_order:
                if oid == robot.robot_id:
                    continue
                o = self.robots[oid]
                if (not o.alive) and (not self.config.dead_robots_remain_solid_obstacles):
                    continue
                od = math.hypot(o.x - robot.x, o.y - robot.y)
                if 0.15 < od < nearest_d:
                    nearest_d = od
                    nearest_blk = o
            if nearest_blk is not None:
                # Record transient 3.5s blocked-disk for LIVE blockers or OPEN-FIELD corpses
                # (passage corpses already have persistent `_corpse_blocked_disks` until respawn).
                if nearest_blk.alive or (not self._is_passage_point(nearest_blk.x, nearest_blk.y)):
                    base_blk = (
                        self._robot_collision_radius(robot.role)
                        + self._robot_collision_radius(nearest_blk.role)
                        + (0.35 if nearest_blk.alive else 0.05)
                    )
                    r_blk = min(0.95 if nearest_blk.alive else 0.42, base_blk)
                    r_blk = min(r_blk, max(0.16, nearest_d - 0.08))
                    now_t = float(self.match_time_s)
                    robot.detour_blocked_disks = [
                        d for d in robot.detour_blocked_disks
                        if d[3] > now_t and math.hypot(d[0] - nearest_blk.x, d[1] - nearest_blk.y) >= 0.45
                    ][-2:]
                    robot.detour_blocked_disks.append((float(nearest_blk.x), float(nearest_blk.y), r_blk, now_t + 3.5))
                # Candidate escape directions: skip inside narrow tunnel (let A* exit cleanly via centerline mouth)
                if not self._is_passage_point(robot.x, robot.y):
                    ax = (robot.x - nearest_blk.x) / nearest_d
                    ay = (robot.y - nearest_blk.y) / nearest_d
                    cands = (
                        (-ay, ax),
                        (ay, -ax),
                        (ax, ay),
                        (0.707 * (ax - ay), 0.707 * (ay + ax)),
                        (0.707 * (ax + ay), 0.707 * (ay - ax)),
                    )
                    best_score = -1e9
                    for dx_u, dy_u in cands:
                        for step_r in (1.15, 0.85, 0.55, 0.35):
                            ex = robot.x + dx_u * step_r
                            ey = robot.y + dy_u * step_r
                            if (
                                self._movement_clear(robot, ex, ey, limit)
                                and not self.is_in_restricted_zone(robot.team, ex, ey)
                                and math.hypot(ex - nearest_blk.x, ey - nearest_blk.y) > nearest_d + 0.15
                            ):
                                sc = 1.3 * math.hypot(ex - nearest_blk.x, ey - nearest_blk.y) - 0.35 * math.hypot(ex - goal[0], ey - goal[1])
                                if sc > best_score:
                                    best_score = sc
                                    escape_pt = (ex, ey)
                                break

        temp_disks = self._active_detour_disks(robot)
        corpse_disks = self._corpse_blocked_disks(robot, goal=goal)
        all_disks = corpse_disks + temp_disks
        start_pt = escape_pt if escape_pt is not None else (robot.x, robot.y)
        if limit is not None:
            p0 = start_pt if nav_arena.is_navigable(*start_pt) else _snap_to_navigable(nav_arena, *start_pt)
            p1 = goal if nav_arena.is_navigable(*goal) else _snap_to_navigable(nav_arena, *goal)
            route = (
                nav_arena.astar_path(p0, p1, max_step_m=limit, heuristic_weight=1.5, blocked_disks=all_disks)
                if all_disks
                else None
            )
            if (not route) and temp_disks:
                robot.detour_blocked_disks.clear()
                if corpse_disks:
                    route = nav_arena.astar_path(
                        p0, p1, max_step_m=limit, heuristic_weight=1.5, blocked_disks=corpse_disks
                    )
                else:
                    route = nav_arena.astar_path(p0, p1, max_step_m=limit, heuristic_weight=1.5)
            elif (not route) and (not corpse_disks):
                route = nav_arena.astar_path(p0, p1, max_step_m=limit, heuristic_weight=1.5)
            elif (not route) and corpse_disks:
                # Goal completely sealed by a dead corpse: exit tunnel if inside, then hold cleanly outside until respawn
                if self._is_passage_point(robot.x, robot.y):
                    supply_fb = _semantic_anchor(self.arena, "supply", robot.team)
                    exit_pt = self._find_local_tunnel_exit(robot, supply_fb)
                    route = nav_arena.astar_path(
                        p0, exit_pt, max_step_m=limit, heuristic_weight=1.5, blocked_disks=corpse_disks
                    )
                    if route:
                        if robot.body_drive_27 is not None and robot.body_drive_27.passage_committed:
                            robot.body_drive_27.clear_passage_lock(state="recovery", reason="corpse_blocked_tunnel")
                            robot.body_drive_27.passage_recovery_cooldown_s = 1.5
                        goal = exit_pt
                        robot.target_xy = exit_pt
                        robot.planned_goal_xy = exit_pt
                else:
                    fx_own, fy_own = _semantic_anchor(self.arena, "fortress", robot.team)
                    if robot.role == "standard" and math.hypot(robot.x - fx_own, robot.y - fy_own) <= 2.6:
                        # Never park an infantry on top of its own Fortress while waiting for a corpse to respawn
                        fallback_pt = _semantic_anchor(self.arena, "central_highland", robot.team)
                        route_fb = nav_arena.astar_path(
                            p0,
                            _snap_to_navigable(nav_arena, *fallback_pt),
                            max_step_m=limit,
                            heuristic_weight=1.5,
                            blocked_disks=corpse_disks,
                        )
                        if not route_fb:
                            fallback_pt = _semantic_anchor(self.arena, "supply", robot.team)
                            route_fb = nav_arena.astar_path(
                                p0,
                                _snap_to_navigable(nav_arena, *fallback_pt),
                                max_step_m=limit,
                                heuristic_weight=1.5,
                                blocked_disks=corpse_disks,
                            )
                        if route_fb:
                            route = route_fb
                            goal = fallback_pt
                            robot.target_xy = fallback_pt
                            robot.planned_goal_xy = fallback_pt
                        else:
                            robot.target_xy = (robot.x, robot.y)
                            robot.planned_goal_xy = (robot.x, robot.y)
                    else:
                        robot.target_xy = (robot.x, robot.y)
                        robot.planned_goal_xy = (robot.x, robot.y)
        else:
            p0 = _snap_to_navigable(nav_arena, *start_pt)
            p1 = _snap_to_navigable(nav_arena, goal[0], goal[1])
            raw = (
                nav_arena.astar_path(p0, p1, heuristic_weight=1.5, blocked_disks=all_disks)
                if all_disks
                else None
            )
            if (not raw) and temp_disks:
                robot.detour_blocked_disks.clear()
                if corpse_disks:
                    raw = nav_arena.astar_path(p0, p1, heuristic_weight=1.5, blocked_disks=corpse_disks)
                else:
                    raw = nav_arena.astar_path(p0, p1, heuristic_weight=1.5)
            elif (not raw) and (not corpse_disks):
                raw = nav_arena.astar_path(p0, p1, heuristic_weight=1.5)
            if raw:
                comp = self._compress_unrestricted_route(raw, nav_arena=nav_arena)
                # Keep the immediate orthogonal escape step (raw[1]) so a robot tucked in a 1-cell
                # corner alcove steps cleanly out before diagonal line-of-sight compression.
                route = ([raw[1]] + comp) if (len(raw) > 2 and comp and comp[0] != raw[1]) else comp
            else:
                route = None
        if escape_pt is not None and route:
            route = [escape_pt] + list(route)
        robot.waypoints = list(route or [])
        if route:
            robot.planned_goal_xy = goal
        if route and route[-1] != goal:
            robot.waypoints.append(goal)
        self._refresh_sentry27_speed_profile(robot)

    def _compress_unrestricted_route(
        self,
        raw: List[Tuple[float, float]],
        *,
        nav_arena: Optional[ArenaMap25D] = None,
    ) -> List[Tuple[float, float]]:
        """Line-of-sight compress an A* path so heavy/infantry robots never clip corners."""
        arena = nav_arena if nav_arena is not None else self.arena
        assert isinstance(arena, ArenaMap25D)
        if len(raw) <= 1:
            return list(raw)
        points: List[Tuple[float, float]] = []
        idx = 0
        while idx < len(raw) - 1:
            stride = min(48, len(raw) - 1 - idx)
            while stride > 1 and not arena.can_move(raw[idx], raw[idx + stride]):
                stride //= 2
            idx += stride
            points.append(raw[idx])
        return points

    def _movement_clear(
        self, robot: RobotState, x: float, y: float, limit: Optional[float]
    ) -> bool:
        """Single-source-of-truth terrain passability check sharing `_nav_arena_for_robot` across plan/move/depenetration."""
        nav_arena = self._nav_arena_for_robot(robot)
        if (
            robot.role == "sentry"
            and robot.team == "blue"
            and self.config.sentry_block_steep_ramps_ge_20deg
            and isinstance(self.arena, ArenaMap25D)
            and self.arena.is_on_steep_ramp_ge_20deg(x, y)
        ):
            return False
        if limit is None:
            return _arena_is_passable(nav_arena, x, y)
        assert isinstance(nav_arena, ArenaMap25D)
        return nav_arena.can_move((robot.x, robot.y), (x, y), max_step_m=limit)

    def _refresh_sentry27_speed_profile(self, r: RobotState) -> None:
        """Build `27sentry_ws` curvature + passage-staging + backward-braking SpeedProfile for Sentry."""
        if (not self.config.enable_sentry27_nav_model) or r.role != "sentry":
            return
        if not r.waypoints:
            r.speed_profile_27 = None
            return
        cad_arena = self.arena if isinstance(self.arena, ArenaMap25D) else None
        is_pass_fn = (
            (lambda x, y: (y >= 6.20 or y <= -3.00) and cad_arena.is_in_tunnel(x, y))
            if cad_arena is not None
            else None
        )
        full_pts = [(r.x, r.y)] + list(r.waypoints)
        r.speed_profile_27 = build_speed_profile_27(
            full_pts,
            max_speed_mps=float(r.speed_mps),
            params=self._sentry27_params,
            is_passage_fn=is_pass_fn,
            terminal_speed_mps=0.0,
        )

    def _plan_waypoints(
        self,
        r: RobotState,
        goal_xy: Tuple[float, float],
    ) -> None:
        """Fast cached A* waypoint planner (straight-line first, bucketed A* fallback).

        Keeps `requested_goal_xy` separate from accepted `planned_goal_xy` / `target_xy` so rejected or
        short-delta requests never desync `target_xy` from active waypoints, and short-distance updates
        are re-evaluated immediately once the current route completes.
        """
        gx, gy = self._apply_safety_shield(r.team, goal_xy[0], goal_xy[1])
        r.requested_goal_xy = (gx, gy)
        old_goal_d = math.hypot(gx - r.planned_goal_xy[0], gy - r.planned_goal_xy[1])
        use_27_guard = bool(
            self.config.enable_sentry27_nav_model
            and r.role == "sentry"
            and r.route_switch_27 is not None
        )

        # Preserve active stair run-up backup waypoint so 2 Hz replanning doesn't abort run-up mid-maneuver
        if (
            self.match_time_s < r._stair_runup_until_s
            and r.waypoints
            and old_goal_d < 2.5
        ):
            r.target_xy = r.planned_goal_xy
            return

        # Keep active waypoints unchanged if the requested goal barely moved
        skip_thresh = 0.15 if use_27_guard else 0.80
        if r.waypoints and old_goal_d < skip_thresh:
            r.target_xy = r.planned_goal_xy
            if r.body_drive_27 is not None:
                r.body_drive_27.last_route_reject_reason = "goal_delta_below_threshold"
            return

        limit = self._step_limit(r)
        if limit is not None:
            cand_wps = self._plan_height_aware_path(r, (gx, gy), limit)
            # V13 `27sentry_ws` route-switch anti-reversal & improvement gate (`route_switch.cpp`):
            # Only compare path lengths for essentially the same destination (old_goal_d < 0.80m),
            # never silently rejecting a genuine switch to a different tactical destination.
            if (
                use_27_guard
                and r.waypoints
                and cand_wps
                and old_goal_d < 0.80
                and r.navigation_stall_s < 0.30
                and r.route_switch_27 is not None
            ):
                cur_full = [(r.x, r.y)] + list(r.waypoints)
                new_full = [(r.x, r.y)] + list(cand_wps)
                if _reverses_route_27(cur_full, new_full, self._sentry27_params.reverse_lookahead_m):
                    r.target_xy = r.planned_goal_xy
                    if r.body_drive_27 is not None:
                        r.body_drive_27.last_route_reject_reason = "route_switch_reverse"
                    return
                if not r.route_switch_27.should_switch(
                    _path_length_27(cur_full),
                    _path_length_27(new_full),
                    self.match_time_s,
                    ratio=self._sentry27_params.path_switch_ratio,
                    abs_m=self._sentry27_params.path_switch_abs_m,
                ):
                    r.target_xy = r.planned_goal_xy
                    if r.body_drive_27 is not None:
                        r.body_drive_27.last_route_reject_reason = "route_switch_hysteresis"
                    return
                r.route_switch_27.record_switch(self.match_time_s)
            if r.body_drive_27 is not None:
                r.body_drive_27.last_route_reject_reason = ""
            r.planned_goal_xy = (gx, gy)
            r.target_xy = (gx, gy)
            r.waypoints = cand_wps
            if not r.waypoints:
                r.target_xy = (r.x, r.y)
                r.planned_goal_xy = (r.x, r.y)
            self._refresh_sentry27_speed_profile(r)
            return

        r.planned_goal_xy = (gx, gy)
        r.target_xy = (gx, gy)

        dist = math.hypot(gx - r.x, gy - r.y)
        if dist < 0.5:
            r.waypoints = [(gx, gy)]
            return

        nav_arena = self._nav_arena_for_robot(r)
        # Fast path: straight-line collision check
        if isinstance(nav_arena, ArenaMap25D):
            can_direct = (
                nav_arena.can_move((r.x, r.y), (gx, gy))
                if self.config.fix_non_sentry_navigation
                else nav_arena.can_move((r.x, r.y), (gx, gy), step_m=0.25)
            )
            if can_direct and self._segment_avoids_restricted(r.team, (r.x, r.y), (gx, gy)):
                r.waypoints = [(gx, gy)]
                return

            # Bucketed A* cache (1.0 m grid buckets); keyed by terrain mode & phase so stage changes never reuse stale paths
            cache = nav_arena.__dict__.setdefault("_rmuc_astar_bucket_cache", {})
            if len(cache) > 8192:
                cache.clear()
            key = (
                int(round(r.x)),
                int(round(r.y)),
                int(round(gx)),
                int(round(gy)),
                bool(self.config.fix_non_sentry_navigation),
                self._robot_active_terrain_mode(r),
                r.phase.value if r.role == "hero_engineer" else "",
            )
            cached = cache.get(key)
            if cached is None:
                p0 = _snap_to_navigable(nav_arena, float(key[0]), float(key[1]))
                p1 = _snap_to_navigable(nav_arena, float(key[2]), float(key[3]))
                raw_path = nav_arena.astar_path(p0, p1)
                if raw_path and len(raw_path) > 1:
                    if self.config.fix_non_sentry_navigation:
                        cached = self._compress_unrestricted_route(raw_path, nav_arena=nav_arena)
                    else:
                        # Subsample every ~16 cells (0.8 m) for fast waypoint following
                        sub = raw_path[::16]
                        if sub[-1] != raw_path[-1]:
                            sub.append(raw_path[-1])
                        cached = sub
                else:
                    cached = [p1]
                cache[key] = cached
            waypoints = list(cached)
            if waypoints:
                # Ensure first waypoint and final goal segment are actually reachable from exact cell
                need_exact = False
                if self.config.fix_non_sentry_navigation:
                    if not nav_arena.can_move((r.x, r.y), waypoints[0]):
                        need_exact = True
                    elif len(waypoints) == 1 and not nav_arena.can_move((r.x, r.y), (gx, gy)):
                        need_exact = True
                    elif len(waypoints) >= 2 and not nav_arena.can_move(waypoints[-2], (gx, gy)):
                        if not nav_arena.can_move(waypoints[-1], (gx, gy)):
                            need_exact = True
                if need_exact:
                    p0_exact = _snap_to_navigable(nav_arena, r.x, r.y)
                    p1_exact = _snap_to_navigable(nav_arena, gx, gy)
                    raw_exact = nav_arena.astar_path(p0_exact, p1_exact, heuristic_weight=1.5)
                    if raw_exact and len(raw_exact) > 1:
                        waypoints = self._compress_unrestricted_route(raw_exact, nav_arena=nav_arena)
                if waypoints:
                    if (
                        self.config.fix_non_sentry_navigation
                        and len(waypoints) >= 2
                        and not nav_arena.can_move(waypoints[-2], (gx, gy))
                        and nav_arena.can_move(waypoints[-1], (gx, gy))
                    ):
                        waypoints.append((gx, gy))
                    else:
                        waypoints[-1] = (gx, gy)
                # Shield any intermediate waypoint that would enter enemy R57 restricted zone
                if self.config.enable_assembly_restricted_zone:
                    waypoints = [
                        self._apply_safety_shield(r.team, wx, wy) if self.is_in_restricted_zone(r.team, wx, wy) else (wx, wy)
                        for wx, wy in waypoints
                    ]
                if (self.config.enable_sentry27_nav_model or self.config.enable_v13_aligned_physics) and waypoints:
                    waypoints = align_waypoints_to_doghole_corridor(
                        (r.x, r.y),
                        waypoints,
                        lambda a, b: nav_arena.can_move(a, b),
                    )
            r.waypoints = waypoints
        else:
            r.waypoints = [(gx, gy)]

    def _resolve_tactical_target(self, team: str, action: int) -> Tuple[float, float]:
        act = TacticalAction(action)
        # Posture actions keep the previous navigation target
        if act in (
            TacticalAction.SWITCH_POSTURE_ATTACK,
            TacticalAction.SWITCH_POSTURE_DEFENSE,
            TacticalAction.SWITCH_POSTURE_MOVE,
        ):
            act = TacticalAction(self._last_nav_action[team])
        else:
            self._last_nav_action[team] = int(act)

        other = "red" if team == "blue" else "blue"
        if act == TacticalAction.CONTEST_CENTRAL_BUFF:
            raw = self._safe_central_point(team)
        elif act == TacticalAction.ESCORT_MINING_ROUTE:
            ally_he = self.robots[f"{team}_hero_engineer"]
            raw = (ally_he.x, ally_he.y) if ally_he.alive else _semantic_anchor(self.arena, "supply", team)
            if (
                team == "blue"
                and self.config.sentry_block_steep_ramps_ge_20deg
                and isinstance(self.arena, ArenaMap25D)
                and self.arena.is_on_steep_ramp_ge_20deg(raw[0], raw[1])
            ):
                raw = _snap_to_navigable(self._sentry_no_stairs_no_bumpy_no_steep_arena, raw[0], raw[1])
        elif act == TacticalAction.HARASS_ENEMY_MINER:
            enemy_he = self.robots[f"{other}_hero_engineer"]
            own_sentry = self.robots[f"{team}_sentry"]
            can_locate_enemy_he = self._is_enemy_pos_known(team, enemy_he)
            can_detail_enemy_he = self._is_enemy_detail_known(team, enemy_he)
            if self.config.enable_v11_tactical_actions and isinstance(self.arena, ArenaMap25D):
                # V11: Opening (<35s) & aggressive invasion pocket directly below enemy Central Highland
                # (pure 0.0m flat floor outside enemy fortress 20° ramp and R57 restricted zone, reachable
                # in ~7-10s via tunnel with 1.5x cooling buff!). Also presses exposed enemy miner when nearby.
                cy = 0.5 * (self.arena.y_min + self.arena.y_max)
                invade_pt = (-5.45, cy) if team == "blue" else (5.45, cy)
                # Strict visibility check: never read hidden heavy lobbing/position without comms or local LOS
                enemy_he_lobbing = (
                    can_locate_enemy_he
                    and can_detail_enemy_he
                    and self.can_heavy_lob_enemy_base(enemy_he)
                )
                # V12.4 Late-game coordinated base push: when enemy base is open & unshielded (or enemy outpost
                # is destroyed/captured and an ally infantry is already pushing deep into enemy half), push together
                # to the legal flat enemy-base flank (clear of 20° fortress ramp & R56 base zone, 100% flat-fire LOS!).
                ally_infs = [
                    self.robots[rk]
                    for rk in (f"{team}_standard", f"{team}_standard_2")
                    if rk in self.robots and self.robots[rk].alive
                ]
                sign_t = 1.0 if team == "blue" else -1.0
                enemy_outpost_dead = self.is_enemy_outpost_neutralized(team)
                ally_deep_push = any((sign_t * a_r.x) < -3.5 for a_r in ally_infs)
                has_team_comms = (not self.config.enable_comms_dropout) or self.team_has_radar_comms.get(team, True)
                # Strict field-level visibility: unknown enemies under comms dropout can NEVER be assumed dead!
                enemy_alive_confirmed_low = (
                    has_team_comms
                    and sum(1 for er in self.robots.values() if er.team == other and er.alive) <= 1
                )
                enemy_base_pushable = (
                    (bool(self.base_armor_open.get(other, False)) and not self._is_base_shielded(other))
                    or (enemy_outpost_dead and ally_deep_push and self.match_time_s >= 150.0)
                    or (
                        self.config.enable_v13_tactical_chase
                        and enemy_outpost_dead
                        and enemy_alive_confirmed_low
                        and self.match_time_s >= 150.0
                    )
                )
                # V13 optional chase target: visible low-HP enemy on legal flat floor (never reads hidden truth)
                chase_target_xy: Optional[Tuple[float, float]] = None
                if self.config.enable_v13_tactical_chase and self.match_time_s > 35.0:
                    chase_hp_thresh = 0.55 if self.config.enable_v13_1_combat_aggression else 0.45
                    best_chase_d = 10.5 if self.config.enable_v13_1_combat_aggression else 9.0
                    nav_chase = self._nav_arena_for_robot(own_sentry)
                    for er in self.robots.values():
                        if er.team != other:
                            continue
                        if not (self._is_enemy_pos_known(team, er) and self._is_enemy_detail_known(team, er)):
                            continue
                        if (er.hp / max(1.0, er.max_hp)) >= chase_hp_thresh:
                            continue
                        d_er = math.hypot(er.x - own_sentry.x, er.y - own_sentry.y)
                        if d_er > best_chase_d:
                            continue
                        if self.is_in_restricted_zone(team, er.x, er.y) or self._is_passage_point(er.x, er.y):
                            continue
                        if (
                            team == "blue"
                            and self.config.sentry_block_steep_ramps_ge_20deg
                            and self.arena.is_on_steep_ramp_ge_20deg(er.x, er.y)
                        ):
                            continue
                        if _arena_is_passable(nav_chase, er.x, er.y):
                            best_chase_d = d_er
                            chase_target_xy = (float(er.x), float(er.y))
                # V13.1 Preset-conditioned opening anchors (strictly obeys comms-dropout mask: ctx=None when offline!)
                cur_ctx_open = self._effective_semantic_context(team)
                is_blitz_base_open = bool(
                    self.config.enable_v13_1_opening_presets
                    and cur_ctx_open is not None
                    and cur_ctx_open.get("tactic") == "push"
                    and cur_ctx_open.get("priority") == "base"
                    and cur_ctx_open.get("aggression") == "aggressive"
                )
                is_rush_outpost_open = bool(
                    self.config.enable_v13_1_opening_presets
                    and cur_ctx_open is not None
                    and cur_ctx_open.get("tactic") == "push"
                    and cur_ctx_open.get("priority") == "outpost"
                    and (not enemy_outpost_dead)
                )
                if (
                    enemy_he_lobbing
                    and (not self.is_in_restricted_zone(team, enemy_he.x, enemy_he.y))
                    and (
                        not (
                            team == "blue"
                            and self.config.sentry_block_steep_ramps_ge_20deg
                            and self.arena.is_on_steep_ramp_ge_20deg(enemy_he.x, enemy_he.y)
                        )
                    )
                ):
                    raw = (enemy_he.x, enemy_he.y)
                elif is_blitz_base_open and self.match_time_s <= 45.0:
                    # V13.1 `blitz_base`: 18.8s full-speed rear raid into legal flat enemy-base flank to shred
                    # 100 HP mining heavy & rear infantry (zero steep ramp, zero R56/R57 restricted zone!).
                    blitz_flank = (-8.80, 3.20) if team == "blue" else (8.80, 2.0 * cy - 3.20)
                    in_enemy_rear = (sign_t * own_sentry.x) < -5.5
                    rear_prey: Optional[Tuple[float, float]] = None
                    if in_enemy_rear:
                        best_prey_score = -1e9
                        nav_prey = self._nav_arena_for_robot(own_sentry)
                        for er in self.robots.values():
                            if er.team != other or not er.alive:
                                continue
                            if not self._is_enemy_pos_known(team, er):
                                continue
                            d_p = math.hypot(er.x - own_sentry.x, er.y - own_sentry.y)
                            if d_p > 6.5:
                                continue
                            if self.is_in_restricted_zone(team, er.x, er.y) or self._is_passage_point(er.x, er.y):
                                continue
                            if (
                                team == "blue"
                                and self.config.sentry_block_steep_ramps_ge_20deg
                                and self.arena.is_on_steep_ramp_ge_20deg(er.x, er.y)
                            ):
                                continue
                            if not _arena_is_passable(nav_prey, er.x, er.y):
                                continue
                            sc = (4.0 if er.role == "hero_engineer" else 1.5) - 0.5 * d_p
                            if sc > best_prey_score:
                                best_prey_score = sc
                                rear_prey = (float(er.x), float(er.y))
                    raw = rear_prey if rear_prey is not None else blitz_flank
                elif is_rush_outpost_open:
                    # V13.1 `rush_outpost`: safe flat lob-spot neighborhood 5.63m from enemy Outpost (100% 3D LOS,
                    # 80% calibrated hit rate, zero >=20deg steep ramp, close retreat to own Supply!).
                    raw = (2.50, -2.90) if team == "blue" else (-2.50, 2.0 * cy - (-2.90))
                elif enemy_base_pushable:
                    # Pick flank side matching pushing ally (or north/south flat lane with clean LOS to enemy base)
                    avg_ally_y = (sum(a_r.y for a_r in ally_infs) / len(ally_infs)) if ally_infs else own_sentry.y
                    if team == "blue":
                        raw = (-8.80, 3.20) if avg_ally_y >= cy else (-9.00, 0.05)
                    else:
                        raw = (8.80, 2.0 * cy - 3.20) if avg_ally_y <= cy else (9.00, 2.0 * cy - 0.05)
                elif self.match_time_s <= 35.0:
                    raw = invade_pt
                elif (
                    self.config.enable_v13_2_midgame_outpost
                    and (not enemy_outpost_dead)
                    and self.match_time_s > 45.0
                    and own_sentry.hp >= 0.55 * own_sentry.max_hp
                    and own_sentry.ammo >= 80
                    and (
                        (
                            (self.red_outpost_hp if team == "blue" else self.blue_outpost_hp)
                            < 0.85 * self.config.outpost_max_hp
                        )
                        or (
                            chase_target_xy is None
                            and (
                                self.match_time_s >= 60.0
                                or self.central_buff_owner == (1 if team == "blue" else -1)
                            )
                        )
                    )
                ):
                    # V13.2 mid-game Outpost attack routing (uses only public referee state -> zero comms-off leak):
                    # Safe flat 5.63m firing pocket (100% 3D LOS, 80% calibrated hit rate, zero >=20deg ramp).
                    raw = (2.50, -2.90) if team == "blue" else (-2.50, 2.0 * cy - (-2.90))
                elif chase_target_xy is not None:
                    raw = chase_target_xy
                elif (
                    can_locate_enemy_he
                    and (not self.is_in_restricted_zone(team, enemy_he.x, enemy_he.y))
                    and (
                        not (
                            team == "blue"
                            and self.config.sentry_block_steep_ramps_ge_20deg
                            and self.arena.is_on_steep_ramp_ge_20deg(enemy_he.x, enemy_he.y)
                        )
                    )
                ):
                    raw = (enemy_he.x, enemy_he.y)
                else:
                    raw = invade_pt
            elif can_locate_enemy_he:
                if self.is_in_restricted_zone(team, enemy_he.x, enemy_he.y):
                    raw = _semantic_anchor(self.arena, "resource_pickup", other)
                else:
                    raw = (enemy_he.x, enemy_he.y)
            else:
                raw = _semantic_anchor(self.arena, "resource_pickup", other)
        elif act == TacticalAction.HOLD_TUNNEL_CHOKE:
            raw = _tunnel_guard_target(self.arena, team)
        elif act == TacticalAction.SUPPORT_ALLY:
            if self.config.enable_v11_tactical_actions:
                # Dynamically support whichever alive ally infantry (standard or standard_2) is actively
                # engaging / closer to enemy or central highland rather than hardcoding standard 1.
                own_s = self.robots[f"{team}_sentry"]
                candidates = [
                    self.robots[rid]
                    for rid in (f"{team}_standard", f"{team}_standard_2")
                    if rid in self.robots and self.robots[rid].alive
                ]
                if candidates:
                    def _ally_priority(a: RobotState) -> float:
                        recent_fight = 1.0 if (self.match_time_s - a.last_damaged_time_s) <= 3.0 else 0.0
                        d_center = math.hypot(a.x, a.y - 1.62)
                        d_self = math.hypot(a.x - own_s.x, a.y - own_s.y)
                        return 4.0 * recent_fight - 0.35 * d_center - 0.15 * d_self
                    best_ally = max(candidates, key=_ally_priority)
                    raw = (best_ally.x, best_ally.y)
                    if (
                        team == "blue"
                        and self.config.sentry_block_steep_ramps_ge_20deg
                        and isinstance(self.arena, ArenaMap25D)
                        and self.arena.is_on_steep_ramp_ge_20deg(raw[0], raw[1])
                    ):
                        raw = _snap_to_navigable(self._sentry_no_stairs_no_bumpy_no_steep_arena, raw[0], raw[1])
                else:
                    raw = _semantic_anchor(self.arena, "central_highland", team)
            else:
                ally_std = self.robots[f"{team}_standard"]
                raw = (
                    (ally_std.x, ally_std.y)
                    if ally_std.alive
                    else _semantic_anchor(self.arena, "central_highland", team)
                )
        elif act == TacticalAction.RETREAT_TO_SUPPLY:
            if self.config.enable_v11_tactical_actions:
                # V13 smart nearest-free-heal: evaluate all controlled outpost heal pads (own or captured enemy side)
                # using strictly visible enemies only; require reachable non-tunnel pad inside effective heal zone,
                # otherwise fall back to own Supply.
                own_s = self.robots[f"{team}_sentry"]
                sx, sy = _semantic_anchor(self.arena, "supply", team)
                d_supply = math.hypot(own_s.x - sx, own_s.y - sy)
                raw = (sx, sy)
                if own_s.ammo >= 60:
                    best_op: Optional[Tuple[float, float]] = None
                    best_op_d = d_supply - 1.5
                    nav_a_s = self._nav_arena_for_robot(own_s)
                    for ox, oy in self._available_outpost_heal_sites(team):
                        if self._is_passage_point(ox, oy) or self.is_in_restricted_zone(team, ox, oy):
                            continue
                        if not _arena_is_passable(nav_a_s, ox, oy):
                            continue
                        d_op = math.hypot(own_s.x - ox, own_s.y - oy)
                        if d_op >= best_op_d:
                            continue
                        enemy_near_outpost = any(
                            er.team == other
                            and self._is_enemy_pos_known(team, er)
                            and math.hypot(er.x - ox, er.y - oy) <= 4.5
                            for er in self.robots.values()
                        )
                        if not enemy_near_outpost:
                            best_op = (ox, oy)
                            best_op_d = d_op
                    if best_op is not None:
                        raw = best_op
            else:
                raw = _semantic_anchor(self.arena, "supply", team)
        elif act == TacticalAction.DEFEND_OUTPOST:
            raw = _semantic_anchor(self.arena, "outpost", team)
        else:
            if self.config.enable_v12_preheal_action and isinstance(self.arena, ArenaMap25D):
                # V12.8 P1b: Forward Base-defense sightline anchor in front of own Base facing midfield
                # (prevents hiding in passive dead-corners behind the Base back wall where LOS is blocked).
                raw = (9.05, 3.10) if team == "blue" else (-9.05, 0.15)
            else:
                raw = _semantic_anchor(self.arena, "base", team)

        return self._apply_safety_shield(team, raw[0], raw[1])

    def _parse_action_full(self, action: Any) -> Tuple[int, float, float, Optional[SentryPosture]]:
        """Parse discrete int, V6-V9 hybrid (action_id, dx, dy), or V10 decoupled (goal_id, posture_id, dx, dy)."""
        posture_opt: Optional[SentryPosture] = None
        posture_map = (SentryPosture.MOVE, SentryPosture.ATTACK, SentryPosture.DEFENSE)
        if isinstance(action, dict):
            act_id = int(action["action_id"])
            dx_n = float(action.get("dx_norm", 0.0))
            dy_n = float(action.get("dy_norm", 0.0))
            if "posture_id" in action and action["posture_id"] is not None:
                p_idx = int(action["posture_id"]) % 3
                posture_opt = posture_map[p_idx]
            elif "posture" in action and action["posture"] is not None:
                p_val = action["posture"]
                posture_opt = p_val if isinstance(p_val, SentryPosture) else SentryPosture(str(p_val))
        elif isinstance(action, (tuple, list, np.ndarray)) and len(action) >= 4:
            act_id = int(action[0])
            p_idx = int(action[1]) % 3
            posture_opt = posture_map[p_idx]
            dx_n = float(action[2])
            dy_n = float(action[3])
        elif isinstance(action, (tuple, list, np.ndarray)) and len(action) >= 3:
            act_id = int(action[0])
            dx_n = float(action[1])
            dy_n = float(action[2])
        else:
            return int(action), 0.0, 0.0, None
        dx_n = max(-1.0, min(1.0, dx_n)) if math.isfinite(dx_n) else 0.0
        dy_n = max(-1.0, min(1.0, dy_n)) if math.isfinite(dy_n) else 0.0
        return act_id, dx_n, dy_n, posture_opt

    def _parse_action(self, action: Any) -> Tuple[int, float, float]:
        """Parse discrete int or hybrid (action_id, dx_norm, dy_norm) into action + clipped offset."""
        act_id, dx_n, dy_n, _ = self._parse_action_full(action)
        return act_id, dx_n, dy_n

    def _apply_sentry_action(
        self,
        team: str,
        action: Any,
        offset_norm: Tuple[float, float] = (0.0, 0.0),
        posture_override: Optional[SentryPosture] = None,
    ) -> None:
        sentry = self.robots[f"{team}_sentry"]
        if not sentry.alive:
            return
        if self.config.enable_sentry_respawn and (sentry.weakened or sentry.needs_supply_heal):
            # Onboard safety state machine: a weakened or newly respawned sentry returns to
            # own Supply to clear weakened and heal to sentry_respawn_heal_target_ratio (>=90% in V9)
            # before resuming tactical actions. Uses MOVE en route and DEFENSE while healing in Supply.
            sx, sy = _semantic_anchor(self.arena, "supply", team)
            already_to_supply = math.hypot(sentry.planned_goal_xy[0] - sx, sentry.planned_goal_xy[1] - sy) <= 0.6
            if (
                sentry.body_drive_27 is not None
                and sentry.body_drive_27.passage_committed
                and not already_to_supply
            ):
                sentry.body_drive_27.clear_passage_lock(reason="weakened_takeover")
            if (not sentry.weakened) and math.hypot(sentry.x - sx, sentry.y - sy) <= SUPPLY_HEAL_RADIUS_M:
                self.set_sentry_posture(team, SentryPosture.DEFENSE)
            else:
                self.set_sentry_posture(team, SentryPosture.MOVE)
            self._plan_waypoints(sentry, (sx, sy))
            return
        # V12.9 Onboard empty-ammo reload gate: when 17mm ammo is completely exhausted (ammo <= 0),
        # force immediate return to own Supply/reload pad (prevents standing idle with 0 ammo!).
        if self.config.enable_sentry27_nav_model and sentry.ammo <= 0:
            sx, sy = _semantic_anchor(self.arena, "supply", team)
            already_to_supply = math.hypot(sentry.planned_goal_xy[0] - sx, sentry.planned_goal_xy[1] - sy) <= 0.6
            if (
                sentry.body_drive_27 is not None
                and sentry.body_drive_27.passage_committed
                and not already_to_supply
            ):
                sentry.body_drive_27.clear_passage_lock(reason="empty_ammo_takeover")
            if math.hypot(sentry.x - sx, sentry.y - sy) <= SUPPLY_HEAL_RADIUS_M:
                self.set_sentry_posture(team, SentryPosture.DEFENSE)
            else:
                self.set_sentry_posture(team, SentryPosture.MOVE)
            self._plan_waypoints(sentry, (sx, sy))
            return
        act_id, dx_n, dy_n, parsed_posture = self._parse_action_full(action)
        if offset_norm != (0.0, 0.0):
            dx_n, dy_n = offset_norm
        eff_posture = posture_override if posture_override is not None else parsed_posture
        act = TacticalAction(act_id)
        if eff_posture is not None:
            self.set_sentry_posture(team, eff_posture)
        elif act == TacticalAction.SWITCH_POSTURE_ATTACK:
            self.set_sentry_posture(team, SentryPosture.ATTACK)
        elif act == TacticalAction.SWITCH_POSTURE_DEFENSE:
            self.set_sentry_posture(team, SentryPosture.DEFENSE)
        elif act == TacticalAction.SWITCH_POSTURE_MOVE:
            self.set_sentry_posture(team, SentryPosture.MOVE)

        # V13 `27sentry_ws` passage-commit lock (`execution_passage_id != ""`):
        # Protects mid-tunnel route only (never swallows posture, never locks onto a tunnel endpoint,
        # and automatically yields if waypoints are empty or recovery cooldown is active).
        if (
            self.config.enable_sentry27_nav_model
            and sentry.body_drive_27 is not None
            and sentry.body_drive_27.passage_committed
        ):
            final_wp_in_tunnel = bool(sentry.waypoints and self._is_passage_point(*sentry.waypoints[-1]))
            if (not sentry.waypoints) or final_wp_in_tunnel or sentry.body_drive_27.passage_recovery_cooldown_s > 0.0:
                sentry.body_drive_27.clear_passage_lock(reason="invalid_or_completed_route")
            else:
                # Preserve requested goal for observability while keeping committed passage route intact
                sentry.requested_goal_xy = self._resolve_tactical_target(team, act_id)
                return

        target = self._resolve_tactical_target(team, act_id)
        if abs(dx_n) > 1e-6 or abs(dy_n) > 1e-6:
            sign = 1.0 if team == "blue" else -1.0
            # V11.4 Anti-rear-corner camping clamp on CONTEST_CENTRAL_BUFF:
            # Prevents saturated (+0.98, +0.99) offset from drifting off the real Central Highland
            # contest zone into the passive rear corner (3.62, 3.90) right beside own Outpost,
            # while keeping full forward/lateral mobility across the front edge of Central Highland.
            eff_dx_n, eff_dy_n = dx_n, dy_n
            if self.config.enable_v11_tactical_actions and act == TacticalAction.CONTEST_CENTRAL_BUFF:
                eff_dx_n = min(eff_dx_n, 0.25)
                eff_dy_n = min(eff_dy_n, 0.35)
            max_m = max(0.0, float(self.config.semantic_offset_max_m))
            if self.config.enable_v11_tactical_actions and act in (
                TacticalAction.HOLD_TUNNEL_CHOKE,
                TacticalAction.DEFEND_OUTPOST,
                TacticalAction.RETREAT_TO_SUPPLY,
            ):
                # V12.7: Prevent saturated (+1,+1) offsets on Tunnel/Outpost/Supply from drifting to Bumpy Road edge
                max_m = min(max_m, 1.00)
            if self.config.enable_v12_preheal_action and act == TacticalAction.DEFEND_BASE:
                # V12.8 P1b: Keep Base defense offsets tight in front of Base (never drift behind Base wall)
                max_m = min(max_m, 1.15)
            if self.config.enable_v11_tactical_actions and act == TacticalAction.HARASS_ENEMY_MINER:
                other_team = "red" if team == "blue" else "blue"
                ehe = self.robots.get(f"{other_team}_hero_engineer")
                if (
                    ehe is not None
                    and self._is_enemy_pos_known(team, ehe)
                    and self._is_enemy_detail_known(team, ehe)
                    and self.can_heavy_lob_enemy_base(ehe)
                ):
                    max_m = min(max_m, 0.80)
                else:
                    # V12.5: Tighten late-game coordinated base-push offset so Sentry stays on the legal
                    # enemy-base flat flank with clean LOS (cannot drift 2.5m back behind allies or onto Ladder Highland).
                    ally_infs_o = [
                        self.robots[rk]
                        for rk in (f"{team}_standard", f"{team}_standard_2")
                        if rk in self.robots and self.robots[rk].alive
                    ]
                    enemy_outpost_dead_o = self.is_enemy_outpost_neutralized(team)
                    ally_deep_o = any((sign * a_r.x) < -3.5 for a_r in ally_infs_o)
                    if (
                        (bool(self.base_armor_open.get(other_team, False)) and not self._is_base_shielded(other_team))
                        or (enemy_outpost_dead_o and ally_deep_o and self.match_time_s >= 150.0)
                    ):
                        max_m = min(max_m, 0.70)
                    elif self.config.enable_v13_1_opening_presets:
                        ctx_o = self._effective_semantic_context(team)
                        if ctx_o is not None and ctx_o.get("tactic") == "push" and ctx_o.get("priority") in ("base", "outpost"):
                            # V13.1: Keep blitz_base deep in enemy rear & rush_outpost inside 5-6.3m firing pocket
                            max_m = min(max_m, 0.60)
            snap_arena = self._nav_arena_for_robot(sentry)
            base_z = _arena_elevation(self.arena, target[0], target[1])
            chosen_target = target
            # V11.3 elevation-consistent offset clamping + V13 non-tunnel final-endpoint guard:
            # shrink offset if it would fall off a cliff or land inside a tunnel passage.
            scales = (1.0, 0.65, 0.35, 0.0) if (self.config.enable_v11_tactical_actions and (base_z >= 0.22 or self.config.enable_sentry27_nav_model)) else (1.0,)
            for sc in scales:
                if sc <= 0.0:
                    chosen_target = target
                    break
                cand_x = target[0] + sign * eff_dx_n * max_m * sc
                cand_y = target[1] + sign * eff_dy_n * max_m * sc
                if self.config.enable_v12_preheal_action and act == TacticalAction.DEFEND_BASE:
                    # V12.8 P1b: Hard-forbid DEFEND_BASE from drifting behind the Base back corner (|x| > 10.2)
                    if sign * cand_x > 10.20:
                        cand_x = sign * 10.20
                snapped = _snap_to_navigable(snap_arena, cand_x, cand_y)
                cand_safe = self._apply_safety_shield(team, snapped[0], snapped[1])
                if (
                    team == "blue"
                    and self.config.sentry_block_steep_ramps_ge_20deg
                    and isinstance(self.arena, ArenaMap25D)
                    and self.arena.is_on_steep_ramp_ge_20deg(cand_safe[0], cand_safe[1])
                ):
                    cand_safe = _snap_to_navigable(snap_arena, cand_safe[0], cand_safe[1])
                    if self.is_in_restricted_zone(team, cand_safe[0], cand_safe[1]) or self.arena.is_on_steep_ramp_ge_20deg(
                        cand_safe[0], cand_safe[1]
                    ):
                        cand_safe = target
                if self.config.enable_sentry27_nav_model and self._is_passage_point(cand_safe[0], cand_safe[1]):
                    continue
                if self.config.enable_sentry27_nav_model and act == TacticalAction.RETREAT_TO_SUPPLY and math.hypot(cand_safe[0] - target[0], cand_safe[1] - target[1]) > SUPPLY_HEAL_RADIUS_M - 0.15:
                    continue
                if (not self.config.enable_v11_tactical_actions) or base_z < 0.22:
                    chosen_target = cand_safe
                    break
                cand_z = _arena_elevation(self.arena, cand_safe[0], cand_safe[1])
                if abs(cand_z - base_z) <= 0.14:
                    chosen_target = cand_safe
                    break
            target = chosen_target
        if self.config.enable_sentry27_nav_model:
            fallback_anchor = _semantic_anchor(self.arena, "supply", team) if act == TacticalAction.RETREAT_TO_SUPPLY else self._safe_central_point(team)
            target = self._ensure_non_tunnel_final_target(team, target, fallback_anchor, self._nav_arena_for_robot(sentry))
        self._plan_waypoints(self.robots[f"{team}_sentry"], target)

    def _is_out_of_combat(self, robot: RobotState) -> bool:
        """RMUC 2027 Table 2-1 (p.16): Out-of-combat = >= 6.0s since BOTH last damage taken and last shot fired."""
        last_combat_t = max(float(robot.last_damaged_time_s), float(robot.last_fired_time_s))
        return (self.match_time_s - last_combat_t) >= 6.0

    @staticmethod
    def _extract_preheal_request(action: Any) -> bool:
        """Extract V12 autonomous remote-heal request flag from 5-tuple or dict action."""
        if isinstance(action, dict):
            return bool(action.get("request_remote_heal", False))
        if isinstance(action, (tuple, list, np.ndarray)) and len(action) >= 5:
            val = float(action[4])
            return math.isfinite(val) and (val > 0.5)
        return False

    def _v12_remote_heal_gold_reserve(self, team: str) -> float:
        """V12.7 Tier-A dynamic gold reserve: 300G normally, 500G when own Heavy needs 42mm ammo/unlock."""
        own_he = self.robots.get(f"{team}_hero_engineer")
        heavy_needs_42_gold = (
            own_he is not None
            and (
                (own_he.phase == HeroEngineerPhase.MINING and own_he.assembly_level >= 2)
                or (own_he.launcher_unlocked and own_he.ammo < 15)
            )
        )
        return 500.0 if heavy_needs_42_gold else 300.0

    def _try_sentry_v12_preheal(self, team: str, requested: bool) -> bool:
        """Simulated onboard电控/裁判系统 gate for V12 single-model autonomous Pre-Heal (0x0120) request.

        The RL model outputs a pure tactical intent `request_remote_heal`; the execution layer enforces
        official RMUC 2027 §5.3.1 legality + V12.7 Tier-A economy protection (alive, not weakened, not
        returning to free supply / defending base, ammo >= 80, HP < 75%, strict 6s OOC, 45s cooldown,
        no heal already in flight, and dynamic 300G/500G gold reserve protecting Heavy 42mm ammo).
        """
        if not requested or not self.config.enable_v12_preheal_action or not self.config.enable_gold_economy:
            return False
        sentry = self.robots[f"{team}_sentry"]
        if (
            not sentry.alive
            or sentry.weakened
            or sentry.needs_supply_heal
            or sentry.pending_remote_heal_eta_s >= 0.0
            or not self._is_out_of_combat(sentry)
        ):
            return False
        if self._is_in_free_heal_zone(sentry):
            return False
        last_act = self._last_ego_action if team == "blue" else self._last_opp_action
        # V12.7 Tier-A economy-protective remote-heal gate:
        # 1) Never waste Gold when already heading home / defending base, or when ammo < 80 (about to reload at free Supply)
        # 2) Never waste Gold when already healthy (HP >= 75%)
        # 3) Enforce 45s cooldown between remote-heal orders
        # 4) Dynamic team gold reserve: 300G normally, 500G when own Heavy is L2/L3 preparing or needing 42mm ammo!
        if last_act in (int(TacticalAction.RETREAT_TO_SUPPLY), int(TacticalAction.DEFEND_BASE)):
            return False
        if sentry.ammo < 80:
            return False
        if (sentry.hp / max(1.0, sentry.max_hp)) >= 0.75:
            return False
        if (self.match_time_s - float(sentry.last_remote_heal_order_t)) < 45.0:
            return False
        cost = self.remote_heal_cost()
        reserve_gold = self._v12_remote_heal_gold_reserve(team)
        if self.team_gold.get(team, 0.0) < cost + reserve_gold:
            return False
        if self.try_remote_heal(sentry):
            sentry.last_remote_heal_order_t = self.match_time_s
            if team == "blue":
                self._step_ego_preheal_ordered_cost += cost
                self._episode_ego_preheal_orders += 1
                min_en_d = min(
                    (
                        math.hypot(er.x - sentry.x, er.y - sentry.y)
                        for er in self.robots.values()
                        if er.team == "red" and er.alive
                    ),
                    default=99.0,
                )
                hp_frac = sentry.hp / max(1.0, sentry.max_hp)
                if sentry.x <= 3.5 and (hp_frac < 0.85 or min_en_d <= 13.0):
                    self._step_ego_preheal_ordered_imminent = True
                elif sentry.x > 5.0 and hp_frac >= 0.90 and min_en_d > 13.0:
                    self._step_ego_preheal_ordered_wasted_spot = True
            return True
        return False

    def _get_opponent_state_view(self) -> Dict[str, Any]:
        """Structured state dictionary passed to opponent policies (lazy `enemy_obs`)."""
        env_ref = self

        class _LazyOpponentStateView(dict):
            def __getitem__(self, key: str) -> Any:
                if key == "enemy_obs" and super().__getitem__(key) is None:
                    val = env_ref.get_enemy_observation()
                    super().__setitem__(key, val)
                    return val
                if key == "enemy_obs_v10" and super().__getitem__(key) is None:
                    val = env_ref.get_enemy_observation_v10()
                    super().__setitem__(key, val)
                    return val
                if key == "enemy_obs_v11" and super().__getitem__(key) is None:
                    val = env_ref.get_enemy_observation_v11()
                    super().__setitem__(key, val)
                    return val
                if key == "enemy_obs_v12" and super().__getitem__(key) is None:
                    val = env_ref.get_enemy_observation_v12()
                    super().__setitem__(key, val)
                    return val
                return super().__getitem__(key)

            def get(self, key: str, default: Any = None) -> Any:
                if key in ("enemy_obs", "enemy_obs_v10", "enemy_obs_v11", "enemy_obs_v12"):
                    return self[key]
                return super().get(key, default)

        return _LazyOpponentStateView(
            {
                "match_time_s": self.match_time_s,
                "arena": self.arena,
                "robots": self.robots,
                "central_buff_owner": self.central_buff_owner,
                "red_outpost_hp": self.red_outpost_hp,
                "blue_outpost_hp": self.blue_outpost_hp,
                "red_base_hp": self.red_base_hp,
                "blue_base_hp": self.blue_base_hp,
                "blue_control_score": self.blue_control_score,
                "red_control_score": self.red_control_score,
                "position_owner": self.position_owner,
                "enemy_obs": None,
                "enemy_obs_v10": None,
                "enemy_obs_v11": None,
                "enemy_obs_v12": None,
            }
        )

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one 2 Hz high-level RL step (up to 12-13 physics substeps at 25 Hz)."""
        if self.done:
            return self._build_observation(), 0.0, True, False, {
                "match_time_s": self.match_time_s,
                "interrupt": EventInterrupt.NONE.value,
                "substeps_executed": 0,
                "restricted_zone_violations": self.restricted_zone_violations,
            }

        ego_act_id, ego_dx, ego_dy, ego_posture = self._parse_action_full(action)
        ego_preheal_req = self._extract_preheal_request(action)
        # V12.7 Track A->B->A goal thrashing within 2.5s (penalizes jitter, NOT genuine one-way A->B switches)
        ego_goal_thrashed = False
        if self.config.enable_v11_tactical_reward and self._ego_goal_history:
            prev_t, prev_g = self._ego_goal_history[-1]
            if ego_act_id != prev_g:
                # Check if we just bounced back to a goal seen within the last 2.5s
                for ht, hg in reversed(self._ego_goal_history[:-1]):
                    if (self.match_time_s - ht) > 2.5:
                        break
                    if hg == ego_act_id:
                        ego_goal_thrashed = True
                        break
        self._ego_goal_history.append((float(self.match_time_s), int(ego_act_id)))
        if len(self._ego_goal_history) > 10:
            self._ego_goal_history = self._ego_goal_history[-10:]
        self._last_ego_action = ego_act_id
        self._last_ego_offset = (ego_dx, ego_dy)
        self._last_ego_posture = ego_posture
        opp_preheal_req = False
        opp_has_preheal_head = False
        if self.opponent_policy is not None:
            opp_raw = self.opponent_policy(self._get_opponent_state_view())
            opp_act_id, opp_dx, opp_dy, opp_posture = self._parse_action_full(opp_raw)
            opp_has_preheal_head = (
                (isinstance(opp_raw, dict) and "request_remote_heal" in opp_raw)
                or (isinstance(opp_raw, (tuple, list, np.ndarray)) and len(opp_raw) >= 5)
            )
            opp_preheal_req = self._extract_preheal_request(opp_raw)
            self._last_opp_action = opp_act_id
            self._last_opp_offset = (opp_dx, opp_dy)
            self._last_opp_posture = opp_posture
        else:
            self._last_opp_action = int(TacticalAction.CONTEST_CENTRAL_BUFF)
            self._last_opp_offset = (0.0, 0.0)
            self._last_opp_posture = None
        self._team_has_preheal_head["blue"] = bool(self.config.enable_v12_preheal_action)
        self._team_has_preheal_head["red"] = bool(self.config.enable_v12_preheal_action and opp_has_preheal_head)

        # Apply high-level actions & plan waypoints at 2 Hz decision boundary
        self._apply_sentry_action("blue", self._last_ego_action, self._last_ego_offset, posture_override=self._last_ego_posture)
        self._apply_sentry_action("red", self._last_opp_action, self._last_opp_offset, posture_override=self._last_opp_posture)

        # Plan non-sentry robot waypoints at 2 Hz
        for team in ("blue", "red"):
            he = self.robots[f"{team}_hero_engineer"]
            if he.alive:
                if he.weakened or he.needs_supply_heal:
                    self._plan_waypoints(he, _semantic_anchor(self.arena, "supply", team))
                elif he.phase == HeroEngineerPhase.MINING:
                    if self.config.heavy_single_trip_assembly:
                        if he.mining_shuttle_leg == "pickup":
                            self._plan_waypoints(he, _resource_station_point(self.arena, team))
                        else:
                            self._plan_waypoints(he, _assembly_core_point(self.arena, team))
                    elif he.mining_shuttle_leg == "pickup":
                        self._plan_waypoints(he, _semantic_anchor(self.arena, "resource_pickup", team))
                    else:
                        self._plan_waypoints(he, _semantic_anchor(self.arena, "supply", team))
                elif he.phase == HeroEngineerPhase.MOUNTING_BARREL:
                    self._plan_waypoints(he, _semantic_anchor(self.arena, "workbench", team))
                else:
                    self._plan_waypoints(he, self._heavy_combat_target(team))
            # P1a (V12.8): Alternate Infantry 1/2 planning order per tick to eliminate systematic slot-1/slot-2 bias
            # while preserving mutual anti-crowding reads.
            slot_order = (1, 2) if (int(round(self.match_time_s * 2.0)) % 2 == 0) else (2, 1)
            for slot in slot_order:
                rob_s = self.robots.get(f"{team}_standard" if slot == 1 else f"{team}_standard_2")
                if rob_s is None or not rob_s.alive:
                    continue
                if rob_s.weakened or rob_s.needs_supply_heal:
                    self._plan_waypoints(rob_s, _semantic_anchor(self.arena, "supply", team))
                elif (
                    slot == 2
                    and (not self.config.enable_utility_npc_ai)
                    and self.is_opening_rune_active(team)
                ):
                    self._plan_waypoints(rob_s, self._opening_rune_point(team))
                else:
                    self._plan_waypoints(rob_s, self._infantry_tactical_target(team, slot=slot))

        # Exact average 2 Hz stepping with 25 Hz physics (12 / 13 substeps alternating)
        exact_substeps = self.config.decision_dt / self.config.physics_dt + self._substep_residual
        n_substeps = max(1, int(math.floor(exact_substeps + 1e-9)))
        self._substep_residual = exact_substeps - n_substeps

        ego = self.robots["blue_sentry"]
        enemy_sentry = self.robots["red_sentry"]
        start_ego_hp = ego.hp
        start_ego_xy = (ego.x, ego.y)
        start_enemy_sentry_hp = enemy_sentry.hp
        start_enemy_alive = {
            rid for rid, r in self.robots.items() if r.team == "red" and r.alive
        }
        start_blue_he_phase = self.robots["blue_hero_engineer"].phase
        start_red_he_phase = self.robots["red_hero_engineer"].phase
        start_red_hp_sum = sum(r.hp for r in self.robots.values() if r.team == "red")
        start_blue_hp_sum = sum(r.hp for r in self.robots.values() if r.team == "blue")
        start_blue_ctrl = self.blue_control_score
        start_red_ctrl = self.red_control_score
        start_blue_mining = self.blue_mining_score
        start_red_mining = self.red_mining_score
        start_blue_outpost = self.blue_outpost_hp
        start_red_outpost = self.red_outpost_hp
        start_blue_base = self.blue_base_hp
        start_red_base = self.red_base_hp
        start_blue_open = self.base_armor_open["blue"]
        start_red_open = self.base_armor_open["red"]
        start_blue_gold_earned = self.team_gold_earned["blue"]
        start_red_gold_earned = self.team_gold_earned["red"]

        interrupt = EventInterrupt.NONE
        substeps_executed = 0
        self._step_supply_camp_penalty = 0.0
        self._step_ego_terrain_buff_reward = 0.0
        self._step_ego_buffed_dmg = 0.0
        self._step_ego_sentry_deaths = 0
        self._step_enemy_sentry_deaths = 0
        self._step_ego_direct_dmg = 0.0
        self._step_ego_direct_kills = 0
        self._step_ego_attack_posture_dmg = 0.0
        self._step_ego_def_turtle_s = 0.0
        self._step_ego_lob_heavy_dmg = 0.0
        self._step_ego_lob_heavy_kills = 0
        self._step_ego_long_range_miss_pen = 0.0
        self._step_ego_tunnel_pingpong_pen = 0.0
        self._step_ego_preheal_ordered_cost = 0.0
        self._step_ego_preheal_ordered_imminent = False
        self._step_ego_preheal_ordered_wasted_spot = False
        self._step_ego_preheal_landed = False
        self._step_ego_preheal_actual_hp = 0.0
        self._step_ego_preheal_clutch_hp = 0.0
        self._step_outpost_dmg_to_enemy = {"blue": 0.0, "red": 0.0}
        if self.config.enable_v12_preheal_action:
            self._try_sentry_v12_preheal("blue", ego_preheal_req)
            if self._team_has_preheal_head["red"]:
                self._try_sentry_v12_preheal("red", opp_preheal_req)

        for _ in range(n_substeps):
            self._physics_substep(self.config.physics_dt)
            substeps_executed += 1

            cur_blue_phase = self.robots["blue_hero_engineer"].phase
            cur_red_phase = self.robots["red_hero_engineer"].phase
            if cur_blue_phase != start_blue_he_phase or cur_red_phase != start_red_he_phase:
                interrupt = EventInterrupt.PHASE_CHANGE
                break

            if (start_ego_hp - ego.hp) >= self.config.significant_damage_threshold:
                interrupt = EventInterrupt.SIGNIFICANT_DAMAGE
                break

            cur_enemy_alive = {
                rid for rid, r in self.robots.items() if r.team == "red" and r.alive
            }
            if len(cur_enemy_alive) < len(start_enemy_alive):
                interrupt = EventInterrupt.TARGET_KILLED
                break

            cur_spotted = self._currently_spotted_enemies("blue")
            if cur_spotted - self._last_spotted_enemies:
                self._last_spotted_enemies = cur_spotted
                interrupt = EventInterrupt.TARGET_SPOTTED
                break
            self._last_spotted_enemies = cur_spotted

            if self._check_terminated():
                break

        terminated = self._check_terminated()
        truncated = (not terminated) and (self.match_time_s >= self.config.match_duration_s)
        self.done = terminated or truncated

        # Shaped tactical reward
        end_red_hp_sum = sum(r.hp for r in self.robots.values() if r.team == "red")
        end_blue_hp_sum = sum(r.hp for r in self.robots.values() if r.team == "blue")
        dmg_dealt = max(0.0, start_red_hp_sum - end_red_hp_sum)
        dmg_taken = max(0.0, start_blue_hp_sum - end_blue_hp_sum)
        ctrl_delta = (self.blue_control_score - start_blue_ctrl) - (
            self.red_control_score - start_red_ctrl
        )
        mining_delta = (self.blue_mining_score - start_blue_mining) - (
            self.red_mining_score - start_red_mining
        )

        if self.config.v9_win_reward_shaping:
            # Direct Sentry duel shaping + symmetric team HP (zero free-drift from respawning NPCs)
            ego_dmg_taken = max(0.0, start_ego_hp - ego.hp)
            enemy_sentry_dmg = max(0.0, start_enemy_sentry_hp - enemy_sentry.hp)
            if self.config.enable_v11_tactical_reward:
                # V11.1 situational-awareness, survival-balanced, opening-aggression reward:
                # 1) Removes Attack-posture damage bribe (no artificial lock into +25% vuln all match).
                # 2) Nonlinear low-HP damage penalty & gated low-HP trading reward so reckless
                #    suicide trading at <36% HP never out-pays disengaging to free heal.
                # 3) Dense retreat-progress & posture shaping + closed-loop recovery (+2.0) +
                #    opening (<22s) tunnel-buffed below-central invasion bonus.
                hp_frac_start = start_ego_hp / max(1.0, ego.max_hp)
                hp_frac_end = ego.hp / max(1.0, ego.max_hp)
                low_hp_risk = max(0.0, (0.45 - hp_frac_start) / 0.45)
                dmg_taken_coef = 0.010 + 0.022 * low_hp_risk
                self._v11_recent_ego_dmg_taken = 0.65 * self._v11_recent_ego_dmg_taken + ego_dmg_taken

                local_enemies_7m = sum(
                    1
                    for er in self.robots.values()
                    if er.team == "red" and er.alive and math.hypot(er.x - ego.x, er.y - ego.y) <= 7.0
                )
                local_allies_7m = sum(
                    1
                    for ar in self.robots.values()
                    if ar.team == "blue" and ar.alive and ar.robot_id != "blue_sentry" and math.hypot(ar.x - ego.x, ar.y - ego.y) <= 7.0
                )
                outnumbering = (local_allies_7m + 1) > local_enemies_7m
                dmg_dealt_coef = 0.018 if (hp_frac_start >= 0.36 or outnumbering) else 0.005

                reward = (
                    dmg_dealt_coef * self._step_ego_direct_dmg
                    + 0.025 * self._step_ego_lob_heavy_dmg
                    + 3.0 * self._step_ego_lob_heavy_kills
                    + 2.5 * self._step_ego_direct_kills
                    + 0.012 * enemy_sentry_dmg
                    - dmg_taken_coef * ego_dmg_taken
                    - self._step_ego_long_range_miss_pen
                    - self._step_ego_tunnel_pingpong_pen
                    + 0.006 * dmg_dealt
                    - 0.004 * dmg_taken
                    + 0.14 * ctrl_delta
                    + 0.12 * mining_delta
                    - self._step_supply_camp_penalty
                    - 0.012 * self._step_ego_def_turtle_s
                )
                if ego.alive:
                    step_elapsed_s = substeps_executed * self.config.physics_dt
                    if self._outpost_last_dmg_t_by_owner.get("blue", -1e9) > self._blue_outpost_last_dmg_t:
                        self._blue_outpost_last_dmg_t = self._outpost_last_dmg_t_by_owner["blue"]
                    blue_owns_alive_outpost = any(
                        self.is_outpost_alive_for_owner(side_o, "blue") for side_o in ("blue", "red")
                    )
                    blue_outpost_under_attack = (
                        blue_owns_alive_outpost
                        and (self.match_time_s - self._outpost_last_dmg_t_by_owner.get("blue", -1e9)) <= 4.0
                    )
                    sx, sy = _semantic_anchor(self.arena, "supply", "blue")
                    ox, oy = _semantic_anchor(self.arena, "outpost", "blue")
                    bx_own, by_own = _semantic_anchor(self.arena, "base", "blue")
                    enemy_near_own_base = any(
                        er.alive and er.team == "red" and math.hypot(er.x - bx_own, er.y - by_own) <= 8.5
                        for er in self.robots.values()
                    )
                    under_fire = (self.match_time_s - ego.last_damaged_time_s) <= 1.5
                    in_supply_heal_zone = math.hypot(ego.x - sx, ego.y - sy) <= 2.6

                    # V12.2 Unconditional Anti-Full-HP-Retreat & Anti-Home/Supply-Camping:
                    # Strictly forbid healthy (>=65% HP, >=80 ammo, non-weakened) sentry from retreating to
                    # Supply or sitting behind x > 5.0 when own base is not under direct attack.
                    if (
                        hp_frac_end >= 0.65
                        and ego.ammo >= 80
                        and (not ego.weakened)
                        and (not ego.needs_supply_heal)
                    ):
                        if ego_act_id == int(TacticalAction.RETREAT_TO_SUPPLY):
                            reward -= 0.25
                        in_dead_rear_corner = (ego.x > 9.5 and self._step_ego_direct_dmg <= 0.0)
                        if (
                            (ego.x > 5.0 and (not enemy_near_own_base)) or in_dead_rear_corner
                        ) and self.match_time_s >= 8.0:
                            self._v12_home_camp_s += step_elapsed_s
                            if self._v12_home_camp_s > 4.0:
                                reward -= 0.20
                        else:
                            self._v12_home_camp_s = 0.0
                    else:
                        self._v12_home_camp_s = 0.0

                    # V12.9 Universal Anti-Idle Penalty: anywhere outside Supply and outside active
                    # Central Highland contesting, penalize standing motionless (<0.30m) with 0 damage
                    # for > 6.0s regardless of HP/ammo (eliminates 24s tunnel-choke & empty-ammo stalls).
                    if self.config.enable_sentry27_nav_model and (not ego.weakened) and (not ego.needs_supply_heal):
                        in_central_zone = (-3.8 <= ego.x <= 3.8 and -2.5 <= ego.y <= 3.6)
                        central_secure_idle = (
                            self.config.enable_v13_active_push_reward
                            and in_central_zone
                            and self.central_buff_owner == 1
                            and (not blue_outpost_under_attack)
                            and (not enemy_near_own_base)
                            and hp_frac_end >= 0.60
                            and ego.ammo >= 80
                        )
                        if ego.universal_idle_anchor_xy is None:
                            ego.universal_idle_anchor_xy = (ego.x, ego.y)
                        moved_idle = math.hypot(
                            ego.x - ego.universal_idle_anchor_xy[0],
                            ego.y - ego.universal_idle_anchor_xy[1],
                        ) > 0.30
                        if (
                            moved_idle
                            or self._step_ego_direct_dmg > 0.0
                            or in_supply_heal_zone
                            or (in_central_zone and not central_secure_idle)
                            or self.match_time_s < 8.0
                        ):
                            ego.universal_idle_anchor_xy = (ego.x, ego.y)
                            ego.universal_idle_s = 0.0
                        else:
                            ego.universal_idle_s += step_elapsed_s
                            idle_lim = 12.0 if central_secure_idle else 6.0
                            if ego.universal_idle_s > idle_lim:
                                reward -= 0.08 if central_secure_idle else 0.22

                    # V12.2 Anti-Permanent-DEFENSE-Turtle:
                    # Penalize sitting in DEFENSE posture (1/3 cooling!) when healthy (>=55% HP), not under
                    # fire, and not healing in Supply; DEFENSE remains rewarded when low-HP or focused.
                    if (
                        ego.posture == SentryPosture.DEFENSE
                        and hp_frac_end >= 0.55
                        and (not under_fire)
                        and (not in_supply_heal_zone)
                    ):
                        reward -= 0.08

                    # V12.2 Own-Outpost Defense Incentive:
                    # When our Outpost is actively taking fire, reward moving to intercept and damaging/killing
                    # attackers rather than sitting far away with zero output.
                    if blue_outpost_under_attack and hp_frac_end >= 0.45 and (not ego.weakened):
                        prev_od = math.hypot(start_ego_xy[0] - ox, start_ego_xy[1] - oy)
                        cur_od = math.hypot(ego.x - ox, ego.y - oy)
                        if cur_od <= 7.5:
                            reward += 0.025 * self._step_ego_direct_dmg + 2.5 * self._step_ego_direct_kills
                        else:
                            reward += 0.08 * max(-1.0, min(2.0, prev_od - cur_od))
                            if self._step_ego_direct_dmg <= 0.0:
                                reward -= 0.08

                    # V11.2 Anti-idle: prevent full-HP (>=70%) well-supplied (>=60 ammo) sentry from
                    # camping passively in own backline (x > 3.5) with no nearby threats and 0 damage.
                    if (
                        hp_frac_end >= 0.70
                        and ego.ammo >= 60
                        and ego.x > 3.5
                        and local_enemies_7m == 0
                        and self._step_ego_direct_dmg <= 0.0
                    ):
                        self._v11_backline_idle_s += step_elapsed_s
                        if self._v11_backline_idle_s > 6.0:
                            reward -= 0.07
                    else:
                        self._v11_backline_idle_s = 0.0

                    # V13.1/V13.2 calibrated healthy combat-engagement desire (Plan A):
                    # Maintain active skirmishing & finishing wounded targets when healthy (>=50% HP),
                    # reward mid-game Outpost shield breaking, and tighten low-HP ATTACK risk below 40% HP.
                    if (
                        self.config.enable_v13_1_combat_aggression
                        and hp_frac_end >= 0.45
                        and ego.ammo >= 60
                        and (not ego.weakened)
                        and (not ego.needs_supply_heal)
                    ):
                        if self._step_ego_direct_dmg > 0.0:
                            reward += 0.011 * self._step_ego_direct_dmg
                            if ego.posture == SentryPosture.ATTACK and hp_frac_end >= 0.55:
                                reward += 0.03
                        if self._step_ego_direct_kills > 0:
                            reward += 1.2 * self._step_ego_direct_kills
                        if self.config.enable_v13_2_midgame_outpost and self.match_time_s > 45.0:
                            ego_op_dmg_mid = self._step_outpost_dmg_to_enemy.get("blue", 0.0)
                            if ego_op_dmg_mid > 0.0:
                                reward += 0.008 * ego_op_dmg_mid
                        if (
                            hp_frac_end >= 0.65
                            and ego.ammo >= 80
                            and ego.x > 2.5
                            and local_enemies_7m == 0
                            and self._step_ego_direct_dmg <= 0.0
                            and (not blue_outpost_under_attack)
                            and (not enemy_near_own_base)
                            and self._v11_backline_idle_s > 4.5
                        ):
                            reward -= 0.05

                    # V11.4 Advantage Forward-Push & Anti-Rear-Camping Shaping:
                    # Break the passive "own-outpost-corner turret" optimum when our team holds a clear
                    # advantage (man-advantage, enemy outpost destroyed, or enemy sentry dead) and ego is healthy.
                    blue_alive_cnt = sum(1 for r in self.robots.values() if r.team == "blue" and r.alive)
                    red_alive_cnt = sum(1 for r in self.robots.values() if r.team == "red" and r.alive)
                    red_sentry_dead = not bool(self.robots["red_sentry"].alive)
                    has_team_adv = (
                        (blue_alive_cnt > red_alive_cnt)
                        or self.is_enemy_outpost_neutralized("blue")
                        or red_sentry_dead
                    )
                    if has_team_adv and hp_frac_end >= 0.58 and ego.ammo >= 50:
                        if ego.x > 2.8:
                            self._v11_rear_camp_s += step_elapsed_s
                            if self._v11_rear_camp_s > 5.0:
                                reward -= 0.08
                        else:
                            self._v11_rear_camp_s = 0.0
                            if ego.x <= -1.5:
                                reward += 0.07 + 0.008 * self._step_ego_direct_dmg
                            elif ego.x <= 0.5:
                                reward += 0.04 + 0.004 * self._step_ego_direct_dmg
                            # Extra incentive to press enemy half while enemy outpost is down & awaiting capture
                            if (
                                ego.x <= -1.0
                                and self.red_outpost_hp <= 0.0
                                and self.position_owner.get("red_outpost_pos") != "blue"
                            ):
                                reward += 0.06
                    else:
                        self._v11_rear_camp_s = 0.0
                    # V13 independent active-push shaping: when enemy is decimated (<=1 alive) or ally infantry
                    # are pushing deep into enemy half after enemy outpost neutralization, reward healthy sentry joining push
                    if (
                        self.config.enable_v13_active_push_reward
                        and self.is_enemy_outpost_neutralized("blue")
                        and hp_frac_end >= 0.55
                        and ego.ammo >= 80
                    ):
                        ally_inf_deep = any(
                            self.robots[rk].alive and self.robots[rk].x < -3.5
                            for rk in ("blue_standard", "blue_standard_2")
                            if rk in self.robots
                        )
                        if red_alive_cnt <= 1 or ally_inf_deep:
                            if ego.x <= -5.0:
                                reward += 0.14
                            elif ego.x <= -2.0:
                                reward += 0.08
                            elif ego.x > 1.5 and self._step_ego_direct_dmg <= 0.0:
                                reward -= 0.08
                    # Compute nearest safe free-heal point (own outpost if alive/shielded/buff-on & ammo>=60 else supply)
                    outpost_ok = (
                        self.blue_outpost_hp > 0.0
                        and self._is_base_shielded("blue")
                        and self.team_outpost_buff_disabled_s.get("blue", 0.0) <= 0.0
                        and ego.ammo >= 60
                    )
                    hx, hy = (
                        (ox, oy)
                        if (outpost_ok and math.hypot(ego.x - ox, ego.y - oy) + 1.5 < math.hypot(ego.x - sx, ego.y - sy))
                        else (sx, sy)
                    )
                    prev_hdist = math.hypot(start_ego_xy[0] - hx, start_ego_xy[1] - hy)
                    cur_hdist = math.hypot(ego.x - hx, ego.y - hy)

                    # Strong dense survival & retreat gradient when HP < 36% (widened to <40% under V13.1/V13.2 Plan A)
                    has_pending_heal = ego.pending_remote_heal_eta_s >= 0.0
                    low_hp_thresh = 0.40 if self.config.enable_v13_1_combat_aggression else 0.36
                    if hp_frac_end < low_hp_thresh:
                        if ego.posture == SentryPosture.ATTACK and (
                            under_fire or local_enemies_7m >= 1 or (self.config.enable_v13_1_combat_aggression and hp_frac_end < 0.30)
                        ):
                            reward -= 0.26 if self.config.enable_v13_1_combat_aggression else 0.18
                        elif ego.posture == SentryPosture.DEFENSE and under_fire:
                            reward += 0.10 if self.config.enable_v13_1_combat_aggression else 0.06
                        elif (
                            self.config.enable_v13_1_combat_aggression
                            and ego.posture == SentryPosture.MOVE
                            and (under_fire or ego_act_id == int(TacticalAction.RETREAT_TO_SUPPLY))
                        ):
                            reward += 0.06
                        if ego_act_id == int(TacticalAction.RETREAT_TO_SUPPLY):
                            if ego.posture in (SentryPosture.MOVE, SentryPosture.DEFENSE):
                                reward += 0.12
                            reward += 0.14 * max(-1.0, min(2.5, prev_hdist - cur_hdist))
                        elif cur_hdist > 3.0 and (not has_pending_heal):
                            # V12.5: Penalize lingering at critically low HP (<28%) without retreating or pending heal,
                            # even if enemies momentarily step >7m away (prevents camping frontline at 20 HP until killed).
                            if hp_frac_end < 0.28:
                                reward -= 0.22 if (under_fire or local_enemies_7m >= 1) else 0.16
                            elif under_fire or local_enemies_7m >= 1:
                                reward -= 0.08

                    # Closed-loop survival recovery: dipped <35% HP -> survived & healed back >=75% HP
                    if hp_frac_end < 0.35:
                        self._v11_low_hp_flagged = True
                    elif (
                        self._v11_low_hp_flagged
                        and hp_frac_end >= 0.75
                        and self.match_time_s >= self._v11_recovery_cd_until_s
                    ):
                        reward += 2.2
                        self._v11_low_hp_flagged = False
                        self._v11_recovery_cd_until_s = self.match_time_s + 45.0

                    # Opening high-tempo shaping:
                    # Under V13.1 `enable_v13_1_opening_presets`, condition opening reward on the active preset
                    # so all 5 openings (`central_control`, `rush_outpost`, `defend_counter`, `anti_heavy`,
                    # `blitz_base`) learn cleanly distinct early behaviors instead of collapsing to one rush!
                    open_ctx_r = self._effective_semantic_context("blue")
                    if (
                        self.config.enable_v13_1_opening_presets
                        and open_ctx_r is not None
                        and self.match_time_s <= 45.0
                        and hp_frac_end >= 0.45
                    ):
                        ot = open_ctx_r.get("tactic", "")
                        op = open_ctx_r.get("priority", "")
                        if ot == "push" and op == "base":
                            # blitz_base: reward fast arrival in enemy rear (x <= -6.0) & enemy-half kills/damage
                            if ego.x <= -3.0:
                                reward += 0.020 * self._step_ego_direct_dmg
                            if (not self._v11_opening_invasion_awarded) and self.match_time_s <= 26.0 and ego.x <= -6.0:
                                reward += 1.8
                                self._v11_opening_invasion_awarded = True
                            if self.match_time_s >= 14.0 and ego.x > 1.0 and ego.ammo >= 100:
                                reward -= 0.06
                        elif ot == "push" and op == "outpost":
                            # rush_outpost: reward reaching 6.2m outpost firing range & dealing early outpost damage
                            rox, roy = _objective_physical_center(self.arena, "outpost", "red")
                            d_rop = math.hypot(ego.x - rox, ego.y - roy)
                            ego_op_dmg = self._step_outpost_dmg_to_enemy.get("blue", 0.0)
                            if ego_op_dmg > 0.0:
                                reward += 0.008 * ego_op_dmg
                            if (not self._v11_opening_invasion_awarded) and self.match_time_s <= 25.0 and d_rop <= 6.2:
                                reward += 1.4
                                self._v11_opening_invasion_awarded = True
                        elif ot == "hold" and op == "outpost":
                            # defend_counter: reward anchoring near own outpost & punishing enemy raiders
                            box, boy = _objective_physical_center(self.arena, "outpost", "blue")
                            d_bop = math.hypot(ego.x - box, ego.y - boy)
                            if (not self._v11_opening_invasion_awarded) and self.match_time_s <= 20.0 and d_bop <= 3.5:
                                reward += 1.2
                                self._v11_opening_invasion_awarded = True
                            if ego.x >= 0.0:
                                reward += 0.020 * self._step_ego_direct_dmg
                        elif ot in ("engage", "push") and op == "central_buff":
                            # central_control: reward seizing central highland & early control points
                            c_pt = self._safe_central_point("blue")
                            d_cen = math.hypot(ego.x - c_pt[0], ego.y - c_pt[1])
                            if (not self._v11_opening_invasion_awarded) and self.match_time_s <= 22.0 and d_cen <= 2.8:
                                reward += 1.2
                                self._v11_opening_invasion_awarded = True
                            if ctrl_delta > 0.0:
                                reward += 0.12 * ctrl_delta
                        elif ot in ("engage", "push") and op == "heavy_disrupt":
                            # anti_heavy: classic <25s doghole invasion into enemy central under-pocket
                            if ego.x <= 1.5:
                                reward += 0.018 * self._step_ego_direct_dmg
                            if (
                                (not self._v11_opening_invasion_awarded)
                                and self.match_time_s <= 25.0
                                and ego.x <= -1.5
                                and ego.terrain_leap_cool_remaining_s > 0.0
                            ):
                                reward += 1.4
                                self._v11_opening_invasion_awarded = True
                    elif self.match_time_s <= 35.0 and hp_frac_end >= 0.55 and (not blue_outpost_under_attack):
                        if ego.x <= 1.5:
                            reward += 0.015 * self._step_ego_direct_dmg
                        if (
                            (not self._v11_opening_invasion_awarded)
                            and self.match_time_s <= 25.0
                            and ego.x <= -1.5
                            and ego.terrain_leap_cool_remaining_s > 0.0
                        ):
                            reward += 1.2
                            self._v11_opening_invasion_awarded = True
                        if self.match_time_s >= 16.0 and ego.x > 3.0 and ego.ammo >= 100:
                            reward -= 0.06

                    # V12.2 Pure Outcome-Based Pre-Heal Economic Shaping (ZERO ordering bribe!):
                    # Mild real Gold cost (-0.20) on order; when 6s heal lands: wasted overflow (<50 HP) loses
                    # -0.45, effective non-overflow heal pays +0.011/HP (up to +2.64), and mid-combat clutch >=100 HP
                    # pays an extra +0.80. Prevents spamming preH=1 while rewarding true predictive pre-heals!
                    if self.config.enable_v12_preheal_action:
                        if ego_goal_thrashed:
                            reward -= 0.12
                        if self._step_ego_preheal_ordered_cost > 0.0:
                            reward -= 0.20
                        if self._step_ego_preheal_landed:
                            if self._step_ego_preheal_actual_hp < 50.0:
                                reward -= 0.45
                            else:
                                reward += 0.011 * self._step_ego_preheal_actual_hp
                            if self._step_ego_preheal_clutch_hp >= 100.0:
                                reward += 0.80
                else:
                    self._v11_low_hp_flagged = False
            elif self.config.v9_aggressive_combat_reward:
                # Combat-forward shaping under §5.3.2 free respawn: actively trading, attacking,
                # and securing kills is strongly positive while blind feeding stays negative.
                reward = (
                    0.022 * self._step_ego_direct_dmg
                    + 0.005 * self._step_ego_attack_posture_dmg
                    + 2.5 * self._step_ego_direct_kills
                    + 0.012 * enemy_sentry_dmg
                    - 0.006 * ego_dmg_taken
                    + 0.006 * dmg_dealt
                    - 0.004 * dmg_taken
                    + 0.14 * ctrl_delta
                    + 0.12 * mining_delta
                    - self._step_supply_camp_penalty
                    - 0.015 * self._step_ego_def_turtle_s
                )
            else:
                reward = (
                    0.025 * enemy_sentry_dmg
                    - 0.020 * ego_dmg_taken
                    + 0.008 * dmg_dealt
                    - 0.004 * dmg_taken
                    + 0.14 * ctrl_delta
                    + 0.12 * mining_delta
                    - self._step_supply_camp_penalty
                )
            if self.config.enable_sentry_respawn:
                reward += float(self.config.sentry_death_penalty) * (
                    self._step_enemy_sentry_deaths - self._step_ego_sentry_deaths
                )
        else:
            reward = (
                0.01 * dmg_dealt
                - 0.008 * dmg_taken
                + 0.14 * ctrl_delta
                + 0.12 * mining_delta
                - self._step_supply_camp_penalty
            )
        if self.central_buff_owner == 1:
            reward += 0.03
        elif self.central_buff_owner == -1:
            reward -= 0.02

        # V8 objective dense shaping (outpost damage, base damage, fortress base bloom)
        if (
            self.config.enable_outpost_attack
            or self.config.enable_fortress_mechanics
            or self.config.enable_heavy_base_lob
        ):
            # V13 Event-based outpost damage accounting: strictly sums actual HP deducted from
            # currently enemy-owned outposts (capped at remaining HP; rebuild 0->500 has 0 damage!).
            outpost_dmg_diff = (
                self._step_outpost_dmg_to_enemy.get("blue", 0.0)
                - self._step_outpost_dmg_to_enemy.get("red", 0.0)
            )
            base_dmg_diff = (start_red_base - self.red_base_hp) - (start_blue_base - self.blue_base_hp)
            reward += 0.002 * outpost_dmg_diff + 0.001 * base_dmg_diff
            if self.base_armor_open["red"] and not start_red_open:
                reward += 1.5
            if self.base_armor_open["blue"] and not start_blue_open:
                reward -= 1.5
            # V12.4 Coordinated late-game base push shaping: reward Sentry pushing with teammates when enemy base is open
            if (
                self.config.enable_v11_tactical_reward
                and ego.alive
                and (not ego.weakened)
                and self.base_armor_open.get("red", False)
                and (not self._is_base_shielded("red"))
            ):
                rbx_p, rby_p = _objective_physical_center(self.arena, "base", "red")
                d_rbase = math.hypot(ego.x - rbx_p, ego.y - rby_p)
                if d_rbase <= 5.5 and ego.hp / max(1.0, ego.max_hp) >= 0.35:
                    reward += 0.08
                if self._step_ego_direct_dmg > 0.0 and d_rbase <= 6.5:
                    reward += 0.008 * self._step_ego_direct_dmg
        if self.config.enable_gold_economy:
            gold_earned_diff = (self.team_gold_earned["blue"] - start_blue_gold_earned) - (
                self.team_gold_earned["red"] - start_red_gold_earned
            )
            reward += 0.0005 * gold_earned_diff
        if self.config.enable_terrain_leap_buffs:
            # PPO guidance: bounded reward for acquiring terrain leap buffs (cooldown-capped)
            # + bonus for dealing combat damage while holding an active terrain leap buff.
            reward += self._step_ego_terrain_buff_reward
            reward += float(self.config.terrain_leap_combat_bonus_per_dmg) * self._step_ego_buffed_dmg

        base_kill_terminal = (self.red_base_hp <= 0.0) != (self.blue_base_hp <= 0.0)
        if self.config.v9_win_reward_shaping:
            # Strong unified victory/defeat terminal reward (+/-20.0) aligned with official winner:
            # Under §5.3.2 Sentry free respawn: Base kill -> Total Score -> Remaining Base HP.
            # Without Sentry respawn: Sentry alive -> Base kill -> Total Score.
            if terminated or truncated:
                if self.config.enable_sentry_respawn:
                    oc, _, _ = self.official_match_outcome()
                    if oc > 0:
                        reward += 20.0
                    elif oc < 0:
                        reward -= 20.0
                else:
                    b_a = ego.alive
                    r_a = enemy_sentry.alive
                    if b_a != r_a:
                        reward += 20.0 if b_a else -20.0
                    elif base_kill_terminal:
                        reward += 20.0 if self.red_base_hp <= 0.0 else -20.0
                    else:
                        blue_total_score = self.blue_control_score + self.blue_mining_score
                        red_total_score = self.red_control_score + self.red_mining_score
                        if blue_total_score > red_total_score:
                            reward += 20.0
                        elif blue_total_score < red_total_score:
                            reward -= 20.0
        else:
            if terminated:
                if not self.robots["red_sentry"].alive or self.red_base_hp <= 0.0:
                    reward += 5.0
                elif not ego.alive or self.blue_base_hp <= 0.0:
                    reward -= 5.0

            if (terminated or truncated) and not base_kill_terminal:
                blue_total_score = self.blue_control_score + self.blue_mining_score
                red_total_score = self.red_control_score + self.red_mining_score
                if blue_total_score > red_total_score:
                    reward += 5.0
                elif blue_total_score < red_total_score:
                    reward -= 5.0

        semantic_aligned: Optional[bool] = None
        offset_jitter: float = 0.0
        tasks_completed_delta: int = 0
        if self.config.enable_semantic_queue:
            pre_step_ctx = self._effective_semantic_context("blue")
            align_rew = self._semantic_alignment_reward(self._last_ego_action, pre_step_ctx)
            semantic_aligned = bool(align_rew > 0.0)
            # Low-HP self-preservation / Supply healing / post-respawn recovery override:
            # do not penalize survival retreat/defense, healing in Supply (<90% HP), or forced respawn healing.
            bsx, bsy = self.landmarks["blue"]["supply"]
            ego_hp_ratio = ego.hp / max(1.0, ego.max_hp)
            ego_in_supply_healing = (
                ego.alive
                and math.hypot(ego.x - bsx, ego.y - bsy) <= 2.4
                and ego_hp_ratio < float(self.config.sentry_respawn_heal_target_ratio)
            )
            ego_respawn_recovering = bool(
                self.config.enable_sentry_respawn
                and ego.alive
                and (ego.weakened or ego.needs_supply_heal)
            )
            if not semantic_aligned and ego.alive:
                if ego_respawn_recovering:
                    align_rew = 0.0
                elif (
                    (
                        (
                            self.config.semantic_low_hp_override_ratio > 0.0
                            and ego_hp_ratio < self.config.semantic_low_hp_override_ratio
                        )
                        or ego_in_supply_healing
                    )
                    and TacticalAction(self._last_ego_action)
                    in (TacticalAction.RETREAT_TO_SUPPLY, TacticalAction.SWITCH_POSTURE_DEFENSE)
                ):
                    align_rew = 0.0
            if (
                self.config.enable_v13_1_opening_presets
                and pre_step_ctx is not None
                and self.match_time_s <= 35.0
                and ego.alive
                and ego_hp_ratio >= 0.45
                and (not ego_respawn_recovering)
                and (not ego_in_supply_healing)
            ):
                # Strong opening compliance during first 35s so all 5 presets reliably execute distinct openings
                align_rew = 0.18 if semantic_aligned else -0.18
            reward += align_rew

            # Waypoint offset smoothness shaping (suppresses 2 Hz left-right jitter)
            cur_off = getattr(self, "_last_ego_offset", (0.0, 0.0))
            prev_off = getattr(self, "_prev_ego_offset", (0.0, 0.0))
            offset_jitter = math.hypot(cur_off[0] - prev_off[0], cur_off[1] - prev_off[1])
            self._prev_ego_offset = cur_off
            if self.config.semantic_offset_smooth_coef > 0.0:
                reward -= self.config.semantic_offset_smooth_coef * (offset_jitter ** 2)

            for team in ("blue", "red"):
                director = self.semantic_directors.get(team)
                if director is not None:
                    self.current_semantic_context[team] = director.step(self)

            blue_events = self.semantic_directors["blue"].queue.events
            cur_completed = sum(1 for e in blue_events if e.get("state") == "completed")
            tasks_completed_delta = max(0, cur_completed - getattr(self, "_prev_blue_completed_count", 0))
            self._prev_blue_completed_count = cur_completed
            if tasks_completed_delta > 0 and self.config.semantic_task_completion_bonus > 0.0:
                reward += self.config.semantic_task_completion_bonus * tasks_completed_delta

        obs = self._build_observation()
        info = {
            "match_time_s": self.match_time_s,
            "interrupt": interrupt.value,
            "substeps_executed": substeps_executed,
            "hero_phase": self.robots["blue_hero_engineer"].phase.value,
            "enemy_hero_phase": self.robots["red_hero_engineer"].phase.value,
            "hero_assembly_level": self.robots["blue_hero_engineer"].assembly_level,
            "sentry_posture": ego.posture.name.lower(),
            "central_buff_owner": self.central_buff_owner,
            "blue_mining_score": self.blue_mining_score,
            "red_mining_score": self.red_mining_score,
            "blue_control_score": self.blue_control_score,
            "red_control_score": self.red_control_score,
            "restricted_zone_violations": self.restricted_zone_violations,
            "supply_camp_penalty": self._step_supply_camp_penalty,
            "red_sentry_can_cross_steps": self.red_sentry_can_cross_steps,
            "blue_has_radar_comms": self.team_has_radar_comms["blue"],
            "blue_base_armor_open": self.base_armor_open["blue"],
            "red_base_armor_open": self.base_armor_open["red"],
            "blue_fortress_attack_progress_s": self.fortress_attack_progress_s["blue"],
            "red_fortress_attack_progress_s": self.fortress_attack_progress_s["red"],
            "blue_large_rune_remaining_s": self.large_rune_buff_remaining_s["blue"],
            "red_large_rune_remaining_s": self.large_rune_buff_remaining_s["red"],
            "blue_heavy_lob_enabled": self.team_heavy_lob_enabled["blue"],
            "red_heavy_lob_enabled": self.team_heavy_lob_enabled["red"],
            "blue_heavy_lob_spot": self.team_heavy_lob_spot_idx["blue"],
            "red_heavy_lob_spot": self.team_heavy_lob_spot_idx["red"],
            "blue_gold": self.team_gold["blue"],
            "red_gold": self.team_gold["red"],
            "blue_assembly_gold_per_10s": self.team_assembly_gold_per_10s["blue"],
            "red_assembly_gold_per_10s": self.team_assembly_gold_per_10s["red"],
            "blue_sentry_requested_goal_xy": [round(float(ego.requested_goal_xy[0]), 3), round(float(ego.requested_goal_xy[1]), 3)],
            "blue_sentry_planned_goal_xy": [round(float(ego.planned_goal_xy[0]), 3), round(float(ego.planned_goal_xy[1]), 3)],
            "blue_sentry_passage_state": ego.body_drive_27.passage_state if ego.body_drive_27 is not None else "none",
            "blue_sentry_passage_lock_reason": ego.body_drive_27.passage_lock_reason if ego.body_drive_27 is not None else "",
            "blue_sentry_passage_no_progress_s": round(float(ego.body_drive_27.passage_no_progress_s), 3) if ego.body_drive_27 is not None else 0.0,
            "blue_sentry_route_reject_reason": ego.body_drive_27.last_route_reject_reason if ego.body_drive_27 is not None else "",
            "blue_sentry_remaining_route_m": round(float(_path_length_27([(ego.x, ego.y)] + list(ego.waypoints))), 3) if ego.waypoints else 0.0,
            "outpost_owner_flip_count": len(self._outpost_owner_flip_events),
        }
        if self.config.enable_semantic_queue:
            blue_q = self.semantic_directors["blue"].queue
            info["semantic_context"] = self.current_semantic_context["blue"]
            info["next_semantic_context"] = blue_q.next_context()
            info["semantic_item_id"] = blue_q.current_item_id()
            info["next_semantic_item_id"] = blue_q.next_item_id()
            info["semantic_queue_status"] = blue_q.status
            info["semantic_generation"] = blue_q.generation
            info["semantic_aligned"] = semantic_aligned
            info["offset_jitter"] = offset_jitter
            info["semantic_tasks_completed"] = tasks_completed_delta
            info["sentry_goal_xy_m"] = list(ego.target_xy)
        return obs, float(reward), terminated, truncated, info

    def _check_terminated(self) -> bool:
        if not self.config.enable_sentry_respawn:
            if not self.robots["blue_sentry"].alive:
                return True
            if not self.robots["red_sentry"].alive:
                return True
        if self.blue_base_hp <= 0.0 or self.red_base_hp <= 0.0:
            return True
        return False

    def _update_heavy_robot_lifecycle(self, team: str, dt: float) -> None:
        """RMUC 2027 V1.0.0 Merged Heavy Robot assembly, unlock, and mounting."""
        he = self.robots[f"{team}_hero_engineer"]
        if not he.alive:
            return

        # Track max historical deficits M and N
        if team == "blue":
            self.max_base_hp_deficit["blue"] = max(
                self.max_base_hp_deficit["blue"], self.red_base_hp - self.blue_base_hp
            )
            self.max_control_deficit["blue"] = max(
                self.max_control_deficit["blue"], self.red_control_score - self.blue_control_score
            )
        else:
            self.max_base_hp_deficit["red"] = max(
                self.max_base_hp_deficit["red"], self.blue_base_hp - self.red_base_hp
            )
            self.max_control_deficit["red"] = max(
                self.max_control_deficit["red"], self.blue_control_score - self.red_control_score
            )

        if he.phase == HeroEngineerPhase.MINING:
            if self.config.heavy_single_trip_assembly:
                res_x, res_y = _resource_station_point(self.arena, team)
                asm_x, asm_y = _assembly_core_point(self.arena, team)
                if he.mining_shuttle_leg == "pickup":
                    if math.hypot(he.x - res_x, he.y - res_y) <= 1.2:
                        he.mining_shuttle_timer_s += dt
                        pickup_dur = float(
                            self.heavy_pickup_target_s.get(team, self.config.heavy_pickup_duration_s)
                        )
                        if he.mining_shuttle_timer_s >= pickup_dur:
                            he.carrying_energy_unit = True
                            if team == "blue":
                                self.blue_mining_score += 2.0
                            else:
                                self.red_mining_score += 2.0
                            he.mining_shuttle_leg = "deliver"
                            he.mining_shuttle_timer_s = 0.0
                            he.waypoints = []
                            self._plan_waypoints(he, (asm_x, asm_y))
                else:
                    # Single assembly/exchange at Central Highland Tech Core (§4.3.2.1 & §5.6.4.7)
                    if math.hypot(he.x - asm_x, he.y - asm_y) <= 1.6:
                        if he.assembly_exchange_start_s is None:
                            he.assembly_exchange_start_s = self.match_time_s
                        if self.config.heavy_use_total_mining_target:
                            target_t = self.heavy_mining_target_total_s.get(team, self.config.heavy_single_total_mean_s)
                            exch_dur = max(10.0, float(target_t) - float(he.assembly_exchange_start_s))
                            mult = 1.0  # total time already jittered within ±10s per episode
                        else:
                            exch_dur = max(1.0, float(self.config.heavy_single_exchange_duration_s))
                            mult = self._episode_assembly_speed_mult
                        prog_rate = (3.0 * self.config.heavy_assembly_level_duration_s) / exch_dur
                        he.assembly_invuln_used_s += dt
                        if team == "blue":
                            self.blue_mining_score += dt
                        else:
                            self.red_mining_score += dt
                        if he.assembly_level < 4:
                            he.assembly_progress_s += prog_rate * dt * mult

                # Level-up progression (also honors direct progress injections in unit tests)
                while (
                    he.assembly_level < 4
                    and he.assembly_progress_s >= self.config.heavy_assembly_level_duration_s
                ):
                    he.assembly_progress_s -= self.config.heavy_assembly_level_duration_s
                    he.assembly_level += 1
                    self._apply_heavy_assembly_level_progression(he, team)
                    # §5.6.4.7: each successful assembly level refreshes cumulative 45s invulnerability timer to 0
                    he.assembly_invuln_used_s = 0.0
                    hp_table = {1: 450.0, 2: 500.0, 3: 600.0, 4: 600.0}
                    new_max = hp_table[he.assembly_level]
                    if new_max > he.max_hp:
                        he.hp += new_max - he.max_hp
                        he.max_hp = new_max
                    if self.config.enable_gold_economy:
                        gold_inc_table = {1: 40.0, 2: 20.0, 3: 20.0, 4: 40.0}
                        self.team_assembly_gold_per_10s[team] += gold_inc_table.get(he.assembly_level, 0.0)
                        if he.assembly_level == 3:
                            self.team_assembly_def_buff[team] = max(self.team_assembly_def_buff[team], 0.25)
                        elif he.assembly_level >= 4:
                            self.team_assembly_def_buff[team] = max(self.team_assembly_def_buff[team], 0.50)

                t_unlock = self.compute_heavy_unlock_time(team)
                target_asm_lv = 3
                if self.config.enable_v10_empirical_profiles and self.match_capability_profile is not None:
                    target_asm_lv = max(2, min(3, int(self.match_capability_profile.teams[team].heavy_target_level)))
                if he.assembly_level >= target_asm_lv or self.match_time_s >= t_unlock:
                    if he.carrying_energy_unit:
                        he.carrying_energy_unit = False
                        if team == "blue":
                            self.blue_mining_score += 6.0
                        else:
                            self.red_mining_score += 6.0
                    he.launcher_unlocked = True
                    he.phase = HeroEngineerPhase.MOUNTING_BARREL
                    he.mounting_progress_s = 0.0
                    he.waypoints = []
                    self._plan_waypoints(he, _semantic_anchor(self.arena, "workbench", team))
            else:
                sx, sy = _semantic_anchor(self.arena, "supply", team)
                rx, ry = _semantic_anchor(self.arena, "resource_pickup", team)

                if he.mining_shuttle_leg == "pickup":
                    he.mining_shuttle_timer_s += dt
                    # Heavy damage while exposed forces abort back to supply empty-handed
                    if he.hp < 0.55 * he.max_hp:
                        he.carrying_energy_unit = False
                        he.mining_shuttle_leg = "deliver"
                        he.mining_shuttle_timer_s = 0.0
                        he.waypoints = []
                        self._plan_waypoints(he, (sx, sy))
                    elif math.hypot(he.x - rx, he.y - ry) <= 1.5:
                        # Picked up Energy Unit outside Supply restricted zone
                        he.carrying_energy_unit = True
                        if team == "blue":
                            self.blue_mining_score += 2.0
                        else:
                            self.red_mining_score += 2.0
                        he.mining_shuttle_leg = "deliver"
                        he.mining_shuttle_timer_s = 0.0
                        he.waypoints = []
                        self._plan_waypoints(he, (sx, sy))
                    elif he.mining_shuttle_timer_s >= 8.0:
                        # Cycle timeout safety: return to supply
                        he.carrying_energy_unit = False
                        he.mining_shuttle_leg = "deliver"
                        he.mining_shuttle_timer_s = 0.0
                        he.waypoints = []
                        self._plan_waypoints(he, (sx, sy))
                else:
                    # "deliver" leg: return to supply & assemble on Tech Core
                    if he.carrying_energy_unit and he.hp < 0.35 * he.max_hp:
                        # Severe fire during return drops carried Energy Unit
                        he.carrying_energy_unit = False

                    if math.hypot(he.x - sx, he.y - sy) < 2.2:
                        if he.carrying_energy_unit:
                            he.carrying_energy_unit = False
                            if team == "blue":
                                self.blue_mining_score += 6.0
                            else:
                                self.red_mining_score += 6.0
                            if he.assembly_level < 4:
                                he.assembly_progress_s += 6.0 * self._episode_assembly_speed_mult

                        if he.hp >= 0.70 * he.max_hp:
                            if team == "blue":
                                self.blue_mining_score += dt
                            else:
                                self.red_mining_score += dt
                            if he.assembly_level < 4:
                                he.assembly_progress_s += dt * self._episode_assembly_speed_mult

                        while (
                            he.assembly_level < 4
                            and he.assembly_progress_s >= self.config.heavy_assembly_level_duration_s
                        ):
                            he.assembly_progress_s -= self.config.heavy_assembly_level_duration_s
                            he.assembly_level += 1
                            self._apply_heavy_assembly_level_progression(he, team)
                            # HP progression: 400 -> 450 -> 500 -> 600
                            hp_table = {1: 450.0, 2: 500.0, 3: 600.0, 4: 600.0}
                            new_max = hp_table[he.assembly_level]
                            if new_max > he.max_hp:
                                he.hp += new_max - he.max_hp
                                he.max_hp = new_max
                            # RMUC 2027 Table 5-12: Heavy Assembly Gold Income & Team Defense Buffs
                            if self.config.enable_gold_economy:
                                gold_inc_table = {1: 40.0, 2: 20.0, 3: 20.0, 4: 40.0}
                                self.team_assembly_gold_per_10s[team] += gold_inc_table.get(he.assembly_level, 0.0)
                                if he.assembly_level == 3:
                                    self.team_assembly_def_buff[team] = max(self.team_assembly_def_buff[team], 0.25)
                                elif he.assembly_level >= 4:
                                    self.team_assembly_def_buff[team] = max(self.team_assembly_def_buff[team], 0.50)

                        he.mining_shuttle_timer_s += dt
                        if he.mining_shuttle_timer_s >= 3.5 and he.hp >= 0.80 * he.max_hp:
                            he.mining_shuttle_leg = "pickup"
                            he.mining_shuttle_timer_s = 0.0
                            he.waypoints = []
                            self._plan_waypoints(he, (rx, ry))

                t_unlock = self.compute_heavy_unlock_time(team)
                target_asm_lv = 3
                if self.config.enable_v10_empirical_profiles and self.match_capability_profile is not None:
                    target_asm_lv = max(2, min(3, int(self.match_capability_profile.teams[team].heavy_target_level)))
                if he.assembly_level >= target_asm_lv or self.match_time_s >= t_unlock:
                    he.launcher_unlocked = True
                    he.phase = HeroEngineerPhase.MOUNTING_BARREL
                    he.mounting_progress_s = 0.0
                    he.carrying_energy_unit = False
                    self._reset_robot_nav_state(he)

        elif he.phase == HeroEngineerPhase.MOUNTING_BARREL:
            if self.config.mounting_barrel_end_s is not None:
                if self.match_time_s >= self.config.mounting_barrel_end_s:
                    self._finalize_heavy_barrel_mount(he)
            else:
                wx, wy = _semantic_anchor(self.arena, "workbench", team)
                mount_r = 1.2 if self.config.heavy_single_trip_assembly else 2.5
                if math.hypot(he.x - wx, he.y - wy) < mount_r:
                    he.mounting_progress_s += dt
                    if he.mounting_progress_s >= self.config.heavy_mount_duration_s:
                        self._finalize_heavy_barrel_mount(he)

    def _finalize_heavy_barrel_mount(self, he: RobotState) -> None:
        """Transition Heavy from MOUNTING_BARREL -> COMBAT, updating aligned physics, terrain legality & depenetration."""
        he.phase = HeroEngineerPhase.COMBAT
        self._reset_robot_nav_state(he)
        if he.max_hp < 600.0:
            he.hp += 600.0 - he.max_hp
            he.max_hp = 600.0
        if self.config.enable_v13_aligned_physics:
            spec_he = aligned_robot_physics_spec("hero_engineer", he.chassis_power_w, barrel_installed=True)
            he.speed_mps = spec_he.nominal_speed_mps
            he.mass_kg = spec_he.mass_kg
            # Verify current cell remains legal under post-barrel terrain mode & resolve 0.32->0.36m overlap
            nav_after = self._nav_arena_for_robot(he)
            if not _arena_is_passable(nav_after, he.x, he.y) or self.is_in_restricted_zone(he.team, he.x, he.y):
                sx_n, sy_n = _snap_to_navigable(nav_after, he.x, he.y)
                sx_n, sy_n = self._apply_safety_shield(he.team, sx_n, sy_n)
                he.x, he.y = float(sx_n), float(sy_n)
                he.z = _arena_elevation(self.arena, he.x, he.y)
            if self.config.enable_robot_collision:
                self._resolve_robot_collisions()

    def _sentry_posture_modifiers(self, sentry: RobotState) -> Tuple[float, float, float, float]:
        """Return (speed_mult, cooling_mult, damage_taken_mult, shot_heat_mult) for sentry."""
        p = sentry.posture
        reinforced = sentry.reinforced_remaining_s[p] > 0.0
        degraded = sentry.posture_time_s[p] > self.config.posture_degrade_threshold_s

        if p == SentryPosture.ATTACK:
            speed_m = 0.70
            dmg_m = 1.25  # +25% vulnerability
            if reinforced:
                return (speed_m, 3.0, dmg_m, 0.0)  # 0 heat per shot
            return (speed_m, 2.0 if degraded else 3.0, dmg_m, 1.0)

        if p == SentryPosture.DEFENSE:
            speed_m = 0.70
            cool_m = 1.0 / 3.0
            if reinforced:
                return (speed_m, cool_m, 0.01, 1.0)  # Table 5-28: 99% defense reduction
            return (speed_m, cool_m, 0.75 if degraded else 0.50, 1.0)  # 50% (25% degraded)

        # MOVE posture (Table 5-28: normal 150W -> ~3.36 m/s; reinforced 200W -> ~3.72 m/s)
        cool_m = 1.0 / 3.0
        dmg_m = 1.25  # +25% vulnerability
        if reinforced:
            return (1.24, cool_m, dmg_m, 1.0)
        return (1.05 if degraded else 1.12, cool_m, dmg_m, 1.0)

    def _update_battlefield_control(self, dt: float) -> None:
        """RMUC 2027 V1.0.0 Battlefield Control Positions & Control Score."""
        pos_points = self.__dict__.get("_battlefield_pos_points")
        if pos_points is None:
            lm = _build_arena_landmarks(self.arena)
            ch_b = self._safe_central_point("blue")
            ch_r = self._safe_central_point("red")
            pos_points = (
                ("blue_outpost_pos", lm["blue"]["outpost"], ch_b),
                ("red_outpost_pos", lm["red"]["outpost"], ch_r),
                ("blue_base_pos", lm["blue"]["base"], lm["blue"]["fortress"]),
                ("red_base_pos", lm["red"]["base"], lm["red"]["fortress"]),
            )
            self.__dict__["_battlefield_pos_points"] = pos_points

        alive_robots = [r for r in self.robots.values() if r.alive]
        # §5.6.1 & Q&A #182: Outpost armor permanently stops rotating after 3:00 or when opponent base armor opens
        if self.match_time_s >= 180.0:
            self.outpost_spinning["blue_outpost_pos"] = False
            self.outpost_spinning["red_outpost_pos"] = False
        if self.base_armor_open.get("red", False):
            self.outpost_spinning["blue_outpost_pos"] = False
        if self.base_armor_open.get("blue", False):
            self.outpost_spinning["red_outpost_pos"] = False

        for pos_name, (p1x, p1y), (p2x, p2y) in pos_points:
            owner = self.position_owner[pos_name]
            other = "red" if owner == "blue" else "blue"
            is_outpost = pos_name.endswith("_outpost_pos")
            initial_owner = "blue" if pos_name.startswith("blue_") else "red"

            owner_present = False
            other_present = False
            for r in alive_robots:
                dx1 = r.x - p1x
                dy1 = r.y - p1y
                if dx1 * dx1 + dy1 * dy1 < 4.84:
                    if r.team == owner:
                        owner_present = True
                    else:
                        other_present = True
                    continue
                dx2 = r.x - p2x
                dy2 = r.y - p2y
                if dx2 * dx2 + dy2 * dy2 < 4.84:
                    if r.team == owner:
                        owner_present = True
                    else:
                        other_present = True

            if self.position_full_control[pos_name]:
                # Table 5-21 Rule 1: Other team's continuous 5s activation turns Owner's Full -> Other's Temp Control
                if other_present and not owner_present:
                    self.position_capture_progress_s[pos_name] += dt
                    if self.position_capture_progress_s[pos_name] >= self.config.capture_duration_s:
                        self.position_owner[pos_name] = other
                        self.position_full_control[pos_name] = False
                        self.position_capture_progress_s[pos_name] = 0.0
                elif not other_present:
                    self.position_capture_progress_s[pos_name] = max(
                        0.0, self.position_capture_progress_s[pos_name] - dt
                    )
                # Both present -> progress pauses
            else:
                # Table 5-21 Rule 2: Owner absent for 5s turns Owner's Temp -> Other's Full Control
                # Table 5-20: Base positions only support Full Control for their initial_owner.
                can_other_full = is_outpost or (other == initial_owner)
                if can_other_full:
                    if not owner_present:
                        self.position_capture_progress_s[pos_name] += dt
                        if self.position_capture_progress_s[pos_name] >= self.config.capture_duration_s:
                            self.position_owner[pos_name] = other
                            self.position_full_control[pos_name] = True
                            self.position_capture_progress_s[pos_name] = 0.0
                            # §5.6.1 & Q&A #192 Path 2: Outpost destroyed & flipped to other's Full -> Rebuild 500 HP
                            if is_outpost:
                                side = initial_owner
                                cur_hp = self.blue_outpost_hp if side == "blue" else self.red_outpost_hp
                                if cur_hp <= 0.0:
                                    self._rebuild_outpost(side, other)
                    elif not other_present:
                        self.position_capture_progress_s[pos_name] = max(
                            0.0, self.position_capture_progress_s[pos_name] - dt
                        )
                    # Both present -> progress pauses

        # Control Score accumulation:
        # Both Outpost Positions -> +1 Control/s; Both Base Positions -> +3 Control/s
        if (
            self.position_owner["blue_outpost_pos"] == "blue"
            and self.position_owner["red_outpost_pos"] == "blue"
        ):
            self.blue_control_score += self.config.outpost_control_rate_per_s * dt
        elif (
            self.position_owner["blue_outpost_pos"] == "red"
            and self.position_owner["red_outpost_pos"] == "red"
        ):
            self.red_control_score += self.config.outpost_control_rate_per_s * dt

        if (
            self.position_owner["blue_base_pos"] == "blue"
            and self.position_owner["red_base_pos"] == "blue"
        ):
            self.blue_control_score += self.config.base_control_rate_per_s * dt
        elif (
            self.position_owner["blue_base_pos"] == "red"
            and self.position_owner["red_base_pos"] == "red"
        ):
            self.red_control_score += self.config.base_control_rate_per_s * dt

        # Central buff owner indicator
        if self.config.enable_assembly_restricted_zone and isinstance(self.arena, ArenaMap25D):
            cx = 0.5 * (self.arena.x_min + self.arena.x_max)
            cy = 0.5 * (self.arena.y_min + self.arena.y_max)
            cb_rad = 3.8
        else:
            cx, cy = _semantic_anchor(self.arena, "central_highland", "blue")
            cb_rad = 2.2
        blue_on_buff = any(
            r.alive and r.team == "blue" and math.hypot(r.x - cx, r.y - cy) < cb_rad
            for r in self.robots.values()
        )
        red_on_buff = any(
            r.alive and r.team == "red" and math.hypot(r.x - cx, r.y - cy) < cb_rad
            for r in self.robots.values()
        )
        if blue_on_buff and not red_on_buff:
            self.central_buff_owner = 1
        elif red_on_buff and not blue_on_buff:
            self.central_buff_owner = -1

    def _rebuild_outpost(self, side: str, new_owner: str) -> None:
        """§5.6.1 & Q&A #192/#416: Rebuild outpost on `side` pedestal as `new_owner`'s with 500 HP (non-spinning)."""
        pos_name = f"{side}_outpost_pos"
        prev_owner = self.outpost_owner.get(pos_name, side)
        self.outpost_owner[pos_name] = new_owner
        self.outpost_spinning[pos_name] = False
        if side == "blue":
            self.blue_outpost_hp = 500.0
        else:
            self.red_outpost_hp = 500.0
        self._outpost_owner_flip_events.append(
            {
                "t": round(float(self.match_time_s), 2),
                "side": side,
                "prev_owner": prev_owner,
                "new_owner": new_owner,
            }
        )

    def _is_base_shielded(self, target_team: str) -> bool:
        """§5.6.1 & Q&A #316/#416: Base has 100% defense iff own outpost position is in own Full Control."""
        pos_name = f"{target_team}_outpost_pos"
        return (
            self.position_owner.get(pos_name) == target_team
            and bool(self.position_full_control.get(pos_name, False))
        )

    def _logistics_factor(self, team: str) -> float:
        """§5.6.1 Table 5-19: Logistics factor λ = 1 - (base_hp_lost / 20000), clamped to [0.5, 1.0]."""
        base_hp = self.blue_base_hp if team == "blue" else self.red_base_hp
        lost = max(0.0, float(self.config.base_max_hp) - float(base_hp))
        return float(max(0.5, min(1.0, 1.0 - lost / 20000.0)))

    def is_42mm_damage_shielded(self, shooter_team: str) -> bool:
        """§5.1.1 & §5.4.2 & Q&A #59: Check whether enemy armor currently shields 42mm damage from `shooter_team`."""
        he = self.robots.get(f"{shooter_team}_hero_engineer")
        if he is None or not he.launcher_unlocked:
            return True
        if not he.alive:
            return (self.match_time_s - he.death_time_s) >= 3.0
        if he.ammo <= 0:
            return True
        if (self.match_time_s - he.last_42mm_fire_time_s) >= 4.0:
            return True
        return False

    def apply_base_damage(self, target_team: str, raw_damage: float, *, ignore_defense: bool = False) -> float:
        """Apply damage to a team's base, respecting Full Outpost Control 100% defense and rune/assembly defense."""
        dmg = max(0.0, float(raw_damage))
        if not ignore_defense:
            if self._is_base_shielded(target_team):
                return 0.0
            def_buff = 0.0
            if self.rune_buff_remaining_s.get(target_team, 0.0) > 0.0:
                def_buff = max(def_buff, float(self.config.small_rune_defense_buff))
            if self.large_rune_buff_remaining_s.get(target_team, 0.0) > 0.0:
                def_buff = max(def_buff, float(self.large_rune_def_buff.get(target_team, 0.0)))
            if self.config.enable_gold_economy:
                def_buff = max(def_buff, float(self.team_assembly_def_buff.get(target_team, 0.0)))
            dmg *= max(0.0, 1.0 - def_buff)
        if target_team == "blue":
            self.blue_base_hp = max(0.0, self.blue_base_hp - dmg)
            self.base_min_hp["blue"] = min(self.base_min_hp["blue"], self.blue_base_hp)
            self.team_total_damage_dealt["red"] += dmg
        else:
            self.red_base_hp = max(0.0, self.red_base_hp - dmg)
            self.base_min_hp["red"] = min(self.base_min_hp["red"], self.red_base_hp)
            self.team_total_damage_dealt["blue"] += dmg
        return dmg

    def team_remaining_total_hp(self, team: str) -> float:
        """§5.8 Tiebreaker #4: Total remaining HP of a team (base + owned outpost(s) + alive ground robots)."""
        total = float(self.blue_base_hp if team == "blue" else self.red_base_hp)
        for side in ("blue", "red"):
            if self.outpost_owner.get(f"{side}_outpost_pos", side) == team:
                total += float(self.blue_outpost_hp if side == "blue" else self.red_outpost_hp)
        for r in self.robots.values():
            if r.team == team and r.alive:
                total += max(0.0, float(r.hp))
        return total

    def official_match_outcome(self) -> Tuple[int, str, str]:
        """RMUC 2027 §5.8 exact victory priority: +1 Blue, -1 Red, 0 Draw, with (tier, reason)."""
        b_dead = self.blue_base_hp <= 0.0
        r_dead = self.red_base_hp <= 0.0
        if b_dead != r_dead:
            return (
                (1, "T1·基地摧毁", "红方基地被摧毁")
                if r_dead
                else (-1, "T1·基地摧毁", "蓝方基地被摧毁")
            )
        if b_dead and r_dead and self.blue_base_hp != self.red_base_hp:
            oc = 1 if self.blue_base_hp > self.red_base_hp else -1
            return (oc, "T1·基地剩余血量", f"蓝基地 {self.blue_base_hp:.0f} vs 红基地 {self.red_base_hp:.0f}")
        b_ctrl = round(float(self.blue_control_score), 3)
        r_ctrl = round(float(self.red_control_score), 3)
        if b_ctrl != r_ctrl:
            oc = 1 if b_ctrl > r_ctrl else -1
            return (oc, "T2·累计控制度", f"蓝 {b_ctrl:.1f} vs 红 {r_ctrl:.1f}")
        b_dmg = round(float(self.team_total_damage_dealt.get("blue", 0.0)), 1)
        r_dmg = round(float(self.team_total_damage_dealt.get("red", 0.0)), 1)
        if b_dmg != r_dmg:
            oc = 1 if b_dmg > r_dmg else -1
            return (oc, "T3·全队攻击伤害", f"蓝 {b_dmg:.0f} vs 红 {r_dmg:.0f}")
        b_hp = round(self.team_remaining_total_hp("blue"), 1)
        r_hp = round(self.team_remaining_total_hp("red"), 1)
        if b_hp != r_hp:
            oc = 1 if b_hp > r_hp else -1
            return (oc, "T4·全队总剩余血量", f"蓝 {b_hp:.0f} vs 红 {r_hp:.0f}")
        return (0, "T5·平局", "各项指标完全一致")

    def _is_on_own_highground(self, robot: RobotState) -> bool:
        """Check whether `robot` is standing on its own 制高点 (0.40m elevated platform, §5.6.4.3)."""
        if not self.config.enable_heavy_base_lob:
            return False
        if isinstance(self.arena, ArenaMap25D):
            if robot.z < 0.34:
                return False
            if robot.team == "red":
                return robot.x <= -11.15 and 4.25 <= robot.y <= 7.80
            return robot.x >= 11.15 and -4.45 <= robot.y <= -1.00
        hx, hy = _semantic_anchor(self.arena, "highground", robot.team)
        return math.hypot(robot.x - hx, robot.y - hy) <= 1.8

    def _robot_combat_modifiers(self, robot: RobotState) -> Tuple[float, float, float]:
        """Compute (atk_mult, dmg_taken_mult, cooling_rate_per_s) via RMUC 2027 §5.6.4.1 max-buff rule."""
        team = robot.team
        atk_mult = 1.0
        if self.large_rune_buff_remaining_s.get(team, 0.0) > 0.0:
            atk_mult = max(atk_mult, float(self.large_rune_atk_mult.get(team, 1.0)))

        def_buff = 0.0
        vuln_buff = 0.0
        mult_cool = 1.0
        posture_cool_penalty = 1.0

        if robot.role == "sentry":
            p = robot.posture
            reinforced = robot.reinforced_remaining_s[p] > 0.0
            degraded = robot.posture_time_s[p] > self.config.posture_degrade_threshold_s
            if p == SentryPosture.ATTACK:
                vuln_buff = max(vuln_buff, 0.25)
                mult_cool = max(mult_cool, 3.0 if (reinforced or not degraded) else 2.0)
            elif p == SentryPosture.DEFENSE:
                posture_cool_penalty = 1.0 / 3.0
                if reinforced:
                    def_buff = max(def_buff, 0.99)
                else:
                    def_buff = max(def_buff, 0.25 if degraded else 0.50)
            else:
                posture_cool_penalty = 1.0 / 3.0
                vuln_buff = max(vuln_buff, 0.25)
        elif (
            robot.role == "hero_engineer"
            and robot.phase != HeroEngineerPhase.COMBAT
            and self.match_time_s < self.config.heavy_early_defense_duration_s
        ):
            def_buff = max(def_buff, 0.50)

        dart_suppressed = self.team_dart_buff_suppressed_s.get(team, 0.0) > 0.0
        if (not dart_suppressed) and self.rune_buff_remaining_s.get(team, 0.0) > 0.0:
            def_buff = max(def_buff, float(self.config.small_rune_defense_buff))
        if (not dart_suppressed) and self.large_rune_buff_remaining_s.get(team, 0.0) > 0.0:
            def_buff = max(def_buff, float(self.large_rune_def_buff.get(team, 0.0)))
            mult_cool = max(mult_cool, float(self.large_rune_cool_mult.get(team, 1.0)))
        if self.config.enable_gold_economy:
            def_buff = max(def_buff, float(self.team_assembly_def_buff.get(team, 0.0)))

        add_cool = 0.0
        # RMUC 2027 §5.3.2 (p.75): Weakened robots receive ZERO effects from activating buff zones.
        if not robot.weakened:
            if self.config.enable_fortress_mechanics:
                if self.fortress_defender_id.get(team) == robot.robot_id:
                    def_buff = max(def_buff, float(self.config.fortress_defend_defense_buff))
                    delta_hp = max(0.0, self.config.base_max_hp - self.base_min_hp.get(team, self.config.base_max_hp))
                    add_cool = float(min(75, int(delta_hp // 80.0)))
                if robot.robot_id in self._fortress_attackers:
                    vuln_buff = max(vuln_buff, float(self.config.fortress_attack_vuln_buff))

            if self._is_on_own_highground(robot):
                def_buff = max(def_buff, 0.50)

            # §5.6.4.2 Own Base Buff Zone: 50% defense buff while active (unless dart-disabled for 30s)
            if self.config.enable_fortress_mechanics and self.team_base_buff_disabled_s.get(team, 0.0) <= 0.0:
                bx_d, by_d = _build_arena_landmarks(self.arena)[team]["base"]
                if (robot.x - bx_d) ** 2 + (robot.y - by_d) ** 2 <= 2.25:
                    def_buff = max(def_buff, 0.50)

            # Central Highland 25% defense buff (§5.6.4.4)
            if self.config.enable_fortress_mechanics:
                owner_sign = 1 if team == "blue" else -1
                if self.central_buff_owner == owner_sign:
                    chx, chy = _semantic_anchor(self.arena, "central_highland", team)
                    if math.hypot(robot.x - chx, robot.y - chy) < 2.2:
                        def_buff = max(def_buff, 0.25)

            # Terrain Leap temporary buffs (§5.6.4.5: Highland 25%/30s, Highway 25%/5s, Tunnel-through 1.5x cool/120s,
            # Tunnel-over 25%/30s, Dual-type upgrade -> 50% defense)
            if self.config.enable_terrain_leap_buffs:
                if robot.terrain_leap_def_remaining_s > 0.0 and robot.terrain_leap_def_buff > 0.0:
                    def_buff = max(def_buff, float(robot.terrain_leap_def_buff))
                if robot.terrain_leap_cool_remaining_s > 0.0 and robot.terrain_leap_cool_mult > 1.0:
                    mult_cool = max(mult_cool, float(robot.terrain_leap_cool_mult))

        # §5.7.4 Radar Vulnerability Marking (15%/20%, doubled to 30%/40% during Double Vulnerability)
        radar_vuln = self.radar_vulnerability_for(robot)
        if radar_vuln > 0.0:
            vuln_buff = max(vuln_buff, radar_vuln)

        dmg_taken_mult = max(0.01, 1.0 - def_buff + vuln_buff)
        cooling_rate = max(robot.cooling_per_s * mult_cool, robot.cooling_per_s + add_cool) * posture_cool_penalty
        return atk_mult, dmg_taken_mult, cooling_rate

    def _clear_terrain_leap_buffs(self, robot: RobotState) -> None:
        """§5.6.4.5: All terrain leap temporary buffs are cleared immediately upon robot death."""
        robot.terrain_leap_def_buff = 0.0
        robot.terrain_leap_def_remaining_s = 0.0
        robot.terrain_leap_cool_mult = 1.0
        robot.terrain_leap_cool_remaining_s = 0.0
        robot.terrain_leap_active_kinds.clear()
        robot._leap_highland_low_t = -1e9
        robot._leap_highway_low_t = -1e9
        robot._leap_tunnel_start_t = -1e9
        robot._leap_tunnel_was_inside = False
        robot._leap_tunnel_idx = -1
        robot._leap_tunnel_entry_side = 0
        robot._leap_last_tunnel_idx = -1
        robot._leap_last_tunnel_exit_t = -1e9

    def _grant_terrain_leap_buff(self, robot: RobotState, kind: str) -> None:
        """Apply RMUC 2027 §5.6.4.5 terrain leap buff & dual-type 50% defense upgrade."""
        t = self.match_time_s
        dur_map = {
            "highland": 30.0,
            "highway": 5.0,
            "tunnel_over": 30.0,
            "tunnel_through": 120.0,
        }
        init_dur = float(dur_map[kind])
        if kind == "highway":
            if t < robot.terrain_leap_highway_cd_until_s:
                return
            robot.terrain_leap_highway_cd_until_s = t + 15.0

        # Snapshot pre-grant remaining state for strict anti-farming RL reward gating
        prev_def_buff = float(robot.terrain_leap_def_buff)
        prev_def_rem = float(robot.terrain_leap_def_remaining_s)
        prev_cool_rem = float(robot.terrain_leap_cool_remaining_s)
        already_fresh = (
            (kind == "tunnel_through" and prev_cool_rem > 15.0)
            or (kind != "tunnel_through" and prev_def_buff >= 0.25 and prev_def_rem > 15.0)
        )

        # Refresh active list before checking dual-type upgrade
        active_other = any(k != kind for k in robot.terrain_leap_active_kinds)
        cur_held_rem = max(robot.terrain_leap_def_remaining_s, robot.terrain_leap_cool_remaining_s)
        upgraded = False

        if active_other:
            robot.terrain_leap_def_buff = 0.50
            robot.terrain_leap_def_remaining_s = max(cur_held_rem, init_dur)
            if kind == "tunnel_through":
                robot.terrain_leap_cool_mult = max(robot.terrain_leap_cool_mult, 1.5)
                robot.terrain_leap_cool_remaining_s = max(robot.terrain_leap_cool_remaining_s, init_dur)
            upgraded = True
        else:
            if kind == "tunnel_through":
                robot.terrain_leap_cool_mult = max(robot.terrain_leap_cool_mult, 1.5)
                robot.terrain_leap_cool_remaining_s = max(robot.terrain_leap_cool_remaining_s, init_dur)
            else:
                robot.terrain_leap_def_buff = max(robot.terrain_leap_def_buff, 0.25)
                robot.terrain_leap_def_remaining_s = max(robot.terrain_leap_def_remaining_s, init_dur)

        if kind not in robot.terrain_leap_active_kinds:
            robot.terrain_leap_active_kinds.append(kind)
        # RMUC 2027 §5.5.1 Table 5-14 (p. 90): First time claiming each terrain leap category
        # (highway / highland / tunnel / highground) grants +300 XP to Infantry
        xp_key = "tunnel" if kind in ("tunnel_through", "tunnel_over") else kind
        if self.config.enable_capability_profiles and robot.role == "standard" and xp_key not in robot.terrain_xp_claimed:
            robot.terrain_xp_claimed.add(xp_key)
            self._grant_infantry_xp(robot, 300.0)

        self.terrain_leap_events.append(
            {
                "t": round(float(t), 2),
                "robot_id": robot.robot_id,
                "team": robot.team,
                "kind": kind,
                "upgraded_50def": upgraded,
                "def_buff": float(robot.terrain_leap_def_buff),
                "cool_mult": float(robot.terrain_leap_cool_mult),
            }
        )
        if robot.robot_id == "blue_sentry" and t >= robot._leap_reward_cd_until_s:
            # In strict V11.2 mode, NEVER award farming reward for re-triggering an already fresh buff (>15s left)
            already_fresh_upgrade = upgraded and prev_def_buff >= 0.49 and prev_def_rem > 15.0
            grant_rl_rew = (not self.config.strict_terrain_leap_crossing) or (
                (not already_fresh) if not upgraded else (not already_fresh_upgrade)
            )
            if grant_rl_rew:
                robot._leap_reward_cd_until_s = t + float(self.config.terrain_leap_acquire_reward_cooldown_s)
                self._step_ego_terrain_buff_reward += float(
                    self.config.terrain_leap_upgrade_reward if upgraded else self.config.terrain_leap_acquire_reward
                )

    def _update_terrain_leap_buffs(
        self, robot: RobotState, cad_arena: Optional[ArenaMap25D], dt: float
    ) -> None:
        """Decay timers and detect §5.6.4.5 Highland / Highway / Tunnel terrain crossings."""
        if robot.terrain_leap_def_remaining_s > 0.0:
            robot.terrain_leap_def_remaining_s = max(0.0, robot.terrain_leap_def_remaining_s - dt)
            if robot.terrain_leap_def_remaining_s <= 0.0:
                robot.terrain_leap_def_buff = 0.0
                robot.terrain_leap_active_kinds = [
                    k for k in robot.terrain_leap_active_kinds if k == "tunnel_through" and robot.terrain_leap_cool_remaining_s > 0.0
                ]
        if robot.terrain_leap_cool_remaining_s > 0.0:
            robot.terrain_leap_cool_remaining_s = max(0.0, robot.terrain_leap_cool_remaining_s - dt)
            if robot.terrain_leap_cool_remaining_s <= 0.0:
                robot.terrain_leap_cool_mult = 1.0
                robot.terrain_leap_active_kinds = [
                    k for k in robot.terrain_leap_active_kinds if k != "tunnel_through" and robot.terrain_leap_def_remaining_s > 0.0
                ]

        if cad_arena is None or not robot.alive or robot.weakened:
            return
        t = self.match_time_s
        x, y, z = robot.x, robot.y, robot.z
        strict_mode = bool(self.config.strict_terrain_leap_crossing)
        can_climb_stairs = (not strict_mode) or (
            self._robot_active_terrain_mode(robot) not in ("tunnel_only", "flat_only")
        )

        # Detect which exact tunnel (0..5) robot is currently inside (if any)
        cur_tun_idx = -1
        if y >= 6.20 or y <= -3.00:
            for ti, (tx0, tx1, ty0, ty1) in enumerate(TUNNEL_BOUNDS):
                if tx0 <= x <= tx1 and ty0 <= y <= ty1:
                    cur_tun_idx = ti
                    break
        in_tun = cur_tun_idx >= 0

        # §5.6.4.5: "途中不能检测到其他场地交互模块卡" -> touching a tunnel cancels pending highland/highway crossings
        if strict_mode and in_tun:
            robot._leap_highland_low_t = -1e9
            robot._leap_highway_low_t = -1e9
            robot._leap_highland_side = 0
            robot._leap_highland_start_t = -1e9
            robot._leap_highland_mid_seen = False
            robot._leap_highway_side = 0
            robot._leap_highway_start_t = -1e9

        # 1) Highland Leap (高地跨越: complete bidirectional crossing of fortress-front 2-step stairs within 5s)
        if can_climb_stairs:
            if self.config.enable_strict_stair_physics:
                if 0.20 <= y <= 3.10:
                    on_low_floor = z <= 0.06 and 4.95 <= abs(x) <= 6.30
                    on_high_deck = z >= 0.27 and abs(x) <= 3.85
                    on_mid_stair = 3.95 <= abs(x) <= 4.90
                    if on_low_floor:
                        if (
                            robot._leap_highland_side == 1
                            and robot._leap_highland_mid_seen
                            and (t - robot._leap_highland_start_t) <= 5.0
                        ):
                            robot._leap_highland_side = 0
                            robot._leap_highland_start_t = -1e9
                            robot._leap_highland_mid_seen = False
                            self._grant_terrain_leap_buff(robot, "highland")
                        else:
                            robot._leap_highland_side = -1
                            robot._leap_highland_start_t = t
                            robot._leap_highland_mid_seen = False
                    elif on_high_deck:
                        if (
                            robot._leap_highland_side == -1
                            and robot._leap_highland_mid_seen
                            and (t - robot._leap_highland_start_t) <= 5.0
                        ):
                            robot._leap_highland_side = 0
                            robot._leap_highland_start_t = -1e9
                            robot._leap_highland_mid_seen = False
                            self._grant_terrain_leap_buff(robot, "highland")
                        else:
                            robot._leap_highland_side = 1
                            robot._leap_highland_start_t = t
                            robot._leap_highland_mid_seen = False
                    elif on_mid_stair:
                        if robot._leap_highland_side != 0 and (t - robot._leap_highland_start_t) <= 5.0:
                            robot._leap_highland_mid_seen = True
                elif (t - robot._leap_highland_start_t) > 5.0:
                    robot._leap_highland_side = 0
                    robot._leap_highland_mid_seen = False
            else:
                if z <= 0.12 and 4.65 <= abs(x) <= 6.20 and 0.25 <= y <= 3.00:
                    robot._leap_highland_low_t = t
                elif z >= 0.26 and abs(x) <= 4.10 and 0.20 <= y <= 3.10 and (t - robot._leap_highland_low_t) <= 5.0:
                    robot._leap_highland_low_t = -1e9
                    self._grant_terrain_leap_buff(robot, "highland")

        # 2) Highway Leap (公路跨越: complete bidirectional crossing of 1-step highway stairs within 3s)
        if can_climb_stairs and (not (strict_mode and in_tun)):
            x_lo, x_hi = (5.40, 6.18) if strict_mode else (5.00, 6.50)
            blue_low_hw = (z <= 0.08) and (x_lo <= x <= x_hi) and (5.60 <= y <= 7.05)
            red_low_hw = (z <= 0.08) and (-x_hi <= x <= -x_lo) and (-3.80 <= y <= -2.30)
            blue_hi_hw = (z >= 0.18) and (x_lo <= x <= x_hi + 0.05) and (7.05 <= y <= 8.20)
            red_hi_hw = (z >= 0.18) and (-(x_hi + 0.05) <= x <= -x_lo) and (-4.90 <= y <= -3.80)
            if self.config.enable_strict_stair_physics:
                if blue_low_hw or red_low_hw:
                    if robot._leap_highway_side == 1 and (t - robot._leap_highway_start_t) <= 3.0:
                        robot._leap_highway_side = 0
                        robot._leap_highway_start_t = -1e9
                        self._grant_terrain_leap_buff(robot, "highway")
                    else:
                        robot._leap_highway_side = -1
                        robot._leap_highway_start_t = t
                elif blue_hi_hw or red_hi_hw:
                    if robot._leap_highway_side == -1 and (t - robot._leap_highway_start_t) <= 3.0:
                        robot._leap_highway_side = 0
                        robot._leap_highway_start_t = -1e9
                        self._grant_terrain_leap_buff(robot, "highway")
                    else:
                        robot._leap_highway_side = 1
                        robot._leap_highway_start_t = t
            else:
                if blue_low_hw or red_low_hw:
                    robot._leap_highway_low_t = t
                elif (blue_hi_hw or red_hi_hw) and (t - robot._leap_highway_low_t) <= 3.0:
                    robot._leap_highway_low_t = -1e9
                    self._grant_terrain_leap_buff(robot, "highway")

        # 3) Tunnel Pass-Through (穿越隧道: enter one end -> interior -> exit OPPOSITE end within 3s -> 1.5x cool 120s)
        if in_tun:
            if not robot._leap_tunnel_was_inside or (strict_mode and robot._leap_tunnel_idx != cur_tun_idx):
                robot._leap_tunnel_was_inside = True
                robot._leap_tunnel_start_t = t
                robot._leap_tunnel_start_xy = (x, y)
                robot._leap_tunnel_idx = cur_tun_idx
                tx0, tx1, ty0, ty1 = TUNNEL_BOUNDS[cur_tun_idx]
                if cur_tun_idx < 4:  # X-oriented tunnel
                    robot._leap_tunnel_entry_side = -1 if x < 0.5 * (tx0 + tx1) else 1
                else:  # Y-oriented outpost-side tunnel (idx 4, 5)
                    robot._leap_tunnel_entry_side = -1 if y < 0.5 * (ty0 + ty1) else 1
        elif robot._leap_tunnel_was_inside:
            robot._leap_tunnel_was_inside = False
            dt_tun = t - robot._leap_tunnel_start_t
            ti = robot._leap_tunnel_idx
            entry_side = robot._leap_tunnel_entry_side
            robot._leap_tunnel_idx = -1
            robot._leap_tunnel_entry_side = 0
            if strict_mode and 0 <= ti < len(TUNNEL_BOUNDS):
                tx0, tx1, ty0, ty1 = TUNNEL_BOUNDS[ti]
                if ti < 4:
                    exit_side = -1 if x < 0.5 * (tx0 + tx1) else 1
                    axis_disp = abs(x - robot._leap_tunnel_start_xy[0])
                else:
                    exit_side = -1 if y < 0.5 * (ty0 + ty1) else 1
                    axis_disp = abs(y - robot._leap_tunnel_start_xy[1])
                # Must truly cross to the OPPOSITE end within 3.0s (same-side edge bouncing = 0 buff!)
                if dt_tun <= 3.0 and entry_side != 0 and exit_side == -entry_side and axis_disp >= 0.75:
                    # V11.3 anti-tunnel-ping-pong penalty: penalize bouncing back and forth through the
                    # SAME tunnel within 14s while healthy (hp >= 40%), discouraging fruitless tunnel looping.
                    if (
                        self.config.enable_v11_tactical_reward
                        and robot.robot_id == "blue_sentry"
                        and robot._leap_last_tunnel_idx == ti
                        and (t - robot._leap_last_tunnel_exit_t) <= 14.0
                        and (robot.hp / max(1.0, robot.max_hp)) >= 0.40
                    ):
                        self._step_ego_tunnel_pingpong_pen += 0.45
                    robot._leap_last_tunnel_idx = ti
                    robot._leap_last_tunnel_exit_t = t
                    self._grant_terrain_leap_buff(robot, "tunnel_through")
            else:
                dist_tun = math.hypot(x - robot._leap_tunnel_start_xy[0], y - robot._leap_tunnel_start_xy[1])
                if dt_tun <= 3.0 and dist_tun >= 0.55:
                    self._grant_terrain_leap_buff(robot, "tunnel_through")

    def _consume_ammo(self, shooter: RobotState) -> bool:
        """Consume fortress reserve ammo first (17mm=1, 42mm=10) then own ammo. Returns True if fired."""
        if (
            self.config.enable_fortress_mechanics
            and self.fortress_defender_id.get(shooter.team) == shooter.robot_id
        ):
            cost = 10 if shooter.role == "hero_engineer" else 1
            if self.fortress_reserve_ammo.get(shooter.team, 0) >= cost:
                self.fortress_reserve_ammo[shooter.team] -= cost
                return True
        if shooter.ammo <= 0:
            return False
        shooter.ammo -= 1
        return True

    def _can_fire_ammo(self, shooter: RobotState) -> bool:
        if shooter.ammo > 0:
            return True
        if (
            self.config.enable_fortress_mechanics
            and self.fortress_defender_id.get(shooter.team) == shooter.robot_id
        ):
            cost = 10 if shooter.role == "hero_engineer" else 1
            return self.fortress_reserve_ammo.get(shooter.team, 0) >= cost
        return False

    def _update_fortress_mechanics(self, dt: float) -> None:
        """RMUC 2027 §5.6.4.9 Bidirectional Fortress Capture (Base Bloom) & Defender Buff."""
        if not self.config.enable_fortress_mechanics:
            return
        self._fortress_attackers.clear()
        rad_sq = self.config.fortress_radius_m ** 2

        for def_team in ("blue", "red"):
            atk_team = "red" if def_team == "blue" else "blue"
            fx, fy = _semantic_anchor(self.arena, "fortress", def_team)

            # 1) Own Fortress Defense Buff: active when own outpost position is NOT controlled by own team
            own_outpost_lost = self.position_owner.get(f"{def_team}_outpost_pos") != def_team
            if not own_outpost_lost:
                self.fortress_defender_id[def_team] = None
                self.fortress_reserve_ammo[def_team] = 0
                self.fortress_reserve_granted[def_team] = 0
            else:
                # Check if current earliest defender is still alive & inside own fortress
                cur_def = self.fortress_defender_id.get(def_team)
                valid_cur = False
                if cur_def is not None:
                    r = self.robots.get(cur_def)
                    if r is not None and r.alive and ((r.x - fx) ** 2 + (r.y - fy) ** 2 <= rad_sq):
                        valid_cur = True
                if not valid_cur:
                    new_def = None
                    for rid in self._robot_order:
                        r = self.robots[rid]
                        if r.team == def_team and r.alive and ((r.x - fx) ** 2 + (r.y - fy) ** 2 <= rad_sq):
                            new_def = rid
                            break
                    self.fortress_defender_id[def_team] = new_def
                # Cumulative reserve-ammo grant: prevents 1-tick re-entry infinite refill AND updates live as Δ grows
                if self.fortress_defender_id[def_team] is not None:
                    delta_hp = max(0.0, self.config.base_max_hp - self.base_min_hp.get(def_team, self.config.base_max_hp))
                    target_grant = min(500, 100 + int(delta_hp // 15.0))
                    if target_grant > self.fortress_reserve_granted[def_team]:
                        self.fortress_reserve_ammo[def_team] += target_grant - self.fortress_reserve_granted[def_team]
                        self.fortress_reserve_granted[def_team] = target_grant

            # 2) Attack Enemy Fortress -> Open Base Armor ("基地开花"):
            # Requires match_time >= 180s AND defender's outpost position controlled by attacker
            can_attack_fortress = (
                self.match_time_s >= self.config.fortress_attack_unlock_s
                and self.position_owner.get(f"{def_team}_outpost_pos") == atk_team
            )
            if not can_attack_fortress:
                self.fortress_attack_progress_s[def_team] = 0.0
                self.fortress_attack_grace_s[def_team] = 0.0
                continue

            attackers_inside = [
                r
                for rid in self._robot_order
                for r in (self.robots[rid],)
                if r.team == atk_team and r.alive and ((r.x - fx) ** 2 + (r.y - fy) ** 2 <= rad_sq)
            ]
            if attackers_inside:
                if not self.base_armor_open[def_team]:
                    for ar in attackers_inside:
                        self._fortress_attackers.add(ar.robot_id)
                    self.fortress_attack_grace_s[def_team] = self.config.fortress_attack_grace_s
                    self.fortress_attack_progress_s[def_team] += dt
                    if self.fortress_attack_progress_s[def_team] >= self.config.fortress_attack_capture_s:
                        self.base_armor_open[def_team] = True
                        self.fortress_attack_progress_s[def_team] = self.config.fortress_attack_capture_s
                        self._fortress_attackers.difference_update(ar.robot_id for ar in attackers_inside)
            elif not self.base_armor_open[def_team] and self.fortress_attack_progress_s[def_team] > 0.0:
                # 3s grace retention paused while attacker dead/outside
                self.fortress_attack_grace_s[def_team] = max(0.0, self.fortress_attack_grace_s[def_team] - dt)
                if self.fortress_attack_grace_s[def_team] <= 0.0:
                    self.fortress_attack_progress_s[def_team] = 0.0

    def _update_gold_economy(self, dt: float) -> None:
        """RMUC 2027 §5.4 Official Gold Economy & Buff-Zone / Remote Ammo Purchasing."""
        if not self.config.enable_gold_economy:
            return
        # 1) Periodic natural Gold grants (Table 5-6)
        sched = self.config.natural_gold_schedule
        while self._natural_gold_idx < len(sched) and self.match_time_s >= sched[self._natural_gold_idx][0]:
            amt = float(sched[self._natural_gold_idx][1])
            self.team_gold["blue"] += amt
            self.team_gold["red"] += amt
            self.team_gold_earned["blue"] += amt
            self.team_gold_earned["red"] += amt
            self._natural_gold_idx += 1

        # 2) Passive Gold payouts from Heavy Robot Assembly (Table 5-12, every 10s)
        for team in ("blue", "red"):
            rate10 = self.team_assembly_gold_per_10s[team]
            if rate10 > 0.0:
                self._assembly_gold_timer_s[team] += dt
                while self._assembly_gold_timer_s[team] >= 10.0:
                    self._assembly_gold_timer_s[team] -= 10.0
                    self.team_gold[team] += rate10
                    self.team_gold_earned[team] += rate10

        lm = _build_arena_landmarks(self.arena)
        for rid in self._robot_order:
            r = self.robots[rid]
            if not r.alive:
                # §5.4.2 / §5.3.1: Dying before remote ammo/heal arrives cancels order without refund
                r.pending_remote_ammo = 0
                r.pending_remote_ammo_eta_s = -1.0
                r.pending_remote_heal_eta_s = -1.0
                continue

            # 3) Complete pending remote ammo & remote HP delivery after 6s delay
            if r.pending_remote_ammo > 0 and self.match_time_s >= r.pending_remote_ammo_eta_s:
                r.ammo = min(r.max_ammo, r.ammo + r.pending_remote_ammo)
                r.pending_remote_ammo = 0
                r.pending_remote_ammo_eta_s = -1.0
            if r.pending_remote_heal_eta_s >= 0.0 and self.match_time_s >= r.pending_remote_heal_eta_s:
                # §5.3.1 & Table 5-19: +60% Max HP * logistics factor λ (clamped to Max HP)
                prev_hp_rh = float(r.hp)
                heal_gain = 0.60 * r.max_hp * self._logistics_factor(r.team)
                r.hp = min(r.max_hp, r.hp + heal_gain)
                actual_rh = max(0.0, float(r.hp) - prev_hp_rh)
                r.pending_remote_heal_eta_s = -1.0
                if r.robot_id == "blue_sentry":
                    self._step_ego_preheal_landed = True
                    self._step_ego_preheal_actual_hp += actual_rh
                    self._episode_ego_preheal_effective_hp += actual_rh
                    if (self.match_time_s - float(r.last_damaged_time_s)) <= 3.5 and actual_rh >= 100.0:
                        self._step_ego_preheal_clutch_hp += actual_rh
                        self._episode_ego_preheal_clutch_hits += 1

            team = r.team
            sx, sy = lm[team]["supply"]
            bx, by = lm[team]["base"]
            ox, oy = lm[team]["outpost"]
            wx, wy = lm[team]["workbench"]
            in_supply = (r.x - sx) ** 2 + (r.y - sy) ** 2 <= 4.84
            in_base = (
                self.team_base_buff_disabled_s.get(team, 0.0) <= 0.0
                and (r.x - bx) ** 2 + (r.y - by) ** 2 <= 2.25
            )
            in_own_outpost = (
                self.team_outpost_buff_disabled_s.get(team, 0.0) <= 0.0
                and self._is_base_shielded(team)
                and (r.x - ox) ** 2 + (r.y - oy) ** 2 <= 4.84
            )
            in_highground = self._is_on_own_highground(r)
            in_workbench = (r.role == "hero_engineer") and ((r.x - wx) ** 2 + (r.y - wy) ** 2 <= 6.25)
            at_exchange_zone = in_supply or in_base or in_own_outpost or in_highground or in_workbench

            # 4) Sentry free Supply ammo (+100 per elapsed minute, cumulative, §5.4.2)
            if r.role == "sentry" and in_supply:
                eligible_grants = int(self.match_time_s // max(1.0, self.config.sentry_free_supply_ammo_interval_s))
                unclaimed = eligible_grants - self.sentry_free_ammo_claimed[team]
                if unclaimed > 0:
                    add_free = unclaimed * self.config.sentry_free_supply_ammo_amount
                    r.ammo = min(r.max_ammo, r.ammo + add_free)
                    self.sentry_free_ammo_claimed[team] = eligible_grants

            # 5) Non-remote buff-zone Gold -> Ammo exchange (17mm: 10G/10, 42mm: 10G/1)
            if at_exchange_zone:
                if r.role == "hero_engineer":
                    if (r.launcher_unlocked or r.phase != HeroEngineerPhase.MINING) and r.ammo < 35:
                        need = min(45 - r.ammo, r.max_ammo - r.ammo, self.config.ammo_42mm_team_buy_cap - self.team_42mm_bought[team])
                        afford = int(self.team_gold[team] // 10.0)
                        buy = min(need, afford)
                        if buy > 0:
                            self.team_gold[team] -= 10.0 * buy
                            self.team_42mm_bought[team] += buy
                            r.ammo += buy
                else:
                    target_ammo = 180 if r.role == "standard" else 200
                    trigger_ammo = 100 if r.role == "standard" else 120
                    if r.ammo < trigger_ammo:
                        cap_left = self.config.ammo_17mm_team_buy_cap - self.team_17mm_bought[team]
                        need_batches = min((target_ammo - r.ammo) // 10, (r.max_ammo - r.ammo) // 10, cap_left // 10)
                        afford_batches = int(self.team_gold[team] // 10.0)
                        batches = min(need_batches, afford_batches)
                        if batches > 0:
                            rounds = batches * 10
                            self.team_gold[team] -= 10.0 * batches
                            self.team_17mm_bought[team] += rounds
                            r.ammo += rounds
            # 6) Remote Gold -> Ammo exchange when out of combat >= 6s (17mm: 150G/100, 42mm: 150G/10, 6s delay)
            # Skip wasteful 150G remote order if the robot is already nearly at own Supply to restock for 100G.
            elif (
                r.pending_remote_ammo == 0
                and (self.match_time_s - r.last_damaged_time_s) >= 6.0
                and ((r.x - sx) ** 2 + (r.y - sy) ** 2 > 64.0)
            ):
                if r.role == "hero_engineer" and r.phase == HeroEngineerPhase.COMBAT and r.ammo <= 5:
                    if (
                        self.team_gold[team] >= 150.0
                        and self.team_42mm_bought[team] + 10 <= self.config.ammo_42mm_team_buy_cap
                    ):
                        self.team_gold[team] -= 150.0
                        self.team_42mm_bought[team] += 10
                        r.pending_remote_ammo = 10
                        r.pending_remote_ammo_eta_s = self.match_time_s + self.config.remote_ammo_delay_s
                elif r.role == "standard" and r.ammo <= 25:
                    if (
                        self.team_gold[team] >= 150.0
                        and self.team_17mm_bought[team] + 100 <= self.config.ammo_17mm_team_buy_cap
                    ):
                        self.team_gold[team] -= 150.0
                        self.team_17mm_bought[team] += 100
                        r.pending_remote_ammo = 100
                        r.pending_remote_ammo_eta_s = self.match_time_s + self.config.remote_ammo_delay_s
                elif r.role == "sentry" and r.ammo <= 40:
                    if (
                        self.team_gold[team] >= 150.0
                        and self.team_17mm_bought[team] + 100 <= self.config.ammo_17mm_team_buy_cap
                    ):
                        self.team_gold[team] -= 150.0
                        self.team_17mm_bought[team] += 100
                        r.pending_remote_ammo = 100
                        r.pending_remote_ammo_eta_s = self.match_time_s + self.config.remote_ammo_delay_s

            # 7) §5.3.1 Remote Gold -> HP exchange when strictly out of combat >= 6s (6s delay, +60% Max HP * λ)
            # Never auto-buy remote HP while weakened, inside any free-heal zone (supply or controlled outpost),
            # returning to free supply, or for any sentry whose policy actually owns the V12 Pre-Heal head.
            npc_ctrl_rh = self.npc_controllers.get(team)
            npc_retreating_supply = bool(
                npc_ctrl_rh is not None
                and r.robot_id in npc_ctrl_rh._units
                and npc_ctrl_rh._units[r.robot_id].intent in ("retreat_supply", "retreat_weakened")
            )
            skip_auto_rh_v12 = bool(
                self.config.enable_v12_preheal_action
                and r.role == "sentry"
                and self._team_has_preheal_head.get(team, False)
            )
            if (
                (not skip_auto_rh_v12)
                and (not in_supply)
                and (not self._is_in_free_heal_zone(r))
                and (not r.weakened)
                and (not r.needs_supply_heal)
                and (not npc_retreating_supply)
                and ((r.x - sx) ** 2 + (r.y - sy) ** 2 > 64.0)
                and r.pending_remote_heal_eta_s < 0.0
                and r.hp < 0.50 * r.max_hp
                and self._is_out_of_combat(r)
                and self.team_gold[team] >= self.remote_heal_cost() + 180.0
            ):
                self.try_remote_heal(r)

    def remote_heal_cost(self) -> float:
        """§5.4.1 Table 5-7: Remote HP exchange cost = 50 + ceil((elapsed_s / 60) * 20) Gold."""
        return 50.0 + float(math.ceil((max(0.0, self.match_time_s) / 60.0) * 20.0))

    def buyback_cost(self, robot: RobotState) -> float:
        """§5.4.1 Table 5-7: Instant respawn (buyback) cost = ceil(elapsed_s / 60) * 80 + robot_level * 20 Gold."""
        lv = 1 if robot.role == "sentry" else max(1, int(robot.level))
        return float(math.ceil(max(1e-6, self.match_time_s) / 60.0) * 80 + lv * 20)

    def try_remote_heal(self, robot: RobotState) -> bool:
        """§5.3.1 Schedule a 6s-delayed remote HP exchange (+60% Max HP * λ) if strictly OOC >= 6s and gold suffices."""
        if (
            not self.config.enable_gold_economy
            or not robot.alive
            or robot.weakened
            or robot.pending_remote_heal_eta_s >= 0.0
            or not self._is_out_of_combat(robot)
        ):
            return False
        cost = self.remote_heal_cost()
        if self.team_gold.get(robot.team, 0.0) < cost:
            return False
        self.team_gold[robot.team] -= cost
        robot.pending_remote_heal_eta_s = self.match_time_s + 6.0
        return True

    def try_buyback_respawn(self, robot: RobotState) -> bool:
        """§5.3.2 & Table 5-7: Spend Gold for instant respawn (100% HP, 3s weakened+invuln, 4s 2x power<=200W)."""
        if not self.config.enable_gold_economy or robot.alive:
            return False
        cost = self.buyback_cost(robot)
        if self.team_gold.get(robot.team, 0.0) < cost:
            return False
        self.team_gold[robot.team] -= cost
        robot.alive = True
        robot.hp = float(robot.max_hp)
        robot.heat = 0.0
        robot.weakened = True
        robot.needs_supply_heal = False
        robot.respawn_invuln_remaining_s = 3.0
        robot.respawn_invuln_elapsed_s = 0.0
        robot.respawn_progress_s = 0.0
        robot.respawn_required_s = 0.0
        robot.buyback_count += 1
        robot.respawn_count += 1
        robot.respawn_power_boost_s = 4.0
        robot.radar_mark_x = 0.0  # §5.7.4: P preserved on respawn, x reset to 0
        robot.is_spinning = False
        self._reset_robot_nav_state(robot, clear_damage_history=True)
        return True

    def is_radar_countered(self, team: str) -> bool:
        """§5.7.4 Radar electromagnetic wave counter: when team's imposed interference difficulty exceeds
        the opponent's, team's radar marking produces NO vulnerability and NO Double-Vuln accumulation."""
        if not self.config.enable_radar_electromagnetic_wave:
            return False
        other = "red" if team == "blue" else "blue"
        return int(self.team_jam_difficulty.get(team, 1)) > int(self.team_jam_difficulty.get(other, 1))

    def _update_radar_electromagnetic_wave(self, dt: float) -> None:
        """§5.7.4 Advance radar 6-char interference key parsing (raising enemy jam difficulty 1->2->3)
        and smooth 5s-window info-wave SDR reception status."""
        if not self.config.enable_radar_electromagnetic_wave:
            return
        for team in ("blue", "red"):
            enemy = "red" if team == "blue" else "blue"
            if self.is_radar_countered(enemy):
                self.team_radar_counter_time_s[team] += dt
            if not self.team_has_radar_comms.get(team, True):
                self.team_radar_info_wave_active[team] = False
                continue
            sched = self._radar_key_parse_schedule.get(team, [])
            if sched and self.team_radar_key_parses[team] < 2:
                diff_delay = 0.0 if self.team_jam_difficulty[team] <= 1 else (25.0 if self.team_jam_difficulty[team] == 2 else 60.0)
                if self.match_time_s >= sched[0] + diff_delay:
                    sched.pop(0)
                    self.team_radar_key_parses[team] += 1
                    self.team_jam_difficulty[enemy] = min(3, self.team_jam_difficulty[enemy] + 1)

        self._radar_wave_window_accum_s += dt
        if self._radar_wave_window_accum_s >= 5.0 - 1e-9:
            self._radar_wave_window_accum_s -= 5.0
            for team in ("blue", "red"):
                tp = self.match_capability_profile.teams.get(team) if self.match_capability_profile is not None else None
                has_iw = bool(tp.radar_has_info_wave) if tp is not None else True
                if (not self.team_has_radar_comms.get(team, True)) or (not has_iw):
                    self.team_radar_info_wave_active[team] = False
                else:
                    jam_lv = int(self.team_jam_difficulty.get(team, 1))
                    uptime = 0.98 if jam_lv <= 1 else (0.85 if jam_lv == 2 else 0.65)
                    self.team_radar_info_wave_active[team] = bool(float(self._radar_wave_rng.random()) < uptime)

    def radar_vulnerability_for(self, robot: RobotState) -> float:
        """§5.7.4 Table 5-30: Return radar vulnerability bonus (0.15/0.20, doubled to 0.30/0.40 when active)."""
        p = float(robot.radar_mark_p)
        if p < 100.0:
            return 0.0
        enemy_team = "red" if robot.team == "blue" else "blue"
        if self.is_radar_countered(enemy_team):
            return 0.0
        base = 0.20 if p >= 120.0 else 0.15
        if self.team_radar_double_vuln_remaining_s.get(enemy_team, 0.0) > 0.0:
            return base * 2.0
        return base

    def trigger_radar_double_vuln(self, team: str) -> bool:
        """§5.7.4 Consume 1 Double Vulnerability chance (max 2/match) for 30s of 2x radar vulnerability."""
        if (
            self.team_radar_double_vuln_chances.get(team, 0) <= 0
            or self.team_radar_double_vuln_used.get(team, 0) >= 2
            or self.team_radar_double_vuln_remaining_s.get(team, 0.0) > 0.0
        ):
            return False
        self.team_radar_double_vuln_chances[team] -= 1
        self.team_radar_double_vuln_used[team] += 1
        self.team_radar_double_vuln_remaining_s[team] = 30.0
        return True

    def _update_radar_marking(self, dt: float) -> None:
        """§5.7.4 Table 5-29/5-30: 5 Hz radar tracking, vulnerability progress P in [0,150] & Double Vulnerability."""
        if not self.config.enable_dart_blindness:
            return
        self._update_radar_electromagnetic_wave(dt)
        for team in ("blue", "red"):
            if self.team_radar_double_vuln_remaining_s[team] > 0.0:
                self.team_radar_double_vuln_remaining_s[team] = max(
                    0.0, self.team_radar_double_vuln_remaining_s[team] - dt
                )
        self._radar_tick_accum_s += dt
        if self._radar_tick_accum_s < 0.2 - 1e-9:
            return
        ticks = int(self._radar_tick_accum_s // 0.2)
        self._radar_tick_accum_s -= 0.2 * ticks
        tick_dt = 0.2 * ticks
        cad_arena = self.arena if isinstance(self.arena, ArenaMap25D) else None

        for team in ("blue", "red"):
            enemy = "red" if team == "blue" else "blue"
            has_radar = self.team_has_radar_comms.get(team, True)
            tp = self.match_capability_profile.teams.get(team) if self.match_capability_profile is not None else None
            acc_p = float(tp.radar_acc_prob) if tp is not None else 0.68
            semi_p = float(tp.radar_semi_prob) if tp is not None else 0.18
            dv_prob = float(tp.radar_double_vuln_prob) if tp is not None else 0.75
            dv_delay = float(tp.radar_double_vuln_delay_s) if tp is not None else 8.0
            radar_active = has_radar and (acc_p > 0.0 or semi_p > 0.0)
            any_enemy_vuln = False
            any_enemy_in_combat = False
            for rid in self._robot_order:
                r = self.robots[rid]
                if r.team != enemy:
                    continue
                if not r.alive:
                    continue
                for _ in range(ticks):
                    if not radar_active:
                        # Data interruption or offline radar -> error decay
                        r.radar_mark_x = (r.radar_mark_x - 0.8) if r.radar_mark_x < 0.0 else -0.8
                    else:
                        in_tunnel = bool(cad_arena is not None and cad_arena.is_in_tunnel(r.x, r.y))
                        if in_tunnel:
                            # Roofed tunnel occludes overhead radar camera
                            r.radar_mark_x = (r.radar_mark_x - 0.8) if r.radar_mark_x < 0.0 else -0.8
                        else:
                            u = float(self._radar_rng.random())
                            if u < acc_p:
                                r.radar_mark_x = (r.radar_mark_x + 1.0) if r.radar_mark_x > 0.0 else 1.0
                            elif u < acc_p + semi_p:
                                r.radar_mark_x = (r.radar_mark_x + 0.5) if r.radar_mark_x > 0.0 else 0.5
                            else:
                                r.radar_mark_x = (r.radar_mark_x - 0.8) if r.radar_mark_x < 0.0 else -0.8
                    r.radar_mark_p = float(min(150.0, max(0.0, r.radar_mark_p + r.radar_mark_x)))
                if r.radar_mark_p >= 100.0:
                    any_enemy_vuln = True
                    if (self.match_time_s - r.last_damaged_time_s) <= 4.0:
                        any_enemy_in_combat = True
            if any_enemy_vuln and (not self.is_radar_countered(team)):
                self.team_radar_vuln_accum_s[team] += tick_dt
                total_earned = min(2, int(self.team_radar_vuln_accum_s[team] // 60.0))
                already_granted = self.team_radar_double_vuln_used[team] + self.team_radar_double_vuln_chances[team]
                if total_earned > already_granted:
                    self.team_radar_double_vuln_chances[team] += total_earned - already_granted
                    if self.team_radar_double_vuln_ready_s[team] < 0.0:
                        if float(self._radar_rng.random()) < dv_prob:
                            jitter = float(self._radar_rng.uniform(0.0, dv_delay)) if dv_delay > 0.0 else 0.0
                            self.team_radar_double_vuln_ready_s[team] = self.match_time_s + jitter
                        else:
                            # Weak/unresponsive radar misses this double-vulnerability window
                            self.team_radar_double_vuln_ready_s[team] = 1e9
            # Auto-trigger Double Vulnerability once team's calibrated response delay has elapsed
            if (
                self.team_radar_double_vuln_chances[team] > 0
                and self.team_radar_double_vuln_remaining_s[team] <= 0.0
                and self.team_radar_double_vuln_ready_s[team] >= 0.0
                and self.match_time_s >= self.team_radar_double_vuln_ready_s[team]
                and (any_enemy_in_combat or self.team_radar_double_vuln_chances[team] >= 2)
            ):
                if self.trigger_radar_double_vuln(team):
                    self.team_radar_double_vuln_ready_s[team] = -1.0

    def _sample_rune_channel_duration_s(self, team: str, *, is_large: bool) -> float:
        """Sample realistic per-team Small/Large Power Rune activation duration (s).

        Calibrated to RMUC 2027 §5.6.3 (5-arm single-blade Small Rune; 5-group dual-blade Large Rune
        with mandatory 1.0s second-blade window + up to 0.2s blackout) and DJI RMUC 2026 148-team
        open-source `robot_data.json`: stronger teams activate faster, weaker teams slower (and may
        exceed the 20s official window on Large Rune).
        """
        if not self.config.enable_realistic_rune_duration:
            return float(self.config.large_rune_channel_s if is_large else self.config.opening_rune_channel_s)

        tp = (
            self.match_capability_profile.teams.get(team)
            if self.match_capability_profile is not None
            else None
        )
        # Compute team rune capability index s in [0.0, 1.0] from empirical profile
        p_norm = 0.50
        h_norm = 0.50
        v_norm = 0.55
        if tp is not None:
            p_norm = float(np.clip((float(tp.big_rune_activation_prob) - 0.18) / (0.90 - 0.18), 0.0, 1.0))
            rp2 = tp.robots.get(f"{team}_standard_2")
            rp1 = tp.robots.get(f"{team}_standard")
            rp = rp2 if rp2 is not None else rp1
            hit_mult = float(rp.non_spin_hit_mult) if rp is not None else 1.0
            h_norm = float(np.clip((hit_mult - 0.72) / (1.32 - 0.72), 0.0, 1.0))
            vt = rp.vision_tier if rp is not None else tp.vision_tier
            v_norm = {"weak": 0.15, "mid": 0.55, "strong": 0.90}.get(str(vt), 0.55)

        rng = self._large_rune_rng if is_large else self._small_rune_rng
        if not is_large:
            lo, hi = self.config.small_rune_channel_range_s
            skill = float(np.clip(0.45 * h_norm + 0.35 * v_norm + 0.20 * p_norm, 0.0, 1.0))
            mean_s = 14.0 - 7.0 * skill  # strong ~7.7s, mid/IMCA ~9.8s, weak ~13.3s
            jitter = float(rng.uniform(-1.8, 2.2))
            return float(np.clip(mean_s + jitter, lo, hi))
        else:
            lo, hi = self.config.large_rune_channel_range_s
            skill = float(np.clip(0.65 * p_norm + 0.20 * h_norm + 0.15 * v_norm, 0.0, 1.0))
            mean_s = 19.5 - 10.0 * skill  # strong ~10.5s, mid/IMCA ~13.0s, weak ~18.5s (may >20s timeout)
            jitter = float(rng.uniform(-2.0, 2.8))
            return float(np.clip(mean_s + jitter, lo, hi))

    def is_opening_rune_active(self, team: str) -> bool:
        """Whether `team`'s opening Small Power Rune is currently open for channeling/triggering."""
        if (not self.team_opening_rune_enabled.get(team, False)) or self.rune_activated.get(team, False):
            return False
        if not self.config.enable_realistic_rune_duration:
            return bool(self.match_time_s <= self.config.opening_rune_window_s)
        if self.small_rune_expired.get(team, False):
            return False
        if self.small_rune_window_remaining_s.get(team, 0.0) > 0.0:
            return True
        return bool(self.match_time_s <= self.config.opening_rune_trigger_deadline_s)

    def _update_large_rune(self, dt: float) -> None:
        """RMUC 2027 §5.6.3 Large Power Rune (unlocks at 3:00, 4:15, 5:30; Table 5-22/5-23 buffs)."""
        if not self.config.enable_large_rune:
            return
        triggers = self.config.large_rune_trigger_times_s
        while self.large_rune_granted_idx < len(triggers) and self.match_time_s >= triggers[self.large_rune_granted_idx]:
            self.large_rune_tokens["blue"] += 1
            self.large_rune_tokens["red"] += 1
            self.large_rune_granted_idx += 1

        for team in ("blue", "red"):
            if self.large_rune_buff_remaining_s[team] > 0.0:
                self.large_rune_buff_remaining_s[team] = max(0.0, self.large_rune_buff_remaining_s[team] - dt)
                if self.large_rune_buff_remaining_s[team] <= 0.0:
                    self.large_rune_atk_mult[team] = 1.0
                    self.large_rune_def_buff[team] = 0.0
                    self.large_rune_cool_mult[team] = 1.0
                continue

            if self.large_rune_tokens[team] <= 0:
                continue

            # Pick channeling infantry (prefer standard_2, fallback to standard)
            cand = self.robots.get(f"{team}_standard_2")
            if cand is None or not cand.alive:
                cand = self.robots.get(f"{team}_standard")
            if cand is None or not cand.alive:
                if self.large_rune_window_remaining_s[team] > 0.0:
                    self.large_rune_window_remaining_s[team] = max(0.0, self.large_rune_window_remaining_s[team] - dt)
                    if self.large_rune_window_remaining_s[team] <= 0.0:
                        self.large_rune_channel_progress_s[team] = 0.0
                        self.large_rune_tokens[team] = max(0, self.large_rune_tokens[team] - 1)
                continue

            rx, ry = self._opening_rune_point(team)
            in_zone = (cand.x - rx) ** 2 + (cand.y - ry) ** 2 <= 2.25
            if in_zone and self.large_rune_window_remaining_s[team] <= 0.0:
                self.large_rune_window_remaining_s[team] = self.config.large_rune_window_s
                if self.config.enable_realistic_rune_duration:
                    self.large_rune_target_channel_s[team] = self._sample_rune_channel_duration_s(team, is_large=True)

            if self.large_rune_window_remaining_s[team] > 0.0:
                self.large_rune_window_remaining_s[team] = max(0.0, self.large_rune_window_remaining_s[team] - dt)
                if in_zone:
                    tp_r = (
                        self.match_capability_profile.teams.get(team)
                        if (self.config.enable_v10_empirical_profiles and self.match_capability_profile is not None)
                        else None
                    )
                    if self.config.enable_realistic_rune_duration:
                        self.large_rune_channel_progress_s[team] += dt
                        target_s = float(self.large_rune_target_channel_s.get(team, self.config.large_rune_channel_s))
                    else:
                        chan_rate = 1.0
                        if tp_r is not None:
                            chan_rate = float(0.45 + 0.78 * float(tp_r.big_rune_activation_prob))
                        self.large_rune_channel_progress_s[team] += dt * chan_rate
                        target_s = float(self.config.large_rune_channel_s)
                    if self.large_rune_channel_progress_s[team] >= target_s:
                        # Activated! Sample ring score tier per official Table 5-22 & 5-23
                        u = float(self._large_rune_rng.random())
                        if tp_r is not None:
                            ring_shift = float(np.clip((float(tp_r.big_rune_avg_ring) - 4.0) * 0.07, -0.18, 0.18))
                            u = float(np.clip(u + ring_shift, 0.0, 0.999))
                        if u < 0.20:
                            atk, df, cl, dur = 1.5, 0.25, 2.0, 35.0
                        elif u < 0.65:
                            atk, df, cl, dur = 2.0, 0.25, 2.0, 40.0
                        elif u < 0.90:
                            atk, df, cl, dur = 2.0, 0.25, 3.0, 45.0
                        else:
                            atk, df, cl, dur = 3.0, 0.50, 5.0, 50.0
                        self.large_rune_atk_mult[team] = atk
                        self.large_rune_def_buff[team] = df
                        self.large_rune_cool_mult[team] = cl
                        self.large_rune_buff_remaining_s[team] = dur
                        self.large_rune_channel_progress_s[team] = 0.0
                        self.large_rune_window_remaining_s[team] = 0.0
                        self.large_rune_tokens[team] = max(0, self.large_rune_tokens[team] - 1)
                        # §5.6.3: Large Power Rune activation splits 750 XP across the team's alive Infantry
                        self._distribute_team_infantry_xp(team, 750.0)
                if self.large_rune_window_remaining_s[team] <= 0.0 and self.large_rune_buff_remaining_s[team] <= 0.0:
                    # Window expired without completing activation -> consume token
                    self.large_rune_channel_progress_s[team] = 0.0
                    self.large_rune_tokens[team] = max(0, self.large_rune_tokens[team] - 1)

    def _heavy_combat_target(self, team: str) -> Tuple[float, float]:
        """Combat-phase destination for Heavy Robot (Utility AI in V9; 50% lob vs 50% frontline in V8)."""
        if self.config.enable_utility_npc_ai and team in self.npc_controllers:
            return self.npc_controllers[team].select_heavy_combat_target(self)
        if not self.config.enable_heavy_base_lob:
            return self._safe_central_point(team)
        he = self.robots[f"{team}_hero_engineer"]
        enemy_team = "red" if team == "blue" else "blue"
        enemy_outpost_hp = self.red_outpost_hp if team == "blue" else self.blue_outpost_hp

        if self.team_heavy_lob_enabled.get(team, False):
            # If enemy base is still 100% protected by Full Outpost Control, first help break enemy outpost
            if self._is_base_shielded(enemy_team):
                if self.config.enable_outpost_attack and self.is_enemy_outpost_active(team):
                    ox, oy = _objective_physical_center(self.arena, "outpost", enemy_team)
                    sign = 1.0 if team == "blue" else -1.0
                    cand = _snap_to_navigable(self.arena, ox + sign * 3.0, oy)
                    if not self.is_in_restricted_zone(team, *cand):
                        return cand
                return _semantic_anchor(self.arena, "central_highland", team)
            # Enemy base is vulnerable -> V12.7 dynamic lob spot: start at highest-accuracy B2/R2 (idx=1);
            # switch B2 -> B1 (idx=0) on 1st harassment, fall back to farthest B3/R3 (idx=2) after >=2 harassments.
            can_climb_b3 = getattr(he, "post_barrel_terrain_mode", "stairs_only") != "flat_only"
            spot_idx = self.team_heavy_lob_spot_idx.get(team, 1)
            if not can_climb_b3 and spot_idx >= 2:
                spot_idx = 1
                self.team_heavy_lob_spot_idx[team] = 1
            if spot_idx in (0, 1) and he.hp < 0.65 * he.max_hp and (self.match_time_s - self.team_heavy_lob_harass_last_t.get(team, -1e9)) >= 8.0:
                self.team_heavy_lob_harass_count[team] = self.team_heavy_lob_harass_count.get(team, 0) + 1
                self.team_heavy_lob_harass_last_t[team] = self.match_time_s
                if self.team_heavy_lob_harass_count[team] >= 2 and can_climb_b3:
                    spot_idx = 2
                else:
                    spot_idx = 1 - spot_idx
                self.team_heavy_lob_spot_idx[team] = spot_idx
            spots = _heavy_lob_spots(self.arena, team)
            return spots[spot_idx % len(spots)]

        # Frontline heavy: break enemy outpost -> capture enemy fortress (bloom base!) -> attack open base -> central
        if self.config.enable_outpost_attack and self.is_enemy_outpost_active(team):
            ox, oy = _objective_physical_center(self.arena, "outpost", enemy_team)
            sign = 1.0 if team == "blue" else -1.0
            cand = _snap_to_navigable(self.arena, ox + sign * 3.1, oy)
            if not self.is_in_restricted_zone(team, *cand):
                return cand
        if (
            self.config.enable_fortress_mechanics
            and self.match_time_s >= self.config.fortress_attack_unlock_s
            and self.position_owner.get(f"{enemy_team}_outpost_pos") == team
            and not self.base_armor_open.get(enemy_team, False)
            and he.hp >= 0.35 * he.max_hp
        ):
            return self._apply_safety_shield(team, *_semantic_anchor(self.arena, "enemy_fortress", team))
        if self.config.enable_fortress_mechanics and self.base_armor_open.get(enemy_team, False):
            return _semantic_anchor(self.arena, "enemy_fortress", team)
        return _semantic_anchor(self.arena, "central_highland", team)

    def _heavy_base_lob_hit_probability(self, shooter: RobotState) -> float:
        """Heavy 42mm base-lobbing accuracy: exp(16m=70%, 21m=20%) * cos(angle)^1.5 + 10% boost."""
        enemy_team = "red" if shooter.team == "blue" else "blue"
        bx, by = _objective_physical_center(self.arena, "base", enemy_team)
        dx = bx - shooter.x
        dy = by - shooter.y
        dist = math.hypot(dx, dy)
        ang = math.atan2(abs(dy), max(1e-6, abs(dx)))
        k_exp = math.log(0.70 / 0.20) / 5.0
        if dist >= 16.0:
            base_p = 0.70 * math.exp(-k_exp * (dist - 16.0))
        else:
            base_p = min(0.82, 0.70 + 0.04 * (16.0 - dist))
        prob = base_p * (math.cos(ang) ** 1.5) + float(self.config.heavy_lob_hit_bonus)
        if self.config.enable_v10_empirical_profiles and self.match_capability_profile is not None:
            tp_l = self.match_capability_profile.teams.get(shooter.team)
            if tp_l is not None:
                prob *= float(tp_l.heavy_lob_acc_mult)
        prob *= self._episode_hit_prob_mult
        if math.hypot(shooter.vx, shooter.vy) > 0.25:
            prob *= 0.50
        return float(min(0.92, max(0.05, prob)))

    def can_heavy_lob_enemy_base(self, shooter: RobotState) -> bool:
        """Check if a combat heavy robot in lobbing mode is stationed at its lob spot with vulnerable base."""
        if (
            not self.config.enable_heavy_base_lob
            or shooter.role != "hero_engineer"
            or shooter.phase != HeroEngineerPhase.COMBAT
            or not shooter.alive
            or not self.team_heavy_lob_enabled.get(shooter.team, False)
        ):
            return False
        enemy_team = "red" if shooter.team == "blue" else "blue"
        enemy_base_hp = self.red_base_hp if shooter.team == "blue" else self.blue_base_hp
        if enemy_base_hp <= 0.0 or self._is_base_shielded(enemy_team):
            return False
        spots = _heavy_lob_spots(self.arena, shooter.team)
        sx, sy = spots[self.team_heavy_lob_spot_idx.get(shooter.team, 0) % len(spots)]
        return math.hypot(shooter.x - sx, shooter.y - sy) <= 1.25

    def can_flat_attack_enemy_base(self, shooter: RobotState) -> bool:
        """Check if a ground robot can flat-fire at enemy base within combat range & 3D LOS."""
        if not self.config.enable_fortress_mechanics or not shooter.alive:
            return False
        if shooter.role == "hero_engineer" and shooter.phase != HeroEngineerPhase.COMBAT:
            return False
        enemy_team = "red" if shooter.team == "blue" else "blue"
        enemy_base_hp = self.red_base_hp if shooter.team == "blue" else self.blue_base_hp
        if enemy_base_hp <= 0.0 or self._is_base_shielded(enemy_team):
            return False
        if self.config.require_base_open_for_flat_attack and not self.base_armor_open.get(enemy_team, False):
            return False
        bx, by = _objective_physical_center(self.arena, "base", enemy_team)
        dist = math.hypot(bx - shooter.x, by - shooter.y)
        if dist > self._combat_range(shooter):
            return False
        # Aim at exterior base armor face (~1.15m from center) so CAD base roof doesn't self-occlude LOS
        if isinstance(self.arena, ArenaMap25D) and dist > 1.25:
            ux, uy = (bx - shooter.x) / dist, (by - shooter.y) / dist
            tx, ty = bx - ux * 1.15, by - uy * 1.15
        else:
            tx, ty = bx, by
        return _arena_has_los(
            self.arena,
            shooter.x,
            shooter.y,
            shooter.z + self._role_gun_height_m(shooter.role),
            tx,
            ty,
            0.85,
        )

    def _is_robot_invulnerable(self, target: RobotState) -> bool:
        """Official RMUC 2027 invulnerability states: §5.3.2 respawn, §5.6.4.7 assembly, §5.6.4.8 heavy supply."""
        if target.respawn_invuln_remaining_s > 0.0:
            return True
        if target.role == "hero_engineer":
            if (
                self.config.heavy_single_trip_assembly
                and target.phase == HeroEngineerPhase.MINING
                and target.mining_shuttle_leg == "deliver"
                and target.assembly_invuln_used_s < self.config.heavy_assembly_invuln_per_level_s
            ):
                ax, ay = _assembly_core_point(self.arena, target.team)
                if math.hypot(target.x - ax, target.y - ay) <= 1.6:
                    return True
            if self.config.enable_assembly_restricted_zone or self.config.heavy_use_total_mining_target:
                sx, sy = _semantic_anchor(self.arena, "supply", target.team)
                if math.hypot(target.x - sx, target.y - sy) < 2.2:
                    return True
        return False

    # RMUC 2027 Table 5-12: first completion of assembly level N -> Heavy robot level / team level cap
    HEAVY_LEVEL_BY_ASSEMBLY: Dict[int, int] = {1: 5, 2: 7, 3: 10, 4: 10}
    TEAM_LEVEL_CAP_BY_ASSEMBLY: Dict[int, int] = {0: 5, 1: 5, 2: 7, 3: 10, 4: 10}

    def _apply_heavy_assembly_level_progression(self, he: RobotState, team: str) -> None:
        """Table 5-12: raise Heavy level (5/7/10) and unlock team level cap (5 -> 7 -> 10), then re-level infantry."""
        lv = int(he.assembly_level)
        he.level = max(int(he.level), self.HEAVY_LEVEL_BY_ASSEMBLY.get(lv, int(he.level)))
        new_cap = self.TEAM_LEVEL_CAP_BY_ASSEMBLY.get(lv, 10)
        if new_cap > self.team_level_cap.get(team, 5):
            self.team_level_cap[team] = new_cap
            for r in self.robots.values():
                if r.team == team and r.role == "standard":
                    self._refresh_infantry_level(r)

    def _distribute_team_infantry_xp(self, team: str, total_xp: float) -> None:
        """Split `total_xp` evenly across the team's alive Infantry (rounded to 0.1 per official convention)."""
        alive_std = [r for r in self.robots.values() if r.team == team and r.role == "standard" and r.alive]
        if not alive_std or total_xp <= 0.0:
            return
        share = round(float(total_xp) / len(alive_std), 1)
        for r in alive_std:
            self._grant_infantry_xp(r, share)

    def _grant_infantry_xp(self, robot: RobotState, xp_delta: float) -> None:
        """Apply RMUC 2027 §5.5.1 / §5.5.2 infantry experience & level-up (Tables 5-15, 5-17, 5-18)."""
        if (not self.config.enable_capability_profiles) or robot.role != "standard" or xp_delta <= 0.0:
            return
        xp_delta = float(xp_delta)
        # §5.6.3: during an active Small Power Rune buff, infantry earn +100% XP (<=1200 bonus per activation per team)
        team = robot.team
        if self.rune_buff_remaining_s.get(team, 0.0) > 0.0 and self.team_dart_buff_suppressed_s.get(team, 0.0) <= 0.0:
            room = max(0.0, 1200.0 - self.team_small_rune_bonus_xp.get(team, 0.0))
            bonus = min(xp_delta, room)
            if bonus > 0.0:
                self.team_small_rune_bonus_xp[team] = self.team_small_rune_bonus_xp.get(team, 0.0) + bonus
                xp_delta += bonus
        robot.xp += xp_delta
        self._refresh_infantry_level(robot)

    def _refresh_infantry_level(self, robot: RobotState) -> None:
        """Recompute infantry level from XP under the team level cap (Table 5-12) and apply Table 5-17/5-18 stats."""
        if (not self.config.enable_capability_profiles) or robot.role != "standard":
            return
        new_lv = min(level_from_xp(robot.xp), int(self.team_level_cap.get(robot.team, 10)))
        if new_lv > robot.level:
            old_max_hp = robot.max_hp
            st = infantry_stats_for_level(robot.chassis_type, robot.launcher_type, new_lv)
            robot.level = new_lv
            robot.max_hp = st["max_hp"]
            # §5.5.2: HP cap increase from leveling up is added immediately to current HP
            if robot.alive and robot.max_hp > old_max_hp:
                robot.hp = min(robot.max_hp, robot.hp + (robot.max_hp - old_max_hp))
            robot.chassis_power_w = st["chassis_power_w"]
            robot.speed_mps = (
                aligned_robot_physics_spec("standard", robot.chassis_power_w).nominal_speed_mps
                if self.config.enable_v13_aligned_physics
                else st["speed_mps"]
            )
            robot.max_heat = st["max_heat"]
            robot.cooling_per_s = st["cooling_per_s"]

    def _update_robot_spin_state(self, r: RobotState, cad_arena: Optional[ArenaMap25D]) -> None:
        """Toggle chassis spinning (小陀螺) realistically based on terrain, role, posture, pressure & spin_tendency."""
        if (not self.config.enable_capability_profiles) or (not r.alive) or r.weakened:
            r.is_spinning = False
            return
        if r.role == "hero_engineer" and (r.phase != HeroEngineerPhase.COMBAT or self.config.blue_heavy_no_deep_push):
            # 50W dual-arm + 42mm Heavy robot is too heavy to spin aggressively
            r.is_spinning = False
            return
        # Never spin while crossing ANY terrain: tunnels, 1/2/3-step stairs, bumpy road, ramps/slopes, or active leap crossing
        # V12.9: Also enforce `27sentry_ws` `robot_mode=1 (FOLLOW)` (no spin) within 2.5m of tunnel passage entry!
        near_passage_27 = False
        if (
            self.config.enable_sentry27_nav_model
            and r.role == "sentry"
            and r.speed_profile_27 is not None
        ):
            arc_sp, _ = r.speed_profile_27.project_arc(r.x, r.y)
            d_pass = r.speed_profile_27.dist_to_next_passage(arc_sp)
            if d_pass is not None and d_pass <= self._sentry27_params.fold_trigger_distance_m:
                near_passage_27 = True
        if near_passage_27 or (cad_arena is not None and (
            cad_arena.is_in_tunnel(r.x, r.y)
            or cad_arena.is_on_central_stairs(r.x, r.y)
            or cad_arena.is_on_one_step_stairs(r.x, r.y)
            or cad_arena.is_on_heavy_stairs(r.x, r.y)
            or cad_arena.is_on_bumpy_road(r.x, r.y)
            or cad_arena.is_on_slope_or_ramp(r.x, r.y)
            or (r._leap_highland_side != 0 and (self.match_time_s - r._leap_highland_start_t) <= 5.0)
            or (r._leap_highway_side != 0 and (self.match_time_s - r._leap_highway_start_t) <= 3.0)
        )):
            r.is_spinning = False
            return

        nearest_enemy_d = 99.0
        for eid in self._robot_order:
            er = self.robots[eid]
            if er.team != r.team and er.alive:
                d = math.hypot(er.x - r.x, er.y - r.y)
                if d < nearest_enemy_d:
                    nearest_enemy_d = d
        under_fire = (self.match_time_s - r.last_damaged_time_s) <= 2.0
        goal_d = math.hypot(r.target_xy[0] - r.x, r.target_xy[1] - r.y)

        if r.role == "sentry":
            if r.posture == SentryPosture.DEFENSE:
                r.is_spinning = True
            elif r.posture == SentryPosture.ATTACK and (nearest_enemy_d <= 6.5 or under_fire) and goal_d <= 2.2:
                r.is_spinning = r.spin_tendency >= 0.45
            else:
                r.is_spinning = False
            return

        # Infantry & Combat Heavy: spin when an enemy is within engagement threat range (<= 7.0m),
        # and stop spinning once clear (or while transiting through own fortress) so robots move at 100% power.
        if r.role == "standard" and goal_d > 2.5 and self.config.enable_fortress_mechanics:
            fx_s, fy_s = _build_arena_landmarks(self.arena)[r.team]["fortress"]
            if (r.x - fx_s) ** 2 + (r.y - fy_s) ** 2 <= 3.24:
                r.is_spinning = False
                return
        if nearest_enemy_d <= 7.0:
            hp_ratio = r.hp / max(1.0, r.max_hp)
            if goal_d <= 2.5 and r.spin_tendency >= 0.30:
                r.is_spinning = True
            elif (hp_ratio < 0.65 or under_fire) and r.spin_tendency >= 0.40:
                r.is_spinning = True
            elif nearest_enemy_d <= 5.0 and r.spin_tendency >= 0.65:
                r.is_spinning = True
            else:
                r.is_spinning = False
        else:
            r.is_spinning = False

    def _begin_non_sentry_respawn(self, r: RobotState) -> None:
        """§5.3.2: Initialize free respawn progress bar on robot death (supports Sentry when enable_sentry_respawn=True)."""
        if r.role == "sentry":
            if not self.config.enable_sentry_respawn:
                return
            if r.robot_id == "blue_sentry":
                self._step_ego_sentry_deaths += 1
            elif r.robot_id == "red_sentry":
                self._step_enemy_sentry_deaths += 1
        elif not self.config.enable_teammate_respawn:
            return
        r.heat = 0.0
        r.weakened = False
        r.needs_supply_heal = False
        r.respawn_invuln_remaining_s = 0.0
        r.respawn_invuln_elapsed_s = 0.0
        r.respawn_progress_s = 0.0
        # §5.3.2: required bar = round(10 + elapsed/10) + 20 * cumulative_buybacks
        r.respawn_required_s = float(round(10.0 + self.match_time_s / 10.0) + 20 * r.buyback_count)
        r.death_time_s = self.match_time_s
        self._reset_robot_nav_state(r, clear_damage_history=True)
        # Clear any stale pre-death NPC intent/commit (e.g. old defend_fortress) so respawn starts fresh
        ctrl = self.npc_controllers.get(r.team)
        if ctrl is not None and r.robot_id in ctrl._units:
            ctrl._units[r.robot_id].intent = "idle"
            ctrl._units[r.robot_id].reason = "respawning"
            ctrl._units[r.robot_id].commit_until_s = -1.0

    def _update_teammate_respawn(self, dt: float) -> None:
        """§5.3.2 Independent referee respawn, weakened state, and 30s/10s invulnerability lifecycle."""
        if not (self.config.enable_teammate_respawn or self.config.enable_sentry_respawn):
            return
        lm = _build_arena_landmarks(self.arena)
        for rid in self._robot_order:
            r = self.robots[rid]
            if r.role == "sentry" and not self.config.enable_sentry_respawn:
                continue
            if r.role != "sentry" and not self.config.enable_teammate_respawn:
                continue
            team = r.team
            sx, sy = lm[team]["supply"]
            bx, by = lm[team]["base"]
            ox, oy = lm[team]["outpost"]
            own_base_hp = self.blue_base_hp if team == "blue" else self.red_base_hp
            in_supply = (r.x - sx) ** 2 + (r.y - sy) ** 2 <= 4.84

            if not r.alive:
                if r.respawn_required_s <= 0.0:
                    self._begin_non_sentry_respawn(r)
                # §5.3.2 Autonomous late-game buyback for key teammates when gold is plentiful & bar is long
                if (
                    self.config.enable_gold_economy
                    and r.role != "sentry"
                    and (self.match_time_s >= 180.0 or own_base_hp < 6000.0)
                    and (r.respawn_required_s - r.respawn_progress_s) >= 15.0
                    and self.team_gold.get(team, 0.0) >= self.buyback_cost(r) + 250.0
                ):
                    if self.try_buyback_respawn(r):
                        continue
                rate = 4.0 if (in_supply or own_base_hp < 4000.0) else 1.0
                # §5.6.1 Table 5-19: Logistics factor λ slows respawn bar (required time = x / λ)
                lam = self._logistics_factor(team)
                r.respawn_progress_s += rate * lam * dt
                if r.respawn_progress_s >= r.respawn_required_s:
                    r.alive = True
                    r.hp = max(1.0, 0.10 * r.max_hp)
                    r.heat = 0.0
                    r.weakened = True
                    r.needs_supply_heal = True
                    # Reset combat timestamp upon respawn so freshly respawned robots are not treated as 6s OOC
                    r.last_damaged_time_s = self.match_time_s
                    r.respawn_invuln_remaining_s = 30.0
                    r.respawn_invuln_elapsed_s = 0.0
                    r.respawn_progress_s = 0.0
                    r.respawn_required_s = 0.0
                    r.respawn_count += 1
                    # §5.3.2: Only gold buyback grants the 4s 2x chassis power boost; free respawn does NOT
                    r.respawn_power_boost_s = 0.0
                    r.heat_locked = False
                    r.radar_mark_x = 0.0  # §5.7.4: P preserved on respawn, x reset to 0
                    r.is_spinning = False
                    self._reset_robot_nav_state(r, clear_damage_history=True)
                    if r.role == "sentry":
                        # Fresh post-respawn supply heal allowance so revived Sentry can recover to full HP
                        r.supply_heal_remaining = float(r.max_hp)
                        r.supply_cooldown_until_s = 0.0
                continue

            # Alive non-sentry: tick respawn invulnerability & check weakened clearing
            if r.respawn_invuln_remaining_s > 0.0:
                r.respawn_invuln_elapsed_s += dt
                r.respawn_invuln_remaining_s = max(0.0, r.respawn_invuln_remaining_s - dt)
                # §5.3.2 Buyback: 3s weakened & invulnerability expire together if not already cleared at a buff zone
                if r.weakened and (not r.needs_supply_heal) and r.respawn_invuln_remaining_s <= 0.0:
                    r.weakened = False
            if r.weakened:
                in_base = (
                    self.team_base_buff_disabled_s.get(team, 0.0) <= 0.0
                    and (r.x - bx) ** 2 + (r.y - by) ** 2 <= 4.84
                )
                in_outpost = False
                for op_side in ("blue", "red"):
                    op_pos = f"{op_side}_outpost_pos"
                    if (
                        self.team_outpost_buff_disabled_s.get(op_side, 0.0) <= 0.0
                        and self.position_owner.get(op_pos) == team
                        and self.position_full_control.get(op_pos, False)
                    ):
                        px, py = lm[op_side]["outpost"]
                        if (r.x - px) ** 2 + (r.y - py) ** 2 <= 4.84:
                            in_outpost = True
                            break
                if in_supply or in_base or in_outpost:
                    r.weakened = False
                    if r.respawn_invuln_elapsed_s >= 10.0:
                        r.respawn_invuln_remaining_s = 0.0
                    else:
                        r.respawn_invuln_remaining_s = min(
                            r.respawn_invuln_remaining_s,
                            max(0.0, 10.0 - r.respawn_invuln_elapsed_s),
                        )
            heal_target_ratio = (
                float(self.config.sentry_respawn_heal_target_ratio)
                if r.role == "sentry"
                else 0.85
            )
            if r.needs_supply_heal and (not r.weakened) and r.hp >= heal_target_ratio * r.max_hp:
                r.needs_supply_heal = False

    def trigger_dart_hit(self, shooter_team: str, target_kind: str = "base_random_fixed") -> Dict[str, Any]:
        """§5.7.3 Apply an official RMUC 2027 dart hit & operator blindness debuff (callable by schedule or tests)."""
        victim = "red" if shooter_team == "blue" else "blue"
        if self.team_darts_remaining.get(shooter_team, 0) > 0:
            self.team_darts_remaining[shooter_team] -= 1

        # Redirect outpost target to base_fixed if victim's outpost is already destroyed or owned by shooter.
        # Q&A #508: Dart damage ignores defense buffs, so base_* hits land directly on base even under 100% defense.
        victim_outpost_hp = self.blue_outpost_hp if victim == "blue" else self.red_outpost_hp
        eff_kind = target_kind
        if eff_kind == "outpost" and (
            victim_outpost_hp <= 0.0 or self.outpost_owner.get(f"{victim}_outpost_pos", victim) != victim
        ):
            eff_kind = "base_fixed"

        # Apply official Table 5-2 dart structural damage & record authoritative hit event
        dart_dmg_tbl = {
            "outpost": 1000.0,
            "base_fixed": 200.0,
            "base_random_fixed": 300.0,
            "base_random_moving": 800.0,
            "base_end_moving": 1250.0,
        }
        dart_raw_dmg = float(dart_dmg_tbl.get(eff_kind, 200.0))
        dart_from = _semantic_anchor(self.arena, "dart_launch", shooter_team)
        if eff_kind == "outpost":
            applied_dart = self.apply_outpost_damage(victim, dart_raw_dmg)
            self.team_outpost_buff_disabled_s[victim] = 30.0
            if applied_dart > 0.0:
                tx, ty = _objective_physical_center(self.arena, "outpost", victim)
                self.last_substep_hit_events.append(
                    {
                        "kind": "dart",
                        "shooter_id": f"{shooter_team}_dart",
                        "target_id": f"{victim}_outpost",
                        "team": shooter_team,
                        "from": (float(dart_from[0]), float(dart_from[1])),
                        "to": (float(tx), float(ty)),
                        "dmg": round(float(applied_dart), 1),
                        "target_kind": eff_kind,
                    }
                )
        else:
            applied_dart = self.apply_base_damage(victim, dart_raw_dmg, ignore_defense=True)
            self.team_base_buff_disabled_s[victim] = 30.0
            if applied_dart > 0.0:
                tx, ty = _objective_physical_center(self.arena, "base", victim)
                self.last_substep_hit_events.append(
                    {
                        "kind": "dart",
                        "shooter_id": f"{shooter_team}_dart",
                        "target_id": f"{victim}_base",
                        "team": shooter_team,
                        "from": (float(dart_from[0]), float(dart_from[1])),
                        "to": (float(tx), float(ty)),
                        "dmg": round(float(applied_dart), 1),
                        "target_kind": eff_kind,
                    }
                )

        self.team_dart_hits_taken[victim] = self.team_dart_hits_taken.get(victim, 0) + 1
        hit_idx = self.team_dart_hits_taken[victim]

        # §5.7.3: base hits split 200 (fixed) / 600 (random fixed) / 2500 (random/end moving) XP across shooter's Infantry
        dart_xp_tbl = {"base_fixed": 200.0, "base_random_fixed": 600.0, "base_random_moving": 2500.0, "base_end_moving": 2500.0}
        if eff_kind in dart_xp_tbl:
            self._distribute_team_infantry_xp(shooter_team, dart_xp_tbl[eff_kind])
        if eff_kind in ("base_random_moving", "base_end_moving"):
            blind_s = 10.0
            self.team_dart_blind_remaining_s[victim] += blind_s
        else:
            blind_tbl = (10.0, 5.0, 3.0, 2.0)
            blind_s = blind_tbl[min(hit_idx - 1, len(blind_tbl) - 1)]
            self.team_dart_blind_remaining_s[victim] = max(self.team_dart_blind_remaining_s[victim], blind_s)

        if eff_kind in ("base_random_fixed", "base_random_moving", "base_end_moving"):
            self.team_dart_buff_suppressed_s[victim] = max(
                self.team_dart_buff_suppressed_s[victim],
                self.team_dart_blind_remaining_s[victim],
            )

        # Random/end moving target hits trigger team HP shock (20%/50%) and immediate base armor bloom.
        # Q&A #309: Dart HP shock is a direct HP deduction (not damage), so it ignores invulnerability.
        hp_shock_ratio = 0.20 if eff_kind == "base_random_moving" else (0.50 if eff_kind == "base_end_moving" else 0.0)
        if hp_shock_ratio > 0.0:
            self.base_armor_open[victim] = True
            for r in self.robots.values():
                if r.team == victim and r.alive:
                    shock_dmg = min(r.hp, hp_shock_ratio * r.max_hp)
                    r.hp = max(0.0, r.hp - hp_shock_ratio * r.max_hp)
                    # §5.7.3: Dart moving-target HP shock counts toward shooter team's total damage dealt
                    self.team_total_damage_dealt[shooter_team] += shock_dmg
                    r.last_damaged_time_s = self.match_time_s
                    self._record_robot_damage_event(r, shock_dmg)
                    if r.hp <= 0.0:
                        r.alive = False
                        r.locked_target_id = None
                        for other_r in self.robots.values():
                            if other_r.locked_target_id == r.robot_id:
                                other_r.locked_target_id = None
                        self._begin_non_sentry_respawn(r)
        elif eff_kind != "outpost" and hit_idx >= 4:
            self.base_armor_open[victim] = True

        ev = {
            "t": round(self.match_time_s, 2),
            "shooter": shooter_team,
            "victim": victim,
            "target_kind": eff_kind,
            "hit_idx": hit_idx,
            "blind_s": blind_s,
            "hp_shock_ratio": hp_shock_ratio,
        }
        self.dart_events.append(ev)
        return ev

    def _update_dart_system(self, dt: float) -> None:
        """Tick §5.7.3 dart blindness & buff-disable timers and fire scheduled dart impacts."""
        if not self.config.enable_dart_blindness:
            return
        self._update_radar_electromagnetic_wave(dt)
        for team in ("blue", "red"):
            if self.team_dart_blind_remaining_s[team] > 0.0:
                self.team_dart_blind_remaining_s[team] = max(0.0, self.team_dart_blind_remaining_s[team] - dt)
            if self.team_dart_buff_suppressed_s[team] > 0.0:
                self.team_dart_buff_suppressed_s[team] = max(0.0, self.team_dart_buff_suppressed_s[team] - dt)
            if self.team_outpost_buff_disabled_s[team] > 0.0:
                self.team_outpost_buff_disabled_s[team] = max(0.0, self.team_outpost_buff_disabled_s[team] - dt)
            if self.team_base_buff_disabled_s[team] > 0.0:
                self.team_base_buff_disabled_s[team] = max(0.0, self.team_base_buff_disabled_s[team] - dt)
        for sched in self._dart_schedule:
            if not sched["fired"] and self.match_time_s >= sched["t"]:
                sched["fired"] = True
                if sched["will_hit"] and self.team_darts_remaining.get(sched["shooter"], 0) > 0:
                    self.trigger_dart_hit(sched["shooter"], sched["target_kind"])
                elif self.team_darts_remaining.get(sched["shooter"], 0) > 0:
                    self.team_darts_remaining[sched["shooter"]] -= 1

    def _robot_collision_radius(self, role_or_robot: Union[str, RobotState]) -> float:
        if isinstance(role_or_robot, RobotState):
            role = role_or_robot.role
            if role == "hero_engineer":
                if self.config.enable_v13_aligned_physics and role_or_robot.phase != HeroEngineerPhase.COMBAT:
                    return float(self.config.heavy_uninstalled_collision_radius_m)
                return float(self.config.heavy_collision_radius_m)
        else:
            role = str(role_or_robot)
            if role == "hero_engineer":
                return float(self.config.heavy_collision_radius_m)
        if role == "sentry":
            return float(self.config.sentry_collision_radius_m)
        return float(self.config.infantry_collision_radius_m)

    def _robot_collision_mass(self, role_or_robot: Union[str, RobotState]) -> float:
        """Collision depenetration weight (explicitly separate from physical `mass_kg`)."""
        if isinstance(role_or_robot, RobotState):
            role = role_or_robot.role
            if role == "hero_engineer":
                if self.config.enable_v13_aligned_physics and role_or_robot.phase != HeroEngineerPhase.COMBAT:
                    return 2.0
                return 2.5
        else:
            role = str(role_or_robot)
            if role == "hero_engineer":
                return 2.5
        if role == "sentry":
            return 1.2
        return 1.0

    def _apply_tangential_collision_slide(
        self, r: RobotState, nx: float, ny: float
    ) -> Tuple[float, float]:
        """Prevent inter-robot penetration by projecting out inward normal velocity (smooth tangential slide)."""
        r_rad = self._robot_collision_radius(r)
        mx = nx - r.x
        my = ny - r.y
        step_len = math.hypot(mx, my)
        if step_len <= 1e-9:
            return nx, ny
        for other_id in self._robot_order:
            if other_id == r.robot_id:
                continue
            o = self.robots[other_id]
            if (not o.alive) and (not self.config.dead_robots_remain_solid_obstacles):
                continue
            min_d = r_rad + self._robot_collision_radius(o)
            cand_dx = (r.x + mx) - o.x
            cand_dy = (r.y + my) - o.y
            cand_d = math.hypot(cand_dx, cand_dy)
            if cand_d < min_d:
                cur_dx = r.x - o.x
                cur_dy = r.y - o.y
                cur_d = math.hypot(cur_dx, cur_dy)
                if cur_d > 1e-6:
                    # Outward unit normal from other -> r
                    nx_u, ny_u = cur_dx / cur_d, cur_dy / cur_d
                else:
                    nx_u, ny_u = -my / step_len, mx / step_len
                inward = -(mx * nx_u + my * ny_u)
                if inward > 0.0:
                    # Remove inward component so r slides tangentially around o
                    mx += inward * nx_u
                    my += inward * ny_u
                    # Check both tangent directions if dead head-on so robots slip cleanly around
                    # stationary allies even next to walls or the central pillar.
                    if math.hypot(mx, my) < 0.15 * step_len:
                        tx_u, ty_u = -ny_u, nx_u
                        step_lim = self._step_limit(r)
                        cand_r = (r.x + mx + 0.45 * step_len * tx_u, r.y + my + 0.45 * step_len * ty_u)
                        cand_l = (r.x + mx - 0.45 * step_len * tx_u, r.y + my - 0.45 * step_len * ty_u)
                        r_ok = self._movement_clear(r, *cand_r, step_lim) and not self.is_in_restricted_zone(
                            r.team, *cand_r
                        )
                        l_ok = self._movement_clear(r, *cand_l, step_lim) and not self.is_in_restricted_zone(
                            r.team, *cand_l
                        )
                        if r_ok or not l_ok:
                            mx += 0.45 * step_len * tx_u
                            my += 0.45 * step_len * ty_u
                        else:
                            mx -= 0.45 * step_len * tx_u
                            my -= 0.45 * step_len * ty_u
        return r.x + mx, r.y + my

    def _resolve_robot_collisions(self) -> None:
        """Mass-weighted circle-circle depenetration across alive robots without pushing into walls or restricted zones."""
        if not self.config.enable_robot_collision:
            return
        if self.config.dead_robots_remain_solid_obstacles:
            alive_ids = list(self._robot_order)
        else:
            alive_ids = [rid for rid in self._robot_order if self.robots[rid].alive]
        n = len(alive_ids)
        if n < 2:
            return
        for _ in range(2):
            any_overlap = False
            for i in range(n):
                ra = self.robots[alive_ids[i]]
                rad_a = self._robot_collision_radius(ra)
                inv_ma = 1.0 / self._robot_collision_mass(ra)
                step_a = self._step_limit(ra)
                for j in range(i + 1, n):
                    rb = self.robots[alive_ids[j]]
                    if (not ra.alive) and (not rb.alive):
                        continue
                    min_d = rad_a + self._robot_collision_radius(rb)
                    dx = ra.x - rb.x
                    dy = ra.y - rb.y
                    dist = math.hypot(dx, dy)
                    if dist >= min_d - 1e-4:
                        continue
                    any_overlap = True
                    overlap = min_d - dist
                    if dist > 1e-6:
                        ux, uy = dx / dist, dy / dist
                    else:
                        ux, uy = 1.0, 0.0
                    inv_mb = 1.0 / self._robot_collision_mass(rb)
                    inv_sum = inv_ma + inv_mb
                    # Freeze mounting heavy at workbench AND actively assembling heavy at central core
                    # (prevents teammates/enemies from nudging the invulnerable assembling heavy off its pad)
                    def _is_heavy_pinned(rob: RobotState) -> bool:
                        if rob.role != "hero_engineer":
                            return False
                        if rob.phase == HeroEngineerPhase.MOUNTING_BARREL:
                            return True
                        if (
                            self.config.heavy_single_trip_assembly
                            and rob.phase == HeroEngineerPhase.MINING
                            and rob.mining_shuttle_leg == "deliver"
                        ):
                            ax_c, ay_c = _assembly_core_point(self.arena, rob.team)
                            return math.hypot(rob.x - ax_c, rob.y - ay_c) <= 1.6
                        return False

                    a_frozen = (not ra.alive) or _is_heavy_pinned(ra)
                    b_frozen = (not rb.alive) or _is_heavy_pinned(rb)
                    if a_frozen and b_frozen:
                        # Double-frozen (e.g. pinned heavy vs dead corpse): dead corpse MUST never move
                        if (not ra.alive) and rb.alive:
                            wa, wb = 0.0, 1.0
                        elif (not rb.alive) and ra.alive:
                            wa, wb = 1.0, 0.0
                        else:
                            continue
                    elif a_frozen and not b_frozen:
                        wa, wb = 0.0, 1.0
                    elif b_frozen and not a_frozen:
                        wa, wb = 1.0, 0.0
                    else:
                        wa, wb = inv_ma / inv_sum, inv_mb / inv_sum

                    step_b = self._step_limit(rb)
                    pa_x, pa_y = ra.x + ux * overlap * wa, ra.y + uy * overlap * wa
                    pb_x, pb_y = rb.x - ux * overlap * wb, rb.y - uy * overlap * wb
                    a_ok = (wa == 0.0) or (
                        self._movement_clear(ra, pa_x, pa_y, step_a)
                        and not self.is_in_restricted_zone(ra.team, pa_x, pa_y)
                    )
                    b_ok = (wb == 0.0) or (
                        self._movement_clear(rb, pb_x, pb_y, step_b)
                        and not self.is_in_restricted_zone(rb.team, pb_x, pb_y)
                    )
                    if a_ok and b_ok:
                        if wa > 0.0:
                            ra.x, ra.y = pa_x, pa_y
                            ra.z = _arena_elevation(self.arena, ra.x, ra.y)
                        if wb > 0.0:
                            rb.x, rb.y = pb_x, pb_y
                            rb.z = _arena_elevation(self.arena, rb.x, rb.y)
                    elif a_ok and not a_frozen:
                        fa_x, fa_y = ra.x + ux * overlap, ra.y + uy * overlap
                        if self._movement_clear(ra, fa_x, fa_y, step_a) and not self.is_in_restricted_zone(ra.team, fa_x, fa_y):
                            ra.x, ra.y = fa_x, fa_y
                            ra.z = _arena_elevation(self.arena, ra.x, ra.y)
                    elif b_ok and not b_frozen:
                        fb_x, fb_y = rb.x - ux * overlap, rb.y - uy * overlap
                        if self._movement_clear(rb, fb_x, fb_y, step_b) and not self.is_in_restricted_zone(rb.team, fb_x, fb_y):
                            rb.x, rb.y = fb_x, fb_y
                            rb.z = _arena_elevation(self.arena, rb.x, rb.y)
            if not any_overlap:
                break

    def _physics_substep(self, dt: float) -> None:
        self.match_time_s += dt
        self.last_substep_hit_events.clear()
        cad_arena = self.arena if isinstance(self.arena, ArenaMap25D) else None
        ordinary_step_limit = self.config.sentry_step_limit_m
        enable_lob = self.config.enable_heavy_base_lob
        enable_fortress = self.config.enable_fortress_mechanics
        enable_large_rune = self.config.enable_large_rune
        enable_gold = self.config.enable_gold_economy
        enable_terrain_leap = self.config.enable_terrain_leap_buffs
        use_v8_buffs = enable_fortress or enable_large_rune or enable_lob or enable_gold or enable_terrain_leap
        lm = _build_arena_landmarks(self.arena)
        supply_by_team = {"blue": lm["blue"]["supply"], "red": lm["red"]["supply"]}
        workbench_by_team = {"blue": lm["blue"]["workbench"], "red": lm["red"]["workbench"]}

        # 0) Update Heavy Robot lifecycle for both teams
        self._update_heavy_robot_lifecycle("blue", dt)
        self._update_heavy_robot_lifecycle("red", dt)

        # 1) Movement, posture timers, cooling, supply reload/heal
        pre_move_pos: Dict[str, Tuple[float, float, float]] = {}
        for rid in self._robot_order:
            r = self.robots[rid]
            r.fire_block_reason = None
            pre_move_pos[rid] = (float(r.x), float(r.y), float(r.z))
            if r.body_drive_27 is not None and r.body_drive_27.passage_recovery_cooldown_s > 0.0:
                r.body_drive_27.passage_recovery_cooldown_s = max(
                    0.0, r.body_drive_27.passage_recovery_cooldown_s - dt
                )
            if not r.alive:
                r.vx = 0.0
                r.vy = 0.0
                r.is_spinning = False
                continue

            if self.config.enable_capability_profiles:
                self._update_robot_spin_state(r, cad_arena)
            else:
                r.is_spinning = False

            speed_mult = 1.0
            cool_mult = 1.0
            has_buyback_boost = False
            if self.config.enable_capability_profiles and r.respawn_power_boost_s > 0.0:
                r.respawn_power_boost_s = max(0.0, r.respawn_power_boost_s - dt)
                has_buyback_boost = True
                if r.role != "sentry":
                    boosted_spd = estimate_speed_from_power_w(r.role, min(200.0, 2.0 * r.chassis_power_w))
                    speed_mult *= boosted_spd / max(0.5, r.speed_mps)
            if r.role == "sentry":
                r.posture_cooldown_s = max(0.0, r.posture_cooldown_s - dt)
                r.posture_time_s[r.posture] += dt
                if (
                    self.config.v9_aggressive_combat_reward
                    and rid == "blue_sentry"
                    and r.posture == SentryPosture.DEFENSE
                    and (not r.needs_supply_heal)
                    and r.hp >= 0.60 * r.max_hp
                ):
                    # Discourage turtling in DEFENSE posture while healthy near enemies
                    for e_id in self._robot_order:
                        er = self.robots[e_id]
                        if er.team == "red" and er.alive and math.hypot(er.x - r.x, er.y - r.y) <= self.config.sentry_target_range_m:
                            self._step_ego_def_turtle_s += dt
                            break
                if r.reinforced_remaining_s[r.posture] > 0.0:
                    r.reinforced_remaining_s[r.posture] = max(
                        0.0, r.reinforced_remaining_s[r.posture] - dt
                    )
                speed_mult, cool_mult, _, _ = self._sentry_posture_modifiers(r)
                if has_buyback_boost:
                    # §5.3.2 & Table 5-28: Buyback 2x power boost capped strictly at 200 W (never stacks above 200 W)
                    max_200w_mult = (200.0 / 100.0) ** 0.45
                    if r.posture == SentryPosture.MOVE:
                        speed_mult = min(max_200w_mult, max(speed_mult, max_200w_mult))
                    else:
                        # ATTACK/DEFENSE halves power -> 200W * 0.5 = 100W (1.0x base speed)
                        speed_mult = min(max_200w_mult, max(speed_mult, 1.0))
            elif (
                r.role == "hero_engineer"
                and r.phase == HeroEngineerPhase.MINING
                and (self.match_time_s - r.last_damaged_time_s) < 1.5
            ):
                # Under enemy fire during mining shuttle: suppressed speed
                speed_mult = 0.70

            if (
                enable_lob
                and r.role == "hero_engineer"
                and cad_arena is not None
                and cad_arena.is_on_heavy_stairs(r.x, r.y)
            ):
                speed_mult *= self.config.heavy_stairs_speed_mult
            elif (
                self.config.enable_central_stairs_nav
                and cad_arena is not None
                and cad_arena.is_on_central_stairs(r.x, r.y)
            ):
                speed_mult *= self.config.central_stairs_speed_mult

            if self.config.enable_capability_profiles and r.is_spinning:
                # Chassis rotation consumes power -> reduced translational cruise speed
                if not (r.role == "sentry" and r.posture == SentryPosture.DEFENSE):
                    spin_mult = (
                        self.config.capability_prior.spin_speed_mult
                        if self.config.capability_prior is not None
                        else 0.55
                    )
                    speed_mult *= float(spin_mult)

            # Cooling & fire cooldown
            if enable_fortress or enable_large_rune or enable_terrain_leap:
                _, _, eff_cool_rate = self._robot_combat_modifiers(r)
                r.heat = max(0.0, r.heat - eff_cool_rate * dt)
            else:
                r.heat = max(0.0, r.heat - r.cooling_per_s * cool_mult * dt)
            r.fire_cooldown_s = max(0.0, r.fire_cooldown_s - dt)

            # §5.1.3 RMUC 2027 Overheat: Q1 > Q0 locks launcher until Q1 == 0 (no HP damage); Q1 > Q2 locks permanently
            if self.config.enable_teammate_respawn or self.config.enable_capability_profiles:
                q2 = r.max_heat + (200.0 if r.role == "hero_engineer" else 100.0)
                if r.heat > q2:
                    r.heat_perm_locked = True
                    r.heat_locked = True
                elif r.heat > r.max_heat:
                    r.heat_locked = True
                elif r.heat <= 1e-6 and not r.heat_perm_locked:
                    r.heat_locked = False
                if r.heat_locked or r.heat_perm_locked:
                    r.fire_block_reason = "overheat_locked"
            elif r.heat > r.max_heat:
                r.hp = max(0.0, r.hp - 15.0 * dt)
                if r.hp <= 0.0:
                    r.alive = False
                    r.locked_target_id = None
                    self._clear_terrain_leap_buffs(r)
                    self._begin_non_sentry_respawn(r)
                    continue
            if r.weakened:
                r.fire_block_reason = "weakened"

            x_before, y_before, z_before = r.x, r.y, r.z
            step_limit = self._step_limit(r)
            # Waypoint following (frozen while actively mounting at workbench)
            mounting_frozen = (
                r.role == "hero_engineer"
                and r.phase == HeroEngineerPhase.MOUNTING_BARREL
                and (
                    self.config.mounting_barrel_end_s is not None
                    or math.hypot(
                        r.x - workbench_by_team[r.team][0],
                        r.y - workbench_by_team[r.team][1],
                    )
                    < (1.2 if self.config.heavy_single_trip_assembly else 2.0)
                )
            )
            if mounting_frozen:
                r.vx, r.vy = 0.0, 0.0
            else:
                active_corridor = (
                    detect_active_doghole_corridor(r.x, r.y, r.waypoints)
                    if (
                        (self.config.enable_sentry27_nav_model or self.config.enable_v13_aligned_physics)
                        and cad_arena is not None
                        and r.waypoints
                        and r.navigation_stall_s < 0.45
                    )
                    else None
                )
                if r.waypoints:
                    tx, ty = r.waypoints[0]
                    wp_dist = math.hypot(tx - r.x, ty - r.y)
                    if active_corridor is not None and (
                        r.role == "sentry" or self.config.enable_v13_aligned_physics
                    ):
                        c_x, c_ylo, c_yhi, c_north = active_corridor
                        c_sign = 1.0 if c_north else -1.0
                        is_corridor_wp = (abs(tx - c_x) <= 0.12) and (c_ylo - 0.75 <= ty <= c_yhi + 0.75)
                        if is_corridor_wp:
                            past_wp = ((r.y - ty) * c_sign >= -0.08) and (abs(r.x - c_x) <= 0.085)
                            close_to_waypoint = past_wp or (wp_dist < 0.12 and abs(r.x - c_x) <= 0.085)
                        else:
                            close_to_waypoint = wp_dist < 0.45
                    else:
                        close_to_waypoint = wp_dist < 0.45
                    if close_to_waypoint and len(r.waypoints) > 1:
                        if step_limit is not None:
                            can_shortcut = self._movement_clear(r, *r.waypoints[1], step_limit)
                        elif self.config.fix_non_sentry_navigation:
                            nav_a = self._nav_arena_for_robot(r)
                            can_shortcut = (
                                wp_dist <= 0.08
                                or not isinstance(nav_a, ArenaMap25D)
                                or nav_a.can_move((r.x, r.y), r.waypoints[1])
                            )
                        else:
                            can_shortcut = True
                        if can_shortcut:
                            r.waypoints.pop(0)
                            tx, ty = r.waypoints[0]
                            if active_corridor is not None:
                                active_corridor = detect_active_doghole_corridor(r.x, r.y, r.waypoints)
                else:
                    tx, ty = r.target_xy

                dx, dy = tx - r.x, ty - r.y
                dist = math.hypot(dx, dy)
                # At a tight grid corner, being within the final-goal tolerance
                # does not make the next segment reachable. Finish an intermediate
                # waypoint precisely when the shortcut check above refused it.
                stop_distance = (
                    1e-9 if (step_limit is not None or self.config.fix_non_sentry_navigation) and len(r.waypoints) > 1
                    else (
                        self._sentry27_params.goal_tolerance_m
                        if (self.config.enable_sentry27_nav_model and r.role == "sentry")
                        else (0.005 if step_limit is not None else 0.15)
                    )
                )
                if dist > stop_distance:
                    ux_raw, uy_raw = dx / dist, dy / dist
                    ux, uy = ux_raw, uy_raw
                    in_corridor_align_zone = False
                    if active_corridor is not None:
                        _cx, _ylo, _yhi, _cn = active_corridor
                        _dm = (_ylo - r.y) if _cn else (r.y - _yhi)
                        in_corridor_align_zone = (abs(r.x - _cx) <= 0.40) and (_dm <= 0.95)
                    # Soft anti-overlap separation for non-sentry allies so infantry never pile onto one pixel
                    # (pause soft separation while recovering from a narrow-passage stall or aligned inside a doghole).
                    if (
                        self.config.enable_proactive_local_avoidance
                        and self.config.enable_robot_collision
                        and r.navigation_stall_s < 0.35
                        and not in_corridor_align_zone
                    ):
                        # V12.3 Proactive ORCA/right-hand-rule local obstacle avoidance (smoothly steers around
                        # teammates & enemies BEFORE colliding, preventing head-on deadlocks).
                        r_self = self._robot_collision_radius(r.role)
                        avoid_x, avoid_y = 0.0, 0.0
                        for other_id, other_r in self.robots.items():
                            if other_id == rid:
                                continue
                            if (not other_r.alive) and (not self.config.dead_robots_remain_solid_obstacles):
                                continue
                            dx_to = other_r.x - r.x
                            dy_to = other_r.y - r.y
                            od = math.hypot(dx_to, dy_to)
                            r_sum = r_self + self._robot_collision_radius(other_r.role)
                            d_avoid = r_sum + 0.75
                            if 1e-4 < od < d_avoid:
                                to_x, to_y = dx_to / od, dy_to / od
                                approach = ux * to_x + uy * to_y
                                if approach > -0.15 or od < r_sum + 0.22:
                                    w_av = ((d_avoid - od) / d_avoid) ** 1.15
                                    # Choose passing side: for stationary/slow teammates or dead corpses, steer smoothly
                                    # toward goal side with 0.6s side-lock to prevent 25 Hz left/right tangent jitter.
                                    other_spd = math.hypot(other_r.vx, other_r.vy) if other_r.alive else 0.0
                                    if ((not other_r.alive) or other_r.team == r.team) and other_spd < 0.65:
                                        if self.match_time_s < r._avoid_side_until_s and r._avoid_side != 0:
                                            side_s = r._avoid_side
                                        else:
                                            cross_g = ux * to_y - uy * to_x
                                            side_s = 1 if cross_g >= 0.0 else -1
                                        tang_x, tang_y = (-to_y, to_x) if side_s > 0 else (to_y, -to_x)
                                    else:
                                        side_s = -1
                                        tang_x, tang_y = to_y, -to_x
                                    cand_tx, cand_ty = r.x + tang_x * 0.45, r.y + tang_y * 0.45
                                    tang_blocked = not (
                                        self._movement_clear(r, cand_tx, cand_ty, step_limit)
                                        and not self.is_in_restricted_zone(r.team, cand_tx, cand_ty)
                                    )
                                    if (not tang_blocked) and r.role == "standard":
                                        # Avoid steering passing infantry onto own Fortress pad unless targeting it
                                        fx_o, fy_o = _objective_physical_center(self.arena, "fortress", r.team)
                                        if (
                                            math.hypot(r.target_xy[0] - fx_o, r.target_xy[1] - fy_o) > 2.4
                                            and math.hypot(cand_tx - fx_o, cand_ty - fy_o) < 1.85
                                        ):
                                            tang_blocked = True
                                    if tang_blocked:
                                        side_s = -side_s
                                        tang_x, tang_y = -tang_x, -tang_y
                                    r._avoid_side = side_s
                                    r._avoid_side_until_s = self.match_time_s + 0.60
                                    tang_gain = 1.45 + 1.15 * max(0.0, approach)
                                    avoid_x += tang_x * w_av * tang_gain - to_x * w_av * 0.70
                                    avoid_y += tang_y * w_av * tang_gain - to_y * w_av * 0.70
                        if avoid_x or avoid_y:
                            bx, by = ux + avoid_x, uy + avoid_y
                            bn = math.hypot(bx, by)
                            if bn > 1e-6:
                                ux, uy = bx / bn, by / bn
                    elif self.config.fix_non_sentry_navigation and r.role != "sentry" and r.navigation_stall_s < 0.35:
                        sep_x, sep_y = 0.0, 0.0
                        for other_id, other_r in self.robots.items():
                            if other_id == rid or not other_r.alive:
                                continue
                            ox_d, oy_d = r.x - other_r.x, r.y - other_r.y
                            od = math.hypot(ox_d, oy_d)
                            if 1e-4 < od < 0.75:
                                w_sep = (0.75 - od) / 0.75
                                sep_x += (ox_d / od) * w_sep * 0.65
                                sep_y += (oy_d / od) * w_sep * 0.65
                        if sep_x or sep_y:
                            bx, by = ux + sep_x, uy + sep_y
                            bn = math.hypot(bx, by)
                            if bn > 1e-6:
                                ux, uy = bx / bn, by / bn
                    target_speed = r.speed_mps * speed_mult
                    used_vec_inertia = False
                    if (
                        self.config.enable_sentry27_nav_model
                        and self.config.enable_capability_profiles
                        and r.role == "sentry"
                        and r.body_drive_27 is not None
                    ):
                        # V13: Full `27sentry_ws` Sim2Real-verified 2D speed profile + passage staging +
                        # 68.7ms transport delay & tau=[0.0999, 0.1937]s 4-omni velocity response +
                        # explicit pre-lock/in-tunnel/exit state machine & 4.0s arc-progress watchdog!
                        used_vec_inertia = True
                        drv27 = r.body_drive_27
                        p27 = self._sentry27_params
                        in_pass_now = self._is_passage_point(r.x, r.y)
                        final_in_tunnel = bool(r.waypoints and self._is_passage_point(*r.waypoints[-1]))
                        if in_pass_now and not drv27.was_in_passage:
                            # Passage entry yaw alignment & settle (`floor2_handoff.yaml`: 0.5s align + 0.12s settle)
                            drv27.passage_settle_rem_s = 0.35
                        exited_passage = drv27.was_in_passage and (not in_pass_now)
                        drv27.was_in_passage = in_pass_now
                        if exited_passage:
                            drv27.clear_passage_lock(reason="exited_passage")

                        des_spd = target_speed
                        arc_now = 0.0
                        d_next_p: Optional[float] = None
                        if r.speed_profile_27 is not None and r.speed_profile_27.length_m > 0.15:
                            arc_now, _ = r.speed_profile_27.project_arc(r.x, r.y)
                            prof_v = r.speed_profile_27.speed_at(arc_now) * speed_mult
                            if len(r.waypoints) <= 1:
                                prof_v = min(prof_v, math.sqrt(2.0 * p27.braking_accel_mps2 * max(0.0, dist - 0.08)))
                            elif dist > p27.goal_tolerance_m:
                                prof_v = max(prof_v, min(target_speed, max(0.25, math.sqrt(2.0 * p27.braking_accel_mps2 * dist))))
                            des_spd = min(des_spd, prof_v)
                            d_next_p = r.speed_profile_27.dist_to_next_passage(arc_now)
                        elif len(r.waypoints) <= 1:
                            des_spd = min(des_spd, math.sqrt(2.0 * p27.braking_accel_mps2 * max(0.0, dist - 0.08)))

                        can_lock_passage = (
                            (not final_in_tunnel)
                            and bool(r.waypoints)
                            and drv27.passage_recovery_cooldown_s <= 0.0
                        )
                        if can_lock_passage and in_pass_now:
                            if not drv27.passage_committed:
                                drv27.passage_progress_arc_m = arc_now
                                drv27.passage_no_progress_s = 0.0
                            drv27.passage_committed = True
                            drv27.passage_state = "in_tunnel"
                            drv27.passage_lock_reason = "in_tunnel"
                        elif can_lock_passage and (d_next_p is not None and d_next_p <= 0.70):
                            if not drv27.passage_committed:
                                drv27.passage_progress_arc_m = arc_now
                                drv27.passage_no_progress_s = 0.0
                            drv27.passage_committed = True
                            drv27.passage_state = "pre_lock"
                            drv27.passage_lock_reason = "pre_lock_0p7m"
                        elif (not in_pass_now) or (not r.waypoints):
                            if drv27.passage_committed:
                                drv27.clear_passage_lock(
                                    reason="waypoints_empty" if not r.waypoints else "outside_passage"
                                )

                        # 4.0s arc-length no-progress watchdog: only genuine forward arc advancement resets timer
                        if drv27.passage_committed:
                            if arc_now > drv27.passage_progress_arc_m + 0.12:
                                drv27.passage_progress_arc_m = arc_now
                                drv27.passage_no_progress_s = 0.0
                            else:
                                drv27.passage_no_progress_s += dt
                            if drv27.passage_no_progress_s >= 4.0:
                                was_in_tunnel_at_timeout = in_pass_now
                                drv27.clear_passage_lock(state="recovery", reason="watchdog_4s_no_progress")
                                drv27.passage_recovery_cooldown_s = 1.5
                                r.waypoints = []
                                r.speed_profile_27 = None
                                r.navigation_replans += 1
                                supply_fb = _semantic_anchor(self.arena, "supply", r.team)
                                if was_in_tunnel_at_timeout:
                                    # Inside tunnel: find nearest reachable non-tunnel local exit (supply fallback only if unreachable)
                                    recovery_goal = self._find_local_tunnel_exit(r, supply_fb)
                                else:
                                    # Outside tunnel (pre-lock blockage): avoid returning current spot; detour to requested non-tunnel goal
                                    req_g = self._ensure_non_tunnel_final_target(
                                        r.team, r.requested_goal_xy, supply_fb, self._nav_arena_for_robot(r)
                                    )
                                    recovery_goal = req_g if math.hypot(req_g[0] - r.x, req_g[1] - r.y) > 0.5 else supply_fb
                                self._plan_waypoints(r, recovery_goal)
                                # Refresh corridor & direction immediately on this tick so we never execute old blocked PD
                                active_corridor = (
                                    detect_active_doghole_corridor(r.x, r.y, r.waypoints)
                                    if (r.waypoints and cad_arena is not None)
                                    else None
                                )
                                if r.waypoints:
                                    tx, ty = r.waypoints[0]
                                    dx, dy = tx - r.x, ty - r.y
                                    dist = math.hypot(dx, dy)
                                    if dist > 1e-9:
                                        ux, uy = dx / dist, dy / dist
                                    else:
                                        ux, uy = 0.0, 0.0
                                else:
                                    ux, uy, des_spd = 0.0, 0.0, 0.0

                        if drv27.passage_settle_rem_s > 0.0:
                            drv27.passage_settle_rem_s = max(0.0, drv27.passage_settle_rem_s - dt)
                            des_spd = min(des_spd, 0.45 * p27.passage_entry_mps)

                        if active_corridor is not None:
                            cmd_vx_27, cmd_vy_27, _ = compute_doghole_aligned_velocity(
                                r.x,
                                r.y,
                                r.vx,
                                r.vy,
                                max(0.45, des_spd),
                                active_corridor,
                                lead_x_s=0.17,
                                lead_y_s=0.28,
                            )
                        else:
                            cmd_vx_27, cmd_vy_27 = ux * des_spd, uy * des_spd
                        vx_cmd, vy_cmd = drv27.step_velocity(
                            r.vx,
                            r.vy,
                            cmd_vx_27,
                            cmd_vy_27,
                            dt,
                            p27,
                            max_speed_mps=max(0.25, des_spd),
                        )
                        nx = r.x + vx_cmd * dt
                        ny = r.y + vy_cmd * dt
                        step_dist = math.hypot(nx - r.x, ny - r.y)
                    elif (
                        self.config.enable_capability_profiles
                        and self.config.enable_v12_preheal_action
                        and r.role == "sentry"
                    ):
                        # V12.8 P1b: True 2D vector chassis inertia aligned to 27sentry_ws real vehicle
                        # (max_accel_mps2=2.0, braking_accel_mps2=1.5) — gives realistic braking glide &
                        # momentum overshoot on direction reversals instead of instant 180-deg snapping.
                        used_vec_inertia = True
                        des_spd = (
                            min(target_speed, math.sqrt(2.0 * 1.5 * dist))
                            if len(r.waypoints) <= 1
                            else target_speed
                        )
                        if active_corridor is not None:
                            v_des_x, v_des_y, _ = compute_doghole_aligned_velocity(
                                r.x,
                                r.y,
                                r.vx,
                                r.vy,
                                max(0.40, des_spd),
                                active_corridor,
                                lead_x_s=0.08,
                                lead_y_s=0.14,
                            )
                        else:
                            v_des_x = ux * des_spd
                            v_des_y = uy * des_spd
                        dvx = v_des_x - r.vx
                        dvy = v_des_y - r.vy
                        dv_norm = math.hypot(dvx, dvy)
                        cur_spd_v = math.hypot(r.vx, r.vy)
                        is_braking = (v_des_x * r.vx + v_des_y * r.vy < 0.0) or (des_spd < cur_spd_v - 1e-3)
                        a_eff = 1.5 if is_braking else 2.0
                        max_dv = a_eff * dt
                        if dv_norm > max_dv and dv_norm > 1e-9:
                            vx_cmd = r.vx + dvx * (max_dv / dv_norm)
                            vy_cmd = r.vy + dvy * (max_dv / dv_norm)
                        else:
                            vx_cmd, vy_cmd = v_des_x, v_des_y
                        cmd_spd = math.hypot(vx_cmd, vy_cmd)
                        max_allow_spd = max(target_speed, cur_spd_v - 1.5 * dt)
                        if cmd_spd > max_allow_spd and cmd_spd > 1e-9:
                            vx_cmd *= max_allow_spd / cmd_spd
                            vy_cmd *= max_allow_spd / cmd_spd
                        nx = r.x + vx_cmd * dt
                        ny = r.y + vy_cmd * dt
                        step_dist = math.hypot(nx - r.x, ny - r.y)
                    elif self.config.enable_capability_profiles and r.role == "sentry":
                        cur_speed = math.hypot(r.vx, r.vy)
                        eff_speed = min(target_speed, cur_speed + 4.5 * dt)
                        step_dist = min(dist, eff_speed * dt)
                        nx = r.x + ux * step_dist
                        ny = r.y + uy * step_dist
                    elif self.config.enable_v13_aligned_physics and r.role in ("standard", "hero_engineer"):
                        # V13 RMUL/RMUC aligned 2D vector accel/brake inertia for Infantry (1.85/1.50) and
                        # Heavy uninstalled (1.25/1.20) / installed (1.00/1.05).
                        used_vec_inertia = True
                        spec_m = aligned_robot_physics_spec(
                            r.role,
                            r.chassis_power_w,
                            barrel_installed=(r.phase == HeroEngineerPhase.COMBAT),
                        )
                        des_spd = (
                            min(target_speed, math.sqrt(2.0 * spec_m.braking_accel_mps2 * dist))
                            if len(r.waypoints) <= 1
                            else target_speed
                        )
                        if active_corridor is not None:
                            v_des_x, v_des_y, _ = compute_doghole_aligned_velocity(
                                r.x,
                                r.y,
                                r.vx,
                                r.vy,
                                max(0.40, des_spd),
                                active_corridor,
                                lead_x_s=0.08,
                                lead_y_s=0.14,
                            )
                        else:
                            v_des_x = ux * des_spd
                            v_des_y = uy * des_spd
                        dvx = v_des_x - r.vx
                        dvy = v_des_y - r.vy
                        dv_norm = math.hypot(dvx, dvy)
                        cur_spd_v = math.hypot(r.vx, r.vy)
                        is_braking = (v_des_x * r.vx + v_des_y * r.vy < 0.0) or (des_spd < cur_spd_v - 1e-3)
                        a_eff = spec_m.braking_accel_mps2 if is_braking else spec_m.max_accel_mps2
                        max_dv = a_eff * dt
                        if dv_norm > max_dv and dv_norm > 1e-9:
                            vx_cmd = r.vx + dvx * (max_dv / dv_norm)
                            vy_cmd = r.vy + dvy * (max_dv / dv_norm)
                        else:
                            vx_cmd, vy_cmd = v_des_x, v_des_y
                        cmd_spd = math.hypot(vx_cmd, vy_cmd)
                        max_allow_spd = max(target_speed, cur_spd_v - spec_m.braking_accel_mps2 * dt)
                        if cmd_spd > max_allow_spd and cmd_spd > 1e-9:
                            vx_cmd *= max_allow_spd / cmd_spd
                            vy_cmd *= max_allow_spd / cmd_spd
                        nx = r.x + vx_cmd * dt
                        ny = r.y + vy_cmd * dt
                        step_dist = math.hypot(nx - r.x, ny - r.y)
                    elif self.config.enable_strict_stair_physics:
                        # Realistic RMUC chassis acceleration (~8.5 m/s^2) so standstill robots still need run-up to climb stairs
                        cur_speed = math.hypot(r.vx, r.vy)
                        eff_speed = min(target_speed, cur_speed + 8.5 * dt)
                        step_dist = min(dist, eff_speed * dt)
                        nx = r.x + ux * step_dist
                        ny = r.y + uy * step_dist
                    else:
                        eff_speed = target_speed
                        step_dist = min(dist, eff_speed * dt)
                        nx = r.x + ux * step_dist
                        ny = r.y + uy * step_dist
                    if self.config.enable_robot_collision:
                        nx, ny = self._apply_tangential_collision_slide(r, nx, ny)
                    if not (
                        self._movement_clear(r, nx, ny, step_limit)
                        and not self.is_in_restricted_zone(r.team, nx, ny)
                    ) and (used_vec_inertia or ux != ux_raw or uy != uy_raw):
                        # If inertial overshoot or soft separation deflected into a wall corner, retry pure waypoint step
                        pure_step = min(dist, (0.45 * target_speed * dt) if used_vec_inertia else step_dist)
                        rx_pure = r.x + ux_raw * pure_step
                        ry_pure = r.y + uy_raw * pure_step
                        if self.config.enable_robot_collision:
                            rx_pure, ry_pure = self._apply_tangential_collision_slide(r, rx_pure, ry_pure)
                        if self._movement_clear(r, rx_pure, ry_pure, step_limit) and not self.is_in_restricted_zone(
                            r.team, rx_pure, ry_pure
                        ):
                            nx, ny = rx_pure, ry_pure
                    # V12.3 Stair ascent run-up speed check: climbing a vertical stair riser (dz >= 0.09m, not a smooth ramp)
                    # requires approach velocity >= stair_climb_min_speed_mps (descending needs no run-up).
                    stair_ascent_blocked = False
                    if (
                        self.config.enable_strict_stair_physics
                        and cad_arena is not None
                        and self._movement_clear(r, nx, ny, step_limit)
                    ):
                        z_cand = _arena_elevation(self.arena, nx, ny)
                        if (z_cand - r.z) >= 0.09 and not cad_arena.can_move((r.x, r.y), (nx, ny), max_step_m=0.07):
                            s_len = math.hypot(nx - r.x, ny - r.y)
                            v_approach = (
                                (r.prev_vx * (nx - r.x) + r.prev_vy * (ny - r.y)) / max(1e-6, s_len)
                            )
                            base_stair_v = (
                                float(self.config.heavy_stair_climb_min_speed_mps)
                                if r.role == "hero_engineer"
                                else float(self.config.stair_climb_min_speed_mps)
                            )
                            # V12.6: Cap stair run-up threshold proportionally to the robot's current achievable
                            # speed so stairs_only Sentry/Heavy in ATTACK or low-speed mode never loop infinitely,
                            # while 0-speed standstill climbs remain blocked until a run-up completes.
                            eff_stair_v = min(base_stair_v, max(0.38, 0.72 * target_speed))
                            req_stair_v = (
                                eff_stair_v
                                if r.z <= 0.08
                                else 0.70 * eff_stair_v
                            )
                            if v_approach < req_stair_v:
                                stair_ascent_blocked = True
                                if self.match_time_s >= r._stair_runup_cd_until_s and s_len > 1e-6:
                                    if (self.match_time_s - r._stair_runup_fail_t) > 4.5:
                                        r._stair_runup_fail_count = 0
                                    r._stair_runup_fail_count += 1
                                    r._stair_runup_fail_t = self.match_time_s
                                    # If repeated stair run-up still fails (e.g. respawned in cramped stair foot
                                    # or blocked behind), detour around the stair riser via adjacent ramp/tunnel!
                                    if r._stair_runup_fail_count >= 2:
                                        now_t = float(self.match_time_s)
                                        r.detour_blocked_disks = [
                                            d for d in r.detour_blocked_disks if d[3] > now_t
                                        ]
                                        r.detour_blocked_disks.append((float(nx), float(ny), 0.65, now_t + 5.0))
                                        r._stair_runup_fail_count = 0
                                        r._stair_runup_until_s = -1e9
                                        r._stair_runup_cd_until_s = now_t + 1.5
                                        r.waypoints = []
                                        r.navigation_replans += 1
                                        self._plan_waypoints(r, r.planned_goal_xy)
                                    else:
                                        bx_u = -(nx - r.x) / s_len
                                        by_u = -(ny - r.y) / s_len
                                        inserted_runup = False
                                        for back_d in (1.05, 0.85, 0.65, 0.45):
                                            rx_b = r.x + bx_u * back_d
                                            ry_b = r.y + by_u * back_d
                                            if self._movement_clear(r, rx_b, ry_b, step_limit) and not self.is_in_restricted_zone(
                                                r.team, rx_b, ry_b
                                            ):
                                                r.waypoints.insert(0, (rx_b, ry_b))
                                                r._stair_runup_cd_until_s = self.match_time_s + 1.4
                                                r._stair_runup_until_s = self.match_time_s + 1.4
                                                inserted_runup = True
                                                break
                                        if not inserted_runup:
                                            # No backward room to build run-up speed -> immediately detour around stair
                                            now_t = float(self.match_time_s)
                                            r.detour_blocked_disks = [
                                                d for d in r.detour_blocked_disks if d[3] > now_t
                                            ]
                                            r.detour_blocked_disks.append((float(nx), float(ny), 0.65, now_t + 5.0))
                                            r._stair_runup_fail_count = 0
                                            r._stair_runup_cd_until_s = now_t + 1.5
                                            r.waypoints = []
                                            r.navigation_replans += 1
                                            self._plan_waypoints(r, r.planned_goal_xy)
                            else:
                                r._stair_runup_fail_count = 0
                                r._stair_runup_until_s = -1e9
                    if (
                        (not stair_ascent_blocked)
                        and self._movement_clear(r, nx, ny, step_limit)
                        and not self.is_in_restricted_zone(r.team, nx, ny)
                    ):
                        r.vx = (nx - r.x) / dt
                        r.vy = (ny - r.y) / dt
                        r.x, r.y = nx, ny
                        r.z = _arena_elevation(self.arena, nx, ny)
                    elif (
                        (not stair_ascent_blocked)
                        and self._movement_clear(r, nx, r.y, step_limit)
                        and not self.is_in_restricted_zone(r.team, nx, r.y)
                    ):
                        r.vx = (nx - r.x) / dt
                        r.vy = 0.0
                        r.x = nx
                        r.z = _arena_elevation(self.arena, r.x, r.y)
                    elif (
                        (not stair_ascent_blocked)
                        and self._movement_clear(r, r.x, ny, step_limit)
                        and not self.is_in_restricted_zone(r.team, r.x, ny)
                    ):
                        r.vx = 0.0
                        r.vy = (ny - r.y) / dt
                        r.y = ny
                        r.z = _arena_elevation(self.arena, r.x, r.y)
                    else:
                        r.vx, r.vy = 0.0, 0.0
                    # Smooth 3-step stair elevation cap (0.20..0.40m) so Heavy doesn't spike onto CAD riser mesh
                    if enable_lob and r.role == "hero_engineer" and cad_arena is not None and cad_arena.is_on_heavy_stairs(r.x, r.y):
                        r.z = min(0.40, r.z)
                else:
                    if len(r.waypoints) > 1 or (
                        r.waypoints
                        and (
                            self.config.enable_sentry27_nav_model
                            or math.hypot(r.target_xy[0] - r.x, r.target_xy[1] - r.y) <= stop_distance
                        )
                    ):
                        r.waypoints.pop(0)
                    if not r.waypoints:
                        r.speed_profile_27 = None
                        if r.body_drive_27 is not None:
                            r.body_drive_27.was_in_passage = self._is_passage_point(r.x, r.y)
                            if r.body_drive_27.passage_committed:
                                r.body_drive_27.clear_passage_lock(reason="endpoint_reached")
                    if (
                        self.config.enable_capability_profiles
                        and self.config.enable_v12_preheal_action
                        and r.role == "sentry"
                    ):
                        # Smooth inertial braking at arrival instead of instant velocity snap
                        spd_rem = math.hypot(r.vx, r.vy)
                        if spd_rem <= 0.12:
                            r.vx, r.vy = 0.0, 0.0
                        else:
                            new_spd = max(0.0, spd_rem - 1.5 * dt)
                            r.vx *= new_spd / spd_rem
                            r.vy *= new_spd / spd_rem
                    else:
                        r.vx, r.vy = 0.0, 0.0

            # Track irregular motion score (abrupt direction flips / acceleration jitter)
            dv = math.hypot(r.vx - r.prev_vx, r.vy - r.prev_vy)
            accel = dv / max(1e-6, dt)
            prev_spd = math.hypot(r.prev_vx, r.prev_vy)
            cur_spd = math.hypot(r.vx, r.vy)
            dir_flip = 0.0
            if prev_spd > 0.25 and cur_spd > 0.25:
                cos_ang = max(-1.0, min(1.0, (r.vx * r.prev_vx + r.vy * r.prev_vy) / (prev_spd * cur_spd)))
                dir_flip = 0.5 * (1.0 - cos_ang)  # 0 straight, 0.5 perpendicular, 1.0 reversal
            inst_irregular = min(1.0, max(dir_flip * 1.6, max(0.0, accel - 4.0) / 12.0))
            r.irregular_motion_score = 0.78 * r.irregular_motion_score + 0.22 * inst_irregular
            r.prev_vx, r.prev_vy = r.vx, r.vy

            if cad_arena is not None:
                self._recover_stalled_navigation(r, dt)
                if (
                    r.body_drive_27 is not None
                    and r.body_drive_27.passage_committed
                    and not r.waypoints
                ):
                    r.body_drive_27.clear_passage_lock(reason="waypoints_empty")
                terrain_block = self._compute_terrain_fire_block_reason(
                    r, x_before, y_before, z_before, cad_arena, ordinary_step_limit
                )
                if terrain_block is not None and r.fire_block_reason is None:
                    r.fire_block_reason = terrain_block

            if enable_terrain_leap:
                self._update_terrain_leap_buffs(r, cad_arena, dt)

            if self.is_in_restricted_zone(r.team, r.x, r.y):
                self.restricted_zone_violations += 1

            # Supply zone heal + ammo replenishment (V4: sentry cap + cooldown + anti-camping penalty)
            sx, sy = supply_by_team[r.team]
            supply_dist = math.hypot(r.x - sx, r.y - sy)
            lam_heal = (
                self._logistics_factor(r.team)
                if (self.config.enable_teammate_respawn or self.config.enable_official_sentry_supply_heal)
                else 1.0
            )
            in_supply_heal = False
            if r.role == "sentry":
                if supply_dist < 2.2 and (not r.weakened):
                    in_supply_heal = True
                    if self.config.enable_official_sentry_supply_heal:
                        # RMUC 2027 §5.3.1 & Table 5-19: continuous 10% Max HP/s * λ (25%/s * λ after 4:00 & strict OOC >= 6s)
                        post_4m_ooc = self.match_time_s >= 240.0 and self._is_out_of_combat(r)
                        heal_rate = (0.25 if post_4m_ooc else 0.10) * r.max_hp * lam_heal
                        r.hp = min(r.max_hp, r.hp + heal_rate * dt)
                        if (not enable_gold) and r.ammo < r.max_ammo:
                            r.ammo = min(r.max_ammo, r.ammo + max(1, int(40 * dt)))

                        if rid == "blue_sentry":
                            hp_ratio = r.hp / max(1.0, r.max_hp)
                            # Only penalize camping in Supply once already full (>=95% HP); never penalize healing.
                            if hp_ratio >= 0.95 and (not r.weakened) and (not r.needs_supply_heal):
                                self._step_supply_camp_penalty += (
                                    self.config.supply_camp_penalty_per_s * dt
                                )
                    else:
                        heal_rate = 0.10 * r.max_hp * lam_heal  # RMUC 2027: 10% Max HP/s * λ
                        if (
                            self.match_time_s + 1e-9 >= r.supply_cooldown_until_s
                            and r.hp < r.max_hp
                            and r.supply_heal_remaining > 0.0
                        ):
                            heal_amt = min(heal_rate * dt, r.max_hp - r.hp, r.supply_heal_remaining)
                            r.hp = min(r.max_hp, r.hp + heal_amt)
                            r.supply_heal_remaining = max(0.0, r.supply_heal_remaining - heal_amt)
                            if r.supply_heal_remaining <= 1e-9 or r.hp >= r.max_hp - 1e-9:
                                r.supply_cooldown_until_s = (
                                    self.match_time_s + self.config.supply_heal_cooldown_s
                                )
                                r.supply_heal_remaining = self.config.supply_heal_cap_per_visit
                        if (not enable_gold) and r.ammo < r.max_ammo:
                            r.ammo = min(r.max_ammo, r.ammo + max(1, int(40 * dt)))

                        if rid == "blue_sentry":
                            hp_ratio = r.hp / max(1.0, r.max_hp)
                            on_cooldown = (self.match_time_s + 1e-9) < r.supply_cooldown_until_s
                            if hp_ratio > 0.80 or (on_cooldown and hp_ratio > 0.50):
                                self._step_supply_camp_penalty += (
                                    self.config.supply_camp_penalty_per_s * dt
                                )
            elif supply_dist < 2.0 and (not r.weakened):
                in_supply_heal = True
                # §5.3.1 & Table 5-19: 10% Max HP/s * λ (25%/s * λ after 4:00 when strictly OOC >= 6s)
                post_4m_ooc = (
                    self.config.enable_teammate_respawn
                    and self.match_time_s >= 240.0
                    and self._is_out_of_combat(r)
                )
                heal_rate = (0.25 if post_4m_ooc else 0.10) * r.max_hp * lam_heal
                r.hp = min(r.max_hp, r.hp + heal_rate * dt)
                if (not enable_gold) and r.ammo < r.max_ammo:
                    r.ammo = min(r.max_ammo, r.ammo + max(1, int(40 * dt)))

            # RMUC 2027 §5.3.1 & Q&A #48/#308: Outpost buff point heals at 50% of current Supply Zone rate
            # (inherits 10% / post-4:00-OOC-25% and logistics factor λ, works even in combat)
            if (
                not in_supply_heal
                and (not r.weakened)
                and r.hp < r.max_hp
                and (self.config.enable_teammate_respawn or self.config.enable_official_sentry_supply_heal)
            ):
                lm_op = _build_arena_landmarks(self.arena)
                for op_side in ("blue", "red"):
                    op_pos = f"{op_side}_outpost_pos"
                    if (
                        self.team_outpost_buff_disabled_s.get(op_side, 0.0) <= 0.0
                        and self.position_owner.get(op_pos) == r.team
                        and self.position_full_control.get(op_pos, False)
                    ):
                        ox_h, oy_h = lm_op[op_side]["outpost"]
                        if (r.x - ox_h) ** 2 + (r.y - oy_h) ** 2 <= 4.84:
                            post_4m_ooc = self.match_time_s >= 240.0 and self._is_out_of_combat(r)
                            outpost_heal_rate = 0.5 * (0.25 if post_4m_ooc else 0.10) * r.max_hp * lam_heal
                            r.hp = min(r.max_hp, r.hp + outpost_heal_rate * dt)
                            break

            # RMUC 2027 §5.6.4.3 & §5.5.1 Table 5-14: Own 制高点 non-remote ammo + first-time +300 XP for Infantry
            on_own_hg = self._is_on_own_highground(r)
            if (
                on_own_hg
                and self.config.enable_capability_profiles
                and r.role == "standard"
                and "highground" not in r.terrain_xp_claimed
            ):
                r.terrain_xp_claimed.add("highground")
                self._grant_infantry_xp(r, 300.0)
            if (not enable_gold) and enable_lob and r.ammo < r.max_ammo and on_own_hg:
                r.ammo = min(r.max_ammo, r.ammo + max(1, int(10 * dt)))

        # 1b) V9 per-role inter-robot hard collision depenetration + post-depenetration safety re-verification
        if self.config.enable_robot_collision:
            post_move_pos = {rid: (float(self.robots[rid].x), float(self.robots[rid].y)) for rid in self._robot_order}
            self._resolve_robot_collisions()
            if cad_arena is not None:
                for rid in self._robot_order:
                    r_p = self.robots[rid]
                    if not r_p.alive:
                        continue
                    pmx, pmy = post_move_pos[rid]
                    if abs(r_p.x - pmx) > 1e-6 or abs(r_p.y - pmy) > 1e-6:
                        xb_p, yb_p, zb_p = pre_move_pos[rid]
                        # Union of pre-move, post-move, and post-depenetration terrain firing bans
                        post_dep_reason = self._compute_terrain_fire_block_reason(
                            r_p, xb_p, yb_p, zb_p, cad_arena, ordinary_step_limit
                        )
                        if post_dep_reason is not None and r_p.fire_block_reason is None:
                            r_p.fire_block_reason = post_dep_reason
                        if self.is_in_restricted_zone(r_p.team, r_p.x, r_p.y):
                            self.restricted_zone_violations += 1
                            r_p.vx, r_p.vy = 0.0, 0.0

        # 2) Combat / firing using per-robot independent RNG streams
        for rid in self._robot_order:
            shooter = self.robots[rid]
            if shooter.role == "sentry" and shooter.locked_target_id is not None:
                locked = self.robots.get(shooter.locked_target_id)
                if locked is None or not self._valid_combat_target(shooter, locked):
                    shooter.locked_target_id = None
            if not shooter.alive or shooter.weakened or shooter.fire_block_reason is not None:
                continue
            if shooter.role == "hero_engineer" and shooter.phase != HeroEngineerPhase.COMBAT:
                continue

            # V12.3 Continuous 25Hz gimbal tracking toward active target (runs even during fire cooldown)
            heavy_lobbing_now = self.can_heavy_lob_enemy_base(shooter)
            if self.config.enable_gimbal_tracking_gate and not heavy_lobbing_now:
                aim_xyz = self._peek_gimbal_aim_xyz(shooter)
                if aim_xyz is not None:
                    self._step_gimbal_toward(shooter, aim_xyz, dt)
                elif math.hypot(shooter.vx, shooter.vy) > 0.25:
                    self._step_gimbal_angles(shooter, math.atan2(shooter.vy, shooter.vx), 0.0, dt)

            if shooter.fire_cooldown_s > 0.0:
                continue
            if shooter.ammo <= 0 and not (enable_fortress and self._can_fire_ammo(shooter)):
                continue

            shot_heat_mult = 1.0
            if shooter.role == "sentry":
                _, _, _, shot_heat_mult = self._sentry_posture_modifiers(shooter)
            shot_heat = shooter.heat_per_shot * shot_heat_mult
            heat_cap = (
                shooter.max_heat - 1e-6
                if self.config.enforce_firmware_heat_limit
                else shooter.max_heat * 1.1
            )
            if shooter.heat + shot_heat > heat_cap:
                continue

            shooter_atk_mult = self._robot_combat_modifiers(shooter)[0] if enable_large_rune else 1.0

            # Heavy lobbing constraint (a): when stationed at lob spot with enemy base lob-eligible,
            # Heavy robot focuses exclusively on lobbing the enemy base and does NOT shoot other robots.
            target = None if heavy_lobbing_now else self._select_combat_target(shooter)
            target_outpost_side = (
                None
                if heavy_lobbing_now
                else (self._target_outpost_side(shooter) if self.config.enable_outpost_attack else None)
            )
            prefer_outpost = (
                target_outpost_side is not None
                and self.config.enable_semantic_queue
                and shooter.role == "sentry"
                and (self._effective_semantic_context(shooter.team) or {}).get("priority") == "outpost"
            )
            intercepted_enemy_target: Optional[RobotState] = None
            if target is None or prefer_outpost:
                if heavy_lobbing_now:
                    rng = self._robot_rngs[rid]
                    enemy_team = "red" if shooter.team == "blue" else "blue"
                    hit_prob = self._heavy_base_lob_hit_probability(shooter)
                    if self._consume_ammo(shooter):
                        shooter.last_fired_time_s = self.match_time_s
                        shooter.heat += shot_heat
                        shooter.fire_cooldown_s = shooter.fire_interval_s
                        shooter.last_42mm_fire_time_s = self.match_time_s
                        if rng.random() < hit_prob:
                            applied_lob = self.apply_base_damage(enemy_team, shooter.damage_per_shot * shooter_atk_mult)
                            if applied_lob > 0.0:
                                bx_t, by_t = _objective_physical_center(self.arena, "base", enemy_team)
                                self.last_substep_hit_events.append(
                                    {
                                        "kind": "lob",
                                        "shooter_id": rid,
                                        "target_id": f"{enemy_team}_base",
                                        "team": shooter.team,
                                        "from": (float(shooter.x), float(shooter.y)),
                                        "to": (float(bx_t), float(by_t)),
                                        "dmg": round(float(applied_lob), 1),
                                    }
                                )
                elif target_outpost_side is not None:
                    ox_t, oy_t = _objective_physical_center(self.arena, "outpost", target_outpost_side)
                    out_xyz = (float(ox_t), float(oy_t), 1.62)
                    if self.config.enable_gimbal_tracking_gate:
                        if not self._is_gimbal_aligned(shooter, out_xyz):
                            shooter.fire_block_reason = "gimbal_tracking"
                            continue
                    if self.config.enable_robot_ballistic_occlusion:
                        blk = self._find_ballistic_blocker(shooter, out_xyz, exclude_id=None)
                        if blk is not None:
                            if not blk.alive:
                                shooter.fire_block_reason = "corpse_blocked"
                                continue
                            if blk.team == shooter.team:
                                if self._handle_friendly_line_of_fire(
                                    shooter, blk, shot_heat, shooter_atk_mult, use_v8_buffs
                                ):
                                    continue
                                continue
                            intercepted_enemy_target = blk
                        else:
                            shooter._friendly_block_id = None
                    if intercepted_enemy_target is None:
                        rng = self._robot_rngs[rid]
                        enemy_team = self.outpost_owner.get(f"{target_outpost_side}_outpost_pos", target_outpost_side)
                        hit_prob = self._outpost_hit_probability(shooter, pos_side=target_outpost_side)
                        if self._consume_ammo(shooter):
                            shooter.last_fired_time_s = self.match_time_s
                            shooter.heat += shot_heat
                            shooter.fire_cooldown_s = shooter.fire_interval_s / max(0.1, self.config.outpost_fire_rate_mult)
                            if shooter.role == "hero_engineer":
                                shooter.last_42mm_fire_time_s = self.match_time_s
                            if shooter.role == "standard":
                                self._grant_infantry_xp(shooter, 1.0)
                            if rng.random() < hit_prob:
                                dmg = shooter.damage_per_shot * shooter_atk_mult
                                def_b = 0.0
                                if self.rune_buff_remaining_s.get(enemy_team, 0.0) > 0.0:
                                    def_b = max(def_b, self.config.small_rune_defense_buff)
                                if self.large_rune_buff_remaining_s.get(enemy_team, 0.0) > 0.0:
                                    def_b = max(def_b, self.large_rune_def_buff.get(enemy_team, 0.0))
                                if enable_gold:
                                    def_b = max(def_b, self.team_assembly_def_buff.get(enemy_team, 0.0))
                                dmg *= max(0.0, 1.0 - def_b)
                                applied_out = self.apply_outpost_damage(target_outpost_side, dmg)
                                if applied_out > 0.0:
                                    if shooter.role == "standard":
                                        self._grant_infantry_xp(shooter, 2.0 * applied_out)
                                    self.last_substep_hit_events.append(
                                        {
                                            "kind": "outpost",
                                            "shooter_id": rid,
                                            "target_id": f"{target_outpost_side}_outpost",
                                            "team": shooter.team,
                                            "from": (float(shooter.x), float(shooter.y)),
                                            "to": (float(ox_t), float(oy_t)),
                                            "dmg": round(float(applied_out), 1),
                                        }
                                    )
                                    if rid == "blue_sentry":
                                        self._step_ego_direct_dmg += applied_out
                                        if shooter.posture == SentryPosture.ATTACK:
                                            self._step_ego_attack_posture_dmg += applied_out
                elif target is None and self.can_flat_attack_enemy_base(shooter):
                    enemy_team = "red" if shooter.team == "blue" else "blue"
                    bx_t, by_t = _objective_physical_center(self.arena, "base", enemy_team)
                    base_xyz = (float(bx_t), float(by_t), 0.70)
                    if self.config.enable_gimbal_tracking_gate:
                        if not self._is_gimbal_aligned(shooter, base_xyz):
                            shooter.fire_block_reason = "gimbal_tracking"
                            continue
                    if self.config.enable_robot_ballistic_occlusion:
                        blk = self._find_ballistic_blocker(shooter, base_xyz, exclude_id=None)
                        if blk is not None:
                            if not blk.alive:
                                shooter.fire_block_reason = "corpse_blocked"
                                continue
                            if blk.team == shooter.team:
                                self._handle_friendly_line_of_fire(
                                    shooter, blk, shot_heat, shooter_atk_mult, use_v8_buffs
                                )
                                continue
                            intercepted_enemy_target = blk
                        else:
                            shooter._friendly_block_id = None
                    if intercepted_enemy_target is None:
                        rng = self._robot_rngs[rid]
                        base_open = self.base_armor_open.get(enemy_team, False)
                        hit_prob = self._flat_base_hit_probability(shooter, bx_t, by_t, base_open)
                        if self._consume_ammo(shooter):
                            shooter.last_fired_time_s = self.match_time_s
                            shooter.heat += shot_heat
                            shooter.fire_cooldown_s = shooter.fire_interval_s
                            if shooter.role == "hero_engineer":
                                shooter.last_42mm_fire_time_s = self.match_time_s
                            if shooter.role == "standard":
                                self._grant_infantry_xp(shooter, 1.0)
                            if rng.random() < hit_prob:
                                applied_base = self.apply_base_damage(enemy_team, shooter.damage_per_shot * shooter_atk_mult)
                                if applied_base > 0.0:
                                    if shooter.role == "standard":
                                        self._grant_infantry_xp(shooter, float(math.ceil(applied_base * 0.5)))
                                    self.last_substep_hit_events.append(
                                        {
                                            "kind": "base",
                                            "shooter_id": rid,
                                            "target_id": f"{enemy_team}_base",
                                            "team": shooter.team,
                                            "from": (float(shooter.x), float(shooter.y)),
                                            "to": (float(bx_t), float(by_t)),
                                            "dmg": round(float(applied_base), 1),
                                        }
                                    )
                                    if rid == "blue_sentry":
                                        self._step_ego_direct_dmg += applied_base
                                        if shooter.posture == SentryPosture.ATTACK:
                                            self._step_ego_attack_posture_dmg += applied_base
                if intercepted_enemy_target is None:
                    continue
                target = intercepted_enemy_target

            # V12.3 Gimbal alignment fire-control gate & 3D robot ballistic occlusion for robot targets
            tgt_xyz = (
                float(target.x),
                float(target.y),
                float(target.z + self._role_armor_height_m(target.role)),
            )
            if self.config.enable_gimbal_tracking_gate:
                if not self._is_gimbal_aligned(shooter, tgt_xyz):
                    shooter.fire_block_reason = "gimbal_tracking"
                    continue
            if self.config.enable_robot_ballistic_occlusion:
                blk = self._find_ballistic_blocker(shooter, tgt_xyz, exclude_id=target.robot_id)
                if blk is not None:
                    if not blk.alive:
                        shooter.fire_block_reason = "corpse_blocked"
                        continue
                    if blk.team == shooter.team:
                        self._handle_friendly_line_of_fire(
                            shooter, blk, shot_heat, shooter_atk_mult, use_v8_buffs
                        )
                        continue
                    # Enemy body-block: trajectory hits the intervening enemy robot instead!
                    target = blk
                else:
                    shooter._friendly_block_id = None

            rng = self._robot_rngs[rid]
            dist = math.hypot(target.x - shooter.x, target.y - shooter.y)
            hit_prob = self._hit_probability(
                dist,
                elevated=shooter.z > target.z + 0.2,
                shooter=shooter,
                target=target,
            )
            # §5.7.3: Human-operated robots (non-sentry) suffer severe accuracy drop while dart-blinded
            if (
                self.config.enable_dart_blindness
                and shooter.role != "sentry"
                and self.team_dart_blind_remaining_s.get(shooter.team, 0.0) > 0.0
            ):
                hit_prob *= self.config.dart_blindness_hit_prob_mult

            if not self._consume_ammo(shooter):
                continue
            shooter.last_fired_time_s = self.match_time_s
            target_lobbing_base = (
                target.role == "hero_engineer" and self.can_heavy_lob_enemy_base(target)
            )
            shooter.heat += shot_heat
            # V11.2 smart ammo-conservation burst throttle: at long range (>=5.0m) against a spinning,
            # non-low-HP, non-lobbing target when sentry ammo is tight (<120), throttle fire rate ~0.67x
            # to avoid dumping ammo into <10% shots while NEVER refusing to shoot.
            if (
                self.config.enable_v11_tactical_reward
                and shooter.role == "sentry"
                and dist >= 5.0
                and target.is_spinning
                and (target.hp / max(1.0, target.max_hp)) >= 0.30
                and (not target_lobbing_base)
                and shooter.ammo < 120
            ):
                shooter.fire_cooldown_s = shooter.fire_interval_s * 1.5
            else:
                shooter.fire_cooldown_s = shooter.fire_interval_s
            if shooter.role == "hero_engineer":
                shooter.last_42mm_fire_time_s = self.match_time_s
            if shooter.role == "standard":
                self._grant_infantry_xp(shooter, 1.0)

            if rng.random() < hit_prob:
                if self._is_robot_invulnerable(target):
                    dmg = 0.0
                else:
                    dmg = shooter.damage_per_shot * shooter_atk_mult
                    # Target defense / vulnerability modifiers
                    if use_v8_buffs:
                        _, dmg_mult, _ = self._robot_combat_modifiers(target)
                        dmg *= dmg_mult
                    else:
                        if target.role == "sentry":
                            _, _, dmg_mult, _ = self._sentry_posture_modifiers(target)
                            dmg *= dmg_mult
                        elif (
                            target.role == "hero_engineer"
                            and target.phase != HeroEngineerPhase.COMBAT
                            and self.match_time_s < self.config.heavy_early_defense_duration_s
                        ):
                            # RMUC 2027 V1.0.0: Heavy Robot 50% defense buff in first 180s before 42mm
                            dmg *= 0.50
                        if self.rune_buff_remaining_s.get(target.team, 0.0) > 0.0:
                            dmg *= max(0.0, 1.0 - self.config.small_rune_defense_buff)

                if dmg > 0.0:
                    applied_rob = min(target.hp, dmg)
                    target.hp = max(0.0, target.hp - dmg)
                    self.team_total_damage_dealt[shooter.team] += applied_rob
                    target.last_damaged_time_s = self.match_time_s
                    self._record_robot_damage_event(target, applied_rob)
                    if shooter.role == "standard":
                        self._grant_infantry_xp(shooter, 4.0 * dmg)
                    self.last_substep_hit_events.append(
                        {
                            "kind": "robot",
                            "shooter_id": rid,
                            "target_id": target.robot_id,
                            "team": shooter.team,
                            "from": (float(shooter.x), float(shooter.y)),
                            "to": (float(target.x), float(target.y)),
                            "dmg": round(float(dmg), 1),
                        }
                    )
                    if shooter.robot_id == "blue_sentry":
                        self._step_ego_direct_dmg += dmg
                        if target_lobbing_base:
                            self._step_ego_lob_heavy_dmg += dmg
                        if shooter.posture == SentryPosture.ATTACK:
                            self._step_ego_attack_posture_dmg += dmg
                        if (
                            enable_terrain_leap
                            and (shooter.terrain_leap_def_remaining_s > 0.0 or shooter.terrain_leap_cool_remaining_s > 0.0)
                        ):
                            self._step_ego_buffed_dmg += dmg
                    if target.hp <= 0.0:
                        if shooter.role == "standard":
                            victim_lv = 1 if target.role == "sentry" else max(1, int(target.level))
                            lv_diff = max(0, victim_lv - int(shooter.level))
                            self._grant_infantry_xp(shooter, 50.0 * victim_lv * (1.0 + 0.2 * lv_diff))
                        if shooter.robot_id == "blue_sentry":
                            self._step_ego_direct_kills += 1
                            if target_lobbing_base:
                                self._step_ego_lob_heavy_kills += 1
                        target.alive = False
                        target.is_spinning = False
                        target.locked_target_id = None
                        self._clear_terrain_leap_buffs(target)
                        # Later shooters may kill a target after a sentry's turn.
                        # Clear stale locks in this same physics step, even at terminal.
                        for robot in self.robots.values():
                            if robot.locked_target_id == target.robot_id:
                                robot.locked_target_id = None
                        self._begin_non_sentry_respawn(target)
            elif (
                self.config.enable_v11_tactical_reward
                and shooter.robot_id == "blue_sentry"
                and dist > 4.5
                and (target.hp / max(1.0, target.max_hp)) >= 0.30
                and (not target_lobbing_base)
                and (target.is_spinning or math.hypot(target.vx, target.vy) > 0.25)
            ):
                # Mild long-range missed-shot ammo efficiency micro-penalty (-0.006 max vs +0.36 per hit):
                # keeps expected long-range shooting net-positive so sentry NEVER hesitates to shoot,
                # while encouraging closing to <=4.0m for much higher hit rate.
                self._step_ego_long_range_miss_pen += 0.006 * min(1.0, (dist - 4.5) / 2.0)

        # 3) Battlefield Control, Fortress Capture/Buff, Opening Small Rune, Large Rune, Gold Economy, Respawn & Darts
        if self.config.enable_second_infantry:
            self._update_opening_rune(dt)
        if enable_large_rune:
            self._update_large_rune(dt)
        self._update_battlefield_control(dt)
        if enable_fortress:
            self._update_fortress_mechanics(dt)
        if enable_gold:
            self._update_gold_economy(dt)
        if self.config.enable_teammate_respawn or self.config.enable_sentry_respawn:
            self._update_teammate_respawn(dt)
        if self.config.enable_dart_blindness:
            self._update_dart_system(dt)
            self._update_radar_marking(dt)

    def _opening_rune_point(self, team: str) -> Tuple[float, float]:
        """Point below central highland behind B2/R2 lobbing spots where infantry channels small/large rune (Option B)."""
        cache = self.__dict__.get("_opening_rune_points")
        if cache is None:
            if isinstance(self.arena, ArenaMap25D):
                cy = 0.5 * (self.arena.y_min + self.arena.y_max)
                cache = {
                    "blue": _snap_to_navigable(self.arena, 5.20, -1.50),
                    "red": _snap_to_navigable(self.arena, -5.20, 2.0 * cy + 1.50),
                }
            else:
                ch_b = _semantic_anchor(self.arena, "central_highland", "blue")
                ch_r = _semantic_anchor(self.arena, "central_highland", "red")
                cache = {
                    "blue": _snap_to_navigable(self.arena, ch_b[0] - 2.0, ch_b[1]),
                    "red": _snap_to_navigable(self.arena, ch_r[0] + 2.0, ch_r[1]),
                }
            self.__dict__["_opening_rune_points"] = cache
        return cache[team]

    def _update_opening_rune(self, dt: float) -> None:
        """Update opening small power rune channeling and 45s 25% defense buff (§5.6.3)."""
        for team in ("blue", "red"):
            if self.rune_buff_remaining_s[team] > 0.0:
                self.rune_buff_remaining_s[team] = max(0.0, self.rune_buff_remaining_s[team] - dt)
            if not self.team_opening_rune_enabled[team] or self.rune_activated[team]:
                continue
            std2 = self.robots.get(f"{team}_standard_2")
            if not self.config.enable_realistic_rune_duration:
                if self.match_time_s > self.config.opening_rune_window_s:
                    continue
                if std2 is None or not std2.alive:
                    continue
                rx, ry = self._opening_rune_point(team)
                dx = std2.x - rx
                dy = std2.y - ry
                if dx * dx + dy * dy <= 2.25:
                    self.rune_channel_progress_s[team] += dt
                    if self.rune_channel_progress_s[team] >= self.config.opening_rune_channel_s:
                        self.rune_activated[team] = True
                        self.rune_buff_remaining_s[team] = self.config.small_rune_duration_s
                        self.team_small_rune_bonus_xp[team] = 0.0
                continue

            # Realistic §5.6.3 mode: 20s official activation window starts upon arrival/trigger
            if self.small_rune_expired[team]:
                continue
            in_zone = False
            if std2 is not None and std2.alive:
                rx, ry = self._opening_rune_point(team)
                in_zone = (std2.x - rx) ** 2 + (std2.y - ry) ** 2 <= 2.25
            if self.small_rune_window_remaining_s[team] <= 0.0:
                if self.match_time_s > self.config.opening_rune_trigger_deadline_s:
                    self.small_rune_expired[team] = True
                    continue
                if in_zone:
                    self.small_rune_window_remaining_s[team] = float(self.config.opening_rune_window_s)
            if self.small_rune_window_remaining_s[team] > 0.0:
                self.small_rune_window_remaining_s[team] = max(0.0, self.small_rune_window_remaining_s[team] - dt)
                if in_zone:
                    self.rune_channel_progress_s[team] += dt
                    target_s = float(self.small_rune_target_channel_s.get(team, self.config.opening_rune_channel_s))
                    if self.rune_channel_progress_s[team] >= target_s:
                        self.rune_activated[team] = True
                        self.rune_buff_remaining_s[team] = self.config.small_rune_duration_s
                        self.small_rune_window_remaining_s[team] = 0.0
                        self.team_small_rune_bonus_xp[team] = 0.0
                if self.small_rune_window_remaining_s[team] <= 0.0 and (not self.rune_activated[team]):
                    self.rune_channel_progress_s[team] = 0.0
                    self.small_rune_expired[team] = True

    def _infantry_tactical_target(self, team: str, *, slot: int) -> Tuple[float, float]:
        """Deconflicted strategic targets for Infantry 1 & 2 (Utility AI in V9; heuristic rules in V8)."""
        if self.config.enable_utility_npc_ai and team in self.npc_controllers:
            return self.npc_controllers[team].select_infantry_target(self, slot)
        if not self.config.fix_non_sentry_navigation:
            return _semantic_anchor(self.arena, "central_highland", team)
        enemy_team = "red" if team == "blue" else "blue"
        enemy_outpost_hp = self.red_outpost_hp if team == "blue" else self.blue_outpost_hp
        own_base_hp = self.blue_base_hp if team == "blue" else self.red_base_hp
        std_r = self.robots.get(f"{team}_standard" if slot == 1 else f"{team}_standard_2")
        std1_alive = bool(self.robots.get(f"{team}_standard") and self.robots[f"{team}_standard"].alive)
        std2_alive = bool(self.robots.get(f"{team}_standard_2") and self.robots[f"{team}_standard_2"].alive)
        is_lead_attacker = (slot == 1) or (slot == 2 and not std1_alive)

        # 1) Large Power Rune window (>= 3:00): Infantry 2 (or Infantry 1 fallback) activates Large Rune
        if (
            self.config.enable_large_rune
            and self.large_rune_tokens.get(team, 0) > 0
            and self.large_rune_buff_remaining_s.get(team, 0.0) <= 0.0
            and ((slot == 2) or (slot == 1 and not std2_alive))
        ):
            return self._opening_rune_point(team)

        # 2) Bidirectional Fortress Attack ("占敌堡垒让基地开花"): t>=180s & enemy outpost pos controlled by us
        if (
            self.config.enable_fortress_mechanics
            and is_lead_attacker
            and self.match_time_s >= self.config.fortress_attack_unlock_s
            and self.position_owner.get(f"{enemy_team}_outpost_pos") == team
            and not self.base_armor_open.get(enemy_team, False)
            and (
                std_r is None
                or std_r.hp >= 0.20 * std_r.max_hp
                or self.fortress_attack_progress_s.get(enemy_team, 0.0) >= 3.0
            )
        ):
            return self._apply_safety_shield(team, *_semantic_anchor(self.arena, "enemy_fortress", team))

        # 3) Own Fortress Defense (when enemy is capturing our fortress OR our base under pressure after outpost loss)
        if (
            self.config.enable_fortress_mechanics
            and (slot == 2 or (slot == 1 and not std2_alive))
            and self.position_owner.get(f"{team}_outpost_pos") != team
            and (
                self.fortress_attack_progress_s.get(team, 0.0) > 0.0
                or own_base_hp < 0.90 * self.config.base_max_hp
                or self.position_owner.get(f"{team}_base_pos") != team
            )
        ):
            return _semantic_anchor(self.arena, "fortress", team)

        # 4) Attack open enemy Base when enemy base armor has bloomed
        if (
            self.config.enable_fortress_mechanics
            and is_lead_attacker
            and self.base_armor_open.get(enemy_team, False)
            and not self._is_base_shielded(enemy_team)
        ):
            bx, by = _objective_physical_center(self.arena, "base", enemy_team)
            sign = 1.0 if team == "blue" else -1.0
            cand = _snap_to_navigable(self.arena, bx + sign * 3.8, by + (0.6 if team == "blue" else -0.6))
            return self._apply_safety_shield(team, *cand)

        # 5) Lead attacker pushes into legal outpost attack ring (3.2m from physical outpost tower) while enemy outpost stands
        if is_lead_attacker and self.config.enable_outpost_attack and self.is_enemy_outpost_active(team):
            ox, oy = _objective_physical_center(self.arena, "outpost", enemy_team)
            sign = 1.0 if team == "blue" else -1.0
            cand = _snap_to_navigable(self.arena, ox + sign * 3.1, oy + (0.4 if team == "blue" else -0.4))
            if not self.is_in_restricted_zone(team, *cand):
                return cand

        # 6) Actively contest enemy Fortress (+3 Control/s base_pos) once outpost position is won
        if (
            self.config.enable_fortress_mechanics
            and is_lead_attacker
            and self.position_owner.get(f"{enemy_team}_outpost_pos") == team
            and self.position_owner.get(f"{enemy_team}_base_pos") != team
        ):
            return self._apply_safety_shield(team, *_semantic_anchor(self.arena, "enemy_fortress", team))

        # 7) Distinct safe flanks around central highland (contest outpost_pos +1 Control/s)
        if isinstance(self.arena, ArenaMap25D):
            cy = 0.5 * (self.arena.y_min + self.arena.y_max)
            if team == "blue":
                raw = (2.8, cy + 2.6) if slot == 1 else (2.9, cy - 2.6)
            else:
                raw = (-2.8, cy - 2.6) if slot == 1 else (-2.9, cy + 2.6)
            return self._apply_safety_shield(team, *_snap_to_navigable(self.arena, *raw))
        ch = _semantic_anchor(self.arena, "central_highland", team)
        dy = 2.0 if slot == 1 else -2.0
        return self._apply_safety_shield(team, *_snap_to_navigable(self.arena, ch[0], ch[1] + dy))

    def _role_gun_height_m(self, role: str) -> float:
        if not self.config.use_asymmetric_3d_los:
            return float(self.config.sensor_height_m)
        if role == "hero_engineer":
            return float(self.config.heavy_gun_height_m)
        if role == "standard":
            return float(self.config.infantry_gun_height_m)
        return float(self.config.sentry_gun_height_m)

    def _role_armor_height_m(self, role: str) -> float:
        if not self.config.use_asymmetric_3d_los:
            return float(self.config.sensor_height_m)
        if role == "hero_engineer":
            return float(self.config.heavy_armor_height_m)
        if role == "standard":
            return float(self.config.infantry_armor_height_m)
        return float(self.config.sentry_armor_height_m)

    def _role_pitch_limits_deg(self, role: str) -> Tuple[float, float]:
        if role == "hero_engineer":
            return (float(self.config.heavy_pitch_down_deg), float(self.config.heavy_outpost_max_pitch_deg))
        if role == "standard":
            return (float(self.config.infantry_pitch_down_deg), float(self.config.outpost_max_pitch_deg))
        return (float(self.config.sentry_pitch_down_deg), float(self.config.outpost_max_pitch_deg))

    def outpost_min_range_m(self, shooter_z: float, role: str = "sentry") -> float:
        """Minimum horizontal range to hit enemy outpost armor within role max pitch (heavy=39 deg, others=36 deg;
        under V13.3 sentry upward pitch cannot hit outpost within 3.0m)."""
        gun_h = self._role_gun_height_m(role)
        dz = max(0.0, self.config.outpost_armor_height_m - (shooter_z + gun_h))
        pitch_deg = (
            self.config.heavy_outpost_max_pitch_deg
            if role == "hero_engineer"
            else self.config.outpost_max_pitch_deg
        )
        tan_pitch = math.tan(math.radians(max(1.0, min(85.0, pitch_deg))))
        d_min = dz / tan_pitch
        if role == "sentry" and self.config.sentry_outpost_min_range_m > 0.0:
            d_min = max(d_min, float(self.config.sentry_outpost_min_range_m))
        return d_min

    def _target_outpost_side(self, shooter: RobotState) -> Optional[str]:
        """Return pedestal side ('blue'/'red') of an enemy-owned alive outpost that `shooter` can legally hit."""
        if not shooter.alive:
            return None
        if shooter.role == "hero_engineer" and shooter.phase != HeroEngineerPhase.COMBAT:
            return None
        d_min = self.outpost_min_range_m(shooter.z, role=shooter.role)
        gun_h = self._role_gun_height_m(shooter.role)
        enemy_default = "red" if shooter.team == "blue" else "blue"
        # Prefer the enemy's initial outpost pedestal first, then own pedestal if enemy rebuilt it
        for side in (enemy_default, shooter.team):
            pos_name = f"{side}_outpost_pos"
            if self.outpost_owner.get(pos_name, side) == shooter.team:
                continue
            hp = self.blue_outpost_hp if side == "blue" else self.red_outpost_hp
            if hp <= 0.0:
                continue
            ox, oy = _objective_physical_center(self.arena, "outpost", side)
            dist = math.hypot(ox - shooter.x, oy - shooter.y)
            if dist < d_min or dist > self.config.outpost_max_range_m:
                continue
            # Aim at exterior outpost armor surface (~0.55m from pillar center)
            # so the 1.92m CAD outpost top roof does not self-occlude LOS to 1.62m armor.
            if isinstance(self.arena, ArenaMap25D) and dist > 0.65:
                ux, uy = (ox - shooter.x) / dist, (oy - shooter.y) / dist
                tx, ty = ox - ux * 0.55, oy - uy * 0.55
            else:
                tx, ty = ox, oy
            if _arena_has_los(
                self.arena,
                shooter.x,
                shooter.y,
                shooter.z + gun_h,
                tx,
                ty,
                self.config.outpost_armor_height_m,
            ):
                return side
        return None

    def can_attack_enemy_outpost(self, shooter: RobotState) -> bool:
        """Check if `shooter` can legally hit an enemy-owned outpost (alive, d_min(pitch) <= dist <= 5.5m, 3D LOS)."""
        return self._target_outpost_side(shooter) is not None

    def apply_outpost_damage(self, target_side: str, raw_damage: float) -> float:
        """Apply damage to the outpost on `target_side` pedestal; handles Table 5-21 Rules 3/4 & §5.6.1 rebuild."""
        dmg = max(0.0, float(raw_damage))
        pos_name = f"{target_side}_outpost_pos"
        cur_hp = self.blue_outpost_hp if target_side == "blue" else self.red_outpost_hp
        applied = min(cur_hp, dmg)
        new_hp = max(0.0, cur_hp - applied)
        if target_side == "blue":
            self.blue_outpost_hp = new_hp
        else:
            self.red_outpost_hp = new_hp
        if applied > 0.0:
            prev_owner_dmg = self.outpost_owner.get(pos_name, target_side)
            atk_dmg = "red" if prev_owner_dmg == "blue" else "blue"
            self.team_total_damage_dealt[atk_dmg] += applied
            self._step_outpost_dmg_to_enemy[atk_dmg] = self._step_outpost_dmg_to_enemy.get(atk_dmg, 0.0) + applied
            self._outpost_last_dmg_t_by_owner[prev_owner_dmg] = float(self.match_time_s)

        if cur_hp > 0.0 and new_hp <= 0.0:
            # §5.6.1: Outpost armor permanently stops rotating upon first destruction
            self.outpost_spinning[pos_name] = False
            prev_owner = self.outpost_owner.get(pos_name, target_side)
            attacker = "red" if prev_owner == "blue" else "blue"
            if self.position_owner.get(pos_name) == prev_owner and self.position_full_control.get(pos_name, False):
                # Table 5-21 Rule 3: Owner Full Control -> Owner Temp Control (0 HP, not rebuilt yet)
                self.position_full_control[pos_name] = False
                self.position_capture_progress_s[pos_name] = 0.0
            elif self.position_owner.get(pos_name) == attacker and (not self.position_full_control.get(pos_name, True)):
                # Table 5-21 Rule 4 & Q&A #192 Path 1: Attacker Temp Control -> Attacker Full Control + Rebuild 500 HP
                self.position_full_control[pos_name] = True
                self.position_capture_progress_s[pos_name] = 0.0
                self._rebuild_outpost(target_side, attacker)
        return applied

    def _outpost_hit_probability(self, shooter: RobotState, pos_side: Optional[str] = None) -> float:
        """Hit rate vs outpost: legacy 85%/95%, or V13.1 empirical distance/elevation curve
        (5-6.3m lob-spot band ~80%/92%, close <=3.5m or elevated z>=0.25m ~97%/99%)."""
        side = pos_side if pos_side is not None else ("red" if shooter.team == "blue" else "blue")
        spinning = self.outpost_spinning.get(f"{side}_outpost_pos", True)
        if self.config.enable_v13_1_outpost_ballistics:
            ox, oy = _objective_physical_center(self.arena, "outpost", side)
            d2d = math.hypot(ox - shooter.x, oy - shooter.y)
            if d2d <= 3.5 or shooter.z >= 0.25:
                base_prob = 0.97 if spinning else 0.99
            elif d2d >= 5.0:
                base_prob = 0.80 if spinning else 0.92
            else:
                frac = (d2d - 3.5) / 1.5
                p_spin = 0.97 + (0.80 - 0.97) * frac
                p_stop = 0.99 + (0.92 - 0.99) * frac
                base_prob = p_spin if spinning else p_stop
            max_cap = 0.99
        else:
            base_prob = float(self.config.outpost_hit_prob) if spinning else 0.95
            max_cap = 0.95
        prob = base_prob * self._episode_hit_prob_mult
        if self.config.use_v8_dynamic_hit_model:
            if math.hypot(shooter.vx, shooter.vy) > 0.25:
                prob *= self.config.hit_shooter_moving_mult
            if shooter.irregular_motion_score > 0.0:
                prob *= max(0.1, 1.0 - self.config.hit_irregular_penalty_max * 0.6 * min(1.0, shooter.irregular_motion_score))
        return float(min(max_cap, max(0.05, prob)))

    def _flat_base_hit_probability(
        self,
        shooter: RobotState,
        bx_t: float,
        by_t: float,
        base_open: bool,
    ) -> float:
        """Direct flat-fire hit probability vs enemy Base (V13.3: 0.5-5.0m stationary open armor ~96-98%)."""
        armor_mult = 1.0 if base_open else float(self.config.base_closed_flat_hit_mult)
        if not self.config.enable_v13_3_calibrated_ballistics:
            return float(0.85 * armor_mult * self._episode_hit_prob_mult)
        d_base = math.hypot(bx_t - shooter.x, by_t - shooter.y)
        if d_base < 0.50:
            base_p = 0.50
        elif d_base <= 5.0:
            base_p = 0.96
        else:
            frac = min(1.0, max(0.0, (d_base - 5.0) / 4.0))
            base_p = 0.96 + (0.56 - 0.96) * frac
        if d_base >= 6.0:
            base_p = max(0.02, base_p - 0.03)
        prob = base_p * armor_mult * self._episode_hit_prob_mult
        if self.config.use_v8_dynamic_hit_model:
            if math.hypot(shooter.vx, shooter.vy) > 0.25:
                prob *= self.config.hit_shooter_moving_mult
            if shooter.irregular_motion_score > 0.0:
                prob *= max(
                    0.1,
                    1.0 - self.config.hit_irregular_penalty_max * 0.6 * min(1.0, shooter.irregular_motion_score),
                )
        if self.config.enable_capability_profiles:
            prob *= float(shooter.non_spin_hit_mult)
        return float(min(0.98, max(0.02, prob)))

    def _hit_probability(
        self,
        distance_m: float,
        *,
        elevated: bool = False,
        shooter: Optional[RobotState] = None,
        target: Optional[RobotState] = None,
    ) -> float:
        if not self.config.use_v8_dynamic_hit_model:
            nominal_peak = 0.27
            nominal_floor = 0.14
            distance_fraction = min(1.0, max(0.0, (distance_m - 3.0) / 3.0))
            nominal_probability = nominal_peak + (nominal_floor - nominal_peak) * distance_fraction
            elevation_bonus = 0.05 if elevated else 0.0
            peak = (nominal_peak + elevation_bonus) * self._episode_hit_prob_mult
            peak = min(0.92, max(0.15, peak))
            return nominal_probability * (peak / nominal_peak)

        if self.config.enable_v13_3_calibrated_ballistics:
            # V13.3 empirical calibrated hit curve (engagement range up to 9.0m):
            #   - Non-spinning target:
            #       * 0.5-5.0m stationary ~96-98%
            #       * 5.0-9.0m: stationary target gets moderate boost (96%->56%), moving decays faster (96%->28% before moving mult)
            #   - Spinning target:
            #       * 0.5-3.0m stationary 60% (Heavy shooter -5% -> 55%)
            #       * 3.0-9.0m: stationary target decays moderately (60%->24%, Heavy 55%->20%);
            #         moving target decays steeper (60%->10%, Heavy 55%->8% before moving mult)
            target_spinning = bool(target is not None and target.is_spinning)
            is_heavy_shooter = bool(shooter is not None and shooter.role == "hero_engineer")
            shooter_moving = shooter is not None and math.hypot(shooter.vx, shooter.vy) > 0.25
            target_moving = target is not None and math.hypot(target.vx, target.vy) > 0.25
            if not target_spinning:
                if distance_m < 0.50:
                    base_prob = 0.50
                elif distance_m <= 5.0:
                    base_prob = 0.96
                else:
                    frac = min(1.0, max(0.0, (distance_m - 5.0) / 4.0))
                    far_floor = 0.28 if target_moving else 0.56
                    base_prob = 0.96 + (far_floor - 0.96) * frac
            else:
                peak_spin = 0.55 if is_heavy_shooter else 0.60
                if target_moving:
                    floor_spin = 0.08 if is_heavy_shooter else 0.10
                else:
                    floor_spin = 0.20 if is_heavy_shooter else 0.24
                if distance_m < 0.50:
                    base_prob = 0.40
                elif distance_m <= 3.0:
                    base_prob = peak_spin
                else:
                    frac = min(1.0, max(0.0, (distance_m - 3.0) / 6.0))
                    base_prob = peak_spin + (floor_spin - peak_spin) * frac

            if distance_m >= 6.0:
                base_prob = max(0.02, base_prob - 0.03)

            if elevated:
                base_prob += 0.05
            prob = base_prob * self._episode_hit_prob_mult

            if shooter_moving:
                prob *= self.config.hit_shooter_moving_mult
            if target_moving:
                prob *= self.config.hit_target_moving_mult
            if shooter_moving and target_moving:
                prob *= self.config.hit_both_moving_extra_mult

            irregular = 0.0
            if target is not None:
                irregular = max(irregular, float(target.irregular_motion_score))
            if shooter is not None:
                irregular = max(irregular, 0.6 * float(shooter.irregular_motion_score))
            if irregular > 0.0:
                prob *= max(0.1, 1.0 - self.config.hit_irregular_penalty_max * min(1.0, irregular))

            if self.config.enable_capability_profiles and shooter is not None and target is not None:
                if target.is_spinning:
                    prob *= float(shooter.anti_spin_hit_mult)
                else:
                    prob *= float(shooter.non_spin_hit_mult)
                if self.config.enable_v13_aligned_physics and target.role == "hero_engineer":
                    spec_ht = aligned_robot_physics_spec(
                        "hero_engineer",
                        target.chassis_power_w,
                        barrel_installed=(target.phase == HeroEngineerPhase.COMBAT),
                    )
                    prob *= float(spec_ht.target_hit_bonus)
                elif self.config.enable_v12_preheal_action and target.role == "hero_engineer":
                    prob *= 1.30
            return float(min(0.98, max(0.02, prob)))

        # V8 dynamic hit model:
        #   - d <= 3.0m: 75% stationary baseline (all roles)
        #   - 3.0m < d <= 6.5m: original 27% -> 14% curve unchanged
        if distance_m <= 3.0:
            base_prob = float(self.config.close_range_hit_prob)
        else:
            distance_fraction = min(1.0, max(0.0, (distance_m - 3.0) / 3.0))
            base_prob = 0.27 + (0.14 - 0.27) * distance_fraction

        if elevated:
            base_prob += 0.05
        prob = base_prob * self._episode_hit_prob_mult

        # Proportional penalties for shooter moving, target moving, both moving, and irregular motion
        shooter_moving = shooter is not None and math.hypot(shooter.vx, shooter.vy) > 0.25
        target_moving = target is not None and math.hypot(target.vx, target.vy) > 0.25
        if shooter_moving:
            prob *= self.config.hit_shooter_moving_mult
        if target_moving:
            prob *= self.config.hit_target_moving_mult
        if shooter_moving and target_moving:
            prob *= self.config.hit_both_moving_extra_mult

        irregular = 0.0
        if target is not None:
            irregular = max(irregular, float(target.irregular_motion_score))
        if shooter is not None:
            irregular = max(irregular, 0.6 * float(shooter.irregular_motion_score))
        if irregular > 0.0:
            prob *= max(0.1, 1.0 - self.config.hit_irregular_penalty_max * min(1.0, irregular))

        # Spinning vs Non-Spinning target accuracy (Capability Profile):
        # - Against spinning target (小陀螺): preserves existing baseline curve (* shooter.anti_spin_hit_mult)
        # - Against non-spinning target: boosted accuracy (* non_spin_boost * shooter.non_spin_hit_mult)
        if self.config.enable_capability_profiles and shooter is not None and target is not None:
            if target.is_spinning:
                prob *= float(shooter.anti_spin_hit_mult)
                if (
                    self.config.enable_v12_preheal_action
                    and (not self.config.enable_v13_aligned_physics)
                    and target.role == "hero_engineer"
                ):
                    # V12.8 P1b: Even when a non-IMCA Heavy spins, its bulky 50W chassis spins slowly
                    prob *= 1.25
            else:
                prior = self.config.capability_prior if self.config.capability_prior is not None else CapabilityPriorConfig()
                boost = prior.non_spin_close_hit_boost if distance_m <= 3.0 else prior.non_spin_far_hit_boost
                prob *= float(boost) * float(shooter.non_spin_hit_mult)
            if self.config.enable_v13_aligned_physics and target.role == "hero_engineer":
                # V13 RMUL/RMUC aligned Heavy target hit bonus (1.28 installed / 1.15 uninstalled)
                spec_ht = aligned_robot_physics_spec(
                    "hero_engineer",
                    target.chassis_power_w,
                    barrel_installed=(target.phase == HeroEngineerPhase.COMBAT),
                )
                prob *= float(spec_ht.target_hit_bonus)
            elif self.config.enable_v12_preheal_action and target.role == "hero_engineer":
                # V12.8 P1b: Bulky 50W dual-arm + 42mm Heavy has large silhouette & sluggish mobility -> easier to hit
                prob *= 1.30

        return float(min(0.95, max(0.02, prob)))

    def _has_sensor_vision(self, a: RobotState, b: RobotState) -> bool:
        """Unobstructed 3D sensor line-of-sight without gun pitch cutoff (used for local camera perception)."""
        z_src = a.z + self._role_gun_height_m(a.role)
        z_dst = b.z + self._role_armor_height_m(b.role)
        return _arena_has_los(self.arena, a.x, a.y, z_src, b.x, b.y, z_dst)

    def _gimbal_slew_rate_rad_s(self, role: str) -> float:
        if role == "sentry":
            return math.radians(360.0)
        if role == "standard":
            return math.radians(320.0)
        return math.radians(220.0)

    def _desired_gimbal_angles(
        self, shooter: RobotState, target_xyz: Tuple[float, float, float]
    ) -> Tuple[float, float]:
        dx = target_xyz[0] - shooter.x
        dy = target_xyz[1] - shooter.y
        dz = target_xyz[2] - (shooter.z + self._role_gun_height_m(shooter.role))
        horiz = math.hypot(dx, dy)
        yaw = math.atan2(dy, dx) if horiz > 1e-6 else shooter.gimbal_yaw_rad
        pitch = math.atan2(dz, max(1e-4, horiz))
        return yaw, pitch

    def _step_gimbal_angles(
        self, shooter: RobotState, des_yaw: float, des_pitch: float, dt: float
    ) -> None:
        max_step = self._gimbal_slew_rate_rad_s(shooter.role) * dt
        dyaw = math.atan2(
            math.sin(des_yaw - shooter.gimbal_yaw_rad),
            math.cos(des_yaw - shooter.gimbal_yaw_rad),
        )
        dpitch = des_pitch - shooter.gimbal_pitch_rad
        if abs(dyaw) <= max_step:
            shooter.gimbal_yaw_rad = des_yaw
        else:
            shooter.gimbal_yaw_rad = math.atan2(
                math.sin(shooter.gimbal_yaw_rad + math.copysign(max_step, dyaw)),
                math.cos(shooter.gimbal_yaw_rad + math.copysign(max_step, dyaw)),
            )
        if abs(dpitch) <= max_step:
            shooter.gimbal_pitch_rad = des_pitch
        else:
            shooter.gimbal_pitch_rad += math.copysign(max_step, dpitch)

    def _step_gimbal_toward(
        self, shooter: RobotState, target_xyz: Tuple[float, float, float], dt: float
    ) -> None:
        des_yaw, des_pitch = self._desired_gimbal_angles(shooter, target_xyz)
        self._step_gimbal_angles(shooter, des_yaw, des_pitch, dt)

    def _is_gimbal_aligned(
        self, shooter: RobotState, target_xyz: Tuple[float, float, float]
    ) -> bool:
        des_yaw, des_pitch = self._desired_gimbal_angles(shooter, target_xyz)
        dyaw = abs(
            math.atan2(
                math.sin(des_yaw - shooter.gimbal_yaw_rad),
                math.cos(des_yaw - shooter.gimbal_yaw_rad),
            )
        )
        dpitch = abs(des_pitch - shooter.gimbal_pitch_rad)
        tol = math.radians(float(self.config.gimbal_align_tolerance_deg))
        return dyaw <= tol and dpitch <= tol

    def _peek_gimbal_aim_xyz(self, shooter: RobotState) -> Optional[Tuple[float, float, float]]:
        """Peek the robot's current vision aim point for 25 Hz continuous gimbal tracking (no RNG side effects)."""
        if shooter.role == "sentry" and shooter.locked_target_id is not None:
            locked = self.robots.get(shooter.locked_target_id)
            if locked is not None and self._valid_combat_target(shooter, locked):
                return (float(locked.x), float(locked.y), float(locked.z + self._role_armor_height_m(locked.role)))
        max_rng = self._combat_range(shooter)
        # Priority 1: enemy heavy lobbing own base
        if self.config.enable_heavy_base_lob:
            ehe = self.robots.get(f"{'red' if shooter.team == 'blue' else 'blue'}_hero_engineer")
            if (
                ehe is not None
                and ehe.alive
                and not self._is_robot_invulnerable(ehe)
                and self.can_heavy_lob_enemy_base(ehe)
                and math.hypot(ehe.x - shooter.x, ehe.y - shooter.y) <= max_rng
                and self._has_robot_los(shooter, ehe)
            ):
                return (float(ehe.x), float(ehe.y), float(ehe.z + self._role_armor_height_m(ehe.role)))
        # Priority 2: nearest valid enemy robot
        best = None
        best_d = max_rng
        for rid in self._robot_order:
            o = self.robots[rid]
            if not o.alive or o.team == shooter.team:
                continue
            d = math.hypot(o.x - shooter.x, o.y - shooter.y)
            if d <= best_d and self._has_robot_los(shooter, o):
                best_d = d
                best = o
        if best is not None:
            return (float(best.x), float(best.y), float(best.z + self._role_armor_height_m(best.role)))
        # Priority 3: outpost or flat base
        if self.config.enable_outpost_attack:
            op_side = self._target_outpost_side(shooter)
            if op_side is not None:
                ox_t, oy_t = _objective_physical_center(self.arena, "outpost", op_side)
                return (float(ox_t), float(oy_t), 1.62)
        if self.can_flat_attack_enemy_base(shooter):
            enemy_team = "red" if shooter.team == "blue" else "blue"
            bx_t, by_t = _objective_physical_center(self.arena, "base", enemy_team)
            return (float(bx_t), float(by_t), 0.70)
        return None

    def _find_ballistic_blocker(
        self,
        shooter: RobotState,
        target_xyz: Tuple[float, float, float],
        exclude_id: Optional[str] = None,
    ) -> Optional[RobotState]:
        """Return the closest alive robot cylinder intersecting the 3D bullet ray (shooter -> target)."""
        sx = shooter.x
        sy = shooter.y
        sz = shooter.z + self._role_gun_height_m(shooter.role)
        tx, ty, tz = target_xyz
        dx = tx - sx
        dy = ty - sy
        dz = tz - sz
        len2_xy = dx * dx + dy * dy
        if len2_xy < 1e-6:
            return None
        best_u = 1.0
        best_r: Optional[RobotState] = None
        for oid in self._robot_order:
            if oid == shooter.robot_id or oid == exclude_id:
                continue
            o = self.robots[oid]
            if (not o.alive) and (not self.config.dead_robots_remain_solid_obstacles):
                continue
            u = ((o.x - sx) * dx + (o.y - sy) * dy) / len2_xy
            if u <= 0.03 or u >= 0.97 or u >= best_u:
                continue
            px = sx + u * dx
            py = sy + u * dy
            lat = math.hypot(o.x - px, o.y - py)
            r_occ = 0.38 if o.role == "hero_engineer" else 0.30
            h_occ = (0.50 if not o.alive else (0.65 if o.role == "hero_engineer" else 0.56))
            if lat > r_occ:
                continue
            pz = sz + u * dz
            if (o.z - 0.05) <= pz <= (o.z + h_occ):
                best_u = u
                best_r = o
        return best_r

    def _handle_friendly_line_of_fire(
        self,
        shooter: RobotState,
        ally: RobotState,
        shot_heat: float,
        shooter_atk_mult: float,
        use_v8_buffs: bool,
    ) -> bool:
        """Handle a teammate intersecting the line of fire: hold fire if steadily blocking,
        or deal real RMUC physical friendly-fire damage if they step suddenly into an active burst."""
        t = self.match_time_s
        if shooter._friendly_block_id != ally.robot_id or (t - shooter._friendly_block_last_t) > 0.20:
            shooter._friendly_block_id = ally.robot_id
            shooter._friendly_block_since_s = t
        shooter._friendly_block_last_t = t
        blocked_dur = t - shooter._friendly_block_since_s

        # Active burst sudden intrusion within reaction window -> physical BB hits teammate armor!
        if (
            (t - shooter.last_fired_time_s) <= 0.25
            and blocked_dur <= float(self.config.friendly_fire_reaction_window_s)
        ):
            if not self._consume_ammo(shooter):
                return False
            rng = self._robot_rngs[shooter.robot_id]
            shooter.last_fired_time_s = t
            shooter.heat += shot_heat
            shooter.fire_cooldown_s = shooter.fire_interval_s
            if shooter.role == "hero_engineer":
                shooter.last_42mm_fire_time_s = t
            dist = math.hypot(ally.x - shooter.x, ally.y - shooter.y)
            hit_prob = min(0.85, max(0.35, self._hit_probability(dist, elevated=shooter.z > ally.z + 0.2, shooter=shooter, target=ally)))
            if rng.random() < hit_prob:
                if self._is_robot_invulnerable(ally):
                    dmg = 0.0
                else:
                    dmg = shooter.damage_per_shot * shooter_atk_mult
                    if use_v8_buffs:
                        _, dmg_mult, _ = self._robot_combat_modifiers(ally)
                        dmg *= dmg_mult
                if dmg > 0.0:
                    applied = min(ally.hp, dmg)
                    ally.hp = max(0.0, ally.hp - dmg)
                    ally.last_damaged_time_s = t
                    self._record_robot_damage_event(ally, applied, event_t=t)
                    self.friendly_fire_hits += 1
                    self.friendly_fire_damage += applied
                    self.last_substep_hit_events.append(
                        {
                            "kind": "friendly_fire",
                            "shooter_id": shooter.robot_id,
                            "target_id": ally.robot_id,
                            "team": shooter.team,
                            "from": (float(shooter.x), float(shooter.y)),
                            "to": (float(ally.x), float(ally.y)),
                            "dmg": round(float(applied), 1),
                        }
                    )
                    if ally.hp <= 0.0:
                        ally.alive = False
                        ally.is_spinning = False
                        ally.locked_target_id = None
                        self._clear_terrain_leap_buffs(ally)
                        for robot in self.robots.values():
                            if robot.locked_target_id == ally.robot_id:
                                robot.locked_target_id = None
                        self._begin_non_sentry_respawn(ally)
            return True

        # Teammate steadily in front of gun -> vision/fire-control holds fire safely
        shooter.fire_block_reason = "friendly_line_of_fire"
        return False

    def _has_robot_los(self, a: RobotState, b: RobotState) -> bool:
        if not self.config.use_asymmetric_3d_los:
            sh = self.config.sensor_height_m
            return _arena_has_los(self.arena, a.x, a.y, a.z + sh, b.x, b.y, b.z + sh)
        z_src = a.z + self._role_gun_height_m(a.role)
        z_dst = b.z + self._role_armor_height_m(b.role)
        horiz = math.hypot(b.x - a.x, b.y - a.y)
        if horiz > 1e-4:
            pitch_deg = math.degrees(math.atan2(z_dst - z_src, horiz))
            p_down, p_up = self._role_pitch_limits_deg(a.role)
            if pitch_deg < p_down or pitch_deg > p_up:
                return False
        elif abs(z_dst - z_src) > 0.10:
            return False
        return _arena_has_los(self.arena, a.x, a.y, z_src, b.x, b.y, z_dst)

    def _combat_range(self, shooter: RobotState) -> float:
        return (self.config.sentry_target_range_m if shooter.role == "sentry"
                else self.config.engagement_range_m)

    def _valid_combat_target(self, shooter: RobotState, target: RobotState) -> bool:
        return (
            shooter.alive
            and target.alive
            and target.team != shooter.team
            and not self._is_robot_invulnerable(target)
            and math.hypot(target.x - shooter.x, target.y - shooter.y)
            <= self._combat_range(shooter)
            and self._has_robot_los(shooter, target)
        )

    def _select_combat_target(self, shooter: RobotState) -> Optional[RobotState]:
        """Select at a fire-ready physics step; sentry acquisition retries at <=25 Hz.

        An enemy Heavy actively lobbing our base receives top kill priority symmetrically
        for both teams (even overriding a sentry's non-lobbing lock). Otherwise, a sentry
        keeps a valid lock without rerolling or switching to a closer enemy.
        """
        # Symmetric top-priority target: enemy Heavy actively lobbing our base within range & LOS
        max_rng = self._combat_range(shooter)
        lob_priority_target: Optional[RobotState] = None
        if self.config.enable_heavy_base_lob and shooter.alive:
            enemy_he_id = f"{'red' if shooter.team == 'blue' else 'blue'}_hero_engineer"
            ehe = self.robots.get(enemy_he_id)
            if (
                ehe is not None
                and ehe.alive
                and not self._is_robot_invulnerable(ehe)
                and self.can_heavy_lob_enemy_base(ehe)
                and math.hypot(ehe.x - shooter.x, ehe.y - shooter.y) <= max_rng
                and self._has_robot_los(shooter, ehe)
            ):
                lob_priority_target = ehe

        if shooter.role == "sentry":
            locked = self.robots.get(shooter.locked_target_id)
            if lob_priority_target is not None:
                if locked is lob_priority_target:
                    return locked
                if self._target_lock_rngs[shooter.robot_id].random() < self.config.sentry_lock_probability:
                    shooter.locked_target_id = lob_priority_target.robot_id
                    return lob_priority_target
                if locked is not None and self._valid_combat_target(shooter, locked):
                    return locked
                return None
            if locked is not None and self._valid_combat_target(shooter, locked):
                return locked
            shooter.locked_target_id = None
        elif lob_priority_target is not None:
            return lob_priority_target

        best: Optional[RobotState] = None
        best_dist = max_rng
        best_blocked_fallback: Optional[RobotState] = None
        best_blocked_dist = max_rng
        for rid in self._robot_order:
            other = self.robots[rid]
            if not other.alive or other.team == shooter.team or not shooter.alive:
                continue
            if self._is_robot_invulnerable(other):
                continue
            dist = math.hypot(other.x - shooter.x, other.y - shooter.y)
            if dist <= max_rng and self._has_robot_los(shooter, other):
                friendly_blocked = False
                if self.config.enable_robot_ballistic_occlusion:
                    blk = self._find_ballistic_blocker(
                        shooter,
                        (float(other.x), float(other.y), float(other.z + self._role_armor_height_m(other.role))),
                        exclude_id=other.robot_id,
                    )
                    if blk is not None and blk.team == shooter.team:
                        friendly_blocked = True
                if friendly_blocked:
                    if dist <= best_blocked_dist:
                        best_blocked_dist = dist
                        best_blocked_fallback = other
                elif dist <= best_dist:
                    best_dist = dist
                    best = other
        if best is None:
            best = best_blocked_fallback
        if best is not None and shooter.role == "sentry":
            if self._target_lock_rngs[shooter.robot_id].random() >= self.config.sentry_lock_probability:
                return None
            shooter.locked_target_id = best.robot_id
        return best

    def _currently_spotted_enemies(self, team: str) -> set[str]:
        ego = self.robots[f"{team}_sentry"]
        if not ego.alive:
            return set()
        spotted: set[str] = set()
        for rid, other in self.robots.items():
            if other.team != team and other.alive:
                if (
                    math.hypot(other.x - ego.x, other.y - ego.y)
                    <= self.config.sentry_target_range_m
                    and self._has_robot_los(ego, other)
                ):
                    spotted.add(rid)
        return spotted

    def _build_observation_for_team(self, team: str, apply_noise: bool = True) -> np.ndarray:
        """Build 99-dim relative/semantic observation vector from `team`'s sentry perspective."""
        is_blue = team == "blue"
        sign = 1.0 if is_blue else -1.0
        ego_id = f"{team}_sentry"
        ego = self.robots[ego_id]
        w, h = _arena_dims(self.arena)
        w = max(1.0, w)
        h = max(1.0, h)

        posture_oh = [
            1.0 if ego.posture == SentryPosture.MOVE else 0.0,
            1.0 if ego.posture == SentryPosture.ATTACK else 0.0,
            1.0 if ego.posture == SentryPosture.DEFENSE else 0.0,
        ]

        ally_outpost_hp = self.blue_outpost_hp if is_blue else self.red_outpost_hp
        enemy_outpost_hp = self.red_outpost_hp if is_blue else self.blue_outpost_hp
        ally_base_hp = self.blue_base_hp if is_blue else self.red_base_hp
        enemy_base_hp = self.red_base_hp if is_blue else self.blue_base_hp
        ally_ctrl = self.blue_control_score if is_blue else self.red_control_score
        enemy_ctrl = self.red_control_score if is_blue else self.blue_control_score

        feats: List[float] = [
            # Match clock
            self.match_time_s / max(1.0, self.config.match_duration_s),
            max(0.0, self.config.match_duration_s - self.match_time_s)
            / max(1.0, self.config.match_duration_s),
            # Ego state
            ego.hp / ego.max_hp,
            ego.heat / ego.max_heat,
            ego.ammo / max(1, ego.max_ammo),
            ego.z / 2.0,
            sign * ego.vx / max(0.1, ego.speed_mps),
            sign * ego.vy / max(0.1, ego.speed_mps),
            *posture_oh,
            ego.posture_cooldown_s / max(1.0, self.config.posture_switch_cooldown_s),
            ego.reinforced_remaining_s[ego.posture]
            / max(1.0, self.config.posture_reinforced_budget_s),
            # Objective & Battlefield Control states
            sign * float(self.central_buff_owner),
            ally_outpost_hp / self.config.outpost_max_hp,
            enemy_outpost_hp / self.config.outpost_max_hp,
            ally_base_hp / self.config.base_max_hp,
            enemy_base_hp / self.config.base_max_hp,
            min(1.0, ally_ctrl / 200.0),
            min(1.0, enemy_ctrl / 200.0),
        ]

        # Relative vectors to semantic anchors
        for anchor_name in (
            "central_highland",
            "supply",
            "outpost",
            "fortress",
            "base",
            "tunnel_choke",
            "workbench",
            "enemy_outpost",
        ):
            ax, ay = _semantic_anchor(self.arena, anchor_name, team)
            az = _arena_elevation(self.arena, ax, ay)
            feats.extend([sign * (ax - ego.x) / w, sign * (ay - ego.y) / h, (az - ego.z) / 2.0])

        # Relative unit states (ally units first, then enemy units, excluding ego)
        if is_blue:
            unit_order = [
                "blue_hero_engineer",
                "blue_standard",
                "red_sentry",
                "red_hero_engineer",
                "red_standard",
            ]
        else:
            unit_order = [
                "red_hero_engineer",
                "red_standard",
                "blue_sentry",
                "blue_hero_engineer",
                "blue_standard",
            ]

        has_comms = (not self.config.enable_comms_dropout) or self.team_has_radar_comms.get(team, True)
        masked_pos_slots: List[int] = []
        for u_idx, rid in enumerate(unit_order):
            r = self.robots[rid]
            is_enemy = r.team != team
            in_local_vision = (
                ego.alive
                and r.alive
                and math.hypot(r.x - ego.x, r.y - ego.y) <= self.config.sentry_target_range_m
                and self._has_sensor_vision(ego, r)
            )
            if is_enemy and not has_comms:
                if in_local_vision:
                    dx_f = sign * (r.x - ego.x) / w
                    dy_f = sign * (r.y - ego.y) / h
                    dz_f = (r.z - ego.z) / 2.0
                    heat_f = r.heat / r.max_heat
                    ammo_f = r.ammo / max(1, r.max_ammo)
                    phase_oh = [
                        1.0 if r.phase == HeroEngineerPhase.MINING else 0.0,
                        1.0 if r.phase == HeroEngineerPhase.MOUNTING_BARREL else 0.0,
                        1.0 if r.phase == HeroEngineerPhase.COMBAT else 0.0,
                    ]
                    visible = 1.0
                else:
                    # Option A no-comms: only referee-broadcast alive & hp are known; mask position/heat/ammo/phase
                    dx_f = 0.0
                    dy_f = 0.0
                    dz_f = 0.0
                    heat_f = 0.0
                    ammo_f = 0.0
                    phase_oh = [0.0, 0.0, 0.0]
                    visible = 0.0
                    base_idx = 44 + 11 * u_idx
                    masked_pos_slots.extend((base_idx + 1, base_idx + 2, base_idx + 3))
            else:
                dx_f = sign * (r.x - ego.x) / w
                dy_f = sign * (r.y - ego.y) / h
                dz_f = (r.z - ego.z) / 2.0
                heat_f = r.heat / r.max_heat
                ammo_f = r.ammo / max(1, r.max_ammo)
                phase_oh = [
                    1.0 if r.phase == HeroEngineerPhase.MINING else 0.0,
                    1.0 if r.phase == HeroEngineerPhase.MOUNTING_BARREL else 0.0,
                    1.0 if r.phase == HeroEngineerPhase.COMBAT else 0.0,
                ]
                visible = 1.0 if (r.alive and self._has_robot_los(ego, r)) else 0.0
            feats.extend(
                [
                    1.0 if r.alive else 0.0,
                    dx_f,
                    dy_f,
                    dz_f,
                    r.hp / r.max_hp,
                    heat_f,
                    ammo_f,
                    visible,
                    *phase_oh,
                ]
            )

        arr = np.asarray(feats, dtype=np.float32)
        if apply_noise and self._episode_obs_noise_std > 0.0:
            std = self._episode_obs_noise_std
            rng = self._obs_noise_rng
            arr[_OBS_HP_IDX] = np.clip(
                arr[_OBS_HP_IDX] + rng.normal(0.0, std, size=_OBS_HP_IDX.shape[0]),
                0.0,
                1.0,
            )
            arr[_OBS_VEL_IDX] = np.clip(
                arr[_OBS_VEL_IDX] + rng.normal(0.0, std, size=_OBS_VEL_IDX.shape[0]),
                -2.0,
                2.0,
            )
            arr[_OBS_POS_XY_IDX] = np.clip(
                arr[_OBS_POS_XY_IDX] + rng.normal(0.0, std, size=_OBS_POS_XY_IDX.shape[0]),
                -1.5,
                1.5,
            )
            arr[_OBS_POS_Z_IDX] = np.clip(
                arr[_OBS_POS_Z_IDX] + rng.normal(0.0, std, size=_OBS_POS_Z_IDX.shape[0]),
                -2.0,
                2.0,
            )
            if masked_pos_slots:
                arr[masked_pos_slots] = 0.0
        if self.config.enable_semantic_queue:
            director = self.semantic_directors.get(team)
            next_ctx = director.queue.next_context() if director is not None else None
            sem_vec = encode_semantic_pair(self.current_semantic_context.get(team), next_ctx)
            return np.concatenate([arr, sem_vec])
        return arr

    def _is_point_in_special_terrain(self, x: float, y: float, z: float) -> bool:
        """Check whether (x, y, z) lies on stairs or bumpy road (for causal observed-terrain memory)."""
        for xmin, xmax, ymin, ymax in BUMPY_ROAD_BOUNDS:
            if xmin <= x <= xmax and ymin <= y <= ymax:
                return True
        for group in (CENTRAL_STAIRS_BOUNDS, ONE_STEP_STAIRS_BOUNDS):
            for xmin, xmax, ymin, ymax in group:
                if xmin <= x <= xmax and ymin <= y <= ymax:
                    return True
        return z > 0.28

    def _encode_outpost_pos_ownership(self, viewer_team: str, pos_team: str) -> float:
        """Encode outpost position ownership from viewer's perspective: +1 own full, +0.5 own temp, 0 neutral, -0.5/-1 enemy."""
        owner = self.position_owner.get(pos_team)
        if owner is None:
            return 0.0
        full = bool(self.position_full_control.get(pos_team, False))
        mag = 1.0 if full else 0.5
        return mag if owner == viewer_team else -mag

    def _build_observation_v10_for_team(self, team: str, apply_noise: bool = True) -> np.ndarray:
        """Build V10 100% real-robot compliant observation: 144-dim base (+ 32-dim semantic queue = 176-dim).

        Strictly separates:
          - Local referee serial (`0x0001/0x0003/0x0101/0x0201/0x0204/0x0208/0x020B/0x020D`) + local SLAM
          - Radar info-wave (`§5.7.4` SDR) + `0x0301` inter-robot comms (explicitly flagged at idx 32 and
            strictly zero-masked when offline/jammed/disconnected)
          - Zero enemy heat leakage; enemy terrain capability is purely causal observed-memory.
          - Includes ALL 7 non-ego ground robots (both standard_1 and standard_2 on both sides).
        """
        is_blue = team == "blue"
        enemy_team = "red" if is_blue else "blue"
        sign = 1.0 if is_blue else -1.0
        ego = self.robots[f"{team}_sentry"]
        w, h = _arena_dims(self.arena)
        w = max(1.0, w)
        h = max(1.0, h)

        has_comms = (not self.config.enable_comms_dropout) or self.team_has_radar_comms.get(team, True)
        if self.config.enable_radar_electromagnetic_wave:
            radar_info_valid = bool(has_comms and self.team_radar_info_wave_active.get(team, False))
        else:
            radar_info_valid = bool(has_comms)

        posture_oh = [
            1.0 if ego.posture == SentryPosture.MOVE else 0.0,
            1.0 if ego.posture == SentryPosture.ATTACK else 0.0,
            1.0 if ego.posture == SentryPosture.DEFENSE else 0.0,
        ]
        own_outpost_hp = self.blue_outpost_hp if is_blue else self.red_outpost_hp
        enemy_outpost_hp = self.red_outpost_hp if is_blue else self.blue_outpost_hp
        own_base_hp = self.blue_base_hp if is_blue else self.red_base_hp
        enemy_base_hp = self.red_base_hp if is_blue else self.blue_base_hp
        own_ctrl = self.blue_control_score if is_blue else self.red_control_score
        enemy_ctrl = self.red_control_score if is_blue else self.blue_control_score

        own_lambda = self._logistics_factor(team)
        enemy_lambda = self._logistics_factor(enemy_team)
        own_vuln = self.radar_vulnerability_for(ego)
        _, ego_dmg_taken_mult, ego_cool_rate = self._robot_combat_modifiers(ego)
        own_def_buff = max(0.0, min(1.0, 1.0 - ego_dmg_taken_mult))
        own_cool_mult = ego_cool_rate / max(1.0, ego.cooling_per_s)
        jam_adv = float(
            np.clip(
                (int(self.team_jam_difficulty.get(enemy_team, 1)) - int(self.team_jam_difficulty.get(team, 1))) / 2.0,
                -1.0,
                1.0,
            )
        )
        own_rune_active = 1.0 if (self.large_rune_buff_remaining_s.get(team, 0.0) > 0.0 or self.rune_buff_remaining_s.get(team, 0.0) > 0.0) else 0.0
        own_outpost_spin = 1.0 if self.outpost_spinning.get(f"{team}_outpost_pos", True) else 0.0

        # 1) Match & Ego State (24 dims: [0..23])
        feats: List[float] = [
            self.match_time_s / max(1.0, self.config.match_duration_s),
            max(0.0, self.config.match_duration_s - self.match_time_s) / max(1.0, self.config.match_duration_s),
            ego.hp / max(1.0, ego.max_hp),
            ego.heat / max(1.0, ego.max_heat),
            ego.ammo / max(1, ego.max_ammo),
            ego.z / 2.0,
            sign * ego.vx / max(0.1, ego.speed_mps),
            sign * ego.vy / max(0.1, ego.speed_mps),
            *posture_oh,
            ego.posture_cooldown_s / max(1.0, self.config.posture_switch_cooldown_s),
            ego.reinforced_remaining_s[ego.posture] / max(1.0, self.config.posture_reinforced_budget_s),
            min(1.0, own_def_buff),
            min(1.0, (own_cool_mult - 1.0) / 4.0),
            min(1.0, own_vuln / 0.40),
            1.0 if ego.weakened else 0.0,
            1.0 if ego.needs_supply_heal else 0.0,
            min(1.0, self.team_dart_blind_remaining_s.get(team, 0.0) / 10.0),
            min(1.0, self.team_gold.get(team, 0.0) / 1500.0),
            max(0.0, min(1.0, (float(self.team_level_cap.get(team, 5)) - 5.0) / 5.0)),
            max(0.0, min(1.0, (own_lambda - 0.5) / 0.5)),
            min(1.0, self.team_radar_double_vuln_remaining_s.get(team, 0.0) / 30.0),
            jam_adv,
        ]

        # 2) Global Field & Objectives (14 dims: [24..37])
        feats.extend(
            [
                sign * float(self.central_buff_owner),
                min(1.0, own_ctrl / 200.0),
                own_outpost_hp / max(1.0, self.config.outpost_max_hp),
                own_base_hp / max(1.0, self.config.base_max_hp),
                self._encode_outpost_pos_ownership(team, team),
                self._encode_outpost_pos_ownership(team, enemy_team),
                own_rune_active,
                own_outpost_spin,
                1.0 if radar_info_valid else 0.0,
                min(1.0, enemy_ctrl / 200.0) if radar_info_valid else 0.0,
                (enemy_outpost_hp / max(1.0, self.config.outpost_max_hp)) if radar_info_valid else 0.0,
                (enemy_base_hp / max(1.0, self.config.base_max_hp)) if radar_info_valid else 0.0,
                min(1.0, self.team_gold.get(enemy_team, 0.0) / 1500.0) if radar_info_valid else 0.0,
                max(0.0, min(1.0, (enemy_lambda - 0.5) / 0.5)) if radar_info_valid else 0.0,
            ]
        )

        # 3) Relative Vectors to 8 Semantic Anchors (24 dims: [38..61])
        for anchor_name in (
            "central_highland",
            "supply",
            "outpost",
            "fortress",
            "base",
            "tunnel_choke",
            "workbench",
            "enemy_outpost",
        ):
            ax, ay = _semantic_anchor(self.arena, anchor_name, team)
            az = _arena_elevation(self.arena, ax, ay)
            feats.extend([sign * (ax - ego.x) / w, sign * (ay - ego.y) / h, (az - ego.z) / 2.0])

        # 4) All 7 Non-Ego Ground Robots (7 * 11 = 77 dims: [62..138])
        unit_order = [
            f"{team}_hero_engineer",
            f"{team}_standard",
            f"{team}_standard_2",
            f"{enemy_team}_sentry",
            f"{enemy_team}_hero_engineer",
            f"{enemy_team}_standard",
            f"{enemy_team}_standard_2",
        ]
        obs_mem = self._observed_special_terrain.setdefault(team, {})
        own_alive_cnt = 1 if ego.alive else 0
        obs_enemy_alive_cnt = 0
        enemy_heavy_lob_threat = 0.0

        for rid in unit_order:
            r = self.robots.get(rid)
            if r is None:
                feats.extend([0.0] * 11)
                continue
            is_enemy = r.team != team
            in_local_los = bool(
                ego.alive
                and r.alive
                and math.hypot(r.x - ego.x, r.y - ego.y) <= self.config.sentry_target_range_m
                and self._has_sensor_vision(ego, r)
            )
            if not is_enemy:
                if r.alive:
                    own_alive_cnt += 1
                dx_f = sign * (r.x - ego.x) / w
                dy_f = sign * (r.y - ego.y) / h
                dz_f = (r.z - ego.z) / 2.0
                alive_f = 1.0 if r.alive else 0.0
                hp_f = r.hp / max(1.0, r.max_hp)
                ammo_f = (r.ammo / max(1, r.max_ammo)) if has_comms else 0.0
                if r.role == "hero_engineer":
                    lv_f = min(1.0, float(r.assembly_level) / 3.0) if has_comms else 0.0
                    buff_f = 1.0 if r.launcher_unlocked else 0.0
                else:
                    lv_f = max(0.0, min(1.0, (float(r.level) - 1.0) / 9.0)) if has_comms else 0.0
                    _, r_dmg_mult, _ = self._robot_combat_modifiers(r)
                    buff_f = 1.0 if (r.is_spinning or r_dmg_mult <= 0.76) else 0.0
                vuln_f = min(1.0, self.radar_vulnerability_for(r) / 0.40) if has_comms else 0.0
                vis_f = 1.0 if in_local_los else 0.0
                if r.alive and self._is_point_in_special_terrain(r.x, r.y, r.z):
                    obs_mem[rid] = True
                terr_f = 1.0 if obs_mem.get(rid, False) else 0.0
            else:
                can_see_pos = bool(has_comms or in_local_los)
                can_see_detail = bool(radar_info_valid or in_local_los)
                if r.alive and (can_see_pos or can_see_detail):
                    obs_enemy_alive_cnt += 1
                    if self._is_point_in_special_terrain(r.x, r.y, r.z):
                        obs_mem[rid] = True
                alive_f = (1.0 if r.alive else 0.0) if can_see_detail else (1.0 if (can_see_pos and r.alive) else 0.0)
                dx_f = (sign * (r.x - ego.x) / w) if (can_see_pos and r.alive) else 0.0
                dy_f = (sign * (r.y - ego.y) / h) if (can_see_pos and r.alive) else 0.0
                dz_f = ((r.z - ego.z) / 2.0) if (can_see_pos and r.alive) else 0.0
                hp_f = (r.hp / max(1.0, r.max_hp)) if can_see_detail else 0.0
                # Enemy ammo comes strictly from §5.7.4 radar info-wave (zeroed if info-wave unavailable)
                ammo_f = (r.ammo / max(1, r.max_ammo)) if radar_info_valid else 0.0
                if r.role == "hero_engineer":
                    lv_f = min(1.0, float(r.assembly_level) / 3.0) if radar_info_valid else 0.0
                    buff_f = 1.0 if (can_see_detail and r.launcher_unlocked) else 0.0
                    if r.alive and can_see_pos and r.launcher_unlocked and (r.ammo > 0 or not radar_info_valid):
                        if self.can_heavy_lob_enemy_base(r):
                            enemy_heavy_lob_threat = 1.0
                else:
                    lv_f = max(0.0, min(1.0, (float(r.level) - 1.0) / 9.0)) if radar_info_valid else 0.0
                    _, r_dmg_mult, _ = self._robot_combat_modifiers(r)
                    buff_f = 1.0 if (radar_info_valid and (r.is_spinning or r_dmg_mult <= 0.76)) else 0.0
                vuln_f = min(1.0, self.radar_vulnerability_for(r) / 0.40) if has_comms else 0.0
                vis_f = 1.0 if in_local_los else 0.0
                terr_f = 1.0 if obs_mem.get(rid, False) else 0.0

            feats.extend([alive_f, dx_f, dy_f, dz_f, hp_f, ammo_f, lv_f, vuln_f, vis_f, buff_f, terr_f])

        # 5) Summary Tactical Context (5 dims: [139..143])
        enemy_dv_on_us = 1.0 if (
            self.team_radar_double_vuln_remaining_s.get(enemy_team, 0.0) > 0.0
            and not self.is_radar_countered(enemy_team)
        ) else 0.0
        feats.extend(
            [
                enemy_dv_on_us,
                own_alive_cnt / 4.0,
                (obs_enemy_alive_cnt / 4.0) if (has_comms or obs_enemy_alive_cnt > 0) else 0.0,
                enemy_heavy_lob_threat,
                1.0 if has_comms else 0.0,
            ]
        )

        arr = np.asarray(feats, dtype=np.float32)
        if apply_noise and self._episode_obs_noise_std > 0.0:
            std = self._episode_obs_noise_std
            rng = self._obs_noise_rng
            # Light Gaussian jitter on ego velocity & anchor/unit relative positions (preserving zero-masked channels)
            pos_idx = np.array(
                [6, 7]
                + [38 + 3 * i + k for i in range(8) for k in (0, 1)]
                + [62 + 11 * u + k for u in range(7) for k in (1, 2)],
                dtype=np.int64,
            )
            nonzero = arr[pos_idx] != 0.0
            noise = rng.normal(0.0, std, size=pos_idx.shape[0]).astype(np.float32)
            arr[pos_idx] = np.where(nonzero, np.clip(arr[pos_idx] + noise, -1.5, 1.5), 0.0)

        if self.config.enable_semantic_queue:
            has_sem_comms = (not self.config.enable_comms_dropout) or self.team_has_radar_comms.get(team, True)
            if not has_sem_comms:
                sem_vec = np.zeros(SEMANTIC_PAIR_OBS_DIM, dtype=np.float32)
            else:
                director = self.semantic_directors.get(team)
                next_ctx = director.queue.next_context() if director is not None else None
                sem_vec = encode_semantic_pair(self.current_semantic_context.get(team), next_ctx)
            return np.concatenate([arr, sem_vec])
        return arr

    def _build_observation_v11_for_team(
        self, team: str, apply_noise: bool = True
    ) -> np.ndarray:
        """Build 100% real-robot compliant 156-dim base (+32 semantic = 188-dim) V11 situational observation.

        Appends 12 compliant derived situational-awareness features (strictly computed from own state +
        V10 compliant radar/LOS channels, zero new communication protocol fields) right after the 144-dim
        V10 base vector and before the 32-dim SemanticQueue pair:
          [144] local_ally_cnt_7m / 3.0
          [145] local_enemy_cnt_7m / 4.0 (strictly visible via comms or local LOS)
          [146] local_num_advantage = clip((local_allies + 1 - local_enemies) / 3.0, -1, 1)
          [147] taking_focus_fire (1.0 if hit <=1.5s ago and >=2 local enemies or heavy recent DPS)
          [148] hp_critical_urgency = max(0, (0.45 - hp_ratio) / 0.45)
          [149] nearest_free_heal_dist / 20.0 (own outpost if alive/owned/buff-on else own supply)
          [150] own_outpost_heal_available (1.0 if own outpost alive, shielded, buff enabled)
          [151] attack_posture_degrade_margin = clip((180 - attack_cum_s) / 180, 0, 1)
          [152] reinforced_move_rem / 15.0
          [153] reinforced_attack_rem / 15.0
          [154] reinforced_defense_rem / 15.0
          [155] opening_invasion_window (1.0 if match_time_s <= 30.0 else 0.0)
        """
        v10_full = self._build_observation_v10_for_team(team, apply_noise=apply_noise)
        if self.config.enable_semantic_queue:
            base144 = v10_full[:144]
            sem32 = v10_full[144:]
        else:
            base144 = v10_full
            sem32 = None

        ego = self.robots[f"{team}_sentry"]
        enemy_team = "red" if team == "blue" else "blue"
        has_comms = (not self.config.enable_comms_dropout) or self.team_has_radar_comms.get(team, True)

        local_allies = 0
        local_enemies = 0
        if ego.alive:
            for r in self.robots.values():
                if not r.alive or r.robot_id == ego.robot_id:
                    continue
                d = math.hypot(r.x - ego.x, r.y - ego.y)
                if d > 7.0:
                    continue
                if r.team == team:
                    local_allies += 1
                else:
                    in_los = d <= self.config.sentry_target_range_m and self._has_sensor_vision(ego, r)
                    if has_comms or in_los:
                        local_enemies += 1

        local_adv = max(-1.0, min(1.0, float(local_allies + 1 - local_enemies) / 3.0))
        under_fire = (self.match_time_s - ego.last_damaged_time_s) <= 1.5
        # Symmetric per-team 0.5s actual damage sum matching docs §2.2 slot 147
        recent_heavy_dps = self._recent_robot_damage_sum(ego, 0.5) >= 45.0
        taking_focus_fire = 1.0 if (under_fire and (local_enemies >= 2 or recent_heavy_dps)) else 0.0
        hp_ratio = ego.hp / max(1.0, ego.max_hp)
        hp_crit = max(0.0, min(1.0, (0.45 - hp_ratio) / 0.45))

        sx, sy = _semantic_anchor(self.arena, "supply", team)
        d_supply = math.hypot(ego.x - sx, ego.y - sy)
        outpost_heal_sites = self._available_outpost_heal_sites(team)
        outpost_heal_ok = bool(outpost_heal_sites)
        nearest_heal_dist = min(
            [d_supply] + [math.hypot(ego.x - ox, ego.y - oy) for ox, oy in outpost_heal_sites]
        )

        atk_cum_s = float(ego.posture_time_s.get(SentryPosture.ATTACK, 0.0))
        atk_margin = max(0.0, min(1.0, (180.0 - atk_cum_s) / 180.0))
        rm_rem = max(0.0, min(1.0, float(ego.reinforced_remaining_s.get(SentryPosture.MOVE, 0.0)) / 15.0))
        ra_rem = max(0.0, min(1.0, float(ego.reinforced_remaining_s.get(SentryPosture.ATTACK, 0.0)) / 15.0))
        rd_rem = max(0.0, min(1.0, float(ego.reinforced_remaining_s.get(SentryPosture.DEFENSE, 0.0)) / 15.0))
        open_win = 1.0 if self.match_time_s <= 30.0 else 0.0

        sit12 = np.asarray(
            [
                min(1.0, local_allies / 3.0),
                min(1.0, local_enemies / 4.0),
                local_adv,
                taking_focus_fire,
                hp_crit,
                min(1.0, nearest_heal_dist / 20.0),
                1.0 if outpost_heal_ok else 0.0,
                atk_margin,
                rm_rem,
                ra_rem,
                rd_rem,
                open_win,
            ],
            dtype=np.float32,
        )
        if sem32 is not None:
            return np.concatenate([base144, sit12, sem32])
        return np.concatenate([base144, sit12])

    def _build_observation_v12_for_team(
        self, team: str, apply_noise: bool = True
    ) -> np.ndarray:
        """Build 100% real-robot compliant 160-dim base (+32 semantic = 192-dim) V12 Pre-Heal observation.

        Appends 4 strictly onboard-free combat/pre-heal readiness features after V11's 156 base dims
        and before the 32-dim SemanticQueue pair:
          [156] ooc_progress = clamp((t - max(last_damaged_t, last_fired_t)) / 6.0, 0, 1)  (1.0 = OOC ready!)
          [157] pending_remote_heal_eta_norm = clamp((pending_eta - t) / 6.0, 0, 1)        (>0 = +60% heal in flight!)
          [158] can_afford_remote_heal = 1.0 if team_gold >= remote_heal_cost() + 180 else 0.0
          [159] in_free_heal_zone = 1.0 if in own Supply or active own Outpost heal pad else 0.0
        """
        v11_full = self._build_observation_v11_for_team(team, apply_noise=apply_noise)
        if self.config.enable_semantic_queue:
            base156 = v11_full[:156]
            sem32 = v11_full[156:]
        else:
            base156 = v11_full
            sem32 = None

        ego = self.robots[f"{team}_sentry"]
        last_c = max(float(ego.last_damaged_time_s), float(ego.last_fired_time_s))
        ooc_prog = max(0.0, min(1.0, (self.match_time_s - last_c) / 6.0))
        rh_eta_norm = (
            max(0.0, min(1.0, (float(ego.pending_remote_heal_eta_s) - self.match_time_s) / 6.0))
            if float(ego.pending_remote_heal_eta_s) >= 0.0
            else 0.0
        )
        can_afford = (
            1.0
            if (
                self.config.enable_gold_economy
                and ego.ammo >= 80
                and (self.match_time_s - float(ego.last_remote_heal_order_t)) >= 45.0
                and self.team_gold.get(team, 0.0) >= self.remote_heal_cost() + self._v12_remote_heal_gold_reserve(team)
            )
            else 0.0
        )
        in_free = 1.0 if self._is_in_free_heal_zone(ego) else 0.0
        preheal4 = np.asarray([ooc_prog, rh_eta_norm, can_afford, in_free], dtype=np.float32)
        if sem32 is not None:
            return np.concatenate([base156, preheal4, sem32])
        return np.concatenate([base156, preheal4])

    def _build_observation(self) -> np.ndarray:
        """Build observation vector from blue_sentry's perspective (192-dim V12, 188-dim V11, 176-dim V10, or legacy)."""
        if self.config.use_v12_preheal_obs:
            return self._build_observation_v12_for_team("blue")
        if self.config.use_v11_situational_obs:
            return self._build_observation_v11_for_team("blue")
        if self.config.use_v10_compliant_obs:
            return self._build_observation_v10_for_team("blue")
        return self._build_observation_for_team("blue")

    def get_enemy_observation(self) -> np.ndarray:
        """Build mirrored legacy 99/131-dim observation vector from red_sentry's perspective."""
        return self._build_observation_for_team("red")

    def get_enemy_observation_v10(self) -> np.ndarray:
        """Build mirrored V10 144/176-dim compliant observation vector from red_sentry's perspective."""
        return self._build_observation_v10_for_team("red")

    def get_enemy_observation_v11(self) -> np.ndarray:
        """Build mirrored V11 156/188-dim compliant situational observation vector from red_sentry's perspective."""
        return self._build_observation_v11_for_team("red")

    def get_enemy_observation_v12(self) -> np.ndarray:
        """Build mirrored V12 160/192-dim compliant OOC/Pre-Heal observation vector from red_sentry's perspective."""
        return self._build_observation_v12_for_team("red")
