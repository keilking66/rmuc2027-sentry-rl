"""Layered 2.5D tactical sentry environment for RMUC 2027 (V1.0.0 rules)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple, Union, runtime_checkable

import numpy as np

from .map_25d import ArenaMap25D
from .semantic_queue import (
    SEMANTIC_OBS_DIM,
    SEMANTIC_PAIR_OBS_DIM,
    RadarQueueDirector,
    SemanticQueue,
    encode_semantic_context,
    encode_semantic_pair,
)

DEFAULT_ARENA_NPZ = Path("/home/zwz666/rmuc2027_sentry_rl/assets/rmuc2027/arena_25d_v1.npz")

# Module-level cache for loaded ArenaMap25D and A* path caches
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
    aid = id(arena)
    if aid in _LANDMARK_CACHE:
        return _LANDMARK_CACHE[aid]

    if isinstance(arena, ArenaMap25D):
        # Official RMUC 2027 CAD frame: x in [-14, 14], y in [-5.876, 9.124], center = (0.0, 1.6243)
        cy = 0.5 * (arena.y_min + arena.y_max)  # ~1.6243434
        # Blue side (x > 0), Red side (x < 0), point-symmetric around (0.0, cy)
        blue_raw: Dict[str, Tuple[float, float]] = {
            "base": (11.2, cy),
            "fortress": (8.5, cy),
            "outpost": (5.2, -1.95),
            "central_highland": (0.0, cy),
            "central_buff": (0.0, cy),
            "supply": (11.8, 6.75),
            "mining_zone": (11.8, 6.75),
            "resource_pickup": (5.5, 5.5),
            "workbench": (11.2, 5.20),
            "dart_launch": (12.5, -3.55),
            "tunnel_choke": (4.55, 6.85),
            "tunnel_top_left": (-0.95, 7.60),
            "tunnel_top_mid": (0.0, 8.55),
            "tunnel_bot_right": (0.95, -4.35),
            "tunnel_bot_mid": (0.0, -5.30),
            "tunnel_upper_right": (4.55, 6.85),
            "tunnel_lower_left": (-4.55, -3.65),
            "enemy_base": (-11.2, cy),
            "enemy_fortress": (-8.5, cy),
            "enemy_outpost": (-5.2, 2.0 * cy - (-1.95)),
            "enemy_supply": (-11.8, 2.0 * cy - 6.75),
            "enemy_mining_zone": (-11.8, 2.0 * cy - 6.75),
            "enemy_workbench": (-11.2, 2.0 * cy - 5.20),
            "enemy_dart_launch": (-12.5, 2.0 * cy - (-3.55)),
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
            "enemy_dart_launch": (0.92, 0.15),
        }
        blue_raw = {k: (nx * w, ny * h) for k, (nx, ny) in anchors_norm.items()}
        red_raw = {k: ((1.0 - nx) * w, (1.0 - ny) * h) for k, (nx, ny) in anchors_norm.items()}

    snapped = {
        "blue": {k: _snap_to_navigable(arena, px, py) for k, (px, py) in blue_raw.items()},
        "red": {k: _snap_to_navigable(arena, px, py) for k, (px, py) in red_raw.items()},
    }
    _LANDMARK_CACHE[aid] = snapped
    return snapped


def _semantic_anchor(arena: ArenaLike, name: str, team: str) -> Tuple[float, float]:
    """Return snapped team-symmetric semantic landmark coordinate."""
    return _build_arena_landmarks(arena)[team][name]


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

    # Supply zone healing economy & anti-camping constraints (V4)
    supply_heal_cooldown_s: float = 20.0
    supply_heal_cap_per_visit: float = 120.0
    supply_camp_penalty_per_s: float = 0.08

    # Adjacent 5 cm CAD cells: provisional chassis limits for ascent and descent.
    sentry_step_limit_m: float = 0.06
    red_sentry_step_limit_m: float = 0.40
    red_sentry_step_probability: float = 0.50

    # Dual infantry & opening small power rune (RMUC 2027 V1.0.0 §5.6.3; enabled in V5)
    enable_second_infantry: bool = False
    opening_rune_probability: float = 0.90
    opening_rune_window_s: float = 20.0
    opening_rune_channel_s: float = 5.0
    small_rune_defense_buff: float = 0.25
    small_rune_duration_s: float = 45.0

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
    outpost_max_pitch_deg: float = 36.0
    outpost_hit_prob: float = 0.85  # All roles have 85% base hit rate vs rotating outpost
    outpost_fire_rate_mult: float = 0.5  # Half fire rate (2x interval) when timing outpost armor

    # Domain randomization (sim-to-real robustness)
    domain_randomization: bool = False
    obs_noise_std: float = 0.0

    @classmethod
    def v8_realistic(cls, **overrides: Any) -> "MatchConfig":
        """Factory for full RMUC 2027 V8 realistic rules (all physics & combat fixes enabled)."""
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
        )
        defaults.update(overrides)
        return cls(**defaults)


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
    navigation_stall_s: float = 0.0
    navigation_replans: int = 0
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
        self.blue_control_score: float = 0.0
        self.red_control_score: float = 0.0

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

        terrain_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9197]))
        self.red_sentry_can_cross_steps = bool(
            terrain_rng.random() < self.config.red_sentry_step_probability
        )
        rune_rng = np.random.default_rng(np.random.SeedSequence([self._base_seed, 9203]))
        self.team_opening_rune_enabled = {
            "blue": bool(self.config.enable_second_infantry and rune_rng.random() < self.config.opening_rune_probability),
            "red": bool(self.config.enable_second_infantry and rune_rng.random() < self.config.opening_rune_probability),
        }
        self.rune_channel_progress_s = {"blue": 0.0, "red": 0.0}
        self.rune_activated = {"blue": False, "red": False}
        self.rune_buff_remaining_s = {"blue": 0.0, "red": 0.0}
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
        self.blue_control_score = 0.0
        self.red_control_score = 0.0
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

        def _maybe_jitter(team: str, x: float, y: float) -> Tuple[float, float]:
            if dr_rng is None:
                return (x, y)
            for _ in range(8):
                jx = x + float(dr_rng.uniform(-0.6, 0.6))
                jy = y + float(dr_rng.uniform(-0.6, 0.6))
                sx, sy = _snap_to_navigable(self.arena, jx, jy)
                if not self.is_in_restricted_zone(team, sx, sy):
                    return (sx, sy)
            return (x, y)

        self.robots = {}
        for team in ("blue", "red"):
            bx, by = _maybe_jitter(team, *_semantic_anchor(self.arena, "base", team))
            mx, my = _maybe_jitter(team, *_semantic_anchor(self.arena, "supply", team))
            ox, oy = _maybe_jitter(team, *_semantic_anchor(self.arena, "outpost", team))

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
                ox2, oy2 = _snap_to_navigable(self.arena, ox + (0.6 if team == "blue" else -0.6), oy)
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

        self._last_spotted_enemies = self._currently_spotted_enemies("blue")
        self._prev_ego_offset: Tuple[float, float] = (0.0, 0.0)
        self._prev_blue_completed_count: int = 0
        self.semantic_directors = {}
        self.current_semantic_context = {"blue": None, "red": None}
        if self.config.enable_semantic_queue:
            for team in ("blue", "red"):
                director = RadarQueueDirector(team=team, queue=self._custom_semantic_queues.get(team))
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

    def set_semantic_queue(self, team: str, queue: SemanticQueue) -> None:
        """Inject an external SemanticQueue (e.g., from radar module) for `team`."""
        if team not in ("blue", "red"):
            raise ValueError(f"team must be 'blue' or 'red', got {team!r}")
        self._custom_semantic_queues[team] = queue
        if team in self.semantic_directors:
            self.semantic_directors[team].queue = queue
            self.current_semantic_context[team] = queue.current_context()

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
        self.current_semantic_context[team] = q.current_context()

    def radar_edit_queue(self, team: str, operations: List[Dict[str, Any]]) -> None:
        """Atomically edit pending items in `team`'s live SemanticQueue."""
        if team not in self.semantic_directors:
            raise RuntimeError("Semantic queue is not enabled; set MatchConfig(enable_semantic_queue=True).")
        q = self.semantic_directors[team].queue
        q.edit(operations, expected_revision=q.revision)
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
                    TacticalAction.CONTEST_CENTRAL_BUFF,
                    TacticalAction.SWITCH_POSTURE_ATTACK,
                }
            elif priority == "central_buff":
                aligned = {
                    TacticalAction.CONTEST_CENTRAL_BUFF,
                    TacticalAction.HOLD_TUNNEL_CHOKE,
                    TacticalAction.SWITCH_POSTURE_ATTACK,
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

    def is_in_restricted_zone(self, team: str, x: float, y: float) -> bool:
        """Check R56 (enemy base), R57 (enemy supply/assembly), and R64 (dart launch)."""
        zones_by_team = self.__dict__.get("_restricted_zones_cache")
        if zones_by_team is None:
            lm = _build_arena_landmarks(self.arena)
            r_base_sq = self.config.restricted_base_radius_m ** 2
            r_sup_sq = self.config.restricted_supply_radius_m ** 2
            r_dart_sq = self.config.restricted_dart_radius_m ** 2
            zones_by_team = {
                t: (
                    (*lm[t]["enemy_base"], r_base_sq),
                    (*lm[t]["enemy_supply"], r_sup_sq),
                    (*lm[t]["enemy_workbench"], r_sup_sq),
                    (*lm[t]["dart_launch"], r_dart_sq),
                    (*lm[t]["enemy_dart_launch"], r_dart_sq),
                )
                for t in ("blue", "red")
            }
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
        # Pull target toward central highland until outside restricted zone & navigable
        cx, cy = _semantic_anchor(self.arena, "central_highland", team)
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

    def _step_limit(self, robot: RobotState) -> Optional[float]:
        if robot.role != "sentry" or not isinstance(self.arena, ArenaMap25D):
            return None
        if robot.team == "red" and self.red_sentry_can_cross_steps:
            return self.config.red_sentry_step_limit_m
        return self.config.sentry_step_limit_m

    def _plan_height_aware_path(
        self, robot: RobotState, goal: Tuple[float, float], limit: float
    ) -> List[Tuple[float, float]]:
        arena = self.arena
        assert isinstance(arena, ArenaMap25D)
        start = (robot.x, robot.y)
        if arena.can_move(start, goal, max_step_m=limit):
            return [goal]

        # Reuse routes between nearby positions with clear access to the same grid anchors.
        def anchor(point: Tuple[float, float]) -> Tuple[int, int]:
            row, col = arena.world_to_grid(*point)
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
        return points

    def _recover_stalled_navigation(self, robot: RobotState, dt: float) -> None:
        """Replan a stationary CAD robot from its actual cell after sustained stall."""
        limit = self._step_limit(robot)
        if limit is None and not self.config.fix_non_sentry_navigation:
            return
        if (
            robot.role == "hero_engineer"
            and robot.phase == HeroEngineerPhase.MOUNTING_BARREL
        ):
            robot.navigation_stall_s = 0.0
            return
        tol = 0.005 if limit is not None else 0.35
        if math.hypot(robot.vx, robot.vy) > 1e-6 or math.hypot(
            robot.target_xy[0] - robot.x, robot.target_xy[1] - robot.y
        ) <= tol:
            robot.navigation_stall_s = 0.0
            return
        robot.navigation_stall_s += dt
        stall_thresh = 1.0 if limit is not None else 0.8
        if robot.navigation_stall_s < stall_thresh:
            return
        robot.navigation_stall_s = 0.0
        robot.navigation_replans += 1
        assert isinstance(self.arena, ArenaMap25D)
        goal = robot.target_xy
        if limit is not None:
            route = self.arena.astar_path(
                (robot.x, robot.y), goal, max_step_m=limit, heuristic_weight=1.5
            )
        else:
            p0 = _snap_to_navigable(self.arena, robot.x, robot.y)
            p1 = _snap_to_navigable(self.arena, goal[0], goal[1])
            raw = self.arena.astar_path(p0, p1, heuristic_weight=1.5)
            route = self._compress_unrestricted_route(raw) if raw else None
        robot.waypoints = list(route or [])
        if route:
            robot.planned_goal_xy = goal
        if route and route[-1] != goal:
            robot.waypoints.append(goal)

    def _compress_unrestricted_route(self, raw: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Line-of-sight compress an A* path so heavy/infantry robots never clip corners."""
        assert isinstance(self.arena, ArenaMap25D)
        if len(raw) <= 1:
            return list(raw)
        points: List[Tuple[float, float]] = []
        idx = 0
        while idx < len(raw) - 1:
            stride = min(48, len(raw) - 1 - idx)
            while stride > 1 and not self.arena.can_move(raw[idx], raw[idx + stride], step_m=0.15):
                stride //= 2
            idx += stride
            points.append(raw[idx])
        return points

    def _movement_clear(
        self, robot: RobotState, x: float, y: float, limit: Optional[float]
    ) -> bool:
        if limit is None:
            return _arena_is_passable(self.arena, x, y)
        assert isinstance(self.arena, ArenaMap25D)
        return self.arena.can_move((robot.x, robot.y), (x, y), max_step_m=limit)

    def _plan_waypoints(
        self,
        r: RobotState,
        goal_xy: Tuple[float, float],
    ) -> None:
        """Fast cached A* waypoint planner (straight-line first, bucketed A* fallback)."""
        gx, gy = self._apply_safety_shield(r.team, goal_xy[0], goal_xy[1])
        r.target_xy = (gx, gy)

        # If goal barely changed and we still have waypoints, keep following them
        if (
            r.waypoints
            and math.hypot(gx - r.planned_goal_xy[0], gy - r.planned_goal_xy[1]) < 0.8
        ):
            return

        r.planned_goal_xy = (gx, gy)
        limit = self._step_limit(r)
        if limit is not None:
            r.waypoints = self._plan_height_aware_path(r, (gx, gy), limit)
            if not r.waypoints:
                r.target_xy = (r.x, r.y)
            return

        dist = math.hypot(gx - r.x, gy - r.y)
        if dist < 0.5:
            r.waypoints = [(gx, gy)]
            return

        # Fast path: straight-line collision check
        if isinstance(self.arena, ArenaMap25D):
            if self.arena.can_move((r.x, r.y), (gx, gy), step_m=0.25):
                r.waypoints = [(gx, gy)]
                return

            # Bucketed A* cache (1.0 m grid buckets); endpoints derived purely from key
            # so cached routes are deterministic and free of cross-episode order dependence.
            aid = id(self.arena)
            cache = _ASTAR_CACHE.setdefault(aid, {})
            key = (
                int(round(r.x)),
                int(round(r.y)),
                int(round(gx)),
                int(round(gy)),
            )
            cached = cache.get(key)
            if cached is None:
                p0 = _snap_to_navigable(self.arena, float(key[0]), float(key[1]))
                p1 = _snap_to_navigable(self.arena, float(key[2]), float(key[3]))
                raw_path = self.arena.astar_path(p0, p1)
                if raw_path and len(raw_path) > 1:
                    if self.config.fix_non_sentry_navigation:
                        cached = self._compress_unrestricted_route(raw_path)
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
                waypoints[-1] = (gx, gy)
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
            raw = _semantic_anchor(self.arena, "central_highland", team)
        elif act == TacticalAction.ESCORT_MINING_ROUTE:
            ally_he = self.robots[f"{team}_hero_engineer"]
            raw = (ally_he.x, ally_he.y) if ally_he.alive else _semantic_anchor(self.arena, "supply", team)
        elif act == TacticalAction.HARASS_ENEMY_MINER:
            enemy_he = self.robots[f"{other}_hero_engineer"]
            if enemy_he.alive:
                if self.is_in_restricted_zone(team, enemy_he.x, enemy_he.y):
                    raw = _semantic_anchor(self.arena, "resource_pickup", other)
                else:
                    raw = (enemy_he.x, enemy_he.y)
            else:
                raw = _semantic_anchor(self.arena, "enemy_outpost", team)
        elif act == TacticalAction.HOLD_TUNNEL_CHOKE:
            raw = _tunnel_guard_target(self.arena, team)
        elif act == TacticalAction.SUPPORT_ALLY:
            ally_std = self.robots[f"{team}_standard"]
            raw = (
                (ally_std.x, ally_std.y)
                if ally_std.alive
                else _semantic_anchor(self.arena, "central_highland", team)
            )
        elif act == TacticalAction.RETREAT_TO_SUPPLY:
            raw = _semantic_anchor(self.arena, "supply", team)
        elif act == TacticalAction.DEFEND_OUTPOST:
            raw = _semantic_anchor(self.arena, "outpost", team)
        else:
            raw = _semantic_anchor(self.arena, "base", team)

        return self._apply_safety_shield(team, raw[0], raw[1])

    def _parse_action(self, action: Any) -> Tuple[int, float, float]:
        """Parse discrete int or hybrid (action_id, dx_norm, dy_norm) into action + clipped offset."""
        if isinstance(action, dict):
            act_id = int(action["action_id"])
            dx_n = float(action.get("dx_norm", 0.0))
            dy_n = float(action.get("dy_norm", 0.0))
        elif isinstance(action, (tuple, list, np.ndarray)) and len(action) >= 3:
            act_id = int(action[0])
            dx_n = float(action[1])
            dy_n = float(action[2])
        else:
            return int(action), 0.0, 0.0
        dx_n = max(-1.0, min(1.0, dx_n)) if math.isfinite(dx_n) else 0.0
        dy_n = max(-1.0, min(1.0, dy_n)) if math.isfinite(dy_n) else 0.0
        return act_id, dx_n, dy_n

    def _apply_sentry_action(
        self,
        team: str,
        action: Any,
        offset_norm: Tuple[float, float] = (0.0, 0.0),
    ) -> None:
        act_id, dx_n, dy_n = self._parse_action(action)
        if offset_norm != (0.0, 0.0):
            dx_n, dy_n = offset_norm
        act = TacticalAction(act_id)
        if act == TacticalAction.SWITCH_POSTURE_ATTACK:
            self.set_sentry_posture(team, SentryPosture.ATTACK)
        elif act == TacticalAction.SWITCH_POSTURE_DEFENSE:
            self.set_sentry_posture(team, SentryPosture.DEFENSE)
        elif act == TacticalAction.SWITCH_POSTURE_MOVE:
            self.set_sentry_posture(team, SentryPosture.MOVE)

        target = self._resolve_tactical_target(team, act_id)
        if abs(dx_n) > 1e-6 or abs(dy_n) > 1e-6:
            sign = 1.0 if team == "blue" else -1.0
            max_m = max(0.0, float(self.config.semantic_offset_max_m))
            cand_x = target[0] + sign * dx_n * max_m
            cand_y = target[1] + sign * dy_n * max_m
            snapped = _snap_to_navigable(self.arena, cand_x, cand_y)
            target = self._apply_safety_shield(team, snapped[0], snapped[1])
        self._plan_waypoints(self.robots[f"{team}_sentry"], target)

    def _get_opponent_state_view(self) -> Dict[str, Any]:
        """Structured state dictionary passed to opponent policies."""
        return {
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
            "enemy_obs": self.get_enemy_observation(),
        }

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one 2 Hz high-level RL step (up to 12-13 physics substeps at 25 Hz)."""
        if self.done:
            return self._build_observation(), 0.0, True, False, {
                "match_time_s": self.match_time_s,
                "interrupt": EventInterrupt.NONE.value,
                "substeps_executed": 0,
                "restricted_zone_violations": self.restricted_zone_violations,
            }

        ego_act_id, ego_dx, ego_dy = self._parse_action(action)
        self._last_ego_action = ego_act_id
        self._last_ego_offset = (ego_dx, ego_dy)
        if self.opponent_policy is not None:
            opp_raw = self.opponent_policy(self._get_opponent_state_view())
            opp_act_id, opp_dx, opp_dy = self._parse_action(opp_raw)
            self._last_opp_action = opp_act_id
            self._last_opp_offset = (opp_dx, opp_dy)
        else:
            self._last_opp_action = int(TacticalAction.CONTEST_CENTRAL_BUFF)
            self._last_opp_offset = (0.0, 0.0)

        # Apply high-level actions & plan waypoints at 2 Hz decision boundary
        self._apply_sentry_action("blue", self._last_ego_action, self._last_ego_offset)
        self._apply_sentry_action("red", self._last_opp_action, self._last_opp_offset)

        # Plan non-sentry robot waypoints at 2 Hz
        for team in ("blue", "red"):
            he = self.robots[f"{team}_hero_engineer"]
            if he.alive:
                if he.phase == HeroEngineerPhase.MINING:
                    if he.mining_shuttle_leg == "pickup":
                        self._plan_waypoints(he, _semantic_anchor(self.arena, "resource_pickup", team))
                    else:
                        self._plan_waypoints(he, _semantic_anchor(self.arena, "supply", team))
                elif he.phase == HeroEngineerPhase.MOUNTING_BARREL:
                    self._plan_waypoints(he, _semantic_anchor(self.arena, "workbench", team))
                else:
                    self._plan_waypoints(he, _semantic_anchor(self.arena, "central_highland", team))
            std = self.robots[f"{team}_standard"]
            if std.alive:
                self._plan_waypoints(std, self._infantry_tactical_target(team, slot=1))
            std2 = self.robots.get(f"{team}_standard_2")
            if std2 is not None and std2.alive:
                if (
                    self.team_opening_rune_enabled[team]
                    and not self.rune_activated[team]
                    and self.match_time_s < self.config.opening_rune_window_s
                ):
                    self._plan_waypoints(std2, self._opening_rune_point(team))
                else:
                    self._plan_waypoints(std2, self._infantry_tactical_target(team, slot=2))

        # Exact average 2 Hz stepping with 25 Hz physics (12 / 13 substeps alternating)
        exact_substeps = self.config.decision_dt / self.config.physics_dt + self._substep_residual
        n_substeps = max(1, int(math.floor(exact_substeps + 1e-9)))
        self._substep_residual = exact_substeps - n_substeps

        ego = self.robots["blue_sentry"]
        start_ego_hp = ego.hp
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

        interrupt = EventInterrupt.NONE
        substeps_executed = 0
        self._step_supply_camp_penalty = 0.0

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

        if terminated:
            if not self.robots["red_sentry"].alive or self.red_base_hp <= 0.0:
                reward += 5.0
            elif not ego.alive or self.blue_base_hp <= 0.0:
                reward -= 5.0

        if terminated or truncated:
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
            pre_step_ctx = self.current_semantic_context.get("blue")
            align_rew = self._semantic_alignment_reward(self._last_ego_action, pre_step_ctx)
            semantic_aligned = bool(align_rew > 0.0)
            # Low-HP self-preservation override: do not penalize survival retreat/defense
            if (
                not semantic_aligned
                and self.config.semantic_low_hp_override_ratio > 0.0
                and ego.alive
                and (ego.hp / max(1.0, ego.max_hp)) < self.config.semantic_low_hp_override_ratio
                and TacticalAction(self._last_ego_action)
                in (TacticalAction.RETREAT_TO_SUPPLY, TacticalAction.SWITCH_POSTURE_DEFENSE)
            ):
                align_rew = 0.0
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
                        # HP progression: 400 -> 450 -> 500 -> 600
                        hp_table = {1: 450.0, 2: 500.0, 3: 600.0, 4: 600.0}
                        new_max = hp_table[he.assembly_level]
                        if new_max > he.max_hp:
                            he.hp += new_max - he.max_hp
                            he.max_hp = new_max

                    he.mining_shuttle_timer_s += dt
                    if he.mining_shuttle_timer_s >= 3.5 and he.hp >= 0.80 * he.max_hp:
                        he.mining_shuttle_leg = "pickup"
                        he.mining_shuttle_timer_s = 0.0
                        he.waypoints = []
                        self._plan_waypoints(he, (rx, ry))

            t_unlock = self.compute_heavy_unlock_time(team)
            if he.assembly_level >= 3 or self.match_time_s >= t_unlock:
                he.launcher_unlocked = True
                he.phase = HeroEngineerPhase.MOUNTING_BARREL
                he.mounting_progress_s = 0.0
                he.carrying_energy_unit = False
                he.waypoints = []

        elif he.phase == HeroEngineerPhase.MOUNTING_BARREL:
            if self.config.mounting_barrel_end_s is not None:
                if self.match_time_s >= self.config.mounting_barrel_end_s:
                    he.phase = HeroEngineerPhase.COMBAT
                    if he.max_hp < 600.0:
                        he.hp += 600.0 - he.max_hp
                        he.max_hp = 600.0
            else:
                wx, wy = _semantic_anchor(self.arena, "workbench", team)
                if math.hypot(he.x - wx, he.y - wy) < 2.5:
                    he.mounting_progress_s += dt
                    if he.mounting_progress_s >= self.config.heavy_mount_duration_s:
                        he.phase = HeroEngineerPhase.COMBAT
                        if he.max_hp < 600.0:
                            he.hp += 600.0 - he.max_hp
                            he.max_hp = 600.0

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
                return (speed_m, cool_m, 0.10, 1.0)  # 90% damage reduction
            return (speed_m, cool_m, 0.75 if degraded else 0.50, 1.0)  # 50% (25% degraded)

        # MOVE posture
        cool_m = 1.0 / 3.0
        dmg_m = 1.25  # +25% vulnerability
        if reinforced:
            return (1.35, cool_m, dmg_m, 1.0)
        return (1.05 if degraded else 1.15, cool_m, dmg_m, 1.0)

    def _update_battlefield_control(self, dt: float) -> None:
        """RMUC 2027 V1.0.0 Battlefield Control Positions & Control Score."""
        pos_points = self.__dict__.get("_battlefield_pos_points")
        if pos_points is None:
            lm = _build_arena_landmarks(self.arena)
            pos_points = (
                ("blue_outpost_pos", lm["blue"]["outpost"], lm["blue"]["central_highland"]),
                ("red_outpost_pos", lm["red"]["outpost"], lm["red"]["central_highland"]),
                ("blue_base_pos", lm["blue"]["base"], lm["blue"]["fortress"]),
                ("red_base_pos", lm["red"]["base"], lm["red"]["fortress"]),
            )
            self.__dict__["_battlefield_pos_points"] = pos_points

        alive_robots = [r for r in self.robots.values() if r.alive]
        for pos_name, (p1x, p1y), (p2x, p2y) in pos_points:
            owner = self.position_owner[pos_name]
            attacker = "red" if owner == "blue" else "blue"

            owner_present = False
            attacker_present = False
            for r in alive_robots:
                dx1 = r.x - p1x
                dy1 = r.y - p1y
                if dx1 * dx1 + dy1 * dy1 < 4.84:
                    if r.team == owner:
                        owner_present = True
                    else:
                        attacker_present = True
                    continue
                dx2 = r.x - p2x
                dy2 = r.y - p2y
                if dx2 * dx2 + dy2 * dy2 < 4.84:
                    if r.team == owner:
                        owner_present = True
                    else:
                        attacker_present = True

            if attacker_present and not owner_present:
                self.position_capture_progress_s[pos_name] += dt
                if self.position_capture_progress_s[pos_name] >= self.config.capture_duration_s:
                    self.position_owner[pos_name] = attacker
                    self.position_full_control[pos_name] = False
                    self.position_capture_progress_s[pos_name] = 0.0
            elif not attacker_present:
                self.position_capture_progress_s[pos_name] = max(
                    0.0, self.position_capture_progress_s[pos_name] - dt
                )
            # If both present (contested): progress pauses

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
        cx, cy = _semantic_anchor(self.arena, "central_highland", "blue")
        blue_on_buff = any(
            r.alive and r.team == "blue" and math.hypot(r.x - cx, r.y - cy) < 2.2
            for r in self.robots.values()
        )
        red_on_buff = any(
            r.alive and r.team == "red" and math.hypot(r.x - cx, r.y - cy) < 2.2
            for r in self.robots.values()
        )
        if blue_on_buff and not red_on_buff:
            self.central_buff_owner = 1
        elif red_on_buff and not blue_on_buff:
            self.central_buff_owner = -1

    def apply_base_damage(self, target_team: str, raw_damage: float) -> float:
        """Apply damage to a team's base, respecting Full Outpost Control 100% defense."""
        if self.position_full_control[f"{target_team}_outpost_pos"]:
            return 0.0
        dmg = max(0.0, float(raw_damage))
        if target_team == "blue":
            self.blue_base_hp = max(0.0, self.blue_base_hp - dmg)
        else:
            self.red_base_hp = max(0.0, self.red_base_hp - dmg)
        return dmg

    def _physics_substep(self, dt: float) -> None:
        self.match_time_s += dt
        cad_arena = self.arena if isinstance(self.arena, ArenaMap25D) else None
        ordinary_step_limit = self.config.sentry_step_limit_m

        # 0) Update Heavy Robot lifecycle for both teams
        self._update_heavy_robot_lifecycle("blue", dt)
        self._update_heavy_robot_lifecycle("red", dt)

        # 1) Movement, posture timers, cooling, supply reload/heal
        for rid in self._robot_order:
            r = self.robots[rid]
            r.fire_block_reason = None
            if not r.alive:
                r.vx = 0.0
                r.vy = 0.0
                continue

            speed_mult = 1.0
            cool_mult = 1.0
            if r.role == "sentry":
                r.posture_cooldown_s = max(0.0, r.posture_cooldown_s - dt)
                r.posture_time_s[r.posture] += dt
                if r.reinforced_remaining_s[r.posture] > 0.0:
                    r.reinforced_remaining_s[r.posture] = max(
                        0.0, r.reinforced_remaining_s[r.posture] - dt
                    )
                speed_mult, cool_mult, _, _ = self._sentry_posture_modifiers(r)
            elif (
                r.role == "hero_engineer"
                and r.phase == HeroEngineerPhase.MINING
                and (self.match_time_s - r.last_damaged_time_s) < 1.5
            ):
                # Under enemy fire during mining shuttle: suppressed speed
                speed_mult = 0.70

            # Cooling & fire cooldown
            r.heat = max(0.0, r.heat - r.cooling_per_s * cool_mult * dt)
            r.fire_cooldown_s = max(0.0, r.fire_cooldown_s - dt)

            # Overheat damage
            if r.heat > r.max_heat:
                r.hp = max(0.0, r.hp - 15.0 * dt)
                if r.hp <= 0.0:
                    r.alive = False
                    continue

            x_before, y_before, z_before = r.x, r.y, r.z
            step_limit = self._step_limit(r)
            # Waypoint following (frozen while actively mounting at workbench)
            mounting_frozen = (
                r.role == "hero_engineer"
                and r.phase == HeroEngineerPhase.MOUNTING_BARREL
                and (
                    self.config.mounting_barrel_end_s is not None
                    or math.hypot(
                        r.x - _semantic_anchor(self.arena, "workbench", r.team)[0],
                        r.y - _semantic_anchor(self.arena, "workbench", r.team)[1],
                    )
                    < 2.0
                )
            )
            if mounting_frozen:
                r.vx, r.vy = 0.0, 0.0
            else:
                if r.waypoints:
                    tx, ty = r.waypoints[0]
                    close_to_waypoint = math.hypot(tx - r.x, ty - r.y) < 0.45
                    if close_to_waypoint and len(r.waypoints) > 1 and (
                        step_limit is None
                        or self._movement_clear(r, *r.waypoints[1], step_limit)
                    ):
                        r.waypoints.pop(0)
                        tx, ty = r.waypoints[0]
                else:
                    tx, ty = r.target_xy

                dx, dy = tx - r.x, ty - r.y
                dist = math.hypot(dx, dy)
                # At a tight grid corner, being within the final-goal tolerance
                # does not make the next segment reachable. Finish an intermediate
                # waypoint precisely when the shortcut check above refused it.
                stop_distance = (
                    1e-9 if (step_limit is not None or self.config.fix_non_sentry_navigation) and len(r.waypoints) > 1
                    else 0.005 if step_limit is not None else 0.15
                )
                if dist > stop_distance:
                    ux, uy = dx / dist, dy / dist
                    # Soft anti-overlap separation for non-sentry allies so infantry never pile onto one pixel
                    if self.config.fix_non_sentry_navigation and r.role != "sentry":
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
                    step_dist = min(dist, r.speed_mps * speed_mult * dt)
                    nx = r.x + ux * step_dist
                    ny = r.y + uy * step_dist
                    if self._movement_clear(r, nx, ny, step_limit) and not self.is_in_restricted_zone(
                        r.team, nx, ny
                    ):
                        r.vx = (nx - r.x) / dt
                        r.vy = (ny - r.y) / dt
                        r.x, r.y = nx, ny
                        r.z = _arena_elevation(self.arena, nx, ny)
                    elif self._movement_clear(r, nx, r.y, step_limit) and not self.is_in_restricted_zone(
                        r.team, nx, r.y
                    ):
                        r.vx = (nx - r.x) / dt
                        r.vy = 0.0
                        r.x = nx
                        r.z = _arena_elevation(self.arena, r.x, r.y)
                    elif self._movement_clear(r, r.x, ny, step_limit) and not self.is_in_restricted_zone(
                        r.team, r.x, ny
                    ):
                        r.vx = 0.0
                        r.vy = (ny - r.y) / dt
                        r.y = ny
                        r.z = _arena_elevation(self.arena, r.x, r.y)
                    else:
                        r.vx, r.vy = 0.0, 0.0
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
                # Both ends count so the robot cannot fire on the step that leaves a tunnel.
                in_tunnel = (r.y >= 6.20 or r.y <= -3.00) and cad_arena.is_in_tunnel(r.x, r.y)
                leaving_tunnel = (
                    (r.vx or r.vy)
                    and (y_before >= 6.20 or y_before <= -3.00)
                    and cad_arena.is_in_tunnel(x_before, y_before)
                )
                if in_tunnel or leaving_tunnel:
                    r.fire_block_reason = "tunnel"
                # A continuous ramp can accumulate height within a single substep.
                elif abs(r.z - z_before) > ordinary_step_limit and not cad_arena.can_move(
                    (x_before, y_before), (r.x, r.y), max_step_m=ordinary_step_limit
                ):
                    r.fire_block_reason = "terrain_step"

            if self.is_in_restricted_zone(r.team, r.x, r.y):
                self.restricted_zone_violations += 1

            # Supply zone heal + ammo replenishment (V4: sentry cap + cooldown + anti-camping penalty)
            sx, sy = _semantic_anchor(self.arena, "supply", r.team)
            supply_dist = math.hypot(r.x - sx, r.y - sy)
            if r.role == "sentry":
                if supply_dist < 2.2:
                    heal_rate = 0.10 * r.max_hp  # RMUC 2027: 10% Max HP/s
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
                    if r.ammo < r.max_ammo:
                        r.ammo = min(r.max_ammo, r.ammo + max(1, int(40 * dt)))

                    if rid == "blue_sentry":
                        hp_ratio = r.hp / max(1.0, r.max_hp)
                        on_cooldown = (self.match_time_s + 1e-9) < r.supply_cooldown_until_s
                        if hp_ratio > 0.80 or (on_cooldown and hp_ratio > 0.50):
                            self._step_supply_camp_penalty += (
                                self.config.supply_camp_penalty_per_s * dt
                            )
            elif supply_dist < 2.0:
                heal_rate = 0.10 * r.max_hp  # RMUC 2027: 10% Max HP/s
                r.hp = min(r.max_hp, r.hp + heal_rate * dt)
                if r.ammo < r.max_ammo:
                    r.ammo = min(r.max_ammo, r.ammo + max(1, int(40 * dt)))

        # 2) Combat / firing using per-robot independent RNG streams
        for rid in self._robot_order:
            shooter = self.robots[rid]
            if shooter.role == "sentry" and shooter.locked_target_id is not None:
                locked = self.robots.get(shooter.locked_target_id)
                if locked is None or not self._valid_combat_target(shooter, locked):
                    shooter.locked_target_id = None
            if not shooter.alive or shooter.fire_block_reason is not None:
                continue
            if shooter.role == "hero_engineer" and shooter.phase != HeroEngineerPhase.COMBAT:
                continue
            if shooter.fire_cooldown_s > 0.0 or shooter.ammo <= 0:
                continue

            shot_heat_mult = 1.0
            if shooter.role == "sentry":
                _, _, _, shot_heat_mult = self._sentry_posture_modifiers(shooter)
            shot_heat = shooter.heat_per_shot * shot_heat_mult
            if shooter.heat + shot_heat > shooter.max_heat * 1.1:
                continue

            target = self._select_combat_target(shooter)
            prefer_outpost = (
                self.config.enable_outpost_attack
                and self.config.enable_semantic_queue
                and shooter.role == "sentry"
                and (self.current_semantic_context.get(shooter.team) or {}).get("priority") == "outpost"
                and self.can_attack_enemy_outpost(shooter)
            )
            if target is None or prefer_outpost:
                if self.config.enable_outpost_attack and self.can_attack_enemy_outpost(shooter):
                    rng = self._robot_rngs[rid]
                    enemy_team = "red" if shooter.team == "blue" else "blue"
                    hit_prob = self._outpost_hit_probability(shooter)
                    shooter.ammo -= 1
                    shooter.heat += shot_heat
                    shooter.fire_cooldown_s = shooter.fire_interval_s / max(0.1, self.config.outpost_fire_rate_mult)
                    if rng.random() < hit_prob:
                        dmg = shooter.damage_per_shot
                        if self.rune_buff_remaining_s.get(enemy_team, 0.0) > 0.0:
                            dmg *= max(0.0, 1.0 - self.config.small_rune_defense_buff)
                        self.apply_outpost_damage(enemy_team, dmg)
                continue

            rng = self._robot_rngs[rid]
            dist = math.hypot(target.x - shooter.x, target.y - shooter.y)
            hit_prob = self._hit_probability(
                dist,
                elevated=shooter.z > target.z + 0.2,
                shooter=shooter,
                target=target,
            )

            shooter.ammo -= 1
            shooter.heat += shot_heat
            shooter.fire_cooldown_s = shooter.fire_interval_s

            if rng.random() < hit_prob:
                dmg = shooter.damage_per_shot
                # Target defense / vulnerability modifiers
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

                target.hp = max(0.0, target.hp - dmg)
                target.last_damaged_time_s = self.match_time_s
                if target.hp <= 0.0:
                    target.alive = False
                    target.locked_target_id = None
                    # Later shooters may kill a target after a sentry's turn.
                    # Clear stale locks in this same physics step, even at terminal.
                    for robot in self.robots.values():
                        if robot.locked_target_id == target.robot_id:
                            robot.locked_target_id = None

        # 3) Battlefield Control, Central Buff & Opening Small Power Rune
        self._update_opening_rune(dt)
        self._update_battlefield_control(dt)

    def _opening_rune_point(self, team: str) -> Tuple[float, float]:
        """Point below central highland where infantry channels the opening small rune."""
        cache = self.__dict__.get("_opening_rune_points")
        if cache is None:
            ch_b = _semantic_anchor(self.arena, "central_highland", "blue")
            ch_r = _semantic_anchor(self.arena, "central_highland", "red")
            if isinstance(self.arena, ArenaMap25D):
                cache = {
                    "blue": _snap_to_navigable(self.arena, ch_b[0] + 3.2, ch_b[1]),
                    "red": _snap_to_navigable(self.arena, ch_r[0] - 3.2, ch_r[1]),
                }
            else:
                cache = {
                    "blue": _snap_to_navigable(self.arena, ch_b[0] - 2.0, ch_b[1]),
                    "red": _snap_to_navigable(self.arena, ch_r[0] + 2.0, ch_r[1]),
                }
            self.__dict__["_opening_rune_points"] = cache
        return cache[team]

    def _update_opening_rune(self, dt: float) -> None:
        """Update opening small power rune channeling (5s within 20s) and 45s 25% defense buff."""
        for team in ("blue", "red"):
            if self.rune_buff_remaining_s[team] > 0.0:
                self.rune_buff_remaining_s[team] = max(0.0, self.rune_buff_remaining_s[team] - dt)
            if (
                not self.team_opening_rune_enabled[team]
                or self.rune_activated[team]
                or self.match_time_s > self.config.opening_rune_window_s
            ):
                continue
            std2 = self.robots.get(f"{team}_standard_2")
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

    def _infantry_tactical_target(self, team: str, *, slot: int) -> Tuple[float, float]:
        """Deconflicted lane targets for Infantry 1 and 2 (prevents center-pixel pileup)."""
        if not self.config.fix_non_sentry_navigation:
            return _semantic_anchor(self.arena, "central_highland", team)
        enemy_team = "red" if team == "blue" else "blue"
        enemy_outpost_hp = self.red_outpost_hp if team == "blue" else self.blue_outpost_hp
        # Slot 1 pushes into legal outpost attack ring (3.4m away, satisfying [d_min, 5.5m]) while enemy outpost stands
        if slot == 1 and self.config.enable_outpost_attack and enemy_outpost_hp > 0.0:
            ox, oy = _semantic_anchor(self.arena, "outpost", enemy_team)
            sign = 1.0 if team == "blue" else -1.0
            cand = _snap_to_navigable(self.arena, ox + sign * 3.2, oy + (0.4 if team == "blue" else -0.4))
            if not self.is_in_restricted_zone(team, *cand):
                return cand
        # Distinct safe flanks around central highland (away from central rune obstacle & restricted zones)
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

    def outpost_min_range_m(self, shooter_z: float) -> float:
        """Minimum horizontal range to hit enemy outpost armor within max pitch angle (default 36 deg)."""
        dz = max(0.0, self.config.outpost_armor_height_m - (shooter_z + self.config.sensor_height_m))
        tan_pitch = math.tan(math.radians(max(1.0, min(85.0, self.config.outpost_max_pitch_deg))))
        return dz / tan_pitch

    def can_attack_enemy_outpost(self, shooter: RobotState) -> bool:
        """Check if `shooter` can legally hit enemy outpost (alive, d_min(36 deg) <= dist <= 5.5m, 3D LOS)."""
        if not shooter.alive:
            return False
        enemy_team = "red" if shooter.team == "blue" else "blue"
        enemy_hp = self.red_outpost_hp if shooter.team == "blue" else self.blue_outpost_hp
        if enemy_hp <= 0.0:
            return False
        ox, oy = _semantic_anchor(self.arena, "outpost", enemy_team)
        dist = math.hypot(ox - shooter.x, oy - shooter.y)
        d_min = self.outpost_min_range_m(shooter.z)
        if dist < d_min or dist > self.config.outpost_max_range_m:
            return False
        sh = self.config.sensor_height_m
        return _arena_has_los(
            self.arena,
            shooter.x,
            shooter.y,
            shooter.z + sh,
            ox,
            oy,
            self.config.outpost_armor_height_m,
        )

    def apply_outpost_damage(self, target_team: str, raw_damage: float) -> float:
        """Apply damage to a team's outpost; destroying it clears Full Outpost Control."""
        dmg = max(0.0, float(raw_damage))
        if target_team == "blue":
            applied = min(self.blue_outpost_hp, dmg)
            self.blue_outpost_hp = max(0.0, self.blue_outpost_hp - applied)
            if self.blue_outpost_hp <= 0.0:
                self.position_full_control["blue_outpost_pos"] = False
            return applied
        applied = min(self.red_outpost_hp, dmg)
        self.red_outpost_hp = max(0.0, self.red_outpost_hp - applied)
        if self.red_outpost_hp <= 0.0:
            self.position_full_control["red_outpost_pos"] = False
        return applied

    def _outpost_hit_probability(self, shooter: RobotState) -> float:
        """All roles hit rotating outpost at 85% base rate (with shooter motion penalty if moving)."""
        prob = float(self.config.outpost_hit_prob) * self._episode_hit_prob_mult
        if self.config.use_v8_dynamic_hit_model:
            if math.hypot(shooter.vx, shooter.vy) > 0.25:
                prob *= self.config.hit_shooter_moving_mult
            if shooter.irregular_motion_score > 0.0:
                prob *= max(0.1, 1.0 - self.config.hit_irregular_penalty_max * 0.6 * min(1.0, shooter.irregular_motion_score))
        return float(min(0.95, max(0.05, prob)))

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

        return float(min(0.95, max(0.02, prob)))

    def _has_robot_los(self, a: RobotState, b: RobotState) -> bool:
        sh = self.config.sensor_height_m
        return _arena_has_los(self.arena, a.x, a.y, a.z + sh, b.x, b.y, b.z + sh)

    def _combat_range(self, shooter: RobotState) -> float:
        return (self.config.sentry_target_range_m if shooter.role == "sentry"
                else self.config.engagement_range_m)

    def _valid_combat_target(self, shooter: RobotState, target: RobotState) -> bool:
        return (
            shooter.alive
            and target.alive
            and target.team != shooter.team
            and math.hypot(target.x - shooter.x, target.y - shooter.y)
            <= self._combat_range(shooter)
            and self._has_robot_los(shooter, target)
        )

    def _select_combat_target(self, shooter: RobotState) -> Optional[RobotState]:
        """Select at a fire-ready physics step; sentry acquisition retries at <=25 Hz.

        A sentry keeps a valid lock without rerolling or switching to a closer
        enemy. An invalid lock is cleared before a single acquisition attempt.
        The 90% setting concerns acquisition, not bullet hit probability.
        """
        if shooter.role == "sentry":
            locked = self.robots.get(shooter.locked_target_id)
            if locked is not None and self._valid_combat_target(shooter, locked):
                return locked
            shooter.locked_target_id = None
        best: Optional[RobotState] = None
        best_dist = self._combat_range(shooter)
        for rid in self._robot_order:
            other = self.robots[rid]
            if not other.alive or other.team == shooter.team or not shooter.alive:
                continue
            dist = math.hypot(other.x - shooter.x, other.y - shooter.y)
            if dist <= best_dist and self._has_robot_los(shooter, other):
                best_dist = dist
                best = other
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

        for rid in unit_order:
            r = self.robots[rid]
            visible = 1.0 if (r.alive and self._has_robot_los(ego, r)) else 0.0
            phase_oh = [
                1.0 if r.phase == HeroEngineerPhase.MINING else 0.0,
                1.0 if r.phase == HeroEngineerPhase.MOUNTING_BARREL else 0.0,
                1.0 if r.phase == HeroEngineerPhase.COMBAT else 0.0,
            ]
            feats.extend(
                [
                    1.0 if r.alive else 0.0,
                    sign * (r.x - ego.x) / w,
                    sign * (r.y - ego.y) / h,
                    (r.z - ego.z) / 2.0,
                    r.hp / r.max_hp,
                    r.heat / r.max_heat,
                    r.ammo / max(1, r.max_ammo),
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
        if self.config.enable_semantic_queue:
            director = self.semantic_directors.get(team)
            next_ctx = director.queue.next_context() if director is not None else None
            sem_vec = encode_semantic_pair(self.current_semantic_context.get(team), next_ctx)
            return np.concatenate([arr, sem_vec])
        return arr

    def _build_observation(self) -> np.ndarray:
        """Build 99-dim relative/semantic observation vector from blue_sentry's perspective."""
        return self._build_observation_for_team("blue")

    def get_enemy_observation(self) -> np.ndarray:
        """Build mirrored 99-dim observation vector from red_sentry's perspective."""
        return self._build_observation_for_team("red")
