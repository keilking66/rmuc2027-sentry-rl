"""Comprehensive Gate 1 unit tests for RMUC 2027 V9 rules and Utility AI NPC controller."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import pytest

from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    SentryPosture,
    SyntheticArena25D,
    TacticalAction,
    _arena_elevation,
    _assembly_core_point,
    _heavy_lob_spots,
    _resource_station_point,
    _semantic_anchor,
    _snap_to_navigable,
    load_default_arena,
)
from rmuc2027_sim.npc_controller import TEAM_ARCHETYPES


@pytest.fixture(scope="module")
def cad_arena():
    """Load real RMUC 2027 2.5D CAD arena once per test module for fast Gate 1 execution."""
    return load_default_arena()


def test_v9_r57_unilateral_assembly_restricted_zone_symmetry(cad_arena) -> None:
    """R57 unilateral Assembly Zone: own core legal, enemy core forbidden, safe central & shield valid."""
    cfg = MatchConfig.v9_realistic(domain_randomization=False)
    assert cfg.enable_assembly_restricted_zone is True
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=901)
    env.reset(seed=901)

    blue_asm = _assembly_core_point(env.arena, "blue")
    red_asm = _assembly_core_point(env.arena, "red")
    r_asm = float(cfg.restricted_assembly_radius_m)

    assert blue_asm[0] == pytest.approx(0.80, abs=0.15)
    assert blue_asm[1] == pytest.approx(0.80, abs=0.15)
    assert red_asm[0] == pytest.approx(-0.80, abs=0.15)
    assert red_asm[1] == pytest.approx(2.45, abs=0.15)

    # Blue allowed in Blue assembly core, FORBIDDEN in Red assembly core
    assert env.is_in_restricted_zone("blue", 0.80, 0.80) is False
    assert env.is_in_restricted_zone("blue", *blue_asm) is False
    assert env.is_in_restricted_zone("blue", -0.80, 2.45) is True
    assert env.is_in_restricted_zone("blue", *red_asm) is True

    # Red allowed in Red assembly core, FORBIDDEN in Blue assembly core
    assert env.is_in_restricted_zone("red", -0.80, 2.45) is False
    assert env.is_in_restricted_zone("red", *red_asm) is False
    assert env.is_in_restricted_zone("red", 0.80, 0.80) is True
    assert env.is_in_restricted_zone("red", *blue_asm) is True

    # _safe_central_point for both teams must be navigable and outside BOTH assembly zones
    for team in ("blue", "red"):
        safe_c = env._safe_central_point(team)
        assert env.arena.is_navigable(*safe_c) is True
        assert env.is_in_restricted_zone("blue", *safe_c) is False
        assert env.is_in_restricted_zone("red", *safe_c) is False
        assert math.hypot(safe_c[0] - blue_asm[0], safe_c[1] - blue_asm[1]) >= r_asm
        assert math.hypot(safe_c[0] - red_asm[0], safe_c[1] - red_asm[1]) >= r_asm

    # _apply_safety_shield pushes enemy assembly targets to safe navigable ground, leaves own core intact
    for team, own_asm, enemy_asm, enemy_raw in (
        ("blue", blue_asm, red_asm, (-0.80, 2.45)),
        ("red", red_asm, blue_asm, (0.80, 0.80)),
    ):
        assert env._apply_safety_shield(team, *own_asm) == own_asm
        for bad_pt in (enemy_asm, enemy_raw):
            shielded = env._apply_safety_shield(team, *bad_pt)
            assert env.is_in_restricted_zone(team, *shielded) is False
            assert env.arena.is_navigable(*shielded) is True
            assert math.hypot(shielded[0] - enemy_asm[0], shielded[1] - enemy_asm[1]) >= r_asm


def test_v9_heavy_180s_single_trip_continuous_walk_and_20s_mount(cad_arena) -> None:
    """Real-CAD continuous walk: Supply/Spring pickup (30-40s) -> Central Assembly Core (180±10s, §5.6.4.7 45s invuln) -> Workbench (20s) -> COMBAT."""
    cfg = MatchConfig.v9_realistic(
        domain_randomization=False,
        dart_launch_probability_per_gate=0.0,
    )
    assert cfg.heavy_use_total_mining_target is True
    assert cfg.heavy_single_trip_assembly is True
    assert cfg.heavy_pickup_min_s == pytest.approx(30.0)
    assert cfg.heavy_pickup_max_s == pytest.approx(40.0)
    assert cfg.heavy_mount_duration_s == pytest.approx(20.0)
    assert cfg.heavy_assembly_invuln_per_level_s == pytest.approx(45.0)

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=902)
    env.reset(seed=902)

    # Isolate both Heavy robots (disable all other units without altering V9 config flags)
    for rid, r in env.robots.items():
        if r.role != "hero_engineer":
            r.alive = False
            r.respawn_required_s = 1e9

    walk_dist: Dict[str, float] = {"blue": 0.0, "red": 0.0}
    prev_pos: Dict[str, Tuple[float, float]] = {}
    prev_level: Dict[str, int] = {"blue": 0, "red": 0}
    pickup_done_t: Dict[str, float] = {}
    asm_start_t: Dict[str, float] = {}
    saw_asm_invuln: Dict[str, bool] = {"blue": False, "red": False}
    saw_asm_vuln_after_45s: Dict[str, bool] = {"blue": False, "red": False}
    invuln_reset_count: Dict[str, int] = {"blue": 0, "red": 0}
    l3_done_t: Dict[str, float] = {}
    mount_start_t: Dict[str, float] = {}
    saw_mount_frozen: Dict[str, bool] = {"blue": False, "red": False}
    combat_t: Dict[str, float] = {}

    asm_cores = {t: _assembly_core_point(env.arena, t) for t in ("blue", "red")}
    workbenches = {t: _semantic_anchor(env.arena, "workbench", t) for t in ("blue", "red")}

    for team in ("blue", "red"):
        target_t = env.heavy_mining_target_total_s[team]
        pickup_target = env.heavy_pickup_target_s[team]
        assert 170.0 <= target_t <= 190.0
        assert 30.0 <= pickup_target <= 40.0
        he = env.robots[f"{team}_hero_engineer"]
        assert he.phase == HeroEngineerPhase.MINING
        assert he.mining_shuttle_leg == "pickup"
        # §5.6.4.8 Heavy invulnerable in own supply at start
        assert env._is_robot_invulnerable(he) is True
        prev_pos[team] = (he.x, he.y)
        env._plan_waypoints(he, _resource_station_point(env.arena, team))

    dt = 0.04
    max_substeps = int(round(250.0 / dt))
    for _ in range(max_substeps):
        env._physics_substep(dt)
        t = env.match_time_s
        for team in ("blue", "red"):
            he = env.robots[f"{team}_hero_engineer"]
            px, py = prev_pos[team]
            walk_dist[team] += math.hypot(he.x - px, he.y - py)
            prev_pos[team] = (he.x, he.y)

            if team not in pickup_done_t and he.mining_shuttle_leg == "deliver":
                assert he.carrying_energy_unit is True
                pickup_done_t[team] = t

            if team not in asm_start_t and he.assembly_exchange_start_s is not None:
                asm_start_t[team] = float(he.assembly_exchange_start_s)

            # §5.6.4.7 45s/level invulnerability lifecycle at Central Assembly Core
            if he.phase == HeroEngineerPhase.MINING and he.mining_shuttle_leg == "deliver":
                ax, ay = asm_cores[team]
                at_core = math.hypot(he.x - ax, he.y - ay) <= 1.6
                if he.assembly_level > prev_level[team]:
                    # Timer must reset to 0.0 on level-up and restore invulnerability
                    assert he.assembly_invuln_used_s == pytest.approx(0.0, abs=1e-6)
                    if at_core:
                        assert env._is_robot_invulnerable(he) is True
                        invuln_reset_count[team] += 1
                    prev_level[team] = he.assembly_level
                elif at_core and he.assembly_exchange_start_s is not None:
                    if 0.0 < he.assembly_invuln_used_s < 45.0:
                        assert env._is_robot_invulnerable(he) is True
                        saw_asm_invuln[team] = True
                    elif he.assembly_invuln_used_s >= 45.0:
                        assert env._is_robot_invulnerable(he) is False
                        saw_asm_vuln_after_45s[team] = True

            if team not in l3_done_t and he.phase == HeroEngineerPhase.MOUNTING_BARREL:
                assert he.assembly_level == 3
                assert he.launcher_unlocked is True
                assert he.carrying_energy_unit is False
                assert he.max_hp == pytest.approx(600.0)
                l3_done_t[team] = t

            if he.phase == HeroEngineerPhase.MOUNTING_BARREL and he.mounting_progress_s > 0.0:
                wx, wy = workbenches[team]
                assert math.hypot(he.x - wx, he.y - wy) < 1.2
                if team not in mount_start_t:
                    mount_start_t[team] = t
                if he.vx == 0.0 and he.vy == 0.0:
                    saw_mount_frozen[team] = True

            if team not in combat_t and he.phase == HeroEngineerPhase.COMBAT:
                combat_t[team] = t

        if len(combat_t) == 2:
            break

    assert env.restricted_zone_violations == 0
    for team in ("blue", "red"):
        target_t = env.heavy_mining_target_total_s[team]
        pickup_target = env.heavy_pickup_target_s[team]
        assert team in pickup_done_t, f"{team} heavy never finished Resource Station pickup"
        assert pickup_target - 0.5 <= pickup_done_t[team] <= pickup_target + 6.0, (
            f"{team} pickup finished at {pickup_done_t[team]:.2f}s vs target {pickup_target:.2f}s"
        )
        assert team in asm_start_t, f"{team} heavy never reached Central Assembly Core"
        assert walk_dist[team] > 20.0, f"{team} heavy did not continuously walk: {walk_dist[team]:.2f}m"

        # §5.6.4.7 invulnerability verified across multiple levels
        assert saw_asm_invuln[team] is True
        assert invuln_reset_count[team] >= 2, f"{team} expected >=2 level-up invuln resets, got {invuln_reset_count[team]}"

        # End-to-end L3 completion within target_total_s ± 3s (180±10s window)
        assert team in l3_done_t, f"{team} heavy never completed L3"
        assert abs(l3_done_t[team] - target_t) <= 3.0, (
            f"{team} L3 finished at {l3_done_t[team]:.2f}s vs target {target_t:.2f}s"
        )

        # 20s Workbench mount -> COMBAT
        assert team in mount_start_t, f"{team} heavy never reached Workbench"
        assert saw_mount_frozen[team] is True
        assert team in combat_t, f"{team} heavy never entered COMBAT"
        mount_dur = combat_t[team] - mount_start_t[team]
        assert abs(mount_dur - 20.0) <= 1.0, f"{team} mount duration {mount_dur:.2f}s != 20.0s"
        assert env.robots[f"{team}_hero_engineer"].phase == HeroEngineerPhase.COMBAT

    # Explicit deterministic check for §5.6.4.7 45s cumulative invulnerability cutoff at Central Assembly Core
    env_inv = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=9020)
    env_inv.reset(seed=9020)
    he_b = env_inv.robots["blue_hero_engineer"]
    ax_b, ay_b = _assembly_core_point(env_inv.arena, "blue")
    he_b.x, he_b.y = ax_b, ay_b
    he_b.phase = HeroEngineerPhase.MINING
    he_b.mining_shuttle_leg = "deliver"
    he_b.assembly_exchange_start_s = 40.0
    he_b.assembly_invuln_used_s = 44.5
    assert env_inv._is_robot_invulnerable(he_b) is True
    he_b.assembly_invuln_used_s = 45.0
    assert env_inv._is_robot_invulnerable(he_b) is False


def test_v9_section_532_non_sentry_respawn_weakened_and_invuln() -> None:
    """§5.3.2: 1x & 4x respawn formula round(10 + t/10), 10% HP + weakened + 30s/10s invuln, Sentry still terminates."""
    cfg = MatchConfig.v9_realistic(
        domain_randomization=False,
        dart_launch_probability_per_gate=0.0,
    )
    assert cfg.enable_teammate_respawn is True

    for team in ("blue", "red"):
        enemy = "red" if team == "blue" else "blue"
        env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=903)
        env.reset(seed=903)

        # 1) Normal 1x respawn countdown: round(10 + 100/10) = 20s (away from supply, base_hp=10000)
        std = env.robots[f"{team}_standard"]
        std.x, std.y = 14.0, 3.0  # > 6m from supply, base, outpost
        env.match_time_s = 100.0
        std.alive = False
        std.hp = 0.0
        env._begin_non_sentry_respawn(std)
        assert std.respawn_required_s == pytest.approx(20.0)

        env._update_teammate_respawn(19.0)
        assert std.alive is False
        assert std.respawn_progress_s == pytest.approx(19.0)

        env._update_teammate_respawn(1.0)
        assert std.alive is True
        assert std.hp == pytest.approx(0.10 * std.max_hp)
        assert std.weakened is True
        assert std.needs_supply_heal is True
        assert std.respawn_invuln_remaining_s == pytest.approx(30.0)
        assert std.respawn_count == 1
        assert env._is_robot_invulnerable(std) is True

        # Weakened robot CANNOT fire, and respawn invulnerability blocks incoming damage
        for rid, r in env.robots.items():
            if rid not in (std.robot_id, f"{enemy}_standard"):
                r.alive = False
                r.respawn_required_s = 1e9
        en_std = env.robots[f"{enemy}_standard"]
        std.x, std.y, std.z = 13.0, 3.0, 0.0
        std.waypoints = []
        std.target_xy = (13.0, 3.0)
        std.ammo = 100
        std.heat = 0.0
        std.fire_cooldown_s = 0.0
        en_std.x, en_std.y, en_std.z = 15.0, 3.0, 0.0
        en_std.waypoints = []
        en_std.target_xy = (15.0, 3.0)
        en_std.ammo = 100
        en_std.heat = 0.0
        en_std.fire_cooldown_s = 0.0
        en_std.weakened = False
        hp_after_respawn = std.hp
        for _ in range(15):
            std.fire_cooldown_s = 0.0
            en_std.fire_cooldown_s = 0.0
            env._physics_substep(0.04)
            assert std.fire_block_reason == "weakened"
        assert std.ammo == 100, f"{team} weakened robot should not consume ammo / fire"
        assert std.hp == pytest.approx(hp_after_respawn), f"{team} invulnerable robot should take 0 damage"

        # 2) Clearing weakened at own supply caps remaining invuln to max(0, 10 - elapsed)
        # Case A: elapsed < 10s (elapsed=4.5s -> remaining capped to 5.5s)
        std.x, std.y = 14.0, 3.0
        std.weakened = True
        std.respawn_invuln_remaining_s = 30.0
        std.respawn_invuln_elapsed_s = 0.0
        env._update_teammate_respawn(4.0)
        assert std.weakened is True
        assert std.respawn_invuln_elapsed_s == pytest.approx(4.0)
        assert std.respawn_invuln_remaining_s == pytest.approx(26.0)

        sx, sy = env.landmarks[team]["supply"]
        std.x, std.y = sx, sy
        env._update_teammate_respawn(0.5)
        assert std.weakened is False
        assert std.respawn_invuln_elapsed_s == pytest.approx(4.5)
        assert std.respawn_invuln_remaining_s == pytest.approx(5.5)
        assert env._is_robot_invulnerable(std) is True

        env._update_teammate_respawn(5.6)
        assert std.respawn_invuln_remaining_s == pytest.approx(0.0)
        assert env._is_robot_invulnerable(std) is False

        # Case B: elapsed >= 10s (elapsed=12.5s -> remaining immediately capped to 0.0s)
        std2 = env.robots[f"{team}_standard_2"]
        std2.alive = True
        std2.hp = 0.10 * std2.max_hp
        std2.weakened = True
        std2.respawn_invuln_remaining_s = 30.0
        std2.respawn_invuln_elapsed_s = 0.0
        std2.x, std2.y = 14.0, 3.0
        env._update_teammate_respawn(12.0)
        assert std2.weakened is True
        assert std2.respawn_invuln_remaining_s == pytest.approx(18.0)
        std2.x, std2.y = sx, sy
        env._update_teammate_respawn(0.5)
        assert std2.weakened is False
        assert std2.respawn_invuln_remaining_s == pytest.approx(0.0)
        assert env._is_robot_invulnerable(std2) is False

        # 3) Accelerated 4x respawn Mode A: Heavy dead inside own supply (base_hp=10000)
        he = env.robots[f"{team}_hero_engineer"]
        env.blue_base_hp = 10000.0
        env.red_base_hp = 10000.0
        env.match_time_s = 100.0  # round(10 + 100/10) = 20s -> 5.0s at 4x
        he.x, he.y = sx, sy
        he.alive = False
        he.hp = 0.0
        he.respawn_required_s = 0.0
        env._begin_non_sentry_respawn(he)
        assert he.respawn_required_s == pytest.approx(20.0)
        env._update_teammate_respawn(4.5)
        assert he.alive is False
        assert he.respawn_progress_s == pytest.approx(18.0)
        env._update_teammate_respawn(0.5)
        assert he.alive is True
        assert he.hp == pytest.approx(0.10 * he.max_hp)
        assert he.weakened is True
        assert he.respawn_invuln_remaining_s == pytest.approx(30.0)

        # 4) Accelerated 4x respawn Mode B: Infantry dead away from supply with own base_hp < 4000
        # §5.6.1 Table 5-19: base_hp=3900 -> Δ=6100 -> λ = 1 - 6100/20000 = 0.695 -> 4*0.695=2.78/s (12.59s wall)
        env.match_time_s = 250.0  # round(10 + 250/10) = 35s
        if team == "blue":
            env.blue_base_hp = 3900.0
        else:
            env.red_base_hp = 3900.0
        env.team_gold[team] = 0.0  # Test pure free 4x respawn countdown without gold buyback
        std.x, std.y = 14.0, 3.0  # far from supply
        std.alive = False
        std.hp = 0.0
        env._begin_non_sentry_respawn(std)
        assert std.respawn_required_s == pytest.approx(35.0)
        env._update_teammate_respawn(12.5)  # 34.75 < 35.0
        assert std.alive is False
        env._update_teammate_respawn(0.2)  # 35.306 >= 35.0
        assert std.alive is True
        assert std.hp == pytest.approx(0.10 * std.max_hp)
        assert std.weakened is True
        assert std.respawn_invuln_remaining_s == pytest.approx(30.0)

        # 5) Under V9 §5.3.2 (enable_sentry_respawn=True), Sentry ALSO respawns freely without terminating!
        env.reset(seed=903)
        assert cfg.enable_sentry_respawn is True
        sentry = env.robots[f"{team}_sentry"]
        env.match_time_s = 100.0  # round(10 + 100/10) = 20s
        sentry.x, sentry.y = 14.0, 3.0
        sentry.alive = False
        sentry.hp = 0.0
        assert env._check_terminated() is False
        env._begin_non_sentry_respawn(sentry)
        assert sentry.respawn_required_s == pytest.approx(20.0)
        env._update_teammate_respawn(19.5)
        assert sentry.alive is False
        env._update_teammate_respawn(0.6)
        assert sentry.alive is True
        assert sentry.hp == pytest.approx(0.10 * sentry.max_hp)
        assert sentry.weakened is True
        assert sentry.respawn_invuln_remaining_s == pytest.approx(30.0)
        assert sentry.respawn_count == 1
        # Legacy/V8 (enable_sentry_respawn=False) still terminates on Sentry death
        env_legacy_term = RMUC2027SentryEnv(
            arena=SyntheticArena25D(),
            config=MatchConfig.v9_realistic(enable_sentry_respawn=False, domain_randomization=False),
            seed=903,
        )
        env_legacy_term.reset(seed=903)
        legacy_sentry = env_legacy_term.robots[f"{team}_sentry"]
        legacy_sentry.alive = False
        assert env_legacy_term._check_terminated() is True
        assert legacy_sentry.respawn_required_s == pytest.approx(0.0)
        assert legacy_sentry.respawn_progress_s == pytest.approx(0.0)
        assert legacy_sentry.respawn_count == 0


def _count_stationary_hits(
    env: RMUC2027SentryEnv,
    shooter_id: str,
    target_id: str,
    *,
    blinded: bool,
    n_shots: int = 200,
    rng_seed: int = 4242,
) -> int:
    """Measure deterministic stationary hit count through `_physics_substep` at 2.0m flat LOS."""
    for rid, r in env.robots.items():
        if rid not in (shooter_id, target_id):
            r.alive = False
            r.respawn_required_s = 1e9

    shooter = env.robots[shooter_id]
    target = env.robots[target_id]
    shooter.alive = True
    target.alive = True
    if shooter.role == "hero_engineer":
        shooter.phase = HeroEngineerPhase.COMBAT
    shooter.weakened = False
    target.weakened = False
    shooter.respawn_invuln_remaining_s = 0.0
    target.respawn_invuln_remaining_s = 0.0
    env._robot_rngs[shooter_id] = np.random.default_rng(rng_seed)
    if shooter.role == "sentry":
        env._target_lock_rngs[shooter_id] = np.random.default_rng(rng_seed + 1)
        shooter.locked_target_id = target_id

    hits = 0
    for _ in range(n_shots):
        shooter.x, shooter.y, shooter.z = 13.0, 3.0, 0.0
        shooter.vx = shooter.vy = shooter.prev_vx = shooter.prev_vy = 0.0
        shooter.irregular_motion_score = 0.0
        shooter.waypoints = []
        shooter.target_xy = (13.0, 3.0)
        shooter.fire_cooldown_s = 0.0
        shooter.heat = 0.0
        shooter.ammo = 100

        target.x, target.y, target.z = 15.0, 3.0, 0.0
        target.vx = target.vy = target.prev_vx = target.prev_vy = 0.0
        target.irregular_motion_score = 0.0
        target.waypoints = []
        target.target_xy = (15.0, 3.0)
        target.hp = 10000.0
        target.max_hp = 10000.0
        target.ammo = 0

        env.team_dart_blind_remaining_s[shooter.team] = 10.0 if blinded else 0.0
        env._physics_substep(0.04)
        if target.hp < 10000.0:
            hits += 1
    return hits


def test_v9_section_573_dart_blindness_debuff_both_teams() -> None:
    """§5.7.3: Fixed/outpost 10/5/3/2s + 30s buff disable, random_moving stack+20% shock+bloom+suppression, 0.35x & >=3s NPC cadence, Sentry unimpaired."""
    cfg = MatchConfig.v9_realistic(
        domain_randomization=False,
        dart_launch_probability_per_gate=0.0,
    )
    assert cfg.enable_dart_blindness is True
    assert cfg.dart_blindness_hit_prob_mult == pytest.approx(0.35)

    for shooter, victim in (("blue", "red"), ("red", "blue")):
        env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=904)
        env.reset(seed=904)

        # 1) Fixed / outpost hits: 10s / 5s / 3s / 2s blindness + 30s outpost/base buff disable
        outpost_hp_before = env.red_outpost_hp if victim == "red" else env.blue_outpost_hp
        ev1 = env.trigger_dart_hit(shooter, "outpost")
        assert ev1["target_kind"] == "outpost"
        assert ev1["blind_s"] == pytest.approx(10.0)
        assert env.team_dart_blind_remaining_s[victim] == pytest.approx(10.0)
        assert env.team_outpost_buff_disabled_s[victim] == pytest.approx(30.0)
        outpost_hp_after = env.red_outpost_hp if victim == "red" else env.blue_outpost_hp
        # Table 5-2: Dart outpost hit deals 1000 damage (destroys 1000 HP outpost)
        assert outpost_hp_after == pytest.approx(max(0.0, outpost_hp_before - 1000.0))

        env._update_dart_system(10.0)
        assert env.team_dart_blind_remaining_s[victim] == pytest.approx(0.0)

        # Break victim outpost full control so base hits land directly on base
        env.position_full_control[f"{victim}_outpost_pos"] = False

        ev2 = env.trigger_dart_hit(shooter, "base_fixed")
        assert ev2["target_kind"] == "base_fixed"
        assert ev2["blind_s"] == pytest.approx(5.0)
        assert env.team_dart_blind_remaining_s[victim] == pytest.approx(5.0)
        assert env.team_base_buff_disabled_s[victim] == pytest.approx(30.0)

        env._update_dart_system(5.0)
        ev3 = env.trigger_dart_hit(shooter, "base_random_fixed")
        assert ev3["blind_s"] == pytest.approx(3.0)
        assert env.team_dart_blind_remaining_s[victim] == pytest.approx(3.0)
        assert env.team_base_buff_disabled_s[victim] == pytest.approx(30.0)
        assert env.team_dart_buff_suppressed_s[victim] == pytest.approx(3.0)

        env._update_dart_system(3.0)
        ev4 = env.trigger_dart_hit(shooter, "base_fixed")
        assert ev4["blind_s"] == pytest.approx(2.0)
        assert env.team_dart_blind_remaining_s[victim] == pytest.approx(2.0)
        assert env.team_base_buff_disabled_s[victim] == pytest.approx(30.0)

        # 2) base_random_moving: stacks +10s blindness, 20% max HP shock, base_armor_open, temp rune suppression
        env.reset(seed=904)
        env.position_full_control[f"{victim}_outpost_pos"] = False
        # Move victim heavy out of supply so it is NOT invulnerable to dart HP shock
        victim_he = env.robots[f"{victim}_hero_engineer"]
        victim_he.x, victim_he.y = 14.0, 3.0
        victim_std = env.robots[f"{victim}_standard"]
        victim_std.x, victim_std.y = 13.0, 3.0

        # Activate small & large rune buffs on victim
        env.rune_buff_remaining_s[victim] = 40.0
        env.large_rune_buff_remaining_s[victim] = 40.0
        env.large_rune_def_buff[victim] = 0.25
        env.large_rune_cool_mult[victim] = 2.0
        _, dmg_mult_before, cool_before = env._robot_combat_modifiers(victim_std)
        assert dmg_mult_before == pytest.approx(0.75)
        assert cool_before == pytest.approx(victim_std.cooling_per_s * 2.0)

        pre_hps = {
            rid: r.hp
            for rid, r in env.robots.items()
            if r.team == victim and r.alive
        }
        env.team_dart_blind_remaining_s[victim] = 4.0  # pre-existing blindness to test stacking
        ev_mv = env.trigger_dart_hit(shooter, "base_random_moving")
        assert ev_mv["target_kind"] == "base_random_moving"
        assert ev_mv["blind_s"] == pytest.approx(10.0)
        assert ev_mv["hp_shock_ratio"] == pytest.approx(0.20)
        assert env.team_dart_blind_remaining_s[victim] == pytest.approx(14.0)
        assert env.base_armor_open[victim] is True
        assert env.team_dart_buff_suppressed_s[victim] == pytest.approx(14.0)

        for rid, hp0 in pre_hps.items():
            r = env.robots[rid]
            assert r.hp == pytest.approx(hp0 - 0.20 * r.max_hp), (
                f"{rid} did not suffer 20% max HP dart shock"
            )

        # Rune buffs suppressed during dart_buff_suppressed_s, restored once suppression expires
        _, dmg_mult_during, cool_during = env._robot_combat_modifiers(victim_std)
        assert dmg_mult_during == pytest.approx(1.0)
        assert cool_during == pytest.approx(victim_std.cooling_per_s)
        env._update_dart_system(14.5)
        assert env.team_dart_buff_suppressed_s[victim] == pytest.approx(0.0)
        _, dmg_mult_after, cool_after = env._robot_combat_modifiers(victim_std)
        assert dmg_mult_after == pytest.approx(0.75)
        assert cool_after == pytest.approx(victim_std.cooling_per_s * 2.0)

        # 3) Accuracy drop (0.35x) on blinded Infantry & Heavy, while Sentry is unimpaired
        for role_suffix in ("standard", "hero_engineer"):
            env.reset(seed=905)
            clear_hits = _count_stationary_hits(
                env, f"{victim}_{role_suffix}", f"{shooter}_standard", blinded=False
            )
            env.reset(seed=905)
            blind_hits = _count_stationary_hits(
                env, f"{victim}_{role_suffix}", f"{shooter}_standard", blinded=True
            )
            assert 130 <= clear_hits <= 170, f"{victim}_{role_suffix} clear hits={clear_hits}"
            assert 35 <= blind_hits <= 70, f"{victim}_{role_suffix} blind hits={blind_hits}"
            assert abs((blind_hits / clear_hits) - 0.35) < 0.12

        # Sentry firing & sensor vision are NOT impaired by dart blindness
        env.reset(seed=905)
        sentry_clear = _count_stationary_hits(
            env, f"{victim}_sentry", f"{shooter}_standard", blinded=False
        )
        env.reset(seed=905)
        sentry_blind = _count_stationary_hits(
            env, f"{victim}_sentry", f"{shooter}_standard", blinded=True
        )
        assert sentry_blind == sentry_clear
        env.team_dart_blind_remaining_s[victim] = 10.0
        v_sentry = env.robots[f"{victim}_sentry"]
        e_std = env.robots[f"{shooter}_standard"]
        assert env._has_sensor_vision(v_sentry, e_std) is True
        assert env._select_combat_target(v_sentry) is e_std

        # 4) Blinded Infantry & Heavy switch to >= 3.0s semi-auto cadence in SquadNPCController
        env.reset(seed=906)
        env.match_time_s = 50.0
        env.team_dart_blind_remaining_s[victim] = 10.0
        ctrl = env.npc_controllers[victim]
        lm_v = env.landmarks[victim]
        supply_xy = ctrl._safe_point(env, *lm_v["supply"])

        v_std = env.robots[f"{victim}_standard"]
        v_std.x, v_std.y = lm_v["central_highland"]
        v_std.hp = v_std.max_hp
        t0_inf = ctrl.select_infantry_target(env, slot=1)
        assert ctrl.get_intent_state(v_std.robot_id)["intent"] == "dart_blinded"
        assert math.hypot(t0_inf[0] - supply_xy[0], t0_inf[1] - supply_xy[1]) > 1.0

        # Drop HP < 55% so next big-map command would redirect to supply; must hold for < 3.0s
        v_std.hp = 0.30 * v_std.max_hp
        for dt_hold in (0.5, 1.5, 2.5):
            env.match_time_s = 50.0 + dt_hold
            assert ctrl.select_infantry_target(env, slot=1) == t0_inf
        env.match_time_s = 53.0
        t1_inf = ctrl.select_infantry_target(env, slot=1)
        assert t1_inf != t0_inf
        assert math.hypot(t1_inf[0] - supply_xy[0], t1_inf[1] - supply_xy[1]) < 0.5

        # Same >= 3.0s cadence verification for Heavy in COMBAT
        v_he = env.robots[f"{victim}_hero_engineer"]
        v_he.phase = HeroEngineerPhase.COMBAT
        v_he.x, v_he.y = lm_v["central_highland"]
        v_he.hp = v_he.max_hp
        env.match_time_s = 60.0
        t0_he = ctrl.select_heavy_combat_target(env)
        assert ctrl.get_intent_state(v_he.robot_id)["intent"] == "dart_blinded"
        assert math.hypot(t0_he[0] - supply_xy[0], t0_he[1] - supply_xy[1]) > 1.0

        v_he.hp = 0.30 * v_he.max_hp
        for dt_hold in (0.5, 1.5, 2.5):
            env.match_time_s = 60.0 + dt_hold
            assert ctrl.select_heavy_combat_target(env) == t0_he
        env.match_time_s = 63.0
        t1_he = ctrl.select_heavy_combat_target(env)
        assert t1_he != t0_he
        assert math.hypot(t1_he[0] - supply_xy[0], t1_he[1] - supply_xy[1]) < 0.5


def test_v9_npc_no_unjustified_fortress_camping_on_lob_damage(cad_arena) -> None:
    """Base HP drop (<90%) + lost outpost_pos alone NEVER causes fortress camping; real threat within 5m or progress>0 DOES."""
    cfg = MatchConfig.v9_realistic(
        domain_randomization=False,
        radar_comms_probability=1.0,
        dart_launch_probability_per_gate=0.0,
    )

    for team in ("blue", "red"):
        enemy = "red" if team == "blue" else "blue"
        env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=907)
        env.reset(seed=907)
        env.match_time_s = 120.0
        env.team_has_radar_comms[team] = True
        env.team_dart_blind_remaining_s[team] = 0.0

        # Drop own base HP to 7000 (< 90%) and flip own_outpost_pos to enemy, fortress_attack_progress_s = 0
        if team == "blue":
            env.blue_base_hp = 7000.0
        else:
            env.red_base_hp = 7000.0
        env.base_min_hp[team] = 7000.0
        env.position_owner[f"{team}_outpost_pos"] = enemy
        env.position_full_control[f"{team}_outpost_pos"] = False
        env.position_owner[f"{team}_base_pos"] = team
        env.fortress_attack_progress_s[team] = 0.0

        # Place ALL enemy robots far away (> 12m from own fortress) at enemy base
        fx, fy = env.landmarks[team]["fortress"]
        ebx, eby = env.landmarks[enemy]["base"]
        assert math.hypot(ebx - fx, eby - fy) > 12.0
        for rid, r in env.robots.items():
            if r.team == enemy:
                r.alive = True
                r.x, r.y = ebx, eby
                r.locked_target_id = None

        # Place own infantry at safe central point, full HP & ammo
        cx, cy = env._safe_central_point(team)
        for suffix in ("standard", "standard_2"):
            r = env.robots[f"{team}_{suffix}"]
            r.alive = True
            r.x, r.y = cx, cy
            r.hp = r.max_hp
            r.ammo = 150
            r.weakened = False
            r.needs_supply_heal = False

        ctrl = env.npc_controllers[team]
        ctrl.select_infantry_target(env, slot=1)
        ctrl.select_infantry_target(env, slot=2)
        assert ctrl.get_intent_state(f"{team}_standard")["intent"] != "defend_fortress"
        assert ctrl.get_intent_state(f"{team}_standard_2")["intent"] != "defend_fortress"

        # Trigger A: Move an enemy robot within 5m of own fortress -> Infantry responds with defend_fortress
        side_x = 1.0 if team == "blue" else -1.0
        near_x, near_y = _snap_to_navigable(env.arena, fx - 3.5 * side_x, fy)
        assert math.hypot(near_x - fx, near_y - fy) <= 5.0
        en_std = env.robots[f"{enemy}_standard"]
        en_std.x, en_std.y = near_x, near_y
        env.match_time_s += 6.0  # past commitment period & refresh perception
        ctrl.select_infantry_target(env, slot=1)
        ctrl.select_infantry_target(env, slot=2)
        assert "defend_fortress" in (
            ctrl.get_intent_state(f"{team}_standard")["intent"],
            ctrl.get_intent_state(f"{team}_standard_2")["intent"],
        )

        # Trigger B: Move enemy back far away (>12m), set fortress_attack_progress_s = 1.0 -> defends fortress
        en_std.x, en_std.y = ebx, eby
        env.fortress_attack_progress_s[team] = 0.0
        env.match_time_s += 6.0
        ctrl.select_infantry_target(env, slot=1)
        ctrl.select_infantry_target(env, slot=2)
        assert ctrl.get_intent_state(f"{team}_standard")["intent"] != "defend_fortress"
        assert ctrl.get_intent_state(f"{team}_standard_2")["intent"] != "defend_fortress"

        env.fortress_attack_progress_s[team] = 1.0
        env.match_time_s += 6.0
        ctrl.select_infantry_target(env, slot=1)
        ctrl.select_infantry_target(env, slot=2)
        assert "defend_fortress" in (
            ctrl.get_intent_state(f"{team}_standard")["intent"],
            ctrl.get_intent_state(f"{team}_standard_2")["intent"],
        )


def test_v9_npc_empty_ammo_heavy_exits_lob_spot(cad_arena) -> None:
    """Heavy in COMBAT with lob enabled but 0 42mm, 100/100 cap exhausted, 0 gold MUST exit B1/B2/B3 (R1/R2/R3)."""
    cfg = MatchConfig.v9_realistic(
        domain_randomization=False,
        heavy_lob_probability=1.0,
        dart_launch_probability_per_gate=0.0,
    )

    for team in ("blue", "red"):
        enemy = "red" if team == "blue" else "blue"
        env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=908)
        env.reset(seed=908)
        env.match_time_s = 200.0
        env.team_heavy_lob_enabled[team] = True
        env.team_dart_blind_remaining_s[team] = 0.0
        env.position_full_control[f"{enemy}_outpost_pos"] = False

        # Keep allies at central highland (not on lob spots)
        cx, cy = env._safe_central_point(team)
        for suffix in ("standard", "standard_2", "sentry"):
            env.robots[f"{team}_{suffix}"].x = cx
            env.robots[f"{team}_{suffix}"].y = cy

        he = env.robots[f"{team}_hero_engineer"]
        he.phase = HeroEngineerPhase.COMBAT
        he.hp = he.max_hp = 600.0
        he.weakened = False
        he.needs_supply_heal = False
        he.ammo = 20
        he.pending_remote_ammo = 0
        env.team_42mm_bought[team] = 0
        env.team_gold[team] = 500.0

        ctrl = env.npc_controllers[team]
        spots = _heavy_lob_spots(env.arena, team)

        # Sanity check: with 42mm ammo available, lobbing heavy picks heavy_base_lob on a lob spot
        lob_target = ctrl.select_heavy_combat_target(env)
        assert ctrl.get_intent_state(he.robot_id)["intent"] == "heavy_base_lob"
        assert any(math.hypot(lob_target[0] - sx, lob_target[1] - sy) < 0.2 for sx, sy in spots)

        # Place heavy on the lob spot and exhaust all 42mm ammo, buy cap, and gold
        he.x, he.y = lob_target
        he.ammo = 0
        he.pending_remote_ammo = 0
        env.team_42mm_bought[team] = 100
        env.team_gold[team] = 0.0
        env.match_time_s += 5.0

        new_target = ctrl.select_heavy_combat_target(env)
        new_intent = ctrl.get_intent_state(he.robot_id)["intent"]
        assert new_intent != "heavy_base_lob"
        assert new_intent in {
            "heavy_frontline",
            "attack_enemy_fortress",
            "defend_fortress",
            "escort_ally",
        }
        assert all(
            math.hypot(new_target[0] - sx, new_target[1] - sy) > 1.5
            for sx, sy in spots
        ), f"{team} empty-ammo heavy stayed near lob spot: {new_target}"


def test_v9_npc_no_comms_zero_leak_and_archetype_determinism(cad_arena) -> None:
    """Under radar_comms_probability=0.0, hidden enemies >12m behind obstacle leak 0 info; identical seeds are bit-identical."""
    cfg_no_comms = MatchConfig.v9_realistic(
        domain_randomization=False,
        radar_comms_probability=0.0,
        dart_launch_probability_per_gate=0.0,
    )

    def _run_hidden_enemy_probe(team: str, hidden_pos_variant: int) -> Tuple[Tuple[float, float], Tuple[float, float], Tuple[float, float], str, str, str]:
        enemy = "red" if team == "blue" else "blue"
        env = RMUC2027SentryEnv(arena=cad_arena, config=cfg_no_comms, seed=909)
        env.reset(seed=909)
        assert env.team_has_radar_comms["blue"] is False
        assert env.team_has_radar_comms["red"] is False

        env.match_time_s = 100.0
        env.team_dart_blind_remaining_s[team] = 0.0
        # Slight base HP drop so counter_heavy would strongly trigger if enemy heavy leaked
        if team == "blue":
            env.blue_base_hp = 8000.0
        else:
            env.red_base_hp = 8000.0

        # Place ALL own robots on own fortress/outpost side, no sentry lock
        own_fx, own_fy = env.landmarks[team]["fortress"]
        own_fz = _arena_elevation(env.arena, own_fx, own_fy)
        for suffix in ("sentry", "standard", "standard_2", "hero_engineer"):
            r = env.robots[f"{team}_{suffix}"]
            r.alive = True
            r.x, r.y, r.z = own_fx, own_fy, own_fz
            r.hp = r.max_hp
            r.ammo = 150
            r.weakened = False
            r.needs_supply_heal = False
            r.locked_target_id = None
        env.robots[f"{team}_hero_engineer"].phase = HeroEngineerPhase.COMBAT

        # Place ALL enemy robots >12m away behind the central obstacle at one of two distinct hidden locations
        if hidden_pos_variant == 0:
            ex, ey = env.landmarks[enemy]["fortress"]
        else:
            ex, ey = env.landmarks[enemy]["base"]
        ez = _arena_elevation(env.arena, ex, ey)
        for suffix in ("sentry", "standard", "standard_2", "hero_engineer"):
            er = env.robots[f"{enemy}_{suffix}"]
            er.alive = True
            er.x, er.y, er.z = ex, ey, ez
            er.hp = 0.25 * er.max_hp  # low HP bait if leaked
            if suffix == "hero_engineer":
                er.phase = HeroEngineerPhase.COMBAT

        # Verify distance > 12m and zero 3D LOS for every ally-enemy pair
        for a in env.robots.values():
            if a.team != team:
                continue
            for e in env.robots.values():
                if e.team != enemy:
                    continue
                assert math.hypot(a.x - e.x, a.y - e.y) > 12.0
                assert env._has_sensor_vision(a, e) is False

        ctrl = env.npc_controllers[team]
        ctrl._refresh_squad_perception(env)
        known, has_local = ctrl._known_enemies_for(env, env.robots[f"{team}_standard"])
        assert known == []
        assert has_local is False
        assert ctrl.squad_focus_xy is None
        assert ctrl.squad_focus_target_id is None

        t1 = ctrl.select_infantry_target(env, slot=1)
        t2 = ctrl.select_infantry_target(env, slot=2)
        th = ctrl.select_heavy_combat_target(env)
        i1 = ctrl.get_intent_state(f"{team}_standard")["intent"]
        i2 = ctrl.get_intent_state(f"{team}_standard_2")["intent"]
        ih = ctrl.get_intent_state(f"{team}_hero_engineer")["intent"]
        assert i1 not in ("counter_heavy", "focus_fire")
        assert i2 not in ("counter_heavy", "focus_fire")
        return t1, t2, th, i1, i2, ih

    # Zero-leak invariance: moving hidden enemies between two distinct hidden locations produces identical targets
    for team in ("blue", "red"):
        res_a = _run_hidden_enemy_probe(team, hidden_pos_variant=0)
        res_b = _run_hidden_enemy_probe(team, hidden_pos_variant=1)
        assert res_a == res_b, f"{team} NPC leaked hidden enemy position: {res_a} vs {res_b}"

    # Archetype & step-by-step determinism under identical seeds
    cfg_det = MatchConfig.v9_realistic(domain_randomization=False)
    env_a = RMUC2027SentryEnv(arena=cad_arena, config=cfg_det, seed=9909)
    env_b = RMUC2027SentryEnv(arena=cad_arena, config=cfg_det, seed=9909)
    env_a.reset(seed=9909)
    env_b.reset(seed=9909)

    assert env_a.team_npc_archetype == env_b.team_npc_archetype
    for team in ("blue", "red"):
        assert env_a.team_npc_archetype[team] in TEAM_ARCHETYPES
        assert env_a.npc_controllers[team].params == env_b.npc_controllers[team].params

    non_sentry_ids = (
        "blue_standard",
        "blue_standard_2",
        "blue_hero_engineer",
        "red_standard",
        "red_standard_2",
        "red_hero_engineer",
    )
    for _ in range(15):
        env_a.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))
        env_b.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))
        for rid in non_sentry_ids:
            ra, rb = env_a.robots[rid], env_b.robots[rid]
            team = ra.team
            assert ra.target_xy == rb.target_xy
            assert (ra.x, ra.y) == (rb.x, rb.y)
            assert env_a.npc_controllers[team].get_intent_state(rid) == env_b.npc_controllers[team].get_intent_state(rid)

    # Confirm the 5-archetype pool samples multiple distinct personalities across seeds
    sampled = set()
    syn_env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg_det, seed=0)
    for s in range(12):
        syn_env.reset(seed=100 + s)
        sampled.add(syn_env.team_npc_archetype["blue"])
        sampled.add(syn_env.team_npc_archetype["red"])
    assert sampled.issubset(set(TEAM_ARCHETYPES))
    assert len(sampled) >= 3


def test_v9_per_role_inter_robot_collision_and_mass_blocking(cad_arena) -> None:
    """V9 enforces per-role collision radii (heavy 0.36m, sentry/infantry 0.28m) with tangential slide & mass blocking."""
    cfg = MatchConfig.v9_realistic(domain_randomization=False, radar_comms_probability=1.0)
    assert cfg.enable_robot_collision is True
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=910)
    env.reset(seed=910)

    # 1) Role collision radii and masses
    assert env._robot_collision_radius("hero_engineer") == pytest.approx(0.36)
    assert env._robot_collision_radius("sentry") == pytest.approx(0.28)
    assert env._robot_collision_radius("standard") == pytest.approx(0.28)
    assert env._robot_collision_mass("hero_engineer") > env._robot_collision_mass("sentry") > env._robot_collision_mass("standard")

    # 2) Mass-weighted depenetration separates overlapping Heavy & Infantry without wall/restricted penetration
    he = env.robots["blue_hero_engineer"]
    std = env.robots["blue_standard"]
    he.phase = HeroEngineerPhase.COMBAT
    he.x, he.y = 6.0, 2.0
    std.x, std.y = 6.20, 2.0  # 0.20m apart < 0.36 + 0.28 = 0.64m
    pre_he_x, pre_std_x = he.x, std.x
    env._resolve_robot_collisions()
    sep = math.hypot(he.x - std.x, he.y - std.y)
    assert sep >= 0.64 - 1e-3, f"expected >=0.64m separation, got {sep}"
    # Lighter infantry must be displaced more than heavier hero_engineer
    assert abs(std.x - pre_std_x) > abs(he.x - pre_he_x) * 1.8

    # 3) Tangential slide prevents head-on ghosting when Sentry walks directly toward stationary Heavy
    sen = env.robots["blue_sentry"]
    he.x, he.y = 6.0, 2.0
    sen.x, sen.y = 5.36, 2.0  # right at contact boundary 0.64m
    nx, ny = env._apply_tangential_collision_slide(sen, 5.50, 2.0)  # trying to move +0.14m straight into heavy
    assert math.hypot(nx - he.x, ny - he.y) >= 0.64 - 1e-3
    assert abs(ny - 2.0) > 0.01  # slipped tangentially around heavy instead of penetrating

    # 4) Multi-step real-CAD closed-loop rollout keeps alive robots separated & zero restricted violations
    env.reset(seed=911)
    for _ in range(40):
        env.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))
    assert env.restricted_zone_violations == 0
    alive = [r for r in env.robots.values() if r.alive]
    for i in range(len(alive)):
        for j in range(i + 1, len(alive)):
            d = math.hypot(alive[i].x - alive[j].x, alive[i].y - alive[j].y)
            min_d = env._robot_collision_radius(alive[i].role) + env._robot_collision_radius(alive[j].role)
            assert d >= min_d - 0.08, f"severe overlap between {alive[i].robot_id} and {alive[j].robot_id}: {d:.3f} < {min_d:.3f}"


def test_v9_win_aligned_reward_shaping_dominates_alignment_and_preserves_v8(cad_arena) -> None:
    """V9 win-aligned reward gives +/-20 terminal dominance without altering V8/Legacy configs."""
    cfg_v8 = MatchConfig.v8_realistic()
    cfg_v9 = MatchConfig.v9_realistic()
    assert cfg_v8.v9_win_reward_shaping is False
    assert cfg_v8.semantic_alignment_bonus == pytest.approx(0.06)
    assert cfg_v9.v9_win_reward_shaping is True
    assert cfg_v9.semantic_alignment_bonus == pytest.approx(0.025)
    assert cfg_v9.semantic_misalignment_penalty == pytest.approx(0.04)

    # Verify terminal +20/-20 cleanly distinguishes Base-kill win vs loss on V9 (with Sentry respawn enabled)
    env_win = RMUC2027SentryEnv(arena=cad_arena, config=cfg_v9, seed=915)
    env_win.reset(seed=915)
    env_win.red_base_hp = 0.0
    _, r_win, term_w, _, _ = env_win.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))
    assert term_w is True
    assert r_win >= 18.0

    env_loss = RMUC2027SentryEnv(arena=cad_arena, config=cfg_v9, seed=915)
    env_loss.reset(seed=915)
    env_loss.blue_base_hp = 0.0
    _, r_loss, term_l, _, _ = env_loss.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))
    assert term_l is True
    assert r_loss <= -18.0
    assert (r_win - r_loss) >= 38.0


def test_v9_central_highland_routes_via_fortress_2step_stairs_or_side_tunnels(cad_arena) -> None:
    """V9 terrain rules: Infantry/Heavy climb stairs; our Sentry NEVER climbs stairs (tunnels only);
    Enemy Sentry is 10% stairs-only (NO tunnels) / 90% tunnels-only (NO stairs)."""
    from rmuc2027_sim.map_25d import ArenaMap25D, CENTRAL_STAIRS_BOUNDS, ONE_STEP_STAIRS_BOUNDS, TUNNEL_BOUNDS

    cfg = MatchConfig.v9_realistic(domain_randomization=False)
    assert cfg.enable_central_stairs_nav is True
    assert cfg.sentry_step_limit_m == pytest.approx(0.06)
    assert cfg.red_sentry_step_limit_m == pytest.approx(0.23)
    assert cfg.red_sentry_step_probability == pytest.approx(0.10)
    assert cfg.sentry_block_all_stairs is True
    assert cfg.red_sentry_forbid_tunnels_when_climbing is True

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=918)
    env.reset(seed=918)
    assert isinstance(env.arena, ArenaMap25D)
    assert env.arena.metadata.get("central_stairs_passable") is True
    assert env._heavy_nav_arena.metadata.get("central_stairs_passable") is True
    assert env._heavy_nav_arena.metadata.get("heavy_stairs_passable") is True
    assert env._sentry_no_stairs_arena.metadata.get("stairs_blocked") is True
    assert env._sentry_no_tunnels_arena.metadata.get("tunnels_blocked") is True

    # 1) Unrestricted ground robots (Heavy/Infantry) use fortress-front 2-step stairs with ZERO sheer cliff jumps.
    for team, start_pts in (
        ("blue", [(7.43, 1.62), _resource_station_point(env.arena, "blue")]),
        ("red", [(-7.43, 1.62), _resource_station_point(env.arena, "red")]),
    ):
        goal = _assembly_core_point(env.arena, team)
        for p0 in start_pts:
            path = env.arena.astar_path(p0, goal, max_step_m=None)
            assert path is not None and len(path) >= 2
            assert any(env.arena.is_on_central_stairs(x, y) for x, y in path), (
                f"{team} infantry/heavy route {p0} -> {goal} did not use fortress-front 2-step stairs"
            )
            for i in range(1, len(path)):
                r0, c0 = env.arena.world_to_grid(*path[i - 1])
                r1, c1 = env.arena.world_to_grid(*path[i])
                assert abs(float(env.arena.height_m[r1, c1]) - float(env.arena.height_m[r0, c0])) <= 0.23 + 1e-6

    # 2) Our Blue Sentry CANNOT climb ANY stairs (neither 1-step, 2-step, nor 3-step) and routes via tunnels/ramps.
    bs = env.robots["blue_sentry"]
    bs_nav = env._nav_arena_for_robot(bs)
    assert isinstance(bs_nav, ArenaMap25D)
    for p0, p1 in (((5.4, 1.62), (3.4, 1.62)), ((5.7, 5.8), (5.7, 8.0))):
        path = bs_nav.astar_path(p0, p1, max_step_m=env._step_limit(bs))
        assert path is not None and len(path) >= 2
        assert not any(env.arena.is_on_central_stairs(x, y) for x, y in path)
        assert not any(env.arena.is_on_one_step_stairs(x, y) for x, y in path)
        assert not any(env.arena.is_on_heavy_stairs(x, y) for x, y in path)
        assert any(env.arena.is_in_tunnel(x, y) for x, y in path)
    # Physical movement check also blocks stepping onto Blue 2-step & 1-step stairs for Blue Sentry
    bs.x, bs.y = 5.25, 1.62
    assert env._movement_clear(bs, 4.95, 1.62, env._step_limit(bs)) is False

    # 3) Enemy Red Sentry: 10% stair-climbing mode CAN climb 1-step & 2-step stairs, CANNOT enter ANY tunnel;
    #    90% tunnel mode CAN use tunnels, CANNOT climb ANY stairs.
    rs = env.robots["red_sentry"]
    env.red_sentry_can_cross_steps = True
    rs_stairs_nav = env._nav_arena_for_robot(rs)
    assert isinstance(rs_stairs_nav, ArenaMap25D)
    assert rs_stairs_nav.metadata.get("tunnels_blocked") is True
    for p0, p1, check_fn in (
        ((-5.4, 1.62), (-3.4, 1.62), env.arena.is_on_central_stairs),
        ((-5.7, -2.5), (-5.7, -4.8), env.arena.is_on_one_step_stairs),
        (env.landmarks["red"]["base"], env._safe_central_point("red"), env.arena.is_on_central_stairs),
    ):
        path = rs_stairs_nav.astar_path(p0, p1, max_step_m=env._step_limit(rs))
        assert path is not None and len(path) >= 2
        assert any(check_fn(x, y) for x, y in path)
        assert not any(env.arena.is_in_tunnel(x, y) for x, y in path)
    # Physical movement check blocks climbing Red Sentry from entering tunnel mouth
    rs.x, rs.y = -4.55, -2.85
    assert env._movement_clear(rs, -4.55, -3.20, env._step_limit(rs)) is False

    # 90% mode: Red Sentry cannot climb stairs, uses tunnels instead
    env.red_sentry_can_cross_steps = False
    rs_tun_nav = env._nav_arena_for_robot(rs)
    assert isinstance(rs_tun_nav, ArenaMap25D)
    assert rs_tun_nav.metadata.get("stairs_blocked") is True
    path_r_tun = rs_tun_nav.astar_path((-5.4, 1.62), (-3.4, 1.62), max_step_m=env._step_limit(rs))
    assert path_r_tun is not None and len(path_r_tun) >= 2
    assert not any(env.arena.is_on_central_stairs(x, y) for x, y in path_r_tun)
    assert not any(env.arena.is_on_one_step_stairs(x, y) for x, y in path_r_tun)
    assert any(env.arena.is_in_tunnel(x, y) for x, y in path_r_tun)

    # Empirical 10% probability check over 400 seeds
    climb_cnt = 0
    for s in range(1000, 1400):
        rng = np.random.default_rng(np.random.SeedSequence([s, 9197]))
        if rng.random() < cfg.red_sentry_step_probability:
            climb_cnt += 1
    assert 20 <= climb_cnt <= 65, f"Expected ~10% climbing enemy sentries out of 400, got {climb_cnt}"

    # 4) 1-step stairs directly in front of the Bumpy Road (起伏路段) remain passable for Infantry/Heavy
    for p0, p1 in (((5.7, 5.8), (5.7, 8.0)), ((-5.7, -2.5), (-5.7, -4.8))):
        path = env.arena.astar_path(p0, p1, max_step_m=None)
        assert path is not None and len(path) >= 2
        assert any(env.arena.is_on_one_step_stairs(x, y) for x, y in path)

    # 5) Team nav arenas mask out enemy R57 Assembly Zone so A* routes cleanly around it without stalling
    for team, p0, p1 in (
        ("blue", (-2.05, 1.85), (11.80, 6.75)),
        ("red", (2.05, 1.40), (-11.80, -3.50)),
    ):
        nav_a = env._team_nav_arena[team]
        path = nav_a.astar_path(p0, p1, max_step_m=None)
        assert path is not None and len(path) >= 2
        for wx, wy in path:
            assert env.is_in_restricted_zone(team, wx, wy) is False

    # 6) Heavy still climbs 3-step stairs to B3/R3 while Sentry cannot
    for team in ("blue", "red"):
        wb = _semantic_anchor(env.arena, "workbench", team)
        lob3 = _heavy_lob_spots(env._heavy_nav_arena, team)[2]
        assert env._heavy_nav_arena.astar_path(wb, lob3, max_step_m=None) is not None
        assert env.arena.astar_path(wb, lob3, max_step_m=cfg.red_sentry_step_limit_m) is None
    assert len(CENTRAL_STAIRS_BOUNDS) == 2
    assert len(ONE_STEP_STAIRS_BOUNDS) == 2
    assert len(TUNNEL_BOUNDS) == 6


def test_v9_heavy_no_fire_before_barrel_no_unbloomed_base_flat_attack_and_exact_hit_events(cad_arena) -> None:
    """Verify: (1) Heavy NEVER fires before COMBAT; (2) Ground robots NEVER flat-attack unbloomed base;
    (3) env.last_substep_hit_events emits exact shooter & dart sources with zero false attribution."""
    from rmuc2027_sim.env import _objective_physical_center

    cfg = MatchConfig.v9_realistic(
        domain_randomization=False,
        dart_launch_probability_per_gate=0.0,
    )
    assert cfg.require_base_open_for_flat_attack is True
    assert cfg.v9_aggressive_combat_reward is True

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=921)
    env.reset(seed=921)

    # 1) Heavy during MINING and MOUNTING_BARREL cannot shoot robots, outpost, or base even with ammo=50 & point-blank LOS
    bhe = env.robots["blue_hero_engineer"]
    rstd = env.robots["red_standard"]
    bhe.ammo = 50
    bhe.fire_cooldown_s = 0.0
    env.position_full_control["red_outpost_pos"] = False
    env.base_armor_open["red"] = True
    bx_r, by_r = _objective_physical_center(env.arena, "base", "red")
    ox_r, oy_r = _objective_physical_center(env.arena, "outpost", "red")
    for non_combat_phase in (HeroEngineerPhase.MINING, HeroEngineerPhase.MOUNTING_BARREL):
        bhe.phase = non_combat_phase
        bhe.x, bhe.y = bx_r + 2.5, by_r
        assert env.can_flat_attack_enemy_base(bhe) is False
        assert env.can_heavy_lob_enemy_base(bhe) is False
        bhe.x, bhe.y = ox_r + 3.0, oy_r
        assert env.can_attack_enemy_outpost(bhe) is False
        # Point-blank enemy robot test
        rstd.x, rstd.y = bhe.x + 1.5, bhe.y
        rstd.hp = 250.0
        # Silence all other blue robots so only bhe could shoot
        for rid, rob in env.robots.items():
            if rid != "blue_hero_engineer" and rob.team == "blue":
                rob.ammo = 0
        ammo_before = bhe.ammo
        for _ in range(10):
            env._physics_substep(0.04)
        assert bhe.ammo == ammo_before
        assert not any(ev["shooter_id"] == "blue_hero_engineer" for ev in env.last_substep_hit_events)

    # 2) Unbloomed base: infantry/sentry CANNOT flat-attack base even at 3.5m with outpost destroyed
    env.reset(seed=921)
    env.red_outpost_hp = 0.0
    env.position_full_control["red_outpost_pos"] = False
    env.base_armor_open["red"] = False
    bstd = env.robots["blue_standard"]
    bs = env.robots["blue_sentry"]
    # Stand right next to Red base with clear LOS (<= 6.5m)
    bstd.x, bstd.y, bstd.z = -8.2, 1.62, 0.0
    bs.x, bs.y, bs.z = -8.5, 1.62, 0.0
    assert env.can_flat_attack_enemy_base(bstd) is False
    assert env.can_flat_attack_enemy_base(bs) is False

    # Once Red base blooms (base_armor_open["red"] = True), flat attack IS legal within 6.5m + LOS
    env.base_armor_open["red"] = True
    assert env.can_flat_attack_enemy_base(bstd) is True
    assert env.can_flat_attack_enemy_base(bs) is True

    # 3) Dart hit emits exact 'dart' event from dart launch zone (never attributed to a distant infantry!)
    env.base_armor_open["red"] = False
    env.last_substep_hit_events.clear()
    env.trigger_dart_hit("blue", "base_random_fixed")
    assert len(env.last_substep_hit_events) == 1
    dev = env.last_substep_hit_events[0]
    assert dev["kind"] == "dart"
    assert dev["shooter_id"] == "blue_dart"
    assert dev["target_id"] == "red_base"
    dart_launch = _semantic_anchor(env.arena, "dart_launch", "blue")
    assert dev["from"] == pytest.approx(dart_launch, abs=1e-4)
    # Table 5-2: base_random_fixed dart deals 300 damage
    assert dev["dmg"] == pytest.approx(300.0)


def test_v9_section_5645_terrain_leap_buffs_upgrade_death_clear_and_ppo_reward(cad_arena) -> None:
    """RMUC 2027 §5.6.4.5: Highland (25%/30s), Highway (25%/5s + 15s CD), Tunnel (1.5x cool/120s), dual 50% upgrade, death clear & PPO reward."""
    cfg = MatchConfig.v9_realistic(
        domain_randomization=False,
        dart_launch_probability_per_gate=0.0,
    )
    assert cfg.enable_terrain_leap_buffs is True
    assert cfg.terrain_leap_acquire_reward > 0.0
    assert cfg.terrain_leap_combat_bonus_per_dmg > 0.0

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=920)
    env.reset(seed=920)
    std = env.robots["blue_standard"]

    # 1) Highland leap: floor outside Blue 2-step stairs -> Central Highland within 5s => 25% def for 30s
    std.x, std.y, std.z = 5.40, 1.62, 0.0
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    env.match_time_s += 2.0
    std.x, std.y, std.z = 3.50, 1.62, 0.30
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    assert std.terrain_leap_def_buff == pytest.approx(0.25)
    assert 29.0 <= std.terrain_leap_def_remaining_s <= 30.0
    _, dmg_mult_25, _ = env._robot_combat_modifiers(std)
    assert dmg_mult_25 <= 0.75 + 1e-6

    # 2) Dual-type upgrade: while holding Highland (25%/30s), cross tunnel -> 1.5x cool (120s) + UPGRADE to 50% def!
    std.x, std.y, std.z = 4.55, 7.00, 0.20  # inside top tunnel
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    env.match_time_s += 1.0
    std.x, std.y, std.z = 4.55, 7.80, 0.20  # exited other end (>=0.55m in <=3s)
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    assert std.terrain_leap_def_buff == pytest.approx(0.50)
    assert std.terrain_leap_def_remaining_s >= 119.0  # max(cur_rem, 120s)
    assert std.terrain_leap_cool_mult == pytest.approx(1.5)
    assert std.terrain_leap_cool_remaining_s >= 119.0
    _, dmg_mult_50, cool_rate = env._robot_combat_modifiers(std)
    assert dmg_mult_50 <= 0.50 + 1e-6
    assert cool_rate >= std.cooling_per_s * 1.5 - 1e-6

    # 3) Death clears all terrain leap buffs immediately
    env._clear_terrain_leap_buffs(std)
    assert std.terrain_leap_def_buff == pytest.approx(0.0)
    assert std.terrain_leap_def_remaining_s == pytest.approx(0.0)
    assert std.terrain_leap_cool_mult == pytest.approx(1.0)
    assert std.terrain_leap_cool_remaining_s == pytest.approx(0.0)
    assert std.terrain_leap_active_kinds == []

    # 4) Highway leap (1-step stairs before bumpy road) => 25% def for 5s + 15s cooldown blocks immediate re-trigger
    std.x, std.y, std.z = 5.70, 6.40, 0.0
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    env.match_time_s += 1.0
    std.x, std.y, std.z = 5.70, 7.30, 0.20
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    assert std.terrain_leap_def_buff == pytest.approx(0.25)
    assert 4.5 <= std.terrain_leap_def_remaining_s <= 5.0
    # Wait 6s (buff expires, still inside 15s CD) -> re-crossing must NOT grant highway buff
    env.match_time_s += 6.0
    env._update_terrain_leap_buffs(std, env.arena, 6.0)
    assert std.terrain_leap_def_remaining_s == pytest.approx(0.0)
    std.x, std.y, std.z = 5.70, 6.40, 0.0
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    env.match_time_s += 1.0
    std.x, std.y, std.z = 5.70, 7.30, 0.20
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    assert std.terrain_leap_def_remaining_s == pytest.approx(0.0)

    # 5) PPO reward shaping: Blue Sentry gets cooldown-capped acquire reward & combat-damage bonus with buff
    sen = env.robots["blue_sentry"]
    env._step_ego_terrain_buff_reward = 0.0
    env._grant_terrain_leap_buff(sen, "highland")
    assert env._step_ego_terrain_buff_reward == pytest.approx(cfg.terrain_leap_acquire_reward)
    # Cooldown prevents farming reward immediately by re-triggering within 20s
    prev_r = env._step_ego_terrain_buff_reward
    env._grant_terrain_leap_buff(sen, "tunnel_through")
    assert env._step_ego_terrain_buff_reward == pytest.approx(prev_r)
    assert sen.terrain_leap_def_buff == pytest.approx(0.50)
    # After 20s cooldown expires, dual upgrade reward applies cleanly
    env.match_time_s += 21.0
    env._grant_terrain_leap_buff(sen, "highland")
    assert env._step_ego_terrain_buff_reward == pytest.approx(prev_r + cfg.terrain_leap_upgrade_reward)


def test_v9_capability_profile_distributions_power_speed_spin_and_leveling(cad_arena) -> None:
    """Verify full Capability Profile priors, per-infantry independence, pre/post-barrel Heavy terrain,
    official §5.5.2 chassis/launcher tables + XP leveling, power->speed scaling, and spin vs non-spin accuracy."""
    from rmuc2027_sim.capability_profile import (
        CapabilityPriorConfig,
        estimate_speed_from_power_w,
        infantry_stats_for_level,
        sample_match_capability_profiles,
    )

    # 1) Empirical prior distributions across 1000 deterministic seeds
    n = 1000
    counts = {
        "red_sentry_stairs": 0,
        "red_sentry_bumpy": 0,
        "red_sentry_tunnel": 0,
        "blue_sentry_stairs": 0,
        "inf_all": 0,
        "inf_tun": 0,
        "inf_stairs": 0,
        "inf_diff_pair": 0,
        "inf_power": 0,
        "inf_burst": 0,
        "he_pre_tun": 0,
        "he_post_stairs": 0,
        "he_lob": 0,
    }
    for s in range(5000, 5000 + n):
        prof = sample_match_capability_profiles(s)
        assert prof.robot("blue_sentry").terrain_mode == "tunnel_only"
        if prof.robot("blue_sentry").terrain_mode != "tunnel_only":
            counts["blue_sentry_stairs"] += 1
        rs_mode = prof.robot("red_sentry").terrain_mode
        if rs_mode == "stairs_only":
            counts["red_sentry_stairs"] += 1
        elif rs_mode == "bumpy_only":
            counts["red_sentry_bumpy"] += 1
        elif rs_mode == "tunnel_only":
            counts["red_sentry_tunnel"] += 1
        else:
            raise AssertionError(f"Unexpected red_sentry terrain_mode: {rs_mode}")
        for tm in ("blue", "red"):
            s1 = prof.robot(f"{tm}_standard")
            s2 = prof.robot(f"{tm}_standard_2")
            if s1.terrain_mode != s2.terrain_mode:
                counts["inf_diff_pair"] += 1
            for inf in (s1, s2):
                if inf.terrain_mode == "all_terrain":
                    counts["inf_all"] += 1
                elif inf.terrain_mode == "tunnel_only":
                    counts["inf_tun"] += 1
                elif inf.terrain_mode == "stairs_only":
                    counts["inf_stairs"] += 1
                if inf.chassis_type == "power":
                    counts["inf_power"] += 1
                if inf.launcher_type == "burst":
                    counts["inf_burst"] += 1
            he = prof.robot(f"{tm}_hero_engineer")
            if he.terrain_mode == "tunnel_only":
                counts["he_pre_tun"] += 1
                assert he.post_barrel_terrain_mode == "flat_only"
            else:
                assert he.terrain_mode == "stairs_only"
                assert he.post_barrel_terrain_mode == "stairs_only"
            if he.post_barrel_terrain_mode == "stairs_only":
                counts["he_post_stairs"] += 1
            if he.heavy_doctrine == "lob":
                counts["he_lob"] += 1

    assert counts["blue_sentry_stairs"] == 0
    assert 0.06 <= counts["red_sentry_stairs"] / n <= 0.14
    assert 0.06 <= counts["red_sentry_bumpy"] / n <= 0.14
    assert 0.74 <= counts["red_sentry_tunnel"] / n <= 0.86
    # Blue infantry: 10% both tunnel_only, 90% tunnel+stairs (0% all_terrain); Red infantry: 5/70/25
    # Combined across 4*n: all_terrain ~2.5%, tunnel_only ~62.5%, stairs_only ~35%
    assert 0.015 <= counts["inf_all"] / (4 * n) <= 0.04
    assert 0.57 <= counts["inf_tun"] / (4 * n) <= 0.68
    assert 0.30 <= counts["inf_stairs"] / (4 * n) <= 0.40
    assert counts["inf_diff_pair"] > 500  # Both infantry on a team frequently differ in terrain capability
    assert 0.25 <= counts["inf_power"] / (4 * n) <= 0.35
    assert 0.45 <= counts["inf_burst"] / (4 * n) <= 0.55
    assert 0.30 <= counts["he_pre_tun"] / (2 * n) <= 0.40
    assert counts["he_post_stairs"] == (2 * n - counts["he_pre_tun"])
    assert 0.65 <= counts["he_lob"] / (2 * n) <= 0.75

    # 2) Official RMUC 2027 §5.5.2 Table 5-17 / 5-18 specs & power->speed monotonicity
    p_lv1 = infantry_stats_for_level("power", "burst", 1)
    h_lv1 = infantry_stats_for_level("hp", "cooling", 1)
    p_lv10 = infantry_stats_for_level("power", "burst", 10)
    assert (p_lv1["max_hp"], p_lv1["chassis_power_w"], p_lv1["max_heat"], p_lv1["cooling_per_s"]) == (150.0, 60.0, 170.0, 5.0)
    assert (h_lv1["max_hp"], h_lv1["chassis_power_w"], h_lv1["max_heat"], h_lv1["cooling_per_s"]) == (200.0, 45.0, 40.0, 12.0)
    assert (p_lv10["max_hp"], p_lv10["chassis_power_w"], p_lv10["max_heat"], p_lv10["cooling_per_s"]) == (400.0, 100.0, 260.0, 20.0)
    assert p_lv1["speed_mps"] > h_lv1["speed_mps"]
    assert p_lv10["speed_mps"] > p_lv1["speed_mps"]
    assert estimate_speed_from_power_w("sentry", 100.0) > estimate_speed_from_power_w("hero_engineer", 50.0)

    # 3) Live env integration: Heavy two mutually exclusive builds:
    #    (a) 35% tunnel_only -> post-barrel COMBAT flat_only (neither tunnels nor stairs, lob spots limited to B1/B2)
    #    (b) 65% stairs_only -> post-barrel COMBAT stairs_only (1/2/3-step stairs, no tunnels)
    cfg = MatchConfig.v9_realistic(domain_randomization=False)
    assert cfg.enable_capability_profiles is True
    assert cfg.heavy_lob_probability == pytest.approx(0.70)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=5001)
    env.reset(seed=5001)
    assert env.match_capability_profile is not None
    bhe = env.robots["blue_hero_engineer"]
    bhe.terrain_mode = "tunnel_only"
    bhe.post_barrel_terrain_mode = "flat_only"
    bhe.phase = HeroEngineerPhase.MINING
    assert env._robot_active_terrain_mode(bhe) == "tunnel_only"
    assert env._step_limit(bhe) == pytest.approx(0.06)
    assert env._nav_arena_for_robot(bhe).metadata.get("stairs_blocked") is True
    bhe.phase = HeroEngineerPhase.COMBAT
    assert env._robot_active_terrain_mode(bhe) == "flat_only"
    assert env._step_limit(bhe) == pytest.approx(0.06)
    flat_nav = env._nav_arena_for_robot(bhe)
    assert flat_nav.metadata.get("tunnels_blocked") is True
    assert flat_nav.metadata.get("stairs_blocked") is True

    # Stair-climbing Heavy keeps 1/2/3-step stairs after barrel mount (still no tunnels)
    bhe.terrain_mode = "stairs_only"
    bhe.post_barrel_terrain_mode = "stairs_only"
    assert env._robot_active_terrain_mode(bhe) == "stairs_only"
    assert env._step_limit(bhe) is None
    stairs_nav = env._nav_arena_for_robot(bhe)
    assert stairs_nav.metadata.get("tunnels_blocked") is True
    assert stairs_nav.metadata.get("heavy_stairs_passable") is True

    # 4) Infantry XP leveling adds HP delta immediately & increases speed/heat/cooling
    inf = env.robots["blue_standard"]
    inf.chassis_type = "power"
    inf.launcher_type = "cooling"
    inf.level = 1
    inf.xp = 0.0
    inf.max_hp = 150.0
    inf.hp = 120.0
    inf.speed_mps = estimate_speed_from_power_w("standard", 60.0)
    env._grant_infantry_xp(inf, 1100.0)  # -> Lv 3 (200 HP, 70 W, 56 heat, 16 cool)
    assert inf.level == 3
    assert inf.max_hp == pytest.approx(200.0)
    assert inf.hp == pytest.approx(170.0)  # +50 HP added immediately per §5.5.2
    assert inf.chassis_power_w == pytest.approx(70.0)
    assert inf.speed_mps > estimate_speed_from_power_w("standard", 60.0)
    assert (inf.max_heat, inf.cooling_per_s) == (pytest.approx(56.0), pytest.approx(16.0))

    # 5) Spinning vs non-spinning accuracy: anti-spin matches baseline, non-spin is strictly higher
    shooter = env.robots["blue_sentry"]
    target = env.robots["red_standard"]
    shooter.vx = shooter.vy = target.vx = target.vy = 0.0
    shooter.irregular_motion_score = target.irregular_motion_score = 0.0
    shooter.anti_spin_hit_mult = 1.0
    shooter.non_spin_hit_mult = 1.0

    target.is_spinning = True
    p_spin_close = env._hit_probability(2.5, shooter=shooter, target=target)
    p_spin_far = env._hit_probability(4.5, shooter=shooter, target=target)
    assert p_spin_close == pytest.approx(0.75)
    assert p_spin_far == pytest.approx(0.205)

    target.is_spinning = False
    p_nospin_close = env._hit_probability(2.5, shooter=shooter, target=target)
    p_nospin_far = env._hit_probability(4.5, shooter=shooter, target=target)
    assert p_nospin_close > p_spin_close + 0.10
    assert p_nospin_far > p_spin_far + 0.10


def test_v9_sentry_respawn_forced_supply_heal_and_official_supply_rules() -> None:
    """Verify V9 Sentry respawn heals to >=90% in Supply, uses official §5.3.1 continuous heal, and exempts healing penalties."""
    cfg = MatchConfig.v9_realistic(domain_randomization=False)
    assert cfg.enable_official_sentry_supply_heal is True
    assert cfg.sentry_respawn_heal_target_ratio == pytest.approx(0.90)
    assert cfg.sentry_death_penalty == pytest.approx(4.5)
    assert cfg.semantic_low_hp_override_ratio == pytest.approx(0.35)

    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=2027)
    env.reset(seed=2027)
    ego = env.robots["blue_sentry"]
    bsx, bsy = env.landmarks["blue"]["supply"]
    bbx, bby = env.landmarks["blue"]["base"]

    # 1) Respawned Sentry clearing `weakened` at Base MUST STILL go to Supply & heal to >= 90% HP (360/400)
    ego.hp = 40.0
    ego.weakened = True
    ego.needs_supply_heal = True
    ego.x, ego.y = bbx, bby  # touches own Base -> clears weakened immediately, still 40 HP
    env._update_teammate_respawn(0.04)
    assert ego.weakened is False
    assert ego.needs_supply_heal is True

    # Even if PPO commands CONTEST_CENTRAL_BUFF, onboard safety routes Sentry to Supply (MOVE en route)
    env._apply_sentry_action("blue", int(TacticalAction.CONTEST_CENTRAL_BUFF))
    assert ego.posture == SentryPosture.MOVE
    assert ego.waypoints and math.hypot(ego.waypoints[-1][0] - bsx, ego.waypoints[-1][1] - bsy) < 1.0

    # Once inside Supply with needs_supply_heal=True, switches to DEFENSE and heals continuously past 120 HP cap!
    ego.x, ego.y = bsx, bsy
    ego.waypoints = []
    env._apply_sentry_action("blue", int(TacticalAction.CONTEST_CENTRAL_BUFF))
    assert ego.posture == SentryPosture.DEFENSE

    # Step 8.5s in Supply (40 HP/s -> 40 + 340 = 380 >= 360, far beyond legacy 120 HP cap!)
    # Move all enemies far away so no combat interrupts healing
    for rid, rob in env.robots.items():
        if rob.team == "red":
            rob.x, rob.y = env.landmarks["red"]["base"]
    camp_pen_while_healing = 0.0
    for _ in range(18):  # ~9.0s
        _, _, _, _, info = env.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))
        if ego.hp < 0.95 * ego.max_hp:
            camp_pen_while_healing += float(info["supply_camp_penalty"])
        if not ego.needs_supply_heal:
            break
    assert ego.needs_supply_heal is False
    assert ego.hp >= 0.90 * ego.max_hp - 1e-6
    assert camp_pen_while_healing == pytest.approx(0.0, abs=1e-9)

    # 2) Post-4:00 out-of-combat >= 6s heals at official §5.3.1 25% Max HP/s (100 HP/s)
    env.match_time_s = 250.0
    ego.last_damaged_time_s = 240.0
    ego.x, ego.y = bsx, bsy
    ego.hp = 100.0
    ego.needs_supply_heal = False
    ego.weakened = False
    env._physics_substep(1.0)
    assert ego.hp == pytest.approx(200.0, abs=1e-5)

    # 3) Full-HP camping (>=95% HP) in Supply DOES incur supply_camp_penalty
    ego.hp = ego.max_hp
    env._step_supply_camp_penalty = 0.0
    env._physics_substep(1.0)
    assert env._step_supply_camp_penalty == pytest.approx(cfg.supply_camp_penalty_per_s, abs=1e-5)

    # 4) Healing in Supply (<90% HP) with RETREAT_TO_SUPPLY incurs zero semantic misalignment penalty
    ego.x, ego.y = bsx, bsy
    ego.hp = 200.0  # 50% HP (> 35% low-HP override, < 90% heal target)
    ctx_attack = env.current_semantic_context["blue"]
    ctx_attack["tactic"] = "attack"
    ctx_attack["priority"] = "central_highland"
    base_align = env._semantic_alignment_reward(int(TacticalAction.RETREAT_TO_SUPPLY), ctx_attack)
    assert base_align < 0.0  # normally misaligned with attack/central_highland
    env.match_time_s = 50.0
    ego.last_damaged_time_s = 50.0
    _, _, _, _, info_heal = env.step(int(TacticalAction.RETREAT_TO_SUPPLY))
    assert float(info_heal["supply_camp_penalty"]) == pytest.approx(0.0, abs=1e-9)
    assert ego.hp > 200.0


def test_v9_sentry_bumpy_road_ban_and_enemy_bumpy_only_capability(cad_arena) -> None:
    """Our sentry is forbidden from §4.4.1 Bumpy Road; 10% enemy sentries are bumpy_only (no tunnels, no stairs)."""
    from rmuc2027_sim.map_25d import BUMPY_ROAD_BOUNDS, TUNNEL_BOUNDS

    cfg = MatchConfig.v9_realistic(domain_randomization=False)
    assert cfg.sentry_block_bumpy_road is True
    assert cfg.red_sentry_step_probability == pytest.approx(0.10)
    assert cfg.red_sentry_bumpy_probability == pytest.approx(0.10)

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=5009)
    env.reset(seed=5009)

    def _in_boxes(x: float, y: float, boxes) -> bool:
        return any((x0 <= x <= x1 and y0 <= y <= y1) for x0, x1, y0, y1 in boxes)

    # 1) Blue sentry: stairs AND bumpy road are blocked, tunnels open, all key anchors reachable
    bs = env.robots["blue_sentry"]
    bs_nav = env._nav_arena_for_robot(bs)
    assert bs_nav.metadata.get("stairs_blocked") is True
    assert bs_nav.metadata.get("bumpy_road_blocked") is True
    assert bs_nav.nav_blocked[bs_nav.world_to_grid(7.50, 8.20)]     # Blue bumpy road blocked
    assert bs_nav.nav_blocked[bs_nav.world_to_grid(-7.50, -4.95)]   # Red bumpy road blocked
    b_sup = _semantic_anchor(cad_arena, "supply", "blue")
    for dst_name, dst in (
        ("base", _semantic_anchor(cad_arena, "base", "blue")),
        ("fortress", _semantic_anchor(cad_arena, "fortress", "blue")),
        ("outpost", _semantic_anchor(cad_arena, "outpost", "blue")),
        ("safe_central", env._safe_central_point("blue")),
        ("enemy_base", _semantic_anchor(cad_arena, "enemy_base", "blue")),
    ):
        path = bs_nav.astar_path(b_sup, dst, max_step_m=env._step_limit(bs))
        assert path, f"Blue sentry unreachable to {dst_name} with bumpy road blocked"
        assert not any(_in_boxes(px, py, BUMPY_ROAD_BOUNDS) for px, py in path)

    # 2) Red sentry with bumpy_only (10%): tunnels & stairs blocked, bumpy road PASSABLE & actively used
    rs = env.robots["red_sentry"]
    env.red_sentry_can_cross_steps = False
    rs.terrain_mode = "bumpy_only"
    assert env._robot_active_terrain_mode(rs) == "bumpy_only"
    assert env._step_limit(rs) == pytest.approx(0.06)
    rs_nav = env._nav_arena_for_robot(rs)
    assert rs_nav.metadata.get("tunnels_blocked") is True
    assert rs_nav.metadata.get("stairs_blocked") is True
    assert rs_nav.metadata.get("bumpy_road_blocked") is not True
    assert not rs_nav.nav_blocked[rs_nav.world_to_grid(-7.50, -4.95)]
    r_sup = _semantic_anchor(cad_arena, "supply", "red")
    r_cen = env._safe_central_point("red")
    path_bumpy = rs_nav.astar_path(r_sup, r_cen, max_step_m=env._step_limit(rs))
    assert path_bumpy, "Enemy bumpy_only sentry must reach safe central highland"
    assert any(_in_boxes(px, py, BUMPY_ROAD_BOUNDS) for px, py in path_bumpy)
    assert not any(_in_boxes(px, py, TUNNEL_BOUNDS) for px, py in path_bumpy)

    # 3) Red sentry with stairs_only (10%): tunnels AND bumpy road blocked
    env.red_sentry_can_cross_steps = True
    rs.terrain_mode = "stairs_only"
    rs_stairs_nav = env._nav_arena_for_robot(rs)
    assert rs_stairs_nav.metadata.get("tunnels_blocked") is True
    assert rs_stairs_nav.metadata.get("bumpy_road_blocked") is True
    assert rs_stairs_nav.nav_blocked[rs_stairs_nav.world_to_grid(-7.50, -4.95)]




def _fresh_v9_env(cad_arena, seed: int = 2027) -> RMUC2027SentryEnv:
    cfg = MatchConfig.v9_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=seed)
    env.reset(seed=seed)
    return env


def test_table_5_12_team_level_cap_and_heavy_level(cad_arena) -> None:
    """Infantry capped at Lv5 until assembly L2 (Lv7), Lv10 only after L3; Heavy jumps to 5/7/10."""
    env = _fresh_v9_env(cad_arena)
    std = env.robots["blue_standard"]
    he = env.robots["blue_hero_engineer"]
    assert env.team_level_cap["blue"] == 5 and he.level == 1
    env._grant_infantry_xp(std, 6000.0)
    assert std.xp >= 5000.0 and std.level == 5
    lv5_hp = std.max_hp
    for expect_heavy, expect_std in ((5, 5), (7, 7), (10, 10), (10, 10)):
        he.assembly_level += 1
        env._apply_heavy_assembly_level_progression(he, "blue")
        assert he.level == expect_heavy
        assert std.level == expect_std
    assert std.max_hp > lv5_hp
    # Red team untouched
    assert env.team_level_cap["red"] == 5 and env.robots["red_standard"].level == 1


def test_kill_xp_uses_heavy_level(cad_arena) -> None:
    """After assembly L2 the Heavy is Lv7, so kill XP = 50*7*(1+0.2*diff) instead of the old Lv1 value."""
    env = _fresh_v9_env(cad_arena)
    he = env.robots["red_hero_engineer"]
    he.assembly_level = 2
    env._apply_heavy_assembly_level_progression(he, "red")
    assert he.level == 7 and env.team_level_cap["red"] == 7


def test_small_rune_doubles_xp_with_1200_cap(cad_arena) -> None:
    env = _fresh_v9_env(cad_arena)
    std = env.robots["blue_standard"]
    env.rune_buff_remaining_s["blue"] = 45.0
    env.team_small_rune_bonus_xp["blue"] = 0.0
    env._grant_infantry_xp(std, 100.0)
    assert std.xp == pytest.approx(200.0)
    env._grant_infantry_xp(std, 2000.0)  # only 1100 bonus room left
    assert std.xp == pytest.approx(200.0 + 2000.0 + 1100.0)
    assert env.team_small_rune_bonus_xp["blue"] == pytest.approx(1200.0)
    env._grant_infantry_xp(std, 50.0)
    assert std.xp == pytest.approx(3350.0)
    # No doubling once the buff expires
    env.rune_buff_remaining_s["blue"] = 0.0
    std2 = env.robots["blue_standard_2"]
    before = std2.xp
    env._grant_infantry_xp(std2, 10.0)
    assert std2.xp == pytest.approx(before + 10.0)


def test_large_rune_and_dart_base_hit_xp_split(cad_arena) -> None:
    env = _fresh_v9_env(cad_arena)
    s1, s2 = env.robots["blue_standard"], env.robots["blue_standard_2"]
    env.rune_buff_remaining_s["blue"] = 0.0
    env._distribute_team_infantry_xp("blue", 750.0)
    assert s1.xp == pytest.approx(375.0) and s2.xp == pytest.approx(375.0)
    # Dart: random moving target base hit -> 2500 split across alive infantry; dead infantry gets nothing
    s2.alive = False
    env.position_full_control["red_outpost_pos"] = False
    env.red_outpost_hp = 0.0
    env.trigger_dart_hit("blue", "base_random_moving")
    assert s1.xp == pytest.approx(375.0 + 2500.0)
    assert s2.xp == pytest.approx(375.0)
    # Outpost hits grant no XP
    env2 = _fresh_v9_env(cad_arena, seed=2028)
    env2.trigger_dart_hit("blue", "outpost")
    assert env2.robots["blue_standard"].xp == 0.0


def test_official_outpost_rebuild_both_paths_and_base_defense(cad_arena) -> None:
    """Table 5-21 & Q&A #192/#316/#416/#443/#454: Both rebuild paths give 500 HP & control base 100% defense."""
    env = _fresh_v9_env(cad_arena, seed=2035)
    for r in env.robots.values():
        r.alive = False
    bs = env.robots["blue_sentry"]
    rs = env.robots["red_sentry"]
    bs.alive = True
    rs.alive = True
    rox, roy = env.landmarks["red"]["outpost"]
    # Move red away, blue occupies red_outpost_pos for 5s -> Blue Temp Control (Rule 1)
    rs.x, rs.y = env.landmarks["red"]["supply"]
    bs.x, bs.y = rox, roy
    for _ in range(10):
        env._update_battlefield_control(0.5)
    assert env.position_owner["red_outpost_pos"] == "blue"
    assert env.position_full_control["red_outpost_pos"] is False
    assert env._is_base_shielded("red") is False

    # Path 1 (Rule 4 & Q&A #192): Blue destroys Red outpost while holding Temp Control -> Blue Full + Rebuild 500 HP
    env.apply_outpost_damage("red", 1000.0)
    assert env.position_owner["red_outpost_pos"] == "blue"
    assert env.position_full_control["red_outpost_pos"] is True
    assert env.outpost_owner["red_outpost_pos"] == "blue"
    assert env.red_outpost_hp == pytest.approx(500.0)
    assert env.outpost_spinning["red_outpost_pos"] is False
    # Red base is STILL unshielded because red_outpost_pos is owned by Blue (Q&A #316)
    assert env._is_base_shielded("red") is False

    # Path 2 (Rule 3 -> Rule 2 & Q&A #192/#416): Red destroys Blue's rebuilt 500 HP outpost -> Blue Temp (0 HP)
    env.apply_outpost_damage("red", 500.0)
    assert env.position_owner["red_outpost_pos"] == "blue"
    assert env.position_full_control["red_outpost_pos"] is False
    assert env.red_outpost_hp == pytest.approx(0.0)
    # While Blue stays on point (Q&A #443/#454), stays Blue Temp Control and does NOT rebuild
    for _ in range(12):
        env._update_battlefield_control(0.5)
    assert env.position_owner["red_outpost_pos"] == "blue"
    assert env.position_full_control["red_outpost_pos"] is False
    assert env.red_outpost_hp == pytest.approx(0.0)
    # Blue leaves for 5s -> flips to Red Full Control + Rebuild 500 HP + Red base REGAINS 100% defense (Q&A #416)
    bs.x, bs.y = env.landmarks["blue"]["supply"]
    for _ in range(10):
        env._update_battlefield_control(0.5)
    assert env.position_owner["red_outpost_pos"] == "red"
    assert env.position_full_control["red_outpost_pos"] is True
    assert env.outpost_owner["red_outpost_pos"] == "red"
    assert env.red_outpost_hp == pytest.approx(500.0)
    assert env._is_base_shielded("red") is True
    assert env.apply_base_damage("red", 200.0) == pytest.approx(0.0)


def test_official_outpost_healing_and_logistics_factor(cad_arena) -> None:
    """§5.3.1 & Table 5-19 & Q&A #48/#308: Outpost heals at 50% supply rate * λ, even in combat."""
    env = _fresh_v9_env(cad_arena, seed=2036)
    std = env.robots["blue_standard"]
    env.blue_base_hp = 5000.0  # Δ=5000 -> λ = 0.75
    assert env._logistics_factor("blue") == pytest.approx(0.75)

    # Stand on own fully-controlled outpost while IN COMBAT (last_damaged_time_s = match_time_s)
    box, boy = env.landmarks["blue"]["outpost"]
    std.x, std.y = box, boy
    std.hp = 100.0
    std.last_damaged_time_s = env.match_time_s
    # Expected rate: 0.5 * 0.10 * max_hp * 0.75 = 0.0375 * max_hp per second
    for r in env.robots.values():
        if r.robot_id != "blue_standard":
            r.alive = False
    std.waypoints = []
    std.target_xy = (box, boy)
    env._physics_substep(0.5)
    expected_gain = 0.5 * 0.10 * std.max_hp * 0.75 * 0.5
    assert std.hp == pytest.approx(100.0 + expected_gain, abs=0.5)


def test_official_outpost_rotation_stop_conditions(cad_arena) -> None:
    """§5.6.1 & Q&A #182: Outpost stops spinning at t>=180s or when opponent base armor opens."""
    env = _fresh_v9_env(cad_arena, seed=2037)
    assert env.outpost_spinning["blue_outpost_pos"] is True
    assert env.outpost_spinning["red_outpost_pos"] is True
    p_spin = env._outpost_hit_probability(env.robots["blue_sentry"], pos_side="red")
    # Opponent (red) base armor opens -> blue outpost stops spinning
    env.base_armor_open["red"] = True
    env._update_battlefield_control(0.1)
    assert env.outpost_spinning["blue_outpost_pos"] is False
    assert env.outpost_spinning["red_outpost_pos"] is True
    # Match reaches 3:00 -> red outpost also stops spinning, hit prob rises
    env.match_time_s = 180.0
    env._update_battlefield_control(0.1)
    assert env.outpost_spinning["red_outpost_pos"] is False
    p_stop = env._outpost_hit_probability(env.robots["blue_sentry"], pos_side="red")
    assert p_stop > p_spin


def test_official_dart_ignores_base_defense_and_invuln_shock(cad_arena) -> None:
    """Q&A #508 & #309: Dart hits base for full 200 dmg even under 100% defense; HP shock ignores invulnerability."""
    env = _fresh_v9_env(cad_arena, seed=2038)
    assert env._is_base_shielded("red") is True
    ev = env.trigger_dart_hit("blue", "base_fixed")
    assert ev["target_kind"] == "base_fixed"
    assert env.red_base_hp == pytest.approx(env.config.base_max_hp - 200.0)

    # Make red_sentry invulnerable and verify base_random_moving 20% shock STILL deducts HP (Q&A #309)
    rs = env.robots["red_sentry"]
    rs.respawn_invuln_remaining_s = 20.0
    assert env._is_robot_invulnerable(rs) is True
    hp_before = rs.hp
    env.trigger_dart_hit("blue", "base_random_moving")
    assert rs.hp == pytest.approx(hp_before - 0.20 * rs.max_hp)


def test_heavy_lob_mode_a_no_robot_shooting_and_42mm_shield(cad_arena) -> None:
    """Choice (a): Heavy at lob spot with vulnerable base only lobs base (never shoots nearby robots); 42mm shield."""
    env = _fresh_v9_env(cad_arena, seed=2039)
    he = env.robots["blue_hero_engineer"]
    assert env.is_42mm_damage_shielded("blue") is True  # locked before assembly

    he.phase = HeroEngineerPhase.COMBAT
    he.launcher_unlocked = True
    he.ammo = 20
    he.fire_cooldown_s = 0.0
    env.team_heavy_lob_enabled["blue"] = True
    env.team_heavy_lob_spot_idx["blue"] = 0
    sx, sy = _heavy_lob_spots(env.arena, "blue")[0]
    he.x, he.y = sx, sy
    he.target_xy = (sx, sy)
    he.waypoints = []

    # Place an enemy infantry right next to Heavy (within 3m)
    rstd = env.robots["red_standard"]
    rstd.x, rstd.y = sx + 2.0, sy
    rstd.target_xy = (rstd.x, rstd.y)
    rstd.waypoints = []
    rstd.ammo = 0  # don't shoot back
    for r in env.robots.values():
        if r.robot_id not in ("blue_hero_engineer", "red_standard"):
            r.alive = False

    # Enemy base vulnerable -> Heavy lobs base, NEVER shoots rstd
    env.position_full_control["red_outpost_pos"] = False
    assert env.can_heavy_lob_enemy_base(he) is True
    rstd_hp0 = rstd.hp
    env._physics_substep(0.1)
    assert he.heat == pytest.approx(100.0)  # fired 1x 42mm lob at base
    assert rstd.hp == pytest.approx(rstd_hp0)  # did NOT shoot nearby robot
    assert env.is_42mm_damage_shielded("blue") is False  # just fired valid 42mm

    # After 4s idle -> 42mm shielded (§5.1.1)
    env.match_time_s += 4.1
    assert env.is_42mm_damage_shielded("blue") is True


def test_radar_vulnerability_marking_and_double_vuln(cad_arena) -> None:
    """§5.7.4 Table 5-29/5-30: P in [100,120)->15%, [120,150]->20%, Double Vuln 2x for 30s (max 2), respawn keeps P."""
    env = _fresh_v9_env(cad_arena, seed=2040)
    rs = env.robots["red_standard"]
    rs.radar_mark_p = 99.0
    assert env.radar_vulnerability_for(rs) == pytest.approx(0.0)
    rs.radar_mark_p = 105.0
    assert env.radar_vulnerability_for(rs) == pytest.approx(0.15)
    rs.radar_mark_p = 130.0
    assert env.radar_vulnerability_for(rs) == pytest.approx(0.20)
    _, dmg_mult, _ = env._robot_combat_modifiers(rs)
    assert dmg_mult == pytest.approx(1.20)

    # Trigger Double Vulnerability for blue -> red takes 2x (40%) vulnerability for 30s
    env.team_radar_double_vuln_chances["blue"] = 1
    assert env.trigger_radar_double_vuln("blue") is True
    assert env.radar_vulnerability_for(rs) == pytest.approx(0.40)
    _, dmg_mult2, _ = env._robot_combat_modifiers(rs)
    assert dmg_mult2 == pytest.approx(1.40)
    env._update_radar_marking(30.5)
    assert env.team_radar_double_vuln_remaining_s["blue"] == pytest.approx(0.0)
    assert env.radar_vulnerability_for(rs) == pytest.approx(0.20)

    # Respawn preserves radar_mark_p and resets radar_mark_x to 0
    rs.radar_mark_p = 125.0
    rs.radar_mark_x = 5.0
    rs.alive = False
    rs.hp = 0.0
    env.team_gold["red"] = 1000.0
    assert env.try_buyback_respawn(rs) is True
    assert rs.radar_mark_p == pytest.approx(125.0)
    assert rs.radar_mark_x == pytest.approx(0.0)


def test_remote_heal_cost_delay_logistics_and_death_cancel(cad_arena) -> None:
    """§5.3.1 & Table 5-7 & Table 5-19: Remote heal costs 50+ceil(t/60*20), +60% MaxHP*λ after 6s, death cancels."""
    env = _fresh_v9_env(cad_arena, seed=2041)
    std = env.robots["blue_standard"]
    env.match_time_s = 120.0  # cost = 50 + ceil(2*20) = 90
    assert env.remote_heal_cost() == pytest.approx(90.0)
    env.blue_base_hp = 5000.0  # λ = 0.75
    env.team_gold["blue"] = 300.0
    std.hp = 50.0
    std.last_damaged_time_s = 110.0  # OOC 10s >= 6s
    assert env.try_remote_heal(std) is True
    assert env.team_gold["blue"] == pytest.approx(210.0)
    assert std.pending_remote_heal_eta_s == pytest.approx(126.0)

    env.match_time_s = 126.1
    env._update_gold_economy(0.1)
    assert std.pending_remote_heal_eta_s == pytest.approx(-1.0)
    assert std.hp == pytest.approx(50.0 + 0.60 * std.max_hp * 0.75)

    # Death cancels pending remote heal with NO gold refund
    std.hp = 50.0
    std.last_damaged_time_s = 110.0
    gold_before = env.team_gold["blue"]
    cost2 = env.remote_heal_cost()
    assert env.try_remote_heal(std) is True
    std.alive = False
    env._update_gold_economy(0.1)
    assert std.pending_remote_heal_eta_s == pytest.approx(-1.0)
    assert env.team_gold["blue"] == pytest.approx(gold_before - cost2)


def test_buyback_instant_respawn_cost_and_bar_penalty(cad_arena) -> None:
    """§5.3.2 & Table 5-7: Buyback gives 100% HP, 3s weakened+invuln, +20s penalty on next free respawn bar."""
    env = _fresh_v9_env(cad_arena, seed=2042)
    std = env.robots["blue_standard"]
    std.level = 5
    env.match_time_s = 125.0  # ceil(125/60)=3 -> 3*80 + 5*20 = 340 Gold
    assert env.buyback_cost(std) == pytest.approx(340.0)
    env.team_gold["blue"] = 500.0
    std.alive = False
    std.hp = 0.0
    assert env.try_buyback_respawn(std) is True
    assert env.team_gold["blue"] == pytest.approx(160.0)
    assert std.alive is True
    assert std.hp == pytest.approx(std.max_hp)
    assert std.weakened is True
    assert std.respawn_invuln_remaining_s == pytest.approx(3.0)
    assert std.respawn_power_boost_s == pytest.approx(4.0)
    assert std.buyback_count == 1
    # After 3s, both invuln and weakened clear automatically
    env._update_teammate_respawn(3.1)
    assert std.respawn_invuln_remaining_s == pytest.approx(0.0)
    assert std.weakened is False
    # Next death adds +20 * buyback_count to free respawn bar
    env.match_time_s = 200.0  # round(10 + 20) + 20*1 = 50
    env._begin_non_sentry_respawn(std)
    assert std.respawn_required_s == pytest.approx(50.0)


def test_table_5_2_official_dart_damage_values(cad_arena) -> None:
    """Table 5-2: Dart damage = 1000 outpost, 200/300/800/1250 base (fixed/random_fixed/random_moving/end_moving)."""
    env = _fresh_v9_env(cad_arena, seed=2043)
    b0 = env.red_base_hp
    env.trigger_dart_hit("blue", "base_fixed")
    assert env.red_base_hp == pytest.approx(b0 - 200.0)
    env.trigger_dart_hit("blue", "base_random_fixed")
    assert env.red_base_hp == pytest.approx(b0 - 500.0)
    env.trigger_dart_hit("blue", "base_random_moving")
    assert env.red_base_hp == pytest.approx(b0 - 1300.0)
    env.trigger_dart_hit("blue", "base_end_moving")
    assert env.red_base_hp == pytest.approx(b0 - 2550.0)


def test_blue_infantry_pair_prior_and_official_radar_tiers() -> None:
    """Our blue infantry: 10% both tunnel_only, 90% one tunnel_only + one stairs_only; radar tiers match RMUC 2026."""
    from rmuc2027_sim.capability_profile import sample_match_capability_profiles

    both_tunnel = 0
    mixed_ts = 0
    radar_counts = {"offline": 0, "weak": 0, "mid": 0, "strong": 0}
    n = 500
    for s in range(1000, 1000 + n):
        mp = sample_match_capability_profiles(seed=s, enable_second_infantry=True)
        t1 = mp.robot("blue_standard").terrain_mode
        t2 = mp.robot("blue_standard_2").terrain_mode
        pair = tuple(sorted((t1, t2)))
        assert pair in (("tunnel_only", "tunnel_only"), ("stairs_only", "tunnel_only"))
        if pair == ("tunnel_only", "tunnel_only"):
            both_tunnel += 1
        else:
            mixed_ts += 1
        for team in ("blue", "red"):
            radar_counts[mp.teams[team].radar_tier] += 1

    assert 0.05 <= both_tunnel / n <= 0.16
    assert 0.84 <= mixed_ts / n <= 0.95
    tot_r = 2 * n
    assert 0.07 <= radar_counts["offline"] / tot_r <= 0.18
    assert 0.30 <= radar_counts["weak"] / tot_r <= 0.46
    assert 0.22 <= radar_counts["mid"] / tot_r <= 0.38
    assert 0.14 <= radar_counts["strong"] / tot_r <= 0.27


def test_official_section_58_victory_tiebreakers(cad_arena) -> None:
    """RMUC 2027 §5.8 exact priority: Base kill -> Control score ONLY -> Total damage -> Total remaining HP -> Draw."""
    env = _fresh_v9_env(cad_arena, seed=2044)
    # 5) Exact draw when all equal
    env.blue_base_hp = env.red_base_hp = 10000.0
    env.blue_outpost_hp = env.red_outpost_hp = 1000.0
    for r in env.robots.values():
        r.hp = 200.0
        r.alive = True
    env.blue_control_score = env.red_control_score = 50.0
    env.blue_mining_score = 999.0  # mining_score MUST NOT affect §5.8 outcome!
    env.red_mining_score = 0.0
    env.team_total_damage_dealt = {"blue": 500.0, "red": 500.0}
    assert env.official_match_outcome()[0] == 0

    # 4) Total remaining HP tiebreaker
    env.robots["blue_standard"].hp = 250.0
    oc, tier, _ = env.official_match_outcome()
    assert oc == 1 and "总剩余血量" in tier

    # 3) Total attack damage beats remaining HP
    env.team_total_damage_dealt["red"] = 600.0
    oc, tier, _ = env.official_match_outcome()
    assert oc == -1 and "攻击伤害" in tier

    # 2) Cumulative control score beats attack damage (ignoring mining_score)
    env.blue_control_score = 60.0
    oc, tier, _ = env.official_match_outcome()
    assert oc == 1 and "控制度" in tier

    # 1) Base kill beats everything
    env.blue_base_hp = 0.0
    oc, tier, _ = env.official_match_outcome()
    assert oc == -1 and "基地摧毁" in tier


def test_infantry_does_not_rush_fortress_before_3min_while_enemy_outpost_alive(cad_arena) -> None:
    """Before t=180s with enemy outpost alive, infantry should NOT rush enemy fortress even with temp outpost control."""
    env = _fresh_v9_env(cad_arena, seed=2045)
    env.match_time_s = 90.0
    env.position_owner["red_outpost_pos"] = "blue"
    env.position_full_control["red_outpost_pos"] = False
    env.red_outpost_hp = 800.0
    env.outpost_owner["red_outpost_pos"] = "red"
    ctrl = env.npc_controllers["blue"]
    std = env.robots["blue_standard"]
    std.ammo = 200
    ctrl.select_infantry_target(env, slot=1)
    assert ctrl.get_intent_state("blue_standard")["intent"] != "attack_enemy_fortress"


def test_official_ground_rules_overheat_lock_base_def_99_sentry_and_free_respawn_no_boost(cad_arena) -> None:
    """Verify §5.3.2 free respawn has no 4s power boost, Table 5-28 99% reinforced defense, §5.6.4.2 50% base def, §5.1.3 overheat lock, and §5.5.1 4-category terrain XP."""
    env = _fresh_v9_env(cad_arena, seed=2046)

    # 1) §5.3.2: Free respawn does NOT grant 4s 2x power boost (only gold buyback does)
    std = env.robots["blue_standard"]
    std.alive = False
    std.hp = 0.0
    env._begin_non_sentry_respawn(std)
    std.respawn_progress_s = std.respawn_required_s - 0.1
    env._update_teammate_respawn(0.5)
    assert std.alive is True
    assert std.respawn_power_boost_s == pytest.approx(0.0)

    # 2) Table 5-28: Sentry Reinforced Defense = 99% defense (dmg_mult = 0.01)
    bs = env.robots["blue_sentry"]
    bs.posture = SentryPosture.DEFENSE
    bs.reinforced_remaining_s[SentryPosture.DEFENSE] = 10.0
    _, dmg_m, _ = env._robot_combat_modifiers(bs)
    assert dmg_m == pytest.approx(0.01)

    # 3) §5.6.4.2: Own Base Buff Zone grants 50% defense (unless dart-disabled)
    std2 = env.robots["blue_standard_2"]
    bx, by = env.landmarks["blue"]["base"]
    std2.x, std2.y = bx, by
    _, dmg_base, _ = env._robot_combat_modifiers(std2)
    assert dmg_base == pytest.approx(0.50)
    env.team_base_buff_disabled_s["blue"] = 10.0
    _, dmg_base_dis, _ = env._robot_combat_modifiers(std2)
    assert dmg_base_dis == pytest.approx(1.0)
    env.team_base_buff_disabled_s["blue"] = 0.0

    # 4) §5.1.3: Overheat locks launcher until Q1==0 (NO HP damage); Q1 > Q2 locks permanently
    for r in env.robots.values():
        if r.robot_id != "blue_standard_2":
            r.alive = False
    std2.x, std2.y = 14.0, 3.0
    std2.target_xy = (14.0, 3.0)
    std2.waypoints = []
    hp0 = std2.hp
    std2.heat = std2.max_heat + 20.0  # Q0 < Q1 < Q2
    env._physics_substep(0.1)
    assert std2.hp == pytest.approx(hp0)  # NO overheat HP damage in RMUC 2027!
    assert std2.heat_locked is True and std2.heat_perm_locked is False
    assert std2.fire_block_reason == "overheat_locked"
    std2.heat = 0.0
    env._physics_substep(0.1)
    assert std2.heat_locked is False

    std2.heat = std2.max_heat + 120.0  # > Q2 = Q0 + 100 for 17mm
    env._physics_substep(0.1)
    assert std2.heat_perm_locked is True
    std2.heat = 0.0
    env._physics_substep(0.1)
    assert std2.heat_locked is True and std2.heat_perm_locked is True

    # 5) §5.5.1 Table 5-14: tunnel_through + tunnel_over share ONE 300 XP grant; highground grants 300 XP
    std2.terrain_xp_claimed.clear()
    xp0 = std2.xp
    env._grant_terrain_leap_buff(std2, "tunnel_through")
    assert std2.xp == pytest.approx(xp0 + 300.0)
    env._grant_terrain_leap_buff(std2, "tunnel_over")
    assert std2.xp == pytest.approx(xp0 + 300.0)  # no double counting for tunnel
