"""Commit B regression tests for V13 independent switches & RMUL/RMUC aligned physics table."""

from __future__ import annotations

import math

import pytest

from rmuc2027_sim.capability_profile import aligned_robot_physics_spec
from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    load_default_arena,
)


@pytest.fixture(scope="module")
def cad_arena():
    return load_default_arena()


def test_v13_aligned_physics_specs_and_separate_mass_vs_collision_weight(cad_arena):
    """Verify RMUL/RMUC aligned physics table: Infantry 75W=1.93, Heavy uninstalled vs installed, separate mass_kg."""
    inf_75 = aligned_robot_physics_spec("standard", 75.0)
    assert inf_75.collision_radius_m == pytest.approx(0.28)
    assert inf_75.mass_kg == pytest.approx(18.0)
    assert inf_75.collision_mass_weight == pytest.approx(1.0)
    assert inf_75.nominal_speed_mps == pytest.approx(1.93)
    assert inf_75.max_accel_mps2 == pytest.approx(1.85)
    assert inf_75.braking_accel_mps2 == pytest.approx(1.50)

    he_un = aligned_robot_physics_spec("hero_engineer", 50.0, barrel_installed=False)
    assert he_un.collision_radius_m == pytest.approx(0.32)
    assert he_un.mass_kg == pytest.approx(24.0)
    assert he_un.collision_mass_weight == pytest.approx(2.0)
    assert he_un.nominal_speed_mps == pytest.approx(1.32)
    assert he_un.max_accel_mps2 == pytest.approx(1.25)
    assert he_un.braking_accel_mps2 == pytest.approx(1.20)
    assert he_un.max_spin_rad_s == pytest.approx(0.0)

    he_in = aligned_robot_physics_spec("hero_engineer", 50.0, barrel_installed=True)
    assert he_in.collision_radius_m == pytest.approx(0.36)
    assert he_in.mass_kg == pytest.approx(30.0)
    assert he_in.collision_mass_weight == pytest.approx(2.5)
    assert he_in.nominal_speed_mps == pytest.approx(1.15)
    assert he_in.max_accel_mps2 == pytest.approx(1.00)
    assert he_in.braking_accel_mps2 == pytest.approx(1.05)
    assert he_in.target_hit_bonus == pytest.approx(1.28)


def test_v13_heavy_barrel_mount_updates_radius_mass_speed_and_resolves_overlap(cad_arena):
    """Mounting 42mm barrel transitions Heavy 0.32m/24kg/1.32m/s -> 0.36m/30kg/1.15m/s and resolves overlap."""
    cfg = MatchConfig.v13_imca_aligned(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=201)
    he = env.robots["blue_hero_engineer"]
    std = env.robots["blue_standard"]

    assert he.phase == HeroEngineerPhase.MINING
    assert env._robot_collision_radius(he) == pytest.approx(0.32)
    assert env._robot_collision_mass(he) == pytest.approx(2.0)
    assert he.mass_kg == pytest.approx(24.0)
    assert he.speed_mps == pytest.approx(1.32)

    # Place infantry right at 0.61m (> 0.32 + 0.28 = 0.60, but < 0.36 + 0.28 = 0.64)
    he.x, he.y = 8.0, 2.0
    std.x, std.y = 8.61, 2.0
    he.phase = HeroEngineerPhase.MOUNTING_BARREL
    env._finalize_heavy_barrel_mount(he)

    assert he.phase == HeroEngineerPhase.COMBAT
    assert env._robot_collision_radius(he) == pytest.approx(0.36)
    assert env._robot_collision_mass(he) == pytest.approx(2.5)
    assert he.mass_kg == pytest.approx(30.0)
    assert he.speed_mps == pytest.approx(1.15)
    # Overlap induced by 0.32 -> 0.36m radius expansion must be depenetrated immediately
    assert math.hypot(he.x - std.x, he.y - std.y) >= 0.36 + 0.28 - 1e-3


def test_v13_independent_switches_keep_v12_backward_compatible(cad_arena):
    """Verify V12.9 keeps all 3 V13 switches OFF, and V13 chase switch respects visibility masking."""
    cfg_v12 = MatchConfig.v12_imca_preheal(domain_randomization=False)
    assert cfg_v12.enable_v13_aligned_physics is False
    assert cfg_v12.enable_v13_tactical_chase is False
    assert cfg_v12.enable_v13_active_push_reward is False

    cfg_v13 = MatchConfig.v13_imca_aligned(domain_randomization=False, radar_comms_probability=1.0)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg_v13, seed=202)
    env.match_time_s = 60.0
    bs = env.robots["blue_sentry"]
    bs.x, bs.y, bs.z = 5.5, 2.0, 0.0
    ri = env.robots["red_standard"]
    ri.x, ri.y, ri.z = 3.2, 2.0, 0.0  # visible 2.3m away on pure legal flat floor
    ri.hp = 20.0
    env.robots["red_hero_engineer"].phase = HeroEngineerPhase.MINING
    env.team_has_radar_comms["blue"] = True
    env.team_radar_info_wave_active["blue"] = True

    tgt_vis = env._resolve_tactical_target("blue", int(TacticalAction.HARASS_ENEMY_MINER))
    assert math.hypot(tgt_vis[0] - ri.x, tgt_vis[1] - ri.y) < 0.25

    # Under comms dropout & out of LOS (>6.5m), hidden low-HP enemy must NOT be chased!
    env.team_has_radar_comms["blue"] = False
    ri.x, ri.y = -4.5, 4.5  # >10m away, hidden, distinct from invade_pt
    tgt_hidden = env._resolve_tactical_target("blue", int(TacticalAction.HARASS_ENEMY_MINER))
    assert math.hypot(tgt_hidden[0] - ri.x, tgt_hidden[1] - ri.y) > 0.50
