"""Comprehensive regression tests for RMUC 2027 V8 realistic physics & combat rules."""
from __future__ import annotations

import math

import pytest

from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    SyntheticArena25D,
    _semantic_anchor,
    load_default_arena,
)
from rmuc2027_sim.opponents import make_opponent
from rmuc2027_sim.semantic_queue import semantic_schema_metadata, validate_semantic_schema


def test_central_rune_obstacle_blocks_cross_center_shots_on_real_cad():
    cfg = MatchConfig.v8_realistic()
    env = RMUC2027SentryEnv(config=cfg, seed=1)
    env.reset(seed=1)
    cy = 0.5 * (env.arena.y_min + env.arena.y_max)
    # Shot across the central rune obstacle at sentry gun height (~0.97m) MUST be blocked now
    assert env.arena.line_of_sight_3d((-2.5, cy, 0.97), (2.5, cy, 0.97)) is False
    assert env.arena.line_of_sight_3d((-1.8, cy - 1.2, 0.97), (1.8, cy + 1.2, 0.97)) is False


def test_v8_dynamic_hit_probability_curve_and_motion_penalties():
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=11)
    env.reset(seed=11)

    shooter = env.robots["blue_sentry"]
    target = env.robots["red_sentry"]
    shooter.vx = shooter.vy = shooter.irregular_motion_score = 0.0
    target.vx = target.vy = target.irregular_motion_score = 0.0

    # 1m-3m stationary = 75% (inclusive of 3.0m)
    assert env._hit_probability(1.5, shooter=shooter, target=target) == pytest.approx(0.75)
    assert env._hit_probability(3.0, shooter=shooter, target=target) == pytest.approx(0.75)
    # 3m-6.5m preserves original 27% -> 14% curve
    assert env._hit_probability(4.5, shooter=shooter, target=target) == pytest.approx(0.205, abs=1e-4)
    assert env._hit_probability(6.2, shooter=shooter, target=target) == pytest.approx(0.14, abs=1e-4)

    # Target moving only
    p_still = env._hit_probability(2.0, shooter=shooter, target=target)
    target.vx = 2.0
    p_target_mv = env._hit_probability(2.0, shooter=shooter, target=target)
    assert p_target_mv < p_still

    # Shooter moving only
    target.vx = 0.0
    shooter.vx = 2.0
    p_shooter_mv = env._hit_probability(2.0, shooter=shooter, target=target)
    assert p_shooter_mv < p_still

    # Both moving -> strictly lower than either moving alone
    target.vx = 2.0
    p_both_mv = env._hit_probability(2.0, shooter=shooter, target=target)
    assert p_both_mv < min(p_target_mv, p_shooter_mv)

    # Irregular motion -> strictly lower still
    target.irregular_motion_score = 0.9
    p_irregular = env._hit_probability(2.0, shooter=shooter, target=target)
    assert p_irregular < p_both_mv


def test_all_roles_outpost_attack_36deg_pitch_5p5m_max_85pct_half_firerate():
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=22)
    env.reset(seed=22)

    ox, oy = _semantic_anchor(env.arena, "outpost", "red")
    # Check 36-deg minimum range calculation at flat ground (z=0): (1.62 - 0.55) / tan(36 deg) ~= 1.4727m
    d_min = env.outpost_min_range_m(0.0)
    assert d_min == pytest.approx((1.62 - 0.55) / math.tan(math.radians(36.0)), abs=1e-4)
    # Higher elevation reduces minimum range
    assert env.outpost_min_range_m(0.4) < d_min

    # Test sentry, infantry, and combat heavy robot all obey [d_min, 5.5m]
    for rid in ("blue_sentry", "blue_standard", "blue_hero_engineer"):
        r = env.robots[rid]
        if rid == "blue_hero_engineer":
            r.phase = HeroEngineerPhase.COMBAT
        r.z = 0.0
        # Too close (< d_min -> exceeds 36 deg pitch)
        r.x, r.y = ox - (d_min - 0.2), oy
        assert env.can_attack_enemy_outpost(r) is False
        # Too far (> 5.5m)
        r.x, r.y = ox - 5.8, oy
        assert env.can_attack_enemy_outpost(r) is False
        # Inside valid ring [d_min, 5.5m]
        r.x, r.y = ox - 3.0, oy
        assert env.can_attack_enemy_outpost(r) is True
        # Base outpost hit prob is 85% when stationary
        r.vx = r.vy = r.irregular_motion_score = 0.0
        assert env._outpost_hit_probability(r) == pytest.approx(0.85)

    # Verify firing at outpost halves fire rate (2x cooldown) and reduces red_outpost_hp
    for rid, r in env.robots.items():
        if r.team == "red":
            r.alive = False
    std = env.robots["blue_standard"]
    std.x, std.y, std.z = ox - 3.0, oy, 0.0
    std.fire_cooldown_s = 0.0
    std.heat = 0.0
    initial_hp = env.red_outpost_hp
    env._physics_substep(0.04)
    # Fire cooldown should be 2x fire_interval_s (half fire rate)
    assert std.fire_cooldown_s == pytest.approx(std.fire_interval_s * 2.0, abs=1e-4)
    # Run several substeps to ensure outpost takes damage
    for _ in range(50):
        env._physics_substep(0.04)
    assert env.red_outpost_hp < initial_hp


def test_heavy_and_infantry_do_not_stall_or_pile_up_on_real_cad():
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=load_default_arena(), config=cfg, opponent_policy=make_opponent("kite"), seed=720007)
    env.reset(seed=720007)

    heavy_b_positions = []
    heavy_r_positions = []
    for _ in range(40):  # ~20s
        _, _, term, trunc, _ = env.step(0)
        heavy_b_positions.append((env.robots["blue_hero_engineer"].x, env.robots["blue_hero_engineer"].y))
        heavy_r_positions.append((env.robots["red_hero_engineer"].x, env.robots["red_hero_engineer"].y))
        if term or trunc:
            break

    # Both heavy robots must travel significant distance during mining shuttle (not frozen)
    dist_b = sum(math.hypot(x2 - x1, y2 - y1) for (x1, y1), (x2, y2) in zip(heavy_b_positions, heavy_b_positions[1:]))
    dist_r = sum(math.hypot(x2 - x1, y2 - y1) for (x1, y1), (x2, y2) in zip(heavy_r_positions, heavy_r_positions[1:]))
    assert dist_b > 5.0, f"Blue heavy barely moved: {dist_b:.2f}m"
    assert dist_r > 5.0, f"Red heavy barely moved: {dist_r:.2f}m"

    # Infantry 1 and 2 must not overlap onto the same point
    s1, s2 = env.robots["blue_standard"], env.robots["blue_standard_2"]
    if s1.alive and s2.alive:
        assert math.hypot(s1.x - s2.x, s1.y - s2.y) > 0.5


def test_semantic_schema_metadata_validation():
    meta = semantic_schema_metadata()
    validate_semantic_schema(meta)
    bad = dict(meta)
    bad["tactics"] = list(reversed(meta["tactics"]))
    with pytest.raises(ValueError):
        validate_semantic_schema(bad)
