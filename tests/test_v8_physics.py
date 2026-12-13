"""Comprehensive regression tests for RMUC 2027 V8 realistic physics & combat rules."""
from __future__ import annotations

import math

import pytest

from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    SentryPosture,
    SyntheticArena25D,
    _heavy_lob_spots,
    _objective_physical_center,
    _semantic_anchor,
    load_default_arena,
)
from rmuc2027_sim.opponents import make_opponent
from rmuc2027_sim.semantic_queue import (
    PRESET_TACTIC_NAMES,
    build_preset_queue,
    load_semantic_queue_json,
    save_semantic_queue_json,
    semantic_schema_metadata,
    validate_semantic_schema,
)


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

    ox, oy = _objective_physical_center(env.arena, "outpost", "red")
    # Heavy 42mm fire interval = 700ms (0.7s) in V8 realistic config
    assert env.robots["blue_hero_engineer"].fire_interval_s == pytest.approx(0.7, abs=1e-4)
    # Check 36-deg (sentry 0.45m / infantry 0.42m) vs 39-deg (heavy 0.55m) min range at z=0
    d_min_sentry = env.outpost_min_range_m(0.0, role="sentry")
    d_min_inf = env.outpost_min_range_m(0.0, role="standard")
    d_min_heavy = env.outpost_min_range_m(0.0, role="hero_engineer")
    assert d_min_sentry == pytest.approx((1.62 - 0.45) / math.tan(math.radians(36.0)), abs=1e-4)
    assert d_min_inf == pytest.approx((1.62 - 0.42) / math.tan(math.radians(36.0)), abs=1e-4)
    assert d_min_heavy == pytest.approx((1.62 - 0.55) / math.tan(math.radians(39.0)), abs=1e-4)
    assert d_min_heavy < d_min_sentry < d_min_inf
    # Between heavy d_min (~1.32m) and sentry d_min (~1.61m): heavy (39 deg) can hit outpost, sentry (36 deg) cannot!
    env.robots["blue_hero_engineer"].phase = HeroEngineerPhase.COMBAT
    env.robots["blue_hero_engineer"].x, env.robots["blue_hero_engineer"].y, env.robots["blue_hero_engineer"].z = ox - 1.45, oy, 0.0
    env.robots["blue_sentry"].x, env.robots["blue_sentry"].y, env.robots["blue_sentry"].z = ox - 1.45, oy, 0.0
    assert env.can_attack_enemy_outpost(env.robots["blue_hero_engineer"]) is True
    assert env.can_attack_enemy_outpost(env.robots["blue_sentry"]) is False
    # Higher elevation reduces minimum range
    assert env.outpost_min_range_m(0.4, role="sentry") < d_min_sentry

    # Test sentry, infantry, and combat heavy robot all obey [d_min, 5.5m]
    for rid in ("blue_sentry", "blue_standard", "blue_hero_engineer"):
        r = env.robots[rid]
        if rid == "blue_hero_engineer":
            r.phase = HeroEngineerPhase.COMBAT
        r.z = 0.0
        d_min = env.outpost_min_range_m(0.0, role=r.role)
        # Too close (< d_min -> exceeds role max pitch)
        r.x, r.y = ox - (d_min - 0.15), oy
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


def test_offline_no_radar_preset_queues_work_in_v8_env():
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=505)
    for preset in PRESET_TACTIC_NAMES:
        q = build_preset_queue(preset, team="blue")
        env.set_semantic_queue("blue", q)
        obs, info = env.reset(seed=505)
        assert obs.shape == (131,)
        assert info["semantic_context"] is not None
        assert info["semantic_queue_status"] == "running"


def test_official_cad_outpost_fortress_coordinates_and_asymmetric_3d_los():
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=load_default_arena(), config=cfg, seed=101)
    env.reset(seed=101)

    # Verify official CAD physical Outpost & Fortress centers + cached central LOS view
    assert _objective_physical_center(env.arena, "outpost", "blue") == pytest.approx((3.09, 5.50), abs=0.05)
    assert _objective_physical_center(env.arena, "outpost", "red") == pytest.approx((-3.09, -2.25), abs=0.05)
    env2 = RMUC2027SentryEnv(arena=load_default_arena(), config=cfg, seed=101)
    assert env.arena is env2.arena
    assert env._heavy_nav_arena is env2._heavy_nav_arena
    assert env.landmarks["blue"]["fortress"][0] == pytest.approx(7.43, abs=0.10)
    assert env.landmarks["red"]["fortress"][0] == pytest.approx(-7.43, abs=0.10)

    # Asymmetric 3D LOS & pitch check on flat vs elevated (SyntheticArena25D has flat elevation controllable)
    s_env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=102)
    s_env.reset(seed=102)
    high = s_env.robots["blue_sentry"]
    low = s_env.robots["red_sentry"]
    # High robot z=0.30 (gun=0.75) vs low robot z=0.00 (armor=0.22), horizontal distance 1.0m:
    # High->Low pitch = atan2(0.22 - 0.75, 1.0) = -27.9 deg (< -20 deg down limit -> BLOCKED!)
    # Low->High pitch = atan2(0.52 - 0.45, 1.0) = +4.0 deg (within [-20, 36] -> CLEAR!)
    high.x, high.y, high.z = 5.0, 5.0, 0.30
    low.x, low.y, low.z = 6.0, 5.0, 0.00
    assert s_env._has_robot_los(high, low) is False
    assert s_env._has_robot_los(low, high) is True


def test_heavy_base_lobbing_spots_plus10pct_and_3step_stairs_climb():
    cfg = MatchConfig.v8_realistic(domain_randomization=False, heavy_lob_probability=1.0)
    env = RMUC2027SentryEnv(arena=load_default_arena(), config=cfg, seed=303)
    env.reset(seed=303)

    # Verify Heavy A* can climb 3-step stairs onto 制高点 while Sentry cannot
    hm = env._heavy_nav_arena
    assert hm.astar_path(env.landmarks["red"]["base"], (-12.00, 6.00)) is not None
    assert hm.astar_path(env.landmarks["blue"]["base"], (12.00, -2.75)) is not None
    assert env.arena.astar_path(env.landmarks["red"]["base"], (-12.00, 6.00)) is None

    # Verify +10% upgraded hit rates at all 3 symmetric spots (R1~75%, R2~79%, R3~19%)
    red_he = env.robots["red_hero_engineer"]
    blue_he = env.robots["blue_hero_engineer"]
    red_he.phase = HeroEngineerPhase.COMBAT
    blue_he.phase = HeroEngineerPhase.COMBAT
    red_he.vx = red_he.vy = blue_he.vx = blue_he.vy = 0.0

    r_spots = _heavy_lob_spots(env.arena, "red")
    b_spots = _heavy_lob_spots(env.arena, "blue")
    expected_probs = (0.752, 0.787, 0.191)
    for idx, exp_p in enumerate(expected_probs):
        red_he.x, red_he.y = r_spots[idx]
        blue_he.x, blue_he.y = b_spots[idx]
        pr = env._heavy_base_lob_hit_probability(red_he)
        pb = env._heavy_base_lob_hit_probability(blue_he)
        assert pr == pytest.approx(exp_p, abs=0.015)
        assert pb == pytest.approx(exp_p, abs=0.015)

    # On 制高点 (R3), heavy gets 50% defense buff
    red_he.x, red_he.y, red_he.z = (-12.00, 6.00, 0.40)
    assert env._is_on_own_highground(red_he) is True
    _, dmg_mult, _ = env._robot_combat_modifiers(red_he)
    assert dmg_mult == pytest.approx(0.50)

    # Base lobbing blocked while enemy outpost has Full Control, deals 200 dmg once Full Control is lost
    env.team_heavy_lob_enabled["red"] = True
    env.team_heavy_lob_spot_idx["red"] = 0
    red_he.ammo = 20
    red_he.x, red_he.y, red_he.z = r_spots[0][0], r_spots[0][1], 0.0
    red_he.target_xy = r_spots[0]
    red_he.waypoints = []
    assert env.can_heavy_lob_enemy_base(red_he) is False
    env.position_full_control["blue_outpost_pos"] = False
    assert env.can_heavy_lob_enemy_base(red_he) is True
    # Clear blue robots so red_he lobs freely at blue base
    for rid, r in env.robots.items():
        if r.team == "blue":
            r.alive = False
    init_base = env.blue_base_hp
    for _ in range(80):  # 3.2s -> ~4 shots at 75% hit rate
        env._physics_substep(0.04)
    assert env.blue_base_hp < init_base


def test_bidirectional_fortress_capture_base_bloom_and_defender_buff():
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=404)
    env.reset(seed=404)

    # Test RED capturing BLUE Fortress (bidirectional: enemy invading our fortress!)
    bfx, bfy = env.landmarks["blue"]["fortress"]
    red_inf = env.robots["red_standard"]
    blue_inf = env.robots["blue_standard"]
    # Move all others far away
    for r in env.robots.values():
        r.x, r.y = 1.0, 1.0
    red_inf.x, red_inf.y = bfx, bfy

    # Before 180s or before blue_outpost_pos flipped -> cannot capture
    env.match_time_s = 120.0
    env._update_fortress_mechanics(0.5)
    assert env.fortress_attack_progress_s["blue"] == 0.0

    # At 185s + blue_outpost_pos owned by red -> active capture + 100% vulnerability!
    env.match_time_s = 185.0
    env.position_owner["blue_outpost_pos"] = "red"
    env.position_full_control["blue_outpost_pos"] = False
    env._update_fortress_mechanics(2.0)
    assert env.fortress_attack_progress_s["blue"] == pytest.approx(2.0)
    # Official §5.6.4.1 Example 2: 25% large rune defense + 100% enemy fortress vuln = 1.75x dmg (75% vuln)
    env.large_rune_buff_remaining_s["red"] = 30.0
    env.large_rune_def_buff["red"] = 0.25
    _, dmg_mult, _ = env._robot_combat_modifiers(red_inf)
    assert dmg_mult == pytest.approx(1.75)

    # Attacker steps out for 2.0s (< 3.0s grace) -> progress retained!
    red_inf.x, red_inf.y = 1.0, 1.0
    env._update_fortress_mechanics(2.0)
    assert env.fortress_attack_progress_s["blue"] == pytest.approx(2.0)

    # Re-enter and finish remaining 8.0s -> Blue Base Armor opens ("基地开花"), vulnerability cleared!
    red_inf.x, red_inf.y = bfx, bfy
    for _ in range(16):
        env._update_fortress_mechanics(0.5)
    assert env.base_armor_open["blue"] is True
    assert red_inf.robot_id not in env._fortress_attackers

    # Own Fortress defender buff: blue_inf stands in blue fortress after losing blue_outpost_pos
    env.apply_base_damage("blue", 4000.0)  # delta = 4000 -> w = 50/s cooling, N = 366 reserve ammo
    blue_inf.x, blue_inf.y = bfx, bfy
    env._update_fortress_mechanics(0.04)
    assert env.fortress_defender_id["blue"] == "blue_standard"
    assert env.fortress_reserve_ammo["blue"] == 100 + int(4000 // 15)
    _, def_dmg_mult, def_cool = env._robot_combat_modifiers(blue_inf)
    assert def_dmg_mult == pytest.approx(0.50)
    assert def_cool == pytest.approx(blue_inf.cooling_per_s + 50.0)
    # Reserve ammo consumed before own ammo + no 1-tick re-entry infinite refill + live delta growth
    ammo_before = blue_inf.ammo
    res_before = env.fortress_reserve_ammo["blue"]
    assert env._consume_ammo(blue_inf) is True
    assert blue_inf.ammo == ammo_before
    assert env.fortress_reserve_ammo["blue"] == res_before - 1
    # Step out 1 tick and re-enter -> reserve ammo must NOT reset back to full grant!
    blue_inf.x, blue_inf.y = 1.0, 1.0
    env._update_fortress_mechanics(0.04)
    blue_inf.x, blue_inf.y = bfx, bfy
    env._update_fortress_mechanics(0.04)
    assert env.fortress_reserve_ammo["blue"] == res_before - 1
    # Take another 1500 base damage while holding -> reserve ammo grows live by +100
    env.apply_base_damage("blue", 1500.0)
    env._update_fortress_mechanics(0.04)
    assert env.fortress_reserve_ammo["blue"] == (res_before - 1) + 100


def test_large_power_rune_unlock_channel_and_sentry_cooling_example():
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=506)
    env.reset(seed=506)

    # Advance to 180s -> both teams get 1 Large Power Rune token
    env.match_time_s = 180.0
    env._update_large_rune(0.04)
    assert env.large_rune_tokens["blue"] == 1
    assert env.large_rune_tokens["red"] == 1

    # Place blue_standard_2 at rune firing spot and channel for 6.5s
    rx, ry = env._opening_rune_point("blue")
    s2 = env.robots["blue_standard_2"]
    s2.x, s2.y = rx, ry
    for _ in range(170):  # 6.8s
        env._update_large_rune(0.04)
    assert env.large_rune_buff_remaining_s["blue"] > 25.0
    assert env.large_rune_atk_mult["blue"] >= 1.5
    assert env.large_rune_def_buff["blue"] >= 0.25
    assert env.large_rune_tokens["blue"] == 0

    # Verify official §5.7.2 Example 1 cooling formula:
    # Auto sentry base cooling 30/s, Defense posture (1/3), Large Rune 3x, Fortress +75/s -> max(90, 105)/3 = 35/s
    sentry = env.robots["blue_sentry"]
    sentry.posture = SentryPosture.DEFENSE
    env.large_rune_cool_mult["blue"] = 3.0
    env.position_owner["blue_outpost_pos"] = "red"
    env.base_min_hp["blue"] = 4000.0  # delta = 6000 -> w = 75/s
    env.fortress_defender_id["blue"] = "blue_sentry"
    _, _, cool = env._robot_combat_modifiers(sentry)
    assert cool == pytest.approx(35.0, abs=1e-4)


def test_option_a_comms_dropout_enemy_masking_and_json_custom_queue(tmp_path):
    # Option A: no-comms (0%) masks enemies outside 6.5m/LOS while preserving allied coordinates
    cfg = MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=0.0)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=607)
    obs, info = env.reset(seed=607)
    assert info["blue_has_radar_comms"] is False

    ego = env.robots["blue_sentry"]
    ally_he = env.robots["blue_hero_engineer"]
    enemy_s = env.robots["red_sentry"]
    ego.x, ego.y, ego.z = 4.0, 7.5, 0.0
    ally_he.x, ally_he.y, ally_he.z = 22.0, 7.5, 0.0  # far ally -> ALWAYS known!
    enemy_s.x, enemy_s.y, enemy_s.z = 24.0, 7.5, 0.0  # far enemy (>6.5m) -> MASKED!
    obs_far = env._build_observation_for_team("blue", apply_noise=False)
    # unit 0 = blue_hero_engineer (idx 44..54), unit 2 = red_sentry (idx 66..76)
    assert abs(float(obs_far[45])) > 0.1  # ally dx known
    assert float(obs_far[67]) == 0.0 and float(obs_far[68]) == 0.0 and float(obs_far[69]) == 0.0  # enemy pos masked
    assert float(obs_far[71]) == 0.0 and float(obs_far[72]) == 0.0  # enemy heat & ammo masked
    assert float(obs_far[73]) == 0.0  # visible = 0
    assert float(obs_far[74]) == 0.0 and float(obs_far[75]) == 0.0 and float(obs_far[76]) == 0.0  # enemy phase masked

    # Bring enemy within <= 6.5m unobstructed LOS -> immediately visible & non-zero!
    enemy_s.x, enemy_s.y, enemy_s.z = 8.0, 7.5, 0.0
    obs_near = env._build_observation_for_team("blue", apply_noise=False)
    assert float(obs_near[67]) > 0.05
    assert float(obs_near[73]) == 1.0

    # Custom pre-match SemanticQueue JSON save/load round-trip
    q = build_preset_queue("rush_outpost", team="blue")
    json_path = tmp_path / "custom_tactic.json"
    save_semantic_queue_json(q, json_path)
    loaded = load_semantic_queue_json(json_path)
    assert loaded.queue_id == q.queue_id
    assert len(loaded.items) == len(q.items)
    env.set_semantic_queue("blue", loaded)
    obs_j, info_j = env.reset(seed=607)
    assert obs_j.shape == (131,)
    assert info_j["semantic_queue_status"] == "running"
    # Repeated env.reset() must clone queue cleanly (no cross-episode state mutation)
    for _ in range(5):
        env.step(0)
    obs_j2, _ = env.reset(seed=607)
    assert (obs_j2 == obs_j).all()


def test_real_cad_blue_and_red_heavy_climb_3step_stairs_without_deadlock():
    """Regression test for C1: both Blue and Red Heavy must physically reach B3/R3 without corner-pop deadlock."""
    cfg = MatchConfig.v8_realistic(domain_randomization=False, heavy_lob_probability=1.0)
    env = RMUC2027SentryEnv(arena=load_default_arena(), config=cfg, seed=707)
    env.reset(seed=707)
    for team, spot_idx in (("blue", 2), ("red", 2)):
        env.team_heavy_lob_enabled[team] = True
        env.team_heavy_lob_spot_idx[team] = spot_idx
        enemy = "red" if team == "blue" else "blue"
        env.position_full_control[f"{enemy}_outpost_pos"] = False
        he = env.robots[f"{team}_hero_engineer"]
        he.phase = HeroEngineerPhase.COMBAT
        goal = _heavy_lob_spots(env.arena, team)[spot_idx]
        env._plan_waypoints(he, goal)
    # Clear other units so heavies navigate cleanly from supply/workbench to B3 & R3
    for rid, r in env.robots.items():
        if r.role != "hero_engineer":
            r.alive = False
    for _ in range(550):  # 22s physics time
        env._physics_substep(0.04)
    bhe = env.robots["blue_hero_engineer"]
    rhe = env.robots["red_hero_engineer"]
    assert math.hypot(bhe.x - 12.00, bhe.y - (-2.75)) < 0.6, f"Blue heavy stalled at ({bhe.x:.2f},{bhe.y:.2f})"
    assert math.hypot(rhe.x - (-12.00), rhe.y - 6.00) < 0.6, f"Red heavy stalled at ({rhe.x:.2f},{rhe.y:.2f})"
    assert bhe.z <= 0.41 and rhe.z <= 0.41


def test_official_gold_economy_assembly_income_and_ammo_purchasing():
    """Verify RMUC 2027 §5.4 Gold Economy: initial 800G, natural grants, L1-L4 assembly Gold+def, buff/remote ammo."""
    cfg = MatchConfig.v8_realistic(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=808)
    env.reset(seed=808)

    # Initial 800G minus 2 x 100G opening infantry ammo purchases = 600G left; heavy starts with 0 42mm
    assert env.team_gold["blue"] == pytest.approx(600.0)
    assert env.robots["blue_standard"].ammo == 100
    assert env.robots["blue_standard_2"].ammo == 100
    assert env.robots["blue_hero_engineer"].ammo == 0
    assert env.robots["blue_sentry"].ammo == 300

    # Natural gold grant at t=60s (+100G)
    env.match_time_s = 60.0
    env._update_gold_economy(0.04)
    assert env.team_gold["blue"] == pytest.approx(700.0)

    # Sentry free supply ammo (+100 every 60s cumulative) at Supply zone
    sx, sy = env.landmarks["blue"]["supply"]
    sentry = env.robots["blue_sentry"]
    sentry.x, sentry.y = sx, sy
    sentry.ammo = 250
    env._update_gold_economy(0.04)
    assert sentry.ammo == 350
    assert env.sentry_free_ammo_claimed["blue"] == 1

    # Heavy reaches Assembly Level 1 -> +40 Gold/10s; Level 3 -> total 80 Gold/10s + permanent 25% team defense
    he = env.robots["blue_hero_engineer"]
    he.x, he.y = sx, sy
    he.assembly_progress_s = 30.0
    env._update_heavy_robot_lifecycle("blue", 0.04)
    assert he.assembly_level == 1
    assert env.team_assembly_gold_per_10s["blue"] == pytest.approx(40.0)
    gold_before = env.team_gold["blue"]
    env._update_gold_economy(10.0)
    assert env.team_gold["blue"] == pytest.approx(gold_before + 40.0)

    # Advance to Level 3 -> 80G/10s + 25% permanent defense buff
    he.assembly_progress_s = 60.0
    env._update_heavy_robot_lifecycle("blue", 0.04)
    assert he.assembly_level == 3
    assert env.team_assembly_gold_per_10s["blue"] == pytest.approx(80.0)
    assert env.team_assembly_def_buff["blue"] == pytest.approx(0.25)
    assert he.launcher_unlocked is True

    # Heavy buys 42mm at workbench/supply (10 Gold/round up to 45 rounds)
    he.ammo = 0
    gold_pre_buy = env.team_gold["blue"]
    env._update_gold_economy(0.04)
    assert he.ammo == 45
    assert env.team_gold["blue"] == pytest.approx(gold_pre_buy - 450.0)

    # Broke team (0 Gold) cannot buy ammo remotely or at buff zone!
    env.team_gold["blue"] = 0.0
    he.ammo = 0
    env._update_gold_economy(0.04)
    assert he.ammo == 0

    # Remote purchase (150 Gold -> 10 x 42mm after 6s delay when out of combat)
    env.team_gold["blue"] = 200.0
    he.phase = HeroEngineerPhase.COMBAT
    he.x, he.y = 14.0, 7.5  # away from buff zones
    he.last_damaged_time_s = 0.0
    env.match_time_s = 100.0
    env._update_gold_economy(0.04)
    assert he.pending_remote_ammo == 10
    assert env.team_gold["blue"] == pytest.approx(50.0)
    assert he.ammo == 0  # still in 6s delay
    env.match_time_s = 106.5
    env._update_gold_economy(0.04)
    assert he.ammo == 10
    assert he.pending_remote_ammo == 0


def test_v8_heavy_single_trip_and_20s_workbench_mount() -> None:
    """V8 Heavy picks up once at Resource Station, exchanges once at Central Core, mounts 20s at Workbench."""
    arena = load_default_arena()
    cfg = MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=1.0)
    assert cfg.heavy_single_trip_assembly is True
    assert cfg.heavy_mount_duration_s == pytest.approx(20.0)

    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=7701)
    env.reset(seed=7701)
    he = env.robots["blue_hero_engineer"]
    assert he.phase == HeroEngineerPhase.MINING
    assert he.mining_shuttle_leg == "pickup"

    # Place at Resource Station -> single pickup dwell (4.0s) switches leg to "deliver"
    from rmuc2027_sim.env import _assembly_core_point, _resource_station_point
    rx, ry = _resource_station_point(env.arena, "blue")
    he.x, he.y = rx, ry
    for _ in range(105):  # 4.2s
        env._update_heavy_robot_lifecycle("blue", 0.04)
    assert he.carrying_energy_unit is True
    assert he.mining_shuttle_leg == "deliver"

    # Place at Central Highland Assembly Core -> single exchange completes L3 & transitions to MOUNTING_BARREL
    ax, ay = _assembly_core_point(env.arena, "blue")
    he.x, he.y = ax, ay
    for _ in range(320):  # 12.8s
        env._update_heavy_robot_lifecycle("blue", 0.04)
        if he.phase == HeroEngineerPhase.MOUNTING_BARREL:
            break
    assert he.assembly_level == 3
    assert he.phase == HeroEngineerPhase.MOUNTING_BARREL
    assert he.launcher_unlocked is True
    assert he.carrying_energy_unit is False

    # Place at official Workbench inside Supply Zone -> ~20s mount enters COMBAT
    wx, wy = env.landmarks["blue"]["workbench"]
    assert wx == pytest.approx(12.40, abs=0.1)
    assert wy == pytest.approx(6.80, abs=0.1)
    he.x, he.y = wx, wy
    for _ in range(450):  # 18.0s -> still mounting
        env._update_heavy_robot_lifecycle("blue", 0.04)
    assert he.phase == HeroEngineerPhase.MOUNTING_BARREL
    for _ in range(60):  # +2.4s -> 20.4s total -> COMBAT
        env._update_heavy_robot_lifecycle("blue", 0.04)
    assert he.phase == HeroEngineerPhase.COMBAT
    assert he.max_hp == pytest.approx(600.0)


def test_v8_opening_rune_option_b_symmetric_off_highland() -> None:
    """Option B rune shooting points sit off Central Highland (z=0), behind B2/R2, centrally symmetric."""
    arena = load_default_arena()
    env = RMUC2027SentryEnv(arena=arena, config=MatchConfig.v8_realistic(), seed=7702)
    env.reset(seed=7702)

    cx = 0.5 * (arena.x_min + arena.x_max)
    cy = 0.5 * (arena.y_min + arena.y_max)
    bx, by = env._opening_rune_point("blue")
    rx, ry = env._opening_rune_point("red")

    assert bx == pytest.approx(5.20, abs=0.10)
    assert by == pytest.approx(-1.50, abs=0.10)
    assert (bx + rx) * 0.5 == pytest.approx(cx, abs=0.10)
    assert (by + ry) * 0.5 == pytest.approx(cy, abs=0.10)

    for px, py in ((bx, by), (rx, ry)):
        c = int(round((px - arena.x_min) / arena.resolution_m))
        r = int(round((py - arena.y_min) / arena.resolution_m))
        assert arena.height_m[r, c] < 0.08  # flat ground off Central Highland
        assert not arena.nav_blocked[r, c]
