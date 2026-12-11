"""Unit tests for RMUC 2027 2.5D layered sentry environment, opponents, and PPO."""

from __future__ import annotations

import time

import numpy as np
import pytest

from rmuc2027_sim import (
    ArenaMap25D,
    EventInterrupt,
    HeroEngineerPhase,
    MatchConfig,
    OpponentPool,
    PPOConfig,
    PPOTrainer,
    RMUC2027SentryEnv,
    SentryPosture,
    SyntheticArena25D,
    TacticalAction,
    make_opponent,
)
from rmuc2027_sim.opponents import OPPONENT_STYLES


def test_default_arena_is_real_cad_map_with_snapped_landmarks() -> None:
    """Default RMUC2027SentryEnv loads real ArenaMap25D and snaps all landmarks to navigable cells."""
    env = RMUC2027SentryEnv(seed=0)
    assert isinstance(env.arena, ArenaMap25D)
    for team in ("blue", "red"):
        for name, (lx, ly) in env.landmarks[team].items():
            assert env.arena.is_navigable(lx, ly), f"Landmark {team}.{name} ({lx}, {ly}) not navigable"


def test_hit_probability_falls_linearly_between_three_and_six_meters() -> None:
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), seed=0)
    assert env._hit_probability(1.0) == pytest.approx(0.27)
    assert env._hit_probability(3.0) == pytest.approx(0.27)
    assert env._hit_probability(4.5) == pytest.approx(0.205)
    assert env._hit_probability(6.0) == pytest.approx(0.14)
    assert env._hit_probability(env.config.engagement_range_m) == pytest.approx(0.14)

    env._episode_hit_prob_mult = 1.10
    peak = env._hit_probability(3.0, elevated=True)
    assert peak == pytest.approx(0.32 * 1.10)
    assert env._hit_probability(6.0, elevated=True) == pytest.approx(peak * 0.14 / 0.27)


def test_sentry_crosses_cad_step_only_with_red_episode_capability() -> None:
    env = RMUC2027SentryEnv(seed=221004)
    arena = env.arena
    assert isinstance(arena, ArenaMap25D)
    low, high = arena.grid_to_world(147, 240), arena.grid_to_world(147, 241)
    assert 0.34 < arena.height_m[147, 241] - arena.height_m[147, 240] < 0.37

    for seed, team, expected in ((221004, "blue", False), (221004, "red", True)):
        env.reset(seed=seed)
        assert env.red_sentry_can_cross_steps
        sentry = env.robots[f"{team}_sentry"]
        sentry.x, sentry.y = low
        sentry.z = float(arena.height_m[147, 240])
        sentry.waypoints = [high]
        env._physics_substep(0.04)
        assert (arena.world_to_grid(sentry.x, sentry.y) == (147, 241)) is expected

    env.reset(seed=0)
    assert not env.red_sentry_can_cross_steps
    red = env.robots["red_sentry"]
    red.x, red.y = low
    red.waypoints = [high]
    env._physics_substep(0.04)
    assert arena.world_to_grid(red.x, red.y) == (147, 240)


def test_blue_sentry_climbs_cad_highland_via_continuous_route() -> None:
    env = RMUC2027SentryEnv(seed=0)
    sentry = env.robots["blue_sentry"]
    start, goal = (7.0, 3.0), (2.0, 4.0)
    sentry.x, sentry.y = start
    env._plan_waypoints(sentry, goal)
    assert len(sentry.waypoints) > 1
    for _ in range(400):
        env._physics_substep(0.04)
        assert sentry.fire_block_reason != "terrain_step"
    assert (sentry.x, sentry.y) == pytest.approx(goal, abs=0.02)
    assert sentry.z == pytest.approx(0.30, abs=0.02)


@pytest.mark.parametrize(
    ("team", "start", "end", "reason"),
    [
        ("blue", (269, 260), (269, 260), "tunnel"),
        ("blue", (267, 373), (269, 373), "tunnel"),
        ("red", (147, 240), (147, 241), "terrain_step"),
    ],
)
def test_cad_traversal_blocks_ready_weapon(monkeypatch, team, start, end, reason) -> None:
    env = RMUC2027SentryEnv(seed=221004)
    env.reset(seed=221004)
    arena = env.arena
    assert isinstance(arena, ArenaMap25D)
    shooter = env.robots[f"{team}_sentry"]
    target = env.robots["red_sentry" if team == "blue" else "blue_sentry"]
    monkeypatch.setattr(env, "_select_combat_target", lambda robot: target if robot is shooter else None)
    shooter.x, shooter.y = arena.grid_to_world(*start)
    shooter.z = float(arena.height_m[start])
    shooter.target_xy = arena.grid_to_world(*end)
    shooter.waypoints = [shooter.target_xy]
    ammo, hp = shooter.ammo, target.hp

    env._physics_substep(0.04)
    assert arena.world_to_grid(shooter.x, shooter.y) == end
    assert shooter.fire_block_reason == reason
    assert shooter.ammo == ammo
    assert shooter.heat == shooter.fire_cooldown_s == 0.0
    assert target.hp == hp

    if start == end:
        shooter.x, shooter.y = (2.0, 1.0)
        shooter.target_xy = (shooter.x, shooter.y)
        shooter.waypoints.clear()
    env._physics_substep(0.04)
    assert shooter.fire_block_reason is None
    assert shooter.ammo == ammo - 1


def test_hero_engineer_three_phase_transition() -> None:
    """Verify mining -> mounting_barrel -> combat transitions driven by match_time_s."""
    cfg = MatchConfig(
        mining_end_s=1.0,
        mounting_barrel_end_s=2.0,
        match_duration_s=10.0,
    )
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=42)
    _, info = env.reset(seed=42)
    assert info["hero_phase"] == HeroEngineerPhase.MINING.value

    phases_seen = [info["hero_phase"]]
    phase_interrupts = 0

    for _ in range(15):
        _, _, terminated, truncated, info = env.step(int(TacticalAction.DEFEND_BASE))
        if info["hero_phase"] != phases_seen[-1]:
            phases_seen.append(info["hero_phase"])
        if info["interrupt"] == EventInterrupt.PHASE_CHANGE.value:
            phase_interrupts += 1
        if terminated or truncated:
            break

    assert phases_seen == [
        HeroEngineerPhase.MINING.value,
        HeroEngineerPhase.MOUNTING_BARREL.value,
        HeroEngineerPhase.COMBAT.value,
    ]
    assert phase_interrupts >= 2


def test_heavy_robot_unlock_formula_and_assembly_progression() -> None:
    """Verify RMUC 2027 V1.0.0 42mm unlock formula max(0, 300 - M/50 - 2*N/3) and HP scaling."""
    cfg = MatchConfig(
        heavy_assembly_level_duration_s=1.0,
        heavy_mount_duration_s=1.0,
        match_duration_s=20.0,
    )
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=10)
    env.reset(seed=10)

    # Check exact unlock formula: M = 2500 (50s), N = 90 (60s) -> 300 - 50 - 60 = 190s
    env.max_base_hp_deficit["blue"] = 2500.0
    env.max_control_deficit["blue"] = 90.0
    assert env.compute_heavy_unlock_time("blue") == pytest.approx(190.0)

    # Extreme deficit clamps at 0.0
    env.max_base_hp_deficit["red"] = 20000.0
    assert env.compute_heavy_unlock_time("red") == pytest.approx(0.0)

    # Reset and verify assembly level 0->1->2->3 HP scaling (400->450->500->600) -> combat
    env.reset(seed=10)
    he = env.robots["blue_hero_engineer"]
    assert he.max_hp == pytest.approx(400.0)

    for _ in range(12):
        env.step(int(TacticalAction.DEFEND_BASE))

    assert he.assembly_level >= 3
    assert he.max_hp == pytest.approx(600.0)
    assert he.phase == HeroEngineerPhase.COMBAT
    assert he.damage_per_shot == pytest.approx(200.0)
    assert he.heat_per_shot == pytest.approx(100.0)
    assert he.max_heat == pytest.approx(300.0)
    assert he.cooling_per_s == pytest.approx(100.0)


def test_sentry_2027_specs_and_posture_cooldown() -> None:
    """Verify 2027 Sentry specs (400 HP, 260 heat, 30/s cooling, 300 ammo) and 5s posture cooldown."""
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), seed=3)
    env.reset(seed=3)
    ego = env.robots["blue_sentry"]

    assert ego.max_hp == pytest.approx(400.0)
    assert ego.max_heat == pytest.approx(260.0)
    assert ego.cooling_per_s == pytest.approx(30.0)
    assert ego.ammo == 300
    assert ego.damage_per_shot == pytest.approx(20.0)
    assert ego.posture == SentryPosture.MOVE

    # Switch to ATTACK -> succeeds, sets 5s cooldown
    assert env.set_sentry_posture("blue", SentryPosture.ATTACK) is True
    assert ego.posture == SentryPosture.ATTACK
    assert ego.posture_cooldown_s == pytest.approx(5.0)

    # Immediate switch to DEFENSE -> blocked by 5s cooldown
    assert env.set_sentry_posture("blue", SentryPosture.DEFENSE) is False
    assert ego.posture == SentryPosture.ATTACK

    # Advance 5.5s -> cooldown expires, switch to DEFENSE succeeds
    for _ in range(11):
        env.step(int(TacticalAction.DEFEND_BASE))
    assert env.set_sentry_posture("blue", SentryPosture.DEFENSE) is True
    assert ego.posture == SentryPosture.DEFENSE


def test_battlefield_control_and_base_defense() -> None:
    """Verify 5s capture, +1/+3 Control/s scoring, and Full Outpost Control -> 100% Base defense."""
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), seed=21)
    env.reset(seed=21)

    # Full Outpost Control initially grants 100% Base defense (0 damage taken)
    assert env.apply_base_damage("red", 500.0) == pytest.approx(0.0)
    assert env.red_base_hp == pytest.approx(env.config.base_max_hp)

    # Move blue_sentry onto red's outpost and clear red units away to capture red_outpost_pos
    ro_x, ro_y = env.landmarks["red"]["outpost"]
    env.robots["blue_sentry"].x, env.robots["blue_sentry"].y = ro_x, ro_y
    env.robots["red_standard"].alive = False
    env.robots["red_sentry"].x, env.robots["red_sentry"].y = env.landmarks["red"]["base"]

    for _ in range(14):  # ~7s (> 5s capture + 2s control scoring)
        env._update_battlefield_control(0.5)

    assert env.position_owner["red_outpost_pos"] == "blue"
    assert env.position_full_control["red_outpost_pos"] is False
    assert env.blue_control_score >= 1.5

    # Now Red Base no longer has 100% defense
    dmg = env.apply_base_damage("red", 500.0)
    assert dmg == pytest.approx(500.0)
    assert env.red_base_hp == pytest.approx(env.config.base_max_hp - 500.0)


def test_restricted_zone_hard_safety_shield_zero_violations() -> None:
    """Hard Safety Shield prevents any robot from entering R56/R57/R64 restricted zones."""
    env = RMUC2027SentryEnv(seed=17)  # Real ArenaMap25D
    env.reset(seed=17)

    # Command blue sentry toward enemy base/miner repeatedly
    for step_idx in range(40):
        action = int(TacticalAction.HARASS_ENEMY_MINER) if step_idx % 2 == 0 else int(
            TacticalAction.CONTEST_CENTRAL_BUFF
        )
        _, _, terminated, truncated, info = env.step(action)
        assert info["restricted_zone_violations"] == 0
        if terminated or truncated:
            break


def test_layered_2hz_stepping_and_event_interrupts() -> None:
    """Verify 2 Hz stepping executes 12-13 substeps (25 Hz) and supports interrupts."""
    cfg = MatchConfig(
        physics_dt=0.04,
        decision_dt=0.50,
        mining_end_s=50.0,
        mounting_barrel_end_s=70.0,
        significant_damage_threshold=20.0,
    )
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=7)
    env.reset(seed=7)

    _, _, _, _, info1 = env.step(int(TacticalAction.DEFEND_BASE))
    _, _, _, _, info2 = env.step(int(TacticalAction.DEFEND_BASE))
    assert info1["interrupt"] == EventInterrupt.NONE.value
    assert info2["interrupt"] == EventInterrupt.NONE.value
    assert info1["substeps_executed"] in (12, 13)
    assert info2["substeps_executed"] in (12, 13)
    assert info1["substeps_executed"] + info2["substeps_executed"] == 25
    assert pytest.approx(env.match_time_s, abs=1e-6) == 1.0

    ego = env.robots["blue_sentry"]
    enemy = env.robots["red_sentry"]
    enemy.x = ego.x + 2.0
    enemy.y = ego.y
    enemy.z = env.arena.elevation_at(enemy.x, enemy.y)
    enemy.damage_per_shot = 30.0
    env._last_spotted_enemies.add("red_sentry")

    _, _, _, _, info_dmg = env.step(int(TacticalAction.DEFEND_BASE))
    assert info_dmg["interrupt"] in (
        EventInterrupt.SIGNIFICANT_DAMAGE.value,
        EventInterrupt.TARGET_KILLED.value,
    )
    assert info_dmg["substeps_executed"] < 12


def test_per_robot_rng_isolation() -> None:
    """Advancing one robot's RNG must not affect any other robot's RNG stream."""
    env1 = RMUC2027SentryEnv(arena=SyntheticArena25D(), seed=123)
    env2 = RMUC2027SentryEnv(arena=SyntheticArena25D(), seed=123)

    _ = env1.get_robot_rng("blue_sentry").random(50)

    for rid in env1.robots:
        if rid == "blue_sentry":
            continue
        vals1 = env1.get_robot_rng(rid).random(10)
        vals2 = env2.get_robot_rng(rid).random(10)
        np.testing.assert_array_equal(vals1, vals2)


@pytest.mark.parametrize("style", OPPONENT_STYLES)
def test_episode_runs_against_all_opponent_styles(style: str) -> None:
    """Verify full episode rollout runs cleanly on real ArenaMap25D against all 4 opponent styles."""
    cfg = MatchConfig(
        mining_end_s=5.0,
        mounting_barrel_end_s=8.0,
        match_duration_s=20.0,
    )
    opp = make_opponent(style)
    env = RMUC2027SentryEnv(config=cfg, opponent_policy=opp, seed=99)
    obs, _ = env.reset(seed=99, opponent_policy=opp)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))

    steps = 0
    done = False
    while not done and steps < 100:
        action = steps % env.NUM_ACTIONS
        obs, reward, terminated, truncated, info = env.step(action)
        assert obs.dtype == np.float32
        assert np.all(np.isfinite(obs))
        assert np.isfinite(reward)
        assert info["restricted_zone_violations"] == 0
        done = terminated or truncated
        steps += 1

    assert done
    assert steps > 0


def test_relative_observation_works_on_custom_arena_size() -> None:
    """Observation vector should be valid and finite on non-default arena dimensions."""
    arena = SyntheticArena25D(width_m=32.0, height_m=18.0)
    env = RMUC2027SentryEnv(arena=arena, seed=11)
    obs, _ = env.reset(seed=11)
    assert obs.shape == (env.observation_dim,)
    assert np.all(np.isfinite(obs))


def test_ppo_trainer_smoke_with_opponent_pool() -> None:
    """Verify PPOTrainer with gamma=0.99 and OpponentPool runs cleanly."""
    cfg = MatchConfig(mining_end_s=4.0, mounting_barrel_end_s=6.0, match_duration_s=15.0)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=5)
    pool = OpponentPool(include_default_scripted=True)
    pool.add_policy("self_play_stub", lambda state_view: int(TacticalAction.SUPPORT_ALLY))

    ppo_cfg = PPOConfig(gamma=0.99, rollout_steps=24, epochs=2, minibatch_size=12, seed=5)
    trainer = PPOTrainer(env=env, opponent_pool=pool, config=ppo_cfg)
    history = trainer.train(num_updates=2)

    assert len(history) == 2
    assert all(np.isfinite(h["policy_loss"]) and np.isfinite(h["value_loss"]) for h in history)


def test_real_arena_step_throughput_benchmark() -> None:
    """Benchmark 2 Hz step() throughput on real ArenaMap25D (target > 500 steps/sec)."""
    env = RMUC2027SentryEnv(opponent_policy=make_opponent("rush"), seed=1)
    env.reset(seed=1)

    # Warm up A* cache with 20 steps
    for i in range(20):
        _, _, term, trunc, _ = env.step(i % env.NUM_ACTIONS)
        if term or trunc:
            env.reset(seed=1)

    n_steps = 400
    t0 = time.perf_counter()
    for i in range(n_steps):
        _, _, term, trunc, _ = env.step(i % env.NUM_ACTIONS)
        if term or trunc:
            env.reset(seed=1 + i)
    elapsed = time.perf_counter() - t0
    sps = n_steps / max(1e-9, elapsed)
    assert sps > 500.0, f"Throughput too low: {sps:.1f} steps/sec (target > 500)"


def test_supply_healing_cap_cooldown_and_camp_penalty() -> None:
    """Verify V4 supply healing caps at 120 HP per visit, enforces 20s cooldown, and penalizes camping."""
    cfg = MatchConfig(
        mining_end_s=500.0,
        mounting_barrel_end_s=600.0,
        match_duration_s=100.0,
    )
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=77)
    env.reset(seed=77)
    assert env.observation_dim == 99
    assert env.NUM_ACTIONS == 11

    ego = env.robots["blue_sentry"]
    sx, sy = env.landmarks["blue"]["supply"]
    ego.x, ego.y = sx, sy
    ego.hp = 150.0  # 37.5% HP; +120 HP cap -> 270.0 HP (67.5% HP)

    # Step 4.0s in Supply: 40 HP/s hits 120 HP cap at t=3.0s and enters 20s cooldown (until t=23.0s)
    while env.match_time_s < 4.0 - 1e-6:
        _, _, term, trunc, info = env.step(int(TacticalAction.RETREAT_TO_SUPPLY))
        assert not (term or trunc)

    assert ego.hp == pytest.approx(270.0, abs=1e-5)
    assert ego.supply_cooldown_until_s == pytest.approx(23.0, abs=0.05)
    assert ego.supply_heal_remaining == pytest.approx(cfg.supply_heal_cap_per_visit, abs=1e-5)

    # Stay in Supply during cooldown (t=4.0s -> t=21.0s): zero healing & camping penalty > 0 (hp_ratio=0.675 > 0.50)
    total_camp_penalty = 0.0
    while env.match_time_s < 21.0 - 1e-6:
        _, _, term, trunc, info = env.step(int(TacticalAction.RETREAT_TO_SUPPLY))
        assert not (term or trunc)
        total_camp_penalty += float(info["supply_camp_penalty"])

    assert ego.hp == pytest.approx(270.0, abs=1e-5)
    assert total_camp_penalty == pytest.approx(cfg.supply_camp_penalty_per_s * 17.0, abs=0.05)

    # Step past cooldown expiry (t=23.0s -> t=27.0s): heals another 120 HP (270 -> 390) & re-enters 20s cooldown
    while env.match_time_s < 27.0 - 1e-6:
        _, _, term, trunc, _ = env.step(int(TacticalAction.RETREAT_TO_SUPPLY))
        assert not (term or trunc)

    assert ego.hp == pytest.approx(390.0, abs=1e-5)
    assert ego.supply_cooldown_until_s == pytest.approx(46.0, abs=0.05)
    assert ego.supply_heal_remaining == pytest.approx(cfg.supply_heal_cap_per_visit, abs=1e-5)


def test_terminal_score_win_loss_bonus() -> None:
    """Verify V4 score-based terminal bonus (+5.0 / -5.0) on episode truncation."""
    cfg = MatchConfig(
        mining_end_s=500.0,
        mounting_barrel_end_s=600.0,
        match_duration_s=1.0,
    )
    env_win = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=88)
    env_win.reset(seed=88)
    env_win.blue_control_score = 50.0
    env_win.red_control_score = 10.0
    env_win.step(int(TacticalAction.DEFEND_BASE))
    _, r_win, term_w, trunc_w, _ = env_win.step(int(TacticalAction.DEFEND_BASE))
    assert not term_w and trunc_w

    env_loss = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=88)
    env_loss.reset(seed=88)
    env_loss.blue_control_score = 10.0
    env_loss.red_control_score = 50.0
    env_loss.step(int(TacticalAction.DEFEND_BASE))
    _, r_loss, term_l, trunc_l, _ = env_loss.step(int(TacticalAction.DEFEND_BASE))
    assert not term_l and trunc_l

    assert (r_win - r_loss) == pytest.approx(10.0, abs=1e-4)


def test_dual_infantry_and_opening_small_rune() -> None:
    """Verify dual infantry spawns and channels opening small rune (5s within 20s -> 45s 25% defense buff)."""
    cfg = MatchConfig(
        enable_second_infantry=True,
        opening_rune_probability=1.0,
        opening_rune_window_s=20.0,
        opening_rune_channel_s=5.0,
        small_rune_defense_buff=0.25,
        small_rune_duration_s=45.0,
    )
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=77)
    env.reset(seed=77)
    assert "blue_standard_2" in env.robots
    assert "red_standard_2" in env.robots
    assert env.team_opening_rune_enabled["blue"] is True
    assert env.team_opening_rune_enabled["red"] is True

    # Place blue_standard_2 at its rune point and channel for 5.0s
    rx, ry = env._opening_rune_point("blue")
    env.robots["blue_standard_2"].x, env.robots["blue_standard_2"].y = rx, ry
    for _ in range(125):  # 125 * 0.04s = 5.0s
        env._update_opening_rune(0.04)
    assert env.rune_activated["blue"] is True
    assert env.rune_buff_remaining_s["blue"] == pytest.approx(45.0, abs=0.05)


