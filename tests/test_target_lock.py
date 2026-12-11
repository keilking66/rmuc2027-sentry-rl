"""Behavioral contract for sentry target acquisition, retention, and firing."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from rmuc2027_sim import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    RobotState,
    SyntheticArena25D,
)


class FakeRandom:
    """Supply exact rolls and fail immediately if an unexpected draw occurs."""

    def __init__(self, *rolls: float) -> None:
        self._rolls = iter(rolls)
        self.calls = 0

    def random(self) -> float:
        self.calls += 1
        try:
            return next(self._rolls)
        except StopIteration:
            pytest.fail("Unexpected RNG draw: locking or firing happened too often")


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> RMUC2027SentryEnv:
    arena = SyntheticArena25D()
    monkeypatch.setattr(arena, "has_los", lambda *coordinates: True)
    environment = RMUC2027SentryEnv(arena=arena, config=getattr(request, "param", None), seed=2027)
    for robot in environment.robots.values():
        robot.alive = False
        robot.ammo = 0
        robot.speed_mps = 0.0
        robot.waypoints.clear()
    return environment


def place(
    env: RMUC2027SentryEnv,
    robot_id: str,
    x: float,
    y: float = 6.0,
    z: float = 0.0,
) -> RobotState:
    robot = env.robots[robot_id]
    robot.alive = True
    robot.hp = robot.max_hp
    robot.x, robot.y, robot.z = x, y, z
    robot.target_xy = robot.planned_goal_xy = (x, y)
    robot.waypoints.clear()
    return robot


def opposing_team(team: str) -> str:
    return "red" if team == "blue" else "blue"


def lock_rng(
    monkeypatch: pytest.MonkeyPatch,
    env: RMUC2027SentryEnv,
    shooter: RobotState,
    *rolls: float,
) -> FakeRandom:
    rng = FakeRandom(*rolls)
    monkeypatch.setitem(env._target_lock_rngs, shooter.robot_id, rng)
    return rng


def test_target_lock_defaults_use_six_point_five_meter_ranges() -> None:
    config = MatchConfig()
    assert config.engagement_range_m == 6.5
    assert config.sentry_target_range_m == 6.5
    assert config.sentry_lock_probability == 0.9
    robot = RobotState(robot_id="blue_sentry", team="blue", role="sentry", x=7.0, y=6.0)
    assert robot.locked_target_id is None


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize(
    ("dx", "dy", "dz", "in_range"),
    [
        (6.5, 0.0, 0.0, True),
        (3.9, 5.2, 0.0, True),
        (6.5, 0.0, 10.0, True),
        (6.50001, 0.0, 0.0, False),
        (0.0, 6.50001, 0.0, False),
    ],
)
def test_sentry_uses_inclusive_horizontal_six_point_five_meter_range(
    env, monkeypatch, team, dx, dy, dz, in_range
) -> None:
    shooter = place(env, f"{team}_sentry", 7.0)
    enemy = place(env, f"{opposing_team(team)}_standard", shooter.x + dx, shooter.y + dy, dz)
    rng = lock_rng(monkeypatch, env, shooter, *([0.89999] if in_range else []))

    selected = env._select_combat_target(shooter)

    assert selected is (enemy if in_range else None)
    assert shooter.locked_target_id == (enemy.robot_id if in_range else None)
    assert rng.calls == int(in_range)


@pytest.mark.parametrize("team", ["blue", "red"])
def test_acquisition_ignores_allies_dead_enemies_and_occluded_enemies(env, monkeypatch, team) -> None:
    opponent = opposing_team(team)
    shooter = place(env, f"{team}_sentry", 7.0)
    place(env, f"{team}_standard", 7.5)
    dead = place(env, f"{opponent}_hero_engineer", 8.0)
    dead.alive, dead.hp = False, 0.0
    occluded = place(env, f"{opponent}_standard", 9.0)
    visible = place(env, f"{opponent}_sentry", 12.0)
    monkeypatch.setattr(env, "_has_robot_los", lambda a, b: b is not occluded)
    rng = lock_rng(monkeypatch, env, shooter, 0.0)

    assert env._select_combat_target(shooter) is visible
    assert shooter.locked_target_id == visible.robot_id
    assert rng.calls == 1


@pytest.mark.parametrize("reason", ["no_enemies", "dead", "occluded"])
def test_no_legal_enemy_does_not_consume_a_lock_roll(env, monkeypatch, reason) -> None:
    shooter = place(env, "blue_sentry", 7.0)
    if reason != "no_enemies":
        enemy = place(env, "red_standard", 10.0)
        if reason == "dead":
            enemy.alive, enemy.hp = False, 0.0
        else:
            monkeypatch.setattr(env, "_has_robot_los", lambda a, b: False)
    rng = lock_rng(monkeypatch, env, shooter)

    assert env._select_combat_target(shooter) is None
    assert shooter.locked_target_id is None
    assert rng.calls == 0


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize(("roll", "succeeds"), [(0.89999, True), (0.9, False)])
def test_ninety_percent_threshold_tries_only_the_nearest_legal_enemy(
    env, monkeypatch, team, roll, succeeds
) -> None:
    opponent = opposing_team(team)
    shooter = place(env, f"{team}_sentry", 7.0)
    place(env, f"{opponent}_sentry", 12.0)
    nearest = place(env, f"{opponent}_standard", 9.0)
    rng = lock_rng(monkeypatch, env, shooter, roll)

    assert env._select_combat_target(shooter) is (nearest if succeeds else None)
    assert shooter.locked_target_id == (nearest.robot_id if succeeds else None)
    assert rng.calls == 1


@pytest.mark.parametrize("team", ["blue", "red"])
def test_failed_lock_spends_no_ammo_or_hit_roll_and_retries_next_physics_step(
    env, monkeypatch, team
) -> None:
    shooter = place(env, f"{team}_sentry", 7.0)
    enemy = place(env, f"{opposing_team(team)}_standard", 10.0)
    shooter.ammo = 5
    initial_hp = enemy.hp
    acquisition = lock_rng(monkeypatch, env, shooter, 0.9, 0.89999)
    hits = FakeRandom(0.0, 0.99)
    monkeypatch.setitem(env._robot_rngs, shooter.robot_id, hits)

    env._physics_substep(env.config.physics_dt)

    assert acquisition.calls == 1
    assert hits.calls == 0
    assert shooter.locked_target_id is None
    assert shooter.ammo == 5
    assert shooter.heat == shooter.fire_cooldown_s == 0.0
    assert enemy.hp == initial_hp

    env._physics_substep(env.config.physics_dt)

    assert acquisition.calls == 2
    assert hits.calls == 1
    assert shooter.locked_target_id == enemy.robot_id
    assert shooter.ammo == 4
    assert shooter.heat > 0.0
    assert shooter.fire_cooldown_s == pytest.approx(shooter.fire_interval_s)
    assert enemy.hp == pytest.approx(initial_hp - shooter.damage_per_shot)

    # The next shot reuses the lock after the ordinary weapon cooldown.
    for _ in range(3):
        env._physics_substep(env.config.physics_dt)
    assert acquisition.calls == 2
    assert hits.calls == 2
    assert shooter.ammo == 3
    assert enemy.hp == pytest.approx(initial_hp - shooter.damage_per_shot)


@pytest.mark.parametrize("team", ["blue", "red"])
def test_failed_acquisition_attempts_once_per_ready_physics_step_at_twenty_five_hz(
    env, monkeypatch, team
) -> None:
    shooter = place(env, f"{team}_sentry", 7.0)
    enemy = place(env, f"{opposing_team(team)}_standard", 10.0)
    shooter.ammo = 5
    acquisition = lock_rng(monkeypatch, env, shooter, *([0.9] * 25))
    hits = FakeRandom()
    monkeypatch.setitem(env._robot_rngs, shooter.robot_id, hits)
    initial_hp = enemy.hp

    assert env.config.physics_dt == 0.04
    for step in range(25):
        env._physics_substep(env.config.physics_dt)
        assert acquisition.calls == step + 1
        assert shooter.locked_target_id is None
        assert shooter.ammo == 5
        assert shooter.heat == shooter.fire_cooldown_s == 0.0
    assert env.match_time_s == pytest.approx(1.0)
    assert hits.calls == 0
    assert enemy.hp == initial_hp


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize("not_ready", ["cooldown", "no_ammo", "overheat", "dead"])
def test_combat_not_ready_never_calls_target_selection(env, monkeypatch, team, not_ready) -> None:
    shooter = place(env, f"{team}_sentry", 7.0)
    place(env, f"{opposing_team(team)}_standard", 10.0)
    shooter.ammo = 5
    if not_ready == "cooldown":
        shooter.fire_cooldown_s = 0.2
    elif not_ready == "no_ammo":
        shooter.ammo = 0
    elif not_ready == "overheat":
        shooter.heat = shooter.max_heat * 1.1
    else:
        shooter.alive = False
    acquisition = lock_rng(monkeypatch, env, shooter)
    selected_shooters = []
    original_select = env._select_combat_target

    def record_selection(robot):
        selected_shooters.append(robot.robot_id)
        return original_select(robot)

    monkeypatch.setattr(env, "_select_combat_target", record_selection)
    initial_ammo = shooter.ammo
    env._physics_substep(env.config.physics_dt)

    assert shooter.robot_id not in selected_shooters
    assert acquisition.calls == 0
    assert shooter.ammo == initial_ammo


@pytest.mark.parametrize("team", ["blue", "red"])
def test_valid_lock_survives_a_closer_enemy_without_more_random_draws(env, monkeypatch, team) -> None:
    opponent = opposing_team(team)
    shooter = place(env, f"{team}_sentry", 7.0)
    original = place(env, f"{opponent}_sentry", 11.0)
    newcomer = place(env, f"{opponent}_standard", 14.0)
    acquisition = lock_rng(monkeypatch, env, shooter, 0.0)

    assert env._select_combat_target(shooter) is original
    place(env, newcomer.robot_id, 8.0)
    for _ in range(10):
        assert env._select_combat_target(shooter) is original
        assert shooter.locked_target_id == original.robot_id
    assert acquisition.calls == 1


def invalidate(env, monkeypatch, shooter, target, reason) -> None:
    if reason == "occluded":
        monkeypatch.setattr(env, "_has_robot_los", lambda a, b: b is not target)
    elif reason == "out_of_range":
        place(env, target.robot_id, shooter.x + 6.50001)
    else:
        target.alive, target.hp = False, 0.0


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize("reason", ["occluded", "out_of_range", "dead"])
def test_invalid_lock_clears_during_cooldown_without_selection_or_reacquisition(
    env, monkeypatch, team, reason
) -> None:
    opponent = opposing_team(team)
    shooter = place(env, f"{team}_sentry", 7.0)
    original = place(env, f"{opponent}_standard", 10.0)
    replacement = place(env, f"{opponent}_sentry", 12.0)
    shooter.ammo = 5
    acquisition = lock_rng(monkeypatch, env, shooter, 0.0)
    assert env._select_combat_target(shooter) is original
    assert shooter.locked_target_id == original.robot_id

    shooter.fire_cooldown_s = 0.2
    invalidate(env, monkeypatch, shooter, original, reason)
    hits = FakeRandom()
    monkeypatch.setitem(env._robot_rngs, shooter.robot_id, hits)
    original_select = env._select_combat_target
    selected_shooters = []

    def record_selection(robot):
        selected_shooters.append(robot.robot_id)
        return original_select(robot)

    monkeypatch.setattr(env, "_select_combat_target", record_selection)
    original_hp, replacement_hp = original.hp, replacement.hp
    env._physics_substep(env.config.physics_dt)

    assert shooter.fire_cooldown_s == pytest.approx(0.2 - env.config.physics_dt)
    assert shooter.locked_target_id is None
    assert shooter.robot_id not in selected_shooters
    assert acquisition.calls == 1
    assert hits.calls == 0
    assert shooter.ammo == 5
    assert shooter.heat == 0.0
    assert original.hp == original_hp
    assert replacement.hp == replacement_hp


def test_sentry_killed_after_its_combat_turn_clears_own_and_incoming_locks_that_step(
    env, monkeypatch
) -> None:
    sentry = place(env, "blue_sentry", 7.0)
    enemy_sentry = place(env, "red_sentry", 11.0)
    killer = place(env, "red_standard", 10.0)
    sentry.hp = killer.damage_per_shot / 2.0
    acquisitions = []
    for shooter, target in ((sentry, killer), (enemy_sentry, sentry)):
        acquisitions.append(lock_rng(monkeypatch, env, shooter, 0.0))
        assert env._select_combat_target(shooter) is target
        assert shooter.locked_target_id == target.robot_id

    hit_rngs = []
    for shooter, roll in ((sentry, 0.99), (enemy_sentry, 0.99), (killer, 0.0)):
        shooter.ammo = 5
        hits = FakeRandom(roll)
        hit_rngs.append(hits)
        monkeypatch.setitem(env._robot_rngs, shooter.robot_id, hits)
    assert env._robot_order.index(sentry.robot_id) < env._robot_order.index(enemy_sentry.robot_id)
    assert env._robot_order.index(enemy_sentry.robot_id) < env._robot_order.index(killer.robot_id)

    # Both sentries finish their turns before the standard's real, lethal hit.
    env._physics_substep(env.config.physics_dt)

    assert env.match_time_s == pytest.approx(env.config.physics_dt)
    assert all(shooter.ammo == 4 for shooter in (sentry, enemy_sentry, killer))
    assert all(hits.calls == 1 for hits in hit_rngs)
    assert all(acquisition.calls == 1 for acquisition in acquisitions)
    assert sentry.hp == 0.0
    assert not sentry.alive
    assert sentry.last_damaged_time_s == pytest.approx(env.match_time_s)
    assert killer.alive and killer.hp == killer.max_hp
    assert enemy_sentry.alive and enemy_sentry.hp == enemy_sentry.max_hp
    # No second physics step or selector call may be needed to remove either lock.
    assert sentry.locked_target_id is None
    assert enemy_sentry.locked_target_id is None


@pytest.mark.parametrize("team", ["blue", "red"])
def test_locked_target_killed_by_later_teammate_clears_sentry_lock_that_physics_step(
    env, monkeypatch, team
) -> None:
    sentry = place(env, f"{team}_sentry", 7.0)
    killer = place(env, f"{team}_standard", 8.0)
    target = place(env, f"{opposing_team(team)}_standard", 10.0)
    target.hp = killer.damage_per_shot / 2.0
    sentry.ammo = killer.ammo = 5
    acquisition = lock_rng(monkeypatch, env, sentry, 0.0)
    assert env._select_combat_target(sentry) is target
    assert sentry.locked_target_id == target.robot_id
    sentry_hits = FakeRandom(0.99)
    killer_hits = FakeRandom(0.0)
    monkeypatch.setitem(env._robot_rngs, sentry.robot_id, sentry_hits)
    monkeypatch.setitem(env._robot_rngs, killer.robot_id, killer_hits)
    assert env._robot_order.index(sentry.robot_id) < env._robot_order.index(killer.robot_id)

    # The sentry misses, then its teammate kills the locked target later in this pass.
    env._physics_substep(env.config.physics_dt)

    assert env.match_time_s == pytest.approx(env.config.physics_dt)
    assert sentry.ammo == killer.ammo == 4
    assert sentry_hits.calls == killer_hits.calls == 1
    assert acquisition.calls == 1
    assert sentry.alive and sentry.hp == sentry.max_hp
    assert killer.alive and killer.hp == killer.max_hp
    assert target.hp == 0.0
    assert not target.alive
    assert target.last_damaged_time_s == pytest.approx(env.match_time_s)
    assert sentry.locked_target_id is None


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize("reason", ["occluded", "out_of_range", "dead"])
@pytest.mark.parametrize(("retry_roll", "reacquires"), [(0.89999, True), (0.9, False)])
def test_invalid_lock_is_cleared_before_attempting_the_nearest_replacement(
    env, monkeypatch, team, reason, retry_roll, reacquires
) -> None:
    opponent = opposing_team(team)
    shooter = place(env, f"{team}_sentry", 7.0)
    original = place(env, f"{opponent}_sentry", 10.0)
    place(env, f"{opponent}_hero_engineer", 13.0)
    replacement = place(env, f"{opponent}_standard", 12.0)
    acquisition = lock_rng(monkeypatch, env, shooter, 0.0, retry_roll)
    assert env._select_combat_target(shooter) is original

    invalidate(env, monkeypatch, shooter, original, reason)

    assert env._select_combat_target(shooter) is (replacement if reacquires else None)
    assert shooter.locked_target_id == (replacement.robot_id if reacquires else None)
    assert acquisition.calls == 2


@pytest.mark.parametrize("reason", ["occluded", "out_of_range", "dead"])
def test_invalid_lock_is_cleared_without_a_roll_when_no_replacement_exists(env, monkeypatch, reason) -> None:
    shooter = place(env, "blue_sentry", 7.0)
    original = place(env, "red_standard", 10.0)
    acquisition = lock_rng(monkeypatch, env, shooter, 0.0)
    assert env._select_combat_target(shooter) is original

    invalidate(env, monkeypatch, shooter, original, reason)

    assert env._select_combat_target(shooter) is None
    assert shooter.locked_target_id is None
    assert acquisition.calls == 1


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize(
    ("distance", "visible", "alive", "expected_spotted"),
    [
        (6.5, True, True, True),
        (6.50001, True, True, False),
        (8.5, True, True, False),
        (11.0, True, True, False),
        (3.0, False, True, False),
        (3.0, True, False, False),
    ],
)
def test_spotting_uses_sentry_range_los_and_liveness_without_a_lock_roll(
    env, monkeypatch, team, distance, visible, alive, expected_spotted
) -> None:
    shooter = place(env, f"{team}_sentry", 7.0)
    place(env, f"{team}_standard", 7.5)
    enemy = place(env, f"{opposing_team(team)}_standard", shooter.x + distance, z=10.0)
    enemy.alive = alive
    monkeypatch.setattr(env, "_has_robot_los", lambda a, b: visible)
    acquisition = lock_rng(monkeypatch, env, shooter)

    assert env._currently_spotted_enemies(team) == ({enemy.robot_id} if expected_spotted else set())
    assert shooter.locked_target_id is None
    assert acquisition.calls == 0


@pytest.mark.parametrize("seed", [0, 2027])
def test_reset_rebuilds_lock_rngs_from_episode_seed_namespace_and_robot_index(env, seed) -> None:
    env.reset(seed=seed)
    sentry_indices = [(index, rid) for index, rid in enumerate(env._robot_order) if env.robots[rid].role == "sentry"]
    previous_rngs = {rid: env._target_lock_rngs[rid] for _, rid in sentry_indices}
    expected_rolls = {
        rid: np.random.default_rng(np.random.SeedSequence([seed, 18293, index])).random(16)
        for index, rid in sentry_indices
    }
    for _, rid in sentry_indices:
        assert previous_rngs[rid] is not env._robot_rngs[rid]
        np.testing.assert_array_equal(previous_rngs[rid].random(16), expected_rolls[rid])
        previous_rngs[rid].random(37)

    # Explicit same-seed reset and reset() both restart the episode's streams.
    for reset_seed in (seed, None):
        env.reset(seed=reset_seed)
        for _, rid in sentry_indices:
            rng = env._target_lock_rngs[rid]
            assert rng is not previous_rngs[rid]
            np.testing.assert_array_equal(rng.random(16), expected_rolls[rid])
            previous_rngs[rid] = rng


@pytest.mark.parametrize("team", ["blue", "red"])
def test_lock_attempts_do_not_advance_any_robot_hit_rng(env, team) -> None:
    shooter = place(env, f"{team}_sentry", 7.0)
    enemy = place(env, f"{opposing_team(team)}_standard", 10.0)
    expected_hits = {rid: deepcopy(rng) for rid, rng in env._robot_rngs.items()}

    for _ in range(40):
        # Force fresh acquisitions to exercise many rolls without firing shots.
        shooter.locked_target_id = None
        selected = env._select_combat_target(shooter)
        assert selected is None or selected is enemy

    for rid, rng in env._robot_rngs.items():
        np.testing.assert_array_equal(rng.random(16), expected_hits[rid].random(16))


@pytest.mark.parametrize("team", ["blue", "red"])
def test_hit_rng_and_other_sentry_lock_rng_cannot_change_acquisition_outcomes(env, team) -> None:
    shooter = place(env, f"{team}_sentry", 7.0)
    enemy = place(env, f"{opposing_team(team)}_standard", 10.0)
    expected_lock = deepcopy(env._target_lock_rngs[shooter.robot_id])
    for rng in env._robot_rngs.values():
        rng.random(200)
    env._target_lock_rngs[f"{opposing_team(team)}_sentry"].random(200)

    for _ in range(40):
        shooter.locked_target_id = None
        expected = enemy if expected_lock.random() < 0.9 else None
        assert env._select_combat_target(shooter) is expected
        assert shooter.locked_target_id == (enemy.robot_id if expected is enemy else None)


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize("role", ["standard", "hero_engineer"])
@pytest.mark.parametrize(
    ("distance", "in_range"), [(3.0, True), (6.5, True), (6.50001, False), (8.5, False)]
)
def test_other_robots_choose_nearest_without_lock_rolls_within_default_six_point_five_meters(
    env, monkeypatch, team, role, distance, in_range
) -> None:
    opponent = opposing_team(team)
    shooter = place(env, f"{team}_{role}", 7.0)
    shooter.phase = HeroEngineerPhase.COMBAT
    place(env, f"{opponent}_sentry", shooter.x + distance + 0.1)
    nearest = place(env, f"{opponent}_standard", shooter.x + distance)
    acquisition = lock_rng(monkeypatch, env, shooter)

    assert env.config.engagement_range_m == 6.5
    assert env._select_combat_target(shooter) is (nearest if in_range else None)
    if in_range:
        # Non-sentries immediately switch to a newly closer enemy without retaining a lock.
        closer = place(env, f"{opponent}_sentry", shooter.x + distance / 2.0)
        assert env._select_combat_target(shooter) is closer
    assert shooter.locked_target_id is None
    assert acquisition.calls == 0


@pytest.mark.parametrize("env", [MatchConfig(engagement_range_m=8.5)], indirect=True)
@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize("role", ["standard", "hero_engineer"])
@pytest.mark.parametrize(("distance", "in_range"), [(6.50001, True), (8.5, True), (8.50001, False)])
def test_other_robots_respect_explicit_range_configuration_without_lock_rolls(
    env, monkeypatch, team, role, distance, in_range
) -> None:
    opponent = opposing_team(team)
    shooter = place(env, f"{team}_{role}", 7.0)
    shooter.phase = HeroEngineerPhase.COMBAT
    place(env, f"{opponent}_sentry", shooter.x + distance + 0.1)
    nearest = place(env, f"{opponent}_standard", shooter.x + distance)
    acquisition = lock_rng(monkeypatch, env, shooter)

    assert env.config.engagement_range_m == 8.5
    assert env._select_combat_target(shooter) is (nearest if in_range else None)
    assert shooter.locked_target_id is None
    assert acquisition.calls == 0


def test_reset_clears_acquired_locks_and_preserves_ninety_nine_dimensional_observations(env, monkeypatch) -> None:
    blue = place(env, "blue_sentry", 7.0)
    red = place(env, "red_sentry", 10.0)
    for shooter, target in ((blue, red), (red, blue)):
        lock_rng(monkeypatch, env, shooter, 0.0)
        assert env._select_combat_target(shooter) is target
        assert shooter.locked_target_id == target.robot_id
        observation = env._build_observation_for_team(shooter.team, apply_noise=False)
        assert observation.shape == (99,)
        assert observation.dtype == np.float32
        assert np.all(np.isfinite(observation))

    observation, _ = env.reset(seed=2027)

    assert observation.shape == (99,)
    assert env.observation_dim == 99
    assert all(robot.locked_target_id is None for robot in env.robots.values())
    assert env._build_observation_for_team("red", apply_noise=False).shape == (99,)


@pytest.mark.parametrize(
    ("distance", "probability"),
    [(1.0, 0.27), (3.0, 0.27), (4.5, 0.205), (6.0, 0.14), (6.5, 0.14), (8.5, 0.14)],
)
def test_target_lock_does_not_change_the_existing_hit_probability_curve(env, distance, probability) -> None:
    assert env._hit_probability(distance) == pytest.approx(probability)
    env._episode_hit_prob_mult = 1.1
    assert env._hit_probability(distance) == pytest.approx(probability * 1.1)
    assert env._hit_probability(distance, elevated=True) == pytest.approx(probability * (0.32 / 0.27) * 1.1)
