"""Regressions for the frozen V4 replay's tunnel hold and corner deadlock."""
from __future__ import annotations

import math

import pytest

from rmuc2027_sim import ArenaMap25D, MatchConfig, RMUC2027SentryEnv, SentryPosture, TacticalAction
from rmuc2027_sim.env import DEFAULT_ARENA_NPZ, _arena_elevation
from rmuc2027_sim.map_25d import TUNNEL_BOUNDS


@pytest.fixture(scope="module")
def arena():
    return ArenaMap25D.load(DEFAULT_ARENA_NPZ)


def solo_env(arena, team="blue"):
    env = RMUC2027SentryEnv(arena=arena, config=MatchConfig(red_sentry_step_probability=0.0), seed=221004)
    robot = env.robots[f"{team}_sentry"]
    for other in env.robots.values():
        if other is not robot:
            other.alive = False
    robot.ammo = 0
    return env, robot


@pytest.mark.parametrize("team", ["blue", "red"])
@pytest.mark.parametrize("posture", [SentryPosture.MOVE, SentryPosture.DEFENSE])
def test_sentry_finishes_legal_corner_inside_stop_tolerance(arena, team, posture):
    env, robot = solo_env(arena, team)
    start = (3.5775106625647304, 7.449327288532608)
    corner = (3.5749999999999993, 7.449343400000001)
    goal = (3.375, 7.299343400000001)
    assert math.dist(start, corner) < 0.005
    assert not arena.can_move(start, goal, max_step_m=0.06)
    assert arena.can_move(start, corner, max_step_m=0.06)
    assert arena.can_move(corner, goal, max_step_m=0.06)
    robot.x, robot.y = start
    robot.z = _arena_elevation(arena, *start)
    robot.posture = posture
    robot.target_xy = robot.planned_goal_xy = goal
    robot.waypoints = [corner, goal]
    for _ in range(40):
        previous = (robot.x, robot.y)
        env._physics_substep(0.04)
        assert arena.can_move(previous, (robot.x, robot.y), max_step_m=0.06)
        assert robot.fire_block_reason != "terrain_step"
    assert (robot.x, robot.y) == pytest.approx(goal, abs=0.005)


def test_sentry_recovers_stale_route_without_crossing_obstacles(arena):
    env, robot = solo_env(arena)
    start, goal = (7.0, 3.0), (2.0, 4.0)
    assert not arena.can_move(start, goal, max_step_m=0.06)
    robot.x, robot.y = start
    robot.z = _arena_elevation(arena, *start)
    robot.target_xy = robot.planned_goal_xy = goal
    # An obsolete path has an arrived first point and an obstructed next segment.
    robot.waypoints = [start, goal]
    for _ in range(600):
        env._plan_waypoints(robot, goal)
        previous = (robot.x, robot.y)
        env._physics_substep(0.04)
        assert arena.can_move(previous, (robot.x, robot.y), max_step_m=0.06)
        assert robot.fire_block_reason != "terrain_step"
    assert (robot.x, robot.y) == pytest.approx(goal, abs=0.005)
    assert robot.navigation_replans >= 1


@pytest.mark.parametrize("team", ["blue", "red"])
def test_tunnel_hold_reaches_outside_firing_position(arena, team, monkeypatch):
    env, robot = solo_env(arena, team)
    goal = env._resolve_tactical_target(team, int(TacticalAction.HOLD_TUNNEL_CHOKE))
    assert arena.is_navigable(*goal)
    assert not env.is_in_restricted_zone(team, *goal)
    # Keep at least 25 cm between the robot center and every tunnel rectangle.
    for xmin, xmax, ymin, ymax in TUNNEL_BOUNDS:
        dx = max(xmin - goal[0], 0.0, goal[0] - xmax)
        dy = max(ymin - goal[1], 0.0, goal[1] - ymax)
        assert math.hypot(dx, dy) >= 0.25
    mouth = env.landmarks[team]["tunnel_upper_right" if team == "blue" else "tunnel_lower_left"]
    assert arena.line_of_sight_3d(
        (goal[0], goal[1], _arena_elevation(arena, *goal) + env.config.sensor_height_m),
        (mouth[0], mouth[1], _arena_elevation(arena, *mouth) + env.config.sensor_height_m),
    )
    for _ in range(700):
        env._apply_sentry_action(team, int(TacticalAction.HOLD_TUNNEL_CHOKE))
        previous = (robot.x, robot.y)
        env._physics_substep(0.04)
        assert arena.can_move(previous, (robot.x, robot.y), max_step_m=0.06)
        assert robot.fire_block_reason != "terrain_step"
    assert (robot.x, robot.y) == pytest.approx(goal, abs=0.005)
    assert robot.fire_block_reason != "tunnel"
    replans = robot.navigation_replans
    for _ in range(40):
        env._physics_substep(0.04)
    assert robot.navigation_replans == replans
    assert (robot.x, robot.y) == pytest.approx(goal, abs=0.005)

    target = env.robots["red_sentry" if team == "blue" else "blue_sentry"]
    target.alive = True
    target.x, target.y = mouth
    target.z = _arena_elevation(arena, *mouth)
    target.waypoints = []
    target.target_xy = mouth
    robot.ammo = 300
    robot.heat = robot.fire_cooldown_s = 0.0
    monkeypatch.setattr(env, "_select_combat_target", lambda r: target if r is robot else None)
    env._physics_substep(0.04)
    assert robot.fire_block_reason is None
    assert robot.ammo == 299


@pytest.mark.parametrize("team", ["blue", "red"])
def test_stall_replanning_cannot_escape_disconnected_step_region(team):
    import numpy as np

    height = np.zeros((30, 56), dtype=np.float32)
    height[:, 28:] = 0.35
    blocked = np.zeros_like(height, dtype=bool)
    arena = ArenaMap25D(
        x_min=-14.0, x_max=14.0, y_min=-5.8756566, y_max=9.1243434,
        resolution_m=0.5, body_half_extent_m=0.32,
        floor_z_m=height.copy(), height_m=height,
        occupancy_raw=blocked.copy(), nav_blocked=blocked, metadata={},
    )
    env, robot = solo_env(arena, team)
    start, goal = (-0.25, 1.6243434), (0.75, 1.6243434)
    assert arena.astar_path(start, goal, max_step_m=0.06) is None
    robot.x, robot.y = start
    robot.z = _arena_elevation(arena, *start)
    robot.target_xy = robot.planned_goal_xy = goal
    robot.waypoints = [goal]
    for _ in range(80):
        previous = (robot.x, robot.y)
        env._physics_substep(0.04)
        assert arena.can_move(previous, (robot.x, robot.y), max_step_m=0.06)
        assert robot.fire_block_reason != "terrain_step"
    assert robot.x < 0.0
    assert robot.navigation_replans >= 2


def test_changed_goal_replaces_recovered_route(arena):
    env, robot = solo_env(arena)
    start, recovered_goal, next_goal = (7.0, 3.0), (7.7, 3.0), (6.3, 3.0)
    robot.x, robot.y = start
    robot.z = _arena_elevation(arena, *start)
    robot.planned_goal_xy = start
    robot.target_xy = recovered_goal
    robot.waypoints = [start]
    for _ in range(25):
        env._physics_substep(0.04)
    assert robot.navigation_replans == 1
    assert robot.waypoints[-1] == pytest.approx(recovered_goal)
    env._plan_waypoints(robot, next_goal)
    assert robot.waypoints[-1] == pytest.approx(next_goal)
    assert robot.planned_goal_xy == next_goal


@pytest.mark.parametrize("team", ["blue", "red"])
def test_adapter_and_environment_agree_on_tunnel_hold(arena, team):
    from pathlib import Path
    from rmuc2027_sim.deploy_adapter import SentryPolicyAdapter

    policy = Path(__file__).resolve().parents[1] / "outputs/v4_final_export/sentry_policy_2027_v4.ts.pt"
    adapter = SentryPolicyAdapter(policy, team=team, arena=arena)
    env, _ = solo_env(arena, team)
    action = int(TacticalAction.HOLD_TUNNEL_CHOKE)
    goal = env._resolve_tactical_target(team, action)
    command = adapter.action_to_command(action)
    assert command["goal_xy_m"] == pytest.approx(goal)
    assert not arena.is_in_tunnel(*command["goal_xy_m"])
    assert not command["safety_shield_applied"]


def test_navigation_caches_have_no_cross_episode_order_dependence(arena):
    from rmuc2027_sim import env as env_mod

    def rollout_signature(env_inst: env_mod.RMUC2027SentryEnv, seed: int):
        obs, _ = env_inst.reset(seed=seed)
        sig = [obs.tolist()]
        for i in range(40):
            obs, reward, term, trunc, _ = env_inst.step(i % env_inst.NUM_ACTIONS)
            robots_state = tuple(
                (rid, round(r.x, 6), round(r.y, 6), round(r.hp, 4))
                for rid, r in sorted(env_inst.robots.items())
            )
            sig.append((round(float(reward), 8), term, trunc, robots_state))
            if term or trunc:
                break
        return sig

    # Cold start
    env_mod._ASTAR_CACHE.pop(id(arena), None)
    arena.__dict__.pop("_sentry_path_cache", None)
    env_cold = env_mod.RMUC2027SentryEnv(arena=arena)
    cold_sig = rollout_signature(env_cold, 221003)

    # Warmed with different prior episodes sharing the same arena caches
    env_warm = env_mod.RMUC2027SentryEnv(arena=arena)
    for prior_seed in (221001, 221002):
        rollout_signature(env_warm, prior_seed)
    warm_sig = rollout_signature(env_warm, 221003)

    assert warm_sig == cold_sig
