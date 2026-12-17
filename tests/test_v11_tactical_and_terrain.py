"""Unit and integration tests for V11 IMCA Tactical Sentry upgrades:
  - >=20° steep-ramp blocking (20° Fortresses + 23° Trapezoid Highlands) while preserving <=15° ramps & tunnels
  - <20s opening invasion route to enemy-side below Central Highland with tunnel 1.5x cooling buff
  - 188-dim compliant V11 situational-awareness observation & zero-masking
  - Upgraded IMCA 2026->2027 Sentry capability band & V10 backward compatibility
  - V11 smart nearest-free-heal (outpost vs supply), dual-infantry support, survival reward & focus_punisher
  - V11 DecoupledSemanticActorCritic TorchScript export & SentryPolicyAdapter load parity
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from rmuc2027_sim.deploy_adapter import (
    DecoupledSemanticActorCritic,
    SentryPolicyAdapter,
    V11_BASE_OBS_DIM,
    V11_POLICY_OBS_DIM,
    export_v10_policy_torchscript,
)
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    SentryPosture,
    TacticalAction,
    _build_arena_landmarks,
    load_default_arena,
)
from rmuc2027_sim.opponents import make_opponent


def test_v11_steep_ramps_ge_20deg_blocked_and_low_ramps_open() -> None:
    arena = load_default_arena()
    blocked = arena.with_stairs_blocked().with_bumpy_road_blocked().with_steep_ramps_blocked()
    lm = _build_arena_landmarks(arena)

    # Blue/Red 20° Fortresses and 23° Trapezoid Highlands must be blocked
    for pt in (
        lm["blue"]["fortress"],
        lm["red"]["fortress"],
        (10.5, -1.5),  # Blue trapezoid highland (23°)
        (-10.5, 4.75),  # Red trapezoid highland (23°, symmetric around cy=1.6243)
    ):
        assert blocked.is_on_steep_ramp_ge_20deg(pt[0], pt[1])
        r, c = blocked.world_to_grid(pt[0], pt[1])
        assert bool(blocked.nav_blocked[r, c]), f"Expected steep ramp point {pt} to be blocked"

    # Key <=15° targets must remain reachable from Blue Sentry start (10.43, 2.40)
    start = (10.43, 2.40)
    cy = 0.5 * (arena.y_min + arena.y_max)
    for label, pt in (
        ("central_highland", (2.20, 2.40)),
        ("enemy_below_central", (-5.45, cy)),
        ("blue_outpost", lm["blue"]["outpost"]),
        ("blue_supply", lm["blue"]["supply"]),
    ):
        path = blocked.astar_path(start, pt)
        assert path and len(path) >= 2, f"Blue sentry must reach {label} ({pt}) via <=15° ramps/tunnels"
        for px, py in path:
            assert not blocked.is_on_steep_ramp_ge_20deg(px, py), f"Path to {label} stepped on >=20° ramp at {(px, py)}"


def test_v11_opening_20s_enemy_below_central_invasion() -> None:
    cfg = MatchConfig.v11_imca_tactical()
    env = RMUC2027SentryEnv(config=cfg)
    obs, _ = env.reset(seed=2033, opponent_policy=make_opponent("focus_punisher"))
    assert obs.shape == (V11_POLICY_OBS_DIM,)
    assert np.all(np.isfinite(obs))

    reached_enemy_below_central_s = None
    got_tunnel_buff = False
    for _ in range(44):  # 22s at 2 Hz
        # Drive HARASS_ENEMY_MINER (V11 opening invasion) in MOVE posture
        obs, _, term, trunc, _ = env.step((int(TacticalAction.HARASS_ENEMY_MINER), 0, 0.0, 0.0))
        s = env.robots["blue_sentry"]
        assert not env.arena.is_on_steep_ramp_ge_20deg(s.x, s.y), "Blue sentry stepped onto >=20° ramp!"
        if s.terrain_leap_cool_remaining_s > 0.0:
            got_tunnel_buff = True
        if s.alive and s.x <= -2.0 and reached_enemy_below_central_s is None:
            reached_enemy_below_central_s = env.match_time_s
        if term or trunc:
            break

    assert reached_enemy_below_central_s is not None and reached_enemy_below_central_s <= 20.0, (
        f"Expected blue sentry to reach enemy half below central within 20s, got {reached_enemy_below_central_s}"
    )
    assert got_tunnel_buff, "Expected opening invasion route to claim tunnel 1.5x cooling buff"


def test_v11_obs_188_situational_features_and_comms_masking() -> None:
    cfg = MatchConfig.v11_imca_tactical()
    env = RMUC2027SentryEnv(config=cfg)
    obs, _ = env.reset(seed=2001)
    assert obs.shape == (V11_POLICY_OBS_DIM,)
    # Opening window [155] must be 1.0 at t=0
    assert obs[155] == pytest.approx(1.0)
    # Reinforced posture budgets [152..154] start full (1.0)
    assert obs[152] == pytest.approx(1.0)
    assert obs[153] == pytest.approx(1.0)
    assert obs[154] == pytest.approx(1.0)
    # Attack degrade margin [151] starts at 1.0
    assert obs[151] == pytest.approx(1.0)

    # Under comms dropout, non-LOS distant enemy must NOT leak into local_enemy_cnt_7m [145]
    env.team_has_radar_comms["blue"] = False
    obs_nc = env._build_observation_v11_for_team("blue", apply_noise=False)
    assert obs_nc.shape == (V11_POLICY_OBS_DIM,)
    assert obs_nc[145] == pytest.approx(0.0)
    assert np.all(np.isfinite(obs_nc))

    # Low HP urgency [148] rises cleanly when ego HP drops
    env.robots["blue_sentry"].hp = 90.0
    obs_low = env._build_observation_v11_for_team("blue", apply_noise=False)
    assert obs_low[148] > 0.45


def test_v11_smart_nearest_free_heal_and_dual_infantry_support() -> None:
    cfg = MatchConfig.v11_imca_tactical()
    env = RMUC2027SentryEnv(config=cfg)
    env.reset(seed=2002)
    lm = _build_arena_landmarks(env.arena)

    # Put blue_sentry near center with plenty of ammo -> RETREAT_TO_SUPPLY picks closer own outpost
    s = env.robots["blue_sentry"]
    s.x, s.y = 2.0, 2.0
    s.ammo = 200
    target_outpost = env._resolve_tactical_target("blue", int(TacticalAction.RETREAT_TO_SUPPLY))
    ox, oy = lm["blue"]["outpost"]
    assert np.hypot(target_outpost[0] - ox, target_outpost[1] - oy) < 1.0

    # If ammo < 60, must fall back to Supply to get free/cheap ammo
    s.ammo = 20
    target_supply = env._resolve_tactical_target("blue", int(TacticalAction.RETREAT_TO_SUPPLY))
    sx, sy = lm["blue"]["supply"]
    assert np.hypot(target_supply[0] - sx, target_supply[1] - sy) < 1.0

    # Dual infantry support: standard_2 actively fighting near center, standard_1 far away
    std1 = env.robots["blue_standard"]
    std2 = env.robots["blue_standard_2"]
    std1.x, std1.y = 11.5, 6.0
    std1.last_damaged_time_s = -100.0
    std2.x, std2.y = 1.5, 1.5
    std2.last_damaged_time_s = env.match_time_s
    sup_target = env._resolve_tactical_target("blue", int(TacticalAction.SUPPORT_ALLY))
    assert np.hypot(sup_target[0] - std2.x, sup_target[1] - std2.y) < 1.0


def test_v11_upgraded_sentry_and_torchscript_export_parity(tmp_path: Path) -> None:
    cfg_v11 = MatchConfig.v11_imca_tactical()
    env_v11 = RMUC2027SentryEnv(config=cfg_v11)
    env_v11.reset(seed=2010)
    bp = env_v11.match_capability_profile.robot("blue_sentry")
    assert bp.vision_tier == "strong"
    assert bp.anti_spin_hit_mult >= 1.02
    assert bp.terrain_mode == "tunnel_only"

    # TorchScript export & SentryPolicyAdapter parity for 188-dim V11 decoupled model
    model = DecoupledSemanticActorCritic(obs_dim=V11_POLICY_OBS_DIM, hidden=128)
    model.eval()
    ckpt_path = tmp_path / "v11_test.pt"
    ts_path = tmp_path / "v11_test.ts.pt"
    torch.save({"model": model.state_dict(), "obs_dim": V11_POLICY_OBS_DIM}, ckpt_path)
    export_v10_policy_torchscript(ckpt_path, ts_path, obs_dim=V11_POLICY_OBS_DIM, hidden=128)

    adapter = SentryPolicyAdapter(ts_path)
    assert adapter.is_decoupled_v10 is True
    assert adapter.obs_dim == V11_POLICY_OBS_DIM
    obs = env_v11._build_observation()
    cmd = adapter.infer(obs)
    assert cmd["posture"] in ("move", "attack", "defense")
    assert 0 <= int(cmd["action_id"]) < 8
    # Base 156-dim + semantic context helper
    cmd_sem = adapter.infer_with_semantic_context(obs[:V11_BASE_OBS_DIM], None)
    assert cmd_sem["posture"] in ("move", "attack", "defense")


def test_v11_2_strict_terrain_leap_opposite_end_and_no_edge_farming() -> None:
    cfg = MatchConfig.v11_imca_tactical(domain_randomization=False)
    env = RMUC2027SentryEnv(config=cfg)
    env.reset(seed=2033)
    s = env.robots["blue_sentry"]
    env._clear_terrain_leap_buffs(s)

    # 1) Entering and exiting the SAME side of Y-oriented Blue outpost tunnel (y in [6.20, 7.50], mid=6.85) -> 0 buff!
    s.x, s.y, s.z = 4.55, 6.40, 0.20  # south entry (side = -1)
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    env.match_time_s += 1.0
    s.x, s.y, s.z = 4.55, 5.50, 0.00  # exited SAME south side (side = -1)
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    assert s.terrain_leap_cool_remaining_s == pytest.approx(0.0)

    # 2) Lingering inside tunnel > 3.0s -> 0 buff even if exiting opposite end!
    s.x, s.y, s.z = 4.55, 6.40, 0.20
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    env.match_time_s += 3.5
    s.x, s.y, s.z = 4.55, 7.70, 0.20
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    assert s.terrain_leap_cool_remaining_s == pytest.approx(0.0)

    # 3) True opposite-end crossing within <= 3.0s -> grants 1.5x cooling (120s) + initial RL reward
    env._step_ego_terrain_buff_reward = 0.0
    s.x, s.y, s.z = 4.55, 6.40, 0.20
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    env.match_time_s += 1.2
    s.x, s.y, s.z = 4.55, 7.70, 0.20
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    assert s.terrain_leap_cool_mult == pytest.approx(1.5)
    assert s.terrain_leap_cool_remaining_s >= 119.0
    assert env._step_ego_terrain_buff_reward > 0.0

    # 4) Re-crossing while still fresh (>15s left) gives ZERO extra RL farming reward
    env.match_time_s += 25.0
    env._step_ego_terrain_buff_reward = 0.0
    s.x, s.y, s.z = 4.55, 7.35, 0.20
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    env.match_time_s += 1.0
    s.x, s.y, s.z = 4.55, 6.00, 0.00
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    assert env._step_ego_terrain_buff_reward == pytest.approx(0.0)

    # 5) tunnel_only Blue Sentry CANNOT falsely trigger 1-step-stair highway leap near edge
    s.x, s.y, s.z = 6.05, 6.60, 0.00
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    env.match_time_s += 0.5
    s.x, s.y, s.z = 6.08, 7.40, 0.20
    env._update_terrain_leap_buffs(s, env.arena, 0.04)
    assert s.terrain_leap_def_buff == pytest.approx(0.0)


def test_v11_2_heavy_lob_top_kill_priority_and_long_range_throttle() -> None:
    cfg = MatchConfig.v11_imca_tactical(domain_randomization=False, sentry_lock_probability=1.0)
    env = RMUC2027SentryEnv(config=cfg)
    env.reset(seed=2033)

    # Place blue_sentry at (0.0, 2.0), closer red_standard at (2.5, 2.0) (d=2.5m),
    # and red_hero_engineer actively lobbing blue base at (-4.5, 2.0) (d=4.5m) with clear LOS
    bs = env.robots["blue_sentry"]
    rs = env.robots["red_standard"]
    rhe = env.robots["red_hero_engineer"]
    bs.x, bs.y, bs.z = -1.0, 2.0, 0.30
    rs.x, rs.y, rs.z = 1.0, 2.0, 0.30
    rhe.x, rhe.y, rhe.z = -4.5, 2.0, 0.00
    bs.locked_target_id = "red_standard"  # previously locked onto closer infantry

    # Mock red_hero_engineer as actively lobbing our base -> must override lock & win top priority!
    env.can_heavy_lob_enemy_base = lambda r: r.robot_id == "red_hero_engineer"  # type: ignore[method-assign]
    env._has_robot_los = lambda a, b: True  # type: ignore[method-assign]
    chosen = env._select_combat_target(bs)
    assert chosen is not None and chosen.robot_id == "red_hero_engineer"

    # Also verify long-range (>5.0m) spinning target with <120 ammo still fires with 1.5x cooldown throttle
    env.can_heavy_lob_enemy_base = lambda r: False  # type: ignore[method-assign]
    rhe.alive = False
    bs.x, bs.y, bs.z = -2.5, 2.0, 0.30
    rs.x, rs.y, rs.z = 2.7, 2.0, 0.30  # dist = 5.2m on Central Highland (off stairs)
    rs.is_spinning = True
    rs.spin_tendency = 1.0
    env.match_time_s = 20.0
    rs.last_damaged_time_s = env.match_time_s  # keep spin active in substep
    rs.hp = rs.max_hp
    bs.locked_target_id = "red_standard"
    bs.ammo = 90
    bs.fire_cooldown_s = 0.0
    bs.heat = 0.0
    # Freeze movement and run 1 physics substep to verify long-range shot & 1.5x throttle
    bs.waypoints = []
    bs.target_xy = (bs.x, bs.y)
    rs.waypoints = []
    rs.target_xy = (rs.x, rs.y)
    env._physics_substep(0.04)
    assert bs.ammo == 89, "Sentry must still shoot at long range (never afraid to fire!)"
    assert bs.fire_cooldown_s == pytest.approx(bs.fire_interval_s * 1.5)


def test_v11_3_elevation_consistent_offset_and_tunnel_pingpong_penalty() -> None:
    cfg = MatchConfig.v11_imca_tactical(domain_randomization=False)
    env = RMUC2027SentryEnv(config=cfg)
    env.reset(seed=2008)
    bs = env.robots["blue_sentry"]

    # 1) CONTEST_CENTRAL_BUFF (base on Central Highland z>=0.22m) with saturated (+1.0, +1.0) offset
    #    must NOT jump off the cliff onto the z=0.0m floor!
    env._apply_sentry_action("blue", (int(TacticalAction.CONTEST_CENTRAL_BUFF), 1, 1.0, 1.0))
    tx, ty = bs.target_xy
    r, c = env.arena.world_to_grid(tx, ty)
    assert float(env.arena.height_m[r, c]) >= 0.18, (
        f"Expected elevation-consistent Central Highland target, got ({tx:.2f},{ty:.2f}) z={env.arena.height_m[r,c]:.2f}"
    )

    # 2) Crossing the SAME tunnel back-and-forth within 14s while healthy triggers anti-ping-pong penalty
    env._clear_terrain_leap_buffs(bs)
    env._step_ego_tunnel_pingpong_pen = 0.0
    # First crossing north
    bs.x, bs.y, bs.z = 4.55, 6.40, 0.20
    env._update_terrain_leap_buffs(bs, env.arena, 0.04)
    env.match_time_s += 1.0
    bs.x, bs.y, bs.z = 4.55, 7.70, 0.20
    env._update_terrain_leap_buffs(bs, env.arena, 0.04)
    assert env._step_ego_tunnel_pingpong_pen == pytest.approx(0.0)
    # Immediate bounce back south within 4s -> ping-pong penalty triggers!
    env.match_time_s += 2.0
    bs.x, bs.y, bs.z = 4.55, 7.35, 0.20
    env._update_terrain_leap_buffs(bs, env.arena, 0.04)
    env.match_time_s += 1.0
    bs.x, bs.y, bs.z = 4.55, 5.95, 0.00
    env._update_terrain_leap_buffs(bs, env.arena, 0.04)
    assert env._step_ego_tunnel_pingpong_pen >= 0.40


def test_v11_4_destroyed_outpost_triggers_capture_and_wipe_seizes_fortress() -> None:
    """V11.4: Destroyed enemy outpost triggers immediate outpost-pos flip, and enemy wipe seizes fortress."""
    arena = load_default_arena()
    cfg = MatchConfig.v11_imca_tactical(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=42)
    env.reset(seed=42)
    env.match_time_s = 90.0
    env.red_outpost_hp = 0.0
    env.position_owner["red_outpost_pos"] = "red"
    env.position_owner["red_base_pos"] = "red"

    b1 = env.robots["blue_standard"]
    b2 = env.robots["blue_standard_2"]
    b1.hp, b1.ammo, b1.x, b1.y = b1.max_hp, 200, 1.5, 1.5
    b2.hp, b2.ammo, b2.x, b2.y = b2.max_hp, 200, 1.5, 2.0

    ctrl = env.npc_controllers["blue"]
    # 1) Enemy outpost destroyed while some red units are alive -> slot 2 immediately flips enemy_outpost_pos
    ctrl.select_infantry_target(env, slot=2)
    assert ctrl._units["blue_standard_2"].intent == "capture_enemy_outpost_pos", (
        f"Expected capture_enemy_outpost_pos when enemy outpost is 0 HP, got {ctrl._units['blue_standard_2'].intent}"
    )

    # 2) Enemy team wiped -> slot 1 immediately rushes enemy fortress even before red_outpost_pos flips!
    for rid, r in env.robots.items():
        if rid.startswith("red_"):
            r.alive = False
            r.hp = 0.0
    ctrl.select_infantry_target(env, slot=1)
    assert ctrl._units["blue_standard"].intent == "attack_enemy_fortress", (
        f"Expected attack_enemy_fortress when enemy team is wiped, got {ctrl._units['blue_standard'].intent}"
    )


def test_v11_4_central_offset_prevents_rear_corner_camping() -> None:
    """V11.4: CONTEST_CENTRAL_BUFF clamps rearward offset so Blue Sentry cannot park at (3.6, 3.9) beside Outpost."""
    arena = load_default_arena()
    cfg = MatchConfig.v11_imca_tactical(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=7)
    env.reset(seed=7)

    bs = env.robots["blue_sentry"]
    bs.x, bs.y, bs.z = 2.2, 2.4, 0.30
    env._apply_sentry_action("blue", (int(TacticalAction.CONTEST_CENTRAL_BUFF), 1, 1.0, 1.0))
    tx_rear, ty_rear = bs.planned_goal_xy
    assert tx_rear <= 3.15 and ty_rear <= 3.45, (
        f"Rearward CONTEST_CENTRAL_BUFF should stay out of outpost corner (3.6,3.9), got ({tx_rear:.2f},{ty_rear:.2f})"
    )

    # Forward-inward offset (-1.0, -0.5) still reaches the aggressive front edge of Central Highland
    env._apply_sentry_action("blue", (int(TacticalAction.CONTEST_CENTRAL_BUFF), 1, -1.0, -0.5))
    tx_fwd, _ = bs.planned_goal_xy
    assert tx_fwd <= 1.20, f"Forward CONTEST_CENTRAL_BUFF should push toward x<=1.2, got tx={tx_fwd:.2f}"

    # Physical _movement_clear hard-blocks stepping onto 23° Trapezoid Highland ramp edge for Blue Sentry
    bs.x, bs.y, bs.z = 10.20, -1.20, 0.0
    assert not env._movement_clear(bs, 10.55, -1.54, env._step_limit(bs))
    assert not env._movement_clear(bs, 10.85, -2.16, env._step_limit(bs))



