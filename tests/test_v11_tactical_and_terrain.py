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
