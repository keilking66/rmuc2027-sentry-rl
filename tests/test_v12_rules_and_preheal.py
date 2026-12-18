"""V12 Unit & Integration Tests:
1. Official RMUC 2027 §4.2.1 Base Starting Zone spawn (all 4 ground robots surround own Base pedestal)
2. Official §5.3.2 Weakened state: launcher strictly locked on EVERY substep (incl. respawn tick) + zero buff effects
3. Official Table 2-1 strict 6s Out-Of-Combat (both last_damaged_time_s and last_fired_time_s) & linear Supply heal
4. V12 single-model 192->14 TorchScript export parity & autonomous Pre-Heal mid-combat clutch delivery
"""
from __future__ import annotations

from pathlib import Path
import math
import pytest
import torch

from rmuc2027_sim.deploy_adapter import (
    SentryPolicyAdapter,
    V12PreHealActorCritic,
    V12_OUT_DIM,
    V12_POLICY_OBS_DIM,
    export_v12_policy_torchscript,
)
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    _build_arena_landmarks,
    load_default_arena,
)


def test_v12_official_starting_zone_spawn_around_base() -> None:
    """RMUC 2027 §4.2.1: All 4 ground robots per team spawn around their own Base Starting Zone on flat floor."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1201)
    obs, _ = env.reset(seed=1201)
    assert obs.shape == (V12_POLICY_OBS_DIM,)
    lm = _build_arena_landmarks(arena)

    for team in ("blue", "red"):
        bx, by = lm[team]["base"]
        ox, oy = lm[team]["outpost"]
        sx, sy = lm[team]["supply"]
        pts = []
        for role in ("sentry", "hero_engineer", "standard", "standard_2"):
            r = env.robots[f"{team}_{role}"]
            d_base = math.hypot(r.x - bx, r.y - by)
            d_out = math.hypot(r.x - ox, r.y - oy)
            d_sup = math.hypot(r.x - sx, r.y - sy)
            assert d_base <= 2.6, f"{r.robot_id} should spawn inside Base Starting Zone, got d_base={d_base:.2f}m"
            assert d_out > 4.0, f"{r.robot_id} must NOT spawn at Outpost (d_out={d_out:.2f}m)"
            assert d_sup > 2.5, f"{r.robot_id} must NOT spawn inside Supply (d_sup={d_sup:.2f}m)"
            assert not arena.is_on_steep_ramp_ge_20deg(r.x, r.y)
            pts.append((r.x, r.y))
        # Ensure all 4 robots are mutually separated (no overlap)
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                assert math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) >= 0.70


def test_v12_weakened_blocks_firing_and_all_ordinary_buffs() -> None:
    """RMUC 2027 §5.3.2: Weakened robots cannot fire on ANY substep and get zero effects from buff zones."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1202)
    env.reset(seed=1202)

    bs = env.robots["blue_sentry"]
    rs = env.robots["red_sentry"]
    # Disable other robots so only bs & rs interact
    for rid, r in env.robots.items():
        if rid not in ("blue_sentry", "red_sentry"):
            r.alive = False
            r.respawn_required_s = 1e9

    bs.x, bs.y, bs.z = 1.5, 1.5, 0.30
    rs.x, rs.y, rs.z = -1.5, 1.5, 0.30
    bs.weakened = True
    bs.hp = 40.0
    bs.ammo = 300
    bs.fire_cooldown_s = 0.0
    env.central_buff_owner = 1

    # 1) Weakened robot gets ZERO Central Highland 25% defense and ZERO terrain leap buffs
    bs.terrain_leap_def_buff = 0.25
    bs.terrain_leap_def_remaining_s = 20.0
    bs.terrain_leap_cool_mult = 1.5
    bs.terrain_leap_cool_remaining_s = 60.0
    _, dmg_mult_weak, _ = env._robot_combat_modifiers(bs)
    bs.weakened = False
    _, dmg_mult_norm, _ = env._robot_combat_modifiers(bs)
    assert dmg_mult_weak > dmg_mult_norm + 0.10, (
        f"Weakened robot should NOT receive Central/Terrain defense buffs: weak={dmg_mult_weak:.2f}, norm={dmg_mult_norm:.2f}"
    )

    # 2) Weakened sentry CANNOT fire even if fire_block_reason was None
    bs.weakened = True
    bs.fire_block_reason = None
    ammo_before = bs.ammo
    for _ in range(10):
        bs.fire_cooldown_s = 0.0
        env._physics_substep(0.04)
    assert bs.ammo == ammo_before, "Weakened sentry must NEVER consume ammo or fire"

    # 3) Weakened sentry crossing tunnel gets ZERO terrain leap crossing trigger
    env._clear_terrain_leap_buffs(bs)
    bs.x, bs.y, bs.z = 4.55, 6.40, 0.20
    env._update_terrain_leap_buffs(bs, env.arena, 0.04)
    env.match_time_s += 1.0
    bs.x, bs.y, bs.z = 4.55, 7.70, 0.20
    env._update_terrain_leap_buffs(bs, env.arena, 0.04)
    assert bs.terrain_leap_cool_remaining_s == pytest.approx(0.0)


def test_v12_strict_ooc_and_no_instant_supply_heal() -> None:
    """RMUC 2027 Table 2-1 & §5.3.1: Firing resets 6s OOC; respawned sentry returning to Supply does NOT waste remote heal."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1203)
    env.reset(seed=1203)

    bs = env.robots["blue_sentry"]
    env.match_time_s = 50.0
    bs.last_damaged_time_s = 40.0
    bs.last_fired_time_s = 40.0
    assert env._is_out_of_combat(bs) is True

    # Firing resets OOC even if no damage was taken!
    bs.last_fired_time_s = 47.0
    assert env._is_out_of_combat(bs) is False
    assert env.try_remote_heal(bs) is False

    # Respawned sentry returning to Supply heals linearly at 10% Max HP/s (40 HP/s), NOT 1-second full heal!
    bs.alive = False
    bs.hp = 0.0
    env._begin_non_sentry_respawn(bs)
    env._update_teammate_respawn(bs.respawn_required_s + 0.1)
    assert bs.alive is True and bs.weakened is True and bs.needs_supply_heal is True
    assert env._is_out_of_combat(bs) is False  # Respawn resets combat timestamp!
    assert bs.pending_remote_heal_eta_s < 0.0

    # Stepping into Supply clears weakened and heals smoothly at ~40 HP/s (10% of 400 HP)
    sx, sy = _build_arena_landmarks(arena)["blue"]["supply"]
    bs.x, bs.y = sx, sy
    env._update_teammate_respawn(0.04)
    assert bs.weakened is False
    hp0 = bs.hp
    for _ in range(25):  # 1.0s inside Supply
        env._physics_substep(0.04)
    assert hp0 + 25.0 <= bs.hp <= hp0 + 55.0, f"Expected linear ~40 HP/s Supply heal in 1s, got {hp0:.1f} -> {bs.hp:.1f}"


def test_v12_single_model_preheal_export_parity_and_clutch_delivery(tmp_path: Path) -> None:
    """V12 single-model 192->14 export parity + autonomous Pre-Heal lands +60% HP mid-combat."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1204)
    obs, _ = env.reset(seed=1204)
    assert obs.shape == (V12_POLICY_OBS_DIM,)

    # 1) Model warm-start + TorchScript export parity (0 mismatch, 0.00e+00 err)
    model = V12PreHealActorCritic(obs_dim=V12_POLICY_OBS_DIM, hidden=256)
    ckpt_p = tmp_path / "v12_test.pt"
    ts_p = tmp_path / "v12_test.ts.pt"
    torch.save({"model": model.state_dict(), "obs_dim": V12_POLICY_OBS_DIM, "hidden": 256}, ckpt_p)
    export_v12_policy_torchscript(ckpt_p, ts_p)

    ad_pt = SentryPolicyAdapter(ckpt_p, team="blue", arena=arena, config=cfg)
    ad_ts = SentryPolicyAdapter(ts_p, team="blue", arena=arena, config=cfg)
    assert ad_pt.is_v12_preheal and ad_ts.is_v12_preheal
    assert ad_pt.obs_dim == V12_POLICY_OBS_DIM and ad_ts.obs_dim == V12_POLICY_OBS_DIM
    with torch.inference_mode():
        X = torch.randn(20, V12_POLICY_OBS_DIM)
        g1, p1, o1, h1, _ = model(X)
        ts_out = ad_ts.model(X)
        assert ts_out.shape == (20, V12_OUT_DIM)
        assert int((g1.argmax(-1) != ts_out[:, :8].argmax(-1)).sum()) == 0
        assert int((p1.argmax(-1) != ts_out[:, 8:11].argmax(-1)).sum()) == 0
        assert float((o1 - ts_out[:, 11:13]).abs().max()) < 1e-6
        assert float((h1 - ts_out[:, 13]).abs().max()) < 1e-6

    # 2) Pre-Heal while OOC at full HP -> take combat damage during 6s flight -> +240 HP lands mid-combat!
    bs = env.robots["blue_sentry"]
    env.match_time_s = 30.0
    bs.x, bs.y = 2.0, 2.0
    bs.hp = 400.0
    bs.last_damaged_time_s = 10.0
    bs.last_fired_time_s = 10.0
    env.team_gold["blue"] = 600.0
    # Step with 5-tuple requesting pre-heal (element 4 = 1.0)
    obs_after, _, _, _, _ = env.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 1, 0.0, 0.0, 1.0))
    assert bs.pending_remote_heal_eta_s > env.match_time_s
    assert obs_after[157] > 0.5, f"Obs dim [157] should reflect in-flight remote heal ETA, got {obs_after[157]}"
    assert env._episode_ego_preheal_orders == 1

    # Simulate entering combat during the 6s countdown (drops to 140 HP, last damaged 0.5s ago)
    bs.hp = 140.0
    env.match_time_s = bs.pending_remote_heal_eta_s + 0.01
    bs.last_damaged_time_s = env.match_time_s - 0.5
    env._update_gold_economy(0.04)
    assert bs.hp == pytest.approx(380.0), f"Expected +240 HP mid-combat delivery (140->380), got {bs.hp:.1f}"
    assert env._episode_ego_preheal_clutch_hits == 1


def test_v12_2_full_hp_retreat_and_home_camp_penalized() -> None:
    """V12.2: Healthy sentry retreating to Supply or camping in backline receives strong negative shaping."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1220)
    env.reset(seed=1220)
    bs = env.robots["blue_sentry"]
    env.match_time_s = 65.0
    bs.x, bs.y, bs.hp, bs.ammo = 11.5, 6.5, 400.0, 300
    bs.weakened = False
    bs.needs_supply_heal = False
    # Disable all other robots so only blue_sentry reward shaping is measured
    for rid, r in env.robots.items():
        if rid != "blue_sentry":
            r.alive = False
            r.respawn_required_s = 1e9
    # Step once to settle any t=65 queue transition, then verify full-HP RETREAT_TO_SUPPLY is heavily penalized
    env.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 1, 0.0, 0.0, 0.0))
    bs.x, bs.y, bs.hp, bs.ammo = 11.5, 6.5, 400.0, 300
    _, r_retreat, _, _, _ = env.step((int(TacticalAction.RETREAT_TO_SUPPLY), 2, 0.0, 0.0, 0.0))
    assert r_retreat < -0.40, f"Full-HP RETREAT_TO_SUPPLY in Supply should be heavily penalized, got {r_retreat:.3f}"

