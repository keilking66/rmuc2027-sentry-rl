"""Sim2Real & Deploy Parity regression tests for V8 & V9 (SentryPolicyAdapter vs RMUC2027SentryEnv)."""
from __future__ import annotations

import json
import math
from pathlib import Path
import warnings

import numpy as np
import pytest
import torch

from rmuc2027_sim.deploy_adapter import (
    NUM_ACTIONS,
    OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
    ActorCritic,
    HybridSemanticActorCritic,
    SentryPolicyAdapter,
    _HybridDeterministicWrapper,
    export_hybrid_policy_torchscript,
    export_policy_torchscript,
    mask_obs_for_comms_dropout,
)
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    SyntheticArena25D,
    TacticalAction,
    _arena_is_passable,
    _assembly_core_point,
    _semantic_anchor,
    load_default_arena,
)
from rmuc2027_sim.semantic_queue import (
    DEFAULT_FALLBACK_CONTEXT,
    KNOWN_EVIDENCE_KEYS,
    PRESET_TACTIC_NAMES,
    build_preset_queue,
    export_semantic_queue_dict,
    load_semantic_queue_json,
    save_semantic_queue_json,
    semantic_schema_metadata,
)


def _save_hybrid_ckpt(
    path: Path,
    *,
    obs_dim: int = SEMANTIC_POLICY_OBS_DIM,
    act_dim: int = NUM_ACTIONS,
    hidden: int = 64,
    include_schema: bool = True,
    schema_override: object = None,
) -> HybridSemanticActorCritic:
    torch.manual_seed(42)
    model = HybridSemanticActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    payload: dict = {"model": model.state_dict()}
    if include_schema:
        payload["semantic_schema"] = (
            semantic_schema_metadata() if schema_override is None else schema_override
        )
    torch.save(payload, path)
    return model


def _save_base_ckpt(
    path: Path,
    *,
    obs_dim: int = OBS_DIM,
    act_dim: int = NUM_ACTIONS,
    hidden: int = 64,
) -> ActorCritic:
    torch.manual_seed(43)
    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    torch.save({"model": model.state_dict()}, path)
    return model


def _build_context_from_env(env: RMUC2027SentryEnv, team: str) -> dict:
    other = "red" if team == "blue" else "blue"
    ally_he = env.robots[f"{team}_hero_engineer"]
    enemy_he = env.robots[f"{other}_hero_engineer"]
    ally_std = env.robots[f"{team}_standard"]
    return {
        "ally_he_xy": (ally_he.x, ally_he.y) if ally_he.alive else None,
        "enemy_he_xy": (enemy_he.x, enemy_he.y) if enemy_he.alive else None,
        "ally_std_xy": (ally_std.x, ally_std.y) if ally_std.alive else None,
    }


@pytest.mark.parametrize("cfg_kind", ["v8", "v9"])
@pytest.mark.parametrize("team", ["blue", "red"])
def test_harass_enemy_miner_parity_with_env_v8_and_v9(
    tmp_path: Path, cfg_kind: str, team: str
) -> None:
    ckpt = tmp_path / "hybrid.pt"
    _save_hybrid_ckpt(ckpt)

    cfg = (
        MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=1.0)
        if cfg_kind == "v8"
        else MatchConfig.v9_realistic(domain_randomization=False, radar_comms_probability=1.0)
    )
    arena = load_default_arena()
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=101)
    adapter = SentryPolicyAdapter(ckpt, team=team, arena=arena, config=cfg, obs_dim=None)

    other = "red" if team == "blue" else "blue"
    enemy_he = env.robots[f"{other}_hero_engineer"]
    expected_pickup = _semantic_anchor(env.arena, "resource_pickup", other)

    # Case 1: Enemy heavy missing / dead -> fallback to enemy resource_pickup (NOT enemy_outpost)
    enemy_he.alive = False
    env_target_missing = env._resolve_tactical_target(team, int(TacticalAction.HARASS_ENEMY_MINER))
    cmd_empty = adapter.action_to_command(int(TacticalAction.HARASS_ENEMY_MINER), context={})
    cmd_none = adapter.action_to_command(
        int(TacticalAction.HARASS_ENEMY_MINER), context={"enemy_he_xy": None}
    )
    np.testing.assert_allclose(cmd_empty["goal_xy_m"], env_target_missing, atol=1e-5)
    np.testing.assert_allclose(cmd_none["goal_xy_m"], env_target_missing, atol=1e-5)
    np.testing.assert_allclose(cmd_empty["goal_xy_m"], expected_pickup, atol=1e-5)
    assert cmd_empty["safety_shield_applied"] is False

    # Case 2: Enemy heavy inside restricted zones -> redirected to enemy resource_pickup & shielded=True
    enemy_he.alive = True
    restricted_points = [
        _semantic_anchor(env.arena, "enemy_base", team),
        _semantic_anchor(env.arena, "enemy_supply", team),
        _semantic_anchor(env.arena, "enemy_workbench", team),
        _semantic_anchor(env.arena, "dart_launch", team),
        _semantic_anchor(env.arena, "enemy_dart_launch", team),
    ]
    if cfg.enable_assembly_restricted_zone:
        restricted_points.append(_assembly_core_point(env.arena, other))

    for rx, ry in restricted_points:
        enemy_he.x, enemy_he.y = rx, ry
        env_target = env._resolve_tactical_target(team, int(TacticalAction.HARASS_ENEMY_MINER))
        cmd = adapter.action_to_command(
            int(TacticalAction.HARASS_ENEMY_MINER), context={"enemy_he_xy": (rx, ry)}
        )
        np.testing.assert_allclose(cmd["goal_xy_m"], env_target, atol=1e-5)
        assert cmd["safety_shield_applied"] is True
        assert not adapter.is_in_restricted_zone(cmd["goal_xy_m"][0], cmd["goal_xy_m"][1])

    # Case 3: Enemy heavy in open navigable field -> exact match
    open_xy = _semantic_anchor(env.arena, "outpost", other)
    enemy_he.x, enemy_he.y = open_xy
    env_target_open = env._resolve_tactical_target(team, int(TacticalAction.HARASS_ENEMY_MINER))
    cmd_open = adapter.action_to_command(
        int(TacticalAction.HARASS_ENEMY_MINER), context={"enemy_he_xy": open_xy}
    )
    np.testing.assert_allclose(cmd_open["goal_xy_m"], env_target_open, atol=1e-5)
    assert cmd_open["safety_shield_applied"] is False


@pytest.mark.parametrize("cfg_kind", ["v8", "v9"])
@pytest.mark.parametrize("team", ["blue", "red"])
def test_shield_before_offset_ordering_and_nan_inf_sanitization_parity(
    tmp_path: Path, cfg_kind: str, team: str
) -> None:
    ckpt = tmp_path / "hybrid.pt"
    _save_hybrid_ckpt(ckpt)

    cfg = (
        MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=1.0)
        if cfg_kind == "v8"
        else MatchConfig.v9_realistic(domain_randomization=False, radar_comms_probability=1.0)
    )
    arena = load_default_arena()
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=202)
    adapter = SentryPolicyAdapter(ckpt, team=team, arena=arena, config=cfg, obs_dim=None)

    # 1) Non-finite offsets sanitize to 0.0; oversized offsets clip to [-1, 1]
    cmd_nan = adapter.action_to_command(
        int(TacticalAction.CONTEST_CENTRAL_BUFF),
        offset_norm=(float("nan"), float("inf")),
    )
    cmd_zero = adapter.action_to_command(
        int(TacticalAction.CONTEST_CENTRAL_BUFF),
        offset_norm=(0.0, 0.0),
    )
    assert cmd_nan["offset_norm"] == [0.0, 0.0]
    np.testing.assert_allclose(cmd_nan["goal_xy_m"], cmd_zero["goal_xy_m"], atol=1e-6)

    cmd_clip = adapter.action_to_command(
        int(TacticalAction.CONTEST_CENTRAL_BUFF),
        offset_norm=(3.5, -2.5),
    )
    assert cmd_clip["offset_norm"] == [1.0, -1.0]

    # Posture actions also preserve sanitized/clipped offset_norm key
    for p_act in (
        TacticalAction.SWITCH_POSTURE_ATTACK,
        TacticalAction.SWITCH_POSTURE_DEFENSE,
        TacticalAction.SWITCH_POSTURE_MOVE,
    ):
        p_cmd = adapter.action_to_command(int(p_act), offset_norm=(float("-inf"), 2.2))
        assert "offset_norm" in p_cmd
        assert p_cmd["offset_norm"] == [0.0, 1.0]
        assert p_cmd["goal_xy_m"] is None

    # 2) Shield-before-offset ordering parity with env._apply_sentry_action
    # Put ally_std inside enemy_supply (restricted zone) and apply a non-zero offset
    restricted_xy = _semantic_anchor(env.arena, "enemy_supply", team)
    ally_std = env.robots[f"{team}_standard"]
    ally_std.alive = True
    ally_std.x, ally_std.y = restricted_xy
    offset = (0.65, -0.45)

    env._apply_sentry_action(team, (int(TacticalAction.SUPPORT_ALLY), offset[0], offset[1]))
    env_goal = env.robots[f"{team}_sentry"].target_xy
    cmd = adapter.action_to_command(
        int(TacticalAction.SUPPORT_ALLY),
        context={"ally_std_xy": restricted_xy},
        offset_norm=offset,
    )
    np.testing.assert_allclose(cmd["goal_xy_m"], env_goal, atol=1e-5)
    assert cmd["safety_shield_applied"] is True
    assert not adapter.is_in_restricted_zone(cmd["goal_xy_m"][0], cmd["goal_xy_m"][1])

    # 3) Zero-offset impassable snap parity (synthetic pillar & real CAD blocked cell)
    syn = SyntheticArena25D()
    syn_adapter = SentryPolicyAdapter(ckpt, team=team, arena=syn, config=cfg, obs_dim=None)
    pillar_xy = (0.32 * syn.width_m, 0.30 * syn.height_m)
    assert not _arena_is_passable(syn, *pillar_xy)
    cmd_snap_syn = syn_adapter.action_to_command(
        int(TacticalAction.SUPPORT_ALLY),
        context={"ally_std_xy": pillar_xy},
        offset_norm=(0.0, 0.0),
    )
    assert _arena_is_passable(syn, cmd_snap_syn["goal_xy_m"][0], cmd_snap_syn["goal_xy_m"][1])
    assert not syn_adapter.is_in_restricted_zone(
        cmd_snap_syn["goal_xy_m"][0], cmd_snap_syn["goal_xy_m"][1]
    )

    # Real CAD blocked cell (e.g. central obstacle interior)
    cy = 0.5 * (adapter.arena.y_min + adapter.arena.y_max)
    r_idx, c_idx = adapter.arena.world_to_grid(0.0, cy)
    blocked_xy = None
    for dr in range(-20, 21):
        for dc in range(-20, 21):
            rr, cc = r_idx + dr, c_idx + dc
            if 0 <= rr < adapter.arena.rows and 0 <= cc < adapter.arena.cols and adapter.arena.nav_blocked[rr, cc]:
                wx, wy = adapter.arena.grid_to_world(rr, cc)
                if not adapter.is_in_restricted_zone(wx, wy):
                    blocked_xy = (wx, wy)
                    break
        if blocked_xy is not None:
            break
    assert blocked_xy is not None
    assert not _arena_is_passable(adapter.arena, *blocked_xy)
    cmd_snap_cad = adapter.action_to_command(
        int(TacticalAction.SUPPORT_ALLY),
        context={"ally_std_xy": blocked_xy},
        offset_norm=(0.0, 0.0),
    )
    assert _arena_is_passable(adapter.arena, cmd_snap_cad["goal_xy_m"][0], cmd_snap_cad["goal_xy_m"][1])
    assert not adapter.is_in_restricted_zone(
        cmd_snap_cad["goal_xy_m"][0], cmd_snap_cad["goal_xy_m"][1]
    )


def test_v8_and_v9_central_obstacle_los_height_applied_in_adapter(tmp_path: Path) -> None:
    ckpt = tmp_path / "hybrid.pt"
    _save_hybrid_ckpt(ckpt)
    raw_arena = load_default_arena()
    cy = 0.5 * (raw_arena.y_min + raw_arena.y_max)

    # Raw arena without central LOS height fix allows ray at 0.97 m; V8/V9 adapter MUST block it
    for cfg in (MatchConfig.v8_realistic(), MatchConfig.v9_realistic()):
        env = RMUC2027SentryEnv(arena=raw_arena, config=cfg, seed=7)
        adapter = SentryPolicyAdapter(ckpt, team="blue", arena=raw_arena, config=cfg)
        assert adapter.arena is env.arena
        assert adapter.arena.line_of_sight_3d((-2.5, cy, 0.97), (2.5, cy, 0.97)) is False
        assert adapter.arena.line_of_sight_3d((-1.8, cy - 1.2, 0.97), (1.8, cy + 1.2, 0.97)) is False

    # Custom height respected
    cfg_custom = MatchConfig.v8_realistic(central_obstacle_min_los_height_m=2.6)
    adapter_custom = SentryPolicyAdapter(ckpt, team="blue", arena=raw_arena, config=cfg_custom)
    assert adapter_custom.arena.line_of_sight_3d((-2.5, cy, 2.3), (2.5, cy, 2.3)) is False

    # Disabled flag keeps raw arena untouched
    cfg_off = MatchConfig(enforce_central_obstacle_los_height=False)
    adapter_off = SentryPolicyAdapter(ckpt, team="blue", arena=raw_arena, config=cfg_off)
    assert adapter_off.arena is raw_arena


@pytest.mark.parametrize("team", ["blue", "red"])
def test_v9_r57_unilateral_enemy_assembly_restricted_zone_parity(tmp_path: Path, team: str) -> None:
    ckpt = tmp_path / "hybrid.pt"
    _save_hybrid_ckpt(ckpt)
    other = "red" if team == "blue" else "blue"
    raw_arena = load_default_arena()

    cfg_v9 = MatchConfig.v9_realistic(domain_randomization=False)
    env_v9 = RMUC2027SentryEnv(arena=raw_arena, config=cfg_v9, seed=99)
    adapter_v9 = SentryPolicyAdapter(ckpt, team=team, arena=raw_arena, config=cfg_v9)

    enemy_asm = _assembly_core_point(adapter_v9.arena, other)
    own_asm = _assembly_core_point(adapter_v9.arena, team)

    # Unilateral R57: enemy assembly is restricted, own assembly is NOT restricted
    assert adapter_v9.is_in_restricted_zone(*enemy_asm) is True
    assert env_v9.is_in_restricted_zone(team, *enemy_asm) is True
    assert adapter_v9.is_in_restricted_zone(*own_asm) is False
    assert env_v9.is_in_restricted_zone(team, *own_asm) is False

    # Safety shield redirects enemy_assembly identically to env._apply_safety_shield
    sx, sy, applied = adapter_v9.apply_safety_shield(*enemy_asm)
    ex, ey = env_v9._apply_safety_shield(team, *enemy_asm)
    assert applied is True
    np.testing.assert_allclose([sx, sy], [ex, ey], atol=1e-5)
    assert not adapter_v9.is_in_restricted_zone(sx, sy)
    assert _arena_is_passable(adapter_v9.arena, sx, sy)

    # CONTEST_CENTRAL_BUFF uses safe central point matching env exactly
    cmd_central = adapter_v9.action_to_command(int(TacticalAction.CONTEST_CENTRAL_BUFF))
    env_central = env_v9._resolve_tactical_target(team, int(TacticalAction.CONTEST_CENTRAL_BUFF))
    np.testing.assert_allclose(cmd_central["goal_xy_m"], env_central, atol=1e-5)
    assert not adapter_v9.is_in_restricted_zone(*cmd_central["goal_xy_m"])

    # V8 (enable_assembly_restricted_zone=False) must NOT treat enemy_assembly as restricted
    cfg_v8 = MatchConfig.v8_realistic(domain_randomization=False)
    env_v8 = RMUC2027SentryEnv(arena=raw_arena, config=cfg_v8, seed=99)
    adapter_v8 = SentryPolicyAdapter(ckpt, team=team, arena=raw_arena, config=cfg_v8)
    assert adapter_v8.is_in_restricted_zone(*enemy_asm) is False
    assert env_v8.is_in_restricted_zone(team, *enemy_asm) is False


def test_torchscript_and_checkpoint_loading_safety_obs_dim_auto_and_schema(tmp_path: Path) -> None:
    ckpt_131 = tmp_path / "hybrid_131.pt"
    ts_131 = tmp_path / "hybrid_131.ts.pt"
    _save_hybrid_ckpt(ckpt_131, obs_dim=SEMANTIC_POLICY_OBS_DIM)
    export_hybrid_policy_torchscript(ckpt_131, ts_131)

    ckpt_99 = tmp_path / "base_99.pt"
    ts_99 = tmp_path / "base_99.ts.pt"
    _save_base_ckpt(ckpt_99, obs_dim=OBS_DIM)
    export_policy_torchscript(ckpt_99, ts_99)

    # 1) Embedded semantic_schema.json exists in exported hybrid .ts.pt
    extra = {"semantic_schema.json": ""}
    torch.jit.load(str(ts_131), map_location="cpu", _extra_files=extra)
    embedded = extra["semantic_schema.json"]
    if isinstance(embedded, bytes):
        embedded = embedded.decode("utf-8")
    assert json.loads(embedded) == semantic_schema_metadata()

    # 2) obs_dim=None (and default) auto-detects 131 and 99 for both .pt and .ts.pt
    syn = SyntheticArena25D()
    ad_131_pt = SentryPolicyAdapter(ckpt_131, arena=syn, obs_dim=None)
    ad_131_ts = SentryPolicyAdapter(ts_131, arena=syn, obs_dim=None)
    ad_99_pt = SentryPolicyAdapter(ckpt_99, arena=syn, obs_dim=None)
    ad_99_ts = SentryPolicyAdapter(ts_99, arena=syn, obs_dim=None)

    assert ad_131_pt.obs_dim == SEMANTIC_POLICY_OBS_DIM and ad_131_pt.is_hybrid
    assert ad_131_ts.obs_dim == SEMANTIC_POLICY_OBS_DIM and ad_131_ts.is_hybrid and ad_131_ts.is_torchscript
    assert ad_131_ts.semantic_schema == semantic_schema_metadata()
    assert ad_99_pt.obs_dim == OBS_DIM and not ad_99_pt.is_hybrid
    assert ad_99_ts.obs_dim == OBS_DIM and not ad_99_ts.is_hybrid and ad_99_ts.is_torchscript

    rng = np.random.default_rng(77)
    obs_131 = rng.standard_normal(SEMANTIC_POLICY_OBS_DIM).astype(np.float32)
    assert ad_131_pt.predict_action_and_offset(obs_131)[0] == ad_131_ts.predict_action_and_offset(obs_131)[0]
    np.testing.assert_allclose(
        ad_131_pt.predict_action_and_offset(obs_131)[1],
        ad_131_ts.predict_action_and_offset(obs_131)[1],
        atol=1e-5,
    )

    # 3) NEVER fall through from torch.jit.load to torch.load on obs_dim mismatch -> clear ValueError
    with pytest.raises(ValueError, match="obs_dim"):
        SentryPolicyAdapter(ts_131, arena=syn, obs_dim=OBS_DIM)
    with pytest.raises(ValueError, match="obs_dim"):
        SentryPolicyAdapter(ts_99, arena=syn, obs_dim=SEMANTIC_POLICY_OBS_DIM)
    with pytest.raises(ValueError, match="obs_dim"):
        SentryPolicyAdapter(ckpt_131, arena=syn, obs_dim=OBS_DIM)

    # 4) Corrupted semantic_schema rejected on export, .pt load, and .ts.pt load
    bad_schema = dict(semantic_schema_metadata())
    bad_schema["tactics"] = list(reversed(bad_schema["tactics"]))
    bad_ckpt = tmp_path / "bad_schema.pt"
    _save_hybrid_ckpt(bad_ckpt, schema_override=bad_schema)
    with pytest.raises(ValueError, match="Semantic schema mismatch"):
        export_hybrid_policy_torchscript(bad_ckpt, tmp_path / "never.ts.pt")
    with pytest.raises(ValueError, match="Semantic schema mismatch"):
        SentryPolicyAdapter(bad_ckpt, arena=syn, obs_dim=None)

    # Tampered semantic_schema.json inside TorchScript archive rejected on load
    raw_model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=64).eval()
    scripted = torch.jit.trace(_HybridDeterministicWrapper(raw_model).eval(), torch.zeros((1, SEMANTIC_POLICY_OBS_DIM)))
    bad_ts = tmp_path / "bad_schema.ts.pt"
    scripted.save(str(bad_ts), _extra_files={"semantic_schema.json": json.dumps(bad_schema).encode("utf-8")})
    with pytest.raises(ValueError, match="Semantic schema mismatch"):
        SentryPolicyAdapter(bad_ts, arena=syn, obs_dim=None)

    # 5) Legacy 131-dim .ts.pt without _extra_files remains backward-compatible with warning
    legacy_ts = tmp_path / "legacy_no_extra.ts.pt"
    scripted.save(str(legacy_ts))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ad_legacy = SentryPolicyAdapter(legacy_ts, arena=syn, obs_dim=None)
    assert ad_legacy.is_torchscript and ad_legacy.is_hybrid and ad_legacy.obs_dim == SEMANTIC_POLICY_OBS_DIM
    assert ad_legacy.semantic_schema is None
    assert any("semantic_schema.json" in str(w.message) for w in caught)

    # 6) Wrong act_dim rejected cleanly on export and load
    bad_act_ckpt = tmp_path / "bad_act.pt"
    _save_hybrid_ckpt(bad_act_ckpt, act_dim=7)
    with pytest.raises(ValueError, match="act_dim"):
        export_hybrid_policy_torchscript(bad_act_ckpt, tmp_path / "bad_act.ts.pt")
    with pytest.raises(ValueError, match="act_dim"):
        SentryPolicyAdapter(bad_act_ckpt, arena=syn, obs_dim=None)

    bad_act_model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=7, hidden=64).eval()
    bad_act_ts = tmp_path / "bad_act_raw.ts.pt"
    torch.jit.trace(
        _HybridDeterministicWrapper(bad_act_model).eval(),
        torch.zeros((1, SEMANTIC_POLICY_OBS_DIM)),
    ).save(str(bad_act_ts))
    with pytest.raises(ValueError, match="output dim|act_dim"):
        SentryPolicyAdapter(bad_act_ts, arena=syn, obs_dim=None)


@pytest.mark.parametrize("team", ["blue", "red"])
def test_null_context_default_fallback_and_option_a_no_comms_masking(
    tmp_path: Path, team: str
) -> None:
    ckpt = tmp_path / "hybrid.pt"
    _save_hybrid_ckpt(ckpt)
    cfg = MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=0.0)
    syn = SyntheticArena25D()
    env = RMUC2027SentryEnv(arena=syn, config=cfg, seed=303)
    adapter = SentryPolicyAdapter(ckpt, team=team, arena=syn, config=cfg, obs_dim=None)

    # 1) ctx[k] is None never crashes for any TacticalAction
    null_ctx = {"ally_he_xy": None, "enemy_he_xy": None, "ally_std_xy": None}
    for act in TacticalAction:
        cmd = adapter.action_to_command(int(act), context=null_ctx)
        assert cmd["action_id"] == int(act)
        if cmd["goal_xy_m"] is not None:
            assert not adapter.is_in_restricted_zone(*cmd["goal_xy_m"])

    # 2) semantic_context=None falls back to DEFAULT_FALLBACK_CONTEXT identically
    base_obs = env._build_observation_for_team(team, apply_noise=False)[:OBS_DIM]
    cmd_none = adapter.infer_with_semantic_context(base_obs, semantic_context=None)
    cmd_default = adapter.infer_with_semantic_context(base_obs, semantic_context=dict(DEFAULT_FALLBACK_CONTEXT))
    assert cmd_none["semantic_context"] == DEFAULT_FALLBACK_CONTEXT
    assert cmd_none["action_id"] == cmd_default["action_id"]
    assert cmd_none["goal_xy_m"] == cmd_default["goal_xy_m"]
    assert cmd_none["offset_norm"] == cmd_default["offset_norm"]

    # 3) Option A no-comms masking helper matches env._build_observation_for_team exactly
    other = "red" if team == "blue" else "blue"
    ego = env.robots[f"{team}_sentry"]
    enemy_s = env.robots[f"{other}_sentry"]
    enemy_he = env.robots[f"{other}_hero_engineer"]
    enemy_std = env.robots[f"{other}_standard"]

    # Position ego at (4, 7.5), one enemy near (<=6.5m unobstructed), two enemies far (>6.5m)
    ego.x, ego.y, ego.z = 4.0, 7.5, 0.0
    enemy_s.x, enemy_s.y, enemy_s.z = 7.5, 7.5, 0.0   # visible (dist 3.5m)
    enemy_he.x, enemy_he.y, enemy_he.z = 22.0, 7.5, 0.0  # masked (dist 18m)
    enemy_std.x, enemy_std.y, enemy_std.z = 24.0, 3.0, 0.0  # masked (dist >20m)

    env.team_has_radar_comms[team] = True
    obs_with_comms = env._build_observation_for_team(team, apply_noise=False)

    env.team_has_radar_comms[team] = False
    obs_no_comms_env = env._build_observation_for_team(team, apply_noise=False)

    obs_masked_helper = mask_obs_for_comms_dropout(
        obs_with_comms, enemy_in_local_vision=(True, False, False)
    )
    np.testing.assert_allclose(obs_masked_helper, obs_no_comms_env, atol=1e-6)
    # Semantic tail preserved unchanged
    np.testing.assert_allclose(obs_masked_helper[OBS_DIM:], obs_with_comms[OBS_DIM:], atol=1e-6)
    # Input array was not mutated
    assert abs(float(obs_with_comms[78])) > 0.1


def test_semantic_queue_json_strict_validation(tmp_path: Path) -> None:
    # 1) All 4 built-in presets round-trip cleanly
    for preset in PRESET_TACTIC_NAMES:
        q = build_preset_queue(preset, team="blue")
        p = tmp_path / f"{preset}.json"
        save_semantic_queue_json(q, p)
        loaded = load_semantic_queue_json(p)
        assert loaded.queue_id == q.queue_id
        assert len(loaded.items) == len(q.items)
        assert loaded.fallback == q.fallback

    base_payload = export_semantic_queue_dict(build_preset_queue("central_control", team="blue"))

    # 2) Valid optional semantic_schema passes; corrupted semantic_schema rejected
    p_schema_ok = tmp_path / "schema_ok.json"
    ok_doc = dict(base_payload, semantic_schema=semantic_schema_metadata())
    p_schema_ok.write_text(json.dumps(ok_doc), encoding="utf-8")
    assert load_semantic_queue_json(p_schema_ok).queue_id == base_payload["queue_id"]

    p_schema_bad = tmp_path / "schema_bad.json"
    bad_s = dict(semantic_schema_metadata(), pair_dim=999)
    p_schema_bad.write_text(json.dumps(dict(base_payload, semantic_schema=bad_s)), encoding="utf-8")
    with pytest.raises(ValueError, match="Semantic schema mismatch"):
        load_semantic_queue_json(p_schema_bad)

    # 3) Unknown top-level key (e.g., typo "fall_back") rejected with clear ValueError
    p_typo = tmp_path / "typo.json"
    typo_doc = dict(base_payload)
    typo_doc.pop("fallback")
    typo_doc["fall_back"] = DEFAULT_FALLBACK_CONTEXT
    p_typo.write_text(json.dumps(typo_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown top-level key"):
        load_semantic_queue_json(p_typo)

    # 4) Missing required "items" rejected
    p_no_items = tmp_path / "no_items.json"
    no_items_doc = dict(base_payload)
    no_items_doc.pop("items")
    p_no_items.write_text(json.dumps(no_items_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="items"):
        load_semantic_queue_json(p_no_items)

    # 5) Invalid queue_id types rejected; omitted queue_id falls back to stem
    for bad_qid in (123, "", "   ", None, ["q"]):
        p_bad_qid = tmp_path / "bad_qid.json"
        p_bad_qid.write_text(json.dumps(dict(base_payload, queue_id=bad_qid)), encoding="utf-8")
        with pytest.raises(ValueError, match="queue_id"):
            load_semantic_queue_json(p_bad_qid)

    p_stem = tmp_path / "custom_stem_id.json"
    stem_doc = dict(base_payload)
    stem_doc.pop("queue_id")
    p_stem.write_text(json.dumps(stem_doc), encoding="utf-8")
    assert load_semantic_queue_json(p_stem).queue_id == "custom_stem_id"

    # 6) Invalid schema_version rejected
    for bad_ver in ("v0", None, 42):
        p_bad_ver = tmp_path / "bad_ver.json"
        p_bad_ver.write_text(json.dumps(dict(base_payload, schema_version=bad_ver)), encoding="utf-8")
        with pytest.raises(ValueError, match="schema_version"):
            load_semantic_queue_json(p_bad_ver)

    # 7) Unknown evidence key rejected by default, allowed when explicitly configured
    p_bad_ev = tmp_path / "bad_ev.json"
    bad_ev_doc = json.loads(json.dumps(base_payload))
    bad_ev_doc["items"][0]["complete_when"] = {
        "op": "evidence",
        "key": "enemy_outpost.destoryed",
        "compare": "==",
        "value": True,
        "tolerance": 0,
    }
    p_bad_ev.write_text(json.dumps(bad_ev_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown evidence key"):
        load_semantic_queue_json(p_bad_ev)
    # Explicitly allowing custom key succeeds
    loaded_custom = load_semantic_queue_json(
        p_bad_ev, allowed_evidence_keys=KNOWN_EVIDENCE_KEYS | {"enemy_outpost.destoryed"}
    )
    assert len(loaded_custom.items) == len(base_payload["items"])
    assert load_semantic_queue_json(p_bad_ev, allowed_evidence_keys=None).queue_id == base_payload["queue_id"]


@pytest.mark.parametrize("cfg_kind", ["v8", "v9"])
@pytest.mark.parametrize("team", ["blue", "red"])
def test_full_action_sweep_adapter_vs_env_parity_v8_and_v9_both_sides(
    tmp_path: Path, cfg_kind: str, team: str
) -> None:
    ckpt = tmp_path / "hybrid.pt"
    _save_hybrid_ckpt(ckpt)

    cfg = (
        MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=1.0)
        if cfg_kind == "v8"
        else MatchConfig.v9_realistic(domain_randomization=False, radar_comms_probability=1.0)
    )
    raw_arena = load_default_arena()
    env = RMUC2027SentryEnv(arena=raw_arena, config=cfg, seed=555)
    adapter = SentryPolicyAdapter(ckpt, team=team, arena=raw_arena, config=cfg, obs_dim=None)

    # Advance a few steps so robots are in active mid-field poses
    for _ in range(4):
        env.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))

    ctx = _build_context_from_env(env, team)
    nav_actions = [
        TacticalAction.CONTEST_CENTRAL_BUFF,
        TacticalAction.ESCORT_MINING_ROUTE,
        TacticalAction.HARASS_ENEMY_MINER,
        TacticalAction.HOLD_TUNNEL_CHOKE,
        TacticalAction.SUPPORT_ALLY,
        TacticalAction.RETREAT_TO_SUPPLY,
        TacticalAction.DEFEND_OUTPOST,
        TacticalAction.DEFEND_BASE,
    ]
    for act in nav_actions:
        for dx_n, dy_n in ((0.0, 0.0), (0.7, -0.4), (-0.9, 0.8)):
            env._apply_sentry_action(team, (int(act), dx_n, dy_n))
            env_goal = env.robots[f"{team}_sentry"].target_xy
            cmd = adapter.action_to_command(int(act), context=ctx, offset_norm=(dx_n, dy_n))
            np.testing.assert_allclose(
                cmd["goal_xy_m"],
                env_goal,
                atol=1e-5,
                err_msg=f"Mismatch on {cfg_kind}/{team}/{act.name}/offset=({dx_n},{dy_n})",
            )
            assert not adapter.is_in_restricted_zone(*cmd["goal_xy_m"])
