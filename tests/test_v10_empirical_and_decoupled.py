"""Unit tests for V10 upgrades:
  1. IMCA (Blue) vs Non-IMCA 146-team (Red) empirical RMUC 2026 calibration + upgraded Blue RDMove Dart
  2. RMUC 2027 §5.7.4 Radar electromagnetic wave (info-wave + 3-level interference key counter)
  3. 100% real-robot compliant 176-dim observation (7 non-ego units, strict info-wave masking, causal terrain memory)
  4. Decoupled TacticalGoal (8) + Posture (3) + Offset (2) policy, TorchScript parity & zero Nav2/Embedded protocol break
"""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import torch

from rmuc2027_sim.capability_profile import sample_match_capability_profiles
from rmuc2027_sim.deploy_adapter import (
    DecoupledSemanticActorCritic,
    SentryPolicyAdapter,
    V10_BASE_OBS_DIM,
    V10_POLICY_OBS_DIM,
    export_v10_policy_torchscript,
)
from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, SentryPosture, TacticalAction
from rmuc2027_sim.rmuc2026_empirical_data import (
    IMCA_OFFICIAL_RECORDS,
    NON_IMCA_OFFICIAL_RECORDS,
    RMUC2026_DART_RDMOVE_HIT_RATE_RANGE,
)
from rmuc2027_sim.semantic_queue import semantic_schema_metadata


def test_v10_empirical_imca_vs_non_imca_distribution() -> None:
    assert len(IMCA_OFFICIAL_RECORDS) == 2
    assert len(NON_IMCA_OFFICIAL_RECORDS) == 146

    blue_iw = 0
    red_iw = 0
    red_sources = set()
    blue_rdm_rates = []
    for seed in range(100, 220):
        prof = sample_match_capability_profiles(seed=seed, use_empirical_imca_split=True)
        bp = prof.teams["blue"]
        rp = prof.teams["red"]
        assert bp.empirical_source == "imca_mixed"
        assert rp.empirical_source.startswith("non_imca_#")
        red_sources.add(rp.empirical_source)
        # Hardware terrain locks preserved
        assert bp.robots["blue_sentry"].terrain_mode == "tunnel_only"
        assert rp.robots["red_sentry"].terrain_mode in ("tunnel_only", "stairs_only", "bumpy_only")
        # Blue upgraded Dart calibrated strictly to RMUC 2026 RDMove hit-rate range
        lo, hi = RMUC2026_DART_RDMOVE_HIT_RATE_RANGE
        assert lo <= bp.dart_rdmove_hit_prob <= hi
        blue_rdm_rates.append(bp.dart_rdmove_hit_prob)
        if bp.radar_has_info_wave:
            blue_iw += 1
        if rp.radar_has_info_wave:
            red_iw += 1

    # Blue IMCA has strong SDR (~92% online); Red non-IMCA matches ~50% empirical split across diverse teams
    assert blue_iw >= 95
    assert 35 <= red_iw <= 85
    assert len(red_sources) >= 60
    assert 0.25 <= float(np.mean(blue_rdm_rates)) <= 0.35


def test_v10_section_574_radar_interference_key_counter() -> None:
    cfg = MatchConfig.v10_imca_selfplay(enable_comms_dropout=False)
    env = RMUC2027SentryEnv(config=cfg, seed=2027)
    env.reset(seed=2027)

    blue_std = env.robots["blue_standard"]
    blue_std.radar_mark_p = 135.0
    assert env.team_jam_difficulty == {"blue": 1, "red": 1}
    assert not env.is_radar_countered("red")
    assert abs(env.radar_vulnerability_for(blue_std) - 0.20) < 1e-6

    # Blue parses Red's interference key -> Red's interference difficulty rises to 2 (> Blue's 1)
    env.team_jam_difficulty["red"] = 2
    assert env.is_radar_countered("red")
    assert not env.is_radar_countered("blue")
    # §5.7.4: While countered, Red's accurate marking produces 0 vulnerability and 0 Double-Vuln accumulation
    assert env.radar_vulnerability_for(blue_std) == 0.0
    prev_accum = env.team_radar_vuln_accum_s["red"]
    env._update_radar_marking(0.4)
    assert env.team_radar_vuln_accum_s["red"] == prev_accum

    # Red parses Blue's key -> tie at difficulty 2 vs 2 -> counter lifted!
    env.team_jam_difficulty["blue"] = 2
    assert not env.is_radar_countered("red")
    blue_std.radar_mark_p = 135.0
    assert abs(env.radar_vulnerability_for(blue_std) - 0.20) < 1e-6


def test_v10_compliant_obs_dimensions_masking_and_causal_terrain_memory() -> None:
    cfg = MatchConfig.v10_imca_selfplay(enable_comms_dropout=False)
    env = RMUC2027SentryEnv(config=cfg, seed=2027)
    obs, _ = env.reset(seed=2027)
    assert obs.shape == (V10_POLICY_OBS_DIM,)
    assert np.all(np.isfinite(obs))

    # Enemy radar info-wave OFF + enemy far away (outside 6.5m local LOS) -> info-wave channels strictly zero!
    env.team_radar_info_wave_active["blue"] = False
    env.team_has_radar_comms["blue"] = False
    obs_no_iw = env._build_observation_v10_for_team("blue", apply_noise=False)
    assert obs_no_iw.shape == (V10_POLICY_OBS_DIM,)
    assert obs_no_iw[32] == 0.0  # radar_info_valid == 0
    assert np.all(obs_no_iw[33:38] == 0.0)  # enemy ctrl/outpost/base/gold/lambda strictly masked
    # All 4 enemy unit blocks (slots 3..6 at offsets 62 + 11*u): ammo (+5) & level (+6) strictly masked
    for u_idx in (3, 4, 5, 6):
        base = 62 + 11 * u_idx
        assert obs_no_iw[base + 5] == 0.0
        assert obs_no_iw[base + 6] == 0.0
        assert obs_no_iw[base + 10] == 0.0  # causal observed special terrain starts at 0.0

    # Turn radar info-wave ON -> enemy economy/ammo/buildings become observable via §5.7.4 info-wave
    env.team_has_radar_comms["blue"] = True
    env.team_radar_info_wave_active["blue"] = True
    env.robots["red_sentry"].ammo = 250
    obs_iw = env._build_observation_v10_for_team("blue", apply_noise=False)
    assert obs_iw[32] == 1.0
    assert obs_iw[34] > 0.0  # enemy outpost HP
    assert obs_iw[35] > 0.0  # enemy base HP
    assert obs_iw[36] > 0.0  # enemy gold
    assert obs_iw[62 + 11 * 3 + 5] > 0.0  # red_sentry ammo via info-wave

    # Causal terrain memory: only turns 1.0 after enemy is actually observed in bumpy/stairs zone
    red_s = env.robots["red_sentry"]
    assert obs_iw[62 + 11 * 3 + 10] == 0.0
    red_s.x, red_s.y, red_s.z = -7.5, -4.8, 0.20  # inside BUMPY_ROAD_BOUNDS (Red bumpy road)
    obs_after = env._build_observation_v10_for_team("blue", apply_noise=False)
    assert obs_after[62 + 11 * 3 + 10] == 1.0


def test_v10_decoupled_policy_torchscript_parity_and_downstream_interface() -> None:
    torch.manual_seed(1234)
    model = DecoupledSemanticActorCritic(obs_dim=V10_POLICY_OBS_DIM, hidden=128)
    with tempfile.TemporaryDirectory() as tmp:
        pt_path = Path(tmp) / "v10_model.pt"
        ts_path = Path(tmp) / "v10_model.ts.pt"
        torch.save(
            {
                "model": model.state_dict(),
                "obs_dim": V10_POLICY_OBS_DIM,
                "architecture": "decoupled_v10",
                "semantic_schema": semantic_schema_metadata(),
            },
            pt_path,
        )
        export_v10_policy_torchscript(pt_path, ts_path)

        cfg = MatchConfig.v10_imca_selfplay()
        ad_pt = SentryPolicyAdapter(pt_path, team="blue", config=cfg)
        ad_ts = SentryPolicyAdapter(ts_path, team="blue", config=cfg)
        assert ad_pt.is_decoupled_v10 and ad_ts.is_decoupled_v10
        assert ad_pt.obs_dim == V10_POLICY_OBS_DIM and ad_ts.obs_dim == V10_POLICY_OBS_DIM

        env = RMUC2027SentryEnv(config=cfg, seed=2027)
        obs, _ = env.reset(seed=2027)
        for _ in range(15):
            g_pt, p_pt, off_pt = ad_pt.predict_v10_action(obs)
            g_ts, p_ts, off_ts = ad_ts.predict_v10_action(obs)
            assert g_pt == g_ts and 0 <= g_pt < 8
            assert p_pt == p_ts and 0 <= p_pt < 3
            assert abs(off_pt[0] - off_ts[0]) < 1e-6
            assert abs(off_pt[1] - off_ts[1]) < 1e-6

            # Downstream Nav2 / Embedded interface unchanged: ALWAYS has goal_xy_m AND posture!
            cmd = ad_ts.infer(obs)
            assert cmd["goal_xy_m"] is not None and len(cmd["goal_xy_m"]) == 2
            assert cmd["posture"] in ("move", "attack", "defense")
            assert cmd["tactical_action"] == TacticalAction(g_ts).name

            obs, _, done, _, _ = env.step((g_ts, p_ts, off_ts[0], off_ts[1]))
            assert obs.shape == (V10_POLICY_OBS_DIM,)
            if done:
                break

        # Also verify infer_with_semantic_context works with 144-dim base obs
        base_144 = env._build_observation_v10_for_team("blue", apply_noise=False)[:V10_BASE_OBS_DIM]
        cmd_sem = ad_ts.infer_with_semantic_context(base_144, None)
        assert cmd_sem["goal_xy_m"] is not None and cmd_sem["posture"] in ("move", "attack", "defense")
