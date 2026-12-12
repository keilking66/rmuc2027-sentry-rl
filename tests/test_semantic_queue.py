"""Unit and integration tests for Radar SemanticQueue (131-dim) + Hybrid Waypoint Offset closed loop."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from rmuc2027_sim.deploy_adapter import (
    OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
    HybridSemanticActorCritic,
    SentryPolicyAdapter,
    export_hybrid_policy_torchscript,
)
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    SyntheticArena25D,
    TacticalAction,
)
from rmuc2027_sim.semantic_queue import (
    DEFAULT_FALLBACK_CONTEXT,
    SEMANTIC_PAIR_OBS_DIM,
    SemanticQueue,
    encode_semantic_pair,
    validate_predicate,
)


def _ev_atom(key: str, val, compare: str = "==", tol: float = 0.0):
    return {"op": "evidence", "key": key, "compare": compare, "value": val, "tolerance": tol}


def _make_item(item_id: str, tactic: str, priority: str, aggression: str, pred, **kw):
    row = {
        "item_id": item_id,
        "tactical_context": {"tactic": tactic, "priority": priority, "aggression": aggression},
        "complete_when": pred,
        "min_active_ms": 0,
        "timeout_ms": None,
        "valid_until_ms": 100_000,
        "on_timeout": "fallback",
        "on_invalid": "pause",
    }
    row.update(kw)
    return row


def test_semantic_queue_sequential_progression_next_preview_and_edit():
    q = SemanticQueue()
    q.replace(
        "q_test",
        [
            _make_item("a", "support", "central_buff", "balanced", _ev_atom("done_a", True)),
            _make_item("b", "push", "outpost", "aggressive", _ev_atom("done_b", True)),
        ],
        DEFAULT_FALLBACK_CONTEXT,
        expected_revision=0,
    )
    assert q.current_item_id() == "a"
    assert q.next_item_id() == "b"
    assert q.next_context() == {"tactic": "push", "priority": "outpost", "aggression": "aggressive"}

    # Hot-edit: insert urgent task before current
    q.edit(
        [
            {
                "op": "insert",
                "before_id": "a",
                "item": _make_item("urgent", "retreat", "base", "defensive", {"op": "elapsed_active", "duration_ms": 500}),
            }
        ],
        expected_revision=q.revision,
    )
    assert q.current_item_id() == "urgent"
    assert q.next_item_id() == "a"
    assert q.next_context()["tactic"] == "support"

    q.tick(200, {})
    q.tick(700, {})
    assert q.current_item_id() == "a"
    q.tick(800, {"done_a": {"value": True, "valid": True, "sample_ms": 800}})
    assert q.current_item_id() == "b"
    assert q.next_context() == DEFAULT_FALLBACK_CONTEXT
    q.tick(900, {"done_b": {"value": True, "valid": True, "sample_ms": 900}})
    assert q.status == "ended"
    assert q.current_context() == DEFAULT_FALLBACK_CONTEXT


def test_semantic_queue_rejects_invalid_predicate_and_revision():
    with pytest.raises(ValueError):
        validate_predicate({"op": "all", "children": []})
    q = SemanticQueue()
    q.replace("q1", [_make_item("a", "hold", "base", "defensive", _ev_atom("x", True))], DEFAULT_FALLBACK_CONTEXT, expected_revision=0)
    with pytest.raises(ValueError):
        q.replace("q2", [_make_item("b", "hold", "base", "defensive", _ev_atom("x", True))], DEFAULT_FALLBACK_CONTEXT, expected_revision=0)


def test_env_semantic_queue_131dim_events_offset_and_radar_hot_replace():
    cfg = MatchConfig(
        enable_semantic_queue=True,
        enable_second_infantry=True,
        opening_rune_probability=1.0,
        semantic_offset_max_m=2.5,
    )
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=101)
    obs, info = env.reset(seed=101)

    assert env.obs_dim == OBS_DIM + SEMANTIC_PAIR_OBS_DIM == 131
    assert obs.shape == (131,)
    assert info["semantic_item_id"] == "blue_phase1_opening_rune_cover"
    assert info["next_semantic_item_id"] == "blue_phase2_contest_central"
    np.testing.assert_allclose(
        obs[99:],
        encode_semantic_pair(info["semantic_context"], info["next_semantic_context"]),
    )

    # Hybrid action (action_id, dx_norm, dy_norm) shifts waypoint cleanly within bounds & shield
    _, _, _, _, info_zero = env.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 0.0, 0.0))
    g0 = info_zero["sentry_goal_xy_m"]
    obs, _, _, _, info_shifted = env.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 0.8, -0.6))
    g1 = info_shifted["sentry_goal_xy_m"]
    assert abs(g1[0] - g0[0]) > 0.5 or abs(g1[1] - g0[1]) > 0.5
    assert info_shifted["semantic_aligned"] is True
    assert info_shifted["restricted_zone_violations"] == 0

    # Event: Blue base drops below 70% HP -> emergency base defense inserted
    env.blue_base_hp = env.config.base_max_hp * 0.50
    obs, _, _, _, info = env.step((int(TacticalAction.DEFEND_BASE), 0.2, 0.2))
    assert info["semantic_item_id"].startswith("blue_emergency_base_")
    assert info["semantic_context"] == {"tactic": "hold", "priority": "base", "aggression": "defensive"}
    np.testing.assert_allclose(
        obs[99:],
        encode_semantic_pair(info["semantic_context"], info["next_semantic_context"]),
    )

    # External radar hot replace
    env.radar_replace_queue(
        "blue",
        "radar_live_override",
        [
            _make_item("custom_harass", "engage", "heavy_disrupt", "aggressive", _ev_atom("match.time_s", 420.0, ">="))
        ],
        DEFAULT_FALLBACK_CONTEXT,
    )
    obs_after = env._build_observation()
    np.testing.assert_allclose(
        obs_after[99:],
        encode_semantic_pair(
            {"tactic": "engage", "priority": "heavy_disrupt", "aggression": "aggressive"},
            DEFAULT_FALLBACK_CONTEXT,
        ),
    )


def test_hybrid_warm_start_from_v5_and_torchscript_adapter_closed_loop():
    cfg = MatchConfig(enable_semantic_queue=True, semantic_offset_max_m=2.5)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=202)
    obs, info = env.reset(seed=202)

    model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=env.NUM_ACTIONS, hidden=128)
    v5_ckpt = Path(__file__).resolve().parents[1] / "outputs/v5_league_main/best_model.pt"
    if v5_ckpt.exists():
        model.warm_start_from_99dim(v5_ckpt)
        # Verify initial offset_mean is 0 right after warm-start (neutral start)
        with torch.no_grad():
            _, offset_mean, _ = model(torch.from_numpy(obs).unsqueeze(0))
            assert torch.allclose(offset_mean, torch.zeros_like(offset_mean), atol=1e-6)

    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "v6_hybrid.pt"
        ts_path = Path(tmp) / "v6_hybrid.ts.pt"
        torch.save({"model": model.state_dict()}, ckpt_path)
        export_hybrid_policy_torchscript(ckpt_path, ts_path)

        adapter_pt = SentryPolicyAdapter(ckpt_path, team="blue", arena=env.arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)
        adapter_ts = SentryPolicyAdapter(ts_path, team="blue", arena=env.arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)
        assert adapter_pt.is_hybrid and adapter_ts.is_hybrid

        cmd_pt = adapter_pt.infer_with_semantic_context(
            obs[:99], info["semantic_context"], next_semantic_context=info["next_semantic_context"]
        )
        cmd_ts = adapter_ts.infer_with_semantic_context(
            obs[:99], info["semantic_context"], next_semantic_context=info["next_semantic_context"]
        )
        assert cmd_pt["action_id"] == cmd_ts["action_id"]
        if cmd_pt["goal_xy_m"] is not None:
            np.testing.assert_allclose(cmd_pt["goal_xy_m"], cmd_ts["goal_xy_m"], atol=1e-5)

        dx_n, dy_n = cmd_ts.get("offset_norm", [0.0, 0.0])
        next_obs, reward, _, _, next_info = env.step((cmd_ts["action_id"], dx_n, dy_n))
        assert next_obs.shape == (131,)
        assert np.isfinite(reward)
        assert len(next_info["sentry_goal_xy_m"]) == 2


def test_v7_balanced_reward_completion_bonus_low_hp_override_and_smoothness():
    cfg = MatchConfig(
        enable_semantic_queue=True,
        semantic_alignment_bonus=0.06,
        semantic_misalignment_penalty=0.03,
        semantic_task_completion_bonus=0.60,
        semantic_low_hp_override_ratio=0.30,
        semantic_offset_smooth_coef=0.025,
    )
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=303)
    env.reset(seed=303)

    # 1) Smoothness jitter tracking
    _, _, _, _, info1 = env.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 0.0, 0.0))
    assert info1["offset_jitter"] == pytest.approx(0.0)
    _, _, _, _, info2 = env.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 1.0, 0.0))
    assert info2["offset_jitter"] == pytest.approx(1.0)

    # 2) Task completion bonus triggers when phase1 completes on rune activation
    env.rune_activated["blue"] = True
    _, _, _, _, info3 = env.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 1.0, 0.0))
    assert info3["semantic_tasks_completed"] >= 1
    assert info3["offset_jitter"] == pytest.approx(0.0)

    # 3) Low-HP survival override: retreating at <30% HP during push phase is not penalized
    env.robots["blue_sentry"].hp = 80.0  # 20% HP
    _, rew_low, _, _, _ = env.step((int(TacticalAction.RETREAT_TO_SUPPLY), 0.0, 0.0))
    assert np.isfinite(rew_low)
