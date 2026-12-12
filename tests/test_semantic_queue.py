"""Unit and integration tests for Radar SemanticQueue -> RL policy -> waypoint closed loop."""
from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import pytest
import torch

from rmuc2027_sim.deploy_adapter import (
    OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
    ActorCritic,
    SentryPolicyAdapter,
)
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    SyntheticArena25D,
    TacticalAction,
)
from rmuc2027_sim.semantic_queue import (
    DEFAULT_FALLBACK_CONTEXT,
    SEMANTIC_OBS_DIM,
    SemanticQueue,
    encode_semantic_context,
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


def test_semantic_queue_sequential_progression_and_edit():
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
    ctx = q.tick(100, {"done_a": {"value": False, "valid": True, "sample_ms": 100}})
    assert ctx["tactic"] == "support"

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
    assert q.current_context()["tactic"] == "retreat"

    # Complete urgent after 500ms active
    q.tick(200, {})
    q.tick(700, {})
    assert q.current_item_id() == "a"

    # Complete a, then b -> fallback
    q.tick(800, {"done_a": {"value": True, "valid": True, "sample_ms": 800}})
    assert q.current_item_id() == "b"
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


def test_env_semantic_queue_obs_dim_events_and_radar_hot_replace():
    cfg = MatchConfig(enable_semantic_queue=True, enable_second_infantry=True, opening_rune_probability=1.0)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=101)
    obs, info = env.reset(seed=101)

    assert env.obs_dim == OBS_DIM + SEMANTIC_OBS_DIM == 115
    assert obs.shape == (115,)
    assert info["semantic_item_id"] == "blue_phase1_opening_rune_cover"
    assert info["semantic_context"] == {"tactic": "support", "priority": "central_buff", "aggression": "balanced"}
    np.testing.assert_allclose(obs[99:], encode_semantic_context(info["semantic_context"]))

    # Event 1: Opening small rune activates -> advances phase1 to phase2 (push central_buff)
    env.rune_activated["blue"] = True
    obs, _, _, _, info = env.step(int(TacticalAction.CONTEST_CENTRAL_BUFF))
    assert info["semantic_item_id"] == "blue_phase2_contest_central"
    assert info["semantic_context"]["tactic"] == "push"
    np.testing.assert_allclose(obs[99:], encode_semantic_context(info["semantic_context"]))

    # Event 2: Blue base drops below 70% HP -> radar dynamically inserts emergency base defense
    env.blue_base_hp = env.config.base_max_hp * 0.50
    obs, _, _, _, info = env.step(int(TacticalAction.DEFEND_BASE))
    assert info["semantic_item_id"].startswith("blue_emergency_base_")
    assert info["semantic_context"] == {"tactic": "hold", "priority": "base", "aggression": "defensive"}
    np.testing.assert_allclose(obs[99:], encode_semantic_context(info["semantic_context"]))

    # Event 3: External radar replaces queue live -> model obs updates immediately
    env.radar_replace_queue(
        "blue",
        "radar_live_override",
        [
            _make_item(
                "custom_harass",
                "engage",
                "heavy_disrupt",
                "aggressive",
                _ev_atom("match.time_s", 420.0, ">="),
            )
        ],
        DEFAULT_FALLBACK_CONTEXT,
    )
    obs_after = env._build_observation()
    assert env.get_semantic_queue_snapshot("blue")["current_item_id"] == "custom_harass"
    np.testing.assert_allclose(
        obs_after[99:],
        encode_semantic_context({"tactic": "engage", "priority": "heavy_disrupt", "aggression": "aggressive"}),
    )


def test_semantic_alignment_reward_and_closed_loop_model_waypoint_control():
    cfg = MatchConfig(enable_semantic_queue=True, semantic_alignment_bonus=0.15, semantic_misalignment_penalty=0.05)
    env = RMUC2027SentryEnv(arena=SyntheticArena25D(), config=cfg, seed=202)
    obs, info = env.reset(seed=202)

    # Check reward alignment directly
    retreat_ctx = {"tactic": "retreat", "priority": "base", "aggression": "defensive"}
    assert env._semantic_alignment_reward(int(TacticalAction.RETREAT_TO_SUPPLY), retreat_ctx) == pytest.approx(0.15)
    assert env._semantic_alignment_reward(int(TacticalAction.HARASS_ENEMY_MINER), retreat_ctx) == pytest.approx(-0.05)

    # End-to-end closed loop: 115-dim model + SentryPolicyAdapter consumes queue context -> outputs waypoint -> steps env
    model = ActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=env.NUM_ACTIONS, hidden=64)
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_path = Path(tmp) / "semantic_policy.pt"
        torch.save({"model": model.state_dict()}, ckpt_path)
        adapter = SentryPolicyAdapter(ckpt_path, team="blue", arena=env.arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)

        cmd = adapter.infer_with_semantic_context(obs[:99], info["semantic_context"])
        assert cmd["semantic_context"] == info["semantic_context"]
        assert 0 <= cmd["action_id"] < env.NUM_ACTIONS

        next_obs, reward, term, trunc, next_info = env.step(cmd["action_id"])
        assert next_obs.shape == (115,)
        assert np.isfinite(reward)
        assert "sentry_goal_xy_m" in next_info
        assert len(next_info["sentry_goal_xy_m"]) == 2
