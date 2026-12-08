"""Unit tests for SentryPolicyAdapter (ROS2/Nav2 deployment adapter)."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest

from rmuc2027_sim.deploy_adapter import (
    OBS_DIM,
    SentryPolicyAdapter,
    export_policy_torchscript,
)
from rmuc2027_sim.env import (
    RMUC2027SentryEnv,
    TacticalAction,
    _semantic_anchor,
    load_default_arena,
)

SEED_A_CKPT = Path("/home/zwz666/rmuc2027_sentry_rl/outputs/v2_seedA_2027/best_model.pt")


def test_load_checkpoint_and_infer() -> None:
    assert SEED_A_CKPT.exists(), f"Missing Seed A checkpoint: {SEED_A_CKPT}"
    arena = load_default_arena()
    adapter = SentryPolicyAdapter(SEED_A_CKPT, team="blue", arena=arena)
    assert not adapter.is_torchscript

    env = RMUC2027SentryEnv(arena=arena, seed=42)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (OBS_DIM,)

    cmd1 = adapter.infer(obs)
    cmd2 = adapter.infer(obs)
    assert cmd1 == cmd2  # deterministic
    assert cmd1["tactical_action"] in {a.name for a in TacticalAction}
    assert isinstance(cmd1["safety_shield_applied"], bool)
    if cmd1["posture"] is None:
        assert isinstance(cmd1["goal_xy_m"], list) and len(cmd1["goal_xy_m"]) == 2
        assert not adapter.is_in_restricted_zone(cmd1["goal_xy_m"][0], cmd1["goal_xy_m"][1])
    else:
        assert cmd1["posture"] in ("attack", "defense", "move")
        assert cmd1["goal_xy_m"] is None


def test_obs_validation() -> None:
    adapter = SentryPolicyAdapter(SEED_A_CKPT, team="blue")
    with pytest.raises(ValueError):
        adapter.infer(np.zeros(98, dtype=np.float32))
    with pytest.raises(ValueError):
        adapter.infer(np.zeros((1, OBS_DIM), dtype=np.float32))
    bad = np.zeros(OBS_DIM, dtype=np.float32)
    bad[0] = np.nan
    with pytest.raises(ValueError):
        adapter.infer(bad)
    bad[0] = np.inf
    with pytest.raises(ValueError):
        adapter.infer(bad)


def test_cpu_inference_latency_under_2ms() -> None:
    adapter = SentryPolicyAdapter(SEED_A_CKPT, team="blue")
    obs = np.zeros(OBS_DIM, dtype=np.float32)
    # Warmup
    for _ in range(20):
        adapter.infer(obs)
    n_iters = 200
    t0 = time.perf_counter()
    for _ in range(n_iters):
        adapter.infer(obs)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / n_iters
    assert avg_ms < 2.0, f"Expected < 2.0 ms/step on CPU, got {avg_ms:.3f} ms"


def test_all_actions_mapping_and_safety_shield() -> None:
    arena = load_default_arena()
    adapter = SentryPolicyAdapter(SEED_A_CKPT, team="blue", arena=arena)

    for act in TacticalAction:
        cmd = adapter.action_to_command(int(act))
        assert cmd["tactical_action"] == act.name
        if act in (
            TacticalAction.SWITCH_POSTURE_ATTACK,
            TacticalAction.SWITCH_POSTURE_DEFENSE,
            TacticalAction.SWITCH_POSTURE_MOVE,
        ):
            assert cmd["goal_xy_m"] is None
            assert cmd["posture"] in ("attack", "defense", "move")
            assert cmd["safety_shield_applied"] is False
        else:
            assert isinstance(cmd["goal_xy_m"], list) and len(cmd["goal_xy_m"]) == 2
            assert cmd["posture"] is None
            assert not adapter.is_in_restricted_zone(cmd["goal_xy_m"][0], cmd["goal_xy_m"][1])

    # Explicitly test R56/R57/R64 restricted zones trigger hard safety shield
    for zone_name in ("enemy_base", "enemy_supply", "enemy_workbench", "dart_launch", "enemy_dart_launch"):
        zx, zy = _semantic_anchor(arena, zone_name, "blue")
        cmd = adapter.action_to_command(
            int(TacticalAction.HARASS_ENEMY_MINER),
            context={"enemy_he_xy": (zx, zy)},
        )
        assert cmd["safety_shield_applied"] is True, f"Shield did not trigger for {zone_name}"
        gx, gy = cmd["goal_xy_m"]
        assert not adapter.is_in_restricted_zone(gx, gy), f"Shielded point still in restricted zone for {zone_name}"


def test_torchscript_export_and_parity(tmp_path: Path) -> None:
    ts_path = export_policy_torchscript(SEED_A_CKPT, tmp_path / "sentry_policy.ts.pt")
    assert ts_path.exists()

    arena = load_default_arena()
    adapter_pt = SentryPolicyAdapter(SEED_A_CKPT, team="blue", arena=arena)
    adapter_ts = SentryPolicyAdapter(ts_path, team="blue", arena=arena)
    assert adapter_ts.is_torchscript

    rng = np.random.default_rng(123)
    for _ in range(25):
        obs = rng.standard_normal(OBS_DIM).astype(np.float32)
        assert adapter_ts.predict_action(obs) == adapter_pt.predict_action(obs)
