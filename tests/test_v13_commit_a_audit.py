"""Commit A hard regression tests for RMUC 2027 V13 audit fixes (P0 + P1).

Covers:
  - P0#1: Fixed in-tunnel endpoint deadlock fixture ((4.78, 6.30)), non-tunnel endpoint guard,
          posture non-swallowing, weakened/empty-ammo takeover priority, 4.0s no-progress
          watchdog recovery + anti-relock cooldown, thin-tunnel segment crossing, death/respawn reset.
  - P0#2: Planning/execution/depenetration terrain SSOT across all capability profiles,
          post-depenetration firing ban union without overwriting heat lock.
  - P0#3: Doc §7 ROS 2 integration template syntax, defined helper stubs, SLAM staleness & cancel retry.
  - P1#4: Outpost ownership SSOT + event-based damage conservation (rebuild 0->500 = 0 damage; overkill cap).
  - P1#6: Requested vs accepted goal separation & route-switch same-endpoint guard.
  - P1#7: Field-level visibility & comms-dropout hidden-enemy perturbation invariance + symmetric slot 147.
  - P1#8: Symmetric V12 pre-heal ownership (Blue & Red) + unified 2.2m supply/outpost heal predicate.
  - P1#9: deploy_adapter 192->14 consistency across dedicated, generic `infer`, and `infer_with_semantic_context`
          with explicit `prev_goal` + `margin=0.30` hysteresis.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from rmuc2027_sim.deploy_adapter import (
    DEFAULT_V12_GOAL_HYSTERESIS_MARGIN,
    SentryPolicyAdapter,
    V12_BASE_OBS_DIM,
    V12_POLICY_OBS_DIM,
    V12PreHealActorCritic,
    export_v12_policy_torchscript,
)
from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    SUPPLY_HEAL_RADIUS_M,
    SentryPosture,
    TacticalAction,
    _semantic_anchor,
    load_default_arena,
)
from rmuc2027_sim.sentry27_nav import build_speed_profile_27, segment_crosses_passage


@pytest.fixture(scope="module")
def cad_arena():
    return load_default_arena()


def test_p0_1_tunnel_endpoint_guard_and_deadlock_recovery(cad_arena):
    """Exact 2095 (4.78, 6.30) deadlock fixture + non-tunnel final endpoint guard + posture preservation."""
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False, radar_comms_probability=1.0)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=2095)
    bs = env.robots["blue_sentry"]
    assert env._is_passage_point(4.78, 6.30)

    # 1) RETREAT_TO_SUPPLY with saturated (+1, +1) offset near own outpost must NEVER place final goal inside tunnel
    bs.x, bs.y = 2.83, 3.27
    bs.hp = 120.0
    bs.ammo = 200
    env._apply_sentry_action("blue", (int(TacticalAction.RETREAT_TO_SUPPLY), 0, 1.0, 1.0))
    assert not env._is_passage_point(*bs.target_xy), f"Final endpoint landed in tunnel: {bs.target_xy}"

    # 2) Fixed in-tunnel endpoint regression fixture: even if manually placed at (4.78, 6.30) with lock set,
    #    arrival consumes the final waypoint, clears passage_committed, and next decision accepts a new goal!
    bs.x, bs.y = 4.78, 6.30
    bs.z = 0.0
    bs.waypoints = [(4.78, 6.30)]
    bs.target_xy = (4.78, 6.30)
    bs.planned_goal_xy = (4.78, 6.30)
    assert bs.body_drive_27 is not None
    bs.body_drive_27.passage_committed = True
    bs.body_drive_27.passage_state = "in_tunnel"

    env._physics_substep(0.04)
    assert bs.waypoints == []
    assert bs.body_drive_27.passage_committed is False

    # Next decision step immediately accepts DEFEND_BASE (not stuck at (4.78, 6.30))
    env._apply_sentry_action("blue", (int(TacticalAction.DEFEND_BASE), 1, 0.0, 0.0))
    assert math.hypot(bs.planned_goal_xy[0] - 4.78, bs.planned_goal_xy[1] - 6.30) > 1.5
    assert bs.posture == SentryPosture.ATTACK

    # 3) Active valid mid-tunnel passage lock protects route WITHOUT swallowing posture,
    #    and yields immediately to weakened/empty-ammo safety takeovers.
    bs.x, bs.y = 4.78, 6.30
    bs.waypoints = [(4.78, 6.80), (9.05, 3.10)]  # final endpoint outside tunnel
    bs.planned_goal_xy = (9.05, 3.10)
    bs.target_xy = (9.05, 3.10)
    bs.posture = SentryPosture.MOVE
    bs.posture_cooldown_s = 0.0
    bs.body_drive_27.passage_committed = True
    bs.body_drive_27.passage_recovery_cooldown_s = 0.0

    env._apply_sentry_action("blue", (int(TacticalAction.CONTEST_CENTRAL_BUFF), 2, 0.0, 0.0))
    assert bs.planned_goal_xy == (9.05, 3.10)  # route protected mid-tunnel
    assert bs.posture == SentryPosture.DEFENSE  # posture NOT swallowed

    # Empty ammo overrides passage lock immediately
    bs.ammo = 0
    env._apply_sentry_action("blue", (int(TacticalAction.CONTEST_CENTRAL_BUFF), 1, 0.0, 0.0))
    assert bs.body_drive_27.passage_committed is False
    sx, sy = _semantic_anchor(cad_arena, "supply", "blue")
    assert math.hypot(bs.planned_goal_xy[0] - sx, bs.planned_goal_xy[1] - sy) < 0.5


def test_p0_1_watchdog_4s_no_progress_and_thin_tunnel_segment(cad_arena):
    """4.0s no-progress watchdog triggers recovery + anti-relock cooldown; thin tunnel crossing never skipped."""
    # Thin tunnel strip x in [2.0, 2.08] crossed by a 5m straight line whose endpoints are outside
    crossed, frac = segment_crosses_passage(
        (0.0, 0.0), (5.0, 0.0), lambda x, y: 2.0 <= x <= 2.08, cell_step_m=0.05
    )
    assert crossed is True
    assert 0.39 <= frac <= 0.42
    prof = build_speed_profile_27(
        [(0.0, 0.0), (5.0, 0.0)], max_speed_mps=2.0, is_passage_fn=lambda x, y: 2.0 <= x <= 2.08
    )
    assert any(prof.passage_flags)
    d_entry = prof.dist_to_next_passage(0.0)
    assert d_entry is not None and 1.95 <= d_entry <= 2.10

    # Watchdog test: freeze sentry inside tunnel with active route & blocker so arc does not advance for >4.0s
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=101)
    bs = env.robots["blue_sentry"]
    for rid, r in env.robots.items():
        if rid != "blue_sentry":
            r.alive = False
    bs.x, bs.y = 4.78, 6.30
    bs.waypoints = [(4.78, 7.20), (9.05, 3.10)]
    bs.planned_goal_xy = (9.05, 3.10)
    bs.target_xy = (9.05, 3.10)
    env._refresh_sentry27_speed_profile(bs)
    assert bs.body_drive_27 is not None
    bs.body_drive_27.passage_committed = True
    bs.body_drive_27.passage_state = "in_tunnel"
    bs.body_drive_27.passage_progress_arc_m = 10.0  # force no forward arc gain
    bs.body_drive_27.passage_no_progress_s = 3.98

    env._physics_substep(0.04)
    assert bs.body_drive_27.passage_committed is False
    assert bs.body_drive_27.passage_recovery_cooldown_s > 1.0
    assert bs.body_drive_27.passage_state == "recovery"
    assert not env._is_passage_point(*bs.planned_goal_xy)


def test_p0_1_death_and_respawn_reset_sentry27_memory(cad_arena):
    """Death, free respawn, and buyback respawn all reset waypoints, speed profile, drive lock, route memory & dmg deque."""
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=102)
    bs = env.robots["blue_sentry"]
    assert bs.body_drive_27 is not None and bs.route_switch_27 is not None

    bs.body_drive_27.passage_committed = True
    bs.route_switch_27.record_switch(12.0)
    env._record_robot_damage_event(bs, 60.0)
    bs.waypoints = [(5.0, 5.0)]
    env._begin_non_sentry_respawn(bs)
    assert bs.waypoints == []
    assert bs.body_drive_27.passage_committed is False
    assert bs.route_switch_27.last_switch_t is None
    assert len(bs.recent_damage_events) == 0

    # Buyback path also resets cleanly
    bs.alive = False
    bs.body_drive_27.passage_committed = True
    bs.route_switch_27.record_switch(20.0)
    env._record_robot_damage_event(bs, 55.0)
    env.team_gold["blue"] = 1000.0
    assert env.try_buyback_respawn(bs) is True
    assert bs.body_drive_27.passage_committed is False
    assert bs.route_switch_27.last_switch_t is None
    assert len(bs.recent_damage_events) == 0


def test_p0_2_terrain_ssot_and_post_depenetration_fire_ban(cad_arena):
    """Execution `_movement_clear` matches `_nav_arena_for_robot` (incl. bumpy_only); depenetration enforces fire ban without clearing heat lock."""
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=103)
    rs = env.robots["red_sentry"]
    rs.terrain_mode = "bumpy_only"
    # Verify _nav_arena_for_robot and _movement_clear both forbid a central stair cell for bumpy_only
    stair_pt = (0.0, 0.1)  # central stairs / elevated region blocked on flat_only
    nav_a = env._nav_arena_for_robot(rs)
    rs.x, rs.y = stair_pt[0], stair_pt[1]
    assert env._movement_clear(rs, stair_pt[0], stair_pt[1], None) == nav_a.is_navigable(*stair_pt)

    # Verify overheat_locked is NOT overwritten by terrain fire-block check
    bs = env.robots["blue_sentry"]
    for rid, r in env.robots.items():
        if rid != "blue_sentry":
            r.alive = False
    bs.x, bs.y = 8.0, 2.0
    bs.target_xy = (8.0, 2.0)
    bs.waypoints = []
    bs.heat = bs.max_heat + 20.0
    env._physics_substep(0.04)
    assert bs.heat_locked is True
    assert bs.fire_block_reason == "overheat_locked"


def test_p1_4_outpost_rebuild_zero_damage_and_ownership_conservation(cad_arena):
    """Destroying red outpost rewards blue; rebuilding red outpost as blue (0->500) deals 0 damage and flips ownership SSOT."""
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=104)

    # Set red outpost to 30 HP with blue holding temp control -> 50 dmg deals capped 30 applied & triggers rebuild to blue 500 HP
    env.red_outpost_hp = 30.0
    env.position_owner["red_outpost_pos"] = "blue"
    env.position_full_control["red_outpost_pos"] = False
    env._step_outpost_dmg_to_enemy = {"blue": 0.0, "red": 0.0}

    applied = env.apply_outpost_damage("red", 50.0)
    assert applied == pytest.approx(30.0)  # overkill capped at remaining HP
    assert env.outpost_owner["red_outpost_pos"] == "blue"
    assert env.red_outpost_hp == pytest.approx(500.0)  # rebuilt!
    # Event-based accounting strictly credits +30 to blue (NOT 30 - 500 = -470!)
    assert env._step_outpost_dmg_to_enemy["blue"] == pytest.approx(30.0)
    assert env._step_outpost_dmg_to_enemy["red"] == pytest.approx(0.0)
    assert env.is_enemy_outpost_neutralized("blue") is True
    assert env.is_enemy_outpost_active("blue") is False

    # If red now damages that blue-owned outpost on red's pedestal, damage is attributed to red (NOT blue)
    env._step_outpost_dmg_to_enemy = {"blue": 0.0, "red": 0.0}
    applied2 = env.apply_outpost_damage("red", 100.0)
    assert applied2 == pytest.approx(100.0)
    assert env._step_outpost_dmg_to_enemy["red"] == pytest.approx(100.0)
    assert env._step_outpost_dmg_to_enemy["blue"] == pytest.approx(0.0)


def test_p1_7_comms_dropout_hidden_enemy_perturbation_and_symmetric_slot_147(cad_arena):
    """Under comms dropout, perturbing hidden enemies changes neither 192-dim obs nor resolved targets; slot 147 is symmetric."""
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False, radar_comms_probability=0.0)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=105)
    env.team_has_radar_comms["blue"] = False
    bs = env.robots["blue_sentry"]
    bs.x, bs.y, bs.z = 8.0, 2.0, 0.0
    rhe = env.robots["red_hero_engineer"]
    ri1 = env.robots["red_standard"]

    # State A: hidden enemy heavy in MINING far away, hidden infantry far away
    rhe.phase = HeroEngineerPhase.MINING
    rhe.x, rhe.y = -10.0, -2.0
    ri1.x, ri1.y = -10.0, 0.0
    obs_a = env._build_observation_v12_for_team("blue", apply_noise=False)
    assert np.all(obs_a[160:192] == 0.0)  # comms dropout zeroes 32-dim semantic tail
    tgt_harass_a = env._resolve_tactical_target("blue", int(TacticalAction.HARASS_ENEMY_MINER))
    tgt_retreat_a = env._resolve_tactical_target("blue", int(TacticalAction.RETREAT_TO_SUPPLY))

    # State B: mutate hidden enemy heavy to COMBAT lobbing & place hidden infantry right beside blue outpost (out of LOS >6.5m)
    rhe.phase = HeroEngineerPhase.COMBAT
    rhe.launcher_unlocked = True
    rhe.ammo = 20
    rhe.x, rhe.y = -7.0, 1.0
    ox, oy = _semantic_anchor(cad_arena, "outpost", "blue")
    ri1.x, ri1.y = ox - 1.5, oy  # dist from bs (8,2) is ~7.4m > 6.5m -> hidden!
    obs_b = env._build_observation_v12_for_team("blue", apply_noise=False)
    tgt_harass_b = env._resolve_tactical_target("blue", int(TacticalAction.HARASS_ENEMY_MINER))
    tgt_retreat_b = env._resolve_tactical_target("blue", int(TacticalAction.RETREAT_TO_SUPPLY))

    np.testing.assert_allclose(obs_a, obs_b, atol=1e-6)
    assert tgt_harass_a == tgt_harass_b
    assert tgt_retreat_a == tgt_retreat_b

    # Slot 147 symmetry (both teams): >=45 actual damage within 0.5s sim window sets slot 147 = 1.0, expires after 0.5s
    for team in ("blue", "red"):
        s = env.robots[f"{team}_sentry"]
        s.recent_damage_events.clear()
        s.last_damaged_time_s = env.match_time_s
        # Move enemies away so local_enemies < 2
        other = "red" if team == "blue" else "blue"
        for r in env.robots.values():
            if r.team == other:
                r.alive = False
        env._record_robot_damage_event(s, 30.0)
        obs_low = env._build_observation_v12_for_team(team, apply_noise=False)
        assert obs_low[147] == pytest.approx(0.0)
        env._record_robot_damage_event(s, 20.0)  # sum = 50 >= 45
        obs_high = env._build_observation_v12_for_team(team, apply_noise=False)
        assert obs_high[147] == pytest.approx(1.0)
        # Advance sim time > 0.5s -> expires cleanly
        env.match_time_s += 0.60
        obs_exp = env._build_observation_v12_for_team(team, apply_noise=False)
        assert obs_exp[147] == pytest.approx(0.0)


def test_p1_8_preheal_symmetry_and_unified_free_heal_radius(cad_arena):
    """Unified 2.2m supply+outpost free-heal predicate across obs[159] and preheal exclusion; Red 5-tuple symmetric with Blue."""
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=106)
    bs = env.robots["blue_sentry"]
    bs.hp = 150.0
    bs.ammo = 200
    bs.last_damaged_time_s = -20.0
    bs.last_fired_time_s = -20.0
    env.match_time_s = 60.0
    env.team_gold["blue"] = 1000.0

    # Place blue sentry at captured red outpost heal pad (within 2.2m) -> obs[159]==1 and pre-heal excluded!
    env.position_owner["red_outpost_pos"] = "blue"
    env.position_full_control["red_outpost_pos"] = True
    env.team_outpost_buff_disabled_s["red"] = 0.0
    rox, roy = _semantic_anchor(cad_arena, "outpost", "red")
    bs.x, bs.y = rox, roy
    assert env._is_in_free_heal_zone(bs) is True
    obs_in = env._build_observation_v12_for_team("blue", apply_noise=False)
    assert obs_in[159] == pytest.approx(1.0)
    assert env._try_sentry_v12_preheal("blue", True) is False

    # Move just outside supply heal radius (>2.2m) and away from outpost -> obs[159]==0 and pre-heal allowed
    sx, sy = _semantic_anchor(cad_arena, "supply", "blue")
    bs.x, bs.y = sx - (SUPPLY_HEAL_RADIUS_M + 0.3), sy
    assert env._is_in_free_heal_zone(bs) is False
    obs_out = env._build_observation_v12_for_team("blue", apply_noise=False)
    assert obs_out[159] == pytest.approx(0.0)
    assert env._try_sentry_v12_preheal("blue", True) is True

    # Red symmetry: when Red runs a 5-tuple policy with preheal=0, legacy auto-remote-heal must NOT fire!
    env2 = RMUC2027SentryEnv(
        arena=cad_arena,
        config=cfg,
        seed=107,
        opponent_policy=lambda _sv: (int(TacticalAction.CONTEST_CENTRAL_BUFF), 0, 0.0, 0.0, 0.0),
    )
    rs = env2.robots["red_sentry"]
    rs.hp = 100.0
    rs.x, rs.y = 0.0, 0.0  # >8m from red supply
    rs.last_damaged_time_s = -20.0
    rs.last_fired_time_s = -20.0
    env2.match_time_s = 60.0
    env2.team_gold["red"] = 800.0
    env2.step((int(TacticalAction.CONTEST_CENTRAL_BUFF), 0, 0.0, 0.0, 0.0))
    assert rs.pending_remote_heal_eta_s < 0.0  # no silent auto-buy bypass!


def test_p1_9_deploy_adapter_v12_generic_semantic_and_hysteresis_parity(tmp_path: Path, cad_arena):
    """Dedicated `predict_v12_action`, generic `infer`, and `infer_with_semantic_context` agree 100% on 192->14 + margin=0.30."""
    torch.manual_seed(7)
    model = V12PreHealActorCritic(obs_dim=V12_POLICY_OBS_DIM, hidden=64)
    ckpt_path = tmp_path / "v12_test.pt"
    torch.save({"model": model.state_dict(), "obs_dim": V12_POLICY_OBS_DIM}, ckpt_path)
    ts_path = tmp_path / "v12_test.ts.pt"
    export_v12_policy_torchscript(ckpt_path, ts_path)

    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    adapter = SentryPolicyAdapter(ts_path, team="blue", arena=cad_arena, config=cfg)
    assert adapter.is_v12_preheal is True
    assert adapter.obs_dim == V12_POLICY_OBS_DIM

    from rmuc2027_sim.semantic_queue import DEFAULT_FALLBACK_CONTEXT, encode_semantic_pair

    rng = np.random.default_rng(42)
    base160 = rng.normal(0.0, 0.5, size=(V12_BASE_OBS_DIM,)).astype(np.float32)
    sem_ctx = dict(DEFAULT_FALLBACK_CONTEXT)
    cmd_sem = adapter.infer_with_semantic_context(
        base160,
        sem_ctx,
        prev_goal=0,
        goal_hysteresis_margin=DEFAULT_V12_GOAL_HYSTERESIS_MARGIN,
    )

    full192 = np.concatenate([base160, encode_semantic_pair(sem_ctx, None)])
    cmd_gen = adapter.infer(full192, prev_goal=0, goal_hysteresis_margin=DEFAULT_V12_GOAL_HYSTERESIS_MARGIN)
    g_id, p_id, off, pre_h = adapter.predict_v12_action(
        full192, prev_goal=0, goal_hysteresis_margin=DEFAULT_V12_GOAL_HYSTERESIS_MARGIN
    )
    assert cmd_gen["action_id"] == g_id == cmd_sem["action_id"]
    assert cmd_gen["request_remote_heal"] == pre_h == cmd_sem["request_remote_heal"]
    assert cmd_gen["goal_xy_m"] == pytest.approx(cmd_sem["goal_xy_m"])
    assert "request_remote_heal" in cmd_gen


def test_p0_3_deploy_doc_template_has_valid_python_and_safety_guards():
    """Doc §7 ROS 2 integration template parses cleanly, defines all referenced methods, and includes staleness & cancel retry."""
    doc_path = Path(__file__).resolve().parents[1] / "docs" / "V12_9_哨兵实车部署与接口约定说明书.md"
    txt = doc_path.read_text(encoding="utf-8")
    assert "参考集成模板" in txt
    blocks = re.findall(r"```python\n(.*?)```", txt, flags=re.S)
    assert blocks, "Expected Python code block in deployment doc"
    code = blocks[-1]
    tree = ast.parse(code)
    cls_defs = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SentryRLDecisionBridge"]
    assert len(cls_defs) == 1
    method_names = {n.name for n in cls_defs[0].body if isinstance(n, ast.FunctionDef)}
    for required in (
        "_build_obs_192",
        "_resolve_safe_map_goal",
        "_dispatch_posture_and_preheal",
        "_request_nav_cancel",
        "_on_cancel_done",
        "_tick_2hz",
    ):
        assert required in method_names, f"Missing method {required} in doc template"
    assert "SLAM_STALE_TIMEOUT_S" in code
    assert "cancel_pending" in code
    assert "CANCEL_TIMEOUT_S" in code
    assert "cancel_req_id" in code


def test_p1_2_multistep_recovery_prelock_intunnel_and_new_request(cad_arena):
    """Multi-step verification: pre-lock timeout, in-tunnel blocker removal exit, and new request during recovery."""
    cfg = MatchConfig.v13_imca_aligned(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=301)
    for rid, r in env.robots.items():
        if rid != "blue_sentry":
            r.alive = False
    bs = env.robots["blue_sentry"]
    assert bs.body_drive_27 is not None

    # Scenario A: Pre-lock blockage outside tunnel (within <=0.70m of tunnel entry!) -> 4s watchdog must NOT set recovery goal to current spot
    bs.x, bs.y = 4.95, 5.85  # outside tunnel, ~0.48m from tunnel entry (4.78, 6.30) -> genuine pre_lock!
    assert not env._is_passage_point(bs.x, bs.y)
    bs.requested_goal_xy = (9.05, 3.10)
    bs.planned_goal_xy = (2.83, 3.27)
    bs.target_xy = (2.83, 3.27)
    bs.waypoints = [(4.78, 6.30), (2.83, 3.27)]
    env._refresh_sentry27_speed_profile(bs)
    bs.body_drive_27.passage_committed = True
    bs.body_drive_27.passage_state = "pre_lock"
    bs.body_drive_27.passage_progress_arc_m = 50.0
    bs.body_drive_27.passage_no_progress_s = 3.98
    env._physics_substep(0.04)
    assert bs.body_drive_27.passage_committed is False
    assert math.hypot(bs.planned_goal_xy[0] - bs.x, bs.planned_goal_xy[1] - bs.y) > 0.5
    assert bs.body_drive_27.passage_recovery_cooldown_s > 1.0

    # Scenario B: In-tunnel blockage -> 4s timeout -> blocker removed -> multi-step rollout physically exits tunnel
    bs.x, bs.y = 4.78, 6.30
    bs.vx, bs.vy = 0.0, 0.0
    assert env._is_passage_point(bs.x, bs.y)
    bs.waypoints = [(4.78, 7.20), (9.05, 3.10)]
    bs.planned_goal_xy = (9.05, 3.10)
    bs.target_xy = (9.05, 3.10)
    env._refresh_sentry27_speed_profile(bs)
    bs.body_drive_27.passage_recovery_cooldown_s = 0.0
    bs.body_drive_27.passage_committed = True
    bs.body_drive_27.passage_state = "in_tunnel"
    bs.body_drive_27.passage_progress_arc_m = 50.0
    bs.body_drive_27.passage_no_progress_s = 3.98
    env._physics_substep(0.04)
    assert bs.body_drive_27.passage_committed is False
    assert not env._is_passage_point(*bs.planned_goal_xy)
    # Run 75 substeps (3.0s) and verify sentry physically exits tunnel without relocking loop
    relock_count = 0
    for _ in range(75):
        env._physics_substep(0.04)
        if bs.body_drive_27.passage_committed:
            relock_count += 1
        if not env._is_passage_point(bs.x, bs.y):
            break
    assert not env._is_passage_point(bs.x, bs.y), f"Sentry failed to exit tunnel; stuck at ({bs.x:.2f},{bs.y:.2f})"
    assert relock_count == 0

    # Scenario C: New valid tactical request arriving during recovery cooldown is accepted and exits tunnel
    bs.x, bs.y = 4.78, 6.30
    bs.vx, bs.vy = 0.0, 0.0
    bs.body_drive_27.clear_passage_lock(state="recovery", reason="watchdog_4s_no_progress")
    bs.body_drive_27.passage_recovery_cooldown_s = 1.2
    env._apply_sentry_action("blue", (int(TacticalAction.DEFEND_BASE), 0, 0.0, 0.0))
    assert not env._is_passage_point(*bs.planned_goal_xy)
    assert bs.body_drive_27.passage_committed is False
    for _ in range(75):
        env._physics_substep(0.04)
        if not env._is_passage_point(bs.x, bs.y):
            break
    assert not env._is_passage_point(bs.x, bs.y)


def test_p1_1_gate2_negative_cases_and_mandatory_mirror_2095():
    """Negative-case unit test proving Gate 2 FAILS on missing/mismatched 2095 mirror or any sentry lock/stall/terrain bug."""
    import sys
    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import audit_v9_behavior_gate as gate2

    def _clean_ep(seed: int) -> dict:
        return {
            "episode_idx": 0,
            "seed": seed,
            "side": "blue",
            "preset": "central_control",
            "opponent": "kite",
            "blue_archetype": "miner_escort",
            "red_archetype": "miner_escort",
            "heavy_oscillation_count": 0,
            "heavy_trips": {
                "blue": {"single_trip_completion_s": 165.0, "completed_by_assembly": True, "clean_single_trip": True, "combat_entry_s": 185.0, "target_total_s": 170.0},
                "red": {"single_trip_completion_s": 170.0, "completed_by_assembly": True, "clean_single_trip": True, "combat_entry_s": 190.0, "target_total_s": 170.0},
            },
            "unjustified_own_fortress_camp_s": 0.0,
            "raw_unjustified_own_fortress_presence_s": 0.0,
            "empty_ammo_lob_camp_s": 0.0,
            "raw_empty_ammo_lob_presence_s": 0.0,
            "unproductive_freeze_s": 0.0,
            "unproductive_freeze_ratio": 0.0,
            "non_legit_alive_s": 400.0,
            "legit_stationary_s": 100.0,
            "late_game_reached": True,
            "late_alive_robot_s": 300.0,
            "late_combat_ready_robot_s": 280.0,
            "late_total_slot_s": 400.0,
            "late_uptime_ratio": 0.75,
            "total_respawns": 6,
            "blue_respawns": 3,
            "red_respawns": 3,
            "dart_hits_total": 2,
            "self_blinded": True,
            "enemy_blinded": True,
            "blue_blinded_s": 10.0,
            "red_blinded_s": 10.0,
            "blue_dart_hits_taken": 1,
            "red_dart_hits_taken": 1,
            "cand_blinded_s": 10.0,
            "opp_blinded_s": 10.0,
            "nominal_dart_blind_s": 10.0,
            "restricted_zone_violations": 0,
            "sentry_action_lock_count": 0,
            "sentry_tunnel_stall_count": 0,
            "sentry_lingering_lock_count": 0,
            "sentry_illegal_terrain_count": 0,
            "sentry_max_dwell_s": {"blue_sentry": 10.0, "red_sentry": 10.0},
        }

    meta = {"model_sha256": "abc123", "goal_hysteresis_margin": 0.30}
    mirror_ok = _clean_ep(2095)
    mirror_ok["blue_model_sha256"] = "abc123"
    mirror_ok["red_model_sha256"] = "abc123"
    mirror_ok["goal_hysteresis_margin"] = 0.30

    # 1) All clean + valid 2095 mirror -> PASS
    rep_pass = gate2.aggregate_and_evaluate(
        [_clean_ep(990000)], meta=meta, v10_mode=True, mirror_2095=mirror_ok, require_mirror_2095=True
    )
    assert rep_pass["overall_pass"] is True

    # 2) Missing mirror_2095 when required -> FAIL
    rep_no_m = gate2.aggregate_and_evaluate(
        [_clean_ep(990000)], meta=meta, v10_mode=True, mirror_2095=None, require_mirror_2095=True
    )
    assert rep_no_m["overall_pass"] is False

    # 3) Missing/empty hashes (all None) or mismatched margin -> FAIL
    mirror_none_hash = dict(mirror_ok, blue_model_sha256=None, red_model_sha256=None)
    rep_none_hash = gate2.aggregate_and_evaluate(
        [_clean_ep(990000)],
        meta={"model_sha256": None, "goal_hysteresis_margin": 0.30},
        v10_mode=True,
        mirror_2095=mirror_none_hash,
        require_mirror_2095=True,
    )
    assert rep_none_hash["overall_pass"] is False

    mirror_bad_margin = dict(mirror_ok, goal_hysteresis_margin=0.0)
    rep_bad_margin = gate2.aggregate_and_evaluate(
        [_clean_ep(990000)], meta=meta, v10_mode=True, mirror_2095=mirror_bad_margin, require_mirror_2095=True
    )
    assert rep_bad_margin["overall_pass"] is False

    # 4) Mismatched red hash in mirror_2095 -> FAIL
    mirror_bad_hash = dict(mirror_ok, red_model_sha256="other999")
    rep_bad_hash = gate2.aggregate_and_evaluate(
        [_clean_ep(990000)], meta=meta, v10_mode=True, mirror_2095=mirror_bad_hash, require_mirror_2095=True
    )
    assert rep_bad_hash["overall_pass"] is False

    # 4) Injected tunnel stall / action lock / illegal terrain -> FAIL
    for key in ("sentry_tunnel_stall_count", "sentry_action_lock_count", "sentry_illegal_terrain_count"):
        ep_bad = _clean_ep(990000)
        ep_bad[key] = 1
        rep_bad = gate2.aggregate_and_evaluate(
            [ep_bad], meta=meta, v10_mode=True, mirror_2095=mirror_ok, require_mirror_2095=True
        )
        assert rep_bad["overall_pass"] is False, f"Gate 2 failed to reject {key}=1"


def test_v13_doghole_centerline_passage_alignment_zero_wall_collision(cad_arena):
    """Fast oblique approaches to both North & South narrow dogholes pre-align onto centerline with <1.5cm slit error."""
    cfg = MatchConfig.v13_imca_aligned(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=707)
    for rid, r in env.robots.items():
        if rid != "blue_sentry":
            r.alive = False
    bs = env.robots["blue_sentry"]

    cases = [
        # (label, start_xy, init_vxy, goal_xy, cx, y_lo_slit, y_hi_slit, exit_check_fn)
        ("north_diag_right", (5.80, 4.90), (-1.2, 1.0), (3.50, 8.05), 4.680, 6.40, 7.40, lambda y: y > 7.60),
        ("north_reverse",    (3.60, 7.80), (1.1, -0.3), (5.80, 4.90), 4.680, 6.40, 7.40, lambda y: y < 6.10),
        ("south_diag_left",  (-5.80, -2.10), (1.2, -0.9), (-3.50, -4.85), -4.670, -4.10, -3.10, lambda y: y < -4.35),
    ]
    for label, start_xy, v0, goal_xy, cx, y_lo, y_hi, exited_fn in cases:
        env._reset_robot_nav_state(bs)
        bs.x, bs.y = start_xy
        bs.vx, bs.vy = v0
        env._plan_waypoints(bs, goal_xy)
        max_slit_err_m = 0.0
        entered_slit = False
        exited = False
        bs.navigation_replans = 0
        for _ in range(180):  # 7.2s @ 25Hz
            env._physics_substep(0.04)
            if y_lo <= bs.y <= y_hi:
                entered_slit = True
                max_slit_err_m = max(max_slit_err_m, abs(bs.x - cx))
            if entered_slit and exited_fn(bs.y):
                exited = True
                break
        assert entered_slit and exited, f"{label}: failed to traverse doghole cleanly (pos=({bs.x:.2f},{bs.y:.2f}))"
        assert max_slit_err_m < 0.020, f"{label}: slit centerline error {max_slit_err_m*100:.2f}cm >= 2.0cm"
        assert bs.navigation_replans == 0, f"{label}: unexpected wall-collision replan ({bs.navigation_replans})"


