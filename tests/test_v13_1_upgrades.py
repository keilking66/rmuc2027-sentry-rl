"""Unit & regression tests for RMUC 2027 V13.1 upgrades:
1) Blue team darts never target enemy Outpost (100% Base targets)
2) Distance/elevation-calibrated Outpost ballistics (6.3m max range; 5-6.3m ~80%; close/elevated ~97%)
3) Dead robots remain solid immovable obstacles (collision, avoidance, detour, ballistic occlusion)
4) Five distinct semantic opening presets (incl. blitz_base rear raid) with strict comms-dropout isolation
5) Shared train/eval config parity for --v13-1
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    load_default_arena,
)
from rmuc2027_sim.semantic_queue import PRESET_TACTIC_NAMES, build_preset_queue
from scripts.train_v12_selfplay import build_training_and_eval_configs


@pytest.fixture(scope="module")
def cad_arena():
    return load_default_arena()


def test_v13_1_blue_dart_never_targets_outpost_while_red_can(cad_arena):
    """Across 40 seeds, Blue darts never target 'outpost'; Red darts still include 'outpost'."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=100)
    blue_kinds = []
    red_kinds = []
    for s in range(100, 140):
        env.reset(seed=s)
        for ev in env._dart_schedule:
            if ev["shooter"] == "blue":
                blue_kinds.append(ev["target_kind"])
            elif ev["shooter"] == "red":
                red_kinds.append(ev["target_kind"])
    assert len(blue_kinds) > 20, "Expected scheduled Blue darts"
    assert "outpost" not in blue_kinds, f"Blue dart targeted outpost: {set(blue_kinds)}"
    assert "outpost" in red_kinds, f"Red darts should still retain outpost targeting: {set(red_kinds)}"


def test_v13_1_outpost_range_6p3m_and_distance_hit_curve(cad_arena):
    """5.63m flat lob-spot vantage can legally shoot Red Outpost at ~80%; close/elevated hits ~97%/99%."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=201)
    env.reset(seed=201)
    bs = env.robots["blue_sentry"]
    bs.vx, bs.vy = 0.0, 0.0
    bs.irregular_motion_score = 0.0
    env._episode_hit_prob_mult = 1.0

    # 1) Flat lob-spot neighborhood (2.50, -2.90), d=5.63m from Red Outpost (-3.09, -2.25)
    bs.x, bs.y, bs.z = 2.50, -2.90, 0.0
    assert env.can_attack_enemy_outpost(bs), "Blue sentry at 5.63m flat lob-spot must be in legal 6.3m range + 3D LOS"
    p_spin_far = env._outpost_hit_probability(bs, pos_side="red")
    assert p_spin_far == pytest.approx(0.80, abs=0.01)
    env.outpost_spinning["red_outpost_pos"] = False
    p_stop_far = env._outpost_hit_probability(bs, pos_side="red")
    assert p_stop_far == pytest.approx(0.92, abs=0.01)

    # 2) Close range <= 3.5m
    env.outpost_spinning["red_outpost_pos"] = True
    bs.x, bs.y, bs.z = -0.50, -2.25, 0.0  # d = 2.59m
    assert env.can_attack_enemy_outpost(bs)
    p_spin_close = env._outpost_hit_probability(bs, pos_side="red")
    assert p_spin_close == pytest.approx(0.97, abs=0.01)
    env.outpost_spinning["red_outpost_pos"] = False
    p_stop_close = env._outpost_hit_probability(bs, pos_side="red")
    assert p_stop_close == pytest.approx(0.99, abs=0.01)

    # 3) Elevated highland z >= 0.25m even at d = 5.63m -> 97% spinning / 99% stopped
    env.outpost_spinning["red_outpost_pos"] = True
    bs.x, bs.y, bs.z = 2.50, -2.90, 0.30
    assert env._outpost_hit_probability(bs, pos_side="red") == pytest.approx(0.97, abs=0.01)
    env.outpost_spinning["red_outpost_pos"] = False
    assert env._outpost_hit_probability(bs, pos_side="red") == pytest.approx(0.99, abs=0.01)


def test_v13_1_dead_robots_remain_solid_and_block_bullets(cad_arena):
    """Dead robots remain immovable solid obstacles (no walking over corpses) and occlude low flat shots."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=303)
    env.reset(seed=303)
    for rid, r in env.robots.items():
        if rid not in ("blue_sentry", "blue_standard", "red_standard"):
            r.alive = False
            r.x, r.y = 11.5 if r.team == "blue" else -11.5, 6.5 if r.team == "blue" else -3.5

    # 1) Dead blue_sentry at open flat ground (6.0, 2.0); alive blue_standard walks directly across it
    corpse = env.robots["blue_sentry"]
    corpse.alive = False
    corpse.hp = 0.0
    corpse.x, corpse.y, corpse.z = 6.0, 2.0, 0.0
    corpse.respawn_required_s = 999.0  # keep dead during test
    corpse.respawn_progress_s = 0.0

    walker = env.robots["blue_standard"]
    walker.alive = True
    walker.x, walker.y, walker.z = 7.2, 2.0, 0.0
    walker.vx, walker.vy = 0.0, 0.0
    walker.waypoints = [(4.2, 2.0)]
    walker.target_xy = (4.2, 2.0)
    walker.planned_goal_xy = (4.2, 2.0)

    # Hide red_standard far away during walk test
    rs = env.robots["red_standard"]
    rs.alive = True
    rs.x, rs.y, rs.z = -9.0, 0.0, 0.0

    min_center_d = 99.0
    r_sum = env._robot_collision_radius(walker) + env._robot_collision_radius(corpse)
    for _ in range(75):  # 3.0s @ 25Hz
        env._physics_substep(0.04)
        min_center_d = min(min_center_d, math.hypot(walker.x - corpse.x, walker.y - corpse.y))
        # Corpse must remain immovable
        assert abs(corpse.x - 6.0) < 1e-6 and abs(corpse.y - 2.0) < 1e-6
    assert min_center_d >= r_sum - 0.03, (
        f"Alive infantry walked over dead sentry corpse! min_d={min_center_d:.3f}m < r_sum={r_sum:.3f}m"
    )

    # 2) Ballistic occlusion: corpse sits directly between alive blue_standard (7.5, 2.0) and red_standard (4.5, 2.0)
    walker.x, walker.y, walker.z = 7.5, 2.0, 0.0
    rs.x, rs.y, rs.z = 4.5, 2.0, 0.0
    tgt_xyz = (rs.x, rs.y, rs.z + env._role_armor_height_m(rs.role))
    blk = env._find_ballistic_blocker(walker, tgt_xyz, exclude_id=rs.robot_id)
    assert blk is not None and blk.robot_id == corpse.robot_id and (not blk.alive)


def test_v13_1_five_distinct_openings_and_comms_dropout_isolation(cad_arena):
    """All 5 presets have distinct Phase-1 contexts & opening anchors; comms dropout zeroes preset bypass."""
    assert set(PRESET_TACTIC_NAMES) == {
        "central_control",
        "rush_outpost",
        "defend_counter",
        "anti_heavy",
        "blitz_base",
    }
    phase1_ctxs = {}
    for preset in PRESET_TACTIC_NAMES:
        q = build_preset_queue(preset, team="blue")
        ctx = q.items[0]["tactical_context"]
        key = (ctx["tactic"], ctx["priority"], ctx["aggression"])
        phase1_ctxs[preset] = key
    assert len(set(phase1_ctxs.values())) == 5, f"Opening Phase-1 contexts not unique: {phase1_ctxs}"

    # Verify blitz_base & rush_outpost opening anchors are legal flat ground and distinct from anti_heavy
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False, radar_comms_probability=1.0)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=404)
    nav_b = env._nav_arena_for_robot(env.robots["blue_sentry"])
    anchors = {}
    for preset, act in (
        ("blitz_base", int(TacticalAction.HARASS_ENEMY_MINER)),
        ("rush_outpost", int(TacticalAction.HARASS_ENEMY_MINER)),
        ("anti_heavy", int(TacticalAction.HARASS_ENEMY_MINER)),
        ("central_control", int(TacticalAction.CONTEST_CENTRAL_BUFF)),
        ("defend_counter", int(TacticalAction.DEFEND_OUTPOST)),
    ):
        env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        env.reset(seed=404)
        pt = env._resolve_tactical_target("blue", act)
        anchors[preset] = pt
        assert nav_b.is_navigable(*pt), f"{preset} anchor {pt} not navigable"
        assert not cad_arena.is_on_steep_ramp_ge_20deg(*pt), f"{preset} anchor {pt} on >=20deg ramp"
        assert not env.is_in_restricted_zone("blue", *pt), f"{preset} anchor {pt} in restricted zone"

    assert anchors["blitz_base"][0] < -7.5, f"blitz_base should target enemy rear, got {anchors['blitz_base']}"
    assert anchors["rush_outpost"][0] > 1.5 and anchors["rush_outpost"][1] < -2.0, (
        f"rush_outpost should target 5-6m flat lob-spot vantage, got {anchors['rush_outpost']}"
    )
    assert math.hypot(
        anchors["blitz_base"][0] - anchors["anti_heavy"][0],
        anchors["blitz_base"][1] - anchors["anti_heavy"][1],
    ) > 2.5

    # Comms dropout isolation: online set_semantic_queue & radar_replace_queue after comms-off reset
    # must NEVER leak context into obs, _resolve_tactical_target, reward, or outpost targeting!
    cfg_nc = MatchConfig.v13_1_imca_openings(domain_randomization=False, radar_comms_probability=0.0)
    env_nc = RMUC2027SentryEnv(arena=cad_arena, config=cfg_nc, seed=405)
    env_nc.set_semantic_queue("blue", build_preset_queue("blitz_base", team="blue"))
    env_nc.reset(seed=405)
    # Online queue injection AFTER comms-off reset (GPT P1#4 probe)
    env_nc.set_semantic_queue("blue", build_preset_queue("rush_outpost", team="blue"))
    assert env_nc.current_semantic_context["blue"] is None
    assert env_nc._effective_semantic_context("blue") is None
    obs_nc = env_nc._build_observation()
    assert obs_nc.shape == (192,)
    assert float(obs_nc[160:192].max()) == 0.0 and float(obs_nc[160:192].min()) == 0.0
    pt_nc = env_nc._resolve_tactical_target("blue", int(TacticalAction.HARASS_ENEMY_MINER))
    assert pt_nc[0] < -4.0 and pt_nc[0] > -6.5, f"Comms dropout leaked online preset into target: {pt_nc}"


def test_v13_1_corpse_blocked_doghole_bidirectional_and_respawn_recovery(cad_arena):
    """GPT P1#1 probe: corpse blocking narrow doghole triggers clean exit & outside wait (no ping-pong)
    in both directions, then resumes cleanly once corpse respawns."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=405)
    env.reset(seed=405)
    for rid, r in env.robots.items():
        if rid not in ("blue_sentry", "blue_standard"):
            r.alive = False
            r.hp = 0.0
            r.x, r.y = 11.5 if r.team == "blue" else -11.5, 6.5 if r.team == "blue" else -3.5
            r.respawn_required_s = 999.0

    bs = env.robots["blue_sentry"]
    corpse = env.robots["blue_standard"]
    corpse.alive = False
    corpse.hp = 0.0
    corpse.respawn_required_s = 999.0

    # Direction 1: Northbound blocked by corpse at (4.68, 7.15)
    corpse.x, corpse.y, corpse.z = 4.68, 7.15, 0.0
    env._reset_robot_nav_state(bs)
    bs.navigation_replans = 0
    bs.x, bs.y, bs.z = 4.68, 6.45, 0.0
    bs.waypoints = [(4.68, 7.53), (4.68, 7.95)]
    bs.planned_goal_xy = (4.68, 7.95)
    bs.requested_goal_xy = (4.68, 7.95)
    bs.target_xy = (4.68, 7.95)
    env._refresh_sentry27_speed_profile(bs)
    for _ in range(250):
        env._physics_substep(0.04)
    assert not env._is_passage_point(bs.x, bs.y), f"Northbound sentry stuck in tunnel: ({bs.x:.2f},{bs.y:.2f})"
    assert bs.y < 6.0 and bs.navigation_replans <= 3, f"Unexpected ping-pong: y={bs.y:.2f}, replans={bs.navigation_replans}"
    assert abs(corpse.x - 4.68) < 1e-6 and abs(corpse.y - 7.15) < 1e-6

    # Direction 2: Southbound blocked by corpse at (4.68, 6.75)
    corpse.x, corpse.y, corpse.z = 4.68, 6.75, 0.0
    env._reset_robot_nav_state(bs)
    bs.navigation_replans = 0
    bs.x, bs.y, bs.z = 4.68, 7.40, 0.0
    bs.waypoints = [(4.68, 6.24), (4.68, 5.75)]
    bs.planned_goal_xy = (4.68, 5.75)
    bs.requested_goal_xy = (4.68, 5.75)
    bs.target_xy = (4.68, 5.75)
    env._refresh_sentry27_speed_profile(bs)
    for _ in range(250):
        env._physics_substep(0.04)
    assert not env._is_passage_point(bs.x, bs.y), f"Southbound sentry stuck in tunnel: ({bs.x:.2f},{bs.y:.2f})"
    assert bs.y > 7.6 and bs.navigation_replans <= 3, f"Unexpected ping-pong: y={bs.y:.2f}, replans={bs.navigation_replans}"
    assert abs(corpse.x - 4.68) < 1e-6 and abs(corpse.y - 6.75) < 1e-6

    # Recovery after corpse respawns and clears tunnel
    corpse.alive = True
    corpse.hp = corpse.max_hp
    corpse.x, corpse.y = 8.0, 2.0
    env._plan_waypoints(bs, (4.68, 5.75))
    for _ in range(150):
        env._physics_substep(0.04)
    assert math.hypot(bs.x - 4.68, bs.y - 5.75) <= 0.25, f"Failed to traverse after respawn: ({bs.x:.2f},{bs.y:.2f})"


def test_v13_1_natural_respawn_clears_blocked_doghole_via_npc_step(cad_arena):
    """Non-blocking GPT follow-up: natural in-place respawn drives weakened NPC out of doghole toward Supply,
    unblocking blue_sentry via normal env.step() without manual teleportation."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=408)
    env.reset(seed=408)
    for rid, r in env.robots.items():
        if rid not in ("blue_sentry", "blue_standard"):
            r.alive = False
            r.hp = 0.0
            r.x, r.y = 11.5 if r.team == "blue" else -11.5, 6.5 if r.team == "blue" else -3.5
            r.respawn_required_s = 999.0

    corpse = env.robots["blue_standard"]
    corpse.alive = False
    corpse.hp = 0.0
    corpse.x, corpse.y, corpse.z = 4.68, 7.15, 0.0
    corpse.respawn_required_s = 1.0
    corpse.respawn_progress_s = 0.6  # will naturally respawn in-place within ~0.5s!

    bs = env.robots["blue_sentry"]
    env._reset_robot_nav_state(bs)
    bs.x, bs.y, bs.z = 4.68, 5.75, 0.0
    # Step 12 decision steps (~6s): corpse respawns in-place -> weakened -> heads to Supply -> clears doghole!
    for _ in range(12):
        env.step((int(TacticalAction.HARASS_ENEMY_MINER), 0, 0.0, 0.0, 0.0))
    assert corpse.alive is True
    assert not env._is_passage_point(corpse.x, corpse.y), (
        f"Respawned weakened NPC failed to clear doghole: ({corpse.x:.2f},{corpse.y:.2f})"
    )


def test_v13_1_double_frozen_pinned_heavy_vs_corpse_never_moves_corpse(cad_arena):
    """GPT P1#3 probe: overlapping a pinned mounting Heavy with a dead corpse must NEVER move the dead corpse."""
    from rmuc2027_sim.env import HeroEngineerPhase

    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=406)
    env.reset(seed=406)
    he = env.robots["blue_hero_engineer"]
    corpse = env.robots["blue_sentry"]
    he.alive = True
    he.phase = HeroEngineerPhase.MOUNTING_BARREL
    he.x, he.y, he.z = 7.0, 2.0, 0.0
    corpse.alive = False
    corpse.hp = 0.0
    corpse.x, corpse.y, corpse.z = 7.25, 2.0, 0.0  # overlapping (< r_he + r_s)
    env._resolve_robot_collisions()
    assert corpse.x == pytest.approx(7.25, abs=1e-9)
    assert corpse.y == pytest.approx(2.0, abs=1e-9)
    assert math.hypot(he.x - corpse.x, he.y - corpse.y) >= env._robot_collision_radius(he) + env._robot_collision_radius(corpse) - 1e-3


def test_v13_1_train_and_eval_config_parity():
    """build_training_and_eval_configs(preset='v13_1') enables all V13.1 flags identically on train & eval."""
    train_cfg, eval_builder, meta = build_training_and_eval_configs(preset="v13_1")
    eval_cfg = eval_builder(0.80)
    assert meta["preset"] == "v13_1"
    for cfg in (train_cfg, eval_cfg):
        assert cfg.blue_dart_never_target_outpost is True
        assert cfg.enable_v13_1_outpost_ballistics is True
        assert cfg.outpost_max_range_m == pytest.approx(6.3)
        assert cfg.dead_robots_remain_solid_obstacles is True
        assert cfg.enable_v13_1_opening_presets is True
