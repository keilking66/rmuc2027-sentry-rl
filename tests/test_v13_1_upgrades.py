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

    # 2) Close range: Sentry <3.0m cannot reach Outpost elevation pitch, whereas 3.0-3.5m hits ~97%/99%
    env.outpost_spinning["red_outpost_pos"] = True
    bs.x, bs.y, bs.z = -0.50, -2.25, 0.0  # d = 2.59m < 3.0m
    assert not env.can_attack_enemy_outpost(bs), "Sentry within 3.0m lacks upward pitch to hit Outpost"
    # Infantry at 2.59m still has 36 deg upward pitch
    bi = env.robots["blue_standard"]
    bi.x, bi.y, bi.z = -0.50, -2.25, 0.0
    assert env.can_attack_enemy_outpost(bi)
    # Sentry at 3.29m (in [3.0, 3.5]) can legally hit Outpost at ~97%/99%
    bs.x, bs.y, bs.z = 0.20, -2.25, 0.0  # d = 3.29m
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
        assert cfg.enable_realistic_rune_duration is True


def test_v13_1_realistic_floating_rune_duration_strong_faster_than_weak(cad_arena):
    """Official RMUC 2027 §5.6.3 + RMUC 2026 empirical rune channeling: longer & floating (strong fast, weak slow)."""
    from dataclasses import replace

    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False, opening_rune_probability=1.0)
    strong_small, weak_small = [], []
    strong_large, weak_large = [], []

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=500)
    for s in range(60):
        env.reset(seed=500 + s)
        prof = env.match_capability_profile
        assert prof is not None
        # Synthesize explicit strong Blue vs weak Red profiles to test monotonic skill scaling + jitter
        b_robs = dict(prof.teams["blue"].robots)
        r_robs = dict(prof.teams["red"].robots)
        b_robs["blue_standard_2"] = replace(b_robs["blue_standard_2"], vision_tier="strong", non_spin_hit_mult=1.25)
        r_robs["red_standard_2"] = replace(r_robs["red_standard_2"], vision_tier="weak", non_spin_hit_mult=0.75)
        prof.teams["blue"] = replace(prof.teams["blue"], big_rune_activation_prob=0.88, vision_tier="strong", robots=b_robs)
        prof.teams["red"] = replace(prof.teams["red"], big_rune_activation_prob=0.18, vision_tier="weak", robots=r_robs)
        strong_small.append(env._sample_rune_channel_duration_s("blue", is_large=False))
        weak_small.append(env._sample_rune_channel_duration_s("red", is_large=False))
        strong_large.append(env._sample_rune_channel_duration_s("blue", is_large=True))
        weak_large.append(env._sample_rune_channel_duration_s("red", is_large=True))

    # 1) Floating ranges stay within official bounds & exhibit real variance
    assert min(strong_small) >= 5.5 and max(weak_small) <= 16.5
    assert min(strong_large) >= 8.0 and max(weak_large) <= 22.0
    assert (max(strong_small) - min(strong_small)) > 1.5
    assert (max(strong_large) - min(strong_large)) > 1.5
    # 2) Strong teams are substantially faster than weak teams on both Small & Large runes
    assert sum(strong_small) / len(strong_small) + 3.5 < sum(weak_small) / len(weak_small)
    assert sum(strong_large) / len(strong_large) + 5.0 < sum(weak_large) / len(weak_large)
    # 3) Weak teams sometimes exceed the 20.0s official Large Rune window (realistic failure rate)
    assert any(d > 20.0 for d in weak_large), f"Expected some weak large-rune durations > 20s, max={max(weak_large):.2f}"

    # 4) Small Rune 20s window starts on arrival (arriving at t=12s + 11s channel completes cleanly at t=23s!)
    env.reset(seed=555)
    env.match_time_s = 12.0
    env.small_rune_target_channel_s["blue"] = 11.0
    rx, ry = env._opening_rune_point("blue")
    env.robots["blue_standard_2"].x, env.robots["blue_standard_2"].y = rx, ry
    for _ in range(280):  # 11.2s
        env.match_time_s += 0.04
        env._update_opening_rune(0.04)
    assert env.rune_activated["blue"] is True
    assert env.rune_buff_remaining_s["blue"] > 44.0

    # 5) Large Rune exceeding 20s window expires without activating and consumes token
    env.reset(seed=556)
    env.match_time_s = 180.0
    env._update_large_rune(0.04)
    assert env.large_rune_tokens["red"] == 1
    rx_r, ry_r = env._opening_rune_point("red")
    env.robots["red_standard_2"].x, env.robots["red_standard_2"].y = rx_r, ry_r
    env._update_large_rune(0.04)  # triggers window
    env.large_rune_target_channel_s["red"] = 21.5  # exceeds 20s official window
    for _ in range(510):  # 20.4s
        env._update_large_rune(0.04)
    assert env.large_rune_buff_remaining_s["red"] == 0.0
    assert env.large_rune_tokens["red"] == 0


def test_v13_1_combat_aggression_chase_range_and_zero_comms_leak(cad_arena):
    """V13.1 combat aggression widens visible chase to <55% HP within 10.5m with zero hidden-enemy leak."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False, radar_comms_probability=1.0)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=610)
    env.reset(seed=610)
    env.match_time_s = 60.0
    bs = env.robots["blue_sentry"]
    rs1 = env.robots["red_standard"]
    bs.x, bs.y, bs.z = 4.3, 4.75, 0.0
    rs1.alive = True
    rs1.hp = 0.50 * rs1.max_hp  # 50% HP: chased under V13.1 (<55%), not under old <45%
    rs1.x, rs1.y, rs1.z = -5.2, 4.75, 0.0  # 9.50m away on flat road: chased under 10.5m, not under old 9.0m
    # Ensure enemy heavy is not lobbing and other enemies are full HP
    for rid, r in env.robots.items():
        if r.team == "red" and rid != "red_standard":
            r.hp = r.max_hp
    env.team_has_radar_comms["blue"] = True
    env.team_radar_info_wave_active["blue"] = True
    tx_vis, ty_vis = env._resolve_tactical_target("blue", TacticalAction.HARASS_ENEMY_MINER)
    assert math.hypot(tx_vis - rs1.x, ty_vis - rs1.y) < 1.5, f"Expected chase to 50% HP enemy at 9.5m, got ({tx_vis:.2f},{ty_vis:.2f})"

    # Under comms dropout, hidden 50% HP enemy at 9.5m (>6.5m sensor range) must NOT leak into target!
    env.team_has_radar_comms["blue"] = False
    env.team_radar_info_wave_active["blue"] = False
    tx_a, ty_a = env._resolve_tactical_target("blue", TacticalAction.HARASS_ENEMY_MINER)
    rs1.hp = rs1.max_hp
    tx_b, ty_b = env._resolve_tactical_target("blue", TacticalAction.HARASS_ENEMY_MINER)
    assert tx_a == pytest.approx(tx_b, abs=1e-6) and ty_a == pytest.approx(ty_b, abs=1e-6)


def test_v13_1_invuln_skip_flat_open_base_and_stair_foot_escape(cad_arena):
    """Regression for 3 video-spotted bugs:
    1) Target selection skips invulnerable enemies so robots shoot vulnerable targets/outpost instead of wasting ammo;
    2) NPC open_base_cands are strictly on flat ground (zero >=20° fortress slope fire ban);
    3) Weakened/standstill robot at 2-step stair foot (-4.75, 0.70) escapes cleanly instead of stalling 30s.
    """
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=2095)
    env.reset(seed=2095)

    # 1) Invulnerable enemy heavy must NOT be selected as a combat target
    r1 = env.robots["red_standard"]
    bh = env.robots["blue_hero_engineer"]
    r1.x, r1.y, r1.z = -0.06, 5.05, 0.30
    bh.x, bh.y, bh.z = 0.80, 0.80, 0.30
    bh.respawn_invuln_remaining_s = 10.0  # invulnerable
    for rid, r in env.robots.items():
        if r.team == "blue" and rid != "blue_hero_engineer":
            r.alive = False
    assert env._is_robot_invulnerable(bh) is True
    assert env._select_combat_target(r1) is None

    # 2) All NPC open_base_cands for both teams must have zero terrain fire ban & clean 3D LOS
    for team in ("blue", "red"):
        cands = env.npc_controllers[team]._ensure_candidates(env)["attack_open_base"]
        for px, py in cands:
            r_tmp = env.robots[f"{team}_standard"]
            r_tmp.x, r_tmp.y = px, py
            from rmuc2027_sim.env import _arena_elevation
            r_tmp.z = _arena_elevation(cad_arena, px, py)
            ban = env._compute_terrain_fire_block_reason(r_tmp, px, py, r_tmp.z, cad_arena, 0.07)
            assert ban is None, f"{team} open_base cand ({px:.2f},{py:.2f}) has terrain fire ban={ban}"
            assert not cad_arena.is_on_steep_ramp_ge_20deg(px, py)

    # 3) Standstill weakened infantry at 2-step stair foot (-4.75, 0.70) must escape within 6s toward Blue Supply
    env.reset(seed=2095)
    for rid, r in env.robots.items():
        if rid != "blue_standard_2":
            r.alive = False
            r.x, r.y = -11.5, -3.5
    b2 = env.robots["blue_standard_2"]
    env._reset_robot_nav_state(b2)
    b2.alive = True
    b2.weakened = True
    b2.needs_supply_heal = True
    b2.terrain_mode = "stairs_only"
    b2.x, b2.y, b2.z = -4.75, 0.70, 0.0
    b2.vx, b2.vy = 0.0, 0.0
    env._plan_waypoints(b2, env.landmarks["blue"]["supply"])
    for _ in range(150):  # 6.0s @ 25Hz
        env._physics_substep(0.04)
    moved_m = math.hypot(b2.x - (-4.75), b2.y - 0.70)
    assert moved_m >= 2.5, f"blue_standard_2 stayed stuck at 2-step stair foot: pos=({b2.x:.2f},{b2.y:.2f}), moved={moved_m:.2f}m"


def test_v13_2_doghole_yaw_aligned_clearance_and_lateral_approach_zero_snag(cad_arena):
    """V13.2 3-part doghole zero-snag fix:
    1) CAD doghole interiors open to 3-cell (~0.15m) real-vehicle yaw-aligned clearance while preserving
       occupancy_raw walls & with_tunnels_blocked();
    2) Fast lateral highway approach (the exact (-3.81,-4.27) red_sentry case that previously overshot
       cx=-4.67 by 9cm into the slit wall) now stages cleanly with <3.5cm lateral error and zero wall snag;
    3) Both Sentry and Infantry clear both dogholes smoothly without pausing.
    """
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=710)
    env.reset(seed=710)

    # 1) Verify 3-cell clearance (~0.15m) inside both highway dogholes & invariance of with_tunnels_blocked()
    for cx, y_mid in ((4.675, 6.85), (-4.675, -3.65)):
        assert env.arena.is_navigable(cx - 0.05, y_mid)
        assert env.arena.is_navigable(cx, y_mid)
        assert env.arena.is_navigable(cx + 0.05, y_mid)
        # Raw CAD walls remain strictly blocked
        assert not env.arena.is_navigable(cx - 0.45, y_mid)
        assert not env.arena.is_navigable(cx + 0.45, y_mid)
        # Stair-only tunnel-blocked view STILL completely blocks the widened doghole
        tb = env.arena.with_tunnels_blocked()
        assert not tb.is_navigable(cx, y_mid)
        assert not tb.is_navigable(cx - 0.05, y_mid)
        assert not tb.is_navigable(cx + 0.05, y_mid)

    # 2) Lateral high-speed highway approach into South doghole (exact red_sentry t=154.8s failure case)
    for rid, start_xy, init_v, goal_xy, cx, y_lo, y_hi, done_fn in (
        ("red_sentry",    (-3.81, -4.27), (-1.35,  0.05), (-4.67, -2.20), -4.670, -4.15, -3.05, lambda y: y > -2.80),
        ("blue_sentry",   ( 3.81,  7.52), ( 1.35, -0.05), ( 4.68,  5.45),  4.680,  6.35,  7.45, lambda y: y <  6.05),
        ("blue_standard", (-3.85, -4.28), (-1.20,  0.05), (-4.67, -2.20), -4.670, -4.15, -3.05, lambda y: y > -2.80),
    ):
        env.reset(seed=710)
        for oid, o in env.robots.items():
            if oid != rid:
                o.alive = False
                o.x, o.y = (11.0, 2.0) if o.team == "blue" else (-11.0, 1.0)
        r = env.robots[rid]
        env._reset_robot_nav_state(r)
        r.alive = True
        r.terrain_mode = "tunnel_only" if r.role == "sentry" else "both"
        r.x, r.y, r.z = start_xy[0], start_xy[1], 0.0
        r.vx, r.vy = init_v[0], init_v[1]
        env._plan_waypoints(r, goal_xy)
        max_slit_lat_err = 0.0
        stall_ticks = 0
        exited = False
        for _ in range(110):  # 4.4s max (fast smooth transit takes ~2.2-3.2s)
            env._physics_substep(0.04)
            if y_lo <= r.y <= y_hi:
                max_slit_lat_err = max(max_slit_lat_err, abs(r.x - cx))
                if math.hypot(r.vx, r.vy) < 0.08:
                    stall_ticks += 1
            if done_fn(r.y):
                exited = True
                break
        assert exited, f"{rid} failed to clear doghole smoothly from lateral approach {start_xy}: pos=({r.x:.2f},{r.y:.2f})"
        assert max_slit_lat_err <= 0.065, f"{rid} exceeded lateral clearance in slit: max_err={max_slit_lat_err:.3f}m"
        assert stall_ticks <= 2, f"{rid} snagged inside doghole: stall_ticks={stall_ticks}"


def test_v13_2_midgame_outpost_routing_and_zero_comms_leak(cad_arena):
    """V13.2 mid-game Outpost routing works under non-rush_outpost presets with 0.80x fire rate and zero comms leak."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False, radar_comms_probability=1.0)
    assert cfg.enable_v13_2_midgame_outpost is True
    assert cfg.outpost_fire_rate_mult == pytest.approx(0.80)

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=720)
    env.reset(seed=720)
    # Default central_control preset (NOT rush_outpost!)
    env.match_time_s = 70.0
    bs = env.robots["blue_sentry"]
    bs.hp = bs.max_hp
    bs.ammo = 200
    # Put all enemies healthy and far away (no lobbing heavy, no low-HP chase target)
    for rid, r in env.robots.items():
        if r.team == "red":
            r.hp = r.max_hp
            r.x, r.y = -10.5, 2.0
    tx, ty = env._resolve_tactical_target("blue", TacticalAction.HARASS_ENEMY_MINER)
    assert math.hypot(tx - 2.50, ty - (-2.90)) < 0.60, f"Expected mid-game Outpost pocket (2.50,-2.90), got ({tx:.2f},{ty:.2f})"

    # Zero comms-dropout leak: mutating hidden enemy positions/HP must not change mid-game Outpost target
    env.team_has_radar_comms["blue"] = False
    env.team_radar_info_wave_active["blue"] = False
    tx1, ty1 = env._resolve_tactical_target("blue", TacticalAction.HARASS_ENEMY_MINER)
    env.robots["red_standard"].hp = 30.0
    env.robots["red_standard"].x, env.robots["red_standard"].y = -9.5, 4.0
    tx2, ty2 = env._resolve_tactical_target("blue", TacticalAction.HARASS_ENEMY_MINER)
    assert tx1 == pytest.approx(tx2, abs=1e-6) and ty1 == pytest.approx(ty2, abs=1e-6)
    assert math.hypot(tx1 - 2.50, ty1 - (-2.90)) < 0.60


def test_v13_2_corpse_plugging_doghole_exit_mouth_triggers_clean_detour(cad_arena):
    """Gate 2 seed=990102 regression: a dead corpse 16cm outside South doghole exit (-4.69,-2.84)
    physically plugs the exit and must be included in _corpse_blocked_disks so A* detours cleanly."""
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=990102)
    env.reset(seed=990102)
    corpse = env.robots["red_standard_2"]
    corpse.alive = False
    corpse.hp = 0.0
    corpse.x, corpse.y, corpse.z = -4.69, -2.84, 0.0
    bs = env.robots["blue_sentry"]
    bs.x, bs.y, bs.z = -4.67, -4.45, 0.0
    disks = env._corpse_blocked_disks(bs, (-4.97, 2.90))
    assert any(math.hypot(cx - corpse.x, cy - corpse.y) < 1e-6 and rad >= 0.30 for cx, cy, rad in disks), (
        f"Expected corpse plugging doghole mouth to appear in _corpse_blocked_disks, got {disks}"
    )


def test_v13_3_calibrated_ballistics_curves_and_outpost_pitch(cad_arena):
    """V13.3 user-calibrated ballistics:
    1) Both stationary, 0.5-5.0m, non-spinning target -> near 100% (~96-98%);
    2) Spinning target, 0.5-3.0m -> 60% (Heavy shooter -5% -> 55%), linearly decaying above 3.0m;
    3) Sentry within 3.0m cannot hit Outpost due to upward pitch limit;
    4) Heavy base lobbing is 10% lower than legacy (+0.00 vs +0.10 bonus);
    5) Close-range flat-firing open Base (0.5-5.0m stationary) matches near-100% (~96-98%).
    """
    cfg = MatchConfig.v13_1_imca_openings(domain_randomization=False)
    assert cfg.enable_v13_3_calibrated_ballistics is True
    assert cfg.sentry_outpost_min_range_m == pytest.approx(3.0)
    assert cfg.heavy_lob_hit_bonus == pytest.approx(0.0)

    env = RMUC2027SentryEnv(arena=cad_arena, config=cfg, seed=730)
    env.reset(seed=730)
    env._episode_hit_prob_mult = 1.0

    inf = env.robots["blue_standard"]
    he = env.robots["blue_hero_engineer"]
    tgt = env.robots["red_standard"]
    for r in (inf, he, tgt):
        r.vx, r.vy = 0.0, 0.0
        r.irregular_motion_score = 0.0
        r.anti_spin_hit_mult = 1.0
        r.non_spin_hit_mult = 1.0

    # 1) Non-spinning stationary 0.5m..5.0m -> near 100% (96%); >=6.0m lowered by extra 3%
    assert cfg.engagement_range_m == pytest.approx(9.0)
    assert cfg.sentry_target_range_m == pytest.approx(9.0)
    tgt.is_spinning = False
    for d in (0.6, 2.0, 4.9):
        p_inf = env._hit_probability(d, shooter=inf, target=tgt)
        p_he = env._hit_probability(d, shooter=he, target=tgt)
        assert p_inf == pytest.approx(0.96, abs=0.01)
        assert p_he == pytest.approx(0.96, abs=0.01)
    assert env._hit_probability(6.0, shooter=inf, target=tgt) == pytest.approx(0.83, abs=0.01)
    assert env._hit_probability(7.0, shooter=inf, target=tgt) == pytest.approx(0.73, abs=0.01)
    assert env._hit_probability(9.0, shooter=inf, target=tgt) == pytest.approx(0.53, abs=0.01)
    tgt.vx = 1.0  # moving target at 9.0m drops sharply compared to stationary target
    assert env._hit_probability(9.0, shooter=inf, target=tgt) == pytest.approx(0.25 * 0.78, abs=0.01)
    tgt.vx = 0.0

    # 2) Spinning stationary 0.5m..3.0m -> 60% (Heavy shooter 55%), linear decay to 9.0m & -3% at >=6.0m
    tgt.is_spinning = True
    for d in (0.6, 2.0, 3.0):
        assert env._hit_probability(d, shooter=inf, target=tgt) == pytest.approx(0.60, abs=0.01)
        assert env._hit_probability(d, shooter=he, target=tgt) == pytest.approx(0.55, abs=0.01)
    assert env._hit_probability(6.0, shooter=inf, target=tgt) == pytest.approx(0.39, abs=0.01)
    assert env._hit_probability(6.0, shooter=he, target=tgt) == pytest.approx(0.345, abs=0.01)
    assert env._hit_probability(9.0, shooter=inf, target=tgt) == pytest.approx(0.21, abs=0.01)
    assert env._hit_probability(9.0, shooter=he, target=tgt) == pytest.approx(0.17, abs=0.01)
    tgt.vx = 1.0
    assert env._hit_probability(9.0, shooter=inf, target=tgt) == pytest.approx(0.07 * 0.78, abs=0.01)
    tgt.vx = 0.0

    # Verify Red at Red Rune (-5.20, 4.75) can now engage exposed Blue Sentry at Blue Outpost west (2.15, 5.50, d=7.39m)
    rs = env.robots["red_standard"]
    bs_tmp = env.robots["blue_sentry"]
    rs.alive = True
    rs.x, rs.y, rs.z = -5.20, 4.75, 0.0
    bs_tmp.alive = True
    bs_tmp.x, bs_tmp.y, bs_tmp.z = 2.15, 5.50, 0.30
    assert env._valid_combat_target(rs, bs_tmp) is True

    # 3) Sentry <3.0m cannot hit Outpost
    bs = env.robots["blue_sentry"]
    assert env.outpost_min_range_m(0.0, role="sentry") >= 3.0
    assert env.outpost_min_range_m(0.30, role="sentry") >= 3.0
    assert env.outpost_min_range_m(0.0, role="standard") < 2.0

    # 4) Heavy base lobbing is 10% lower than legacy bonus=0.10
    from rmuc2027_sim.env import _objective_physical_center
    bx_r, by_r = _objective_physical_center(env.arena, "base", "red")
    he.x, he.y = bx_r + 16.0, by_r
    p_lob_new = env._heavy_base_lob_hit_probability(he)
    cfg_old = MatchConfig.v13_1_imca_openings(domain_randomization=False, heavy_lob_hit_bonus=0.10)
    env_old = RMUC2027SentryEnv(arena=cad_arena, config=cfg_old, seed=730)
    env_old.reset(seed=730)
    env_old._episode_hit_prob_mult = 1.0
    he_old = env_old.robots["blue_hero_engineer"]
    he_old.x, he_old.y, he_old.vx, he_old.vy = bx_r + 16.0, by_r, 0.0, 0.0
    # Match lob multiplier to 1.0 on both for exact 10% delta check
    env.match_capability_profile.teams["blue"] = env.match_capability_profile.teams["blue"].__class__(
        **{**env.match_capability_profile.teams["blue"].__dict__, "heavy_lob_acc_mult": 1.0}
    )
    env_old.match_capability_profile.teams["blue"] = env_old.match_capability_profile.teams["blue"].__class__(
        **{**env_old.match_capability_profile.teams["blue"].__dict__, "heavy_lob_acc_mult": 1.0}
    )
    assert env_old._heavy_base_lob_hit_probability(he_old) - env._heavy_base_lob_hit_probability(he) == pytest.approx(0.10, abs=1e-6)

    # 5) Close-range flat-firing open Base (0.5-5.0m stationary) -> near 100% (96%)
    inf.x, inf.y = bx_r + 3.5, by_r
    assert env._flat_base_hit_probability(inf, bx_r, by_r, base_open=True) == pytest.approx(0.96, abs=0.01)
    inf.vx = 1.0  # moving penalty still applies
    assert env._flat_base_hit_probability(inf, bx_r, by_r, base_open=True) == pytest.approx(0.96 * 0.80, abs=0.01)
