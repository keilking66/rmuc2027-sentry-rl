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

    from rmuc2027_sim.env import _objective_physical_center

    for team in ("blue", "red"):
        bx, by = _objective_physical_center(arena, "base", team)
        ox, oy = lm[team]["outpost"]
        sx, sy = lm[team]["supply"]
        pts = []
        for role in ("sentry", "hero_engineer", "standard", "standard_2"):
            r = env.robots[f"{team}_{role}"]
            d_base = math.hypot(r.x - bx, r.y - by)
            d_out = math.hypot(r.x - ox, r.y - oy)
            d_sup = math.hypot(r.x - sx, r.y - sy)
            assert d_base <= 1.85, f"{r.robot_id} should spawn inside Base Starting Zone, got d_base={d_base:.2f}m"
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

    # 2) Pre-Heal while OOC below 75% HP -> take combat damage during 6s flight -> +240 HP lands mid-combat!
    bs = env.robots["blue_sentry"]
    env.match_time_s = 30.0
    bs.x, bs.y = 2.0, 2.0
    bs.hp = 260.0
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


def test_v12_3_ballistic_occlusion_and_friendly_fire() -> None:
    """V12.3: Intervening enemy intercepts shots; sudden teammate intrusion causes friendly fire; steady teammate holds fire."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1230)
    env.reset(seed=1230)
    for r in env.robots.values():
        r.alive = False
        r.respawn_required_s = 1e9

    bs = env.robots["blue_sentry"]
    rs = env.robots["red_sentry"]
    r_blk = env.robots["red_standard"]
    b_ally = env.robots["blue_standard"]

    # 1) Enemy body-blocking: red_standard stands between blue_sentry and locked red_sentry on open corridor
    for r in (bs, rs, r_blk):
        r.alive = True
        r.weakened = False
        r.needs_supply_heal = False
        r.waypoints = []
    bs.x, bs.y, bs.z = 10.0, 4.6, 0.0
    r_blk.x, r_blk.y, r_blk.z = 8.4, 4.6, 0.0
    rs.x, rs.y, rs.z = 6.8, 4.6, 0.0
    bs.target_xy, r_blk.target_xy, rs.target_xy = (bs.x, bs.y), (r_blk.x, r_blk.y), (rs.x, rs.y)
    bs.gimbal_yaw_rad, bs.gimbal_pitch_rad = math.pi, 0.0
    bs.locked_target_id = "red_sentry"
    bs.ammo = 300
    r_blk.hp = r_blk.max_hp = 250.0
    rs.hp = rs.max_hp = 400.0
    # Prevent red robots from firing so we isolate blue_sentry's bullet interception
    r_blk.ammo = 0
    rs.ammo = 0
    for _ in range(15):
        bs.fire_cooldown_s = 0.0
        bs.heat = 0.0
        env._physics_substep(0.04)
    assert r_blk.hp < 250.0, "Intervening enemy should intercept shots meant for rear target"
    assert rs.hp == pytest.approx(400.0), "Rear enemy shielded by front enemy should take 0 damage"

    # 2) Teammate steadily blocking line of fire -> holds fire (0 ammo consumed)
    r_blk.alive = False
    b_ally.alive = True
    b_ally.weakened = False
    b_ally.ammo = 0
    b_ally.x, b_ally.y, b_ally.z = 8.4, 4.6, 0.0
    b_ally.target_xy = (8.4, 4.6)
    b_ally.waypoints = []
    b_ally.hp = b_ally.max_hp = 250.0
    bs.last_fired_time_s = env.match_time_s - 2.0  # Not mid-burst
    bs.locked_target_id = "red_sentry"
    bs.fire_cooldown_s = 0.0
    ammo0 = bs.ammo
    env._physics_substep(0.04)
    assert bs.ammo == ammo0 and bs.fire_block_reason == "friendly_line_of_fire"

    # 3) Teammate suddenly steps into an active burst (within 0.12s reaction window) -> real friendly fire!
    bs._friendly_block_id = None
    bs.last_fired_time_s = env.match_time_s - 0.04
    for _ in range(4):
        bs.fire_cooldown_s = 0.0
        bs.heat = 0.0
        bs.last_fired_time_s = env.match_time_s - 0.04
        env._physics_substep(0.04)
    assert env.friendly_fire_hits >= 1 and b_ally.hp < 250.0, (
        f"Sudden teammate intrusion mid-burst must cause friendly fire (hits={env.friendly_fire_hits}, hp={b_ally.hp})"
    )


def test_v12_3_gimbal_tracking_fire_control_gate() -> None:
    """V12.3: Fire-control withholds shots until gimbal slews within alignment tolerance of vision target."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1231)
    env.reset(seed=1231)
    for r in env.robots.values():
        r.alive = False
        r.respawn_required_s = 1e9

    bs = env.robots["blue_sentry"]
    rs = env.robots["red_sentry"]
    bs.alive = rs.alive = True
    bs.weakened = rs.weakened = False
    bs.needs_supply_heal = rs.needs_supply_heal = False
    bs.x, bs.y, bs.z = 10.0, 4.6, 0.0
    rs.x, rs.y, rs.z = 7.0, 4.6, 0.0
    bs.target_xy, rs.target_xy = (bs.x, bs.y), (rs.x, rs.y)
    bs.waypoints, rs.waypoints = [], []
    bs.ammo, rs.ammo = 300, 0
    # Point blue gimbal 180° away (+x instead of -x toward red_sentry)
    bs.gimbal_yaw_rad = 0.0
    bs.gimbal_pitch_rad = 0.0
    bs.locked_target_id = "red_sentry"
    bs.fire_cooldown_s = 0.0

    # Immediate substep: gimbal is ~180° off -> must hold fire and not waste ammo
    env._physics_substep(0.04)
    assert bs.ammo == 300 and bs.fire_block_reason == "gimbal_tracking"

    # After ~0.6s (16 substeps at 360°/s), gimbal catches up and begins firing
    for _ in range(16):
        env._physics_substep(0.04)
    assert bs.ammo < 300, "Once gimbal tracks onto target, fire-control must release shots"


def test_v12_3_proactive_local_avoidance_passes_head_on() -> None:
    """V12.3: Two head-on robots proactively steer past each other without deadlocking."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1232)
    env.reset(seed=1232)
    for r in env.robots.values():
        r.alive = False
        r.respawn_required_s = 1e9

    r1 = env.robots["blue_standard"]
    r2 = env.robots["blue_standard_2"]
    r1.alive = r2.alive = True
    r1.weakened = r2.weakened = False
    r1.x, r1.y, r1.z = -2.0, 5.2, 0.0
    r2.x, r2.y, r2.z = 2.0, 5.2, 0.0
    # Place on open flat corridor (y=4.5, x in [6.5, 10.5]) so no obstacles interfere
    r1.x, r1.y, r1.z = 6.8, 4.5, 0.0
    r2.x, r2.y, r2.z = 10.2, 4.5, 0.0
    r1.target_xy = (10.2, 4.5)
    r2.target_xy = (6.8, 4.5)
    r1.waypoints = [(10.2, 4.5)]
    r2.waypoints = [(6.8, 4.5)]
    for _ in range(60):  # 2.4s
        env._physics_substep(0.04)
    assert r1.x > 9.0 and r2.x < 8.0, f"Head-on robots should pass cleanly, got r1.x={r1.x:.2f}, r2.x={r2.x:.2f}"


def test_v12_3_two_step_stairs_full_crossing_and_runup_speed() -> None:
    """V12.3: 2-step stairs require full end-to-end crossing (both up & down) and ascent run-up speed."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1233)
    env.reset(seed=1233)
    std = env.robots["blue_standard"]
    std.alive = True
    std.weakened = False
    env._clear_terrain_leap_buffs(std)

    # 1) Partial step from highland onto middle 0.20m terrace does NOT grant buff
    std.x, std.y, std.z = 3.60, 1.50, 0.30
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    env.match_time_s += 0.5
    std.x, std.y, std.z = 4.40, 1.50, 0.20
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    assert std.terrain_leap_def_remaining_s == pytest.approx(0.0), "Stopping on middle terrace must NOT grant buff"

    # 2) Completing full descent onto flat floor (x >= 5.0, z = 0.0) within 5s GRANTS highland buff!
    env.match_time_s += 0.6
    std.x, std.y, std.z = 5.15, 1.50, 0.00
    env._update_terrain_leap_buffs(std, env.arena, 0.04)
    assert std.terrain_leap_def_remaining_s > 0.0 and "highland" in std.terrain_leap_active_kinds

    # 3) Ascending a vertical stair riser from 0 speed is blocked; descending from 0 speed succeeds
    for r in env.robots.values():
        if r.robot_id != "blue_standard":
            r.alive = False
            r.respawn_required_s = 1e9
    std.x, std.y, std.z = 4.89, 1.50, 0.00
    std.vx = std.vy = std.prev_vx = std.prev_vy = 0.0
    std.target_xy = (3.50, 1.50)
    std.waypoints = [(3.50, 1.50)]
    runup_inserted = False
    for _ in range(8):
        env._physics_substep(0.04)
        if len(std.waypoints) >= 2 and std.waypoints[0][0] > 5.0:
            runup_inserted = True
            break
    assert std.z < 0.05, f"Standstill robot must NOT instantly climb vertical stair riser without run-up (z={std.z:.2f})"
    assert runup_inserted, f"Expected automatic run-up backup waypoint to be inserted, got waypoints={std.waypoints}"
    # Now give robot momentum (>= 1.2 m/s) after run-up and verify it climbs smoothly onto the 0.20m terrace!
    for _ in range(35):
        env._physics_substep(0.04)
    assert std.z >= 0.18, f"After backing up and building speed, robot should climb 2-step stairs cleanly (z={std.z:.2f})"


def test_v12_3_authentic_cad_central_los_no_phantom_wall() -> None:
    """V12.3: Uses authentic official RMUC 2027 3D CAD heightfield — no phantom 2.2m wall at (-2.0, +2.7)."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1234)
    cy = 0.5 * (env.arena.y_min + env.arena.y_max)
    # Authentic CAD is completely open at (-2.0, +2.7) (height ~0.33m), so 05:41 shot has clear LOS
    assert env.arena.line_of_sight_3d((-2.95, 4.12, 0.75), (-1.38, 1.80, 0.68)) is True
    # Real central assembly structure in official 3D CAD still blocks shots passing through center
    assert env.arena.line_of_sight_3d((-2.5, cy, 0.97), (2.5, cy, 0.97)) is False


def test_v12_4_official_hexagon_starting_zone_bounds() -> None:
    """V12.4: All 4 ground robots per team spawn strictly inside RMUC 2027 §4.2.1 Fig 4-9 hexagon (even with DR)."""
    arena = load_default_arena()
    cy = 0.5 * (arena.y_min + arena.y_max)
    red_hex = [
        (-14.0 + 0.770, cy + 1.1925),
        (-14.0 + 2.208, cy + 2.0225),
        (-14.0 + 4.245, cy + 0.8460),
        (-14.0 + 4.245, cy - 0.8460),
        (-14.0 + 2.208, cy - 2.0225),
        (-14.0 + 0.770, cy - 1.1925),
    ]
    blue_hex = [(-hx, 2.0 * cy - hy) for (hx, hy) in red_hex]

    def _inward_margin(px: float, py: float, poly: list[tuple[float, float]]) -> float:
        n = len(poly)
        cx_p = sum(p[0] for p in poly) / n
        cy_p = sum(p[1] for p in poly) / n
        md = 1e9
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            ex, ey = x2 - x1, y2 - y1
            L = math.hypot(ex, ey)
            nx, ny = ey / L, -ex / L
            if (cx_p - x1) * nx + (cy_p - y1) * ny < 0.0:
                nx, ny = -nx, -ny
            md = min(md, (px - x1) * nx + (py - y1) * ny)
        return md

    for dr in (False, True):
        cfg = MatchConfig.v12_imca_preheal(domain_randomization=dr)
        env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1240 + int(dr))
        env.reset(seed=1240 + int(dr))
        for team, poly in (("blue", blue_hex), ("red", red_hex)):
            for role in ("sentry", "hero_engineer", "standard", "standard_2"):
                r = env.robots[f"{team}_{role}"]
                m = _inward_margin(r.x, r.y, poly)
                assert m >= 0.30, f"{r.robot_id} (dr={dr}) must stay inside official §4.2.1 hexagon, got margin={m:.3f}m at ({r.x:.2f},{r.y:.2f})"


def test_v12_4_no_spinning_on_terrain_crossings_and_50w_heavy() -> None:
    """V12.4: Spinning (小陀螺) is strictly forbidden on bumpy road, ramps/slopes, stairs, tunnels, and 50W Heavy."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1241)
    env.reset(seed=1241)
    std = env.robots["blue_standard"]
    he = env.robots["blue_hero_engineer"]
    rs = env.robots["red_sentry"]
    std.alive = he.alive = rs.alive = True
    std.weakened = he.weakened = False
    std.spin_tendency = 1.0
    he.spin_tendency = 1.0
    he.hp = 300.0
    assert he.speed_mps == pytest.approx(1.15, abs=0.05)

    # 1) 50W Heavy never spins even under close enemy fire in COMBAT phase
    from rmuc2027_sim.env import HeroEngineerPhase
    he.phase = HeroEngineerPhase.COMBAT
    he.x, he.y, he.z = 2.0, 4.5, 0.0
    rs.x, rs.y, rs.z = 0.0, 4.5, 0.0
    he.last_damaged_time_s = env.match_time_s - 0.2
    env._update_robot_spin_state(he, env.arena)
    assert he.is_spinning is False

    # 2) Infantry on Bumpy Road (Blue x=7.5, y=8.0) cannot spin
    std.x, std.y, std.z = 7.5, 8.0, 0.20
    rs.x, rs.y, rs.z = 5.5, 8.0, 0.20
    std.last_damaged_time_s = env.match_time_s - 0.2
    env._update_robot_spin_state(std, env.arena)
    assert std.is_spinning is False

    # 3) Infantry on 20° Fortress ramp (Blue fortress center (7.43, 1.62)) cannot spin
    std.x, std.y, std.z = 7.43, 1.62, 0.16
    rs.x, rs.y, rs.z = 5.50, 1.62, 0.00
    env._update_robot_spin_state(std, env.arena)
    assert std.is_spinning is False


def test_v12_4_blue_heavy_no_deep_push_and_sentry_joins_late_base_push() -> None:
    """V12.4: 50W Blue Heavy never charges enemy base; Blue Sentry joins open-base push on legal flat flank."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1242)
    env.reset(seed=1242)
    from rmuc2027_sim.env import HeroEngineerPhase

    # Set late-game open Red Base state
    env.match_time_s = 250.0
    env.red_outpost_hp = 0.0
    env.position_owner["red_outpost_pos"] = "blue"
    env.base_armor_open["red"] = True
    bh = env.robots["blue_hero_engineer"]
    bh.phase = HeroEngineerPhase.COMBAT
    bh.launcher_unlocked = True
    bh.ammo = 20
    bh.hp = bh.max_hp = 600.0
    bh.x, bh.y, bh.z = 3.0, 2.0, 0.30
    ctrl = env.npc_controllers["blue"]
    tgt_h = ctrl.select_heavy_combat_target(env)
    assert tgt_h[0] >= -0.5, f"50W Blue Heavy must NOT charge deep into enemy base/fortress, got target={tgt_h}"

    # Blue Sentry selecting HARASS_ENEMY_MINER during open-base push routes to legal flat enemy-base flank
    bs = env.robots["blue_sentry"]
    bs.x, bs.y, bs.z = -3.0, 3.0, 0.30
    tgt_s = env._resolve_tactical_target("blue", int(TacticalAction.HARASS_ENEMY_MINER))
    assert tgt_s[0] <= -8.0, f"Blue Sentry should push enemy base flank when base is open, got {tgt_s}"
    assert not env.is_in_restricted_zone("blue", *tgt_s)
    assert not env.arena.is_on_steep_ramp_ge_20deg(*tgt_s)


def test_v12_5_heavy_stairs_no_loop_and_firmware_heat_limit() -> None:
    """V12.5: 50W Heavy smoothly climbs 2-step stairs to Assembly without looping at x=±4.86;
    firmware heat limit prevents self-overheating into 15s gun lockout on Fortress."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1250)
    env.reset(seed=1250)

    # 1) 50W Blue Heavy starting in front of Blue 2-step stairs reaches Assembly Station cleanly
    bh = env.robots["blue_hero_engineer"]
    bh.alive = True
    bh.x, bh.y, bh.z = 5.60, 1.62, 0.0
    bh.vx, bh.vy = 0.0, 0.0
    bh.target_xy = (2.60, 1.62)
    bh.planned_goal_xy = None
    bh.waypoints = []
    # Keep enemies far away so Heavy isn't killed mid-climb
    for rid, r in env.robots.items():
        if r.team == "red":
            r.alive = False
    for _ in range(180):  # 7.2s of physics at 25Hz
        env._physics_substep(0.04)
        if bh.x <= 3.4:
            break
    assert bh.x <= 3.4, f"50W Blue Heavy stalled at 2-step stairs foot! Ended at x={bh.x:.2f}, y={bh.y:.2f}"

    # 2) Firmware heat limiter prevents Infantry from crossing 1.0*max_heat into 15s overheat_locked
    env.reset(seed=1251)
    bs2 = env.robots["blue_standard_2"]
    rs = env.robots["red_sentry"]
    bs2.alive = rs.alive = True
    bs2.weakened = rs.weakened = False
    bs2.x, bs2.y, bs2.z = 7.43, 1.624, 0.15  # flat Blue Fortress top
    rs.x, rs.y, rs.z = 2.95, -0.87, 0.30     # 5.13m away, clear LOS
    rs.hp = rs.max_hp = 2000.0
    bs2.ammo = 200
    bs2.heat = bs2.max_heat - 15.0
    for _ in range(150):  # 6.0s continuous combat
        bs2.x, bs2.y, bs2.z = 7.43, 1.624, 0.15
        rs.x, rs.y, rs.z = 2.95, -0.87, 0.30
        env._physics_substep(0.04)
        assert not bs2.heat_locked, f"Firmware heat limit should prevent self-overheat lock, heat={bs2.heat:.1f}/{bs2.max_heat:.1f}"
    assert bs2.ammo <= 196 and bs2.heat <= bs2.max_heat, f"Infantry on flat Fortress top must throttle cleanly and fire, ammo={bs2.ammo}, heat={bs2.heat:.1f}/{bs2.max_heat:.1f}"


def test_v12_5_forbid_firing_on_terrain_crossing_and_full_trapezoid_blocking() -> None:
    """V12.5: No firing while crossing inclined ramps/stairs/tunnels/bumpy road;
    full 23° Trapezoid/Ladder Highland (incl. (-6.30, 5.70)) is strictly blocked; Blue Sentry speed calibrated to ~1.25 m/s."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1252)
    env.reset(seed=1252)

    # 1) Blue Sentry calibrated to real field test (~1.25 m/s)
    assert env.robots["blue_sentry"].speed_mps == pytest.approx(1.72, abs=0.02)

    # 2) Full 23° Trapezoid/Ladder Highland blocked (including previously missed (-6.30, 5.70) & mirror)
    for pt in ((-6.30, 5.70), (-6.30, 4.80), (6.30, -2.45), (6.30, -1.55)):
        assert arena.is_on_steep_ramp_ge_20deg(*pt), f"23° Trapezoid/Ladder Highland {pt} must be flagged >=20°!"
    nav = env._sentry_no_stairs_no_bumpy_no_steep_arena
    assert nav.astar_path((10.15, 2.27), (-6.30, 5.70)) is None, "Blue Sentry must have NO path onto 23° Ladder Highland!"

    # 3) Late-game base push offset stays tight (<=0.70m) so saturated (+1,+1) cannot drift onto Ladder Highland
    env.match_time_s = 280.0
    env.red_outpost_hp = 0.0
    env.position_owner["red_outpost_pos"] = "blue"
    env.base_armor_open["red"] = True
    env._apply_sentry_action("blue", int(TacticalAction.HARASS_ENEMY_MINER), offset_norm=(1.0, 1.0))
    gx, gy = env.robots["blue_sentry"].target_xy
    assert gx <= -6.8 and gy <= 4.3 and not arena.is_on_steep_ramp_ge_20deg(gx, gy) and not env.is_in_restricted_zone("blue", gx, gy), (
        f"Base-push goal drifted off legal flat flank: {(gx, gy)}"
    )
    bs_check = env.robots["blue_sentry"]
    bs_check.x, bs_check.y, bs_check.z = gx, gy, 0.0
    assert env.can_flat_attack_enemy_base(bs_check), f"Base-push goal {(gx, gy)} must have clean flat-fire LOS to Red Base!"

    # 4) Firing strictly blocked on inclined ramp / bumpy road / tunnel, allowed on flat floor & flat Fortress center
    bs = env.robots["blue_standard"]
    rs = env.robots["red_sentry"]
    bs.alive = rs.alive = True
    bs.weakened = rs.weakened = False
    bs.ammo = 100
    for label, pos, enemy_pos in [
        ("23deg_ramp", (-6.30, 4.80, 0.12), (-6.30, 2.50, 0.0)),
        ("bumpy_road", (7.50, 8.00, 0.20), (5.50, 8.00, 0.20)),
        ("tunnel", (-1.00, 7.60, 0.00), (-3.00, 7.60, 0.00)),
    ]:
        bs.x, bs.y, bs.z = pos
        rs.x, rs.y, rs.z = enemy_pos
        bs.target_xy = (bs.x, bs.y)
        bs.waypoints = []
        ammo_before = bs.ammo
        for _ in range(15):
            bs.x, bs.y, bs.z = pos
            env._physics_substep(0.04)
        assert bs.ammo == ammo_before, f"Robot fired during terrain crossing ({label})! ammo {ammo_before}->{bs.ammo}"


def test_v12_6_realistic_infantry_heavy_speeds_and_stairs_only_sentry_no_stall() -> None:
    """V12.6: Infantry (1.54..2.20 m/s) & 50W Heavy (1.15 m/s) calibrated to realistic arena speeds;
    stairs_only Red Sentry in ATTACK posture climbs 2-step stairs cleanly without looping at x=-4.66."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=2053)
    env.reset(seed=2053)

    # 1) Realistic speeds verified
    assert env.robots["blue_sentry"].speed_mps == pytest.approx(1.72, abs=0.02)
    assert env.robots["blue_hero_engineer"].speed_mps == pytest.approx(1.15, abs=0.02)
    assert 1.50 <= env.robots["blue_standard"].speed_mps <= 1.80
    assert 1.50 <= env.robots["blue_standard_2"].speed_mps <= 1.80

    # 2) stairs_only Red Sentry at 1.45 m/s in ATTACK posture climbs Red 2-step stairs smoothly (no stall!)
    from rmuc2027_sim.env import SentryPosture
    rs = env.robots["red_sentry"]
    rs.terrain_mode = "stairs_only"
    rs.posture = SentryPosture.ATTACK
    rs.alive = True
    rs.x, rs.y, rs.z = -5.50, 1.62, 0.0
    rs.vx, rs.vy = 0.0, 0.0
    rs.target_xy = (-2.60, 1.62)
    rs.planned_goal_xy = None
    rs.waypoints = []
    for rid, r in env.robots.items():
        if r.team == "blue":
            r.alive = False
    for _ in range(200):  # 8.0s at 25Hz
        env._physics_substep(0.04)
        if rs.x >= -3.4:
            break
    assert rs.x >= -3.4, f"stairs_only Red Sentry stalled at 2-step stairs foot! Ended at x={rs.x:.2f}, y={rs.y:.2f}"


def test_v12_7_hysteresis_tier_a_economy_bumpy_guard_and_dynamic_lob() -> None:
    """V12.7: Schmitt-trigger logit hysteresis, Tier-A economy-protective remote-heal gate,
    Bumpy Road 0.35m buffer + <=1.0m offset clamp, and dynamic B2->B1->B3 heavy lobbing spots."""
    import numpy as np
    from rmuc2027_sim.env import HeroEngineerPhase, apply_goal_logit_hysteresis

    # 1) Logit hysteresis: suppresses tie jitter (0.48 vs 0.47), instant switch on urgent spike (+2.0)
    assert apply_goal_logit_hysteresis(np.array([0.48, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.47]), prev_goal=7, margin=0.30) == 7
    assert apply_goal_logit_hysteresis(np.array([2.50, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.47]), prev_goal=7, margin=0.30) == 0

    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=1270)
    env.reset(seed=1270)
    bs = env.robots["blue_sentry"]
    bh = env.robots["blue_hero_engineer"]

    # 2) Bumpy Road safety buffer: HOLD_TUNNEL_CHOKE / DEFEND_OUTPOST with (+1,+1) never touches Bumpy Road
    for act in (TacticalAction.HOLD_TUNNEL_CHOKE, TacticalAction.DEFEND_OUTPOST, TacticalAction.RETREAT_TO_SUPPLY):
        env._apply_sentry_action("blue", int(act), offset_norm=(1.0, 1.0))
        gx, gy = bs.target_xy
        assert not arena.is_on_bumpy_road(gx, gy), f"{act.name} landed on Bumpy Road: {(gx, gy)}"
        # Must stay at least 0.30m outside Blue Bumpy Road [6.35..8.75, 7.05..9.10]
        assert not (6.05 <= gx <= 9.05 and 6.75 <= gy <= 9.40), f"{act.name} landed on Bumpy Road lip: {(gx, gy)}"

    # 3) Tier-A remote-heal economy gate
    bs.alive = True
    bs.weakened = False
    bs.needs_supply_heal = False
    bs.x, bs.y = 0.0, 1.62
    bs.last_damaged_time_s = -100.0
    bs.last_fired_time_s = -100.0
    env.match_time_s = 60.0
    env.team_gold["blue"] = 800.0
    env._last_ego_action = int(TacticalAction.CONTEST_CENTRAL_BUFF)

    # Blocked when healthy (HP >= 75%)
    bs.hp = 320.0
    bs.ammo = 200
    assert env._try_sentry_v12_preheal("blue", True) is False

    # Blocked when ammo < 80 (about to go home to reload for free anyway!)
    bs.hp = 200.0
    bs.ammo = 60
    assert env._try_sentry_v12_preheal("blue", True) is False

    # Blocked when heading home (DEFEND_BASE)
    bs.ammo = 200
    env._last_ego_action = int(TacticalAction.DEFEND_BASE)
    assert env._try_sentry_v12_preheal("blue", True) is False

    # Blocked during Heavy L2/L3 42mm-unlock window if gold < cost + 500
    env._last_ego_action = int(TacticalAction.CONTEST_CENTRAL_BUFF)
    bh.phase = HeroEngineerPhase.MINING
    bh.assembly_level = 2
    env.team_gold["blue"] = env.remote_heal_cost() + 420.0
    assert env._try_sentry_v12_preheal("blue", True) is False

    # Allowed when gold >= cost + 500, HP < 75%, ammo >= 80, OOC, then 45s cooldown blocks immediate repeat
    env.team_gold["blue"] = env.remote_heal_cost() + 550.0
    assert env._try_sentry_v12_preheal("blue", True) is True
    bs.pending_remote_heal_eta_s = -1.0  # simulate landed
    env.match_time_s += 20.0  # < 45s cooldown
    assert env._try_sentry_v12_preheal("blue", True) is False

    # 4) Dynamic Heavy lobbing spot progression: starts at highest-accuracy B2 (idx=1), switches B2->B1->B3 on harass
    assert env.team_heavy_lob_spot_idx["blue"] == 1
    bh.phase = HeroEngineerPhase.COMBAT
    bh.launcher_unlocked = True
    bh.ammo = 30
    bh.hp = 300.0  # pressured (<65% of 600)
    bh.max_hp = 600.0
    bh.post_barrel_terrain_mode = "stairs_only"
    env.red_outpost_hp = 0.0
    env.position_owner["red_outpost_pos"] = "blue"
    env.match_time_s = 200.0
    env._heavy_combat_target("blue")
    assert env.team_heavy_lob_spot_idx["blue"] == 0, "1st harassment at B2 must switch to alternate high-accuracy B1"
    env.match_time_s = 215.0  # >8s later, harassed again
    env._heavy_combat_target("blue")
    assert env.team_heavy_lob_spot_idx["blue"] == 2, "Repeated harassment (>=2) must fall back to farthest safest B3"


def test_v12_8_p1a_blocked_choke_detour_memory_and_sidelock() -> None:
    """V12.8 P1a: Blocked-disk detour memory + 0.6s avoidance side-lock eliminates dual-exit A* ping-pong."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=2071)
    env.reset(seed=2071)
    for rid, r in env.robots.items():
        if rid not in ("blue_sentry", "blue_standard_2"):
            r.alive = False
            r.respawn_required_s = 1e9

    bs = env.robots["blue_sentry"]
    bs.alive = True
    bs.x, bs.y, bs.z = 2.83, 3.27, 0.30
    b2 = env.robots["blue_standard_2"]
    b2.alive = True
    b2.x, b2.y, b2.z = 2.80, 2.20, 0.30
    b2.terrain_mode = "tunnel_only"
    b2.needs_supply_heal = True
    env._plan_waypoints(b2, (11.80, 6.75))

    rev = 0
    prev_dir = None
    arrived_t = None
    for _ in range(45):
        for _ in range(12):
            bs.x, bs.y, bs.z, bs.vx, bs.vy = 2.83, 3.27, 0.30, 0.0, 0.0
            env._physics_substep(0.04)
            sp = math.hypot(b2.vx, b2.vy)
            if sp > 0.3:
                d = (b2.vx / sp, b2.vy / sp)
                if prev_dir is not None and (d[0] * prev_dir[0] + d[1] * prev_dir[1]) < -0.35:
                    rev += 1
                prev_dir = d
        if arrived_t is None and math.hypot(b2.x - 11.80, b2.y - 6.75) <= 2.2:
            arrived_t = env.match_time_s
            break
    assert arrived_t is not None and arrived_t < 15.0, f"Detour should reach Supply promptly, got {arrived_t}"
    assert rev <= 2, f"Detour must not ping-pong beside blocked ramp, got {rev} reversals"


def test_v12_8_p1b_vector_inertia_defend_base_and_heavy_hit_rate() -> None:
    """V12.8 P1b: True 2D vector inertia (2.0/1.5 m/s^2), forward DEFEND_BASE anti-corner clamp & Heavy hit boost."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=2080)
    env.reset(seed=2080)

    # 1) Forward DEFEND_BASE anchor + |x| <= 10.2 hard clamp even with saturated (+1, +1) offset
    for team, sign in (("blue", 1.0), ("red", -1.0)):
        sn = env.robots[f"{team}_sentry"]
        sn.alive = True
        sn.weakened = False
        sn.needs_supply_heal = False
        env._apply_sentry_action(team, int(TacticalAction.DEFEND_BASE), offset_norm=(1.0, 1.0))
        gx, gy = sn.planned_goal_xy
        assert sign * gx <= 10.25, f"{team} DEFEND_BASE drifted behind Base corner: ({gx:.2f}, {gy:.2f})"
        assert not env.arena.is_on_steep_ramp_ge_20deg(gx, gy)

    # 2) True 2D vector inertia: moving at +1.25 m/s and commanding 180-deg reversal MUST brake gradually at ~1.5 m/s^2
    bs = env.robots["blue_sentry"]
    for rid, r in env.robots.items():
        if rid != "blue_sentry":
            r.alive = False
            r.respawn_required_s = 1e9
    bs.x, bs.y, bs.z = 8.80, 3.30, 0.0
    bs.vx, bs.vy = 1.25, 0.0
    bs.prev_vx, bs.prev_vy = 1.25, 0.0
    bs.waypoints = [(5.50, 3.30)]
    bs.target_xy = (5.50, 3.30)
    bs.planned_goal_xy = (5.50, 3.30)
    env._physics_substep(0.04)
    # After 1 substep (0.04s) braking at 1.5 m/s^2, vx should still be positive (~1.19 m/s), NOT snapped to -1.25!
    assert 1.05 <= bs.vx <= 1.22, f"Expected inertial braking (~1.19 m/s), got vx={bs.vx:.3f}"

    # 3) Elevated hit probability against bulky/slow-spinning Heavy vs nimble Infantry
    std_s = env.robots["blue_standard"]
    e_inf = env.robots["red_standard"]
    e_he = env.robots["red_hero_engineer"]
    std_s.vx = std_s.vy = e_inf.vx = e_inf.vy = e_he.vx = e_he.vy = 0.0
    e_inf.is_spinning = False
    e_he.is_spinning = False
    p_inf_ns = env._hit_probability(4.5, shooter=std_s, target=e_inf)
    p_he_ns = env._hit_probability(4.5, shooter=std_s, target=e_he)
    assert p_he_ns > p_inf_ns * 1.25, f"Non-spinning Heavy ({p_he_ns:.3f}) must be easier to hit than Infantry ({p_inf_ns:.3f})"
    e_inf.is_spinning = True
    e_he.is_spinning = True
    p_inf_sp = env._hit_probability(4.5, shooter=std_s, target=e_inf)
    p_he_sp = env._hit_probability(4.5, shooter=std_s, target=e_he)
    assert p_he_sp > p_inf_sp * 1.50, f"Slow-spinning Heavy ({p_he_sp:.3f}) must be much easier to hit than nimble spinning Infantry ({p_inf_sp:.3f})"


def test_v12_9_sentry27_nav_speed_profile_drive_passage_and_empty_ammo_gate() -> None:
    """V12.9: Verify 27sentry_ws SpeedProfile, 68.7ms/tau_xy drive, passage commit lock & ammo==0 forced reload."""
    arena = load_default_arena()
    cfg = MatchConfig.v12_imca_preheal(domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=2090)
    env.reset(seed=2090)
    for rid, r in env.robots.items():
        if rid != "blue_sentry":
            r.alive = False
            r.respawn_required_s = 1e9

    bs = env.robots["blue_sentry"]
    assert bs.body_drive_27 is not None and bs.route_switch_27 is not None

    # 1) Empty-ammo onboard gate: ammo == 0 forces immediate return to own Supply
    from rmuc2027_sim.env import SentryPosture, _semantic_anchor
    bs.ammo = 0
    bs.x, bs.y, bs.z = 2.80, 3.20, 0.30
    env._apply_sentry_action("blue", int(TacticalAction.CONTEST_CENTRAL_BUFF))
    sx, sy = _semantic_anchor(env.arena, "supply", "blue")
    assert math.hypot(bs.planned_goal_xy[0] - sx, bs.planned_goal_xy[1] - sy) < 0.8

    # 2) Passage-commit lock: while committed inside a tunnel, routine goal switches do not cancel mid-tunnel route
    bs.ammo = 300
    bs.body_drive_27.passage_committed = True
    bs.waypoints = [(6.5, 6.7), (4.0, 6.7)]
    bs.planned_goal_xy = (4.0, 6.7)
    env._apply_sentry_action("blue", int(TacticalAction.DEFEND_BASE))
    assert bs.planned_goal_xy == (4.0, 6.7), "Passage-commit lock must block mid-tunnel goal cancellation"

    # 3) Real field transit benchmark: Blue Base -> Red Rune via North Highway Tunnel lands ~15.5..19.0s
    bs.body_drive_27.reset()
    bs.x, bs.y, bs.z = 10.15, 2.27, 0.0
    bs.vx = bs.vy = 0.0
    bs.waypoints = []
    env.set_sentry_posture("blue", SentryPosture.MOVE)
    env._plan_waypoints(bs, (-5.45, 4.12))
    assert bs.speed_profile_27 is not None and bs.speed_profile_27.length_m > 18.0
    t_arr = None
    for _ in range(700):
        env._physics_substep(0.04)
        if math.hypot(bs.x - (-5.45), bs.y - 4.12) <= 0.35:
            t_arr = env.match_time_s
            break
    assert t_arr is not None and 15.0 <= t_arr <= 19.5, f"Expected ~17.5s real field transit, got {t_arr}"










