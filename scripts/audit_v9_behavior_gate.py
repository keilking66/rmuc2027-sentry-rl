#!/usr/bin/env python3
"""Headless Gate 2 Behavior Quality Audit for RMUC 2027 V9 Realistic Simulation.

Runs single-process CPU-only (`CUDA_VISIBLE_DEVICES=""`, `torch.set_num_threads(1)`,
low-RAM <= 350 MiB) episodes across `MatchConfig.v9_realistic(domain_randomization=False,
radar_comms_probability=0.80)`, cycling through:
  - all 4 semantic presets (`central_control`, `rush_outpost`, `defend_counter`, `anti_heavy`)
  - all 5 `TEAM_ARCHETYPES` (on both Blue and Red)
  - both scripted (`kite`, `defend`, `rush`, `aggressive_miner_escort`) & neural (`v7_best`)
    sentry opponents, with balanced Blue/Red side swaps

Measures all 7 Gate 2 behavior-quality criteria on ALL 6 non-sentry robots while
cleanly separating legitimate stationary actions (assembly/mining, mounting_barrel,
active lobbing with ammo>0, channeling rune, fortress capture / valid defend,
supply healing, dart_blinded, dead/respawning) from true anomalies.
"""

from __future__ import annotations

import os

# Enforce single-process, single-threaded CPU execution BEFORE importing numpy/torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import rmuc2027_sim.env as sim_env
from rmuc2027_sim.deploy_adapter import (
    DEFAULT_V12_GOAL_HYSTERESIS_MARGIN,
    SEMANTIC_POLICY_OBS_DIM,
    SentryPolicyAdapter,
)
from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    _build_arena_landmarks,
    _heavy_lob_spots,
    _objective_physical_center,
    load_default_arena,
)
from rmuc2027_sim.npc_controller import TEAM_ARCHETYPES
from rmuc2027_sim.opponents import ScriptedOpponent, make_opponent
from rmuc2027_sim.semantic_queue import PRESET_TACTIC_NAMES, build_preset_queue

DEFAULT_MODEL_PATH = Path("outputs/v8_realistic_main/sentry_policy_2027_v8_semantic.ts.pt")
DEFAULT_V7_MODEL_PATH = Path("outputs/v7_semantic_main/best_model.pt")
DEFAULT_V7_TS_FALLBACK = Path("outputs/v7_semantic_main/sentry_policy_2027_v7_semantic.ts.pt")
DEFAULT_OUT_PATH = Path("outputs/v9_behavior_gate/audit_summary.json")

NON_SENTRY_IDS: Tuple[str, ...] = (
    "blue_standard",
    "blue_standard_2",
    "blue_hero_engineer",
    "red_standard",
    "red_standard_2",
    "red_hero_engineer",
)
INFANTRY_IDS: Tuple[str, ...] = (
    "blue_standard",
    "blue_standard_2",
    "red_standard",
    "red_standard_2",
)
HEAVY_IDS: Tuple[str, ...] = (
    "blue_hero_engineer",
    "red_hero_engineer",
)
SENTRY_IDS: Tuple[str, ...] = (
    "blue_sentry",
    "red_sentry",
)


def file_sha256_short(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

OPPONENT_ROSTER: Tuple[Tuple[str, str], ...] = (
    ("kite", "scripted"),
    ("defend", "scripted"),
    ("rush", "scripted"),
    ("aggressive_miner_escort", "scripted"),
    ("v7_best", "hybrid"),
)

# Gate 2 pass thresholds
FREEZE_WINDOW_S = 25.0
FREEZE_MOVE_EPS_M = 0.25
FREEZE_RATIO_MAX = 0.05
LATE_GAME_START_S = 240.0
LATE_GAME_MIN_UPTIME = 0.50
HEAVY_OSC_WINDOW_S = 2.0
HEAVY_OSC_MIN_JUMP_M = 1.5
HEAVY_OSC_RETURN_EPS_M = 1.2
HEAVY_TRIP_P50_LO_S = 170.0
HEAVY_TRIP_P50_HI_S = 190.0
HEAVY_TRIP_CLEAN_LO_S = 168.0
HEAVY_TRIP_CLEAN_HI_S = 192.0
OWN_FORTRESS_CAMP_RADIUS_M = 2.0
OWN_FORTRESS_THREAT_RADIUS_M = 8.5
LOB_SPOT_CAMP_RADIUS_M = 2.0


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_input_path(p: Path) -> Path:
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    cand = ROOT / p
    return cand.resolve()


def resolve_output_path(p: Path) -> Path:
    if p.is_absolute():
        return p
    return (ROOT / p).resolve()


def read_peak_rss_mib() -> float:
    """Return process peak RSS in MiB (Linux ru_maxrss is KiB)."""
    ru_mib = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return max(ru_mib, float(parts[1]) / 1024.0)
    except OSError:
        pass
    return ru_mib


def read_current_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    return read_peak_rss_mib()


def safe_git_rev() -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        ).strip()
        return out
    except Exception:
        return "unknown"


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


class BlueScriptedAdapter:
    """Runs `ScriptedOpponent(style)` on Blue by mirroring every state_view key."""

    _ROBOT_SWAP: Tuple[Tuple[str, str], ...] = (
        ("red_sentry", "blue_sentry"),
        ("blue_sentry", "red_sentry"),
        ("red_hero_engineer", "blue_hero_engineer"),
        ("blue_hero_engineer", "red_hero_engineer"),
        ("red_standard", "blue_standard"),
        ("blue_standard", "red_standard"),
        ("red_standard_2", "blue_standard_2"),
        ("blue_standard_2", "red_standard_2"),
    )
    _POS_KEY_SWAP: Dict[str, str] = {
        "blue_outpost_pos": "red_outpost_pos",
        "red_outpost_pos": "blue_outpost_pos",
        "blue_base_pos": "red_base_pos",
        "red_base_pos": "blue_base_pos",
    }

    def __init__(self, style: str) -> None:
        self.style = style
        self._inner = ScriptedOpponent(style)

    def __call__(self, env: RMUC2027SentryEnv, blue_obs: np.ndarray) -> int:
        mirrored_robots = {
            mkey: env.robots[rkey]
            for mkey, rkey in self._ROBOT_SWAP
            if rkey in env.robots
        }
        mirrored_pos_owner = {
            self._POS_KEY_SWAP.get(k, k): ("red" if v == "blue" else ("blue" if v == "red" else v))
            for k, v in env.position_owner.items()
        }
        view = {
            "match_time_s": env.match_time_s,
            "arena": env.arena,
            "robots": mirrored_robots,
            "central_buff_owner": -int(env.central_buff_owner),
            "red_outpost_hp": env.blue_outpost_hp,
            "blue_outpost_hp": env.red_outpost_hp,
            "red_base_hp": env.blue_base_hp,
            "blue_base_hp": env.red_base_hp,
            "red_control_score": env.blue_control_score,
            "blue_control_score": env.red_control_score,
            "position_owner": mirrored_pos_owner,
            "enemy_obs": blue_obs,
        }
        return int(self._inner(view))


def clear_arena_route_caches(env: RMUC2027SentryEnv) -> None:
    """Clear mutable A* path caches between episodes to bound RSS and ensure isolation."""
    seen: set[int] = set()
    for arena_obj in (env.arena, getattr(env, "_heavy_nav_arena", None)):
        if arena_obj is None or id(arena_obj) in seen:
            continue
        seen.add(id(arena_obj))
        arena_obj.__dict__.pop("_sentry_path_cache", None)
        arena_obj.__dict__.pop("_rmuc_astar_bucket_cache", None)
        sim_env._ASTAR_CACHE.pop(id(arena_obj), None)


def _enemy_near_own_fortress_or_base(
    env: RMUC2027SentryEnv,
    team: str,
    lm: Dict[str, Dict[str, Tuple[float, float]]],
    phys_base: Dict[str, Tuple[float, float]],
    radius_m: float = OWN_FORTRESS_THREAT_RADIUS_M,
) -> bool:
    r2 = radius_m * radius_m
    fx, fy = lm[team]["fortress"]
    bx, by = lm[team]["base"]
    pbx, pby = phys_base[team]
    for r in env.robots.values():
        if not r.alive or r.team == team:
            continue
        if (
            ((r.x - fx) ** 2 + (r.y - fy) ** 2 <= r2)
            or ((r.x - bx) ** 2 + (r.y - by) ** 2 <= r2)
            or ((r.x - pbx) ** 2 + (r.y - pby) ** 2 <= r2)
        ):
            return True
    return False


def _npc_intent(env: RMUC2027SentryEnv, team: str, rid: str) -> str:
    ctrl = env.npc_controllers.get(team)
    if ctrl is None:
        return "legacy"
    return str(ctrl.get_intent_state(rid).get("intent", "idle"))


@dataclass
class _FreezeRunState:
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    run_s: float = 0.0
    credited: bool = False
    initialized: bool = False

    def reset(self, x: float, y: float) -> None:
        self.anchor_x = x
        self.anchor_y = y
        self.run_s = 0.0
        self.credited = False
        self.initialized = True


@dataclass
class _HeavyTrackState:
    prev_phase: HeroEngineerPhase = HeroEngineerPhase.MINING
    interrupted_during_mining: bool = False
    single_trip_completion_s: Optional[float] = None
    completed_by_assembly: bool = False
    clean_single_trip: bool = False
    combat_entry_s: Optional[float] = None
    target_history: List[Tuple[float, float, float, str, str]] = field(default_factory=list)
    osc_events: List[Dict[str, Any]] = field(default_factory=list)
    empty_lob_dwell_s: float = 0.0
    prev_respawn_count: int = 0


def run_audit_episode(
    env: RMUC2027SentryEnv,
    cand_adapter: SentryPolicyAdapter,
    v7_adapter: Optional[SentryPolicyAdapter],
    *,
    ep_idx: int,
    ep_seed: int,
    side: str,
    preset: str,
    opp_name: str,
    opp_kind: str,
    blue_arch: str,
    red_arch: str,
    goal_hysteresis_margin: float = DEFAULT_V12_GOAL_HYSTERESIS_MARGIN,
) -> Dict[str, Any]:
    """Run one headless V9 episode and collect all Gate 2 behavior-quality metrics."""
    cand_team = side
    opp_team = "red" if side == "blue" else "blue"

    # Configure per-episode NPC archetypes and clear route caches for isolation.
    env.config.npc_archetype_blue = blue_arch
    env.config.npc_archetype_red = red_arch
    clear_arena_route_caches(env)

    # Reset semantic queues cleanly.
    env._custom_semantic_queues["blue"] = None
    env._custom_semantic_queues["red"] = None
    env.set_semantic_queue(cand_team, build_preset_queue(preset, team=cand_team))
    if opp_kind == "hybrid":
        env.set_semantic_queue(opp_team, build_preset_queue(preset, team=opp_team))

    # Per-episode, per-side decoded previous goal for Schmitt-trigger hysteresis (distinct from published goal)
    prev_decoded_goal: Dict[str, Optional[int]] = {"blue": None, "red": None}

    def _make_cand_red_policy() -> Callable[[Dict[str, Any]], Any]:
        def _red_cand_policy(state_view: Dict[str, Any]) -> Any:
            if getattr(cand_adapter, "is_v12_preheal", False):
                g_id, p_id, (dx_n, dy_n), h_req = cand_adapter.predict_v12_action(
                    state_view["enemy_obs_v12"],
                    prev_goal=prev_decoded_goal["red"],
                    goal_hysteresis_margin=goal_hysteresis_margin,
                )
                prev_decoded_goal["red"] = int(g_id)
                return (g_id, p_id, dx_n, dy_n, 1.0 if h_req else 0.0)
            if cand_adapter.is_decoupled_v10:
                obs_key = "enemy_obs_v11" if cand_adapter.obs_dim == 188 else "enemy_obs_v10"
                g_id, p_id, (dx_n, dy_n) = cand_adapter.predict_v10_action(state_view[obs_key])
                prev_decoded_goal["red"] = int(g_id)
                return (g_id, p_id, dx_n, dy_n)
            act_id, (dx_n, dy_n) = cand_adapter.predict_action_and_offset(state_view["enemy_obs"])
            return act_id, dx_n, dy_n

        return _red_cand_policy

    blue_scripted: Optional[BlueScriptedAdapter] = None
    if side == "blue":
        if opp_kind == "mirror_self":
            red_policy: Callable[[Dict[str, Any]], Any] = _make_cand_red_policy()
        elif opp_kind == "scripted":
            red_policy = make_opponent(opp_name)
        else:
            assert v7_adapter is not None

            def _red_v7_policy(state_view: Dict[str, Any]) -> Tuple[int, float, float]:
                act_id, (dx_n, dy_n) = v7_adapter.predict_action_and_offset(state_view["enemy_obs"])
                return act_id, dx_n, dy_n

            red_policy = _red_v7_policy
    else:
        if opp_kind == "scripted":
            blue_scripted = BlueScriptedAdapter(opp_name)

        red_policy = _make_cand_red_policy()

    obs, _ = env.reset(seed=ep_seed, opponent_policy=red_policy)

    lm = _build_arena_landmarks(env.arena)
    phys_base = {
        "blue": _objective_physical_center(env.arena, "base", "blue"),
        "red": _objective_physical_center(env.arena, "base", "red"),
    }
    lob_spots = {
        "blue": _heavy_lob_spots(env.arena, "blue"),
        "red": _heavy_lob_spots(env.arena, "red"),
    }
    rune_pts = {
        "blue": env._opening_rune_point("blue"),
        "red": env._opening_rune_point("red"),
    }
    pos_anchors: Dict[str, Tuple[Tuple[float, float], Tuple[float, float]]] = {
        "blue_outpost_pos": (lm["blue"]["outpost"], lm["blue"]["central_highland"]),
        "red_outpost_pos": (lm["red"]["outpost"], lm["red"]["central_highland"]),
        "blue_base_pos": (lm["blue"]["base"], lm["blue"]["fortress"]),
        "red_base_pos": (lm["red"]["base"], lm["red"]["fortress"]),
    }

    # Per-robot trackers
    freeze_state: Dict[str, _FreezeRunState] = {rid: _FreezeRunState() for rid in NON_SENTRY_IDS}
    for rid in NON_SENTRY_IDS:
        r0 = env.robots[rid]
        freeze_state[rid].reset(r0.x, r0.y)

    heavy_state: Dict[str, _HeavyTrackState] = {
        rid: _HeavyTrackState(prev_phase=env.robots[rid].phase) for rid in HEAVY_IDS
    }
    inf_fort_dwell_s: Dict[str, float] = {rid: 0.0 for rid in INFANTRY_IDS}
    inf_fort_low_speed_s: Dict[str, float] = {rid: 0.0 for rid in INFANTRY_IDS}

    # Episode accumulators
    unjustified_fort_camp_s = 0.0
    unjustified_fort_camp_by_robot: Dict[str, float] = {rid: 0.0 for rid in INFANTRY_IDS}
    raw_unjustified_fort_presence_s = 0.0

    empty_lob_camp_s = 0.0
    empty_lob_camp_by_robot: Dict[str, float] = {rid: 0.0 for rid in HEAVY_IDS}
    raw_empty_lob_presence_s = 0.0

    non_legit_alive_s = 0.0
    legit_stationary_s = 0.0
    unproductive_freeze_s = 0.0
    freeze_by_robot_s: Dict[str, float] = {rid: 0.0 for rid in NON_SENTRY_IDS}
    non_legit_by_robot_s: Dict[str, float] = {rid: 0.0 for rid in NON_SENTRY_IDS}

    late_alive_robot_s = 0.0
    late_combat_ready_robot_s = 0.0
    late_total_slot_s = 0.0
    late_game_s = 0.0

    blinded_s_by_team: Dict[str, float] = {"blue": 0.0, "red": 0.0}
    sampled_rz_violation_robots: Dict[str, int] = {}

    # V13 Both-side Sentry hard audit trackers (zero-tolerance deadlock/terrain/fire checks + dwell diagnostics)
    sentry_action_lock_s: Dict[str, float] = {sid: 0.0 for sid in SENTRY_IDS}
    sentry_action_lock_anchor: Dict[str, Tuple[float, float]] = {
        sid: (env.robots[sid].x, env.robots[sid].y) for sid in SENTRY_IDS
    }
    sentry_action_lock_events: List[Dict[str, Any]] = []
    sentry_tunnel_stall_s: Dict[str, float] = {sid: 0.0 for sid in SENTRY_IDS}
    sentry_tunnel_continuous_s: Dict[str, float] = {sid: 0.0 for sid in SENTRY_IDS}
    sentry_tunnel_anchor: Dict[str, Tuple[float, float]] = {
        sid: (env.robots[sid].x, env.robots[sid].y) for sid in SENTRY_IDS
    }
    sentry_tunnel_stall_events: List[Dict[str, Any]] = []
    sentry_lingering_lock_events: List[Dict[str, Any]] = []
    sentry_illegal_terrain_events: List[Dict[str, Any]] = []
    sentry_dwell_s: Dict[str, float] = {sid: 0.0 for sid in SENTRY_IDS}
    sentry_dwell_anchor: Dict[str, Tuple[float, float]] = {
        sid: (env.robots[sid].x, env.robots[sid].y) for sid in SENTRY_IDS
    }
    sentry_max_dwell_s: Dict[str, float] = {sid: 0.0 for sid in SENTRY_IDS}
    sentry_dwell_gt_12s_alerts: Dict[str, int] = {sid: 0 for sid in SENTRY_IDS}
    sentry_dwell_alert_credited: Dict[str, bool] = {sid: False for sid in SENTRY_IDS}

    steps = 0
    while True:
        pre_t = float(env.match_time_s)
        pre_hp = {rid: float(env.robots[rid].hp) for rid in NON_SENTRY_IDS}
        pre_ammo = {rid: int(env.robots[rid].ammo) for rid in NON_SENTRY_IDS}
        pre_heat = {rid: float(env.robots[rid].heat) for rid in NON_SENTRY_IDS}
        pre_fort_prog = {
            "blue": float(env.fortress_attack_progress_s.get("blue", 0.0)),
            "red": float(env.fortress_attack_progress_s.get("red", 0.0)),
        }
        pre_base_owner = {
            "blue": env.position_owner.get("blue_base_pos"),
            "red": env.position_owner.get("red_base_pos"),
        }
        pre_blind = {
            "blue": float(env.team_dart_blind_remaining_s.get("blue", 0.0)),
            "red": float(env.team_dart_blind_remaining_s.get("red", 0.0)),
        }
        pre_enemy_near_fort = {
            "blue": _enemy_near_own_fortress_or_base(env, "blue", lm, phys_base),
            "red": _enemy_near_own_fortress_or_base(env, "red", lm, phys_base),
        }
        pre_pos_cap = dict(env.position_capture_progress_s)
        pre_central_owner = int(env.central_buff_owner)
        pre_rune_prog = {
            "blue": float(env.rune_channel_progress_s.get("blue", 0.0))
            + float(env.large_rune_channel_progress_s.get("blue", 0.0)),
            "red": float(env.rune_channel_progress_s.get("red", 0.0))
            + float(env.large_rune_channel_progress_s.get("red", 0.0)),
        }

        if side == "blue":
            if getattr(cand_adapter, "is_v12_preheal", False):
                g_id, p_id, (dx_n, dy_n), h_req = cand_adapter.predict_v12_action(
                    obs,
                    prev_goal=prev_decoded_goal["blue"],
                    goal_hysteresis_margin=goal_hysteresis_margin,
                )
                prev_decoded_goal["blue"] = int(g_id)
                blue_action: Any = (g_id, p_id, dx_n, dy_n, 1.0 if h_req else 0.0)
            elif cand_adapter.is_decoupled_v10:
                g_id, p_id, (dx_n, dy_n) = cand_adapter.predict_v10_action(obs)
                prev_decoded_goal["blue"] = int(g_id)
                blue_action = (g_id, p_id, dx_n, dy_n)
            else:
                act_id, (dx_n, dy_n) = cand_adapter.predict_action_and_offset(obs)
                blue_action = (act_id, dx_n, dy_n)
        else:
            if opp_kind == "scripted":
                assert blue_scripted is not None
                blue_action = blue_scripted(env, obs)
            else:
                assert v7_adapter is not None
                obs_v7 = env._build_observation_for_team("blue") if env.config.use_v10_compliant_obs else obs
                act_id, (dx_n, dy_n) = v7_adapter.predict_action_and_offset(obs_v7)
                blue_action = (act_id, dx_n, dy_n)

        obs, _, term, trunc, _ = env.step(blue_action)
        steps += 1

        t = float(env.match_time_s)
        dt_step = max(0.0, t - pre_t)
        if dt_step <= 0.0:
            if term or trunc:
                break
            continue

        post_fort_prog = {
            "blue": float(env.fortress_attack_progress_s.get("blue", 0.0)),
            "red": float(env.fortress_attack_progress_s.get("red", 0.0)),
        }
        post_blind = {
            "blue": float(env.team_dart_blind_remaining_s.get("blue", 0.0)),
            "red": float(env.team_dart_blind_remaining_s.get("red", 0.0)),
        }
        post_enemy_near_fort = {
            "blue": _enemy_near_own_fortress_or_base(env, "blue", lm, phys_base),
            "red": _enemy_near_own_fortress_or_base(env, "red", lm, phys_base),
        }
        post_rune_prog = {
            "blue": float(env.rune_channel_progress_s.get("blue", 0.0))
            + float(env.large_rune_channel_progress_s.get("blue", 0.0)),
            "red": float(env.rune_channel_progress_s.get("red", 0.0))
            + float(env.large_rune_channel_progress_s.get("red", 0.0)),
        }

        # Diagnostic check for which robot (if any) is inside a restricted zone
        for r_any in env.robots.values():
            if r_any.alive and env.is_in_restricted_zone(r_any.team, r_any.x, r_any.y):
                sampled_rz_violation_robots[r_any.robot_id] = (
                    sampled_rz_violation_robots.get(r_any.robot_id, 0) + 1
                )

        # Metric 6: active dart-blinded seconds per team
        for tm in ("blue", "red"):
            if pre_blind[tm] > 0.0 or post_blind[tm] > 0.0:
                eff_blind_dt = min(dt_step, max(pre_blind[tm], post_blind[tm]))
                blinded_s_by_team[tm] += eff_blind_dt

        # Metric 5: late-game (4:00-7:00) active combatant uptime
        if t >= LATE_GAME_START_S:
            alive_cnt = 0
            combat_ready_cnt = 0
            for rid in NON_SENTRY_IDS:
                rr = env.robots[rid]
                if rr.alive:
                    alive_cnt += 1
                    if not rr.weakened:
                        combat_ready_cnt += 1
            late_alive_robot_s += alive_cnt * dt_step
            late_combat_ready_robot_s += combat_ready_cnt * dt_step
            late_total_slot_s += float(len(NON_SENTRY_IDS)) * dt_step
            late_game_s += dt_step

        # Metric 1: Heavy single-trip completion & short-window A->B->A oscillation
        for hid in HEAVY_IDS:
            he = env.robots[hid]
            hst = heavy_state[hid]
            tm = he.team

            if hst.prev_phase == HeroEngineerPhase.MINING:
                if (not he.alive) or he.weakened or he.needs_supply_heal or (he.respawn_count > 0):
                    hst.interrupted_during_mining = True
                if he.phase != HeroEngineerPhase.MINING and hst.single_trip_completion_s is None:
                    hst.single_trip_completion_s = t
                    hst.completed_by_assembly = he.assembly_level >= 3
                    hst.clean_single_trip = hst.completed_by_assembly and (not hst.interrupted_during_mining)
            if hst.prev_phase != HeroEngineerPhase.COMBAT and he.phase == HeroEngineerPhase.COMBAT:
                if hst.combat_entry_s is None:
                    hst.combat_entry_s = t
            hst.prev_phase = he.phase

            # Target A->B->A oscillation within <= 2.0 s
            # Clear history on death OR in-step instant buyback respawn (respawn_count changed)
            cur_respawns = int(getattr(he, "respawn_count", 0))
            if cur_respawns != hst.prev_respawn_count:
                hst.target_history.clear()
                hst.prev_respawn_count = cur_respawns
            if he.alive:
                gx, gy = float(he.planned_goal_xy[0]), float(he.planned_goal_xy[1])
                h_intent = _npc_intent(env, tm, hid)
                h_phase = he.phase.value
                hist = hst.target_history
                if not hist:
                    hist.append((t, gx, gy, h_intent, h_phase))
                else:
                    _, lx, ly, _, lphase = hist[-1]
                    if lphase != h_phase:
                        hist.clear()
                        hist.append((t, gx, gy, h_intent, h_phase))
                    elif math.hypot(gx - lx, gy - ly) >= HEAVY_OSC_MIN_JUMP_M:
                        hist.append((t, gx, gy, h_intent, h_phase))
                        if len(hist) >= 3:
                            t0, x0, y0, i0, p0 = hist[-3]
                            t1, x1, y1, i1, p1 = hist[-2]
                            t2, x2, y2, i2, p2 = hist[-1]
                            if (
                                p0 == p1 == p2
                                and (t2 - t0) <= HEAVY_OSC_WINDOW_S + 1e-6
                                and math.hypot(x1 - x0, y1 - y0) >= HEAVY_OSC_MIN_JUMP_M
                                and math.hypot(x2 - x0, y2 - y0) <= HEAVY_OSC_RETURN_EPS_M
                            ):
                                hst.osc_events.append(
                                    {
                                        "robot_id": hid,
                                        "t0": round(t0, 2),
                                        "t1": round(t1, 2),
                                        "t2": round(t2, 2),
                                        "dt_s": round(t2 - t0, 2),
                                        "phase": p0,
                                        "intents": [i0, i1, i2],
                                        "A": [round(x0, 2), round(y0, 2)],
                                        "B": [round(x1, 2), round(y1, 2)],
                                        "C": [round(x2, 2), round(y2, 2)],
                                    }
                                )
                        if len(hist) > 8:
                            del hist[:-4]
            else:
                hst.target_history.clear()

        # Metrics 2, 3, 4 on all 6 non-sentry robots
        for rid in NON_SENTRY_IDS:
            r = env.robots[rid]
            tm = r.team
            en_tm = "red" if tm == "blue" else "blue"
            fst = freeze_state[rid]

            if not r.alive:
                fst.reset(r.x, r.y)
                if rid in inf_fort_dwell_s:
                    inf_fort_dwell_s[rid] = 0.0
                    inf_fort_low_speed_s[rid] = 0.0
                if rid in heavy_state:
                    heavy_state[rid].empty_lob_dwell_s = 0.0
                continue

            intent = _npc_intent(env, tm, rid)
            fx, fy = lm[tm]["fortress"]
            efx, efy = lm[en_tm]["fortress"]
            sx, sy = lm[tm]["supply"]
            rx_pt, ry_pt = rune_pts[tm]
            chx, chy = lm[tm]["central_highland"]
            speed = math.hypot(r.vx, r.vy)
            goal_x, goal_y = float(r.planned_goal_xy[0]), float(r.planned_goal_xy[1])

            team_blind = (pre_blind[tm] > 0.0) or (post_blind[tm] > 0.0)
            own_fort_prog_active = (pre_fort_prog[tm] > 0.0) or (post_fort_prog[tm] > 0.0)
            own_base_pos_lost = (pre_base_owner[tm] != tm) or (env.position_owner.get(f"{tm}_base_pos") != tm)
            enemy_near_own_fort = pre_enemy_near_fort[tm] or post_enemy_near_fort[tm]
            dist_own_fort = math.hypot(r.x - fx, r.y - fy)
            dist_en_fort = math.hypot(r.x - efx, r.y - efy)
            dist_supply = math.hypot(r.x - sx, r.y - sy)
            dist_rune = math.hypot(r.x - rx_pt, r.y - ry_pt)

            # Metric 2: Unjustified own-fortress camping (Infantry)
            if r.role == "standard":
                unjustified_cond = (
                    dist_own_fort <= OWN_FORTRESS_CAMP_RADIUS_M
                    and (not own_fort_prog_active)
                    and (not enemy_near_own_fort)
                    and (not team_blind)
                    and (not r.weakened)
                    and (not own_base_pos_lost)
                )
                if unjustified_cond:
                    raw_unjustified_fort_presence_s += dt_step
                    inf_fort_dwell_s[rid] += dt_step
                    if speed < 0.5:
                        inf_fort_low_speed_s[rid] += dt_step
                    else:
                        inf_fort_low_speed_s[rid] = 0.0
                    goal_near_fort = math.hypot(goal_x - fx, goal_y - fy) <= 2.2
                    # Under V13 aligned 75W infantry physics (1.93 m/s, 1.85/1.50 m/s^2), crossing the
                    # 4.4m own-fortress circle while yielding to a teammate takes ~5.5-7.0s. Keep explicit
                    # fortress-defend intent, fortress-targeted goals, and sustained low-speed camping strict.
                    max_transit_dwell_s = 8.0 if getattr(env.config, "enable_v13_aligned_physics", False) else 4.5
                    is_camping_fort = (
                        (intent == "defend_fortress")
                        or goal_near_fort
                        or (inf_fort_low_speed_s[rid] >= 2.0)
                        or (inf_fort_dwell_s[rid] >= max_transit_dwell_s)
                    )
                    if is_camping_fort:
                        unjustified_fort_camp_s += dt_step
                        unjustified_fort_camp_by_robot[rid] += dt_step
                else:
                    inf_fort_dwell_s[rid] = 0.0
                    inf_fort_low_speed_s[rid] = 0.0

            # Metric 3: Empty-ammo lob-spot camping (combat Heavy with permanently unreplenishable 42mm)
            min_lob_d = 999.0
            if r.role == "hero_engineer":
                spots = lob_spots[tm]
                min_lob_d = min(math.hypot(r.x - lx, r.y - ly) for lx, ly in spots)
                perm_unreplenishable_42 = bool(env.config.enable_gold_economy) and (
                    int(env.team_42mm_bought.get(tm, 0)) >= int(env.config.ammo_42mm_team_buy_cap)
                )
                empty_42 = (r.ammo == 0) and (int(getattr(r, "pending_remote_ammo", 0)) == 0) and (pre_ammo[rid] == 0)
                if (
                    r.phase == HeroEngineerPhase.COMBAT
                    and empty_42
                    and perm_unreplenishable_42
                    and (min_lob_d <= LOB_SPOT_CAMP_RADIUS_M)
                    and (not team_blind)
                    and (not r.weakened)
                ):
                    raw_empty_lob_presence_s += dt_step
                    goal_near_lob = min(math.hypot(goal_x - lx, goal_y - ly) for lx, ly in spots) <= 2.2
                    # Under V13 aligned 50W/30kg Heavy physics (1.15 m/s max), 0.45 m/s stair-runup departure is active transit
                    lob_low_spd_thresh = 0.30 if getattr(env.config, "enable_v13_aligned_physics", False) else 0.60
                    if speed < lob_low_spd_thresh or intent == "heavy_base_lob" or goal_near_lob:
                        heavy_state[rid].empty_lob_dwell_s += dt_step
                    else:
                        heavy_state[rid].empty_lob_dwell_s = 0.0
                    is_camping_lob = (
                        (intent == "heavy_base_lob")
                        or goal_near_lob
                        or (heavy_state[rid].empty_lob_dwell_s >= 1.5)
                    )
                    if is_camping_lob:
                        empty_lob_camp_s += dt_step
                        empty_lob_camp_by_robot[rid] += dt_step
                else:
                    heavy_state[rid].empty_lob_dwell_s = 0.0

            # Metric 4: Legitimate stationary separation + 25s unproductive frontline freeze
            is_legit_stationary = False
            if team_blind:
                is_legit_stationary = True
            elif r.role == "hero_engineer" and r.phase in (
                HeroEngineerPhase.MINING,
                HeroEngineerPhase.MOUNTING_BARREL,
            ):
                is_legit_stationary = True
            elif (
                r.role == "hero_engineer"
                and r.phase == HeroEngineerPhase.COMBAT
                and (r.ammo > 0 or pre_ammo[rid] > 0)
                and (min_lob_d <= 2.2)
                and (bool(env.team_heavy_lob_enabled.get(tm, False)) or intent == "heavy_base_lob")
            ):
                is_legit_stationary = True
            elif dist_supply <= 2.2 and (
                r.hp < 0.98 * r.max_hp
                or r.needs_supply_heal
                or r.weakened
                or intent in ("retreat_supply", "retreat_weakened", "restock_ammo", "heavy_restock_42mm")
            ):
                is_legit_stationary = True
            elif dist_rune <= 2.2 and (
                intent == "activate_rune"
                or post_rune_prog[tm] > 0.0
                or (post_rune_prog[tm] > pre_rune_prog[tm] + 1e-6)
            ):
                is_legit_stationary = True
            elif dist_en_fort <= 2.2 and (
                post_fort_prog[en_tm] > 0.0
                or pre_fort_prog[en_tm] > 0.0
                or env.position_owner.get(f"{en_tm}_base_pos") != tm
                or intent == "attack_enemy_fortress"
            ):
                is_legit_stationary = True
            elif dist_own_fort <= 2.2 and (
                own_fort_prog_active or own_base_pos_lost or enemy_near_own_fort
            ):
                is_legit_stationary = True

            if is_legit_stationary:
                legit_stationary_s += dt_step
                fst.reset(r.x, r.y)
                continue

            non_legit_alive_s += dt_step
            non_legit_by_robot_s[rid] += dt_step

            # Check damage dealt/taken or objective capturing activity on this step
            took_dmg = (r.hp < pre_hp[rid] - 1e-3) or ((t - float(r.last_damaged_time_s)) <= dt_step + 0.05)
            fired_or_dealt = (r.ammo < pre_ammo[rid]) or (r.heat > pre_heat[rid] + 1e-3)
            capturing_obj = False
            if (post_fort_prog[en_tm] > pre_fort_prog[en_tm] + 1e-6) and dist_en_fort <= 2.5:
                capturing_obj = True
            elif (post_rune_prog[tm] > pre_rune_prog[tm] + 1e-6) and dist_rune <= 2.5:
                capturing_obj = True
            elif (int(env.central_buff_owner) != pre_central_owner) and math.hypot(r.x - chx, r.y - chy) <= 2.8:
                capturing_obj = True
            else:
                for pos_name, (p1, p2) in pos_anchors.items():
                    if env.position_capture_progress_s.get(pos_name, 0.0) > pre_pos_cap.get(pos_name, 0.0) + 1e-6:
                        if (
                            math.hypot(r.x - p1[0], r.y - p1[1]) <= 2.8
                            or math.hypot(r.x - p2[0], r.y - p2[1]) <= 2.8
                        ):
                            capturing_obj = True
                            break

            if took_dmg or fired_or_dealt or capturing_obj:
                fst.reset(r.x, r.y)
            else:
                if not fst.initialized:
                    fst.reset(r.x, r.y)
                disp = math.hypot(r.x - fst.anchor_x, r.y - fst.anchor_y)
                if disp >= FREEZE_MOVE_EPS_M:
                    fst.reset(r.x, r.y)
                else:
                    fst.run_s += dt_step
                    if not fst.credited and fst.run_s >= FREEZE_WINDOW_S:
                        fst.credited = True
                        unproductive_freeze_s += fst.run_s
                        freeze_by_robot_s[rid] += fst.run_s
                    elif fst.credited:
                        unproductive_freeze_s += dt_step
                        freeze_by_robot_s[rid] += dt_step

        # V13 Both-side Sentry zero-tolerance passage/action-lock/terrain audit
        for sid in SENTRY_IDS:
            sr = env.robots[sid]
            drv = sr.body_drive_27
            if not sr.alive:
                sentry_action_lock_s[sid] = 0.0
                sentry_tunnel_stall_s[sid] = 0.0
                sentry_tunnel_continuous_s[sid] = 0.0
                sentry_dwell_s[sid] = 0.0
                sentry_dwell_alert_credited[sid] = False
                if drv is not None and drv.passage_committed:
                    sentry_lingering_lock_events.append(
                        {"t": round(t, 2), "robot": sid, "reason": "dead_with_passage_committed"}
                    )
                continue
            if drv is not None and drv.passage_committed and (not sr.waypoints):
                sentry_lingering_lock_events.append(
                    {"t": round(t, 2), "robot": sid, "reason": "empty_waypoints_with_passage_committed"}
                )
            # Both-side terrain legality check against each sentry's own nav arena + blue >=20deg ramp ban
            if (
                sid == "blue_sentry"
                and env.config.sentry_block_steep_ramps_ge_20deg
                and env.arena.is_on_steep_ramp_ge_20deg(sr.x, sr.y)
            ):
                sentry_illegal_terrain_events.append(
                    {"t": round(t, 2), "robot": sid, "xy": [round(sr.x, 2), round(sr.y, 2)], "reason": "steep_ramp_ge_20deg"}
                )
            elif not sim_env._arena_is_passable(env._nav_arena_for_robot(sr), sr.x, sr.y):
                sentry_illegal_terrain_events.append(
                    {"t": round(t, 2), "robot": sid, "xy": [round(sr.x, 2), round(sr.y, 2)], "reason": "illegal_nav_cell"}
                )
            # Tunnel stall / oscillation check: catches both stationary stall (>4.5s) AND continuous in-tunnel
            # back-and-forth oscillation without exiting (>8.0s continuous inside tunnel; ATTACK/DEFENSE 0.7x speed
            # legitimate transit through the ~5.5m corridor takes up to ~5.7-6.5s).
            if env._is_passage_point(sr.x, sr.y):
                sentry_tunnel_continuous_s[sid] += dt_step
                if math.hypot(sr.x - sentry_tunnel_anchor[sid][0], sr.y - sentry_tunnel_anchor[sid][1]) >= 0.30:
                    sentry_tunnel_anchor[sid] = (sr.x, sr.y)
                    sentry_tunnel_stall_s[sid] = 0.0
                else:
                    sentry_tunnel_stall_s[sid] += dt_step
                if sentry_tunnel_stall_s[sid] > 4.5 or sentry_tunnel_continuous_s[sid] > 8.0:
                    sentry_tunnel_stall_events.append(
                        {
                            "t": round(t, 2),
                            "robot": sid,
                            "xy": [round(sr.x, 2), round(sr.y, 2)],
                            "stall_s": round(sentry_tunnel_stall_s[sid], 2),
                            "continuous_in_tunnel_s": round(sentry_tunnel_continuous_s[sid], 2),
                        }
                    )
                    sentry_tunnel_stall_s[sid] = 0.0
                    sentry_tunnel_continuous_s[sid] = 0.0
                    sentry_tunnel_anchor[sid] = (sr.x, sr.y)
            else:
                sentry_tunnel_stall_s[sid] = 0.0
                sentry_tunnel_continuous_s[sid] = 0.0
                sentry_tunnel_anchor[sid] = (sr.x, sr.y)

            # Action-lock check: requested goal differs from accepted planned_goal by >1.5m while stalled
            # (<0.30m net progress OR frozen at old planned_goal) for >4.0s, excluding safety takeovers
            # and legitimate waits outside a narrow chokepoint physically sealed by a dead robot corpse.
            in_safety_takeover = bool(sr.weakened or sr.needs_supply_heal or sr.ammo <= 0)
            in_corpse_sealed_wait = bool(
                getattr(env.config, "dead_robots_remain_solid_obstacles", False)
                and (not sr.waypoints)
                and (not env._is_passage_point(sr.x, sr.y))
                and bool(env._corpse_blocked_disks(sr, goal=sr.requested_goal_xy))
            )
            req_gap_m = math.hypot(
                sr.requested_goal_xy[0] - sr.planned_goal_xy[0],
                sr.requested_goal_xy[1] - sr.planned_goal_xy[1],
            )
            at_planned_goal = math.hypot(sr.x - sr.planned_goal_xy[0], sr.y - sr.planned_goal_xy[1]) <= 0.35
            moved_since_lock_anchor = math.hypot(
                sr.x - sentry_action_lock_anchor[sid][0], sr.y - sentry_action_lock_anchor[sid][1]
            ) >= 0.30
            if (not in_safety_takeover) and (not in_corpse_sealed_wait) and req_gap_m > 1.5 and (at_planned_goal or not moved_since_lock_anchor):
                sentry_action_lock_s[sid] += dt_step
                if sentry_action_lock_s[sid] > 4.0:
                    sentry_action_lock_events.append(
                        {
                            "t": round(t, 2),
                            "robot": sid,
                            "xy": [round(sr.x, 2), round(sr.y, 2)],
                            "req_xy": [round(sr.requested_goal_xy[0], 2), round(sr.requested_goal_xy[1], 2)],
                            "planned_xy": [round(sr.planned_goal_xy[0], 2), round(sr.planned_goal_xy[1], 2)],
                            "lock_s": round(sentry_action_lock_s[sid], 2),
                        }
                    )
                    sentry_action_lock_s[sid] = 0.0
                    sentry_action_lock_anchor[sid] = (sr.x, sr.y)
            else:
                sentry_action_lock_s[sid] = 0.0
                sentry_action_lock_anchor[sid] = (sr.x, sr.y)

            # Diagnostic stationary dwell (>12s alert, separated from deadlock)
            if math.hypot(sr.x - sentry_dwell_anchor[sid][0], sr.y - sentry_dwell_anchor[sid][1]) >= 0.35:
                sentry_dwell_anchor[sid] = (sr.x, sr.y)
                sentry_dwell_s[sid] = 0.0
                sentry_dwell_alert_credited[sid] = False
            else:
                sentry_dwell_s[sid] += dt_step
                if sentry_dwell_s[sid] > sentry_max_dwell_s[sid]:
                    sentry_max_dwell_s[sid] = sentry_dwell_s[sid]
                if sentry_dwell_s[sid] >= 12.0 and not sentry_dwell_alert_credited[sid]:
                    sentry_dwell_alert_credited[sid] = True
                    sentry_dwell_gt_12s_alerts[sid] += 1

        if term or trunc:
            break

    # Summarize episode metrics
    heavy_osc_events: List[Dict[str, Any]] = []
    heavy_trips: Dict[str, Dict[str, Any]] = {}
    for hid in HEAVY_IDS:
        hst = heavy_state[hid]
        tm = env.robots[hid].team
        heavy_osc_events.extend(hst.osc_events)
        heavy_trips[tm] = {
            "target_total_s": round(float(env.heavy_mining_target_total_s.get(tm, 180.0)), 3),
            "single_trip_completion_s": (
                round(float(hst.single_trip_completion_s), 3)
                if hst.single_trip_completion_s is not None
                else None
            ),
            "combat_entry_s": (
                round(float(hst.combat_entry_s), 3) if hst.combat_entry_s is not None else None
            ),
            "completed_by_assembly": bool(hst.completed_by_assembly),
            "interrupted_during_mining": bool(hst.interrupted_during_mining),
            "clean_single_trip": bool(hst.clean_single_trip),
            "final_assembly_level": int(env.robots[hid].assembly_level),
            "team_42mm_bought": int(env.team_42mm_bought.get(tm, 0)),
        }

    respawns_by_robot = {rid: int(env.robots[rid].respawn_count) for rid in NON_SENTRY_IDS}
    total_ep_respawns = sum(respawns_by_robot.values())
    blue_respawns = sum(respawns_by_robot[rid] for rid in NON_SENTRY_IDS if rid.startswith("blue_"))
    red_respawns = sum(respawns_by_robot[rid] for rid in NON_SENTRY_IDS if rid.startswith("red_"))

    dart_events = list(env.dart_events)
    blue_dart_hits = sum(1 for ev in dart_events if ev.get("victim") == "blue")
    red_dart_hits = sum(1 for ev in dart_events if ev.get("victim") == "red")
    cand_blinded_s = blinded_s_by_team[cand_team]
    opp_blinded_s = blinded_s_by_team[opp_team]
    self_blinded = (cand_blinded_s > 0.0) or any(ev.get("victim") == cand_team for ev in dart_events)
    enemy_blinded = (opp_blinded_s > 0.0) or any(ev.get("victim") == opp_team for ev in dart_events)

    freeze_ratio = unproductive_freeze_s / max(1e-9, non_legit_alive_s)
    late_uptime_ratio = (
        (late_alive_robot_s / late_total_slot_s) if late_total_slot_s > 0.0 else None
    )
    late_avg_alive = (6.0 * late_uptime_ratio) if late_uptime_ratio is not None else None

    return {
        "episode_idx": int(ep_idx),
        "seed": int(ep_seed),
        "side": side,
        "preset": preset,
        "opponent": opp_name,
        "opponent_kind": opp_kind,
        "blue_archetype": env.team_npc_archetype.get("blue", blue_arch),
        "red_archetype": env.team_npc_archetype.get("red", red_arch),
        "blue_has_radar_comms": bool(env.team_has_radar_comms.get("blue", True)),
        "red_has_radar_comms": bool(env.team_has_radar_comms.get("red", True)),
        "steps": int(steps),
        "match_time_s": round(float(env.match_time_s), 3),
        "blue_base_hp": round(float(env.blue_base_hp), 1),
        "red_base_hp": round(float(env.red_base_hp), 1),
        "blue_control_score": round(float(env.blue_control_score), 2),
        "red_control_score": round(float(env.red_control_score), 2),
        # Gate 2 metrics
        "heavy_oscillation_count": len(heavy_osc_events),
        "heavy_oscillation_events": heavy_osc_events[:10],
        "heavy_trips": heavy_trips,
        "unjustified_own_fortress_camp_s": round(unjustified_fort_camp_s, 3),
        "unjustified_own_fortress_camp_by_robot": {
            k: round(v, 3) for k, v in unjustified_fort_camp_by_robot.items()
        },
        "raw_unjustified_own_fortress_presence_s": round(raw_unjustified_fort_presence_s, 3),
        "empty_ammo_lob_camp_s": round(empty_lob_camp_s, 3),
        "sentry_action_lock_count": len(sentry_action_lock_events),
        "sentry_action_lock_events": sentry_action_lock_events[:10],
        "sentry_tunnel_stall_count": len(sentry_tunnel_stall_events),
        "sentry_tunnel_stall_events": sentry_tunnel_stall_events[:10],
        "sentry_lingering_lock_count": len(sentry_lingering_lock_events),
        "sentry_lingering_lock_events": sentry_lingering_lock_events[:10],
        "sentry_illegal_terrain_count": len(sentry_illegal_terrain_events),
        "sentry_illegal_terrain_events": sentry_illegal_terrain_events[:10],
        "sentry_max_dwell_s": {k: round(v, 2) for k, v in sentry_max_dwell_s.items()},
        "sentry_dwell_gt_12s_alerts": dict(sentry_dwell_gt_12s_alerts),
        "outpost_owner_flip_count": len(getattr(env, "_outpost_owner_flip_events", [])),
        "empty_ammo_lob_camp_by_robot": {
            k: round(v, 3) for k, v in empty_lob_camp_by_robot.items()
        },
        "raw_empty_ammo_lob_presence_s": round(raw_empty_lob_presence_s, 3),
        "unproductive_freeze_s": round(unproductive_freeze_s, 3),
        "non_legit_alive_s": round(non_legit_alive_s, 3),
        "legit_stationary_s": round(legit_stationary_s, 3),
        "unproductive_freeze_ratio": round(freeze_ratio, 6),
        "freeze_by_robot_s": {k: round(v, 3) for k, v in freeze_by_robot_s.items()},
        "non_legit_by_robot_s": {k: round(v, 3) for k, v in non_legit_by_robot_s.items()},
        "late_game_reached": bool(late_total_slot_s > 0.0),
        "late_game_s": round(late_game_s, 3),
        "late_alive_robot_s": round(late_alive_robot_s, 3),
        "late_combat_ready_robot_s": round(late_combat_ready_robot_s, 3),
        "late_total_slot_s": round(late_total_slot_s, 3),
        "late_uptime_ratio": round(late_uptime_ratio, 6) if late_uptime_ratio is not None else None,
        "late_avg_alive_count": round(late_avg_alive, 3) if late_avg_alive is not None else None,
        "total_respawns": int(total_ep_respawns),
        "blue_respawns": int(blue_respawns),
        "red_respawns": int(red_respawns),
        "respawns_by_robot": respawns_by_robot,
        "dart_hits_total": len(dart_events),
        "blue_dart_hits_taken": int(blue_dart_hits),
        "red_dart_hits_taken": int(red_dart_hits),
        "self_blinded": bool(self_blinded),
        "enemy_blinded": bool(enemy_blinded),
        "blue_blinded_s": round(blinded_s_by_team["blue"], 3),
        "red_blinded_s": round(blinded_s_by_team["red"], 3),
        "cand_blinded_s": round(cand_blinded_s, 3),
        "opp_blinded_s": round(opp_blinded_s, 3),
        "nominal_dart_blind_s": round(sum(float(ev.get("blind_s", 0.0)) for ev in dart_events), 3),
        "restricted_zone_violations": int(env.restricted_zone_violations),
        "sampled_rz_violation_robots": sampled_rz_violation_robots,
    }


def _quantiles_min_p50_max(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"count": 0, "min": None, "p50": None, "max": None, "mean": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "min": round(float(np.min(arr)), 3),
        "p50": round(float(np.median(arr)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def _top_worst(
    episodes: Sequence[Dict[str, Any]],
    key_fn: Callable[[Dict[str, Any]], float],
    *,
    reverse: bool = True,
    limit: int = 5,
    filter_fn: Optional[Callable[[Dict[str, Any]], bool]] = None,
) -> List[Dict[str, Any]]:
    pool = [ep for ep in episodes if (filter_fn(ep) if filter_fn is not None else True)]
    ranked = sorted(pool, key=key_fn, reverse=reverse)[:limit]
    return [
        {
            "seed": ep["seed"],
            "episode_idx": ep["episode_idx"],
            "side": ep["side"],
            "preset": ep["preset"],
            "opponent": ep["opponent"],
            "blue_archetype": ep["blue_archetype"],
            "red_archetype": ep["red_archetype"],
            "value": round(float(key_fn(ep)), 4),
        }
        for ep in ranked
    ]


def aggregate_and_evaluate(
    episodes: Sequence[Dict[str, Any]],
    *,
    meta: Dict[str, Any],
    v10_mode: bool = False,
    mirror_2095: Optional[Dict[str, Any]] = None,
    require_mirror_2095: bool = False,
) -> Dict[str, Any]:
    """Aggregate all episode records and evaluate Gate 2 PASS/FAIL criteria."""
    n_eps = len(episodes)

    # Coverage breakdowns
    by_preset: Dict[str, int] = {}
    by_opp: Dict[str, int] = {}
    by_blue_arch: Dict[str, int] = {}
    by_red_arch: Dict[str, int] = {}
    by_side: Dict[str, int] = {"blue": 0, "red": 0}
    for ep in episodes:
        by_preset[ep["preset"]] = by_preset.get(ep["preset"], 0) + 1
        by_opp[ep["opponent"]] = by_opp.get(ep["opponent"], 0) + 1
        by_blue_arch[ep["blue_archetype"]] = by_blue_arch.get(ep["blue_archetype"], 0) + 1
        by_red_arch[ep["red_archetype"]] = by_red_arch.get(ep["red_archetype"], 0) + 1
        by_side[ep["side"]] = by_side.get(ep["side"], 0) + 1

    # 1) Heavy short-window oscillations & single-trip completion times
    total_heavy_osc = sum(int(ep["heavy_oscillation_count"]) for ep in episodes)
    clean_trip_times: List[float] = []
    all_assembly_trip_times: List[float] = []
    all_unlock_times: List[float] = []
    combat_entry_times: List[float] = []
    trip_outliers: List[Dict[str, Any]] = []
    for ep in episodes:
        for tm in ("blue", "red"):
            ht = ep["heavy_trips"][tm]
            comp = ht["single_trip_completion_s"]
            if comp is not None:
                all_unlock_times.append(float(comp))
                if ht["completed_by_assembly"]:
                    all_assembly_trip_times.append(float(comp))
                if ht["clean_single_trip"]:
                    clean_trip_times.append(float(comp))
                    if comp < HEAVY_TRIP_CLEAN_LO_S or comp > HEAVY_TRIP_CLEAN_HI_S:
                        trip_outliers.append(
                            {
                                "seed": ep["seed"],
                                "team": tm,
                                "completion_s": comp,
                                "target_total_s": ht["target_total_s"],
                                "archetype": ep[f"{tm}_archetype"],
                            }
                        )
            if ht["combat_entry_s"] is not None:
                combat_entry_times.append(float(ht["combat_entry_s"]))

    clean_trip_stats = _quantiles_min_p50_max(clean_trip_times)
    all_asm_trip_stats = _quantiles_min_p50_max(all_assembly_trip_times)
    all_unlock_stats = _quantiles_min_p50_max(all_unlock_times)
    combat_entry_stats = _quantiles_min_p50_max(combat_entry_times)

    # 2) Unjustified own-fortress camping seconds
    total_unjust_fort_s = sum(float(ep["unjustified_own_fortress_camp_s"]) for ep in episodes)
    total_raw_unjust_fort_s = sum(float(ep["raw_unjustified_own_fortress_presence_s"]) for ep in episodes)

    # 3) Empty-ammo lob-spot camping seconds
    total_empty_lob_s = sum(float(ep["empty_ammo_lob_camp_s"]) for ep in episodes)
    total_raw_empty_lob_s = sum(float(ep["raw_empty_ammo_lob_presence_s"]) for ep in episodes)

    # 4) Unproductive frontline freeze ratio
    total_freeze_s = sum(float(ep["unproductive_freeze_s"]) for ep in episodes)
    total_non_legit_s = sum(float(ep["non_legit_alive_s"]) for ep in episodes)
    total_legit_stat_s = sum(float(ep["legit_stationary_s"]) for ep in episodes)
    freeze_ratio = total_freeze_s / max(1e-9, total_non_legit_s)

    # 5) Late-game (4:00-7:00) active combatant uptime + respawns
    late_eps = [ep for ep in episodes if ep["late_game_reached"]]
    total_late_alive_s = sum(float(ep["late_alive_robot_s"]) for ep in late_eps)
    total_late_ready_s = sum(float(ep["late_combat_ready_robot_s"]) for ep in late_eps)
    total_late_slot_s = sum(float(ep["late_total_slot_s"]) for ep in late_eps)
    late_uptime_ratio = (total_late_alive_s / total_late_slot_s) if total_late_slot_s > 0.0 else 0.0
    late_avg_alive = 6.0 * late_uptime_ratio
    late_ready_ratio = (total_late_ready_s / total_late_slot_s) if total_late_slot_s > 0.0 else 0.0
    total_respawns = sum(int(ep["total_respawns"]) for ep in episodes)
    blue_respawns = sum(int(ep["blue_respawns"]) for ep in episodes)
    red_respawns = sum(int(ep["red_respawns"]) for ep in episodes)

    # 6) Dart blindness coverage
    total_dart_hits = sum(int(ep["dart_hits_total"]) for ep in episodes)
    self_blinded_eps = sum(1 for ep in episodes if ep["self_blinded"])
    enemy_blinded_eps = sum(1 for ep in episodes if ep["enemy_blinded"])
    blue_blinded_eps = sum(1 for ep in episodes if ep["blue_blinded_s"] > 0.0 or ep["blue_dart_hits_taken"] > 0)
    red_blinded_eps = sum(1 for ep in episodes if ep["red_blinded_s"] > 0.0 or ep["red_dart_hits_taken"] > 0)
    total_blinded_s = sum(float(ep["blue_blinded_s"]) + float(ep["red_blinded_s"]) for ep in episodes)
    total_cand_blinded_s = sum(float(ep["cand_blinded_s"]) for ep in episodes)
    total_opp_blinded_s = sum(float(ep["opp_blinded_s"]) for ep in episodes)
    total_nominal_blind_s = sum(float(ep["nominal_dart_blind_s"]) for ep in episodes)

    # 7) Restricted zone violations (R56/R57/R64 incl. R57 Assembly)
    total_rz_violations = sum(int(ep["restricted_zone_violations"]) for ep in episodes)

    # 8-9) V13 Both-side Sentry hard zero-tolerance checks
    total_sentry_action_locks = sum(int(ep.get("sentry_action_lock_count", 0)) for ep in episodes)
    total_sentry_tunnel_stalls = sum(int(ep.get("sentry_tunnel_stall_count", 0)) for ep in episodes)
    total_sentry_lingering_locks = sum(int(ep.get("sentry_lingering_lock_count", 0)) for ep in episodes)
    total_sentry_illegal_terrain = sum(int(ep.get("sentry_illegal_terrain_count", 0)) for ep in episodes)
    max_blue_sentry_dwell_s = max((float(ep.get("sentry_max_dwell_s", {}).get("blue_sentry", 0.0)) for ep in episodes), default=0.0)
    max_red_sentry_dwell_s = max((float(ep.get("sentry_max_dwell_s", {}).get("red_sentry", 0.0)) for ep in episodes), default=0.0)

    # Evaluate Gate 2 pass/fail criteria
    p50_lo = 135.0 if v10_mode else HEAVY_TRIP_P50_LO_S
    p50_hi = 200.0 if v10_mode else HEAVY_TRIP_P50_HI_S
    clean_lo = 110.0 if v10_mode else HEAVY_TRIP_CLEAN_LO_S
    clean_hi = 235.0 if v10_mode else HEAVY_TRIP_CLEAN_HI_S
    ref_trips = clean_trip_stats if clean_trip_stats["count"] > 0 else all_asm_trip_stats
    trip_p50_ok = (
        ref_trips["p50"] is not None
        and p50_lo <= float(ref_trips["p50"]) <= p50_hi
    )
    trip_range_ok = (
        clean_trip_stats["count"] == 0
        or (
            float(clean_trip_stats["min"]) >= clean_lo
            and float(clean_trip_stats["max"]) <= clean_hi
        )
    )
    gate_heavy_osc_pass = total_heavy_osc == 0
    gate_heavy_trip_pass = (ref_trips["count"] > 0) and trip_p50_ok and trip_range_ok
    gate_fort_camp_pass = total_unjust_fort_s <= 1e-6
    gate_empty_lob_pass = total_empty_lob_s <= 1e-6
    gate_freeze_pass = freeze_ratio < FREEZE_RATIO_MAX
    gate_late_uptime_pass = (
        len(late_eps) > 0 and late_uptime_ratio >= LATE_GAME_MIN_UPTIME and total_respawns > 0
    )
    gate_dart_pass = (
        total_dart_hits > 0
        and self_blinded_eps > 0
        and enemy_blinded_eps > 0
        and total_blinded_s > 0.0
    )
    gate_rz_pass = total_rz_violations == 0
    gate_sentry_lock_pass = (
        total_sentry_action_locks == 0
        and total_sentry_tunnel_stalls == 0
        and total_sentry_lingering_locks == 0
    )
    gate_sentry_terrain_pass = total_sentry_illegal_terrain == 0

    gates: List[Dict[str, Any]] = [
        {
            "id": "heavy_oscillation",
            "name": "Heavy short-window oscillation (A->B->A <= 2s)",
            "value": f"{total_heavy_osc} events",
            "target": "0",
            "passed": gate_heavy_osc_pass,
        },
        {
            "id": "heavy_single_trip",
            "name": "Heavy single-trip completion (min / p50 / max)",
            "value": (
                f"{ref_trips['min']:.1f} / {ref_trips['p50']:.1f} / {ref_trips['max']:.1f} s (n={ref_trips['count']})"
                if ref_trips["count"] > 0
                else "no completed trips"
            ),
            "target": (
                "V10 empirical [110,235]s (p50 in [135,200])"
                if v10_mode
                else "180+/-10s (p50 in [170,190], clean in [168,192])"
            ),
            "passed": gate_heavy_trip_pass,
        },
        {
            "id": "unjustified_own_fortress_camp",
            "name": "Unjustified own-fortress camping (Infantry)",
            "value": f"{total_unjust_fort_s:.2f} s",
            "target": "0.0 s",
            "passed": gate_fort_camp_pass,
        },
        {
            "id": "empty_ammo_lob_camp",
            "name": "Empty-ammo lob-spot camping (Heavy 42mm exhausted)",
            "value": f"{total_empty_lob_s:.2f} s",
            "target": "0.0 s",
            "passed": gate_empty_lob_pass,
        },
        {
            "id": "unproductive_frontline_freeze",
            "name": "Unproductive frontline freeze ratio (25s / <0.25m)",
            "value": f"{freeze_ratio * 100.0:.2f}% ({total_freeze_s:.1f}s / {total_non_legit_s:.1f}s)",
            "target": "< 5.0%",
            "passed": gate_freeze_pass,
        },
        {
            "id": "late_game_uptime_and_respawns",
            "name": "Late-game (4:00-7:00) alive non-sentry uptime & respawns",
            "value": f"{late_avg_alive:.2f}/6 ({late_uptime_ratio * 100.0:.1f}%), respawns={total_respawns}",
            "target": ">= 50.0% (>=3.0/6) & respawns > 0",
            "passed": gate_late_uptime_pass,
        },
        {
            "id": "dart_blindness_coverage",
            "name": "Dart blindness coverage (hits / self-ep / enemy-ep / s)",
            "value": (
                f"hits={total_dart_hits}, self_ep={self_blinded_eps}/{n_eps}, "
                f"enemy_ep={enemy_blinded_eps}/{n_eps}, blind={total_blinded_s:.1f}s"
            ),
            "target": "hits>0, self_ep>0, enemy_ep>0, blind>0s",
            "passed": gate_dart_pass,
        },
        {
            "id": "restricted_zone_violations",
            "name": "Restricted zone violations (R56/R57/R64 incl. R57 Assembly)",
            "value": f"{total_rz_violations}",
            "target": "0",
            "passed": gate_rz_pass,
        },
        {
            "id": "sentry_passage_and_action_lock",
            "name": "Sentry action-lock / tunnel-stall / lingering passage lock (both sides)",
            "value": (
                f"action_lock={total_sentry_action_locks}, tunnel_stall={total_sentry_tunnel_stalls}, "
                f"lingering_lock={total_sentry_lingering_locks} (max_dwell B={max_blue_sentry_dwell_s:.1f}s R={max_red_sentry_dwell_s:.1f}s)"
            ),
            "target": "0 / 0 / 0",
            "passed": gate_sentry_lock_pass,
        },
        {
            "id": "sentry_illegal_terrain",
            "name": "Sentry illegal terrain (both sides nav arena & Blue >=20 deg steep ramp)",
            "value": f"{total_sentry_illegal_terrain}",
            "target": "0",
            "passed": gate_sentry_terrain_pass,
        },
    ]
    if require_mirror_2095:
        expected_sha = str(meta.get("model_sha256") or "").strip()
        expected_margin = meta.get("goal_hysteresis_margin")
        m_margin = mirror_2095.get("goal_hysteresis_margin") if mirror_2095 is not None else None
        margin_ok = (
            expected_margin is not None
            and m_margin is not None
            and math.isfinite(float(expected_margin))
            and math.isfinite(float(m_margin))
            and abs(float(m_margin) - float(expected_margin)) <= 1e-6
        )
        m_ok = bool(
            mirror_2095 is not None
            and bool(expected_sha)
            and mirror_2095.get("seed") == 2095
            and mirror_2095.get("preset") == "central_control"
            and mirror_2095.get("blue_archetype") == "miner_escort"
            and mirror_2095.get("red_archetype") == "miner_escort"
            and str(mirror_2095.get("blue_model_sha256") or "").strip() == expected_sha
            and str(mirror_2095.get("red_model_sha256") or "").strip() == expected_sha
            and margin_ok
            and int(mirror_2095.get("sentry_action_lock_count", 1)) == 0
            and int(mirror_2095.get("sentry_tunnel_stall_count", 1)) == 0
            and int(mirror_2095.get("sentry_lingering_lock_count", 1)) == 0
            and int(mirror_2095.get("sentry_illegal_terrain_count", 1)) == 0
            and int(mirror_2095.get("restricted_zone_violations", 1)) == 0
        )
        m_val = (
            (
                f"seed={mirror_2095.get('seed')} locks={mirror_2095.get('sentry_action_lock_count')}/"
                f"{mirror_2095.get('sentry_tunnel_stall_count')}/{mirror_2095.get('sentry_lingering_lock_count')} "
                f"terrain={mirror_2095.get('sentry_illegal_terrain_count')} rz={mirror_2095.get('restricted_zone_violations')} "
                f"max_dwell={mirror_2095.get('sentry_max_dwell_s')}"
            )
            if mirror_2095 is not None
            else "MISSING"
        )
        gates.append(
            {
                "id": "mirror_2095_check",
                "name": "Mandatory 2095 same-model mirror (central_control, miner_escort x2)",
                "value": m_val,
                "target": "present & 0/0/0/0/0",
                "passed": m_ok,
            }
        )

    overall_pass = all(g["passed"] for g in gates)

    worst_cases = {
        "heavy_oscillations": _top_worst(
            episodes, lambda ep: float(ep["heavy_oscillation_count"]), filter_fn=lambda ep: ep["heavy_oscillation_count"] > 0
        ),
        "unjustified_own_fortress_camp_s": _top_worst(
            episodes, lambda ep: float(ep["unjustified_own_fortress_camp_s"]), filter_fn=lambda ep: ep["unjustified_own_fortress_camp_s"] > 0.0
        ),
        "empty_ammo_lob_camp_s": _top_worst(
            episodes, lambda ep: float(ep["empty_ammo_lob_camp_s"]), filter_fn=lambda ep: ep["empty_ammo_lob_camp_s"] > 0.0
        ),
        "highest_freeze_ratio": _top_worst(
            episodes, lambda ep: float(ep["unproductive_freeze_ratio"]), reverse=True, limit=5
        ),
        "lowest_late_game_uptime": _top_worst(
            episodes,
            lambda ep: float(ep["late_uptime_ratio"]) if ep["late_uptime_ratio"] is not None else 1.0,
            reverse=False,
            limit=5,
            filter_fn=lambda ep: ep["late_game_reached"],
        ),
        "restricted_zone_violations": _top_worst(
            episodes, lambda ep: float(ep["restricted_zone_violations"]), filter_fn=lambda ep: ep["restricted_zone_violations"] > 0
        ),
        "heavy_single_trip_outliers": trip_outliers[:10],
    }

    return {
        "meta": meta,
        "overall_pass": overall_pass,
        "gates": gates,
        "coverage": {
            "episodes": n_eps,
            "by_side": by_side,
            "by_preset": by_preset,
            "by_opponent": by_opp,
            "by_blue_archetype": by_blue_arch,
            "by_red_archetype": by_red_arch,
        },
        "metrics": {
            "heavy_oscillation_total": int(total_heavy_osc),
            "heavy_single_trip_clean_s": clean_trip_stats,
            "heavy_single_trip_all_assembly_s": all_asm_trip_stats,
            "heavy_single_trip_all_unlock_s": all_unlock_stats,
            "heavy_combat_entry_s": combat_entry_stats,
            "unjustified_own_fortress_camp_s": round(total_unjust_fort_s, 3),
            "raw_unjustified_own_fortress_presence_s": round(total_raw_unjust_fort_s, 3),
            "empty_ammo_lob_camp_s": round(total_empty_lob_s, 3),
            "raw_empty_ammo_lob_presence_s": round(total_raw_empty_lob_s, 3),
            "unproductive_freeze_ratio": round(freeze_ratio, 6),
            "unproductive_freeze_s": round(total_freeze_s, 3),
            "non_legit_alive_s": round(total_non_legit_s, 3),
            "legit_stationary_s": round(total_legit_stat_s, 3),
            "late_game_episodes": len(late_eps),
            "late_game_uptime_ratio": round(late_uptime_ratio, 6),
            "late_game_avg_alive_non_sentry": round(late_avg_alive, 3),
            "late_game_combat_ready_ratio": round(late_ready_ratio, 6),
            "total_respawns": int(total_respawns),
            "blue_respawns": int(blue_respawns),
            "red_respawns": int(red_respawns),
            "avg_respawns_per_episode": round(total_respawns / max(1, n_eps), 3),
            "dart_hits_total": int(total_dart_hits),
            "self_blinded_episodes": int(self_blinded_eps),
            "enemy_blinded_episodes": int(enemy_blinded_eps),
            "blue_blinded_episodes": int(blue_blinded_eps),
            "red_blinded_episodes": int(red_blinded_eps),
            "total_blinded_s": round(total_blinded_s, 3),
            "cand_blinded_s": round(total_cand_blinded_s, 3),
            "opp_blinded_s": round(total_opp_blinded_s, 3),
            "nominal_dart_blind_s": round(total_nominal_blind_s, 3),
            "restricted_zone_violations_total": int(total_rz_violations),
            "sentry_action_lock_total": int(total_sentry_action_locks),
            "sentry_tunnel_stall_total": int(total_sentry_tunnel_stalls),
            "sentry_lingering_lock_total": int(total_sentry_lingering_locks),
            "sentry_illegal_terrain_total": int(total_sentry_illegal_terrain),
            "sentry_max_dwell_blue_s": round(max_blue_sentry_dwell_s, 2),
            "sentry_max_dwell_red_s": round(max_red_sentry_dwell_s, 2),
        },
        "worst_case_episodes": worst_cases,
        "mirror_2095": mirror_2095,
        "episodes": list(episodes),
    }


def format_markdown_summary(report: Dict[str, Any], out_path: Path) -> str:
    meta = report["meta"]
    cov = report["coverage"]
    m = report["metrics"]
    verdict = "[PASS]" if report["overall_pass"] else "[FAIL]"

    lines: List[str] = [
        f"# V9 Gate 2 Behavior Quality Audit — {verdict}",
        "",
        f"- **Model**: `{meta['model_path']}` (v7 opp: `{meta['v7_model_path']}`)",
        f"- **Episodes**: `{cov['episodes']}` (base_seed=`{meta['base_seed']}`, Blue=`{cov['by_side'].get('blue', 0)}`, Red=`{cov['by_side'].get('red', 0)}`)",
        f"- **Config**: `MatchConfig.v9_realistic(domain_randomization=False, radar_comms_probability=0.80)`",
        f"- **Runtime / RAM**: `{meta['wall_time_s']:.1f}s` | Peak RSS `{meta['peak_rss_mib']:.1f} MiB` | Current RSS `{meta['current_rss_mib']:.1f} MiB`",
        "",
        "| Status | Gate 2 Criterion | Measured | Target |",
        "| :---: | :--- | :--- | :--- |",
    ]
    for g in report["gates"]:
        tag = "[PASS]" if g["passed"] else "[FAIL]"
        lines.append(f"| {tag} | {g['name']} | {g['value']} | {g['target']} |")

    lines.extend(
        [
            "",
            "### Coverage & Diagnostics",
            f"- **Presets**: {cov['by_preset']}",
            f"- **Opponents**: {cov['by_opponent']}",
            f"- **Blue Archetypes**: {cov['by_blue_archetype']}",
            f"- **Red Archetypes**: {cov['by_red_archetype']}",
            f"- **Heavy Single-Trip (all assembly)**: {m['heavy_single_trip_all_assembly_s']}",
            f"- **Heavy Combat Entry**: {m['heavy_combat_entry_s']}",
            f"- **Legitimate Stationary Excluded**: `{m['legit_stationary_s']:.1f}s` vs Non-Legit Alive `{m['non_legit_alive_s']:.1f}s`",
            f"- **Respawns**: total=`{m['total_respawns']}` (Blue=`{m['blue_respawns']}`, Red=`{m['red_respawns']}`, avg=`{m['avg_respawns_per_episode']:.2f}`/ep)",
            f"- **JSON Summary**: `{out_path}`",
        ]
    )

    # Highlight worst-case seeds if any gate failed
    worst = report["worst_case_episodes"]
    flagged: List[str] = []
    for k in (
        "heavy_oscillations",
        "unjustified_own_fortress_camp_s",
        "empty_ammo_lob_camp_s",
        "restricted_zone_violations",
    ):
        if worst.get(k):
            seeds = [f"{item['seed']}({item['value']})" for item in worst[k]]
            flagged.append(f"  - `{k}`: {', '.join(seeds)}")
    if worst.get("highest_freeze_ratio"):
        seeds = [f"{item['seed']}({item['value'] * 100.0:.2f}%)" for item in worst["highest_freeze_ratio"][:3]]
        flagged.append(f"  - `highest_freeze_ratio`: {', '.join(seeds)}")
    if flagged:
        lines.append("- **Worst-Case Inspection Seeds**:")
        lines.extend(flagged)

    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fast, low-RAM headless Gate 2 Behavior Quality Audit for RMUC 2027 V9 "
            "(all 6 non-sentry robots across 4 semantic presets, 5 NPC archetypes, and scripted+v7_best opponents)."
        )
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Candidate Sentry policy (.ts.pt or .pt) (default: {DEFAULT_MODEL_PATH})",
    )
    parser.add_argument(
        "--v7-model",
        type=Path,
        default=DEFAULT_V7_MODEL_PATH,
        help=f"Neural opponent v7_best policy path (default: {DEFAULT_V7_MODEL_PATH})",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="Number of audit episodes (default: 30, or 12 when --quick is passed)",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick audit mode (12 episodes unless --episodes is explicitly specified)",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=990000,
        help="Base RNG seed for deterministic episode schedule (default: 990000)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help=f"Output JSON summary path (default: {DEFAULT_OUT_PATH})",
    )
    parser.add_argument(
        "--v10",
        action="store_true",
        help="Run Gate 2 audit under MatchConfig.v10_imca_selfplay() (auto-detects V10 decoupled or V9 hybrid model)",
    )
    parser.add_argument(
        "--v11",
        action="store_true",
        help="Run Gate 2 audit under MatchConfig.v11_imca_tactical() (188-dim situational decoupled model)",
    )
    parser.add_argument(
        "--v12",
        action="store_true",
        help="Run Gate 2 audit under MatchConfig.v12_imca_preheal() (192->14 single-model Pre-Heal)",
    )
    parser.add_argument(
        "--v13",
        action="store_true",
        help="Run Gate 2 audit under MatchConfig.v13_imca_aligned() (192->14 V13 aligned physics & fixes)",
    )
    parser.add_argument(
        "--v13-1",
        dest="v13_1",
        action="store_true",
        help="Run Gate 2 audit under MatchConfig.v13_1_imca_openings() (V13.1 darts/outpost/corpses/5-openings)",
    )
    parser.add_argument(
        "--goal-hysteresis-margin",
        type=float,
        default=DEFAULT_V12_GOAL_HYSTERESIS_MARGIN,
        help=f"Schmitt-trigger logit hysteresis margin for V12 decoding (default: {DEFAULT_V12_GOAL_HYSTERESIS_MARGIN})",
    )
    parser.add_argument(
        "--extra-seeds",
        type=str,
        default="",
        help="Optional comma-separated extra mirror/holdout seeds (e.g. '2095') appended after standard schedule",
    )
    parser.add_argument(
        "--skip-mirror-2095",
        action="store_true",
        help="Skip mandatory fixed 2095 same-model mirror check (for unit smoke tests only)",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    n_episodes = int(args.episodes) if args.episodes is not None else (12 if args.quick else 30)
    if n_episodes <= 0:
        raise ValueError(f"--episodes must be >= 1, got {n_episodes}")

    model_path = resolve_input_path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Candidate model not found: {model_path}")

    v7_path = resolve_input_path(args.v7_model)
    if not v7_path.exists():
        alt = resolve_input_path(DEFAULT_V7_TS_FALLBACK)
        if alt.exists():
            v7_path = alt
        else:
            raise FileNotFoundError(f"Neural opponent v7_best model not found: {v7_path} (fallback: {alt})")

    out_path = resolve_output_path(args.out)

    t_start = time.perf_counter()

    # Load arena & models once to keep RSS <= 350 MiB.
    arena = load_default_arena()
    use_v10_or_v11 = bool(args.v10 or args.v11 or args.v12 or args.v13 or args.v13_1)
    if args.v13_1:
        config = MatchConfig.v13_1_imca_openings(
            domain_randomization=False,
            radar_comms_probability=0.80,
        )
    elif args.v13:
        config = MatchConfig.v13_imca_aligned(
            domain_randomization=False,
            radar_comms_probability=0.80,
        )
    elif args.v12:
        config = MatchConfig.v12_imca_preheal(
            domain_randomization=False,
            radar_comms_probability=0.80,
        )
    elif args.v11:
        config = MatchConfig.v11_imca_tactical(
            domain_randomization=False,
            radar_comms_probability=0.80,
        )
    elif args.v10:
        config = MatchConfig.v10_imca_selfplay(
            domain_randomization=False,
            radar_comms_probability=0.80,
        )
    else:
        config = MatchConfig.v9_realistic(
            domain_randomization=False,
            radar_comms_probability=0.80,
        )
    cand_adapter = SentryPolicyAdapter(
        model_path=model_path,
        team="blue",
        arena=arena,
        config=config,
        obs_dim=None if use_v10_or_v11 else SEMANTIC_POLICY_OBS_DIM,
    )
    if args.v10 and not args.v11 and not cand_adapter.is_decoupled_v10:
        # Allow auditing a V9 model under V10 empirical rules by keeping legacy obs for Blue
        config = MatchConfig.v10_imca_selfplay(
            domain_randomization=False,
            radar_comms_probability=0.80,
            use_v10_compliant_obs=False,
        )
    v7_adapter = SentryPolicyAdapter(
        model_path=v7_path,
        team="red",
        arena=arena,
        config=config,
        obs_dim=SEMANTIC_POLICY_OBS_DIM,
    )

    env = RMUC2027SentryEnv(arena=arena, config=config, seed=int(args.base_seed))

    episodes: List[Dict[str, Any]] = []
    n_presets = len(PRESET_TACTIC_NAMES)
    n_archs = len(TEAM_ARCHETYPES)
    n_opps = len(OPPONENT_ROSTER)

    extra_seed_list: List[int] = [
        int(tok.strip()) for tok in str(args.extra_seeds).split(",") if tok.strip()
    ]
    scheduled_seeds: List[int] = [int(args.base_seed) + ep_idx * 17 for ep_idx in range(n_episodes)] + extra_seed_list

    for ep_idx, ep_seed in enumerate(scheduled_seeds):
        side = "blue" if (ep_idx % 2 == 0) else "red"
        preset = PRESET_TACTIC_NAMES[ep_idx % n_presets]
        opp_name, opp_kind = OPPONENT_ROSTER[ep_idx % n_opps]
        blue_arch = TEAM_ARCHETYPES[(ep_idx + ep_idx // n_opps) % n_archs]
        red_arch = TEAM_ARCHETYPES[(ep_idx * 2 + 1 + ep_idx // n_opps) % n_archs]

        rec = run_audit_episode(
            env,
            cand_adapter,
            v7_adapter,
            ep_idx=ep_idx,
            ep_seed=ep_seed,
            side=side,
            preset=preset,
            opp_name=opp_name,
            opp_kind=opp_kind,
            blue_arch=blue_arch,
            red_arch=red_arch,
            goal_hysteresis_margin=float(args.goal_hysteresis_margin),
        )
        episodes.append(rec)

        if (ep_idx + 1) % 6 == 0 or (ep_idx + 1) == len(scheduled_seeds):
            gc.collect()

    model_sha = file_sha256_short(model_path)
    v7_sha = file_sha256_short(v7_path)

    # Mandatory fixed 2095 same-model mirror case for V12/V13/V13.1 standard Gate 2 audits
    require_mirror = bool((args.v12 or args.v13 or args.v13_1) and (not args.skip_mirror_2095))
    mirror_2095_rec: Optional[Dict[str, Any]] = None
    if require_mirror:
        mirror_2095_rec = run_audit_episode(
            env,
            cand_adapter,
            v7_adapter,
            ep_idx=len(scheduled_seeds),
            ep_seed=2095,
            side="blue",
            preset="central_control",
            opp_name="mirror_self",
            opp_kind="mirror_self",
            blue_arch="miner_escort",
            red_arch="miner_escort",
            goal_hysteresis_margin=float(args.goal_hysteresis_margin),
        )
        mirror_2095_rec["blue_model_sha256"] = model_sha
        mirror_2095_rec["red_model_sha256"] = model_sha
        mirror_2095_rec["goal_hysteresis_margin"] = float(args.goal_hysteresis_margin)

    wall_time_s = time.perf_counter() - t_start
    peak_rss_mib = read_peak_rss_mib()
    curr_rss_mib = read_current_rss_mib()

    meta = {
        "timestamp_utc": utc_now_iso(),
        "git_rev": safe_git_rev(),
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "v7_model_path": str(v7_path),
        "v7_model_sha256": v7_sha,
        "episodes": len(scheduled_seeds),
        "actual_seeds": scheduled_seeds,
        "goal_hysteresis_margin": float(args.goal_hysteresis_margin),
        "v13_switches": {
            "enable_v13_aligned_physics": bool(config.enable_v13_aligned_physics),
            "enable_v13_tactical_chase": bool(config.enable_v13_tactical_chase),
            "enable_v13_active_push_reward": bool(config.enable_v13_active_push_reward),
        },
        "quick": bool(args.quick),
        "base_seed": int(args.base_seed),
        "config_factory": (
            "MatchConfig.v13_1_imca_openings(domain_randomization=False, radar_comms_probability=0.80)"
            if args.v13_1
            else (
                "MatchConfig.v13_imca_aligned(domain_randomization=False, radar_comms_probability=0.80)"
                if args.v13
                else (
                    "MatchConfig.v12_imca_preheal(domain_randomization=False, radar_comms_probability=0.80)"
                    if args.v12
                    else (
                        "MatchConfig.v11_imca_tactical(domain_randomization=False, radar_comms_probability=0.80)"
                        if args.v11
                        else (
                            "MatchConfig.v10_imca_selfplay(domain_randomization=False, radar_comms_probability=0.80)"
                            if args.v10
                            else "MatchConfig.v9_realistic(domain_randomization=False, radar_comms_probability=0.80)"
                        )
                    )
                )
            )
        ),
        "enable_assembly_restricted_zone": bool(config.enable_assembly_restricted_zone),
        "wall_time_s": round(wall_time_s, 3),
        "peak_rss_mib": round(peak_rss_mib, 2),
        "current_rss_mib": round(curr_rss_mib, 2),
    }

    report = aggregate_and_evaluate(
        episodes,
        meta=meta,
        v10_mode=bool(args.v10 or args.v11 or args.v12 or args.v13 or args.v13_1),
        mirror_2095=mirror_2095_rec,
        require_mirror_2095=require_mirror,
    )
    write_json_atomic(out_path, report)
    print(format_markdown_summary(report, out_path))

    return 0 if report["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
