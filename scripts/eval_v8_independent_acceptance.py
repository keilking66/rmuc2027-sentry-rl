"""Independent, low-RAM, single-process acceptance harness for RMUC 2027 V8 Sentry Policy.

Features:
  - Strict single-process CPU isolation (CUDA disabled, OMP/MKL/OPENBLAS=1, torch threads=1, <=450 MiB RSS).
  - Episode-isolated CAD ArenaMap25D execution clearing mutable route caches on every reset while
    preserving read-only step-graph tables.
  - Part A: `.pt` vs `.ts.pt` numerical + adapter + 3-regime full trajectory parity gate & semantic schema check.
  - Part B: Side-swapped (Blue & Red) evaluation across 8 disjoint-seed groups:
      scripted_nominal, scripted_dr, scripted_nocomms, random_preempt,
      league_v2_v7_nominal, league_v2_v7_nocomms, v8_finalists_nominal, v8_finalists_nocomms.
  - Part C: Wilson 95% CIs (Combined / Blue / Red / opponent / preset / red_sentry_can_cross_steps),
    single-threaded CPU latency on real observations, pre/post SHA-256 integrity manifest,
    and Markdown acceptance report.
"""
from __future__ import annotations

import os

# Force strict single-threaded CPU execution BEFORE importing numpy/torch.
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import re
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
    OBS_DIM as BASE_OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
    ActorCritic,
    HybridSemanticActorCritic,
    SentryPolicyAdapter,
)
from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    load_default_arena,
)
from rmuc2027_sim.map_25d import ArenaMap25D
from rmuc2027_sim.npc_controller import TEAM_ARCHETYPES
from rmuc2027_sim.opponents import OPPONENT_STYLES, ScriptedOpponent, make_opponent
from rmuc2027_sim.semantic_queue import (
    DEFAULT_FALLBACK_CONTEXT,
    PRESET_TACTIC_NAMES,
    SEMANTIC_AGGRESSIONS,
    SEMANTIC_PRIORITIES,
    SEMANTIC_TACTICS,
    SemanticQueue,
    build_preset_queue,
    semantic_schema_metadata,
    validate_semantic_schema,
)

NUM_ACTIONS = len(TacticalAction)
WILSON_Z_95 = 1.959963984540054
PARITY_ABS_TOL = 1e-5
TRAJ_FLOAT_TOL = 1e-9

DEFAULT_PT_PATH = ROOT / "outputs/v8_realistic_main/best_model.pt"
DEFAULT_TS_PATH = ROOT / "outputs/v8_realistic_main/sentry_policy_2027_v8_semantic.ts.pt"
DEFAULT_V8_ROOT = ROOT / "outputs/v8_realistic_main"

DEFAULT_V9_PT_PATH = ROOT / "outputs/v9_realistic_main/best_model.pt"
DEFAULT_V9_TS_PATH = ROOT / "outputs/v9_realistic_main/sentry_policy_2027_v9_semantic.ts.pt"
DEFAULT_V9_ROOT = ROOT / "outputs/v9_realistic_main"

LEAGUE_SPECS: Tuple[Tuple[str, str, Path], ...] = (
    ("v2_seedA", "99", ROOT / "outputs/v2_seedA_2027/best_model.pt"),
    ("v2_seedB", "99", ROOT / "outputs/v2_seedB_4227/best_model.pt"),
    ("v3_best", "99", ROOT / "outputs/v3_league_main/best_model.pt"),
    ("v4_best", "99", ROOT / "outputs/v4_league_main/best_model.pt"),
    ("v5_best", "99", ROOT / "outputs/v5_league_main/best_model.pt"),
    ("v6_best", "hybrid", ROOT / "outputs/v6_semantic_main/best_model.pt"),
    ("v7_best", "hybrid", ROOT / "outputs/v7_semantic_main/best_model.pt"),
)
V8_LEAGUE_SPEC: Tuple[str, str, Path] = (
    "v8_best",
    "hybrid",
    ROOT / "outputs/v8_realistic_main/best_model.pt",
)

FIXED_V8_STAGE_DIRS: Tuple[str, ...] = (
    "stage1_warm",
    "stage1_scratch",
    "stage2_balanced",
    "stage2_nocomms_hard",
)
STAGE3_DIR_RE = re.compile(r"^stage3_polish_r(\d+)$")

GROUP_SEED_OFFSETS: Dict[str, int] = {
    "scripted_nominal": 100_000,
    "scripted_dr": 200_000,
    "scripted_nocomms": 300_000,
    "random_preempt": 400_000,
    "league_v2_v7_nominal": 500_000,
    "league_v2_v7_nocomms": 600_000,
    "v8_finalists_nominal": 700_000,
    "v8_finalists_nocomms": 800_000,
}

ALL_GROUPS: Tuple[str, ...] = (
    "scripted_nominal",
    "scripted_dr",
    "scripted_nocomms",
    "random_preempt",
    "league_v2_v7_nominal",
    "league_v2_v7_nocomms",
    "v8_finalists_nominal",
    "v8_finalists_nocomms",
)


# ---------------------------------------------------------------------------
# Utilities: time, JSON, hashing, memory telemetry, Wilson CI
# ---------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def read_memory_telemetry() -> Dict[str, float]:
    """Read process VmRSS / VmHWM (MiB) and host MemAvailable (MiB & GiB)."""
    vm_rss_kb = 0.0
    vm_hwm_kb = 0.0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                vm_rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                vm_hwm_kb = float(line.split()[1])
    except OSError:
        pass
    mem_avail_kb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                mem_avail_kb = float(line.split()[1])
                break
    except OSError:
        pass
    return {
        "vm_rss_mib": round(vm_rss_kb / 1024.0, 2),
        "vm_hwm_mib": round(vm_hwm_kb / 1024.0, 2),
        "mem_available_mib": round(mem_avail_kb / 1024.0, 2),
        "mem_available_gib": round(mem_avail_kb / (1024.0 * 1024.0), 3),
    }


class ResourceTracker:
    """Tracks running peak VmRSS/VmHWM and minimum MemAvailable across the evaluation."""

    def __init__(self) -> None:
        self.peak_vm_rss_mib: float = 0.0
        self.peak_vm_hwm_mib: float = 0.0
        self.min_mem_available_mib: float = float("inf")
        self.last: Dict[str, float] = {}
        self.sample()

    def sample(self) -> Dict[str, float]:
        cur = read_memory_telemetry()
        self.last = cur
        self.peak_vm_rss_mib = max(self.peak_vm_rss_mib, cur["vm_rss_mib"])
        self.peak_vm_hwm_mib = max(self.peak_vm_hwm_mib, cur["vm_hwm_mib"])
        if cur["mem_available_mib"] > 0.0:
            self.min_mem_available_mib = min(self.min_mem_available_mib, cur["mem_available_mib"])
        return self.snapshot()

    def snapshot(self) -> Dict[str, float]:
        min_avail = 0.0 if not math.isfinite(self.min_mem_available_mib) else self.min_mem_available_mib
        return {
            **self.last,
            "peak_vm_rss_mib": round(self.peak_vm_rss_mib, 2),
            "peak_vm_hwm_mib": round(self.peak_vm_hwm_mib, 2),
            "min_mem_available_mib": round(min_avail, 2),
            "min_mem_available_gib": round(min_avail / 1024.0, 3),
        }


def wilson_ci(wins: int, total: int, z: float = WILSON_Z_95) -> Dict[str, Any]:
    """Compute binomial proportion and Wilson 95% confidence interval."""
    if total <= 0:
        return {"wins": 0, "total": 0, "rate": None, "ci_low": None, "ci_high": None}
    p = wins / float(total)
    z2 = z * z
    denom = 1.0 + z2 / float(total)
    center = (p + z2 / (2.0 * float(total))) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * float(total))) / float(total))) / denom
    return {
        "wins": int(wins),
        "total": int(total),
        "rate": round(p, 6),
        "ci_low": round(max(0.0, center - half), 6),
        "ci_high": round(min(1.0, center + half), 6),
    }


def _fmt_pct_ci(stat: Dict[str, Any]) -> str:
    if not stat or stat.get("rate") is None or stat.get("total", 0) == 0:
        return "N/A"
    return (
        f"{stat['rate'] * 100.0:.1f}% "
        f"[{stat['ci_low'] * 100.0:.1f}%, {stat['ci_high'] * 100.0:.1f}%] "
        f"({stat['wins']}/{stat['total']})"
    )


def _safe_git_output(args: List[str]) -> str:
    try:
        return subprocess.check_output(["git", *args], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Episode-Isolated V8 Environment with Lightweight Telemetry Wrapper
# ---------------------------------------------------------------------------

class EpisodeIsolatedV8Env(RMUC2027SentryEnv):
    """V8 env clearing mutable route caches at every reset while keeping read-only graph tables intact.

    Also wraps `_physics_substep` with a lightweight, read-only V8 telemetry observer
    (economy, ammo, assembly, outpost, fortress, base-lobbing, runes) without altering
    simulation RNG or physics state.
    """

    def __init__(self, *args: Any, collect_telemetry: bool = True, **kwargs: Any) -> None:
        self._collect_telemetry: bool = bool(collect_telemetry)
        self._telemetry: Dict[str, Any] = {}
        super().__init__(*args, **kwargs)

    def _init_telemetry(self) -> None:
        self._telemetry = {
            "he_combat_time_s": {"blue": None, "red": None},
            "outpost_destroyed_time_s": {"blue": None, "red": None},
            "base_armor_open_time_s": {"blue": None, "red": None},
            "fortress_attack_progress_max_s": {"blue": 0.0, "red": 0.0},
            "fortress_defend_time_s": {"blue": 0.0, "red": 0.0},
            "heavy_lob_active_s": {"blue": 0.0, "red": 0.0},
            "heavy_lob_shots_est": {"blue": 0, "red": 0},
            "heavy_lob_hits_est": {"blue": 0, "red": 0},
            "large_rune_activations": {"blue": 0, "red": 0},
            "large_rune_buff_time_s": {"blue": 0.0, "red": 0.0},
            "sentry_zero_ammo_time_s": {"blue": 0.0, "red": 0.0},
            "dart_blinded_time_s": {"blue": 0.0, "red": 0.0},
        }

    def reset(
        self,
        seed: Optional[int] = None,
        opponent_policy: Optional[Callable[[Dict[str, Any]], Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        seen_ids: set[int] = set()
        for arena_obj in (self.arena, getattr(self, "_heavy_nav_arena", None)):
            if arena_obj is None or id(arena_obj) in seen_ids:
                continue
            seen_ids.add(id(arena_obj))
            arena_obj.__dict__.pop("_sentry_path_cache", None)
            arena_obj.__dict__.pop("_rmuc_astar_bucket_cache", None)
            sim_env._ASTAR_CACHE.pop(id(arena_obj), None)
        self._init_telemetry()
        return super().reset(seed=seed, opponent_policy=opponent_policy)

    def _physics_substep(self, dt: float) -> None:
        if not self._collect_telemetry:
            super()._physics_substep(dt)
            return

        he_b = self.robots["blue_hero_engineer"]
        he_r = self.robots["red_hero_engineer"]
        pre_he_cd_b = he_b.fire_cooldown_s
        pre_he_cd_r = he_r.fire_cooldown_s
        pre_lob_b = self.can_heavy_lob_enemy_base(he_b)
        pre_lob_r = self.can_heavy_lob_enemy_base(he_r)
        pre_base_hp_b = self.blue_base_hp
        pre_base_hp_r = self.red_base_hp
        pre_lr_b = self.large_rune_buff_remaining_s.get("blue", 0.0)
        pre_lr_r = self.large_rune_buff_remaining_s.get("red", 0.0)

        super()._physics_substep(dt)

        tel = self._telemetry
        t_now = self.match_time_s

        # Heavy combat transition & base lobbing telemetry (fire_cooldown_s reset is immune to step-3 exchange-zone auto-buys)
        if pre_lob_b:
            tel["heavy_lob_active_s"]["blue"] += dt
            if pre_he_cd_b <= 0.0 and he_b.fire_cooldown_s >= he_b.fire_interval_s - 1e-6:
                tel["heavy_lob_shots_est"]["blue"] += 1
                if self.red_base_hp < pre_base_hp_r:
                    tel["heavy_lob_hits_est"]["blue"] += 1
        if pre_lob_r:
            tel["heavy_lob_active_s"]["red"] += dt
            if pre_he_cd_r <= 0.0 and he_r.fire_cooldown_s >= he_r.fire_interval_s - 1e-6:
                tel["heavy_lob_shots_est"]["red"] += 1
                if self.blue_base_hp < pre_base_hp_b:
                    tel["heavy_lob_hits_est"]["red"] += 1

        for team, he, outpost_hp, pre_lr in (
            ("blue", he_b, self.blue_outpost_hp, pre_lr_b),
            ("red", he_r, self.red_outpost_hp, pre_lr_r),
        ):
            if tel["he_combat_time_s"][team] is None and he.phase == HeroEngineerPhase.COMBAT:
                tel["he_combat_time_s"][team] = round(t_now, 3)
            if tel["outpost_destroyed_time_s"][team] is None and outpost_hp <= 0.0:
                tel["outpost_destroyed_time_s"][team] = round(t_now, 3)
            if tel["base_armor_open_time_s"][team] is None and self.base_armor_open.get(team, False):
                tel["base_armor_open_time_s"][team] = round(t_now, 3)

            fp = float(self.fortress_attack_progress_s.get(team, 0.0))
            if fp > tel["fortress_attack_progress_max_s"][team]:
                tel["fortress_attack_progress_max_s"][team] = fp
            if self.fortress_defender_id.get(team) is not None:
                tel["fortress_defend_time_s"][team] += dt

            cur_lr = float(self.large_rune_buff_remaining_s.get(team, 0.0))
            if cur_lr > 0.0:
                tel["large_rune_buff_time_s"][team] += dt
                if pre_lr <= 0.0 or cur_lr > pre_lr + 1.0:
                    tel["large_rune_activations"][team] += 1

            sr = self.robots[f"{team}_sentry"]
            if sr.alive and sr.ammo <= 0 and self.fortress_reserve_ammo.get(team, 0) <= 0:
                tel["sentry_zero_ammo_time_s"][team] += dt
            if self.config.enable_dart_blindness and self.team_dart_blind_remaining_s.get(team, 0.0) > 0.0:
                tel["dart_blinded_time_s"][team] += dt

    def extract_v8_telemetry(self) -> Dict[str, Any]:
        """Return compact per-episode V8 economy/combat/fortress/rune telemetry dictionary."""
        tel = self._telemetry
        he_b = self.robots["blue_hero_engineer"]
        he_r = self.robots["red_hero_engineer"]
        sb = self.robots["blue_sentry"]
        sr = self.robots["red_sentry"]
        return {
            "blue_gold_final": round(float(self.team_gold["blue"]), 2),
            "red_gold_final": round(float(self.team_gold["red"]), 2),
            "blue_gold_earned": round(float(self.team_gold_earned["blue"]), 2),
            "red_gold_earned": round(float(self.team_gold_earned["red"]), 2),
            "blue_17mm_bought": int(self.team_17mm_bought["blue"]),
            "red_17mm_bought": int(self.team_17mm_bought["red"]),
            "blue_42mm_bought": int(self.team_42mm_bought["blue"]),
            "red_42mm_bought": int(self.team_42mm_bought["red"]),
            "blue_sentry_free_ammo_claimed": int(self.sentry_free_ammo_claimed["blue"]),
            "red_sentry_free_ammo_claimed": int(self.sentry_free_ammo_claimed["red"]),
            "blue_sentry_ammo_final": int(sb.ammo),
            "red_sentry_ammo_final": int(sr.ammo),
            "blue_sentry_zero_ammo_time_s": round(float(tel["sentry_zero_ammo_time_s"]["blue"]), 3),
            "red_sentry_zero_ammo_time_s": round(float(tel["sentry_zero_ammo_time_s"]["red"]), 3),
            "blue_assembly_level": int(he_b.assembly_level),
            "red_assembly_level": int(he_r.assembly_level),
            "blue_he_phase_final": str(he_b.phase.value),
            "red_he_phase_final": str(he_r.phase.value),
            "blue_he_combat_time_s": tel["he_combat_time_s"]["blue"],
            "red_he_combat_time_s": tel["he_combat_time_s"]["red"],
            "blue_outpost_hp_final": round(float(self.blue_outpost_hp), 2),
            "red_outpost_hp_final": round(float(self.red_outpost_hp), 2),
            "blue_outpost_destroyed": bool(self.blue_outpost_hp <= 0.0),
            "red_outpost_destroyed": bool(self.red_outpost_hp <= 0.0),
            "blue_outpost_destroyed_time_s": tel["outpost_destroyed_time_s"]["blue"],
            "red_outpost_destroyed_time_s": tel["outpost_destroyed_time_s"]["red"],
            "blue_base_armor_open": bool(self.base_armor_open["blue"]),
            "red_base_armor_open": bool(self.base_armor_open["red"]),
            "blue_base_armor_open_time_s": tel["base_armor_open_time_s"]["blue"],
            "red_base_armor_open_time_s": tel["base_armor_open_time_s"]["red"],
            "blue_fortress_attack_progress_max_s": round(float(tel["fortress_attack_progress_max_s"]["blue"]), 3),
            "red_fortress_attack_progress_max_s": round(float(tel["fortress_attack_progress_max_s"]["red"]), 3),
            "blue_fortress_defend_time_s": round(float(tel["fortress_defend_time_s"]["blue"]), 3),
            "red_fortress_defend_time_s": round(float(tel["fortress_defend_time_s"]["red"]), 3),
            "blue_fortress_reserve_granted": int(self.fortress_reserve_granted["blue"]),
            "red_fortress_reserve_granted": int(self.fortress_reserve_granted["red"]),
            "blue_heavy_lob_enabled": bool(self.team_heavy_lob_enabled["blue"]),
            "red_heavy_lob_enabled": bool(self.team_heavy_lob_enabled["red"]),
            "blue_heavy_lob_spot_idx": int(self.team_heavy_lob_spot_idx["blue"]),
            "red_heavy_lob_spot_idx": int(self.team_heavy_lob_spot_idx["red"]),
            "blue_heavy_lob_active_s": round(float(tel["heavy_lob_active_s"]["blue"]), 3),
            "red_heavy_lob_active_s": round(float(tel["heavy_lob_active_s"]["red"]), 3),
            "blue_heavy_lob_shots_est": int(tel["heavy_lob_shots_est"]["blue"]),
            "red_heavy_lob_shots_est": int(tel["heavy_lob_shots_est"]["red"]),
            "blue_heavy_lob_hits_est": int(tel["heavy_lob_hits_est"]["blue"]),
            "red_heavy_lob_hits_est": int(tel["heavy_lob_hits_est"]["red"]),
            "blue_small_rune_activated": bool(self.rune_activated["blue"]),
            "red_small_rune_activated": bool(self.rune_activated["red"]),
            "blue_large_rune_activations": int(tel["large_rune_activations"]["blue"]),
            "red_large_rune_activations": int(tel["large_rune_activations"]["red"]),
            "blue_large_rune_buff_time_s": round(float(tel["large_rune_buff_time_s"]["blue"]), 3),
            "red_large_rune_buff_time_s": round(float(tel["large_rune_buff_time_s"]["red"]), 3),
        }

    def extract_v9_telemetry(self) -> Dict[str, Any]:
        """Return compact per-episode V9 respawn, dart blindness, and NPC archetype telemetry."""
        tel = self._telemetry
        blue_respawns = sum(int(r.respawn_count) for r in self.robots.values() if r.team == "blue")
        red_respawns = sum(int(r.respawn_count) for r in self.robots.values() if r.team == "red")
        blue_dart_taken = int(self.team_dart_hits_taken.get("blue", 0))
        red_dart_taken = int(self.team_dart_hits_taken.get("red", 0))
        return {
            "blue_respawns": blue_respawns,
            "red_respawns": red_respawns,
            "total_respawns": blue_respawns + red_respawns,
            "blue_dart_hits_taken": blue_dart_taken,
            "red_dart_hits_taken": red_dart_taken,
            "blue_dart_hits_dealt": red_dart_taken,
            "red_dart_hits_dealt": blue_dart_taken,
            "blue_dart_blinded_s": round(float(tel["dart_blinded_time_s"]["blue"]), 3),
            "red_dart_blinded_s": round(float(tel["dart_blinded_time_s"]["red"]), 3),
            "blue_npc_archetype": str(self.team_npc_archetype.get("blue", "legacy_script")),
            "red_npc_archetype": str(self.team_npc_archetype.get("red", "legacy_script")),
        }


# ---------------------------------------------------------------------------
# Side-Swapped Scripted Opponent Adapter, Semantic Queue Helpers & Outcome
# ---------------------------------------------------------------------------

class BlueScriptedAdapter:
    """Runs `ScriptedOpponent(style)` on the Blue team by accurately mirroring every state_view key.

    Verified against all keys read in `src/rmuc2027_sim/opponents.py`:
      - `robots`: swaps blue/red for sentry, hero_engineer, standard, standard_2
      - `central_buff_owner`: negated (+1 <-> -1)
      - `position_owner`: swaps both keys (`red_*` <-> `blue_*`) and values (`"red"` <-> `"blue"`)
      - `red_outpost_hp` / `blue_outpost_hp`, `red_base_hp` / `blue_base_hp`,
        `red_control_score` / `blue_control_score`: swapped
      - `match_time_s`: forwarded directly
      - `enemy_obs`: Blue's 99/131-dim observation (indices 73, 84, 95 align with enemy visibility)
    """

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
        mirrored_robots: Dict[str, Any] = {}
        for mirrored_key, real_key in self._ROBOT_SWAP:
            if real_key in env.robots:
                mirrored_robots[mirrored_key] = env.robots[real_key]

        mirrored_pos_owner: Dict[str, str] = {}
        for k, owner in env.position_owner.items():
            mk = self._POS_KEY_SWAP.get(k, k)
            m_owner = "red" if owner == "blue" else ("blue" if owner == "red" else owner)
            mirrored_pos_owner[mk] = m_owner

        mirrored_view: Dict[str, Any] = {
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
        return int(self._inner(mirrored_view))


def build_randomized_queue(team: str, rng: np.random.Generator) -> SemanticQueue:
    """Build a randomized 3-4 item semantic queue (matches train_v6/v7/v8 without thread side effects)."""
    q = SemanticQueue()
    n_items = int(rng.integers(3, 5))
    items = []
    cur_t = 0.0
    for i in range(n_items):
        dur = float(rng.uniform(25.0, 75.0))
        cur_t = min(400.0, cur_t + dur)
        tactic = str(rng.choice(SEMANTIC_TACTICS))
        priority = str(rng.choice(SEMANTIC_PRIORITIES))
        aggression = str(rng.choice(SEMANTIC_AGGRESSIONS))
        items.append(
            {
                "item_id": f"{team}_rand_task_{i}",
                "tactical_context": {"tactic": tactic, "priority": priority, "aggression": aggression},
                "complete_when": {
                    "op": "evidence",
                    "key": "match.time_s",
                    "compare": ">=",
                    "value": cur_t,
                    "tolerance": 0.0,
                },
                "min_active_ms": 0,
                "timeout_ms": None,
                "valid_until_ms": 425_000,
                "on_timeout": "fallback",
                "on_invalid": "fallback",
            }
        )
    q.replace(f"rmuc2027_{team}_rand", items, DEFAULT_FALLBACK_CONTEXT, expected_revision=0)
    return q


def inject_random_preemption_for_team(
    env: RMUC2027SentryEnv,
    team: str,
    rng: np.random.Generator,
    tag_seq: int,
) -> bool:
    """Inject a live mid-match urgent semantic task before the current item for `team`."""
    director = env.semantic_directors.get(team)
    if director is None or director.queue.status != "running":
        return False
    cur_id = director.queue.current_item_id()
    if cur_id is None:
        return False
    tactic = str(rng.choice(SEMANTIC_TACTICS))
    priority = str(rng.choice(SEMANTIC_PRIORITIES))
    aggression = str(rng.choice(SEMANTIC_AGGRESSIONS))
    dur_ms = int(rng.integers(8_000, 20_000))
    item = {
        "item_id": f"{team}_live_inject_{tag_seq}",
        "tactical_context": {"tactic": tactic, "priority": priority, "aggression": aggression},
        "complete_when": {"op": "elapsed_active", "duration_ms": dur_ms},
        "min_active_ms": 2_000,
        "timeout_ms": dur_ms + 5_000,
        "valid_until_ms": 425_000,
        "on_timeout": "fallback",
        "on_invalid": "fallback",
    }
    try:
        env.radar_edit_queue(team, [{"op": "insert", "before_id": cur_id, "item": item}])
        return True
    except ValueError:
        return False


def _decide_outcome(env: RMUC2027SentryEnv) -> Tuple[int, str]:
    """Exact 3-tier RMUC 2027 match outcome: sentry alive > base destroyed <=0 > control+mining.

    Returns (blue_outcome, win_tier) where blue_outcome is +1 (Blue), -1 (Red), or 0 (exact draw).
    """
    if not getattr(env.config, "enable_sentry_respawn", False):
        b_alive = bool(env.robots["blue_sentry"].alive)
        r_alive = bool(env.robots["red_sentry"].alive)
        if b_alive and not r_alive:
            return 1, "sentry_kill"
        if r_alive and not b_alive:
            return -1, "sentry_kill"
    if env.red_base_hp <= 0.0 < env.blue_base_hp:
        return 1, "base_destroy"
    if env.blue_base_hp <= 0.0 < env.red_base_hp:
        return -1, "base_destroy"
    b_sc = float(env.blue_control_score) + float(env.blue_mining_score)
    r_sc = float(env.red_control_score) + float(env.red_mining_score)
    if b_sc > r_sc:
        return 1, "score"
    if r_sc > b_sc:
        return -1, "score"
    if env.blue_base_hp != env.red_base_hp:
        return (1 if env.blue_base_hp > env.red_base_hp else -1), "base_hp"
    return 0, "draw"


# ---------------------------------------------------------------------------
# Model Loading & V8 Finalist Discovery
# ---------------------------------------------------------------------------

def load_raw_hybrid_pt(pt_path: Path) -> Tuple[HybridSemanticActorCritic, Dict[str, Any]]:
    """Load raw HybridSemanticActorCritic (.pt) and inspect semantic_schema if present."""
    ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(sd, dict) or "net.0.weight" not in sd or "offset_head.weight" not in sd:
        raise ValueError(f"Expected 131-dim HybridSemanticActorCritic checkpoint at {pt_path}")
    hidden = int(sd["net.0.weight"].shape[0])
    obs_dim = int(sd["net.0.weight"].shape[1])
    if obs_dim != SEMANTIC_POLICY_OBS_DIM:
        raise ValueError(f"Expected obs_dim={SEMANTIC_POLICY_OBS_DIM}, got {obs_dim} in {pt_path}")
    model = HybridSemanticActorCritic(obs_dim=obs_dim, act_dim=NUM_ACTIONS, hidden=hidden)
    model.load_state_dict(sd)
    model.eval()

    meta: Dict[str, Any] = {
        "obs_dim": obs_dim,
        "hidden_dim": hidden,
        "semantic_schema_present": False,
        "semantic_schema_valid": None,
        "checkpoint_step": ckpt.get("step") if isinstance(ckpt, dict) else None,
        "checkpoint_track": ckpt.get("track") if isinstance(ckpt, dict) else None,
    }
    if isinstance(ckpt, dict) and ckpt.get("semantic_schema") is not None:
        meta["semantic_schema_present"] = True
        validate_semantic_schema(ckpt["semantic_schema"])
        meta["semantic_schema_valid"] = True
    return model, meta


def load_neural_opponent_runner(
    kind: str, ckpt_path: Path
) -> Tuple[Callable[[np.ndarray], Any], Callable[[Dict[str, Any]], Any]]:
    """Load a deterministic neural opponent and return (blue_fn(obs), red_opp_policy(state_view))."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    hidden = int(sd["net.0.weight"].shape[0])
    obs_dim = int(sd["net.0.weight"].shape[1])

    if kind == "99":
        if obs_dim != BASE_OBS_DIM:
            raise ValueError(f"Expected 99-dim model at {ckpt_path}, got obs_dim={obs_dim}")
        net = ActorCritic(obs_dim=BASE_OBS_DIM, act_dim=NUM_ACTIONS, hidden=hidden)
        net.load_state_dict(sd)
        net.eval()

        @torch.inference_mode()
        def _act_from_obs(obs: np.ndarray) -> int:
            t = torch.from_numpy(np.asarray(obs[:BASE_OBS_DIM], dtype=np.float32)).unsqueeze(0)
            logits, _ = net(t)
            return int(torch.argmax(logits, dim=-1).item())

        def _red_policy(state_view: Dict[str, Any]) -> int:
            return _act_from_obs(state_view["enemy_obs"])

        return _act_from_obs, _red_policy

    if obs_dim != SEMANTIC_POLICY_OBS_DIM:
        raise ValueError(f"Expected 131-dim hybrid model at {ckpt_path}, got obs_dim={obs_dim}")
    net_h = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=hidden)
    net_h.load_state_dict(sd)
    net_h.eval()

    @torch.inference_mode()
    def _act_from_obs_hybrid(obs: np.ndarray) -> Tuple[int, float, float]:
        t = torch.from_numpy(np.asarray(obs[:SEMANTIC_POLICY_OBS_DIM], dtype=np.float32)).unsqueeze(0)
        logits, off_mean, _ = net_h(t)
        act_id = int(torch.argmax(logits, dim=-1).item())
        return act_id, float(off_mean[0, 0].item()), float(off_mean[0, 1].item())

    def _red_policy_hybrid(state_view: Dict[str, Any]) -> Tuple[int, float, float]:
        return _act_from_obs_hybrid(state_view["enemy_obs"])

    return _act_from_obs_hybrid, _red_policy_hybrid


def discover_v8_finalists(
    v8_root: Path,
    cand_pt_sha256: str,
    extra_finalists: Sequence[str],
) -> List[Dict[str, Any]]:
    """Auto-discover completed V8 stage finalists under `v8_root` plus explicit `--extra-finalist` entries."""
    discovered: List[Dict[str, Any]] = []
    seen_names: set[str] = set()

    def _add(name: str, ckpt_path: Path, source: str) -> None:
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Finalist checkpoint not found for {name!r}: {ckpt_path}")
        if name in seen_names:
            raise ValueError(f"Duplicate finalist name: {name!r}")
        seen_names.add(name)
        digest = sha256_file(ckpt_path)
        discovered.append(
            {
                "name": name,
                "path": str(ckpt_path.resolve()),
                "sha256": digest,
                "source": source,
                "is_champion_self": bool(digest == cand_pt_sha256),
            }
        )

    if v8_root.is_dir():
        for stage_name in FIXED_V8_STAGE_DIRS:
            d = v8_root / stage_name
            if d.is_dir() and "partial" not in d.name and (d / "summary.json").is_file() and (d / "best_model.pt").is_file():
                _add(stage_name, d / "best_model.pt", "auto_discovered")

        stage3_candidates: List[Tuple[int, Path]] = []
        for child in v8_root.iterdir():
            if not child.is_dir() or "partial" in child.name:
                continue
            m = STAGE3_DIR_RE.match(child.name)
            if m and (child / "summary.json").is_file() and (child / "best_model.pt").is_file():
                stage3_candidates.append((int(m.group(1)), child))
        stage3_candidates.sort(key=lambda pair: pair[0])
        for _, child in stage3_candidates:
            _add(child.name, child / "best_model.pt", "auto_discovered")

    for spec in extra_finalists:
        if "=" not in spec:
            raise ValueError(f"--extra-finalist must use 'name=path' format, got: {spec!r}")
        name, raw_p = spec.split("=", 1)
        name = name.strip()
        p = Path(raw_p.strip()).expanduser()
        if not name:
            raise ValueError(f"--extra-finalist name cannot be empty: {spec!r}")
        _add(name, p, "extra_finalist")

    return discovered


def discover_league_opponents(*, v9_realistic: bool = False) -> List[Dict[str, Any]]:
    """Return all existing V2-V7 (or V2-V8 when v9_realistic=True) frozen league champions with metadata & SHA-256."""
    items: List[Dict[str, Any]] = []
    specs = (*LEAGUE_SPECS, V8_LEAGUE_SPEC) if v9_realistic else LEAGUE_SPECS
    for name, kind, path in specs:
        if path.is_file():
            items.append(
                {
                    "name": name,
                    "kind": kind,
                    "path": str(path.resolve()),
                    "sha256": sha256_file(path),
                }
            )
    return items


# ---------------------------------------------------------------------------
# Regime MatchConfig Factory
# ---------------------------------------------------------------------------

def make_regime_config(regime: str, *, v9_realistic: bool = False) -> MatchConfig:
    factory = MatchConfig.v9_realistic if v9_realistic else MatchConfig.v8_realistic
    if regime == "nominal":
        return factory(domain_randomization=False, radar_comms_probability=1.0)
    if regime == "dr":
        return factory(
            domain_randomization=True, obs_noise_std=0.015, radar_comms_probability=1.0
        )
    if regime == "nocomms_0pct":
        return factory(domain_randomization=False, radar_comms_probability=0.0)
    raise ValueError(f"Unknown regime: {regime!r}")


def _cycle_v9_archetype_pair(ep_index: int) -> Tuple[str, str]:
    """Deterministically cycle all 5 TEAM_ARCHETYPES across Blue & Red (Latin-square 25-pair cover)."""
    n_arch = len(TEAM_ARCHETYPES)
    return (
        TEAM_ARCHETYPES[ep_index % n_arch],
        TEAM_ARCHETYPES[(ep_index + ep_index // n_arch) % n_arch],
    )


# ---------------------------------------------------------------------------
# Part A: .pt vs .ts.pt Parity Gate
# ---------------------------------------------------------------------------

def collect_real_parity_observations(
    raw_arena: ArenaMap25D,
    pt_adapter: SentryPolicyAdapter,
    total_samples: int,
    base_seed: int,
    *,
    v9_realistic: bool = False,
) -> Tuple[List[Tuple[str, str, np.ndarray, Dict[str, Any]]], Dict[str, int]]:
    """Collect real 131-dim observations across nominal / dr / nocomms_0pct (50% Blue / 50% Red)."""
    regimes = ("nominal", "dr", "nocomms_0pct")
    base_q = total_samples // len(regimes)
    rem = total_samples % len(regimes)
    samples: List[Tuple[str, str, np.ndarray, Dict[str, Any]]] = []
    counts_by_key: Dict[str, int] = {}

    for r_idx, regime in enumerate(regimes):
        quota = base_q + (1 if r_idx < rem else 0)
        blue_quota = (quota + 1) // 2
        red_quota = quota - blue_quota
        cfg = make_regime_config(regime, v9_realistic=v9_realistic)
        env = EpisodeIsolatedV8Env(
            arena=raw_arena, config=cfg, seed=base_seed + r_idx * 100, collect_telemetry=False
        )
        b_collected = 0
        r_collected = 0
        ep_k = 0
        try:
            while b_collected < blue_quota or r_collected < red_quota:
                preset = PRESET_TACTIC_NAMES[(ep_k + r_idx) % len(PRESET_TACTIC_NAMES)]
                style = OPPONENT_STYLES[(ep_k * 2 + r_idx) % len(OPPONENT_STYLES)]
                if v9_realistic:
                    b_arch, r_arch = _cycle_v9_archetype_pair(ep_k + r_idx)
                    env.config.npc_archetype_blue = b_arch
                    env.config.npc_archetype_red = r_arch
                env._custom_semantic_queues["blue"] = None
                env._custom_semantic_queues["red"] = None
                env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
                env.set_semantic_queue("red", build_preset_queue(preset, team="red"))
                obs, _ = env.reset(
                    seed=base_seed + r_idx * 100 + ep_k,
                    opponent_policy=make_opponent(style),
                )
                step_i = 0
                while b_collected < blue_quota or r_collected < red_quota:
                    if step_i % 5 == 0:
                        ctx_blue = {
                            "ally_he_xy": (env.robots["blue_hero_engineer"].x, env.robots["blue_hero_engineer"].y),
                            "enemy_he_xy": (env.robots["red_hero_engineer"].x, env.robots["red_hero_engineer"].y),
                            "ally_std_xy": (env.robots["blue_standard"].x, env.robots["blue_standard"].y),
                        }
                        if b_collected < blue_quota:
                            samples.append((regime, "blue", obs.copy(), ctx_blue))
                            b_collected += 1
                        if r_collected < red_quota:
                            red_obs = env.get_enemy_observation()
                            ctx_red = {
                                "ally_he_xy": (env.robots["red_hero_engineer"].x, env.robots["red_hero_engineer"].y),
                                "enemy_he_xy": (env.robots["blue_hero_engineer"].x, env.robots["blue_hero_engineer"].y),
                                "ally_std_xy": (env.robots["red_standard"].x, env.robots["red_standard"].y),
                            }
                            samples.append((regime, "red", red_obs.copy(), ctx_red))
                            r_collected += 1
                    act_id, (dx_n, dy_n) = pt_adapter.predict_action_and_offset(obs)
                    obs, _, term, trunc, _ = env.step((act_id, dx_n, dy_n))
                    step_i += 1
                    if term or trunc:
                        break
                ep_k += 1
        finally:
            del env
        counts_by_key[f"{regime}_blue"] = b_collected
        counts_by_key[f"{regime}_red"] = r_collected
    gc.collect()
    return samples, counts_by_key


def _run_parity_trajectory_episode(
    raw_arena: ArenaMap25D,
    regime: str,
    seed: int,
    adapter: SentryPolicyAdapter,
    *,
    v9_realistic: bool = False,
    arch_idx: int = 0,
) -> Dict[str, Any]:
    cfg = make_regime_config(regime, v9_realistic=v9_realistic)
    if v9_realistic:
        cfg.npc_archetype_blue, cfg.npc_archetype_red = _cycle_v9_archetype_pair(arch_idx)
    env = EpisodeIsolatedV8Env(arena=raw_arena, config=cfg, seed=seed, collect_telemetry=False)
    try:
        env._custom_semantic_queues["blue"] = None
        env._custom_semantic_queues["red"] = None
        env.set_semantic_queue("blue", build_preset_queue("central_control", team="blue"))
        obs, _ = env.reset(seed=seed, opponent_policy=make_opponent("aggressive_miner_escort"))
        steps = 0
        while True:
            act_id, (dx_n, dy_n) = adapter.predict_action_and_offset(obs)
            obs, _, term, trunc, _ = env.step((act_id, dx_n, dy_n))
            steps += 1
            if term or trunc:
                break
        outcome, win_tier = _decide_outcome(env)
        return {
            "outcome": int(outcome),
            "win_tier": win_tier,
            "steps": steps,
            "match_time_s": float(env.match_time_s),
            "blue_control_score": float(env.blue_control_score),
            "red_control_score": float(env.red_control_score),
            "blue_base_hp": float(env.blue_base_hp),
            "red_base_hp": float(env.red_base_hp),
            "blue_gold": float(env.team_gold["blue"]),
            "red_gold": float(env.team_gold["red"]),
            "restricted_zone_violations": int(env.restricted_zone_violations),
        }
    finally:
        del env


def run_part_a_parity_gate(
    raw_arena: ArenaMap25D,
    pt_path: Path,
    ts_path: Path,
    parity_samples: int,
    base_seed: int,
    *,
    v9_realistic: bool = False,
) -> Tuple[Dict[str, Any], List[Tuple[str, str, np.ndarray, Dict[str, Any]]]]:
    """Execute Part A: semantic schema check, numerical/adapter parity, and 3-regime trajectory parity."""
    pt_model, pt_meta = load_raw_hybrid_pt(pt_path)
    ts_model = torch.jit.load(str(ts_path), map_location="cpu")
    ts_model.eval()

    pt_adapter_blue = SentryPolicyAdapter(pt_path, team="blue", arena=raw_arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)
    ts_adapter_blue = SentryPolicyAdapter(ts_path, team="blue", arena=raw_arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)
    pt_adapter_red = SentryPolicyAdapter(pt_path, team="red", arena=raw_arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)
    ts_adapter_red = SentryPolicyAdapter(ts_path, team="red", arena=raw_arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)

    if pt_adapter_blue.is_torchscript or not pt_adapter_blue.is_hybrid:
        raise RuntimeError(f"Expected PyTorch hybrid model for --pt ({pt_path})")
    if not ts_adapter_blue.is_torchscript or not ts_adapter_blue.is_hybrid:
        raise RuntimeError(f"Expected TorchScript hybrid model for --ts ({ts_path})")

    samples, sample_counts = collect_real_parity_observations(
        raw_arena,
        pt_adapter_blue,
        total_samples=parity_samples,
        base_seed=base_seed,
        v9_realistic=v9_realistic,
    )

    raw_max_logits = 0.0
    raw_max_offset = 0.0
    raw_argmax_mismatches = 0

    adapter_max_offset = 0.0
    adapter_action_mismatches = 0
    adapter_infer_mismatches = 0
    adapter_goal_max_diff = 0.0

    with torch.inference_mode():
        for _, side, obs, ctx in samples:
            t = torch.from_numpy(obs).unsqueeze(0)
            logits_pt, off_pt, _ = pt_model(t)
            out_ts = ts_model(t)
            logits_ts = out_ts[:, :NUM_ACTIONS]
            off_ts = out_ts[:, NUM_ACTIONS : NUM_ACTIONS + 2]

            d_logits = float((logits_pt - logits_ts).abs().max().item())
            d_off = float((off_pt - off_ts).abs().max().item())
            raw_max_logits = max(raw_max_logits, d_logits)
            raw_max_offset = max(raw_max_offset, d_off)
            if int(torch.argmax(logits_pt, dim=-1).item()) != int(torch.argmax(logits_ts, dim=-1).item()):
                raw_argmax_mismatches += 1

            a_pt = pt_adapter_blue if side == "blue" else pt_adapter_red
            a_ts = ts_adapter_blue if side == "blue" else ts_adapter_red
            act_pt, (dx_pt, dy_pt) = a_pt.predict_action_and_offset(obs)
            act_ts, (dx_ts, dy_ts) = a_ts.predict_action_and_offset(obs)
            adapter_max_offset = max(adapter_max_offset, abs(dx_pt - dx_ts), abs(dy_pt - dy_ts))
            if act_pt != act_ts:
                adapter_action_mismatches += 1

            cmd_pt = a_pt.infer(obs, context=ctx)
            cmd_ts = a_ts.infer(obs, context=ctx)
            if (
                cmd_pt["action_id"] != cmd_ts["action_id"]
                or cmd_pt["posture"] != cmd_ts["posture"]
                or cmd_pt["safety_shield_applied"] != cmd_ts["safety_shield_applied"]
            ):
                adapter_infer_mismatches += 1
            elif cmd_pt["goal_xy_m"] is not None and cmd_ts["goal_xy_m"] is not None:
                gd = max(
                    abs(cmd_pt["goal_xy_m"][0] - cmd_ts["goal_xy_m"][0]),
                    abs(cmd_pt["goal_xy_m"][1] - cmd_ts["goal_xy_m"][1]),
                )
                adapter_goal_max_diff = max(adapter_goal_max_diff, gd)
                if gd > PARITY_ABS_TOL:
                    adapter_infer_mismatches += 1
            elif cmd_pt["goal_xy_m"] != cmd_ts["goal_xy_m"]:
                adapter_infer_mismatches += 1

    # 3 full isolated trajectory parity episodes
    traj_results: List[Dict[str, Any]] = []
    all_traj_exact = True
    for idx, regime in enumerate(("nominal", "dr", "nocomms_0pct")):
        traj_seed = base_seed + 10_000 + idx
        res_pt = _run_parity_trajectory_episode(
            raw_arena, regime, traj_seed, pt_adapter_blue, v9_realistic=v9_realistic, arch_idx=idx
        )
        res_ts = _run_parity_trajectory_episode(
            raw_arena, regime, traj_seed, ts_adapter_blue, v9_realistic=v9_realistic, arch_idx=idx
        )
        checks = {
            "outcome": res_pt["outcome"] == res_ts["outcome"],
            "match_time_s": abs(res_pt["match_time_s"] - res_ts["match_time_s"]) <= TRAJ_FLOAT_TOL,
            "blue_control_score": abs(res_pt["blue_control_score"] - res_ts["blue_control_score"]) <= TRAJ_FLOAT_TOL,
            "red_control_score": abs(res_pt["red_control_score"] - res_ts["red_control_score"]) <= TRAJ_FLOAT_TOL,
            "blue_base_hp": abs(res_pt["blue_base_hp"] - res_ts["blue_base_hp"]) <= TRAJ_FLOAT_TOL,
            "red_base_hp": abs(res_pt["red_base_hp"] - res_ts["red_base_hp"]) <= TRAJ_FLOAT_TOL,
            "blue_gold": abs(res_pt["blue_gold"] - res_ts["blue_gold"]) <= TRAJ_FLOAT_TOL,
            "red_gold": abs(res_pt["red_gold"] - res_ts["red_gold"]) <= TRAJ_FLOAT_TOL,
            "restricted_zone_violations": res_pt["restricted_zone_violations"] == res_ts["restricted_zone_violations"],
        }
        exact_match = all(checks.values())
        all_traj_exact = all_traj_exact and exact_match
        traj_results.append(
            {
                "regime": regime,
                "seed": traj_seed,
                "exact_match": exact_match,
                "field_checks": checks,
                "pt": res_pt,
                "ts": res_ts,
            }
        )

    raw_passed = (
        raw_max_logits <= PARITY_ABS_TOL
        and raw_max_offset <= PARITY_ABS_TOL
        and raw_argmax_mismatches == 0
    )
    adapter_passed = (
        adapter_max_offset <= PARITY_ABS_TOL
        and adapter_action_mismatches == 0
        and adapter_infer_mismatches == 0
    )
    overall_passed = bool(raw_passed and adapter_passed and all_traj_exact)

    report = {
        "passed": overall_passed,
        "tolerance": PARITY_ABS_TOL,
        "pt_checkpoint_meta": pt_meta,
        "sample_count": len(samples),
        "sample_counts_by_regime_side": sample_counts,
        "raw_pt_vs_ts": {
            "passed": raw_passed,
            "max_abs_diff_logits": raw_max_logits,
            "max_abs_diff_offset": raw_max_offset,
            "argmax_action_mismatches": raw_argmax_mismatches,
        },
        "adapter_pt_vs_ts": {
            "passed": adapter_passed,
            "max_abs_diff_offset": adapter_max_offset,
            "argmax_action_mismatches": adapter_action_mismatches,
            "infer_command_mismatches": adapter_infer_mismatches,
            "infer_goal_max_abs_diff_m": adapter_goal_max_diff,
        },
        "trajectory_parity": {
            "passed": all_traj_exact,
            "episodes": traj_results,
        },
    }

    del pt_model, ts_model, pt_adapter_blue, ts_adapter_blue, pt_adapter_red, ts_adapter_red
    gc.collect()
    return report, samples


# ---------------------------------------------------------------------------
# Part B: Side-Swapped Blue & Red Episode Runner and Group Execution
# ---------------------------------------------------------------------------

def run_single_episode(
    env: EpisodeIsolatedV8Env,
    cand_adapter: SentryPolicyAdapter,
    *,
    group: str,
    regime: str,
    side: str,
    opponent_name: str,
    opponent_kind: str,  # "scripted" | "99" | "hybrid"
    opp_blue_fn: Callable[..., Any],
    opp_red_policy: Callable[[Dict[str, Any]], Any],
    preset: Optional[str],
    live_inject: bool,
    ep_seed: int,
    rep_idx: int,
    is_champion_self: bool = False,
    v9_realistic: bool = False,
    npc_archetype_pair: Optional[Tuple[str, str]] = None,
) -> Dict[str, Any]:
    """Run one fully isolated episode with candidate playing either `blue` or `red`."""
    ep_rng = np.random.default_rng(ep_seed + 157)
    cand_team = side
    opp_team = "red" if side == "blue" else "blue"

    if v9_realistic and npc_archetype_pair is not None:
        env.config.npc_archetype_blue = npc_archetype_pair[0]
        env.config.npc_archetype_red = npc_archetype_pair[1]

    # Reset both custom semantic queue slots explicitly to avoid cross-episode leakage.
    env._custom_semantic_queues["blue"] = None
    env._custom_semantic_queues["red"] = None

    if preset is None:
        env.set_semantic_queue(cand_team, build_randomized_queue(cand_team, ep_rng))
    else:
        env.set_semantic_queue(cand_team, build_preset_queue(preset, team=cand_team))

    # Set opponent's semantic queue to matching preset whenever opponent is a 131-dim neural hybrid.
    if opponent_kind == "hybrid":
        if preset is not None:
            env.set_semantic_queue(opp_team, build_preset_queue(preset, team=opp_team))
        else:
            env.set_semantic_queue(opp_team, build_randomized_queue(opp_team, ep_rng))

    if side == "blue":
        red_policy = opp_red_policy
    else:
        def red_cand_policy(state_view: Dict[str, Any]) -> Tuple[int, float, float]:
            act_id, (dx_n, dy_n) = cand_adapter.predict_action_and_offset(state_view["enemy_obs"])
            return act_id, dx_n, dy_n

        red_policy = red_cand_policy

    obs, _ = env.reset(seed=ep_seed, opponent_policy=red_policy)

    allow_inj = bool(live_inject and env.team_has_radar_comms.get(cand_team, True))
    next_inj_t = float(ep_rng.uniform(14.0, 30.0)) if allow_inj else 9999.0
    inj_seq = 0
    injections_applied = 0

    steps = 0
    aligned_steps = 0
    jitters: List[float] = []
    prev_red_off: Tuple[float, float] = (0.0, 0.0)

    while True:
        if allow_inj and env.match_time_s >= next_inj_t:
            inj_seq += 1
            if inject_random_preemption_for_team(env, cand_team, ep_rng, inj_seq):
                injections_applied += 1
                if side == "blue":
                    obs = env._build_observation()
            next_inj_t = env.match_time_s + float(ep_rng.uniform(22.0, 40.0))

        if side == "blue":
            act_id, (dx_n, dy_n) = cand_adapter.predict_action_and_offset(obs)
            obs, _, term, trunc, info = env.step((act_id, dx_n, dy_n))
            steps += 1
            aligned_steps += int(bool(info.get("semantic_aligned")))
            jitters.append(float(info.get("offset_jitter", 0.0)))
        else:
            # Capture Red's active semantic context BEFORE env.step() advances the queue.
            pre_red_ctx = env.current_semantic_context.get("red")
            if opponent_kind == "scripted":
                blue_action = opp_blue_fn(env, obs)
            else:
                blue_action = opp_blue_fn(obs)
            obs, _, term, trunc, _ = env.step(blue_action)
            steps += 1
            red_act_id = int(env._last_opp_action)
            red_off = tuple(getattr(env, "_last_opp_offset", (0.0, 0.0)))
            if env._semantic_alignment_reward(red_act_id, pre_red_ctx) > 0.0:
                aligned_steps += 1
            jit = math.hypot(red_off[0] - prev_red_off[0], red_off[1] - prev_red_off[1])
            prev_red_off = (float(red_off[0]), float(red_off[1]))
            jitters.append(float(jit))

        if term or trunc:
            break

    blue_outcome, win_tier = _decide_outcome(env)
    cand_outcome = blue_outcome if side == "blue" else -blue_outcome
    cand_ctrl_diff = (
        (env.blue_control_score - env.red_control_score)
        if side == "blue"
        else (env.red_control_score - env.blue_control_score)
    )
    cand_mining_diff = (
        (env.blue_mining_score - env.red_mining_score)
        if side == "blue"
        else (env.red_mining_score - env.blue_mining_score)
    )
    cand_cmd_acc = aligned_steps / float(max(1, steps))
    cand_offset_jitter = float(np.mean(jitters)) if jitters else 0.0

    telemetry = env.extract_v8_telemetry()

    rec: Dict[str, Any] = {
        "group": group,
        "regime": regime,
        "seed": int(ep_seed),
        "rep": int(rep_idx),
        "side": side,
        "opponent": opponent_name,
        "opponent_kind": opponent_kind,
        "is_champion_self": bool(is_champion_self),
        "preset": preset if preset is not None else "random_preempt",
        "live_inject": bool(live_inject),
        "injections_applied": int(injections_applied),
        "blue_outcome": int(blue_outcome),
        "cand_outcome": int(cand_outcome),
        "cand_won": bool(cand_outcome == 1),
        "cand_draw": bool(cand_outcome == 0),
        "win_tier": win_tier,
        "steps": int(steps),
        "match_time_s": round(float(env.match_time_s), 3),
        "red_sentry_can_cross_steps": bool(env.red_sentry_can_cross_steps),
        "blue_has_radar_comms": bool(env.team_has_radar_comms["blue"]),
        "red_has_radar_comms": bool(env.team_has_radar_comms["red"]),
        "cand_cmd_acc": round(cand_cmd_acc, 6),
        "cand_offset_jitter": round(cand_offset_jitter, 6),
        "cand_ctrl_diff": round(float(cand_ctrl_diff), 3),
        "cand_mining_diff": round(float(cand_mining_diff), 3),
        "cand_score_diff": round(float(cand_ctrl_diff + cand_mining_diff), 3),
        "blue_control_score": round(float(env.blue_control_score), 3),
        "red_control_score": round(float(env.red_control_score), 3),
        "blue_mining_score": round(float(env.blue_mining_score), 3),
        "red_mining_score": round(float(env.red_mining_score), 3),
        "blue_base_hp": round(float(env.blue_base_hp), 2),
        "red_base_hp": round(float(env.red_base_hp), 2),
        "blue_sentry_alive": bool(env.robots["blue_sentry"].alive),
        "red_sentry_alive": bool(env.robots["red_sentry"].alive),
        "blue_sentry_hp": round(float(env.robots["blue_sentry"].hp), 2),
        "red_sentry_hp": round(float(env.robots["red_sentry"].hp), 2),
        "restricted_zone_violations": int(env.restricted_zone_violations),
        "telemetry": telemetry,
    }
    if v9_realistic:
        rec["v9_telemetry"] = env.extract_v9_telemetry()
    return rec


def _aggregate_records(records: Sequence[Dict[str, Any]], *, v9_realistic: bool = False) -> Dict[str, Any]:
    """Compute Wilson 95% CIs across strata plus metric & V8/V9 telemetry means."""
    n = len(records)
    if n == 0:
        empty: Dict[str, Any] = {
            "episodes": 0,
            "combined": wilson_ci(0, 0),
            "blue": wilson_ci(0, 0),
            "red": wilson_ci(0, 0),
            "draws": 0,
            "losses": 0,
            "win_tiers": {},
            "by_opponent": {},
            "by_preset": {},
            "by_red_sentry_can_cross_steps": {"true": wilson_ci(0, 0), "false": wilson_ci(0, 0)},
            "means": {},
            "violations_total": 0,
            "violations_max": 0,
            "v8_telemetry": {},
        }
        if v9_realistic:
            empty["v9_telemetry"] = {}
        return empty

    wins = sum(1 for r in records if r["cand_outcome"] == 1)
    draws = sum(1 for r in records if r["cand_outcome"] == 0)
    losses = sum(1 for r in records if r["cand_outcome"] == -1)

    blue_recs = [r for r in records if r["side"] == "blue"]
    red_recs = [r for r in records if r["side"] == "red"]
    step_t = [r for r in records if r["red_sentry_can_cross_steps"]]
    step_f = [r for r in records if not r["red_sentry_can_cross_steps"]]

    by_opp_map: Dict[str, List[Dict[str, Any]]] = {}
    by_preset_map: Dict[str, List[Dict[str, Any]]] = {}
    win_tiers: Dict[str, int] = {}
    for r in records:
        by_opp_map.setdefault(r["opponent"], []).append(r)
        by_preset_map.setdefault(r["preset"], []).append(r)
        wt = r["win_tier"]
        win_tiers[wt] = win_tiers.get(wt, 0) + 1

    def _sub_summary(sub: List[Dict[str, Any]]) -> Dict[str, Any]:
        sub_b = [x for x in sub if x["side"] == "blue"]
        sub_r = [x for x in sub if x["side"] == "red"]
        return {
            "combined": wilson_ci(sum(1 for x in sub if x["cand_outcome"] == 1), len(sub)),
            "blue": wilson_ci(sum(1 for x in sub_b if x["cand_outcome"] == 1), len(sub_b)),
            "red": wilson_ci(sum(1 for x in sub_r if x["cand_outcome"] == 1), len(sub_r)),
            "draws": sum(1 for x in sub if x["cand_outcome"] == 0),
            "cmd_acc_mean": round(float(np.mean([x["cand_cmd_acc"] for x in sub])), 4),
            "offset_jitter_mean": round(float(np.mean([x["cand_offset_jitter"] for x in sub])), 4),
            "ctrl_diff_mean": round(float(np.mean([x["cand_ctrl_diff"] for x in sub])), 2),
            "violations": sum(int(x["restricted_zone_violations"]) for x in sub),
            "is_champion_self": any(bool(x.get("is_champion_self")) for x in sub),
        }

    # Candidate-perspective V8 telemetry rollups
    def _cand_tel(r: Dict[str, Any], suffix: str) -> float:
        prefix = "blue_" if r["side"] == "blue" else "red_"
        return float(r["telemetry"][prefix + suffix])

    def _opp_tel(r: Dict[str, Any], suffix: str) -> float:
        prefix = "red_" if r["side"] == "blue" else "blue_"
        return float(r["telemetry"][prefix + suffix])

    v8_tel = {
        "cand_gold_earned_mean": round(float(np.mean([_cand_tel(r, "gold_earned") for r in records])), 2),
        "opp_gold_earned_mean": round(float(np.mean([_opp_tel(r, "gold_earned") for r in records])), 2),
        "cand_gold_final_mean": round(float(np.mean([_cand_tel(r, "gold_final") for r in records])), 2),
        "cand_17mm_bought_mean": round(float(np.mean([_cand_tel(r, "17mm_bought") for r in records])), 2),
        "cand_42mm_bought_mean": round(float(np.mean([_cand_tel(r, "42mm_bought") for r in records])), 2),
        "cand_sentry_free_ammo_mean": round(float(np.mean([_cand_tel(r, "sentry_free_ammo_claimed") for r in records])), 2),
        "cand_sentry_zero_ammo_time_s_mean": round(float(np.mean([_cand_tel(r, "sentry_zero_ammo_time_s") for r in records])), 3),
        "cand_assembly_level_mean": round(float(np.mean([_cand_tel(r, "assembly_level") for r in records])), 3),
        "opp_assembly_level_mean": round(float(np.mean([_opp_tel(r, "assembly_level") for r in records])), 3),
        "enemy_outpost_destroyed_rate": round(float(np.mean([_opp_tel(r, "outpost_destroyed") for r in records])), 4),
        "own_outpost_destroyed_rate": round(float(np.mean([_cand_tel(r, "outpost_destroyed") for r in records])), 4),
        "enemy_base_armor_open_rate": round(float(np.mean([_opp_tel(r, "base_armor_open") for r in records])), 4),
        "own_base_armor_open_rate": round(float(np.mean([_cand_tel(r, "base_armor_open") for r in records])), 4),
        "cand_fortress_defend_time_s_mean": round(float(np.mean([_cand_tel(r, "fortress_defend_time_s") for r in records])), 3),
        "cand_fortress_reserve_granted_mean": round(float(np.mean([_cand_tel(r, "fortress_reserve_granted") for r in records])), 2),
        "cand_heavy_lob_enabled_rate": round(float(np.mean([_cand_tel(r, "heavy_lob_enabled") for r in records])), 4),
        "cand_heavy_lob_active_s_mean": round(float(np.mean([_cand_tel(r, "heavy_lob_active_s") for r in records])), 3),
        "cand_heavy_lob_shots_est_mean": round(float(np.mean([_cand_tel(r, "heavy_lob_shots_est") for r in records])), 3),
        "cand_heavy_lob_hits_est_mean": round(float(np.mean([_cand_tel(r, "heavy_lob_hits_est") for r in records])), 3),
        "cand_small_rune_activated_rate": round(float(np.mean([_cand_tel(r, "small_rune_activated") for r in records])), 4),
        "cand_large_rune_activations_mean": round(float(np.mean([_cand_tel(r, "large_rune_activations") for r in records])), 3),
        "cand_large_rune_buff_time_s_mean": round(float(np.mean([_cand_tel(r, "large_rune_buff_time_s") for r in records])), 3),
    }

    viols = [int(r["restricted_zone_violations"]) for r in records]
    out: Dict[str, Any] = {
        "episodes": n,
        "combined": wilson_ci(wins, n),
        "blue": wilson_ci(sum(1 for r in blue_recs if r["cand_outcome"] == 1), len(blue_recs)),
        "red": wilson_ci(sum(1 for r in red_recs if r["cand_outcome"] == 1), len(red_recs)),
        "draws": draws,
        "losses": losses,
        "win_tiers": win_tiers,
        "by_opponent": {k: _sub_summary(v) for k, v in by_opp_map.items()},
        "by_preset": {k: _sub_summary(v) for k, v in by_preset_map.items()},
        "by_red_sentry_can_cross_steps": {
            "true": wilson_ci(sum(1 for r in step_t if r["cand_outcome"] == 1), len(step_t)),
            "false": wilson_ci(sum(1 for r in step_f if r["cand_outcome"] == 1), len(step_f)),
        },
        "means": {
            "cand_cmd_acc": round(float(np.mean([r["cand_cmd_acc"] for r in records])), 4),
            "cand_offset_jitter": round(float(np.mean([r["cand_offset_jitter"] for r in records])), 4),
            "cand_ctrl_diff": round(float(np.mean([r["cand_ctrl_diff"] for r in records])), 2),
            "cand_mining_diff": round(float(np.mean([r["cand_mining_diff"] for r in records])), 2),
            "cand_score_diff": round(float(np.mean([r["cand_score_diff"] for r in records])), 2),
            "match_time_s": round(float(np.mean([r["match_time_s"] for r in records])), 2),
        },
        "violations_total": int(sum(viols)),
        "violations_max": int(max(viols)),
        "v8_telemetry": v8_tel,
    }
    if v9_realistic:
        v9_recs = [r for r in records if "v9_telemetry" in r]
        if v9_recs:
            def _cand_v9(r: Dict[str, Any], suffix: str) -> Any:
                prefix = "blue_" if r["side"] == "blue" else "red_"
                return r["v9_telemetry"][prefix + suffix]

            def _opp_v9(r: Dict[str, Any], suffix: str) -> Any:
                prefix = "red_" if r["side"] == "blue" else "blue_"
                return r["v9_telemetry"][prefix + suffix]

            cand_arch_map: Dict[str, List[Dict[str, Any]]] = {}
            opp_arch_map: Dict[str, List[Dict[str, Any]]] = {}
            for r in v9_recs:
                cand_arch_map.setdefault(str(_cand_v9(r, "npc_archetype")), []).append(r)
                opp_arch_map.setdefault(str(_opp_v9(r, "npc_archetype")), []).append(r)

            out["v9_telemetry"] = {
                "total_respawns_mean": round(float(np.mean([r["v9_telemetry"]["total_respawns"] for r in v9_recs])), 3),
                "cand_respawns_mean": round(float(np.mean([float(_cand_v9(r, "respawns")) for r in v9_recs])), 3),
                "opp_respawns_mean": round(float(np.mean([float(_opp_v9(r, "respawns")) for r in v9_recs])), 3),
                "cand_dart_hits_taken_mean": round(float(np.mean([float(_cand_v9(r, "dart_hits_taken")) for r in v9_recs])), 3),
                "cand_dart_hits_dealt_mean": round(float(np.mean([float(_cand_v9(r, "dart_hits_dealt")) for r in v9_recs])), 3),
                "cand_dart_blinded_s_mean": round(float(np.mean([float(_cand_v9(r, "dart_blinded_s")) for r in v9_recs])), 3),
                "opp_dart_blinded_s_mean": round(float(np.mean([float(_opp_v9(r, "dart_blinded_s")) for r in v9_recs])), 3),
                "cand_npc_archetype_counts": {k: len(v) for k, v in sorted(cand_arch_map.items())},
                "opp_npc_archetype_counts": {k: len(v) for k, v in sorted(opp_arch_map.items())},
                "by_cand_npc_archetype": {
                    k: wilson_ci(sum(1 for x in v if x["cand_outcome"] == 1), len(v))
                    for k, v in sorted(cand_arch_map.items())
                },
                "by_opp_npc_archetype": {
                    k: wilson_ci(sum(1 for x in v if x["cand_outcome"] == 1), len(v))
                    for k, v in sorted(opp_arch_map.items())
                },
            }
        else:
            out["v9_telemetry"] = {}
    return out


def run_evaluation_group(
    *,
    group_name: str,
    regime: str,
    opponents: Sequence[Dict[str, Any]],
    presets: Sequence[Optional[str]],
    reps: int,
    live_inject: bool,
    group_seed_base: int,
    raw_arena: ArenaMap25D,
    cand_adapter: SentryPolicyAdapter,
    jsonl_path: Path,
    v9_realistic: bool = False,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Run one evaluation group, stream JSONL records with fsync, and clean up RAM afterwards."""
    cfg = make_regime_config(regime, v9_realistic=v9_realistic)
    env = EpisodeIsolatedV8Env(arena=raw_arena, config=cfg, seed=group_seed_base, collect_telemetry=True)
    records: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        with jsonl_path.open("x", encoding="utf-8", buffering=1) as jf:
            ep_local_blue = 0
            ep_local_red = 0
            ep_arch_idx = 0
            for opp in opponents:
                opp_name = str(opp["name"])
                opp_kind = str(opp["kind"])
                is_self = bool(opp.get("is_champion_self", False))

                if opp_kind == "scripted":
                    opp_blue_fn: Callable[..., Any] = BlueScriptedAdapter(opp_name)
                    opp_red_policy: Callable[[Dict[str, Any]], Any] = make_opponent(opp_name)
                else:
                    opp_blue_fn, opp_red_policy = load_neural_opponent_runner(opp_kind, Path(opp["path"]))

                try:
                    for preset in presets:
                        for side in ("blue", "red"):
                            for rep_i in range(reps):
                                if side == "blue":
                                    ep_seed = group_seed_base + ep_local_blue
                                    ep_local_blue += 1
                                else:
                                    ep_seed = group_seed_base + 50_000 + ep_local_red
                                    ep_local_red += 1

                                arch_pair = _cycle_v9_archetype_pair(ep_arch_idx) if v9_realistic else None
                                ep_arch_idx += 1

                                rec = run_single_episode(
                                    env,
                                    cand_adapter,
                                    group=group_name,
                                    regime=regime,
                                    side=side,
                                    opponent_name=opp_name,
                                    opponent_kind=opp_kind,
                                    opp_blue_fn=opp_blue_fn,
                                    opp_red_policy=opp_red_policy,
                                    preset=preset,
                                    live_inject=live_inject,
                                    ep_seed=ep_seed,
                                    rep_idx=rep_i,
                                    is_champion_self=is_self,
                                    v9_realistic=v9_realistic,
                                    npc_archetype_pair=arch_pair,
                                )
                                jf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                jf.flush()
                                os.fsync(jf.fileno())
                                records.append(rec)
                finally:
                    del opp_blue_fn, opp_red_policy
    finally:
        del env
        gc.collect()

    elapsed_s = round(time.perf_counter() - t0, 2)
    agg = _aggregate_records(records, v9_realistic=v9_realistic)
    agg["group"] = group_name
    agg["regime"] = regime
    agg["seed_block_start"] = int(group_seed_base)
    agg["elapsed_s"] = elapsed_s

    # For stage finalist groups, split peer-only (excluding is_champion_self) vs self-mirror.
    if group_name.startswith("v8_finalists"):
        peer_recs = [r for r in records if not r.get("is_champion_self", False)]
        self_recs = [r for r in records if r.get("is_champion_self", False)]
        agg["peers_only"] = _aggregate_records(peer_recs, v9_realistic=v9_realistic)
        agg["self_mirror"] = _aggregate_records(self_recs, v9_realistic=v9_realistic)

    return records, agg


# ---------------------------------------------------------------------------
# Part C: Single-Threaded CPU Latency Benchmark
# ---------------------------------------------------------------------------

def _latency_stats(times_ms: Sequence[float]) -> Dict[str, float]:
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50.0)), 4),
        "p90_ms": round(float(np.percentile(arr, 90.0)), 4),
        "p95_ms": round(float(np.percentile(arr, 95.0)), 4),
        "p99_ms": round(float(np.percentile(arr, 99.0)), 4),
        "p99_9_ms": round(float(np.percentile(arr, 99.9)), 4),
        "max_ms": round(float(arr.max()), 4),
        "mean_ms": round(float(arr.mean()), 4),
        "std_ms": round(float(arr.std()), 4),
    }


def benchmark_single_thread_latency(
    adapter: SentryPolicyAdapter,
    real_samples: Sequence[Tuple[str, str, np.ndarray, Dict[str, Any]]],
    iters: int,
    warmup_iters: int = 50,
) -> Dict[str, Any]:
    """Benchmark single-threaded CPU latency on real 131-dim observations matching adapter.team."""
    if not real_samples:
        raise RuntimeError("No real observations available for latency benchmark.")
    team_samples = [s for s in real_samples if s[1] == adapter.team]
    use_samples = team_samples if team_samples else list(real_samples)
    obs_pool = [s[2] for s in use_samples]
    ctx_pool = [s[3] for s in use_samples]
    pool_n = len(obs_pool)

    # Warmup
    for i in range(warmup_iters):
        idx = i % pool_n
        adapter.predict_action_and_offset(obs_pool[idx])
        adapter.infer(obs_pool[idx], context=ctx_pool[idx])

    pred_ms: List[float] = []
    for i in range(iters):
        obs = obs_pool[i % pool_n]
        t0 = time.perf_counter()
        adapter.predict_action_and_offset(obs)
        pred_ms.append((time.perf_counter() - t0) * 1000.0)

    infer_ms: List[float] = []
    for i in range(iters):
        idx = i % pool_n
        t0 = time.perf_counter()
        adapter.infer(obs_pool[idx], context=ctx_pool[idx])
        infer_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "artifact_path": str(adapter.model_path.resolve()),
        "artifact_is_torchscript": bool(adapter.is_torchscript),
        "torch_num_threads": int(torch.get_num_threads()),
        "iters": int(iters),
        "warmup_iters": int(warmup_iters),
        "real_obs_pool_size": int(pool_n),
        "predict_action_and_offset": _latency_stats(pred_ms),
        "infer": _latency_stats(infer_ms),
    }


# ---------------------------------------------------------------------------
# Integrity Manifest & SHA-256 Verification
# ---------------------------------------------------------------------------

def collect_tracked_files(
    pt_path: Path,
    ts_path: Path,
    league_opps: Sequence[Dict[str, Any]],
    v8_finalists: Sequence[Dict[str, Any]],
    *,
    v9_realistic: bool = False,
) -> Dict[str, Dict[str, Path]]:
    """Collect categorized file paths for pre- and post-run SHA-256 integrity checks."""
    candidates: Dict[str, Path] = {
        "candidate_pt": pt_path.resolve(),
        "candidate_ts": ts_path.resolve(),
    }
    league: Dict[str, Path] = {item["name"]: Path(item["path"]).resolve() for item in league_opps}
    finalists: Dict[str, Path] = {item["name"]: Path(item["path"]).resolve() for item in v8_finalists}

    source_paths: List[Path] = sorted((ROOT / "src/rmuc2027_sim").rglob("*.py"))
    extra_scripts: List[Path] = [
        Path(__file__).resolve(),
        ROOT / "scripts/train_v6_semantic.py",
        ROOT / "scripts/train_v7_semantic.py",
        ROOT / "scripts/train_v8_marathon.py",
    ]
    if v9_realistic:
        extra_scripts.append(ROOT / "scripts/train_v9_marathon.py")
    for sp in extra_scripts:
        if sp.is_file():
            source_paths.append(sp.resolve())
    sources: Dict[str, Path] = {}
    for p in source_paths:
        try:
            key = str(p.relative_to(ROOT))
        except ValueError:
            key = str(p)
        sources[key] = p

    asset_candidates = (
        ROOT / "assets/rmuc2027/arena_25d_v1.npz",
        ROOT / "assets/rmuc2027/arena_25d_v1.json",
        ROOT / "assets/rmuc2027/rules_profile.json",
        ROOT / "assets/rmuc2027/field.summary.json",
    )
    cad_assets: Dict[str, Path] = {
        str(p.relative_to(ROOT)): p.resolve() for p in asset_candidates if p.is_file()
    }
    return {
        "candidate_models": candidates,
        "league_models": league,
        "v8_finalist_models": finalists,
        "source_files": sources,
        "cad_assets": cad_assets,
    }


def hash_tracked_files(tracked: Dict[str, Dict[str, Path]]) -> Dict[str, Dict[str, str]]:
    return {
        cat: {name: sha256_file(path) for name, path in mapping.items()}
        for cat, mapping in tracked.items()
    }


def verify_post_run_hashes(
    pre_hashes: Dict[str, Dict[str, str]],
    tracked: Dict[str, Dict[str, Path]],
) -> Dict[str, Any]:
    post_hashes = hash_tracked_files(tracked)
    changed: List[Dict[str, str]] = []
    for cat, pre_map in pre_hashes.items():
        post_map = post_hashes.get(cat, {})
        for name, old_sha in pre_map.items():
            new_sha = post_map.get(name)
            if new_sha != old_sha:
                changed.append(
                    {
                        "category": cat,
                        "name": name,
                        "path": str(tracked[cat][name]),
                        "pre_sha256": old_sha,
                        "post_sha256": str(new_sha),
                    }
                )
    return {
        "checked_at_utc": utc_now(),
        "all_unchanged": len(changed) == 0,
        "changed_count": len(changed),
        "changed_files": changed,
        "post_hashes": post_hashes,
    }


# ---------------------------------------------------------------------------
# Markdown Report Generator
# ---------------------------------------------------------------------------

def render_markdown_report(summary: Dict[str, Any], manifest: Dict[str, Any]) -> str:
    is_v9 = bool(summary.get("v9_realistic", False))
    ver_tag = "V9" if is_v9 else "V8"
    league_label = "League V2–V8 All" if is_v9 else "League V2–V7 All"
    parity = summary["part_a_parity"]
    overall = summary["part_b_rollups"]["overall_non_self"]
    v8_peers = summary["part_b_rollups"]["v8_peers_all"]
    v8_self = summary["part_b_rollups"]["v8_self_mirror"]
    lat = summary["part_c_latency"]
    res = summary["resources"]
    integrity = summary["integrity"]

    lines: List[str] = [
        f"# RMUC 2027 {ver_tag} Independent Acceptance Report",
        "",
        "## 1. Executive Summary & Provenance",
        "",
        f"- **Generated (UTC)**: `{summary['finished_at_utc']}` (elapsed `{summary['elapsed_s']:.1f}s`)",
        f"- **Ruleset**: `{'MatchConfig.v9_realistic (5 NPC archetypes, respawn, dart blindness)' if is_v9 else 'MatchConfig.v8_realistic'}`",
        f"- **Mode**: `{'quick' if summary['quick_mode'] else 'full'}` | **Evaluated Artifact**: `{summary['eval_artifact']}`",
        f"- **Candidate `.pt`**: `{summary['candidate']['pt_path']}` (`sha256={summary['candidate']['pt_sha256'][:16]}...`)",
        f"- **Candidate `.ts.pt`**: `{summary['candidate']['ts_path']}` (`sha256={summary['candidate']['ts_sha256'][:16]}...`)",
        f"- **Total Part B Episodes**: `{summary['episodes_total']}` (non-self: `{overall['episodes']}`, self-mirror: `{v8_self['episodes']}`)",
        f"- **Part A Parity Gate**: **{'PASS' if parity['passed'] else 'FAIL'}**",
        f"- **Restricted Zone Violations (R56/R57/R64)**: **{summary['total_violations']}**",
        f"- **Post-Run SHA-256 Integrity**: **{'UNCHANGED (PASS)' if integrity['all_unchanged'] else 'CHANGED (FAIL)'}**",
        f"- **Memory Profile (Single-Process CPU)**: Peak `VmHWM={res['peak_vm_hwm_mib']} MiB`, Peak `VmRSS={res['peak_vm_rss_mib']} MiB`, Min `MemAvailable={res['min_mem_available_gib']} GiB`",
        f"- **Git HEAD**: `{manifest.get('git_head', '')}`",
        "",
        "## 2. Part A — `.pt` vs `.ts.pt` Parity Gate",
        "",
        f"- **Semantic Schema Present / Valid**: `{parity['pt_checkpoint_meta']['semantic_schema_present']}` / `{parity['pt_checkpoint_meta']['semantic_schema_valid']}`",
        f"- **Real 131-dim Observations Sampled**: `{parity['sample_count']}` (`{parity['sample_counts_by_regime_side']}`)",
        "",
        "| Check | Metric | Value | Threshold | Pass |",
        "|---|---|---:|---:|:---:|",
        f"| Raw `.pt` vs `.ts.pt` | `max_abs_diff_logits` | `{parity['raw_pt_vs_ts']['max_abs_diff_logits']:.3e}` | `<= 1e-5` | {'PASS' if parity['raw_pt_vs_ts']['max_abs_diff_logits'] <= PARITY_ABS_TOL else 'FAIL'} |",
        f"| Raw `.pt` vs `.ts.pt` | `max_abs_diff_offset` | `{parity['raw_pt_vs_ts']['max_abs_diff_offset']:.3e}` | `<= 1e-5` | {'PASS' if parity['raw_pt_vs_ts']['max_abs_diff_offset'] <= PARITY_ABS_TOL else 'FAIL'} |",
        f"| Raw `.pt` vs `.ts.pt` | `argmax_action_mismatches` | `{parity['raw_pt_vs_ts']['argmax_action_mismatches']}` | `== 0` | {'PASS' if parity['raw_pt_vs_ts']['argmax_action_mismatches'] == 0 else 'FAIL'} |",
        f"| `SentryPolicyAdapter` | `max_abs_diff_offset` | `{parity['adapter_pt_vs_ts']['max_abs_diff_offset']:.3e}` | `<= 1e-5` | {'PASS' if parity['adapter_pt_vs_ts']['max_abs_diff_offset'] <= PARITY_ABS_TOL else 'FAIL'} |",
        f"| `SentryPolicyAdapter` | `argmax_action_mismatches` | `{parity['adapter_pt_vs_ts']['argmax_action_mismatches']}` | `== 0` | {'PASS' if parity['adapter_pt_vs_ts']['argmax_action_mismatches'] == 0 else 'FAIL'} |",
        f"| `SentryPolicyAdapter` | `infer_command_mismatches` | `{parity['adapter_pt_vs_ts']['infer_command_mismatches']}` | `== 0` | {'PASS' if parity['adapter_pt_vs_ts']['infer_command_mismatches'] == 0 else 'FAIL'} |",
        "",
        "### Trajectory Parity (3 Isolated Regimes)",
        "",
        "| Regime | Seed | Outcome (pt/ts) | Match Time (s) | Ctrl Score B/R | Base HP B/R | Gold B/R | Viol | Exact Match |",
        "|---|---:|:---:|---:|---|---|---|---:|:---:|",
    ]
    for tr in parity["trajectory_parity"]["episodes"]:
        p = tr["pt"]
        t = tr["ts"]
        lines.append(
            f"| `{tr['regime']}` | `{tr['seed']}` | `{p['outcome']}/{t['outcome']}` | "
            f"`{p['match_time_s']:.2f}/{t['match_time_s']:.2f}` | "
            f"`{p['blue_control_score']:.1f}/{p['red_control_score']:.1f}` | "
            f"`{p['blue_base_hp']:.0f}/{p['red_base_hp']:.0f}` | "
            f"`{p['blue_gold']:.0f}/{p['red_gold']:.0f}` | "
            f"`{p['restricted_zone_violations']}/{t['restricted_zone_violations']}` | "
            f"**{'PASS' if tr['exact_match'] else 'FAIL'}** |"
        )

    lines.extend(
        [
            "",
            "## 3. Part B — Side-Swapped Evaluation Matrix (Wilson 95% CIs)",
            "",
            "| Group / Rollup | Eps | Combined WR (95% CI) | Blue WR (95% CI) | Red WR (95% CI) | Draws | `cmd_acc` | `jitter` | `ctrl_diff` | Viol |",
            "|---|---:|---|---|---|---:|---:|---:|---:|---:|",
        ]
    )

    def _add_row(label: str, agg: Dict[str, Any]) -> None:
        if agg.get("episodes", 0) == 0:
            return
        m = agg["means"]
        lines.append(
            f"| {label} | {agg['episodes']} | {_fmt_pct_ci(agg['combined'])} | "
            f"{_fmt_pct_ci(agg['blue'])} | {_fmt_pct_ci(agg['red'])} | {agg['draws']} | "
            f"{m['cand_cmd_acc'] * 100.0:.1f}% | {m['cand_offset_jitter']:.4f} | "
            f"{m['cand_ctrl_diff']:+.1f} | {agg['violations_total']} |"
        )

    _add_row("**Overall (non-self)**", overall)
    _add_row("Scripted All", summary["part_b_rollups"]["scripted_all"])
    _add_row(league_label, summary["part_b_rollups"]["league_all"])
    _add_row(f"{ver_tag} Stage Peers (excl. self)", v8_peers)
    if v8_self.get("episodes", 0) > 0:
        _add_row(f"{ver_tag} Champion Self-Mirror", v8_self)
    for gname, gdata in summary["part_b_groups"].items():
        if gname.startswith("v8_finalists") and "peers_only" in gdata:
            _add_row(f"`{gname}` (peers)", gdata["peers_only"])
            if gdata.get("self_mirror", {}).get("episodes", 0) > 0:
                _add_row(f"`{gname}` (self)", gdata["self_mirror"])
        else:
            _add_row(f"`{gname}`", gdata)

    lines.extend(
        [
            "",
            "### Per-Opponent Breakdown",
            "",
            "| Group | Opponent | Self? | Combined WR (95% CI) | Blue WR (95% CI) | Red WR (95% CI) | `cmd_acc` | `ctrl_diff` | Viol |",
            "|---|---|:---:|---|---|---|---:|---:|---:|",
        ]
    )
    for gname, gdata in summary["part_b_groups"].items():
        for opp_name, od in gdata.get("by_opponent", {}).items():
            lines.append(
                f"| `{gname}` | `{opp_name}` | {'YES' if od.get('is_champion_self') else 'no'} | "
                f"{_fmt_pct_ci(od['combined'])} | {_fmt_pct_ci(od['blue'])} | {_fmt_pct_ci(od['red'])} | "
                f"{od['cmd_acc_mean'] * 100.0:.1f}% | {od['ctrl_diff_mean']:+.1f} | {od['violations']} |"
            )

    lines.extend(
        [
            "",
            "### Per-Preset & `red_sentry_can_cross_steps` Stratification (Overall Non-Self)",
            "",
            "| Stratum | Combined WR (95% CI) | Blue WR (95% CI) | Red WR (95% CI) |",
            "|---|---|---|---|",
        ]
    )
    for pname, pd in overall.get("by_preset", {}).items():
        lines.append(
            f"| Preset: `{pname}` | {_fmt_pct_ci(pd['combined'])} | {_fmt_pct_ci(pd['blue'])} | {_fmt_pct_ci(pd['red'])} |"
        )
    step_s = overall.get("by_red_sentry_can_cross_steps", {})
    lines.append(f"| `red_sentry_can_cross_steps = True` | {_fmt_pct_ci(step_s.get('true', {}))} | — | — |")
    lines.append(f"| `red_sentry_can_cross_steps = False` | {_fmt_pct_ci(step_s.get('false', {}))} | — | — |")

    tel = overall.get("v8_telemetry", {})
    v9_tel = overall.get("v9_telemetry", {}) if is_v9 else {}
    if tel:
        sec4_title = (
            "## 4. V9 Economy, Combat, Fortress, Base-Lob, Rune, Respawn, Dart & NPC Telemetry (Non-Self Mean)"
            if is_v9
            else "## 4. V8 Economy, Combat, Fortress, Base-Lob & Rune Telemetry (Non-Self Mean)"
        )
        lines.extend(
            [
                "",
                sec4_title,
                "",
                "| Metric | Value |",
                "|---|---:|",
                f"| Candidate Gold Earned / Final | `{tel['cand_gold_earned_mean']:.1f}` / `{tel['cand_gold_final_mean']:.1f}` |",
                f"| Opponent Gold Earned | `{tel['opp_gold_earned_mean']:.1f}` |",
                f"| Candidate 17mm / 42mm Bought | `{tel['cand_17mm_bought_mean']:.1f}` / `{tel['cand_42mm_bought_mean']:.1f}` |",
                f"| Candidate Sentry Free Ammo Claimed | `{tel['cand_sentry_free_ammo_mean']:.1f}` |",
                f"| Candidate Sentry Zero-Ammo Time (s) | `{tel['cand_sentry_zero_ammo_time_s_mean']:.2f}s` |",
                f"| Heavy Assembly Level (Cand / Opp) | `{tel['cand_assembly_level_mean']:.2f}` / `{tel['opp_assembly_level_mean']:.2f}` |",
                f"| Outpost Destroyed Rate (Enemy / Own) | `{tel['enemy_outpost_destroyed_rate'] * 100.0:.1f}%` / `{tel['own_outpost_destroyed_rate'] * 100.0:.1f}%` |",
                f"| Base Armor Open Rate (Enemy / Own) | `{tel['enemy_base_armor_open_rate'] * 100.0:.1f}%` / `{tel['own_base_armor_open_rate'] * 100.0:.1f}%` |",
                f"| Candidate Fortress Defend Time / Reserve Ammo | `{tel['cand_fortress_defend_time_s_mean']:.2f}s` / `{tel['cand_fortress_reserve_granted_mean']:.1f}` |",
                f"| Candidate Heavy Lob Enabled / Active Time / Est Shots (Hits) | `{tel['cand_heavy_lob_enabled_rate'] * 100.0:.1f}%` / `{tel['cand_heavy_lob_active_s_mean']:.2f}s` / `{tel['cand_heavy_lob_shots_est_mean']:.2f}` (`{tel['cand_heavy_lob_hits_est_mean']:.2f}`) |",
                f"| Candidate Small Rune Rate / Large Rune Activations (Buff s) | `{tel['cand_small_rune_activated_rate'] * 100.0:.1f}%` / `{tel['cand_large_rune_activations_mean']:.2f}` (`{tel['cand_large_rune_buff_time_s_mean']:.2f}s`) |",
            ]
        )
        if v9_tel:
            lines.extend(
                [
                    f"| Total Respawns (Cand / Opp) | `{v9_tel['total_respawns_mean']:.2f}` (`{v9_tel['cand_respawns_mean']:.2f}` / `{v9_tel['opp_respawns_mean']:.2f}`) |",
                    f"| Dart Hits Taken / Dealt (Cand) | `{v9_tel['cand_dart_hits_taken_mean']:.2f}` / `{v9_tel['cand_dart_hits_dealt_mean']:.2f}` |",
                    f"| Dart Blinded Time (Cand / Opp) | `{v9_tel['cand_dart_blinded_s_mean']:.2f}s` / `{v9_tel['opp_dart_blinded_s_mean']:.2f}s` |",
                    "",
                    "### V9 Human-Operator NPC Archetype Stratification (Non-Self)",
                    "",
                    "| NPC Archetype | Ally Archetype WR (95% CI) | Enemy Archetype WR (95% CI) |",
                    "|---|---|---|",
                ]
            )
            by_cand_arch = v9_tel.get("by_cand_npc_archetype", {})
            by_opp_arch = v9_tel.get("by_opp_npc_archetype", {})
            for arch in sorted(set(by_cand_arch.keys()) | set(by_opp_arch.keys())):
                lines.append(
                    f"| `{arch}` | {_fmt_pct_ci(by_cand_arch.get(arch, {}))} | {_fmt_pct_ci(by_opp_arch.get(arch, {}))} |"
                )

    p_lat = lat["predict_action_and_offset"]
    i_lat = lat["infer"]
    lines.extend(
        [
            "",
            "## 5. Part C — Single-Threaded CPU Inference Latency",
            "",
            f"- **Artifact**: `{lat['artifact_path']}` (`torchscript={lat['artifact_is_torchscript']}`, `torch_num_threads={lat['torch_num_threads']}`, `iters={lat['iters']}`, `real_obs_pool={lat['real_obs_pool_size']}`)",
            "",
            "| Method | p50 (ms) | p90 (ms) | p95 (ms) | p99 (ms) | p99.9 (ms) | max (ms) | mean (ms) | std (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            f"| `predict_action_and_offset(obs)` | `{p_lat['p50_ms']:.4f}` | `{p_lat['p90_ms']:.4f}` | `{p_lat['p95_ms']:.4f}` | `{p_lat['p99_ms']:.4f}` | `{p_lat['p99_9_ms']:.4f}` | `{p_lat['max_ms']:.4f}` | `{p_lat['mean_ms']:.4f}` | `{p_lat['std_ms']:.4f}` |",
            f"| `infer(obs, context=...)` | `{i_lat['p50_ms']:.4f}` | `{i_lat['p90_ms']:.4f}` | `{i_lat['p95_ms']:.4f}` | `{i_lat['p99_ms']:.4f}` | `{i_lat['p99_9_ms']:.4f}` | `{i_lat['max_ms']:.4f}` | `{i_lat['mean_ms']:.4f}` | `{i_lat['std_ms']:.4f}` |",
            "",
            "## 6. Output Artifacts",
            "",
            "- `manifest.json` — pre/post SHA-256 hashes, configs, seed blocks, discovered finalists, environment provenance",
            "- `summary.json` — full structured metrics, Wilson 95% CIs, parity results, latency stats, resource peaks",
            "- `status.json` — run lifecycle status and memory telemetry",
            "- `episode_records/<group>.jsonl` — streamed per-episode records with V8 telemetry",
            "",
        ]
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI & Main Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="RMUC 2027 V8/V9 Independent Single-Process Low-RAM Acceptance Harness",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--pt",
        type=Path,
        default=None,
        help="Candidate PyTorch checkpoint (.pt) [defaults to V8 best_model.pt, or V9 best_model.pt with --v9-realistic]",
    )
    parser.add_argument(
        "--ts",
        type=Path,
        default=None,
        help="Candidate TorchScript model (.ts.pt) [defaults to V8 .ts.pt, or V9 .ts.pt with --v9-realistic]",
    )
    parser.add_argument(
        "--v8-root",
        type=Path,
        default=None,
        help="Marathon root directory for stage finalist auto-discovery [defaults to outputs/v8_realistic_main, or outputs/v9_realistic_main with --v9-realistic]",
    )
    parser.add_argument("--out", type=Path, required=True, help="Fresh output directory (refuses to overwrite existing manifest/summary)")
    parser.add_argument(
        "--v9-realistic",
        action="store_true",
        help="Evaluate under MatchConfig.v9_realistic (5 NPC archetypes cycled, respawn & dart telemetry, V8 111.03 champion in league roster)",
    )
    parser.add_argument("--eval-artifact", choices=("ts", "pt"), default="ts", help="Artifact used for Part B evaluation and Part C latency")
    parser.add_argument("--base-seed", type=int, default=1_200_000, help="Base seed for disjoint Part A and Part B seed blocks")
    parser.add_argument("--reps-scripted", type=int, default=2, help="Repetitions per (style, preset, side) in scripted groups")
    parser.add_argument("--reps-league", type=int, default=2, help="Repetitions per (league_opp, preset, side) in V2-V7 league groups")
    parser.add_argument("--reps-v8", type=int, default=2, help="Repetitions per (finalist, preset, side) in V8 finalist groups")
    parser.add_argument("--reps-random", type=int, default=4, help="Repetitions per (style, side) in random_preempt group")
    parser.add_argument("--parity-samples", type=int, default=256, help="Total real 131-dim obs samples for Part A parity gate")
    parser.add_argument("--latency-iters", type=int, default=2000, help="Timed iterations for Part C single-threaded CPU latency")
    parser.add_argument(
        "--extra-finalist",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Repeatable extra finalist checkpoint (e.g. --extra-finalist custom_r2=/path/to/best_model.pt)",
    )
    parser.add_argument("--strict-parity", action="store_true", help="Abort with non-zero exit if Part A parity gate fails")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Smoke mode: 1 rep, 2 presets, 64 parity samples, 300 latency iters, scripted_nominal + league subset + v8 subset",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    out_dir: Path = args.out.expanduser().resolve()
    if (out_dir / "manifest.json").exists() or (out_dir / "summary.json").exists():
        parser.error(f"Output directory already contains manifest.json or summary.json; use a fresh directory: {out_dir}")

    v9_realistic: bool = bool(args.v9_realistic)
    raw_pt = args.pt if args.pt is not None else (DEFAULT_V9_PT_PATH if v9_realistic else DEFAULT_PT_PATH)
    raw_ts = args.ts if args.ts is not None else (DEFAULT_V9_TS_PATH if v9_realistic else DEFAULT_TS_PATH)
    raw_root = args.v8_root if args.v8_root is not None else (DEFAULT_V9_ROOT if v9_realistic else DEFAULT_V8_ROOT)

    pt_path = raw_pt.expanduser().resolve()
    ts_path = raw_ts.expanduser().resolve()
    v8_root = raw_root.expanduser().resolve()
    if not pt_path.is_file():
        parser.error(f"--pt file not found: {pt_path}")
    if not ts_path.is_file():
        parser.error(f"--ts file not found: {ts_path}")

    for flag_name, val in (
        ("--reps-scripted", args.reps_scripted),
        ("--reps-league", args.reps_league),
        ("--reps-v8", args.reps_v8),
        ("--reps-random", args.reps_random),
        ("--parity-samples", args.parity_samples),
        ("--latency-iters", args.latency_iters),
    ):
        if val < 1:
            parser.error(f"{flag_name} must be >= 1, got {val}")

    # Load real CAD ArenaMap25D once and refuse synthetic fallback.
    raw_arena = load_default_arena()
    if not isinstance(raw_arena, ArenaMap25D):
        raise RuntimeError(f"Real CAD ArenaMap25D required; got {type(raw_arena).__name__}")

    # Effective parameters (applying --quick overrides if set)
    if args.quick:
        reps_scripted = 1
        reps_league = 1
        reps_v8 = 1
        reps_random = 1
        parity_samples = 64
        latency_iters = 300
        presets: Tuple[str, ...] = ("central_control", "rush_outpost")
    else:
        reps_scripted = int(args.reps_scripted)
        reps_league = int(args.reps_league)
        reps_v8 = int(args.reps_v8)
        reps_random = int(args.reps_random)
        parity_samples = int(args.parity_samples)
        latency_iters = int(args.latency_iters)
        presets = PRESET_TACTIC_NAMES

    cand_pt_sha = sha256_file(pt_path)
    cand_ts_sha = sha256_file(ts_path)
    league_opps_all = discover_league_opponents(v9_realistic=v9_realistic)
    v8_finalists_all = discover_v8_finalists(v8_root, cand_pt_sha, args.extra_finalist)

    if args.quick:
        # Select representative league subset (prefer v7_best + v8_best in V9 mode, v5_best + v7_best in V8 mode)
        pref_names = ("v7_best", "v8_best") if v9_realistic else ("v5_best", "v7_best")
        pref_lg = [x for x in league_opps_all if x["name"] in pref_names]
        league_opps = pref_lg if pref_lg else league_opps_all[:2]
        # Select up to 2 stage finalists (preferring non-self peers first)
        peers_first = sorted(v8_finalists_all, key=lambda x: (1 if x["is_champion_self"] else 0, x["name"]))
        v8_finalists = peers_first[:2]
    else:
        league_opps = league_opps_all
        v8_finalists = v8_finalists_all

    # Prepare fresh output directory
    out_dir.mkdir(parents=True, exist_ok=True)
    records_dir = out_dir / "episode_records"
    records_dir.mkdir(exist_ok=True)

    tracker = ResourceTracker()
    started_at_utc = utc_now()
    t_run_start = time.perf_counter()

    tracked_files = collect_tracked_files(pt_path, ts_path, league_opps, v8_finalists, v9_realistic=v9_realistic)
    pre_hashes = hash_tracked_files(tracked_files)

    manifest: Dict[str, Any] = {
        "started_at_utc": started_at_utc,
        "python": sys.version,
        "platform": platform.platform(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "torch_num_threads": int(torch.get_num_threads()),
        "env_threads": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        },
        "git_head": _safe_git_output(["rev-parse", "HEAD"]),
        "git_status": _safe_git_output(["status", "--short"]),
        "cli_args": {
            "pt": str(pt_path),
            "ts": str(ts_path),
            "v8_root": str(v8_root),
            "out": str(out_dir),
            "eval_artifact": args.eval_artifact,
            "base_seed": int(args.base_seed),
            "reps_scripted": reps_scripted,
            "reps_league": reps_league,
            "reps_v8": reps_v8,
            "reps_random": reps_random,
            "parity_samples": parity_samples,
            "latency_iters": latency_iters,
            "extra_finalist": list(args.extra_finalist),
            "strict_parity": bool(args.strict_parity),
            "quick": bool(args.quick),
            "v9_realistic": v9_realistic,
        },
        "episode_isolation": {
            "env_class": "EpisodeIsolatedV8Env",
            "arena_type": type(raw_arena).__name__,
            "caches_cleared_every_reset": [
                "arena._sentry_path_cache",
                "arena._rmuc_astar_bucket_cache",
                "_ASTAR_CACHE[id(arena)]",
                "_heavy_nav_arena._sentry_path_cache",
                "_heavy_nav_arena._rmuc_astar_bucket_cache",
                "_ASTAR_CACHE[id(_heavy_nav_arena)]",
            ],
            "read_only_graph_tables_preserved": True,
        },
        "semantic_schema_expected": semantic_schema_metadata(),
        "seed_blocks": {
            "part_a_obs_collection": int(args.base_seed),
            "part_a_trajectory_parity": int(args.base_seed + 10_000),
            **{g: int(args.base_seed + off) for g, off in GROUP_SEED_OFFSETS.items()},
        },
        "match_configs": {
            regime: asdict(make_regime_config(regime, v9_realistic=v9_realistic))
            for regime in ("nominal", "dr", "nocomms_0pct")
        },
        "v9_realistic": v9_realistic,
        "npc_archetypes_cycled": list(TEAM_ARCHETYPES) if v9_realistic else [],
        "league_opponents_selected": league_opps,
        "v8_finalists_selected": v8_finalists,
        "pre_run_sha256": pre_hashes,
        "post_run_verification": None,
    }
    write_json_atomic(out_dir / "manifest.json", manifest)

    status: Dict[str, Any] = {
        "state": "running",
        "phase": "part_a_parity",
        "started_at_utc": started_at_utc,
        "updated_at_utc": started_at_utc,
        "elapsed_s": 0.0,
        "episodes_completed": 0,
        "groups_completed": [],
        "resources": tracker.sample(),
    }
    write_json_atomic(out_dir / "status.json", status)

    try:
        # ------------------------------------------------------------------
        # Part A: Parity Gate
        # ------------------------------------------------------------------
        print(f"[Part A] Running .pt vs .ts.pt parity gate ({parity_samples} real obs + 3 trajectories)...", flush=True)
        parity_report, parity_obs_samples = run_part_a_parity_gate(
            raw_arena=raw_arena,
            pt_path=pt_path,
            ts_path=ts_path,
            parity_samples=parity_samples,
            base_seed=int(args.base_seed),
            v9_realistic=v9_realistic,
        )
        print(
            f"[Part A] passed={parity_report['passed']} "
            f"raw_logits={parity_report['raw_pt_vs_ts']['max_abs_diff_logits']:.3e} "
            f"raw_off={parity_report['raw_pt_vs_ts']['max_abs_diff_offset']:.3e} "
            f"mismatches={parity_report['raw_pt_vs_ts']['argmax_action_mismatches']} "
            f"traj_exact={parity_report['trajectory_parity']['passed']}",
            flush=True,
        )
        status.update(
            phase="part_a_done",
            part_a_passed=bool(parity_report["passed"]),
            updated_at_utc=utc_now(),
            elapsed_s=round(time.perf_counter() - t_run_start, 2),
            resources=tracker.sample(),
        )
        write_json_atomic(out_dir / "status.json", status)

        if not parity_report["passed"] and args.strict_parity:
            raise RuntimeError(
                "Part A .pt vs .ts.pt parity gate FAILED under --strict-parity: "
                + json.dumps(parity_report["raw_pt_vs_ts"])
            )

        # Load single evaluated candidate adapter (used for Part B and Part C).
        eval_model_path = ts_path if args.eval_artifact == "ts" else pt_path
        cand_adapter = SentryPolicyAdapter(
            eval_model_path, team="blue", arena=raw_arena, obs_dim=SEMANTIC_POLICY_OBS_DIM
        )

        # ------------------------------------------------------------------
        # Part B: Side-Swapped Evaluation Matrix
        # ------------------------------------------------------------------
        scripted_opps = [{"name": s, "kind": "scripted", "is_champion_self": False} for s in OPPONENT_STYLES]
        v8_opps = [
            {
                "name": f["name"],
                "kind": "hybrid",
                "path": f["path"],
                "is_champion_self": f["is_champion_self"],
            }
            for f in v8_finalists
        ]

        group_plan: List[Tuple[str, str, Sequence[Dict[str, Any]], Sequence[Optional[str]], int, bool]] = [
            ("scripted_nominal", "nominal", scripted_opps, presets, reps_scripted, False),
        ]
        if not args.quick:
            group_plan.extend(
                [
                    ("scripted_dr", "dr", scripted_opps, presets, reps_scripted, False),
                    ("scripted_nocomms", "nocomms_0pct", scripted_opps, presets, reps_scripted, False),
                    ("random_preempt", "nominal", scripted_opps, (None,), reps_random, True),
                ]
            )
        if league_opps:
            group_plan.append(("league_v2_v7_nominal", "nominal", league_opps, presets, reps_league, False))
            if not args.quick:
                group_plan.append(("league_v2_v7_nocomms", "nocomms_0pct", league_opps, presets, reps_league, False))
        if v8_opps:
            group_plan.append(("v8_finalists_nominal", "nominal", v8_opps, presets, reps_v8, False))
            if not args.quick:
                group_plan.append(("v8_finalists_nocomms", "nocomms_0pct", v8_opps, presets, reps_v8, False))

        all_records: List[Dict[str, Any]] = []
        group_summaries: Dict[str, Dict[str, Any]] = {}

        for gname, regime, opps, g_presets, g_reps, live_inj in group_plan:
            status.update(
                phase=f"part_b:{gname}",
                updated_at_utc=utc_now(),
                elapsed_s=round(time.perf_counter() - t_run_start, 2),
                resources=tracker.sample(),
            )
            write_json_atomic(out_dir / "status.json", status)
            print(
                f"[Part B] Running {gname} (regime={regime}, opps={len(opps)}, "
                f"presets={len(g_presets)}, sides=2, reps={g_reps})...",
                flush=True,
            )
            g_recs, g_agg = run_evaluation_group(
                group_name=gname,
                regime=regime,
                opponents=opps,
                presets=g_presets,
                reps=g_reps,
                live_inject=live_inj,
                group_seed_base=int(args.base_seed) + GROUP_SEED_OFFSETS[gname],
                raw_arena=raw_arena,
                cand_adapter=cand_adapter,
                jsonl_path=records_dir / f"{gname}.jsonl",
                v9_realistic=v9_realistic,
            )
            all_records.extend(g_recs)
            group_summaries[gname] = g_agg
            res_snap = tracker.sample()
            status.update(
                episodes_completed=len(all_records),
                groups_completed=list(group_summaries.keys()),
                updated_at_utc=utc_now(),
                elapsed_s=round(time.perf_counter() - t_run_start, 2),
                resources=res_snap,
            )
            write_json_atomic(out_dir / "status.json", status)
            comb_stat = g_agg["peers_only"]["combined"] if "peers_only" in g_agg else g_agg["combined"]
            print(
                f"[Part B] {gname} done: eps={g_agg['episodes']} wr={_fmt_pct_ci(comb_stat)} "
                f"viol={g_agg['violations_total']} rss={res_snap['vm_rss_mib']}MiB "
                f"hwm={res_snap['vm_hwm_mib']}MiB avail={res_snap['mem_available_gib']}GiB",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Part C: Latency Benchmark, Rollups, Integrity Check & Report
        # ------------------------------------------------------------------
        status.update(
            phase="part_c_latency",
            updated_at_utc=utc_now(),
            elapsed_s=round(time.perf_counter() - t_run_start, 2),
            resources=tracker.sample(),
        )
        write_json_atomic(out_dir / "status.json", status)
        print(f"[Part C] Benchmarking single-threaded CPU latency ({latency_iters} iters)...", flush=True)
        latency_report = benchmark_single_thread_latency(
            cand_adapter, parity_obs_samples, iters=latency_iters
        )

        # Free parity observation pool before finalizing
        del parity_obs_samples
        gc.collect()

        non_self_records = [r for r in all_records if not r.get("is_champion_self", False)]
        scripted_records = [r for r in non_self_records if r["group"] in ("scripted_nominal", "scripted_dr", "scripted_nocomms")]
        league_records = [r for r in non_self_records if r["group"].startswith("league_v2_v7")]
        v8_peer_records = [r for r in non_self_records if r["group"].startswith("v8_finalists")]
        v8_self_records = [r for r in all_records if r.get("is_champion_self", False)]

        rollups = {
            "overall_non_self": _aggregate_records(non_self_records, v9_realistic=v9_realistic),
            "scripted_all": _aggregate_records(scripted_records, v9_realistic=v9_realistic),
            "league_all": _aggregate_records(league_records, v9_realistic=v9_realistic),
            "v8_peers_all": _aggregate_records(v8_peer_records, v9_realistic=v9_realistic),
            "v8_self_mirror": _aggregate_records(v8_self_records, v9_realistic=v9_realistic),
        }

        # Post-run SHA-256 verification
        post_verif = verify_post_run_hashes(pre_hashes, tracked_files)
        manifest["post_run_verification"] = post_verif
        write_json_atomic(out_dir / "manifest.json", manifest)

        finished_at_utc = utc_now()
        elapsed_total = round(time.perf_counter() - t_run_start, 2)
        final_res = tracker.sample()
        report_filename = "V9_INDEPENDENT_ACCEPTANCE_REPORT.md" if v9_realistic else "V8_INDEPENDENT_ACCEPTANCE_REPORT.md"

        summary: Dict[str, Any] = {
            "started_at_utc": started_at_utc,
            "finished_at_utc": finished_at_utc,
            "elapsed_s": elapsed_total,
            "v9_realistic": v9_realistic,
            "quick_mode": bool(args.quick),
            "eval_artifact": args.eval_artifact,
            "candidate": {
                "pt_path": str(pt_path),
                "pt_sha256": cand_pt_sha,
                "ts_path": str(ts_path),
                "ts_sha256": cand_ts_sha,
                "evaluated_path": str(eval_model_path),
            },
            "episodes_total": len(all_records),
            "total_violations": sum(int(r["restricted_zone_violations"]) for r in all_records),
            "v8_finalists_discovered": v8_finalists,
            "part_a_parity": parity_report,
            "part_b_rollups": rollups,
            "part_b_groups": group_summaries,
            "part_c_latency": latency_report,
            "resources": final_res,
            "integrity": {
                "all_unchanged": post_verif["all_unchanged"],
                "changed_count": post_verif["changed_count"],
                "changed_files": post_verif["changed_files"],
            },
            "provenance": {
                "manifest": "manifest.json",
                "status": "status.json",
                "episode_records_dir": "episode_records/",
                "report": report_filename,
            },
        }
        write_json_atomic(out_dir / "summary.json", summary)

        md_report = render_markdown_report(summary, manifest)
        (out_dir / report_filename).write_text(md_report, encoding="utf-8")

        if not post_verif["all_unchanged"]:
            raise RuntimeError(
                f"Post-run SHA-256 integrity check failed: {post_verif['changed_count']} file(s) changed during evaluation"
            )

        status.update(
            state="complete",
            phase="done",
            finished_at_utc=finished_at_utc,
            updated_at_utc=finished_at_utc,
            elapsed_s=elapsed_total,
            episodes_completed=len(all_records),
            groups_completed=list(group_summaries.keys()),
            total_violations=summary["total_violations"],
            part_a_passed=parity_report["passed"],
            integrity_all_unchanged=True,
            resources=final_res,
        )
        write_json_atomic(out_dir / "status.json", status)
        print(
            f"[DONE] {len(all_records)} episodes complete in {elapsed_total:.1f}s | "
            f"parity={parity_report['passed']} viol={summary['total_violations']} "
            f"peak_hwm={final_res['peak_vm_hwm_mib']}MiB -> {out_dir / report_filename}",
            flush=True,
        )
    except BaseException as exc:
        status.update(
            state="failed",
            error=f"{type(exc).__name__}: {exc}",
            failed_at_utc=utc_now(),
            updated_at_utc=utc_now(),
            elapsed_s=round(time.perf_counter() - t_run_start, 2),
            resources=tracker.sample(),
        )
        write_json_atomic(out_dir / "status.json", status)
        raise


if __name__ == "__main__":
    main()
