"""V12 CPU-Only 12-Env PFSP Self-Play PPO Training:
  - Single-model end-to-end tactical brain (192-dim compliant obs -> 14-dim flat TorchScript output:
    goal[8] + posture[3] + offset[2] + autonomous Pre-Heal request[1]), while onboard电控/Nav2 nodes
    enforce all hardware, cooldown, OOC, and gold safety gates.
  - Full RMUC 2027 official rules: §4.2.1 Base Starting Zone spawn (all 4 ground robots), §5.3.2 strict
    weakened launcher lock & zero buff effects, Table 2-1 strict 6s OOC (damage + fire), realistic linear
    Supply heal, >=20° steep-ramp physics shield, and V12 Pre-Heal economic clutch shaping.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Bernoulli, Categorical, Normal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rmuc2027_sim.deploy_adapter import (
    DecoupledSemanticActorCritic,
    V10_GOAL_DIM,
    V10_POSTURE_DIM,
    V11_POLICY_OBS_DIM,
    V12PreHealActorCritic,
    V12_POLICY_OBS_DIM,
    export_v12_policy_torchscript,
)
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    load_default_arena,
)
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent
from rmuc2027_sim.semantic_queue import (
    PRESET_TACTIC_NAMES,
    build_preset_queue,
    semantic_schema_metadata,
)
from scripts.train_v9_marathon import build_randomized_queue

SCRIPTED_POOL: Tuple[str, ...] = tuple(OPPONENT_STYLES)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _read_mem_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return round(int(line.split()[1]) / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return -1.0


def _make_frozen_v10_or_v11_opponent(ckpt_path: Path, deterministic: bool = False) -> Callable[[Dict[str, Any]], Any]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    hidden = int(sd["net.0.weight"].shape[0])
    obs_dim = int(sd["net.0.weight"].shape[1])
    obs_key = "enemy_obs_v11" if obs_dim == V11_POLICY_OBS_DIM else "enemy_obs_v10"
    net = DecoupledSemanticActorCritic(obs_dim=obs_dim, hidden=hidden)
    net.load_state_dict(sd)
    net.eval()

    @torch.inference_mode()
    def _policy(state_view: Dict[str, Any]) -> Tuple[int, int, float, float]:
        obs = state_view[obs_key]
        x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        g_logits, p_logits, off_mean, _ = net(x)
        if deterministic:
            g = int(torch.argmax(g_logits, dim=-1).item())
            p = int(torch.argmax(p_logits, dim=-1).item())
            dx, dy = float(off_mean[0, 0].item()), float(off_mean[0, 1].item())
        else:
            g = int(Categorical(logits=g_logits).sample().item())
            p = int(Categorical(logits=p_logits).sample().item())
            std = torch.exp(net.offset_logstd.clamp(-2.5, 0.2))
            off = torch.tanh(off_mean[0] + std * torch.randn(2))
            dx, dy = float(off[0].item()), float(off[1].item())
        return g, p, dx, dy

    return _policy


def _make_v12_opponent(
    state_dict: Dict[str, torch.Tensor],
    hidden: int,
    deterministic: bool = False,
) -> Callable[[Dict[str, Any]], Any]:
    net = V12PreHealActorCritic(obs_dim=V12_POLICY_OBS_DIM, hidden=hidden)
    net.load_state_dict(state_dict)
    net.eval()

    @torch.inference_mode()
    def _policy(state_view: Dict[str, Any]) -> Tuple[int, int, float, float, float]:
        obs = state_view["enemy_obs_v12"]
        x = torch.from_numpy(np.asarray(obs, dtype=np.float32)).unsqueeze(0)
        g_logits, p_logits, off_mean, h_logit, _ = net(x)
        if deterministic:
            g = int(torch.argmax(g_logits, dim=-1).item())
            p = int(torch.argmax(p_logits, dim=-1).item())
            dx, dy = float(off_mean[0, 0].item()), float(off_mean[0, 1].item())
            h = 1.0 if float(h_logit[0].item()) > 0.0 else 0.0
        else:
            g = int(Categorical(logits=g_logits).sample().item())
            p = int(Categorical(logits=p_logits).sample().item())
            std = torch.exp(net.offset_logstd.clamp(-2.5, 0.2))
            off = torch.tanh(off_mean[0] + std * torch.randn(2))
            dx, dy = float(off[0].item()), float(off[1].item())
            h = float(Bernoulli(logits=h_logit).sample().item())
        return g, p, dx, dy, h

    return _policy


def _v12_worker_loop(
    conn: Any,
    worker_id: int,
    base_seed: int,
    match_cfg: MatchConfig,
    frozen_v10_v11_specs: List[Tuple[str, str]],
    hidden: int,
    random_queue_prob: float,
    mid_match_inject_prob: float,
    shared_arena: Any,
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    rng = np.random.default_rng(np.random.SeedSequence([base_seed, 7201, worker_id]))
    env = RMUC2027SentryEnv(arena=shared_arena, config=match_cfg, seed=base_seed + worker_id * 1000)

    scripted_entries = [(f"scr:{s}", make_opponent(s)) for s in SCRIPTED_POOL]
    legacy_entries: List[Tuple[str, Callable[[Dict[str, Any]], Any]]] = []
    for name, p_str in frozen_v10_v11_specs:
        p = Path(p_str)
        if p.exists():
            legacy_entries.append((f"leg:{name}", _make_frozen_v10_or_v11_opponent(p, deterministic=False)))
    v12_entries: List[Tuple[str, Callable[[Dict[str, Any]], Any]]] = []
    pfsp_weights: Dict[str, float] = {}

    ep_idx = 0
    cur_opp_key = "scr:focus_punisher"
    next_inject_t = 9999.0

    def _pick_opp() -> Tuple[str, Callable[[Dict[str, Any]], Any], bool]:
        u = float(rng.random())
        if v12_entries:
            if u < 0.22:
                pool, needs_q = scripted_entries, False
            elif u < 0.50 and legacy_entries:
                pool, needs_q = legacy_entries, True
            else:
                pool, needs_q = v12_entries, True
        else:
            if u < 0.35 or not legacy_entries:
                pool, needs_q = scripted_entries, False
            else:
                pool, needs_q = legacy_entries, True
        w = np.array([pfsp_weights.get(k, 0.45) for k, _ in pool], dtype=np.float64)
        w /= max(1e-9, w.sum())
        idx = int(rng.choice(len(pool), p=w))
        return pool[idx][0], pool[idx][1], needs_q

    def _reset_ep() -> np.ndarray:
        nonlocal ep_idx, cur_opp_key, next_inject_t
        ep_idx += 1
        cur_opp_key, opp_fn, red_q = _pick_opp()
        if float(rng.random()) < random_queue_prob:
            env.set_semantic_queue("blue", build_randomized_queue("blue", rng))
        else:
            preset = str(PRESET_TACTIC_NAMES[int(rng.integers(0, len(PRESET_TACTIC_NAMES)))])
            env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        if red_q:
            preset_r = str(PRESET_TACTIC_NAMES[int(rng.integers(0, len(PRESET_TACTIC_NAMES)))])
            env.set_semantic_queue("red", build_preset_queue(preset_r, team="red"))
        obs_arr, _ = env.reset(seed=base_seed + worker_id * 100_000 + ep_idx, opponent_policy=opp_fn)
        has_comms = env.team_has_radar_comms.get("blue", True)
        next_inject_t = (
            float(rng.uniform(25.0, 90.0))
            if (has_comms and float(rng.random()) < mid_match_inject_prob)
            else 9999.0
        )
        return obs_arr

    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "close":
                break
            elif cmd == "reset":
                conn.send(_reset_ep())
            elif cmd == "sync_pool":
                new_snaps, weights_map = payload
                pfsp_weights = dict(weights_map)
                for tag, sd in new_snaps:
                    key = f"v12:{tag}"
                    if not any(k == key for k, _ in v12_entries):
                        v12_entries.append((key, _make_v12_opponent(sd, hidden=hidden, deterministic=False)))
                while len(v12_entries) > 6:
                    v12_entries.pop(0)
                conn.send(True)
            elif cmd == "step":
                g_id, p_id, dx, dy, h_req = payload
                if env.match_time_s >= next_inject_t:
                    preset_inj = str(PRESET_TACTIC_NAMES[int(rng.integers(0, len(PRESET_TACTIC_NAMES)))])
                    env.set_semantic_queue("blue", build_preset_queue(preset_inj, team="blue"))
                    next_inject_t = 9999.0
                ob_next, rew, term, trunc, _ = env.step((int(g_id), int(p_id), float(dx), float(dy), float(h_req)))
                done = bool(term or trunc)
                ep_res = None
                if done:
                    oc, _, _ = env.official_match_outcome()
                    ep_res = (cur_opp_key, bool(oc > 0))
                    ob_next = _reset_ep()
                conn.send((ob_next, float(rew), done, ep_res))
    finally:
        conn.close()


def build_training_and_eval_configs(
    *,
    preset: str = "v12",
    aligned_physics: Optional[bool] = None,
    tactical_chase: Optional[bool] = None,
    active_push_reward: Optional[bool] = None,
) -> Tuple[MatchConfig, Callable[[float], MatchConfig], Dict[str, Any]]:
    """Shared config builder for training workers, internal eval, and summary metadata."""
    preset_norm = str(preset).strip().lower()
    if preset_norm not in ("v12", "v13", "v13_1"):
        raise ValueError(f"Unsupported preset={preset!r}; expected 'v12', 'v13', or 'v13_1'")
    if preset_norm == "v13_1":
        base_factory = MatchConfig.v13_1_imca_openings
    elif preset_norm == "v13":
        base_factory = MatchConfig.v13_imca_aligned
    else:
        base_factory = MatchConfig.v12_imca_preheal
    switch_overrides: Dict[str, Any] = {}
    if aligned_physics is not None:
        switch_overrides["enable_v13_aligned_physics"] = bool(aligned_physics)
    if tactical_chase is not None:
        switch_overrides["enable_v13_tactical_chase"] = bool(tactical_chase)
    if active_push_reward is not None:
        switch_overrides["enable_v13_active_push_reward"] = bool(active_push_reward)

    train_cfg = base_factory(
        domain_randomization=True,
        obs_noise_std=0.015,
        radar_comms_probability=0.82,
        **switch_overrides,
    )

    def _make_eval_cfg(comms_prob: float) -> MatchConfig:
        return base_factory(
            domain_randomization=False,
            obs_noise_std=0.0,
            radar_comms_probability=float(comms_prob),
            **switch_overrides,
        )

    meta = {
        "preset": preset_norm,
        "track": (
            "v13_1_imca_openings"
            if preset_norm == "v13_1"
            else ("v13_imca_aligned" if preset_norm == "v13" else "v12_imca_preheal")
        ),
        "v13_switches": {
            "enable_v13_aligned_physics": bool(train_cfg.enable_v13_aligned_physics),
            "enable_v13_tactical_chase": bool(train_cfg.enable_v13_tactical_chase),
            "enable_v13_active_push_reward": bool(train_cfg.enable_v13_active_push_reward),
        },
        "v13_1_switches": {
            "blue_dart_never_target_outpost": bool(train_cfg.blue_dart_never_target_outpost),
            "enable_v13_1_outpost_ballistics": bool(train_cfg.enable_v13_1_outpost_ballistics),
            "dead_robots_remain_solid_obstacles": bool(train_cfg.dead_robots_remain_solid_obstacles),
            "enable_v13_1_opening_presets": bool(train_cfg.enable_v13_1_opening_presets),
        },
    }
    return train_cfg, _make_eval_cfg, meta


@torch.inference_mode()
def evaluate_v12(
    model: V12PreHealActorCritic,
    arena: Any,
    v11_eval_fn: Callable[[Dict[str, Any]], Any],
    v12_peer_fn: Optional[Callable[[Dict[str, Any]], Any]],
    base_seed: int = 920000,
    eval_cfg_builder: Optional[Callable[[float], MatchConfig]] = None,
) -> Dict[str, Any]:
    """Evaluate V12 model across 24 deterministic episodes + Pre-Heal / opening aggression / terrain KPIs."""
    model.eval()
    goal_counts: Counter[int] = Counter()
    posture_counts: Counter[int] = Counter()
    lowhp_steps = 0
    lowhp_safe_steps = 0
    total_deaths = 0
    total_steep_viol = 0
    opening_invade_eps = 0
    total_eps_run = 0
    alive_steps_total = 0
    cross_mid_steps = 0
    rear_camp_steps = 0
    home_camp_steps = 0
    preheal_orders_total = 0
    preheal_clutch_total = 0
    preheal_eff_hp_total = 0.0

    def _run_batch(
        opponents: List[Tuple[str, Callable[[Dict[str, Any]], Any], bool]],
        n_eps: int,
        comms_prob: float,
        seed_offset: int,
    ) -> Tuple[float, float, float, int]:
        nonlocal lowhp_steps, lowhp_safe_steps, total_deaths, total_steep_viol
        nonlocal opening_invade_eps, total_eps_run, alive_steps_total, cross_mid_steps, rear_camp_steps, home_camp_steps
        nonlocal preheal_orders_total, preheal_clutch_total, preheal_eff_hp_total
        wins = 0.0
        acc_sum = 0.0
        ctrl_sum = 0.0
        viols = 0
        cfg = (
            eval_cfg_builder(comms_prob)
            if eval_cfg_builder is not None
            else MatchConfig.v12_imca_preheal(
                domain_randomization=False,
                obs_noise_std=0.0,
                radar_comms_probability=comms_prob,
            )
        )
        env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=base_seed + seed_offset)
        for i in range(n_eps):
            total_eps_run += 1
            ep_seed = base_seed + seed_offset + i * 13
            _, opp_fn, red_q = opponents[i % len(opponents)]
            preset = PRESET_TACTIC_NAMES[i % len(PRESET_TACTIC_NAMES)]
            env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
            if red_q:
                env.set_semantic_queue("red", build_preset_queue(preset, team="red"))
            obs, _ = env.reset(seed=ep_seed, opponent_policy=opp_fn)
            aligned_n = 0
            steps_n = 0
            prev_alive = True
            invaded_early = False
            while True:
                x = torch.from_numpy(obs).unsqueeze(0)
                g_log, p_log, off_m, h_log, _ = model(x)
                g_id = int(torch.argmax(g_log, dim=-1).item())
                p_id = int(torch.argmax(p_log, dim=-1).item())
                dx, dy = float(off_m[0, 0].item()), float(off_m[0, 1].item())
                h_req = 1.0 if float(h_log[0].item()) > 0.0 else 0.0
                goal_counts[g_id] += 1
                posture_counts[p_id] += 1
                obs, _, term, trunc, info = env.step((g_id, p_id, dx, dy, h_req))
                steps_n += 1
                aligned_n += int(bool(info.get("semantic_aligned", False)))
                s = env.robots["blue_sentry"]
                if prev_alive and not s.alive:
                    total_deaths += 1
                prev_alive = s.alive
                if s.alive:
                    alive_steps_total += 1
                    if s.x < 0.0:
                        cross_mid_steps += 1
                    if s.x > 2.8:
                        rear_camp_steps += 1
                    if (
                        env.match_time_s >= 10.0
                        and s.x > 5.0
                        and (s.hp / max(1.0, s.max_hp)) >= 0.70
                        and s.ammo >= 80
                        and (not s.weakened)
                        and (not s.needs_supply_heal)
                    ):
                        home_camp_steps += 1
                    if env.arena.is_on_steep_ramp_ge_20deg(s.x, s.y):
                        total_steep_viol += 1
                    if env.match_time_s <= 25.0 and s.x <= -1.5:
                        invaded_early = True
                    if s.hp / max(1.0, s.max_hp) < 0.35:
                        lowhp_steps += 1
                        if p_id in (0, 2) or g_id == int(TacticalAction.RETREAT_TO_SUPPLY):
                            lowhp_safe_steps += 1
                if term or trunc:
                    break
            if invaded_early:
                opening_invade_eps += 1
            preheal_orders_total += int(env._episode_ego_preheal_orders)
            preheal_clutch_total += int(env._episode_ego_preheal_clutch_hits)
            preheal_eff_hp_total += float(env._episode_ego_preheal_effective_hp)
            outcome, _, _ = env.official_match_outcome()
            wins += 1.0 if outcome > 0 else (0.5 if outcome == 0 else 0.0)
            acc_sum += aligned_n / max(1, steps_n)
            ctrl_sum += float(env.blue_control_score - env.red_control_score)
            viols += int(env.restricted_zone_violations)
        return wins / max(1, n_eps), acc_sum / max(1, n_eps), ctrl_sum / max(1, n_eps), viols

    scr_opps = [(s, make_opponent(s), False) for s in SCRIPTED_POOL]
    v11_opps = [("v11_4", v11_eval_fn, True)]
    peer_opps = [("v12_peer", v12_peer_fn, True)] if v12_peer_fn is not None else v11_opps

    nc_n = max(4, len(PRESET_TACTIC_NAMES))
    scr_wr, scr_acc, scr_ctrl, v1 = _run_batch(scr_opps, 10, comms_prob=1.0, seed_offset=100)
    v11_wr, v11_acc, v11_ctrl, v2 = _run_batch(v11_opps, 5, comms_prob=1.0, seed_offset=1100)
    peer_wr, peer_acc, peer_ctrl, v3 = _run_batch(peer_opps, 5, comms_prob=1.0, seed_offset=2100)
    nc_wr, nc_acc, nc_ctrl, v4 = _run_batch(v11_opps, nc_n, comms_prob=0.0, seed_offset=3100)
    total_viol = v1 + v2 + v3 + v4

    total_g = max(1, sum(goal_counts.values()))
    g_probs = [goal_counts[i] / total_g for i in range(V10_GOAL_DIM)]
    goal_ent = -sum(p * math.log(p + 1e-12) for p in g_probs if p > 0.0)
    goals_active = sum(1 for p in g_probs if p >= 0.02)
    total_p = max(1, sum(posture_counts.values()))
    p_shares = [round(posture_counts[i] / total_p, 3) for i in range(V10_POSTURE_DIM)]

    deaths_per_ep = total_deaths / max(1, total_eps_run)
    lowhp_safe_rate = (lowhp_safe_steps / lowhp_steps) if lowhp_steps > 0 else 1.0
    open_invade_rate = opening_invade_eps / max(1, total_eps_run)
    cross_mid_rate = cross_mid_steps / max(1, alive_steps_total)
    rear_camp_rate = rear_camp_steps / max(1, alive_steps_total)
    home_camp_rate = home_camp_steps / max(1, alive_steps_total)
    def_rate = p_shares[2] if len(p_shares) >= 3 else 0.0
    preheal_per_ep = preheal_orders_total / max(1, total_eps_run)
    eff_hp_per_order = preheal_eff_hp_total / max(1, preheal_orders_total)

    avg_acc = 0.30 * scr_acc + 0.25 * v11_acc + 0.25 * peer_acc + 0.20 * nc_acc
    avg_ctrl = 0.30 * scr_ctrl + 0.25 * v11_ctrl + 0.25 * peer_ctrl + 0.20 * nc_ctrl
    score = (
        22.0 * scr_wr
        + 26.0 * v11_wr
        + 26.0 * peer_wr
        + 20.0 * nc_wr
        + 18.0 * avg_acc
        + 0.10 * max(-100.0, min(140.0, avg_ctrl))
        + 3.0 * min(1.8, goal_ent)
        + 0.5 * float(goals_active)
        + 10.0 * lowhp_safe_rate
        + 4.0 * min(0.75, open_invade_rate)
        + 6.0 * min(0.35, cross_mid_rate)
        + 3.0 * min(1.0, preheal_clutch_total / max(1.0, total_eps_run * 0.5))
        - 45.0 * home_camp_rate
        - 18.0 * max(0.0, def_rate - 0.38)
        - 4.0 * max(0.0, rear_camp_rate - 0.55)
        - 4.5 * deaths_per_ep
        - 50.0 * (total_viol + total_steep_viol)
    )
    return {
        "eval_eps": total_eps_run,
        "scr_wr": round(scr_wr, 4),
        "v11_wr": round(v11_wr, 4),
        "peer_wr": round(peer_wr, 4),
        "nocomms_wr": round(nc_wr, 4),
        "avg_acc": round(avg_acc, 4),
        "ctrl_diff": round(avg_ctrl, 2),
        "goal_ent": round(goal_ent, 3),
        "goals_active": int(goals_active),
        "goal_shares": [round(p, 3) for p in g_probs],
        "posture_shares": p_shares,
        "deaths_per_ep": round(deaths_per_ep, 3),
        "lowhp_safe_rate": round(lowhp_safe_rate, 3),
        "opening_invade_rate": round(open_invade_rate, 3),
        "cross_mid_rate": round(cross_mid_rate, 3),
        "rear_camp_rate": round(rear_camp_rate, 3),
        "home_camp_rate": round(home_camp_rate, 3),
        "preheal_per_ep": round(preheal_per_ep, 2),
        "preheal_clutch": int(preheal_clutch_total),
        "preheal_eff_hp": round(eff_hp_per_order, 1),
        "steep_viol": int(total_steep_viol),
        "viol": int(total_viol),
        "score": round(score, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="V12 single-model 192->14 Pre-Heal 12-env PFSP self-play PPO.")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/v12_imca_preheal")
    parser.add_argument("--warm-start-v11", type=str, default=str(ROOT / "outputs/v11_4_imca_main/best_model.pt"))
    parser.add_argument("--warm-start-v12", type=str, default="", help="Optional V12 checkpoint to warm-start from")
    parser.add_argument("--reset-heal-bias", type=float, default=-0.25, help="Initial bias for heal_head")
    parser.add_argument("--total-steps", type=int, default=1_000_000)
    parser.add_argument("--num-envs", type=int, default=12)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=200_000)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--lr-start", type=float, default=2.4e-4)
    parser.add_argument("--lr-end", type=float, default=3.5e-5)
    parser.add_argument("--ent-start", type=float, default=0.032)
    parser.add_argument("--ent-end", type=float, default=0.014)
    parser.add_argument("--seed", type=int, default=2027120)
    parser.add_argument("--preset", type=str, choices=("v12", "v13", "v13_1"), default="v12")
    parser.add_argument("--v13", action="store_true", help="Shorthand for --preset v13")
    parser.add_argument("--v13-1", dest="v13_1", action="store_true", help="Shorthand for --preset v13_1")
    parser.add_argument("--aligned-physics", dest="aligned_physics", action="store_true", default=None)
    parser.add_argument("--no-aligned-physics", dest="aligned_physics", action="store_false")
    parser.add_argument("--tactical-chase", dest="tactical_chase", action="store_true", default=None)
    parser.add_argument("--no-tactical-chase", dest="tactical_chase", action="store_false")
    parser.add_argument("--active-push-reward", dest="active_push_reward", action="store_true", default=None)
    parser.add_argument("--no-active-push-reward", dest="active_push_reward", action="store_false")
    parser.add_argument("--ts-name", type=str, default="sentry_policy_2027_v12_imca_preheal.ts.pt")
    args = parser.parse_args()

    eff_preset = "v13_1" if args.v13_1 else ("v13" if args.v13 else args.preset)
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = args.out_dir.resolve()
    snap_dir = out_dir / "snapshots"
    out_dir.mkdir(parents=True, exist_ok=True)
    snap_dir.mkdir(parents=True, exist_ok=True)

    arena = load_default_arena()
    train_cfg, eval_cfg_builder, cfg_meta = build_training_and_eval_configs(
        preset=eff_preset,
        aligned_physics=args.aligned_physics,
        tactical_chase=args.tactical_chase,
        active_push_reward=args.active_push_reward,
    )

    frozen_paths = [
        ("v11_4", ROOT / "outputs/v11_4_imca_main/best_model.pt"),
        ("v11_4_agg", ROOT / "outputs/v11_4_imca_main/snapshots/step_602k.pt"),
        ("v11_3", ROOT / "outputs/v11_3_imca_main/best_model.pt"),
        ("v10_imca", ROOT / "outputs/v10_imca_main/best_model.pt"),
    ]
    frozen_specs = [(n, str(p)) for n, p in frozen_paths if p.exists()]
    v11_eval_fn = _make_frozen_v10_or_v11_opponent(ROOT / "outputs/v11_4_imca_main/best_model.pt", deterministic=True)

    model = V12PreHealActorCritic(
        obs_dim=V12_POLICY_OBS_DIM,
        goal_dim=V10_GOAL_DIM,
        posture_dim=V10_POSTURE_DIM,
        hidden=args.hidden,
    )
    if args.warm_start_v12 and Path(args.warm_start_v12).exists():
        ws12 = torch.load(args.warm_start_v12, map_location="cpu", weights_only=True)
        sd12 = ws12["model"] if isinstance(ws12, dict) and "model" in ws12 else ws12
        model.load_state_dict(sd12)
        with torch.no_grad():
            nn.init.constant_(model.heal_head.bias, float(args.reset_heal_bias))
        print(f"[V12 WARM-START] Loaded V12 weights from {args.warm_start_v12} (heal_bias={args.reset_heal_bias:+.2f})", flush=True)
    elif args.warm_start_v11 and Path(args.warm_start_v11).exists():
        model.warm_start_from_v11(args.warm_start_v11)
        with torch.no_grad():
            nn.init.constant_(model.heal_head.bias, float(args.reset_heal_bias))
        print(f"[V12 WARM-START] Transferred V11 weights from {args.warm_start_v11} (heal_bias={args.reset_heal_bias:+.2f})", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr_start, eps=1e-5, weight_decay=1e-4)

    ctx = mp.get_context("fork")
    conns = []
    procs = []
    rand_q_prob = 0.15 if eff_preset == "v13_1" else 0.35
    for wid in range(args.num_envs):
        parent_c, child_c = ctx.Pipe()
        proc = ctx.Process(
            target=_v12_worker_loop,
            args=(child_c, wid, args.seed, train_cfg, frozen_specs, args.hidden, rand_q_prob, 0.35, arena),
            daemon=True,
        )
        proc.start()
        child_c.close()
        conns.append(parent_c)
        procs.append(proc)

    for c in conns:
        c.send(("reset", None))
    obs_list = [c.recv() for c in conns]

    win_ema: Dict[str, float] = {}
    steps_per_update = args.num_envs * args.rollout_steps
    total_updates = max(1, math.ceil(args.total_steps / steps_per_update))
    global_steps = 0
    next_eval = args.eval_every
    best_score = -1e9
    best_metrics: Dict[str, Any] = {}
    best_ckpt = out_dir / "best_model.pt"
    latest_peer_fn: Optional[Callable[[Dict[str, Any]], Any]] = None
    history: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    print(
        f"[V12 START] total_steps={args.total_steps:,} envs={args.num_envs} hidden={args.hidden} "
        f"obs_dim={V12_POLICY_OBS_DIM} frozen_opps={len(frozen_specs)} ram={_read_mem_gib()}G",
        flush=True,
    )

    try:
        for upd in range(1, total_updates + 1):
            frac = min(1.0, global_steps / max(1, args.total_steps))
            lr_now = args.lr_start + frac * (args.lr_end - args.lr_start)
            ent_now = args.ent_start + frac * (args.ent_end - args.ent_start)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            T, N = args.rollout_steps, args.num_envs
            obs_buf = np.zeros((T, N, V12_POLICY_OBS_DIM), dtype=np.float32)
            goal_buf = np.zeros((T, N), dtype=np.int64)
            post_buf = np.zeros((T, N), dtype=np.int64)
            off_buf = np.zeros((T, N, 2), dtype=np.float32)
            heal_buf = np.zeros((T, N), dtype=np.float32)
            logp_buf = np.zeros((T, N), dtype=np.float32)
            val_buf = np.zeros((T, N), dtype=np.float32)
            rew_buf = np.zeros((T, N), dtype=np.float32)
            done_buf = np.zeros((T, N), dtype=np.float32)

            model.eval()
            for t in range(T):
                obs_batch = np.stack(obs_list, axis=0)
                obs_buf[t] = obs_batch
                with torch.inference_mode():
                    x = torch.from_numpy(obs_batch)
                    g_log, p_log, off_mean, h_log, val = model(x)
                    g_dist = Categorical(logits=g_log)
                    p_dist = Categorical(logits=p_log)
                    off_std = torch.exp(model.offset_logstd.clamp(-2.5, 0.25)).unsqueeze(0).expand_as(off_mean)
                    off_dist = Normal(off_mean, off_std)
                    h_dist = Bernoulli(logits=h_log)

                    g_act = g_dist.sample()
                    p_act = p_dist.sample()
                    off_act = off_dist.sample().clamp(-1.0, 1.0)
                    h_act = h_dist.sample()
                    # Mask heal_head gradient strictly to legally eligible OOC steps (eliminates 95% noise!)
                    h_elig = (
                        (x[:, 156] >= 0.999)
                        & (x[:, 157] <= 0.001)
                        & (x[:, 158] >= 0.5)
                        & (x[:, 159] < 0.5)
                    ).float()
                    lp = (
                        g_dist.log_prob(g_act)
                        + p_dist.log_prob(p_act)
                        + off_dist.log_prob(off_act).sum(dim=-1)
                        + h_dist.log_prob(h_act) * h_elig
                    )

                goal_buf[t] = g_act.numpy()
                post_buf[t] = p_act.numpy()
                off_buf[t] = off_act.numpy()
                heal_buf[t] = h_act.numpy()
                logp_buf[t] = lp.numpy()
                val_buf[t] = val.numpy()

                for i in range(N):
                    conns[i].send(
                        (
                            "step",
                            (
                                int(goal_buf[t, i]),
                                int(post_buf[t, i]),
                                float(off_buf[t, i, 0]),
                                float(off_buf[t, i, 1]),
                                float(heal_buf[t, i]),
                            ),
                        )
                    )
                for i in range(N):
                    ob_next, rew, done, ep_res = conns[i].recv()
                    rew_buf[t, i] = rew
                    done_buf[t, i] = 1.0 if done else 0.0
                    obs_list[i] = ob_next
                    if ep_res is not None:
                        ok, won_b = ep_res
                        win_ema[ok] = 0.85 * win_ema.get(ok, 0.5) + 0.15 * (1.0 if won_b else 0.0)

            global_steps += steps_per_update

            with torch.inference_mode():
                _, _, _, _, next_val = model(torch.from_numpy(np.stack(obs_list, axis=0)))
                next_val_np = next_val.numpy()

            adv_buf = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            gamma, lam = 0.992, 0.95
            for t in reversed(range(T)):
                next_nonterm = 1.0 - done_buf[t]
                next_v = next_val_np if t == T - 1 else val_buf[t + 1]
                delta = rew_buf[t] + gamma * next_v * next_nonterm - val_buf[t]
                last_gae = delta + gamma * lam * next_nonterm * last_gae
                adv_buf[t] = last_gae
            ret_buf = adv_buf + val_buf

            b_obs = torch.from_numpy(obs_buf.reshape(-1, V12_POLICY_OBS_DIM))
            b_goal = torch.from_numpy(goal_buf.reshape(-1))
            b_post = torch.from_numpy(post_buf.reshape(-1))
            b_off = torch.from_numpy(off_buf.reshape(-1, 2))
            b_heal = torch.from_numpy(heal_buf.reshape(-1))
            b_logp = torch.from_numpy(logp_buf.reshape(-1))
            b_adv = torch.from_numpy(adv_buf.reshape(-1))
            b_ret = torch.from_numpy(ret_buf.reshape(-1))
            b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

            model.train()
            batch_size = b_obs.shape[0]
            mb_size = max(128, batch_size // 4)
            for _ in range(4):
                perm = torch.randperm(batch_size)
                for start in range(0, batch_size, mb_size):
                    idx = perm[start : start + mb_size]
                    g_log, p_log, off_mean, h_log, v_pred = model(b_obs[idx])
                    g_dist = Categorical(logits=g_log)
                    p_dist = Categorical(logits=p_log)
                    off_std = torch.exp(model.offset_logstd.clamp(-2.5, 0.25)).unsqueeze(0).expand_as(off_mean)
                    off_dist = Normal(off_mean, off_std)
                    h_dist = Bernoulli(logits=h_log)

                    h_elig_mb = (
                        (b_obs[idx, 156] >= 0.999)
                        & (b_obs[idx, 157] <= 0.001)
                        & (b_obs[idx, 158] >= 0.5)
                        & (b_obs[idx, 159] < 0.5)
                    ).float()
                    new_logp = (
                        g_dist.log_prob(b_goal[idx])
                        + p_dist.log_prob(b_post[idx])
                        + off_dist.log_prob(b_off[idx]).sum(dim=-1)
                        + h_dist.log_prob(b_heal[idx]) * h_elig_mb
                    )
                    ratio = torch.exp((new_logp - b_logp[idx]).clamp(-10.0, 10.0))
                    adv_mb = b_adv[idx]
                    pg_loss = -torch.min(ratio * adv_mb, torch.clamp(ratio, 0.8, 1.2) * adv_mb).mean()
                    v_loss = 0.5 * F.mse_loss(v_pred, b_ret[idx])
                    h_elig_cnt = h_elig_mb.sum().clamp(min=1.0)
                    h_ent = (h_dist.entropy() * h_elig_mb).sum() / h_elig_cnt
                    ent = (
                        g_dist.entropy().mean()
                        + 0.70 * p_dist.entropy().mean()
                        + 0.12 * off_dist.entropy().sum(dim=-1).mean()
                        + 0.25 * h_ent
                    )
                    loss = pg_loss + 0.5 * v_loss - ent_now * ent
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optimizer.step()

            if global_steps >= next_eval or upd == total_updates:
                next_eval += args.eval_every
                snap_tag = f"step_{global_steps // 1000}k"
                sd_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                pfsp_w = {k: ((1.0 - wr) ** 2) + 0.15 for k, wr in win_ema.items()}
                for c in conns:
                    c.send(("sync_pool", ([(snap_tag, sd_cpu)], pfsp_w)))
                for c in conns:
                    c.recv()

                metrics = evaluate_v12(
                    model,
                    arena,
                    v11_eval_fn,
                    latest_peer_fn,
                    eval_cfg_builder=eval_cfg_builder,
                )
                latest_peer_fn = _make_v12_opponent(sd_cpu, hidden=args.hidden, deterministic=True)
                elapsed = time.perf_counter() - t0
                sps = global_steps / max(1e-6, elapsed)
                rec = {"steps": global_steps, "sps": round(sps, 1), **metrics}
                history.append(rec)
                print(
                    f"[v12_imca {global_steps:>9,}/{args.total_steps:,}] sps={sps:5.1f} "
                    f"scr={metrics['scr_wr']:.3f} v11={metrics['v11_wr']:.3f} peer={metrics['peer_wr']:.3f} "
                    f"nc={metrics['nocomms_wr']:.3f} ctrl={metrics['ctrl_diff']:+6.1f} "
                    f"d/ep={metrics['deaths_per_ep']:.2f} lowSafe={metrics['lowhp_safe_rate']:.2f} "
                    f"inv25={metrics['opening_invade_rate']:.2f} xMid={metrics['cross_mid_rate']:.2f} "
                    f"hCamp={metrics['home_camp_rate']:.2f} P={metrics['posture_shares']} "
                    f"preH={metrics['preheal_per_ep']:.1f}/ep(cl={metrics['preheal_clutch']},hp={metrics['preheal_eff_hp']:.0f}) "
                    f"viol={metrics['viol']}+{metrics['steep_viol']} score={metrics['score']:.2f} | ram={_read_mem_gib()}G",
                    flush=True,
                )
                snap_payload = {
                    "model": sd_cpu,
                    "obs_dim": V12_POLICY_OBS_DIM,
                    "hidden": args.hidden,
                    "architecture": "decoupled_v12_preheal",
                    "steps": global_steps,
                    "metrics": metrics,
                    "semantic_schema": semantic_schema_metadata(),
                }
                torch.save(snap_payload, snap_dir / f"{snap_tag}.pt")
                if metrics["score"] > best_score and metrics["viol"] == 0 and metrics["steep_viol"] == 0:
                    best_score = metrics["score"]
                    best_metrics = dict(metrics)
                    torch.save(snap_payload, best_ckpt)
    finally:
        for c in conns:
            try:
                c.send(("close", None))
                c.close()
            except Exception:
                pass
        for p in procs:
            p.join(timeout=5.0)
            if p.is_alive():
                p.terminate()

    if not best_ckpt.exists():
        torch.save(
            {
                "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "obs_dim": V12_POLICY_OBS_DIM,
                "hidden": args.hidden,
                "architecture": "decoupled_v12_preheal",
                "steps": global_steps,
                "metrics": history[-1] if history else {},
                "semantic_schema": semantic_schema_metadata(),
            },
            best_ckpt,
        )

    ts_path = out_dir / args.ts_name
    export_v12_policy_torchscript(best_ckpt, ts_path, obs_dim=V12_POLICY_OBS_DIM, hidden=args.hidden)
    elapsed_total = round(time.perf_counter() - t0, 1)
    summary = {
        "track": cfg_meta["track"],
        "config_preset": cfg_meta["preset"],
        "v13_switches": cfg_meta["v13_switches"],
        "total_steps": global_steps,
        "elapsed_s": elapsed_total,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "best_ckpt": str(best_ckpt),
        "torchscript": str(ts_path),
        "torchscript_sha256": _sha256(ts_path),
        "history": history,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"[V12 DONE] elapsed={elapsed_total}s best_score={best_score:.2f} "
        f"ts={ts_path} sha={summary['torchscript_sha256'][:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
