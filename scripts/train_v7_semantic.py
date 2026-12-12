"""V7 Hierarchical Semantic-Queue PPO+PFSP Training for RMUC 2027 Sentry.

Upgrades over V6 (Iterations 1 + 2 + 4):
  1. Balanced task-completion reward:
     - Moderate per-step alignment (+0.06 / -0.03) so combat/control stays primary.
     - Explicit +0.60 completion bonus when queue items complete on real evidence.
     - Low-HP (<30%) survival override: retreating/defending to stay alive is not penalized.
  2. Smooth waypoint offsets:
     - Quadratic jitter penalty (coef=0.025) on consecutive (dx, dy) jumps.
  4. Mid-episode sudden radar preemption training:
     - Periodically injects random semantic tasks via `env.radar_edit_queue` mid-match
       so the policy generalizes to arbitrary live radar orders (boosting random-queue cmd_acc).
  - Warm-starts directly from V6 `best_model.pt` (131-dim hybrid) and adds frozen V6
    into the 6-champion PFSP League pool (V2A, V2B, V3, V4, V5, V6 + V7 snapshots).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

torch.set_num_threads(4)

from rmuc2027_sim.deploy_adapter import (
    SEMANTIC_POLICY_OBS_DIM,
    HybridSemanticActorCritic,
    export_hybrid_policy_torchscript,
)
from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, TacticalAction, load_default_arena
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent
from rmuc2027_sim.semantic_queue import (
    SEMANTIC_AGGRESSIONS,
    SEMANTIC_PRIORITIES,
    SEMANTIC_TACTICS,
    build_default_rmuc2027_queue,
)
from scripts.train_v6_semantic import (
    DEFAULT_SEED_A_CKPT,
    DEFAULT_SEED_B_CKPT,
    DEFAULT_V3_CKPT,
    DEFAULT_V4_CKPT,
    DEFAULT_V5_CKPT,
    PFSPPool,
    build_randomized_queue,
    make_policy_opponent_99,
    make_policy_opponent_hybrid,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V6_CKPT = ROOT / "outputs/v6_semantic_main/best_model.pt"
NUM_ACTIONS = len(TacticalAction)


@dataclass
class TrainV7Config:
    total_steps: int = 1_500_000
    rollout_steps: int = 2048
    epochs: int = 4
    minibatch_size: int = 256
    lr: float = 1.0e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    offset_ent_coef: float = 0.004
    max_grad_norm: float = 0.5
    eval_every_steps: int = 150_000
    eval_episodes_per_style: int = 6
    eval_episodes_per_champion: int = 6
    league_prob: float = 0.55
    random_queue_prob: float = 0.45
    mid_match_inject_prob: float = 0.65
    max_snapshots: int = 8
    seed: int = 2027
    domain_randomization: bool = True
    warm_start: Optional[str] = str(DEFAULT_V6_CKPT)
    # V7 balanced reward & smoothness parameters
    semantic_alignment_bonus: float = 0.06
    semantic_misalignment_penalty: float = 0.03
    semantic_task_completion_bonus: float = 0.60
    semantic_low_hp_override_ratio: float = 0.30
    semantic_offset_smooth_coef: float = 0.025


def v7_match_config(cfg: TrainV7Config, *, domain_randomization: bool) -> MatchConfig:
    return MatchConfig(
        domain_randomization=domain_randomization,
        enable_second_infantry=True,
        opening_rune_probability=0.90,
        enable_semantic_queue=True,
        semantic_alignment_bonus=cfg.semantic_alignment_bonus,
        semantic_misalignment_penalty=cfg.semantic_misalignment_penalty,
        semantic_task_completion_bonus=cfg.semantic_task_completion_bonus,
        semantic_low_hp_override_ratio=cfg.semantic_low_hp_override_ratio,
        semantic_offset_smooth_coef=cfg.semantic_offset_smooth_coef,
    )


def inject_random_preemption(env: RMUC2027SentryEnv, rng: np.random.Generator, tag_seq: int) -> bool:
    """Inject a live mid-match urgent semantic task before the current item (simulating sudden radar orders)."""
    director = env.semantic_directors.get("blue")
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
        "item_id": f"blue_live_inject_{tag_seq}",
        "tactical_context": {"tactic": tactic, "priority": priority, "aggression": aggression},
        "complete_when": {"op": "elapsed_active", "duration_ms": dur_ms},
        "min_active_ms": 2_000,
        "timeout_ms": dur_ms + 5_000,
        "valid_until_ms": 425_000,
        "on_timeout": "fallback",
        "on_invalid": "fallback",
    }
    try:
        env.radar_edit_queue("blue", [{"op": "insert", "before_id": cur_id, "item": item}])
        return True
    except ValueError:
        return False


def add_frozen_hybrid(pool: PFSPPool, name: str, ckpt_path: Path) -> bool:
    if not ckpt_path.exists():
        return False
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    pool.entries.append(
        {
            "name": name,
            "kind": "frozen_hybrid",
            "state_dict": copy.deepcopy(sd),
            "wins": 1.0,
            "games": 2.0,
        }
    )
    return True


def evaluate_v7_split(
    model: HybridSemanticActorCritic,
    arena: Any,
    pool: PFSPPool,
    cfg: TrainV7Config,
    seed_base: int = 910_000,
) -> Dict[str, float]:
    """Split evaluation separating Standard Match Queue performance vs Random+Injected Queue obedience."""
    model.eval()
    eval_cfg = v7_match_config(cfg, domain_randomization=False)
    env = RMUC2027SentryEnv(arena=arena, config=eval_cfg, seed=seed_base)

    def run_episode(
        opp_policy: Callable, ep_seed: int, *, rand_queue: bool, live_inject: bool
    ) -> Tuple[bool, float, int, float, float]:
        ep_rng = np.random.default_rng(ep_seed + 131)
        if rand_queue:
            env.set_semantic_queue("blue", build_randomized_queue("blue", ep_rng))
        else:
            env.set_semantic_queue("blue", build_default_rmuc2027_queue("blue"))
        obs, _ = env.reset(seed=ep_seed, opponent_policy=opp_policy)
        aligned_steps = 0
        total_steps = 0
        jitters: List[float] = []
        next_inject_t = float(ep_rng.uniform(12.0, 28.0)) if live_inject else 9999.0
        inject_seq = 0
        while True:
            if live_inject and env.match_time_s >= next_inject_t:
                inject_seq += 1
                inject_random_preemption(env, ep_rng, inject_seq)
                obs = env._build_observation()
                next_inject_t = env.match_time_s + float(ep_rng.uniform(22.0, 40.0))
            with torch.no_grad():
                t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, offset_mean, _ = model(t)
                act_id = int(torch.argmax(logits, dim=-1).item())
                dx_n, dy_n = float(offset_mean[0, 0].item()), float(offset_mean[0, 1].item())
            obs, _, term, trunc, info = env.step((act_id, dx_n, dy_n))
            total_steps += 1
            if info.get("semantic_aligned"):
                aligned_steps += 1
            jitters.append(float(info.get("offset_jitter", 0.0)))
            if term or trunc:
                break
        b_alive = env.robots["blue_sentry"].alive
        r_alive = env.robots["red_sentry"].alive
        if b_alive != r_alive:
            won = b_alive
        elif (env.blue_base_hp <= 0.0) != (env.red_base_hp <= 0.0):
            won = env.red_base_hp <= 0.0
        else:
            won = (env.blue_control_score + env.blue_mining_score) > (env.red_control_score + env.red_mining_score)
        ctrl_diff = env.blue_control_score - env.red_control_score
        viol = int(env.restricted_zone_violations)
        cmd_acc = aligned_steps / max(1, total_steps)
        mean_jit = float(np.mean(jitters)) if jitters else 0.0
        return won, ctrl_diff, viol, cmd_acc, mean_jit

    # 1) Standard RMUC 2027 queue vs 6 scripted styles (36 eps)
    std_scr_w, std_scr_n = 0, 0
    std_ctrl, std_acc_l, std_jit = [], [], []
    total_viol = 0
    ep_i = 0
    for style in OPPONENT_STYLES:
        opp = make_opponent(style)
        for _ in range(cfg.eval_episodes_per_style):
            won, cd, v, acc, jit = run_episode(opp, seed_base + ep_i, rand_queue=False, live_inject=False)
            std_scr_w += int(won)
            std_scr_n += 1
            std_ctrl.append(cd)
            std_acc_l.append(acc)
            std_jit.append(jit)
            total_viol += v
            ep_i += 1

    # 2) Standard RMUC 2027 queue vs 6 frozen champions (36 eps)
    frozen_champs = [e for e in pool.entries if e["kind"] in ("frozen_99", "frozen_hybrid")]
    std_lg_w, std_lg_n = 0, 0
    for e in frozen_champs:
        opp = (
            make_policy_opponent_99(e["state_dict"], deterministic=True)
            if e["kind"] == "frozen_99"
            else make_policy_opponent_hybrid(e["state_dict"], deterministic=True)
        )
        for _ in range(cfg.eval_episodes_per_champion):
            won, cd, v, acc, jit = run_episode(opp, seed_base + 10_000 + ep_i, rand_queue=False, live_inject=False)
            std_lg_w += int(won)
            std_lg_n += 1
            std_ctrl.append(cd)
            std_acc_l.append(acc)
            std_jit.append(jit)
            total_viol += v
            ep_i += 1

    # 3) Random + live-injected preemption stress test (18 eps across 6 styles)
    rnd_acc_l, rnd_w, rnd_n = [], 0, 0
    for style in OPPONENT_STYLES:
        opp = make_opponent(style)
        for _ in range(3):
            won, _, v, acc, _ = run_episode(opp, seed_base + 20_000 + ep_i, rand_queue=True, live_inject=True)
            rnd_w += int(won)
            rnd_n += 1
            rnd_acc_l.append(acc)
            total_viol += v
            ep_i += 1

    std_scr_wr = std_scr_w / max(1, std_scr_n)
    std_lg_wr = std_lg_w / max(1, std_lg_n)
    std_acc = float(np.mean(std_acc_l)) if std_acc_l else 0.0
    rnd_acc = float(np.mean(rnd_acc_l)) if rnd_acc_l else 0.0
    mean_cd = float(np.mean(std_ctrl)) if std_ctrl else 0.0
    mean_jit = float(np.mean(std_jit)) if std_jit else 0.0

    # Balanced selection score: win rate + standard obedience + random/live obedience + control - jitter
    score = (
        (0.35 * std_scr_wr + 0.35 * std_lg_wr + 0.15 * std_acc + 0.15 * rnd_acc) * 100.0
        + mean_cd * 0.12
        - mean_jit * 8.0
    )
    model.train()
    return {
        "eval_eps": std_scr_n + std_lg_n + rnd_n,
        "std_scr_wr": round(std_scr_wr, 4),
        "std_lg_wr": round(std_lg_wr, 4),
        "std_acc": round(std_acc, 4),
        "rnd_acc": round(rnd_acc, 4),
        "rnd_wr": round(rnd_w / max(1, rnd_n), 4),
        "ctrl_diff": round(mean_cd, 2),
        "jitter": round(mean_jit, 4),
        "viol": total_viol,
        "score": round(score, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V7 Balanced & Smooth Semantic-Queue PPO Sentry Policy")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/v7_semantic_main"))
    parser.add_argument("--total-steps", type=int, default=1_500_000)
    parser.add_argument("--eval-every", type=int, default=150_000)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--warm-start", type=str, default=str(DEFAULT_V6_CKPT))
    parser.add_argument("--no-warm-start", action="store_true")
    args = parser.parse_args()

    cfg = TrainV7Config(
        total_steps=args.total_steps,
        eval_every_steps=args.eval_every,
        lr=args.lr,
        seed=args.seed,
        warm_start=None if args.no_warm_start else args.warm_start,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    arena = load_default_arena()

    match_cfg = v7_match_config(cfg, domain_randomization=cfg.domain_randomization)
    env = RMUC2027SentryEnv(arena=arena, config=match_cfg, seed=cfg.seed)
    model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=128)
    if cfg.warm_start and Path(cfg.warm_start).exists():
        ck = torch.load(cfg.warm_start, map_location="cpu", weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        if "offset_head.weight" in sd and sd["net.0.weight"].shape[1] == SEMANTIC_POLICY_OBS_DIM:
            model.load_state_dict(sd)
            print(f"Warm-started V7 (131-dim hybrid) directly from V6 checkpoint: {cfg.warm_start}", flush=True)
        else:
            model.warm_start_from_99dim(cfg.warm_start)
            print(f"Warm-started V7 (131-dim hybrid) from 99-dim checkpoint: {cfg.warm_start}", flush=True)

    pool = PFSPPool(max_snapshots=cfg.max_snapshots)
    for name, path in (
        ("v2_seedA", DEFAULT_SEED_A_CKPT),
        ("v2_seedB", DEFAULT_SEED_B_CKPT),
        ("v3_best", DEFAULT_V3_CKPT),
        ("v4_best", DEFAULT_V4_CKPT),
        ("v5_best", DEFAULT_V5_CKPT),
    ):
        if pool.add_frozen_99(name, path):
            print(f"Loaded frozen 99-dim champion '{name}'", flush=True)
    if add_frozen_hybrid(pool, "v6_best", DEFAULT_V6_CKPT):
        print(f"Loaded frozen 131-dim champion 'v6_best'", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    metrics_path = out_dir / "metrics.jsonl"

    def pick_episode_opponent() -> Tuple[Optional[int], Callable]:
        if pool.entries and rng.random() < cfg.league_prob:
            return pool.sample(rng)
        style = str(rng.choice(OPPONENT_STYLES))
        return None, make_opponent(style)

    def reset_with_queue(ep_seed: int, opp_fn: Callable) -> Tuple[np.ndarray, float, int]:
        if rng.random() < cfg.random_queue_prob:
            env.set_semantic_queue("blue", build_randomized_queue("blue", rng))
        else:
            env.set_semantic_queue("blue", build_default_rmuc2027_queue("blue"))
        obs_arr, _ = env.reset(seed=ep_seed, opponent_policy=opp_fn)
        next_inj = float(rng.uniform(15.0, 35.0)) if rng.random() < cfg.mid_match_inject_prob else 9999.0
        return obs_arr, next_inj, 0

    ep_counter = 0
    pool_idx, opp_fn = pick_episode_opponent()
    obs, next_inject_t, inject_seq = reset_with_queue(cfg.seed + ep_counter, opp_fn)

    print(
        f"Starting V7 Balanced Semantic-Queue PPO: total_steps={cfg.total_steps}, obs_dim={env.obs_dim}, "
        f"lr={cfg.lr}, align=+{cfg.semantic_alignment_bonus}/-{cfg.semantic_misalignment_penalty}, "
        f"completion=+{cfg.semantic_task_completion_bonus}, smooth={cfg.semantic_offset_smooth_coef}, "
        f"frozen_champions={len(pool.entries)}, out_dir={out_dir}",
        flush=True,
    )

    global_step = 0
    next_eval = cfg.eval_every_steps
    best_score = -1e9
    t_start = time.perf_counter()

    R = cfg.rollout_steps
    obs_buf = np.zeros((R, SEMANTIC_POLICY_OBS_DIM), dtype=np.float32)
    act_buf = np.zeros(R, dtype=np.int64)
    off_buf = np.zeros((R, 2), dtype=np.float32)
    logp_buf = np.zeros(R, dtype=np.float32)
    rew_buf = np.zeros(R, dtype=np.float32)
    done_buf = np.zeros(R, dtype=np.float32)
    val_buf = np.zeros(R, dtype=np.float32)

    while global_step < cfg.total_steps:
        model.eval()
        for step_i in range(R):
            # Iteration 4: sudden mid-match radar preemption injection
            if env.match_time_s >= next_inject_t:
                inject_seq += 1
                if inject_random_preemption(env, rng, inject_seq):
                    obs = env._build_observation()
                next_inject_t = env.match_time_s + float(rng.uniform(22.0, 45.0))

            obs_buf[step_i] = obs
            with torch.no_grad():
                t_obs = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, off_mean, val = model(t_obs)
                cat_dist = Categorical(logits=logits)
                act_t = cat_dist.sample()
                off_std = torch.exp(torch.clamp(model.offset_logstd, -3.0, 0.5))
                norm_dist = Normal(off_mean, off_std)
                raw_off = norm_dist.sample()
                clipped_off = torch.clamp(raw_off, -1.0, 1.0)
                logp = cat_dist.log_prob(act_t) + norm_dist.log_prob(clipped_off).sum(dim=-1)

            act_id = int(act_t.item())
            dx_n, dy_n = float(clipped_off[0, 0].item()), float(clipped_off[0, 1].item())
            act_buf[step_i] = act_id
            off_buf[step_i] = (dx_n, dy_n)
            logp_buf[step_i] = float(logp.item())
            val_buf[step_i] = float(val.item())

            next_obs, reward, term, trunc, _ = env.step((act_id, dx_n, dy_n))
            done = term or trunc
            rew_buf[step_i] = reward
            done_buf[step_i] = float(done)
            obs = next_obs
            global_step += 1

            if done:
                if pool_idx is not None:
                    b_alive = env.robots["blue_sentry"].alive
                    r_alive = env.robots["red_sentry"].alive
                    won = b_alive if b_alive != r_alive else (
                        (env.blue_control_score + env.blue_mining_score) > (env.red_control_score + env.red_mining_score)
                    )
                    pool.record(pool_idx, won)
                ep_counter += 1
                pool_idx, opp_fn = pick_episode_opponent()
                obs, next_inject_t, inject_seq = reset_with_queue(cfg.seed + ep_counter, opp_fn)

        with torch.no_grad():
            _, _, last_val = model(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            last_v = float(last_val.item())

        adv = np.zeros(R, dtype=np.float32)
        last_gae = 0.0
        for i in reversed(range(R)):
            next_nonterminal = 1.0 - done_buf[i]
            next_val = last_v if i == R - 1 else val_buf[i + 1]
            delta = rew_buf[i] + cfg.gamma * next_val * next_nonterminal - val_buf[i]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nonterminal * last_gae
            adv[i] = last_gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        frac = max(0.1, 1.0 - global_step / float(cfg.total_steps))
        for pg in optimizer.param_groups:
            pg["lr"] = cfg.lr * frac

        model.train()
        t_obs_all = torch.from_numpy(obs_buf)
        t_act_all = torch.from_numpy(act_buf)
        t_off_all = torch.from_numpy(off_buf)
        t_logp_all = torch.from_numpy(logp_buf)
        t_adv_all = torch.from_numpy(adv)
        t_ret_all = torch.from_numpy(ret)

        indices = np.arange(R)
        for _ in range(cfg.epochs):
            rng.shuffle(indices)
            for start in range(0, R, cfg.minibatch_size):
                mb = indices[start : start + cfg.minibatch_size]
                logits, off_mean, values = model(t_obs_all[mb])
                cat_dist = Categorical(logits=logits)
                off_std = torch.exp(torch.clamp(model.offset_logstd, -3.0, 0.5))
                norm_dist = Normal(off_mean, off_std)

                new_logp = cat_dist.log_prob(t_act_all[mb]) + norm_dist.log_prob(t_off_all[mb]).sum(dim=-1)
                ratio = torch.exp(new_logp - t_logp_all[mb])
                mb_adv = t_adv_all[mb]
                pg_loss = torch.max(-mb_adv * ratio, -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps)).mean()
                v_loss = 0.5 * ((values - t_ret_all[mb]) ** 2).mean()
                cat_ent = cat_dist.entropy().mean()
                off_ent = norm_dist.entropy().sum(dim=-1).mean()
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * cat_ent - cfg.offset_ent_coef * off_ent

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

        if global_step >= next_eval or global_step >= cfg.total_steps:
            ev = evaluate_v7_split(model, arena, pool, cfg)
            sps = global_step / max(1e-6, time.perf_counter() - t_start)
            rec = {"step": global_step, "sps": round(sps, 1), **ev}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {global_step:7d}/{cfg.total_steps}] sps={sps:.1f} "
                f"std_scr={ev['std_scr_wr']:.3f} std_lg={ev['std_lg_wr']:.3f} "
                f"std_acc={ev['std_acc']:.3f} rnd_acc={ev['rnd_acc']:.3f} "
                f"ctrl={ev['ctrl_diff']:+.1f} jit={ev['jitter']:.3f} viol={ev['viol']} score={ev['score']:.2f}",
                flush=True,
            )
            torch.save({"model": model.state_dict(), "step": global_step, "metrics": ev}, out_dir / "latest_model.pt")
            if ev["score"] > best_score:
                best_score = ev["score"]
                torch.save({"model": model.state_dict(), "step": global_step, "metrics": ev}, out_dir / "best_model.pt")
            pool.add_snapshot(f"v7_step_{global_step}", model)
            next_eval += cfg.eval_every_steps

    ts_out = out_dir / "sentry_policy_2027_v7_semantic.ts.pt"
    export_hybrid_policy_torchscript(out_dir / "best_model.pt", ts_out)
    print(f"V7 Balanced Semantic training complete. Best score={best_score:.2f}, TorchScript exported to {ts_out}", flush=True)


if __name__ == "__main__":
    main()
