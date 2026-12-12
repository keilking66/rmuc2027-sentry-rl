"""V8 Realistic Physics & Multi-Preset Universal Semantic-Queue PPO Training.

Trains ONE universal 131-dim hybrid policy capable of executing:
  - All 4 offline pre-match no-radar tactic presets (`central_control`, `rush_outpost`,
    `defend_counter`, `anti_heavy`)
  - Arbitrary randomized radar queues and sudden mid-match radar preemptions
Inside the full RMUC 2027 V8 realistic physics arena:
  - Central rune obstacle >= 2.2m LOS occlusion (zero shoot-through)
  - Heavy & infantry non-stalling navigation + deconflicted infantry flanks + anti-overlap
  - Dual infantry + 90% opening small rune (5s within 20s -> 45s 25% defense buff)
  - Dynamic motion hit model: 1-3m=75% stationary (all roles), 3-6.5m original 27%->14%,
    proportional decay for target moving, shooter moving, both moving, and irregular motion
  - All-role outpost attack: <=5.5m, min range from 36 deg (sentry/infantry) or 39 deg (heavy),
    85% base hit rate at half fire rate
  - Warm-starts from V7 `best_model.pt` and battles 7 frozen generations (V2A..V7 + V8 snapshots).
"""
from __future__ import annotations

import argparse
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
    PRESET_TACTIC_NAMES,
    build_preset_queue,
    semantic_schema_metadata,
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
from scripts.train_v7_semantic import (
    DEFAULT_V6_CKPT,
    add_frozen_hybrid,
    inject_random_preemption,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_V7_CKPT = ROOT / "outputs/v7_semantic_main/best_model.pt"
NUM_ACTIONS = len(TacticalAction)


@dataclass
class TrainV8Config:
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
    league_prob: float = 0.55
    random_queue_prob: float = 0.30
    mid_match_inject_prob: float = 0.60
    max_snapshots: int = 8
    seed: int = 2027
    domain_randomization: bool = True
    warm_start: Optional[str] = str(DEFAULT_V7_CKPT)


def evaluate_v8_multi_preset(
    model: HybridSemanticActorCritic,
    arena: Any,
    pool: PFSPPool,
    seed_base: int = 920_000,
) -> Dict[str, Any]:
    """Evaluate across all 4 no-radar pre-match presets + random live-injected queues under V8 physics."""
    model.eval()
    eval_cfg = MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=1.0)
    env = RMUC2027SentryEnv(arena=arena, config=eval_cfg, seed=seed_base)

    def run_ep(opp: Callable, seed: int, preset: Optional[str], live_inject: bool) -> Tuple[bool, float, int, float, float]:
        ep_rng = np.random.default_rng(seed + 157)
        if preset is None:
            env.set_semantic_queue("blue", build_randomized_queue("blue", ep_rng))
        else:
            env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        obs, _ = env.reset(seed=seed, opponent_policy=opp)
        aligned, steps = 0, 0
        jitters: List[float] = []
        allow_inj = live_inject and env.team_has_radar_comms.get("blue", True)
        next_inj = float(ep_rng.uniform(14.0, 30.0)) if allow_inj else 9999.0
        inj_seq = 0
        while True:
            if live_inject and env.match_time_s >= next_inj:
                inj_seq += 1
                inject_random_preemption(env, ep_rng, inj_seq)
                obs = env._build_observation()
                next_inj = env.match_time_s + float(ep_rng.uniform(22.0, 40.0))
            with torch.no_grad():
                t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, off_mean, _ = model(t)
                act_id = int(torch.argmax(logits, dim=-1).item())
                dx_n, dy_n = float(off_mean[0, 0].item()), float(off_mean[0, 1].item())
            obs, _, term, trunc, info = env.step((act_id, dx_n, dy_n))
            steps += 1
            aligned += int(bool(info.get("semantic_aligned")))
            jitters.append(float(info.get("offset_jitter", 0.0)))
            if term or trunc:
                break
        b_a, r_a = env.robots["blue_sentry"].alive, env.robots["red_sentry"].alive
        if b_a != r_a:
            won = b_a
        elif (env.blue_base_hp <= 0.0) != (env.red_base_hp <= 0.0):
            won = env.red_base_hp <= 0.0
        else:
            won = (env.blue_control_score + env.blue_mining_score) > (env.red_control_score + env.red_mining_score)
        ctrl_diff = env.blue_control_score - env.red_control_score
        return won, ctrl_diff, int(env.restricted_zone_violations), aligned / max(1, steps), float(np.mean(jitters))

    # 1) All 4 presets vs 6 scripted styles (24 eps: 1 per preset x 6 styles)
    pre_scr_w, pre_scr_n = 0, 0
    pre_ctrl, pre_acc, pre_jit = [], [], []
    viol = 0
    ep_i = 0
    for preset in PRESET_TACTIC_NAMES:
        for style in OPPONENT_STYLES:
            w, cd, v, acc, jit = run_ep(make_opponent(style), seed_base + ep_i, preset, False)
            pre_scr_w += int(w); pre_scr_n += 1; pre_ctrl.append(cd); pre_acc.append(acc); pre_jit.append(jit); viol += v
            ep_i += 1

    # 2) All 4 presets vs 7 frozen champions (28 eps: 4 presets x 7 champs)
    frozen = [e for e in pool.entries if e["kind"] in ("frozen_99", "frozen_hybrid")]
    pre_lg_w, pre_lg_n = 0, 0
    for e in frozen:
        opp = (
            make_policy_opponent_99(e["state_dict"], deterministic=True)
            if e["kind"] == "frozen_99"
            else make_policy_opponent_hybrid(e["state_dict"], deterministic=True)
        )
        for preset in PRESET_TACTIC_NAMES:
            w, cd, v, acc, jit = run_ep(opp, seed_base + 10_000 + ep_i, preset, False)
            pre_lg_w += int(w); pre_lg_n += 1; pre_ctrl.append(cd); pre_acc.append(acc); pre_jit.append(jit); viol += v
            ep_i += 1

    # 3) Random + live radar preemption (12 eps across 6 styles)
    rnd_acc_l, rnd_w, rnd_n = [], 0, 0
    for style in OPPONENT_STYLES:
        for _ in range(2):
            w, _, v, acc, _ = run_ep(make_opponent(style), seed_base + 20_000 + ep_i, None, True)
            rnd_w += int(w); rnd_n += 1; rnd_acc_l.append(acc); viol += v
            ep_i += 1

    # 4) Explicit No-Comms Fallback evaluation (0% radar comms, local <=6.5m vision, 4 presets x 3 styles = 12 eps)
    nc_cfg = MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=0.0)
    nc_env = RMUC2027SentryEnv(arena=arena, config=nc_cfg, seed=seed_base + 30_000)
    nc_w, nc_n, nc_acc_l = 0, 0, []
    for preset in PRESET_TACTIC_NAMES:
        for style in ("rush", "kite", "defend"):
            nc_env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
            obs, _ = nc_env.reset(seed=seed_base + 30_000 + ep_i, opponent_policy=make_opponent(style))
            aligned_nc, steps_nc = 0, 0
            while True:
                with torch.no_grad():
                    t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    logits, off_mean, _ = model(t)
                    act_id = int(torch.argmax(logits, dim=-1).item())
                    dx_n, dy_n = float(off_mean[0, 0].item()), float(off_mean[0, 1].item())
                obs, _, term, trunc, info = nc_env.step((act_id, dx_n, dy_n))
                steps_nc += 1
                aligned_nc += int(bool(info.get("semantic_aligned")))
                if term or trunc:
                    break
            b_a, r_a = nc_env.robots["blue_sentry"].alive, nc_env.robots["red_sentry"].alive
            w_nc = b_a if b_a != r_a else (
                (nc_env.red_base_hp <= 0.0)
                if (nc_env.blue_base_hp <= 0.0) != (nc_env.red_base_hp <= 0.0)
                else (nc_env.blue_control_score + nc_env.blue_mining_score) > (nc_env.red_control_score + nc_env.red_mining_score)
            )
            nc_w += int(w_nc); nc_n += 1; nc_acc_l.append(aligned_nc / max(1, steps_nc))
            viol += int(nc_env.restricted_zone_violations)
            ep_i += 1

    scr_wr = pre_scr_w / max(1, pre_scr_n)
    lg_wr = pre_lg_w / max(1, pre_lg_n)
    nc_wr = nc_w / max(1, nc_n)
    p_acc = float(np.mean(pre_acc))
    r_acc = float(np.mean(rnd_acc_l))
    nc_acc = float(np.mean(nc_acc_l))
    m_cd = float(np.mean(pre_ctrl))
    m_jit = float(np.mean(pre_jit))
    score = (
        0.30 * scr_wr + 0.30 * lg_wr + 0.15 * nc_wr + 0.10 * p_acc + 0.10 * r_acc + 0.05 * nc_acc
    ) * 100.0 + m_cd * 0.10 - m_jit * 8.0
    model.train()
    return {
        "eval_eps": pre_scr_n + pre_lg_n + rnd_n + nc_n,
        "pre_scr_wr": round(scr_wr, 4),
        "pre_lg_wr": round(lg_wr, 4),
        "nocomms_wr": round(nc_wr, 4),
        "pre_acc": round(p_acc, 4),
        "rnd_acc": round(r_acc, 4),
        "nocomms_acc": round(nc_acc, 4),
        "ctrl_diff": round(m_cd, 2),
        "jitter": round(m_jit, 4),
        "viol": viol,
        "score": round(score, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V8 Realistic-Physics Multi-Preset Universal Sentry Policy")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/v8_realistic_main"))
    parser.add_argument("--total-steps", type=int, default=1_500_000)
    parser.add_argument("--eval-every", type=int, default=150_000)
    parser.add_argument("--lr", type=float, default=1.0e-4)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--warm-start", type=str, default=str(DEFAULT_V7_CKPT))
    parser.add_argument("--no-warm-start", action="store_true")
    args = parser.parse_args()

    cfg = TrainV8Config(
        total_steps=args.total_steps,
        eval_every_steps=args.eval_every,
        lr=args.lr,
        seed=args.seed,
        warm_start=None if args.no_warm_start else args.warm_start,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_doc = {"config": asdict(cfg), "semantic_schema": semantic_schema_metadata()}
    (out_dir / "config.json").write_text(json.dumps(meta_doc, ensure_ascii=False, indent=2), encoding="utf-8")

    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)
    raw_arena = load_default_arena()

    match_cfg = MatchConfig.v8_realistic(domain_randomization=cfg.domain_randomization)
    env = RMUC2027SentryEnv(arena=raw_arena, config=match_cfg, seed=cfg.seed)
    model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=128)
    if cfg.warm_start and Path(cfg.warm_start).exists():
        ck = torch.load(cfg.warm_start, map_location="cpu", weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        if "offset_head.weight" in sd and sd["net.0.weight"].shape[1] == SEMANTIC_POLICY_OBS_DIM:
            model.load_state_dict(sd)
            print(f"Warm-started V8 (131-dim hybrid) directly from V7 checkpoint: {cfg.warm_start}", flush=True)
        else:
            model.warm_start_from_99dim(cfg.warm_start)
            print(f"Warm-started V8 (131-dim hybrid) from 99-dim checkpoint: {cfg.warm_start}", flush=True)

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
    for name, path in (("v6_best", DEFAULT_V6_CKPT), ("v7_best", DEFAULT_V7_CKPT)):
        if add_frozen_hybrid(pool, name, path):
            print(f"Loaded frozen 131-dim champion '{name}'", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    metrics_path = out_dir / "metrics.jsonl"

    def pick_opponent() -> Tuple[Optional[str], Callable]:
        if pool.entries and rng.random() < cfg.league_prob:
            idx, fn = pool.sample(rng)
            return str(pool.entries[idx]["name"]), fn
        return None, make_opponent(str(rng.choice(OPPONENT_STYLES)))

    def record_pool_result(opp_name: Optional[str], won: bool) -> None:
        if opp_name is None:
            return
        for idx, entry in enumerate(pool.entries):
            if entry["name"] == opp_name:
                pool.record(idx, won)
                return

    def reset_with_queue(ep_seed: int, opp_fn: Callable) -> Tuple[np.ndarray, float, int]:
        if rng.random() < cfg.random_queue_prob:
            env.set_semantic_queue("blue", build_randomized_queue("blue", rng))
        else:
            preset = str(rng.choice(PRESET_TACTIC_NAMES))
            env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        obs_arr, _ = env.reset(seed=ep_seed, opponent_policy=opp_fn)
        has_comms = env.team_has_radar_comms.get("blue", True)
        next_inj = float(rng.uniform(15.0, 35.0)) if (has_comms and rng.random() < cfg.mid_match_inject_prob) else 9999.0
        return obs_arr, next_inj, 0

    ep_counter = 0
    pool_idx, opp_fn = pick_opponent()
    obs, next_inject_t, inject_seq = reset_with_queue(cfg.seed + ep_counter, opp_fn)

    print(
        f"Starting V8 Realistic-Physics Universal Semantic PPO: total_steps={cfg.total_steps}, obs_dim={env.obs_dim}, "
        f"presets={PRESET_TACTIC_NAMES}, close_hit=75%, outpost=5.5m/36-39deg/85%@half-rate, "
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
    schema_meta = semantic_schema_metadata()

    while global_step < cfg.total_steps:
        model.eval()
        for step_i in range(R):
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
                clipped_off = torch.clamp(norm_dist.sample(), -1.0, 1.0)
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
                    b_a = env.robots["blue_sentry"].alive
                    r_a = env.robots["red_sentry"].alive
                    if b_a != r_a:
                        won = b_a
                    elif (env.blue_base_hp <= 0.0) != (env.red_base_hp <= 0.0):
                        won = env.red_base_hp <= 0.0
                    else:
                        won = (env.blue_control_score + env.blue_mining_score) > (
                            env.red_control_score + env.red_mining_score
                        )
                    record_pool_result(pool_idx, won)
                ep_counter += 1
                pool_idx, opp_fn = pick_opponent()
                obs, next_inject_t, inject_seq = reset_with_queue(cfg.seed + ep_counter, opp_fn)

        with torch.no_grad():
            _, _, last_val = model(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            last_v = float(last_val.item())

        adv = np.zeros(R, dtype=np.float32)
        last_gae = 0.0
        for i in reversed(range(R)):
            next_nt = 1.0 - done_buf[i]
            next_v = last_v if i == R - 1 else val_buf[i + 1]
            delta = rew_buf[i] + cfg.gamma * next_v * next_nt - val_buf[i]
            last_gae = delta + cfg.gamma * cfg.gae_lambda * next_nt * last_gae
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
                loss = pg_loss + cfg.vf_coef * v_loss - cfg.ent_coef * cat_dist.entropy().mean() - cfg.offset_ent_coef * norm_dist.entropy().sum(dim=-1).mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

        if global_step >= next_eval or global_step >= cfg.total_steps:
            ev = evaluate_v8_multi_preset(model, raw_arena, pool)
            sps = global_step / max(1e-6, time.perf_counter() - t_start)
            rec = {"step": global_step, "sps": round(sps, 1), **ev}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {global_step:7d}/{cfg.total_steps}] sps={sps:.1f} "
                f"pre_scr={ev['pre_scr_wr']:.3f} pre_lg={ev['pre_lg_wr']:.3f} nc={ev['nocomms_wr']:.3f} "
                f"pre_acc={ev['pre_acc']:.3f} rnd_acc={ev['rnd_acc']:.3f} "
                f"ctrl={ev['ctrl_diff']:+.1f} jit={ev['jitter']:.3f} viol={ev['viol']} score={ev['score']:.2f}",
                flush=True,
            )
            ckpt_payload = {
                "model": model.state_dict(),
                "step": global_step,
                "metrics": ev,
                "semantic_schema": schema_meta,
            }
            torch.save(ckpt_payload, out_dir / "latest_model.pt")
            if ev["score"] > best_score:
                best_score = ev["score"]
                torch.save(ckpt_payload, out_dir / "best_model.pt")
            pool.add_snapshot(f"v8_step_{global_step}", model)
            next_eval += cfg.eval_every_steps

    ts_out = out_dir / "sentry_policy_2027_v8_semantic.ts.pt"
    export_hybrid_policy_torchscript(out_dir / "best_model.pt", ts_out)
    print(f"V8 Realistic-Physics Universal training complete. Best score={best_score:.2f}, TorchScript exported to {ts_out}", flush=True)


if __name__ == "__main__":
    main()
