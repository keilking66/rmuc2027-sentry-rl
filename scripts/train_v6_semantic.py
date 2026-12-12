"""V6 Hierarchical Semantic-Queue PPO+PFSP Training for RMUC 2027 Sentry.

Upgrades over V5:
  - 131-dim observation: 99 base tactical obs + 32 radar SemanticQueue features
    (16-dim current active task + 16-dim next queued task preview).
  - Hybrid action space: discrete tactical action (0..10) + continuous local
    waypoint offset (dx_norm, dy_norm) in [-1, 1]^2 (mapped to +/-2.5m,
    snapped to navigable cell and filtered through R56/R57/R64 safety shield).
  - Warm-starts from V5 99-dim weights (`outputs/v5_league_main/best_model.pt`)
    into the first 99 input columns + hidden/actor/critic heads.
  - Full RMUC 2027 rules: dual infantry, 90% opening small rune (5s->45s 25% def),
    6.5m uniform range, 90% sentry target lock, domain randomization + 0.015 obs noise.
  - Trains with a mix of standard match queues and randomized semantic queues so
    the policy truly generalizes to arbitrary radar task sequences.
  - Evaluates win rate (scripted + frozen V2/V3/V4/V5 league champions) AND
    semantic command adherence (`cmd_acc`), then exports TorchScript on completion.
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
    OBS_DIM as BASE_OBS_DIM,
    SEMANTIC_POLICY_OBS_DIM,
    ActorCritic,
    HybridSemanticActorCritic,
    export_hybrid_policy_torchscript,
)
from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, TacticalAction, load_default_arena
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent
from rmuc2027_sim.semantic_queue import (
    DEFAULT_FALLBACK_CONTEXT,
    SEMANTIC_AGGRESSIONS,
    SEMANTIC_PRIORITIES,
    SEMANTIC_TACTICS,
    SemanticQueue,
    build_default_rmuc2027_queue,
)

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED_A_CKPT = ROOT / "outputs/v2_seedA_2027/best_model.pt"
DEFAULT_SEED_B_CKPT = ROOT / "outputs/v2_seedB_4227/best_model.pt"
DEFAULT_V3_CKPT = ROOT / "outputs/v3_league_main/best_model.pt"
DEFAULT_V4_CKPT = ROOT / "outputs/v4_league_main/best_model.pt"
DEFAULT_V5_CKPT = ROOT / "outputs/v5_league_main/best_model.pt"
NUM_ACTIONS = len(TacticalAction)


@dataclass
class TrainV6Config:
    total_steps: int = 1_500_000
    rollout_steps: int = 2048
    epochs: int = 4
    minibatch_size: int = 256
    lr: float = 1.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    offset_ent_coef: float = 0.005
    max_grad_norm: float = 0.5
    eval_every_steps: int = 150_000
    eval_episodes_per_style: int = 6
    eval_episodes_per_champion: int = 8
    league_prob: float = 0.55
    random_queue_prob: float = 0.50
    max_snapshots: int = 8
    seed: int = 2027
    domain_randomization: bool = True
    warm_start: Optional[str] = str(DEFAULT_V5_CKPT)


def build_randomized_queue(team: str, rng: np.random.Generator) -> SemanticQueue:
    """Build a randomized 3-4 item semantic queue so the policy learns to obey arbitrary radar tasks."""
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


def make_policy_opponent_99(state_dict: Dict[str, Any], deterministic: bool = False) -> Callable[[Dict[str, Any]], int]:
    """Wrap a frozen 99-dim V2/V3/V4/V5 checkpoint as an opponent inside the 131-dim env."""
    hidden = int(state_dict["net.0.weight"].shape[0])
    net = ActorCritic(obs_dim=BASE_OBS_DIM, act_dim=NUM_ACTIONS, hidden=hidden)
    net.load_state_dict(state_dict)
    net.eval()

    @torch.no_grad()
    def _policy(state: Dict[str, Any]) -> int:
        obs = state["enemy_obs"][:BASE_OBS_DIM]
        t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits, _ = net(t)
        if deterministic:
            return int(torch.argmax(logits, dim=-1).item())
        return int(Categorical(logits=logits).sample().item())

    return _policy


def make_policy_opponent_hybrid(
    state_dict: Dict[str, Any], deterministic: bool = False
) -> Callable[[Dict[str, Any]], Tuple[int, float, float]]:
    """Wrap a 131-dim HybridSemanticActorCritic snapshot as an opponent."""
    hidden = int(state_dict["net.0.weight"].shape[0])
    net = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=hidden)
    net.load_state_dict(state_dict)
    net.eval()

    @torch.no_grad()
    def _policy(state: Dict[str, Any]) -> Tuple[int, float, float]:
        obs = state["enemy_obs"]
        t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits, offset_mean, _ = net(t)
        if deterministic:
            act_id = int(torch.argmax(logits, dim=-1).item())
            dx_n, dy_n = float(offset_mean[0, 0].item()), float(offset_mean[0, 1].item())
            return act_id, dx_n, dy_n
        act_id = int(Categorical(logits=logits).sample().item())
        std = torch.exp(torch.clamp(net.offset_logstd, -3.0, 0.5))
        sample_off = torch.clamp(Normal(offset_mean, std).sample(), -1.0, 1.0)
        return act_id, float(sample_off[0, 0].item()), float(sample_off[0, 1].item())

    return _policy


class PFSPPool:
    def __init__(self, max_snapshots: int = 8) -> None:
        self.max_snapshots = max_snapshots
        self.entries: List[Dict[str, Any]] = []

    def add_frozen_99(self, name: str, ckpt_path: Path) -> bool:
        if not ckpt_path.exists():
            return False
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        self.entries.append(
            {
                "name": name,
                "kind": "frozen_99",
                "state_dict": copy.deepcopy(sd),
                "wins": 1.0,
                "games": 2.0,
            }
        )
        return True

    def add_snapshot(self, name: str, model: HybridSemanticActorCritic) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        self.entries.append(
            {
                "name": name,
                "kind": "snapshot_hybrid",
                "state_dict": sd,
                "wins": 1.0,
                "games": 2.0,
            }
        )
        snaps = [e for e in self.entries if e["kind"] == "snapshot_hybrid"]
        if len(snaps) > self.max_snapshots:
            oldest = snaps[0]
            self.entries.remove(oldest)

    def sample(self, rng: np.random.Generator) -> Tuple[int, Callable]:
        weights = np.array(
            [((1.0 - e["wins"] / max(1.0, e["games"])) ** 2) + 0.05 for e in self.entries],
            dtype=np.float64,
        )
        probs = weights / weights.sum()
        idx = int(rng.choice(len(self.entries), p=probs))
        e = self.entries[idx]
        if e["kind"] == "frozen_99":
            return idx, make_policy_opponent_99(e["state_dict"], deterministic=False)
        return idx, make_policy_opponent_hybrid(e["state_dict"], deterministic=False)

    def record(self, idx: int, won: bool) -> None:
        self.entries[idx]["games"] += 1.0
        if won:
            self.entries[idx]["wins"] += 1.0


def evaluate_policy(
    model: HybridSemanticActorCritic,
    arena: Any,
    pool: PFSPPool,
    cfg: TrainV6Config,
    seed_base: int = 900_000,
) -> Dict[str, float]:
    model.eval()
    eval_cfg = MatchConfig(
        domain_randomization=False,
        enable_second_infantry=True,
        opening_rune_probability=0.90,
        enable_semantic_queue=True,
    )
    env = RMUC2027SentryEnv(arena=arena, config=eval_cfg, seed=seed_base)

    def run_episode(opp_policy: Callable, ep_seed: int, use_rand_queue: bool) -> Tuple[bool, float, float, int, float]:
        ep_rng = np.random.default_rng(ep_seed + 77)
        if use_rand_queue:
            env.set_semantic_queue("blue", build_randomized_queue("blue", ep_rng))
        else:
            env.set_semantic_queue("blue", build_default_rmuc2027_queue("blue"))
        obs, _ = env.reset(seed=ep_seed, opponent_policy=opp_policy)
        aligned_steps = 0
        total_steps = 0
        while True:
            with torch.no_grad():
                t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, offset_mean, _ = model(t)
                act_id = int(torch.argmax(logits, dim=-1).item())
                dx_n, dy_n = float(offset_mean[0, 0].item()), float(offset_mean[0, 1].item())
            obs, _, term, trunc, info = env.step((act_id, dx_n, dy_n))
            total_steps += 1
            if info.get("semantic_aligned"):
                aligned_steps += 1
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
        mine_diff = env.blue_mining_score - env.red_mining_score
        viol = int(env.restricted_zone_violations)
        cmd_acc = aligned_steps / max(1, total_steps)
        return won, ctrl_diff, mine_diff, viol, cmd_acc

    scr_wins = 0
    scr_total = 0
    ctrl_diffs, mine_diffs, cmd_accs = [], [], []
    total_viol = 0

    ep_idx = 0
    for style in OPPONENT_STYLES:
        opp = make_opponent(style)
        for k in range(cfg.eval_episodes_per_style):
            won, cd, md, v, acc = run_episode(opp, seed_base + ep_idx, use_rand_queue=(k % 2 == 1))
            scr_wins += int(won)
            scr_total += 1
            ctrl_diffs.append(cd)
            mine_diffs.append(md)
            cmd_accs.append(acc)
            total_viol += v
            ep_idx += 1

    frozen_entries = [e for e in pool.entries if e["kind"] == "frozen_99"]
    lg_wins = 0
    lg_total = 0
    for e in frozen_entries:
        opp = make_policy_opponent_99(e["state_dict"], deterministic=True)
        for k in range(cfg.eval_episodes_per_champion):
            won, cd, md, v, acc = run_episode(opp, seed_base + 10_000 + ep_idx, use_rand_queue=(k % 2 == 1))
            lg_wins += int(won)
            lg_total += 1
            ctrl_diffs.append(cd)
            mine_diffs.append(md)
            cmd_accs.append(acc)
            total_viol += v
            ep_idx += 1

    scr_wr = scr_wins / max(1, scr_total)
    lg_wr = lg_wins / max(1, lg_total)
    cmd_acc = float(np.mean(cmd_accs)) if cmd_accs else 0.0
    mean_cd = float(np.mean(ctrl_diffs)) if ctrl_diffs else 0.0
    mean_md = float(np.mean(mine_diffs)) if mine_diffs else 0.0
    # Model selection score combines win rate, semantic command obedience, and objective diffs
    score = (0.40 * scr_wr + 0.45 * lg_wr + 0.15 * cmd_acc) * 100.0 + mean_cd * 0.15 + mean_md * 0.25
    model.train()
    return {
        "eval_eps": scr_total + lg_total,
        "scr_wr": scr_wr,
        "lg_wr": lg_wr,
        "cmd_acc": cmd_acc,
        "ctrl_diff": mean_cd,
        "mine_diff": mean_md,
        "viol": total_viol,
        "score": score,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V6 Hybrid Semantic-Queue PPO Sentry Policy")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/v6_semantic_main"))
    parser.add_argument("--total-steps", type=int, default=1_500_000)
    parser.add_argument("--eval-every", type=int, default=150_000)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--warm-start", type=str, default=str(DEFAULT_V5_CKPT))
    parser.add_argument("--no-warm-start", action="store_true")
    args = parser.parse_args()

    cfg = TrainV6Config(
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

    match_cfg = MatchConfig(
        domain_randomization=cfg.domain_randomization,
        enable_second_infantry=True,
        opening_rune_probability=0.90,
        enable_semantic_queue=True,
    )
    env = RMUC2027SentryEnv(arena=arena, config=match_cfg, seed=cfg.seed)
    model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=128)
    if cfg.warm_start and Path(cfg.warm_start).exists():
        model.warm_start_from_99dim(cfg.warm_start)
        print(f"Warm-started V6 hybrid policy (131-dim) from 99-dim checkpoint: {cfg.warm_start}", flush=True)

    pool = PFSPPool(max_snapshots=cfg.max_snapshots)
    for name, path in (
        ("v2_seedA", DEFAULT_SEED_A_CKPT),
        ("v2_seedB", DEFAULT_SEED_B_CKPT),
        ("v3_best", DEFAULT_V3_CKPT),
        ("v4_best", DEFAULT_V4_CKPT),
        ("v5_best", DEFAULT_V5_CKPT),
    ):
        if pool.add_frozen_99(name, path):
            print(f"Loaded frozen 99-dim champion '{name}' from {path}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    metrics_path = out_dir / "metrics.jsonl"

    def pick_episode_opponent() -> Tuple[Optional[int], Callable]:
        if pool.entries and rng.random() < cfg.league_prob:
            return pool.sample(rng)
        style = str(rng.choice(OPPONENT_STYLES))
        return None, make_opponent(style)

    def reset_with_queue(ep_seed: int, opp_fn: Callable) -> np.ndarray:
        if rng.random() < cfg.random_queue_prob:
            env.set_semantic_queue("blue", build_randomized_queue("blue", rng))
        else:
            env.set_semantic_queue("blue", build_default_rmuc2027_queue("blue"))
        obs_arr, _ = env.reset(seed=ep_seed, opponent_policy=opp_fn)
        return obs_arr

    ep_counter = 0
    pool_idx, opp_fn = pick_episode_opponent()
    obs = reset_with_queue(cfg.seed + ep_counter, opp_fn)

    print(
        f"Starting V6 Hybrid Semantic-Queue PPO: total_steps={cfg.total_steps}, obs_dim={env.obs_dim}, "
        f"lr={cfg.lr}, domain_rand={cfg.domain_randomization}, frozen_champions={len(pool.entries)}, "
        f"out_dir={out_dir}",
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
                obs = reset_with_queue(cfg.seed + ep_counter, opp_fn)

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

        # Linear LR anneal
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
            ev = evaluate_policy(model, arena, pool, cfg)
            sps = global_step / max(1e-6, time.perf_counter() - t_start)
            rec = {"step": global_step, "sps": round(sps, 1), **ev}
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            print(
                f"[step {global_step:7d}/{cfg.total_steps}] sps={sps:.1f} eval_eps={ev['eval_eps']} "
                f"scr_wr={ev['scr_wr']:.3f} lg_wr={ev['lg_wr']:.3f} cmd_acc={ev['cmd_acc']:.3f} "
                f"ctrl_diff={ev['ctrl_diff']:+.2f} viol={ev['viol']} score={ev['score']:.2f}",
                flush=True,
            )
            torch.save({"model": model.state_dict(), "step": global_step, "metrics": ev}, out_dir / "latest_model.pt")
            if ev["score"] > best_score:
                best_score = ev["score"]
                torch.save({"model": model.state_dict(), "step": global_step, "metrics": ev}, out_dir / "best_model.pt")
            pool.add_snapshot(f"v6_step_{global_step}", model)
            next_eval += cfg.eval_every_steps

    ts_out = out_dir / "sentry_policy_2027_v6_semantic.ts.pt"
    export_hybrid_policy_torchscript(out_dir / "best_model.pt", ts_out)
    print(f"V6 Hybrid Semantic training complete. Best score={best_score:.2f}, TorchScript exported to {ts_out}", flush=True)


if __name__ == "__main__":
    main()
