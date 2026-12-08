"""Long-horizon 2M-step CPU PPO + True PFSP Self-Play training for RMUC 2027 Sentry."""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

# Strictly enforce CPU-only, 4-thread execution before importing torch/numpy
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

torch.set_num_threads(4)

from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, TacticalAction, load_default_arena
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent

NUM_ACTIONS = len(TacticalAction)


@dataclass
class TrainConfig:
    total_steps: int = 2_000_000
    rollout_steps: int = 2048
    epochs: int = 4
    minibatch_size: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    max_grad_norm: float = 0.5
    eval_every_steps: int = 100_000
    eval_episodes_per_style: int = 10
    self_play_prob: float = 0.35
    max_snapshots: int = 10
    seed: int = 2027
    domain_randomization: bool = False


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: np.ndarray, deterministic: bool = False) -> tuple[int, float, float]:
        t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits, value = self.forward(t)
        dist = Categorical(logits=logits)
        action = int(torch.argmax(logits, dim=-1).item()) if deterministic else int(dist.sample().item())
        logp = float(dist.log_prob(torch.tensor(action)).item())
        return action, logp, float(value.item())


@dataclass
class PFSPSnapshot:
    step: int
    state_dict: dict[str, torch.Tensor]
    wins: float = 0.5
    games: float = 1.0

    @property
    def win_rate(self) -> float:
        return self.wins / max(self.games, 1e-6)


def make_snapshot_opponent(
    state_dict: dict[str, torch.Tensor],
    obs_dim: int,
    act_dim: int,
    call_counter: list[int] | None = None,
) -> Callable[[dict[str, Any]], int]:
    snap = ActorCritic(obs_dim, act_dim)
    snap.load_state_dict(state_dict)
    snap.eval()

    def _policy(state: dict[str, Any]) -> int:
        obs = state.get("enemy_obs")
        if obs is None:
            raise KeyError("state['enemy_obs'] is missing; true self-play requires mirrored enemy_obs")
        if call_counter is not None:
            call_counter[0] += 1
        action, _, _ = snap.act(np.asarray(obs, dtype=np.float32), deterministic=False)
        return action

    return _policy


def evaluate_policy(
    act_fn: Callable[[np.ndarray], int],
    episodes_per_style: int = 10,
    base_seed: int = 90000,
) -> dict[str, Any]:
    """True Blue-side evaluation across all 4 scripted opponent styles."""
    arena = load_default_arena()
    eval_cfg = MatchConfig(domain_randomization=False)
    per_style: dict[str, Any] = {}
    total_wins = 0
    total_eps = 0
    total_returns: list[float] = []
    total_controls: list[float] = []
    total_violations = 0

    for s_idx, style in enumerate(OPPONENT_STYLES):
        wins = 0
        returns: list[float] = []
        controls: list[float] = []
        violations = 0
        for ep in range(episodes_per_style):
            seed = base_seed + s_idx * 1000 + ep
            env = RMUC2027SentryEnv(
                arena=arena,
                config=eval_cfg,
                opponent_policy=make_opponent(style),
                seed=seed,
            )
            obs, _ = env.reset(seed=seed)
            done = False
            ep_ret = 0.0
            info: dict[str, Any] = {}
            while not done:
                action = act_fn(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += float(reward)
                done = terminated or truncated

            blue_alive = bool(env.robots["blue_sentry"].alive)
            red_alive = bool(env.robots["red_sentry"].alive)
            ctrl_diff = float(info.get("blue_control_score", 0.0)) - float(
                info.get("red_control_score", 0.0)
            )
            win = blue_alive and ((not red_alive) or (ctrl_diff >= 0.0))

            wins += int(win)
            returns.append(ep_ret)
            controls.append(ctrl_diff)
            violations += int(info.get("restricted_zone_violations", 0))

        per_style[style] = {
            "win_rate": wins / max(episodes_per_style, 1),
            "mean_return": float(np.mean(returns)),
            "mean_control_diff": float(np.mean(controls)),
            "violations": violations,
        }
        total_wins += wins
        total_eps += episodes_per_style
        total_returns.extend(returns)
        total_controls.extend(controls)
        total_violations += violations

    return {
        "overall_win_rate": total_wins / max(total_eps, 1),
        "overall_mean_return": float(np.mean(total_returns)),
        "overall_mean_control_diff": float(np.mean(total_controls)),
        "total_violations": total_violations,
        "per_style": per_style,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Long-horizon CPU PPO + PFSP Self-Play trainer")
    parser.add_argument("--seed", type=int, default=2027, help="Random seed")
    parser.add_argument("--total-steps", type=int, default=2_000_000, help="Total 2 Hz environment steps")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/zwz666/rmuc2027_sentry_rl/outputs/v2_long",
        help="Output directory for checkpoints and metrics.jsonl",
    )
    parser.add_argument(
        "--domain-rand",
        action="store_true",
        help="Enable per-episode domain randomization in MatchConfig",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainConfig(
        total_steps=args.total_steps,
        seed=args.seed,
        domain_randomization=args.domain_rand,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    arena = load_default_arena()
    match_cfg = MatchConfig(domain_randomization=cfg.domain_randomization)
    env = RMUC2027SentryEnv(
        arena=arena,
        config=match_cfg,
        opponent_policy=make_opponent("rush"),
        seed=cfg.seed,
    )
    obs, _ = env.reset(seed=cfg.seed)
    obs_dim = int(obs.shape[0])
    act_dim = NUM_ACTIONS

    model = ActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    snapshots: list[PFSPSnapshot] = []
    active_snap_idx: int | None = None
    self_play_episodes = 0
    self_play_steps_counter = [0]

    def add_snapshot(cur_step: int) -> None:
        sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        snapshots.append(PFSPSnapshot(step=cur_step, state_dict=sd))
        if len(snapshots) > cfg.max_snapshots:
            snapshots.pop(0)

    def sample_opponent() -> tuple[Callable[[dict[str, Any]], int], int | None]:
        nonlocal self_play_episodes
        if snapshots and rng.random() < cfg.self_play_prob:
            # True PFSP weighting: prioritize harder historical snapshots
            weights = np.array([(1.0 - s.win_rate) ** 2 + 0.05 for s in snapshots], dtype=np.float64)
            probs = weights / weights.sum()
            idx = int(rng.choice(len(snapshots), p=probs))
            self_play_episodes += 1
            return make_snapshot_opponent(
                snapshots[idx].state_dict,
                obs_dim,
                act_dim,
                call_counter=self_play_steps_counter,
            ), idx
        style = OPPONENT_STYLES[int(rng.integers(0, len(OPPONENT_STYLES)))]
        return make_opponent(style), None

    # Seed initial snapshot so self-play can begin as soon as episodes turn over
    add_snapshot(0)

    best_score = -1e9
    t0 = time.perf_counter()
    step = 0
    next_eval = cfg.eval_every_steps
    ep_idx = 0

    obs_buf = np.zeros((cfg.rollout_steps, obs_dim), dtype=np.float32)
    act_buf = np.zeros(cfg.rollout_steps, dtype=np.int64)
    logp_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    rew_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    done_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    val_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)

    print(
        f"Starting PPO+PFSP training: total_steps={cfg.total_steps}, seed={cfg.seed}, "
        f"domain_rand={cfg.domain_randomization}, out_dir={out_dir}",
        flush=True,
    )

    while step < cfg.total_steps:
        frac = max(0.1, 1.0 - step / cfg.total_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cfg.lr * frac

        for t in range(cfg.rollout_steps):
            action, logp, val = model.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            obs_buf[t] = obs
            act_buf[t] = action
            logp_buf[t] = logp
            rew_buf[t] = reward
            done_buf[t] = float(done)
            val_buf[t] = val

            obs = next_obs
            step += 1
            if done:
                # Update PFSP win-rate stats if this episode was against a snapshot
                if active_snap_idx is not None and active_snap_idx < len(snapshots):
                    blue_alive = bool(env.robots["blue_sentry"].alive)
                    red_alive = bool(env.robots["red_sentry"].alive)
                    ctrl_diff = float(info.get("blue_control_score", 0.0)) - float(
                        info.get("red_control_score", 0.0)
                    )
                    won = blue_alive and ((not red_alive) or (ctrl_diff >= 0.0))
                    snapshots[active_snap_idx].games += 1.0
                    snapshots[active_snap_idx].wins += 1.0 if won else 0.0

                ep_idx += 1
                opp_fn, active_snap_idx = sample_opponent()
                env.opponent_policy = opp_fn
                obs, _ = env.reset(seed=cfg.seed + ep_idx)

        with torch.no_grad():
            _, last_val = model.forward(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
            last_v = float(last_val.item())

        adv = np.zeros(cfg.rollout_steps, dtype=np.float32)
        gae = 0.0
        for t in reversed(range(cfg.rollout_steps)):
            next_v = last_v if t == cfg.rollout_steps - 1 else val_buf[t + 1]
            mask = 1.0 - done_buf[t]
            delta = rew_buf[t] + cfg.gamma * next_v * mask - val_buf[t]
            gae = delta + cfg.gamma * cfg.gae_lambda * mask * gae
            adv[t] = gae
        ret = adv + val_buf
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)

        obs_t = torch.as_tensor(obs_buf)
        act_t = torch.as_tensor(act_buf)
        logp_t = torch.as_tensor(logp_buf)
        adv_t = torch.as_tensor(adv)
        ret_t = torch.as_tensor(ret)

        idxs = np.arange(cfg.rollout_steps)
        for _ in range(cfg.epochs):
            rng.shuffle(idxs)
            for start in range(0, cfg.rollout_steps, cfg.minibatch_size):
                mb = idxs[start : start + cfg.minibatch_size]
                logits, values = model.forward(obs_t[mb])
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(act_t[mb])
                ratio = torch.exp(new_logp - logp_t[mb])
                pg1 = ratio * adv_t[mb]
                pg2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * adv_t[mb]
                pg_loss = -torch.min(pg1, pg2).mean()
                vf_loss = 0.5 * ((values - ret_t[mb]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pg_loss + cfg.vf_coef * vf_loss - cfg.ent_coef * ent

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                optimizer.step()

        if step >= next_eval or step >= cfg.total_steps:
            elapsed = time.perf_counter() - t0
            ev = evaluate_policy(
                lambda o: model.act(o, deterministic=True)[0],
                episodes_per_style=cfg.eval_episodes_per_style,
                base_seed=90000,
            )
            score = (
                ev["overall_win_rate"] * 100.0
                + ev["overall_mean_control_diff"] * 0.2
                + ev["overall_mean_return"] * 0.1
            )
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 1),
                "sps": round(step / max(elapsed, 1e-6), 1),
                "score": round(score, 3),
                "self_play_episodes": self_play_episodes,
                "self_play_enemy_obs_calls": self_play_steps_counter[0],
                "num_snapshots": len(snapshots),
                "eval": ev,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            print(
                f"[step {step:>7d}/{cfg.total_steps}] sps={rec['sps']:.1f} "
                f"win={ev['overall_win_rate']:.3f} ctrl_diff={ev['overall_mean_control_diff']:+.2f} "
                f"ret={ev['overall_mean_return']:.2f} score={score:.2f} "
                f"viol={ev['total_violations']} sp_eps={self_play_episodes} "
                f"sp_calls={self_play_steps_counter[0]}",
                flush=True,
            )

            ckpt = {
                "model": model.state_dict(),
                "step": step,
                "score": score,
                "config": asdict(cfg),
            }
            torch.save(ckpt, out_dir / "latest_model.pt")
            if score > best_score:
                best_score = score
                torch.save(ckpt, out_dir / "best_model.pt")

            add_snapshot(step)
            next_eval += cfg.eval_every_steps

    print(f"Training complete. Best score={best_score:.2f}, saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
