"""V4 League CPU PPO + PFSP training for RMUC 2027 Sentry.

Upgrades over V3:
  - Trains on V4 anti-camping environment (120 HP supply cap + 20s cooldown + supply camp penalty,
    stronger Battlefield Control & Heavy Robot mining-disruption shaping, +5/-5 terminal score bonus).
  - Loads ALL 3 frozen past champions into the PFSP League pool:
      * outputs/v2_seedA_2027/best_model.pt
      * outputs/v2_seedB_4227/best_model.pt
      * outputs/v3_league_main/best_model.pt
    alongside up to 10 rolling V4 PFSP snapshots.
  - Sampling: 55% PFSP League ((1 - win_rate)^2 + 0.05) + 45% 6 scripted opponent styles.
  - Evaluates every 175k steps on 72 held-out episodes:
      * 36 scripted episodes (6 styles x 6 eps)
      * 36 frozen champion episodes (3 champions x 12 eps)
  - Model selection score:
      (0.45 * scr_wr + 0.55 * lg_wr) * 100 + ctrl_diff * 0.20 + mining_diff * 0.50
"""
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

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SEED_A_CKPT = ROOT / "outputs/v2_seedA_2027/best_model.pt"
DEFAULT_SEED_B_CKPT = ROOT / "outputs/v2_seedB_4227/best_model.pt"
DEFAULT_V3_CKPT = ROOT / "outputs/v3_league_main/best_model.pt"
DEFAULT_V4_CKPT = ROOT / "outputs/v4_league_main/best_model.pt"
NUM_ACTIONS = len(TacticalAction)


@dataclass
class TrainV4Config:
    total_steps: int = 2_000_000
    rollout_steps: int = 2048
    epochs: int = 4
    minibatch_size: int = 256
    lr: float = 1.5e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    max_grad_norm: float = 0.5
    eval_every_steps: int = 175_000
    eval_episodes_per_style: int = 6
    eval_episodes_per_champion: int = 12
    league_prob: float = 0.55
    max_snapshots: int = 10
    seed: int = 2027
    domain_randomization: bool = True
    warm_start: str | None = None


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
class PFSPMember:
    name: str
    step: int
    model: ActorCritic
    frozen: bool = False
    wins: float = 0.5
    games: float = 1.0

    @property
    def win_rate(self) -> float:
        return self.wins / max(self.games, 1e-6)


def resolve_ckpt_path(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.exists():
        return p
    alt = ROOT / p
    if alt.exists():
        return alt
    return p


def load_actor_critic_from_ckpt(
    ckpt_path: Path,
    obs_dim: int,
    act_dim: int,
) -> ActorCritic:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    hidden = int(state_dict["net.0.weight"].shape[0]) if "net.0.weight" in state_dict else 128
    inferred_obs = int(state_dict["net.0.weight"].shape[1]) if "net.0.weight" in state_dict else obs_dim
    inferred_act = int(state_dict["actor.weight"].shape[0]) if "actor.weight" in state_dict else act_dim
    if inferred_obs != obs_dim or inferred_act != act_dim:
        raise ValueError(
            f"Checkpoint {ckpt_path} shape mismatch: expected obs_dim={obs_dim}, act_dim={act_dim}, "
            f"got obs_dim={inferred_obs}, act_dim={inferred_act}"
        )
    net = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    net.load_state_dict(state_dict)
    net.eval()
    return net


def make_model_opponent(
    net: ActorCritic,
    deterministic: bool = False,
    call_counter: list[int] | None = None,
) -> Callable[[dict[str, Any]], int]:
    net.eval()

    def _policy(state: dict[str, Any]) -> int:
        obs = state.get("enemy_obs")
        if obs is None:
            raise KeyError("state['enemy_obs'] is missing; league self-play requires mirrored enemy_obs")
        if call_counter is not None:
            call_counter[0] += 1
        action, _, _ = net.act(np.asarray(obs, dtype=np.float32), deterministic=deterministic)
        return action

    return _policy


def _compute_blue_win(env: RMUC2027SentryEnv, info: dict[str, Any]) -> bool:
    blue_alive = bool(env.robots["blue_sentry"].alive)
    red_alive = bool(env.robots["red_sentry"].alive)
    if blue_alive and not red_alive:
        return True
    if not blue_alive and red_alive:
        return False
    if env.red_base_hp <= 0.0 < env.blue_base_hp:
        return True
    if env.blue_base_hp <= 0.0 < env.red_base_hp:
        return False
    blue_total = float(info.get("blue_control_score", 0.0)) + float(info.get("blue_mining_score", 0.0))
    red_total = float(info.get("red_control_score", 0.0)) + float(info.get("red_mining_score", 0.0))
    return blue_alive and (blue_total > red_total)


def _run_eval_episode(
    arena: Any,
    eval_cfg: MatchConfig,
    act_fn: Callable[[np.ndarray], int],
    opp_fn: Callable[[dict[str, Any]], int],
    seed: int,
) -> dict[str, Any]:
    env = RMUC2027SentryEnv(
        arena=arena,
        config=eval_cfg,
        opponent_policy=opp_fn,
        seed=seed,
    )
    obs, _ = env.reset(seed=seed)
    done = False
    ep_ret = 0.0
    ep_steps = 0
    retreat_steps = 0
    info: dict[str, Any] = {}
    while not done:
        action = act_fn(obs)
        if action == int(TacticalAction.RETREAT_TO_SUPPLY):
            retreat_steps += 1
        ep_steps += 1
        obs, reward, terminated, truncated, info = env.step(action)
        ep_ret += float(reward)
        done = terminated or truncated

    ctrl_diff = float(info.get("blue_control_score", 0.0)) - float(
        info.get("red_control_score", 0.0)
    )
    mining_diff = float(info.get("blue_mining_score", 0.0)) - float(
        info.get("red_mining_score", 0.0)
    )
    win = _compute_blue_win(env, info)
    return {
        "win": int(win),
        "return": ep_ret,
        "ctrl_diff": ctrl_diff,
        "mining_diff": mining_diff,
        "retreat_share": retreat_steps / max(ep_steps, 1),
        "violations": int(info.get("restricted_zone_violations", 0)),
    }


def evaluate_v4_league(
    act_fn: Callable[[np.ndarray], int],
    frozen_champions: list[PFSPMember],
    episodes_per_style: int = 6,
    episodes_per_champion: int = 12,
    base_seed: int = 90000,
) -> dict[str, Any]:
    """Evaluate on 72 held-out episodes: 6 scripted styles x 6 eps + 12 eps vs each of 3 frozen champions."""
    arena = load_default_arena()
    eval_cfg = MatchConfig(domain_randomization=False, enable_second_infantry=True, opening_rune_probability=0.90)

    per_style: dict[str, Any] = {}
    scripted_wins = 0
    scripted_eps = 0
    all_returns: list[float] = []
    all_controls: list[float] = []
    all_mining: list[float] = []
    all_retreat_shares: list[float] = []
    total_violations = 0

    for s_idx, style in enumerate(OPPONENT_STYLES):
        wins = 0
        returns: list[float] = []
        controls: list[float] = []
        minings: list[float] = []
        retreats: list[float] = []
        violations = 0
        for ep in range(episodes_per_style):
            res = _run_eval_episode(
                arena=arena,
                eval_cfg=eval_cfg,
                act_fn=act_fn,
                opp_fn=make_opponent(style),
                seed=base_seed + s_idx * 1000 + ep,
            )
            wins += res["win"]
            returns.append(res["return"])
            controls.append(res["ctrl_diff"])
            minings.append(res["mining_diff"])
            retreats.append(res["retreat_share"])
            violations += res["violations"]

        per_style[style] = {
            "episodes": episodes_per_style,
            "win_rate": wins / max(episodes_per_style, 1),
            "mean_return": float(np.mean(returns)),
            "mean_control_diff": float(np.mean(controls)),
            "mean_mining_diff": float(np.mean(minings)),
            "mean_abs_mining_diff": float(np.mean(np.abs(minings))),
            "mean_retreat_share": float(np.mean(retreats)),
            "violations": violations,
        }
        scripted_wins += wins
        scripted_eps += episodes_per_style
        all_returns.extend(returns)
        all_controls.extend(controls)
        all_mining.extend(minings)
        all_retreat_shares.extend(retreats)
        total_violations += violations

    per_league: dict[str, Any] = {}
    league_wins = 0
    league_eps = 0
    for c_idx, champ in enumerate(frozen_champions):
        wins = 0
        returns = []
        controls = []
        minings = []
        retreats = []
        violations = 0
        champ_opp = make_model_opponent(champ.model, deterministic=True)
        for ep in range(episodes_per_champion):
            res = _run_eval_episode(
                arena=arena,
                eval_cfg=eval_cfg,
                act_fn=act_fn,
                opp_fn=champ_opp,
                seed=base_seed + 6000 + c_idx * 1000 + ep,
            )
            wins += res["win"]
            returns.append(res["return"])
            controls.append(res["ctrl_diff"])
            minings.append(res["mining_diff"])
            retreats.append(res["retreat_share"])
            violations += res["violations"]

        per_league[champ.name] = {
            "episodes": episodes_per_champion,
            "win_rate": wins / max(episodes_per_champion, 1),
            "mean_return": float(np.mean(returns)),
            "mean_control_diff": float(np.mean(controls)),
            "mean_mining_diff": float(np.mean(minings)),
            "mean_abs_mining_diff": float(np.mean(np.abs(minings))),
            "mean_retreat_share": float(np.mean(retreats)),
            "violations": violations,
        }
        league_wins += wins
        league_eps += episodes_per_champion
        all_returns.extend(returns)
        all_controls.extend(controls)
        all_mining.extend(minings)
        all_retreat_shares.extend(retreats)
        total_violations += violations

    total_eps = scripted_eps + league_eps
    total_wins = scripted_wins + league_wins
    scripted_wr = scripted_wins / max(scripted_eps, 1)
    league_wr = league_wins / max(league_eps, 1) if league_eps > 0 else scripted_wr

    return {
        "total_episodes": total_eps,
        "overall_win_rate": total_wins / max(total_eps, 1),
        "scripted_win_rate": scripted_wr,
        "league_win_rate": league_wr,
        "overall_mean_return": float(np.mean(all_returns)) if all_returns else 0.0,
        "overall_mean_control_diff": float(np.mean(all_controls)) if all_controls else 0.0,
        "overall_mean_mining_diff": float(np.mean(all_mining)) if all_mining else 0.0,
        "overall_mean_abs_mining_diff": float(np.mean(np.abs(all_mining))) if all_mining else 0.0,
        "overall_retreat_share": float(np.mean(all_retreat_shares)) if all_retreat_shares else 0.0,
        "total_violations": total_violations,
        "per_style": per_style,
        "per_league": per_league,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V4 League CPU PPO + PFSP trainer for RMUC 2027 Sentry")
    parser.add_argument("--seed", type=int, default=2027, help="Random seed")
    parser.add_argument("--total-steps", type=int, default=3_500_000, help="Total 2 Hz environment steps")
    parser.add_argument(
        "--eval-every",
        type=int,
        default=175_000,
        help="Evaluate on 72 held-out episodes every N steps",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(ROOT / "outputs/v5_league_main"),
        help="Output directory for checkpoints and metrics.jsonl",
    )
    parser.add_argument(
        "--domain-rand",
        action="store_true",
        help="Enable per-episode domain randomization + Sim2Real obs noise in MatchConfig",
    )
    parser.add_argument(
        "--warm-start",
        type=str,
        default=None,
        help="Optional checkpoint path (e.g. outputs/v2_seedB_4227/best_model.pt) to initialize weights",
    )
    parser.add_argument(
        "--seed-a-ckpt",
        type=str,
        default=str(DEFAULT_SEED_A_CKPT),
        help="Path to frozen V2 seedA_2027 champion checkpoint",
    )
    parser.add_argument(
        "--seed-b-ckpt",
        type=str,
        default=str(DEFAULT_SEED_B_CKPT),
        help="Path to frozen V2 seedB_4227 champion checkpoint",
    )
    parser.add_argument(
        "--v3-ckpt",
        type=str,
        default=str(DEFAULT_V4_CKPT),
        help="Path to frozen V3 league_main champion checkpoint",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = TrainV4Config(
        total_steps=args.total_steps,
        eval_every_steps=args.eval_every,
        seed=args.seed,
        domain_randomization=args.domain_rand,
        warm_start=args.warm_start,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    arena = load_default_arena()
    match_cfg = MatchConfig(domain_randomization=cfg.domain_randomization, enable_second_infantry=True, opening_rune_probability=0.90)
    env = RMUC2027SentryEnv(
        arena=arena,
        config=match_cfg,
        opponent_policy=make_opponent(OPPONENT_STYLES[0]),
        seed=cfg.seed,
    )
    obs_dim = env.observation_dim
    act_dim = NUM_ACTIONS
    assert obs_dim == 99 and act_dim == 11, f"Expected obs_dim=99, act_dim=11, got ({obs_dim}, {act_dim})"

    model = ActorCritic(obs_dim, act_dim)
    if cfg.warm_start:
        ws_path = resolve_ckpt_path(cfg.warm_start)
        ws_net = load_actor_critic_from_ckpt(ws_path, obs_dim, act_dim)
        model.load_state_dict(ws_net.state_dict())
        print(f"Warm-started policy from {ws_path}", flush=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    # Load ALL 3 frozen past champions into the PFSP League pool
    frozen_champions: list[PFSPMember] = []
    for champ_name, ckpt_arg in (
        ("v2_seedA_2027", args.seed_a_ckpt),
        ("v2_seedB_4227", args.seed_b_ckpt),
        ("v3_league_main", args.v3_ckpt),
    ):
        c_path = resolve_ckpt_path(ckpt_arg)
        if not c_path.exists():
            raise FileNotFoundError(f"Required frozen League champion checkpoint not found: {c_path}")
        champ_net = load_actor_critic_from_ckpt(c_path, obs_dim, act_dim)
        frozen_champions.append(PFSPMember(name=champ_name, step=-1, model=champ_net, frozen=True))
        print(f"Loaded frozen League champion '{champ_name}' from {c_path}", flush=True)

    rolling_snapshots: list[PFSPMember] = []
    league_episodes = 0
    scripted_episodes = 0
    league_steps_counter = [0]

    def add_snapshot(cur_step: int) -> None:
        snap_net = ActorCritic(obs_dim, act_dim)
        snap_net.load_state_dict({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
        snap_net.eval()
        rolling_snapshots.append(
            PFSPMember(name=f"v4_snap_{cur_step}", step=cur_step, model=snap_net, frozen=False)
        )
        if len(rolling_snapshots) > cfg.max_snapshots:
            rolling_snapshots.pop(0)

    def sample_opponent() -> tuple[Callable[[dict[str, Any]], int], PFSPMember | None]:
        nonlocal league_episodes, scripted_episodes
        league_pool = frozen_champions + rolling_snapshots
        if league_pool and rng.random() < cfg.league_prob:
            # PFSP weighting: prioritize harder frozen past champions + rolling V4 snapshots
            weights = np.array(
                [(1.0 - m.win_rate) ** 2 + 0.05 for m in league_pool],
                dtype=np.float64,
            )
            probs = weights / weights.sum()
            member = league_pool[int(rng.choice(len(league_pool), p=probs))]
            league_episodes += 1
            return (
                make_model_opponent(
                    member.model,
                    deterministic=False,
                    call_counter=league_steps_counter,
                ),
                member,
            )
        style = OPPONENT_STYLES[int(rng.integers(0, len(OPPONENT_STYLES)))]
        scripted_episodes += 1
        return make_opponent(style), None

    # Seed initial rolling V4 snapshot at step 0
    add_snapshot(0)

    # Sample initial opponent for episode 0
    opp_fn, active_member = sample_opponent()
    env.opponent_policy = opp_fn
    obs, _ = env.reset(seed=cfg.seed)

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
        f"Starting V4 League PPO+PFSP training: total_steps={cfg.total_steps}, seed={cfg.seed}, "
        f"domain_rand={cfg.domain_randomization}, obs_noise_std={env._episode_obs_noise_std}, "
        f"warm_start={cfg.warm_start}, league_prob={cfg.league_prob}, "
        f"scripted_styles={len(OPPONENT_STYLES)}, frozen_champions={len(frozen_champions)}, "
        f"eval_every={cfg.eval_every_steps}, out_dir={out_dir}",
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
                if active_member is not None:
                    won = _compute_blue_win(env, info)
                    active_member.games += 1.0
                    active_member.wins += 1.0 if won else 0.0

                ep_idx += 1
                opp_fn, active_member = sample_opponent()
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
            ev = evaluate_v4_league(
                act_fn=lambda o: model.act(o, deterministic=True)[0],
                frozen_champions=frozen_champions,
                episodes_per_style=cfg.eval_episodes_per_style,
                episodes_per_champion=cfg.eval_episodes_per_champion,
                base_seed=90000,
            )
            balanced_wr = 0.45 * ev["scripted_win_rate"] + 0.55 * ev["league_win_rate"]
            score = (
                balanced_wr * 100.0
                + ev["overall_mean_control_diff"] * 0.20
                + ev["overall_mean_mining_diff"] * 0.50
            )
            pfsp_stats = {
                m.name: {"win_rate": round(m.win_rate, 3), "games": int(m.games - 1)}
                for m in (frozen_champions + rolling_snapshots)
            }
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 1),
                "sps": round(step / max(elapsed, 1e-6), 1),
                "score": round(score, 3),
                "balanced_win_rate": round(balanced_wr, 4),
                "league_episodes": league_episodes,
                "scripted_episodes": scripted_episodes,
                "league_enemy_obs_calls": league_steps_counter[0],
                "num_frozen_champions": len(frozen_champions),
                "num_rolling_snapshots": len(rolling_snapshots),
                "pfsp_stats": pfsp_stats,
                "eval": ev,
            }
            with metrics_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            print(
                f"[step {step:>7d}/{cfg.total_steps}] sps={rec['sps']:.1f} "
                f"eval_eps={ev['total_episodes']} "
                f"scr_wr={ev['scripted_win_rate']:.3f} lg_wr={ev['league_win_rate']:.3f} "
                f"ctrl_diff={ev['overall_mean_control_diff']:+.2f} "
                f"mine_diff={ev['overall_mean_mining_diff']:+.2f} "
                f"retreat={ev['overall_retreat_share']*100:.1f}% "
                f"score={score:.2f} viol={ev['total_violations']} "
                f"lg_eps={league_episodes} scr_eps={scripted_episodes}",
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

    print(f"V4 League training complete. Best score={best_score:.2f}, saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
