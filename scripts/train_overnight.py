"""Overnight CPU PPO + Multi-Style Opponent Pool + Self-Play training for RMUC 2027 Sentry."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from rmuc2027_sim.env import RMUC2027SentryEnv, TacticalAction, load_default_arena
NUM_ACTIONS = len(TacticalAction)
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent

torch.set_num_threads(4)


@dataclass
class TrainConfig:
    total_steps: int = 400_000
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
    eval_every_steps: int = 40_000
    eval_episodes_per_style: int = 8
    self_play_prob: float = 0.30
    max_snapshots: int = 6
    seed: int = 2027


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


def make_snapshot_opponent(state_dict: dict, obs_dim: int, act_dim: int) -> Callable:
    snap = ActorCritic(obs_dim, act_dim)
    snap.load_state_dict(state_dict)
    snap.eval()

    def _policy(state: dict) -> int:
        obs = state.get("enemy_obs")
        if obs is None:
            return int(TacticalAction.CONTEST_CENTRAL_BUFF)
        action, _, _ = snap.act(np.asarray(obs, dtype=np.float32), deterministic=False)
        return action

    return _policy


def evaluate_policy(
    act_fn: Callable[[np.ndarray], int],
    episodes_per_style: int = 8,
    base_seed: int = 90000,
    record_trajectory: bool = False,
) -> dict:
    arena = load_default_arena()
    per_style = {}
    trajectories = {}
    total_wins = 0
    total_eps = 0
    total_returns = []
    total_controls = []
    total_violations = 0

    for s_idx, style in enumerate(OPPONENT_STYLES):
        wins = 0
        returns = []
        controls = []
        violations = 0
        for ep in range(episodes_per_style):
            seed = base_seed + s_idx * 1000 + ep
            env = RMUC2027SentryEnv(arena=arena, opponent_policy=make_opponent(style), seed=seed)
            obs, _ = env.reset(seed=seed)
            done = False
            ep_ret = 0.0
            traj = []
            while not done:
                action = act_fn(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += float(reward)
                if record_trajectory and ep == 0:
                    traj.append(tuple(env.friendly_sentry.pos.tolist()))
                done = terminated or truncated
            win = float(info.get("friendly_control", 0.0)) >= float(info.get("enemy_control", 0.0)) and info.get("friendly_sentry_hp", 0.0) > 0
            wins += int(win)
            returns.append(ep_ret)
            controls.append(float(info.get("friendly_control", 0.0)) - float(info.get("enemy_control", 0.0)))
            violations += int(info.get("restricted_zone_violations", 0))
            if record_trajectory and ep == 0:
                trajectories[style] = traj

        per_style[style] = {
            "win_rate": wins / episodes_per_style,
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
        "trajectories": trajectories,
    }


def plot_learning_curves(metrics: list[dict], out_path: Path) -> None:
    if not metrics:
        return
    steps = [m["step"] for m in metrics]
    win_rates = [m["eval"]["overall_win_rate"] for m in metrics]
    returns = [m["eval"]["overall_mean_return"] for m in metrics]
    ctrl = [m["eval"]["overall_mean_control_diff"] for m in metrics]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].plot(steps, win_rates, marker="o")
    axes[0].set_title("Held-out Win Rate")
    axes[0].set_xlabel("Env Steps (2 Hz)")
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(steps, returns, marker="o", color="tab:orange")
    axes[1].set_title("Held-out Mean Return")
    axes[1].set_xlabel("Env Steps (2 Hz)")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(steps, ctrl, marker="o", color="tab:green")
    axes[2].set_title("Control Score Diff (Friendly - Enemy)")
    axes[2].set_xlabel("Env Steps (2 Hz)")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def plot_trajectories(trajectories: dict, out_path: Path) -> None:
    arena = load_default_arena()
    b = arena.bounds
    ext = [b["x_min"], b["x_max"], b["y_min"], b["y_max"]]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, style in zip(axes.ravel(), OPPONENT_STYLES):
        vis = np.ones((*arena.occupancy_raw.shape, 3), dtype=np.float32)
        vis[arena.nav_blocked & (~arena.occupancy_raw)] = [0.85, 0.88, 0.92]
        vis[arena.occupancy_raw] = [0.15, 0.15, 0.18]
        ax.imshow(vis, origin="lower", extent=ext)
        pts = np.asarray(trajectories.get(style, []))
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color="tab:red", lw=1.8, alpha=0.85, label="PPO Sentry")
            ax.scatter(pts[0, 0], pts[0, 1], c="lime", s=45, zorder=5, label="Start")
            ax.scatter(pts[-1, 0], pts[-1, 1], c="blue", s=45, zorder=5, label="End")
        ax.set_title(f"PPO Sentry Trajectory vs '{style}'")
        ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=140)
    plt.close(fig)


def main() -> None:
    cfg = TrainConfig()
    out_dir = Path("/home/zwz666/rmuc2027_sentry_rl/outputs/overnight_20261209")
    report_dir = Path("/home/zwz666/rmuc2027_sentry_rl/docs/overnight_report_20261209")
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    arena = load_default_arena()
    env = RMUC2027SentryEnv(arena=arena, opponent_policy=make_opponent("rush"), seed=cfg.seed)
    obs, _ = env.reset(seed=cfg.seed)
    obs_dim = int(obs.shape[0])
    act_dim = NUM_ACTIONS

    model = ActorCritic(obs_dim, act_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    snapshots: list[dict] = []
    metrics_log: list[dict] = []
    metrics_path = out_dir / "metrics.jsonl"
    best_score = -1e9
    t0 = time.perf_counter()

    # Baseline evaluation before training (using constant tactical baselines)
    baseline_results = {}
    for b_name, b_act in (
        ("always_central_buff", int(TacticalAction.CONTEST_CENTRAL_BUFF)),
        ("always_escort_mining", int(TacticalAction.ESCORT_MINING_ROUTE)),
        ("always_defend_outpost", int(TacticalAction.DEFEND_OUTPOST)),
    ):
        baseline_results[b_name] = evaluate_policy(
            lambda o, a=b_act: a,
            episodes_per_style=cfg.eval_episodes_per_style,
            base_seed=90000,
        )
        baseline_results[b_name].pop("trajectories", None)

    step = 0
    next_eval = cfg.eval_every_steps
    ep_idx = 0

    def sample_opponent():
        if snapshots and rng.random() < cfg.self_play_prob:
            sd = snapshots[int(rng.integers(0, len(snapshots)))]
            return make_snapshot_opponent(sd, obs_dim, act_dim)
        style = OPPONENT_STYLES[int(rng.integers(0, len(OPPONENT_STYLES)))]
        return make_opponent(style)

    obs_buf = np.zeros((cfg.rollout_steps, obs_dim), dtype=np.float32)
    act_buf = np.zeros(cfg.rollout_steps, dtype=np.int64)
    logp_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    rew_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    done_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)
    val_buf = np.zeros(cfg.rollout_steps, dtype=np.float32)

    while step < cfg.total_steps:
        # Linear LR decay
        frac = max(0.1, 1.0 - step / cfg.total_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cfg.lr * frac

        for t in range(cfg.rollout_steps):
            action, logp, val = model.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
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
                ep_idx += 1
                env.opponent_policy = sample_opponent()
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
            ev.pop("trajectories", None)
            rec = {
                "step": step,
                "elapsed_s": round(elapsed, 1),
                "sps": round(step / max(elapsed, 1e-6), 1),
                "eval": ev,
            }
            metrics_log.append(rec)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(
                f"[step {step:>7d}/{cfg.total_steps}] sps={rec['sps']:.1f} "
                f"win={ev['overall_win_rate']:.3f} ret={ev['overall_mean_return']:.2f} "
                f"ctrl_diff={ev['overall_mean_control_diff']:.2f} viol={ev['total_violations']}",
                flush=True,
            )

            torch.save({"model": model.state_dict(), "step": step, "config": asdict(cfg)}, out_dir / "latest_model.pt")
            score = ev["overall_win_rate"] * 100.0 + ev["overall_mean_return"] * 0.1
            if score > best_score:
                best_score = score
                torch.save({"model": model.state_dict(), "step": step, "config": asdict(cfg)}, out_dir / "best_model.pt")

            # Add self-play snapshot
            sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            snapshots.append(sd)
            if len(snapshots) > cfg.max_snapshots:
                snapshots.pop(0)
            next_eval += cfg.eval_every_steps

    # Final comprehensive evaluation (25 eps x 4 styles = 100 episodes)
    best_ckpt = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(best_ckpt["model"])
    final_eval = evaluate_policy(
        lambda o: model.act(o, deterministic=True)[0],
        episodes_per_style=25,
        base_seed=120000,
        record_trajectory=True,
    )
    trajectories = final_eval.pop("trajectories")

    plot_learning_curves(metrics_log, report_dir / "learning_curves.png")
    plot_trajectories(trajectories, report_dir / "trajectory_replays.png")

    summary = {
        "config": asdict(cfg),
        "best_step": best_ckpt["step"],
        "total_elapsed_s": round(time.perf_counter() - t0, 1),
        "baselines_32ep": baseline_results,
        "final_ppo_100ep": final_eval,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    lines = [
        "# RMUC 2027 2.5D 分层哨兵 PPO 过夜训练报告",
        "",
        f"- **训练总步数**：`{cfg.total_steps}`（2 Hz 高层步，等效约 `{cfg.total_steps * 0.5 / 3600:.1f}` 小时 2027 比赛时长）",
        f"- **总耗时**：`{summary['total_elapsed_s']} s`（纯 CPU 4 线程，零 GPU 占用）",
        f"- **最佳权重步数**：`{best_ckpt['step']}`（`outputs/overnight_20261209/best_model.pt`）",
        "",
        "## 1. 最终 100 局留出评估（4 种对手风格 × 25 局）",
        "",
        f"- **综合胜率**：`{final_eval['overall_win_rate']*100:.1f}%`",
        f"- **平均回报**：`{final_eval['overall_mean_return']:.2f}`",
        f"- **平均战场控制差（我方 - 敌方）**：`{final_eval['overall_mean_control_diff']:+.2f}`",
        f"- **禁区违规次数**：`{final_eval['total_violations']}`（硬安全护盾生效）",
        "",
        "| 对手风格 | 胜率 | 平均回报 | 平均控制差 | 禁区违规 |",
        "|---|---:|---:|---:|---:|",
    ]
    for style, st in final_eval["per_style"].items():
        lines.append(
            f"| `{style}` | {st['win_rate']*100:.1f}% | {st['mean_return']:.2f} | {st['mean_control_diff']:+.2f} | {st['violations']} |"
        )
    lines.extend([
        "",
        "## 2. 脚本基线对比（32 局留出）",
        "",
        "| 策略 | 综合胜率 | 平均回报 | 平均控制差 |",
        "|---|---:|---:|---:|",
    ])
    for b_name, bv in baseline_results.items():
        lines.append(
            f"| 脚本 `{b_name}` | {bv['overall_win_rate']*100:.1f}% | {bv['overall_mean_return']:.2f} | {bv['overall_mean_control_diff']:+.2f} |"
        )
    lines.extend([
        "",
        "## 3. 可视化产出",
        "",
        "- 训练曲线：`docs/overnight_report_20261209/learning_curves.png`",
        "- 2.5D 真实场地轨迹回放：`docs/overnight_report_20261209/trajectory_replays.png`",
        "- 原始指标日志：`outputs/overnight_20261209/metrics.jsonl`",
    ])
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print("DONE! Report written to", report_dir / "REPORT.md", flush=True)


if __name__ == "__main__":
    main()
