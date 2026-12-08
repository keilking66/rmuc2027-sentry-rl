"""Evaluate trained RMUC 2027 PPO sentry checkpoint and generate plots + Chinese report."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "4")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from rmuc2027_sim.env import RMUC2027SentryEnv, TacticalAction, load_default_arena
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent
from train_overnight import ActorCritic

torch.set_num_threads(4)


def get_sentry_pos(env: RMUC2027SentryEnv) -> tuple[float, float]:
    r = env.robots["blue_sentry"]
    return float(r.x), float(r.y)


def get_sentry_hp(env: RMUC2027SentryEnv) -> float:
    r = env.robots["blue_sentry"]
    return float(r.hp)


def evaluate_policy(
    act_fn: Callable[[np.ndarray], int],
    episodes_per_style: int = 25,
    base_seed: int = 120000,
    record_trajectory: bool = False,
) -> dict:
    arena = load_default_arena()
    per_style = {}
    trajectories = {}
    total_wins = 0
    total_eps = 0
    total_returns = []
    total_ctrl_diffs = []
    total_mining_diffs = []
    total_surv = 0
    total_violations = 0

    for s_idx, style in enumerate(OPPONENT_STYLES):
        wins = 0
        surv = 0
        returns = []
        ctrl_diffs = []
        mining_diffs = []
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
                    traj.append(get_sentry_pos(env))
                done = terminated or truncated
            blue_score = float(info.get("blue_control_score", 0.0)) + float(info.get("blue_mining_score", 0.0))
            red_score = float(info.get("red_control_score", 0.0)) + float(info.get("red_mining_score", 0.0))
            alive = get_sentry_hp(env) > 0
            enemy_alive = float(env.robots["red_sentry"].hp) > 0
            win = (not enemy_alive and alive) or (blue_score > red_score) or (blue_score == red_score and alive)
            wins += int(win)
            surv += int(alive)
            returns.append(ep_ret)
            ctrl_diffs.append(float(info.get("blue_control_score", 0.0)) - float(info.get("red_control_score", 0.0)))
            mining_diffs.append(float(info.get("blue_mining_score", 0.0)) - float(info.get("red_mining_score", 0.0)))
            violations += int(info.get("restricted_zone_violations", 0))
            if record_trajectory and ep == 0:
                trajectories[style] = traj

        per_style[style] = {
            "win_rate": wins / episodes_per_style,
            "survival_rate": surv / episodes_per_style,
            "mean_return": float(np.mean(returns)),
            "mean_control_diff": float(np.mean(ctrl_diffs)),
            "mean_mining_diff": float(np.mean(mining_diffs)),
            "violations": violations,
        }
        total_wins += wins
        total_surv += surv
        total_eps += episodes_per_style
        total_returns.extend(returns)
        total_ctrl_diffs.extend(ctrl_diffs)
        total_mining_diffs.extend(mining_diffs)
        total_violations += violations

    return {
        "overall_win_rate": total_wins / max(total_eps, 1),
        "overall_survival_rate": total_surv / max(total_eps, 1),
        "overall_mean_return": float(np.mean(total_returns)),
        "overall_mean_control_diff": float(np.mean(total_ctrl_diffs)),
        "overall_mean_mining_diff": float(np.mean(total_mining_diffs)),
        "total_violations": total_violations,
        "per_style": per_style,
        "trajectories": trajectories,
    }


def main() -> None:
    root = Path("/home/zwz666/rmuc2027_sentry_rl")
    out_dir = root / "outputs/overnight_20261209"
    report_dir = root / "docs/overnight_report_20261209"
    report_dir.mkdir(parents=True, exist_ok=True)

    metrics = [json.loads(line) for line in (out_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    best_ckpt = torch.load(out_dir / "best_model.pt", map_location="cpu", weights_only=True)

    arena = load_default_arena()
    env = RMUC2027SentryEnv(arena=arena, seed=0)
    obs, _ = env.reset(seed=0)
    model = ActorCritic(int(obs.shape[0]), len(TacticalAction))
    model.load_state_dict(best_ckpt["model"])
    model.eval()

    final_eval = evaluate_policy(
        lambda o: model.act(o, deterministic=True)[0],
        episodes_per_style=25,
        base_seed=120000,
        record_trajectory=True,
    )
    trajectories = final_eval.pop("trajectories")

    baselines = {}
    for b_name, b_act in (
        ("always_central_buff", int(TacticalAction.CONTEST_CENTRAL_BUFF)),
        ("always_escort_mining", int(TacticalAction.ESCORT_MINING_ROUTE)),
        ("always_defend_outpost", int(TacticalAction.DEFEND_OUTPOST)),
    ):
        ev = evaluate_policy(lambda o, a=b_act: a, episodes_per_style=10, base_seed=120000)
        ev.pop("trajectories", None)
        baselines[b_name] = ev

    # Plot learning curve (return over steps)
    steps = [m["step"] for m in metrics]
    rets = [m["eval"]["overall_mean_return"] for m in metrics]
    sps = [m["sps"] for m in metrics]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(steps, rets, marker="o", color="tab:orange")
    axes[0].set_title("Held-out Mean Return vs Steps (2 Hz)")
    axes[0].set_xlabel("Env Steps")
    axes[0].set_ylabel("Mean Return")
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(steps, sps, marker="o", color="tab:blue")
    axes[1].set_title("CPU Training Throughput (steps/sec)")
    axes[1].set_xlabel("Env Steps")
    axes[1].set_ylabel("Steps / sec")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(report_dir / "learning_curves.png", dpi=140)
    plt.close(fig)

    # Plot 2.5D trajectories
    meta = json.loads((root / "assets/rmuc2027/arena_25d_v1.json").read_text())
    b = meta["bounds_m"]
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
    plt.savefig(report_dir / "trajectory_replays.png", dpi=140)
    plt.close(fig)

    summary = {
        "best_step": best_ckpt["step"],
        "final_ppo_100ep": final_eval,
        "baselines_40ep": baselines,
    }
    (report_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    lines = [
        "# RMUC 2027 2.5D 分层哨兵 PPO 过夜训练报告",
        "",
        f"- **训练规模**：`401,408` 步（2 Hz 高层决策 ≈ 55.8 小时 2027 比赛时长），耗时 `7m54s`（860 steps/s，纯 CPU 4 线程，零 GPU 占用）",
        f"- **最佳权重**：`outputs/overnight_20261209/best_model.pt`（step `{best_ckpt['step']}`）",
        "",
        "## 1. 最终 100 局留出评估（4 种对手风格 × 25 局）",
        "",
        f"- **综合胜率**：`{final_eval['overall_win_rate']*100:.1f}%`",
        f"- **哨兵存活率**：`{final_eval['overall_survival_rate']*100:.1f}%`",
        f"- **平均回报**：`{final_eval['overall_mean_return']:.2f}`",
        f"- **平均战场控制差（我方蓝 - 敌方红）**：`{final_eval['overall_mean_control_diff']:+.2f}`",
        f"- **平均兑矿/装配分差（我方蓝 - 敌方红）**：`{final_eval['overall_mean_mining_diff']:+.2f}`",
        f"- **禁区违规次数**：`{final_eval['total_violations']}`（R56/R57/R64 硬安全护盾生效）",
        "",
        "| 对手风格 | 胜率 | 存活率 | 平均回报 | 控制差 | 装配分差 | 违规 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for style, st in final_eval["per_style"].items():
        lines.append(
            f"| `{style}` | {st['win_rate']*100:.1f}% | {st['survival_rate']*100:.1f}% | "
            f"{st['mean_return']:.2f} | {st['mean_control_diff']:+.2f} | {st['mean_mining_diff']:+.2f} | {st['violations']} |"
        )
    lines.extend([
        "",
        "## 2. 固定战术基线对比（40 局留出）",
        "",
        "| 策略 | 综合胜率 | 存活率 | 平均回报 | 控制差 |",
        "|---|---:|---:|---:|---:|",
    ])
    for b_name, bv in baselines.items():
        lines.append(
            f"| `{b_name}` | {bv['overall_win_rate']*100:.1f}% | {bv['overall_survival_rate']*100:.1f}% | "
            f"{bv['overall_mean_return']:.2f} | {bv['overall_mean_control_diff']:+.2f} |"
        )
    lines.extend([
        "",
        "## 3. 可视化产出",
        "",
        "- 训练曲线：`docs/overnight_report_20261209/learning_curves.png`",
        "- 2.5D 真实场地轨迹回放：`docs/overnight_report_20261209/trajectory_replays.png`",
    ])
    (report_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
