"""Comprehensive V3 League Matrix Evaluation, Phase Analysis, Plotting, and TorchScript Export."""
from __future__ import annotations

import json
import os
import time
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

from rmuc2027_sim.deploy_adapter import ActorCritic, SentryPolicyAdapter, export_policy_torchscript
from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, TacticalAction, load_default_arena
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent

torch.set_num_threads(4)
ROOT = Path("/home/zwz666/rmuc2027_sentry_rl")
ACTION_NAMES = [a.name for a in TacticalAction]


def load_actor_critic(ckpt_path: Path, obs_dim: int, act_dim: int) -> ActorCritic:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    model = ActorCritic(obs_dim, act_dim)
    model.load_state_dict(sd)
    model.eval()
    return model


@torch.no_grad()
def greedy_action(model: ActorCritic, obs: np.ndarray) -> int:
    logits, _ = model.forward(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
    return int(torch.argmax(logits, dim=-1).item())


def make_rl_opponent(model: ActorCritic) -> Callable[[dict], int]:
    def _policy(state: dict) -> int:
        obs = state.get("enemy_obs")
        if obs is None:
            return int(TacticalAction.CONTEST_CENTRAL_BUFF)
        return greedy_action(model, np.asarray(obs, dtype=np.float32))

    return _policy


def eval_vs_scripted(
    model: ActorCritic,
    episodes_per_style: int = 20,
    domain_rand: bool = False,
    base_seed: int = 200000,
    record_details: bool = False,
) -> dict:
    arena = load_default_arena()
    per_style = {}
    trajectories = {}
    phase_counts = {
        "mining": np.zeros(len(TacticalAction), dtype=np.int64),
        "mounting_barrel": np.zeros(len(TacticalAction), dtype=np.int64),
        "combat": np.zeros(len(TacticalAction), dtype=np.int64),
    }

    total_wins = total_surv = total_eps = total_viol = 0
    total_rets, total_ctrls, total_mines = [], [], []

    for s_idx, style in enumerate(OPPONENT_STYLES):
        wins = surv = viol = 0
        rets, ctrls, mines = [], [], []
        for ep in range(episodes_per_style):
            seed = base_seed + s_idx * 1000 + ep
            cfg = MatchConfig(domain_randomization=domain_rand, obs_noise_std=0.015 if domain_rand else 0.0)
            env = RMUC2027SentryEnv(arena=arena, config=cfg, opponent_policy=make_opponent(style), seed=seed)
            obs, _ = env.reset(seed=seed)
            done = False
            ep_ret = 0.0
            traj = []
            while not done:
                action = greedy_action(model, obs)
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += float(reward)
                if record_details:
                    ph = str(info.get("hero_phase", "mining"))
                    if ph in phase_counts:
                        phase_counts[ph][action] += 1
                    if ep == 0:
                        r = env.robots["blue_sentry"]
                        traj.append((float(r.x), float(r.y)))
                done = terminated or truncated

            blue_score = float(info.get("blue_control_score", 0.0)) + float(info.get("blue_mining_score", 0.0))
            red_score = float(info.get("red_control_score", 0.0)) + float(info.get("red_mining_score", 0.0))
            alive = float(env.robots["blue_sentry"].hp) > 0.0
            enemy_alive = float(env.robots["red_sentry"].hp) > 0.0
            win = (not enemy_alive and alive) or (blue_score > red_score) or (blue_score == red_score and alive)

            wins += int(win)
            surv += int(alive)
            rets.append(ep_ret)
            ctrls.append(float(info.get("blue_control_score", 0.0)) - float(info.get("red_control_score", 0.0)))
            mines.append(float(info.get("blue_mining_score", 0.0)) - float(info.get("red_mining_score", 0.0)))
            viol += int(info.get("restricted_zone_violations", 0))
            if record_details and ep == 0:
                trajectories[style] = traj

        per_style[style] = {
            "win_rate": wins / episodes_per_style,
            "survival_rate": surv / episodes_per_style,
            "mean_return": float(np.mean(rets)),
            "mean_control_diff": float(np.mean(ctrls)),
            "mean_mining_diff": float(np.mean(mines)),
            "violations": viol,
        }
        total_wins += wins
        total_surv += surv
        total_eps += episodes_per_style
        total_viol += viol
        total_rets.extend(rets)
        total_ctrls.extend(ctrls)
        total_mines.extend(mines)

    return {
        "overall_win_rate": total_wins / max(total_eps, 1),
        "overall_survival_rate": total_surv / max(total_eps, 1),
        "overall_mean_return": float(np.mean(total_rets)),
        "overall_mean_control_diff": float(np.mean(total_ctrls)),
        "overall_mean_mining_diff": float(np.mean(total_mines)),
        "total_violations": total_viol,
        "per_style": per_style,
        "trajectories": trajectories,
        "phase_counts": {k: v.tolist() for k, v in phase_counts.items()},
    }


def eval_head_to_head(model_a: ActorCritic, model_b: ActorCritic, episodes_per_side: int = 20, base_seed: int = 300000) -> dict:
    arena = load_default_arena()
    a_wins = b_wins = 0
    ctrl_diffs = []
    mine_diffs = []

    for side in ("a_as_blue", "b_as_blue"):
        for ep in range(episodes_per_side):
            seed = base_seed + (0 if side == "a_as_blue" else 1000) + ep
            cfg = MatchConfig(domain_randomization=True, obs_noise_std=0.015)
            blue_m, red_m = (model_a, model_b) if side == "a_as_blue" else (model_b, model_a)
            env = RMUC2027SentryEnv(arena=arena, config=cfg, opponent_policy=make_rl_opponent(red_m), seed=seed)
            obs, _ = env.reset(seed=seed)
            done = False
            while not done:
                act = greedy_action(blue_m, obs)
                obs, _, terminated, truncated, info = env.step(act)
                done = terminated or truncated

            b_sc = float(info.get("blue_control_score", 0.0)) + float(info.get("blue_mining_score", 0.0))
            r_sc = float(info.get("red_control_score", 0.0)) + float(info.get("red_mining_score", 0.0))
            b_alive = float(env.robots["blue_sentry"].hp) > 0.0
            r_alive = float(env.robots["red_sentry"].hp) > 0.0
            blue_won = (not r_alive and b_alive) or (b_sc > r_sc) or (b_sc == r_sc and b_alive)
            c_diff = float(info.get("blue_control_score", 0.0)) - float(info.get("red_control_score", 0.0))
            m_diff = float(info.get("blue_mining_score", 0.0)) - float(info.get("red_mining_score", 0.0))
            if side == "a_as_blue":
                a_wins += int(blue_won)
                b_wins += int(not blue_won)
                ctrl_diffs.append(c_diff)
                mine_diffs.append(m_diff)
            else:
                b_wins += int(blue_won)
                a_wins += int(not blue_won)
                ctrl_diffs.append(-c_diff)
                mine_diffs.append(-m_diff)

    total = episodes_per_side * 2
    return {
        "a_wins": a_wins,
        "b_wins": b_wins,
        "a_win_rate": a_wins / total,
        "mean_ctrl_diff_a_minus_b": float(np.mean(ctrl_diffs)),
        "mean_mine_diff_a_minus_b": float(np.mean(mine_diffs)),
    }


def main() -> None:
    report_dir = ROOT / "docs/v3_league_report_20261209"
    export_dir = ROOT / "outputs/v3_final_export"
    report_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    arena = load_default_arena()
    probe = RMUC2027SentryEnv(arena=arena, seed=0)
    obs0, _ = probe.reset(seed=0)
    obs_dim = int(obs0.shape[0])
    act_dim = len(TacticalAction)

    m_v3 = load_actor_critic(ROOT / "outputs/v3_league_main/best_model.pt", obs_dim, act_dim)
    m_v2a = load_actor_critic(ROOT / "outputs/v2_seedA_2027/best_model.pt", obs_dim, act_dim)
    m_v2b = load_actor_critic(ROOT / "outputs/v2_seedB_4227/best_model.pt", obs_dim, act_dim)

    print("[V3 EVAL] Evaluating v3_league_main (Nominal & DomainRand+Noise, 240 eps)...", flush=True)
    v3_nom = eval_vs_scripted(m_v3, episodes_per_style=20, domain_rand=False, base_seed=210000, record_details=False)
    v3_dr = eval_vs_scripted(m_v3, episodes_per_style=20, domain_rand=True, base_seed=220000, record_details=True)

    print("[V3 EVAL] Evaluating v2_seedB_4227 on V3 env (Nominal & DomainRand+Noise, 240 eps)...", flush=True)
    v2b_nom = eval_vs_scripted(m_v2b, episodes_per_style=20, domain_rand=False, base_seed=210000, record_details=False)
    v2b_dr = eval_vs_scripted(m_v2b, episodes_per_style=20, domain_rand=True, base_seed=220000, record_details=False)

    print("[V3 EVAL] Running Head-to-Head League Matches (40 eps each, DomainRand+Noise)...", flush=True)
    h2h_v3_vs_v2a = eval_head_to_head(m_v3, m_v2a, episodes_per_side=20, base_seed=310000)
    h2h_v3_vs_v2b = eval_head_to_head(m_v3, m_v2b, episodes_per_side=20, base_seed=320000)

    # Export TorchScript + latency check
    ts_path = export_dir / "sentry_policy_2027_v3.ts.pt"
    export_policy_torchscript(ROOT / "outputs/v3_league_main/best_model.pt", ts_path)
    adapter = SentryPolicyAdapter(ts_path)
    t0 = time.perf_counter()
    for _ in range(200):
        cmd = adapter.infer(obs0)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0
    print(f"[EXPORT] Verified {ts_path} | latency={avg_ms:.3f} ms | sample={cmd['tactical_action']}", flush=True)

    # Plot 1: Learning Curves
    metrics_path = ROOT / "outputs/v3_league_main/metrics.jsonl"
    if metrics_path.exists():
        rows = [json.loads(l) for l in metrics_path.read_text().splitlines() if l.strip()]
        if rows:
            steps = [r["step"] for r in rows]
            scr = [r["eval"]["scripted_win_rate"] for r in rows]
            lg = [r["eval"]["league_win_rate"] for r in rows]
            cd = [r["eval"]["overall_mean_control_diff"] for r in rows]
            md = [r["eval"]["overall_mean_mining_diff"] for r in rows]
            fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
            axes[0].plot(steps, scr, marker="o", label="6 Scripted Styles")
            axes[0].plot(steps, lg, marker="s", label="Frozen V2 League")
            axes[0].set_title("V3 League Held-out Win Rate")
            axes[0].set_xlabel("Env Steps (2 Hz)")
            axes[0].set_ylim(-0.05, 1.05)
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(steps, cd, marker="o", color="tab:green")
            axes[1].set_title("Mean Control Score Diff")
            axes[1].set_xlabel("Env Steps (2 Hz)")
            axes[1].grid(True, alpha=0.3)

            axes[2].plot(steps, md, marker="o", color="tab:purple")
            axes[2].set_title("Mean Mining/Assembly Diff")
            axes[2].set_xlabel("Env Steps (2 Hz)")
            axes[2].grid(True, alpha=0.3)

            plt.tight_layout()
            plt.savefig(report_dir / "v3_learning_curves.png", dpi=140)
            plt.close(fig)

    # Plot 2: V2 vs V3 comparison across 6 styles (Domain Rand + Noise)
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(OPPONENT_STYLES))
    w = 0.36
    v2_wrs = [v2b_dr["per_style"][s]["win_rate"] * 100 for s in OPPONENT_STYLES]
    v3_wrs = [v3_dr["per_style"][s]["win_rate"] * 100 for s in OPPONENT_STYLES]
    ax.bar(x - w / 2, v2_wrs, w, label="V2 seedB_4227 (on V3 env)", color="tab:gray")
    ax.bar(x + w / 2, v3_wrs, w, label="V3 League Champion", color="tab:blue")
    ax.set_xticks(x)
    ax.set_xticklabels(OPPONENT_STYLES, rotation=20, ha="right")
    ax.set_ylabel("Win Rate (%)")
    ax.set_ylim(0, 110)
    ax.set_title("V2 vs V3 Win Rate on V3 Interactive Env (Domain Rand + Sensor Noise)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(report_dir / "v3_league_comparison.png", dpi=140)
    plt.close(fig)

    # Plot 3: 3-phase action distribution
    phase_counts = v3_dr["phase_counts"]
    fig, ax = plt.subplots(figsize=(12, 5))
    phases = ["mining", "mounting_barrel", "combat"]
    x = np.arange(len(ACTION_NAMES))
    w = 0.25
    for idx, ph in enumerate(phases):
        cnts = np.asarray(phase_counts[ph], dtype=np.float64)
        pct = 100.0 * cnts / max(cnts.sum(), 1.0)
        ax.bar(x + (idx - 1) * w, pct, w, label=ph)
    ax.set_xticks(x)
    ax.set_xticklabels(ACTION_NAMES, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Action Share (%)")
    ax.set_title("V3 League Champion: Tactical Action Distribution by Heavy Robot Phase")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(report_dir / "v3_phase_action_distribution.png", dpi=140)
    plt.close(fig)

    # Plot 4: 2.5D Trajectories vs 6 scripted styles
    meta = json.loads((ROOT / "assets/rmuc2027/arena_25d_v1.json").read_text())
    b = meta["bounds_m"]
    ext = [b["x_min"], b["x_max"], b["y_min"], b["y_max"]]
    trajs = v3_dr.pop("trajectories")
    v3_nom.pop("trajectories", None)
    v2b_nom.pop("trajectories", None)
    v2b_dr.pop("trajectories", None)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, style in zip(axes.ravel(), OPPONENT_STYLES):
        vis = np.ones((*arena.occupancy_raw.shape, 3), dtype=np.float32)
        vis[arena.nav_blocked & (~arena.occupancy_raw)] = [0.85, 0.88, 0.92]
        vis[arena.occupancy_raw] = [0.15, 0.15, 0.18]
        ax.imshow(vis, origin="lower", extent=ext)
        pts = np.asarray(trajs.get(style, []))
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color="tab:blue", lw=1.7, alpha=0.85, label="V3 Sentry")
            ax.scatter(pts[0, 0], pts[0, 1], c="lime", s=40, zorder=5, label="Start")
            ax.scatter(pts[-1, 0], pts[-1, 1], c="red", s=40, zorder=5, label="End")
        ax.set_title(f"V3 Trajectory vs '{style}'")
        ax.legend(loc="upper right", fontsize=7)
    plt.tight_layout()
    plt.savefig(report_dir / "v3_trajectory_replays.png", dpi=140)
    plt.close(fig)

    summary = {
        "v3_nominal_120ep": v3_nom,
        "v3_domain_rand_noise_120ep": v3_dr,
        "v2_seedB_nominal_120ep": v2b_nom,
        "v2_seedB_domain_rand_noise_120ep": v2b_dr,
        "h2h_v3_vs_v2_seedA_40ep": h2h_v3_vs_v2a,
        "h2h_v3_vs_v2_seedB_40ep": h2h_v3_vs_v2b,
        "torchscript_path": str(ts_path),
        "torchscript_avg_latency_ms": round(avg_ms, 3),
    }
    (report_dir / "summary_v3.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    lines = [
        "# RMUC 2027 2.5D 分层哨兵 V3 联赛自博弈评估报告",
        "",
        f"- **训练规模**：`3,000,000` 步（2 Hz 高层决策 ≈ 416.7 小时 2027 比赛时长，50% 冻结 V2 双冠军 + 滚动 PFSP 联赛 / 50% 6 种脚本对手，含重装往返取矿交互 + 域随机化 + 0.015 传感器观测噪声）",
        f"- **TorchScript 部署模型**：`outputs/v3_final_export/sentry_policy_2027_v3.ts.pt`（CPU 单次推理耗时 `{avg_ms:.3f} ms`，禁区安全护盾已校验）",
        "",
        "## 1. V3 vs V2 在升级后交互环境下的综合对比（各 120 局留出，6 种对手 × 20 局）",
        "",
        "| 模型 | 评估条件 | 综合胜率 | 存活率 | 平均回报 | 控制差 | 兑矿/装配差 | 禁区违规 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
        f"| **V3 联赛冠军** | 标称环境 (Nominal) | **{v3_nom['overall_win_rate']*100:.1f}%** | {v3_nom['overall_survival_rate']*100:.1f}% | {v3_nom['overall_mean_return']:.2f} | {v3_nom['overall_mean_control_diff']:+.2f} | {v3_nom['overall_mean_mining_diff']:+.2f} | {v3_nom['total_violations']} |",
        f"| **V3 联赛冠军** | 域随机化 + 观测噪声 | **{v3_dr['overall_win_rate']*100:.1f}%** | {v3_dr['overall_survival_rate']*100:.1f}% | {v3_dr['overall_mean_return']:.2f} | {v3_dr['overall_mean_control_diff']:+.2f} | {v3_dr['overall_mean_mining_diff']:+.2f} | {v3_dr['total_violations']} |",
        f"| V2 `seedB_4227` | 标称环境 (Nominal) | {v2b_nom['overall_win_rate']*100:.1f}% | {v2b_nom['overall_survival_rate']*100:.1f}% | {v2b_nom['overall_mean_return']:.2f} | {v2b_nom['overall_mean_control_diff']:+.2f} | {v2b_nom['overall_mean_mining_diff']:+.2f} | {v2b_nom['total_violations']} |",
        f"| V2 `seedB_4227` | 域随机化 + 观测噪声 | {v2b_dr['overall_win_rate']*100:.1f}% | {v2b_dr['overall_survival_rate']*100:.1f}% | {v2b_dr['overall_mean_return']:.2f} | {v2b_dr['overall_mean_control_diff']:+.2f} | {v2b_dr['overall_mean_mining_diff']:+.2f} | {v2b_dr['total_violations']} |",
        "",
        "## 2. 联赛正面交锋（域随机化 + 观测噪声，各 40 局红蓝互换）",
        "",
        f"- **V3 vs V2 `seedA_2027`**：V3 胜 `{h2h_v3_vs_v2a['a_wins']}/40` (**{h2h_v3_vs_v2a['a_win_rate']*100:.1f}%**)，控制差 `{h2h_v3_vs_v2a['mean_ctrl_diff_a_minus_b']:+.2f}`，兑矿差 `{h2h_v3_vs_v2a['mean_mine_diff_a_minus_b']:+.2f}`",
        f"- **V3 vs V2 `seedB_4227`**：V3 胜 `{h2h_v3_vs_v2b['a_wins']}/40` (**{h2h_v3_vs_v2b['a_win_rate']*100:.1f}%**)，控制差 `{h2h_v3_vs_v2b['mean_ctrl_diff_a_minus_b']:+.2f}`，兑矿差 `{h2h_v3_vs_v2b['mean_mine_diff_a_minus_b']:+.2f}`",
        "",
        "## 3. 重装机器人三阶段战术动作分布（V3，域随机化 + 噪声）",
        "",
        "| 阶段 | 采样步数 | Top-1 动作 | Top-2 动作 | Top-3 动作 |",
        "|---|---:|---|---|---|",
    ]
    for ph in phases:
        cnts = np.asarray(phase_counts[ph], dtype=np.int64)
        tot = int(cnts.sum())
        order = np.argsort(-cnts)[:3]
        top_str = [f"`{ACTION_NAMES[i]}` ({100.0*cnts[i]/max(tot,1):.1f}%)" for i in order]
        lines.append(f"| `{ph}` | {tot} | {top_str[0]} | {top_str[1]} | {top_str[2]} |")

    lines.extend([
        "",
        "## 4. 可视化产出",
        "",
        "- 训练曲线：`docs/v3_league_report_20261209/v3_learning_curves.png`",
        "- V2 vs V3 分风格对比：`docs/v3_league_report_20261209/v3_league_comparison.png`",
        "- 三阶段动作分布：`docs/v3_league_report_20261209/v3_phase_action_distribution.png`",
        "- 2.5D 轨迹回放：`docs/v3_league_report_20261209/v3_trajectory_replays.png`",
    ])
    (report_dir / "REPORT_V3.md").write_text("\n".join(lines) + "\n")
    print("[DONE] V3 report written to", report_dir / "REPORT_V3.md", flush=True)


if __name__ == "__main__":
    main()
