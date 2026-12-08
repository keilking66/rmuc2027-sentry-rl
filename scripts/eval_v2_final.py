"""Comprehensive V2 Final Evaluation, TorchScript Export, and Report Generator.

Evaluates Seed A (outputs/v2_seedA_2027) and Seed B (outputs/v2_seedB_4227) on:
  - 200 held-out episodes (50 eps x 4 scripted styles) under nominal conditions
  - 200 held-out episodes (50 eps x 4 scripted styles) under domain randomization
  - 40-episode head-to-head Seed A vs Seed B match (20 Blue/Red each)
  - Heavy Robot 3-phase action distribution (mining / mounting_barrel / combat)

Exports the overall best model to TorchScript (outputs/v2_final_export/sentry_policy_2027.ts.pt),
generates plots in docs/overnight_report_20261209/, and writes REPORT_V2.md + summary_v2.json.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

# Strictly enforce CPU-only, 4-thread execution before importing torch/numpy
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

torch.set_num_threads(4)

from rmuc2027_sim.deploy_adapter import (
    ActorCritic,
    NUM_ACTIONS,
    OBS_DIM,
    SentryPolicyAdapter,
    export_policy_torchscript,
)
from rmuc2027_sim.env import (
    HeroEngineerPhase,
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    load_default_arena,
)
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent

ROOT = Path("/home/zwz666/rmuc2027_sentry_rl")
REPORT_DIR = ROOT / "docs/overnight_report_20261209"
EXPORT_PATH = ROOT / "outputs/v2_final_export/sentry_policy_2027.ts.pt"

PHASES = [
    HeroEngineerPhase.MINING.value,
    HeroEngineerPhase.MOUNTING_BARREL.value,
    HeroEngineerPhase.COMBAT.value,
]
ACTION_NAMES = [a.name for a in TacticalAction]


def load_actor_critic(ckpt_path: Path) -> tuple[ActorCritic, dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    hidden = int(state_dict["net.0.weight"].shape[0]) if "net.0.weight" in state_dict else 128
    obs_dim = int(state_dict["net.0.weight"].shape[1]) if "net.0.weight" in state_dict else OBS_DIM
    model = ActorCritic(obs_dim=obs_dim, act_dim=NUM_ACTIONS, hidden=hidden)
    model.load_state_dict(state_dict)
    model.eval()
    return model, ckpt if isinstance(ckpt, dict) else {}


@torch.inference_mode()
def deterministic_action(model: ActorCritic, obs: np.ndarray) -> int:
    t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
    logits, _ = model(t)
    return int(torch.argmax(logits, dim=-1).item())


def evaluate_model(
    model: ActorCritic,
    episodes_per_style: int = 50,
    domain_randomization: bool = False,
    base_seed: int = 200000,
    record_trajectory: bool = False,
    record_phase_actions: bool = False,
) -> dict[str, Any]:
    """Evaluate a policy across all 4 scripted styles (50 eps x 4 = 200 eps)."""
    arena = load_default_arena()
    cfg = MatchConfig(domain_randomization=domain_randomization)
    per_style: dict[str, Any] = {}
    trajectories: dict[str, list[tuple[float, float]]] = {}
    phase_counts: dict[str, np.ndarray] = {
        p: np.zeros(NUM_ACTIONS, dtype=np.int64) for p in PHASES
    }

    total_wins = 0
    total_surv = 0
    total_eps = 0
    total_returns: list[float] = []
    total_ctrl_diffs: list[float] = []
    total_mining_diffs: list[float] = []
    total_violations = 0

    for s_idx, style in enumerate(OPPONENT_STYLES):
        wins = 0
        surv = 0
        returns: list[float] = []
        ctrl_diffs: list[float] = []
        mining_diffs: list[float] = []
        violations = 0

        for ep in range(episodes_per_style):
            seed = base_seed + s_idx * 1000 + ep
            env = RMUC2027SentryEnv(
                arena=arena,
                config=cfg,
                opponent_policy=make_opponent(style),
                seed=seed,
            )
            obs, _ = env.reset(seed=seed)
            done = False
            ep_ret = 0.0
            traj: list[tuple[float, float]] = []
            info: dict[str, Any] = {}

            while not done:
                action = deterministic_action(model, obs)
                if record_phase_actions:
                    he = env.robots["blue_hero_engineer"]
                    p_key = he.phase.value if hasattr(he.phase, "value") else str(he.phase)
                    if p_key in phase_counts:
                        phase_counts[p_key][action] += 1
                obs, reward, terminated, truncated, info = env.step(action)
                ep_ret += float(reward)
                if record_trajectory and ep == 0:
                    r = env.robots["blue_sentry"]
                    traj.append((float(r.x), float(r.y)))
                done = terminated or truncated

            blue_alive = bool(env.robots["blue_sentry"].alive)
            red_alive = bool(env.robots["red_sentry"].alive)
            ctrl_diff = float(info.get("blue_control_score", 0.0)) - float(
                info.get("red_control_score", 0.0)
            )
            mining_diff = float(info.get("blue_mining_score", 0.0)) - float(
                info.get("red_mining_score", 0.0)
            )
            win = blue_alive and ((not red_alive) or (ctrl_diff >= 0.0))

            wins += int(win)
            surv += int(blue_alive)
            returns.append(ep_ret)
            ctrl_diffs.append(ctrl_diff)
            mining_diffs.append(mining_diff)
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

    phase_dist: dict[str, dict[str, float]] = {}
    if record_phase_actions:
        for p in PHASES:
            cnts = phase_counts[p]
            tot = int(cnts.sum())
            phase_dist[p] = {
                "total_steps": tot,
                "probs": {
                    ACTION_NAMES[i]: (float(cnts[i]) / tot if tot > 0 else 0.0)
                    for i in range(NUM_ACTIONS)
                },
            }

    return {
        "episodes": total_eps,
        "domain_randomization": domain_randomization,
        "overall_win_rate": total_wins / max(total_eps, 1),
        "overall_survival_rate": total_surv / max(total_eps, 1),
        "overall_mean_return": float(np.mean(total_returns)),
        "overall_mean_control_diff": float(np.mean(total_ctrl_diffs)),
        "overall_mean_mining_diff": float(np.mean(total_mining_diffs)),
        "total_violations": total_violations,
        "per_style": per_style,
        "trajectories": trajectories,
        "phase_action_distribution": phase_dist,
    }


def make_model_opponent(model: ActorCritic) -> Callable[[dict[str, Any]], int]:
    def _opp(state: dict[str, Any]) -> int:
        obs = state.get("enemy_obs")
        if obs is None:
            raise KeyError("state['enemy_obs'] missing for head-to-head match")
        return deterministic_action(model, np.asarray(obs, dtype=np.float32))

    return _opp


def evaluate_head_to_head(
    model_a: ActorCritic,
    model_b: ActorCritic,
    episodes_per_side: int = 20,
    base_seed: int = 300000,
) -> dict[str, Any]:
    """Run 40-episode head-to-head: 20 eps A(Blue) vs B(Red), 20 eps B(Blue) vs A(Red)."""
    arena = load_default_arena()
    cfg = MatchConfig(domain_randomization=False)

    a_wins = 0
    b_wins = 0
    draws = 0
    a_ctrl_diffs: list[float] = []

    # Half 1: A = Blue, B = Red
    for ep in range(episodes_per_side):
        seed = base_seed + ep
        env = RMUC2027SentryEnv(
            arena=arena,
            config=cfg,
            opponent_policy=make_model_opponent(model_b),
            seed=seed,
        )
        obs, _ = env.reset(seed=seed)
        done = False
        info: dict[str, Any] = {}
        while not done:
            action = deterministic_action(model_a, obs)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        blue_alive = bool(env.robots["blue_sentry"].alive)
        red_alive = bool(env.robots["red_sentry"].alive)
        ctrl_diff = float(info.get("blue_control_score", 0.0)) - float(
            info.get("red_control_score", 0.0)
        )
        a_ctrl_diffs.append(ctrl_diff)
        if blue_alive and (not red_alive or ctrl_diff > 0):
            a_wins += 1
        elif red_alive and (not blue_alive or ctrl_diff < 0):
            b_wins += 1
        else:
            draws += 1

    # Half 2: B = Blue, A = Red
    for ep in range(episodes_per_side):
        seed = base_seed + 1000 + ep
        env = RMUC2027SentryEnv(
            arena=arena,
            config=cfg,
            opponent_policy=make_model_opponent(model_a),
            seed=seed,
        )
        obs, _ = env.reset(seed=seed)
        done = False
        info = {}
        while not done:
            action = deterministic_action(model_b, obs)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
        blue_alive = bool(env.robots["blue_sentry"].alive)
        red_alive = bool(env.robots["red_sentry"].alive)
        ctrl_diff = float(info.get("blue_control_score", 0.0)) - float(
            info.get("red_control_score", 0.0)
        )
        a_ctrl_diffs.append(-ctrl_diff)
        if blue_alive and (not red_alive or ctrl_diff > 0):
            b_wins += 1
        elif red_alive and (not blue_alive or ctrl_diff < 0):
            a_wins += 1
        else:
            draws += 1

    total = 2 * episodes_per_side
    return {
        "total_episodes": total,
        "seedA_wins": a_wins,
        "seedB_wins": b_wins,
        "draws": draws,
        "seedA_win_rate": a_wins / total,
        "seedB_win_rate": b_wins / total,
        "mean_seedA_minus_seedB_ctrl_diff": float(np.mean(a_ctrl_diffs)),
    }


def load_metrics(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def plot_learning_curves(
    metrics_a: list[dict[str, Any]],
    metrics_b: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for label, mlist, color in (
        ("Seed A (2027, nominal)", metrics_a, "tab:blue"),
        ("Seed B (4227, DR)", metrics_b, "tab:orange"),
    ):
        if not mlist:
            continue
        steps = [m["step"] / 1e6 for m in mlist]
        win_rates = [m["eval"]["overall_win_rate"] * 100.0 for m in mlist]
        ctrl_diffs = [m["eval"]["overall_mean_control_diff"] for m in mlist]
        axes[0].plot(steps, win_rates, marker="o", ms=4, lw=2, color=color, label=label)
        axes[1].plot(steps, ctrl_diffs, marker="o", ms=4, lw=2, color=color, label=label)

    axes[0].set_title("Held-out Win Rate vs Steps (2M)")
    axes[0].set_xlabel("Environment Steps (Millions)")
    axes[0].set_ylabel("Win Rate (%)")
    axes[0].set_ylim(0, 105)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].set_title("Mean Control Score Diff (Blue - Red) vs Steps")
    axes[1].set_xlabel("Environment Steps (Millions)")
    axes[1].set_ylabel("Control Score Diff")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower right")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_phase_action_distribution(
    phase_dist: dict[str, dict[str, Any]],
    model_label: str,
    out_path: Path,
) -> None:
    x = np.arange(NUM_ACTIONS)
    width = 0.26
    fig, ax = plt.subplots(figsize=(14, 5.2))
    colors = ["tab:green", "tab:orange", "tab:red"]
    for idx, p in enumerate(PHASES):
        probs = phase_dist.get(p, {}).get("probs", {})
        vals = [probs.get(name, 0.0) * 100.0 for name in ACTION_NAMES]
        steps = phase_dist.get(p, {}).get("total_steps", 0)
        ax.bar(x + (idx - 1) * width, vals, width=width, color=colors[idx], label=f"{p} (n={steps})")

    ax.set_xticks(x)
    ax.set_xticklabels(ACTION_NAMES, rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Action Share (%)")
    ax.set_title(f"Heavy Robot 3-Phase Tactical Action Distribution ({model_label})")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_trajectory_replays(
    trajectories: dict[str, list[tuple[float, float]]],
    model_label: str,
    out_path: Path,
) -> None:
    arena = load_default_arena()
    meta = json.loads((ROOT / "assets/rmuc2027/arena_25d_v1.json").read_text())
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
            ax.plot(pts[:, 0], pts[:, 1], color="tab:red", lw=1.8, alpha=0.85, label=model_label)
            ax.scatter(pts[0, 0], pts[0, 1], c="lime", s=50, zorder=5, label="Start")
            ax.scatter(pts[-1, 0], pts[-1, 1], c="blue", s=50, zorder=5, label="End")
        ax.set_title(f"{model_label} Trajectory vs '{style}'")
        ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    candidates = [
        ("seedA_2027", ROOT / "outputs/v2_seedA_2027/best_model.pt", ROOT / "outputs/v2_seedA_2027/metrics.jsonl"),
        ("seedB_4227", ROOT / "outputs/v2_seedB_4227/best_model.pt", ROOT / "outputs/v2_seedB_4227/metrics.jsonl"),
    ]

    results: dict[str, Any] = {}
    loaded_models: dict[str, tuple[ActorCritic, Path]] = {}

    for name, ckpt_path, _ in candidates:
        if not ckpt_path.exists():
            print(f"[SKIP] {name}: checkpoint not found at {ckpt_path}")
            continue
        print(f"[EVAL] Loading {name} from {ckpt_path}...")
        model, ckpt_meta = load_actor_critic(ckpt_path)
        loaded_models[name] = (model, ckpt_path)

        print(f"[EVAL] {name}: 200 episodes nominal (50 x 4 styles)...")
        nom = evaluate_model(
            model,
            episodes_per_style=50,
            domain_randomization=False,
            base_seed=200000,
            record_trajectory=True,
            record_phase_actions=True,
        )
        print(f"[EVAL] {name}: 200 episodes domain-randomized (50 x 4 styles)...")
        dr = evaluate_model(
            model,
            episodes_per_style=50,
            domain_randomization=True,
            base_seed=250000,
            record_trajectory=False,
            record_phase_actions=False,
        )
        results[name] = {
            "checkpoint": str(ckpt_path),
            "best_step": ckpt_meta.get("step"),
            "nominal_200ep": nom,
            "domain_randomized_200ep": dr,
        }

    if not results:
        raise FileNotFoundError("No V2 checkpoints found to evaluate.")

    # Head-to-head match if both Seed A and Seed B exist
    h2h: dict[str, Any] | None = None
    if "seedA_2027" in loaded_models and "seedB_4227" in loaded_models:
        print("[EVAL] Running 40-episode head-to-head: Seed A vs Seed B...")
        h2h = evaluate_head_to_head(
            loaded_models["seedA_2027"][0],
            loaded_models["seedB_4227"][0],
            episodes_per_side=20,
            base_seed=300000,
        )

    # Select overall best model by average (nominal + DR) win rate, tie-break by control diff
    def _rank_key(k: str) -> tuple[float, float, float]:
        r = results[k]
        avg_wr = 0.5 * (
            r["nominal_200ep"]["overall_win_rate"] + r["domain_randomized_200ep"]["overall_win_rate"]
        )
        avg_cd = 0.5 * (
            r["nominal_200ep"]["overall_mean_control_diff"]
            + r["domain_randomized_200ep"]["overall_mean_control_diff"]
        )
        avg_ret = 0.5 * (
            r["nominal_200ep"]["overall_mean_return"]
            + r["domain_randomized_200ep"]["overall_mean_return"]
        )
        return (avg_wr, avg_cd, avg_ret)

    best_name = max(results.keys(), key=_rank_key)
    best_ckpt_path = loaded_models[best_name][1]
    print(f"[EXPORT] Exporting overall best model ({best_name}) to {EXPORT_PATH}...")
    export_policy_torchscript(best_ckpt_path, EXPORT_PATH)

    # Quick verification via SentryPolicyAdapter
    adapter = SentryPolicyAdapter(EXPORT_PATH, team="blue")
    _ = adapter.infer(np.zeros(OBS_DIM, dtype=np.float32))
    print(f"[EXPORT] TorchScript verified with SentryPolicyAdapter (is_torchscript={adapter.is_torchscript}).")

    # Plots
    metrics_a = load_metrics(ROOT / "outputs/v2_seedA_2027/metrics.jsonl")
    metrics_b = load_metrics(ROOT / "outputs/v2_seedB_4227/metrics.jsonl")
    plot_learning_curves(metrics_a, metrics_b, REPORT_DIR / "v2_learning_curves.png")

    best_nom = results[best_name]["nominal_200ep"]
    plot_phase_action_distribution(
        best_nom["phase_action_distribution"],
        best_name,
        REPORT_DIR / "v2_phase_action_distribution.png",
    )
    plot_trajectory_replays(
        best_nom["trajectories"],
        best_name,
        REPORT_DIR / "v2_trajectory_replays.png",
    )

    # Strip raw trajectories before saving JSON summary
    json_results: dict[str, Any] = {}
    for k, v in results.items():
        nom_clean = {kk: vv for kk, vv in v["nominal_200ep"].items() if kk != "trajectories"}
        dr_clean = {kk: vv for kk, vv in v["domain_randomized_200ep"].items() if kk != "trajectories"}
        json_results[k] = {
            "checkpoint": v["checkpoint"],
            "best_step": v["best_step"],
            "nominal_200ep": nom_clean,
            "domain_randomized_200ep": dr_clean,
        }

    summary = {
        "best_model": best_name,
        "torchscript_export": str(EXPORT_PATH),
        "models": json_results,
        "head_to_head_40ep": h2h,
    }
    (REPORT_DIR / "summary_v2.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))

    # Write REPORT_V2.md
    lines = [
        "# RMUC 2027 2.5D 分层哨兵 PPO V2 最终评估报告",
        "",
        f"- **综合最优模型**：`{best_name}`",
        f"- **TorchScript 部署导出**：`outputs/v2_final_export/sentry_policy_2027.ts.pt`",
        "",
        "## 1. 200 局留出评估总览（50 局 × 4 种对手风格）",
        "",
        "| 模型 | 评估条件 | 综合胜率 | 存活率 | 平均回报 | 控制差 | 兑矿差 | 禁区违规 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, res in json_results.items():
        for cond_label, key in (("Nominal", "nominal_200ep"), ("Domain Rand", "domain_randomized_200ep")):
            ev = res[key]
            lines.append(
                f"| `{name}` | {cond_label} | {ev['overall_win_rate']*100:.1f}% | "
                f"{ev['overall_survival_rate']*100:.1f}% | {ev['overall_mean_return']:.2f} | "
                f"{ev['overall_mean_control_diff']:+.2f} | {ev['overall_mean_mining_diff']:+.2f} | "
                f"{ev['total_violations']} |"
            )

    if h2h is not None:
        lines.extend([
            "",
            "## 2. Seed A vs Seed B 40 局正面交锋（蓝/红各 20 局）",
            "",
            f"- **Seed A 胜**：`{h2h['seedA_wins']}` ({h2h['seedA_win_rate']*100:.1f}%)",
            f"- **Seed B 胜**：`{h2h['seedB_wins']}` ({h2h['seedB_win_rate']*100:.1f}%)",
            f"- **平局**：`{h2h['draws']}`",
            f"- **平均控制分差（Seed A - Seed B）**：`{h2h['mean_seedA_minus_seedB_ctrl_diff']:+.2f}`",
        ])

    lines.extend([
        "",
        f"## 3. 重装机器人三阶段战术动作分布（`{best_name}`）",
        "",
        "| 阶段 | 采样步数 | Top-1 动作 | Top-2 动作 | Top-3 动作 |",
        "|---|---:|---|---|---|",
    ])
    for p in PHASES:
        pinfo = best_nom["phase_action_distribution"].get(p, {})
        tot = pinfo.get("total_steps", 0)
        probs = pinfo.get("probs", {})
        top3 = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:3]
        t_strs = [f"`{k}` ({v*100:.1f}%)" for k, v in top3]
        while len(t_strs) < 3:
            t_strs.append("-")
        lines.append(f"| `{p}` | {tot} | {t_strs[0]} | {t_strs[1]} | {t_strs[2]} |")

    lines.extend([
        "",
        "## 4. 可视化产出",
        "",
        "- 学习曲线：`docs/overnight_report_20261209/v2_learning_curves.png`",
        "- 三阶段动作分布：`docs/overnight_report_20261209/v2_phase_action_distribution.png`",
        "- 2.5D 场地轨迹回放：`docs/overnight_report_20261209/v2_trajectory_replays.png`",
    ])
    (REPORT_DIR / "REPORT_V2.md").write_text("\n".join(lines) + "\n")
    print(f"[DONE] Report written to {REPORT_DIR / 'REPORT_V2.md'}")


if __name__ == "__main__":
    main()
