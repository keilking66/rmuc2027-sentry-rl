"""Comprehensive V4 League Matrix Evaluation, Anti-Camping Phase Analysis, Plotting, and TorchScript Export."""
from __future__ import annotations

import json
import os
import time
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

from rmuc2027_sim.deploy_adapter import ActorCritic, SentryPolicyAdapter, export_policy_torchscript
from rmuc2027_sim.env import (
    MatchConfig,
    RMUC2027SentryEnv,
    TacticalAction,
    _semantic_anchor,
    load_default_arena,
)
from rmuc2027_sim.opponents import OPPONENT_STYLES, make_opponent

torch.set_num_threads(4)
ROOT = Path("/home/zwz666/rmuc2027_sentry_rl")
ACTION_NAMES = [a.name for a in TacticalAction]
RETREAT_IDX = int(TacticalAction.RETREAT_TO_SUPPLY)
PHASES = ["mining", "mounting_barrel", "combat"]

# Historical V3-on-V3-env supply-camping baseline (from REPORT_V3.md)
V3_LEGACY_RETREAT_PCT = {
    "mining": 49.6,
    "mounting_barrel": 88.5,
    "combat": 41.0,
}


def load_actor_critic(ckpt_path: Path, obs_dim: int, act_dim: int) -> ActorCritic:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    hidden = int(sd["net.0.weight"].shape[0]) if "net.0.weight" in sd else 128
    model = ActorCritic(obs_dim, act_dim, hidden=hidden)
    model.load_state_dict(sd)
    model.eval()
    return model


@torch.no_grad()
def greedy_action(model: ActorCritic, obs: np.ndarray) -> int:
    logits, _ = model.forward(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
    return int(torch.argmax(logits, dim=-1).item())


def make_rl_opponent(model: ActorCritic) -> Callable[[dict[str, Any]], int]:
    def _policy(state: dict[str, Any]) -> int:
        obs = state.get("enemy_obs")
        if obs is None:
            raise KeyError("state['enemy_obs'] is missing; head-to-head requires mirrored enemy_obs")
        return greedy_action(model, np.asarray(obs, dtype=np.float32))

    return _policy


def _decide_outcome(env: RMUC2027SentryEnv, info: dict[str, Any]) -> int:
    """Return +1 if Blue wins, -1 if Red wins, 0 for exact draw."""
    b_alive = bool(env.robots["blue_sentry"].alive)
    r_alive = bool(env.robots["red_sentry"].alive)
    if b_alive and not r_alive:
        return 1
    if r_alive and not b_alive:
        return -1
    if env.red_base_hp <= 0.0 < env.blue_base_hp:
        return 1
    if env.blue_base_hp <= 0.0 < env.red_base_hp:
        return -1
    b_sc = float(info.get("blue_control_score", 0.0)) + float(info.get("blue_mining_score", 0.0))
    r_sc = float(info.get("red_control_score", 0.0)) + float(info.get("red_mining_score", 0.0))
    if b_sc > r_sc:
        return 1
    if r_sc > b_sc:
        return -1
    return 0


def _phase_retreat_summary(phase_counts: dict[str, list[int]]) -> dict[str, float]:
    out: dict[str, float] = {}
    tot_retreat = 0
    tot_steps = 0
    for ph in PHASES:
        cnts = np.asarray(phase_counts[ph], dtype=np.int64)
        s = int(cnts.sum())
        r = int(cnts[RETREAT_IDX])
        out[ph] = round(100.0 * r / max(s, 1), 2)
        tot_retreat += r
        tot_steps += s
    out["overall"] = round(100.0 * tot_retreat / max(tot_steps, 1), 2)
    return out


def eval_vs_scripted(
    model: ActorCritic,
    episodes_per_style: int = 20,
    domain_rand: bool = False,
    base_seed: int = 200000,
    record_details: bool = False,
) -> dict[str, Any]:
    arena = load_default_arena()
    per_style: dict[str, Any] = {}
    trajectories: dict[str, list[tuple[float, float]]] = {}
    phase_counts = {ph: np.zeros(len(TacticalAction), dtype=np.int64) for ph in PHASES}

    total_wins = total_surv = total_red_defeats = total_red_step = total_eps = total_viol = 0
    total_rets: list[float] = []
    total_ctrls: list[float] = []
    total_mines: list[float] = []
    total_retreat_shares: list[float] = []

    for s_idx, style in enumerate(OPPONENT_STYLES):
        wins = surv = red_defeats = red_step = viol = 0
        rets: list[float] = []
        ctrls: list[float] = []
        mines: list[float] = []
        retreat_shares: list[float] = []

        for ep in range(episodes_per_style):
            seed = base_seed + s_idx * 1000 + ep
            cfg = MatchConfig(
                domain_randomization=domain_rand,
                obs_noise_std=0.015 if domain_rand else 0.0,
            )
            env = RMUC2027SentryEnv(
                arena=arena,
                config=cfg,
                opponent_policy=make_opponent(style),
                seed=seed,
            )
            obs, _ = env.reset(seed=seed)
            done = False
            ep_ret = 0.0
            ep_steps = 0
            retreat_steps = 0
            traj: list[tuple[float, float]] = []
            info: dict[str, Any] = {}

            while not done:
                action = greedy_action(model, obs)
                if action == RETREAT_IDX:
                    retreat_steps += 1
                ep_steps += 1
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

            outcome = _decide_outcome(env, info)
            alive = bool(env.robots["blue_sentry"].alive)
            wins += int(outcome == 1)
            surv += int(alive)
            red_defeats += int(not env.robots["red_sentry"].alive)
            red_step += int(env.red_sentry_can_cross_steps)
            rets.append(ep_ret)
            ctrls.append(
                float(info.get("blue_control_score", 0.0)) - float(info.get("red_control_score", 0.0))
            )
            mines.append(
                float(info.get("blue_mining_score", 0.0)) - float(info.get("red_mining_score", 0.0))
            )
            retreat_shares.append(retreat_steps / max(ep_steps, 1))
            viol += int(info.get("restricted_zone_violations", 0))
            if record_details and ep == 0:
                trajectories[style] = traj

        per_style[style] = {
            "win_rate": wins / episodes_per_style,
            "survival_rate": surv / episodes_per_style,
            "red_sentry_defeat_rate": red_defeats / episodes_per_style,
            "red_step_enabled_episodes": red_step,
            "mean_return": float(np.mean(rets)),
            "mean_control_diff": float(np.mean(ctrls)),
            "mean_mining_diff": float(np.mean(mines)),
            "mean_retreat_share": float(np.mean(retreat_shares)),
            "violations": viol,
        }
        total_wins += wins
        total_surv += surv
        total_red_defeats += red_defeats
        total_red_step += red_step
        total_eps += episodes_per_style
        total_viol += viol
        total_rets.extend(rets)
        total_ctrls.extend(ctrls)
        total_mines.extend(mines)
        total_retreat_shares.extend(retreat_shares)

    phase_counts_list = {k: v.tolist() for k, v in phase_counts.items()}
    return {
        "episodes_total": total_eps,
        "red_step_enabled_episodes": total_red_step,
        "overall_red_sentry_defeat_rate": total_red_defeats / max(total_eps, 1),
        "overall_win_rate": total_wins / max(total_eps, 1),
        "overall_survival_rate": total_surv / max(total_eps, 1),
        "overall_mean_return": float(np.mean(total_rets)),
        "overall_mean_control_diff": float(np.mean(total_ctrls)),
        "overall_mean_mining_diff": float(np.mean(total_mines)),
        "overall_retreat_share": float(np.mean(total_retreat_shares)),
        "total_violations": total_viol,
        "per_style": per_style,
        "trajectories": trajectories,
        "phase_counts": phase_counts_list,
        "phase_retreat_pct": _phase_retreat_summary(phase_counts_list) if record_details else {},
    }


def eval_head_to_head(
    model_a: ActorCritic,
    model_b: ActorCritic,
    episodes_per_side: int = 20,
    base_seed: int = 400000,
) -> dict[str, Any]:
    arena = load_default_arena()
    a_wins_blue = b_wins_blue = draws_blue = 0
    a_wins_red = b_wins_red = draws_red = 0
    ctrl_diffs: list[float] = []
    mine_diffs: list[float] = []
    total_viol = 0
    red_step = {"a_as_blue": 0, "b_as_blue": 0}

    for side in ("a_as_blue", "b_as_blue"):
        for ep in range(episodes_per_side):
            seed = base_seed + (0 if side == "a_as_blue" else 1000) + ep
            cfg = MatchConfig(domain_randomization=True, obs_noise_std=0.015)
            blue_m, red_m = (model_a, model_b) if side == "a_as_blue" else (model_b, model_a)
            env = RMUC2027SentryEnv(
                arena=arena,
                config=cfg,
                opponent_policy=make_rl_opponent(red_m),
                seed=seed,
            )
            obs, _ = env.reset(seed=seed)
            done = False
            info: dict[str, Any] = {}
            while not done:
                act = greedy_action(blue_m, obs)
                obs, _, terminated, truncated, info = env.step(act)
                done = terminated or truncated

            outcome = _decide_outcome(env, info)
            c_diff = float(info.get("blue_control_score", 0.0)) - float(
                info.get("red_control_score", 0.0)
            )
            m_diff = float(info.get("blue_mining_score", 0.0)) - float(
                info.get("red_mining_score", 0.0)
            )
            total_viol += int(info.get("restricted_zone_violations", 0))
            red_step[side] += int(env.red_sentry_can_cross_steps)

            if side == "a_as_blue":
                if outcome == 1:
                    a_wins_blue += 1
                elif outcome == -1:
                    b_wins_blue += 1
                else:
                    draws_blue += 1
                ctrl_diffs.append(c_diff)
                mine_diffs.append(m_diff)
            else:
                if outcome == -1:
                    a_wins_red += 1
                elif outcome == 1:
                    b_wins_red += 1
                else:
                    draws_red += 1
                ctrl_diffs.append(-c_diff)
                mine_diffs.append(-m_diff)

    total = episodes_per_side * 2
    a_wins = a_wins_blue + a_wins_red
    b_wins = b_wins_blue + b_wins_red
    draws = draws_blue + draws_red
    return {
        "episodes_total": total,
        "red_step_enabled_episodes": red_step,
        "a_wins": a_wins,
        "b_wins": b_wins,
        "draws": draws,
        "a_wins_as_blue": a_wins_blue,
        "a_wins_as_red": a_wins_red,
        "a_win_rate": a_wins / total,
        "a_win_rate_as_blue": a_wins_blue / episodes_per_side,
        "a_win_rate_as_red": a_wins_red / episodes_per_side,
        "mean_ctrl_diff_a_minus_b": float(np.mean(ctrl_diffs)),
        "mean_mine_diff_a_minus_b": float(np.mean(mine_diffs)),
        "total_violations": total_viol,
    }


def verify_torchscript_and_safety_shield(
    ckpt_path: Path,
    ts_path: Path,
    obs0: np.ndarray,
    arena: Any,
) -> dict[str, Any]:
    export_policy_torchscript(ckpt_path, ts_path)
    adapter_ts = SentryPolicyAdapter(ts_path, team="blue", arena=arena)
    adapter_pt = SentryPolicyAdapter(ckpt_path, team="blue", arena=arena)
    if not adapter_ts.is_torchscript:
        raise RuntimeError(f"Expected TorchScript module at {ts_path}")

    # Parity check across 25 random observations
    rng = np.random.default_rng(2027)
    for _ in range(25):
        rand_obs = rng.standard_normal(obs0.shape[0]).astype(np.float32)
        if adapter_ts.predict_action(rand_obs) != adapter_pt.predict_action(rand_obs):
            raise AssertionError("TorchScript / PyTorch checkpoint action mismatch")

    # CPU latency benchmark via SentryPolicyAdapter.infer()
    for _ in range(20):
        adapter_ts.infer(obs0)
    t0 = time.perf_counter()
    cmd = {}
    for _ in range(200):
        cmd = adapter_ts.infer(obs0)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 200.0

    # Hard Safety Shield check across all R56/R57/R64 restricted zones
    zones_checked: dict[str, bool] = {}
    for zone_name in ("enemy_base", "enemy_supply", "enemy_workbench", "dart_launch", "enemy_dart_launch"):
        zx, zy = _semantic_anchor(arena, zone_name, "blue")
        shielded_cmd = adapter_ts.action_to_command(
            int(TacticalAction.HARASS_ENEMY_MINER),
            context={"enemy_he_xy": (zx, zy)},
        )
        gx, gy = shielded_cmd["goal_xy_m"]
        ok = bool(shielded_cmd["safety_shield_applied"]) and (not adapter_ts.is_in_restricted_zone(gx, gy))
        if not ok:
            raise AssertionError(f"Safety shield failed on restricted zone '{zone_name}': {shielded_cmd}")
        zones_checked[zone_name] = ok

    # Also verify infer() directly with adversarial context coordinates inside restricted zones
    es_x, es_y = _semantic_anchor(arena, "enemy_supply", "blue")
    eb_x, eb_y = _semantic_anchor(arena, "enemy_base", "blue")
    dl_x, dl_y = _semantic_anchor(arena, "dart_launch", "blue")
    infer_ctx_cmd = adapter_ts.infer(
        obs0,
        context={
            "enemy_he_xy": (es_x, es_y),
            "ally_he_xy": (eb_x, eb_y),
            "ally_std_xy": (dl_x, dl_y),
        },
    )
    if infer_ctx_cmd["goal_xy_m"] is not None:
        gx, gy = infer_ctx_cmd["goal_xy_m"]
        if adapter_ts.is_in_restricted_zone(gx, gy):
            raise AssertionError(f"infer() emitted restricted-zone coordinate: {infer_ctx_cmd}")

    return {
        "torchscript_path": str(ts_path),
        "avg_latency_ms": round(avg_ms, 4),
        "sample_infer_action": cmd.get("tactical_action"),
        "parity_verified_25_obs": True,
        "safety_shield_verified": all(zones_checked.values()),
        "restricted_zones_verified": zones_checked,
    }


def main() -> None:
    report_dir = ROOT / "docs/v4_league_report_20261209"
    export_dir = ROOT / "outputs/v4_final_export"
    report_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    arena = load_default_arena()
    probe = RMUC2027SentryEnv(arena=arena, seed=0)
    obs0, _ = probe.reset(seed=0)
    obs_dim = int(obs0.shape[0])
    act_dim = len(TacticalAction)
    assert obs_dim == 99 and act_dim == 11

    v4_ckpt = ROOT / "outputs/v4_league_main/best_model.pt"
    v3_ckpt = ROOT / "outputs/v3_league_main/best_model.pt"
    v2a_ckpt = ROOT / "outputs/v2_seedA_2027/best_model.pt"
    v2b_ckpt = ROOT / "outputs/v2_seedB_4227/best_model.pt"

    m_v4 = load_actor_critic(v4_ckpt, obs_dim, act_dim)
    m_v3 = load_actor_critic(v3_ckpt, obs_dim, act_dim)
    m_v2a = load_actor_critic(v2a_ckpt, obs_dim, act_dim)
    m_v2b = load_actor_critic(v2b_ckpt, obs_dim, act_dim)

    print("[V4 EVAL] Evaluating v4_league_main vs 6 scripted styles (120 Nominal + 120 DR+Noise)...", flush=True)
    v4_nom = eval_vs_scripted(m_v4, episodes_per_style=20, domain_rand=False, base_seed=210000, record_details=False)
    v4_dr = eval_vs_scripted(m_v4, episodes_per_style=20, domain_rand=True, base_seed=220000, record_details=True)

    print("[V4 EVAL] Evaluating v3_league_main on V4 env (120 Nominal + 120 DR+Noise)...", flush=True)
    v3_nom = eval_vs_scripted(m_v3, episodes_per_style=20, domain_rand=False, base_seed=210000, record_details=False)
    v3_dr = eval_vs_scripted(m_v3, episodes_per_style=20, domain_rand=True, base_seed=220000, record_details=True)

    print("[V4 EVAL] Evaluating v2_seedB_4227 on V4 env (120 Nominal + 120 DR+Noise)...", flush=True)
    v2b_nom = eval_vs_scripted(m_v2b, episodes_per_style=20, domain_rand=False, base_seed=210000, record_details=False)
    v2b_dr = eval_vs_scripted(m_v2b, episodes_per_style=20, domain_rand=True, base_seed=220000, record_details=False)

    print("[V4 EVAL] Running Head-to-Head League Matches vs ALL 3 past champions (40 eps each, DR+Noise)...", flush=True)
    h2h_v4_vs_v2a = eval_head_to_head(m_v4, m_v2a, episodes_per_side=20, base_seed=410000)
    h2h_v4_vs_v2b = eval_head_to_head(m_v4, m_v2b, episodes_per_side=20, base_seed=420000)
    h2h_v4_vs_v3 = eval_head_to_head(m_v4, m_v3, episodes_per_side=20, base_seed=430000)

    # Export TorchScript + latency & safety shield verification
    ts_path = export_dir / "sentry_policy_2027_v4.ts.pt"
    export_info = verify_torchscript_and_safety_shield(v4_ckpt, ts_path, obs0, arena)
    print(
        f"[EXPORT] Verified {ts_path} | latency={export_info['avg_latency_ms']:.3f} ms | "
        f"shield={export_info['safety_shield_verified']} | sample={export_info['sample_infer_action']}",
        flush=True,
    )

    # Plot 1: Learning Curves (v4_learning_curves.png)
    metrics_path = ROOT / "outputs/v4_league_main/metrics.jsonl"
    if metrics_path.exists():
        rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if rows:
            steps = [r["step"] for r in rows]
            scr = [r["eval"]["scripted_win_rate"] * 100.0 for r in rows]
            lg = [r["eval"]["league_win_rate"] * 100.0 for r in rows]
            cd = [r["eval"]["overall_mean_control_diff"] for r in rows]
            md = [r["eval"]["overall_mean_mining_diff"] for r in rows]
            retreat_hist = [r["eval"].get("overall_retreat_share", 0.0) * 100.0 for r in rows]
            scores = [r.get("score", 0.0) for r in rows]

            fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
            axes[0, 0].plot(steps, scr, marker="o", label="6 Scripted Styles (36 eps)")
            axes[0, 0].plot(steps, lg, marker="s", label="3 Frozen Champions (36 eps)")
            axes[0, 0].set_title("V4 League Held-out Win Rate (72 eps)")
            axes[0, 0].set_xlabel("Env Steps (2 Hz)")
            axes[0, 0].set_ylabel("Win Rate (%)")
            axes[0, 0].set_ylim(-5, 105)
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

            axes[0, 1].plot(steps, cd, marker="o", color="tab:green", label="Control Diff")
            axes[0, 1].axhline(0.0, color="gray", ls="--", lw=1.0)
            axes[0, 1].set_title("Mean Battlefield Control Score Diff")
            axes[0, 1].set_xlabel("Env Steps (2 Hz)")
            axes[0, 1].set_ylabel("Blue - Red Control")
            axes[0, 1].grid(True, alpha=0.3)

            axes[1, 0].plot(steps, md, marker="o", color="tab:purple", label="Mining Diff")
            axes[1, 0].axhline(0.0, color="gray", ls="--", lw=1.0)
            axes[1, 0].set_title("Mean Heavy Robot Mining/Assembly Diff")
            axes[1, 0].set_xlabel("Env Steps (2 Hz)")
            axes[1, 0].set_ylabel("Blue - Red Mining")
            axes[1, 0].grid(True, alpha=0.3)

            ax_r = axes[1, 1]
            l1 = ax_r.plot(steps, scores, marker="o", color="tab:blue", label="Model Selection Score")
            ax_r.set_title("Model Selection Score & RETREAT_TO_SUPPLY Share")
            ax_r.set_xlabel("Env Steps (2 Hz)")
            ax_r.set_ylabel("Selection Score", color="tab:blue")
            ax_r.grid(True, alpha=0.3)
            ax_r2 = ax_r.twinx()
            l2 = ax_r2.plot(
                steps, retreat_hist, marker="^", ls="--", color="tab:red", label="RETREAT_TO_SUPPLY (%)"
            )
            ax_r2.set_ylabel("RETREAT_TO_SUPPLY Share (%)", color="tab:red")
            ax_r2.set_ylim(-2, 102)
            lines_leg = l1 + l2
            ax_r.legend(lines_leg, [ln.get_label() for ln in lines_leg], loc="best", fontsize=8)

            plt.tight_layout()
            plt.savefig(report_dir / "v4_learning_curves.png", dpi=140)
            plt.close(fig)

    # Plot 2: League Matrix & Cross-Generation Comparison (v4_league_matrix.png)
    fig, (ax_bar, ax_mat) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(OPPONENT_STYLES))
    w = 0.26
    v2_wrs = [v2b_dr["per_style"][s]["win_rate"] * 100.0 for s in OPPONENT_STYLES]
    v3_wrs = [v3_dr["per_style"][s]["win_rate"] * 100.0 for s in OPPONENT_STYLES]
    v4_wrs = [v4_dr["per_style"][s]["win_rate"] * 100.0 for s in OPPONENT_STYLES]

    ax_bar.bar(x - w, v2_wrs, w, label="V2 seedB_4227 (on V4 env)", color="tab:gray")
    ax_bar.bar(x, v3_wrs, w, label="V3 League (on V4 env)", color="tab:orange")
    ax_bar.bar(x + w, v4_wrs, w, label="V4 League Champion", color="tab:blue")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(OPPONENT_STYLES, rotation=20, ha="right")
    ax_bar.set_ylabel("Win Rate (%)")
    ax_bar.set_ylim(0, 112)
    ax_bar.set_title("Scripted Styles Win Rate on V4 Env (DR + 0.015 Noise)")
    ax_bar.legend(loc="lower right", fontsize=8)
    ax_bar.grid(True, axis="y", alpha=0.3)

    champ_names = ["v2_seedA_2027", "v2_seedB_4227", "v3_league_main"]
    h2h_list = [h2h_v4_vs_v2a, h2h_v4_vs_v2b, h2h_v4_vs_v3]
    mat = np.array(
        [
            [
                h["a_win_rate_as_blue"] * 100.0,
                h["a_win_rate_as_red"] * 100.0,
                h["a_win_rate"] * 100.0,
            ]
            for h in h2h_list
        ],
        dtype=np.float64,
    )
    im = ax_mat.imshow(mat, cmap="YlGn", vmin=0.0, vmax=100.0, aspect="auto")
    ax_mat.set_xticks([0, 1, 2])
    ax_mat.set_xticklabels(["As Blue\n(20 ep)", "As Red\n(20 ep)", "Overall\n(40 ep)"])
    ax_mat.set_yticks(np.arange(len(champ_names)))
    ax_mat.set_yticklabels([f"vs {n}" for n in champ_names])
    ax_mat.set_title("V4 Head-to-Head League Matrix (DR + Noise)")
    for i, h in enumerate(h2h_list):
        cell_texts = [
            f"{h['a_win_rate_as_blue']*100:.0f}%\n({h['a_wins_as_blue']}/20)",
            f"{h['a_win_rate_as_red']*100:.0f}%\n({h['a_wins_as_red']}/20)",
            f"{h['a_win_rate']*100:.1f}%\n({h['a_wins']}/40)\nC:{h['mean_ctrl_diff_a_minus_b']:+.1f} M:{h['mean_mine_diff_a_minus_b']:+.1f}",
        ]
        for j, txt in enumerate(cell_texts):
            color = "white" if mat[i, j] >= 65.0 else "black"
            ax_mat.text(j, i, txt, ha="center", va="center", color=color, fontsize=8.5, fontweight="bold")
    fig.colorbar(im, ax=ax_mat, fraction=0.046, pad=0.04, label="V4 Win Rate (%)")
    plt.tight_layout()
    plt.savefig(report_dir / "v4_league_matrix.png", dpi=140)
    plt.close(fig)

    # Plot 3: 3-Phase Action Distribution + RETREAT_TO_SUPPLY drop (v4_phase_action_distribution.png)
    v4_phase_counts = v4_dr["phase_counts"]
    v4_retreat_pct = v4_dr["phase_retreat_pct"]
    v3_retreat_pct = v3_dr["phase_retreat_pct"]

    fig, (ax_act, ax_camp) = plt.subplots(1, 2, figsize=(16, 5.2), gridspec_kw={"width_ratios": [1.8, 1.0]})
    x_act = np.arange(len(ACTION_NAMES))
    w_act = 0.25
    for idx, ph in enumerate(PHASES):
        cnts = np.asarray(v4_phase_counts[ph], dtype=np.float64)
        pct = 100.0 * cnts / max(cnts.sum(), 1.0)
        ax_act.bar(x_act + (idx - 1) * w_act, pct, w_act, label=ph)
    ax_act.set_xticks(x_act)
    ax_act.set_xticklabels(ACTION_NAMES, rotation=32, ha="right", fontsize=8)
    ax_act.set_ylabel("Action Share (%)")
    ax_act.set_title("V4 League Champion: Action Distribution by Heavy Robot Phase")
    ax_act.legend()
    ax_act.grid(True, axis="y", alpha=0.3)

    x_ph = np.arange(len(PHASES))
    w_ph = 0.25
    v3_leg_vals = [V3_LEGACY_RETREAT_PCT[ph] for ph in PHASES]
    v3_v4env_vals = [v3_retreat_pct[ph] for ph in PHASES]
    v4_vals = [v4_retreat_pct[ph] for ph in PHASES]
    ax_camp.bar(x_ph - w_ph, v3_leg_vals, w_ph, label="V3 (on V3 env)", color="tab:red", alpha=0.8)
    ax_camp.bar(x_ph, v3_v4env_vals, w_ph, label="V3 (on V4 env)", color="tab:orange", alpha=0.85)
    ax_camp.bar(x_ph + w_ph, v4_vals, w_ph, label="V4 Champion", color="tab:green")
    for idx in range(len(PHASES)):
        ax_camp.text(x_ph[idx] - w_ph, v3_leg_vals[idx] + 1.5, f"{v3_leg_vals[idx]:.1f}%", ha="center", fontsize=7.5)
        ax_camp.text(x_ph[idx], v3_v4env_vals[idx] + 1.5, f"{v3_v4env_vals[idx]:.1f}%", ha="center", fontsize=7.5)
        ax_camp.text(x_ph[idx] + w_ph, v4_vals[idx] + 1.5, f"{v4_vals[idx]:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
    ax_camp.set_xticks(x_ph)
    ax_camp.set_xticklabels(PHASES)
    ax_camp.set_ylabel("RETREAT_TO_SUPPLY Share (%)")
    ax_camp.set_ylim(0, 105)
    ax_camp.set_title("Supply-Camping Mitigation: RETREAT_TO_SUPPLY Share")
    ax_camp.legend(fontsize=8)
    ax_camp.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(report_dir / "v4_phase_action_distribution.png", dpi=140)
    plt.close(fig)

    # Plot 4: 2.5D Trajectory Replays vs 6 scripted styles (v4_trajectory_replays.png)
    meta = json.loads((ROOT / "assets/rmuc2027/arena_25d_v1.json").read_text(encoding="utf-8"))
    b = meta["bounds_m"]
    ext = [b["x_min"], b["x_max"], b["y_min"], b["y_max"]]
    trajs = v4_dr.pop("trajectories")
    for d in (v4_nom, v3_nom, v3_dr, v2b_nom, v2b_dr):
        d.pop("trajectories", None)

    sup_x, sup_y = _semantic_anchor(arena, "supply", "blue")
    ch_x, ch_y = _semantic_anchor(arena, "central_highland", "blue")

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, style in zip(axes.ravel(), OPPONENT_STYLES):
        vis = np.ones((*arena.occupancy_raw.shape, 3), dtype=np.float32)
        vis[arena.nav_blocked & (~arena.occupancy_raw)] = [0.85, 0.88, 0.92]
        vis[arena.occupancy_raw] = [0.15, 0.15, 0.18]
        ax.imshow(vis, origin="lower", extent=ext)
        ax.scatter([sup_x], [sup_y], c="gold", marker="s", s=55, zorder=4, label="Blue Supply")
        ax.scatter([ch_x], [ch_y], c="cyan", marker="*", s=70, zorder=4, label="Central Buff")
        pts = np.asarray(trajs.get(style, []))
        if len(pts) > 1:
            ax.plot(pts[:, 0], pts[:, 1], color="tab:blue", lw=1.7, alpha=0.85, label="V4 Sentry")
            ax.scatter(pts[0, 0], pts[0, 1], c="lime", s=40, zorder=5, label="Start")
            ax.scatter(pts[-1, 0], pts[-1, 1], c="red", s=40, zorder=5, label="End")
        ax.set_title(f"V4 Trajectory vs '{style}'")
        ax.legend(loc="upper right", fontsize=6.5)
    plt.tight_layout()
    plt.savefig(report_dir / "v4_trajectory_replays.png", dpi=140)
    plt.close(fig)

    # Save structured summary JSON
    summary = {
        "v4_nominal_120ep": v4_nom,
        "v4_domain_rand_noise_120ep": v4_dr,
        "v3_nominal_120ep": v3_nom,
        "v3_domain_rand_noise_120ep": v3_dr,
        "v2_seedB_nominal_120ep": v2b_nom,
        "v2_seedB_domain_rand_noise_120ep": v2b_dr,
        "h2h_v4_vs_v2_seedA_40ep": h2h_v4_vs_v2a,
        "h2h_v4_vs_v2_seedB_40ep": h2h_v4_vs_v2b,
        "h2h_v4_vs_v3_league_40ep": h2h_v4_vs_v3,
        "retreat_to_supply_comparison_pct": {
            "v3_on_v3_env_legacy": V3_LEGACY_RETREAT_PCT,
            "v3_on_v4_env_dr": v3_retreat_pct,
            "v4_on_v4_env_dr": v4_retreat_pct,
        },
        "torchscript_export": export_info,
    }
    (report_dir / "summary_v4.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Generate Chinese Evaluation Report (REPORT_V4.md)
    lines = [
        "# RMUC 2027 2.5D 分层哨兵 V4 联赛反蹲点自博弈评估报告",
        "",
        "- **训练规模**：`3,500,000` 步（2 Hz 高层决策 ≈ 486.1 小时 2027 比赛时长；55% 冻结三代历届冠军 `v2_seedA_2027` / `v2_seedB_4227` / `v3_league_main` + 最多 10 个滚动 V4 PFSP 快照，45% 6 种脚本对手；含域随机化 + 0.015 传感器观测噪声）",
        "- **V4 环境升级**：补给区回血经济与冷却约束（单次上限 `120 HP` + `20 s` 冷却 + 蹲补给惩罚 `0.08/s`），强化战场控制权权重（`+0.14`）与重装取矿干扰权重（`+0.12`），并在终局引入总分胜负奖励（`+5.0 / -5.0`），保持 `obs_dim=99`、`NUM_ACTIONS=11` 与 V2/V3 权重 100% 兼容",
        f"- **TorchScript 部署模型**：`outputs/v4_final_export/sentry_policy_2027_v4.ts.pt`（CPU 单次推理耗时 `{export_info['avg_latency_ms']:.3f} ms`，与 PyTorch 权重 25 组随机观测完全一致，R56/R57/R64 禁区硬安全护盾校验：`{'通过' if export_info['safety_shield_verified'] else '失败'}`）",
        "",
        "## 1. V4 vs V3 vs V2 在 V4 反蹲点交互环境下的综合对比（各 120 局留出，6 种脚本 × 20 局）",
        "",
        "| 模型 | 评估条件 | 综合胜率 | 存活率 | 平均回报 | 控制差 | 兑矿/装配差 | `RETREAT` 占比 | 禁区违规 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| **V4 联赛冠军** | 标称环境 (Nominal) | **{v4_nom['overall_win_rate']*100:.1f}%** | {v4_nom['overall_survival_rate']*100:.1f}% | {v4_nom['overall_mean_return']:.2f} | {v4_nom['overall_mean_control_diff']:+.2f} | {v4_nom['overall_mean_mining_diff']:+.2f} | {v4_nom['overall_retreat_share']*100:.1f}% | {v4_nom['total_violations']} |",
        f"| **V4 联赛冠军** | 域随机化 + 观测噪声 | **{v4_dr['overall_win_rate']*100:.1f}%** | {v4_dr['overall_survival_rate']*100:.1f}% | {v4_dr['overall_mean_return']:.2f} | {v4_dr['overall_mean_control_diff']:+.2f} | {v4_dr['overall_mean_mining_diff']:+.2f} | {v4_dr['overall_retreat_share']*100:.1f}% | {v4_dr['total_violations']} |",
        f"| V3 `league_main` | 标称环境 (Nominal) | {v3_nom['overall_win_rate']*100:.1f}% | {v3_nom['overall_survival_rate']*100:.1f}% | {v3_nom['overall_mean_return']:.2f} | {v3_nom['overall_mean_control_diff']:+.2f} | {v3_nom['overall_mean_mining_diff']:+.2f} | {v3_nom['overall_retreat_share']*100:.1f}% | {v3_nom['total_violations']} |",
        f"| V3 `league_main` | 域随机化 + 观测噪声 | {v3_dr['overall_win_rate']*100:.1f}% | {v3_dr['overall_survival_rate']*100:.1f}% | {v3_dr['overall_mean_return']:.2f} | {v3_dr['overall_mean_control_diff']:+.2f} | {v3_dr['overall_mean_mining_diff']:+.2f} | {v3_dr['overall_retreat_share']*100:.1f}% | {v3_dr['total_violations']} |",
        f"| V2 `seedB_4227` | 标称环境 (Nominal) | {v2b_nom['overall_win_rate']*100:.1f}% | {v2b_nom['overall_survival_rate']*100:.1f}% | {v2b_nom['overall_mean_return']:.2f} | {v2b_nom['overall_mean_control_diff']:+.2f} | {v2b_nom['overall_mean_mining_diff']:+.2f} | {v2b_nom['overall_retreat_share']*100:.1f}% | {v2b_nom['total_violations']} |",
        f"| V2 `seedB_4227` | 域随机化 + 观测噪声 | {v2b_dr['overall_win_rate']*100:.1f}% | {v2b_dr['overall_survival_rate']*100:.1f}% | {v2b_dr['overall_mean_return']:.2f} | {v2b_dr['overall_mean_control_diff']:+.2f} | {v2b_dr['overall_mean_mining_diff']:+.2f} | {v2b_dr['overall_retreat_share']*100:.1f}% | {v2b_dr['total_violations']} |",
        "",
        "## 2. 跨代联赛正面交锋（域随机化 + 0.015 观测噪声，各 40 局：20 蓝 / 20 红）",
        "",
        "| 对阵 | V4 总胜局 | V4 蓝方胜率 | V4 红方胜率 | V4 综合胜率 | 平局 | 平均控制差 (V4-对手) | 平均兑矿差 (V4-对手) | 禁区违规 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| **V4 vs V2 `seedA_2027`** | {h2h_v4_vs_v2a['a_wins']}/40 | {h2h_v4_vs_v2a['a_win_rate_as_blue']*100:.1f}% | {h2h_v4_vs_v2a['a_win_rate_as_red']*100:.1f}% | **{h2h_v4_vs_v2a['a_win_rate']*100:.1f}%** | {h2h_v4_vs_v2a['draws']} | {h2h_v4_vs_v2a['mean_ctrl_diff_a_minus_b']:+.2f} | {h2h_v4_vs_v2a['mean_mine_diff_a_minus_b']:+.2f} | {h2h_v4_vs_v2a['total_violations']} |",
        f"| **V4 vs V2 `seedB_4227`** | {h2h_v4_vs_v2b['a_wins']}/40 | {h2h_v4_vs_v2b['a_win_rate_as_blue']*100:.1f}% | {h2h_v4_vs_v2b['a_win_rate_as_red']*100:.1f}% | **{h2h_v4_vs_v2b['a_win_rate']*100:.1f}%** | {h2h_v4_vs_v2b['draws']} | {h2h_v4_vs_v2b['mean_ctrl_diff_a_minus_b']:+.2f} | {h2h_v4_vs_v2b['mean_mine_diff_a_minus_b']:+.2f} | {h2h_v4_vs_v2b['total_violations']} |",
        f"| **V4 vs V3 `league_main`** | {h2h_v4_vs_v3['a_wins']}/40 | {h2h_v4_vs_v3['a_win_rate_as_blue']*100:.1f}% | {h2h_v4_vs_v3['a_win_rate_as_red']*100:.1f}% | **{h2h_v4_vs_v3['a_win_rate']*100:.1f}%** | {h2h_v4_vs_v3['draws']} | {h2h_v4_vs_v3['mean_ctrl_diff_a_minus_b']:+.2f} | {h2h_v4_vs_v3['mean_mine_diff_a_minus_b']:+.2f} | {h2h_v4_vs_v3['total_violations']} |",
        "",
        "## 3. 重装机器人三阶段战术动作分布与反蹲补给验证（V4，域随机化 + 噪声）",
        "",
        "### 3.1 `RETREAT_TO_SUPPLY` 占比对比（验证 V3 蹲补给漏洞已根除）",
        "",
        "| 重装阶段 | V3（原 V3 环境基线） | V3（V4 环境） | **V4 联赛冠军** | 相对 V3 基线降幅 |",
        "|---|---:|---:|---:|---:|",
    ]
    for ph in PHASES:
        base_v = V3_LEGACY_RETREAT_PCT[ph]
        v3_v = v3_retreat_pct[ph]
        v4_v = v4_retreat_pct[ph]
        lines.append(f"| `{ph}` | {base_v:.1f}% | {v3_v:.1f}% | **{v4_v:.1f}%** | {v4_v - base_v:+.1f} pp |")

    lines.extend([
        "",
        "### 3.2 V4 三阶段 Top-3 战术动作",
        "",
        "| 阶段 | 采样步数 | Top-1 动作 | Top-2 动作 | Top-3 动作 |",
        "|---|---:|---|---|---|",
    ])
    for ph in PHASES:
        cnts = np.asarray(v4_phase_counts[ph], dtype=np.int64)
        tot = int(cnts.sum())
        order = np.argsort(-cnts)[:3]
        top_str = [f"`{ACTION_NAMES[i]}` ({100.0 * cnts[i] / max(tot, 1):.1f}%)" for i in order]
        lines.append(f"| `{ph}` | {tot} | {top_str[0]} | {top_str[1]} | {top_str[2]} |")

    lines.extend([
        "",
        "## 4. 6 种脚本对手分项战绩（V4，域随机化 + 0.015 观测噪声）",
        "",
        "| 脚本风格 | 胜率 | 存活率 | 平均回报 | 控制差 | 兑矿差 | `RETREAT` 占比 | 禁区违规 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for style in OPPONENT_STYLES:
        st = v4_dr["per_style"][style]
        lines.append(
            f"| `{style}` | {st['win_rate']*100:.1f}% | {st['survival_rate']*100:.1f}% | "
            f"{st['mean_return']:.2f} | {st['mean_control_diff']:+.2f} | {st['mean_mining_diff']:+.2f} | "
            f"{st['mean_retreat_share']*100:.1f}% | {st['violations']} |"
        )

    lines.extend([
        "",
        "## 5. 可视化产出",
        "",
        "- 训练曲线：`docs/v4_league_report_20261209/v4_learning_curves.png`",
        "- 跨代联赛矩阵与分风格对比：`docs/v4_league_report_20261209/v4_league_matrix.png`",
        "- 三阶段动作分布与反蹲补给对比：`docs/v4_league_report_20261209/v4_phase_action_distribution.png`",
        "- 2.5D 轨迹回放：`docs/v4_league_report_20261209/v4_trajectory_replays.png`",
        "- 完整指标 JSON：`docs/v4_league_report_20261209/summary_v4.json`",
    ])
    (report_dir / "REPORT_V4.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE] V4 report written to", report_dir / "REPORT_V4.md", flush=True)


if __name__ == "__main__":
    main()
