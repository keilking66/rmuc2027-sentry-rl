"""Lightweight single-CPU KL-regularized 5-opening calibration for V13.1 Sentry policy.

Wakes up the `obs[160:192]` semantic-queue conditioning channel on the trained V13.1 PPO checkpoint
so all 5 pre-match opening presets (`central_control`, `rush_outpost`, `defend_counter`,
`anti_heavy`, `blitz_base`) diverge cleanly from raw `ts(obs)` while anchoring mid/late-game
combat, low-HP retreat, comms-dropout (`obs[160:192]==0`), posture, and pre-heal heads strictly
to the frozen V13.1 PPO teacher.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rmuc2027_sim.deploy_adapter import (
    V12PreHealActorCritic,
    V12_POLICY_OBS_DIM,
    export_v12_policy_torchscript,
)
from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, apply_goal_logit_hysteresis, load_default_arena
from rmuc2027_sim.opponents import make_opponent
from rmuc2027_sim.semantic_queue import PRESET_TACTIC_NAMES, build_preset_queue
from scripts.train_v12_selfplay import (
    _make_frozen_v10_or_v11_opponent,
    _make_v12_opponent,
    build_training_and_eval_configs,
    evaluate_v12,
)

PRESET_OPENING_GOAL: Dict[str, int] = {
    "central_control": 0,   # CONTEST_CENTRAL
    "rush_outpost": 2,      # HARASS_ENEMY_MINER -> (2.50, -2.90) 5.63m lob pocket
    "defend_counter": 6,    # DEFEND_OWN_OUTPOST -> own outpost counter-defense
    "anti_heavy": 2,        # HARASS_ENEMY_MINER -> enemy central under-pocket
    "blitz_base": 2,        # HARASS_ENEMY_MINER -> (-8.80, 3.20) enemy base rear raid
}

ZERO_OFFSET_PRESETS = {"rush_outpost", "blitz_base"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


@torch.inference_mode()
def collect_calibration_data(
    teacher: V12PreHealActorCritic,
    arena: Any,
    seed: int = 13100,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect opening states (5 presets, comms ON) and anchor states (mid/late + comms OFF)."""
    rng = np.random.default_rng(seed)
    open_obs: List[np.ndarray] = []
    open_goal: List[int] = []
    open_zero_off: List[float] = []
    anchor_obs: List[np.ndarray] = []

    opp_styles = ("kite", "defend", "rush", "aggressive_miner_escort")

    # 1) Opening states across all 5 presets (on-policy under target opening AND under teacher)
    cfg_open = MatchConfig.v13_1_imca_openings(
        domain_randomization=True,
        obs_noise_std=0.015,
        radar_comms_probability=1.0,
    )
    env_open = RMUC2027SentryEnv(arena=arena, config=cfg_open, seed=seed)
    ep_idx = 0
    for preset in PRESET_TACTIC_NAMES:
        target_g = PRESET_OPENING_GOAL[preset]
        zero_off = 1.0 if preset in ZERO_OFFSET_PRESETS else 0.0
        for rep in range(6):
            ep_idx += 1
            ep_seed = seed + ep_idx * 37
            opp = make_opponent(opp_styles[ep_idx % len(opp_styles)])
            env_open.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
            obs, _ = env_open.reset(seed=ep_seed, opponent_policy=opp)
            follow_target = (rep % 2 == 0)
            for _ in range(72):  # ~36s
                bs = env_open.robots["blue_sentry"]
                x = torch.from_numpy(obs).unsqueeze(0)
                g_log, p_log, off_m, h_log, _ = teacher(x)
                t_g = int(torch.argmax(g_log, dim=-1).item())
                t_p = int(torch.argmax(p_log, dim=-1).item())
                t_dx, t_dy = float(off_m[0, 0].item()), float(off_m[0, 1].item())
                t_h = 1.0 if float(h_log[0].item()) > 0.0 else 0.0

                healthy = bs.alive and (bs.hp / max(1.0, bs.max_hp) >= 0.45) and (bs.ammo > 0) and (not bs.weakened)
                if env_open.match_time_s <= 32.0 and healthy:
                    open_obs.append(obs.copy())
                    open_goal.append(target_g)
                    open_zero_off.append(zero_off)
                elif env_open.match_time_s > 32.0 or (not healthy):
                    anchor_obs.append(obs.copy())

                if follow_target and env_open.match_time_s <= 32.0 and healthy:
                    act_dx, act_dy = (0.0, 0.0) if zero_off > 0.5 else (t_dx, t_dy)
                    obs, _, term, trunc, _ = env_open.step((target_g, t_p, act_dx, act_dy, t_h))
                else:
                    obs, _, term, trunc, _ = env_open.step((t_g, t_p, t_dx, t_dy, t_h))
                if term or trunc:
                    break

    # 2) Mid/late-game anchor states (t > 36s across full episodes) + comms-OFF states (all t)
    cfg_mid = MatchConfig.v13_1_imca_openings(
        domain_randomization=False,
        obs_noise_std=0.0,
        radar_comms_probability=0.80,
    )
    env_mid = RMUC2027SentryEnv(arena=arena, config=cfg_mid, seed=seed + 5000)
    for i in range(10):
        ep_seed = seed + 5000 + i * 29
        preset = PRESET_TACTIC_NAMES[i % len(PRESET_TACTIC_NAMES)]
        opp = make_opponent(opp_styles[i % len(opp_styles)])
        env_mid.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        obs, _ = env_mid.reset(seed=ep_seed, opponent_policy=opp)
        while True:
            x = torch.from_numpy(obs).unsqueeze(0)
            g_log, p_log, off_m, h_log, _ = teacher(x)
            t_g = int(torch.argmax(g_log, dim=-1).item())
            t_p = int(torch.argmax(p_log, dim=-1).item())
            t_dx, t_dy = float(off_m[0, 0].item()), float(off_m[0, 1].item())
            t_h = 1.0 if float(h_log[0].item()) > 0.0 else 0.0
            has_comms = bool(env_mid.team_has_radar_comms.get("blue", True))
            if (not has_comms) or env_mid.match_time_s >= 38.0:
                if rng.random() < 0.45:
                    anchor_obs.append(obs.copy())
            obs, _, term, trunc, _ = env_mid.step((t_g, t_p, t_dx, t_dy, t_h))
            if term or trunc:
                break

    # 3) Explicit comms-OFF early states (t <= 40s) so obs[160:192]==0 stays 100% locked to teacher
    cfg_nc = MatchConfig.v13_1_imca_openings(
        domain_randomization=True,
        obs_noise_std=0.01,
        radar_comms_probability=0.0,
    )
    env_nc = RMUC2027SentryEnv(arena=arena, config=cfg_nc, seed=seed + 9000)
    for i in range(8):
        ep_seed = seed + 9000 + i * 23
        opp = make_opponent(opp_styles[i % len(opp_styles)])
        obs, _ = env_nc.reset(seed=ep_seed, opponent_policy=opp)
        for _ in range(90):
            anchor_obs.append(obs.copy())
            x = torch.from_numpy(obs).unsqueeze(0)
            g_log, p_log, off_m, h_log, _ = teacher(x)
            t_g = int(torch.argmax(g_log, dim=-1).item())
            t_p = int(torch.argmax(p_log, dim=-1).item())
            t_dx, t_dy = float(off_m[0, 0].item()), float(off_m[0, 1].item())
            t_h = 1.0 if float(h_log[0].item()) > 0.0 else 0.0
            obs, _, term, trunc, _ = env_nc.step((t_g, t_p, t_dx, t_dy, t_h))
            if term or trunc:
                break

    return (
        np.asarray(open_obs, dtype=np.float32),
        np.asarray(open_goal, dtype=np.int64),
        np.asarray(open_zero_off, dtype=np.float32),
        np.asarray(anchor_obs, dtype=np.float32),
    )


def verify_five_openings_ts(ts_path: Path, arena: Any, seed: int = 2095) -> Dict[str, Any]:
    """Run all 5 presets from raw TorchScript with margin=0.30 and report opening trajectory & combat."""
    ts_mod = torch.jit.load(str(ts_path), map_location="cpu")
    ts_mod.eval()
    cfg = MatchConfig.v13_1_imca_openings(
        domain_randomization=False,
        obs_noise_std=0.0,
        radar_comms_probability=1.0,
    )
    results: Dict[str, Any] = {}
    for preset in PRESET_TACTIC_NAMES:
        env = RMUC2027SentryEnv(arena=arena, config=cfg, seed=seed)
        env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        obs, _ = env.reset(seed=seed, opponent_policy=make_opponent("defend"))
        prev_goal = None
        step0_info: Dict[str, Any] = {}
        snaps: Dict[int, Tuple[float, float, int]] = {}
        min_x = 99.0
        for step in range(90):  # 45s
            with torch.inference_mode():
                raw = ts_mod(torch.from_numpy(obs).unsqueeze(0))[0].numpy()
            g = (
                apply_goal_logit_hysteresis(raw[:8], prev_goal, 0.30)
                if prev_goal is not None
                else int(np.argmax(raw[:8]))
            )
            p = int(np.argmax(raw[8:11]))
            dx, dy = float(raw[11]), float(raw[12])
            h = 1.0 if float(raw[13]) > 0.0 else 0.0
            prev_goal = g
            if step == 0:
                step0_info = {
                    "goal_id": g,
                    "posture_id": p,
                    "offset": [round(dx, 3), round(dy, 3)],
                    "expected_goal_id": PRESET_OPENING_GOAL[preset],
                }
            obs, _, term, trunc, _ = env.step((g, p, dx, dy, h))
            bs = env.robots["blue_sentry"]
            min_x = min(min_x, float(bs.x))
            t_int = int(round(env.match_time_s))
            if t_int in (12, 20, 30, 42) and t_int not in snaps:
                snaps[t_int] = (round(bs.x, 2), round(bs.y, 2), g)
            if term or trunc:
                break
        results[preset] = {
            "step0": step0_info,
            "snaps": {str(k): list(v) for k, v in snaps.items()},
            "min_x_45s": round(min_x, 2),
            "red_outpost_hp_45s": round(float(env.red_outpost_hp), 1),
            "blue_sentry_hp_45s": round(float(env.robots["blue_sentry"].hp), 1),
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="KL-regularized 5-opening calibration for V13.1")
    parser.add_argument("--out-dir", type=str, default="outputs/v13_1_imca_openings")
    parser.add_argument("--ts-name", type=str, default="sentry_policy_2027_v13_1_imca_openings.ts.pt")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--anchor-weight", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=13100)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    best_pt = out_dir / "best_model.pt"
    raw_backup_pt = out_dir / "best_model_raw_ppo.pt"
    if not raw_backup_pt.exists():
        shutil.copy2(best_pt, raw_backup_pt)
        print(f"[Backup] Saved raw PPO checkpoint -> {raw_backup_pt}")

    ckpt = torch.load(raw_backup_pt, map_location="cpu", weights_only=True)
    hidden = int(ckpt["hidden"])
    teacher = V12PreHealActorCritic(obs_dim=V12_POLICY_OBS_DIM, hidden=hidden)
    teacher.load_state_dict(ckpt["model"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = V12PreHealActorCritic(obs_dim=V12_POLICY_OBS_DIM, hidden=hidden)
    student.load_state_dict(ckpt["model"])
    student.train()

    arena = load_default_arena()
    ts_path = out_dir / args.ts_name
    if args.eval_only:
        cur_ckpt = torch.load(best_pt, map_location="cpu", weights_only=True)
        student.load_state_dict(cur_ckpt["model"])
        student.eval()
        ts_sha = _sha256(ts_path)
        max_diff = 0.0
    else:
        print("[1/4] Collecting 5-preset opening & mid/late/comms-off anchor datasets...")
        open_obs, open_goal, open_zero_off, anchor_obs = collect_calibration_data(
            teacher, arena, seed=args.seed
        )
        print(
            f"      Collected open={len(open_obs)} samples, anchor={len(anchor_obs)} samples "
            f"({time.time() - t0:.1f}s)"
        )

        open_obs_t = torch.from_numpy(open_obs)
        open_goal_t = torch.from_numpy(open_goal)
        open_zoff_t = torch.from_numpy(open_zero_off)
        anchor_obs_t = torch.from_numpy(anchor_obs)

        # Precompute teacher outputs on both sets once
        with torch.inference_mode():
            t_og, t_op, t_ooff, t_oh, t_ov = teacher(open_obs_t)
            t_ag, t_ap, t_aoff, t_ah, t_av = teacher(anchor_obs_t)
            t_op_prob = F.softmax(t_op, dim=-1)
            t_ag_prob = F.softmax(t_ag, dim=-1)
            t_ap_prob = F.softmax(t_ap, dim=-1)
            t_oh_prob = torch.sigmoid(t_oh)
            t_ah_prob = torch.sigmoid(t_ah)

        opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)
        rng = np.random.default_rng(args.seed + 77)

        print(f"[2/4] Running {args.steps} KL-regularized calibration steps (anchor_w={args.anchor_weight})...")
        for step in range(1, args.steps + 1):
            oi = rng.integers(0, len(open_obs), size=args.batch_size)
            ai = rng.integers(0, len(anchor_obs), size=args.batch_size)

            # Opening loss: CE on goal + offset zeroing for rush_outpost/blitz_base + preserve posture/heal/value
            sg, sp, soff, sh, sv = student(open_obs_t[oi])
            loss_open_goal = F.cross_entropy(sg, open_goal_t[oi])
            zmask = open_zoff_t[oi].unsqueeze(-1)
            target_off = (1.0 - zmask) * t_ooff[oi]
            loss_open_off = F.mse_loss(soff, target_off)
            loss_open_kl_p = F.kl_div(F.log_softmax(sp, dim=-1), t_op_prob[oi], reduction="batchmean")
            loss_open_h = F.binary_cross_entropy_with_logits(sh, t_oh_prob[oi])
            loss_open_v = F.mse_loss(sv, t_ov[oi])
            loss_open = loss_open_goal + 1.5 * loss_open_off + 2.0 * loss_open_kl_p + 2.0 * loss_open_h + 0.5 * loss_open_v

            # Anchor loss: strict KL/MSE preservation on mid/late + comms-OFF states
            ag, ap, aoff, ah, av = student(anchor_obs_t[ai])
            loss_anc_g = F.kl_div(F.log_softmax(ag, dim=-1), t_ag_prob[ai], reduction="batchmean")
            loss_anc_p = F.kl_div(F.log_softmax(ap, dim=-1), t_ap_prob[ai], reduction="batchmean")
            loss_anc_off = F.mse_loss(aoff, t_aoff[ai])
            loss_anc_h = F.binary_cross_entropy_with_logits(ah, t_ah_prob[ai])
            loss_anc_v = F.mse_loss(av, t_av[ai])
            loss_anchor = 2.0 * loss_anc_g + 1.5 * loss_anc_p + 2.0 * loss_anc_off + 2.0 * loss_anc_h + 0.5 * loss_anc_v

            loss = loss_open + args.anchor_weight * loss_anchor
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
            opt.step()
            sched.step()

            if step in (1, 150, 300, 450, args.steps):
                with torch.inference_mode():
                    o_acc = float((student(open_obs_t)[0].argmax(-1) == open_goal_t).float().mean().item())
                    a_match = float((student(anchor_obs_t)[0].argmax(-1) == t_ag.argmax(-1)).float().mean().item())
                print(
                    f"      step {step:3d}/{args.steps} | loss={loss.item():.4f} "
                    f"open_ce={loss_open_goal.item():.4f} anc_kl={loss_anc_g.item():.4f} "
                    f"| open_acc={o_acc:.3f} anchor_match={a_match:.3f}"
                )

        student.eval()
        # Save calibrated checkpoint + export TorchScript
        cal_ckpt = dict(ckpt)
        cal_ckpt["model"] = {k: v.cpu() for k, v in student.state_dict().items()}
        cal_ckpt["v13_1_opening_calibrated"] = True
        torch.save(cal_ckpt, best_pt)
        export_v12_policy_torchscript(best_pt, ts_path)
        ts_sha = _sha256(ts_path)

        # Verify 100-step TorchScript numerical parity
        ts_mod = torch.jit.load(str(ts_path), map_location="cpu")
        ts_mod.eval()
        max_diff = 0.0
        with torch.inference_mode():
            for i in range(min(100, len(open_obs))):
                x = open_obs_t[i : i + 1]
                g, p, off, h, _ = student(x)
                ref = torch.cat([g, p, off, h.unsqueeze(-1)], dim=-1)
                got = ts_mod(x)
                max_diff = max(max_diff, float((ref - got).abs().max().item()))
        print(f"[3/4] Exported {ts_path} (sha256[:16]={ts_sha[:16]}, 100-step TS max_diff={max_diff:.2e})")

    # Verify all 5 openings
    five_res = verify_five_openings_ts(ts_path, arena, seed=2095)
    print("\n=== 5-Preset Opening Verification (seed=2095, raw TS, margin=0.30) ===")
    for preset, info in five_res.items():
        s0 = info["step0"]
        ok = "PASS" if s0["goal_id"] == s0["expected_goal_id"] else "MISS"
        print(
            f"  [{ok}] {preset:16s} | step0 g={s0['goal_id']} (exp {s0['expected_goal_id']}) "
            f"off={s0['offset']} | snaps={info['snaps']} | min_x={info['min_x_45s']} "
            f"red_op={info['red_outpost_hp_45s']} bs_hp={info['blue_sentry_hp_45s']}"
        )

    # Full 24-ep internal evaluation
    print("\n[4/4] Running 24-episode V13.1 internal evaluation...")
    _, make_eval_cfg, _ = build_training_and_eval_configs(preset="v13_1")
    v11_path = Path("outputs/v11_4_imca_main/best_model.pt")
    v11_fn = _make_frozen_v10_or_v11_opponent(v11_path, deterministic=True) if v11_path.exists() else make_opponent("kite")
    peer_fn = _make_v12_opponent(ckpt["model"], hidden=hidden, deterministic=True)
    eval_res = evaluate_v12(
        student,
        arena,
        v11_eval_fn=v11_fn,
        v12_peer_fn=peer_fn,
        eval_cfg_builder=make_eval_cfg,
    )
    print(
        f"      EVAL score={eval_res['score']:.2f} | scr={eval_res['scr_wr']:.3f} "
        f"v11={eval_res['v11_wr']:.3f} peer={eval_res['peer_wr']:.3f} nc={eval_res['nocomms_wr']:.3f} "
        f"ctrl={eval_res['ctrl_diff']:+.1f} d/ep={eval_res['deaths_per_ep']:.2f} "
        f"lowSafe={eval_res['lowhp_safe_rate']:.2f} "
        f"viol={eval_res['viol']}+{eval_res['steep_viol']} "
        f"({time.time() - t0:.1f}s total)"
    )

    cal_report = {
        "ts_path": str(ts_path),
        "ts_sha256": ts_sha,
        "ts_max_diff": max_diff,
        "five_openings_seed2095": five_res,
        "eval_24ep": eval_res,
    }
    (out_dir / "v13_1_opening_calibration.json").write_text(
        json.dumps(cal_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Saved report -> {out_dir / 'v13_1_opening_calibration.json'}")


if __name__ == "__main__":
    main()
