"""High-Throughput Multi-Process Vectorized PPO & >=18-Hour V8 Marathon Trainer.

Designed for full, safe hardware utilization on Intel i7-14650HX (24 threads,
15 GiB RAM, 19 GiB free disk):
  - Fork-based SubprocVecEnv (copy-on-write shared read-only CAD ArenaMap25D)
  - Hard resource guardrails (>=2.0 GiB MemAvailable, >=5.0 GiB free disk)
  - Multi-stage >=18-hour curriculum:
      Stage 1 (Parallel 8+8 envs): Warm-start from V7 vs Fresh-from-scratch (zero old-outpost bias)
      Stage 2 (Parallel 8+8 envs): Cross-track Champion League (80/20 balanced vs 65/35 hard no-comms)
      Stage 3 (12 envs polish loop): Anti-forgetting PFSP league polish until elapsed >= min_hours
      Stage 4: Comprehensive final acceptance tournament + TorchScript p50/p95/p99/max latency report
  - Continuously exports verified zero-violation TorchScript champion model
    (`outputs/v8_realistic_main/sentry_policy_2027_v8_semantic.ts.pt`) at every new global best.
"""
from __future__ import annotations

import argparse
import fcntl
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical, Normal

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rmuc2027_sim.deploy_adapter import (
    SEMANTIC_POLICY_OBS_DIM,
    HybridSemanticActorCritic,
    SentryPolicyAdapter,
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

DEFAULT_V7_CKPT = ROOT / "outputs/v7_semantic_main/best_model.pt"
NUM_ACTIONS = len(TacticalAction)
BASE_LEAGUE_NAMES = frozenset(
    {"v2_seedA", "v2_seedB", "v3_best", "v4_best", "v5_best", "v6_best", "v7_best"}
)
MIN_FREE_RAM_GIB = 3.0
MIN_SPAWN_RAM_GIB = 4.0
MIN_FREE_DISK_GIB = 5.0
OTHER_HEAVY_RSS_GIB = 2.5


def detect_other_heavy_processes() -> List[Dict[str, Any]]:
    """Detect non-self processes consuming > OTHER_HEAVY_RSS_GIB RAM (e.g. concurrent IsaacLab jobs)."""
    my_pid = os.getpid()
    my_ppid = os.getppid()
    heavy: List[Dict[str, Any]] = []
    proc_root = Path("/proc")
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid in (my_pid, my_ppid):
            continue
        try:
            status_txt = (entry / "status").read_text(encoding="utf-8", errors="ignore")
            rss_kb = 0
            ppid = -1
            for line in status_txt.splitlines():
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                elif line.startswith("PPid:"):
                    ppid = int(line.split()[1])
            if ppid == my_pid:
                continue
            rss_gib = rss_kb / (1024.0 * 1024.0)
            if rss_gib >= OTHER_HEAVY_RSS_GIB:
                cmdline = (entry / "cmdline").read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
                heavy.append({"pid": pid, "rss_gib": round(rss_gib, 2), "cmd": cmdline[:140]})
        except OSError:
            continue
    return heavy


def read_system_resources() -> Dict[str, float]:
    """Read MemAvailable (GiB), SwapUsed (GiB), process RSS (MiB), and disk free (GiB)."""
    mem_avail_kb = 0.0
    swap_total_kb = 0.0
    swap_free_kb = 0.0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                mem_avail_kb = float(line.split()[1])
            elif line.startswith("SwapTotal:"):
                swap_total_kb = float(line.split()[1])
            elif line.startswith("SwapFree:"):
                swap_free_kb = float(line.split()[1])
    except OSError:
        pass
    rss_kb = 0.0
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
                break
    except OSError:
        pass
    du = shutil.disk_usage(str(ROOT))
    return {
        "mem_avail_gib": round(mem_avail_kb / (1024.0 * 1024.0), 2),
        "swap_used_gib": round(max(0.0, swap_total_kb - swap_free_kb) / (1024.0 * 1024.0), 2),
        "self_rss_mib": round(rss_kb / 1024.0, 1),
        "disk_free_gib": round(du.free / (1024.0 ** 3), 2),
    }


def _match_won_blue(env: RMUC2027SentryEnv) -> bool:
    b_a = env.robots["blue_sentry"].alive
    r_a = env.robots["red_sentry"].alive
    if b_a != r_a:
        return bool(b_a)
    if (env.blue_base_hp <= 0.0) != (env.red_base_hp <= 0.0):
        return bool(env.red_base_hp <= 0.0)
    return bool(
        (env.blue_control_score + env.blue_mining_score)
        > (env.red_control_score + env.red_mining_score)
    )


def _worker_loop(
    conn: Any,
    worker_id: int,
    base_seed: int,
    match_cfg: MatchConfig,
    random_queue_prob: float,
    mid_match_inject_prob: float,
    league_prob: float,
    shared_arena: Any,
) -> None:
    """Isolated fork worker running one V8 environment with local opponent cache."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    rng = np.random.default_rng(np.random.SeedSequence([base_seed, 4201, worker_id]))
    env = RMUC2027SentryEnv(arena=shared_arena, config=match_cfg, seed=base_seed + worker_id * 1000)

    opp_cache: Dict[str, Callable] = {}
    pool_names: List[str] = []
    pool_weights: np.ndarray = np.array([], dtype=np.float64)

    ep_idx = 0
    cur_opp_name: Optional[str] = None
    next_inject_t = 9999.0
    inject_seq = 0

    def pick_opp() -> Tuple[Optional[str], Callable]:
        if pool_names and rng.random() < league_prob:
            probs = pool_weights / max(1e-9, float(pool_weights.sum()))
            idx = int(rng.choice(len(pool_names), p=probs))
            name = pool_names[idx]
            return name, opp_cache[name]
        style = str(rng.choice(OPPONENT_STYLES))
        return None, make_opponent(style)

    def reset_ep() -> np.ndarray:
        nonlocal ep_idx, cur_opp_name, next_inject_t, inject_seq
        ep_idx += 1
        cur_opp_name, opp_fn = pick_opp()
        if rng.random() < random_queue_prob:
            env.set_semantic_queue("blue", build_randomized_queue("blue", rng))
        else:
            preset = str(rng.choice(PRESET_TACTIC_NAMES))
            env.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        obs_arr, _ = env.reset(seed=base_seed + worker_id * 100_000 + ep_idx, opponent_policy=opp_fn)
        has_comms = env.team_has_radar_comms.get("blue", True)
        next_inject_t = (
            float(rng.uniform(15.0, 35.0))
            if (has_comms and rng.random() < mid_match_inject_prob)
            else 9999.0
        )
        inject_seq = 0
        return obs_arr

    obs: Optional[np.ndarray] = None
    try:
        while True:
            cmd, payload = conn.recv()
            if cmd == "sync_pool":
                # payload: (new_entries: list[(name, kind, state_dict)], names: list[str], weights: list[float])
                new_entries, names, weights = payload
                for name, kind, sd in new_entries:
                    if name not in opp_cache:
                        opp_cache[name] = (
                            make_policy_opponent_99(sd, deterministic=False)
                            if kind == "frozen_99"
                            else make_policy_opponent_hybrid(sd, deterministic=False)
                        )
                # Prune evicted snapshots from worker cache to bound RAM
                keep = set(names)
                for stale in [k for k in opp_cache if k not in keep]:
                    del opp_cache[stale]
                pool_names = list(names)
                pool_weights = np.asarray(weights, dtype=np.float64)
                conn.send("ok")
            elif cmd == "reset":
                obs = reset_ep()
                conn.send(obs)
            elif cmd == "step":
                act_id, dx_n, dy_n = payload
                if env.match_time_s >= next_inject_t:
                    inject_seq += 1
                    inject_random_preemption(env, rng, inject_seq)
                    next_inject_t = env.match_time_s + float(rng.uniform(22.0, 45.0))
                next_obs, reward, term, trunc, _ = env.step((act_id, dx_n, dy_n))
                done = bool(term or trunc)
                ep_result = None
                if done:
                    ep_result = (cur_opp_name, _match_won_blue(env), int(env.restricted_zone_violations))
                    next_obs = reset_ep()
                obs = next_obs
                conn.send((obs, float(reward), done, ep_result))
            elif cmd == "close":
                break
    finally:
        conn.close()


class ForkVecEnv:
    """Copy-on-write fork vectorized V8 environment manager."""

    def __init__(
        self,
        num_envs: int,
        base_seed: int,
        match_cfg: MatchConfig,
        random_queue_prob: float,
        mid_match_inject_prob: float,
        league_prob: float,
        shared_arena: Any,
    ) -> None:
        self.num_envs = int(num_envs)
        ctx = mp.get_context("fork")
        self.parents: List[Any] = []
        self.procs: List[Any] = []
        self._sent_names: set[str] = set()

        for wid in range(self.num_envs):
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(
                target=_worker_loop,
                args=(
                    c_conn,
                    wid,
                    base_seed,
                    match_cfg,
                    random_queue_prob,
                    mid_match_inject_prob,
                    league_prob,
                    shared_arena,
                ),
                daemon=True,
            )
            proc.start()
            c_conn.close()
            self.parents.append(p_conn)
            self.procs.append(proc)

    def sync_pool(self, pool: PFSPPool) -> None:
        names = [str(e["name"]) for e in pool.entries]
        weights = [((1.0 - (e["wins"] / max(1, e["games"]))) ** 1.5 + 0.15) for e in pool.entries]
        new_entries = [
            (str(e["name"]), str(e["kind"]), e["state_dict"])
            for e in pool.entries
            if str(e["name"]) not in self._sent_names
        ]
        self._sent_names = set(names)
        payload = (new_entries, names, weights)
        for p in self.parents:
            p.send(("sync_pool", payload))
        for p in self.parents:
            p.recv()

    def reset(self) -> np.ndarray:
        for p in self.parents:
            p.send(("reset", None))
        return np.stack([p.recv() for p in self.parents], axis=0)

    def step(self, actions: Sequence[Tuple[int, float, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Any]]:
        for p, act in zip(self.parents, actions):
            p.send(("step", act))
        obs_l, rew_l, done_l, ep_res = [], [], [], []
        for p in self.parents:
            o, r, d, res = p.recv()
            obs_l.append(o)
            rew_l.append(r)
            done_l.append(d)
            if res is not None:
                ep_res.append(res)
        return (
            np.stack(obs_l, axis=0),
            np.asarray(rew_l, dtype=np.float32),
            np.asarray(done_l, dtype=np.float32),
            ep_res,
        )

    def close(self) -> None:
        for p in self.parents:
            try:
                p.send(("close", None))
            except Exception:
                pass
            try:
                p.close()
            except Exception:
                pass
        for proc in self.procs:
            proc.join(timeout=5.0)
            if proc.is_alive():
                proc.terminate()


def evaluate_v8_policy(
    model: HybridSemanticActorCritic,
    arena: Any,
    pool: PFSPPool,
    *,
    seed_base: int = 920_000,
    deep: bool = False,
) -> Dict[str, Any]:
    """Evaluate across presets (comms-on), frozen league, random+live preemption, and explicit 0% no-comms."""
    model.eval()
    eval_cfg = MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=1.0)
    env = RMUC2027SentryEnv(arena=arena, config=eval_cfg, seed=seed_base)
    nc_cfg = MatchConfig.v8_realistic(domain_randomization=False, radar_comms_probability=0.0)
    nc_env = RMUC2027SentryEnv(arena=arena, config=nc_cfg, seed=seed_base + 50_000)

    def run_ep(e_inst: RMUC2027SentryEnv, opp: Callable, seed: int, preset: Optional[str], live_inject: bool) -> Tuple[bool, float, int, float, float]:
        ep_rng = np.random.default_rng(seed + 157)
        if preset is None:
            e_inst.set_semantic_queue("blue", build_randomized_queue("blue", ep_rng))
        else:
            e_inst.set_semantic_queue("blue", build_preset_queue(preset, team="blue"))
        obs, _ = e_inst.reset(seed=seed, opponent_policy=opp)
        aligned, steps = 0, 0
        jitters: List[float] = []
        allow_inj = live_inject and e_inst.team_has_radar_comms.get("blue", True)
        next_inj = float(ep_rng.uniform(14.0, 30.0)) if allow_inj else 9999.0
        inj_seq = 0
        while True:
            if allow_inj and e_inst.match_time_s >= next_inj:
                inj_seq += 1
                if inject_random_preemption(e_inst, ep_rng, inj_seq):
                    obs = e_inst._build_observation()
                next_inj = e_inst.match_time_s + float(ep_rng.uniform(22.0, 40.0))
            with torch.no_grad():
                t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, off_mean, _ = model(t)
                act_id = int(torch.argmax(logits, dim=-1).item())
                dx_n, dy_n = float(off_mean[0, 0].item()), float(off_mean[0, 1].item())
            obs, _, term, trunc, info = e_inst.step((act_id, dx_n, dy_n))
            steps += 1
            aligned += int(bool(info.get("semantic_aligned")))
            jitters.append(float(info.get("offset_jitter", 0.0)))
            if term or trunc:
                break
        won = _match_won_blue(e_inst)
        ctrl_diff = e_inst.blue_control_score - e_inst.red_control_score
        return won, ctrl_diff, int(e_inst.restricted_zone_violations), aligned / max(1, steps), float(np.mean(jitters))

    n_scr_reps = 4 if deep else 1
    n_lg_presets = PRESET_TACTIC_NAMES if deep else ("central_control", "rush_outpost")
    n_rnd_reps = 5 if deep else 2
    nc_styles = OPPONENT_STYLES if deep else ("rush", "kite", "defend")
    n_nc_reps = 2 if deep else 1

    pre_scr_w, pre_scr_n = 0, 0
    pre_ctrl, pre_acc, pre_jit = [], [], []
    viol = 0
    ep_i = 0

    for preset in PRESET_TACTIC_NAMES:
        for style in OPPONENT_STYLES:
            for _ in range(n_scr_reps):
                w, cd, v, acc, jit = run_ep(env, make_opponent(style), seed_base + ep_i, preset, False)
                pre_scr_w += int(w); pre_scr_n += 1; pre_ctrl.append(cd); pre_acc.append(acc); pre_jit.append(jit); viol += v
                ep_i += 1

    frozen_all = [e for e in pool.entries if e["kind"] in ("frozen_99", "frozen_hybrid")]
    frozen_base = [e for e in frozen_all if str(e["name"]) in BASE_LEAGUE_NAMES]
    frozen_peers = [e for e in frozen_all if str(e["name"]) not in BASE_LEAGUE_NAMES]
    if not frozen_base:
        frozen_base = frozen_all
    pre_lg_w, pre_lg_n = 0, 0
    for e in frozen_base:
        opp = (
            make_policy_opponent_99(e["state_dict"], deterministic=True)
            if e["kind"] == "frozen_99"
            else make_policy_opponent_hybrid(e["state_dict"], deterministic=True)
        )
        for preset in n_lg_presets:
            w, cd, v, acc, jit = run_ep(env, opp, seed_base + 10_000 + ep_i, preset, False)
            pre_lg_w += int(w); pre_lg_n += 1; pre_ctrl.append(cd); pre_acc.append(acc); pre_jit.append(jit); viol += v
            ep_i += 1

    peer_w, peer_n = 0, 0
    for e in frozen_peers:
        opp = (
            make_policy_opponent_99(e["state_dict"], deterministic=True)
            if e["kind"] == "frozen_99"
            else make_policy_opponent_hybrid(e["state_dict"], deterministic=True)
        )
        for preset in n_lg_presets:
            w, _, v, _, _ = run_ep(env, opp, seed_base + 15_000 + ep_i, preset, False)
            peer_w += int(w); peer_n += 1; viol += v
            ep_i += 1

    rnd_acc_l, rnd_w, rnd_n = [], 0, 0
    for style in OPPONENT_STYLES:
        for _ in range(n_rnd_reps):
            w, _, v, acc, _ = run_ep(env, make_opponent(style), seed_base + 20_000 + ep_i, None, True)
            rnd_w += int(w); rnd_n += 1; rnd_acc_l.append(acc); viol += v
            ep_i += 1

    nc_w, nc_n, nc_acc_l = 0, 0, []
    for preset in PRESET_TACTIC_NAMES:
        for style in nc_styles:
            for _ in range(n_nc_reps):
                w, _, v, acc, _ = run_ep(nc_env, make_opponent(style), seed_base + 50_000 + ep_i, preset, False)
                nc_w += int(w); nc_n += 1; nc_acc_l.append(acc); viol += v
                ep_i += 1

    scr_wr = pre_scr_w / max(1, pre_scr_n)
    lg_wr = pre_lg_w / max(1, pre_lg_n)
    peer_wr = (peer_w / peer_n) if peer_n > 0 else -1.0
    nc_wr = nc_w / max(1, nc_n)
    rnd_wr = rnd_w / max(1, rnd_n)
    p_acc = float(np.mean(pre_acc))
    r_acc = float(np.mean(rnd_acc_l))
    nc_acc = float(np.mean(nc_acc_l))
    m_cd = float(np.mean(pre_ctrl))
    m_jit = float(np.mean(pre_jit))
    viol_pen = 50.0 * viol
    score = (
        0.28 * scr_wr + 0.30 * lg_wr + 0.17 * nc_wr + 0.10 * p_acc + 0.10 * r_acc + 0.05 * nc_acc
    ) * 100.0 + m_cd * 0.08 - m_jit * 8.0 - viol_pen
    model.train()
    return {
        "eval_eps": pre_scr_n + pre_lg_n + peer_n + rnd_n + nc_n,
        "pre_scr_wr": round(scr_wr, 4),
        "pre_lg_wr": round(lg_wr, 4),
        "v8_peer_wr": round(peer_wr, 4) if peer_n > 0 else None,
        "nocomms_wr": round(nc_wr, 4),
        "rnd_wr": round(rnd_wr, 4),
        "pre_acc": round(p_acc, 4),
        "rnd_acc": round(r_acc, 4),
        "nocomms_acc": round(nc_acc, 4),
        "ctrl_diff": round(m_cd, 2),
        "jitter": round(m_jit, 4),
        "viol": viol,
        "score": round(score, 2),
    }


def load_base_league_pool(extra_hybrid_ckpts: Sequence[Tuple[str, Path]], max_snapshots: int = 8) -> PFSPPool:
    pool = PFSPPool(max_snapshots=max_snapshots)
    for name, path in (
        ("v2_seedA", DEFAULT_SEED_A_CKPT),
        ("v2_seedB", DEFAULT_SEED_B_CKPT),
        ("v3_best", DEFAULT_V3_CKPT),
        ("v4_best", DEFAULT_V4_CKPT),
        ("v5_best", DEFAULT_V5_CKPT),
    ):
        pool.add_frozen_99(name, path)
    for name, path in (("v6_best", DEFAULT_V6_CKPT), ("v7_best", DEFAULT_V7_CKPT), *extra_hybrid_ckpts):
        if Path(path).exists():
            add_frozen_hybrid(pool, name, path)
    return pool


def run_vec_track(
    *,
    track_name: str,
    out_dir: Path,
    total_steps: int,
    num_envs: int,
    rollout_steps_per_env: int,
    eval_every_steps: int,
    lr_start: float,
    lr_end: float,
    ent_start: float,
    ent_end: float,
    league_prob: float,
    comms_prob: float,
    random_queue_prob: float,
    mid_match_inject_prob: float,
    seed: int,
    warm_start: Optional[Path],
    extra_frozen: Sequence[Tuple[str, Path]],
    global_best_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run one multi-process vectorized PPO training track."""
    torch.set_num_threads(2)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)

    # Pre-warm shared read-only CAD arena + views BEFORE fork() for Linux copy-on-write
    raw_arena = load_default_arena()
    v8_arena = raw_arena.with_central_obstacle_los_height(2.2)
    _ = v8_arena.with_heavy_stairs_nav()

    match_cfg = MatchConfig.v8_realistic(
        domain_randomization=True,
        radar_comms_probability=comms_prob,
    )
    model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=128)
    if warm_start is not None and warm_start.exists():
        ck = torch.load(warm_start, map_location="cpu", weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        if "offset_head.weight" in sd and sd["net.0.weight"].shape[1] == SEMANTIC_POLICY_OBS_DIM:
            model.load_state_dict(sd)
            print(f"[{track_name}] Warm-started from {warm_start}", flush=True)
        else:
            model.warm_start_from_99dim(warm_start)
            print(f"[{track_name}] Warm-started (99->131) from {warm_start}", flush=True)
    else:
        print(f"[{track_name}] Initialized FRESH from scratch (seed={seed})", flush=True)

    pool = load_base_league_pool(extra_frozen, max_snapshots=8)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr_start, eps=1e-5)
    metrics_path = out_dir / "metrics.jsonl"
    schema_meta = semantic_schema_metadata()

    vec_env = ForkVecEnv(
        num_envs=num_envs,
        base_seed=seed,
        match_cfg=match_cfg,
        random_queue_prob=random_queue_prob,
        mid_match_inject_prob=mid_match_inject_prob,
        league_prob=league_prob,
        shared_arena=raw_arena,
    )
    vec_env.sync_pool(pool)
    obs = vec_env.reset()  # (N, 131)

    T = int(rollout_steps_per_env)
    N = int(num_envs)
    batch_size = T * N
    minibatch_size = min(512, max(128, batch_size // 8))
    gamma, gae_lambda, clip_eps = 0.99, 0.95, 0.2
    vf_coef, offset_ent_coef, max_grad_norm = 0.5, 0.004, 0.5

    obs_buf = np.zeros((T, N, SEMANTIC_POLICY_OBS_DIM), dtype=np.float32)
    act_buf = np.zeros((T, N), dtype=np.int64)
    off_buf = np.zeros((T, N, 2), dtype=np.float32)
    logp_buf = np.zeros((T, N), dtype=np.float32)
    rew_buf = np.zeros((T, N), dtype=np.float32)
    done_buf = np.zeros((T, N), dtype=np.float32)
    val_buf = np.zeros((T, N), dtype=np.float32)

    global_step = 0
    next_eval = eval_every_steps
    best_score = -1e9
    best_metrics: Dict[str, Any] = {}
    t_start = time.perf_counter()

    def record_pool_by_name(opp_name: Optional[str], won: bool) -> None:
        if opp_name is None:
            return
        for idx, entry in enumerate(pool.entries):
            if entry["name"] == opp_name:
                pool.record(idx, won)
                return

    print(
        f"[{track_name}] START total_steps={total_steps:,} envs={N} T={T} batch={batch_size} "
        f"comms={comms_prob:.2f} league={league_prob:.2f} frozen={len(pool.entries)} res={read_system_resources()}",
        flush=True,
    )

    try:
        while global_step < total_steps:
            model.eval()
            for t_i in range(T):
                obs_buf[t_i] = obs
                with torch.no_grad():
                    t_obs = torch.from_numpy(obs)
                    logits, off_mean, val = model(t_obs)
                    cat_dist = Categorical(logits=logits)
                    act_t = cat_dist.sample()
                    off_std = torch.exp(torch.clamp(model.offset_logstd, -3.0, 0.5))
                    norm_dist = Normal(off_mean, off_std)
                    clipped_off = torch.clamp(norm_dist.sample(), -1.0, 1.0)
                    logp = cat_dist.log_prob(act_t) + norm_dist.log_prob(clipped_off).sum(dim=-1)

                act_np = act_t.numpy()
                off_np = clipped_off.numpy()
                act_buf[t_i] = act_np
                off_buf[t_i] = off_np
                logp_buf[t_i] = logp.numpy()
                val_buf[t_i] = val.numpy()

                actions = [(int(act_np[e]), float(off_np[e, 0]), float(off_np[e, 1])) for e in range(N)]
                next_obs, rewards, dones, ep_results = vec_env.step(actions)
                rew_buf[t_i] = rewards
                done_buf[t_i] = dones
                obs = next_obs
                global_step += N

                for opp_name, won, _ in ep_results:
                    record_pool_by_name(opp_name, won)

            with torch.no_grad():
                _, _, last_val = model(torch.from_numpy(obs))
                last_v = last_val.numpy()

            adv = np.zeros((T, N), dtype=np.float32)
            last_gae = np.zeros(N, dtype=np.float32)
            for t_i in reversed(range(T)):
                next_nt = 1.0 - done_buf[t_i]
                next_v = last_v if t_i == T - 1 else val_buf[t_i + 1]
                delta = rew_buf[t_i] + gamma * next_v * next_nt - val_buf[t_i]
                last_gae = delta + gamma * gae_lambda * next_nt * last_gae
                adv[t_i] = last_gae
            ret = adv + val_buf
            adv_flat = adv.reshape(-1)
            adv_flat = (adv_flat - adv_flat.mean()) / (adv_flat.std() + 1e-8)

            prog = min(1.0, global_step / float(max(1, total_steps)))
            cos_w = 0.5 * (1.0 + math.cos(math.pi * prog))
            cur_lr = lr_end + (lr_start - lr_end) * cos_w
            cur_ent = ent_end + (ent_start - ent_end) * cos_w
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            model.train()
            t_obs_all = torch.from_numpy(obs_buf.reshape(batch_size, SEMANTIC_POLICY_OBS_DIM))
            t_act_all = torch.from_numpy(act_buf.reshape(batch_size))
            t_off_all = torch.from_numpy(off_buf.reshape(batch_size, 2))
            t_logp_all = torch.from_numpy(logp_buf.reshape(batch_size))
            t_adv_all = torch.from_numpy(adv_flat)
            t_ret_all = torch.from_numpy(ret.reshape(batch_size))

            indices = np.arange(batch_size)
            for _ in range(4):
                rng.shuffle(indices)
                for start in range(0, batch_size, minibatch_size):
                    mb = indices[start : start + minibatch_size]
                    logits, off_mean, values = model(t_obs_all[mb])
                    cat_dist = Categorical(logits=logits)
                    off_std = torch.exp(torch.clamp(model.offset_logstd, -3.0, 0.5))
                    norm_dist = Normal(off_mean, off_std)

                    new_logp = cat_dist.log_prob(t_act_all[mb]) + norm_dist.log_prob(t_off_all[mb]).sum(dim=-1)
                    ratio = torch.exp(new_logp - t_logp_all[mb])
                    mb_adv = t_adv_all[mb]
                    pg_loss = torch.max(
                        -mb_adv * ratio,
                        -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps),
                    ).mean()
                    v_loss = 0.5 * ((values - t_ret_all[mb]) ** 2).mean()
                    loss = (
                        pg_loss
                        + vf_coef * v_loss
                        - cur_ent * cat_dist.entropy().mean()
                        - offset_ent_coef * norm_dist.entropy().sum(dim=-1).mean()
                    )
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    optimizer.step()

            if global_step >= next_eval or global_step >= total_steps:
                ev = evaluate_v8_policy(model, raw_arena, pool, seed_base=920_000, deep=False)
                res = read_system_resources()
                sps = global_step / max(1e-6, time.perf_counter() - t_start)
                rec = {
                    "track": track_name,
                    "step": global_step,
                    "elapsed_s": round(time.perf_counter() - t_start, 1),
                    "sps": round(sps, 1),
                    "lr": round(cur_lr, 7),
                    "ent": round(cur_ent, 5),
                    **ev,
                    **res,
                }
                with metrics_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                peer_str = f" peer={ev['v8_peer_wr']:.3f}" if ev.get("v8_peer_wr") is not None else ""
                print(
                    f"[{track_name} {global_step:9,d}/{total_steps:,d}] sps={sps:6.1f} "
                    f"scr={ev['pre_scr_wr']:.3f} lg={ev['pre_lg_wr']:.3f}{peer_str} nc={ev['nocomms_wr']:.3f} "
                    f"acc={ev['pre_acc']:.3f}/{ev['rnd_acc']:.3f} ctrl={ev['ctrl_diff']:+.1f} "
                    f"viol={ev['viol']} score={ev['score']:.2f} | ram={res['mem_avail_gib']}G disk={res['disk_free_gib']}G",
                    flush=True,
                )
                ckpt_payload = {
                    "model": model.state_dict(),
                    "step": global_step,
                    "track": track_name,
                    "metrics": ev,
                    "semantic_schema": schema_meta,
                }
                torch.save(ckpt_payload, out_dir / "latest_model.pt")
                if ev["viol"] == 0 and ev["score"] > best_score:
                    best_score = ev["score"]
                    best_metrics = dict(ev)
                    torch.save(ckpt_payload, out_dir / "best_model.pt")
                    export_hybrid_policy_torchscript(
                        out_dir / "best_model.pt",
                        out_dir / f"{track_name}_best.ts.pt",
                    )
                    # Promote to global champion if better than existing global best
                    if global_best_dir is not None:
                        _maybe_promote_global_best(
                            out_dir / "best_model.pt",
                            track_name,
                            best_score,
                            ev,
                            global_best_dir,
                        )

                pool.add_snapshot(f"{track_name}_s{global_step}", model)
                vec_env.sync_pool(pool)
                gc.collect()

                # Hard resource guardrail
                if res["mem_avail_gib"] < MIN_FREE_RAM_GIB or res["disk_free_gib"] < MIN_FREE_DISK_GIB:
                    print(
                        f"[{track_name}] RESOURCE GUARDRAIL WARNING: mem_avail={res['mem_avail_gib']}G "
                        f"disk_free={res['disk_free_gib']}G — pausing 30s & running GC",
                        flush=True,
                    )
                    time.sleep(30.0)
                    gc.collect()

                next_eval += eval_every_steps
    finally:
        vec_env.close()

    if not (out_dir / "best_model.pt").exists():
        shutil.copy2(out_dir / "latest_model.pt", out_dir / "best_model.pt")
        export_hybrid_policy_torchscript(out_dir / "best_model.pt", out_dir / f"{track_name}_best.ts.pt")

    summary = {
        "track": track_name,
        "total_steps": global_step,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "best_score": round(best_score, 2),
        "best_metrics": best_metrics,
        "best_ckpt": str(out_dir / "best_model.pt"),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def _maybe_promote_global_best(
    cand_ckpt: Path,
    track_name: str,
    cand_score: float,
    metrics: Dict[str, Any],
    global_dir: Path,
) -> bool:
    """Atomically promote a zero-violation candidate to the global champion TorchScript model (process-safe)."""
    global_dir.mkdir(parents=True, exist_ok=True)
    lock_file = global_dir / ".promote.lock"
    meta_file = global_dir / "champion_meta.json"
    with lock_file.open("w", encoding="utf-8") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            cur_best = -1e9
            if meta_file.exists():
                try:
                    cur_best = float(json.loads(meta_file.read_text(encoding="utf-8")).get("score", -1e9))
                except Exception:
                    cur_best = -1e9
            if cand_score <= cur_best:
                return False
            tmp_pt = global_dir / f".best_model_{os.getpid()}.pt.tmp"
            shutil.copy2(cand_ckpt, tmp_pt)
            os.replace(tmp_pt, global_dir / "best_model.pt")
            ts_path = global_dir / "sentry_policy_2027_v8_semantic.ts.pt"
            tmp_ts = global_dir / f".ts_{os.getpid()}.pt.tmp"
            export_hybrid_policy_torchscript(global_dir / "best_model.pt", tmp_ts)
            os.replace(tmp_ts, ts_path)
            meta_file.write_text(
                json.dumps(
                    {
                        "track": track_name,
                        "score": round(cand_score, 2),
                        "metrics": metrics,
                        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "torchscript": str(ts_path),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"[GLOBAL CHAMPION UPDATED] track={track_name} score={cand_score:.2f} -> {ts_path}", flush=True)
            return True
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def run_final_acceptance(
    global_dir: Path,
    extra_frozen: Sequence[Tuple[str, Path]],
    finalist_ckpts: Optional[Sequence[Tuple[str, Path]]] = None,
) -> Dict[str, Any]:
    """Run finalist tournament + deep acceptance + CPU TorchScript latency report."""
    arena = load_default_arena()
    pool = load_base_league_pool(extra_frozen, max_snapshots=16)

    # Hold apples-to-apples finalist playoff across all stage champions (including V8 peer league)
    best_pt = global_dir / "best_model.pt"
    ts_path = global_dir / "sentry_policy_2027_v8_semantic.ts.pt"
    playoff_results: List[Dict[str, Any]] = []
    candidates: List[Tuple[str, Path]] = []
    seen_paths: set[str] = set()
    for cname, cpath in [("global_running_best", best_pt), *(finalist_ckpts or [])]:
        p = Path(cpath)
        if p.exists() and str(p.resolve()) not in seen_paths:
            seen_paths.add(str(p.resolve()))
            candidates.append((cname, p))

    chosen_name, chosen_ckpt = "global_running_best", best_pt
    if len(candidates) > 1:
        print(f"=== STAGE 4 PLAYOFF: Comparing {len(candidates)} finalists on unified held-out seeds ===", flush=True)
        best_playoff_key = (-1, -1e9)
        for cname, cpath in candidates:
            m = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=128)
            ck = torch.load(cpath, map_location="cpu", weights_only=True)
            m.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
            ev = evaluate_v8_policy(m, arena, pool, seed_base=960_000, deep=False)
            peer_bonus = 15.0 * float(ev["v8_peer_wr"]) if ev.get("v8_peer_wr") is not None else 0.0
            unified_score = round(float(ev["score"]) + peer_bonus, 2)
            playoff_results.append({"name": cname, "ckpt": str(cpath), "unified_score": unified_score, **ev})
            print(
                f"  [PLAYOFF] {cname:22s} scr={ev['pre_scr_wr']:.3f} lg={ev['pre_lg_wr']:.3f} "
                f"peer={ev.get('v8_peer_wr')} nc={ev['nocomms_wr']:.3f} viol={ev['viol']} "
                f"base_score={ev['score']:.2f} unified={unified_score:.2f}",
                flush=True,
            )
            rank_key = (1 if ev["viol"] == 0 else 0, unified_score)
            if rank_key > best_playoff_key:
                best_playoff_key = rank_key
                chosen_name, chosen_ckpt = cname, cpath
        if chosen_ckpt.resolve() != best_pt.resolve():
            tmp_pt = global_dir / f".final_best_{os.getpid()}.pt.tmp"
            shutil.copy2(chosen_ckpt, tmp_pt)
            os.replace(tmp_pt, best_pt)
        tmp_ts = global_dir / f".final_ts_{os.getpid()}.pt.tmp"
        export_hybrid_policy_torchscript(best_pt, tmp_ts)
        os.replace(tmp_ts, ts_path)
        print(f"=== PLAYOFF WINNER: {chosen_name} ({chosen_ckpt}) -> {ts_path} ===", flush=True)
    elif not ts_path.exists():
        export_hybrid_policy_torchscript(best_pt, ts_path)

    model = HybridSemanticActorCritic(obs_dim=SEMANTIC_POLICY_OBS_DIM, act_dim=NUM_ACTIONS, hidden=128)
    ck = torch.load(best_pt, map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)

    deep_ev = evaluate_v8_policy(model, arena, pool, seed_base=980_000, deep=True)

    # Benchmark TorchScript CPU inference latency (1000 runs)
    adapter = SentryPolicyAdapter(ts_path, arena=arena, obs_dim=SEMANTIC_POLICY_OBS_DIM)
    obs_dummy = np.zeros(SEMANTIC_POLICY_OBS_DIM, dtype=np.float32)
    for _ in range(30):
        adapter.predict_action_and_offset(obs_dummy)
    lats_ms: List[float] = []
    for _ in range(1000):
        t0 = time.perf_counter()
        adapter.predict_action_and_offset(obs_dummy)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_arr = np.asarray(lats_ms, dtype=np.float64)
    latency = {
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "p95_ms": round(float(np.percentile(lat_arr, 95)), 4),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "max_ms": round(float(lat_arr.max()), 4),
    }
    res = read_system_resources()
    report = {
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selected_champion": chosen_name,
        "selected_ckpt": str(chosen_ckpt),
        "torchscript": str(ts_path),
        "playoff": playoff_results,
        "deep_eval": deep_ev,
        "cpu_latency": latency,
        "resources": res,
        "semantic_schema": semantic_schema_metadata(),
    }
    (global_dir / "final_acceptance.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    peer_line = (
        f"| V8 同代跨阶段冠军互打胜率 | **{deep_ev['v8_peer_wr']*100:.1f}%** |\n"
        if deep_ev.get("v8_peer_wr") is not None
        else ""
    )
    md = (
        f"# RMUC 2027 V8 通用哨兵策略最终验收报告\n\n"
        f"- **完成时间**：{report['completed_at']}\n"
        f"- **最终选定冠军**：`{chosen_name}`\n"
        f"- **可部署 TorchScript 模型**：`{ts_path}`\n"
        f"- **测试样本总量**：`{deep_ev['eval_eps']}` 局真实 5cm CAD 完整对局（独立留出种子 `980000+`）\n"
        f"- **硬件环境**：Intel Core i7-14650HX (24 threads) / 15 GiB RAM (剩余 {res['mem_avail_gib']} GiB) / 磁盘剩余 {res['disk_free_gib']} GiB\n\n"
        f"## 关键指标\n"
        f"| 指标 | 数值 |\n|---|---:|\n"
        f"| 4套预置战术包 vs 6风格脚本胜率 | **{deep_ev['pre_scr_wr']*100:.1f}%** |\n"
        f"| 4套预置战术包 vs V2–V7历代冠军胜率 | **{deep_ev['pre_lg_wr']*100:.1f}%** |\n"
        f"{peer_line}"
        f"| 0%无通信本地6.5m视野回退胜率 | **{deep_ev['nocomms_wr']*100:.1f}%** |\n"
        f"| 随机队列 + 赛中雷达插队胜率 | **{deep_ev['rnd_wr']*100:.1f}%** |\n"
        f"| 指令服从率 (预置 / 随机插队 / 无通信) | **{deep_ev['pre_acc']*100:.1f}% / {deep_ev['rnd_acc']*100:.1f}% / {deep_ev['nocomms_acc']*100:.1f}%** |\n"
        f"| 平均控图净胜分 | **{deep_ev['ctrl_diff']:+.1f}** |\n"
        f"| 偏移平滑抖动 | **{deep_ev['jitter']:.4f}** |\n"
        f"| 禁区违规次数 (R56/R57/R64) | **{deep_ev['viol']}** |\n"
        f"| 综合验收得分 | **{deep_ev['score']:.2f}** |\n"
        f"| CPU 推理延迟 (p50 / p95 / p99 / max) | **{latency['p50_ms']} / {latency['p95_ms']} / {latency['p99_ms']} / {latency['max_ms']} ms** |\n"
    )
    (global_dir / "V8_FINAL_ACCEPTANCE_REPORT.md").write_text(md, encoding="utf-8")
    print(md, flush=True)
    return report


def _spawn_track_subprocess(args_list: List[str], log_path: Path) -> subprocess.Popen:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = f"{ROOT}:{ROOT / 'src'}"
    env["CUDA_VISIBLE_DEVICES"] = ""
    with log_path.open("w", encoding="utf-8") as f:
        return subprocess.Popen(
            [sys.executable, __file__, "--mode", "track", *args_list],
            cwd=str(ROOT),
            env=env,
            stdout=f,
            stderr=subprocess.STDOUT,
        )


def run_marathon(
    out_root: Path,
    min_hours: float,
    smoke_test: bool,
    resume: bool = False,
    prior_hours: float = 0.0,
    max_envs: int = 6,
) -> None:
    """Orchestrate the full >=18-hour multi-stage marathon safely (with lossless --resume)."""
    out_root.mkdir(parents=True, exist_ok=True)
    t_marathon_start = time.perf_counter()
    prior_seconds = max(0.0, float(prior_hours) * 3600.0)
    min_seconds = 0.0 if smoke_test else min_hours * 3600.0
    status_path = out_root / "marathon_status.json"

    def total_elapsed_s() -> float:
        return prior_seconds + (time.perf_counter() - t_marathon_start)

    def write_status(stage: str, extra: Optional[Dict[str, Any]] = None) -> None:
        payload = {
            "stage": stage,
            "elapsed_hours": round(total_elapsed_s() / 3600.0, 3),
            "prior_hours": round(prior_seconds / 3600.0, 3),
            "target_min_hours": min_hours,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "resources": read_system_resources(),
            **(extra or {}),
        }
        status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def wait_for_guardrails(stage_label: str) -> Dict[str, float]:
        while True:
            r = read_system_resources()
            heavy = detect_other_heavy_processes()
            if (
                r["mem_avail_gib"] >= MIN_SPAWN_RAM_GIB
                and r["disk_free_gib"] >= MIN_FREE_DISK_GIB
                and not heavy
            ):
                return r
            write_status(f"{stage_label}_paused_guardrail", {"reason": r, "other_heavy": heavy})
            print(
                f"[GUARDRAIL PAUSE] {stage_label}: mem_avail={r['mem_avail_gib']}G "
                f"disk_free={r['disk_free_gib']}G other_heavy={len(heavy)} — waiting 120s to yield host RAM",
                flush=True,
            )
            time.sleep(120.0)

    s1_warm_ckpt = out_root / "stage1_warm" / "best_model.pt"
    s1_scratch_ckpt = out_root / "stage1_scratch" / "best_model.pt"
    s1_champ = out_root / "best_model.pt"

    if resume and s1_warm_ckpt.exists() and s1_scratch_ckpt.exists():
        print(
            f"=== RESUME: Stage 1 checkpoints verified ({s1_warm_ckpt.name}, {s1_scratch_ckpt.name}); skipping Stage 1 ===",
            flush=True,
        )
    else:
        # Stage 1: Parallel Dual-Track (Warm-Start from V7 + Fresh-From-Scratch)
        # Calibrated to Intel i7-14650HX (24 threads, ~6-8 GiB free RAM): adaptive 6+6 or 5+5 envs (>=2.5 GiB free)
        r0 = wait_for_guardrails("stage1")
        s1_steps = 16_384 if smoke_test else 10_000_000
        s1_eval = 16_384 if smoke_test else 500_000
        s1_envs = 4 if smoke_test else (6 if r0["mem_avail_gib"] >= 5.2 else 5)
        s1_T = 128 if smoke_test else 512

        write_status("stage1_dual_track_running", {"s1_steps_each": s1_steps, "envs_each": s1_envs})
        print(f"=== MARATHON STAGE 1: Dual-Track Parallel ({s1_envs}+{s1_envs} envs, {s1_steps:,} steps each) ===", flush=True)

        p1a = _spawn_track_subprocess(
            [
                "--track-name", "stage1_warm",
                "--out-dir", str(out_root / "stage1_warm"),
                "--global-best-dir", str(out_root),
                "--total-steps", str(s1_steps),
                "--num-envs", str(s1_envs),
                "--rollout-steps", str(s1_T),
                "--eval-every", str(s1_eval),
                "--lr-start", "1.0e-4", "--lr-end", "2.0e-5",
                "--ent-start", "0.018", "--ent-end", "0.007",
                "--league-prob", "0.55", "--comms-prob", "0.80",
                "--seed", "202701",
                "--warm-start", str(DEFAULT_V7_CKPT),
            ],
            out_root / "stage1_warm" / "train.log",
        )
        p1b = _spawn_track_subprocess(
            [
                "--track-name", "stage1_scratch",
                "--out-dir", str(out_root / "stage1_scratch"),
                "--global-best-dir", str(out_root),
                "--total-steps", str(s1_steps),
                "--num-envs", str(s1_envs),
                "--rollout-steps", str(s1_T),
                "--eval-every", str(s1_eval),
                "--lr-start", "2.5e-4", "--lr-end", "3.0e-5",
                "--ent-start", "0.024", "--ent-end", "0.008",
                "--league-prob", "0.50", "--comms-prob", "0.80",
                "--seed", "202702",
            ],
            out_root / "stage1_scratch" / "train.log",
        )
        rc1a, rc1b = p1a.wait(), p1b.wait()
        if rc1a != 0 and rc1b != 0:
            raise RuntimeError(f"Stage 1 failed on both tracks: stage1_warm rc={rc1a}, stage1_scratch rc={rc1b}")
        if rc1a != 0 or rc1b != 0:
            print(f"[WARNING] Stage 1 partial exit: warm={rc1a}, scratch={rc1b}; continuing with surviving track", flush=True)

    if not s1_champ.exists():
        fallback = s1_warm_ckpt if s1_warm_ckpt.exists() else s1_scratch_ckpt
        shutil.copy2(fallback, s1_champ)
    frozen_list: List[Tuple[str, Path]] = []
    if s1_warm_ckpt.exists():
        frozen_list.append(("v8_s1_warm", s1_warm_ckpt))
    if s1_scratch_ckpt.exists():
        frozen_list.append(("v8_s1_scratch", s1_scratch_ckpt))

    if not smoke_test:
        s2_bal_ckpt = out_root / "stage2_balanced" / "best_model.pt"
        s2_nc_ckpt = out_root / "stage2_nocomms_hard" / "best_model.pt"
        if resume and s2_bal_ckpt.exists() and s2_nc_ckpt.exists():
            print(
                f"=== RESUME: Stage 2 checkpoints verified ({s2_bal_ckpt.parent.name}, {s2_nc_ckpt.parent.name}); entering Stage 3 ===",
                flush=True,
            )
            frozen_list.append(("v8_s2_bal", s2_bal_ckpt))
            frozen_list.append(("v8_s2_nc", s2_nc_ckpt))
        else:
            # Stage 2: Parallel Cross-Track Champion League (Balanced 80/20 + Hard No-Comms 65/35)
            r2 = wait_for_guardrails("stage2")
            s2_envs = 6 if r2["mem_avail_gib"] >= 5.2 else 5
            s2_steps = 12_000_000
            s2_eval = 500_000
            frozen_args = [f"{n}={p}" for n, p in frozen_list]
            write_status("stage2_champion_league_running", {"s2_steps_each": s2_steps, "envs_each": s2_envs})
            print(f"=== MARATHON STAGE 2: Parallel Champion League ({s2_envs}+{s2_envs} envs, {s2_steps:,} steps each) ===", flush=True)

            p2a = _spawn_track_subprocess(
                [
                    "--track-name", "stage2_balanced",
                    "--out-dir", str(out_root / "stage2_balanced"),
                    "--global-best-dir", str(out_root),
                    "--total-steps", str(s2_steps),
                    "--num-envs", str(s2_envs),
                    "--rollout-steps", "512",
                    "--eval-every", str(s2_eval),
                    "--lr-start", "8.0e-5", "--lr-end", "1.5e-5",
                    "--ent-start", "0.012", "--ent-end", "0.005",
                    "--league-prob", "0.65", "--comms-prob", "0.80",
                    "--random-queue-prob", "0.35", "--mid-inject-prob", "0.65",
                    "--seed", "202703",
                    "--warm-start", str(s1_champ),
                    "--extra-frozen", *frozen_args,
                ],
                out_root / "stage2_balanced" / "train.log",
            )
            p2b = _spawn_track_subprocess(
                [
                    "--track-name", "stage2_nocomms_hard",
                    "--out-dir", str(out_root / "stage2_nocomms_hard"),
                    "--global-best-dir", str(out_root),
                    "--total-steps", str(s2_steps),
                    "--num-envs", str(s2_envs),
                    "--rollout-steps", "512",
                    "--eval-every", str(s2_eval),
                    "--lr-start", "8.0e-5", "--lr-end", "1.5e-5",
                    "--ent-start", "0.013", "--ent-end", "0.005",
                    "--league-prob", "0.70", "--comms-prob", "0.65",
                    "--random-queue-prob", "0.40", "--mid-inject-prob", "0.70",
                    "--seed", "202704",
                    "--warm-start", str(s1_champ),
                    "--extra-frozen", *frozen_args,
                ],
                out_root / "stage2_nocomms_hard" / "train.log",
            )
            rc2a, rc2b = p2a.wait(), p2b.wait()
            if rc2a != 0 and rc2b != 0:
                print(f"[WARNING] Stage 2 both tracks failed ({rc2a}, {rc2b}); proceeding to Stage 3 with Stage 1 champion", flush=True)
            if rc2a == 0 and s2_bal_ckpt.exists():
                frozen_list.append(("v8_s2_bal", s2_bal_ckpt))
            if rc2b == 0 and s2_nc_ckpt.exists():
                frozen_list.append(("v8_s2_nc", s2_nc_ckpt))

        # Discover any already-finished Stage 3 rounds on resume
        round_idx = 0
        if resume:
            while True:
                cand_dir = out_root / f"stage3_polish_r{round_idx + 1}"
                if (cand_dir / "summary.json").exists() and (cand_dir / "best_model.pt").exists():
                    round_idx += 1
                    frozen_list.append((f"v8_s3_r{round_idx}", cand_dir / "best_model.pt"))
                else:
                    break
            if round_idx > 0:
                print(f"=== RESUME: Recovered {round_idx} completed Stage 3 round(s) ===", flush=True)

        # Stage 3: Iterative Anti-Forgetting Diverse Polish until total_elapsed >= min_hours (18.0h)
        while total_elapsed_s() < min_seconds:
            round_idx += 1
            res = wait_for_guardrails(f"stage3_r{round_idx}")
            base_envs = 6 if res["mem_avail_gib"] >= 6.0 else 4
            n_envs_r = max(2, min(int(max_envs), base_envs))
            r_steps = 8_000_000
            r_name = f"stage3_polish_r{round_idx}"
            # Cycle 3 complementary polish regimes to avoid policy collapse across >=18h
            regime = round_idx % 3
            if regime == 1:
                regime_tag, comms_p, lg_p, rq_p, inj_p, lr_s, ent_s = ("balanced_master", 0.80, 0.72, 0.35, 0.65, "5.0e-5", "0.009")
            elif regime == 2:
                regime_tag, comms_p, lg_p, rq_p, inj_p, lr_s, ent_s = ("stress_nocomms_preempt", 0.65, 0.75, 0.45, 0.75, "4.5e-5", "0.010")
            else:
                regime_tag, comms_p, lg_p, rq_p, inj_p, lr_s, ent_s = ("diversity_exploration", 0.80, 0.68, 0.40, 0.70, "6.0e-5", "0.013")

            write_status(r_name, {"round": round_idx, "regime": regime_tag, "num_envs": n_envs_r})
            print(
                f"=== MARATHON STAGE 3 Round {round_idx} [{regime_tag}]: {r_name} ({n_envs_r} envs, {r_steps:,} steps, "
                f"elapsed={total_elapsed_s()/3600:.2f}h/{min_hours:.1f}h) ===",
                flush=True,
            )
            # Keep last 4 extra frozen champions to bound league eval time
            frozen_args = [f"{n}={p}" for n, p in frozen_list[-4:]]
            p3 = _spawn_track_subprocess(
                [
                    "--track-name", r_name,
                    "--out-dir", str(out_root / r_name),
                    "--global-best-dir", str(out_root),
                    "--total-steps", str(r_steps),
                    "--num-envs", str(n_envs_r),
                    "--rollout-steps", "512",
                    "--eval-every", "500000",
                    "--lr-start", lr_s, "--lr-end", "1.0e-5",
                    "--ent-start", ent_s, "--ent-end", "0.004",
                    "--league-prob", str(lg_p), "--comms-prob", str(comms_p),
                    "--random-queue-prob", str(rq_p), "--mid-inject-prob", str(inj_p),
                    "--seed", str(202710 + round_idx),
                    "--warm-start", str(out_root / "best_model.pt"),
                    "--extra-frozen", *frozen_args,
                ],
                out_root / r_name / "train.log",
            )
            rc3 = p3.wait()
            if rc3 != 0:
                write_status(f"{r_name}_failed", {"rc": rc3, "note": "Stopped without auto-restart per resource safety policy"})
                raise RuntimeError(f"{r_name} exited with rc={rc3}; stopping cleanly without auto-restart")
            elif (out_root / r_name / "best_model.pt").exists():
                frozen_list.append((f"v8_s3_r{round_idx}", out_root / r_name / "best_model.pt"))

    # Stage 4: Finalist Playoff + Deep Acceptance Tournament
    write_status("stage4_final_acceptance")
    print("=== MARATHON STAGE 4: Running Finalist Playoff & Deep Acceptance Evaluation ===", flush=True)
    report = run_final_acceptance(out_root, frozen_list[-4:], finalist_ckpts=frozen_list)
    write_status(
        "completed",
        {
            "selected_champion": report["selected_champion"],
            "final_score": report["deep_eval"]["score"],
            "final_viol": report["deep_eval"]["viol"],
        },
    )
    print(f"=== MARATHON COMPLETE in {total_elapsed_s()/3600:.2f} total hours ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="RMUC 2027 V8 Vectorized 18-Hour Marathon Trainer")
    parser.add_argument("--mode", choices=("marathon", "track"), default="marathon")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "outputs/v8_realistic_main"))
    parser.add_argument("--global-best-dir", type=str, default=None)
    parser.add_argument("--min-hours", type=float, default=18.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prior-hours", type=float, default=0.0)
    parser.add_argument("--max-envs", type=int, default=6)
    parser.add_argument("--smoke-test", action="store_true")
    # Track-mode flags
    parser.add_argument("--track-name", type=str, default="v8_track")
    parser.add_argument("--total-steps", type=int, default=1_500_000)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=500_000)
    parser.add_argument("--lr-start", type=float, default=1.0e-4)
    parser.add_argument("--lr-end", type=float, default=2.0e-5)
    parser.add_argument("--ent-start", type=float, default=0.018)
    parser.add_argument("--ent-end", type=float, default=0.006)
    parser.add_argument("--league-prob", type=float, default=0.55)
    parser.add_argument("--comms-prob", type=float, default=0.80)
    parser.add_argument("--random-queue-prob", type=float, default=0.30)
    parser.add_argument("--mid-inject-prob", type=float, default=0.60)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--warm-start", type=str, default=None)
    parser.add_argument("--extra-frozen", nargs="*", default=[])
    args = parser.parse_args()

    if args.mode == "marathon":
        run_marathon(
            Path(args.out_dir),
            min_hours=args.min_hours,
            smoke_test=args.smoke_test,
            resume=args.resume,
            prior_hours=args.prior_hours,
            max_envs=args.max_envs,
        )
    else:
        extra: List[Tuple[str, Path]] = []
        for item in args.extra_frozen:
            if "=" in item:
                n, p = item.split("=", 1)
                extra.append((n, Path(p)))
        run_vec_track(
            track_name=args.track_name,
            out_dir=Path(args.out_dir),
            total_steps=args.total_steps,
            num_envs=args.num_envs,
            rollout_steps_per_env=args.rollout_steps,
            eval_every_steps=args.eval_every,
            lr_start=args.lr_start,
            lr_end=args.lr_end,
            ent_start=args.ent_start,
            ent_end=args.ent_end,
            league_prob=args.league_prob,
            comms_prob=args.comms_prob,
            random_queue_prob=args.random_queue_prob,
            mid_match_inject_prob=args.mid_inject_prob,
            seed=args.seed,
            warm_start=Path(args.warm_start) if args.warm_start else None,
            extra_frozen=extra,
            global_best_dir=Path(args.global_best_dir) if args.global_best_dir else None,
        )


if __name__ == "__main__":
    main()
