"""Focused CPU-only V9.1 PPO Fine-Tune (Terrain Leap Buffs + §5.3.2 Sentry Free Respawn).

Warm-starts from the frozen V9 champion (`outputs/v9_realistic_main/best_model.pt`) into
an isolated `outputs/v9_1_main/` directory (NEVER overwriting frozen V8 or V9 baselines).
Trains against scripted styles, frozen V2-V8 league, and frozen V9 champions (`v9_champion`,
`v9_hard`) under the upgraded MatchConfig.v9_realistic() rules:
  - RMUC 2027 §5.3.2 Sentry free respawn (non-terminating Sentry deaths, ±2.0 trade, ±20.0 win)
  - RMUC 2027 §5.6.4.5 terrain leap buffs (25%/50% def, 1.5x cooling) + PPO buff-combat shaping
  - 30-40s spring ore pickup, fortress-front 2-step stairs & 1-step bumpy-road stairs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import List, Tuple

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from rmuc2027_sim.deploy_adapter import export_hybrid_policy_torchscript
from scripts.train_v9_marathon import read_system_resources, run_vec_track


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Focused V9.1 PPO fine-tune (CPU-only).")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs/v9_1_main")
    parser.add_argument(
        "--warm-start",
        type=Path,
        default=ROOT / "outputs/v9_realistic_main/best_model.pt",
    )
    parser.add_argument("--total-steps", type=int, default=1_200_000)
    parser.add_argument("--num-envs", type=int, default=6)
    parser.add_argument("--rollout-steps", type=int, default=512)
    parser.add_argument("--eval-every", type=int, default=200_000)
    parser.add_argument("--lr-start", type=float, default=1.2e-4)
    parser.add_argument("--lr-end", type=float, default=1.5e-5)
    parser.add_argument("--ent-start", type=float, default=0.012)
    parser.add_argument("--ent-end", type=float, default=0.004)
    parser.add_argument("--seed", type=int, default=2027091)
    parser.add_argument("--track-name", type=str, default="v9_1_aggressive_buff")
    parser.add_argument("--ts-name", type=str, default="sentry_policy_2027_v9_1_semantic.ts.pt")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_frozen: List[Tuple[str, Path]] = []
    v9_champ = ROOT / "outputs/v9_realistic_main/best_model.pt"
    v9_hard = ROOT / "outputs/v9_realistic_main/stage2_nocomms_hard/best_model.pt"
    if v9_champ.exists():
        extra_frozen.append(("v9_champion", v9_champ))
    if v9_hard.exists():
        extra_frozen.append(("v9_hard", v9_hard))

    t0 = time.perf_counter()
    summary = run_vec_track(
        track_name=str(args.track_name),
        out_dir=out_dir,
        total_steps=int(args.total_steps),
        num_envs=int(args.num_envs),
        rollout_steps_per_env=int(args.rollout_steps),
        eval_every_steps=int(args.eval_every),
        lr_start=float(args.lr_start),
        lr_end=float(args.lr_end),
        ent_start=float(args.ent_start),
        ent_end=float(args.ent_end),
        league_prob=0.55,
        comms_prob=0.80,
        random_queue_prob=0.35,
        mid_match_inject_prob=0.35,
        seed=int(args.seed),
        warm_start=args.warm_start,
        extra_frozen=extra_frozen,
        global_best_dir=None,
        smoke_eval=False,
    )

    best_pt = out_dir / "best_model.pt"
    ts_path = out_dir / str(args.ts_name)
    export_hybrid_policy_torchscript(best_pt, ts_path)

    manifest = {
        "track": str(args.track_name),
        "warm_start": str(args.warm_start),
        "warm_start_sha256": _sha256(args.warm_start) if args.warm_start.exists() else None,
        "best_model": str(best_pt),
        "best_model_sha256": _sha256(best_pt),
        "torchscript": str(ts_path),
        "torchscript_sha256": _sha256(ts_path),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "resources_post": read_system_resources(),
        "summary": summary,
    }
    (out_dir / "v9_1_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[V9.1 DONE] elapsed={manifest['elapsed_s']}s best_score={summary.get('best_score')} "
        f"ts={ts_path} sha={manifest['torchscript_sha256'][:16]}",
        flush=True,
    )


if __name__ == "__main__":
    main()
