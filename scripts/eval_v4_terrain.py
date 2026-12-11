"""Evaluate frozen V4 matrix with per-episode records and immutable provenance."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
import platform
import subprocess
import sys
import time

import eval_v4_final as evaluation
from eval_v4_final import (
    MatchConfig, RMUC2027SentryEnv, TacticalAction, eval_head_to_head,
    eval_vs_scripted, load_actor_critic, torch,
)
from rmuc2027_sim import ArenaMap25D
from rmuc2027_sim.opponents import OPPONENT_STYLES

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = {
    'v2a': ROOT / 'outputs/v2_seedA_2027/best_model.pt',
    'v2b': ROOT / 'outputs/v2_seedB_4227/best_model.pt',
    'v3': ROOT / 'outputs/v3_league_main/best_model.pt',
    'v4': ROOT / 'outputs/v4_league_main/best_model.pt',
}
JOBS = {f'{model}_{scenario}': (model, scenario, seed)
        for model in ('v4', 'v3', 'v2b')
        for scenario, seed in (('nominal', 210000), ('noisy', 220000))}
JOBS.update({f'v4_vs_{model}': ('v4', model, seed)
             for model, seed in (('v2a', 410000), ('v2b', 420000), ('v3', 430000))})


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def weight_hashes() -> dict[str, str]:
    artifacts = {**CHECKPOINTS,
                 'v4_torchscript': ROOT / 'outputs/v4_final_export/sentry_policy_2027_v4.ts.pt'}
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in artifacts.items()}


def source_hashes() -> dict[str, str]:
    paths = sorted((ROOT / 'src').rglob('*.py')) + [
        ROOT / 'scripts/eval_v4_final.py', Path(__file__).resolve(),
        ROOT / 'assets/rmuc2027/arena_25d_v1.npz',
        ROOT / 'assets/rmuc2027/rules_profile.json',
    ]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths}


def evaluate(job: tuple[str, str, int], output: str | None = None) -> dict:
    torch.set_num_threads(1)
    model_name, scenario, seed = job
    env = RMUC2027SentryEnv(seed=seed)
    if not isinstance(env.arena, ArenaMap25D):
        raise RuntimeError('Real CAD arena required; synthetic fallback refused')
    obs, _ = env.reset(seed=seed)
    model = load_actor_critic(CHECKPOINTS[model_name], obs.shape[0], len(TacticalAction))
    original_decide = evaluation._decide_outcome
    count = 0
    record_file = None
    if output:
        record_file = Path(output).open('x', buffering=1)

    def record_outcome(match, info):
        nonlocal count
        outcome = original_decide(match, info)
        if record_file:
            if scenario in CHECKPOINTS:
                side = 'a_as_blue' if count < 20 else 'b_as_blue'
                episode_seed = seed + (0 if count < 20 else 1000) + count % 20
                style = None
            else:
                side = 'a_as_blue'
                episode_seed = seed + (count // 20) * 1000 + count % 20
                style = OPPONENT_STYLES[count // 20]
            entry = {
                'episode_index': count, 'seed': episode_seed, 'style': style,
                'side': side, 'blue_outcome': outcome,
                'model_a_outcome': outcome if side == 'a_as_blue' else -outcome,
                'blue_alive': bool(match.robots['blue_sentry'].alive),
                'red_alive': bool(match.robots['red_sentry'].alive),
                'blue_hp': float(match.robots['blue_sentry'].hp),
                'red_hp': float(match.robots['red_sentry'].hp),
                'blue_control_score': float(info['blue_control_score']),
                'red_control_score': float(info['red_control_score']),
                'blue_mining_score': float(info['blue_mining_score']),
                'red_mining_score': float(info['red_mining_score']),
                'blue_base_hp': float(match.blue_base_hp),
                'red_base_hp': float(match.red_base_hp),
                'match_time_s': float(match.match_time_s),
                'red_step_enabled': bool(match.red_sentry_can_cross_steps),
                'restricted_zone_violations': int(info.get('restricted_zone_violations', 0)),
            }
            record_file.write(json.dumps(entry) + '\n')
        count += 1
        return outcome

    evaluation._decide_outcome = record_outcome
    try:
        if scenario in CHECKPOINTS:
            opponent = load_actor_critic(CHECKPOINTS[scenario], obs.shape[0], len(TacticalAction))
            result = eval_head_to_head(model, opponent, episodes_per_side=20, base_seed=seed)
        else:
            noisy = scenario == 'noisy'
            result = eval_vs_scripted(model, episodes_per_style=20, domain_rand=noisy,
                                      base_seed=seed,
                                      record_details=noisy and model_name in ('v3', 'v4'))
        expected = 40 if scenario in CHECKPOINTS else 120
        if count != expected or result['episodes_total'] != expected:
            raise RuntimeError(f'Unexpected episode count: {count}')
        return result
    finally:
        evaluation._decide_outcome = original_decide
        if record_file:
            record_file.flush()
            os.fsync(record_file.fileno())
            record_file.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / 'manifest.json').exists() or (args.output / 'summary.json').exists():
        parser.error('output already contains an evaluation; use a fresh directory')
    if args.workers < 1:
        parser.error('workers must be positive')
    records = args.output / 'episode_records'
    records.mkdir()
    torch.set_num_threads(1)
    config = MatchConfig()
    manifest = {
        'started_at_utc': now(), 'python': sys.version, 'platform': platform.platform(),
        'torch_version': torch.__version__, 'workers': args.workers, 'torch_threads_per_worker': 1,
        'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
        'weight_sha256': weight_hashes(), 'source_sha256': source_hashes(),
        'nominal_match_config': asdict(config),
        'noisy_match_config': asdict(MatchConfig(domain_randomization=True, obs_noise_std=0.015)),
        'hit_curve_nominal': {'3m': 0.27, '4.5m': 0.205, '6m': 0.14, 'range_m': config.engagement_range_m},
        'jobs': JOBS,
        'baseline_summary_sha256': hashlib.sha256(
            (ROOT / 'docs/v4_cover_eval_20261209/summary.json').read_bytes()).hexdigest(),
    }
    write_json(args.output / 'manifest.json', manifest)
    status = {'state': 'running', 'started_at_utc': manifest['started_at_utc'],
              'episodes_completed': 0, 'groups_completed': []}
    write_json(args.output / 'status.json', status)
    started = time.monotonic()
    results = {}
    try:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
            futures = {pool.submit(evaluate, job, str((records / f'{name}.jsonl').resolve())): name
                       for name, job in JOBS.items()}
            for future in as_completed(futures):
                name = futures[future]
                result = future.result()
                write_json(args.output / f'{name}.json', result)
                results[name] = result
                status.update(episodes_completed=sum(r['episodes_total'] for r in results.values()),
                              groups_completed=list(results), updated_at_utc=now(),
                              elapsed_s=time.monotonic() - started)
                write_json(args.output / 'status.json', status)
                print(f'{name}: {result["episodes_total"]} episodes; '
                      f'{status["episodes_completed"]}/840 complete', flush=True)
        if status['episodes_completed'] != 840 or weight_hashes() != manifest['weight_sha256']:
            raise RuntimeError('Unexpected total or changed policy artifacts')
        if source_hashes() != manifest['source_sha256']:
            raise RuntimeError('Simulation/evaluator/map changed during evaluation')
        summary = {
            'episodes_total': 840, 'weight_sha256': manifest['weight_sha256'],
            'terrain': {key: getattr(config, key) for key in
                        ('sentry_step_limit_m', 'red_sentry_step_limit_m', 'red_sentry_step_probability')},
            'base_seeds': {name: job[2] for name, job in JOBS.items()},
            'results': {name: results[name] for name in JOBS},
            'provenance': {'manifest': 'manifest.json', 'episode_records': 'episode_records/',
                           'finished_at_utc': now(), 'elapsed_s': time.monotonic() - started},
        }
        write_json(args.output / 'summary.json', summary)
        status.update(state='complete', finished_at_utc=now(), elapsed_s=time.monotonic() - started)
        write_json(args.output / 'status.json', status)
    except BaseException as exc:
        status.update(state='failed', error=f'{type(exc).__name__}: {exc}', failed_at_utc=now())
        write_json(args.output / 'status.json', status)
        raise


if __name__ == '__main__':
    main()
