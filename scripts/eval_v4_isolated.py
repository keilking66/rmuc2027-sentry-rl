"""Run the frozen V4 matrix with navigation caches isolated between episodes.

Uses the formal environment and evaluator unchanged. Approximate route caches
store actual endpoints and otherwise leak prior episode order into trajectories.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import eval_v4_final as evaluation
import eval_v4_terrain as runner
import rmuc2027_sim.env as environment


class EpisodeIsolatedEnv(environment.RMUC2027SentryEnv):
    def reset(self, *args, **kwargs):
        environment._ASTAR_CACHE.pop(id(self.arena), None)
        self.arena.__dict__.pop('_sentry_path_cache', None)
        return super().reset(*args, **kwargs)


evaluation.RMUC2027SentryEnv = EpisodeIsolatedEnv
runner.RMUC2027SentryEnv = EpisodeIsolatedEnv
_original_hashes = runner.source_hashes
_original_write_json = runner.write_json


def isolated_source_hashes():
    hashes = _original_hashes()
    path = Path(__file__).resolve()
    hashes[str(path.relative_to(runner.ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def isolated_write_json(path, value):
    if path.name == 'manifest.json':
        value['episode_isolation'] = {
            'navigation_caches_cleared_at_every_reset': [
                'env._ASTAR_CACHE[id(arena)]', 'arena._sentry_path_cache'],
            'formal_environment_source_modified': False,
            'reason': 'Prevent approximate route-cache state leaking between seeded episodes',
        }
    _original_write_json(path, value)


runner.source_hashes = isolated_source_hashes
runner.write_json = isolated_write_json

if __name__ == '__main__':
    runner.main()
