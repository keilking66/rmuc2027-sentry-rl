"""RMUC 2027 2.5D layered tactical sentry simulation and PPO framework."""

from .env import (
    Arena25D,
    EventInterrupt,
    HeroEngineerPhase,
    MatchConfig,
    RobotState,
    RMUC2027SentryEnv,
    SentryPosture,
    SyntheticArena25D,
    TacticalAction,
    load_default_arena,
)
from .map_25d import ArenaMap25D
from .opponents import (
    OpponentPolicy,
    OpponentPool,
    ScriptedOpponent,
    make_opponent,
)
from .ppo import PPOConfig, PPOTrainer

__all__ = [
    "Arena25D",
    "ArenaMap25D",
    "EventInterrupt",
    "HeroEngineerPhase",
    "MatchConfig",
    "OpponentPolicy",
    "OpponentPool",
    "PPOConfig",
    "PPOTrainer",
    "RMUC2027SentryEnv",
    "RobotState",
    "ScriptedOpponent",
    "SentryPosture",
    "SyntheticArena25D",
    "TacticalAction",
    "load_default_arena",
    "make_opponent",
]
