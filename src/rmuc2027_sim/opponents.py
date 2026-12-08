"""Multi-style scripted opponent pool and self-play policy interface."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from .env import HeroEngineerPhase, SentryPosture, TacticalAction

OPPONENT_STYLES: Tuple[str, ...] = ("rush", "kite", "miner_focus", "defend")


class OpponentPolicy(Protocol):
    """Callable interface for both scripted opponents and self-play policies."""

    def __call__(self, state_view: Dict[str, Any]) -> int:
        ...


class ScriptedOpponent:
    """Rule-based tactical opponent supporting 4 distinct RMUC 2027 playstyles."""

    def __init__(self, style: str) -> None:
        if style not in OPPONENT_STYLES:
            raise ValueError(f"Unknown opponent style '{style}'. Expected one of {OPPONENT_STYLES}.")
        self.style = style

    def __call__(self, state_view: Dict[str, Any]) -> int:
        robots = state_view["robots"]
        red_sentry = robots["red_sentry"]
        blue_sentry = robots["blue_sentry"]
        blue_he = robots["blue_hero_engineer"]
        red_he = robots["red_hero_engineer"]

        hp_ratio = red_sentry.hp / max(1.0, red_sentry.max_hp)
        ammo_ratio = red_sentry.ammo / max(1, red_sentry.max_ammo)
        dist_to_blue_sentry = math.hypot(
            red_sentry.x - blue_sentry.x, red_sentry.y - blue_sentry.y
        )

        # Common survival check for non-rush styles
        if self.style != "rush" and (hp_ratio < 0.25 or ammo_ratio < 0.10):
            return int(TacticalAction.RETREAT_TO_SUPPLY)

        if self.style == "rush":
            # Switch to ATTACK posture when engaging close and off cooldown
            if (
                dist_to_blue_sentry < 7.5
                and red_sentry.posture != SentryPosture.ATTACK
                and red_sentry.posture_cooldown_s <= 0.0
            ):
                return int(TacticalAction.SWITCH_POSTURE_ATTACK)
            # Aggressively contest central buff or push into blue's mining/choke
            if state_view["central_buff_owner"] != -1:
                return int(TacticalAction.CONTEST_CENTRAL_BUFF)
            return int(TacticalAction.HARASS_ENEMY_MINER)

        if self.style == "kite":
            # Maintain standoff distance: hold choke or retreat when blue sentry closes in
            if dist_to_blue_sentry < 5.0 and hp_ratio < 0.75:
                if (
                    red_sentry.posture != SentryPosture.MOVE
                    and red_sentry.posture_cooldown_s <= 0.0
                ):
                    return int(TacticalAction.SWITCH_POSTURE_MOVE)
                return int(TacticalAction.RETREAT_TO_SUPPLY)
            if dist_to_blue_sentry < 7.0:
                return int(TacticalAction.HOLD_TUNNEL_CHOKE)
            return int(TacticalAction.CONTEST_CENTRAL_BUFF)

        if self.style == "miner_focus":
            # Disrupt blue Hero-Engineer during mining/mounting_barrel, else escort own miner
            if blue_he.alive and blue_he.phase in (
                HeroEngineerPhase.MINING,
                HeroEngineerPhase.MOUNTING_BARREL,
            ):
                return int(TacticalAction.HARASS_ENEMY_MINER)
            if red_he.alive and red_he.phase == HeroEngineerPhase.MINING:
                return int(TacticalAction.ESCORT_MINING_ROUTE)
            return int(TacticalAction.CONTEST_CENTRAL_BUFF)

        # style == "defend"
        if (
            dist_to_blue_sentry < 8.5
            and red_sentry.posture != SentryPosture.DEFENSE
            and red_sentry.posture_cooldown_s <= 0.0
        ):
            return int(TacticalAction.SWITCH_POSTURE_DEFENSE)
        if state_view["red_outpost_hp"] > 0.0:
            if dist_to_blue_sentry < 9.0:
                return int(TacticalAction.DEFEND_OUTPOST)
            return int(TacticalAction.HOLD_TUNNEL_CHOKE)
        return int(TacticalAction.DEFEND_BASE)


def make_opponent(style: str) -> ScriptedOpponent:
    """Create a scripted opponent by style name."""
    return ScriptedOpponent(style)


class OpponentPool:
    """Pool of scripted and self-play opponent policies with uniform/weighted sampling."""

    def __init__(self, include_default_scripted: bool = True) -> None:
        self._policies: Dict[str, Callable[[Dict[str, Any]], int]] = {}
        if include_default_scripted:
            for style in OPPONENT_STYLES:
                self._policies[style] = ScriptedOpponent(style)

    @property
    def names(self) -> List[str]:
        return list(self._policies.keys())

    def add_policy(self, name: str, policy: Callable[[Dict[str, Any]], int]) -> None:
        self._policies[name] = policy

    def get(self, name: str) -> Callable[[Dict[str, Any]], int]:
        return self._policies[name]

    def sample(
        self, rng: Optional[np.random.Generator] = None
    ) -> Tuple[str, Callable[[Dict[str, Any]], int]]:
        if not self._policies:
            raise RuntimeError("OpponentPool is empty.")
        gen = rng if rng is not None else np.random.default_rng()
        names = list(self._policies.keys())
        idx = int(gen.integers(0, len(names)))
        chosen = names[idx]
        return chosen, self._policies[chosen]
