"""Multi-style scripted opponent pool and self-play policy interface."""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from .env import HeroEngineerPhase, SentryPosture, TacticalAction

OPPONENT_STYLES: Tuple[str, ...] = (
    "rush",
    "kite",
    "miner_focus",
    "defend",
    "aggressive_miner_escort",
    "posture_counter",
    "focus_punisher",
)


class OpponentPolicy(Protocol):
    """Callable interface for both scripted opponents and self-play policies."""

    def __call__(self, state_view: Dict[str, Any]) -> int:
        ...


class ScriptedOpponent:
    """Rule-based tactical opponent supporting 6 distinct RMUC 2027 playstyles."""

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

        if self.style == "aggressive_miner_escort":
            can_switch = red_sentry.posture_cooldown_s <= 0.0
            # Phase 1: Actively escort own Heavy Robot during MINING
            if red_he.alive and red_he.phase == HeroEngineerPhase.MINING:
                if can_switch and dist_to_blue_sentry < 8.0:
                    if hp_ratio < 0.55 and red_sentry.posture != SentryPosture.DEFENSE:
                        return int(TacticalAction.SWITCH_POSTURE_DEFENSE)
                    if hp_ratio >= 0.55 and red_sentry.posture != SentryPosture.ATTACK:
                        return int(TacticalAction.SWITCH_POSTURE_ATTACK)
                return int(TacticalAction.ESCORT_MINING_ROUTE)

            # Phase 2: Harass enemy Heavy Robot during MOUNTING_BARREL
            if (
                (red_he.alive and red_he.phase == HeroEngineerPhase.MOUNTING_BARREL)
                or (blue_he.alive and blue_he.phase == HeroEngineerPhase.MOUNTING_BARREL)
            ):
                if can_switch and dist_to_blue_sentry < 8.5:
                    if hp_ratio < 0.50 and red_sentry.posture != SentryPosture.DEFENSE:
                        return int(TacticalAction.SWITCH_POSTURE_DEFENSE)
                    if hp_ratio >= 0.50 and red_sentry.posture != SentryPosture.ATTACK:
                        return int(TacticalAction.SWITCH_POSTURE_ATTACK)
                return int(TacticalAction.HARASS_ENEMY_MINER)

            # Phase 3 (COMBAT / fallback): Contest central buff / outpost with Defense/Attack switching
            if can_switch and dist_to_blue_sentry < 9.0:
                if hp_ratio < 0.50 and red_sentry.posture != SentryPosture.DEFENSE:
                    return int(TacticalAction.SWITCH_POSTURE_DEFENSE)
                if hp_ratio >= 0.50 and red_sentry.posture != SentryPosture.ATTACK:
                    return int(TacticalAction.SWITCH_POSTURE_ATTACK)
            if state_view["central_buff_owner"] != -1:
                return int(TacticalAction.CONTEST_CENTRAL_BUFF)
            pos_owner = state_view.get("position_owner", {})
            if state_view["red_outpost_hp"] > 0.0 and (
                pos_owner.get("red_outpost_pos", "red") != "red" or dist_to_blue_sentry < 9.0
            ):
                return int(TacticalAction.DEFEND_OUTPOST)
            return int(TacticalAction.CONTEST_CENTRAL_BUFF)

        if self.style == "posture_counter":
            match_time_s = float(state_view.get("match_time_s", 0.0))
            last_dmg_t = float(getattr(red_sentry, "last_damaged_time_s", -1e9))
            taking_fire = (match_time_s - last_dmg_t) < 1.0

            enemy_obs = state_view.get("enemy_obs")
            has_obs_vis = enemy_obs is not None and len(enemy_obs) >= 96
            enemy_visible = False
            for rid, vis_idx in (
                ("blue_sentry", 73),
                ("blue_hero_engineer", 84),
                ("blue_standard", 95),
            ):
                er = robots.get(rid)
                if er is None or not er.alive:
                    continue
                d = math.hypot(red_sentry.x - er.x, red_sentry.y - er.y)
                if d <= 9.5 and (float(enemy_obs[vis_idx]) > 0.5 if has_obs_vis else d <= 8.5):
                    enemy_visible = True
                    break

            can_switch = red_sentry.posture_cooldown_s <= 0.0
            if can_switch:
                if taking_fire or hp_ratio < 0.50:
                    if red_sentry.posture != SentryPosture.DEFENSE:
                        return int(TacticalAction.SWITCH_POSTURE_DEFENSE)
                elif enemy_visible and hp_ratio > 0.50:
                    if red_sentry.posture != SentryPosture.ATTACK:
                        return int(TacticalAction.SWITCH_POSTURE_ATTACK)
                elif not enemy_visible:
                    if red_sentry.posture != SentryPosture.MOVE:
                        return int(TacticalAction.SWITCH_POSTURE_MOVE)

            if state_view["central_buff_owner"] != -1:
                if hp_ratio < 0.50:
                    return int(TacticalAction.HOLD_TUNNEL_CHOKE)
                return int(TacticalAction.CONTEST_CENTRAL_BUFF)
            if blue_he.alive and blue_he.phase == HeroEngineerPhase.MINING and hp_ratio > 0.60:
                return int(TacticalAction.HARASS_ENEMY_MINER)
            return int(TacticalAction.HOLD_TUNNEL_CHOKE)

        if self.style == "focus_punisher":
            # V11 strong punishing script: ruthlessly focuses low-HP greedy blue sentries in mid-field,
            # while properly retreating and switching to Defense/Move when low itself.
            blue_hp_ratio = blue_sentry.hp / max(1.0, blue_sentry.max_hp)
            can_switch = red_sentry.posture_cooldown_s <= 0.0
            match_time_s = float(state_view.get("match_time_s", 0.0))
            last_dmg_t = float(getattr(red_sentry, "last_damaged_time_s", -1e9))
            taking_fire = (match_time_s - last_dmg_t) < 1.2
            if hp_ratio < 0.32:
                if can_switch and taking_fire and red_sentry.posture != SentryPosture.DEFENSE:
                    return int(TacticalAction.SWITCH_POSTURE_DEFENSE)
                if can_switch and (not taking_fire) and red_sentry.posture != SentryPosture.MOVE:
                    return int(TacticalAction.SWITCH_POSTURE_MOVE)
                return int(TacticalAction.RETREAT_TO_SUPPLY)
            if blue_sentry.alive and blue_hp_ratio < 0.50 and dist_to_blue_sentry < 10.0:
                if can_switch and hp_ratio >= 0.45 and red_sentry.posture != SentryPosture.ATTACK:
                    return int(TacticalAction.SWITCH_POSTURE_ATTACK)
                return int(TacticalAction.CONTEST_CENTRAL_BUFF)
            if can_switch:
                if taking_fire and hp_ratio < 0.50 and red_sentry.posture != SentryPosture.DEFENSE:
                    return int(TacticalAction.SWITCH_POSTURE_DEFENSE)
                if dist_to_blue_sentry < 7.5 and hp_ratio >= 0.55 and red_sentry.posture != SentryPosture.ATTACK:
                    return int(TacticalAction.SWITCH_POSTURE_ATTACK)
                if dist_to_blue_sentry > 9.5 and red_sentry.posture != SentryPosture.MOVE:
                    return int(TacticalAction.SWITCH_POSTURE_MOVE)
            if state_view["central_buff_owner"] != -1:
                return int(TacticalAction.CONTEST_CENTRAL_BUFF)
            return int(TacticalAction.HARASS_ENEMY_MINER)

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
