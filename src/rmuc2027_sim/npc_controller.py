"""Human-operator Utility AI + Behavior Tree NPC controller for RMUC 2027 ground squads.

Controls non-sentry ground robots (``standard``, ``standard_2``, ``hero_engineer``
in combat phase) with:
- A 5-archetype human-operator personality pool (seeded per-episode jitter)
- Evidence-based intent selection (local 6.5m 3D sensor vision, radar comms,
  and 8s TTL shared squad target pings; zero unjustified own-fortress camping)
- Commitment periods + utility hysteresis + immediate hard interrupts
  (weakened, dart blindness with >=3.0s big-map command interval per RMUC 2027
  §5.7.3, low-HP supply heal, ammo restock, and opening/large power rune windows)
- Resource-aware Heavy 42mm & Infantry 17mm macro transitions
- Squad coordination (shared focus fire, complementary slot 1/2 roles, dart-blind
  punish) and multi-candidate cover/flank anti-stall rotation.

Designed for O(10) per 2 Hz call with zero heavy per-step allocations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import numpy as np

if TYPE_CHECKING:
    from .env import RMUC2027SentryEnv, RobotState

TEAM_ARCHETYPES: Tuple[str, ...] = (
    "balanced_pro",
    "aggressive_push",
    "miner_escort",
    "rune_fortress_macro",
    "opportunist_counter",
)

# Lazily cached helper bindings from `.env` to avoid circular imports at module load.
_ENV_HELPERS: Optional[Tuple[Any, ...]] = None


def _get_env_helpers() -> Tuple[Any, ...]:
    global _ENV_HELPERS
    if _ENV_HELPERS is None:
        from .env import (
            HeroEngineerPhase,
            _arena_dims,
            _build_arena_landmarks,
            _heavy_lob_spots,
            _objective_physical_center,
            _semantic_anchor,
            _snap_to_navigable,
        )
        from .map_25d import ArenaMap25D

        _ENV_HELPERS = (
            HeroEngineerPhase,
            ArenaMap25D,
            _arena_dims,
            _build_arena_landmarks,
            _heavy_lob_spots,
            _objective_physical_center,
            _semantic_anchor,
            _snap_to_navigable,
        )
    return _ENV_HELPERS


@dataclass(slots=True)
class ArchetypeParams:
    """Human-operator personality parameters for a team's non-sentry squad."""

    archetype: str
    push_bias: float
    retreat_hp_ratio: float
    fortress_bias: float
    rune_priority: float
    escort_bias: float
    replan_min_commit_s: float
    hysteresis_margin: float
    flank_pref: int  # +1 or -1


_ARCHETYPE_BASE: Dict[str, Tuple[float, float, float, float, float, float, float, int]] = {
    # (push, retreat_hp, fortress, rune, escort, commit_s, hysteresis, flank_pref)
    "balanced_pro": (0.55, 0.34, 0.60, 0.80, 0.45, 4.0, 0.22, 1),
    "aggressive_push": (0.85, 0.26, 0.55, 0.65, 0.30, 3.6, 0.20, 1),
    "miner_escort": (0.45, 0.36, 0.50, 0.75, 0.85, 4.2, 0.23, -1),
    "rune_fortress_macro": (0.50, 0.38, 0.88, 0.95, 0.50, 4.6, 0.25, -1),
    "opportunist_counter": (0.68, 0.32, 0.65, 0.72, 0.40, 3.8, 0.19, 1),
}


def _sample_archetype_params(archetype: str, rng: np.random.Generator) -> ArchetypeParams:
    name = archetype if archetype in _ARCHETYPE_BASE else "balanced_pro"
    push, ret_hp, fort, rune, esc, commit_s, hyst, flank = _ARCHETYPE_BASE[name]

    def _jitter(val: float, delta: float, lo: float, hi: float) -> float:
        out = val + float(rng.uniform(-delta, delta))
        if out < lo:
            return lo
        if out > hi:
            return hi
        return out

    flank_pref = -flank if float(rng.random()) < 0.35 else flank
    return ArchetypeParams(
        archetype=name,
        push_bias=_jitter(push, 0.07, 0.20, 1.00),
        retreat_hp_ratio=_jitter(ret_hp, 0.03, 0.20, 0.48),
        fortress_bias=_jitter(fort, 0.07, 0.20, 1.00),
        rune_priority=_jitter(rune, 0.06, 0.35, 1.00),
        escort_bias=_jitter(esc, 0.07, 0.15, 1.00),
        replan_min_commit_s=_jitter(commit_s, 0.35, 3.50, 5.00),
        hysteresis_margin=_jitter(hyst, 0.025, 0.18, 0.28),
        flank_pref=flank_pref,
    )


@dataclass(slots=True)
class _UnitIntentState:
    intent: str = "idle"
    reason: str = "init"
    commit_until_s: float = 0.0
    target_xy: Tuple[float, float] = (0.0, 0.0)
    candidate_idx: int = 0
    spot_enter_t: float = -1.0
    last_combat_or_capture_t: float = 0.0
    last_rotate_t: float = -10.0
    last_hp: float = -1.0
    last_ammo: int = -1
    last_replans: int = 0
    last_blind_cmd_t: float = -10.0
    blind_hold_xy: Optional[Tuple[float, float]] = None
    anchor_x: float = 0.0
    anchor_y: float = 0.0
    anchor_t: float = -1.0
    last_pos_cap_sum: float = 0.0
    last_en_fort_prog: float = 0.0
    last_switch_t: float = -1e9
    last_rune_prog: float = 0.0
    force_move_until_s: float = -1.0


class SquadNPCController:
    """Lightweight Utility AI + Behavior Tree controller for one team's NPC ground robots."""

    SENSOR_VISION_RANGE_M: float = 6.5
    SQUAD_PING_TTL_S: float = 8.0
    FORTRESS_THREAT_RADIUS_M: float = 7.5
    DART_BLIND_CMD_INTERVAL_S: float = 3.0
    STALL_ROTATE_S: float = 1.5
    IDLE_ROTATE_S: float = 12.0

    def __init__(
        self,
        team: str,
        archetype: str = "balanced_pro",
        rng: Optional[np.random.Generator] = None,
    ) -> None:
        self.team: str = team
        self.enemy_team: str = "red" if team == "blue" else "blue"
        self.archetype: str = archetype if archetype in _ARCHETYPE_BASE else "balanced_pro"
        self._rng: np.random.Generator = (
            rng if rng is not None else np.random.default_rng(0 if team == "blue" else 1)
        )
        self.params: ArchetypeParams = _sample_archetype_params(self.archetype, self._rng)

        # Per-robot intent & anti-stall state
        self._units: Dict[str, _UnitIntentState] = {}

        # Shared squad perception & focus-fire coordination (TTL 8s)
        self._enemy_pings: Dict[str, Tuple[float, float, float, str]] = {}
        self.squad_focus_xy: Optional[Tuple[float, float]] = None
        self.squad_focus_until_s: float = -1.0
        self.squad_focus_target_id: Optional[str] = None
        self._last_perception_t: float = -1.0

        # Own-base damage tracker (to detect long-range lobbing without local fortress threat)
        self._last_own_base_hp: float = -1.0
        self._last_base_dmg_t: float = -1e9

        # Cached legal multi-candidate coordinates per arena instance
        self._cand_arena_id: int = -1
        self._candidates: Dict[str, Tuple[Tuple[float, float], ...]] = {}

    def reset(self, archetype: str, rng: np.random.Generator) -> None:
        """Reset all episodic memory, intent states, and resample archetype jitter."""
        self.archetype = archetype if archetype in _ARCHETYPE_BASE else "balanced_pro"
        self._rng = rng if rng is not None else np.random.default_rng(0 if self.team == "blue" else 1)
        self.params = _sample_archetype_params(self.archetype, self._rng)
        self._units.clear()
        self._enemy_pings.clear()
        self.squad_focus_xy = None
        self.squad_focus_until_s = -1.0
        self.squad_focus_target_id = None
        self._last_perception_t = -1.0
        self._last_own_base_hp = -1.0
        self._last_base_dmg_t = -1e9
        self._cand_arena_id = -1
        self._candidates.clear()

    def get_intent_state(self, robot_id: str) -> Dict[str, Any]:
        """Return structured intent audit snapshot for `robot_id`."""
        st = self._units.get(robot_id)
        if st is None:
            return {
                "intent": "idle",
                "reason": "uninitialized",
                "archetype": self.archetype,
                "commit_until_s": 0.0,
                "target_xy": (0.0, 0.0),
            }
        return {
            "intent": st.intent,
            "reason": st.reason,
            "archetype": self.archetype,
            "commit_until_s": float(st.commit_until_s),
            "target_xy": (float(st.target_xy[0]), float(st.target_xy[1])),
        }

    # ------------------------------------------------------------------
    # Candidate cache & geometry helpers (Principle 5)
    # ------------------------------------------------------------------
    def _safe_point(self, env: Any, x: float, y: float) -> Tuple[float, float]:
        _, _, _, _, _, _, _semantic_anchor, _snap_to_navigable = _get_env_helpers()
        sx, sy = _snap_to_navigable(env.arena, float(x), float(y))
        gx, gy = env._apply_safety_shield(self.team, sx, sy)
        if env.is_in_restricted_zone(self.team, gx, gy):
            cx, cy = _semantic_anchor(env.arena, "central_highland", self.team)
            return env._apply_safety_shield(self.team, cx, cy)
        return (float(gx), float(gy))

    def _ensure_candidates(self, env: Any) -> Dict[str, Tuple[Tuple[float, float], ...]]:
        aid = id(env.arena)
        if aid == self._cand_arena_id and self._candidates:
            return self._candidates

        (
            _,
            ArenaMap25D,
            _,
            _build_arena_landmarks,
            _,
            _objective_physical_center,
            _,
            _,
        ) = _get_env_helpers()
        lm = _build_arena_landmarks(env.arena)[self.team]
        chx, chy = lm["central_highland"]
        own_bx, own_by = lm["base"]
        en_bx, en_by = lm["enemy_base"]
        side_x = 1.0 if own_bx >= en_bx else -1.0
        fp = float(self.params.flank_pref)

        # 1) Central highland contest spots (within <=2.0m of central_highland so outpost_pos & central buff capture!)
        # Keep contest_central spots >=1.2m clear of own Assembly Core so infantry never headbutt
        # their own stationary Heavy robot during its 180s Central Assembly Exchange.
        central_raw = (
            (chx + 1.55 * side_x, chy + 0.10 * fp),
            (chx + 1.45 * side_x, chy + 1.25 * fp),
            (chx + 1.45 * side_x, chy - 1.25 * fp),
            (chx - 1.35 * side_x, chy + 1.15 * fp),
        )
        central_cands = tuple(self._safe_point(env, px, py) for px, py in central_raw)

        # 2) Flank / crossfire mid-lane spots (distinct for slot 1 vs slot 2)
        if isinstance(env.arena, ArenaMap25D):
            flank_pos_raw = (
                (2.80 * side_x, chy + 2.60 * fp),
                (1.50 * side_x, chy + 3.55 * fp),
                (-1.75 * side_x, chy + 2.35 * fp),
                (3.40 * side_x, chy + 1.60 * fp),
            )
            flank_neg_raw = (
                (2.90 * side_x, chy - 2.60 * fp),
                (1.55 * side_x, chy - 3.55 * fp),
                (-1.75 * side_x, chy - 2.35 * fp),
                (3.40 * side_x, chy - 1.60 * fp),
            )
        else:
            flank_pos_raw = (
                (chx + 2.2 * side_x, chy + 2.2 * fp),
                (chx + 1.0 * side_x, chy + 2.8 * fp),
                (chx - 1.5 * side_x, chy + 2.0 * fp),
                (chx + 2.6 * side_x, chy + 1.2 * fp),
            )
            flank_neg_raw = (
                (chx + 2.2 * side_x, chy - 2.2 * fp),
                (chx + 1.0 * side_x, chy - 2.8 * fp),
                (chx - 1.5 * side_x, chy - 2.0 * fp),
                (chx + 2.6 * side_x, chy - 1.2 * fp),
            )
        flank_pos_cands = tuple(self._safe_point(env, px, py) for px, py in flank_pos_raw)
        flank_neg_cands = tuple(self._safe_point(env, px, py) for px, py in flank_neg_raw)

        # 3) Enemy outpost attack spots (3.1-3.9m from physical outpost center, within pitch & <=5.5m range)
        ox, oy = _objective_physical_center(env.arena, "outpost", self.enemy_team)
        outpost_raw = (
            (ox + 3.15 * side_x, oy + 0.45 * side_x),
            (ox + 3.45 * side_x, oy + 1.75 * side_x),
            (ox + 3.35 * side_x, oy - 1.35 * side_x),
            (ox + 2.65 * side_x, oy + 2.15 * side_x),
        )
        outpost_cands = tuple(self._safe_point(env, px, py) for px, py in outpost_raw)

        # 4) Open enemy base flat-fire spots (verified z=0.00m flat floor, zero >=20° fortress slope,
        # clean 3D LOS to enemy base, outside R56 restricted zone, zero terrain-crossing fire ban!)
        bx, by = _objective_physical_center(env.arena, "base", self.enemy_team)
        open_base_raw = (
            (bx + 2.65 * side_x, by + 1.55 * side_x),
            (bx + 2.85 * side_x, by - 1.55 * side_x),
            (bx + 4.15 * side_x, by - 1.45 * side_x),
        )
        open_base_cands = tuple(self._safe_point(env, px, py) for px, py in open_base_raw)

        # 5) Heavy frontline macro spots (keep >=2.2m clear of own B1-B3/R1-R3 lob spots)
        heavy_front_raw = (
            (chx + 1.55 * side_x, chy + 0.35 * fp),
            (chx + 1.55 * side_x, chy + 1.45 * fp),
            (chx - 1.55 * side_x, chy + 1.35 * fp),
            (chx, chy + 1.85 * fp),
        )
        heavy_front_cands = tuple(self._safe_point(env, px, py) for px, py in heavy_front_raw)

        self._candidates = {
            "contest_central": central_cands,
            "flank_pos": flank_pos_cands,
            "flank_neg": flank_neg_cands,
            "outpost_pressure": outpost_cands,
            "attack_open_base": open_base_cands,
            "heavy_frontline": heavy_front_cands,
        }
        self._cand_arena_id = aid
        return self._candidates

    # ------------------------------------------------------------------
    # Shared Squad Perception & Anti-Stall Tracking (Principles 1, 4, 5)
    # ------------------------------------------------------------------
    def _get_unit_state(self, robot_id: str, r: Any, t: float) -> _UnitIntentState:
        st = self._units.get(robot_id)
        if st is None:
            st = _UnitIntentState(
                last_combat_or_capture_t=t,
                last_hp=float(r.hp),
                last_ammo=int(r.ammo),
                last_replans=int(getattr(r, "navigation_replans", 0)),
                anchor_x=float(r.x),
                anchor_y=float(r.y),
                anchor_t=t,
            )
            self._units[robot_id] = st
        return st

    def _refresh_squad_perception(self, env: Any) -> None:
        t = float(env.match_time_s)
        if t == self._last_perception_t:
            return
        self._last_perception_t = t

        # Track own base HP drop to detect enemy long-range lobbing
        own_base_hp = float(env.blue_base_hp if self.team == "blue" else env.red_base_hp)
        if self._last_own_base_hp < 0.0:
            self._last_own_base_hp = own_base_hp
        elif own_base_hp < self._last_own_base_hp - 1e-3:
            self._last_base_dmg_t = t
            self._last_own_base_hp = own_base_hp
        else:
            self._last_own_base_hp = own_base_hp

        # Clear expired or dead squad focus
        if self.squad_focus_target_id is not None:
            ft = env.robots.get(self.squad_focus_target_id)
            if ft is None or not ft.alive or t > self.squad_focus_until_s:
                self.squad_focus_xy = None
                self.squad_focus_target_id = None
                self.squad_focus_until_s = -1.0

        # Prune expired pings or pings from dead spotters / dead targets
        if self._enemy_pings:
            stale: List[str] = []
            for eid, (_, _, exp_t, spotter_id) in self._enemy_pings.items():
                er = env.robots.get(eid)
                sp = env.robots.get(spotter_id)
                if t > exp_t or er is None or not er.alive or sp is None or not sp.alive:
                    stale.append(eid)
            for eid in stale:
                del self._enemy_pings[eid]

        # Collect alive allies and alive enemies (at most 4 each -> O(16))
        allies: List[Any] = []
        enemies: List[Any] = []
        for r in env.robots.values():
            if not r.alive:
                continue
            if r.team == self.team:
                allies.append(r)
            else:
                enemies.append(r)

        best_focus_score = -1.0
        best_focus_enemy: Optional[Any] = None
        refreshed_pings: set[str] = set()
        vision_r_sq = self.SENSOR_VISION_RANGE_M * self.SENSOR_VISION_RANGE_M
        dart_blind_rem = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.team, 0.0))

        for ally in allies:
            ax, ay = ally.x, ally.y
            ally_locked = getattr(ally, "locked_target_id", None)
            ally_hurt = (t - float(getattr(ally, "last_damaged_time_s", -1e9))) <= 2.0
            for e in enemies:
                dx = e.x - ax
                dy = e.y - ay
                d2 = dx * dx + dy * dy
                if d2 <= vision_r_sq and env._has_sensor_vision(ally, e):
                    # Update shared short-TTL squad ping (8s)
                    self._enemy_pings[e.robot_id] = (
                        float(e.x),
                        float(e.y),
                        t + self.SQUAD_PING_TTL_S,
                        ally.robot_id,
                    )
                    refreshed_pings.add(e.robot_id)
                    # Evaluate focus-fire candidate
                    hp_frac = e.hp / max(1.0, e.max_hp)
                    fscore = (1.2 - hp_frac) + (0.35 if ally_locked == e.robot_id else 0.0)
                    if ally_hurt:
                        fscore += 0.25
                    if e.role == "hero_engineer":
                        fscore += 0.15
                    if fscore > best_focus_score:
                        best_focus_score = fscore
                        best_focus_enemy = e

        # Squad-level negative observation: if ANY alive ally is within sensor range of an
        # unrefreshed ping and did not re-spot that enemy, the enemy has left that spot.
        if self._enemy_pings and allies:
            cleared_pings: List[str] = []
            for eid, (px, py, _, _) in self._enemy_pings.items():
                if eid in refreshed_pings:
                    continue
                if any((px - a.x) ** 2 + (py - a.y) ** 2 <= vision_r_sq for a in allies):
                    cleared_pings.append(eid)
            for eid in cleared_pings:
                self._enemy_pings.pop(eid, None)

        # If radar is active (not dart-blinded) and sentry has a valid lock, honor it as focus
        if best_focus_enemy is None and dart_blind_rem <= 0.0:
            has_radar = bool(getattr(env, "team_has_radar_comms", {}).get(self.team, True))
            if has_radar:
                sentry = env.robots.get(f"{self.team}_sentry")
                if sentry is not None and sentry.alive and sentry.locked_target_id:
                    lt = env.robots.get(sentry.locked_target_id)
                    if lt is not None and lt.alive:
                        best_focus_enemy = lt

        if best_focus_enemy is not None:
            self.squad_focus_target_id = best_focus_enemy.robot_id
            self.squad_focus_xy = (float(best_focus_enemy.x), float(best_focus_enemy.y))
            self.squad_focus_until_s = t + self.SQUAD_PING_TTL_S

    def _known_enemies_for(self, env: Any, r: Any) -> Tuple[List[Tuple[Any, float, float]], bool]:
        """Return (known_enemies[(enemy_robot, x, y)], has_local_enemy_vision) per Principle 1."""
        t = float(env.match_time_s)
        dart_blind_rem = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.team, 0.0))
        has_radar = bool(getattr(env, "team_has_radar_comms", {}).get(self.team, True)) and (
            dart_blind_rem <= 0.0
        )
        vision_r_sq = self.SENSOR_VISION_RANGE_M * self.SENSOR_VISION_RANGE_M

        known: List[Tuple[Any, float, float]] = []
        has_local = False
        rx, ry = r.x, r.y

        for e in env.robots.values():
            if not e.alive or e.team == self.team:
                continue
            dx = e.x - rx
            dy = e.y - ry
            in_local = (dx * dx + dy * dy <= vision_r_sq) and env._has_sensor_vision(r, e)
            if in_local:
                has_local = True
                known.append((e, float(e.x), float(e.y)))
                continue
            if has_radar:
                known.append((e, float(e.x), float(e.y)))
                continue
            ping = self._enemy_pings.get(e.robot_id)
            if ping is not None:
                px, py, exp_t, spotter_id = ping
                sp = env.robots.get(spotter_id)
                if t <= exp_t and sp is not None and sp.alive:
                    # Negative visual observation: if this unit is within sensor range (<= 6.5 m)
                    # of the pinged location and does NOT see the enemy locally, the ping is stale.
                    if (px - rx) ** 2 + (py - ry) ** 2 <= vision_r_sq:
                        self._enemy_pings.pop(e.robot_id, None)
                    else:
                        known.append((e, px, py))
        return known, has_local

    def _update_unit_tracking(
        self,
        env: Any,
        r: Any,
        st: _UnitIntentState,
        has_local_enemy: bool,
    ) -> None:
        """Track combat/capture activity and trigger anti-stall / anti-idle candidate rotation."""
        t = float(env.match_time_s)
        active_gain = False

        if abs(float(r.hp) - st.last_hp) > 1e-3:
            active_gain = True
        if int(r.ammo) != st.last_ammo:
            active_gain = True
        if (t - float(getattr(r, "last_damaged_time_s", -1e9))) <= 2.0:
            active_gain = True

        # Check genuinely advancing objective progress (not stale >0 counters or out-of-range vision)
        en_fort_prog = float(env.fortress_attack_progress_s.get(self.enemy_team, 0.0))
        rune_prog = float(env.rune_channel_progress_s.get(self.team, 0.0)) + float(
            env.large_rune_channel_progress_s.get(self.team, 0.0)
        )
        pos_cap_sum = float(env.position_capture_progress_s.get(f"{self.enemy_team}_outpost_pos", 0.0)) + float(
            env.position_capture_progress_s.get(f"{self.team}_outpost_pos", 0.0)
        )
        if st.intent in ("activate_rune", "retreat_supply", "retreat_weakened", "restock_ammo", "heavy_restock_42mm"):
            active_gain = True
        elif st.intent == "attack_enemy_fortress" and en_fort_prog > st.last_en_fort_prog + 1e-4:
            active_gain = True
        elif st.intent == "heavy_base_lob" and r.ammo > 0:
            enemy_base_hp = float(env.red_base_hp if self.team == "blue" else env.blue_base_hp)
            if enemy_base_hp > 0.0 and not env._is_base_shielded(self.enemy_team):
                active_gain = True
        elif st.intent in ("contest_central", "heavy_frontline", "capture_enemy_outpost_pos") and pos_cap_sum > st.last_pos_cap_sum + 1e-4:
            active_gain = True
        elif rune_prog > st.last_rune_prog + 1e-4:
            active_gain = True

        st.last_en_fort_prog = en_fort_prog
        st.last_rune_prog = rune_prog
        st.last_pos_cap_sum = pos_cap_sum

        if active_gain:
            st.last_combat_or_capture_t = t

        st.last_hp = float(r.hp)
        st.last_ammo = int(r.ammo)

        # Net spatial displacement tracker (works regardless of dist_to_goal!)
        if st.anchor_t < 0.0 or math.hypot(r.x - st.anchor_x, r.y - st.anchor_y) >= 0.40:
            st.anchor_x = float(r.x)
            st.anchor_y = float(r.y)
            st.anchor_t = t

        dist_to_goal = math.hypot(r.x - st.target_xy[0], r.y - st.target_xy[1])
        if dist_to_goal <= 1.5:
            if st.spot_enter_t < 0.0:
                st.spot_enter_t = t
        elif dist_to_goal > 2.2:
            st.spot_enter_t = -1.0

        nav_stall_s = float(getattr(r, "navigation_stall_s", 0.0))
        nav_replans = int(getattr(r, "navigation_replans", 0))
        stalled = (nav_stall_s >= self.STALL_ROTATE_S) or (
            (nav_replans - st.last_replans) >= 2 and dist_to_goal > 1.0
        )
        idle_too_long = (
            ((t - st.anchor_t) >= self.IDLE_ROTATE_S and (t - st.last_combat_or_capture_t) >= self.IDLE_ROTATE_S)
            or ((t - st.anchor_t) >= 16.0 and st.intent in ("contest_central", "flank_support", "escort_heavy"))
        )
        # Smooth infantry micro-patrol rotation on central/escort spots (only once arrived at mid-field spot!)
        if (
            r.role == "standard"
            and st.intent in ("contest_central", "escort_heavy")
            and (t - st.anchor_t) >= 5.5
            and (t - st.last_rotate_t) >= 5.5
            and dist_to_goal <= 1.0
        ):
            st.candidate_idx = (st.candidate_idx + 1) % 12
            st.last_rotate_t = t
            st.anchor_t = t
        if (stalled or idle_too_long) and (t - st.last_rotate_t) >= 2.0:
            st.candidate_idx = (st.candidate_idx + 1) % 12
            st.last_rotate_t = t
            st.spot_enter_t = -1.0
            st.anchor_x = float(r.x)
            st.anchor_y = float(r.y)
            st.anchor_t = t
            st.last_combat_or_capture_t = t
            st.last_replans = nav_replans
            # Break commitment so the unit can also switch out of a stale intent
            st.commit_until_s = min(st.commit_until_s, t)
            st.force_move_until_s = t + 3.0
        elif not stalled and dist_to_goal <= 1.0:
            st.last_replans = nav_replans

    # ------------------------------------------------------------------
    # Resource & Threat Helpers (Principles 1, 2, 3)
    # ------------------------------------------------------------------
    def _can_replenish_17mm(self, env: Any) -> bool:
        if not bool(getattr(env.config, "enable_gold_economy", False)):
            return True
        cap = int(getattr(env.config, "ammo_17mm_team_buy_cap", 1000))
        bought = int(getattr(env, "team_17mm_bought", {}).get(self.team, 0))
        gold = float(getattr(env, "team_gold", {}).get(self.team, 0.0))
        return (bought + 10 <= cap) and (gold >= 50.0)

    def _can_buy_42mm(self, env: Any) -> bool:
        if not bool(getattr(env.config, "enable_gold_economy", False)):
            return True
        cap = int(getattr(env.config, "ammo_42mm_team_buy_cap", 100))
        bought = int(getattr(env, "team_42mm_bought", {}).get(self.team, 0))
        gold = float(getattr(env, "team_gold", {}).get(self.team, 0.0))
        return (bought < cap) and (gold >= 10.0)

    def _credible_own_fortress_threat(
        self,
        env: Any,
        known_enemies: List[Tuple[Any, float, float]],
        lm_team: Dict[str, Tuple[float, float]],
    ) -> Tuple[bool, int, float]:
        """Principle 1: Strict evidence-based own-fortress threat check (NEVER base HP alone)."""
        if not bool(getattr(env.config, "enable_fortress_mechanics", False)):
            return False, 0, 0.0
        if env.position_owner.get(f"{self.team}_outpost_pos") == self.team:
            return False, 0, 0.0

        _, _, _, _, _, _objective_physical_center, _, _ = _get_env_helpers()
        fx, fy = lm_team["fortress"]
        bx, by = lm_team["base"]
        pbx, pby = _objective_physical_center(env.arena, "base", self.team)
        rad_sq = self.FORTRESS_THREAT_RADIUS_M * self.FORTRESS_THREAT_RADIUS_M
        t = float(env.match_time_s)
        dart_blind_rem = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.team, 0.0))
        has_radar = bool(getattr(env, "team_has_radar_comms", {}).get(self.team, True)) and (
            dart_blind_rem <= 0.0
        )

        near_count = 0
        for e, ex, ey in known_enemies:
            if not has_radar:
                ping = self._enemy_pings.get(e.robot_id)
                if ping is None:
                    continue
                # Require fresh visual confirmation (<= 0.5s old) so infantry do not linger
                # on own fortress on a stale ping after the enemy already left.
                if (ping[2] - t) < (self.SQUAD_PING_TTL_S - 0.5):
                    continue
            if (
                ((ex - fx) ** 2 + (ey - fy) ** 2 <= rad_sq)
                or ((ex - bx) ** 2 + (ey - by) ** 2 <= rad_sq)
                or ((ex - pbx) ** 2 + (ey - pby) ** 2 <= rad_sq)
            ):
                near_count += 1

        attack_prog = float(env.fortress_attack_progress_s.get(self.team, 0.0))
        base_pos_lost = env.position_owner.get(f"{self.team}_base_pos") != self.team
        credible = (attack_prog > 0.0) or (near_count > 0) or base_pos_lost
        return credible, near_count, attack_prog

    def _weakened_target(
        self,
        env: Any,
        r: Any,
        known_enemies: List[Tuple[Any, float, float]],
        lm_team: Dict[str, Tuple[float, float]],
    ) -> Tuple[float, float]:
        """Prefer own supply to clear weakened + heal; fallback to closer safe base/full-control outpost if supply camped."""
        sx, sy = lm_team["supply"]
        supply_threatened = any((ex - sx) ** 2 + (ey - sy) ** 2 <= 16.0 for _, ex, ey in known_enemies)
        if not supply_threatened:
            return self._safe_point(env, sx, sy)

        d_sup = math.hypot(r.x - sx, r.y - sy)
        best_xy = (sx, sy)
        best_d = d_sup
        candidates: List[Tuple[float, float]] = [lm_team["base"]]
        if env._is_base_shielded(self.team):
            candidates.append(lm_team["outpost"])
        for cx, cy in candidates:
            if any((ex - cx) ** 2 + (ey - cy) ** 2 <= 20.25 for _, ex, ey in known_enemies):
                continue
            d_c = math.hypot(r.x - cx, r.y - cy)
            if d_c < best_d:
                best_d = d_c
                best_xy = (cx, cy)
        return self._safe_point(env, best_xy[0], best_xy[1])

    def _dart_blind_target(
        self,
        env: Any,
        r: Any,
        st: _UnitIntentState,
        lm_team: Dict[str, Tuple[float, float]],
        *,
        is_heavy: bool,
    ) -> Tuple[float, float]:
        """RMUC 2027 §5.7.3 p.111: Semi-auto big-map command interval >=3.0s while blinded."""
        t = float(env.match_time_s)
        dart_blind_rem = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.team, 0.0))
        if (
            st.intent == "dart_blinded"
            and st.blind_hold_xy is not None
            and (t - st.last_blind_cmd_t) < self.DART_BLIND_CMD_INTERVAL_S
        ):
            return st.blind_hold_xy

        hp_ratio = r.hp / max(1.0, r.max_hp)
        if hp_ratio < 0.55:
            raw = lm_team["supply"]
            target = self._safe_point(env, raw[0], raw[1])
        elif is_heavy:
            _, _, _, _, _heavy_lob_spots, _, _, _ = _get_env_helpers()
            can_climb_b3 = getattr(r, "post_barrel_terrain_mode", "stairs_only") != "flat_only"
            if bool(getattr(env.config, "enable_heavy_base_lob", False)):
                spots_h = _heavy_lob_spots(env.arena, self.team)
                target = spots_h[2] if can_climb_b3 else spots_h[0]
            elif can_climb_b3:
                target = self._safe_point(env, *lm_team["highground"])
            else:
                target = self._safe_point(env, *lm_team["supply"])
        else:
            # Pull cautiously toward own side / safe cover or hold if already safely back
            own_bx = lm_team["base"][0]
            chx = lm_team["central_highland"][0]
            own_fx, own_fy = lm_team["fortress"]
            on_own_half = (r.x - chx) * (own_bx - chx) > 1.5
            away_from_own_fort = math.hypot(r.x - own_fx, r.y - own_fy) > 2.5
            if on_own_half and hp_ratio >= 0.70 and away_from_own_fort:
                target = self._safe_point(env, r.x, r.y)
            elif env.position_owner.get(f"{self.team}_outpost_pos") == self.team:
                target = self._safe_point(env, *lm_team["outpost"])
            else:
                # Retreat to safe highground or supply (NEVER own fortress without local threat)
                sx, sy = lm_team["supply"]
                hx, hy = lm_team["highground"]
                if math.hypot(r.x - hx, r.y - hy) <= math.hypot(r.x - sx, r.y - sy) + 2.0:
                    target = self._safe_point(env, hx, hy)
                else:
                    target = self._safe_point(env, sx, sy)

        st.last_blind_cmd_t = t
        st.blind_hold_xy = target
        st.intent = "dart_blinded"
        st.reason = "dart_blind_3s_cmd"
        st.commit_until_s = t + min(self.DART_BLIND_CMD_INTERVAL_S, max(0.5, dart_blind_rem))
        st.target_xy = target
        return target

    def _commit_interrupt(
        self,
        st: _UnitIntentState,
        intent: str,
        reason: str,
        target_xy: Tuple[float, float],
        commit_until_s: float,
    ) -> Tuple[float, float]:
        if st.intent != intent:
            st.spot_enter_t = -1.0
        st.intent = intent
        st.reason = reason
        st.commit_until_s = commit_until_s
        st.target_xy = target_xy
        return target_xy

    def _apply_hysteresis_selection(
        self,
        st: _UnitIntentState,
        t: float,
        options: Dict[str, Tuple[float, str, Tuple[float, float]]],
    ) -> Tuple[float, float]:
        """Select highest-utility intent with commitment period + hysteresis margin (Principle 2)."""
        best_intent = ""
        best_score = -1e9
        for name, (score, _, _) in options.items():
            if score > best_score:
                best_score = score
                best_intent = name

        cur = st.intent
        chosen = best_intent
        if cur in options:
            cur_score = options[cur][0]
            if t < st.commit_until_s:
                if best_intent != cur and best_score <= cur_score + self.params.hysteresis_margin:
                    chosen = cur
            else:
                # Small post-commit tie-break stickiness to prevent 2 Hz chattering
                if best_intent != cur and best_score <= cur_score + 0.06:
                    chosen = cur

        _, reason, target_xy = options[chosen]
        if chosen != st.intent:
            st.intent = chosen
            st.reason = reason
            st.commit_until_s = t + self.params.replan_min_commit_s
            st.last_switch_t = t
            st.spot_enter_t = -1.0
        else:
            st.reason = reason
            if t >= st.commit_until_s:
                st.commit_until_s = t + 0.5 * self.params.replan_min_commit_s
        st.target_xy = target_xy
        return target_xy

    # ------------------------------------------------------------------
    # Infantry Tactical Decision (Slots 1 & 2)
    # ------------------------------------------------------------------
    def select_infantry_target(self, env: Any, slot: int) -> Tuple[float, float]:
        """Select 2 Hz navigation target for Infantry 1 (`slot=1`) or Infantry 2 (`slot=2`)."""
        (
            HeroEngineerPhase,
            _,
            _,
            _build_arena_landmarks,
            _heavy_lob_spots,
            _,
            _,
            _,
        ) = _get_env_helpers()

        robot_id = f"{self.team}_standard" if slot == 1 else f"{self.team}_standard_2"
        r = env.robots.get(robot_id)
        lm_team = _build_arena_landmarks(env.arena)[self.team]
        if r is None:
            return self._safe_point(env, *lm_team["central_highland"])

        self._refresh_squad_perception(env)
        t = float(env.match_time_s)
        st = self._get_unit_state(robot_id, r, t)
        known_enemies, has_local_enemy = self._known_enemies_for(env, r)
        self._update_unit_tracking(env, r, st, has_local_enemy)
        cands = self._ensure_candidates(env)

        hp_ratio = r.hp / max(1.0, r.max_hp)
        dart_blind_rem = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.team, 0.0))
        enemy_dart_blind = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.enemy_team, 0.0)) > 0.0
        enable_fortress = bool(getattr(env.config, "enable_fortress_mechanics", False))
        enemy_fortress_xy = lm_team["enemy_fortress"]
        enemy_base_open = bool(getattr(env, "base_armor_open", {}).get(self.enemy_team, False))

        # --- Hard Interrupt 1: Weakened debuff -> immediately return to own supply (or closer safe base/outpost) ---
        if bool(getattr(r, "weakened", False)):
            if dart_blind_rem > 0.0 and st.intent == "retreat_weakened" and (t - st.last_blind_cmd_t) < self.DART_BLIND_CMD_INTERVAL_S:
                return st.target_xy
            target = self._weakened_target(env, r, known_enemies, lm_team)
            if dart_blind_rem > 0.0:
                st.last_blind_cmd_t = t
            return self._commit_interrupt(st, "retreat_weakened", "weakened_debuff", target, t + 1.5)

        # --- Hard Interrupt 2: Dart blinded -> semi-auto big-map command interval >= 3.0s ---
        if dart_blind_rem > 0.0:
            return self._dart_blind_target(env, r, st, lm_team, is_heavy=False)

        # --- Hard Interrupt 3: Low HP / needs_supply_heal -> retreat to supply until >= 85% HP ---
        needs_heal = bool(getattr(r, "needs_supply_heal", False))
        # Anti-supply-stalemate: if already at own supply >= 10s with >=65% HP and not weakened
        # (e.g. enemy poking supply edge prevents reaching 85%), re-enter battle immediately.
        sx_sup, sy_sup = lm_team["supply"]
        at_supply_long = (
            math.hypot(r.x - sx_sup, r.y - sy_sup) <= 2.2
            and st.anchor_t >= 0.0
            and (t - st.anchor_t) >= 10.0
            and hp_ratio >= 0.65
        )
        if at_supply_long:
            needs_heal = False
            r.needs_supply_heal = False
        en_fort_prog = float(getattr(env, "fortress_attack_progress_s", {}).get(self.enemy_team, 0.0))
        finishing_fortress = (
            enable_fortress
            and (not enemy_base_open)
            and (en_fort_prog >= 6.0)
            and (
                st.intent == "attack_enemy_fortress"
                or math.hypot(r.x - enemy_fortress_xy[0], r.y - enemy_fortress_xy[1]) <= 2.5
            )
            and (hp_ratio > 0.08)
        )
        has_pending_remote_heal = float(getattr(r, "pending_remote_heal_eta_s", -1.0)) >= 0.0
        stay_healing = (
            (st.intent == "retreat_supply")
            and (hp_ratio < 0.85 or needs_heal)
            and (not at_supply_long)
            and (needs_heal or not has_pending_remote_heal or hp_ratio < 0.15)
        )
        trigger_heal = (not at_supply_long) and (
            needs_heal
            or (
                (hp_ratio < self.params.retreat_hp_ratio)
                and (not finishing_fortress)
                and ((not has_pending_remote_heal) or hp_ratio < 0.15)
            )
        )
        if stay_healing or trigger_heal:
            target = self._safe_point(env, *lm_team["supply"])
            reason = "needs_supply_heal" if needs_heal else ("recover_to_85pct" if (stay_healing and not trigger_heal) else "low_hp_retreat")
            return self._commit_interrupt(st, "retreat_supply", reason, target, t + 1.5)

        # --- Hard Interrupt 4: 17mm ammo depleted & replenishable -> nearest legal exchange zone ---
        std1 = env.robots.get(f"{self.team}_standard")
        std2 = env.robots.get(f"{self.team}_standard_2")
        std1_alive = bool(std1 is not None and std1.alive)
        std2_alive = bool(std2 is not None and std2.alive)
        is_rune_carrier = (slot == 2) or (slot == 1 and not std2_alive)
        large_rune_pending = (
            is_rune_carrier
            and bool(getattr(env.config, "enable_large_rune", False))
            and int(getattr(env, "large_rune_tokens", {}).get(self.team, 0)) > 0
            and float(getattr(env, "large_rune_buff_remaining_s", {}).get(self.team, 0.0)) <= 0.0
            and hp_ratio >= max(0.24, self.params.retreat_hp_ratio * (1.0 - 0.20 * self.params.rune_priority))
        )
        pending_ammo = int(getattr(r, "pending_remote_ammo", 0))
        using_fortress_reserve = (
            enable_fortress
            and getattr(env, "fortress_defender_id", {}).get(self.team) == robot_id
            and int(getattr(env, "fortress_reserve_ammo", {}).get(self.team, 0)) >= 20
        )
        can_replenish = self._can_replenish_17mm(env)
        stay_restock = (st.intent == "restock_ammo") and (r.ammo < 80) and (pending_ammo == 0) and can_replenish
        # Do not abort an available Large Rune activation for restock when >= 5 rounds remain (rune needs 5 hits)
        trigger_restock = (
            (r.ammo <= (4 if large_rune_pending else 15))
            and (pending_ammo == 0)
            and (not using_fortress_reserve)
            and can_replenish
        )
        if stay_restock or trigger_restock:
            sx, sy = lm_team["supply"]
            target = self._safe_point(env, sx, sy)
            reason = "restock_supply"
            best_d = math.hypot(r.x - sx, r.y - sy)
            if hp_ratio >= 0.70 and env._is_base_shielded(self.team):
                ox, oy = lm_team["outpost"]
                outpost_safe = not any((ex - ox) ** 2 + (ey - oy) ** 2 <= 20.25 for _, ex, ey in known_enemies)
                d_out = math.hypot(r.x - ox, r.y - oy)
                if outpost_safe and d_out < best_d:
                    target = self._safe_point(env, ox, oy)
                    reason = "restock_own_outpost"
                    best_d = d_out
            # §5.6.4.3: Stair-capable infantry can also restock non-remotely at own 制高点 (B3/R3) if closer & safe
            if hp_ratio >= 0.70 and getattr(r, "terrain_mode", "all_terrain") in ("all_terrain", "stairs_only"):
                hx, hy = _heavy_lob_spots(env.arena, self.team)[2]
                hg_safe = not any((ex - hx) ** 2 + (ey - hy) ** 2 <= 20.25 for _, ex, ey in known_enemies)
                d_hg = math.hypot(r.x - hx, r.y - hy)
                if hg_safe and d_hg < best_d:
                    target = self._safe_point(env, hx, hy)
                    reason = "restock_own_highground"
            return self._commit_interrupt(st, "restock_ammo", reason, target, t + 2.0)

        # --- Hard Interrupt 5: Power Rune window (Opening small rune or Large rune token) ---
        if is_rune_carrier and hp_ratio >= max(0.24, self.params.retreat_hp_ratio * (1.0 - 0.20 * self.params.rune_priority)):
            opening_rune_active = (
                bool(env.is_opening_rune_active(self.team))
                if hasattr(env, "is_opening_rune_active")
                else (
                    bool(getattr(env, "team_opening_rune_enabled", {}).get(self.team, False))
                    and not bool(getattr(env, "rune_activated", {}).get(self.team, False))
                    and (t <= float(getattr(env.config, "opening_rune_window_s", 20.0)))
                )
            )
            large_rune_active = (
                bool(getattr(env.config, "enable_large_rune", False))
                and int(getattr(env, "large_rune_tokens", {}).get(self.team, 0)) > 0
                and float(getattr(env, "large_rune_buff_remaining_s", {}).get(self.team, 0.0)) <= 0.0
            )
            if opening_rune_active or large_rune_active:
                rx, ry = env._opening_rune_point(self.team)
                target = self._safe_point(env, rx, ry)
                reason = "opening_rune_window" if opening_rune_active else "large_rune_token"
                return self._commit_interrupt(st, "activate_rune", reason, target, t + 2.5)

        # --- Utility AI Candidate Evaluation (Principles 1, 3, 4, 5) ---
        is_lead_attacker = (slot == 1) or (slot == 2 and not std1_alive)
        out_of_ammo = (r.ammo <= 0) and (pending_ammo == 0) and (not can_replenish) and (not using_fortress_reserve)
        enemy_outpost_hp = float(env.red_outpost_hp if self.team == "blue" else env.blue_outpost_hp)
        enemy_outpost_active = (
            enemy_outpost_hp > 0.0
            and env.outpost_owner.get(f"{self.enemy_team}_outpost_pos", self.enemy_team) == self.enemy_team
        )
        enemy_base_hp = float(env.red_base_hp if self.team == "blue" else env.blue_base_hp)
        own_base_hp = float(env.blue_base_hp if self.team == "blue" else env.red_base_hp)
        base_max_hp = max(1.0, float(env.config.base_max_hp))
        outpost_max_hp = max(1.0, float(env.config.outpost_max_hp))

        credible_fortress, near_fort_cnt, own_fort_prog = self._credible_own_fortress_threat(
            env, known_enemies, lm_team
        )
        base_under_lob = (own_base_hp < 0.95 * base_max_hp) or ((t - self._last_base_dmg_t) <= 8.0)
        lob_counter_pressure = base_under_lob and (not credible_fortress)
        blind_bonus = 0.25 if enemy_dart_blind else 0.0

        # V11.3 Symmetric Advantage-Pressing / Snowball Surge:
        # When a team holds a numerical advantage (killed enemies on respawn) or an active
        # Large Power Rune / Radar Double-Vuln window, healthy armed infantry press the advantage
        # (break/rebuild enemy outpost, bloom/push enemy base, focus remaining defenders).
        own_alive_cnt = sum(1 for ar in env.robots.values() if ar.team == self.team and ar.alive)
        enemy_alive_cnt = sum(1 for er in env.robots.values() if er.team == self.enemy_team and er.alive)
        man_adv = own_alive_cnt - enemy_alive_cnt
        enemy_sentry_dead = not bool(env.robots.get(f"{self.enemy_team}_sentry") and env.robots[f"{self.enemy_team}_sentry"].alive)
        enemy_heavy_dead = not bool(env.robots.get(f"{self.enemy_team}_hero_engineer") and env.robots[f"{self.enemy_team}_hero_engineer"].alive)
        own_large_rune_on = float(getattr(env, "large_rune_buff_remaining_s", {}).get(self.team, 0.0)) > 0.0
        own_dv_on = float(getattr(env, "team_radar_double_vuln_remaining_s", {}).get(self.team, 0.0)) > 0.0
        snowball_surge = 0.0
        if (not out_of_ammo) and hp_ratio >= 0.42:
            if man_adv >= 2:
                snowball_surge += 0.34
            elif man_adv >= 1:
                snowball_surge += 0.18
            if enemy_sentry_dead:
                snowball_surge += 0.12
            if enemy_heavy_dead:
                snowball_surge += 0.10
            if own_large_rune_on:
                snowball_surge += 0.22
            if own_dv_on:
                snowball_surge += 0.14
            snowball_surge = min(0.65, snowball_surge)

        options: Dict[str, Tuple[float, str, Tuple[float, float]]] = {}

        # 1) Own Fortress Defense (STRICT Principle 1: ONLY when credible local threat exists!)
        if credible_fortress:
            u_def = 0.76 + 0.22 * self.params.fortress_bias
            if own_fort_prog > 0.0:
                u_def += 0.35 + (0.20 if own_fort_prog >= 4.0 else 0.0)
            if env.position_owner.get(f"{self.team}_base_pos") != self.team:
                u_def += 0.22
            if near_fort_cnt > 0:
                u_def += 0.18 + 0.08 * min(2, near_fort_cnt - 1)
            if (slot == 2) or (not std2_alive):
                u_def += 0.14
            elif own_fort_prog < 4.0 and near_fort_cnt < 2:
                # Keep slot 1 on offensive pressure unless own fortress faces imminent capture/all-in
                u_def -= 0.28
            if out_of_ammo and int(getattr(env, "fortress_reserve_ammo", {}).get(self.team, 0)) > 0:
                u_def += 0.15
            reason_def = (
                "fortress_capture_in_progress"
                if own_fort_prog > 0.0
                else ("enemy_near_own_fortress" if near_fort_cnt > 0 else "reclaim_own_base_pos")
            )
            options["defend_fortress"] = (u_def, reason_def, self._safe_point(env, *lm_team["fortress"]))

        # 2) Attack Enemy Fortress (Base Bloom at t>=180s or +3 Control/s base_pos)
        enemy_outpost_is_enemy = (
            getattr(env, "outpost_owner", {}).get(f"{self.enemy_team}_outpost_pos", self.enemy_team)
            == self.enemy_team
        )
        enemy_outpost_alive = enemy_outpost_is_enemy and (enemy_outpost_hp > 0.0)
        own_en_outpost_pos = env.position_owner.get(f"{self.enemy_team}_outpost_pos") == self.team
        fortress_unlock_s = float(getattr(env.config, "fortress_attack_unlock_s", 180.0))
        can_bloom = enable_fortress and own_en_outpost_pos and (t >= fortress_unlock_s) and (not enemy_base_open)
        # V11.4: Under RMUC 2027 §5.6.2 Table 5-20/5-21, temporary control of enemy_base_pos (+3 Control/s)
        # only requires 5s continuous activation of enemy fortress (does NOT require own_en_outpost_pos).
        # When the enemy team is wiped or heavily outnumbered, healthy infantry should immediately seize
        # enemy fortress instead of waiting idly at Central Highland!
        enemy_wiped_or_crushed = (enemy_alive_cnt == 0) or (
            enemy_alive_cnt <= 1 and own_alive_cnt >= 2 and ((not enemy_outpost_alive) or man_adv >= 2)
        )
        can_cap_base_pos = (
            enable_fortress
            and (env.position_owner.get(f"{self.enemy_team}_base_pos") != self.team)
            and (
                (own_en_outpost_pos and ((not enemy_outpost_alive) or (t >= fortress_unlock_s) or (en_fort_prog >= 3.0)))
                or enemy_wiped_or_crushed
                or (en_fort_prog >= 2.0 and man_adv >= 1)
            )
        )
        if (can_bloom or can_cap_base_pos) and (hp_ratio >= 0.22 or en_fort_prog >= 3.0):
            u_af = 0.70 + 0.24 * self.params.fortress_bias + 0.14 * self.params.push_bias + blind_bonus + 0.85 * snowball_surge
            if can_bloom:
                u_af += 0.24
            if enemy_alive_cnt == 0:
                u_af += 0.42
            elif enemy_wiped_or_crushed:
                u_af += 0.26
            if en_fort_prog >= 3.0:
                u_af += 0.30
            if is_lead_attacker or man_adv >= 1:
                u_af += 0.18
            else:
                u_af -= 0.12
            if out_of_ammo:
                u_af += 0.24
            if lob_counter_pressure:
                u_af += 0.16
            reason_af = (
                "fortress_base_bloom"
                if can_bloom
                else ("wipe_seize_enemy_fortress" if enemy_wiped_or_crushed else "capture_enemy_base_pos")
            )
            options["attack_enemy_fortress"] = (u_af, reason_af, self._safe_point(env, *enemy_fortress_xy))

        # 3) Attack Open Enemy Base (flat-fire once bloomed & outpost shield broken)
        if (
            enable_fortress
            and (not out_of_ammo)
            and enemy_base_open
            and (not env._is_base_shielded(self.enemy_team))
            and enemy_base_hp > 0.0
        ):
            u_base = 0.76 + 0.24 * self.params.push_bias + blind_bonus + 1.00 * snowball_surge
            if is_lead_attacker or man_adv >= 1:
                u_base += 0.15
            if enemy_base_hp < 0.50 * base_max_hp:
                u_base += 0.15
            base_cands = cands["attack_open_base"]
            target_base = base_cands[(st.candidate_idx + (slot - 1)) % len(base_cands)]
            options["attack_open_base"] = (u_base, "enemy_base_armor_open", target_base)

        # 4) Enemy Outpost Pressure & Destroyed-Outpost Position Flip/Rebuild
        if bool(getattr(env.config, "enable_outpost_attack", False)):
            if (not out_of_ammo) and enemy_outpost_is_enemy and enemy_outpost_hp > 0.0:
                u_out = 0.60 + 0.26 * self.params.push_bias + blind_bonus + 0.90 * snowball_surge
                if is_lead_attacker or man_adv >= 1:
                    u_out += 0.18
                else:
                    u_out -= 0.14
                if env._is_base_shielded(self.enemy_team):
                    u_out += 0.16
                if enemy_outpost_hp < 0.50 * outpost_max_hp:
                    u_out += 0.14
                if lob_counter_pressure:
                    u_out += 0.15
                out_cands = cands["outpost_pressure"]
                target_out = out_cands[(st.candidate_idx + (slot - 1)) % len(out_cands)]
                options["outpost_pressure"] = (u_out, "break_enemy_outpost", target_out)
            elif (not own_en_outpost_pos) and enemy_outpost_hp <= 0.0 and hp_ratio >= 0.28:
                # V11.4 Fix: Once enemy outpost is destroyed (HP=0), immediately step onto the enemy outpost
                # buff pad for 5s to flip enemy_outpost_pos -> own team (rebuilds 500 HP friendly outpost,
                # grants +1 Control/s, and unlocks 3:00+ enemy Fortress Base Bloom!).
                u_cap_out = 0.80 + 0.22 * self.params.push_bias + blind_bonus + 0.95 * snowball_surge
                if (slot == 2 and std1_alive) or (not std2_alive):
                    # Prefer slot 2 to flip outpost while slot 1 leads fortress/frontline push
                    u_cap_out += 0.14
                if enemy_alive_cnt <= 1:
                    u_cap_out += 0.22
                if t >= fortress_unlock_s - 25.0:
                    u_cap_out += 0.18
                if out_of_ammo:
                    u_cap_out += 0.20
                options["capture_enemy_outpost_pos"] = (
                    u_cap_out,
                    "flip_and_rebuild_enemy_outpost",
                    self._safe_point(env, *lm_team["enemy_outpost"]),
                )

        # 5) Counter Enemy Heavy (especially when our base is taking long-range lob fire without local fortress threat!)
        if not out_of_ammo:
            for e, ex, ey in known_enemies:
                if e.role != "hero_engineer":
                    continue
                if env.is_in_restricted_zone(self.team, ex, ey):
                    continue
                dist_ehe = math.hypot(ex - r.x, ey - r.y)
                ehe_lobbing_now = bool(env.can_heavy_lob_enemy_base(e))
                u_ch = 0.46 + 0.22 * self.params.push_bias + blind_bonus + 0.60 * snowball_surge
                if ehe_lobbing_now:
                    u_ch += 0.48
                elif lob_counter_pressure and e.phase == HeroEngineerPhase.COMBAT:
                    u_ch += 0.34
                elif e.phase == HeroEngineerPhase.MINING:
                    u_ch += 0.18 + (0.10 if self.archetype == "opportunist_counter" else 0.0)
                u_ch -= 0.022 * max(0.0, dist_ehe - 6.5)
                # Approach to ~3.2m on our side of enemy heavy
                dx = r.x - ex
                dy = r.y - ey
                dn = math.hypot(dx, dy)
                if dn > 3.2:
                    tx = ex + (dx / dn) * 3.0
                    ty = ey + (dy / dn) * 3.0
                else:
                    tx, ty = r.x, r.y
                reason_ch = "counter_base_lobber" if (ehe_lobbing_now or lob_counter_pressure) else "disrupt_enemy_heavy"
                cand_ch = self._safe_point(env, tx, ty)
                own_fx_ch, own_fy_ch = lm_team["fortress"]
                if credible_fortress or math.hypot(cand_ch[0] - own_fx_ch, cand_ch[1] - own_fy_ch) > 2.4:
                    options["counter_heavy"] = (u_ch, reason_ch, cand_ch)
                break

        # 6) Squad Coordinated Focus-Fire (Principle 4)
        if (not out_of_ammo) and (self.squad_focus_xy is not None) and (t <= self.squad_focus_until_s):
            ft = env.robots.get(self.squad_focus_target_id) if self.squad_focus_target_id else None
            if ft is not None and ft.alive:
                fx, fy = self.squad_focus_xy
                # Refresh focus coordinate from currently known enemies so we never stand at a stale ghost position
                for ke, kex, key in known_enemies:
                    if ke.robot_id == ft.robot_id:
                        fx, fy = kex, key
                        break
                dist_f = math.hypot(fx - r.x, fy - r.y)
                if dist_f <= 13.5 and not env.is_in_restricted_zone(self.team, fx, fy):
                    u_ff = 0.54 + 0.22 * self.params.push_bias + blind_bonus + 0.75 * snowball_surge
                    if self.archetype == "opportunist_counter":
                        u_ff += 0.14
                    if dist_f <= 7.5:
                        u_ff += 0.10
                    if (ft.hp / max(1.0, ft.max_hp)) < 0.50:
                        u_ff += 0.12
                    dx = r.x - fx
                    dy = r.y - fy
                    dn = math.hypot(dx, dy)
                    flank_sign = float(self.params.flank_pref if slot == 1 else -self.params.flank_pref)
                    if dn > 1e-3:
                        ux, uy = dx / dn, dy / dn
                        # Stand ~3.2m away with lateral crossfire offset so allies never pile on one pixel
                        tx = fx + ux * 3.2 - uy * 1.15 * flank_sign
                        ty = fy + uy * 3.2 + ux * 1.15 * flank_sign
                    else:
                        tx, ty = fx, fy + 1.5 * flank_sign
                    cand_ff = self._safe_point(env, tx, ty)
                    own_fx, own_fy = lm_team["fortress"]
                    if credible_fortress or math.hypot(cand_ff[0] - own_fx, cand_ff[1] - own_fy) > 2.4:
                        options["focus_fire"] = (u_ff, "squad_focus_fire", cand_ff)

        # 7) Escort Ally Heavy / Active Screening Patrol (ONLY when Heavy is near mid/central, NEVER trailing past own fortress/workbench)
        ally_he = env.robots.get(f"{self.team}_hero_engineer")
        if ally_he is not None and ally_he.alive:
            chx, chy = lm_team["central_highland"]
            fx_own, fy_own = lm_team["fortress"]
            he_near_mid = math.hypot(ally_he.x - chx, ally_he.y - chy) <= 6.2
            he_mining = (ally_he.phase == HeroEngineerPhase.MINING) and he_near_mid
            he_lobbing = (ally_he.phase == HeroEngineerPhase.COMBAT) and bool(
                getattr(env, "team_heavy_lob_enabled", {}).get(self.team, False)
            )
            he_hurt_recent = (t - float(getattr(ally_he, "last_damaged_time_s", -1e9))) <= 4.0
            he_invuln = float(getattr(ally_he, "invulnerable_remaining_s", 0.0)) > 1.5
            he_lobbing_active = bool(env.can_heavy_lob_enemy_base(ally_he))
            he_enemy_nearby = any(
                math.hypot(ex - ally_he.x, ey - ally_he.y) <= 7.5 for _, ex, ey in known_enemies
            )
            if he_mining or (he_lobbing_active and (he_enemy_nearby or he_hurt_recent)) or (out_of_ammo and he_near_mid) or (self.params.escort_bias >= 0.65 and he_near_mid):
                u_esc = 0.30 + 0.38 * self.params.escort_bias
                if he_mining:
                    u_esc += 0.14
                if he_lobbing_active and (he_enemy_nearby or he_hurt_recent):
                    u_esc += 0.32
                if slot == 2:
                    u_esc += 0.12
                else:
                    u_esc -= 0.10
                if he_hurt_recent:
                    u_esc += 0.24
                elif he_invuln:
                    u_esc -= 0.18
                if out_of_ammo:
                    u_esc += 0.16
                if he_lobbing and (not he_hurt_recent) and (not he_enemy_nearby):
                    u_esc -= 0.25
                if man_adv >= 2 and (not he_hurt_recent) and (not he_enemy_nearby):
                    # Power-play snowball: push advantage instead of passively babysitting a safe Heavy
                    u_esc -= 0.30
                # Rotate across 4 screening arc points around Heavy so escort actively patrols instead of freezing on 1 pixel
                side_x = 1.0 if lm_team["base"][0] >= lm_team["enemy_base"][0] else -1.0
                fp = float(self.params.flank_pref)
                patrol_offsets = (
                    (-1.4 * side_x, 2.2 * fp),
                    (-2.1 * side_x, 0.2 * fp),
                    (-1.4 * side_x, -2.2 * fp),
                    (1.2 * side_x, 2.1 * fp),
                )
                ox_off, oy_off = patrol_offsets[(st.candidate_idx + slot) % len(patrol_offsets)]
                tx, ty = self._safe_point(env, ally_he.x + ox_off, ally_he.y + oy_off)
                # Ensure escort target NEVER lands inside own fortress perimeter without credible threat
                # and NEVER snaps directly on top of own stationary Heavy robot (<1.05m).
                if (
                    ((not credible_fortress) and math.hypot(tx - fx_own, ty - fy_own) <= 2.8)
                    or math.hypot(tx - ally_he.x, ty - ally_he.y) < 1.05
                ):
                    tx, ty = cands["contest_central"][(st.candidate_idx + slot) % len(cands["contest_central"])]
                reason_esc = "draw_aggro_no_ammo" if out_of_ammo else ("escort_heavy_miner" if he_mining else "escort_heavy")
                options["escort_heavy"] = (u_esc, reason_esc, (tx, ty))

        # 8) Contest Central Highland (always eligible; multi-candidate rotating spots)
        u_cen = 0.52 + 0.14 * self.params.fortress_bias
        if env.position_owner.get(f"{self.enemy_team}_outpost_pos") != self.team:
            u_cen += 0.18
        if env.position_owner.get(f"{self.team}_outpost_pos") != self.team:
            u_cen += 0.14
        team_sign = 1 if self.team == "blue" else -1
        if int(getattr(env, "central_buff_owner", 0)) != team_sign:
            u_cen += 0.12
        if out_of_ammo:
            u_cen += 0.26
        if lob_counter_pressure:
            u_cen += 0.12
        cen_cands = cands["contest_central"]
        target_cen = cen_cands[(st.candidate_idx + (slot - 1)) % len(cen_cands)]
        # De-conflict against alive allies already parked on or targeting the exact same spot
        other_std_id = f"{self.team}_standard_2" if slot == 1 else f"{self.team}_standard"
        other_std = env.robots.get(other_std_id)
        ally_sn = env.robots.get(f"{self.team}_sentry")
        def _spot_crowded(px: float, py: float) -> bool:
            if other_std is not None and other_std.alive:
                if math.hypot(other_std.x - px, other_std.y - py) < 0.75 or math.hypot(
                    other_std.target_xy[0] - px, other_std.target_xy[1] - py
                ) < 0.70:
                    return True
            if ally_he is not None and ally_he.alive and math.hypot(ally_he.x - px, ally_he.y - py) < 0.90:
                return True
            if ally_sn is not None and ally_sn.alive and math.hypot(ally_sn.x - px, ally_sn.y - py) < 0.75:
                return True
            return False

        if _spot_crowded(*target_cen):
            for k in range(1, len(cen_cands)):
                cand_xy = cen_cands[(st.candidate_idx + (slot - 1) + k) % len(cen_cands)]
                if not _spot_crowded(*cand_xy):
                    target_cen = cand_xy
                    break
        if t < st.force_move_until_s and math.hypot(target_cen[0] - r.x, target_cen[1] - r.y) < 1.5:
            for k in range(1, len(cen_cands)):
                cand_xy = cen_cands[(st.candidate_idx + (slot - 1) + k) % len(cen_cands)]
                if math.hypot(cand_xy[0] - r.x, cand_xy[1] - r.y) >= 1.5:
                    st.candidate_idx = (st.candidate_idx + k) % 12
                    target_cen = cand_xy
                    break
            st.force_move_until_s = -1.0
        options["contest_central"] = (u_cen, "contest_central_highland", target_cen)

        # 9) Flank Support / Mid-Lane Crossfire (always eligible; complementary left/right lanes)
        u_flank = 0.46 + 0.14 * self.params.push_bias + (0.12 if enemy_dart_blind else 0.0)
        if slot == 2 and std1_alive:
            u_flank += 0.14
        if out_of_ammo:
            u_flank -= 0.18
        flank_key = "flank_pos" if slot == 1 else "flank_neg"
        flank_cands = cands[flank_key]
        target_flank = flank_cands[st.candidate_idx % len(flank_cands)]
        if t < st.force_move_until_s and math.hypot(target_flank[0] - r.x, target_flank[1] - r.y) < 1.5:
            for k in range(1, len(flank_cands)):
                cand_xy = flank_cands[(st.candidate_idx + k) % len(flank_cands)]
                if math.hypot(cand_xy[0] - r.x, cand_xy[1] - r.y) >= 1.5:
                    st.candidate_idx = (st.candidate_idx + k) % 12
                    target_flank = cand_xy
                    break
            st.force_move_until_s = -1.0
        options["flank_support"] = (u_flank, "flank_crossfire_hold", target_flank)

        return self._apply_hysteresis_selection(st, t, options)

    # ------------------------------------------------------------------
    # Heavy Combat Decision (42mm Lobber vs Frontline Macro)
    # ------------------------------------------------------------------
    def select_heavy_combat_target(self, env: Any) -> Tuple[float, float]:
        """Select 2 Hz combat-phase target for Heavy Robot (`hero_engineer`)."""
        (
            _,
            _,
            _,
            _build_arena_landmarks,
            _heavy_lob_spots,
            _,
            _,
            _,
        ) = _get_env_helpers()

        robot_id = f"{self.team}_hero_engineer"
        he = env.robots.get(robot_id)
        lm_team = _build_arena_landmarks(env.arena)[self.team]
        if he is None:
            return self._safe_point(env, *lm_team["central_highland"])

        self._refresh_squad_perception(env)
        t = float(env.match_time_s)
        st = self._get_unit_state(robot_id, he, t)
        known_enemies, has_local_enemy = self._known_enemies_for(env, he)
        self._update_unit_tracking(env, he, st, has_local_enemy)
        cands = self._ensure_candidates(env)

        hp_ratio = he.hp / max(1.0, he.max_hp)
        dart_blind_rem = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.team, 0.0))
        enemy_dart_blind = float(getattr(env, "team_dart_blind_remaining_s", {}).get(self.enemy_team, 0.0)) > 0.0
        enable_fortress = bool(getattr(env.config, "enable_fortress_mechanics", False))
        enemy_fortress_xy = lm_team["enemy_fortress"]
        enemy_base_open = bool(getattr(env, "base_armor_open", {}).get(self.enemy_team, False))

        # --- Hard Interrupt 1: Weakened debuff -> return immediately to own supply ---
        if bool(getattr(he, "weakened", False)):
            if dart_blind_rem > 0.0 and st.intent == "retreat_weakened" and (t - st.last_blind_cmd_t) < self.DART_BLIND_CMD_INTERVAL_S:
                return st.target_xy
            target = self._weakened_target(env, he, known_enemies, lm_team)
            if dart_blind_rem > 0.0:
                st.last_blind_cmd_t = t
            return self._commit_interrupt(st, "retreat_weakened", "weakened_debuff", target, t + 1.5)

        # --- Hard Interrupt 2: Dart blinded -> >= 3.0s big-map command interval ---
        if dart_blind_rem > 0.0:
            return self._dart_blind_target(env, he, st, lm_team, is_heavy=True)

        # --- Hard Interrupt 3: Low HP / needs_supply_heal -> retreat to supply until >= 85% HP ---
        needs_heal = bool(getattr(he, "needs_supply_heal", False))
        en_fort_prog = float(getattr(env, "fortress_attack_progress_s", {}).get(self.enemy_team, 0.0))
        finishing_fortress = (
            enable_fortress
            and (not enemy_base_open)
            and (en_fort_prog >= 6.0)
            and (
                st.intent == "attack_enemy_fortress"
                or math.hypot(he.x - enemy_fortress_xy[0], he.y - enemy_fortress_xy[1]) <= 2.5
            )
            and (hp_ratio > 0.08)
        )
        sx_h, sy_h = lm_team["supply"]
        near_supply_topoff = (math.hypot(he.x - sx_h, he.y - sy_h) <= 2.5) and (hp_ratio < 0.72)
        stay_healing = (
            (st.intent == "retreat_supply")
            or near_supply_topoff
            or (st.intent == "dart_blinded" and hp_ratio < self.params.retreat_hp_ratio + 0.15)
        ) and (hp_ratio < 0.85 or needs_heal)
        trigger_heal = needs_heal or ((hp_ratio < self.params.retreat_hp_ratio) and not finishing_fortress)
        if stay_healing or trigger_heal:
            target = self._safe_point(env, *lm_team["supply"])
            reason = "needs_supply_heal" if needs_heal else ("recover_to_85pct" if (stay_healing and not trigger_heal) else "low_hp_retreat")
            return self._commit_interrupt(st, "retreat_supply", reason, target, t + 1.5)

        # --- Principle 3: Check 42mm ammo availability & replenishable status ---
        pending_42 = int(getattr(he, "pending_remote_ammo", 0))
        can_buy_42 = self._can_buy_42mm(env)
        can_still_lob = (he.ammo > 0) or (pending_42 > 0) or can_buy_42
        enable_lob = bool(getattr(env.config, "enable_heavy_base_lob", False))
        no_deep_push = bool(self.team == "blue" and getattr(env.config, "blue_heavy_no_deep_push", False))
        lob_enabled = bool(getattr(env, "team_heavy_lob_enabled", {}).get(self.team, False)) or no_deep_push
        enemy_outpost_hp = float(env.red_outpost_hp if self.team == "blue" else env.blue_outpost_hp)
        enemy_outpost_active = (
            enemy_outpost_hp > 0.0
            and env.outpost_owner.get(f"{self.enemy_team}_outpost_pos", self.enemy_team) == self.enemy_team
        )
        enemy_base_hp = float(env.red_base_hp if self.team == "blue" else env.blue_base_hp)
        enemy_base_shielded = env._is_base_shielded(self.enemy_team)

        # --- Branch A: Heavy Base-Lobbing mode (ONLY when enabled AND can_still_lob!) ---
        if enable_lob and lob_enabled and can_still_lob and enemy_base_hp > 0.0:
            spots = _heavy_lob_spots(env.arena, self.team)
            can_climb_b3 = getattr(he, "post_barrel_terrain_mode", "stairs_only") != "flat_only"
            b3_spot = spots[2]
            supply_xy = self._safe_point(env, *lm_team["supply"])

            # A1) If enemy base is 100% shielded by Full Outpost Control, break outpost / strip control first
            if enemy_base_shielded:
                if he.ammo == 0 and pending_42 == 0 and can_buy_42:
                    restock_xy = (
                        supply_xy
                        if (not can_climb_b3)
                        or hp_ratio < 0.75
                        or math.hypot(he.x - supply_xy[0], he.y - supply_xy[1]) <= math.hypot(he.x - b3_spot[0], he.y - b3_spot[1])
                        else b3_spot
                    )
                    return self._commit_interrupt(
                        st, "heavy_restock_42mm", "restock_42mm_before_outpost", restock_xy, t + 2.0
                    )
                if no_deep_push:
                    # 50W dual-arm Heavy stays on own-side safe fire-support / B1-B2 lob vantage while infantry/sentry break outpost
                    safe_sup = self._safe_point(env, *lm_team["central_highland"])
                    if (self.team == "blue" and safe_sup[0] < 0.5) or (self.team == "red" and safe_sup[0] > -0.5):
                        safe_sup = spots[0]
                    return self._commit_interrupt(
                        st, "heavy_frontline", "safe_own_side_support_while_shielded", safe_sup, t + 3.0
                    )
                if bool(getattr(env.config, "enable_outpost_attack", False)) and enemy_outpost_active:
                    out_cands = cands["outpost_pressure"]
                    target_out = out_cands[st.candidate_idx % len(out_cands)]
                    return self._commit_interrupt(
                        st, "heavy_break_outpost", "break_outpost_shield_for_lob", target_out, t + 3.0
                    )
                front_cands = cands["heavy_frontline"]
                target_front = front_cands[st.candidate_idx % len(front_cands)]
                return self._commit_interrupt(
                    st, "heavy_frontline", "strip_outpost_full_control", target_front, t + 3.0
                )

            # A2) Enemy base is vulnerable: V12.7 dynamic lobbing spot progression:
            # Start at highest-accuracy B2/R2 (idx=1); on 1st harassment switch to alternate high-accuracy
            # B1/R1 (idx=0); only fall back to safest/farthest B3/R3 (idx=2) after repeated (>=2) harassments!
            spot_idx = int(getattr(env, "team_heavy_lob_spot_idx", {}).get(self.team, 1))
            if not can_climb_b3 and spot_idx >= 2:
                spot_idx = 1
                env.team_heavy_lob_spot_idx[self.team] = 1
            if spot_idx in (0, 1):
                pressured = (hp_ratio < 0.65) or (
                    hp_ratio < 0.80 and any((ex - he.x) ** 2 + (ey - he.y) ** 2 <= 30.25 for _, ex, ey in known_enemies)
                )
                harass_last = float(getattr(env, "team_heavy_lob_harass_last_t", {}).get(self.team, -1e9))
                if pressured and (t - harass_last) >= 8.0 and t >= st.commit_until_s:
                    harass_cnt = int(getattr(env, "team_heavy_lob_harass_count", {}).get(self.team, 0)) + 1
                    if hasattr(env, "team_heavy_lob_harass_count"):
                        env.team_heavy_lob_harass_count[self.team] = harass_cnt
                        env.team_heavy_lob_harass_last_t[self.team] = t
                    if harass_cnt >= 2 and can_climb_b3:
                        spot_idx = 2
                        env.team_heavy_lob_spot_idx[self.team] = 2
                    else:
                        alt_idx = 1 - spot_idx
                        cur_xy = spots[spot_idx]
                        alt_xy = spots[alt_idx]
                        d_cur = min((math.hypot(ex - cur_xy[0], ey - cur_xy[1]) for _, ex, ey in known_enemies), default=99.0)
                        d_alt = min((math.hypot(ex - alt_xy[0], ey - alt_xy[1]) for _, ex, ey in known_enemies), default=99.0)
                        if d_alt >= d_cur - 0.5 or harass_cnt == 1:
                            spot_idx = alt_idx
                            env.team_heavy_lob_spot_idx[self.team] = alt_idx

            # Detour to own supply (or B3/R3 if stair-capable) when at B1/B2 with 0 ammo while replenishable
            stay_restock = (st.intent == "heavy_restock_42mm") and (he.ammo < 8) and (pending_42 == 0) and can_buy_42
            need_restock = (he.ammo == 0) and (pending_42 == 0) and (spot_idx in (0, 1)) and can_buy_42
            if stay_restock or need_restock:
                d_sup = math.hypot(he.x - supply_xy[0], he.y - supply_xy[1])
                d_b3 = math.hypot(he.x - b3_spot[0], he.y - b3_spot[1])
                restock_xy = supply_xy if ((not can_climb_b3) or hp_ratio < 0.75 or d_sup < d_b3) else b3_spot
                return self._commit_interrupt(
                    st, "heavy_restock_42mm", "lob_spot_not_exchange_zone", restock_xy, t + 2.0
                )

            lob_xy = spots[spot_idx % len(spots)]
            return self._commit_interrupt(
                st, "heavy_base_lob", f"lob_spot_{spot_idx % len(spots)}", lob_xy, t + 3.0
            )

        # --- Branch B: Frontline Macro Heavy (NEVER camp B1/B2/B3 empty-handed!) ---
        has_42_ammo = (he.ammo > 0) or (pending_42 > 0)
        blind_bonus = 0.25 if enemy_dart_blind else 0.0
        credible_fortress, near_fort_cnt, own_fort_prog = self._credible_own_fortress_threat(
            env, known_enemies, lm_team
        )

        options: Dict[str, Tuple[float, str, Tuple[float, float]]] = {}

        # B0) Frontline Heavy with 0 ammo that CAN still buy 42mm -> detour to restock
        if (not has_42_ammo) and can_buy_42:
            supply_xy = self._safe_point(env, *lm_team["supply"])
            u_rs = 0.84 if not finishing_fortress else 0.30
            options["heavy_restock_42mm"] = (u_rs, "frontline_restock_42mm", supply_xy)

        # B1) Capture Enemy Fortress (ideal macro role for 600 HP Heavy, especially when 42mm exhausted!)
        own_en_outpost_pos = env.position_owner.get(f"{self.enemy_team}_outpost_pos") == self.team
        fortress_unlock_s = float(getattr(env.config, "fortress_attack_unlock_s", 180.0))
        can_bloom = enable_fortress and own_en_outpost_pos and (t >= fortress_unlock_s) and (not enemy_base_open)
        can_cap_base_pos = enable_fortress and own_en_outpost_pos and (
            env.position_owner.get(f"{self.enemy_team}_base_pos") != self.team
        )
        if (not no_deep_push) and (can_bloom or can_cap_base_pos) and (hp_ratio >= 0.28 or en_fort_prog >= 3.0):
            u_af = 0.78 + 0.22 * self.params.fortress_bias + 0.14 * self.params.push_bias + blind_bonus
            if can_bloom:
                u_af += 0.24
            if en_fort_prog >= 3.0:
                u_af += 0.30
            if not can_still_lob:
                u_af += 0.26
            reason_af = "no_42mm_fortress_capture" if not can_still_lob else ("fortress_base_bloom" if can_bloom else "capture_enemy_base_pos")
            options["attack_enemy_fortress"] = (u_af, reason_af, self._safe_point(env, *enemy_fortress_xy))

        # B2) Own Fortress Defense (STRICT Principle 1: ONLY when credible local threat exists!)
        # Enforce a >=2.2s dwell before switching a heavy into defend_fortress (fortress capture
        # takes 10s), preventing <2s A->B->A target whipsaw without delaying genuine defense.
        own_fort_xy = lm_team["fortress"]
        dist_own_fort = math.hypot(he.x - own_fort_xy[0], he.y - own_fort_xy[1])
        keep_brief_return = (
            st.intent == "defend_fortress"
            and (t - st.last_switch_t) < 2.2
            and dist_own_fort > 3.0
        )
        if (
            credible_fortress
            and (
                st.intent == "defend_fortress"
                or ((t - st.last_switch_t) >= 2.2 and (t >= st.commit_until_s or own_fort_prog > 0.0))
            )
        ) or keep_brief_return:
            u_def = 0.74 + 0.20 * self.params.fortress_bias
            if own_fort_prog > 0.0:
                u_def += 0.35
            if env.position_owner.get(f"{self.team}_base_pos") != self.team:
                u_def += 0.20
            if near_fort_cnt > 0:
                u_def += 0.15
            if (not can_still_lob) and int(getattr(env, "fortress_reserve_ammo", {}).get(self.team, 0)) >= 10:
                u_def += 0.18
            if keep_brief_return:
                u_def = max(u_def, 1.35)
            options["defend_fortress"] = (u_def, "heavy_defend_own_fortress", self._safe_point(env, *own_fort_xy))

        # B3) Break Enemy Outpost (ONLY if heavy has 42mm ammo and allowed to push forward)
        if (not no_deep_push) and has_42_ammo and bool(getattr(env.config, "enable_outpost_attack", False)) and enemy_outpost_active:
            u_out = 0.70 + 0.24 * self.params.push_bias + blind_bonus
            if enemy_base_shielded:
                u_out += 0.16
            out_cands = cands["outpost_pressure"]
            target_out = out_cands[st.candidate_idx % len(out_cands)]
            options["heavy_break_outpost"] = (u_out, "heavy_break_enemy_outpost", target_out)

        # B4) Attack Open Enemy Base (ONLY if heavy has 42mm ammo and allowed to push deep)
        if (
            (not no_deep_push)
            and has_42_ammo
            and enable_fortress
            and enemy_base_open
            and (not enemy_base_shielded)
            and enemy_base_hp > 0.0
        ):
            u_base = 0.80 + 0.22 * self.params.push_bias + blind_bonus
            base_cands = cands["attack_open_base"]
            target_base = base_cands[st.candidate_idx % len(base_cands)]
            options["attack_open_base"] = (u_base, "heavy_attack_open_base", target_base)

        # B5) Contest Central Highland / Frontline Macro (always eligible; multi-candidate rotating)
        u_front = 0.58 + 0.14 * self.params.fortress_bias
        if env.position_owner.get(f"{self.enemy_team}_outpost_pos") != self.team:
            u_front += 0.20
        if env.position_owner.get(f"{self.team}_outpost_pos") != self.team:
            u_front += 0.14
        if not can_still_lob:
            u_front += 0.22
        front_cands = cands["heavy_frontline"]
        target_front = front_cands[st.candidate_idx % len(front_cands)]
        if t < st.force_move_until_s and math.hypot(target_front[0] - he.x, target_front[1] - he.y) < 1.5:
            for k in range(1, len(front_cands)):
                cand_xy = front_cands[(st.candidate_idx + k) % len(front_cands)]
                if math.hypot(cand_xy[0] - he.x, cand_xy[1] - he.y) >= 1.5:
                    st.candidate_idx = (st.candidate_idx + k) % 12
                    target_front = cand_xy
                    break
            st.force_move_until_s = -1.0
        reason_front = "no_42mm_contest_central" if not can_still_lob else "heavy_frontline_central"
        if no_deep_push and ((self.team == "blue" and target_front[0] < 0.2) or (self.team == "red" and target_front[0] > -0.2)):
            target_front = self._safe_point(env, *lm_team["central_highland"])
        options["heavy_frontline"] = (u_front, reason_front, target_front)

        # B6) Escort / Body-Block for alive ally with ammo (especially valuable when 42mm exhausted!)
        best_ally: Optional[Any] = None
        for aid in (f"{self.team}_standard", f"{self.team}_standard_2", f"{self.team}_sentry"):
            ar = env.robots.get(aid)
            if ar is not None and ar.alive and ar.ammo > 0:
                best_ally = ar
                break
        if best_ally is not None:
            u_esc = 0.44 + 0.28 * self.params.escort_bias + (0.24 if not can_still_lob else 0.0)
            if (t - float(getattr(best_ally, "last_damaged_time_s", -1e9))) <= 3.0:
                u_esc += 0.16
            en_bx, en_by = lm_team["enemy_base"]
            dx = en_bx - best_ally.x
            dy = en_by - best_ally.y
            dn = math.hypot(dx, dy)
            if dn > 1e-3:
                tx = best_ally.x + (dx / dn) * 1.6
                ty = best_ally.y + (dy / dn) * 1.6
            else:
                tx, ty = best_ally.x, best_ally.y
            reason_esc = "no_42mm_bodyblock_ally" if not can_still_lob else "heavy_escort_ally"
            cand_esc = self._safe_point(env, tx, ty)
            own_lob_spots = _heavy_lob_spots(env.arena, self.team)
            esc_safe_half = (not no_deep_push) or (cand_esc[0] >= -0.5 if self.team == "blue" else cand_esc[0] <= 0.5)
            if esc_safe_half and (can_still_lob or all(math.hypot(cand_esc[0] - lx, cand_esc[1] - ly) > 2.4 for lx, ly in own_lob_spots)):
                options["escort_ally"] = (u_esc, reason_esc, cand_esc)

        return self._apply_hysteresis_selection(st, t, options)
