"""Port of real-vehicle `27sentry_ws` (Sim2Real-verified) 2D path-planning, speed-profile,
passage-staging, route-switch guard, and identified 4-omni body-drive response into our fast
2D RL training environment (`rmuc2027_sentry_rl`).

Direct parameter & algorithm provenance (from `/home/zwz666/27sentry_ws`):
- `config/navigation/navigation.mppi.vehicle.yaml`:
    max_accel_mps2=2.0, braking_accel_mps2=1.5, max_lateral_accel_mps2=2.0,
    reaction_time_sec=0.5, goal_tolerance_m=0.10, max_path_deviation_m=0.40,
    mppi_passage_entry_mps=1.1, mppi_passage_cruise_mps=1.45,
    path_switch_ratio=0.15, path_switch_abs_m=0.50
- `config/field/floor2_handoff.yaml`:
    mppi_passage_prepare_m=2.75, mppi_passage_cruise_mps=1.45, mppi_passage_settle_sec=0.12,
    fold_trigger_distance_m=2.5,
    omni_drive_response_sec_xy=[0.0999, 0.1937], omni_drive_delay_sec=0.0687,
    omni_drive_deadband_mps_xy=[0.015, 0.0467]
- `src/navigation/sentry_grid_planner/src/planning/speed_profile.cpp`:
    `stoppingSpeedFor`, `limitPathSpeed` (kBaseline=0.15m, kCornerRadius=0.10m, backward braking pass),
    `SpeedProfile::speedAt` (squared-velocity interpolation)
- `src/navigation/sentry_grid_planner/src/planning/route_switch.cpp`:
    `RouteSwitchMemory`, `reversesRoute`, `shouldSwitchPath`
- `src/navigation/sentry_grid_planner/include/sentry_grid_planner/velocity_response.hpp`:
    exact first-order exponential velocity response `decay = exp(-dt / tau)`
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Callable, Deque, List, Optional, Sequence, Tuple

Point2D = Tuple[float, float]
_EPS = 1e-9
_K_BASELINE_M = 0.15
_K_CORNER_RADIUS_M = 0.10


@dataclass(frozen=True)
class Sentry27NavParams:
    """Real-vehicle `27sentry_ws` navigation & chassis response parameters."""

    # Open straightaway cruise speed calibrated with `27sentry_ws` passage staging & cornering
    # (floor2 run28 open plateau ~2.4 m/s; RMUC field test Blue Base -> Red Rune ~19.5 m in ~17.5 s).
    open_max_speed_mps: float = 2.20
    max_accel_mps2: float = 2.0
    braking_accel_mps2: float = 1.5
    max_lateral_accel_mps2: float = 2.0
    reaction_time_sec: float = 0.50
    goal_tolerance_m: float = 0.10

    # Registered passage / tunnel staging (floor2_handoff.yaml & navigation.mppi.vehicle.yaml)
    passage_prepare_m: float = 2.75
    passage_entry_mps: float = 1.10
    passage_cruise_mps: float = 1.45
    passage_settle_sec: float = 0.12
    fold_trigger_distance_m: float = 2.50

    # Route-switch hysteresis & anti-reversal guard (route_switch.cpp)
    path_switch_ratio: float = 0.15
    path_switch_abs_m: float = 0.50
    route_switch_memory_sec: float = 2.0
    reverse_lookahead_m: float = 0.80  # ~2 * robot_radius_m

    # Identified 4-omni body-frame velocity response & transport delay (floor2_handoff.yaml)
    drive_response_sec_x: float = 0.0999
    drive_response_sec_y: float = 0.1937
    drive_delay_sec: float = 0.0687
    drive_deadband_mps_x: float = 0.015
    drive_deadband_mps_y: float = 0.0467


def stopping_speed_for(length_m: float, braking_accel: float = 1.5, reaction_time: float = 0.5) -> float:
    """Direct port of `sentry_grid_planner::stoppingSpeedFor` (`speed_profile.cpp:37`)."""
    if not (length_m > 0.0):
        return 0.0
    if math.isinf(length_m):
        return math.inf
    reaction = braking_accel * reaction_time
    twice_energy = 2.0 * braking_accel * length_m
    return twice_energy / (math.sqrt(reaction * reaction + twice_energy) + reaction)


def resample_path(points: Sequence[Point2D], spacing_m: float = 0.25) -> List[Point2D]:
    """Direct port of `sentry_grid_planner::resamplePath` (`speed_profile.cpp:50`)."""
    if not points:
        return []
    out: List[Point2D] = [points[0]]
    for pt in points[1:]:
        prev = out[-1]
        seg = math.hypot(pt[0] - prev[0], pt[1] - prev[1])
        if seg <= _EPS:
            continue
        pieces = max(1, int(math.ceil(seg / spacing_m - _EPS)))
        for k in range(1, pieces):
            frac = k / pieces
            out.append((prev[0] + frac * (pt[0] - prev[0]), prev[1] + frac * (pt[1] - prev[1])))
        out.append(pt)
    return out


def segment_crosses_passage(
    p0: Point2D,
    p1: Point2D,
    is_passage_fn: Callable[[float, float], bool],
    *,
    cell_step_m: float = 0.05,
) -> Tuple[bool, float]:
    """Traverse every fine grid sample along p0->p1 to detect passage crossings without skipping thin cells.

    Returns `(crossed, entry_frac)` where `entry_frac in [0, 1]` is the first crossing fraction along p0->p1.
    """
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    seg = math.hypot(dx, dy)
    if seg <= _EPS:
        hit = bool(is_passage_fn(p0[0], p0[1]))
        return hit, 0.0
    steps = max(1, int(math.ceil(seg / max(1e-3, cell_step_m))))
    for k in range(steps + 1):
        frac = k / steps
        if is_passage_fn(p0[0] + frac * dx, p0[1] + frac * dy):
            return True, frac
    return False, 1.0


@dataclass
class SpeedProfile27:
    """Direct port of `sentry_grid_planner::SpeedProfile` + `limitPathSpeed`."""

    points: List[Point2D] = field(default_factory=list)
    s: List[float] = field(default_factory=list)
    speed: List[float] = field(default_factory=list)
    passage_flags: List[bool] = field(default_factory=list)
    passage_entry_arcs: List[float] = field(default_factory=list)

    @property
    def length_m(self) -> float:
        return self.s[-1] if self.s else 0.0

    def _locate(self, arc: float) -> Tuple[int, float]:
        n = len(self.s)
        if n < 2 or arc <= self.s[0]:
            return 0, 0.0
        if arc >= self.s[-1]:
            return n - 2, 1.0
        # Binary search
        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if self.s[mid] <= arc:
                lo = mid
            else:
                hi = mid
        seg = self.s[lo + 1] - self.s[lo]
        frac = max(0.0, min(1.0, (arc - self.s[lo]) / seg)) if seg > _EPS else 0.0
        return lo, frac

    def point_at(self, arc: float) -> Point2D:
        if not self.points:
            return (0.0, 0.0)
        if len(self.points) == 1:
            return self.points[0]
        idx, frac = self._locate(arc)
        p0, p1 = self.points[idx], self.points[idx + 1]
        return (p0[0] + frac * (p1[0] - p0[0]), p0[1] + frac * (p1[1] - p0[1]))

    def speed_at(self, arc: float) -> float:
        """Squared-velocity interpolation (`speed_profile.cpp:88`)."""
        if not self.speed:
            return 0.0
        if len(self.speed) == 1:
            return self.speed[0]
        idx, frac = self._locate(arc)
        a = self.speed[idx] * self.speed[idx]
        b = self.speed[idx + 1] * self.speed[idx + 1]
        return math.sqrt(max(0.0, a + frac * (b - a)))

    def project_arc(self, x: float, y: float) -> Tuple[float, float]:
        """Return (closest_arc_s, lateral_dist_m) onto the polyline."""
        if len(self.points) < 2:
            if not self.points:
                return 0.0, 0.0
            return 0.0, math.hypot(x - self.points[0][0], y - self.points[0][1])
        best_d2 = math.inf
        best_s = 0.0
        for i in range(len(self.points) - 1):
            x0, y0 = self.points[i]
            x1, y1 = self.points[i + 1]
            dx, dy = x1 - x0, y1 - y0
            l2 = dx * dx + dy * dy
            if l2 <= _EPS:
                t = 0.0
            else:
                t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / l2))
            px, py = x0 + t * dx, y0 + t * dy
            d2 = (x - px) ** 2 + (y - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best_s = self.s[i] + t * (self.s[i + 1] - self.s[i])
        return best_s, math.sqrt(best_d2)

    def dist_to_next_passage(self, cur_arc: float) -> Optional[float]:
        """Remaining arc distance to the next passage/tunnel entry ahead along the route, or 0 if inside."""
        if not self.passage_flags:
            return None
        idx, _ = self._locate(cur_arc)
        if self.passage_flags[idx]:
            return 0.0
        for entry_s in self.passage_entry_arcs:
            if entry_s >= cur_arc - 1e-6:
                return max(0.0, entry_s - cur_arc)
        for i in range(idx + 1, len(self.passage_flags)):
            if self.passage_flags[i]:
                return max(0.0, self.s[i] - cur_arc)
        return None


def build_speed_profile_27(
    raw_points: Sequence[Point2D],
    *,
    max_speed_mps: float,
    params: Sentry27NavParams = Sentry27NavParams(),
    is_passage_fn: Optional[Callable[[float, float], bool]] = None,
    terminal_speed_mps: float = 0.0,
) -> SpeedProfile27:
    """Build exact `27sentry_ws` curvature + passage-staging + backward-braking speed profile."""
    pts = resample_path(raw_points, spacing_m=0.25)
    if not pts:
        return SpeedProfile27()
    s: List[float] = [0.0]
    for i in range(1, len(pts)):
        s.append(s[-1] + math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]))
    p_flags: List[bool] = [False] * len(pts)
    entry_arcs: List[float] = []
    if is_passage_fn is not None:
        p_flags[0] = bool(is_passage_fn(pts[0][0], pts[0][1]))
        if p_flags[0]:
            entry_arcs.append(0.0)
        for i in range(1, len(pts)):
            seg_hit, entry_frac = segment_crosses_passage(pts[i - 1], pts[i], is_passage_fn, cell_step_m=0.05)
            end_hit = bool(is_passage_fn(pts[i][0], pts[i][1]))
            p_flags[i] = bool(end_hit or seg_hit)
            if p_flags[i] and not p_flags[i - 1]:
                entry_arcs.append(s[i - 1] + entry_frac * (s[i] - s[i - 1]))
    prof = SpeedProfile27(
        points=pts,
        s=s,
        speed=[max_speed_mps] * len(pts),
        passage_flags=p_flags,
        passage_entry_arcs=entry_arcs,
    )

    # 1) Curvature-based cornering speed bound (exact port of speed_profile.cpp:154-168)
    n = len(pts)
    for i in range(1, n - 1):
        reach = min(_K_BASELINE_M, s[i] - s[0], s[-1] - s[i])
        if reach < _EPS:
            continue
        a = prof.point_at(s[i] - reach)
        b = pts[i]
        c = prof.point_at(s[i] + reach)
        ab = math.hypot(b[0] - a[0], b[1] - a[1])
        bc = math.hypot(c[0] - b[0], c[1] - b[1])
        if ab < _EPS or bc < _EPS:
            continue
        cosine = max(-1.0, min(1.0, ((b[0] - a[0]) * (c[0] - b[0]) + (b[1] - a[1]) * (c[1] - b[1])) / (ab * bc)))
        sine_half = math.sqrt(max(0.0, 0.5 * (1.0 - cosine)))
        if sine_half > 1e-6:
            radius = max(_K_CORNER_RADIUS_M, 0.25 * (ab + bc) / sine_half * 0.5 * (1.0 + cosine))
            prof.speed[i] = min(prof.speed[i], math.sqrt(params.max_lateral_accel_mps2 * radius))

    # 2) Registered passage / tunnel staging (navigation.mppi.vehicle.yaml & floor2_handoff.yaml):
    #    - Inside passage: cap at passage_cruise_mps (1.45 m/s)
    #    - Passage entry vertex (transition False -> True): cap at passage_entry_mps (1.10 m/s)
    #      so the backward braking pass automatically ramps down cleanly over the 2.75 m prepare zone!
    if any(p_flags):
        for i in range(n):
            if p_flags[i]:
                prof.speed[i] = min(prof.speed[i], params.passage_cruise_mps)
                if i > 0 and not p_flags[i - 1]:
                    prof.speed[i] = min(prof.speed[i], params.passage_entry_mps)
                    prof.speed[i - 1] = min(prof.speed[i - 1], params.passage_entry_mps)
            else:
                # Check if within prepare distance of an upcoming passage entry
                for j in range(i + 1, n):
                    ds_ahead = s[j] - s[i]
                    if ds_ahead > params.passage_prepare_m:
                        break
                    if p_flags[j]:
                        # Soft prepare-zone cap matching staged entry deceleration
                        v_prep = math.sqrt(
                            params.passage_entry_mps ** 2 + 2.0 * params.braking_accel_mps2 * ds_ahead
                        )
                        prof.speed[i] = min(prof.speed[i], v_prep)
                        break

    # 3) Backward braking pass (exact port of speed_profile.cpp:169-173)
    prof.speed[-1] = min(prof.speed[-1], terminal_speed_mps)
    for i in range(n - 1, 0, -1):
        cap = prof.speed[i]
        ds = s[i] - s[i - 1]
        prof.speed[i - 1] = min(prof.speed[i - 1], math.sqrt(cap * cap + 2.0 * params.braking_accel_mps2 * ds))

    return prof


def reverses_route(current: Sequence[Point2D], candidate: Sequence[Point2D], lookahead_m: float = 0.80) -> bool:
    """Direct port of `sentry_grid_planner::reversesRoute` (`route_switch.cpp:31`)."""
    if len(current) < 2 or len(candidate) < 2 or not (lookahead_m > 0.0):
        return False

    def _chord(path: Sequence[Point2D]) -> Point2D:
        rem = lookahead_m
        px, py = path[0]
        for i in range(1, len(path)):
            dx = path[i][0] - px
            dy = path[i][1] - py
            seg = math.hypot(dx, dy)
            if seg >= rem and seg > _EPS:
                px += dx * (rem / seg)
                py += dy * (rem / seg)
                break
            rem -= seg
            px, py = path[i]
        return (px - path[0][0], py - path[0][1])

    ax, ay = _chord(current)
    bx, by = _chord(candidate)
    return (ax * bx + ay * by) < 0.0


def path_length(path: Sequence[Point2D]) -> float:
    total = 0.0
    for i in range(1, len(path)):
        total += math.hypot(path[i][0] - path[i - 1][0], path[i][1] - path[i - 1][1])
    return total


@dataclass
class RouteSwitchMemory27:
    """Direct port of `sentry_grid_planner::RouteSwitchMemory` (`route_switch.cpp:11`)."""

    penalty_m: float = 0.50
    memory_sec: float = 2.0
    last_switch_t: Optional[float] = None

    def reset(self) -> None:
        self.last_switch_t = None

    def penalty(self, now_s: float) -> float:
        extra = 0.0
        if self.last_switch_t is not None and self.memory_sec > 0.0 and now_s >= self.last_switch_t:
            extra = math.exp(-(now_s - self.last_switch_t) / self.memory_sec)
        return self.penalty_m * (1.0 + extra)

    def should_switch(
        self,
        old_len_m: float,
        new_len_m: float,
        now_s: float,
        *,
        ratio: float = 0.15,
        abs_m: float = 0.50,
    ) -> bool:
        eff_new = new_len_m + self.penalty(now_s)
        gain = old_len_m - eff_new
        return gain >= abs_m and (old_len_m <= _EPS or gain >= ratio * old_len_m)

    def record_switch(self, now_s: float) -> None:
        self.last_switch_t = float(now_s)


@dataclass
class BodyDriveState27:
    """Direct port of `27sentry_ws` 4-omni transport delay + 1st-order velocity response (`velocity_response.hpp`)."""

    delay_queue: Deque[Tuple[float, float, float]] = field(default_factory=deque)  # (due_t, cmd_vx, cmd_vy)
    applied_cmd: Tuple[float, float] = (0.0, 0.0)
    elapsed_s: float = 0.0
    passage_settle_rem_s: float = 0.0
    was_in_passage: bool = False
    passage_committed: bool = False
    # V13: Explicit passage lock phase & 4.0s no-progress watchdog (arc-length progress only)
    passage_state: str = "none"  # "none" | "pre_lock" | "in_tunnel" | "recovery"
    passage_lock_reason: str = ""
    passage_no_progress_s: float = 0.0
    passage_progress_arc_m: float = 0.0
    passage_recovery_cooldown_s: float = 0.0
    last_route_reject_reason: str = ""

    def clear_passage_lock(self, *, state: str = "none", reason: str = "") -> None:
        self.passage_committed = False
        self.passage_state = state
        self.passage_lock_reason = reason
        self.passage_no_progress_s = 0.0
        self.passage_progress_arc_m = 0.0
        self.passage_settle_rem_s = 0.0

    def reset(self) -> None:
        self.delay_queue.clear()
        self.applied_cmd = (0.0, 0.0)
        self.elapsed_s = 0.0
        self.passage_settle_rem_s = 0.0
        self.was_in_passage = False
        self.passage_committed = False
        self.passage_state = "none"
        self.passage_lock_reason = ""
        self.passage_no_progress_s = 0.0
        self.passage_progress_arc_m = 0.0
        self.passage_recovery_cooldown_s = 0.0
        self.last_route_reject_reason = ""

    def step_velocity(
        self,
        cur_vx: float,
        cur_vy: float,
        cmd_vx: float,
        cmd_vy: float,
        dt: float,
        params: Sentry27NavParams,
        *,
        max_speed_mps: float,
    ) -> Tuple[float, float]:
        """Apply identified transport delay (68.7ms), deadband, 1st-order response tau_xy & accel/brake limits."""
        # 1) Small command deadband (floor2_handoff.yaml)
        eff_cmd_x = 0.0 if abs(cmd_vx) < params.drive_deadband_mps_x else cmd_vx
        eff_cmd_y = 0.0 if abs(cmd_vy) < params.drive_deadband_mps_y else cmd_vy

        # 2) Pure transport delay FIFO (omni_drive_delay_sec = 0.0687s, midpoint sampling like omni_drive.cpp:69-79)
        if params.drive_delay_sec > 0.0:
            last_x, last_y = (
                (self.delay_queue[-1][1], self.delay_queue[-1][2]) if self.delay_queue else self.applied_cmd
            )
            if eff_cmd_x != last_x or eff_cmd_y != last_y:
                self.delay_queue.append((self.elapsed_s + params.drive_delay_sec, eff_cmd_x, eff_cmd_y))
            while self.delay_queue and self.delay_queue[0][0] <= self.elapsed_s + 0.5 * dt:
                _, ax_q, ay_q = self.delay_queue.popleft()
                self.applied_cmd = (ax_q, ay_q)
            self.elapsed_s += dt
            tgt_vx, tgt_vy = self.applied_cmd
        else:
            tgt_vx, tgt_vy = eff_cmd_x, eff_cmd_y

        # 3) Exact first-order exponential velocity response (`velocity_response.hpp:20-22`)
        #    Using directional average tau (~0.10-0.19s) mapped cleanly to 2D world axes.
        tau_x = max(1e-4, params.drive_response_sec_x)
        tau_y = max(1e-4, params.drive_response_sec_y)
        decay_x = math.exp(-dt / tau_x)
        decay_y = math.exp(-dt / tau_y)
        resp_vx = decay_x * cur_vx + (1.0 - decay_x) * tgt_vx
        resp_vy = decay_y * cur_vy + (1.0 - decay_y) * tgt_vy

        # 4) Physical chassis accel / braking vector clamp (2.0 accel, 1.5 brake)
        dvx = resp_vx - cur_vx
        dvy = resp_vy - cur_vy
        dv_norm = math.hypot(dvx, dvy)
        cur_spd = math.hypot(cur_vx, cur_vy)
        tgt_spd = math.hypot(tgt_vx, tgt_vy)
        is_braking = (tgt_vx * cur_vx + tgt_vy * cur_vy < 0.0) or (tgt_spd < cur_spd - 1e-3)
        a_eff = params.braking_accel_mps2 if is_braking else params.max_accel_mps2
        max_dv = a_eff * dt
        if dv_norm > max_dv and dv_norm > _EPS:
            vx_new = cur_vx + dvx * (max_dv / dv_norm)
            vy_new = cur_vy + dvy * (max_dv / dv_norm)
        else:
            vx_new, vy_new = resp_vx, resp_vy

        # 5) Speed cap preserving natural braking glide
        new_spd = math.hypot(vx_new, vy_new)
        allow_spd = max(max_speed_mps, cur_spd - params.braking_accel_mps2 * dt)
        if new_spd > allow_spd and new_spd > _EPS:
            vx_new *= allow_spd / new_spd
            vy_new *= allow_spd / new_spd
        return vx_new, vy_new
