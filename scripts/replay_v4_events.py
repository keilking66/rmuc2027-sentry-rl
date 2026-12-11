#!/usr/bin/env python3
"""Observe a complete frozen V4 episode without changing simulation semantics.

The reference run uses env.step without hooks. The recorded run only observes
line events in the official physics/lifecycle functions. HP writes and actual
RNG shot attempts are located with AST, never reproduced as simulated hits.
Renderer reads saved data and never drives the simulation. See README.md and
verification.json in the output for the exact verification boundary.
"""
from __future__ import annotations

import os
import sys

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
sys.dont_write_bytecode = True

import argparse
import ast
import bisect
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from enum import Enum
import gzip
import hashlib
import inspect
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
import rmuc2027_sim.env as official_env
from rmuc2027_sim.env import MatchConfig, RMUC2027SentryEnv, TacticalAction
from rmuc2027_sim.map_25d import ArenaMap25D, TUNNEL_BOUNDS
from rmuc2027_sim.opponents import make_opponent

POLICY_SHA256 = "a5391682b4a4fff2a47a88ce586350188a0709a6c2389004037ebbd37acc7ad8"
POLICY = ROOT / "outputs/v4_final_export/sentry_policy_2027_v4.ts.pt"
DEFAULT_OUT = ROOT / "outputs/v4_hit_curve_eval_20261211/replay"
THREAD_ENV = {k: os.environ[k] for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}
ACTION_ZH = ["争夺中央增益", "护送采矿路线", "骚扰敌方重装", "守狗洞口", "支援队友",
             "返回补给", "防守前哨", "防守基地", "切换攻击姿态", "切换防御姿态", "切换移动姿态"]
REASON_ZH = {"tunnel": "狗洞禁火（含进出步）", "terrain_step": "越阶物理步禁火",
             "dead": "已出局", "heavy_not_combat": "重装尚未进入战斗", "cooldown": "武器冷却间隔",
             "no_ammo": "弹药耗尽", "heat_limit": "热量达到发射上限", "cover_blocked": "射程内射线被掩体挡住",
             "target_lock_failed": "目标锁定尝试失败，等待重试",
             "no_target_in_range": "射程内无存活目标", "fired_hit": "已发射：真实命中", "fired_miss": "已发射：未命中"}
CAUSE_ZH = {"hit": "命中", "overheat": "过热扣血", "supply_heal": "补给回血", "heavy_upgrade": "重装升级加血"}
RID_LABEL = {"blue_sentry": "B-S 蓝哨兵", "blue_hero_engineer": "B-H 蓝重装", "blue_standard": "B-I 蓝步兵",
             "red_sentry": "R-S 红哨兵", "red_hero_engineer": "R-H 红重装", "red_standard": "R-I 红步兵"}
SHORT = {k: v.split()[0] for k, v in RID_LABEL.items()}


def clean(value):
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return clean(asdict(value))
    if isinstance(value, np.random.Generator):
        return clean(value.bit_generator.state)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(clean(k)): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(v) for v in value]
    if isinstance(value, set):
        return sorted(clean(v) for v in value)
    return value


def packed(value):
    return json.dumps(clean(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def source_hashes():
    paths = sorted((ROOT / "src").rglob("*.py"))
    paths += [ROOT / "scripts" / n for n in ("eval_v4_final.py", "eval_v4_terrain.py")]
    paths += [POLICY, ROOT / "assets/rmuc2027/arena_25d_v1.npz", Path(__file__)]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def state_digest(env, obs, action, reward, terminated, truncated, info):
    # All mutable environment fields, all RobotState fields, robot RNG streams,
    # observation-noise RNG, navigation paths, residual clock and observation.
    fields = {k: v for k, v in vars(env).items() if k not in ("arena", "opponent_policy")}
    planning_caches = {"astar": official_env._ASTAR_CACHE.get(id(env.arena), {}),
                       "sentry_paths": getattr(env.arena, "_sentry_path_cache", {})}
    state = {"env": fields, "planning_caches": planning_caches, "obs": obs, "action": action, "reward": reward,
             "terminated": terminated, "truncated": truncated, "info": info}
    return hashlib.sha256(packed(state)).hexdigest()


def outcome(env):
    b, r = env.robots["blue_sentry"], env.robots["red_sentry"]
    if b.alive != r.alive:
        winner, reason = ("blue" if b.alive else "red"), "sentry_survival"
    elif env.red_base_hp <= 0 < env.blue_base_hp:
        winner, reason = "blue", "base_destroyed"
    elif env.blue_base_hp <= 0 < env.red_base_hp:
        winner, reason = "red", "base_destroyed"
    else:
        bs, rs = env.blue_control_score + env.blue_mining_score, env.red_control_score + env.red_mining_score
        winner, reason = ("blue" if bs > rs else "red" if rs > bs else "draw"), "control_plus_mining"
    return {"winner": winner, "criterion": reason, "match_time_s": env.match_time_s,
            "sentry_hp": {t: env.robots[t + "_sentry"].hp for t in ("blue", "red")},
            "sentry_alive": {t: env.robots[t + "_sentry"].alive for t in ("blue", "red")},
            "control": {"blue": env.blue_control_score, "red": env.red_control_score},
            "mining": {"blue": env.blue_mining_score, "red": env.red_mining_score},
            "base_hp": {"blue": env.blue_base_hp, "red": env.red_base_hp},
            "outpost_hp": {"blue": env.blue_outpost_hp, "red": env.red_outpost_hp}}


def dense_ray(arena, p0, p1, spacing=0.001):
    """Independent uniform 1 mm samples, including endpoints; no official LOS call."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    length = float(np.linalg.norm(p1 - p0))
    n = max(1, math.ceil(length / spacing))
    ts = np.linspace(0, 1, n + 1)
    points = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
    cc = np.floor((points[:, 0] - arena.x_min) / arena.resolution_m).astype(np.intp)
    rr = np.floor((points[:, 1] - arena.y_min) / arena.resolution_m).astype(np.intp)
    valid = (cc >= 0) & (cc < arena.cols) & (rr >= 0) & (rr < arena.rows)
    if not np.all(valid):
        return {"clear": False, "samples": n + 1, "out_of_bounds": True}
    clearance = points[:, 2] - arena.height_m[rr, cc]
    blocked = np.flatnonzero(clearance <= 0)
    result = {"clear": not bool(len(blocked)), "samples": n + 1,
              "max_sample_spacing_m": length / n, "minimum_clearance_m": float(clearance.min())}
    if len(blocked):
        i = int(blocked[0])
        result["first_blocker_xyz"] = points[i].tolist()
        result["blocker_height_m"] = float(arena.height_m[rr[i], cc[i]])
    return result


class Observer:
    """Read-only CPython line observer limited to two official code objects."""
    def __init__(self, env, out):
        self.env, self.out = env, out
        self.events, self.shots, self.frames = [], [], []
        self.pending = {}
        self.codes = {RMUC2027SentryEnv._physics_substep.__code__, RMUC2027SentryEnv._update_heavy_robot_lifecycle.__code__}
        self.physics = RMUC2027SentryEnv._physics_substep.__code__
        self.hp_lines, self.shot_line, self.continue_lines = {}, None, {}
        source = inspect.getsourcefile(RMUC2027SentryEnv)
        self.source_file = str(Path(source).relative_to(ROOT))
        tree = ast.parse(Path(source).read_text())
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or fn.name not in ("_physics_substep", "_update_heavy_robot_lifecycle"):
                continue
            for node in ast.walk(fn):
                if isinstance(node, (ast.Assign, ast.AugAssign)):
                    target = node.targets[0] if isinstance(node, ast.Assign) else node.target
                    if isinstance(target, ast.Attribute) and target.attr == "hp":
                        var = target.value.id
                        if var == "target":
                            cause = "hit"
                        elif var == "he":
                            cause = "heavy_upgrade"
                        elif "15.0" in ast.unparse(node):
                            cause = "overheat"
                        else:
                            cause = "supply_heal"
                        self.hp_lines[node.lineno] = (var, cause, ast.unparse(node))
                if fn.name == "_physics_substep" and isinstance(node, ast.If) and "rng.random()" in ast.unparse(node.test):
                    self.shot_line = node.lineno
            if fn.name == "_physics_substep":
                combat = next(n for n in fn.body if isinstance(n, ast.For) and any(
                    isinstance(a, ast.Assign) and isinstance(a.targets[0], ast.Name) and a.targets[0].id == "shooter"
                    for a in n.body))
                for branch in combat.body:
                    if isinstance(branch, ast.If):
                        for cont in branch.body:
                            if isinstance(cont, ast.Continue):
                                self.continue_lines[cont.lineno] = ast.unparse(branch.test)
        if len(self.hp_lines) != 7 or self.shot_line is None or len(self.continue_lines) != 5:
            raise RuntimeError(f"Official source shape changed; refuse guessed hooks: {self.hp_lines}, {self.continue_lines}")
        self.step = 0
        self.fire_states, self.active_shot = {}, None
        self.initial_hp = {rid: r.hp for rid, r in env.robots.items()}
        self.hp_ledger = dict(self.initial_hp)
        self.hp_mismatches = []
        self.previous_pos = {rid: [r.x, r.y, r.z] for rid, r in env.robots.items()}
        self.capture_frame()

    def trace(self, frame, event, arg):
        if event == "call":
            if frame.f_code not in self.codes or frame.f_locals.get("self") is not self.env:
                return None
            if frame.f_code is self.physics:
                self.step += 1
                self.fire_states, self.active_shot = {}, None
            return self.trace
        if frame.f_code not in self.codes:
            return None
        self.flush_pending(frame)
        if event == "line":
            line, loc = frame.f_lineno, frame.f_locals
            if line in self.hp_lines:
                var, cause, source = self.hp_lines[line]
                robot = loc[var]
                extra = {"source_line": line, "source_assignment": source}
                if cause == "hit":
                    shooter = loc["shooter"]
                    extra.update({"shooter": shooter.robot_id, "raw_damage": shooter.damage_per_shot,
                                  "modified_damage": float(loc["dmg"]), "hit_probability": float(loc["hit_prob"]),
                                  "shooter_xyz": [shooter.x, shooter.y, shooter.z],
                                  "target_xyz": [robot.x, robot.y, robot.z],
                                  "sensor_height_m": self.env.config.sensor_height_m,
                                  "shooter_fire_block_reason": shooter.fire_block_reason,
                                  "shooter_alive": shooter.alive, "target_alive_before": robot.alive,
                                  "shot_id": self.active_shot["shot_id"]})
                elif cause == "heavy_upgrade":
                    extra["expected_addition"] = float(loc.get("new_max", 600.0) - robot.max_hp)
                elif cause == "supply_heal":
                    extra["expected_addition"] = float(loc["heal_amt"] if "heal_amt" in source else
                                                       min(robot.max_hp - robot.hp, loc["heal_rate"] * loc["dt"]))
                self.pending[id(frame)] = (robot, cause, robot.hp, extra)
            if frame.f_code is self.physics:
                if line == self.shot_line:
                    shooter, target = loc["shooter"], loc["target"]
                    sh = self.env.config.sensor_height_m
                    self.active_shot = {
                        "shot_id": len(self.shots), "step": self.step, "time_s": self.env.match_time_s,
                        "shooter": shooter.robot_id, "target": target.robot_id, "hit": False,
                        "locked_target_id": shooter.locked_target_id,
                        "hit_probability": float(loc["hit_prob"]), "distance_m": float(loc["dist"]),
                        "shooter_xyz": [shooter.x, shooter.y, shooter.z], "target_xyz": [target.x, target.y, target.z],
                        "ray_start": [shooter.x, shooter.y, shooter.z + sh],
                        "ray_end": [target.x, target.y, target.z + sh],
                        "fire_block_reason": shooter.fire_block_reason, "alive": shooter.alive,
                        "role": shooter.role, "phase": shooter.phase.value,
                        "heat_after_shot": shooter.heat, "max_heat": shooter.max_heat,
                        "ammo_after_shot": shooter.ammo, "source_line": line,
                    }
                    self.shots.append(self.active_shot)
                    self.fire_states[shooter.robot_id] = {"reason": "fired_miss", "shot_id": self.active_shot["shot_id"]}
                elif line in self.continue_lines:
                    s = loc["shooter"]
                    condition = self.continue_lines[line]
                    if "not shooter.alive" in condition:
                        reason = "dead" if not s.alive else s.fire_block_reason
                    elif "shooter.phase" in condition:
                        reason = "heavy_not_combat"
                    elif "shooter.fire_cooldown_s" in condition:
                        reason = "cooldown" if s.fire_cooldown_s > 0 else "no_ammo"
                    elif "shooter.heat" in condition:
                        reason = "heat_limit"
                    elif "target is None" in condition:
                        enemies = [r for r in self.env.robots.values() if r.alive and r.team != s.team
                                   and math.hypot(r.x - s.x, r.y - s.y) <= self.env._combat_range(s)]
                        if not enemies:
                            reason = "no_target_in_range"
                        elif s.role == "sentry" and any(self.env._has_robot_los(s, r) for r in enemies):
                            reason = "target_lock_failed"
                        else:
                            reason = "cover_blocked"
                    else:
                        raise RuntimeError(condition)
                    self.fire_states[s.robot_id] = {"reason": reason, "source_line": line}
        elif event == "return" and frame.f_code is self.physics:
            self.capture_frame()
        return self.trace

    def flush_pending(self, frame):
        pending = self.pending.pop(id(frame), None)
        if pending is None:
            return
        robot, cause, before, extra = pending
        after = robot.hp
        if before == after:
            return
        event = {"event_id": len(self.events), "kind": cause, "step": self.step,
                 "time_s": self.env.match_time_s, "target": robot.robot_id,
                 "hp_before": before, "hp_after": after, "hp_delta": after - before,
                 "actual_damage": max(0.0, before - after), "healing": max(0.0, after - before), **extra}
        if abs(self.hp_ledger[robot.robot_id] - before) > 1e-9:
            self.hp_mismatches.append({"event_id": len(self.events), "expected_before": self.hp_ledger[robot.robot_id], "actual": before})
        self.hp_ledger[robot.robot_id] = after
        if cause == "hit":
            self.active_shot["hit"] = True
            self.active_shot["event_id"] = event["event_id"]
            self.fire_states[extra["shooter"]]["reason"] = "fired_hit"
        self.events.append(event)

    def capture_frame(self):
        env = self.env
        robots = {}
        for rid in env._robot_order:
            r = env.robots[rid]
            # Full RobotState retains intended path, tactical goal and timers.
            robot = clean(asdict(r))
            robot["previous_xyz"] = self.previous_pos[rid]
            robot["fire_state"] = self.fire_states.get(rid, {"reason": "initial"})
            robots[rid] = robot
            self.previous_pos[rid] = [r.x, r.y, r.z]
            if abs(self.hp_ledger[rid] - r.hp) > 1e-9:
                self.hp_mismatches.append({"step": self.step, "robot": rid, "ledger_hp": self.hp_ledger[rid], "actual_hp": r.hp})
        self.frames.append({"step": self.step, "time_s": env.match_time_s, "robots": robots,
                            "actions": {"blue": env._last_ego_action, "red": env._last_opp_action},
                            "nav_actions": dict(env._last_nav_action),
                            "control": {"blue": env.blue_control_score, "red": env.red_control_score},
                            "mining": {"blue": env.blue_mining_score, "red": env.red_mining_score},
                            "central_buff_owner": env.central_buff_owner,
                            "event_end": len(self.events), "shot_end": len(self.shots)})


def cache_snapshot(arena):
    """Report only caches in this replay process; normalized across arena IDs."""
    astar = official_env._ASTAR_CACHE.get(id(arena), {})
    return {"global_astar_arenas": len(official_env._ASTAR_CACHE),
            "global_landmark_arenas": len(official_env._LANDMARK_CACHE),
            "current_arena_astar_entries": len(astar),
            "current_arena_astar_sha256": hashlib.sha256(packed(astar)).hexdigest(),
            "per_arena_cache_sizes": {k: len(v) for k, v in vars(arena).items()
                                      if k.startswith("_") and isinstance(v, dict)}}


def fresh_arena():
    # Initialization only, in this single-process replay. Never clear caches
    # between steps or touch the parallel evaluator's independent processes.
    official_env._ASTAR_CACHE.clear()
    official_env._LANDMARK_CACHE.clear()
    arena = ArenaMap25D.load(official_env.DEFAULT_ARENA_NPZ)
    snapshot = cache_snapshot(arena)
    if snapshot["global_astar_arenas"] or snapshot["global_landmark_arenas"] or snapshot["per_arena_cache_sizes"]:
        raise RuntimeError("Fresh arena unexpectedly has a populated cache")
    return arena


def clear_navigation_caches(arena):
    # Each constructor performs an implicit reset; clear before that as well as
    # before our explicit reset, matching the isolated evaluator's cache scope.
    official_env._ASTAR_CACHE.pop(id(arena), None)
    arena.__dict__.pop("_sentry_path_cache", None)


def run_episode(arena, model, seed, out, traced):
    clear_navigation_caches(arena)
    cache_before_constructor = cache_snapshot(arena)
    cfg = MatchConfig(domain_randomization=True, obs_noise_std=0.015)
    env = RMUC2027SentryEnv(arena=arena, config=cfg, opponent_policy=make_opponent("kite"), seed=seed)
    clear_navigation_caches(arena)
    cache_before_explicit_reset = cache_snapshot(arena)
    obs, info = env.reset(seed=seed)
    observer = Observer(env, out) if traced else None
    hashes = [{"decision": -1, "time_s": 0.0, "sha256": state_digest(env, obs, None, 0.0, False, False, info)}]
    initial = {"hp": {rid: r.hp for rid, r in env.robots.items()}, "config": asdict(cfg),
               "red_sentry_can_cross_steps": env.red_sentry_can_cross_steps,
               "hit_probability_multiplier": env._episode_hit_prob_mult,
               "assembly_speed_multiplier": env._episode_assembly_speed_mult,
               "cache_before_constructor": cache_before_constructor,
               "cache_before_explicit_reset": cache_before_explicit_reset,
               "cache_after_reset": cache_snapshot(arena)}
    start = time.monotonic()
    old_trace = sys.gettrace()
    if old_trace is not None:
        raise RuntimeError("An existing tracer is active; refuse to replace it")
    if traced:
        sys.settrace(observer.trace)
    total_reward, count, previous_report = 0.0, 0, 0.0
    try:
        while not env.done:
            with torch.inference_mode():
                logits = model(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
                action = int(torch.argmax(logits, dim=-1).item())
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            hashes.append({"decision": count, "time_s": env.match_time_s, "action": action,
                           "sha256": state_digest(env, obs, action, reward, terminated, truncated, info)})
            count += 1
            if time.monotonic() - previous_report > 20.0:
                print(f"{'recorded' if traced else 'reference'}: t={env.match_time_s:.2f}s decisions={count}", flush=True)
                previous_report = time.monotonic()
    finally:
        if traced:
            sys.settrace(old_trace)
    result = {**outcome(env), "terminated": bool(terminated), "truncated": bool(truncated),
              "decision_steps": count, "return": total_reward,
              "final_robots": {rid: clean(asdict(r)) for rid, r in env.robots.items()},
              "restricted_zone_violations": env.restricted_zone_violations}
    return {"boundary_hashes": hashes, "result": result, "initial": initial,
            "cache_at_completion": cache_snapshot(arena), "landmarks": clean(env.landmarks),
            "wall_seconds": time.monotonic() - start}, observer


def verify_data(arena, reference, recorded, observer):
    diffs = [i for i, (a, b) in enumerate(zip(reference["boundary_hashes"], recorded["boundary_hashes"])) if a != b]
    same_lengths = len(reference["boundary_hashes"]) == len(recorded["boundary_hashes"])
    same_initial = reference["initial"] == recorded["initial"]
    same_caches_final = reference["cache_at_completion"] == recorded["cache_at_completion"]
    parity = same_lengths and not diffs and same_initial and same_caches_final and reference["result"] == recorded["result"]
    ray_failures, damage_errors, forbidden_shots = [], [], []
    hit_count, sample_count, min_clearance = 0, 0, float("inf")
    for e in observer.events:
        if e["kind"] == "hit":
            hit_count += 1
            shot = observer.shots[e["shot_id"]]
            ray = dense_ray(arena, shot["ray_start"], shot["ray_end"])
            e["independent_dense_ray"] = ray
            sample_count += ray["samples"]
            min_clearance = min(min_clearance, ray.get("minimum_clearance_m", -1))
            if not ray["clear"]:
                ray_failures.append(e["event_id"])
            expected = min(e["hp_before"], e["modified_damage"])
        elif e["kind"] == "overheat":
            expected = min(e["hp_before"], 15 * recorded["initial"]["config"]["physics_dt"])
        else:
            expected = e["expected_addition"]
        actual = e["actual_damage"] if e["kind"] in ("hit", "overheat") else e["healing"]
        if abs(actual - expected) > 1e-8:
            damage_errors.append({"event_id": e["event_id"], "expected": expected, "actual": actual})
    cfg = recorded["initial"]["config"]
    for shot in observer.shots:
        shot_range = (cfg.get("sentry_target_range_m", cfg["engagement_range_m"])
                      if shot["role"] == "sentry" else cfg["engagement_range_m"])
        unlocked_shot = (shot["role"] == "sentry" and "sentry_lock_probability" in cfg
                         and shot.get("locked_target_id") != shot["target"])
        if (shot["fire_block_reason"] is not None or not shot["alive"] or
            (shot["role"] == "hero_engineer" and shot["phase"] != "combat") or
            shot["distance_m"] > shot_range + 1e-9 or unlocked_shot):
            forbidden_shots.append(shot["shot_id"])
    # Check all saved per-physics-step HP snapshots against the ordered ledger.
    ledger = dict(observer.initial_hp)
    ptr, frame_hp_errors = 0, []
    reason_counts = Counter()
    movement = Counter()
    block_rule_errors = []
    for frame in observer.frames:
        while ptr < frame["event_end"]:
            e = observer.events[ptr]
            if abs(ledger[e["target"]] - e["hp_before"]) > 1e-9:
                frame_hp_errors.append({"step": frame["step"], "event_id": ptr, "type": "discontinuity"})
            ledger[e["target"]] = e["hp_after"]
            ptr += 1
        for rid, r in frame["robots"].items():
            if abs(ledger[rid] - r["hp"]) > 1e-9:
                frame_hp_errors.append({"step": frame["step"], "robot": rid})
            if not frame["step"]:
                continue
            reason_counts[r["fire_state"]["reason"]] += 1
            x0, y0, z0 = r["previous_xyz"]
            moved = bool(r["vx"] or r["vy"])
            in_tunnel = (r["y"] >= 6.20 or r["y"] <= -3.00) and arena.is_in_tunnel(r["x"], r["y"])
            leaving = moved and (y0 >= 6.20 or y0 <= -3.00) and arena.is_in_tunnel(x0, y0)
            if r["alive"] and (in_tunnel or leaving):
                movement["tunnel_robot_steps"] += 1
                if r["fire_block_reason"] != "tunnel":
                    block_rule_errors.append({"step": frame["step"], "robot": rid, "expected": "tunnel"})
            if moved and abs(r["z"] - z0) > 1e-7:
                movement["height_changing_robot_steps"] += 1
                ordinary = arena.can_move((x0, y0), (r["x"], r["y"]), max_step_m=0.06)
                if ordinary:
                    movement["continuous_ramp_robot_steps"] += 1
                if abs(r["z"] - z0) > 0.06 and not ordinary:
                    movement["terrain_crossing_robot_steps"] += 1
                    if not (in_tunnel or leaving) and r["fire_block_reason"] != "terrain_step":
                        block_rule_errors.append({"step": frame["step"], "robot": rid, "expected": "terrain_step"})
    first_hit = next((e for e in observer.events if e["kind"] == "hit"), None)
    by_kind = Counter(e["kind"] for e in observer.events)
    hp_totals = {}
    for rid in observer.initial_hp:
        hp_totals[rid] = {"initial_hp": observer.initial_hp[rid], "final_hp": ledger[rid],
                          **{kind: sum(e["hp_delta"] for e in observer.events if e["target"] == rid and e["kind"] == kind)
                             for kind in CAUSE_ZH}}
    return {
        "simulation_passed": bool(parity and not ray_failures and not damage_errors and not forbidden_shots
                                  and not observer.hp_mismatches and not frame_hp_errors and not block_rule_errors),
        "instrumentation_equivalence": {"passed": parity, "reference_has_trace_or_monkeypatch": False,
            "boundary_count": len(reference["boundary_hashes"]), "mismatching_boundaries": diffs,
            "equal_boundary_count": same_lengths, "identical_initial_conditions": same_initial,
            "identical_final_cache_fingerprints": same_caches_final,
            "cache_initialization": "Before each episode, clear this process's module ASTAR/LANDMARK caches and load a separate official ArenaMap25D. Also remove ASTAR[id(arena)] and arena._sentry_path_cache before constructor reset and explicit reset. Never clear caches during an episode.",
            "identical_result": reference["result"] == recorded["result"],
            "scope": "Every decision boundary: every mutable env/RobotState field, RNG states, paths, observation, action, reward, info, terminal flags. Reference uses original env.step without hooks. Per-physics snapshots are recorded in the observed run only.",
            "physics_functions_modified": False},
        "hp_audit": {"passed": not (damage_errors or observer.hp_mismatches or frame_hp_errors),
            "hp_events": len(observer.events), "by_kind": dict(by_kind), "robot_totals": hp_totals,
            "mutation_errors": observer.hp_mismatches, "event_formula_errors": damage_errors,
            "frame_hp_errors": frame_hp_errors, "snapshots_checked": len(observer.frames)},
        "hit_ray_audit": {"passed": not ray_failures, "hits_checked": hit_count,
            "algorithm": "Independent uniform sampling in world coordinates, endpoints included; reads frozen height grid directly, never calls official LOS.",
            "max_spacing_m": 0.001, "total_samples": sample_count,
            "minimum_clearance_m": min_clearance if hit_count else None, "failed_event_ids": ray_failures,
            "limitation": "Dense sampling is a numerical audit, not an exact geometric proof of arbitrarily short corner intersections."},
        "fire_rule_audit": {"passed": not forbidden_shots and not block_rule_errors,
            "shots": len(observer.shots), "forbidden_shot_ids": forbidden_shots,
            "official_branch_reason_robot_steps": dict(reason_counts), "movement_coverage": dict(movement),
            "block_rule_errors": block_rule_errors},
        "first_hit_time_s": first_hit["time_s"] if first_hit else None,
        "result": recorded["result"], "visual_review": {"status": "pending"},
    }


class Renderer:
    W, H = 1920, 1080
    MX, MY, MW, MH = 36, 166, 1288, 690
    BLUE, RED = (36, 116, 217), (215, 65, 75)
    TEXT, MUTED = (30, 43, 59), (88, 105, 123)

    def __init__(self, arena, observer, recorded, speed, fps):
        self.arena, self.data, self.recorded = arena, observer, recorded
        self.speed, self.fps = speed, fps
        self.font_path = next((p for p in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
                                         "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
                                         "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf") if Path(p).exists()), None)
        if self.font_path is None:
            raise RuntimeError("No usable font; pass/install a local font before rendering")
        self.fonts = {s: ImageFont.truetype(self.font_path, s) for s in (14, 16, 18, 19, 20, 21, 22, 23, 24, 27, 30, 38)}
        self.event_times = [e["time_s"] for e in observer.events]
        self.hit_events = [e for e in observer.events if e["kind"] == "hit"]
        self.hit_times = [e["time_s"] for e in self.hit_events]
        self.static = self.make_static()
        self.block_cache = {}

    def xy(self, x, y):
        a = self.arena
        return (self.MX + (x - a.x_min) / (a.x_max - a.x_min) * self.MW,
                self.MY + (a.y_max - y) / (a.y_max - a.y_min) * self.MH)

    def text(self, d, xy, text, size=20, color=None):
        d.text(tuple(map(int, xy)), str(text), font=self.fonts[size], fill=color or self.TEXT)

    def dashed(self, d, p0, p1, fill, width=2, dash=9):
        dist = math.dist(p0, p1)
        if dist < 0.1:
            return
        for start in np.arange(0, dist, dash * 2):
            t0, t1 = start / dist, min(1, (start + dash) / dist)
            d.line((p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0,
                    p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1), fill=fill, width=width)

    def make_static(self):
        im = Image.new("RGB", (self.W, self.H), (244, 247, 251))
        d = ImageDraw.Draw(im)
        a = self.arena
        z = np.clip(a.height_m, 0, 0.8) / .8
        low, high = np.array([228, 238, 234]), np.array([125, 169, 93])
        rgb = low[None, None, :] * (1 - z[:, :, None]) + high[None, None, :] * z[:, :, None]
        margin = a.nav_blocked & ~a.occupancy_raw
        rgb[margin] = rgb[margin] * .78 + np.array([175, 182, 192]) * .22
        # Actual bullet-blocking objects keep their full height in arena_snapshot.npz.
        rgb[a.occupancy_raw] = [45, 57, 73]
        contours = np.zeros(z.shape, bool)
        level = np.floor(a.height_m / .10)
        contours[1:, :] |= (level[1:, :] != level[:-1, :])
        contours[:, 1:] |= (level[:, 1:] != level[:, :-1])
        contours &= ~a.occupancy_raw & ~a.nav_blocked
        rgb[contours] = rgb[contours] * .82
        tile = Image.fromarray(np.flipud(rgb.astype(np.uint8))).resize((self.MW, self.MH), Image.Resampling.NEAREST)
        im.paste(tile, (self.MX, self.MY))
        for x in range(-12, 15, 2):
            px, _ = self.xy(x, 0)
            d.line((px, self.MY, px, self.MY + self.MH), fill=(214, 225, 225), width=1)
            self.text(d, (px - 14, self.MY + self.MH + 3), str(x), 16, self.MUTED)
        for y in range(-4, 10, 2):
            _, py = self.xy(0, y)
            d.line((self.MX, py, self.MX + self.MW, py), fill=(214, 225, 225), width=1)
            self.text(d, (3, py - 10), str(y), 16, self.MUTED)
        d.rectangle((self.MX, self.MY, self.MX + self.MW, self.MY + self.MH), outline=(145, 162, 173), width=2)
        for i, (xmin, xmax, ymin, ymax) in enumerate(TUNNEL_BOUNDS, 1):
            p0, p1 = self.xy(xmin, ymax), self.xy(xmax, ymin)
            for q0, q1 in ((p0, (p1[0], p0[1])), ((p1[0], p0[1]), p1),
                           (p1, (p0[0], p1[1])), ((p0[0], p1[1]), p0)):
                self.dashed(d, q0, q1, (151, 65, 179), 3, 5)
            self.text(d, (p0[0] - 3, p0[1] - 23), f"T{i}", 18, (118, 39, 144))
        # Source semantic landmarks are display-only; never alter targets.
        marks = [("central_highland", "blue", "中央", (0, -17)),
                 ("supply", "blue", "蓝补给", (-20, 14)), ("supply", "red", "红补给", (-20, 14))]
        for name, team, label, off in marks:
            point = self.recorded.get("landmarks", {}).get(name, {}).get(team)
            if point:
                px, py = self.xy(*point)
                d.ellipse((px - 5, py - 5, px + 5, py + 5), outline=(91, 113, 121), width=2)
                self.text(d, (px + off[0], py + off[1]), label, 16, self.MUTED)
        self.text(d, (36, 15), "冻结 V4 · Independent replay", 30)
        self.text(d, (36, 61), "seed 221004  |  蓝：冻结 V4 TorchScript  vs  红：kite  |  域随机化 ON  |  观测噪声 0.015", 21, self.MUTED)
        self.text(d, (36, 132), "深色：实体掩体/挡板    灰边：车身留距    绿深：高地/坡道    紫框 T1–T6：狗洞精确范围", 19)
        self.text(d, (36, 888), "实线彩色箭头 = 已记录的真实命中（标出事件时刻）   橙色虚线 = 被遮挡候选视线，未发射", 20)
        self.text(d, (36, 1027), "25 Hz 逐物理步留档 · 原始事件不插值 · 不改仿真规则 · 本片仅为仿真验证", 19, self.MUTED)
        self.text(d, (1120, 1027), "地面高度  0.0", 18, self.MUTED)
        for i in range(140):
            v = i / 139
            c = tuple((low * (1 - v) + high * v).astype(int))
            d.line((1265 + i, 1038, 1265 + i, 1051), fill=c)
        self.text(d, (1415, 1027), "0.8+ m", 18, self.MUTED)
        return im

    def draw(self, frame_index, final=False):
        f = self.data.frames[frame_index]
        t = f["time_s"]
        im = self.static.copy()
        d = ImageDraw.Draw(im)
        self.text(d, (36, 97), f"比赛 {t:07.2f} / 420.00 s", 24)
        self.text(d, (400, 99), f"{self.speed:g}× 播放   |   物理步 {f['step']}", 22, self.MUTED)
        self.text(d, (865, 99), f"控图 蓝 {f['control']['blue']:.1f} / 红 {f['control']['red']:.1f}", 22)
        # Recent, actually traversed paths; planned path is a different dashed line.
        start = max(0, frame_index - 200)
        for team, color in (("blue", self.BLUE), ("red", self.RED)):
            rid = team + "_sentry"
            points = [self.xy(q["robots"][rid]["x"], q["robots"][rid]["y"]) for q in self.data.frames[start:frame_index + 1:3]]
            if len(points) > 1:
                d.line(points, fill=tuple(int(.60 * c + .40 * 245) for c in color), width=3)
            r = f["robots"][rid]
            waypoints = [[r["x"], r["y"]]] + r["waypoints"]
            for p0, p1 in zip(waypoints, waypoints[1:]):
                self.dashed(d, self.xy(*p0), self.xy(*p1), color, 1, 5)
            tx, ty = self.xy(*r["target_xy"])
            d.rectangle((tx - 5, ty - 5, tx + 5, ty + 5), outline=color, width=2)
            if r["fire_state"]["reason"] == "cover_blocked":
                candidates = [o for o in f["robots"].values() if o["alive"] and o["team"] != team
                              and math.hypot(o["x"] - r["x"], o["y"] - r["y"])
                              <= self.recorded["initial"]["config"].get(
                                  "sentry_target_range_m", self.recorded["initial"]["config"]["engagement_range_m"])]
                if candidates:
                    other = min(candidates, key=lambda o: math.hypot(o["x"] - r["x"], o["y"] - r["y"]))
                    p0, p1 = self.xy(r["x"], r["y"]), self.xy(other["x"], other["y"])
                    self.dashed(d, p0, p1, (205, 132, 23), 2, 6)
        lo, hi = bisect.bisect_left(self.hit_times, t - .48), bisect.bisect_right(self.hit_times, t + 1e-9)
        for e in self.hit_events[lo:hi]:
            color = self.BLUE if e["shooter"].startswith("blue") else self.RED
            p0, p1 = self.xy(*e["shooter_xyz"][:2]), self.xy(*e["target_xyz"][:2])
            d.line((*p0, *p1), fill=color, width=3)
            angle = math.atan2(p1[1] - p0[1], p1[0] - p0[0])
            arrow = [p1, (p1[0] - 11 * math.cos(angle - .45), p1[1] - 11 * math.sin(angle - .45)),
                     (p1[0] - 11 * math.cos(angle + .45), p1[1] - 11 * math.sin(angle + .45))]
            d.polygon(arrow, fill=color)
            self.text(d, ((p0[0] + p1[0]) / 2 + 6, (p0[1] + p1[1]) / 2 - 25),
                      f"-{e['actual_damage']:g} @{e['time_s']:.2f}s", 18, color)
        for rid, r in f["robots"].items():
            color = self.BLUE if r["team"] == "blue" else self.RED
            x, y = self.xy(r["x"], r["y"])
            radius = 12 if r["role"] == "sentry" else 10
            if not r["alive"]:
                for dy in (-1, 1):
                    d.line((x - 10, y - dy * 10, x + 10, y + dy * 10), fill=(88, 94, 104), width=3)
            elif r["role"] == "hero_engineer":
                d.polygon([(x, y - radius), (x + radius, y), (x, y + radius), (x - radius, y)], fill=color)
            elif r["role"] == "standard":
                d.rectangle((x - radius, y - radius, x + radius, y + radius), fill=color, outline="white", width=2)
            else:
                d.ellipse((x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2), fill="white")
                d.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
            self.text(d, (x + 14, y - 15), SHORT[rid], 18, color)
            d.rectangle((x - 23, y - 24, x + 23, y - 19), fill=(187, 196, 204))
            d.rectangle((x - 23, y - 24, x - 23 + 46 * max(0, r["hp"]) / r["max_hp"], y - 19), fill=color)
        # Six robot cards with actual branch reason, HP, heat, ammo and action.
        for idx, (rid, r) in enumerate(f["robots"].items()):
            top = 158 + idx * 119
            color = self.BLUE if r["team"] == "blue" else self.RED
            d.rounded_rectangle((1352, top, 1886, top + 111), radius=10, fill="white", outline=(221, 227, 235), width=1)
            self.text(d, (1367, top + 5), RID_LABEL[rid], 23, color)
            self.text(d, (1600, top + 8), f"HP {r['hp']:.1f}/{r['max_hp']:g}  z {r['z']:.2f}m", 19)
            self.text(d, (1367, top + 35), f"热 {r['heat']:.1f}/{r['max_heat']:g}   弹 {r['ammo']}   " +
                      (f"姿态 {r['posture']}" if r["role"] == "sentry" else f"阶段 {r['phase']}"), 18, self.MUTED)
            reason = r["fire_state"]["reason"]
            self.text(d, (1367, top + 61), REASON_ZH.get(reason, "尚未开始"), 20,
                      (139, 48, 152) if reason in ("tunnel", "terrain_step") else self.TEXT)
            if r["role"] == "sentry":
                a = f["actions"][r["team"]]
                nav = f["nav_actions"][r["team"]]
                self.text(d, (1367, top + 86), f"当前 {a} {ACTION_ZH[a]} | 路线 {nav} {ACTION_ZH[nav]}", 16, self.MUTED)
            else:
                self.text(d, (1367, top + 86), f"官方自动逻辑 | 目标 ({r['target_xy'][0]:.2f}, {r['target_xy'][1]:.2f})", 16, self.MUTED)
        index = f["event_end"]
        recent = [e for e in self.data.events[max(0, index - 250):index]
                  if e["kind"] != "supply_heal"][-3:]
        for row, e in enumerate(recent):
            color = self.BLUE if e.get("shooter", e["target"]).startswith("blue") else self.RED
            if e["kind"] == "hit":
                label = f"{e['time_s']:7.2f}s  {SHORT[e['shooter']]} → {SHORT[e['target']]}  命中 -{e['actual_damage']:g}  HP {e['hp_before']:.1f} → {e['hp_after']:.1f}"
            else:
                label = f"{e['time_s']:7.2f}s  {SHORT[e['target']]}  {CAUSE_ZH[e['kind']]} {e['hp_delta']:+.1f}  HP {e['hp_before']:.1f} → {e['hp_after']:.1f}"
            self.text(d, (36, 923 + row * 31), label, 21, color)
        counts = Counter(e["kind"] for e in self.data.events[:index])
        self.text(d, (1355, 892), f"实际命中 {counts['hit']}  |  发射 {f['shot_end']}", 22)
        self.text(d, (1355, 927), f"过热事件 {counts['overheat']}  |  补给 {counts['supply_heal']}", 20)
        self.text(d, (1355, 960), f"重装加血 {counts['heavy_upgrade']}  |  帧源 {frame_index}", 20)
        if final:
            result = self.recorded["result"]
            winner = {"blue": "蓝方胜", "red": "红方胜", "draw": "平局"}[result["winner"]]
            d.rounded_rectangle((385, 400, 1000, 560), radius=15, fill=(247, 249, 253), outline=(67, 84, 105), width=3)
            self.text(d, (435, 419), f"终局：{winner}  |  {t:.2f}s", 30)
            label = "哨兵存活状态" if result["criterion"] == "sentry_survival" else "基地/控图与采矿分"
            self.text(d, (435, 473), f"评估判定：{label}", 24)
            self.text(d, (435, 513), "整局已完整记录；无胜例筛选", 21, self.MUTED)
        return im


def encoder_path(deps):
    if deps:
        sys.path.insert(0, str(deps.resolve()))
    system = shutil.which("ffmpeg")
    if system:
        return system
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError as exc:
        raise RuntimeError("Need ffmpeg or --deps-dir containing lightweight imageio-ffmpeg") from exc


def render_video(out, arena, observer, recorded, fps, speed, ffmpeg):
    stride = round(speed / (fps * recorded["initial"]["config"]["physics_dt"]))
    if stride < 1 or abs(stride * fps * .04 - speed) > 1e-9:
        raise ValueError("Choose a speed/fps that is an integer number of physics frames")
    renderer = Renderer(arena, observer, recorded, speed, fps)
    indices = list(range(0, len(observer.frames), stride))
    if indices[-1] != len(observer.frames) - 1:
        indices.append(len(observer.frames) - 1)
    hold_frames = fps * 2
    video = out / "v4_seed221004_kite_full.mp4"
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{renderer.W}x{renderer.H}", "-r", str(fps), "-i", "-", "-an",
           "-filter_threads", "1", "-c:v", "libx264", "-threads", "1", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(video)]
    stderr_path = out / "encode.log"
    start = time.monotonic()
    with stderr_path.open("w") as log:
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=log)
        try:
            for i, index in enumerate(indices):
                frame = renderer.draw(index, final=index == len(observer.frames) - 1)
                process.stdin.write(frame.tobytes())
                if i % 125 == 0:
                    print(f"video: {i}/{len(indices)} frames, match t={observer.frames[index]['time_s']:.2f}s", flush=True)
            final = renderer.draw(indices[-1], final=True)
            for _ in range(hold_frames):
                process.stdin.write(final.tobytes())
            process.stdin.close()
            ret = process.wait()
            if ret:
                raise RuntimeError(f"ffmpeg exit {ret}; see {stderr_path}")
        except BaseException:
            if process.poll() is None:
                process.kill()
                process.wait()
            raise
    expected = len(indices) + hold_frames
    mapping = {"fps": fps, "speed": speed, "stride_physics_steps": stride, "hold_frames": hold_frames,
               "video_frames": expected, "source_frame_indices": indices,
               "last_recorded_time_s": observer.frames[-1]["time_s"], "font": renderer.font_path,
               "wall_seconds": time.monotonic() - start, "command": cmd}
    # Every hit is retained visually for 0.48 simulated seconds, longer than the
    # 0.16 s sample gap at 4x. Independently check no event disappears in encoding.
    render_times = np.array([observer.frames[i]["time_s"] for i in indices])
    missing = []
    for e in observer.events:
        if e["kind"] == "hit":
            k = int(np.searchsorted(render_times, e["time_s"] - 1e-9))
            if k >= len(render_times) or render_times[k] - e["time_s"] > .48 + 1e-9:
                missing.append(e["event_id"])
    mapping["hit_event_ids_missing_from_video"] = missing
    write_json(out / "video_frames.json", mapping)
    result = subprocess.run([ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", str(video),
                             "-map", "0:v:0", "-an", "-f", "null", "-", "-progress", "pipe:1", "-nostats"],
                            capture_output=True, text=True)
    (out / "decode.log").write_text(result.stderr + result.stdout)
    decoded = [int(n) for n in re.findall(r"^frame=(\d+)$", result.stdout, re.M)]
    decoded_frames = decoded[-1] if decoded else 0
    # Extract real compressed-video frames, not original renderer PNGs.
    review = out / "review_frames"
    review.mkdir(exist_ok=True)
    special = [("start", 0), ("middle", len(indices) // 2), ("final", expected - 1)]
    for kind in ("hit", "overheat"):
        event = next((e for e in observer.events if e["kind"] == kind), None)
        if event:
            special.append((kind, min(len(indices) - 1, int(np.searchsorted(render_times, event["time_s"] - 1e-9)))))
    for reason in ("tunnel", "cover_blocked", "terrain_step"):
        found = next((i for i in indices if any(r["fire_state"]["reason"] == reason for r in observer.frames[i]["robots"].values())), None)
        if found is not None:
            special.append((reason, indices.index(found)))
    unique = sorted(set(index for _, index in special))
    select = "+".join(f"eq(n\\,{index})" for index in unique)
    extract_cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-threads", "1", "-i", str(video),
                   "-filter_threads", "1", "-vf", "select=" + select, "-fps_mode", "passthrough", "-threads", "1", "-y", str(review / "frame_%02d.png")]
    extraction = subprocess.run(extract_cmd, capture_output=True, text=True)
    write_json(review / "index.json", {"labels": [{"label": label, "video_frame": index,
              "file": f"frame_{unique.index(index) + 1:02d}.png"} for label, index in special],
              "extraction_command": extract_cmd, "extraction_returncode": extraction.returncode, "extraction_errors": extraction.stderr})
    dimensions = []
    for path in sorted(review.glob("frame_*.png")):
        with Image.open(path) as im:
            im.load()
            dimensions.append({"file": str(path.relative_to(out)), "size": list(im.size)})
    probe = subprocess.run([ffmpeg, "-hide_banner", "-i", str(video)], capture_output=True, text=True)
    (out / "video_stream.txt").write_text(probe.stderr)
    return {"passed": result.returncode == 0 and decoded_frames == expected and not result.stderr.strip()
                       and extraction.returncode == 0 and len(dimensions) == len(unique) and not missing,
            "file": video.name, "sha256": sha(video), "bytes": video.stat().st_size,
            "full_decode_returncode": result.returncode, "decoded_frames": decoded_frames,
            "expected_frames": expected, "duration_s": expected / fps, "fps": fps,
            "speed": speed, "resolution": [renderer.W, renderer.H], "decode_errors": result.stderr,
            "extracted_frames": dimensions, "missing_hit_events": missing, "font": renderer.font_path,
            "ffmpeg": ffmpeg, "threads": 1}


def readme(out, verification, manifest, command):
    result = verification["result"]
    hp = verification["hp_audit"]
    v = verification.get("video", {})
    content = f"""# 冻结 V4 · Independent replay（独立完整回放）

固定 seed **221004**，蓝方 **冻结 V4 TorchScript**，红方 **kite**；启用域随机化，观测噪声 0.015。沿用既定种子，不筛胜例。采集期间环境、地图和权重保持不变；环境具体版本见 manifest 源码哈希及本轮说明，导航修复轮与历史环境不同。

- 比赛时长：{result['match_time_s']:.2f} 秒；结果：{result['winner']}；判定依据：{result['criterion']}。
- 终局哨兵 HP：蓝 {result['sentry_hp']['blue']:.2f}，红 {result['sentry_hp']['red']:.2f}。
- 控图分：{result['control']}；采矿分：{result['mining']}。
- 录像：1920×1080、{v.get('fps', 25)} fps、{v.get('speed', 1)}× 播放，含完整开局和终局，结尾停留两秒。
- 物理帧：{hp['snapshots_checked']}（含 t=0）；HP 事件 {hp['hp_events']}，分类 {hp['by_kind']}。
- 同种子未插桩参考对照：{verification['instrumentation_equivalence']['passed']}；全量视频解码：{v.get('passed')}。

## 文件与复核

- `v4_seed221004_kite_full.mp4`：唯一一段完整视频。彩色实线箭头只对应真实命中，标明原始事件时间和实际伤害；橙色虚线为没有发射的被掩体遮挡候选视线。
- `events.json`：按执行顺序的 HP 事件与所有实际发射。命中含射手、目标、原始伤害、减伤后伤害、实际伤害、HP 前后、时间、物理步、官方源码行号与当时射线坐标。过热、补给、重装升级分别记录。
- `frames.jsonl.gz`：每个物理步结束的完整 RobotState、动作/导航动作、官方分支得出的发射或禁火原因、分数、事件游标；t=0 单独保存。未插值。
- `reference.json`、`recorded.json`：逐决策边界完整状态 SHA-256、观测/动作/奖励/信息与终局；reference 使用原始 `env.step`，没有 trace/猴子补丁。
- `verification.json`：轨迹一致性、HP 账本/公式、独立密集射线、禁火规则、视频完整解码及抽帧的机器核验结果。
- `manifest.json`：仿真/地图/对手/权重/脚本 SHA-256、配置、线程、依赖和实际命令。`arena_snapshot.npz` 保存本片所用正式地图的高度、掩体、车身留距栅格及狗洞边界。
- `video_frames.json`：视频帧到物理帧的映射；`review_frames/` 是直接从已编码 MP4 解码抽出的 PNG。

## 画面读法

深色是 CAD 实体掩体和侧挡板，灰边是车身留距，绿色深浅是地面/坡道/高地高度，紫框 T1–T6 是当前官方代码中的狗洞范围。短尾迹为真实已走路线，细虚线路径和小方框为当前规划路径与目标。右栏逐机器人显示 HP、热量、弹药、地面高度及当步发射/禁火原因；哨兵另显示当前战术动作和保留的导航动作。底部滚动显示命中和非命中过热/升级事件；频繁补给回血单独计数，原始事件全部留档。

## 核验边界与缺口

1. 只观察官方 `_physics_substep` 和 `_update_heavy_robot_lifecycle`：在 HP 赋值前取快照，在赋值后的下一条 trace 事件读取实际结果；在官方随机命中判断处登记真实发射。没有重写物理函数，没有额外调用随机数，没有手造命中或强制伤害。
2. 未插桩参考局与观察局在相同干净缓存初始条件下，于每个决策边界比较所有可变环境字段、完整 RobotState/路径、机器人 RNG/观测噪声 RNG、观测、动作、奖励、info 和终止标志。逐物理步快照仅在观察局采集，因此不声称参考局逐物理步都有独立快照。
3. 全部命中射线独立以不超过 **1 mm** 间隔密集采样，直接读取冻结的高度栅格并含两端点；没有调用正式 LOS 作为核验算法。这是数值核验，不能证明任意短的擦角交段都被数学穷尽。
4. HP 赋值事件按顺序维护账本，并与全部物理帧、终局核对；实际命中伤害使用 HP 前后差，避免把致死过量伤害算成实际扣血。过热事件不是子弹命中。
5. 每次参考局和采集局前清空本进程的 `_ASTAR_CACHE` / `_LANDMARK_CACHE` 并从正式 NPZ 加载独立 Arena；在构造器隐式 reset 及显式 reset 前，均清除 `_ASTAR_CACHE[id(arena)]` 和 `arena._sentry_path_cache`，局内保留缓存。本片使用干净缓存；与矩阵比较时须核实其 reset 隔离入口、源码、配置和模型哈希，不能仅凭 seed 宣称同版本复现。\n6. 本局规则覆盖计数：{verification['fire_rule_audit']['movement_coverage']}。计数为零的情形没有在本局发生，不能据此宣称已获得该情形的视频实证。本片的导航守点、索敌半径和锁定参数以 manifest 中的源码与配置为准。
7. 这是单局正式仿真回放及采集工具验证，不替代主线 840 局统计、硬件回放或实车验收。未训练、未部署；具体仿真规则版本以 manifest 源码与配置为准。

## 实际命令

```bash
{command}
```

`imageio-ffmpeg` 只安装在当前聊天 work 的依赖目录；没有修改项目依赖。编码和解码显式线程数为 1；仿真与 Torch 线程数为 1。

视觉抽帧审查状态：{verification['visual_review']['status']}。细项见 `verification.json`。
"""
    (out / "README.md").write_text(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--deps-dir", type=Path)
    parser.add_argument("--seed", type=int, default=221004, choices=[221004])
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--recapture", action="store_true", help="Explicitly replace this replay capture after a verification-method correction")
    parser.add_argument("--render-only", action="store_true", help="Render/verify already captured data without any simulation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    out = args.output.resolve()
    if not args.render_only and not args.recapture and (out / "manifest.json").exists():
        parser.error("Capture already exists; preserve it and use --render-only to rerender")
    out.mkdir(parents=True, exist_ok=True)
    ffmpeg = encoder_path(args.deps_dir)
    command = "PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 " + " ".join(
        __import__("shlex").quote(s) for s in [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])
    if args.render_only:
        from types import SimpleNamespace
        manifest = json.loads((out / "manifest.json").read_text())
        recorded = json.loads((out / "recorded.json").read_text())
        data = json.loads((out / "events.json").read_text())
        with gzip.open(out / "frames.jsonl.gz", "rt") as fh:
            frames = [json.loads(line) for line in fh]
        observer = SimpleNamespace(events=data["hp_events"], shots=data["shots"], frames=frames)
        verification = json.loads((out / "verification.json").read_text())
        snap = np.load(out / "arena_snapshot.npz")
        arena = ArenaMap25D(**{k: snap[k].item() for k in ("x_min", "x_max", "y_min", "y_max", "resolution_m", "body_half_extent_m")},
                           **{k: snap[k] for k in ("floor_z_m", "height_m", "occupancy_raw", "nav_blocked")}, metadata={})
    else:
        hashes = source_hashes()
        if hashes[str(POLICY.relative_to(ROOT))] != POLICY_SHA256:
            raise RuntimeError("Frozen V4 TorchScript checksum mismatch")
        arena = fresh_arena()
        if not isinstance(arena, ArenaMap25D):
            raise RuntimeError("Formal CAD arena required; synthetic fallback refused")
        manifest = {"schema": "rmuc2027.v4_event_replay.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                    "seed": args.seed, "blue": "frozen_v4_torchscript", "red": "kite",
                    "source_sha256_before": hashes, "thread_environment": THREAD_ENV,
                    "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads(),
                    "python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
                    "ffmpeg": ffmpeg, "command": command, "formal_map_metadata": arena.metadata,
                    "cache_isolation": "New official ArenaMap25D and empty module ASTAR/LANDMARK caches before each episode; remove ASTAR[id(arena)] and arena._sentry_path_cache before constructor reset and explicit reset; within-episode caches retained.",
                    "matrix_reproduction_scope": "Clean per-episode caches. Matrix reproduction additionally requires matching source/config/model hashes and the same reset isolation entry point; seed alone is insufficient.",
                    "reference_hooks": "none", "recording_hooks": "sys.settrace read-only code-object and source-AST anchored observation"}
        write_json(out / "manifest.json", manifest)
        model = torch.jit.load(str(POLICY), map_location="cpu").eval()
        print("Starting original, uninstrumented reference episode", flush=True)
        reference, _ = run_episode(arena, model, args.seed, out, False)
        write_json(out / "reference.json", reference)
        print("Starting recorded episode, identical configuration and seed", flush=True)
        reference_arena = arena  # retain instance so identities cannot be reused
        arena = fresh_arena()
        if reference_arena is arena:
            raise RuntimeError("Independent arena instances required")
        recorded, observer = run_episode(arena, model, args.seed, out, True)
        write_json(out / "recorded.json", recorded)
        verification = verify_data(arena, reference, recorded, observer)
        write_json(out / "verification.json", verification)
        write_json(out / "events.json", {"schema": "rmuc2027.actual_hp_and_shots.v1", "seed": args.seed,
                   "initial_hp": observer.initial_hp, "source": observer.source_file,
                   "hp_assignment_hooks": observer.hp_lines, "shot_attempt_hook_line": observer.shot_line,
                   "hp_events": observer.events, "shots": observer.shots})
        with gzip.open(out / "frames.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as fh:
            for frame in observer.frames:
                fh.write(packed(frame).decode() + "\n")
        np.savez_compressed(out / "arena_snapshot.npz", **{k: getattr(arena, k) for k in (
            "x_min", "x_max", "y_min", "y_max", "resolution_m", "body_half_extent_m", "floor_z_m",
            "height_m", "occupancy_raw", "nav_blocked")}, tunnel_bounds=np.asarray(TUNNEL_BOUNDS))
        after = source_hashes()
        manifest["source_sha256_after_capture"] = after
        manifest["sources_unchanged_during_capture"] = after == hashes
        manifest["episode_initial"] = recorded["initial"]
        write_json(out / "manifest.json", manifest)
        if not verification["simulation_passed"] or after != hashes:
            raise RuntimeError("Simulation verification failed; data saved, refusing video success claim")
        print("Simulation, source integrity, HP ledger and dense hit rays verified", flush=True)
    verification["video"] = render_video(out, arena, observer, recorded, args.fps, args.speed, ffmpeg)
    manifest["source_sha256_at_completion"] = source_hashes()
    manifest["completion_command"] = command
    write_json(out / "manifest.json", manifest)
    verification["all_automated_checks_passed"] = verification["simulation_passed"] and verification["video"]["passed"]
    write_json(out / "verification.json", verification)
    readme(out, verification, manifest, manifest["command"])
    if not verification["all_automated_checks_passed"]:
        raise RuntimeError("Video checks failed; inspect verification.json")
    result_summary = {k: v for k, v in recorded["result"].items() if k != "final_robots"}
    print(json.dumps({"result": result_summary, "checks_passed": True,
                      "hp_events": len(observer.events), "video": verification["video"],
                      "visual_review": "pending view_image review"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
