#!/usr/bin/env python3
"""比较冻结 V4 命中率复评与掩体轮；只读结果，不导入仿真或加载模型。

用法（从任意目录运行，相对路径按当前目录解析）：
    python3 scripts/compare_v4_hit_curve.py outputs/v4_hit_curve_eval_20261211
    python3 scripts/compare_v4_hit_curve.py docs/v4_cover_eval_20261209 --output-dir work/compare_v4_zero

仅依赖 Python 标准库。校验通过后写 REPORT.md、comparison.json；拒绝覆盖
历史 docs 报告。若有 episode_records/*.jsonl，会核对种子/风格/阵营、终局
指标并补充互打分颜色负平与控图；若有 independent_audit.json，会交叉核对
其分组结论并注明来源。有 cache_reproducibility.json 时引用缓存顺序依赖证据。
缺少逐局文件时只声明汇总级核对。
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from typing import Any
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASELINE = ROOT / "docs/v4_cover_eval_20261209/summary.json"
STYLES = (
    "rush", "kite", "miner_focus", "defend", "aggressive_miner_escort", "posture_counter",
)
STYLE_NAMES = {
    "rush": "突进", "kite": "拉扯", "miner_focus": "针对采矿",
    "defend": "防守", "aggressive_miner_escort": "进攻式采矿护航",
    "posture_counter": "姿态针对",
}
SCRIPT_GROUPS = tuple(f"{m}_{c}" for m in ("v4", "v3", "v2b") for c in ("nominal", "noisy"))
H2H_GROUPS = ("v4_vs_v2a", "v4_vs_v2b", "v4_vs_v3")
GROUPS = SCRIPT_GROUPS + H2H_GROUPS
SEEDS = {
    **{g: 210000 if g.endswith("nominal") else 220000 for g in SCRIPT_GROUPS},
    "v4_vs_v2a": 410000, "v4_vs_v2b": 420000, "v4_vs_v3": 430000,
}
WEIGHTS = {"v2a", "v2b", "v3", "v4", "v4_torchscript"}
TERRAIN = {
    "sentry_step_limit_m": 0.06,
    "red_sentry_step_limit_m": 0.4,
    "red_sentry_step_probability": 0.5,
}
SCRIPT_FIELDS = {
    "win_rate": ("overall_win_rate", "win_rate", "胜率", "rate"),
    "survival_rate": ("overall_survival_rate", "survival_rate", "我方哨兵存活率", "rate"),
    "opponent_defeat_rate": (
        "overall_red_sentry_defeat_rate", "red_sentry_defeat_rate", "对手哨兵出局率", "rate",
    ),
    "mean_control_diff": (
        "overall_mean_control_diff", "mean_control_diff", "平均控图差", "score",
    ),
}
LIMITATIONS = [
    "命中率曲线调整时，冻结模型、守点、狗洞/越阶禁火、掩体及颜色越阶规则按约定保持不变。"
    "缓存隔离是额外的评估执行差异，应结合本轮核查说明解释。"
    "同种子、同权重及汇总自洽不能证明跨进程、跨局顺序下的行为等价，也不能把全部差值严格归因于命中率。",
    "守狗洞口点位仍在洞内，到点停住仍受洞内禁火约束；本轮没有修正守点。",
    "越阶能力随颜色：蓝方上限 0.06 m；红方每局按种子有 50% 概率获得 0.40 m 上限，"
    "否则同为 0.06 m。互换模型阵营时能力仍随红方，不随 V4 身份。",
    "对手哨兵出局按终局失活统计，包含队友伤害，不是 V4 单机击杀率。",
    "胜负先看双方哨兵存活状态是否不同，再看基地摧毁，最后看控图分加采矿分。"
    "平均控图领先不能代替胜负，也不是完整官方比赛判定。",
    "这是固定旧种子反复使用的开发评估，不是独立留出验收。只描述本批差值，"
    "不作统计显著性、普遍胜率或因果强度推断。",
    "仿真结果不是实机验证；没有据此证明实车命中率、控制延迟或比赛可用性。",
]


class InvalidComparison(ValueError):
    """输入缺失或不符合冻结复评约定。"""


def require(ok: bool, message: str) -> None:
    if not ok:
        raise InvalidComparison(message)


def integer(value: Any, where: str, upper: int | None = None) -> int:
    require(type(value) is int and value >= 0, f"{where} 必须为非负整数")
    require(upper is None or value <= upper, f"{where} 超出上限 {upper}")
    return value


def number(value: Any, where: str) -> float:
    require(type(value) in (int, float) and math.isfinite(value), f"{where} 必须为有限数值")
    return float(value)


def close(actual: Any, expected: float, where: str) -> None:
    require(math.isclose(number(actual, where), expected, rel_tol=1e-9, abs_tol=1e-8),
            f"{where} 不自洽：{actual}，预期 {expected}")


def rate_count(value: Any, n: int, where: str) -> int:
    r = number(value, where)
    require(0 <= r <= 1, f"{where} 不在 [0, 1]")
    count = round(r * n)
    close(r * n, count, where + " × 局数")
    return count


def reject_constant(value: str) -> None:
    raise InvalidComparison(f"JSON 含非法非有限数：{value}")


def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"JSON 重复字段：{key}")
        result[key] = value
    return result


def parse_json(text: str) -> Any:
    return json.loads(text, parse_constant=reject_constant, object_pairs_hook=unique_object)


def read_json(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    raw = path.read_bytes()
    data = parse_json(raw.decode("utf-8"))
    require(isinstance(data, dict), f"{path} 顶层必须是对象")
    return data, {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def validate_summary(s: dict[str, Any], label: str) -> None:
    require(integer(s["episodes_total"], label + ".episodes_total") == 840, f"{label} 不是 840 局")
    require(isinstance(s["results"], dict) and set(s["results"]) == set(GROUPS),
            f"{label} 必须包含约定的九个完整分组")
    require(s["base_seeds"] == SEEDS and all(type(v) is int for v in s["base_seeds"].values()),
            f"{label} 基础种子不符合冻结矩阵")
    require(isinstance(s["weight_sha256"], dict) and WEIGHTS <= set(s["weight_sha256"]),
            f"{label} 缺少四份检查点或 V4 导出的权重哈希")
    for key, digest in s["weight_sha256"].items():
        require(isinstance(digest, str) and re.fullmatch(r"[0-9a-f]{64}", digest) is not None,
                f"{label}.weight_sha256.{key} 不是 SHA-256")
    for key, value in TERRAIN.items():
        close(s["terrain"][key], value, f"{label}.terrain.{key}")
    for group in GROUPS:
        r = s["results"][group]
        where = f"{label}.results.{group}"
        n = 120 if group in SCRIPT_GROUPS else 40
        require(integer(r["episodes_total"], where + ".episodes_total") == n,
                f"{where} 必须有 {n} 局")
        integer(r["total_violations"], where + ".total_violations")
        if group in SCRIPT_GROUPS:
            require(isinstance(r["per_style"], dict) and set(r["per_style"]) == set(STYLES),
                    f"{where} 必须含约定的六种风格，每种 20 局")
            for overall, per_style, _, kind in SCRIPT_FIELDS.values():
                if kind == "rate":
                    count = rate_count(r[overall], n, where + "." + overall)
                    total = sum(rate_count(r["per_style"][st][per_style], 20,
                                           f"{where}.per_style.{st}.{per_style}") for st in STYLES)
                    require(total == count, f"{where}.{overall} 与六风格汇总不一致")
                else:
                    average = sum(number(r["per_style"][st][per_style], f"{where}.{st}.{per_style}")
                                  for st in STYLES) / 6
                    close(r[overall], average, where + "." + overall)
            red_step = integer(r["red_step_enabled_episodes"], where + ".red_step_enabled_episodes", n)
            require(sum(integer(r["per_style"][st]["red_step_enabled_episodes"], f"{where}.{st}.red_step", 20)
                        for st in STYLES) == red_step, f"{where} 越阶能力局数与分风格不一致")
            require(sum(integer(r["per_style"][st]["violations"], f"{where}.{st}.violations")
                        for st in STYLES) == r["total_violations"], f"{where} 违规计数与分风格不一致")
        else:
            wins, losses, draws = (integer(r[k], where + "." + k, n) for k in ("a_wins", "b_wins", "draws"))
            require(wins + losses + draws == n, f"{where} 胜负平之和不是 {n}")
            blue, red = (integer(r[k], where + "." + k, 20) for k in ("a_wins_as_blue", "a_wins_as_red"))
            require(blue + red == wins, f"{where} 蓝红胜局与总胜局不一致")
            for key, count, denom in (("a_win_rate", wins, n), ("a_win_rate_as_blue", blue, 20),
                                      ("a_win_rate_as_red", red, 20)):
                close(r[key], count / denom, where + "." + key)
            number(r["mean_ctrl_diff_a_minus_b"], where + ".mean_ctrl_diff_a_minus_b")
            require(set(r["red_step_enabled_episodes"]) == {"a_as_blue", "b_as_blue"},
                    f"{where} 越阶能力必须按阵营列出")
            for side, count in r["red_step_enabled_episodes"].items():
                integer(count, f"{where}.red_step.{side}", 20)
    require(sum(r["episodes_total"] for r in s["results"].values()) == s["episodes_total"],
            f"{label} 分组局数与总局数不一致")


def validate_pair(old: dict[str, Any], new: dict[str, Any]) -> None:
    require(old["weight_sha256"] == new["weight_sha256"], "新旧权重哈希不一致，不能作为冻结模型对照")
    require(old["terrain"] == new["terrain"], "新旧 terrain 不一致，不能只归为命中率变化")
    for group in GROUPS:
        a, b = old["results"][group], new["results"][group]
        require(a["red_step_enabled_episodes"] == b["red_step_enabled_episodes"],
                f"{group} 新旧红方越阶能力开启局数不一致")
        if group in SCRIPT_GROUPS:
            for st in STYLES:
                require(a["per_style"][st]["red_step_enabled_episodes"] ==
                        b["per_style"][st]["red_step_enabled_episodes"],
                        f"{group}.{st} 新旧红方越阶能力开启局数不一致")


def terminal_outcome(row: dict[str, Any]) -> tuple[int, str]:
    if row["blue_alive"] != row["red_alive"]:
        return (1 if row["blue_alive"] else -1), "sentry_survival"
    if row["red_base_hp"] <= 0 < row["blue_base_hp"]:
        return 1, "base_destroyed"
    if row["blue_base_hp"] <= 0 < row["red_base_hp"]:
        return -1, "base_destroyed"
    score = (row["blue_control_score"] + row["blue_mining_score"] -
             (row["red_control_score"] + row["red_mining_score"]))
    return (1, "control_plus_mining") if score > 0 else (
        (-1, "control_plus_mining") if score < 0 else (0, "draw"))


def record_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    control = [r["control_a_minus_b"] for r in rows]
    return {
        "episodes": n,
        "wins": sum(r["model_a_outcome"] == 1 for r in rows),
        "losses": sum(r["model_a_outcome"] == -1 for r in rows),
        "draws": sum(r["model_a_outcome"] == 0 for r in rows),
        "mean_control_diff": math.fsum(control) / n,
        "survival_rate": sum(r["blue_alive"] if r["side"] == "a_as_blue" else r["red_alive"] for r in rows) / n,
        "opponent_defeat_rate": sum(not (r["red_alive"] if r["side"] == "a_as_blue" else r["blue_alive"]) for r in rows) / n,
        "red_step_enabled_episodes": sum(r["red_step_enabled"] for r in rows),
        "violations": sum(r["restricted_zone_violations"] for r in rows),
        "outcome_reasons": dict(Counter(r["outcome_reason"] for r in rows)),
        "positive_control_but_survival_loss": sum(
            r["control_a_minus_b"] > 0 and r["model_a_outcome"] == -1 and
            r["outcome_reason"] == "sentry_survival" for r in rows),
    }


def check_script_records(stats: dict[str, Any], summary: dict[str, Any], prefix: str, where: str) -> None:
    n = stats["episodes"]
    for metric, (overall, style, _, _) in SCRIPT_FIELDS.items():
        expected = stats["wins"] / n if metric == "win_rate" else stats[metric]
        close(summary[overall if prefix else style], expected, where + "." + metric)
    close(summary["red_step_enabled_episodes"], stats["red_step_enabled_episodes"], where + ".red_step")
    close(summary["total_violations" if prefix else "violations"], stats["violations"], where + ".violations")


def audit_records(folder: Path, summary: dict[str, Any]) -> dict[str, Any]:
    directory = folder / "episode_records"
    if not directory.exists():
        return {"state": "not_available", "groups": {}, "files": [],
                "note": "未发现逐局日志，仅完成 summary 汇总级核对。"}
    groups: dict[str, Any] = {}
    files = []
    for group in GROUPS:
        path = directory / f"{group}.jsonl"
        raw = path.read_bytes()
        rows = [parse_json(line) for line in raw.decode("utf-8").splitlines() if line.strip()]
        n = 120 if group in SCRIPT_GROUPS else 40
        require(len(rows) == n, f"{path} 必须有 {n} 条逐局记录")
        base = SEEDS[group]
        if group in SCRIPT_GROUPS:
            expected = {(base + i * 1000 + ep, style, "a_as_blue")
                        for i, style in enumerate(STYLES) for ep in range(20)}
        else:
            expected = {(base + offset + ep, None, side)
                        for offset, side in ((0, "a_as_blue"), (1000, "b_as_blue")) for ep in range(20)}
        actual = set()
        for i, row in enumerate(rows):
            where = f"{path}:{i + 1}"
            require(isinstance(row, dict), f"{where} 必须是逐局对象")
            integer(row["seed"], where + ".seed")
            actual.add((row["seed"], row["style"], row["side"]))
            for k in ("blue_alive", "red_alive", "red_step_enabled"):
                require(type(row[k]) is bool, f"{where}.{k} 必须为布尔值")
            for k in ("blue_control_score", "red_control_score", "blue_mining_score", "red_mining_score",
                      "blue_base_hp", "red_base_hp"):
                number(row[k], where + "." + k)
            integer(row["restricted_zone_violations"], where + ".restricted_zone_violations")
            for k in ("blue_outcome", "model_a_outcome"):
                require(type(row[k]) is int and row[k] in (-1, 0, 1), f"{where}.{k} 必须为 -1/0/1")
            outcome, reason = terminal_outcome(row)
            sign = 1 if row["side"] == "a_as_blue" else -1
            require(row["blue_outcome"] == outcome and row["model_a_outcome"] == outcome * sign,
                    f"{where} 胜负与终局哨兵存活/基地/控图采矿判定不符")
            row["control_a_minus_b"] = (row["blue_control_score"] - row["red_control_score"]) * sign
            row["outcome_reason"] = reason
        require(actual == expected, f"{path} 种子/风格/阵营矩阵缺失、重复或不符")
        stats = record_stats(rows)
        r = summary["results"][group]
        if group in SCRIPT_GROUPS:
            check_script_records(stats, r, "overall", group)
            for style in STYLES:
                st_stats = record_stats([row for row in rows if row["style"] == style])
                check_script_records(st_stats, r["per_style"][style], "", f"{group}.{style}")
        else:
            for metric, key in (("wins", "a_wins"), ("losses", "b_wins"), ("draws", "draws"),
                                ("mean_control_diff", "mean_ctrl_diff_a_minus_b"), ("violations", "total_violations")):
                close(r[key], stats[metric], f"{group}.{key}")
            stats["sides"] = {}
            for color, side in (("blue", "a_as_blue"), ("red", "b_as_blue")):
                by_side = record_stats([row for row in rows if row["side"] == side])
                close(r[f"a_wins_as_{color}"], by_side["wins"], f"{group}.{color}.wins")
                close(r["red_step_enabled_episodes"][side], by_side["red_step_enabled_episodes"],
                      f"{group}.{color}.red_step")
                stats["sides"][color] = by_side
        groups[group] = stats
        files.append({"path": str(path), "sha256": hashlib.sha256(raw).hexdigest(), "episodes": n})
    return {"state": "passed", "episodes_total": 840, "exact_seed_style_side_matrix": True,
            "groups": groups, "files": files,
            "note": "本脚本重算逐局终局指标及种子/风格/阵营；不审计 return、retreat_share 或 phase/action counts。"}


def independent_audit(folder: Path, records: dict[str, Any]) -> dict[str, Any]:
    path = folder / "independent_audit.json"
    if not path.exists():
        return {"state": "not_available", "note": "未发现主线独立审计文件。"}
    audit, meta = read_json(path)
    require(audit["state"] == "passed", "independent_audit.json 未通过")
    require(type(audit["episodes_total"]) is int and audit["episodes_total"] == 840,
            "独立审计不是 840 局")
    require(audit["exact_seed_style_side_matrix"] is True, "独立审计未确认种子/风格/阵营矩阵")
    require(records["state"] == "passed", "独立审计存在但逐局记录缺失，无法与当前输入关联")
    require(set(audit["groups"]) == set(GROUPS), "独立审计不含九个完整分组")
    for group in GROUPS:
        a, b = audit["groups"][group], records["groups"][group]
        for key in ("episodes", "outcome_reasons", "positive_control_but_survival_loss"):
            require(a[key] == b[key], f"独立审计 {group}.{key} 与当前逐局记录不符")
    for key in ("numeric_checks", "source_files_verified", "weight_files_verified"):
        require(integer(audit[key], f"independent_audit.{key}") > 0, f"独立审计 {key} 必须大于 0")
    return {"state": "passed", "source": meta, "result": audit,
            "note": "主线审计的分组计数/败因与本脚本逐局重算一致；源码和模型文件核验次数引用该审计，未在比较脚本重复验文件。"}



def cache_reproducibility(folder: Path, records: dict[str, Any]) -> dict[str, Any]:
    path = folder / "cache_reproducibility.json"
    if not path.exists():
        return {"state": "not_available", "note": "无缓存核查文件；不据此声称各局独立。"}
    evidence, source = read_json(path)
    require(evidence["cache_order_dependency_confirmed"] is True,
            "缓存证据格式不符：未确认顺序依赖；请用 --evaluation-note 描述其他核查格式")
    require(evidence["prefix_matches_recorded_hp"] is True, "缓存证据未确认历史前缀重放与原局 HP 一致")
    require(records["state"] == "passed", "缓存证据存在但逐局记录缺失")
    cold, repeated = evidence["cold1"], evidence["cold2"]
    prefix, recorded = evidence["after_evaluation_prefix"], evidence["recorded_840_episode"]
    require(cold == repeated, "缓存证据中两次冷缓存重放不一致")
    for label, row in (("cold1", cold), ("after_evaluation_prefix", prefix)):
        require(re.fullmatch(r"[0-9a-f]{64}", row["trajectory_sha256"]) is not None,
                f"{label} 缺少有效轨迹哈希")
        for key in ("red_hp", "blue_hp", "ctrl_diff", "time", "outcome"):
            number(row[key], f"{label}.{key}")
    close(prefix["red_hp"], recorded["red_hp"], "缓存前缀重放.red_hp")
    close(prefix["blue_hp"], recorded["blue_hp"], "缓存前缀重放.blue_hp")
    close(prefix["ctrl_diff"], recorded["blue_control_score"] - recorded["red_control_score"],
          "缓存前缀重放.ctrl_diff")
    close(prefix["time"], recorded["match_time_s"], "缓存前缀重放.time")
    close(prefix["outcome"], recorded["blue_outcome"], "缓存前缀重放.outcome")
    matches, same_case = [], []
    for info in records["files"]:
        for line in Path(info["path"]).read_text().splitlines():
            if not line.strip():
                continue
            row = parse_json(line)
            if row == recorded:
                matches.append(info["path"])
            if all(row[k] == recorded[k] for k in ("seed", "style", "side")):
                same_case.append((info["path"], row))
    require(cold["trajectory_sha256"] != prefix["trajectory_sha256"], "缓存证据未呈现冷缓存与前缀重放轨迹差异")
    if not matches:
        # 隔离轮可能收存原共享缓存轮的证据；仅在当前同局符合冷缓存结果时接受其历史归属。
        cold_matches = []
        for path_current, row in same_case:
            values = {"red_hp": row["red_hp"], "blue_hp": row["blue_hp"],
                      "ctrl_diff": row["blue_control_score"] - row["red_control_score"],
                      "time": row["match_time_s"], "outcome": row["blue_outcome"]}
            if all(math.isclose(cold[k], v, rel_tol=1e-9, abs_tol=1e-8) for k, v in values.items()):
                cold_matches.append(path_current)
        require(bool(cold_matches), "缓存证据中的原局或冷缓存结果与当前逐局文件不匹配")
        return {"state": "historical_reference_current_case_matches_cold", "source": source,
                "result": evidence, "matched_record_files": cold_matches,
                "note": "此文件记录原共享缓存轮的顺序依赖；当前对应局与两次冷缓存终局一致，不能误称当前轮仍是共享缓存。"}
    return {"state": "order_dependency_confirmed", "source": source, "result": evidence,
            "matched_record_files": matches,
            "note": "引用主线冷缓存/历史前缀重放证据；本脚本仅检查证据自洽并与当前原局对应，未重跑仿真。"}


def metric(old: Any, new: Any, kind: str, source: str) -> dict[str, Any]:
    diff = new - old if old is not None and new is not None else None
    value = {"baseline": old, "new": new, "delta": diff, "unit": kind, "source": source}
    if kind == "rate":
        value["delta_pp"] = diff * 100 if diff is not None else None
    return value


def compare_script(old: dict[str, Any], new: dict[str, Any], group: str) -> dict[str, Any]:
    a, b = old["results"][group], new["results"][group]
    def metrics(x: dict[str, Any], y: dict[str, Any], style: str | None = None) -> dict[str, Any]:
        pointer = f"/results/{group}" + (f"/per_style/{style}" if style else "")
        result = {}
        n = 20 if style else 120
        for name, (overall, per_style, _, kind) in SCRIPT_FIELDS.items():
            key = per_style if style else overall
            result[name] = metric(x[key], y[key], kind, pointer + "/" + key)
            if kind == "rate":
                result[name]["baseline_count"] = rate_count(x[key], n, pointer + "/" + key)
                result[name]["new_count"] = rate_count(y[key], n, pointer + "/" + key)
                result[name]["delta_count"] = result[name]["new_count"] - result[name]["baseline_count"]
                result[name]["denominator"] = n
        for key in ("red_step_enabled_episodes", "violations" if style else "total_violations"):
            result[key] = metric(x[key], y[key], "count", pointer + "/" + key)
        return result
    return {"episodes_per_run": 120, "metrics": metrics(a, b), "per_style": {
        st: {"episodes_per_run": 20, "metrics": metrics(a["per_style"][st], b["per_style"][st], st)}
        for st in STYLES}}


def compare_h2h(old: dict[str, Any], new: dict[str, Any], group: str,
                old_records: dict[str, Any], new_records: dict[str, Any]) -> dict[str, Any]:
    a, b = old["results"][group], new["results"][group]
    pointer = f"/results/{group}/"
    fields = (("wins", "a_wins", "count"), ("losses", "b_wins", "count"), ("draws", "draws", "count"),
              ("win_rate", "a_win_rate", "rate"), ("mean_control_diff", "mean_ctrl_diff_a_minus_b", "score"),
              ("violations", "total_violations", "count"))
    result = {"episodes_per_run": 40,
              "metrics": {m: metric(a[k], b[k], unit, pointer + k) for m, k, unit in fields}, "sides": {}}
    for color in ("blue", "red"):
        side_metrics = {m: metric(a[k], b[k], unit, pointer + k) for m, k, unit in (
            ("wins", f"a_wins_as_{color}", "count"), ("win_rate", f"a_win_rate_as_{color}", "rate"))}
        for name, unit in (("losses", "count"), ("draws", "count"), ("mean_control_diff", "score")):
            av = old_records["groups"].get(group, {}).get("sides", {}).get(color, {}).get(name)
            bv = new_records["groups"].get(group, {}).get("sides", {}).get(color, {}).get(name)
            side_metrics[name] = metric(av, bv, unit, f"episode_records/{group}.jsonl (V4 as {color})")
        result["sides"][color] = {"episodes_per_run": 20, "metrics": side_metrics}
    return result


def fmt(value: Any, unit: str, delta: bool = False) -> str:
    if value is None:
        return "未记录"
    if unit == "rate":
        return f"{value * 100:+.2f} 个百分点" if delta else f"{value * 100:.2f}%"
    if unit == "count":
        return f"{value:+d}" if delta else str(value)
    return f"{value:+.2f}"


def triple(m: dict[str, Any]) -> str:
    return f"{fmt(m['baseline'], m['unit'])} → {fmt(m['new'], m['unit'])}（{fmt(m['delta'], m['unit'], True)}）"


def group_label(group: str) -> str:
    if group in H2H_GROUPS:
        return "V4 对 " + group.removeprefix("v4_vs_").upper()
    model, condition = group.split("_")
    return model.upper() + " · " + ("标称" if condition == "nominal" else "扰动")


def md_link(path: str | Path, report_dir: Path, label: str) -> str:
    target = quote(os.path.relpath(path, report_dir).replace(os.sep, "/"), safe="/._-")
    return f"[{label}]({target})"


def make_report(c: dict[str, Any], folder: Path) -> str:
    same = c["identical_input_self_test"]
    title = "历史掩体数据零差值自测" if same else "冻结 V4 840 局结果对照"
    cache = c["cache_reproducibility"]
    if cache["state"] == "order_dependency_confirmed":
        title += "（原 840 局，存在缓存顺序依赖）"
    sources = c["sources"]
    old_link = md_link(sources["baseline"]["path"], folder, "旧 summary.json")
    new_link = md_link(sources["new"]["path"], folder, "新输入 summary.json")
    lines = [f"# {title}", "", f"生成时间（UTC）：{c['generated_at_utc']}。差值统一为 **新 − 旧**；比率差用百分点，控图差用分。", ""]
    if same:
        lines += ["> **这是同一份历史掩体 summary 的零差值自测，不是新命中率评估结果。**", ""]
    lines += ["> **命中率调整未改守点与颜色越阶规则；实际对照还须结合下文的缓存处理说明。"
              "本报告不是严格命中率因果对照。对手出局不是单机击杀，仿真不是实机。**", "",
              f"对照来源：{old_link}；新输入：{new_link}。可机读逐项差值见 [comparison.json](comparison.json)。", "",
              "## 完整性与核验范围", "",
              "两份 summary 均为 840 局、9 组：720 局对脚本（6 组 × 120 局，6 种风格各 20 局），"
              "120 局互打（3 组 × 40 局，V4 执蓝/执红各 20 局）。五份冻结权重哈希、新旧基础种子、"
              "terrain 参数和各组红方越阶能力开启局数一致；胜率计数、分风格汇总、互打胜负平与蓝红胜局自洽。", ""]
    if cache["state"] == "order_dependency_confirmed":
        result = cache["result"]
        row = result["recorded_840_episode"]
        cold, prefix = result["cold1"], result["after_evaluation_prefix"]
        link = md_link(cache["source"]["path"], folder, "cache_reproducibility.json")
        lines += ["### 已确认的路径缓存顺序依赖", "",
                  "> **原 840 局是有效的实际执行记录，但不是逐局独立、可由任意单局直接复现的基线。** "
                  "同种子和逐局汇总核对通过，不能消除跨局缓存顺序的影响；不能把新旧差值严格归因于命中率。", "",
                  f"主线证据 {link}：seed `{row['seed']}` / `{row['style']}` 冷缓存单局重放两次，"
                  f"红方 HP 均为 {cold['red_hp']:.2f}，蓝减红控图差 {cold['ctrl_diff']:+.2f}，"
                  f"终局时间 {cold['time']:.2f} s，轨迹 SHA-256 完全一致（`{cold['trajectory_sha256']}`）。"
                  f"先跑前 {row['episode_index']} 局再重放同局，红方 HP 为 {prefix['red_hp']:.2f}，"
                  f"控图差 {prefix['ctrl_diff']:+.2f}，终局时间 {prefix['time']:.2f} s，"
                  "与原 840 局对应日志完全相符。本脚本检查了证据和原局的对应关系，没有重复运行仿真。", "",
                  "正式的逐局可复现基线由主线另建目录、隔离每局路径缓存后复评；"
                  "本目录保留原执行含义。即使新轮隔离缓存，旧掩体轮仍缺逐局记录，"
                  "比较仍属于固定旧种子的开发评估，不能升级为严格命中率因果试验。", ""]
    if cache["state"] == "historical_reference_current_case_matches_cold":
        link = md_link(cache["source"]["path"], folder, "收存的 cache_reproducibility.json")
        lines += [f"{link} 是原共享缓存轮的历史证据，不是当前隔离轮仍有跨局污染的证据。"
                  f"本脚本已核对当前 seed `{cache['result']['recorded_840_episode']['seed']}` 同局的双方 HP、"
                  "控图差、终局时间及胜负与其中两次冷缓存结果一致；该单局核对不等于全量轨迹重放。", ""]
    old_cache = c["baseline_cache_reproducibility"]
    if old_cache["state"] == "order_dependency_confirmed" and cache["state"] != "order_dependency_confirmed":
        link = md_link(old_cache["source"]["path"], folder, "旧输入 cache_reproducibility.json")
        lines += [f"旧输入是存在已确认跨局路径缓存顺序依赖的实际执行记录，证据见 {link}。"
                  "新输入的缓存处理见本轮核查说明；不能将两轮差值误称为命中率曲线变化。", ""]
    if c["evaluation_notes"]:
        lines += ["### 本轮核查说明", ""]
        lines += [f"> {note}" for note in c["evaluation_notes"]] + [""]
    records = c["record_audit"]["new"]
    old_records = c["record_audit"]["baseline"]
    audit = c["independent_audit"]
    if old_records["state"] == "passed":
        lines += ["旧输入另有 840 条逐局日志；本脚本同样核对其种子/风格/阵营及终局指标，"
                  "并用于补充旧值的分颜色负局、平局和控图。", ""]
    if records["state"] == "passed":
        lines += ["本比较脚本另外核对了 840 条逐局记录的种子、风格、阵营，并从终局状态重算胜负、"
                  "存活、对手出局、控图差、红方越阶能力及违规数，与 summary 对应指标一致。", ""]
    else:
        lines += ["**新输入无逐局日志：这里只完成 summary 汇总级核对，没有声称逐局执行已被独立验证。**", ""]
    if audit["state"] == "passed":
        a = audit["result"]
        link = md_link(audit["source"]["path"], folder, "主线 independent_audit.json")
        lines += [f"{link} 状态为 passed：确认 840 局种子/阵营/风格矩阵，"
                  f"完成 {a['numeric_checks']} 项数值核对、{a['source_files_verified']} 份源码/资源文件及 "
                  f"{a['weight_files_verified']} 份模型文件哈希核验。本脚本将其分组计数和败因与当前日志交叉核对；"
                  "文件核验数量引用主线审计。审计未覆盖 return、retreat_share 与 phase/action counts。", ""]
    else:
        lines += ["未发现 independent_audit.json；没有主线独立审计背书。", ""]
    lines += ["## 读结果时先看什么", ""]
    if same:
        lines += ["输入与基线的文件 SHA-256 完全相同，下表仅验证比较与报告生成逻辑。所有可比较指标应为零差值。", ""]
    else:
        for group in ("v4_nominal", "v4_noisy"):
            r = c["scripted"][group]["metrics"]
            lines += [f"- {group_label(group)}：胜率 {triple(r['win_rate'])}，"
                      f"胜局 {r['win_rate']['baseline_count']} → {r['win_rate']['new_count']} / 120；"
                      f"存活率 {triple(r['survival_rate'])}，平均控图差 {triple(r['mean_control_diff'])}。"]
        h = c["head_to_head"]["v4_vs_v3"]
        m = h["metrics"]
        old_wld = " / ".join(str(m[k]["baseline"]) for k in ("wins", "losses", "draws"))
        new_wld = " / ".join(str(m[k]["new"]) for k in ("wins", "losses", "draws"))
        lines += [f"- V4 对 V3 胜/负/平：{old_wld} → **{new_wld}**；"
                  f"V4 执蓝胜局 {h['sides']['blue']['metrics']['wins']['new']}/20，"
                  f"执红胜局 {h['sides']['red']['metrics']['wins']['new']}/20；"
                  f"平均控图差 {triple(m['mean_control_diff'])}。", ""]
        if records["state"] == "passed":
            stats = records["groups"]["v4_vs_v3"]
            count = stats["positive_control_but_survival_loss"]
            evidence = md_link((Path(sources["new"]["path"]).parent / "episode_records/v4_vs_v3.jsonl"), folder,
                               "V4 对 V3 逐局日志")
            if count:
                lines += [f"**V4 对 V3 有 {count} / 40 局在终局控图分领先，却因 V4 哨兵失活、"
                          f"对手哨兵存活而判负。** 本组共有 {stats['outcome_reasons'].get('sentry_survival', 0)} 局"
                          "由哨兵存活差异先行决定。控图优势没有越过存活判定优先级；"
                          f"不能把平均控图 {fmt(m['mean_control_diff']['new'], 'score')} 分解释为已经赢过 V3。"
                          f"来源：{evidence}"
                          + ("，并与主线 independent_audit.json 的 `groups.v4_vs_v3.positive_control_but_survival_loss` 一致。"
                             if audit["state"] == "passed" else "。"), ""]
    lines += ["## 对脚本：六组整体对照", "",
              "脚本对局中被测模型均执蓝；控图差为蓝方减红方。扰动组启用域随机化与 0.015 观测噪声。"
              "率的分母每组 120；完整计数及 JSON 字段指针见 comparison.json。", "",
              "| 分组 | 指标 | 旧值 | 新值 | 新 − 旧 |", "|---|---|---:|---:|---:|"]
    for group in SCRIPT_GROUPS:
        for name, (_, _, label, _) in SCRIPT_FIELDS.items():
            m = c["scripted"][group]["metrics"][name]
            lines.append(f"| {group_label(group)} | {label} | {fmt(m['baseline'], m['unit'])} | "
                         f"{fmt(m['new'], m['unit'])} | {fmt(m['delta'], m['unit'], True)} |")
    lines += ["", "## 六种风格分别对照", "",
              "每格为 **旧 → 新（差值）**；每种风格 20 局，比率差为百分点，控图为分。"
              "保留风格代码用于回查 summary 的 `results.<分组>.per_style.<风格>`。"]
    for group in SCRIPT_GROUPS:
        lines += ["", f"### {group_label(group)}（`{group}`）", "",
                  "| 对手风格 | 胜率 | 我方存活率 | 对手出局率 | 平均控图差 |", "|---|---|---|---|---|"]
        for style in STYLES:
            st = c["scripted"][group]["per_style"][style]["metrics"]
            cells = " | ".join(triple(st[name]) for name in SCRIPT_FIELDS)
            lines.append(f"| {STYLE_NAMES[style]} `{style}` | {cells} |")
    lines += ["", "## 冻结模型互打：总胜负平与蓝红差异", "",
              "每组 40 局，控图差统一为 **V4 − 对手**；无论 V4 执蓝或执红，正数均表示 V4 控图领先。", "",
              "| 对手 | 指标 | 旧值 | 新值 | 新 − 旧 |", "|---|---|---:|---:|---:|"]
    labels = {"wins": "V4 胜局", "losses": "V4 负局", "draws": "平局", "win_rate": "V4 胜率",
              "mean_control_diff": "V4 − 对手平均控图差"}
    for group in H2H_GROUPS:
        for name, label in labels.items():
            m = c["head_to_head"][group]["metrics"][name]
            lines.append(f"| {group_label(group)} | {label} | {fmt(m['baseline'], m['unit'])} | "
                         f"{fmt(m['new'], m['unit'])} | {fmt(m['delta'], m['unit'], True)} |")
    lines += ["", "### 按 V4 所在颜色拆分（每侧 20 局）", ""]
    if old_records["state"] == "passed":
        lines += ["旧值与新值的分颜色负局、平局和控图均值，分别从对应逐局日志重算；"
                  "分颜色胜局与胜率同时核对 summary。", ""]
    else:
        lines += ["旧摘要只有分颜色胜局与胜率，没有分颜色负局、平局和控图均值；"
                  "缺失处写“未记录”，其差值也不推算。新值有逐局日志时直接重算。", ""]
    lines += ["| 对手 | V4 颜色 | 指标 | 旧值 | 新值 | 新 − 旧 |", "|---|---|---|---:|---:|---:|"]
    for group in H2H_GROUPS:
        for color, color_label in (("blue", "蓝"), ("red", "红")):
            for name, label in labels.items():
                m = c["head_to_head"][group]["sides"][color]["metrics"][name]
                lines.append(f"| {group_label(group)} | {color_label} | {label} | {fmt(m['baseline'], m['unit'])} | "
                             f"{fmt(m['new'], m['unit'])} | {fmt(m['delta'], m['unit'], True)} |")
    lines += ["", "## 规则、解释与适用范围", ""] + [f"- {text}" for text in c["limitations"]]
    lines += ["", "新命中率的标称条件为等高、无扰动：3 m 及以内 27%，3–6 m 线性下降，"
              "4.5 m 为 20.5%，6–8.5 m 为 14%，有效射程 8.5 m。高差及逐局随机倍率仍缩放整条曲线。"
              + ("自测输入是旧曲线历史数据，不能用作这些新曲线参数的表现证据。" if same else ""), "",
              "## 数据追溯", "", "| 来源 | SHA-256 |", "|---|---|"]
    for key, label in (("baseline", "旧 summary"), ("new", "新输入 summary"), ("comparison_script", "比较脚本")):
        lines.append(f"| {label} `{sources[key]['path']}` | `{sources[key]['sha256']}` |")
    if cache["state"] == "order_dependency_confirmed":
        lines.append(f"| 缓存顺序依赖证据 `{cache['source']['path']}` | `{cache['source']['sha256']}` |")
    if old_cache["state"] == "order_dependency_confirmed":
        lines.append(f"| 旧输入缓存顺序依赖证据 `{old_cache['source']['path']}` | `{old_cache['source']['sha256']}` |")
    if audit["state"] == "passed":
        lines.append(f"| 独立审计 `{audit['source']['path']}` | `{audit['source']['sha256']}` |")
    lines += ["", "两份 summary 共同记录的冻结权重：", "", "| 模型 | SHA-256 |", "|---|---|"]
    for name, sha in sorted(c["validation"]["weight_sha256"].items()):
        lines.append(f"| {name} | `{sha}` |")
    lines += ["", "| 分组 | 基础种子 | 每轮局数 | 旧 / 新红方越阶开启局数 | 旧 / 新违规数 |",
              "|---|---:|---:|---|---|"]
    for group in GROUPS:
        v = c["validation"]["groups"][group]
        step = v["red_step_enabled_episodes"]
        lines.append(f"| `{group}` | {SEEDS[group]} | {v['episodes_per_run']} | "
                     f"{json.dumps(step['baseline'], ensure_ascii=False)} / {json.dumps(step['new'], ensure_ascii=False)} | "
                     f"{v['violations']['baseline']} / {v['violations']['new']} |")
    lines += ["", "脚本组的逐局种子为 `基础种子 + 风格序号 × 1000 + ep`，风格顺序为 "
              + "、".join(f"`{s}`" for s in STYLES) + "，`ep=0..19`。互打 V4 执蓝使用 `基础种子 + ep`，"
              "执红使用 `基础种子 + 1000 + ep`。"
              + ("新旧轮逐局日志均已核对该矩阵。" if old_records["state"] == records["state"] == "passed"
                 else "这是种子排布约定；缺日志的轮次无法补做逐局执行核验。"), ""]
    for label, entry in (("旧输入", old_records), ("新输入", records)):
        if entry["files"]:
            lines += [f"{label}逐局日志指纹（每行就是一局，可按 seed/style/side 回查）：", "",
                      "| 分组日志 | 局数 | SHA-256 |", "|---|---:|---|"]
            for f in entry["files"]:
                lines.append(f"| {md_link(f['path'], folder, Path(f['path']).name)} | {f['episodes']} | `{f['sha256']}` |")
            lines.append("")
    lines += ["比较脚本只读取输入并生成报告，不启动评估或训练。报告仅在全部必要校验通过后生成。", ""]
    return "\n".join(lines)


def build_comparison(baseline: Path, new_path: Path, notes: list[str] | None = None) -> dict[str, Any]:
    old, old_meta = read_json(baseline)
    new, new_meta = read_json(new_path)
    validate_summary(old, "baseline")
    validate_summary(new, "new")
    validate_pair(old, new)
    old_records = audit_records(baseline.parent, old)
    new_records = old_records if baseline == new_path else audit_records(new_path.parent, new)
    audit = independent_audit(new_path.parent, new_records)
    cache = cache_reproducibility(new_path.parent, new_records)
    old_cache = cache if baseline == new_path else cache_reproducibility(baseline.parent, old_records)
    limitations = list(LIMITATIONS)
    if old_records["state"] != "passed":
        limitations.append("旧输入没有完整逐局记录，不能据此做新旧逐局配对的独立审计。")
    script_raw = Path(__file__).read_bytes()
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "identical_input_self_test": old_meta["sha256"] == new_meta["sha256"],
        "delta_convention": "new - baseline; rates in [0,1], delta_pp in percentage points",
        "sources": {"baseline": old_meta, "new": new_meta,
                    "comparison_script": {"path": str(Path(__file__).resolve()),
                                          "sha256": hashlib.sha256(script_raw).hexdigest()}},
        "validation": {"state": "passed", "episodes_per_run": 840, "group_count": 9,
                       "weights_equal": True, "weight_sha256": new["weight_sha256"],
                       "base_seeds_equal": True, "base_seeds": SEEDS, "terrain_equal": True,
                       "terrain": new["terrain"], "aggregate_consistency": True,
                       "groups": {g: {"episodes_per_run": new["results"][g]["episodes_total"],
                                      "red_step_enabled_episodes": metric(old["results"][g]["red_step_enabled_episodes"],
                                                                           new["results"][g]["red_step_enabled_episodes"],
                                                                           "count", f"/results/{g}/red_step_enabled_episodes")
                                      if g in SCRIPT_GROUPS else {
                                          "baseline": old["results"][g]["red_step_enabled_episodes"],
                                          "new": new["results"][g]["red_step_enabled_episodes"], "equal": True},
                                      "violations": metric(old["results"][g]["total_violations"],
                                                           new["results"][g]["total_violations"], "count",
                                                           f"/results/{g}/total_violations")}
                                  for g in GROUPS}},
        "scripted": {g: compare_script(old, new, g) for g in SCRIPT_GROUPS},
        "head_to_head": {g: compare_h2h(old, new, g, old_records, new_records) for g in H2H_GROUPS},
        "record_audit": {"baseline": old_records, "new": new_records},
        "independent_audit": audit,
        "cache_reproducibility": cache,
        "baseline_cache_reproducibility": old_cache,
        "evaluation_notes": notes or [],
        "limitations": limitations,
    }


def write_outputs(folder: Path, comparison: dict[str, Any]) -> None:
    # 先在目标目录完整写临时文件，再替换；输入文件在此函数中从不写入。
    report = make_report(comparison, folder)
    json_text = json.dumps(comparison, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    folder.mkdir(parents=True, exist_ok=True)
    pending: list[tuple[Path, Path]] = []
    try:
        for name, text in (("comparison.json", json_text), ("REPORT.md", report)):
            target = folder / name
            require(not target.is_symlink(), f"拒绝写入符号链接：{target}")
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder,
                                             prefix=f".{name}.", suffix=".tmp", delete=False) as f:
                temporary = Path(f.name)
                pending.append((temporary, target))
                f.write(text)
                f.flush()
                os.fsync(f.fileno())
        for temporary, target in pending:
            temporary.replace(target)
    finally:
        for temporary, _ in pending:
            temporary.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("new_dir", type=Path, help="已完成的新评估目录，须包含 summary.json")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE, help="旧 summary.json（默认掩体轮）")
    parser.add_argument("--output-dir", type=Path, help="报告目录（默认新评估目录；自测应指向临时 work）")
    parser.add_argument("--evaluation-note", action="append", default=[],
                        help="写入报告与 JSON 的本轮核查说明，可重复传入；不替代输入校验")
    args = parser.parse_args(argv)
    baseline = args.baseline.expanduser().resolve()
    folder = args.new_dir.expanduser().resolve()
    output = (args.output_dir or args.new_dir).expanduser().resolve()
    new_path = folder / "summary.json"
    try:
        require(not output.is_relative_to(ROOT / "docs"), "拒绝写历史 docs 报告；请用 --output-dir 指向 work")
        require(output != baseline.parent, "拒绝覆盖 baseline 所在目录；请用 --output-dir 指向独立目录")
        comparison = build_comparison(baseline, new_path, args.evaluation_note)
        # 防止比较期间 summary 被另一个进程更换。
        for meta in (comparison["sources"]["baseline"], comparison["sources"]["new"]):
            require(hashlib.sha256(Path(meta["path"]).read_bytes()).hexdigest() == meta["sha256"],
                    f"输入在比较期间变化：{meta['path']}")
        write_outputs(output, comparison)
    except (InvalidComparison, OSError, KeyError, TypeError, ValueError) as e:
        print(f"比较失败，未生成本次报告：{e}", file=sys.stderr)
        return 2
    label = "历史同输入零差值自测" if comparison["identical_input_self_test"] else "冻结 V4 结果对照"
    print(f"{label}完成：840 局 / 9 组，权重和基础种子一致。")
    print(output / "REPORT.md")
    print(output / "comparison.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
