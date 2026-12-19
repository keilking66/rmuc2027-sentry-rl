"""RMUC 2027 雷达语义任务队列与分层决策编码模块。

移植并适配自 ``spdectide``（RMUC-OfflineRL ``rm_rl/radar/semantic_queue.py``）的
确定性语义任务队列引擎，使上层雷达调度器能根据比赛时间、机器人存活/血量、
建筑血量与特殊时间节点动态维护顺序语义任务队列，并将当前激活任务的语义上下文
（tactic / priority / aggression）编码后输入下层 RL 策略模型。
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import threading
from dataclasses import dataclass
from functools import wraps
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# 与 spdectide rm_rl/contracts/messages.py 对齐的 7 类核心战术语义
SEMANTIC_TACTICS: Tuple[str, ...] = (
    "push",      # 推进抢点
    "engage",    # 积极交战 / 追击
    "support",   # 支援队友 / 掩护打符或采矿
    "hold",      # 守点卡位
    "patrol",    # 常规巡逻
    "retreat",   # 撤退补给
    "regroup",   # 重整待命
)

# 5 类优先目标语义
SEMANTIC_PRIORITIES: Tuple[str, ...] = (
    "central_buff",   # 中央高地 / 增益点
    "outpost",        # 前哨站
    "base",           # 基地
    "robots",         # 敌方机器人
    "heavy_disrupt",  # 干扰敌方重装采矿/装弹
)

# 3 类激进程度语义
SEMANTIC_AGGRESSIONS: Tuple[str, ...] = (
    "defensive",  # 保守优先存活
    "balanced",   # 攻防均衡
    "aggressive", # 激进压制
)

_TACTIC_INDEX = {name: i for i, name in enumerate(SEMANTIC_TACTICS)}
_PRIORITY_INDEX = {name: i for i, name in enumerate(SEMANTIC_PRIORITIES)}
_AGGRESSION_INDEX = {name: i for i, name in enumerate(SEMANTIC_AGGRESSIONS)}

# 7 (tactic) + 5 (priority) + 3 (aggression) + 1 (active flag) = 16 维
SEMANTIC_OBS_DIM: int = len(SEMANTIC_TACTICS) + len(SEMANTIC_PRIORITIES) + len(SEMANTIC_AGGRESSIONS) + 1
# 当前任务 (16 维) + 下一个排队预告任务 (16 维) = 32 维
SEMANTIC_PAIR_OBS_DIM: int = SEMANTIC_OBS_DIM * 2
SEMANTIC_SCHEMA_VERSION: str = "rmuc2027_semantic_v1"


def semantic_schema_metadata() -> Dict[str, Any]:
    """Return canonical semantic encoding schema metadata for checkpoint compatibility checks."""
    return {
        "schema_version": SEMANTIC_SCHEMA_VERSION,
        "tactics": list(SEMANTIC_TACTICS),
        "priorities": list(SEMANTIC_PRIORITIES),
        "aggressions": list(SEMANTIC_AGGRESSIONS),
        "slot_dim": SEMANTIC_OBS_DIM,
        "pair_dim": SEMANTIC_PAIR_OBS_DIM,
    }


def validate_semantic_schema(meta: Mapping[str, Any]) -> None:
    """Validate that checkpoint semantic schema matches current encoding order and width."""
    if not isinstance(meta, Mapping):
        raise ValueError(f"Semantic schema must be a mapping, got {type(meta).__name__}")
    expected = semantic_schema_metadata()
    for key in ("schema_version", "tactics", "priorities", "aggressions", "slot_dim", "pair_dim"):
        if meta.get(key) != expected[key]:
            raise ValueError(
                f"Semantic schema mismatch on {key!r}: expected {expected[key]!r}, got {meta.get(key)!r}"
            )

DEFAULT_FALLBACK_CONTEXT: Dict[str, str] = {
    "tactic": "hold",
    "priority": "central_buff",
    "aggression": "balanced",
}


@dataclass(frozen=True)
class QueueProfile:
    max_items: int = 64
    max_depth: int = 8
    max_nodes: int = 128
    max_evidence_gap_ms: int = 1000

    def __post_init__(self) -> None:
        if any(
            type(x) is not int or x <= 0
            for x in (self.max_items, self.max_depth, self.max_nodes, self.max_evidence_gap_ms)
        ):
            raise ValueError("队列容量和证据间隔必须为正整数")


def validate_tactical_context(value: Any) -> Dict[str, str]:
    """校验语义上下文三元组：tactic / priority / aggression。"""
    if not isinstance(value, Mapping):
        raise ValueError("tactical_context 必须为映射类型")
    required = {"tactic", "priority", "aggression"}
    if set(value.keys()) != required:
        raise ValueError(f"tactical_context 字段必须为 {required}")
    tactic = value["tactic"]
    priority = value["priority"]
    aggression = value["aggression"]
    if tactic not in _TACTIC_INDEX:
        raise ValueError(f"未知 tactic: {tactic!r}")
    if priority not in _PRIORITY_INDEX:
        raise ValueError(f"未知 priority: {priority!r}")
    if aggression not in _AGGRESSION_INDEX:
        raise ValueError(f"未知 aggression: {aggression!r}")
    return {"tactic": tactic, "priority": priority, "aggression": aggression}


def encode_semantic_context(context: Optional[Mapping[str, str]]) -> np.ndarray:
    """将当前语义任务上下文编码为固定 16 维 float32 向量供 RL 策略模型消费。"""
    vec = np.zeros(SEMANTIC_OBS_DIM, dtype=np.float32)
    if context is None:
        return vec
    ctx = validate_tactical_context(context)
    off = 0
    vec[off + _TACTIC_INDEX[ctx["tactic"]]] = 1.0
    off += len(SEMANTIC_TACTICS)
    vec[off + _PRIORITY_INDEX[ctx["priority"]]] = 1.0
    off += len(SEMANTIC_PRIORITIES)
    vec[off + _AGGRESSION_INDEX[ctx["aggression"]]] = 1.0
    off += len(SEMANTIC_AGGRESSIONS)
    vec[off] = 1.0
    return vec


def encode_semantic_pair(
    current_context: Optional[Mapping[str, str]],
    next_context: Optional[Mapping[str, str]] = None,
) -> np.ndarray:
    """将当前任务 + 下一个预告任务编码为固定 32 维 float32 向量。"""
    return np.concatenate([
        encode_semantic_context(current_context),
        encode_semantic_context(next_context),
    ])


def _milliseconds(value: Any) -> int:
    if type(value) is not int or value < 0:
        raise ValueError("时间必须为非负整数毫秒")
    return value


def _finite_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(float(value))
    except (OverflowError, ValueError):
        return False


def _serialized(method: Callable) -> Callable:
    @wraps(method)
    def wrapped(self: Any, *args: Any, **kwargs: Any) -> Any:
        with self._lock:
            return method(self, *args, **kwargs)

    return wrapped


def validate_predicate(node: Any, profile: QueueProfile = QueueProfile(), depth: int = 0, budget: Optional[List[int]] = None) -> Dict[str, Any]:
    """校验受限完成条件树（兼容 spdectide SemanticQueue 契约）。"""
    budget = [0] if budget is None else budget
    budget[0] += 1
    if depth > profile.max_depth or budget[0] > profile.max_nodes or not isinstance(node, dict):
        raise ValueError("完成条件超限或结构无效")
    op = node.get("op")
    if op in ("all", "any"):
        if set(node) != {"op", "children"} or not isinstance(node["children"], list) or not node["children"]:
            raise ValueError("all/any 须有非空条件列表")
        for child in node["children"]:
            validate_predicate(child, profile, depth + 1, budget)
    elif op in ("held_for", "accumulated_for"):
        if set(node) != {"op", "predicate", "duration_ms"}:
            raise ValueError("计时条件字段错误")
        _milliseconds(node["duration_ms"])
        validate_predicate(node["predicate"], profile, depth + 1, budget)
    elif op == "elapsed_active":
        if set(node) != {"op", "duration_ms"}:
            raise ValueError("有效执行时间条件字段错误")
        _milliseconds(node["duration_ms"])
    elif op == "evidence":
        if set(node) != {"op", "key", "compare", "value", "tolerance"}:
            raise ValueError("原子条件须完整声明键、比较与容差")
        if not isinstance(node["key"], str) or not node["key"]:
            raise ValueError("原子证据键不能为空")
        if node["compare"] not in ("<", "<=", "==", "!=", ">=", ">"):
            raise ValueError("比较运算非法")
        if type(node["value"]) not in (bool, int, float):
            raise ValueError("仅接受布尔或数值原子")
        if type(node["value"]) is not bool and not _finite_number(node["value"]):
            raise ValueError("原子值非有限")
        if (
            type(node["tolerance"]) not in (int, float)
            or not _finite_number(node["tolerance"])
            or node["tolerance"] < 0
        ):
            raise ValueError("容差非法")
        if type(node["value"]) is bool and (node["compare"] not in ("==", "!=") or node["tolerance"] != 0):
            raise ValueError("布尔状态仅允许无容差相等/不等")
    else:
        raise ValueError(f"不支持的条件操作: {op!r}")
    return copy.deepcopy(node)


class SemanticQueue:
    """按单调时钟推进的确定性语义任务队列，每周期最多完成一项。"""

    def __init__(
        self,
        context_validator: Callable[[Any], Dict[str, str]] = validate_tactical_context,
        profile: QueueProfile = QueueProfile(),
        *,
        generation_callback: Optional[Callable[[Dict[str, Any]], bool]] = None,
    ) -> None:
        self.profile = profile
        self.validate_context = context_validator
        self.generation_callback = generation_callback
        self._lock = threading.RLock()
        self.items: List[Dict[str, Any]] = []
        self.fallback: Optional[Dict[str, str]] = None
        self.queue_id: Optional[str] = None
        self.revision: int = 0
        self.generation: int = 0
        self.index: int = 0
        self.status: str = "empty"
        self.active_ms: int = 0
        self.last_ms: Optional[int] = None
        self.previous_active: bool = False
        self.timers: Dict[str, Tuple[Optional[bool], int]] = {}
        self.events: List[Dict[str, Any]] = []
        self.generation_events: List[Dict[str, Any]] = []
        self.paused_reason: Optional[str] = None
        self._safety_blocked: bool = False

    def _item(self, value: Any) -> Dict[str, Any]:
        required = {
            "item_id",
            "tactical_context",
            "complete_when",
            "min_active_ms",
            "timeout_ms",
            "valid_until_ms",
            "on_timeout",
            "on_invalid",
        }
        if not isinstance(value, dict) or set(value) != required:
            raise ValueError("队列项字段错误")
        if not isinstance(value["item_id"], str) or not value["item_id"]:
            raise ValueError("item_id 不能为空")
        context = self.validate_context(copy.deepcopy(value["tactical_context"]))
        predicate = validate_predicate(value["complete_when"], self.profile)
        _milliseconds(value["min_active_ms"])
        _milliseconds(value["valid_until_ms"])
        if value["timeout_ms"] is not None:
            _milliseconds(value["timeout_ms"])
            if value["timeout_ms"] < value["min_active_ms"]:
                raise ValueError("timeout_ms 不能短于 min_active_ms")
        if value["on_timeout"] not in ("pause", "fallback", "terminate") or value["on_invalid"] not in (
            "pause",
            "fallback",
            "terminate",
        ):
            raise ValueError("异常处理策略须明确")
        return {**copy.deepcopy(value), "tactical_context": context, "complete_when": predicate}

    @_serialized
    def replace(
        self,
        queue_id: str,
        items: Sequence[Dict[str, Any]],
        fallback: Mapping[str, str],
        *,
        expected_revision: int,
    ) -> None:
        if expected_revision != self.revision:
            raise ValueError("队列 revision 冲突")
        if not isinstance(queue_id, str) or not queue_id or not isinstance(items, (list, tuple)) or not 0 < len(items) <= self.profile.max_items:
            raise ValueError("队列身份或容量错误")
        candidate = [self._item(item) for item in items]
        if len({row["item_id"] for row in candidate}) != len(candidate):
            raise ValueError("队列项身份重复")
        final_context = self.validate_context(copy.deepcopy(fallback))
        self.queue_id = queue_id
        self.items = candidate
        self.fallback = final_context
        self.index = 0
        self.revision += 1
        self._activate("queue_replaced")

    def _notify_generation(self, reason: str) -> bool:
        context = self.current_context()
        item_id = self.items[self.index]["item_id"] if self.status == "running" and self.index < len(self.items) else None
        event = {
            "queue_id": self.queue_id,
            "revision": self.revision,
            "generation": self.generation,
            "item_id": item_id,
            "context": copy.deepcopy(context),
            "reason": reason,
            "revoke_previous": True,
        }
        self.generation_events.append(copy.deepcopy(event))
        if self.generation_callback is None:
            return True
        try:
            acknowledged = self.generation_callback(copy.deepcopy(event)) is True
        except Exception as error:
            acknowledged = False
            self.events.append({"state": "generation_callback_error", "reason": type(error).__name__, "generation": self.generation})
        if not acknowledged:
            self.status = "blocked"
            self.paused_reason = "generation_callback_unacknowledged"
            self.events.append({"state": "generation_unacknowledged", "generation": self.generation})
            return False
        return True

    def _activate(self, reason: str = "item_activated") -> None:
        self.generation += 1
        self.status = "running" if self.index < len(self.items) else "ended"
        self.active_ms = 0
        self.timers = {}
        self.previous_active = False
        self.paused_reason = None
        self._notify_generation(reason)

    @_serialized
    def edit(self, operations: List[Dict[str, Any]], *, expected_revision: int) -> None:
        """整批原子编辑未完成队列项；支持 insert / update / delete / reorder。"""
        if expected_revision != self.revision or self.status not in ("running", "paused"):
            raise ValueError("队列 revision 冲突或当前不可编辑")
        if not isinstance(operations, list) or not operations:
            raise ValueError("编辑须为非空列表")
        pending = copy.deepcopy(self.items[self.index :])
        completed_ids = {row["item_id"] for row in self.items[: self.index]}
        current_id = pending[0]["item_id"] if pending else None
        old_current = copy.deepcopy(pending[0]) if pending else None
        was_paused = self.status == "paused"
        for operation in operations:
            if not isinstance(operation, dict):
                raise ValueError("编辑操作非法")
            op = operation.get("op")
            by_id = {row["item_id"]: i for i, row in enumerate(pending)}
            if op == "insert" and set(operation) == {"op", "before_id", "item"}:
                row = self._item(operation["item"])
                if row["item_id"] in by_id or row["item_id"] in completed_ids:
                    raise ValueError("新增项身份重复；重执行需新身份")
                before = operation["before_id"]
                if before is not None and before not in by_id:
                    raise ValueError("插入位置不存在")
                pending.insert(len(pending) if before is None else by_id[before], row)
            elif op == "update" and set(operation) == {"op", "item_id", "item"}:
                target = operation["item_id"]
                row = self._item(operation["item"])
                if target not in by_id or row["item_id"] != target:
                    raise ValueError("更新身份不匹配或项已完成")
                pending[by_id[target]] = row
            elif op == "delete" and set(operation) == {"op", "item_id"}:
                if operation["item_id"] not in by_id:
                    raise ValueError("删除项不存在或已完成")
                pending.pop(by_id[operation["item_id"]])
            elif op == "reorder" and set(operation) == {"op", "item_ids"}:
                order = operation["item_ids"]
                if (
                    not isinstance(order, list)
                    or any(not isinstance(x, str) for x in order)
                    or len(order) != len(set(order))
                    or set(order) != set(by_id)
                ):
                    raise ValueError("重排须完整列出未完成项")
                pending = [pending[by_id[name]] for name in order]
            else:
                raise ValueError("编辑字段或操作不支持")
        if len(pending) > self.profile.max_items:
            raise ValueError("编辑后队列容量超限")
        changed = not pending or old_current is None or pending[0] != old_current
        if current_id is not None and pending and pending[0]["item_id"] != current_id:
            self.events.append({"item_id": current_id, "state": "cancelled", "reason": "edited_current"})
        self.items = self.items[: self.index] + pending
        self.revision += 1
        if changed:
            if was_paused:
                self.active_ms = 0
                self.timers = {}
                self.previous_active = False
                self.generation += 1
                self._notify_generation("paused_current_item_edited")
            else:
                self._activate("current_item_edited")

    def _evaluate(
        self,
        node: Dict[str, Any],
        evidence: Dict[str, Any],
        now_ms: int,
        delta: int,
        path: str = "root",
    ) -> Optional[bool]:
        op = node["op"]
        if op in ("all", "any"):
            values = [self._evaluate(child, evidence, now_ms, delta, f"{path}.{i}") for i, child in enumerate(node["children"])]
            if op == "all":
                return False if False in values else (None if None in values else True)
            return True if True in values else (None if None in values else False)
        if op == "elapsed_active":
            return self.active_ms >= node["duration_ms"]
        if op in ("held_for", "accumulated_for"):
            truth = self._evaluate(node["predicate"], evidence, now_ms, delta, f"{path}.p")
            previous_truth, accumulated = self.timers.get(path, (None, 0))
            if truth is True and previous_truth is True:
                accumulated += delta
            elif op == "held_for":
                accumulated = 0
            self.timers[path] = (truth, accumulated)
            return None if truth is None else bool(accumulated >= node["duration_ms"] and (op == "accumulated_for" or truth))
        wrapped = evidence.get("values", evidence).get(node["key"])
        if not isinstance(wrapped, dict) or set(wrapped) != {"value", "valid", "sample_ms"}:
            return None
        sample = wrapped["sample_ms"]
        if (
            wrapped["valid"] is not True
            or type(sample) is not int
            or sample > now_ms
            or sample < 0
            or now_ms - sample > self.profile.max_evidence_gap_ms
        ):
            return None
        value, expected = wrapped["value"], node["value"]
        if type(value) not in (bool, int, float) or (type(value) is not bool and not _finite_number(value)):
            return None
        if (type(value) is bool) != (type(expected) is bool):
            return None
        diff, tolerance = value - expected, node["tolerance"]
        return {
            "<": diff < -tolerance,
            "<=": diff <= tolerance,
            "==": abs(diff) <= tolerance,
            "!=": abs(diff) > tolerance,
            ">=": diff >= -tolerance,
            ">": diff > tolerance,
        }[node["compare"]]

    @_serialized
    def tick(
        self,
        now_ms: int,
        evidence: Dict[str, Any],
        *,
        active: bool = True,
        safety_blocked: bool = False,
    ) -> Optional[Dict[str, str]]:
        _milliseconds(now_ms)
        if type(active) is not bool or type(safety_blocked) is not bool or not isinstance(evidence, dict):
            raise ValueError("周期参数类型错误")
        if self.last_ms is not None and now_ms < self.last_ms:
            raise ValueError("时钟倒退")
        gap = 0 if self.last_ms is None else now_ms - self.last_ms
        self.last_ms = now_ms
        was_active = self.previous_active
        external_block = safety_blocked or not active
        self.previous_active = not external_block
        if external_block:
            self.timers = {key: (None, total) for key, (_, total) in self.timers.items()}
            if not self._safety_blocked:
                self._safety_blocked = True
                self.generation += 1
                self._notify_generation("safety_or_inactive_block")
            return None
        if self._safety_blocked:
            self._safety_blocked = False
            self.generation += 1
            self.timers = {key: (None, total) for key, (_, total) in self.timers.items()}
            self._notify_generation("safety_or_inactive_cleared")
            if self.status == "blocked":
                return None
        if self.status != "running":
            return self.current_context()
        delta = gap if was_active and gap <= self.profile.max_evidence_gap_ms else 0
        if gap > self.profile.max_evidence_gap_ms:
            self.timers = {key: (None, total) for key, (_, total) in self.timers.items()}
        self.active_ms += delta
        item = self.items[self.index]
        if now_ms >= item["valid_until_ms"]:
            self._fail(item["on_invalid"], "expired", now_ms)
        else:
            truth = self._evaluate(item["complete_when"], evidence, now_ms, delta)
            if truth is True and self.active_ms >= item["min_active_ms"]:
                self.events.append({"item_id": item["item_id"], "state": "completed", "at_ms": now_ms})
                self.index += 1
                self.revision += 1
                self._activate("item_completed")
            elif item["timeout_ms"] is not None and self.active_ms >= item["timeout_ms"]:
                self._fail(item["on_timeout"], "timeout", now_ms)
        return self.current_context()

    def _fail(self, policy: str, reason: str, now_ms: int) -> None:
        self.events.append({"item_id": self.items[self.index]["item_id"], "state": "failed", "reason": reason, "at_ms": now_ms})
        self.status = {"pause": "paused", "fallback": "fallback", "terminate": "terminated"}[policy]
        self.generation += 1
        self.revision += 1
        self.timers = {key: (None, total) for key, (_, total) in self.timers.items()}
        self.paused_reason = reason if self.status == "paused" else None
        self._notify_generation("item_" + reason)

    @_serialized
    def pause(self, now_ms: int, *, expected_revision: int, reason: str = "operator_pause") -> None:
        _milliseconds(now_ms)
        if expected_revision != self.revision or self.status != "running":
            raise ValueError("暂停 revision 冲突或队列当前不可暂停")
        if self.last_ms is not None and now_ms < self.last_ms:
            raise ValueError("时钟倒退")
        self.last_ms = now_ms
        self.status = "paused"
        self.paused_reason = reason
        self.revision += 1
        self.generation += 1
        self.previous_active = False
        self.timers = {key: (None, total) for key, (_, total) in self.timers.items()}
        self._notify_generation("paused")

    @_serialized
    def resume(self, now_ms: int, *, expected_revision: int) -> Optional[Dict[str, str]]:
        _milliseconds(now_ms)
        if expected_revision != self.revision or self.status != "paused":
            raise ValueError("恢复 revision 冲突或队列当前未暂停")
        if self.last_ms is not None and now_ms < self.last_ms:
            raise ValueError("时钟倒退")
        self.last_ms = now_ms
        if self.index >= len(self.items):
            self.status = "ended"
            self.paused_reason = None
            self.revision += 1
            self.generation += 1
            self._notify_generation("paused_queue_ended")
            return self.current_context()
        item = self.items[self.index]
        if now_ms >= item["valid_until_ms"]:
            self.status = "running"
            self._fail(item["on_invalid"], "expired_while_paused", now_ms)
            return self.current_context()
        self.status = "running"
        self.paused_reason = None
        self.revision += 1
        self.generation += 1
        self.previous_active = False
        self.timers = {key: (None, total) for key, (_, total) in self.timers.items()}
        self._notify_generation("resumed")
        return self.current_context()

    @_serialized
    def current_context(self) -> Optional[Dict[str, str]]:
        """仅返回当前激活项或回退语义上下文；队列游标和条件树不暴露给模型。"""
        if self._safety_blocked:
            return None
        if self.status == "running" and self.index < len(self.items):
            return copy.deepcopy(self.items[self.index]["tactical_context"])
        if self.status in ("ended", "fallback") and self.fallback is not None:
            return copy.deepcopy(self.fallback)
        return None

    @_serialized
    def current_item_id(self) -> Optional[str]:
        if self.status == "running" and self.index < len(self.items):
            return self.items[self.index]["item_id"]
        return None

    @_serialized
    def next_context(self) -> Optional[Dict[str, str]]:
        """返回队列中下一个待执行任务的语义上下文（用于提前走位衔接）。"""
        if self._safety_blocked:
            return None
        if self.status == "running" and self.index + 1 < len(self.items):
            return copy.deepcopy(self.items[self.index + 1]["tactical_context"])
        if self.status == "running" and self.fallback is not None:
            return copy.deepcopy(self.fallback)
        return None

    @_serialized
    def next_item_id(self) -> Optional[str]:
        if self.status == "running" and self.index + 1 < len(self.items):
            return self.items[self.index + 1]["item_id"]
        return None

    @_serialized
    def snapshot(self) -> Dict[str, Any]:
        """返回供回放、日志和前端界面展示的完整只读快照。"""
        return {
            "queue_id": self.queue_id,
            "revision": self.revision,
            "generation": self.generation,
            "status": self.status,
            "index": self.index,
            "active_ms": self.active_ms,
            "current_item_id": self.current_item_id(),
            "current_context": self.current_context(),
            "paused_reason": self.paused_reason,
            "items": [
                {
                    "item_id": row["item_id"],
                    "tactical_context": copy.deepcopy(row["tactical_context"]),
                    "state": (
                        "completed"
                        if i < self.index
                        else ("active" if i == self.index and self.status == "running" else ("paused" if i == self.index and self.status == "paused" else "waiting"))
                    ),
                }
                for i, row in enumerate(self.items)
            ],
            "events_count": len(self.events),
            "last_event": copy.deepcopy(self.events[-1]) if self.events else None,
        }


def _ev(key: str, compare: str, value: Any, tolerance: float = 0.0) -> Dict[str, Any]:
    return {"op": "evidence", "key": key, "compare": compare, "value": value, "tolerance": tolerance}


def build_default_rmuc2027_queue(team: str) -> SemanticQueue:
    """构建 RMUC 2027 默认赛程语义任务队列（覆盖时间、打符、前哨站、重装解锁与基地守防）。"""
    q = SemanticQueue()
    items = [
        {
            "item_id": f"{team}_phase1_opening_rune_cover",
            "tactical_context": {"tactic": "engage", "priority": "central_buff", "aggression": "balanced"},
            "complete_when": {
                "op": "any",
                "children": [
                    _ev("own_rune.activated", "==", True, 0),
                    _ev("match.time_s", ">=", 35.0, 0.0),
                    _ev("own_outpost.hp_ratio", "<=", 0.45, 0.0),
                ],
            },
            "min_active_ms": 0,
            "timeout_ms": None,
            "valid_until_ms": 420_000,
            "on_timeout": "fallback",
            "on_invalid": "fallback",
        },
        {
            "item_id": f"{team}_phase2_contest_central",
            "tactical_context": {"tactic": "push", "priority": "central_buff", "aggression": "aggressive"},
            "complete_when": {
                "op": "any",
                "children": [
                    _ev("match.time_s", ">=", 150.0, 0.0),
                    _ev("enemy_outpost.destroyed", "==", True, 0),
                    _ev("own_outpost.hp_ratio", "<=", 0.45, 0.0),
                ],
            },
            "min_active_ms": 0,
            "timeout_ms": None,
            "valid_until_ms": 420_000,
            "on_timeout": "fallback",
            "on_invalid": "fallback",
        },
        {
            "item_id": f"{team}_phase3_disrupt_heavy",
            "tactical_context": {"tactic": "engage", "priority": "heavy_disrupt", "aggression": "aggressive"},
            "complete_when": {
                "op": "any",
                "children": [
                    _ev("match.time_s", ">=", 295.0, 0.0),
                    _ev("enemy_heavy.combat", "==", True, 0),
                    _ev("own_base.hp_ratio", "<=", 0.85, 0.0),
                ],
            },
            "min_active_ms": 0,
            "timeout_ms": None,
            "valid_until_ms": 420_000,
            "on_timeout": "fallback",
            "on_invalid": "fallback",
        },
        {
            "item_id": f"{team}_phase4_endgame_control",
            "tactical_context": {"tactic": "hold", "priority": "base", "aggression": "defensive"},
            "complete_when": _ev("match.time_s", ">=", 420.0, 0.0),
            "min_active_ms": 0,
            "timeout_ms": None,
            "valid_until_ms": 430_000,
            "on_timeout": "fallback",
            "on_invalid": "fallback",
        },
    ]
    q.replace(f"rmuc2027_{team}_default", items, DEFAULT_FALLBACK_CONTEXT, expected_revision=0)
    return q


PRESET_TACTIC_NAMES: Tuple[str, ...] = (
    "central_control",  # 稳健控图流（默认）
    "rush_outpost",     # 吊射位5-6m强拆前哨流
    "defend_counter",   # 守前哨防守反击流
    "anti_heavy",       # 穿洞快攻针对重装流
    "blitz_base",       # 开局直插敌基地侧翼暴力炸鱼流
)


def build_preset_queue(preset: str, team: str = "blue") -> SemanticQueue:
    """构建赛前预置语义任务队列（支持无雷达时哨兵本地独立选包运行，有雷达时可无缝覆盖）。"""
    if preset == "central_control":
        return build_default_rmuc2027_queue(team)

    q = SemanticQueue()
    if preset == "rush_outpost":
        items = [
            {
                "item_id": f"{team}_rush_p1_destroy_outpost",
                "tactical_context": {"tactic": "push", "priority": "outpost", "aggression": "aggressive"},
                "complete_when": {"op": "any", "children": [_ev("enemy_outpost.destroyed", "==", True, 0), _ev("match.time_s", ">=", 120.0, 0.0)]},
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_rush_p2_press_central",
                "tactical_context": {"tactic": "push", "priority": "central_buff", "aggression": "aggressive"},
                "complete_when": {"op": "any", "children": [_ev("match.time_s", ">=", 300.0, 0.0), _ev("own_base.hp_ratio", "<=", 0.85, 0.0)]},
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_rush_p3_endgame_hold",
                "tactical_context": {"tactic": "hold", "priority": "base", "aggression": "balanced"},
                "complete_when": _ev("match.time_s", ">=", 420.0, 0.0),
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 430_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
        ]
    elif preset == "defend_counter":
        items = [
            {
                "item_id": f"{team}_def_p1_hold_outpost",
                "tactical_context": {"tactic": "hold", "priority": "outpost", "aggression": "defensive"},
                "complete_when": {"op": "any", "children": [_ev("enemy_sentry.alive", "==", False, 0), _ev("match.time_s", ">=", 55.0, 0.0)]},
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_def_p2_counter_central",
                "tactical_context": {"tactic": "engage", "priority": "central_buff", "aggression": "balanced"},
                "complete_when": {"op": "any", "children": [_ev("match.time_s", ">=", 270.0, 0.0), _ev("own_base.hp_ratio", "<=", 0.85, 0.0)]},
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_def_p3_base_guard",
                "tactical_context": {"tactic": "hold", "priority": "base", "aggression": "defensive"},
                "complete_when": _ev("match.time_s", ">=", 420.0, 0.0),
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 430_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
        ]
    elif preset == "anti_heavy":
        items = [
            {
                "item_id": f"{team}_anti_p1_harass_heavy",
                "tactical_context": {"tactic": "engage", "priority": "heavy_disrupt", "aggression": "aggressive"},
                "complete_when": {"op": "any", "children": [_ev("enemy_heavy.combat", "==", True, 0), _ev("match.time_s", ">=", 180.0, 0.0)]},
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_anti_p2_escort_and_control",
                "tactical_context": {"tactic": "support", "priority": "robots", "aggression": "balanced"},
                "complete_when": _ev("match.time_s", ">=", 330.0, 0.0),
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_anti_p3_endgame_base",
                "tactical_context": {"tactic": "hold", "priority": "base", "aggression": "defensive"},
                "complete_when": _ev("match.time_s", ">=", 420.0, 0.0),
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 430_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
        ]
    elif preset == "blitz_base":
        items = [
            {
                "item_id": f"{team}_blitz_p1_rear_raid",
                "tactical_context": {"tactic": "push", "priority": "base", "aggression": "aggressive"},
                "complete_when": {
                    "op": "any",
                    "children": [
                        _ev("match.time_s", ">=", 45.0, 0.0),
                        _ev("own_sentry.hp_ratio", "<=", 0.35, 0.0),
                    ],
                },
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_blitz_p2_press_central",
                "tactical_context": {"tactic": "push", "priority": "central_buff", "aggression": "aggressive"},
                "complete_when": {"op": "any", "children": [_ev("match.time_s", ">=", 270.0, 0.0), _ev("own_base.hp_ratio", "<=", 0.85, 0.0)]},
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 420_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
            {
                "item_id": f"{team}_blitz_p3_endgame_push",
                "tactical_context": {"tactic": "push", "priority": "base", "aggression": "aggressive"},
                "complete_when": _ev("match.time_s", ">=", 420.0, 0.0),
                "min_active_ms": 0, "timeout_ms": None, "valid_until_ms": 430_000, "on_timeout": "fallback", "on_invalid": "fallback",
            },
        ]
    else:
        raise ValueError(f"Unknown preset {preset!r}. Expected one of {PRESET_TACTIC_NAMES}")

    q.replace(f"rmuc2027_{team}_{preset}", items, DEFAULT_FALLBACK_CONTEXT, expected_revision=0)
    return q


def export_semantic_queue_dict(queue: SemanticQueue) -> Dict[str, Any]:
    """Export a SemanticQueue definition to a JSON-serializable dictionary (for custom pre-match tactics)."""
    if not queue.items or queue.queue_id is None or queue.fallback is None:
        raise ValueError("Cannot export an empty SemanticQueue.")
    return {
        "schema_version": SEMANTIC_SCHEMA_VERSION,
        "queue_id": queue.queue_id,
        "fallback": copy.deepcopy(queue.fallback),
        "items": copy.deepcopy(queue.items),
    }


def save_semantic_queue_json(queue: SemanticQueue, path: str | Path) -> Path:
    """Save a custom SemanticQueue to a JSON file so operators can author pre-match queues without retraining."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = export_semantic_queue_dict(queue)
    p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


KNOWN_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "match.time_s",
        "own_sentry.alive",
        "own_sentry.hp_ratio",
        "enemy_sentry.alive",
        "enemy_sentry.hp_ratio",
        "own_outpost.hp_ratio",
        "enemy_outpost.destroyed",
        "own_base.hp_ratio",
        "enemy_base.hp_ratio",
        "own_base.armor_open",
        "enemy_base.armor_open",
        "own_rune.activated",
        "own_large_rune.active",
        "enemy_large_rune.active",
        "own_fortress.under_attack",
        "enemy_heavy.combat",
    }
)

_ALLOWED_QUEUE_JSON_KEYS: frozenset[str] = frozenset(
    {
        "schema_version",
        "semantic_schema",
        "queue_id",
        "fallback",
        "items",
    }
)


def _collect_evidence_keys(node: Any, out: List[str]) -> None:
    if not isinstance(node, dict):
        return
    op = node.get("op")
    if op == "evidence" and isinstance(node.get("key"), str):
        out.append(node["key"])
    elif op in ("all", "any") and isinstance(node.get("children"), list):
        for child in node["children"]:
            _collect_evidence_keys(child, out)
    elif op in ("held_for", "accumulated_for"):
        _collect_evidence_keys(node.get("predicate"), out)


def load_semantic_queue_json(
    path: str | Path,
    *,
    allowed_evidence_keys: Optional[Collection[str]] = KNOWN_EVIDENCE_KEYS,
) -> SemanticQueue:
    """Load and validate a custom pre-match SemanticQueue from a JSON file."""
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Semantic queue JSON root must be an object.")
    unknown_keys = sorted(set(data.keys()) - _ALLOWED_QUEUE_JSON_KEYS)
    if unknown_keys:
        raise ValueError(
            f"Unknown top-level key(s) in semantic queue JSON: {unknown_keys}. "
            f"Allowed keys: {sorted(_ALLOWED_QUEUE_JSON_KEYS)}"
        )
    if "items" not in data:
        raise ValueError("Semantic queue JSON must include required top-level key 'items'.")
    if "schema_version" in data:
        ver = data["schema_version"]
        if not isinstance(ver, str) or ver != SEMANTIC_SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported semantic queue schema_version {ver!r}, expected {SEMANTIC_SCHEMA_VERSION!r}"
            )
    if "semantic_schema" in data:
        validate_semantic_schema(data["semantic_schema"])
    if "queue_id" in data:
        raw_qid = data["queue_id"]
        if not isinstance(raw_qid, str) or not raw_qid.strip():
            raise ValueError(
                f"Semantic queue JSON 'queue_id' must be a non-empty string, got {raw_qid!r}"
            )
        queue_id = raw_qid
    else:
        queue_id = p.stem
        if not queue_id:
            raise ValueError("Semantic queue JSON missing 'queue_id' and file stem is empty.")
    items = data["items"]
    fallback = data["fallback"] if "fallback" in data else DEFAULT_FALLBACK_CONTEXT
    q = SemanticQueue()
    q.replace(queue_id, items, fallback, expected_revision=0)
    if allowed_evidence_keys is not None:
        allowed_set = frozenset(allowed_evidence_keys)
        bad_keys: List[str] = []
        for item in q.items:
            keys: List[str] = []
            _collect_evidence_keys(item["complete_when"], keys)
            for k in keys:
                if k not in allowed_set:
                    bad_keys.append(k)
        if bad_keys:
            raise ValueError(
                f"Unknown evidence key(s) in semantic queue JSON: {sorted(set(bad_keys))}. "
                f"Allowed keys: {sorted(allowed_set)}"
            )
    return q


class RadarQueueDirector:
    """事件驱动雷达调度器：按比赛时间、机器人死亡/低血、建筑血量动态维护 SemanticQueue。"""

    def __init__(self, team: str, queue: Optional[SemanticQueue] = None) -> None:
        self.team = team
        self.queue: SemanticQueue = queue if queue is not None else build_default_rmuc2027_queue(team)
        self._event_seq: int = 0
        self._injected_keys: set[str] = set()

    def build_evidence(self, env: Any, now_ms: int) -> Dict[str, Dict[str, Any]]:
        """从正式仿真提取白名单只读证据（时间、机器人血量/存活、建筑血量、小符与重装阶段）。"""
        enemy_team = "red" if self.team == "blue" else "blue"
        own_sentry = env.robots[f"{self.team}_sentry"]
        enemy_sentry = env.robots[f"{enemy_team}_sentry"]
        enemy_heavy = env.robots[f"{enemy_team}_hero_engineer"]

        own_outpost_hp = env.blue_outpost_hp if self.team == "blue" else env.red_outpost_hp
        enemy_outpost_hp = env.red_outpost_hp if self.team == "blue" else env.blue_outpost_hp
        outpost_owner = getattr(env, "outpost_owner", {})
        own_outpost_owned = outpost_owner.get(f"{self.team}_outpost_pos", self.team) == self.team
        enemy_outpost_owned_by_enemy = outpost_owner.get(f"{enemy_team}_outpost_pos", enemy_team) == enemy_team
        own_base_hp = env.blue_base_hp if self.team == "blue" else env.red_base_hp
        enemy_base_hp = env.red_base_hp if self.team == "blue" else env.blue_base_hp

        own_base_open = bool(getattr(env, "base_armor_open", {}).get(self.team, False))
        enemy_base_open = bool(getattr(env, "base_armor_open", {}).get(enemy_team, False))
        own_large_rune = bool(getattr(env, "large_rune_buff_remaining_s", {}).get(self.team, 0.0) > 0.0)
        enemy_large_rune = bool(getattr(env, "large_rune_buff_remaining_s", {}).get(enemy_team, 0.0) > 0.0)
        enemy_cap_own_fortress = bool(
            getattr(env, "fortress_attack_progress_s", {}).get(self.team, 0.0) > 0.0
            and not own_base_open
        )

        def wrap(v: Any) -> Dict[str, Any]:
            return {"value": v, "valid": True, "sample_ms": now_ms}

        return {
            "match.time_s": wrap(float(env.match_time_s)),
            "own_sentry.alive": wrap(bool(own_sentry.alive)),
            "own_sentry.hp_ratio": wrap(float(own_sentry.hp / max(1.0, own_sentry.max_hp))),
            "enemy_sentry.alive": wrap(bool(enemy_sentry.alive)),
            "enemy_sentry.hp_ratio": wrap(float(enemy_sentry.hp / max(1.0, enemy_sentry.max_hp))),
            "own_outpost.hp_ratio": wrap(
                float((own_outpost_hp if own_outpost_owned else 0.0) / max(1.0, env.config.outpost_max_hp))
            ),
            "enemy_outpost.destroyed": wrap(bool((enemy_outpost_hp <= 0.0) or (not enemy_outpost_owned_by_enemy))),
            "own_base.hp_ratio": wrap(float(own_base_hp / max(1.0, env.config.base_max_hp))),
            "enemy_base.hp_ratio": wrap(float(enemy_base_hp / max(1.0, env.config.base_max_hp))),
            "own_base.armor_open": wrap(own_base_open),
            "enemy_base.armor_open": wrap(enemy_base_open),
            "own_rune.activated": wrap(bool(env.rune_activated.get(self.team, False))),
            "own_large_rune.active": wrap(own_large_rune),
            "enemy_large_rune.active": wrap(enemy_large_rune),
            "own_fortress.under_attack": wrap(enemy_cap_own_fortress),
            "enemy_heavy.combat": wrap(bool(enemy_heavy.phase.value == "combat")),
        }

    def _insert_before_current(self, tag: str, item: Dict[str, Any]) -> None:
        if self.queue.status != "running":
            return
        cur_id = self.queue.current_item_id()
        if cur_id is None:
            return
        if cur_id.startswith(f"{self.team}_{tag}_"):
            return
        self._event_seq += 1
        item = copy.deepcopy(item)
        item["item_id"] = f"{self.team}_{tag}_{self._event_seq}"
        self.queue.edit(
            [{"op": "insert", "before_id": cur_id, "item": item}],
            expected_revision=self.queue.revision,
        )

    def step(self, env: Any) -> Optional[Dict[str, str]]:
        """每个决策步触发：处理紧急事件插队 + 推进队列时钟，返回当前语义上下文。"""
        now_ms = int(round(env.match_time_s * 1000.0))
        if self.queue.last_ms is not None and now_ms < self.queue.last_ms:
            now_ms = self.queue.last_ms
        evidence = self.build_evidence(env, now_ms)

        # V10+ 合规观测断联期间严格冻结雷达语义队列推进与动态插队（与部署文档“断联全零”对齐）；V8 兼容模式保留本地推进
        has_comms = (
            (not bool(getattr(env.config, "enable_comms_dropout", False)))
            or bool(getattr(env, "team_has_radar_comms", {"blue": True, "red": True}).get(self.team, True))
        )
        if (not has_comms) and bool(getattr(env.config, "use_v10_compliant_obs", False)):
            return None
        if has_comms:
            # 事件 0：敌方正在占领己方堡垒企图让基地开花，紧急回防基地/堡垒
            if evidence["own_fortress.under_attack"]["value"] and "fortress_emergency" not in self._injected_keys:
                self._injected_keys.add("fortress_emergency")
                self._insert_before_current(
                    "emergency_fortress",
                    {
                        "item_id": "placeholder",
                        "tactical_context": {"tactic": "hold", "priority": "base", "aggression": "aggressive"},
                        "complete_when": {
                            "op": "any",
                            "children": [
                                _ev("own_fortress.under_attack", "==", False, 0),
                                {"op": "elapsed_active", "duration_ms": 15_000},
                            ],
                        },
                        "min_active_ms": 3_000,
                        "timeout_ms": 18_000,
                        "valid_until_ms": 425_000,
                        "on_timeout": "fallback",
                        "on_invalid": "fallback",
                    },
                )

            # 事件 1：己方基地掉血紧急守家（建筑血量触发）
            elif evidence["own_base.hp_ratio"]["value"] < 0.70 and "base_emergency" not in self._injected_keys:
                self._injected_keys.add("base_emergency")
                self._insert_before_current(
                    "emergency_base",
                    {
                        "item_id": "placeholder",
                        "tactical_context": {"tactic": "hold", "priority": "base", "aggression": "defensive"},
                        "complete_when": {"op": "elapsed_active", "duration_ms": 20_000},
                        "min_active_ms": 5_000,
                        "timeout_ms": 25_000,
                        "valid_until_ms": 425_000,
                        "on_timeout": "fallback",
                        "on_invalid": "fallback",
                    },
                )

            # 事件 2：己方哨兵低血量撤退补给（机器人血量触发）
            elif evidence["own_sentry.alive"]["value"] and evidence["own_sentry.hp_ratio"]["value"] < 0.35:
                self._insert_before_current(
                    "low_hp_retreat",
                    {
                        "item_id": "placeholder",
                        "tactical_context": {"tactic": "retreat", "priority": "base", "aggression": "defensive"},
                        "complete_when": {
                            "op": "any",
                            "children": [
                                _ev("own_sentry.hp_ratio", ">=", 0.65, 0.0),
                                {"op": "elapsed_active", "duration_ms": 12_000},
                            ],
                        },
                        "min_active_ms": 2_000,
                        "timeout_ms": 15_000,
                        "valid_until_ms": 425_000,
                        "on_timeout": "fallback",
                        "on_invalid": "fallback",
                    },
                )

            # 事件 3：敌方哨兵阵亡，插入趁势推进窗口（机器人死亡触发）
            elif not evidence["enemy_sentry.alive"]["value"] and "enemy_sentry_down" not in self._injected_keys:
                self._injected_keys.add("enemy_sentry_down")
                self._insert_before_current(
                    "capitalize_ko",
                    {
                        "item_id": "placeholder",
                        "tactical_context": {"tactic": "push", "priority": "outpost", "aggression": "aggressive"},
                        "complete_when": {
                            "op": "any",
                            "children": [
                                _ev("enemy_sentry.alive", "==", True, 0),
                                {"op": "elapsed_active", "duration_ms": 15_000},
                            ],
                        },
                        "min_active_ms": 2_000,
                        "timeout_ms": 20_000,
                        "valid_until_ms": 425_000,
                        "on_timeout": "fallback",
                        "on_invalid": "fallback",
                    },
                )

        return self.queue.tick(now_ms, evidence, active=True, safety_blocked=False)
