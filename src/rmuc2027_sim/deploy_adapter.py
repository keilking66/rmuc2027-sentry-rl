"""ROS2 / Nav2 deployment adapter for RMUC 2027 2 Hz PPO Sentry Policy.

Loads either a TorchScript (.ts.pt / .pt) module or a PyTorch ActorCritic
checkpoint/state_dict (.pt), validates the 99-dim tactical observation, runs
deterministic CPU inference (< 2 ms), maps TacticalAction (0..10) to a
structured ROS2/Nav2 command dict, and enforces the R56/R57/R64 restricted-zone
hard safety shield.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import warnings

import numpy as np
import torch
import torch.nn as nn

from .env import (
    ArenaLike,
    MatchConfig,
    TacticalAction,
    _arena_is_passable,
    _assembly_core_point,
    _semantic_anchor,
    _snap_to_navigable,
    _tunnel_guard_target,
    load_default_arena,
)
from .map_25d import ArenaMap25D
from .semantic_queue import (
    DEFAULT_FALLBACK_CONTEXT,
    SEMANTIC_OBS_DIM,
    SEMANTIC_PAIR_OBS_DIM,
    encode_semantic_context,
    encode_semantic_pair,
    semantic_schema_metadata,
    validate_semantic_schema,
)

OBS_DIM = 99
SEMANTIC_POLICY_OBS_DIM = OBS_DIM + SEMANTIC_PAIR_OBS_DIM  # 99 + 32 = 131
NUM_ACTIONS = len(TacticalAction)
V10_BASE_OBS_DIM = 144
V10_POLICY_OBS_DIM = V10_BASE_OBS_DIM + SEMANTIC_PAIR_OBS_DIM  # 144 + 32 = 176
V11_BASE_OBS_DIM = 156
V11_POLICY_OBS_DIM = V11_BASE_OBS_DIM + SEMANTIC_PAIR_OBS_DIM  # 156 + 32 = 188
V12_BASE_OBS_DIM = 160
V12_POLICY_OBS_DIM = V12_BASE_OBS_DIM + SEMANTIC_PAIR_OBS_DIM  # 160 + 32 = 192
V10_GOAL_DIM = 8
V10_POSTURE_DIM = 3
V12_OUT_DIM = V10_GOAL_DIM + V10_POSTURE_DIM + 2 + 1  # 8 + 3 + 2 + 1 = 14
V10_POSTURE_NAMES: Tuple[str, str, str] = ("move", "attack", "defense")
DEFAULT_V12_GOAL_HYSTERESIS_MARGIN: float = 0.30

_ENEMY_UNIT_INDICES: Tuple[int, ...] = (2, 3, 4)
_NO_COMMS_MASK_OFFSETS: Tuple[int, ...] = (1, 2, 3, 5, 6, 7, 8, 9, 10)


def _sanitize_offset(offset_norm: Sequence[float]) -> Tuple[float, float]:
    """Sanitize non-finite (NaN/Inf) offsets to 0.0 and clip to [-1.0, 1.0]."""
    dx_raw = float(offset_norm[0])
    dy_raw = float(offset_norm[1])
    dx_n = max(-1.0, min(1.0, dx_raw)) if math.isfinite(dx_raw) else 0.0
    dy_n = max(-1.0, min(1.0, dy_raw)) if math.isfinite(dy_raw) else 0.0
    return dx_n, dy_n


def _extract_xy(ctx: Dict[str, Any], key: str) -> Optional[Tuple[float, float]]:
    """Safely extract finite (x, y) coordinates from context dict; returns None if absent or None."""
    val = ctx.get(key)
    if val is None:
        return None
    if not isinstance(val, (tuple, list, np.ndarray)) or len(val) < 2:
        raise ValueError(f"context[{key!r}] must be a 2-element (x, y) sequence or None, got {val!r}")
    x, y = float(val[0]), float(val[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return (x, y)


def mask_obs_for_comms_dropout(
    obs: Any,
    enemy_in_local_vision: Optional[Sequence[bool]] = None,
) -> np.ndarray:
    """Apply RMUC 2027 Option A no-comms masking to a 99-dim or 131-dim observation.

    Preserves allied unit channels and referee-broadcast enemy alive/HP channels
    (unit block offsets +0 and +4) while zeroing out position, heat, ammo, visible,
    and phase one-hot for enemy units (slots 2, 3, 4) outside local <=6.5 m LOS vision.
    """
    arr = np.asarray(obs, dtype=np.float32).copy()
    if arr.ndim != 1 or arr.shape[0] < OBS_DIM:
        raise ValueError(f"Expected 1D observation of length >= {OBS_DIM}, got shape {arr.shape}")
    if enemy_in_local_vision is not None:
        if len(enemy_in_local_vision) != len(_ENEMY_UNIT_INDICES):
            raise ValueError(
                f"enemy_in_local_vision must have length {len(_ENEMY_UNIT_INDICES)}, "
                f"got {len(enemy_in_local_vision)}"
            )
        vis_flags = [bool(v) for v in enemy_in_local_vision]
    else:
        vis_flags = [bool(arr[44 + 11 * u + 7] > 0.5) for u in _ENEMY_UNIT_INDICES]

    for u_idx, in_vis in zip(_ENEMY_UNIT_INDICES, vis_flags):
        if not in_vis:
            base_idx = 44 + 11 * u_idx
            for off in _NO_COMMS_MASK_OFFSETS:
                arr[base_idx + off] = 0.0
    return arr


class ActorCritic(nn.Module):
    """MLP Actor-Critic architecture matching train_v2_long.py checkpoints."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = NUM_ACTIONS, hidden: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, act_dim)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        return self.actor(h), self.critic(h).squeeze(-1)


class HybridSemanticActorCritic(nn.Module):
    """V6 hierarchical Actor-Critic: 131-dim (99 base + 32 semantic) -> discrete action + continuous (dx, dy)."""

    def __init__(
        self,
        obs_dim: int = SEMANTIC_POLICY_OBS_DIM,
        act_dim: int = NUM_ACTIONS,
        hidden: int = 128,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, act_dim)
        self.offset_head = nn.Linear(hidden, 2)
        self.offset_logstd = nn.Parameter(torch.full((2,), -1.0))
        self.critic = nn.Linear(hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor.weight, gain=0.01)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        logits = self.actor(h)
        offset_mean = torch.tanh(self.offset_head(h))
        value = self.critic(h).squeeze(-1)
        return logits, offset_mean, value

    def warm_start_from_99dim(self, checkpoint_path: Union[str, Path]) -> None:
        """Reuse V4/V5 99-dim weights into first 99 input cols + hidden/actor/critic layers."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        src = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        with torch.no_grad():
            if "net.0.weight" in src and src["net.0.weight"].shape[0] == self.net[0].weight.shape[0]:
                k = min(src["net.0.weight"].shape[1], self.net[0].weight.shape[1])
                self.net[0].weight.zero_()
                self.net[0].weight[:, :k].copy_(src["net.0.weight"][:, :k])
                if self.net[0].weight.shape[1] > k:
                    nn.init.normal_(self.net[0].weight[:, k:], mean=0.0, std=0.02)
                self.net[0].bias.copy_(src["net.0.bias"])
            for key in ("net.2.weight", "net.2.bias", "actor.weight", "actor.bias", "critic.weight", "critic.bias"):
                if key in src:
                    target_param = dict(self.named_parameters())[key]
                    if target_param.shape == src[key].shape:
                        target_param.copy_(src[key])


class _HybridDeterministicWrapper(nn.Module):
    """TorchScript export wrapper returning concatenated [logits (11), dx_norm, dy_norm]."""

    def __init__(self, model: HybridSemanticActorCritic) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        logits, offset_mean, _ = self.model(obs)
        return torch.cat([logits, offset_mean], dim=-1)


class DecoupledSemanticActorCritic(nn.Module):
    """V10 decoupled Actor-Critic: 176-dim compliant obs -> tactical goal (8) + posture (3) + offset (dx, dy)."""

    def __init__(
        self,
        obs_dim: int = V10_POLICY_OBS_DIM,
        goal_dim: int = V10_GOAL_DIM,
        posture_dim: int = V10_POSTURE_DIM,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.goal_dim = int(goal_dim)
        self.posture_dim = int(posture_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.goal_head = nn.Linear(hidden, goal_dim)
        self.posture_head = nn.Linear(hidden, posture_dim)
        self.offset_head = nn.Linear(hidden, 2)
        self.offset_logstd = nn.Parameter(torch.full((2,), -0.8))
        self.critic = nn.Linear(hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.goal_head.weight, gain=0.01)
        nn.init.orthogonal_(self.posture_head.weight, gain=0.01)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        goal_logits = self.goal_head(h)
        posture_logits = self.posture_head(h)
        offset_mean = torch.tanh(self.offset_head(h))
        value = self.critic(h).squeeze(-1)
        return goal_logits, posture_logits, offset_mean, value


class _DecoupledDeterministicWrapper(nn.Module):
    """TorchScript export wrapper returning concatenated [goal_logits (8), posture_logits (3), dx_norm, dy_norm]."""

    def __init__(self, model: DecoupledSemanticActorCritic) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        goal_logits, posture_logits, offset_mean, _ = self.model(obs)
        return torch.cat([goal_logits, posture_logits, offset_mean], dim=-1)


class V12PreHealActorCritic(nn.Module):
    """V12 single-model Actor-Critic: 192-dim compliant obs -> goal (8) + posture (3) + offset (2) + pre_heal (1).

    Designed for real-robot deployment as ONE TorchScript file (`[B, 14]` output):
    the model outputs pure tactical intent (goal, posture, offset, pre-heal request), while onboard
    电控 / Nav2 nodes enforce all hardware, cooldown, OOC, and gold safety gates.
    """

    def __init__(
        self,
        obs_dim: int = V12_POLICY_OBS_DIM,
        goal_dim: int = V10_GOAL_DIM,
        posture_dim: int = V10_POSTURE_DIM,
        hidden: int = 256,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.goal_dim = int(goal_dim)
        self.posture_dim = int(posture_dim)
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.goal_head = nn.Linear(hidden, goal_dim)
        self.posture_head = nn.Linear(hidden, posture_dim)
        self.offset_head = nn.Linear(hidden, 2)
        self.offset_logstd = nn.Parameter(torch.full((2,), -0.8))
        self.heal_head = nn.Linear(hidden, 1)
        self.critic = nn.Linear(hidden, 1)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2.0))
                nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.goal_head.weight, gain=0.01)
        nn.init.orthogonal_(self.posture_head.weight, gain=0.01)
        nn.init.zeros_(self.offset_head.weight)
        nn.init.zeros_(self.offset_head.bias)
        nn.init.orthogonal_(self.heal_head.weight, gain=0.01)
        # Start slightly conservative (~15% initial exploration prob) so it discovers profitable pre-heals
        nn.init.constant_(self.heal_head.bias, -1.7)
        nn.init.orthogonal_(self.critic.weight, gain=1.0)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        goal_logits = self.goal_head(h)
        posture_logits = self.posture_head(h)
        offset_mean = torch.tanh(self.offset_head(h))
        heal_logit = self.heal_head(h).squeeze(-1)
        value = self.critic(h).squeeze(-1)
        return goal_logits, posture_logits, offset_mean, heal_logit, value

    def warm_start_from_v11(self, checkpoint_path: Union[str, Path]) -> None:
        """Transfer V11 (188-dim) weights cleanly into V12 (192-dim), aligning [0:156] base & [160:192] semantic."""
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        src = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        with torch.no_grad():
            if "net.0.weight" in src and src["net.0.weight"].shape[0] == self.net[0].weight.shape[0]:
                src_w = src["net.0.weight"]
                if src_w.shape[1] == self.net[0].weight.shape[1]:
                    self.net[0].weight.copy_(src_w)
                elif src_w.shape[1] == V11_POLICY_OBS_DIM and self.net[0].weight.shape[1] == V12_POLICY_OBS_DIM:
                    self.net[0].weight.zero_()
                    self.net[0].weight[:, :V11_BASE_OBS_DIM].copy_(src_w[:, :V11_BASE_OBS_DIM])
                    nn.init.normal_(
                        self.net[0].weight[:, V11_BASE_OBS_DIM:V12_BASE_OBS_DIM], mean=0.0, std=0.02
                    )
                    self.net[0].weight[:, V12_BASE_OBS_DIM:].copy_(src_w[:, V11_BASE_OBS_DIM:])
                self.net[0].bias.copy_(src["net.0.bias"])
            own_params = dict(self.named_parameters())
            for key, sval in src.items():
                if key in ("net.0.weight", "net.0.bias"):
                    continue
                if key in own_params and own_params[key].shape == sval.shape:
                    own_params[key].copy_(sval)


class _V12PreHealDeterministicWrapper(nn.Module):
    """TorchScript export wrapper returning flat [goal_logits(8), posture_logits(3), dx_norm, dy_norm, heal_logit(1)]."""

    def __init__(self, model: V12PreHealActorCritic) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        goal_logits, posture_logits, offset_mean, heal_logit, _ = self.model(obs)
        return torch.cat([goal_logits, posture_logits, offset_mean, heal_logit.unsqueeze(-1)], dim=-1)


def export_v12_policy_torchscript(
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    obs_dim: int = V12_POLICY_OBS_DIM,
    goal_dim: int = V10_GOAL_DIM,
    posture_dim: int = V10_POSTURE_DIM,
    hidden: int = 256,
) -> Path:
    """Export a V12 single-model Pre-Heal checkpoint (.pt) to one TorchScript file ([B, 14] output)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "semantic_schema" in ckpt and ckpt["semantic_schema"] is not None:
        validate_semantic_schema(ckpt["semantic_schema"])
        schema_doc = dict(ckpt["semantic_schema"])
    else:
        schema_doc = semantic_schema_metadata()
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    if "net.0.weight" in state_dict:
        hidden = int(state_dict["net.0.weight"].shape[0])
        obs_dim = int(state_dict["net.0.weight"].shape[1])
    if "goal_head.weight" in state_dict:
        goal_dim = int(state_dict["goal_head.weight"].shape[0])
    if "posture_head.weight" in state_dict:
        posture_dim = int(state_dict["posture_head.weight"].shape[0])
    schema_doc["architecture"] = "decoupled_v12_preheal"
    schema_doc["obs_dim"] = int(obs_dim)
    schema_doc["goal_dim"] = int(goal_dim)
    schema_doc["posture_dim"] = int(posture_dim)
    schema_doc["has_preheal_head"] = True
    model = V12PreHealActorCritic(
        obs_dim=obs_dim, goal_dim=goal_dim, posture_dim=posture_dim, hidden=hidden
    )
    model.load_state_dict(state_dict)
    model.eval()
    wrapper = _V12PreHealDeterministicWrapper(model).eval()
    example = torch.zeros((1, obs_dim), dtype=torch.float32)
    scripted = torch.jit.trace(wrapper, example)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra_files = {
        "semantic_schema.json": json.dumps(schema_doc, sort_keys=True).encode("utf-8"),
    }
    scripted.save(str(out), _extra_files=extra_files)
    return out


def export_v10_policy_torchscript(
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    obs_dim: int = V10_POLICY_OBS_DIM,
    goal_dim: int = V10_GOAL_DIM,
    posture_dim: int = V10_POSTURE_DIM,
    hidden: int = 256,
) -> Path:
    """Export a V10 DecoupledSemanticActorCritic checkpoint (.pt) to TorchScript with embedded schema metadata."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "semantic_schema" in ckpt and ckpt["semantic_schema"] is not None:
        validate_semantic_schema(ckpt["semantic_schema"])
        schema_doc = dict(ckpt["semantic_schema"])
    else:
        schema_doc = semantic_schema_metadata()
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    if "net.0.weight" in state_dict:
        hidden = int(state_dict["net.0.weight"].shape[0])
        obs_dim = int(state_dict["net.0.weight"].shape[1])
    if "goal_head.weight" in state_dict:
        goal_dim = int(state_dict["goal_head.weight"].shape[0])
    if "posture_head.weight" in state_dict:
        posture_dim = int(state_dict["posture_head.weight"].shape[0])
    schema_doc["architecture"] = "decoupled_v11" if int(obs_dim) == V11_POLICY_OBS_DIM else "decoupled_v10"
    schema_doc["obs_dim"] = int(obs_dim)
    schema_doc["goal_dim"] = int(goal_dim)
    schema_doc["posture_dim"] = int(posture_dim)
    model = DecoupledSemanticActorCritic(
        obs_dim=obs_dim, goal_dim=goal_dim, posture_dim=posture_dim, hidden=hidden
    )
    model.load_state_dict(state_dict)
    model.eval()
    wrapper = _DecoupledDeterministicWrapper(model).eval()
    example = torch.zeros((1, obs_dim), dtype=torch.float32)
    scripted = torch.jit.trace(wrapper, example)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra_files = {
        "semantic_schema.json": json.dumps(schema_doc, sort_keys=True).encode("utf-8"),
    }
    scripted.save(str(out), _extra_files=extra_files)
    return out


def export_hybrid_policy_torchscript(
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    obs_dim: int = SEMANTIC_POLICY_OBS_DIM,
    act_dim: int = NUM_ACTIONS,
    hidden: int = 128,
) -> Path:
    """Export a HybridSemanticActorCritic checkpoint (.pt) to TorchScript with embedded semantic_schema.json."""
    if int(act_dim) != NUM_ACTIONS:
        raise ValueError(f"Expected act_dim={NUM_ACTIONS}, got {act_dim}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    schema_doc: Dict[str, Any]
    if isinstance(ckpt, dict) and "semantic_schema" in ckpt and ckpt["semantic_schema"] is not None:
        validate_semantic_schema(ckpt["semantic_schema"])
        schema_doc = dict(ckpt["semantic_schema"])
    else:
        schema_doc = semantic_schema_metadata()
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    if "net.0.weight" in state_dict:
        hidden = int(state_dict["net.0.weight"].shape[0])
        obs_dim = int(state_dict["net.0.weight"].shape[1])
    if "actor.weight" in state_dict:
        inferred_act = int(state_dict["actor.weight"].shape[0])
        if inferred_act != int(act_dim):
            raise ValueError(
                f"Checkpoint act_dim={inferred_act} does not match expected NUM_ACTIONS={NUM_ACTIONS}"
            )
    model = HybridSemanticActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    model.load_state_dict(state_dict)
    model.eval()
    wrapper = _HybridDeterministicWrapper(model).eval()
    example = torch.zeros((1, obs_dim), dtype=torch.float32)
    scripted = torch.jit.trace(wrapper, example)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    extra_files = {
        "semantic_schema.json": json.dumps(schema_doc, sort_keys=True).encode("utf-8"),
    }
    scripted.save(str(out), _extra_files=extra_files)
    return out


class _DeterministicPolicyWrapper(nn.Module):
    """Thin wrapper for clean TorchScript export (obs -> action_logits)."""

    def __init__(self, model: ActorCritic) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        logits, _ = self.model(obs)
        return logits


def export_policy_torchscript(
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    obs_dim: int = OBS_DIM,
    act_dim: int = NUM_ACTIONS,
    hidden: int = 128,
) -> Path:
    """Export an ActorCritic checkpoint (.pt) to a standalone TorchScript file."""
    if int(act_dim) != NUM_ACTIONS:
        raise ValueError(f"Expected act_dim={NUM_ACTIONS}, got {act_dim}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "semantic_schema" in ckpt and ckpt["semantic_schema"] is not None:
        validate_semantic_schema(ckpt["semantic_schema"])
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unsupported checkpoint format at {checkpoint_path}")
    if "net.0.weight" in state_dict:
        hidden = int(state_dict["net.0.weight"].shape[0])
        obs_dim = int(state_dict["net.0.weight"].shape[1])
    if "actor.weight" in state_dict:
        inferred_act = int(state_dict["actor.weight"].shape[0])
        if inferred_act != int(act_dim):
            raise ValueError(
                f"Checkpoint act_dim={inferred_act} does not match expected NUM_ACTIONS={NUM_ACTIONS}"
            )
    model = ActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    model.load_state_dict(state_dict)
    model.eval()

    wrapper = _DeterministicPolicyWrapper(model).eval()
    example = torch.zeros((1, obs_dim), dtype=torch.float32)
    scripted = torch.jit.trace(wrapper, example)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out))
    return out


class SentryPolicyAdapter:
    """Deterministic CPU policy adapter with R56/R57/R64 hard safety shield."""

    def __init__(
        self,
        model_path: Union[str, Path],
        team: str = "blue",
        arena: Optional[ArenaLike] = None,
        config: Optional[MatchConfig] = None,
        obs_dim: Optional[int] = None,
        hidden_dim: int = 128,
    ) -> None:
        if team not in ("blue", "red"):
            raise ValueError(f"team must be 'blue' or 'red', got {team!r}")
        if obs_dim is not None and int(obs_dim) <= 0:
            raise ValueError(f"obs_dim must be a positive int or None, got {obs_dim!r}")
        self.model_path = Path(model_path)
        self.team = team
        raw_arena: ArenaLike = arena if arena is not None else load_default_arena()
        self.config: MatchConfig = config if config is not None else MatchConfig()
        if (
            self.config.enforce_central_obstacle_los_height
            and isinstance(raw_arena, ArenaMap25D)
        ):
            self.arena: ArenaLike = raw_arena.with_central_obstacle_los_height(
                self.config.central_obstacle_min_los_height_m
            )
        else:
            self.arena = raw_arena
        if (
            self.config.enable_central_stairs_nav
            and isinstance(self.arena, ArenaMap25D)
        ):
            self.arena = self.arena.with_central_stairs_nav()
        # Snap arena matching our real sentry chassis limits (no stairs, no §4.4.1 bumpy road)
        snap_arena: ArenaLike = self.arena
        if isinstance(snap_arena, ArenaMap25D):
            if self.config.sentry_block_all_stairs:
                snap_arena = snap_arena.with_stairs_blocked()
            if self.config.sentry_block_bumpy_road:
                snap_arena = snap_arena.with_bumpy_road_blocked()
        self._sentry_snap_arena: ArenaLike = snap_arena
        self.obs_dim: int = int(obs_dim) if obs_dim is not None else OBS_DIM
        self.is_torchscript: bool = False
        self.is_hybrid: bool = False
        self.is_decoupled_v10: bool = False
        self.semantic_schema: Optional[Dict[str, Any]] = None
        self.model: nn.Module = self._load_model(
            self.model_path,
            obs_dim=int(obs_dim) if obs_dim is not None else None,
            hidden_dim=hidden_dim,
        )

    def _load_model(self, path: Path, obs_dim: Optional[int], hidden_dim: int) -> nn.Module:
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")

        # Try TorchScript first; once loaded as TorchScript, NEVER fall through to torch.load.
        extra_files: Dict[str, Any] = {"semantic_schema.json": ""}
        ts_mod: Optional[torch.jit.ScriptModule] = None
        try:
            ts_mod = torch.jit.load(str(path), map_location="cpu", _extra_files=extra_files)
        except Exception:
            ts_mod = None

        if ts_mod is not None:
            ts_mod.eval()
            raw_schema = extra_files.get("semantic_schema.json", "")
            if isinstance(raw_schema, bytes):
                raw_schema = raw_schema.decode("utf-8")
            if raw_schema:
                try:
                    schema_doc = json.loads(raw_schema)
                except Exception as exc:
                    raise ValueError(
                        f"Invalid semantic_schema.json in TorchScript archive {path}: {exc}"
                    ) from exc
                validate_semantic_schema(schema_doc)
                self.semantic_schema = dict(schema_doc)

            inferred_obs: Optional[int] = None
            for pname, param in ts_mod.named_parameters():
                if (
                    pname in ("model.net.0.weight", "net.0.weight")
                    or pname.endswith(".net.0.weight")
                ) and param.ndim == 2:
                    inferred_obs = int(param.shape[1])
                    break

            probe: Any = None
            resolved_obs_dim: Optional[int] = None
            if obs_dim is not None:
                if inferred_obs is not None and inferred_obs != obs_dim:
                    raise ValueError(
                        f"TorchScript obs_dim={inferred_obs} does not match expected obs_dim={obs_dim}"
                    )
                try:
                    with torch.inference_mode():
                        probe = ts_mod(torch.zeros((1, obs_dim), dtype=torch.float32))
                except Exception as exc:
                    raise ValueError(
                        f"TorchScript model at {path} failed probe with obs_dim={obs_dim}: {exc}"
                    ) from exc
                resolved_obs_dim = int(obs_dim)
            else:
                candidates: Tuple[int, ...] = (
                    (inferred_obs,)
                    if inferred_obs is not None
                    else (
                        V12_POLICY_OBS_DIM,
                        V11_POLICY_OBS_DIM,
                        V10_POLICY_OBS_DIM,
                        SEMANTIC_POLICY_OBS_DIM,
                        OBS_DIM,
                        OBS_DIM + SEMANTIC_OBS_DIM,
                    )
                )
                last_exc: Optional[Exception] = None
                for cand_dim in candidates:
                    try:
                        with torch.inference_mode():
                            probe = ts_mod(torch.zeros((1, cand_dim), dtype=torch.float32))
                        resolved_obs_dim = int(cand_dim)
                        break
                    except Exception as exc:
                        last_exc = exc
                if resolved_obs_dim is None or probe is None:
                    raise ValueError(
                        f"Could not auto-detect obs_dim for TorchScript model at {path}: {last_exc}"
                    ) from last_exc

            if isinstance(probe, tuple):
                if not probe or not isinstance(probe[0], torch.Tensor):
                    raise ValueError(f"Unsupported TorchScript tuple output from {path}")
                act_dim_out = int(probe[0].shape[-1])
                if act_dim_out != NUM_ACTIONS:
                    raise ValueError(
                        f"TorchScript act_dim={act_dim_out} does not match expected NUM_ACTIONS={NUM_ACTIONS}"
                    )
                self.is_hybrid = len(probe) == 3
            elif isinstance(probe, torch.Tensor):
                out_dim = int(probe.shape[-1])
                arch_tag = str((self.semantic_schema or {}).get("architecture", ""))
                if arch_tag == "decoupled_v12_preheal" or (
                    out_dim == V12_OUT_DIM and resolved_obs_dim == V12_POLICY_OBS_DIM
                ):
                    self.is_v12_preheal = True
                    self.is_decoupled_v10 = True
                    self.is_hybrid = True
                elif arch_tag in ("decoupled_v10", "decoupled_v11") or (
                    out_dim == V10_GOAL_DIM + V10_POSTURE_DIM + 2
                    and resolved_obs_dim in (V10_POLICY_OBS_DIM, V11_POLICY_OBS_DIM)
                ):
                    self.is_v12_preheal = False
                    self.is_decoupled_v10 = True
                    self.is_hybrid = True
                elif out_dim == NUM_ACTIONS + 2:
                    self.is_hybrid = True
                elif out_dim == NUM_ACTIONS:
                    self.is_hybrid = False
                else:
                    raise ValueError(
                        f"TorchScript output dim={out_dim} does not match expected "
                        f"NUM_ACTIONS={NUM_ACTIONS} or hybrid {NUM_ACTIONS + 2}"
                    )
            else:
                raise ValueError(f"Unsupported TorchScript output type: {type(probe).__name__}")

            self.obs_dim = resolved_obs_dim
            self.is_torchscript = True
            if self.semantic_schema is None and self.obs_dim > OBS_DIM:
                warnings.warn(
                    f"TorchScript semantic model {path.name} has no embedded semantic_schema.json; "
                    "loading in backward-compatible legacy mode.",
                    UserWarning,
                    stacklevel=3,
                )
            return ts_mod

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "semantic_schema" in ckpt and ckpt["semantic_schema"] is not None:
            validate_semantic_schema(ckpt["semantic_schema"])
            self.semantic_schema = dict(ckpt["semantic_schema"])
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported checkpoint format at {path}")

        inferred_obs_pt: Optional[int] = None
        if "net.0.weight" in state_dict:
            hidden_dim = int(state_dict["net.0.weight"].shape[0])
            inferred_obs_pt = int(state_dict["net.0.weight"].shape[1])

        if obs_dim is None:
            if inferred_obs_pt is not None:
                resolved_obs_dim = inferred_obs_pt
            elif isinstance(ckpt, dict) and isinstance(ckpt.get("obs_dim"), int):
                resolved_obs_dim = int(ckpt["obs_dim"])
            else:
                raise ValueError(f"Could not auto-detect obs_dim from checkpoint at {path}")
        else:
            resolved_obs_dim = int(obs_dim)
            if inferred_obs_pt is not None and inferred_obs_pt != resolved_obs_dim:
                raise ValueError(
                    f"Checkpoint obs_dim={inferred_obs_pt} does not match expected obs_dim={resolved_obs_dim}"
                )

        if "goal_head.weight" in state_dict and "posture_head.weight" in state_dict:
            goal_dim_pt = int(state_dict["goal_head.weight"].shape[0])
            posture_dim_pt = int(state_dict["posture_head.weight"].shape[0])
            if "heal_head.weight" in state_dict:
                model: nn.Module = V12PreHealActorCritic(
                    obs_dim=resolved_obs_dim,
                    goal_dim=goal_dim_pt,
                    posture_dim=posture_dim_pt,
                    hidden=hidden_dim,
                )
                self.is_v12_preheal = True
            else:
                model = DecoupledSemanticActorCritic(
                    obs_dim=resolved_obs_dim,
                    goal_dim=goal_dim_pt,
                    posture_dim=posture_dim_pt,
                    hidden=hidden_dim,
                )
                self.is_v12_preheal = False
            self.is_decoupled_v10 = True
            self.is_hybrid = True
        elif "offset_head.weight" in state_dict:
            if "actor.weight" in state_dict:
                inferred_act = int(state_dict["actor.weight"].shape[0])
                if inferred_act != NUM_ACTIONS:
                    raise ValueError(
                        f"Checkpoint act_dim={inferred_act} does not match expected NUM_ACTIONS={NUM_ACTIONS}"
                    )
            model = HybridSemanticActorCritic(
                obs_dim=resolved_obs_dim, act_dim=NUM_ACTIONS, hidden=hidden_dim
            )
            self.is_hybrid = True
        else:
            if "actor.weight" in state_dict:
                inferred_act = int(state_dict["actor.weight"].shape[0])
                if inferred_act != NUM_ACTIONS:
                    raise ValueError(
                        f"Checkpoint act_dim={inferred_act} does not match expected NUM_ACTIONS={NUM_ACTIONS}"
                    )
            model = ActorCritic(obs_dim=resolved_obs_dim, act_dim=NUM_ACTIONS, hidden=hidden_dim)
            self.is_hybrid = False
        model.load_state_dict(state_dict)
        model.eval()
        self.obs_dim = resolved_obs_dim
        self.is_torchscript = False
        return model

    def validate_obs(self, obs: Any) -> np.ndarray:
        """Validate that obs is a finite 1D float32 vector of length obs_dim."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.obs_dim:
            raise ValueError(f"Expected 1D observation of shape ({self.obs_dim},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Observation contains NaN or Inf values")
        return arr

    def _safe_central_point(self) -> Tuple[float, float]:
        """Central Highland contesting anchor guaranteed outside both R57 Assembly Restricted Zones."""
        if self.config.enable_assembly_restricted_zone and isinstance(self.arena, ArenaMap25D):
            cy = 0.5 * (self.arena.y_min + self.arena.y_max)
            if self.team == "blue":
                return _snap_to_navigable(self.arena, 2.20, 2.40)
            return _snap_to_navigable(self.arena, -2.20, 2.0 * cy - 2.40)
        return _semantic_anchor(self.arena, "central_highland", self.team)

    def is_in_restricted_zone(self, x: float, y: float) -> bool:
        """Check R56 (enemy base), R57 (enemy supply/workbench/assembly), and R64 (dart launch)."""
        eb_x, eb_y = _semantic_anchor(self.arena, "enemy_base", self.team)
        if math.hypot(x - eb_x, y - eb_y) < self.config.restricted_base_radius_m:
            return True
        es_x, es_y = _semantic_anchor(self.arena, "enemy_supply", self.team)
        if math.hypot(x - es_x, y - es_y) < self.config.restricted_supply_radius_m:
            return True
        ew_x, ew_y = _semantic_anchor(self.arena, "enemy_workbench", self.team)
        if math.hypot(x - ew_x, y - ew_y) < self.config.restricted_supply_radius_m:
            return True
        for d_name in ("dart_launch", "enemy_dart_launch"):
            dx, dy = _semantic_anchor(self.arena, d_name, self.team)
            if math.hypot(x - dx, y - dy) < self.config.restricted_dart_radius_m:
                return True
        if self.config.enable_assembly_restricted_zone:
            other = "red" if self.team == "blue" else "blue"
            ax, ay = _assembly_core_point(self.arena, other)
            if math.hypot(x - ax, y - ay) < self.config.restricted_assembly_radius_m:
                return True
        return False

    def apply_safety_shield(self, tx: float, ty: float) -> Tuple[float, float, bool]:
        """Enforce R56/R57/R64 hard safety shield; returns (safe_x, safe_y, applied)."""
        if not self.is_in_restricted_zone(tx, ty):
            return float(tx), float(ty), False

        cx, cy = self._safe_central_point()
        dx, dy = cx - tx, cy - ty
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            return float(cx), float(cy), True
        ux, uy = dx / dist, dy / dist
        for step in (2.0, 3.0, 4.0, 5.5):
            nx, ny = tx + ux * step, ty + uy * step
            if not self.is_in_restricted_zone(nx, ny) and _arena_is_passable(self.arena, nx, ny):
                return float(nx), float(ny), True
        return float(cx), float(cy), True

    @torch.inference_mode()
    def predict_v12_action(
        self,
        obs: Any,
        prev_goal: Optional[int] = None,
        goal_hysteresis_margin: float = 0.0,
    ) -> Tuple[int, int, Tuple[float, float], bool]:
        """Run deterministic CPU inference for a V12 Pre-Heal model -> (goal_id, posture_id, (dx, dy), pre_heal).

        When `goal_hysteresis_margin > 0.0` and `prev_goal` is given, applies Schmitt-trigger logit hysteresis
        (keeps `prev_goal` unless best alternative exceeds `goal_logits[prev_goal]` by >= margin).
        """
        from .env import apply_goal_logit_hysteresis

        arr = self.validate_obs(obs)
        t = torch.from_numpy(arr).unsqueeze(0)
        out = self.model(t)
        if isinstance(out, tuple) and len(out) == 5:
            goal_logits, posture_logits, offset_mean, heal_logit, _ = out
            g_id = (
                apply_goal_logit_hysteresis(goal_logits[0].cpu().numpy(), prev_goal, goal_hysteresis_margin)
                if goal_hysteresis_margin > 0.0 and prev_goal is not None
                else int(torch.argmax(goal_logits, dim=-1).item())
            )
            return (
                g_id,
                int(torch.argmax(posture_logits, dim=-1).item()),
                (float(offset_mean[0, 0].item()), float(offset_mean[0, 1].item())),
                bool(float(heal_logit[0].item()) > 0.0),
            )
        if isinstance(out, torch.Tensor) and out.shape[-1] == V12_OUT_DIM:
            goal_logits = out[:, :V10_GOAL_DIM]
            posture_logits = out[:, V10_GOAL_DIM : V10_GOAL_DIM + V10_POSTURE_DIM]
            dx_n = float(out[0, V10_GOAL_DIM + V10_POSTURE_DIM].item())
            dy_n = float(out[0, V10_GOAL_DIM + V10_POSTURE_DIM + 1].item())
            heal_logit = float(out[0, V10_GOAL_DIM + V10_POSTURE_DIM + 2].item())
            g_id = (
                apply_goal_logit_hysteresis(goal_logits[0].cpu().numpy(), prev_goal, goal_hysteresis_margin)
                if goal_hysteresis_margin > 0.0 and prev_goal is not None
                else int(torch.argmax(goal_logits, dim=-1).item())
            )
            return (
                g_id,
                int(torch.argmax(posture_logits, dim=-1).item()),
                (dx_n, dy_n),
                bool(heal_logit > 0.0),
            )
        g_id, p_id, off = self.predict_v10_action(obs)
        return g_id, p_id, off, False

    @torch.inference_mode()
    def predict_v10_action(self, obs: Any) -> Tuple[int, int, Tuple[float, float]]:
        """Run deterministic CPU inference for a V10/V11/V12 decoupled model -> (goal_id, posture_id, (dx_norm, dy_norm))."""
        arr = self.validate_obs(obs)
        t = torch.from_numpy(arr).unsqueeze(0)
        out = self.model(t)
        if isinstance(out, tuple) and len(out) in (4, 5):
            goal_logits, posture_logits, offset_mean = out[0], out[1], out[2]
            dx_n = float(offset_mean[0, 0].item())
            dy_n = float(offset_mean[0, 1].item())
            return (
                int(torch.argmax(goal_logits, dim=-1).item()),
                int(torch.argmax(posture_logits, dim=-1).item()),
                (dx_n, dy_n),
            )
        if isinstance(out, torch.Tensor) and out.shape[-1] in (V10_GOAL_DIM + V10_POSTURE_DIM + 2, V12_OUT_DIM):
            goal_logits = out[:, :V10_GOAL_DIM]
            posture_logits = out[:, V10_GOAL_DIM : V10_GOAL_DIM + V10_POSTURE_DIM]
            dx_n = float(out[0, V10_GOAL_DIM + V10_POSTURE_DIM].item())
            dy_n = float(out[0, V10_GOAL_DIM + V10_POSTURE_DIM + 1].item())
            return (
                int(torch.argmax(goal_logits, dim=-1).item()),
                int(torch.argmax(posture_logits, dim=-1).item()),
                (dx_n, dy_n),
            )
        raise ValueError("predict_v10_action called on a non-V10 policy model")

    @torch.inference_mode()
    def predict_action_and_offset(self, obs: Any) -> Tuple[int, Tuple[float, float]]:
        """Run deterministic CPU inference and return (action_id, (dx_norm, dy_norm))."""
        if self.is_decoupled_v10:
            goal_id, _, offset = self.predict_v10_action(obs)
            return goal_id, offset
        arr = self.validate_obs(obs)
        t = torch.from_numpy(arr).unsqueeze(0)
        out = self.model(t)
        if isinstance(out, tuple) and len(out) == 3:
            logits, offset_mean, _ = out
            dx_n = float(offset_mean[0, 0].item())
            dy_n = float(offset_mean[0, 1].item())
            return int(torch.argmax(logits, dim=-1).item()), (dx_n, dy_n)
        if isinstance(out, torch.Tensor) and self.is_hybrid and out.shape[-1] == NUM_ACTIONS + 2:
            logits = out[:, :NUM_ACTIONS]
            dx_n = float(out[0, NUM_ACTIONS].item())
            dy_n = float(out[0, NUM_ACTIONS + 1].item())
            return int(torch.argmax(logits, dim=-1).item()), (dx_n, dy_n)
        logits = out[0] if isinstance(out, tuple) else out
        return int(torch.argmax(logits, dim=-1).item()), (0.0, 0.0)

    @torch.inference_mode()
    def predict_action(self, obs: Any) -> int:
        """Run deterministic CPU inference and return TacticalAction int (0..10)."""
        act_id, _ = self.predict_action_and_offset(obs)
        return act_id

    def action_to_command(
        self,
        action_id: int,
        context: Optional[Dict[str, Any]] = None,
        offset_norm: Tuple[float, float] = (0.0, 0.0),
    ) -> Dict[str, Any]:
        """Map TacticalAction (0..10) to a ROS2/Nav2-friendly command dict with safety shield."""
        act = TacticalAction(int(action_id))
        ctx = context or {}
        dx_n, dy_n = _sanitize_offset(offset_norm)

        if act == TacticalAction.SWITCH_POSTURE_ATTACK:
            return {
                "tactical_action": act.name,
                "action_id": int(act),
                "goal_xy_m": None,
                "offset_norm": [dx_n, dy_n],
                "posture": "attack",
                "safety_shield_applied": False,
            }
        if act == TacticalAction.SWITCH_POSTURE_DEFENSE:
            return {
                "tactical_action": act.name,
                "action_id": int(act),
                "goal_xy_m": None,
                "offset_norm": [dx_n, dy_n],
                "posture": "defense",
                "safety_shield_applied": False,
            }
        if act == TacticalAction.SWITCH_POSTURE_MOVE:
            return {
                "tactical_action": act.name,
                "action_id": int(act),
                "goal_xy_m": None,
                "offset_norm": [dx_n, dy_n],
                "posture": "move",
                "safety_shield_applied": False,
            }

        other = "red" if self.team == "blue" else "blue"
        pre_shielded = False

        if act == TacticalAction.CONTEST_CENTRAL_BUFF:
            raw = self._safe_central_point()
        elif act == TacticalAction.ESCORT_MINING_ROUTE:
            ally_he_xy = _extract_xy(ctx, "ally_he_xy")
            raw = ally_he_xy if ally_he_xy is not None else _semantic_anchor(self.arena, "supply", self.team)
        elif act == TacticalAction.HARASS_ENEMY_MINER:
            enemy_he_xy = _extract_xy(ctx, "enemy_he_xy")
            if enemy_he_xy is not None:
                if self.is_in_restricted_zone(enemy_he_xy[0], enemy_he_xy[1]):
                    raw = _semantic_anchor(self.arena, "resource_pickup", other)
                    pre_shielded = True
                else:
                    raw = enemy_he_xy
            else:
                raw = _semantic_anchor(self.arena, "resource_pickup", other)
        elif act == TacticalAction.HOLD_TUNNEL_CHOKE:
            raw = _tunnel_guard_target(self.arena, self.team)
        elif act == TacticalAction.SUPPORT_ALLY:
            ally_std_xy = _extract_xy(ctx, "ally_std_xy")
            raw = (
                ally_std_xy
                if ally_std_xy is not None
                else _semantic_anchor(self.arena, "central_highland", self.team)
            )
        elif act == TacticalAction.RETREAT_TO_SUPPLY:
            raw = _semantic_anchor(self.arena, "supply", self.team)
        elif act == TacticalAction.DEFEND_OUTPOST:
            raw = _semantic_anchor(self.arena, "outpost", self.team)
        else:
            raw = _semantic_anchor(self.arena, "base", self.team)

        # Parity with env._resolve_tactical_target + env._apply_sentry_action:
        # 1) Shield raw target first
        sx, sy, shielded1 = self.apply_safety_shield(float(raw[0]), float(raw[1]))
        shielded = pre_shielded or shielded1

        # 2) Apply clipped offset & snap to navigable (including zero-offset impassable snap), then re-shield
        if abs(dx_n) > 1e-6 or abs(dy_n) > 1e-6:
            sign = 1.0 if self.team == "blue" else -1.0
            max_m = max(0.0, float(self.config.semantic_offset_max_m))
            cand_x = sx + sign * dx_n * max_m
            cand_y = sy + sign * dy_n * max_m
            snapped = _snap_to_navigable(self._sentry_snap_arena, cand_x, cand_y)
            sx, sy, shielded2 = self.apply_safety_shield(float(snapped[0]), float(snapped[1]))
            shielded = shielded or shielded2
        elif not _arena_is_passable(self.arena, sx, sy):
            snapped = _snap_to_navigable(self.arena, sx, sy)
            sx, sy, shielded2 = self.apply_safety_shield(float(snapped[0]), float(snapped[1]))
            shielded = shielded or shielded2

        return {
            "tactical_action": act.name,
            "action_id": int(act),
            "goal_xy_m": [sx, sy],
            "offset_norm": [dx_n, dy_n],
            "posture": None,
            "safety_shield_applied": shielded,
        }

    def infer(
        self,
        obs: Any,
        context: Optional[Dict[str, Any]] = None,
        *,
        prev_goal: Optional[int] = None,
        goal_hysteresis_margin: Optional[float] = None,
    ) -> Dict[str, Any]:
        """End-to-end: validate obs -> deterministic inference -> shielded ROS2/Nav2 command."""
        if getattr(self, "is_v12_preheal", False):
            eff_margin = (
                DEFAULT_V12_GOAL_HYSTERESIS_MARGIN
                if (goal_hysteresis_margin is None and prev_goal is not None)
                else float(goal_hysteresis_margin or 0.0)
            )
            goal_id, posture_id, offset_norm, pre_heal = self.predict_v12_action(
                obs,
                prev_goal=prev_goal,
                goal_hysteresis_margin=eff_margin,
            )
            cmd = self.action_to_command(goal_id, context=context, offset_norm=offset_norm)
            cmd["posture"] = V10_POSTURE_NAMES[int(posture_id) % 3]
            cmd["request_remote_heal"] = bool(pre_heal)
            return cmd
        if self.is_decoupled_v10:
            goal_id, posture_id, offset_norm = self.predict_v10_action(obs)
            cmd = self.action_to_command(goal_id, context=context, offset_norm=offset_norm)
            cmd["posture"] = V10_POSTURE_NAMES[int(posture_id) % 3]
            return cmd
        action_id, offset_norm = self.predict_action_and_offset(obs)
        return self.action_to_command(action_id, context=context, offset_norm=offset_norm)

    def infer_with_semantic_context(
        self,
        base_obs_99: Any,
        semantic_context: Optional[Dict[str, str]],
        context: Optional[Dict[str, Any]] = None,
        next_semantic_context: Optional[Dict[str, str]] = None,
        *,
        prev_goal: Optional[int] = None,
        goal_hysteresis_margin: Optional[float] = None,
        comms_lost: bool = False,
    ) -> Dict[str, Any]:
        """Concatenate base obs (99-dim legacy, 144-dim V10, 156-dim V11, or 160-dim V12) with 32-dim radar SemanticQueue context and infer."""
        base = np.asarray(base_obs_99, dtype=np.float32)
        if self.obs_dim == V12_POLICY_OBS_DIM:
            expected_base = V12_BASE_OBS_DIM
        elif self.obs_dim == V11_POLICY_OBS_DIM:
            expected_base = V11_BASE_OBS_DIM
        elif self.is_decoupled_v10:
            expected_base = V10_BASE_OBS_DIM
        else:
            expected_base = OBS_DIM
        if base.ndim != 1 or base.shape[0] != expected_base:
            raise ValueError(f"Expected 1D base observation of shape ({expected_base},), got {base.shape}")
        eff_semantic_context = (
            None
            if comms_lost
            else (dict(DEFAULT_FALLBACK_CONTEXT) if semantic_context is None else semantic_context)
        )
        if self.obs_dim in (V12_POLICY_OBS_DIM, V11_POLICY_OBS_DIM, V10_POLICY_OBS_DIM, SEMANTIC_POLICY_OBS_DIM):
            sem_vec = (
                np.zeros(SEMANTIC_PAIR_OBS_DIM, dtype=np.float32)
                if comms_lost
                else encode_semantic_pair(eff_semantic_context, next_semantic_context)
            )
            full_obs = np.concatenate([base, sem_vec])
        elif self.obs_dim == OBS_DIM + SEMANTIC_OBS_DIM:
            sem_vec = (
                np.zeros(SEMANTIC_OBS_DIM, dtype=np.float32)
                if comms_lost
                else encode_semantic_context(eff_semantic_context)
            )
            full_obs = np.concatenate([base, sem_vec])
        elif self.obs_dim == OBS_DIM:
            full_obs = base
        else:
            raise ValueError(f"Unsupported adapter obs_dim={self.obs_dim} for semantic context inference")
        cmd = self.infer(
            full_obs,
            context=context,
            prev_goal=prev_goal,
            goal_hysteresis_margin=goal_hysteresis_margin,
        )
        cmd["semantic_context"] = eff_semantic_context
        cmd["next_semantic_context"] = None if comms_lost else next_semantic_context
        return cmd
