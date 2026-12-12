"""ROS2 / Nav2 deployment adapter for RMUC 2027 2 Hz PPO Sentry Policy.

Loads either a TorchScript (.ts.pt / .pt) module or a PyTorch ActorCritic
checkpoint/state_dict (.pt), validates the 99-dim tactical observation, runs
deterministic CPU inference (< 2 ms), maps TacticalAction (0..10) to a
structured ROS2/Nav2 command dict, and enforces the R56/R57/R64 restricted-zone
hard safety shield.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .env import (
    ArenaLike,
    MatchConfig,
    TacticalAction,
    _arena_is_passable,
    _semantic_anchor,
    _snap_to_navigable,
    _tunnel_guard_target,
    load_default_arena,
)
from .semantic_queue import (
    SEMANTIC_OBS_DIM,
    SEMANTIC_PAIR_OBS_DIM,
    encode_semantic_context,
    encode_semantic_pair,
)

OBS_DIM = 99
SEMANTIC_POLICY_OBS_DIM = OBS_DIM + SEMANTIC_PAIR_OBS_DIM  # 99 + 32 = 131
NUM_ACTIONS = len(TacticalAction)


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


def export_hybrid_policy_torchscript(
    checkpoint_path: Union[str, Path],
    output_path: Union[str, Path],
    obs_dim: int = SEMANTIC_POLICY_OBS_DIM,
    act_dim: int = NUM_ACTIONS,
    hidden: int = 128,
) -> Path:
    """Export a HybridSemanticActorCritic checkpoint (.pt) to TorchScript."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if "net.0.weight" in state_dict:
        hidden = int(state_dict["net.0.weight"].shape[0])
        obs_dim = int(state_dict["net.0.weight"].shape[1])
    model = HybridSemanticActorCritic(obs_dim=obs_dim, act_dim=act_dim, hidden=hidden)
    model.load_state_dict(state_dict)
    model.eval()
    wrapper = _HybridDeterministicWrapper(model).eval()
    example = torch.zeros((1, obs_dim), dtype=torch.float32)
    scripted = torch.jit.trace(wrapper, example)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    scripted.save(str(out))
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
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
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
        obs_dim: int = OBS_DIM,
        hidden_dim: int = 128,
    ) -> None:
        if team not in ("blue", "red"):
            raise ValueError(f"team must be 'blue' or 'red', got {team!r}")
        self.model_path = Path(model_path)
        self.team = team
        self.arena: ArenaLike = arena if arena is not None else load_default_arena()
        self.config: MatchConfig = config if config is not None else MatchConfig()
        self.obs_dim = int(obs_dim)
        self.is_torchscript = False
        self.is_hybrid = False
        self.model: nn.Module = self._load_model(self.model_path, obs_dim=self.obs_dim, hidden_dim=hidden_dim)

    def _load_model(self, path: Path, obs_dim: int, hidden_dim: int) -> nn.Module:
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        # Try TorchScript first
        try:
            ts_mod = torch.jit.load(str(path), map_location="cpu")
            ts_mod.eval()
            self.is_torchscript = True
            with torch.inference_mode():
                probe = ts_mod(torch.zeros((1, obs_dim), dtype=torch.float32))
                self.is_hybrid = isinstance(probe, torch.Tensor) and probe.shape[-1] == NUM_ACTIONS + 2
            return ts_mod
        except Exception:
            pass

        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        if not isinstance(state_dict, dict):
            raise ValueError(f"Unsupported checkpoint format at {path}")
        # Infer hidden dim from state_dict if present
        if "net.0.weight" in state_dict:
            hidden_dim = int(state_dict["net.0.weight"].shape[0])
            inferred_obs = int(state_dict["net.0.weight"].shape[1])
            if inferred_obs != obs_dim:
                raise ValueError(f"Checkpoint obs_dim={inferred_obs} does not match expected obs_dim={obs_dim}")
        if "offset_head.weight" in state_dict:
            model: nn.Module = HybridSemanticActorCritic(obs_dim=obs_dim, act_dim=NUM_ACTIONS, hidden=hidden_dim)
            self.is_hybrid = True
        else:
            model = ActorCritic(obs_dim=obs_dim, act_dim=NUM_ACTIONS, hidden=hidden_dim)
            self.is_hybrid = False
        model.load_state_dict(state_dict)
        model.eval()
        self.is_torchscript = False
        return model

    def validate_obs(self, obs: Any) -> np.ndarray:
        """Validate that obs is a finite 1D float32 vector of length obs_dim (99)."""
        arr = np.asarray(obs, dtype=np.float32)
        if arr.ndim != 1 or arr.shape[0] != self.obs_dim:
            raise ValueError(f"Expected 1D observation of shape ({self.obs_dim},), got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Observation contains NaN or Inf values")
        return arr

    def is_in_restricted_zone(self, x: float, y: float) -> bool:
        """Check R56 (enemy base), R57 (enemy supply/assembly), and R64 (dart launch)."""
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
        return False

    def apply_safety_shield(self, tx: float, ty: float) -> Tuple[float, float, bool]:
        """Enforce R56/R57/R64 hard safety shield; returns (safe_x, safe_y, applied)."""
        if not self.is_in_restricted_zone(tx, ty):
            return float(tx), float(ty), False

        cx, cy = _semantic_anchor(self.arena, "central_highland", self.team)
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
    def predict_action_and_offset(self, obs: Any) -> Tuple[int, Tuple[float, float]]:
        """Run deterministic CPU inference and return (action_id, (dx_norm, dy_norm))."""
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

        if act == TacticalAction.SWITCH_POSTURE_ATTACK:
            return {
                "tactical_action": act.name,
                "action_id": int(act),
                "goal_xy_m": None,
                "posture": "attack",
                "safety_shield_applied": False,
            }
        if act == TacticalAction.SWITCH_POSTURE_DEFENSE:
            return {
                "tactical_action": act.name,
                "action_id": int(act),
                "goal_xy_m": None,
                "posture": "defense",
                "safety_shield_applied": False,
            }
        if act == TacticalAction.SWITCH_POSTURE_MOVE:
            return {
                "tactical_action": act.name,
                "action_id": int(act),
                "goal_xy_m": None,
                "posture": "move",
                "safety_shield_applied": False,
            }

        if act == TacticalAction.CONTEST_CENTRAL_BUFF:
            raw = _semantic_anchor(self.arena, "central_highland", self.team)
        elif act == TacticalAction.ESCORT_MINING_ROUTE:
            raw = tuple(ctx["ally_he_xy"]) if "ally_he_xy" in ctx else _semantic_anchor(self.arena, "supply", self.team)
        elif act == TacticalAction.HARASS_ENEMY_MINER:
            raw = (
                tuple(ctx["enemy_he_xy"])
                if "enemy_he_xy" in ctx
                else _semantic_anchor(self.arena, "enemy_outpost", self.team)
            )
        elif act == TacticalAction.HOLD_TUNNEL_CHOKE:
            raw = _tunnel_guard_target(self.arena, self.team)
        elif act == TacticalAction.SUPPORT_ALLY:
            raw = (
                tuple(ctx["ally_std_xy"])
                if "ally_std_xy" in ctx
                else _semantic_anchor(self.arena, "central_highland", self.team)
            )
        elif act == TacticalAction.RETREAT_TO_SUPPLY:
            raw = _semantic_anchor(self.arena, "supply", self.team)
        elif act == TacticalAction.DEFEND_OUTPOST:
            raw = _semantic_anchor(self.arena, "outpost", self.team)
        else:
            raw = _semantic_anchor(self.arena, "base", self.team)

        dx_n, dy_n = float(offset_norm[0]), float(offset_norm[1])
        if abs(dx_n) > 1e-6 or abs(dy_n) > 1e-6:
            sign = 1.0 if self.team == "blue" else -1.0
            max_m = max(0.0, float(self.config.semantic_offset_max_m))
            cand_x = float(raw[0]) + sign * max(-1.0, min(1.0, dx_n)) * max_m
            cand_y = float(raw[1]) + sign * max(-1.0, min(1.0, dy_n)) * max_m
            raw = _snap_to_navigable(self.arena, cand_x, cand_y)

        sx, sy, shielded = self.apply_safety_shield(float(raw[0]), float(raw[1]))
        return {
            "tactical_action": act.name,
            "action_id": int(act),
            "goal_xy_m": [sx, sy],
            "offset_norm": [dx_n, dy_n],
            "posture": None,
            "safety_shield_applied": shielded,
        }

    def infer(self, obs: Any, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """End-to-end: validate obs -> deterministic inference -> shielded ROS2/Nav2 command."""
        action_id, offset_norm = self.predict_action_and_offset(obs)
        return self.action_to_command(action_id, context=context, offset_norm=offset_norm)

    def infer_with_semantic_context(
        self,
        base_obs_99: Any,
        semantic_context: Optional[Dict[str, str]],
        context: Optional[Dict[str, Any]] = None,
        next_semantic_context: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Concatenate 99-dim base obs with 32-dim (current+next) radar SemanticQueue context and infer waypoint."""
        base = np.asarray(base_obs_99, dtype=np.float32)
        if base.ndim != 1 or base.shape[0] != OBS_DIM:
            raise ValueError(f"Expected 1D base observation of shape ({OBS_DIM},), got {base.shape}")
        if self.obs_dim == SEMANTIC_POLICY_OBS_DIM:
            full_obs = np.concatenate([base, encode_semantic_pair(semantic_context, next_semantic_context)])
        elif self.obs_dim == OBS_DIM + SEMANTIC_OBS_DIM:
            full_obs = np.concatenate([base, encode_semantic_context(semantic_context)])
        elif self.obs_dim == OBS_DIM:
            full_obs = base
        else:
            raise ValueError(f"Unsupported adapter obs_dim={self.obs_dim} for semantic context inference")
        cmd = self.infer(full_obs, context=context)
        cmd["semantic_context"] = semantic_context
        cmd["next_semantic_context"] = next_semantic_context
        return cmd
