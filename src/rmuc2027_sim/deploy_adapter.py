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
    _tunnel_guard_target,
    load_default_arena,
)
from .semantic_queue import SEMANTIC_OBS_DIM, encode_semantic_context

OBS_DIM = 99
SEMANTIC_POLICY_OBS_DIM = OBS_DIM + SEMANTIC_OBS_DIM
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
        self.model: nn.Module = self._load_model(self.model_path, obs_dim=self.obs_dim, hidden_dim=hidden_dim)

    def _load_model(self, path: Path, obs_dim: int, hidden_dim: int) -> nn.Module:
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {path}")
        # Try TorchScript first
        try:
            ts_mod = torch.jit.load(str(path), map_location="cpu")
            ts_mod.eval()
            self.is_torchscript = True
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
        model = ActorCritic(obs_dim=obs_dim, act_dim=NUM_ACTIONS, hidden=hidden_dim)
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
    def predict_action(self, obs: Any) -> int:
        """Run deterministic CPU inference and return TacticalAction int (0..10)."""
        arr = self.validate_obs(obs)
        t = torch.from_numpy(arr).unsqueeze(0)
        out = self.model(t)
        logits = out[0] if isinstance(out, tuple) else out
        return int(torch.argmax(logits, dim=-1).item())

    def action_to_command(
        self,
        action_id: int,
        context: Optional[Dict[str, Any]] = None,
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

        sx, sy, shielded = self.apply_safety_shield(float(raw[0]), float(raw[1]))
        return {
            "tactical_action": act.name,
            "action_id": int(act),
            "goal_xy_m": [sx, sy],
            "posture": None,
            "safety_shield_applied": shielded,
        }

    def infer(self, obs: Any, context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """End-to-end: validate obs -> deterministic inference -> shielded ROS2/Nav2 command."""
        action_id = self.predict_action(obs)
        return self.action_to_command(action_id, context=context)

    def infer_with_semantic_context(
        self,
        base_obs_99: Any,
        semantic_context: Optional[Dict[str, str]],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Concatenate 99-dim base obs with 16-dim encoded radar SemanticQueue context and infer waypoint."""
        base = np.asarray(base_obs_99, dtype=np.float32)
        if base.ndim != 1 or base.shape[0] != OBS_DIM:
            raise ValueError(f"Expected 1D base observation of shape ({OBS_DIM},), got {base.shape}")
        if self.obs_dim == SEMANTIC_POLICY_OBS_DIM:
            full_obs = np.concatenate([base, encode_semantic_context(semantic_context)])
        elif self.obs_dim == OBS_DIM:
            full_obs = base
        else:
            raise ValueError(f"Unsupported adapter obs_dim={self.obs_dim} for semantic context inference")
        cmd = self.infer(full_obs, context=context)
        cmd["semantic_context"] = semantic_context
        return cmd
