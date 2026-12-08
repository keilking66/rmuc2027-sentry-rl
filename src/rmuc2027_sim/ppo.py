"""Self-contained PPO trainer for RMUC 2027 layered 2 Hz sentry RL.

Uses PyTorch when available, with a clean pure-NumPy Actor-Critic fallback so
the training loop and unit tests run out-of-the-box in minimal environments.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .env import RMUC2027SentryEnv
from .opponents import OpponentPool

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim

    HAS_TORCH = True
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    optim = None  # type: ignore[assignment]
    HAS_TORCH = False


@dataclass
class PPOConfig:
    """PPO hyperparameters time-aligned to 2 Hz decision stepping.

    With decision_dt = 0.5s (2 Hz), gamma = 0.99 gives an effective horizon
    of ~1 / (1 - 0.99) = 100 steps = ~50 seconds of tactical lookahead.
    """

    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    rollout_steps: int = 128
    epochs: int = 4
    minibatch_size: int = 32
    hidden_dim: int = 64
    seed: int = 0


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE) and value targets."""
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(T)):
        next_non_terminal = 1.0 - float(dones[t])
        next_val = last_value if t == T - 1 else float(values[t + 1])
        delta = float(rewards[t]) + gamma * next_val * next_non_terminal - float(values[t])
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values.astype(np.float32)
    return advantages, returns


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


class _NumpyActorCritic:
    """Lightweight pure-NumPy MLP Actor-Critic fallback when PyTorch is absent."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        scale1 = np.sqrt(2.0 / obs_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        self.w1 = (rng.standard_normal((obs_dim, hidden_dim)) * scale1).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.w_pi = (rng.standard_normal((hidden_dim, act_dim)) * scale2 * 0.1).astype(np.float32)
        self.b_pi = np.zeros(act_dim, dtype=np.float32)
        self.w_v = (rng.standard_normal((hidden_dim, 1)) * scale2 * 0.1).astype(np.float32)
        self.b_v = np.zeros(1, dtype=np.float32)

    def forward(self, obs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = np.tanh(obs @ self.w1 + self.b1)
        logits = h @ self.w_pi + self.b_pi
        values = (h @ self.w_v + self.b_v).squeeze(-1)
        return logits, values, h

    def act(self, obs: np.ndarray, rng: np.random.Generator) -> Tuple[int, float, float]:
        logits, val, _ = self.forward(obs[None, :])
        probs = _softmax(logits[0])
        action = int(rng.choice(len(probs), p=probs))
        log_prob = float(np.log(max(probs[action], 1e-8)))
        return action, log_prob, float(val[0])

    def update_batch(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        old_log_probs: np.ndarray,
        advantages: np.ndarray,
        returns: np.ndarray,
        cfg: PPOConfig,
    ) -> Dict[str, float]:
        N = obs.shape[0]
        logits, values, h = self.forward(obs)
        probs = _softmax(logits)
        chosen_probs = np.clip(probs[np.arange(N), actions], 1e-8, 1.0)
        log_probs = np.log(chosen_probs)
        ratios = np.exp(log_probs - old_log_probs)

        surr1 = ratios * advantages
        surr2 = np.clip(ratios, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantages
        policy_loss = -float(np.mean(np.minimum(surr1, surr2)))
        value_loss = 0.5 * float(np.mean((values - returns) ** 2))
        entropy = -float(np.mean(np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1)))

        # Clipped surrogate gradient wrt logits
        unclipped_better = (surr1 <= surr2).astype(np.float32)
        d_logp = -(unclipped_better * ratios * advantages) / N
        one_hot = np.zeros_like(probs)
        one_hot[np.arange(N), actions] = 1.0
        d_logits = d_logp[:, None] * (one_hot - probs)

        d_values = (cfg.vf_coef * (values - returns) / N)[:, None]

        # Gradients for heads and shared hidden layer
        gw_pi = h.T @ d_logits
        gb_pi = np.sum(d_logits, axis=0)
        gw_v = h.T @ d_values
        gb_v = np.sum(d_values, axis=0)

        dh = d_logits @ self.w_pi.T + d_values @ self.w_v.T
        dz1 = dh * (1.0 - h ** 2)
        gw1 = obs.T @ dz1
        gb1 = np.sum(dz1, axis=0)

        # Clip global grad norm & SGD step
        grads = [gw1, gb1, gw_pi, gb_pi, gw_v, gb_v]
        total_norm = float(np.sqrt(sum(float(np.sum(g ** 2)) for g in grads)))
        clip_scale = min(1.0, cfg.max_grad_norm / max(total_norm, 1e-8))
        lr = cfg.lr * clip_scale

        self.w1 -= lr * gw1
        self.b1 -= lr * gb1
        self.w_pi -= lr * gw_pi
        self.b_pi -= lr * gb_pi
        self.w_v -= lr * gw_v
        self.b_v -= lr * gb_v

        return {
            "policy_loss": policy_loss,
            "value_loss": value_loss,
            "entropy": entropy,
        }


if HAS_TORCH:

    class _TorchActorCritic(nn.Module):
        def __init__(self, obs_dim: int, act_dim: int, hidden_dim: int) -> None:
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(obs_dim, hidden_dim),
                nn.Tanh(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.Tanh(),
            )
            self.pi_head = nn.Linear(hidden_dim, act_dim)
            self.v_head = nn.Linear(hidden_dim, 1)

        def forward(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            h = self.shared(x)
            return self.pi_head(h), self.v_head(h).squeeze(-1)


class PPOTrainer:
    """Self-contained PPO trainer with opponent-pool sampling."""

    def __init__(
        self,
        env: RMUC2027SentryEnv,
        opponent_pool: Optional[OpponentPool] = None,
        config: Optional[PPOConfig] = None,
    ) -> None:
        self.env = env
        self.opponent_pool = opponent_pool if opponent_pool is not None else OpponentPool()
        self.config = config if config is not None else PPOConfig()
        self.rng = np.random.default_rng(self.config.seed)
        self.backend = "torch" if HAS_TORCH else "numpy"

        obs_dim = env.observation_dim
        act_dim = env.NUM_ACTIONS

        if HAS_TORCH:
            torch.manual_seed(self.config.seed)
            self.model = _TorchActorCritic(obs_dim, act_dim, self.config.hidden_dim)
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.config.lr)
        else:
            self.model = _NumpyActorCritic(
                obs_dim, act_dim, self.config.hidden_dim, self.config.seed
            )
            self.optimizer = None

    def select_action(self, obs: np.ndarray) -> Tuple[int, float, float]:
        if HAS_TORCH:
            with torch.no_grad():
                obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                logits, val = self.model(obs_t)
                dist = torch.distributions.Categorical(logits=logits)
                action_t = dist.sample()
                log_prob = dist.log_prob(action_t)
                return int(action_t.item()), float(log_prob.item()), float(val.item())
        return self.model.act(obs, self.rng)

    def _reset_with_sampled_opponent(self) -> Tuple[np.ndarray, str]:
        opp_name, opp_policy = self.opponent_pool.sample(self.rng)
        ep_seed = int(self.rng.integers(0, 2**31 - 1))
        obs, _ = self.env.reset(seed=ep_seed, opponent_policy=opp_policy)
        return obs, opp_name

    def collect_rollout(self, n_steps: Optional[int] = None) -> Dict[str, Any]:
        steps = n_steps if n_steps is not None else self.config.rollout_steps
        obs_buf = np.zeros((steps, self.env.observation_dim), dtype=np.float32)
        act_buf = np.zeros(steps, dtype=np.int64)
        logp_buf = np.zeros(steps, dtype=np.float32)
        rew_buf = np.zeros(steps, dtype=np.float32)
        done_buf = np.zeros(steps, dtype=np.float32)
        val_buf = np.zeros(steps, dtype=np.float32)

        obs, opp_name = self._reset_with_sampled_opponent()
        opponents_seen: List[str] = [opp_name]
        ep_returns: List[float] = []
        cur_return = 0.0

        for t in range(steps):
            action, logp, val = self.select_action(obs)
            next_obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            obs_buf[t] = obs
            act_buf[t] = action
            logp_buf[t] = logp
            rew_buf[t] = reward
            done_buf[t] = 1.0 if done else 0.0
            val_buf[t] = val
            cur_return += reward

            if done:
                ep_returns.append(cur_return)
                cur_return = 0.0
                obs, opp_name = self._reset_with_sampled_opponent()
                opponents_seen.append(opp_name)
            else:
                obs = next_obs

        _, _, last_val = self.select_action(obs)
        advantages, returns = compute_gae(
            rew_buf,
            val_buf,
            done_buf,
            last_value=last_val,
            gamma=self.config.gamma,
            gae_lambda=self.config.gae_lambda,
        )
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return {
            "obs": obs_buf,
            "actions": act_buf,
            "log_probs": logp_buf,
            "advantages": advantages,
            "returns": returns,
            "mean_episode_return": float(np.mean(ep_returns)) if ep_returns else cur_return,
            "opponents_seen": opponents_seen,
        }

    def update(self, rollout: Dict[str, Any]) -> Dict[str, float]:
        obs = rollout["obs"]
        actions = rollout["actions"]
        old_log_probs = rollout["log_probs"]
        advantages = rollout["advantages"]
        returns = rollout["returns"]
        n = obs.shape[0]
        mb = min(self.config.minibatch_size, n)

        stats: Dict[str, List[float]] = {"policy_loss": [], "value_loss": [], "entropy": []}

        for _ in range(self.config.epochs):
            perm = self.rng.permutation(n)
            for start in range(0, n, mb):
                idx = perm[start : start + mb]
                if HAS_TORCH:
                    obs_t = torch.as_tensor(obs[idx], dtype=torch.float32)
                    act_t = torch.as_tensor(actions[idx], dtype=torch.int64)
                    old_lp_t = torch.as_tensor(old_log_probs[idx], dtype=torch.float32)
                    adv_t = torch.as_tensor(advantages[idx], dtype=torch.float32)
                    ret_t = torch.as_tensor(returns[idx], dtype=torch.float32)

                    logits, values = self.model(obs_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    log_probs = dist.log_prob(act_t)
                    entropy = dist.entropy().mean()

                    ratios = torch.exp(log_probs - old_lp_t)
                    surr1 = ratios * adv_t
                    surr2 = (
                        torch.clamp(
                            ratios, 1.0 - self.config.clip_eps, 1.0 + self.config.clip_eps
                        )
                        * adv_t
                    )
                    policy_loss = -torch.min(surr1, surr2).mean()
                    value_loss = 0.5 * ((values - ret_t) ** 2).mean()
                    loss = (
                        policy_loss
                        + self.config.vf_coef * value_loss
                        - self.config.ent_coef * entropy
                    )

                    self.optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                    self.optimizer.step()

                    stats["policy_loss"].append(float(policy_loss.item()))
                    stats["value_loss"].append(float(value_loss.item()))
                    stats["entropy"].append(float(entropy.item()))
                else:
                    res = self.model.update_batch(
                        obs[idx],
                        actions[idx],
                        old_log_probs[idx],
                        advantages[idx],
                        returns[idx],
                        self.config,
                    )
                    for k, v in res.items():
                        stats[k].append(v)

        return {k: float(np.mean(v)) for k, v in stats.items()}

    def train(self, num_updates: int = 5) -> List[Dict[str, Any]]:
        """Run `num_updates` PPO rollout + update iterations."""
        history: List[Dict[str, Any]] = []
        for it in range(num_updates):
            rollout = self.collect_rollout()
            metrics = self.update(rollout)
            metrics["update"] = it + 1
            metrics["mean_episode_return"] = rollout["mean_episode_return"]
            metrics["backend"] = self.backend
            history.append(metrics)
        return history
