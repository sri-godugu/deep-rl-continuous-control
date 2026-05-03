import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from dataclasses import dataclass
from typing import Optional
from ..networks.actor import GaussianActor
from ..networks.critic import ValueNetwork


@dataclass
class PPOConfig:
    learning_rate: float = 3e-4
    n_steps: int = 2048           # steps per rollout per env
    batch_size: int = 512
    n_epochs: int = 10
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_range: float = 0.2
    clip_range_vf: float = 0.2
    normalize_advantage: bool = True
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: Optional[float] = 0.015
    obs_norm: bool = True
    reward_norm: bool = True


class RunningMeanStd:
    def __init__(self, shape=()):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = 1e-4

    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        self.var = M2 / tot_count
        self.count = tot_count

    def normalize(self, x):
        return (x - self.mean) / (np.sqrt(self.var) + 1e-8)


def compute_gae(rewards, values, dones, last_value, gamma=0.99, lam=0.95):
    """
    Generalized Advantage Estimation (GAE-Lambda, Schulman et al. 2015).
    Returns advantages and value targets.
    """
    T = len(rewards)
    advantages = np.zeros(T, dtype=np.float32)
    gae = 0.0

    for t in reversed(range(T)):
        next_val = last_value if t == T - 1 else values[t + 1]
        next_non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        gae = delta + gamma * lam * next_non_terminal * gae
        advantages[t] = gae

    returns = advantages + values
    return advantages, returns


class PPO:
    """
    Proximal Policy Optimization (Schulman et al. 2017).
    Implements clipped surrogate objective with GAE and value clipping.
    """

    def __init__(self, obs_dim: int, action_dim: int, config: PPOConfig):
        self.config = config
        self.obs_dim = obs_dim
        self.action_dim = action_dim

        self.actor = GaussianActor(obs_dim, action_dim, hidden_dims=(512, 256, 128))
        self.critic = ValueNetwork(obs_dim, hidden_dims=(512, 256, 128))

        self.optimizer = torch.optim.Adam([
            {'params': self.actor.parameters()},
            {'params': self.critic.parameters()},
        ], lr=config.learning_rate, eps=1e-5)

        self.obs_rms = RunningMeanStd(shape=(obs_dim,))
        self.ret_rms = RunningMeanStd(shape=())

        self._clip_range = config.clip_range

    def policy(self, obs: torch.Tensor, deterministic: bool = False):
        with torch.no_grad():
            action, log_prob = self.actor.sample(obs, deterministic)
            value = self.critic(obs)
        return action, log_prob, value

    def ppo_update(self, obs_batch, action_batch, old_log_probs, advantages, returns,
                    old_values, clip_range: float = None):
        """Single PPO update step on a mini-batch."""
        clip_range = clip_range or self._clip_range

        # Normalize advantages
        if self.config.normalize_advantage:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Actor loss
        log_probs, entropy = self.actor.evaluate(obs_batch, action_batch)
        ratio = torch.exp(log_probs - old_log_probs.detach())
        clip_ratio = torch.clamp(ratio, 1 - clip_range, 1 + clip_range)
        policy_loss = -torch.min(ratio * advantages, clip_ratio * advantages).mean()

        # Value loss with optional clipping
        values = self.critic(obs_batch)
        if self.config.clip_range_vf is not None:
            values_clipped = old_values + torch.clamp(values - old_values,
                                                        -self.config.clip_range_vf,
                                                        self.config.clip_range_vf)
            vf_loss1 = F.mse_loss(values, returns)
            vf_loss2 = F.mse_loss(values_clipped, returns)
            value_loss = torch.max(vf_loss1, vf_loss2)
        else:
            value_loss = F.mse_loss(values, returns)

        entropy_loss = -entropy.mean()
        total_loss = (policy_loss + self.config.vf_coef * value_loss
                      + self.config.ent_coef * entropy_loss)

        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            self.config.max_grad_norm
        )
        self.optimizer.step()

        with torch.no_grad():
            approx_kl = 0.5 * (log_probs - old_log_probs).pow(2).mean().item()
            clip_frac = ((ratio - 1).abs() > clip_range).float().mean().item()

        return {
            'policy_loss': policy_loss.item(),
            'value_loss': value_loss.item(),
            'entropy': -entropy_loss.item(),
            'approx_kl': approx_kl,
            'clip_frac': clip_frac,
        }

    def train(self, rollout_buffer: dict, device: str = 'cuda') -> dict:
        """Full PPO training pass over collected rollout data."""
        obs = torch.FloatTensor(rollout_buffer['obs']).to(device)
        actions = torch.FloatTensor(rollout_buffer['actions']).to(device)
        old_log_probs = torch.FloatTensor(rollout_buffer['log_probs']).to(device)
        advantages = torch.FloatTensor(rollout_buffer['advantages']).to(device)
        returns = torch.FloatTensor(rollout_buffer['returns']).to(device)
        old_values = torch.FloatTensor(rollout_buffer['values']).to(device)

        n = obs.shape[0]
        metrics_list = []

        for epoch in range(self.config.n_epochs):
            perm = torch.randperm(n)
            for start in range(0, n, self.config.batch_size):
                idx = perm[start:start + self.config.batch_size]
                metrics = self.ppo_update(
                    obs[idx], actions[idx], old_log_probs[idx],
                    advantages[idx], returns[idx], old_values[idx],
                )
                metrics_list.append(metrics)

                # Early stopping on KL divergence
                if self.config.target_kl and metrics['approx_kl'] > 1.5 * self.config.target_kl:
                    break

        return {k: np.mean([m[k] for m in metrics_list]) for k in metrics_list[0]}
