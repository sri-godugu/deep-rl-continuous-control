import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from dataclasses import dataclass
from ..networks.actor import DeterministicActor
from ..networks.critic import TwinQNetwork


@dataclass
class TD3Config:
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005
    gamma: float = 0.99
    policy_delay: int = 2          # update actor every 2 critic updates
    target_policy_noise: float = 0.2
    target_noise_clip: float = 0.5
    exploration_noise: float = 0.1


class TD3:
    """
    Twin Delayed Deep Deterministic Policy Gradient (Fujimoto et al. 2018).
    Key improvements over DDPG:
    - Twin Q-networks (reduce overestimation)
    - Delayed policy updates (every 2 critic updates)
    - Target policy smoothing (clipped noise on target actions)
    """

    def __init__(self, obs_dim: int, action_dim: int, config: TD3Config,
                 action_scale: float = 1.0):
        self.config = config
        self.action_dim = action_dim
        self.action_scale = action_scale
        self._update_counter = 0

        self.actor = DeterministicActor(obs_dim, action_dim, action_scale=action_scale)
        self.actor_target = copy.deepcopy(self.actor)
        self.critic = TwinQNetwork(obs_dim, action_dim)
        self.critic_target = copy.deepcopy(self.critic)

        for target in [self.actor_target, self.critic_target]:
            for p in target.parameters():
                p.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)

    def select_action(self, obs: torch.Tensor, add_noise: bool = True) -> torch.Tensor:
        with torch.no_grad():
            action = self.actor(obs)
            if add_noise:
                noise = torch.randn_like(action) * self.config.exploration_noise * self.action_scale
                action = (action + noise).clamp(-self.action_scale, self.action_scale)
        return action

    def update_critic(self, obs, action, reward, next_obs, done):
        with torch.no_grad():
            # Target policy smoothing: add clipped noise to target action
            noise = (torch.randn_like(action) * self.config.target_policy_noise).clamp(
                -self.config.target_noise_clip, self.config.target_noise_clip
            )
            next_action = (self.actor_target(next_obs) + noise).clamp(
                -self.action_scale, self.action_scale
            )
            q1_target, q2_target = self.critic_target(next_obs, next_action)
            q_target = torch.min(q1_target, q2_target)
            q_target = reward + (1 - done) * self.config.gamma * q_target

        q1, q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        return critic_loss.item()

    def update_actor(self, obs):
        """Deterministic policy gradient."""
        action = self.actor(obs)
        q1 = self.critic.q1(obs, action)
        actor_loss = -q1.mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        # Soft update targets
        for param, tgt in zip(self.actor.parameters(), self.actor_target.parameters()):
            tgt.data.mul_(1 - self.config.tau).add_(param.data, alpha=self.config.tau)
        for param, tgt in zip(self.critic.parameters(), self.critic_target.parameters()):
            tgt.data.mul_(1 - self.config.tau).add_(param.data, alpha=self.config.tau)

        return actor_loss.item()

    def update(self, batch: dict, device: str = 'cuda') -> dict:
        obs = torch.FloatTensor(batch['obs']).to(device)
        action = torch.FloatTensor(batch['actions']).to(device)
        reward = torch.FloatTensor(batch['rewards']).to(device)
        next_obs = torch.FloatTensor(batch['next_obs']).to(device)
        done = torch.FloatTensor(batch['dones']).to(device)

        self._update_counter += 1
        critic_loss = self.update_critic(obs, action, reward, next_obs, done)

        actor_loss = None
        if self._update_counter % self.config.policy_delay == 0:
            actor_loss = self.update_actor(obs)

        return {
            'critic_loss': critic_loss,
            'actor_loss': actor_loss if actor_loss is not None else 0.0,
            'update_counter': self._update_counter,
        }
