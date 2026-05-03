import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
from dataclasses import dataclass
from ..networks.actor import GaussianActor
from ..networks.critic import TwinQNetwork


@dataclass
class SACConfig:
    learning_rate: float = 3e-4
    buffer_size: int = 1_000_000
    learning_starts: int = 10_000
    batch_size: int = 256
    tau: float = 0.005             # target network soft update rate
    gamma: float = 0.99
    train_freq: int = 1
    gradient_steps: int = 1
    target_update_interval: int = 1
    target_entropy: str = 'auto'   # auto = -action_dim
    ent_coef: str = 'auto'         # auto = learned temperature
    use_sde: bool = False          # state-dependent exploration


class SAC:
    """
    Soft Actor-Critic (Haarnoja et al. 2018) with automatic entropy tuning (SAC-v2).
    Implements twin Q-networks, learned temperature, and Polyak target updates.
    """

    def __init__(self, obs_dim: int, action_dim: int, config: SACConfig):
        self.config = config
        self.action_dim = action_dim

        self.actor = GaussianActor(obs_dim, action_dim)
        self.critic = TwinQNetwork(obs_dim, action_dim)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad_(False)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)

        # Automatic entropy tuning
        if config.target_entropy == 'auto':
            self.target_entropy = -float(action_dim)
        else:
            self.target_entropy = float(config.target_entropy)

        if config.ent_coef == 'auto':
            self.log_alpha = torch.zeros(1, requires_grad=True)
            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
            self._alpha = self.log_alpha.exp().item()
        else:
            self.log_alpha = None
            self._alpha = float(config.ent_coef)

    @property
    def alpha(self) -> float:
        if self.log_alpha is not None:
            return self.log_alpha.exp().item()
        return self._alpha

    def select_action(self, obs: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        with torch.no_grad():
            action, _ = self.actor.sample(obs, deterministic)
        return action

    def update_critic(self, obs, action, reward, next_obs, done, device='cuda'):
        with torch.no_grad():
            next_action, next_log_prob = self.actor.sample(next_obs)
            q1_target, q2_target = self.critic_target(next_obs, next_action)
            q_target = torch.min(q1_target, q2_target) - self.alpha * next_log_prob
            q_target = reward + (1 - done) * self.config.gamma * q_target

        q1, q2 = self.critic(obs, action)
        critic_loss = F.mse_loss(q1, q_target) + F.mse_loss(q2, q_target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        return critic_loss.item()

    def update_actor(self, obs):
        action, log_prob = self.actor.sample(obs)
        q1, q2 = self.critic(obs, action)
        min_q = torch.min(q1, q2)
        actor_loss = (self.alpha * log_prob - min_q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        return actor_loss.item(), log_prob.mean().item()

    def update_alpha(self, log_prob):
        if self.log_alpha is None:
            return 0.0
        alpha_loss = -(self.log_alpha * (log_prob + self.target_entropy).detach()).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()
        return alpha_loss.item()

    def soft_update_target(self):
        tau = self.config.tau
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.mul_(1 - tau).add_(param.data, alpha=tau)

    def update(self, batch: dict, device: str = 'cuda') -> dict:
        obs = torch.FloatTensor(batch['obs']).to(device)
        action = torch.FloatTensor(batch['actions']).to(device)
        reward = torch.FloatTensor(batch['rewards']).to(device)
        next_obs = torch.FloatTensor(batch['next_obs']).to(device)
        done = torch.FloatTensor(batch['dones']).to(device)

        critic_loss = self.update_critic(obs, action, reward, next_obs, done)
        actor_loss, log_prob = self.update_actor(obs)
        alpha_loss = self.update_alpha(torch.tensor(log_prob))
        self.soft_update_target()

        return {
            'critic_loss': critic_loss,
            'actor_loss': actor_loss,
            'alpha_loss': alpha_loss,
            'alpha': self.alpha,
            'entropy': -log_prob,
        }
