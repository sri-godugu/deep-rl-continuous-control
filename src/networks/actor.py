import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal, Independent


LOG_STD_MIN = -5
LOG_STD_MAX = 2


def build_mlp(in_dim, out_dim, hidden_dims, activation=nn.ELU):
    layers = []
    dims = [in_dim] + list(hidden_dims)
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        layers.append(nn.LayerNorm(dims[i + 1]))
        layers.append(activation())
    layers.append(nn.Linear(dims[-1], out_dim))
    return nn.Sequential(*layers)


class GaussianActor(nn.Module):
    """
    Stochastic Gaussian actor for SAC and PPO.
    Outputs a squashed Normal distribution over actions.
    """

    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_dims=(256, 256), min_std=0.01, max_std=1.0):
        super().__init__()
        self.action_dim = action_dim
        self.min_std = min_std
        self.max_std = max_std
        self.net = build_mlp(obs_dim, action_dim * 2, hidden_dims)

    def forward(self, obs: torch.Tensor):
        out = self.net(obs)
        mean, log_std = out.chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        return mean, std

    def get_distribution(self, obs: torch.Tensor) -> Independent:
        mean, std = self(obs)
        return Independent(Normal(mean, std), 1)

    def sample(self, obs: torch.Tensor, deterministic: bool = False):
        mean, std = self(obs)
        if deterministic:
            action_raw = mean
        else:
            dist = Normal(mean, std)
            action_raw = dist.rsample()

        # Squash to [-1, 1]
        action = torch.tanh(action_raw)

        # Log probability with tanh correction
        log_prob = Normal(mean, std).log_prob(action_raw).sum(dim=-1)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        return action, log_prob

    def evaluate(self, obs: torch.Tensor, action: torch.Tensor):
        """Compute log_prob and entropy for PPO update."""
        dist = self.get_distribution(obs)
        action_raw = torch.atanh(action.clamp(-1 + 1e-6, 1 - 1e-6))
        log_prob = dist.log_prob(action_raw)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6).sum(dim=-1)
        entropy = dist.entropy()
        return log_prob, entropy


class DeterministicActor(nn.Module):
    """Deterministic actor for TD3 with tanh output."""

    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_dims=(256, 256), action_scale=1.0):
        super().__init__()
        self.action_scale = action_scale
        self.net = build_mlp(obs_dim, action_dim, hidden_dims)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.action_scale * torch.tanh(self.net(obs))

    def select_action(self, obs: torch.Tensor, noise_std: float = 0.0) -> torch.Tensor:
        action = self(obs)
        if noise_std > 0:
            noise = torch.randn_like(action) * noise_std
            action = (action + noise).clamp(-self.action_scale, self.action_scale)
        return action


class RecurrentActor(nn.Module):
    """LSTM-based actor for partially observable environments."""

    def __init__(self, obs_dim: int, action_dim: int,
                 hidden_dim: int = 256, lstm_layers: int = 1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.lstm = nn.LSTM(obs_dim, hidden_dim, num_layers=lstm_layers, batch_first=True)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, action_dim * 2),
        )
        self.hidden = None

    def reset_hidden(self, batch_size=1, device='cpu'):
        self.hidden = (
            torch.zeros(1, batch_size, self.hidden_dim, device=device),
            torch.zeros(1, batch_size, self.hidden_dim, device=device),
        )

    def forward(self, obs: torch.Tensor):
        if obs.ndim == 2:
            obs = obs.unsqueeze(1)  # (B, 1, obs_dim)
        h, self.hidden = self.lstm(obs, self.hidden)
        out = self.policy_head(h.squeeze(1))
        mean, log_std = out.chunk(2, dim=-1)
        std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX).exp()
        return mean, std
