import torch
import torch.nn as nn
import torch.nn.functional as F
from .actor import build_mlp


class QNetwork(nn.Module):
    """Q-value network: Q(s, a) → scalar."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims=(256, 256)):
        super().__init__()
        self.net = build_mlp(obs_dim + action_dim, 1, hidden_dims)

    def forward(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        x = torch.cat([obs, action], dim=-1)
        return self.net(x).squeeze(-1)


class TwinQNetwork(nn.Module):
    """
    Two independent Q-networks to reduce overestimation bias (TD3, SAC).
    Returns min(Q1, Q2) for target computation.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims=(256, 256)):
        super().__init__()
        self.q1 = QNetwork(obs_dim, action_dim, hidden_dims)
        self.q2 = QNetwork(obs_dim, action_dim, hidden_dims)

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        return self.q1(obs, action), self.q2(obs, action)

    def min_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        q1, q2 = self(obs, action)
        return torch.min(q1, q2)


class ValueNetwork(nn.Module):
    """State-value function V(s) for PPO critic."""

    def __init__(self, obs_dim: int, hidden_dims=(256, 256)):
        super().__init__()
        self.net = build_mlp(obs_dim, 1, hidden_dims)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs).squeeze(-1)


class DistributionalCritic(nn.Module):
    """
    Distributional Q-function (C51-style) for SAC.
    Models Q as a categorical distribution over atoms.
    """

    def __init__(self, obs_dim: int, action_dim: int, hidden_dims=(256, 256),
                 v_min=-10.0, v_max=10.0, num_atoms=51):
        super().__init__()
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.register_buffer('atoms', torch.linspace(v_min, v_max, num_atoms))
        self.delta_z = (v_max - v_min) / (num_atoms - 1)

        self.net = build_mlp(obs_dim + action_dim, num_atoms, hidden_dims)

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        x = torch.cat([obs, action], dim=-1)
        logits = self.net(x)
        return logits

    def expected_q(self, obs: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        logits = self(obs, action)
        probs = logits.softmax(dim=-1)
        return (probs * self.atoms).sum(dim=-1)

    def loss(self, obs, action, target_q):
        """Cross-entropy loss with projected target distribution."""
        logits = self(obs, action)
        target_z = target_q.clamp(self.v_min, self.v_max)
        b = (target_z - self.v_min) / self.delta_z
        l = b.floor().long().clamp(0, self.num_atoms - 1)
        u = b.ceil().long().clamp(0, self.num_atoms - 1)

        m = torch.zeros_like(logits)
        m.scatter_add_(1, l.unsqueeze(1), (u.float() - b).unsqueeze(1))
        m.scatter_add_(1, u.unsqueeze(1), (b - l.float()).unsqueeze(1))

        return F.cross_entropy(logits, m.detach())


class EnsembleQNetwork(nn.Module):
    """Ensemble of Q-networks for uncertainty estimation."""

    def __init__(self, obs_dim: int, action_dim: int, num_ensemble: int = 5,
                 hidden_dims=(256, 256)):
        super().__init__()
        self.ensemble = nn.ModuleList([
            QNetwork(obs_dim, action_dim, hidden_dims)
            for _ in range(num_ensemble)
        ])

    def forward(self, obs: torch.Tensor, action: torch.Tensor):
        return torch.stack([q(obs, action) for q in self.ensemble], dim=-1)

    def mean_and_std(self, obs: torch.Tensor, action: torch.Tensor):
        q_values = self(obs, action)  # (B, num_ensemble)
        return q_values.mean(dim=-1), q_values.std(dim=-1)
