import numpy as np
import torch
from collections import deque


class ReplayBuffer:
    """Circular replay buffer for off-policy algorithms (SAC, TD3)."""

    def __init__(self, obs_dim: int, action_dim: int, max_size: int = 1_000_000):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0

        self.obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(max_size, dtype=np.float32)
        self.dones = np.zeros(max_size, dtype=np.float32)

    def add(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, device: str = 'cuda') -> dict:
        idx = np.random.randint(0, self.size, batch_size)
        return {
            'obs': torch.FloatTensor(self.obs[idx]).to(device),
            'actions': torch.FloatTensor(self.actions[idx]).to(device),
            'rewards': torch.FloatTensor(self.rewards[idx]).to(device),
            'next_obs': torch.FloatTensor(self.next_obs[idx]).to(device),
            'dones': torch.FloatTensor(self.dones[idx]).to(device),
        }

    def __len__(self):
        return self.size


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay (PER) using a sum-tree."""

    def __init__(self, obs_dim: int, action_dim: int, max_size: int = 1_000_000,
                 alpha: float = 0.6, beta: float = 0.4, beta_annealing: float = 1e-6):
        self.max_size = max_size
        self.alpha = alpha
        self.beta = beta
        self.beta_annealing = beta_annealing
        self.ptr = 0
        self.size = 0
        self.max_priority = 1.0

        # Sum-tree
        self.tree_size = 1
        while self.tree_size < max_size:
            self.tree_size *= 2
        self.tree = np.zeros(2 * self.tree_size)

        self.obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((max_size, obs_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros(max_size, dtype=np.float32)
        self.dones = np.zeros(max_size, dtype=np.float32)

    def _update_tree(self, idx, priority):
        idx = idx + self.tree_size
        self.tree[idx] = priority
        while idx > 1:
            idx //= 2
            self.tree[idx] = self.tree[2 * idx] + self.tree[2 * idx + 1]

    def add(self, obs, action, reward, next_obs, done):
        self._update_tree(self.ptr, self.max_priority ** self.alpha)
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_obs[self.ptr] = next_obs
        self.dones[self.ptr] = float(done)
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def sample(self, batch_size: int, device: str = 'cuda') -> tuple:
        self.beta = min(1.0, self.beta + self.beta_annealing)
        total = self.tree[1]
        segment = total / batch_size
        indices = []
        priorities = []
        for i in range(batch_size):
            low, high = segment * i, segment * (i + 1)
            s = np.random.uniform(low, high)
            idx = 1
            while idx < self.tree_size:
                if self.tree[2 * idx] >= s:
                    idx = 2 * idx
                else:
                    s -= self.tree[2 * idx]
                    idx = 2 * idx + 1
            data_idx = idx - self.tree_size
            indices.append(data_idx)
            priorities.append(self.tree[idx])

        priorities = np.array(priorities)
        weights = (self.size * priorities / total) ** (-self.beta)
        weights /= weights.max()

        batch = {
            'obs': torch.FloatTensor(self.obs[indices]).to(device),
            'actions': torch.FloatTensor(self.actions[indices]).to(device),
            'rewards': torch.FloatTensor(self.rewards[indices]).to(device),
            'next_obs': torch.FloatTensor(self.next_obs[indices]).to(device),
            'dones': torch.FloatTensor(self.dones[indices]).to(device),
            'weights': torch.FloatTensor(weights).to(device),
        }
        return batch, indices

    def update_priorities(self, indices, priorities):
        for idx, p in zip(indices, priorities):
            self.max_priority = max(self.max_priority, p)
            self._update_tree(idx, p ** self.alpha)


class RolloutBuffer:
    """On-policy rollout buffer for PPO."""

    def __init__(self, n_steps: int, obs_dim: int, action_dim: int, n_envs: int = 1):
        self.n_steps = n_steps
        self.n_envs = n_envs
        N = n_steps * n_envs
        self.obs = np.zeros((N, obs_dim), dtype=np.float32)
        self.actions = np.zeros((N, action_dim), dtype=np.float32)
        self.rewards = np.zeros(N, dtype=np.float32)
        self.dones = np.zeros(N, dtype=np.float32)
        self.log_probs = np.zeros(N, dtype=np.float32)
        self.values = np.zeros(N, dtype=np.float32)
        self.advantages = np.zeros(N, dtype=np.float32)
        self.returns = np.zeros(N, dtype=np.float32)
        self.ptr = 0

    def add(self, obs, action, reward, done, log_prob, value):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.dones[self.ptr] = done
        self.log_probs[self.ptr] = log_prob
        self.values[self.ptr] = value
        self.ptr += 1

    def compute_returns_and_advantages(self, last_value, gamma=0.99, lam=0.95):
        from src.algorithms.ppo import compute_gae
        self.advantages, self.returns = compute_gae(
            self.rewards[:self.ptr], self.values[:self.ptr],
            self.dones[:self.ptr], last_value, gamma, lam
        )

    def get(self) -> dict:
        return {k: getattr(self, k)[:self.ptr]
                for k in ['obs', 'actions', 'rewards', 'log_probs', 'values', 'advantages', 'returns']}

    def reset(self):
        self.ptr = 0
