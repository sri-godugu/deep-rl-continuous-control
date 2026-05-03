import numpy as np
from collections import deque


class NormalizeObservation:
    def __init__(self, env, epsilon=1e-8, clip=10.0):
        self.env = env
        self.epsilon = epsilon
        self.clip = clip
        self.mean = np.zeros(env.observation_dim, dtype=np.float64)
        self.var = np.ones(env.observation_dim, dtype=np.float64)
        self.count = 1e-4

    def _update(self, obs):
        self.count += 1
        delta = obs - self.mean
        self.mean += delta / self.count
        self.var = (self.var * (self.count - 1) + delta * (obs - self.mean)) / self.count

    def _normalize(self, obs):
        n = (obs - self.mean) / (np.sqrt(self.var) + self.epsilon)
        return np.clip(n, -self.clip, self.clip)

    def reset(self):
        obs = self.env.reset()
        self._update(obs)
        return self._normalize(obs)

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        self._update(obs)
        return self._normalize(obs), r, done, info

    def __getattr__(self, name):
        return getattr(self.env, name)


class NormalizeReward:
    def __init__(self, env, gamma=0.99, epsilon=1e-8):
        self.env = env
        self.gamma = gamma
        self.epsilon = epsilon
        self._ret = 0.0
        self._var = 1.0
        self._mean = 0.0
        self._count = 1e-4

    def reset(self):
        self._ret = 0.0
        return self.env.reset()

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        self._ret = self._ret * self.gamma + r
        self._count += 1
        delta = self._ret - self._mean
        self._mean += delta / self._count
        self._var = (self._var * (self._count - 1) + delta * (self._ret - self._mean)) / self._count
        if done:
            self._ret = 0.0
        return obs, r / (np.sqrt(self._var) + self.epsilon), done, info

    def __getattr__(self, name):
        return getattr(self.env, name)


class TimeLimit:
    def __init__(self, env, max_steps: int):
        self.env = env
        self.max_steps = max_steps
        self._steps = 0

    def reset(self):
        self._steps = 0
        return self.env.reset()

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        self._steps += 1
        if self._steps >= self.max_steps:
            done = True
            info['TimeLimit.truncated'] = True
        return obs, r, done, info

    def __getattr__(self, name):
        return getattr(self.env, name)


class RecordEpisodeStatistics:
    def __init__(self, env):
        self.env = env
        self.ep_returns = deque(maxlen=100)
        self.ep_lengths = deque(maxlen=100)
        self._ep_return = 0.0
        self._ep_length = 0

    def reset(self):
        self._ep_return = 0.0
        self._ep_length = 0
        return self.env.reset()

    def step(self, action):
        obs, r, done, info = self.env.step(action)
        self._ep_return += r
        self._ep_length += 1
        if done:
            self.ep_returns.append(self._ep_return)
            self.ep_lengths.append(self._ep_length)
            info['episode'] = {'r': self._ep_return, 'l': self._ep_length}
            self._ep_return = 0.0
            self._ep_length = 0
        return obs, r, done, info

    @property
    def mean_return(self):
        return np.mean(self.ep_returns) if self.ep_returns else 0.0

    @property
    def mean_length(self):
        return np.mean(self.ep_lengths) if self.ep_lengths else 0.0

    @property
    def success_rate(self):
        return sum(1 for r in self.ep_returns if r > 0) / max(len(self.ep_returns), 1)

    def __getattr__(self, name):
        return getattr(self.env, name)
