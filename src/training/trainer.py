import torch
import numpy as np
from typing import Union
from ..algorithms.ppo import PPO, PPOConfig, compute_gae
from ..algorithms.sac import SAC, SACConfig
from ..algorithms.td3 import TD3, TD3Config
from ..utils.replay_buffer import ReplayBuffer, RolloutBuffer
from ..utils.logger import TrainingLogger
from ..environments.wrappers import RecordEpisodeStatistics, NormalizeObservation


class RLTrainer:
    """Unified training loop for PPO, SAC, and TD3."""

    def __init__(self, algorithm: Union[PPO, SAC, TD3], env, config: dict,
                 device: str = 'cuda', log_interval: int = 10):
        self.alg = algorithm
        self.env = env
        self.config = config
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.logger = TrainingLogger(log_interval=log_interval)
        self.total_steps = 0

        obs_dim = env.observation_dim
        action_dim = env.action_dim

        if isinstance(algorithm, PPO):
            self.mode = 'on_policy'
            self.buffer = RolloutBuffer(
                n_steps=config.get('n_steps', 2048),
                obs_dim=obs_dim,
                action_dim=action_dim,
            )
        else:
            self.mode = 'off_policy'
            self.buffer = ReplayBuffer(obs_dim, action_dim, config.get('buffer_size', 1_000_000))

    def collect_rollouts_ppo(self) -> dict:
        """Collect n_steps of experience for PPO."""
        self.buffer.reset()
        obs = self.env.reset()
        episode_return = 0.0

        n_steps = self.config.get('n_steps', 2048)
        for _ in range(n_steps):
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                action, log_prob, value = self.alg.policy(obs_t)
            action_np = action.squeeze(0).cpu().numpy()
            next_obs, reward, done, info = self.env.step(action_np)
            episode_return += reward
            self.buffer.add(obs, action_np, reward, done,
                             log_prob.item(), value.item())
            obs = next_obs if not done else self.env.reset()
            self.total_steps += 1

        # Compute returns and advantages
        with torch.no_grad():
            last_obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            last_value = self.alg.critic(last_obs_t).item()
        self.buffer.compute_returns_and_advantages(last_value,
                                                    gamma=self.config.get('gamma', 0.99),
                                                    lam=self.config.get('gae_lambda', 0.95))
        return self.buffer.get()

    def train_step_off_policy(self) -> dict:
        """Single off-policy update step (SAC or TD3)."""
        if len(self.buffer) < self.config.get('learning_starts', 10_000):
            return {}
        batch = self.buffer.sample(self.config.get('batch_size', 256), str(self.device))
        return self.alg.update(batch, str(self.device))

    def collect_step(self, obs: np.ndarray) -> tuple:
        """Single environment step for off-policy training."""
        if self.total_steps < self.config.get('learning_starts', 10_000):
            action = np.random.uniform(-1, 1, self.env.action_dim)
        else:
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            if isinstance(self.alg, SAC):
                action = self.alg.select_action(obs_t).squeeze(0).cpu().numpy()
            else:
                action = self.alg.select_action(obs_t, add_noise=True).squeeze(0).cpu().numpy()
        return action

    def train(self, total_timesteps: int, eval_freq: int = 10_000):
        obs = self.env.reset()

        while self.total_steps < total_timesteps:
            if self.mode == 'on_policy':
                rollout = self.collect_rollouts_ppo()
                metrics = self.alg.train(rollout, str(self.device))
                if hasattr(self.env, 'mean_return'):
                    metrics['env/mean_return'] = self.env.mean_return
                self.logger.log(metrics, self.total_steps)

            else:
                action = self.collect_step(obs)
                next_obs, reward, done, info = self.env.step(action)
                self.buffer.add(obs, action, reward, next_obs, done)
                obs = next_obs if not done else self.env.reset()
                self.total_steps += 1

                metrics = self.train_step_off_policy()
                if metrics:
                    if hasattr(self.env, 'mean_return'):
                        metrics['env/mean_return'] = self.env.mean_return
                    self.logger.log(metrics, self.total_steps)

        self.logger.close()
