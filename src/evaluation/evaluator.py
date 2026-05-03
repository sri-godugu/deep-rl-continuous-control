import torch
import numpy as np
from typing import Union
from ..algorithms.ppo import PPO
from ..algorithms.sac import SAC
from ..algorithms.td3 import TD3


class PolicyEvaluator:
    """Evaluate trained policies across multiple episodes and environments."""

    def __init__(self, algorithm: Union[PPO, SAC, TD3], device: str = 'cuda'):
        self.alg = algorithm
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')

    def run_episode(self, env, deterministic: bool = True) -> dict:
        obs = env.reset()
        done = False
        ep_return = 0.0
        ep_length = 0
        trajectory = []

        while not done:
            obs_t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)
            with torch.no_grad():
                if isinstance(self.alg, PPO):
                    action, _, _ = self.alg.policy(obs_t, deterministic=deterministic)
                elif isinstance(self.alg, SAC):
                    action = self.alg.select_action(obs_t, deterministic=deterministic)
                else:
                    action = self.alg.select_action(obs_t, add_noise=False)
            action_np = action.squeeze(0).cpu().numpy()
            next_obs, reward, done, info = env.step(action_np)
            trajectory.append({'obs': obs, 'action': action_np, 'reward': reward})
            ep_return += reward
            ep_length += 1
            obs = next_obs

        return {'return': ep_return, 'length': ep_length, 'trajectory': trajectory}

    def evaluate_n_episodes(self, env, n_episodes: int = 10, deterministic: bool = True) -> dict:
        returns = []
        lengths = []
        for ep in range(n_episodes):
            result = self.run_episode(env, deterministic)
            returns.append(result['return'])
            lengths.append(result['length'])
            print(f"Episode {ep + 1:>3d}: return={result['return']:.2f}, length={result['length']}")

        stats = {
            'mean_return': np.mean(returns),
            'std_return': np.std(returns),
            'min_return': np.min(returns),
            'max_return': np.max(returns),
            'mean_length': np.mean(lengths),
            'n_episodes': n_episodes,
        }
        print(f"\nMean return: {stats['mean_return']:.2f} ± {stats['std_return']:.2f}")
        return stats

    def compute_success_rate(self, env, n_episodes: int = 100, success_threshold: float = 200.0) -> float:
        """Fraction of episodes with return above success_threshold."""
        results = [self.run_episode(env)['return'] for _ in range(n_episodes)]
        rate = np.mean([r >= success_threshold for r in results])
        print(f"Success rate: {rate:.1%} ({n_episodes} episodes)")
        return float(rate)

    def benchmark_algorithms(self, algorithms: dict, env, n_episodes: int = 10) -> dict:
        """Compare multiple algorithms on the same environment."""
        results = {}
        for name, alg in algorithms.items():
            self.alg = alg
            stats = self.evaluate_n_episodes(env, n_episodes)
            results[name] = stats
            print(f"{name}: {stats['mean_return']:.2f} ± {stats['std_return']:.2f}")
        return results
