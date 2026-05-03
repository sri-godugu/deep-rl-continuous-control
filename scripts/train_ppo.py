#!/usr/bin/env python3
import argparse
import yaml
import torch
import sys
sys.path.insert(0, '.')
from src.algorithms.ppo import PPO, PPOConfig
from src.environments.locomotion import QuadrupedLocomotion, EnvConfig
from src.environments.wrappers import NormalizeObservation, NormalizeReward, RecordEpisodeStatistics
from src.training.trainer import RLTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/ppo_config.yaml')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    torch.manual_seed(args.seed)
    env_cfg = EnvConfig(max_episode_steps=config['environment']['max_episode_steps'],
                         domain_randomization=config['environment']['domain_randomization'])
    env = RecordEpisodeStatistics(NormalizeObservation(QuadrupedLocomotion(config=env_cfg)))

    ppo_cfg = PPOConfig(**{k: v for k, v in config['ppo'].items()})
    agent = PPO(env.observation_dim, env.action_dim, ppo_cfg)

    trainer = RLTrainer(agent, env, config['ppo'], device=args.device)
    trainer.train(total_timesteps=config['training']['total_timesteps'],
                  eval_freq=config['training']['eval_freq'])


if __name__ == '__main__':
    main()
