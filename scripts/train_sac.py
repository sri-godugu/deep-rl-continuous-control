#!/usr/bin/env python3
import argparse
import yaml
import torch
import sys
sys.path.insert(0, '.')
from src.algorithms.sac import SAC, SACConfig
from src.environments.locomotion import QuadrupedLocomotion, EnvConfig
from src.environments.wrappers import NormalizeObservation, RecordEpisodeStatistics
from src.training.trainer import RLTrainer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/sac_config.yaml')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    torch.manual_seed(args.seed)
    env_cfg = EnvConfig(max_episode_steps=config['environment']['max_episode_steps'])
    env = RecordEpisodeStatistics(NormalizeObservation(QuadrupedLocomotion(config=env_cfg)))

    sac_cfg = SACConfig(**{k: v for k, v in config['sac'].items()
                           if k in SACConfig.__dataclass_fields__})
    agent = SAC(env.observation_dim, env.action_dim, sac_cfg)

    trainer = RLTrainer(agent, env, config['sac'], device=args.device)
    trainer.train(total_timesteps=config['training']['total_timesteps'])


if __name__ == '__main__':
    main()
