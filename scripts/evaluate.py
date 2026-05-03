#!/usr/bin/env python3
import argparse
import yaml
import torch
import sys
sys.path.insert(0, '.')
from src.algorithms.sac import SAC, SACConfig
from src.environments.locomotion import QuadrupedLocomotion, BipedalLocomotion, ArmManipulation, EnvConfig
from src.environments.wrappers import RecordEpisodeStatistics
from src.evaluation.evaluator import PolicyEvaluator


ENV_MAP = {
    'QuadrupedLocomotion': QuadrupedLocomotion,
    'BipedalLocomotion': BipedalLocomotion,
    'ArmManipulation': ArmManipulation,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--env', default='QuadrupedLocomotion', choices=list(ENV_MAP.keys()))
    parser.add_argument('--n-episodes', type=int, default=10)
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()

    env = RecordEpisodeStatistics(ENV_MAP[args.env]())
    # Infer obs/action dims from environment
    agent = SAC(env.observation_dim, env.action_dim, SACConfig())
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    agent.actor.load_state_dict(ckpt.get('actor', {}))
    agent.critic.load_state_dict(ckpt.get('critic', {}))

    evaluator = PolicyEvaluator(agent, device=args.device)
    stats = evaluator.evaluate_n_episodes(env, n_episodes=args.n_episodes)
    print(f"\nFinal Results on {args.env}:")
    for k, v in stats.items():
        if k != 'trajectory':
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")


if __name__ == '__main__':
    main()
