import pytest
import torch
import numpy as np
from src.algorithms.ppo import PPO, PPOConfig, compute_gae
from src.algorithms.sac import SAC, SACConfig
from src.algorithms.td3 import TD3, TD3Config
from src.networks.actor import GaussianActor, DeterministicActor
from src.networks.critic import QNetwork, TwinQNetwork, ValueNetwork
from src.utils.replay_buffer import ReplayBuffer, RolloutBuffer
from src.environments.locomotion import QuadrupedLocomotion


OBS_DIM = 48
ACTION_DIM = 12


def test_gaussian_actor_sample():
    actor = GaussianActor(OBS_DIM, ACTION_DIM)
    obs = torch.randn(4, OBS_DIM)
    action, log_prob = actor.sample(obs)
    assert action.shape == (4, ACTION_DIM)
    assert log_prob.shape == (4,)
    assert (action.abs() <= 1.0).all()  # squashed to [-1, 1]


def test_deterministic_actor():
    actor = DeterministicActor(OBS_DIM, ACTION_DIM)
    obs = torch.randn(4, OBS_DIM)
    action = actor(obs)
    assert action.shape == (4, ACTION_DIM)
    assert (action.abs() <= 1.0).all()


def test_twin_q_network():
    critic = TwinQNetwork(OBS_DIM, ACTION_DIM)
    obs = torch.randn(4, OBS_DIM)
    action = torch.randn(4, ACTION_DIM)
    q1, q2 = critic(obs, action)
    assert q1.shape == (4,)
    assert q2.shape == (4,)


def test_compute_gae():
    rewards = np.array([1.0, 1.0, 1.0, 1.0, 1.0])
    values = np.array([0.5, 0.5, 0.5, 0.5, 0.5])
    dones = np.array([0., 0., 0., 0., 1.])
    adv, ret = compute_gae(rewards, values, dones, last_value=0.0)
    assert adv.shape == (5,)
    assert ret.shape == (5,)
    # Returns should be >= rewards (with future discounting)
    assert np.all(ret >= 0)


def test_ppo_update():
    cfg = PPOConfig(n_epochs=2, batch_size=16)
    agent = PPO(OBS_DIM, ACTION_DIM, cfg)
    rollout = {
        'obs': np.random.randn(64, OBS_DIM).astype(np.float32),
        'actions': np.random.uniform(-1, 1, (64, ACTION_DIM)).astype(np.float32),
        'log_probs': np.random.randn(64).astype(np.float32),
        'advantages': np.random.randn(64).astype(np.float32),
        'returns': np.random.randn(64).astype(np.float32),
        'values': np.random.randn(64).astype(np.float32),
    }
    metrics = agent.train(rollout, device='cpu')
    assert 'policy_loss' in metrics
    assert 'value_loss' in metrics
    assert 'entropy' in metrics


def test_sac_update():
    cfg = SACConfig(learning_starts=0, batch_size=16)
    agent = SAC(OBS_DIM, ACTION_DIM, cfg)
    batch = {
        'obs': np.random.randn(16, OBS_DIM).astype(np.float32),
        'actions': np.random.uniform(-1, 1, (16, ACTION_DIM)).astype(np.float32),
        'rewards': np.random.randn(16).astype(np.float32),
        'next_obs': np.random.randn(16, OBS_DIM).astype(np.float32),
        'dones': np.zeros(16, dtype=np.float32),
    }
    metrics = agent.update(batch, device='cpu')
    assert 'critic_loss' in metrics
    assert 'actor_loss' in metrics


def test_td3_update():
    cfg = TD3Config(learning_starts=0, batch_size=16)
    agent = TD3(OBS_DIM, ACTION_DIM, cfg)
    batch = {
        'obs': np.random.randn(16, OBS_DIM).astype(np.float32),
        'actions': np.random.uniform(-1, 1, (16, ACTION_DIM)).astype(np.float32),
        'rewards': np.random.randn(16).astype(np.float32),
        'next_obs': np.random.randn(16, OBS_DIM).astype(np.float32),
        'dones': np.zeros(16, dtype=np.float32),
    }
    metrics = agent.update(batch, device='cpu')
    assert 'critic_loss' in metrics


def test_replay_buffer():
    buf = ReplayBuffer(OBS_DIM, ACTION_DIM, max_size=100)
    for _ in range(50):
        buf.add(np.random.randn(OBS_DIM), np.random.randn(ACTION_DIM),
                np.random.randn(), np.random.randn(OBS_DIM), False)
    assert len(buf) == 50
    batch = buf.sample(16, device='cpu')
    assert batch['obs'].shape == (16, OBS_DIM)


def test_locomotion_env():
    env = QuadrupedLocomotion(target_velocity=1.0)
    obs = env.reset()
    assert obs.shape == (env.observation_dim,)
    action = np.zeros(env.action_dim)
    obs, reward, done, info = env.step(action)
    assert obs.shape == (env.observation_dim,)
    assert isinstance(reward, float)
