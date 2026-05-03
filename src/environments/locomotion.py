import numpy as np
from dataclasses import dataclass
from typing import Tuple


@dataclass
class EnvConfig:
    max_episode_steps: int = 1000
    domain_randomization: bool = True
    reward_scale: float = 1.0


class BaseLocomotionEnv:
    """Base environment class with common locomotion infrastructure."""

    def __init__(self, config: EnvConfig = None):
        self.config = config or EnvConfig()
        self.step_count = 0
        self.obs_mean = None
        self.obs_std = None
        self._rng = np.random.default_rng(42)

    def _get_obs(self) -> np.ndarray:
        raise NotImplementedError

    def _compute_reward(self, action: np.ndarray) -> float:
        raise NotImplementedError

    def _is_done(self) -> bool:
        return self.step_count >= self.config.max_episode_steps

    def _apply_domain_randomization(self):
        pass

    def reset(self) -> np.ndarray:
        self.step_count = 0
        self._reset_state()
        if self.config.domain_randomization:
            self._apply_domain_randomization()
        return self._get_obs()

    def _reset_state(self):
        raise NotImplementedError

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, dict]:
        action = np.clip(action, -1.0, 1.0)
        self._apply_action(action)
        self._physics_step()
        self.step_count += 1
        obs = self._get_obs()
        reward = self._compute_reward(action) * self.config.reward_scale
        done = self._is_done()
        info = {'step': self.step_count}
        return obs, reward, done, info

    def _apply_action(self, action):
        pass

    def _physics_step(self):
        pass

    @property
    def observation_dim(self) -> int:
        raise NotImplementedError

    @property
    def action_dim(self) -> int:
        raise NotImplementedError


class QuadrupedLocomotion(BaseLocomotionEnv):
    """
    12-DoF quadruped robot locomotion with proprioceptive observations.
    Observations: base pos/vel/orient + joint angles + velocities + foot contacts = 48
    Actions: 12 joint position targets
    """

    NUM_LEGS = 4
    DOF_PER_LEG = 3
    _action_dim = NUM_LEGS * DOF_PER_LEG  # 12

    def __init__(self, target_velocity: float = 1.0, config: EnvConfig = None):
        super().__init__(config)
        self.target_velocity = target_velocity
        self._reset_state()

    def _reset_state(self):
        self.base_pos = np.array([0., 0., 0.5])
        self.base_vel = np.zeros(3)
        self.base_orient = np.array([1., 0., 0., 0.])  # quaternion
        self.base_ang_vel = np.zeros(3)
        self.joint_angles = np.zeros(self._action_dim)
        self.joint_velocities = np.zeros(self._action_dim)
        self.foot_contacts = np.zeros(self.NUM_LEGS)
        self.prev_joint_angles = np.zeros(self._action_dim)

    def _apply_domain_randomization(self):
        self.mass_scale = self._rng.uniform(0.8, 1.2)
        self.friction = self._rng.uniform(0.5, 1.5)
        self.motor_strength = self._rng.uniform(0.85, 1.15)

    def _apply_action(self, action: np.ndarray):
        target_angles = action * np.pi / 4  # scale to [-45°, 45°]
        kp, kd = 40.0, 2.0
        self.prev_joint_angles = self.joint_angles.copy()
        torques = kp * (target_angles - self.joint_angles) - kd * self.joint_velocities
        self.joint_velocities += torques * 0.01
        self.joint_angles += self.joint_velocities * 0.01

    def _physics_step(self):
        # Simplified dynamics (in production: use MuJoCo/Isaac Gym)
        gravity = np.array([0., 0., -9.81])
        self.base_vel += gravity * 0.01
        self.base_pos += self.base_vel * 0.01
        # Ground contact
        if self.base_pos[2] < 0.3:
            self.base_pos[2] = 0.3
            self.base_vel[2] = max(0, self.base_vel[2])
        # Locomotion from joint motion
        self.base_vel[0] += 0.01 * np.mean(np.abs(self.joint_velocities[:4]))
        self.base_vel[0] = np.clip(self.base_vel[0], -3, 3)
        # Foot contacts
        self.foot_contacts = (self.base_pos[2] < 0.35).astype(float) * np.ones(4)

    def _get_obs(self) -> np.ndarray:
        return np.concatenate([
            self.base_pos,              # 3
            self.base_vel,              # 3
            self.base_orient,           # 4
            self.base_ang_vel,          # 3
            self.joint_angles,          # 12
            self.joint_velocities,      # 12
            self.foot_contacts,         # 4
            [self.target_velocity],     # 1 (velocity command)
        ]).astype(np.float32)

    def _compute_reward(self, action: np.ndarray) -> float:
        vel_reward = np.exp(-2.0 * (self.base_vel[0] - self.target_velocity) ** 2)
        stability = np.exp(-0.1 * np.sum(self.base_ang_vel ** 2))
        energy = -0.001 * np.sum(np.abs(action * self.joint_velocities))
        alive = 0.5 * float(self.base_pos[2] > 0.2)
        smoothness = -0.01 * np.sum((self.joint_angles - self.prev_joint_angles) ** 2)
        return vel_reward + stability + energy + alive + smoothness

    def _is_done(self) -> bool:
        fallen = self.base_pos[2] < 0.15
        return fallen or self.step_count >= self.config.max_episode_steps

    @property
    def observation_dim(self) -> int:
        return 48

    @property
    def action_dim(self) -> int:
        return self._action_dim


class BipedalLocomotion(BaseLocomotionEnv):
    """Simplified biped locomotion environment."""

    _action_dim = 6  # 3 DoF per leg

    def __init__(self, config: EnvConfig = None):
        super().__init__(config)
        self._reset_state()

    def _reset_state(self):
        self.pos = np.array([0., 0., 0.9])
        self.vel = np.zeros(3)
        self.orient = np.array([1., 0., 0., 0.])
        self.joint_angles = np.zeros(self._action_dim)
        self.joint_velocities = np.zeros(self._action_dim)

    def _apply_action(self, action):
        kp, kd = 30.0, 1.5
        target = action * np.pi / 6
        torques = kp * (target - self.joint_angles) - kd * self.joint_velocities
        self.joint_velocities += torques * 0.01
        self.joint_angles = np.clip(self.joint_angles + self.joint_velocities * 0.01, -1.5, 1.5)

    def _physics_step(self):
        self.vel[2] = max(self.vel[2] - 0.098, -5.)
        self.pos += self.vel * 0.01
        if self.pos[2] < 0.5:
            self.pos[2] = 0.5
            self.vel[2] = 0.
        self.vel[0] += 0.005 * np.sum(np.abs(self.joint_velocities))
        self.vel[0] = np.clip(self.vel[0], -2, 2)

    def _get_obs(self):
        return np.concatenate([self.pos, self.vel, self.orient,
                               self.joint_angles, self.joint_velocities]).astype(np.float32)

    def _compute_reward(self, action):
        forward = self.vel[0]
        alive = float(self.pos[2] > 0.4)
        energy = -0.001 * np.sum(action ** 2)
        return forward + 0.5 * alive + energy

    def _is_done(self):
        return self.pos[2] < 0.3 or self.step_count >= self.config.max_episode_steps

    @property
    def observation_dim(self):
        return 3 + 3 + 4 + self._action_dim + self._action_dim  # 22

    @property
    def action_dim(self):
        return self._action_dim


class ArmManipulation(BaseLocomotionEnv):
    """7-DoF robotic arm reaching task."""

    _action_dim = 7

    def __init__(self, config: EnvConfig = None):
        super().__init__(config)
        self._reset_state()

    def _reset_state(self):
        self.joint_angles = np.zeros(self._action_dim)
        self.joint_velocities = np.zeros(self._action_dim)
        self.ee_pos = np.array([0.5, 0., 0.8])
        self.target_pos = self._rng.uniform([-0.5, -0.5, 0.1], [0.5, 0.5, 0.8])

    def _apply_action(self, action):
        self.joint_angles = np.clip(self.joint_angles + action * 0.05, -np.pi, np.pi)
        # FK (simplified)
        self.ee_pos = np.array([
            0.5 * np.cos(self.joint_angles[0]) * np.cos(self.joint_angles[1]),
            0.5 * np.sin(self.joint_angles[0]),
            0.5 + 0.3 * np.sin(self.joint_angles[1]),
        ])

    def _get_obs(self):
        return np.concatenate([self.ee_pos, self.joint_angles,
                               self.joint_velocities, self.target_pos]).astype(np.float32)

    def _compute_reward(self, action):
        dist = np.linalg.norm(self.ee_pos - self.target_pos)
        reached = float(dist < 0.05)
        return float(np.exp(-5.0 * dist)) + reached

    def _is_done(self):
        dist = np.linalg.norm(self.ee_pos - self.target_pos)
        return dist < 0.02 or self.step_count >= self.config.max_episode_steps

    @property
    def observation_dim(self):
        return 3 + self._action_dim + self._action_dim + 3  # 20

    @property
    def action_dim(self):
        return self._action_dim
