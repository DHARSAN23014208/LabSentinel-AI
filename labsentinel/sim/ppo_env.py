"""Gymnasium environment & CPU-compatible PyTorch PPO policy for recovery positioning."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import torch
import torch.nn as nn

from labsentinel.safety.supervisor import SafetySupervisor
from labsentinel.sim.lab_scene import compile_lab_model
from labsentinel.sim.robot_control import RobotController


class LabRecoveryEnv(gym.Env):
    """RL environment for safety-gated end-effector recovery positioning."""

    metadata = {"render_modes": []}

    def __init__(self, seed: int = 42, safety_supervisor: Optional[SafetySupervisor] = None) -> None:
        super().__init__()
        self.seed_val = seed
        self.rng = np.random.default_rng(seed)
        self.supervisor = safety_supervisor or SafetySupervisor()
        self.model, self.data = compile_lab_model(seed=seed)
        self.controller = RobotController(self.model, self.data)

        # Obs: 5 joint pos + 5 joint vel + 3 ee_pos + 3 target_pos = 16
        self.observation_space = spaces.Box(low=-10.0, high=10.0, shape=(16,), dtype=np.float32)
        # Action: delta joint targets (5-DoF)
        self.action_space = spaces.Box(low=-0.15, high=0.15, shape=(5,), dtype=np.float32)
        self.target_pos = np.array([0.0, 0.38, 0.84], dtype=np.float32)
        self.step_count = 0
        self.max_steps = 60

    def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.model, self.data = compile_lab_model(seed=int(self.rng.integers(0, 10000)))
        self.controller = RobotController(self.model, self.data)
        self.supervisor.reset()
        self.target_pos = np.array(
            [
                float(self.rng.uniform(-0.32, 0.32)),
                float(self.rng.uniform(0.15, 0.38)),
                float(self.rng.uniform(0.82, 0.94)),
            ],
            dtype=np.float32,
        )
        self.step_count = 0
        return self._get_obs(), {}

    def _get_obs(self) -> np.ndarray:
        q = self.controller.get_joint_positions()
        qd = self.controller.get_joint_velocities()
        ee = self.controller.get_ee_position()
        return np.concatenate([q, qd, ee, self.target_pos]).astype(np.float32)

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        act = np.clip(np.asarray(action, dtype=float), -0.15, 0.15)
        q_next = self.controller.get_joint_positions() + act
        cand_ee = self.controller.forward_kinematics(q_next)

        # SafetySupervisor cannot be bypassed by PPO policy
        if not self.supervisor.validate_motion_target(cand_ee.tolist()):
            reward = -2.0
            return self._get_obs(), reward, False, self.step_count >= self.max_steps, {"safety_blocked": True}

        for idx in range(5):
            self.data.ctrl[idx] = q_next[idx]
        for _ in range(12):
            mujoco.mj_step(self.model, self.data)

        ee = self.controller.get_ee_position()
        dist = float(np.linalg.norm(ee - self.target_pos))
        force = self.controller.get_max_contact_force()
        reward = -dist - 0.02 * float(np.linalg.norm(act)) - (0.5 if force > 35.0 else 0.0)
        terminated = dist < 0.025
        if terminated:
            reward += 5.0
        truncated = self.step_count >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, {"dist": dist, "force": force}


class ActorCriticPPO(nn.Module):
    """Lightweight CPU Actor-Critic network for LabRecoveryEnv."""

    def __init__(self, obs_dim: int = 16, act_dim: int = 5) -> None:
        super().__init__()
        self.actor = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, act_dim), nn.Tanh())
        self.critic = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.log_std = nn.Parameter(torch.full((act_dim,), -1.2))

    def act(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mean = self.actor(obs) * 0.15
        std = torch.exp(self.log_std)
        dist = torch.distributions.Normal(mean, std)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, value


def train_ppo_recovery(total_episodes: int = 20, seed: int = 42) -> Dict[str, Any]:
    """Train a fresh PPO policy from scratch on LabRecoveryEnv (CPU)."""
    torch.manual_seed(seed)
    env = LabRecoveryEnv(seed=seed)
    model = ActorCriticPPO()
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    episode_rewards = []

    for ep in range(total_episodes):
        obs, _ = env.reset(seed=seed + ep)
        obs_buf, act_buf, logp_buf, rew_buf, val_buf = [], [], [], [], []
        done = False
        while not done:
            to = torch.from_numpy(obs).unsqueeze(0)
            with torch.no_grad():
                act, logp, val = model.act(to)
            next_obs, rew, term, trunc, _ = env.step(act.squeeze(0).numpy())
            obs_buf.append(obs)
            act_buf.append(act.squeeze(0).numpy())
            logp_buf.append(float(logp.item()))
            rew_buf.append(rew)
            val_buf.append(float(val.item()))
            obs = next_obs
            done = term or trunc

        # Compute discounted returns & advantages
        returns = []
        g = 0.0
        for r in reversed(rew_buf):
            g = r + 0.99 * g
            returns.insert(0, g)
        t_obs = torch.tensor(np.array(obs_buf), dtype=torch.float32)
        t_act = torch.tensor(np.array(act_buf), dtype=torch.float32)
        t_old_logp = torch.tensor(np.array(logp_buf), dtype=torch.float32)
        t_ret = torch.tensor(np.array(returns), dtype=torch.float32)
        t_adv = t_ret - torch.tensor(np.array(val_buf), dtype=torch.float32)
        t_adv = (t_adv - t_adv.mean()) / (t_adv.std() + 1e-8)

        for _ in range(3):
            mean = model.actor(t_obs) * 0.15
            dist = torch.distributions.Normal(mean, torch.exp(model.log_std))
            new_logp = dist.log_prob(t_act).sum(-1)
            ratio = torch.exp(new_logp - t_old_logp)
            surr1 = ratio * t_adv
            surr2 = torch.clamp(ratio, 0.8, 1.2) * t_adv
            v_pred = model.critic(t_obs).squeeze(-1)
            loss = -torch.min(surr1, surr2).mean() + 0.5 * ((v_pred - t_ret) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        episode_rewards.append(float(sum(rew_buf)))

    return {
        "episodes": total_episodes,
        "mean_reward": float(np.mean(episode_rewards)),
        "final_reward": float(episode_rewards[-1]),
        "policy": model,
    }
