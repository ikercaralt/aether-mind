"""
AETHER-MIND AI ENGINE — By Iker Caralt Amaro
Module: Continuous Actor-Critic Architecture & PPO (Proximal Policy Optimization) with GAE
"""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

from .robot_env_3d import RobotArmEnv3D


class RunningMeanStd:
    """Calculador dinámico de media y varianza móvil para normalizar observaciones."""

    def __init__(self, shape: int, epsilon: float = 1e-4) -> None:
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon

    def update(self, x: np.ndarray) -> None:
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]

        delta = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        M2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = M2 / tot_count

        self.mean = new_mean
        self.var = new_var
        self.count = tot_count

    def normalize(self, x: np.ndarray) -> np.ndarray:
        return np.clip((x - self.mean) / np.sqrt(self.var + 1e-8), -5.0, 5.0)


class ActorCritic6DOF(nn.Module):
    """Red neuronal Actor-Critic continua para control articular de 6 grados de libertad."""

    def __init__(self, obs_dim: int = 25, act_dim: int = 6) -> None:
        super().__init__()
        # Red Actor (Media Gaussiana)
        self.actor = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, act_dim)
        )
        # Desviación estándar logarítmica aprendible
        self.log_std = nn.Parameter(torch.full((act_dim,), -0.5, dtype=torch.float32))

        # Red Crítico (Función de Valor V(s))
        self.critic = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1)
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2.0))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Ganancia reducida para la salida del Actor
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)

    def get_action_and_value(
        self,
        obs: torch.Tensor,
        action: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.actor(obs)
        std = torch.exp(self.log_std)
        dist = Normal(mu, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)

        return action, log_prob, entropy, value

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)


class PPOTrainer:
    """Optimizador de Política Proximal con GAE para Robótica 6-DOF."""

    def __init__(
        self,
        env: RobotArmEnv3D,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_coef: float = 0.2,
        ent_coef: float = 0.01,
        vf_coef: float = 0.5,
        lr: float = 3e-4
    ) -> None:
        self.env = env
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_coef = clip_coef
        self.ent_coef = ent_coef
        self.vf_coef = vf_coef

        self.obs_normalizer = RunningMeanStd(shape=25)
        self.policy = ActorCritic6DOF(obs_dim=25, act_dim=6)
        self.optimizer = optim.Adam(self.policy.parameters(), lr=lr, eps=1e-5)

    def collect_trajectory(self, num_steps: int = 128) -> Dict[str, torch.Tensor]:
        """Recolecta transiciones en el entorno y computa ventajas GAE."""
        obs_buf = []
        act_buf = []
        logp_buf = []
        rew_buf = []
        done_buf = []
        val_buf = []

        raw_obs = self.env.reset()

        for _ in range(num_steps):
            self.obs_normalizer.update(np.expand_dims(raw_obs, axis=0))
            norm_obs = self.obs_normalizer.normalize(raw_obs)

            obs_t = torch.tensor(norm_obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, _, value = self.policy.get_action_and_value(obs_t)

            action_np = action.squeeze(0).numpy()
            next_raw_obs, reward, done, _ = self.env.step(action_np)

            obs_buf.append(norm_obs)
            act_buf.append(action_np)
            logp_buf.append(log_prob.item())
            rew_buf.append(reward)
            done_buf.append(float(done))
            val_buf.append(value.item())

            raw_obs = self.env.reset() if done else next_raw_obs

        # Valor bootstrap final
        norm_obs = self.obs_normalizer.normalize(raw_obs)
        with torch.no_grad():
            next_val = self.policy.get_value(torch.tensor(norm_obs, dtype=torch.float32).unsqueeze(0)).item()

        # Cálculo de Generalized Advantage Estimation (GAE)
        advantages = np.zeros(num_steps, dtype=np.float32)
        last_gae_lam = 0.0
        for t in reversed(range(num_steps)):
            next_non_terminal = 1.0 - done_buf[t]
            next_value = next_val if t == num_steps - 1 else val_buf[t + 1]
            delta = rew_buf[t] + self.gamma * next_value * next_non_terminal - val_buf[t]
            advantages[t] = last_gae_lam = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae_lam

        returns = advantages + np.array(val_buf)

        return {
            "obs": torch.tensor(np.array(obs_buf), dtype=torch.float32),
            "actions": torch.tensor(np.array(act_buf), dtype=torch.float32),
            "logprobs": torch.tensor(np.array(logp_buf), dtype=torch.float32),
            "advantages": torch.tensor(advantages, dtype=torch.float32),
            "returns": torch.tensor(returns, dtype=torch.float32),
            "mean_reward": float(np.mean(rew_buf))
        }

    def train_step(self, trajectory: Dict[str, torch.Tensor], batch_size: int = 32, epochs: int = 4) -> float:
        """Aplica épocas de optimización PPO con clipping de ventaja y ratio."""
        b_obs = trajectory["obs"]
        b_act = trajectory["actions"]
        b_logp = trajectory["logprobs"]
        b_adv = trajectory["advantages"]
        b_ret = trajectory["returns"]

        # Normalización de ventajas para estabilidad numérica
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        dataset_size = b_obs.shape[0]

        total_loss = 0.0

        for _ in range(epochs):
            indices = np.random.permutation(dataset_size)
            for start in range(0, dataset_size, batch_size):
                end = start + batch_size
                m_idx = indices[start:end]

                _, new_logp, entropy, new_val = self.policy.get_action_and_value(b_obs[m_idx], b_act[m_idx])
                log_ratio = new_logp - b_logp[m_idx]
                ratio = torch.exp(log_ratio)

                # Pérdida PPO recortada (Actor)
                pg_loss1 = -b_adv[m_idx] * ratio
                pg_loss2 = -b_adv[m_idx] * torch.clamp(ratio, 1.0 - self.clip_coef, 1.0 + self.clip_coef)
                actor_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Pérdida de Valor (Crítico)
                critic_loss = 0.5 * ((new_val - b_ret[m_idx]) ** 2).mean()

                # Pérdida de Entropía
                entropy_loss = entropy.mean()

                loss = actor_loss + self.vf_coef * critic_loss - self.ent_coef * entropy_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
                self.optimizer.step()

                total_loss += loss.item()

        return total_loss / (epochs * (dataset_size // batch_size))

    def save(self, filepath: str) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "policy_state_dict": self.policy.state_dict(),
            "normalizer_mean": self.obs_normalizer.mean,
            "normalizer_var": self.obs_normalizer.var,
            "normalizer_count": self.obs_normalizer.count
        }, str(path))

    def load(self, filepath: str) -> None:
        path = Path(filepath)
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
        self.policy.load_state_dict(checkpoint["policy_state_dict"])
        self.obs_normalizer.mean = checkpoint["normalizer_mean"]
        self.obs_normalizer.var = checkpoint["normalizer_var"]
        self.obs_normalizer.count = checkpoint["normalizer_count"]
