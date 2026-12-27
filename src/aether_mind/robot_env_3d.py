"""
AETHER-MIND AI ENGINE — By Iker Caralt Amaro
Module: Continuous 3D Simulation Environment for 6-DOF Serial Robotic Manipulator
Kinematics: Denavit-Hartenberg (DH) Formulation & Obstacle Collision Checks
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np


class RobotArmEnv3D:
    """Entorno físico 3D para control continuo de un brazo articulado 6-DOF."""

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            np.random.seed(seed)

        # Parámetros Denavit-Hartenberg [d (m), a (m), alpha (rad)]
        self.dh_params = np.array([
            [0.1500,  0.0000,  np.pi / 2.0],
            [0.0000, -0.3000,  0.0000],
            [0.0000, -0.2500,  0.0000],
            [0.1200,  0.0000,  np.pi / 2.0],
            [0.0800,  0.0000, -np.pi / 2.0],
            [0.0800,  0.0000,  0.0000]
        ], dtype=np.float64)

        self.num_joints = 6
        self.joint_limits = np.array([
            [-np.pi, np.pi],
            [-np.pi * 0.75, np.pi * 0.75],
            [-np.pi * 0.85, np.pi * 0.85],
            [-np.pi, np.pi],
            [-np.pi * 0.75, np.pi * 0.75],
            [-np.pi, np.pi]
        ], dtype=np.float64)

        # Entorno cartesiano y obstáculos
        self.obstacle_center = np.array([0.22, 0.05, 0.18], dtype=np.float64)
        self.obstacle_radius = 0.065
        self.max_action_delta = 0.06  # rad/paso
        self.max_steps = 60
        self.current_step = 0

        # Estado interno
        self.joint_angles = np.zeros(self.num_joints, dtype=np.float64)
        self.target_pos = np.array([0.35, 0.15, 0.30], dtype=np.float64)

    @staticmethod
    def _dh_matrix(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(alpha), np.sin(alpha)
        return np.array([
            [ct, -st * ca,  st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0.0,     sa,       ca,      d],
            [0.0,    0.0,      0.0,    1.0]
        ], dtype=np.float64)

    def forward_kinematics(self, q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[np.ndarray]]:
        """Calcula la pose del efector final y todas las articulaciones intermedias."""
        if q is None:
            q = self.joint_angles

        T = np.eye(4, dtype=np.float64)
        joint_positions = [T[:3, 3].copy()]

        for i in range(self.num_joints):
            d, a, alpha = self.dh_params[i]
            A = self._dh_matrix(q[i], d, a, alpha)
            T = T @ A
            joint_positions.append(T[:3, 3].copy())

        return T[:3, 3], joint_positions

    def _sample_target(self) -> np.ndarray:
        """Muestrea un objetivo cartesiano dentro del espacio de trabajo alcanzable."""
        radius = np.random.uniform(0.25, 0.45)
        angle = np.random.uniform(-np.pi * 0.5, np.pi * 0.5)
        z = np.random.uniform(0.15, 0.40)
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        return np.array([x, y, z], dtype=np.float64)

    def _get_obs(self) -> np.ndarray:
        ee_pos, _ = self.forward_kinematics()
        rel_target = self.target_pos - ee_pos
        dist_target = np.linalg.norm(rel_target)
        rel_obstacle = self.obstacle_center - ee_pos

        # Observación normalizada rica en señales trigonométricas y cartesianas
        obs = np.concatenate([
            np.sin(self.joint_angles),
            np.cos(self.joint_angles),
            ee_pos,
            self.target_pos,
            rel_target,
            [dist_target],
            rel_obstacle
        ], dtype=np.float64)
        return obs

    def reset(self) -> np.ndarray:
        """Reinicia el entorno con pequeñas perturbaciones seguras."""
        self.joint_angles = np.array([0.0, -0.4, 0.5, 0.0, 0.4, 0.0], dtype=np.float64)
        self.joint_angles += np.random.uniform(-0.05, 0.05, size=self.num_joints)
        self.target_pos = self._sample_target()
        self.current_step = 0
        return self._get_obs()

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict[str, float]]:
        """Aplica delta de ángulos articulares, computa colisiones y recompensas."""
        self.current_step += 1
        action = np.clip(action, -1.0, 1.0)
        delta_q = action * self.max_action_delta
        self.joint_angles += delta_q

        # Aplicar límites articulares
        for i in range(self.num_joints):
            self.joint_angles[i] = np.clip(
                self.joint_angles[i],
                self.joint_limits[i, 0],
                self.joint_limits[i, 1]
            )

        ee_pos, joint_positions = self.forward_kinematics()
        dist_target = float(np.linalg.norm(self.target_pos - ee_pos))

        # 1. Comprobación de Colisiones con Obstáculos Esféricos
        collision = False
        for pos in joint_positions:
            if np.linalg.norm(pos - self.obstacle_center) < self.obstacle_radius:
                collision = True
                break
            if pos[2] < 0.0:  # Colisión con el suelo Z < 0
                collision = True
                break

        # 2. Función de Recompensa Densa Multi-Objetivo
        reward = -2.0 * dist_target + 6.0 * np.exp(-8.0 * dist_target) - 0.02 * float(np.sum(action ** 2))

        done = False
        reached = dist_target < 0.03  # Tolerancia cartesiana < 3 cm

        if reached:
            reward += 15.0
            done = True
        elif collision:
            reward -= 10.0
            done = True
        elif self.current_step >= self.max_steps:
            done = True

        info = {
            "dist_target": dist_target,
            "reached": float(reached),
            "collision": float(collision)
        }

        return self._get_obs(), reward, done, info
