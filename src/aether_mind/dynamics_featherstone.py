"""
AETHER-MIND AI ENGINE - By Iker Caralt Amaro
Module: Non-linear multibody dynamics (RNEA, RK4).
Strict contract: SI units (m, kg, s, N, N*m, rad, rad/s).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class RigidLinkDynamics:
    """Inertial and geometric properties of a manipulator link."""

    mass: float
    com: np.ndarray
    inertia_tensor: np.ndarray
    damping: float = 0.05


class FeatherstoneDynamics6DOF:
    """Non-linear 6-DOF manipulator dynamics using RNEA and RK4."""

    def __init__(self, randomize_domain: bool = False, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.num_joints = 6
        self.gravity = np.array([0.0, 0.0, -9.81], dtype=np.float64)
        self.d = np.array([0.1500, 0.0, 0.0, 0.1200, 0.0800, 0.0800], dtype=np.float64)
        self.a = np.array([0.0, -0.3000, -0.2500, 0.0, 0.0, 0.0], dtype=np.float64)
        self.alpha = np.array(
            [np.pi / 2.0, 0.0, 0.0, np.pi / 2.0, -np.pi / 2.0, 0.0],
            dtype=np.float64,
        )

        base_masses = [4.2, 7.8, 3.1, 1.6, 1.4, 0.6]
        self.links: List[RigidLinkDynamics] = []
        for i, base_mass in enumerate(base_masses):
            mass_scale = rng.uniform(0.88, 1.12) if randomize_domain else 1.0
            mass = base_mass * mass_scale
            length = abs(self.a[i]) + self.d[i]
            i_xx = (1.0 / 12.0) * mass * (3 * (0.04**2) + length**2)
            inertia = np.diag(
                [max(i_xx, 0.001), max(i_xx, 0.001), max(0.5 * mass * 0.04**2, 0.001)]
            )
            com = np.array([self.a[i] / 2.0, 0.0, self.d[i] / 2.0], dtype=np.float64)
            damping = float(rng.uniform(0.02, 0.08) if randomize_domain else 0.05)
            self.links.append(RigidLinkDynamics(mass, com, inertia, damping))

    def _dh_transform(self, theta: float, i: int) -> Tuple[np.ndarray, np.ndarray]:
        ct, st = np.cos(theta), np.sin(theta)
        ca, sa = np.cos(self.alpha[i]), np.sin(self.alpha[i])
        rotation = np.array(
            [
                [ct, -st * ca, st * sa],
                [st, ct * ca, -ct * sa],
                [0.0, sa, ca],
            ],
            dtype=np.float64,
        )
        position = np.array(
            [self.a[i] * ct, self.a[i] * st, self.d[i]],
            dtype=np.float64,
        )
        return rotation, position

    def rnea_inverse_dynamics(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        q_ddot: np.ndarray,
        f_ext: np.ndarray | None = None,
    ) -> np.ndarray:
        angular_velocity = [np.zeros(3, dtype=np.float64)]
        angular_acceleration = [np.zeros(3, dtype=np.float64)]
        linear_acceleration = [-self.gravity.copy()]
        rotations: List[np.ndarray] = []
        positions: List[np.ndarray] = []

        for i in range(self.num_joints):
            rotation, position = self._dh_transform(q[i], i)
            rotations.append(rotation)
            positions.append(position)
            z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

            w_next = rotations[i].T @ angular_velocity[i] + z_axis * q_dot[i]
            w_dot_next = (
                rotations[i].T @ angular_acceleration[i]
                + z_axis * q_ddot[i]
                + np.cross(w_next, z_axis * q_dot[i])
            )
            v_dot_next = rotations[i].T @ (
                linear_acceleration[i]
                + np.cross(angular_acceleration[i], position)
                + np.cross(
                    angular_velocity[i],
                    np.cross(angular_velocity[i], position),
                )
            )
            angular_velocity.append(w_next)
            angular_acceleration.append(w_dot_next)
            linear_acceleration.append(v_dot_next)

        forces = [np.zeros(3, dtype=np.float64) for _ in range(self.num_joints + 1)]
        moments = [np.zeros(3, dtype=np.float64) for _ in range(self.num_joints + 1)]
        if f_ext is not None:
            forces[self.num_joints] = f_ext[:3]
            moments[self.num_joints] = f_ext[3:]

        torques = np.zeros(self.num_joints, dtype=np.float64)
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)

        for i in reversed(range(self.num_joints)):
            link = self.links[i]
            w_i = angular_velocity[i + 1]
            w_dot_i = angular_acceleration[i + 1]
            v_dot_com = (
                linear_acceleration[i + 1]
                + np.cross(w_dot_i, link.com)
                + np.cross(w_i, np.cross(w_i, link.com))
            )

            force_i = link.mass * v_dot_com
            moment_i = (
                link.inertia_tensor @ w_dot_i
                + np.cross(w_i, link.inertia_tensor @ w_i)
            )

            if i == self.num_joints - 1:
                force_next = forces[self.num_joints]
                moment_next = moments[self.num_joints]
            else:
                force_next = rotations[i + 1] @ forces[i + 2]
                moment_next = (
                    rotations[i + 1] @ moments[i + 2]
                    + np.cross(positions[i + 1], force_next)
                )

            force_current = force_next + force_i
            moment_current = (
                moment_next
                + moment_i
                + np.cross(link.com, force_i)
            )
            torques[i] = float(np.dot(moment_current, z_axis)) + link.damping * q_dot[i]

        return torques

    def compute_mass_matrix(self, q: np.ndarray) -> np.ndarray:
        """Compute M(q) from spatial manipulator Jacobians and link inertias."""
        mass_matrix = np.zeros(
            (self.num_joints, self.num_joints),
            dtype=np.float64,
        )
        transform = np.eye(4, dtype=np.float64)

        joint_origins: List[np.ndarray] = []
        joint_axes: List[np.ndarray] = []

        for i in range(self.num_joints):
            rotation, position = self._dh_transform(q[i], i)
            block = np.eye(4, dtype=np.float64)
            block[:3, :3] = rotation
            block[:3, 3] = position
            transform = transform @ block
            joint_origins.append(transform[:3, 3].copy())
            joint_axes.append(transform[:3, :3] @ np.array([0.0, 0.0, 1.0]))

            link = self.links[i]
            com = joint_origins[-1] + transform[:3, :3] @ link.com
            linear_jacobian = np.zeros((3, self.num_joints), dtype=np.float64)
            angular_jacobian = np.zeros((3, self.num_joints), dtype=np.float64)

            for column in range(i + 1):
                angular_jacobian[:, column] = joint_axes[column]
                linear_jacobian[:, column] = np.cross(
                    joint_axes[column],
                    com - joint_origins[column],
                )

            rotation_world = transform[:3, :3]
            inertia_world = (
                rotation_world
                @ link.inertia_tensor
                @ rotation_world.T
            )
            mass_matrix += (
                link.mass * linear_jacobian.T @ linear_jacobian
                + angular_jacobian.T @ inertia_world @ angular_jacobian
            )

        mass_matrix = 0.5 * (mass_matrix + mass_matrix.T)
        mass_matrix += np.eye(self.num_joints) * 1e-4
        return mass_matrix

    def forward_dynamics_aba(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        tau: np.ndarray,
    ) -> np.ndarray:
        """Solve q_ddot = M(q)^-1 * (tau - h(q, q_dot))."""
        zero = np.zeros(self.num_joints, dtype=np.float64)
        h = self.rnea_inverse_dynamics(q, q_dot, zero)
        mass = self.compute_mass_matrix(q)
        return np.linalg.solve(mass, tau - h)

    def step_rk4(
        self,
        q: np.ndarray,
        q_dot: np.ndarray,
        tau: np.ndarray,
        dt: float = 0.002,
    ) -> Tuple[np.ndarray, np.ndarray]:
        k1_v = self.forward_dynamics_aba(q, q_dot, tau)
        k1_p = q_dot

        q_k2 = q + 0.5 * dt * k1_p
        v_k2 = q_dot + 0.5 * dt * k1_v
        k2_v = self.forward_dynamics_aba(q_k2, v_k2, tau)
        k2_p = v_k2

        q_k3 = q + 0.5 * dt * k2_p
        v_k3 = q_dot + 0.5 * dt * k2_v
        k3_v = self.forward_dynamics_aba(q_k3, v_k3, tau)
        k3_p = v_k3

        q_k4 = q + dt * k3_p
        v_k4 = q_dot + dt * k3_v
        k4_v = self.forward_dynamics_aba(q_k4, v_k4, tau)
        k4_p = v_k4

        q_next = q + (dt / 6.0) * (k1_p + 2 * k2_p + 2 * k3_p + k4_p)
        q_dot_next = q_dot + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
        return q_next, q_dot_next
