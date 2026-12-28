"""
AETHER-MIND ZENITH KERNEL - By Iker Caralt Amaro
Control Barrier Function safety filtering.
"""

from __future__ import annotations

import numpy as np


class ControlBarrierFunctionQP:
    """Minimum-change projection for obstacle and floor barriers."""

    def __init__(
        self,
        obstacle_pos: np.ndarray,
        obstacle_radius: float = 0.07,
        cbf_alpha: float = 8.0,
        z_floor: float = 0.03,
    ) -> None:
        self.obs_p = np.asarray(obstacle_pos, dtype=np.float64)
        self.obs_r = float(obstacle_radius)
        self.alpha = float(cbf_alpha)
        self.z_floor = float(z_floor)

    def evaluate_barrier(self, ee_pos: np.ndarray) -> float:
        position = np.asarray(ee_pos, dtype=np.float64)
        obstacle_h = (
            float(np.sum((position - self.obs_p) ** 2))
            - self.obs_r**2
        )
        floor_h = float(position[2] - self.z_floor)
        return min(obstacle_h, floor_h)

    def filter_action(
        self,
        ee_pos: np.ndarray,
        jacobian_linear: np.ndarray,
        nominal_joint_velocity: np.ndarray,
    ) -> tuple[np.ndarray, bool]:
        position = np.asarray(ee_pos, dtype=np.float64)
        jacobian = np.asarray(jacobian_linear, dtype=np.float64)
        nominal = np.asarray(nominal_joint_velocity, dtype=np.float64)
        if jacobian.shape[1] != nominal.shape[0]:
            raise ValueError("Jacobian columns must match joint velocity length")

        safe_velocity = nominal.copy()
        intervened = False

        difference = position - self.obs_p
        obstacle_h = float(
            np.sum(difference**2) - self.obs_r**2
        )
        obstacle_gradient = 2.0 * difference
        obstacle_coeff = obstacle_gradient @ jacobian
        obstacle_constraint = (
            np.dot(obstacle_coeff, safe_velocity)
            + self.alpha * obstacle_h
        )

        if obstacle_constraint < 0.0:
            norm_squared = float(np.sum(obstacle_coeff**2))
            if norm_squared >= 1e-9:
                correction = (
                    obstacle_constraint / norm_squared
                ) * obstacle_coeff
                safe_velocity = safe_velocity - correction
                intervened = True

        floor_h = float(position[2] - self.z_floor)
        floor_coeff = np.zeros(nominal.shape[0], dtype=np.float64)
        if jacobian.shape[0] >= 3:
            floor_coeff = jacobian[2]
        floor_constraint = (
            np.dot(floor_coeff, safe_velocity)
            + self.alpha * floor_h
        )
        if floor_constraint < 0.0:
            norm_squared = float(np.sum(floor_coeff**2))
            if norm_squared >= 1e-9:
                safe_velocity = safe_velocity - (
                    floor_constraint / norm_squared
                ) * floor_coeff
                intervened = True

        return np.clip(safe_velocity, -1.0, 1.0), intervened
