"""6-DOF Robotics Kernel: DH Kinematics, Damped Least Squares IK (Wampler 1986) & CBF-QP Safety (Ames 2019)."""

from __future__ import annotations
from typing import List, Optional, Tuple
import numpy as np


class Arm6DOF:
    def __init__(self) -> None:
        self.dh = np.array([
            [0.15,  0.00,  np.pi / 2.0],
            [0.00, -0.30,  0.00],
            [0.00, -0.25,  0.00],
            [0.12,  0.00,  np.pi / 2.0],
            [0.08,  0.00, -np.pi / 2.0],
            [0.08,  0.00,  0.00],
        ], dtype=np.float64)
        self.q = np.array([0.0, -0.45, 0.70, 0.0, 0.45, 0.0], dtype=np.float64)
        self.obs_center = np.array([0.22, 0.05, 0.18], dtype=np.float64)
        self.obs_radius = 0.065

    @staticmethod
    def _dh_mat(theta: float, d: float, a: float, alpha: float) -> np.ndarray:
        ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
        return np.array([
            [ct, -st * ca, st * sa, a * ct],
            [st,  ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ], dtype=np.float64)

    def fk(self, q: Optional[np.ndarray] = None) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
        q_use = self.q if q is None else q
        T = np.eye(4, dtype=np.float64)
        pts, zs = [T[:3, 3].copy()], [T[:3, 2].copy()]
        for i in range(6):
            T = T @ self._dh_mat(float(q_use[i]), self.dh[i, 0], self.dh[i, 1], self.dh[i, 2])
            pts.append(T[:3, 3].copy())
            zs.append(T[:3, 2].copy())
        return pts[-1], pts, zs

    def jacobian_linear(self, q: Optional[np.ndarray] = None) -> np.ndarray:
        p_ee, pts, zs = self.fk(q)
        J = np.zeros((3, 6), dtype=np.float64)
        for i in range(6):
            J[:, i] = np.cross(zs[i], p_ee - pts[i])
        return J

    def solve_ik_dls(self, target: np.ndarray, damping: float = 0.04, max_iters: int = 80, tol: float = 1e-3) -> Tuple[np.ndarray, bool, float]:
        q = self.q.copy()
        for _ in range(max_iters):
            p_ee, _, _ = self.fk(q)
            err = target - p_ee
            dist = float(np.linalg.norm(err))
            if dist < tol:
                return q, True, dist
            J = self.jacobian_linear(q)
            dq = J.T @ np.linalg.solve(J @ J.T + (damping ** 2) * np.eye(3), err)
            nrm = float(np.linalg.norm(dq))
            if nrm > 0.25:
                dq *= 0.25 / nrm
            q = np.clip(q + dq, -np.pi, np.pi)
        final_dist = float(np.linalg.norm(target - self.fk(q)[0]))
        return q, final_dist < tol * 3.0, final_dist

    def cbf_qp_filter(self, u_nom: np.ndarray, alpha: float = 8.0) -> Tuple[np.ndarray, bool]:
        p_ee, _, _ = self.fk()
        diff = p_ee - self.obs_center
        h_val = float(np.dot(diff, diff) - self.obs_radius ** 2)
        a_cbf = (2.0 * diff) @ self.jacobian_linear()
        c_val = float(np.dot(a_cbf, u_nom) + alpha * h_val)
        if c_val >= 0.0:
            return u_nom, False
        denom = float(np.dot(a_cbf, a_cbf))
        if denom < 1e-9:
            return u_nom, False
        return np.clip(u_nom - (c_val / denom) * a_cbf, -1.0, 1.0), True
