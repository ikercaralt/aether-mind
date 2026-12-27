"""
AETHER-MIND ZENITH KERNEL - By Iker Caralt Amaro
Symplectic port-Hamiltonian dynamics and geometric energy integration.
"""

from __future__ import annotations

from typing import Callable, Tuple

import numpy as np
import torch
import torch.nn as nn


class NeuralHamiltonianManifold(nn.Module):
    """Hamiltonian H(q, p) = kinetic energy + learned potential energy."""

    def __init__(self, dof: int = 6) -> None:
        super().__init__()
        self.dof = dof
        cholesky_count = dof * (dof + 1) // 2
        self.l_net = nn.Sequential(
            nn.Linear(dof, 64),
            nn.Tanh(),
            nn.Linear(64, cholesky_count),
        )
        self.v_net = nn.Sequential(
            nn.Linear(dof, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
        )

    def mass_matrix(self, q: torch.Tensor) -> torch.Tensor:
        batch_size = q.shape[0]
        parameters = self.l_net(q)
        lower = torch.zeros(
            batch_size,
            self.dof,
            self.dof,
            dtype=q.dtype,
            device=q.device,
        )
        index = 0
        for row in range(self.dof):
            for column in range(row + 1):
                value = parameters[:, index]
                if row == column:
                    value = torch.exp(torch.clamp(value, -3.0, 3.0)) + 0.1
                lower[:, row, column] = value
                index += 1
        identity = torch.eye(
            self.dof,
            dtype=q.dtype,
            device=q.device,
        ).unsqueeze(0)
        return lower @ lower.transpose(1, 2) + identity * 1e-4

    def forward(self, q: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        mass = self.mass_matrix(q)
        momentum = p.unsqueeze(-1)
        solved_momentum = torch.linalg.solve(mass, momentum)
        kinetic = 0.5 * torch.bmm(
            p.unsqueeze(1),
            solved_momentum,
        ).squeeze(-1).squeeze(-1)
        potential = self.v_net(q).squeeze(-1)
        return kinetic + potential

    def canonical_vector_field(
        self,
        q: torch.Tensor,
        p: torch.Tensor,
        tau: torch.Tensor | None = None,
        damping: float = 0.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = q.detach().requires_grad_(True)
        p = p.detach().requires_grad_(True)
        hamiltonian = self.forward(q, p).sum()
        d_h_dq, d_h_dp = torch.autograd.grad(
            hamiltonian,
            (q, p),
            create_graph=True,
        )
        q_dot = d_h_dp
        p_dot = -d_h_dq
        if tau is not None:
            p_dot = p_dot + tau
        if damping > 0.0:
            p_dot = p_dot - damping * d_h_dp
        return q_dot, p_dot


class Ruth4thOrderSymplecticIntegrator:
    """Fourth-order Forest-Ruth integrator for separable Hamiltonians."""

    _cube_root_two = 2.0 ** (1.0 / 3.0)
    _denominator = 2.0 - _cube_root_two

    C1 = C4 = 1.0 / (2.0 * _denominator)
    C2 = C3 = (1.0 - _cube_root_two) / (2.0 * _denominator)
    D1 = D3 = 1.0 / _denominator
    D2 = -_cube_root_two / _denominator
    D4 = 0.0

    @classmethod
    def step(
        cls,
        q: np.ndarray,
        p: np.ndarray,
        grad_v: Callable[[np.ndarray], np.ndarray],
        mass_inv: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if dt == 0.0:
            return q.copy(), p.copy()

        q_curr = np.asarray(q, dtype=np.float64).copy()
        p_curr = np.asarray(p, dtype=np.float64).copy()
        c_values = (cls.C1, cls.C2, cls.C3, cls.C4)
        d_values = (cls.D1, cls.D2, cls.D3, cls.D4)

        for c_value, d_value in zip(c_values, d_values):
            q_curr = q_curr + c_value * dt * (mass_inv @ p_curr)
            if d_value != 0.0:
                p_curr = p_curr - d_value * dt * np.asarray(
                    grad_v(q_curr),
                    dtype=np.float64,
                )

        return q_curr, p_curr
