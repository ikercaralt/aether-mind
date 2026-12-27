"""
AETHER-MIND ZENITH KERNEL - By Iker Caralt Amaro
Differentiable CAD-FEA stress and mass geometry.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim


class DifferentiableInvoluteToothFEA(nn.Module):
    """Differentiable analytical tooth model for gear geometry optimization."""

    def __init__(
        self,
        num_teeth: int = 20,
        E_pa: float = 193.0e9,
        nu: float = 0.29,
    ) -> None:
        super().__init__()
        self.num_teeth = num_teeth
        self.E = E_pa
        self.nu = nu
        self.G = E_pa / (2.0 * (1.0 + nu))

    def forward(
        self,
        cad_params: torch.Tensor,
        target_torque_nm: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if cad_params.numel() != 2:
            raise ValueError("cad_params must contain [module_m, face_width_m]")

        module_m = cad_params[0]
        face_width_m = cad_params[1]
        pitch_radius = 0.5 * module_m * self.num_teeth
        tooth_height = 2.25 * module_m
        root_thickness = module_m * torch.pi * 0.58

        tangential_force = target_torque_nm / pitch_radius
        inertia_root = (
            1.0 / 12.0
        ) * face_width_m * torch.pow(root_thickness, 3)
        area_root = face_width_m * root_thickness
        bending_moment = tangential_force * tooth_height

        r_fillet = 0.38 * module_m
        stress_concentration = (
            1.18
            + 0.22 * torch.pow(root_thickness / r_fillet, 0.30)
        )
        bending_stress = (
            bending_moment * (root_thickness / 2.0)
        ) / (inertia_root + 1e-12) * stress_concentration
        shear_stress = 1.5 * (tangential_force / (area_root + 1e-12))
        von_mises_pa = torch.sqrt(
            torch.pow(bending_stress, 2)
            + 3.0 * torch.pow(shear_stress, 2)
        )
        von_mises_mpa = von_mises_pa / 1.0e6

        density = 8000.0
        blank_volume = (
            torch.pi
            * torch.pow(pitch_radius, 2)
            * face_width_m
        )
        mass_kg = blank_volume * density
        return von_mises_mpa, mass_kg


class DifferentiableCadOptimizer:
    """Minimize estimated gear mass subject to a stress limit."""

    def __init__(self, allow_stress_mpa: float = 160.0) -> None:
        self.allow_stress_mpa = allow_stress_mpa
        self.fea_model = DifferentiableInvoluteToothFEA()

    def optimize_geometry(
        self,
        torque_nm: float = 65.0,
        initial_m: float = 0.0012,
        initial_b: float = 0.008,
        steps: int = 25,
    ) -> List[Dict[str, float]]:
        params = torch.tensor(
            [initial_m, initial_b],
            dtype=torch.float32,
            requires_grad=True,
        )
        torque = torch.tensor(torque_nm, dtype=torch.float32)
        optimizer = optim.Adam([params], lr=1.5e-3)
        history: List[Dict[str, float]] = []

        for step in range(steps):
            optimizer.zero_grad()
            stress_mpa, mass = self.fea_model(params, torque)
            stress_violation = torch.relu(
                stress_mpa - self.allow_stress_mpa
            )
            loss = (
                mass * 10.0
                + torch.pow(stress_violation, 2) * 5.0
                + torch.pow(
                    stress_mpa - self.allow_stress_mpa * 0.9,
                    2,
                ) * 0.01
            )
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                params[0].clamp_(0.001, 0.020)
                params[1].clamp_(0.005, 0.080)

            history.append(
                {
                    "step": step + 1,
                    "module_mm": float(params[0].item() * 1000.0),
                    "width_mm": float(params[1].item() * 1000.0),
                    "stress_mpa": float(stress_mpa.item()),
                    "mass_g": float(mass.item() * 1000.0),
                    "certified": float(stress_mpa.item())
                    <= self.allow_stress_mpa,
                }
            )

        return history
