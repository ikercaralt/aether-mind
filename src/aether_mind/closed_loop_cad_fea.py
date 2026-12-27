"""
AETHER-MIND AI ENGINE - By Iker Caralt Amaro
Module: Closed-loop CAD-FEA structural verification.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


@dataclass
class MechanicalSpec:
    name: str
    target_torque_nm: float
    max_allowable_stress_mpa: float
    target_safety_factor: float = 1.35


@dataclass
class RedesignAuditRecord:
    iteration: int
    module_m: float
    face_width_m: float
    material: str
    max_stress_mpa: float
    safety_factor: float
    certified: bool
    diagnostic_token: str


class AutonomousCadFeaOptimizationLoop:
    """Reflexive structural redesign guided by an engineering stress estimate."""

    def __init__(self) -> None:
        self.materials_db = {
            "Aluminio 6061-T6": {"yield_mpa": 270.0, "E_gpa": 68.9, "cost_factor": 1.0},
            "Acero AISI 304": {"yield_mpa": 290.0, "E_gpa": 193.0, "cost_factor": 1.8},
            "Titanio Ti-6Al-4V": {"yield_mpa": 880.0, "E_gpa": 113.8, "cost_factor": 5.2},
        }

    def solve_gear_tooth_fea(
        self,
        module_m: float,
        num_teeth: int,
        face_width_m: float,
        tangential_force_n: float,
        E_gpa: float,
    ) -> float:
        del E_gpa
        if module_m <= 0.0 or num_teeth <= 0 or face_width_m <= 0.0:
            raise ValueError("Gear dimensions must be positive")

        tooth_height = 2.25 * module_m
        tooth_thickness_root = module_m * np.pi * 0.55
        nominal_bending_pa = (
            6.0
            * tangential_force_n
            * tooth_height
        ) / (
            face_width_m * tooth_thickness_root**2
        )
        concentration_ratio = tooth_thickness_root / (0.38 * module_m)
        stress_concentration = 1.15 + 0.25 * concentration_ratio**0.35
        shear_pa = tangential_force_n / (face_width_m * tooth_thickness_root)
        von_mises_pa = np.sqrt(
            (nominal_bending_pa * stress_concentration)**2
            + 3.0 * shear_pa**2
        )
        return float(von_mises_pa / 1.0e6)

    def execute_self_correction_pipeline(
        self,
        spec: MechanicalSpec,
        initial_module: float = 0.0015,
        initial_width: float = 0.008,
        num_teeth: int = 18,
    ) -> Tuple[bool, List[RedesignAuditRecord]]:
        audit_trail: List[RedesignAuditRecord] = []
        current_module = initial_module
        current_width = initial_width
        current_material = "Aluminio 6061-T6"

        for iteration in range(1, 6):
            pitch_diameter = current_module * num_teeth
            tangential_force_n = (2.0 * spec.target_torque_nm) / pitch_diameter
            sigma_vm = self.solve_gear_tooth_fea(
                current_module,
                num_teeth,
                current_width,
                tangential_force_n,
                self.materials_db[current_material]["E_gpa"],
            )
            safety_factor = (
                spec.max_allowable_stress_mpa / max(sigma_vm, 1e-4)
            )
            certified = (
                safety_factor >= spec.target_safety_factor
                and sigma_vm <= spec.max_allowable_stress_mpa
            )

            if certified:
                diagnostic = (
                    f"STABILITY_CERTIFIED: SF={safety_factor:.2f}"
                    f" >= {spec.target_safety_factor:.2f}"
                )
            else:
                diagnostic = (
                    f"CRITICAL_STRESS_EXCEEDED: sigma_max={sigma_vm:.1f} MPa"
                    f" > {spec.max_allowable_stress_mpa:.1f} MPa"
                )

            record = RedesignAuditRecord(
                iteration=iteration,
                module_m=current_module,
                face_width_m=current_width,
                material=current_material,
                max_stress_mpa=sigma_vm,
                safety_factor=safety_factor,
                certified=certified,
                diagnostic_token=diagnostic,
            )
            audit_trail.append(record)
            if certified:
                return True, audit_trail

            if (
                sigma_vm > spec.max_allowable_stress_mpa * 1.40
                and current_material == "Aluminio 6061-T6"
            ):
                current_material = "Acero AISI 304"

            stress_ratio = sigma_vm / spec.max_allowable_stress_mpa
            current_module *= float(np.sqrt(stress_ratio) * 1.08)
            current_width *= 1.25

        return False, audit_trail
