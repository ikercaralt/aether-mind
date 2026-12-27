"""Electrical Engineering: AC RLC Phasors, 3-Phase Power Factor Correction, REBT Sizing & IPC-2221."""

from __future__ import annotations
import math
from typing import Dict

_STD_SECTIONS = [1.5, 2.5, 4.0, 6.0, 10.0, 16.0, 25.0, 35.0, 50.0, 70.0, 95.0, 120.0, 150.0, 185.0, 240.0]
_AMPACITY_CU = {1.5: 15.0, 2.5: 21.0, 4.0: 27.0, 6.0: 36.0, 10.0: 50.0, 16.0: 68.0, 25.0: 89.0, 35.0: 111.0, 50.0: 134.0, 70.0: 171.0, 95.0: 207.0, 120.0: 239.0, 150.0: 272.0, 185.0: 310.0, 240.0: 364.0}
_BREAKERS = [6, 10, 16, 20, 25, 32, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400]


def solve_rlc_series(r_ohm: float, l_h: float, c_f: float, f_hz: float = 50.0, v_rms: float = 230.0) -> Dict[str, float]:
    w = 2.0 * math.pi * f_hz
    xl = w * l_h
    xc = 1.0 / (w * c_f)
    z = complex(r_ohm, xl - xc)
    i_ph = complex(v_rms, 0.0) / z
    phi_rad = math.atan2(z.imag, z.real)
    s_va = v_rms * abs(i_ph)
    p_w = s_va * math.cos(phi_rad)
    q_var = s_va * math.sin(phi_rad)
    f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_h * c_f))
    return {
        "Z_abs_ohm": round(abs(z), 4),
        "XL_ohm": round(xl, 4),
        "XC_ohm": round(xc, 4),
        "I_rms_A": round(abs(i_ph), 4),
        "phi_deg": round(math.degrees(phi_rad), 2),
        "cos_phi": round(math.cos(phi_rad), 4),
        "P_W": round(p_w, 2),
        "Q_VAr": round(q_var, 2),
        "S_VA": round(s_va, 2),
        "f_resonance_Hz": round(f0, 3),
    }


def power_factor_correction(p_w: float, cos_phi1: float, cos_phi2: float, v_line: float = 400.0, f_hz: float = 50.0, three_phase: bool = True) -> Dict[str, float]:
    t1 = math.tan(math.acos(max(0.01, min(1.0, cos_phi1))))
    t2 = math.tan(math.acos(max(0.01, min(1.0, cos_phi2))))
    qc_var = max(0.0, p_w * (t1 - t2))
    w = 2.0 * math.pi * f_hz
    if three_phase:
        c_delta_uf = (qc_var / (3.0 * w * v_line ** 2)) * 1e6
        c_star_uf = 3.0 * c_delta_uf
    else:
        c_delta_uf = (qc_var / (w * v_line ** 2)) * 1e6
        c_star_uf = c_delta_uf
    return {"Qc_VAr": round(qc_var, 2), "C_delta_uF_per_phase": round(c_delta_uf, 3), "C_star_uF_per_phase": round(c_star_uf, 3)}


def size_cable_rebt(
    power_w: float, voltage_v: float = 400.0, length_m: float = 30.0,
    cos_phi: float = 0.85, max_drop_pct: float = 3.0, three_phase: bool = True, copper: bool = True,
) -> Dict[str, object]:
    gamma = 56.0 if copper else 35.0
    factor = math.sqrt(3.0) if three_phase else 2.0
    i_b = power_w / ((math.sqrt(3.0) if three_phase else 1.0) * voltage_v * cos_phi)
    du_max = voltage_v * (max_drop_pct / 100.0)
    s_drop = (factor * i_b * length_m * cos_phi) / (gamma * du_max)
    chosen = _STD_SECTIONS[-1]
    for s in _STD_SECTIONS:
        if s >= s_drop and _AMPACITY_CU[s] >= i_b:
            chosen = s
            break
    du_real = (factor * i_b * length_m * cos_phi) / (gamma * chosen)
    breaker = next((b for b in _BREAKERS if i_b <= b <= _AMPACITY_CU[chosen]), _BREAKERS[0])
    return {
        "I_design_A": round(i_b, 2),
        "S_min_drop_mm2": round(s_drop, 2),
        "S_chosen_mm2": chosen,
        "I_max_cable_A": _AMPACITY_CU[chosen],
        "drop_V": round(du_real, 2),
        "drop_pct": round((du_real / voltage_v) * 100.0, 2),
        "breaker_A": breaker,
    }


def ipc2221_trace_width(current_a: float, temp_rise_c: float = 10.0, copper_oz: float = 1.0, external: bool = True) -> Dict[str, float]:
    k = 0.048 if external else 0.024
    area_mil2 = (current_a / (k * (temp_rise_c ** 0.44))) ** (1.0 / 0.725)
    thick_mil = copper_oz * 1.378
    width_mil = area_mil2 / thick_mil
    return {"area_mil2": round(area_mil2, 2), "width_mil": round(width_mil, 2), "width_mm": round(width_mil * 0.0254, 4)}
