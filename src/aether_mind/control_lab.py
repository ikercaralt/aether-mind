"""Classical & Modern Control Lab: Routh-Hurwitz, Bode/Margins, Step, PID Tustin, Controllability/Observability & LQR."""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import numpy as np
from scipy import linalg, signal


def routh_hurwitz(den: List[float]) -> Dict[str, object]:
    coeffs = np.array(den, dtype=np.float64)
    while len(coeffs) > 1 and abs(coeffs[0]) < 1e-12:
        coeffs = coeffs[1:]
    n = len(coeffs) - 1
    if n <= 0:
        return {"stable": True, "rhp_poles": 0, "first_col": coeffs.tolist()}
    cols = (n + 2) // 2
    R = np.zeros((n + 1, cols), dtype=np.float64)
    R[0, : len(coeffs[0::2])] = coeffs[0::2]
    R[1, : len(coeffs[1::2])] = coeffs[1::2]
    eps = 1e-9
    for i in range(2, n + 1):
        pivot = R[i - 1, 0]
        if abs(pivot) < 1e-12:
            pivot = eps
            R[i - 1, 0] = eps
        for j in range(cols - 1):
            R[i, j] = (pivot * R[i - 2, j + 1] - R[i - 2, 0] * R[i - 1, j + 1]) / pivot
    first_col = R[:, 0]
    signs = [1 if v > 1e-11 else (-1 if v < -1e-11 else 0) for v in first_col]
    nz = [s for s in signs if s != 0]
    changes = sum(1 for a, b in zip(nz, nz[1:]) if a != b)
    has_zero = any(s == 0 for s in signs)
    return {
        "stable": (changes == 0 and not has_zero),
        "rhp_poles": int(changes),
        "first_col": [round(float(x), 6) for x in first_col],
    }


def analyze_tf(num: List[float], den: List[float]) -> Dict[str, object]:
    sys_c = signal.TransferFunction(num, den)
    zeros, poles, _ = signal.tf2zpk(num, den)
    w = np.logspace(-3, 4, 4000)
    _, h = signal.freqs(num, den, worN=w)
    mag = np.abs(h)
    phase_deg = np.degrees(np.unwrap(np.angle(h)))

    # Gain crossover (|H| = 1) -> Phase Margin
    pm_deg: Optional[float] = None
    w_gc: Optional[float] = None
    cross_g = np.where(np.diff(np.sign(mag - 1.0)))[0]
    if len(cross_g) > 0:
        idx = int(cross_g[0])
        w_gc = float(w[idx])
        pm_deg = float(180.0 + phase_deg[idx])

    # Phase crossover (phase = -180 deg) -> Gain Margin
    gm_db: Optional[float] = None
    w_pc: Optional[float] = None
    cross_p = np.where(np.diff(np.sign(phase_deg + 180.0)))[0]
    if len(cross_p) > 0:
        idx = int(cross_p[0])
        w_pc = float(w[idx])
        gm_db = float(-20.0 * np.log10(max(mag[idx], 1e-12)))

    t_s, y_s = signal.step(sys_c, N=1000)
    y_inf = float(y_s[-1]) if np.all(np.isfinite(y_s)) else float("nan")
    overshoot = float(max(0.0, (np.max(y_s) - y_inf) / abs(y_inf) * 100.0)) if (np.isfinite(y_inf) and abs(y_inf) > 1e-9) else 0.0
    settle = float("nan")
    if np.isfinite(y_inf) and abs(y_inf) > 1e-9:
        out_band = np.where(np.abs(y_s - y_inf) > 0.02 * abs(y_inf))[0]
        settle = float(t_s[out_band[-1]]) if len(out_band) else 0.0

    rh = routh_hurwitz(den)
    return {
        "routh_hurwitz": rh,
        "poles": [f"{p.real:.4f}{p.imag:+.4f}j" for p in poles],
        "zeros": [f"{z.real:.4f}{z.imag:+.4f}j" for z in zeros],
        "dc_gain": float(num[-1] / den[-1]) if abs(den[-1]) > 1e-12 else None,
        "phase_margin_deg": round(pm_deg, 2) if pm_deg is not None else None,
        "w_gc_rad_s": round(w_gc, 4) if w_gc is not None else None,
        "gain_margin_db": round(gm_db, 2) if gm_db is not None else None,
        "w_pc_rad_s": round(w_pc, 4) if w_pc is not None else None,
        "step_overshoot_pct": round(overshoot, 2),
        "settling_time_2pct_s": round(settle, 4) if np.isfinite(settle) else None,
    }


def tune_pid_tustin_cpp(k_plant: float, tau: float, theta: float, ts: float = 0.01) -> Dict[str, object]:
    th = max(theta, 1e-4)
    kp = (1.2 * tau) / (k_plant * th)
    ti, td = 2.0 * th, 0.5 * th
    ki, kd = kp / ti, kp * td
    b0 = kp + 0.5 * ki * ts + (2.0 * kd / ts)
    b1 = -kp + 0.5 * ki * ts - (4.0 * kd / ts)
    b2 = 2.0 * kd / ts
    cpp = (
        "#include <algorithm>\n"
        "struct PidTustin {\n"
        "  float u_prev = 0.0f, e1 = 0.0f, e2 = 0.0f;\n"
        "  float u_min = -100.0f, u_max = 100.0f;\n"
        f"  float step(float sp, float pv) noexcept {{\n"
        "    float e = sp - pv;\n"
        f"    float u = u_prev + {b0:.6f}f * e + {b1:.6f}f * e1 + {b2:.6f}f * e2;\n"
        "    u = std::clamp(u, u_min, u_max);\n"
        "    e2 = e1; e1 = e; u_prev = u;\n"
        "    return u;\n"
        "  }\n"
        "};\n"
    )
    return {"kp": round(kp, 5), "ki": round(ki, 5), "kd": round(kd, 5), "b": [b0, b1, b2], "cpp_code": cpp}


def analyze_state_space_lqr(
    A: List[List[float]], B: List[List[float]], C: List[List[float]],
    Q: Optional[List[List[float]]] = None, R: Optional[List[List[float]]] = None,
) -> Dict[str, object]:
    Am = np.array(A, dtype=np.float64)
    Bm = np.array(B, dtype=np.float64)
    Cm = np.array(C, dtype=np.float64)
    n = Am.shape[0]
    m = Bm.shape[1]
    Qm = np.eye(n) if Q is None else np.array(Q, dtype=np.float64)
    Rm = np.eye(m) if R is None else np.array(R, dtype=np.float64)

    ctrb = np.hstack([np.linalg.matrix_power(Am, i) @ Bm for i in range(n)])
    obsv = np.vstack([Cm @ np.linalg.matrix_power(Am, i) for i in range(n)])
    r_c, r_o = int(np.linalg.matrix_rank(ctrb)), int(np.linalg.matrix_rank(obsv))

    P = linalg.solve_continuous_are(Am, Bm, Qm, Rm)
    K = np.linalg.solve(Rm, Bm.T @ P)
    eigs_cl = np.linalg.eigvals(Am - Bm @ K)
    return {
        "n_states": n,
        "controllability_rank": r_c,
        "controllable": r_c == n,
        "observability_rank": r_o,
        "observable": r_o == n,
        "lqr_gain_K": np.round(K, 5).tolist(),
        "closed_loop_eigs": [f"{e.real:.4f}{e.imag:+.4f}j" for e in eigs_cl],
        "closed_loop_stable": bool(np.all(np.real(eigs_cl) < 0.0)),
    }
