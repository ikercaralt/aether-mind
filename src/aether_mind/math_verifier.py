"""Verified Math Engine: Eigen/Linear, FFT+THD, LP/MILP (SciPy HiGHS) & Optional SymPy Symbolic Ops."""

from __future__ import annotations
from typing import Dict, List
import numpy as np
from scipy.optimize import linprog


def solve_linear_verified(A: List[List[float]], b: List[float]) -> Dict[str, object]:
    Am = np.array(A, dtype=np.float64)
    bv = np.array(b, dtype=np.float64)
    x = np.linalg.solve(Am, bv)
    resid = float(np.linalg.norm(Am @ x - bv))
    return {"x": np.round(x, 8).tolist(), "residual_norm": resid, "cond": round(float(np.linalg.cond(Am)), 4)}


def analyze_fft_thd(samples: List[float], fs_hz: float) -> Dict[str, float]:
    sig = np.array(samples, dtype=np.float64)
    n = len(sig)
    if n < 2 or fs_hz <= 0.0 or not np.all(np.isfinite(sig)):
        raise ValueError("Se requieren muestras finitas y una frecuencia de muestreo positiva.")
    win = np.hanning(n)
    mag = (2.0 / max(np.sum(win), 1e-9)) * np.abs(np.fft.rfft(sig * win))
    freqs = np.fft.rfftfreq(n, d=1.0 / fs_hz)
    peak = int(np.argmax(mag[1:])) + 1
    f1 = float(mag[peak])
    fundamental_hz = float(freqs[peak])
    bin_resolution = fs_hz / n
    harmonic_power = 0.0
    harmonic_index = 2
    while harmonic_index * fundamental_hz < fs_hz / 2.0:
        target_hz = harmonic_index * fundamental_hz
        target_bin = int(np.argmin(np.abs(freqs - target_hz)))
        if abs(float(freqs[target_bin]) - target_hz) <= max(bin_resolution * 1.5, 1e-9):
            harmonic_power += float(mag[target_bin] ** 2)
        harmonic_index += 1
    harm = float(np.sqrt(harmonic_power))
    thd_pct = (harm / max(f1, 1e-12)) * 100.0
    return {"fundamental_hz": round(fundamental_hz, 2), "fundamental_amp": round(f1, 4), "thd_pct": round(thd_pct, 3)}


def solve_lp_highs(c: List[float], A_ub: List[List[float]], b_ub: List[float]) -> Dict[str, object]:
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, method="highs")
    return {"success": bool(res.success), "status": str(res.message), "opt_value": float(res.fun) if res.success else None, "x": [round(float(v), 6) for v in res.x] if res.success else []}


def symbolic_compute(expr_str: str, var_name: str = "x", op: str = "diff") -> Dict[str, str]:
    try:
        import sympy as sp
    except ImportError:
        return {"error": "SymPy no instalado (pip install sympy) para calculo simbolico."}
    x = sp.Symbol(var_name)
    s = sp.Symbol("s")
    expr = sp.sympify(expr_str)
    if op == "diff":
        out = sp.diff(expr, x)
    elif op == "integrate":
        out = sp.integrate(expr, x)
    elif op == "laplace":
        out = sp.laplace_transform(expr, x, s, noconds=True)
    elif op == "simplify":
        out = sp.simplify(expr)
    else:
        return {"error": f"Operacion no soportada: {op}"}
    return {"result": str(out), "latex": sp.latex(out)}
