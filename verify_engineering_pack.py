"""Deterministic Verification Suite for the Industrial, Computer & Automation Engineering Pack."""

from __future__ import annotations
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aether_mind.control_lab import analyze_state_space_lqr, analyze_tf, routh_hurwitz, tune_pid_tustin_cpp
from aether_mind.digital_algo_lab import estimate_big_o, quine_mccluskey
from aether_mind.electro_rebt import ipc2221_trace_width, power_factor_correction, size_cable_rebt, solve_rlc_series
from aether_mind.engineering_tools import run_engineering_tool
from aether_mind.fieldbus_sim import VirtualModbusSlave, build_fc03_tcp, build_fc06_tcp, modbus_crc16
from aether_mind.lab_report_gen import generate_latex_report
from aether_mind.math_verifier import analyze_fft_thd, solve_linear_verified, solve_lp_highs
from aether_mind.plc_iec61131 import CTU, GrafcetSpec, GrafcetStep, SR, TON, compile_grafcet_to_st, simulate_grafcet


def main() -> int:
    print("=" * 78)
    print(" AETHER-MIND ENGINEERING PACK VERIFICATION (8/8) — By Iker Caralt Amaro")
    print("=" * 78)

    # 1. Control Lab: Routh-Hurwitz, Bode, PID Tustin, LQR
    assert routh_hurwitz([1.0, 3.0, 3.0, 1.0])["stable"] is True
    assert routh_hurwitz([1.0, 1.0, 2.0, 8.0])["rhp_poles"] == 2
    tf = analyze_tf([2.0], [1.0, 3.0, 2.0])
    assert tf["routh_hurwitz"]["stable"] is True and abs(tf["dc_gain"] - 1.0) < 1e-6
    pid = tune_pid_tustin_cpp(2.0, 1.5, 0.2, 0.01)
    assert "std::clamp" in pid["cpp_code"]
    lqr = analyze_state_space_lqr([[0.0, 1.0], [-2.0, -3.0]], [[0.0], [1.0]], [[1.0, 0.0]])
    assert lqr["controllable"] and lqr["observable"] and lqr["closed_loop_stable"]
    print(f"[1/8] Control Lab (Routh, Bode, PID Tustin, LQR K={lqr['lqr_gain_K']}): PASS")

    # 2. PLC IEC 61131-3: TON/CTU/SR + GRAFCET -> ST
    ton = TON(preset_s=0.5)
    assert not ton.step(True, 0.3) and ton.step(True, 0.25)
    ctu = CTU(pv=2)
    assert not ctu.step(True) and not ctu.step(False) and ctu.step(True)
    sr = SR(); assert sr.step(True, False) and not sr.step(True, True)
    spec = GrafcetSpec("Prensa", 0, [
        GrafcetStep(0, "Reposo", ["L_VERDE"], 1, "bStart AND bSeg"),
        GrafcetStep(1, "Bajar", ["EV_BAJAR"], 0, "fcAbajo"),
    ], ["bStart", "bSeg", "fcAbajo"])
    st_code = compile_grafcet_to_st(spec)
    assert "CASE iStep OF" in st_code and "EV_BAJAR := TRUE;" in st_code
    tr = simulate_grafcet(spec, [{"bStart": True, "bSeg": True, "fcAbajo": False}, {"bStart": False, "bSeg": True, "fcAbajo": True}])
    assert tr[0]["step"] == 0 and tr[1]["step"] == 1
    print("[2/8] PLC IEC 61131-3 (TON/CTU/SR + GRAFCET -> Structured Text): PASS")

    # 3. Electrotecnia: RLC + cos(phi) + REBT + IPC-2221
    rlc = solve_rlc_series(10.0, 0.1, 100e-6, f_hz=50.0, v_rms=230.0)
    assert abs(rlc["f_resonance_Hz"] - 50.329) < 0.05
    pfc = power_factor_correction(10000.0, 0.70, 0.95, 400.0, 50.0, True)
    assert 6800.0 < pfc["Qc_VAr"] < 7050.0
    rebt = size_cable_rebt(11000.0, 400.0, 35.0, 0.85, 3.0, True)
    assert rebt["S_chosen_mm2"] >= 2.5 and rebt["drop_pct"] <= 3.0
    ipc = ipc2221_trace_width(3.0, 10.0, 1.0, True)
    assert ipc["width_mm"] > 0.5
    print(f"[3/8] Electrotecnia (RLC f0={rlc['f_resonance_Hz']}Hz, Qc={pfc['Qc_VAr']}VAr, REBT={rebt['S_chosen_mm2']}mm2): PASS")

    # 4. Digital & Algoritmos: Quine-McCluskey + VHDL + Big-O
    qm = quine_mccluskey(4, [0, 1, 2, 5, 8, 9, 10], dont_cares=[14])
    assert "entity qm_logic" in qm["vhdl"] and len(qm["implicants"]) <= 4
    bo = estimate_big_o(lambda n: sum(range(n)), [10000, 20000, 40000, 80000], repeats=2)
    assert bo["best_class"] in ("O(n)", "O(n log n)")
    print(f"[4/8] Digital/Algos (QM SOP={qm['sop']}, Big-O={bo['best_class']}): PASS")

    # 5. Math Verifier: Linear, FFT+THD, HiGHS LP
    lin = solve_linear_verified([[3.0, 1.0], [1.0, 2.0]], [9.0, 8.0])
    assert np.allclose(lin["x"], [2.0, 3.0]) and lin["residual_norm"] < 1e-9
    fs = 2000.0; t = np.linspace(0.0, 1.0, int(fs), endpoint=False)
    sig = 10.0 * np.sin(2 * math.pi * 50 * t) + 1.0 * np.sin(2 * math.pi * 150 * t)
    fft = analyze_fft_thd(sig.tolist(), fs)
    assert abs(fft["fundamental_hz"] - 50.0) < 1.5 and 9.0 < fft["thd_pct"] < 11.0
    lp = solve_lp_highs([-3.0, -2.0], [[2.0, 1.0], [1.0, 2.0]], [18.0, 12.0])
    assert lp["success"] and abs(lp["opt_value"] - (-28.0)) < 1e-5
    print(f"[5/8] Math Verifier (Linear OK, FFT f1={fft['fundamental_hz']}Hz THD={fft['thd_pct']}%, LP={lp['opt_value']}): PASS")

    # 6. Fieldbus Modbus TCP/RTU + CRC-16
    assert modbus_crc16(b"\x01\x03\x00\x00\x00\x02") == 0x0BC4  # 0xC4, 0x0B little-endian
    slave = VirtualModbusSlave()
    resp_w = slave.handle_tcp_frame(build_fc06_tcp(1, 1, 10, 4321))
    resp_r = slave.handle_tcp_frame(build_fc03_tcp(2, 1, 10, 1))
    assert resp_w[-2:] == b"\x10\xe1" and int.from_bytes(resp_r[-2:], "big") == 4321
    print("[6/8] Fieldbus Modbus (CRC-16=0x0BC4, FC06/FC03 loopback OK): PASS")

    # 7. LaTeX Lab Report Generator
    with tempfile.TemporaryDirectory() as td:
        tex_p = generate_latex_report(
            "Practica PID & REBT", "Iker Caralt Amaro",
            [("Objetivo", "Disenar controlador digital Tustin.")],
            ["G(s) = \\frac{2}{s^2 + 3s + 2}"],
            {"Cable_REBT": f"{rebt['S_chosen_mm2']} mm2", "THD": f"{fft['thd_pct']} %"},
            out_path=str(Path(td) / "report.tex"),
        )
        content = tex_p.read_text(encoding="utf-8")
        assert "\\begin{document}" in content and "booktabs" in content
    print("[7/8] LaTeX / Overleaf Lab Report Generator: PASS")

    # 8. Dispatcher unificado para AetherAgent
    res_tool = run_engineering_tool("rebt_cable", {"power_w": 11000.0, "voltage_v": 400.0, "length_m": 35.0})
    assert res_tool["S_chosen_mm2"] == rebt["S_chosen_mm2"]
    print("[8/8] Engineering Tool Dispatcher (14 tools listas para AetherAgent): PASS")

    print("=" * 78)
    print(" 8/8 PACK INDUSTRIAL/INFORMATICA/AUTOMATICA CERTIFICADO (0 ERRORES)")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
