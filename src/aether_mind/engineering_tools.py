"""Dispatches all Industrial, Automation, Electrical, Digital & Math tools for AetherAgent."""

from __future__ import annotations
from typing import Any, Dict, List

from .control_lab import analyze_state_space_lqr, analyze_tf, tune_pid_tustin_cpp
from .digital_algo_lab import quine_mccluskey
from .electro_rebt import ipc2221_trace_width, power_factor_correction, size_cable_rebt, solve_rlc_series
from .lab_report_gen import generate_latex_report
from .math_verifier import analyze_fft_thd, solve_linear_verified, solve_lp_highs, symbolic_compute
from .paths import export_dir
from .plc_iec61131 import GrafcetSpec, GrafcetStep, compile_grafcet_to_st

ENGINEERING_TOOL_NAMES = (
    "analyze_tf", "tune_pid_cpp", "analyze_lqr", "compile_grafcet_st",
    "solve_rlc", "power_factor_corr", "rebt_cable", "ipc2221_trace",
    "quine_mccluskey", "solve_linear", "fft_thd", "solve_lp", "sympy_math", "generate_latex",
)


def run_engineering_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "analyze_tf":
        return analyze_tf(args["num"], args["den"])
    if name == "tune_pid_cpp":
        return tune_pid_tustin_cpp(float(args["k"]), float(args["tau"]), float(args["theta"]), float(args.get("ts", 0.01)))
    if name == "analyze_lqr":
        return analyze_state_space_lqr(args["A"], args["B"], args["C"], args.get("Q"), args.get("R"))
    if name == "compile_grafcet_st":
        steps = [GrafcetStep(int(s["id"]), str(s["name"]), list(s["outputs"]), int(s["next"]), str(s["cond"])) for s in args["steps"]]
        spec = GrafcetSpec(str(args.get("program", "PLC_Main")), int(args.get("initial_step", steps[0].step_id)), steps, list(args.get("vars", [])))
        return {"structured_text": compile_grafcet_to_st(spec)}
    if name == "solve_rlc":
        return solve_rlc_series(float(args["R"]), float(args["L"]), float(args["C"]), float(args.get("f_hz", 50.0)), float(args.get("v_rms", 230.0)))
    if name == "power_factor_corr":
        return power_factor_correction(float(args["P_w"]), float(args["cos1"]), float(args["cos2"]), float(args.get("v_line", 400.0)), float(args.get("f_hz", 50.0)), bool(args.get("three_phase", True)))
    if name == "rebt_cable":
        return size_cable_rebt(float(args["power_w"]), float(args.get("voltage_v", 400.0)), float(args.get("length_m", 30.0)), float(args.get("cos_phi", 0.85)), float(args.get("max_drop_pct", 3.0)), bool(args.get("three_phase", True)))
    if name == "ipc2221_trace":
        return ipc2221_trace_width(float(args["current_a"]), float(args.get("temp_rise_c", 10.0)), float(args.get("copper_oz", 1.0)), bool(args.get("external", True)))
    if name == "quine_mccluskey":
        return quine_mccluskey(int(args["n_vars"]), list(args["minterms"]), list(args.get("dont_cares", [])))
    if name == "solve_linear":
        return solve_linear_verified(args["A"], args["b"])
    if name == "fft_thd":
        return analyze_fft_thd(list(args["samples"]), float(args["fs_hz"]))
    if name == "solve_lp":
        return solve_lp_highs(list(args["c"]), args["A_ub"], list(args["b_ub"]))
    if name == "sympy_math":
        return symbolic_compute(str(args["expr"]), str(args.get("var", "x")), str(args.get("op", "diff")))
    if name == "generate_latex":
        p = generate_latex_report(
            str(args.get("title", "Informe AETHER-MIND")),
            str(args.get("author", "Iker Caralt Amaro")),
            [(str(h), str(b)) for h, b in args.get("sections", [])],
            list(args.get("equations", [])),
            dict(args.get("metrics", {})),
            str(args.get("out_path") or (export_dir() / "reports" / "aether_lab_report.tex")),
        )
        return {"path": str(p)}
    return {"error": f"Herramienta no reconocida: {name}"}
