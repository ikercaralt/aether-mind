"""AETHER-MIND Unified SSOT Package — By Iker Caralt Amaro."""

from .hardware_doctor import HardwareReport, run_hardware_doctor
from .qwen_core import QwenConfig, QwenCore, DEFAULT_MODEL
from .sandbox_judge import JudgeVerdict, SandboxJudge, extract_code
from .hybrid_rag import DocChunk, HybridBM25RAG
from .ast_pruner import PruneReport, ASTPruner
from .reflexion_agent import ReflexionAttempt, ReflexionOutcome, ReflexionCoder
from .robotics_kernel import Arm6DOF
from .cad_geometry import make_box, make_involute_gear, is_watertight, mass_properties, export_stl, to_pyvista
from .agent_tools import AgentEvent, AgentReply, AetherAgent, TOOL_SCHEMAS, _parse_json_object
from .cli_chat import run_cli_chat
from .chat_renderer import format_chat_message, md_to_html
from .control_lab import analyze_state_space_lqr, analyze_tf, routh_hurwitz, tune_pid_tustin_cpp
from .plc_iec61131 import CTU, GrafcetSpec, GrafcetStep, SR, TON, TOF, compile_grafcet_to_st, simulate_grafcet
from .electro_rebt import ipc2221_trace_width, power_factor_correction, size_cable_rebt, solve_rlc_series
from .digital_algo_lab import estimate_big_o, quine_mccluskey
from .math_verifier import analyze_fft_thd, solve_linear_verified, solve_lp_highs, symbolic_compute
from .fieldbus_sim import VirtualModbusSlave, build_fc03_tcp, build_fc06_tcp, modbus_crc16
from .lab_report_gen import generate_latex_report
from .engineering_tools import ENGINEERING_TOOL_NAMES, run_engineering_tool

__all__ = [
    "HardwareReport", "run_hardware_doctor", "QwenConfig", "QwenCore", "DEFAULT_MODEL",
    "JudgeVerdict", "SandboxJudge", "extract_code", "DocChunk", "HybridBM25RAG",
    "PruneReport", "ASTPruner", "ReflexionAttempt", "ReflexionOutcome", "ReflexionCoder",
    "Arm6DOF", "make_box", "make_involute_gear", "is_watertight", "mass_properties", "export_stl", "to_pyvista",
    "AgentEvent", "AgentReply", "AetherAgent", "TOOL_SCHEMAS", "_parse_json_object", "run_cli_chat",
    "format_chat_message", "md_to_html",
    "analyze_state_space_lqr", "analyze_tf", "routh_hurwitz", "tune_pid_tustin_cpp",
    "CTU", "GrafcetSpec", "GrafcetStep", "SR", "TON", "TOF", "compile_grafcet_to_st", "simulate_grafcet",
    "ipc2221_trace_width", "power_factor_correction", "size_cable_rebt", "solve_rlc_series",
    "estimate_big_o", "quine_mccluskey", "analyze_fft_thd", "solve_linear_verified", "solve_lp_highs", "symbolic_compute",
    "VirtualModbusSlave", "build_fc03_tcp", "build_fc06_tcp", "modbus_crc16",
    "generate_latex_report", "ENGINEERING_TOOL_NAMES", "run_engineering_tool",
]
