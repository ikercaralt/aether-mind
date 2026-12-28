"""ReAct Tool-Use Agent with explicit typed schemas for all 24 tools + robust JSON extraction."""

from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from .ast_pruner import ASTPruner
from .cad_geometry import export_stl, is_watertight, make_involute_gear, mass_properties
from .cad_geometry_ext import export_obj, make_drilled_plate, make_gear_pair
from .engineering_tools import ENGINEERING_TOOL_NAMES, run_engineering_tool
from .flywheel_eval import FlywheelStore
from .hybrid_rag import HybridBM25RAG
from .paths import export_dir
from .project_memory import ProjectMemory
from .qwen_core import QwenCore
from .reflexion_agent import ReflexionCoder
from .repo_indexer import RepoIndexer
from .robotics_kernel import Arm6DOF
from .sandbox_judge import SandboxJudge

_BT = "`" * 3

TOOL_SCHEMAS: Dict[str, str] = {
    "rag_search": '{"query": str, "top_k": int}',
    "prune_file": '{"path": str}',
    "repo_context": '{"root": str, "target": str}',
    "judge_code": '{"language": "cpp"|"python", "code": str, "test_harness": str}',
    "reflexion_solve": '{"task": str, "language": "cpp"|"python", "test_harness": str, "max_attempts": int}',
    "create_gear": '{"module": float_m, "teeth": int, "face_width": float_m, "export_stl": str}',
    "create_gear_pair": '{"module": float_m, "z1": int, "z2": int, "face_width": float_m, "torque_nm": float}',
    "create_drilled_plate": '{"lx": float_m, "ly": float_m, "tz": float_m, "nx": int, "ny": int, "hole_r": float_m}',
    "move_arm": '{"x": float_m, "y": float_m, "z": float_m}',
    "export_chat_md": "{}",
    "analyze_tf": '{"num": [float], "den": [float]}',
    "tune_pid_cpp": '{"k": float, "tau": float, "theta": float, "ts": float}',
    "analyze_lqr": '{"A": [[float]], "B": [[float]], "C": [[float]]}',
    "compile_grafcet_st": '{"program": str, "initial_step": int, "vars": [str], "steps": [{"id":int,"name":str,"outputs":[str],"next":int,"cond":str}]}',
    "solve_rlc": '{"R": float, "L": float, "C": float, "f_hz": float, "v_rms": float}',
    "power_factor_corr": '{"P_w": float, "cos1": float, "cos2": float, "v_line": float, "f_hz": float, "three_phase": bool}',
    "rebt_cable": '{"power_w": float, "voltage_v": float, "length_m": float, "cos_phi": float, "max_drop_pct": float, "three_phase": bool}',
    "ipc2221_trace": '{"current_a": float, "temp_rise_c": float, "copper_oz": float, "external": bool}',
    "quine_mccluskey": '{"n_vars": int, "minterms": [int], "dont_cares": [int]}',
    "solve_linear": '{"A": [[float]], "b": [float]}',
    "fft_thd": '{"samples": [float], "fs_hz": float}',
    "solve_lp": '{"c": [float], "A_ub": [[float]], "b_ub": [float]}',
    "sympy_math": '{"expr": str, "var": str, "op": "diff"|"integrate"|"laplace"|"simplify"}',
    "generate_latex": '{"title": str, "author": str, "sections": [[h,b]], "equations": [str], "metrics": {k:v}}',
}


def build_tool_system_prompt() -> str:
    schema_lines = "\n".join(f"- {k}: {v}" for k, v in TOOL_SCHEMAS.items())
    return (
        "Eres AETHER-MIND (By Iker Caralt Amaro), agente ingeniero con 24 herramientas reales.\n"
        'Responde UNICAMENTE un JSON valido:\n'
        '  {"type":"tool","tool":"NOMBRE","args":{...}}\n'
        'o:\n'
        '  {"type":"final","message":"respuesta clara en espanol usando los datos exactos"}\n\n'
        "Esquemas exactos de herramientas:\n" + schema_lines + "\n"
        'Si la pregunta es conversacional o ya tienes la observacion, usa {"type":"final","message":"..."}.'
    )


def _parse_json_object(raw: str) -> Optional[Dict[str, Any]]:
    txt = raw.strip()
    m = re.search(_BT + r"(?:json)?[ \t]*\r?\n(.*?)" + _BT, txt, re.DOTALL | re.IGNORECASE)
    if m:
        txt = m.group(1).strip()
    try:
        obj = json.loads(txt)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        brace = re.search(r"\{.*\}", txt, re.DOTALL)
        if brace:
            try:
                obj = json.loads(brace.group(0))
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


@dataclass
class AgentEvent:
    kind: str
    payload: Dict[str, Any]


@dataclass
class AgentReply:
    message: str
    events: List[AgentEvent] = field(default_factory=list)


class AetherAgent:
    def __init__(
        self, qwen: QwenCore, rag: HybridBM25RAG, judge: SandboxJudge, arm: Arm6DOF,
        memory: Optional[ProjectMemory] = None,
        on_cad_mesh: Optional[Callable[[np.ndarray, np.ndarray, Dict[str, Any]], None]] = None,
        on_arm: Optional[Callable[[np.ndarray], None]] = None,
        max_tool_steps: int = 4,
    ) -> None:
        self.qwen, self.rag, self.judge, self.arm = qwen, rag, judge, arm
        self.memory = memory
        self.pruner = ASTPruner()
        self.flywheel = FlywheelStore()
        self.on_cad_mesh, self.on_arm = on_cad_mesh, on_arm
        self.max_tool_steps = max_tool_steps
        self.system_prompt = build_tool_system_prompt()

    def run_tool(self, name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        if name == "rag_search":
            hits = self.rag.search(str(args.get("query", "")), top_k=int(args.get("top_k", 3)))
            return {"hits": [{"doc": c.doc_id, "rrf": round(s, 4), "text": c.text[:350]} for c, s in hits]}
        if name == "prune_file":
            p = Path(str(args.get("path", "")))
            if not p.exists():
                return {"error": f"No existe: {p}"}
            src = p.read_text(encoding="utf-8", errors="ignore")
            rep = self.pruner.prune_python(src) if p.suffix == ".py" else self.pruner.prune_cpp(src)
            return {"reduction_pct": rep.reduction_pct, "skeleton": rep.skeleton[:2000]}
        if name == "repo_context":
            idx = RepoIndexer(str(args.get("root", ".")))
            idx.scan()
            return {"context": idx.build_focused_context(str(args.get("target", "main.py")))}
        if name == "judge_code":
            v = self.judge.judge(str(args.get("code", "")), str(args.get("language", "cpp")), str(args.get("test_harness", "")))
            return {"reward": v.reward, "compiled": v.compiled, "tests_passed": v.tests_passed, "diagnostics": v.diagnostics[:1200]}
        if name == "reflexion_solve":
            task, lang, harness = str(args.get("task", "")), str(args.get("language", "cpp")), str(args.get("test_harness", ""))
            out = ReflexionCoder(lambda pr: self.qwen.chat(pr, temperature=0.15, use_history=False), self.judge).solve(task, lang, harness, int(args.get("max_attempts", 3)))
            if out.solved and len(out.history) >= 2:
                self.flywheel.record_fix(task, lang, out.history[0].code, out.history[0].verdict.diagnostics, out.best_code, out.best_reward)
            return {"solved": out.solved, "best_reward": out.best_reward, "attempts": len(out.history), "flywheel_total": self.flywheel.count()}
        if name == "create_gear":
            v, f = make_involute_gear(float(args.get("module", 0.003)), int(args.get("teeth", 20)), float(args.get("face_width", 0.012)))
            stl = str(args.get("export_stl") or (export_dir() / "agent_gear.stl"))
            Path(stl).parent.mkdir(parents=True, exist_ok=True)
            nt = export_stl(stl, v, f)
            vol, mass, _ = mass_properties(v, f, 8000.0)
            info = {"kind": "gear", "watertight": is_watertight(f), "volume_cm3": round(vol * 1e6, 3), "mass_kg": round(mass, 4), "triangles": nt, "stl": stl}
            if self.on_cad_mesh:
                self.on_cad_mesh(v, f, info)
            return info
        if name == "create_gear_pair":
            v, f, meta = make_gear_pair(float(args.get("module", 0.003)), int(args.get("z1", 18)), int(args.get("z2", 36)), float(args.get("face_width", 0.012)), float(args.get("torque_nm", 20.0)))
            stl = str(args.get("export_stl") or (export_dir() / "gear_pair.stl"))
            Path(stl).parent.mkdir(parents=True, exist_ok=True)
            export_stl(stl, v, f); export_obj(str(Path(stl).with_suffix(".obj")), v, f)
            meta["kind"] = "gear_pair"; meta["stl"] = stl
            if self.on_cad_mesh:
                self.on_cad_mesh(v, f, meta)
            return meta
        if name == "create_drilled_plate":
            v, f = make_drilled_plate(float(args.get("lx", 0.1)), float(args.get("ly", 0.1)), float(args.get("tz", 0.008)), int(args.get("nx", 2)), int(args.get("ny", 2)), float(args.get("hole_r", 0.005)))
            stl = str(args.get("export_stl") or (export_dir() / "drilled_plate.stl"))
            Path(stl).parent.mkdir(parents=True, exist_ok=True)
            export_stl(stl, v, f)
            vol, mass, _ = mass_properties(v, f, 2700.0)
            info = {"kind": "drilled_plate", "watertight": is_watertight(f), "volume_cm3": round(vol * 1e6, 3), "mass_al_kg": round(mass, 4), "stl": stl}
            if self.on_cad_mesh:
                self.on_cad_mesh(v, f, info)
            return info
        if name == "move_arm":
            tgt = np.array([float(args.get("x", 0.32)), float(args.get("y", 0.18)), float(args.get("z", 0.30))], dtype=np.float64)
            q_sol, ok, dist = self.arm.solve_ik_dls(tgt)
            u_s, cbf = self.arm.cbf_qp_filter(q_sol - self.arm.q)
            self.arm.q = np.clip(self.arm.q + u_s, -np.pi, np.pi)
            if self.on_arm:
                self.on_arm(tgt)
            return {"ok": ok, "error_mm": round(dist * 1000.0, 2), "cbf_intervened": cbf, "target_m": tgt.tolist()}
        if name == "export_chat_md" and self.memory:
            return {"path": str(self.memory.export_chat_markdown(self.qwen.history))}
        if name in ENGINEERING_TOOL_NAMES:
            return run_engineering_tool(name, args)
        return {"error": f"Herramienta desconocida: {name}"}

    def reply(self, user_message: str) -> AgentReply:
        events: List[AgentEvent] = []
        scratch = user_message
        for _ in range(self.max_tool_steps + 1):
            raw = self.qwen.chat(scratch, system_prompt=self.system_prompt, temperature=0.1, json_mode=True, use_history=False)
            obj = _parse_json_object(raw)
            if obj is None:
                self.qwen._append_turn(user_message, raw)
                return AgentReply(raw, events)
            if obj.get("type") == "tool" and "tool" in obj:
                tname = str(obj["tool"])
                targs = obj.get("args", {}) if isinstance(obj.get("args"), dict) else {}
                events.append(AgentEvent("tool_call", {"tool": tname, "args": targs}))
                res = self.run_tool(tname, targs)
                events.append(AgentEvent("tool_result", {"tool": tname, "result": res}))
                scratch = (
                    f"Pregunta usuario: {user_message}\n"
                    f"Observacion exacta de '{tname}': {json.dumps(res, ensure_ascii=False)}\n"
                    'Si necesitas otra herramienta llamala; si ya basta, responde con {"type":"final","message":"..."}.'
                )
                continue
            msg = str(obj.get("message", raw)).strip()
            self.qwen._append_turn(user_message, msg)
            events.append(AgentEvent("final", {"message": msg}))
            return AgentReply(msg, events)
        return AgentReply("Limite de pasos de herramientas alcanzado.", events)
