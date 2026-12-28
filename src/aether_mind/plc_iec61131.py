"""IEC 61131-3 PLC Blocks (TON, TOF, CTU, SR) & GRAFCET -> Structured Text (TIA Portal / CODESYS)."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class TON:
    preset_s: float
    et_s: float = 0.0
    q: bool = False

    def step(self, inp: bool, dt_s: float) -> bool:
        if inp:
            self.et_s = min(self.preset_s, self.et_s + dt_s)
            self.q = self.et_s >= self.preset_s - 1e-12
        else:
            self.et_s = 0.0
            self.q = False
        return self.q


@dataclass
class TOF:
    preset_s: float
    et_s: float = 0.0
    q: bool = False

    def step(self, inp: bool, dt_s: float) -> bool:
        if inp:
            self.et_s = 0.0
            self.q = True
        elif self.q:
            self.et_s = min(self.preset_s, self.et_s + dt_s)
            if self.et_s >= self.preset_s - 1e-12:
                self.q = False
        return self.q


@dataclass
class CTU:
    pv: int
    cv: int = 0
    _prev: bool = False

    def step(self, cu: bool, reset: bool = False) -> bool:
        if reset:
            self.cv = 0
        elif cu and not self._prev:
            self.cv += 1
        self._prev = cu
        return self.cv >= self.pv


@dataclass
class SR:
    q: bool = False

    def step(self, s: bool, r: bool) -> bool:
        self.q = False if r else (True if s else self.q)
        return self.q


@dataclass
class GrafcetStep:
    step_id: int
    name: str
    outputs: List[str]
    next_step: int
    condition: str


@dataclass
class GrafcetSpec:
    program_name: str
    initial_step: int
    steps: List[GrafcetStep]
    extra_vars: List[str] = field(default_factory=list)


def compile_grafcet_to_st(spec: GrafcetSpec) -> str:
    all_outs = sorted({o for st in spec.steps for o in st.outputs})
    all_vars = sorted(set(spec.extra_vars))
    lines = [
        f"(* AETHER-MIND IEC 61131-3 ST — By Iker Caralt Amaro *)",
        f"PROGRAM {spec.program_name}",
        "VAR",
        f"    iStep : INT := {spec.initial_step};",
    ]
    for v in all_vars:
        lines.append(f"    {v} : BOOL;")
    for o in all_outs:
        lines.append(f"    {o} : BOOL;")
    lines += ["END_VAR", "", "(* Reinicio seguro de salidas *)"]
    for o in all_outs:
        lines.append(f"{o} := FALSE;")
    lines += ["", "CASE iStep OF"]
    for st in spec.steps:
        lines.append(f"    {st.step_id}: (* {st.name} *)")
        for o in st.outputs:
            lines.append(f"        {o} := TRUE;")
        lines.append(f"        IF ({st.condition}) THEN")
        lines.append(f"            iStep := {st.next_step};")
        lines.append("        END_IF;")
    lines += ["ELSE", f"    iStep := {spec.initial_step};", "END_CASE;", "END_PROGRAM"]
    return "\n".join(lines)


def simulate_grafcet(spec: GrafcetSpec, inputs_per_scan: List[Dict[str, bool]]) -> List[Dict[str, object]]:
    by_id = {st.step_id: st for st in spec.steps}
    step = spec.initial_step
    trace: List[Dict[str, object]] = []
    for scan_idx, env in enumerate(inputs_per_scan):
        st = by_id[step]
        cond_val = bool(eval(st.condition.replace("AND", "and").replace("OR", "or").replace("NOT", "not"), {"__builtins__": {}}, env))
        trace.append({"scan": scan_idx, "step": step, "outputs": list(st.outputs), "transition": cond_val})
        if cond_val:
            step = st.next_step
    return trace
