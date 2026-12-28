"""Polished 6-Tab Scientific Studio & Rich Markdown Streaming Chatbot (By Iker Caralt Amaro)."""

from __future__ import annotations
import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pyvista as pv
from pyvistaqt import QtInteractor

class _FallbackViewport:
    """Adapter seguro cuando OpenGL/QOpenGLWidget no esta disponible (offscreen/WSL/no-3d)."""

    def __init__(self, parent, note: str = "Visor 3D en modo sin OpenGL (Chat, RAG, Reflexion y export .STL/.OBJ activos).") -> None:
        self.interactor = QLabel(note, parent)
        self.interactor.setAlignment(Qt.AlignCenter)
        self.interactor.setStyleSheet("background:#090b0e; color:#8b949e; border:1px dashed #30363d; border-radius:6px; padding:12px;")

    def set_background(self, *_args, **_kwargs) -> None:
        return

    def enable_3_lights(self) -> None:
        return

    def add_axes(self) -> None:
        return

    def clear(self) -> None:
        return

    def add_mesh(self, *_args, **_kwargs) -> None:
        return

    def reset_camera(self) -> None:
        return

    def render(self) -> None:
        return


def _create_viewport(parent):
    import os
    qpa = os.environ.get("QT_QPA_PLATFORM", "").lower()
    if os.environ.get("AETHER_NO_3D") == "1" or qpa in ("offscreen", "minimal"):
        return _FallbackViewport(parent)
    try:
        return QtInteractor(parent)
    except Exception as exc:
        return _FallbackViewport(parent, f"OpenGL no disponible ({exc}). Usa --software-gl o --no-3d.")


from PySide6.QtCore import QCoreApplication, Qt, QThread, Signal, Slot
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QFrame,
    QHBoxLayout, QInputDialog, QLabel, QLineEdit, QMainWindow, QProgressBar,
    QPushButton, QSplashScreen, QSplitter, QStatusBar, QTabWidget, QTextBrowser,
    QTextEdit, QVBoxLayout, QWidget,
)

from .agent_tools import AetherAgent, AgentReply
from .cad_geometry import export_stl, is_watertight, make_involute_gear, mass_properties, to_pyvista
from .cad_geometry_ext import export_obj, make_drilled_plate, make_gear_pair
from .chat_renderer import format_chat_message
from .control_lab import analyze_tf, tune_pid_tustin_cpp
from .digital_algo_lab import quine_mccluskey
from .electro_rebt import ipc2221_trace_width, power_factor_correction, size_cable_rebt
from .flywheel_eval import FlywheelStore
from .hardware_doctor import run_hardware_doctor
from .lab_report_gen import generate_latex_report
from .paths import export_dir
from .project_memory import ProjectMemory
from .qwen_core import QwenConfig, QwenCore
from .reflexion_agent import ReflexionCoder
from .repo_indexer import RepoIndexer
from .robotics_kernel import Arm6DOF
from .sandbox_judge import SandboxJudge

QSS = """
QMainWindow, QWidget { background:#0d0f12; color:#e6edf3; font-family:"Segoe UI",sans-serif; font-size:12px; }
QFrame#card { background:#161b22; border:1px solid #30363d; border-radius:6px; }
QPushButton { background:#21262d; border:1px solid #363b42; border-radius:4px; padding:6px 10px; font-weight:600; color:#e6edf3; }
QPushButton:hover { background:#30363d; border-color:#58a6ff; }
QPushButton#primary { background:#1f6feb; border-color:#388bfd; color:#fff; }
QPushButton#danger { background:#6e1d20; border-color:#f85149; color:#fff; }
QLineEdit, QTextEdit, QTextBrowser, QComboBox, QDoubleSpinBox { background:#0d1117; border:1px solid #30363d; border-radius:4px; padding:5px; color:#e6edf3; }
QTabBar::tab { background:#161b22; color:#8b949e; padding:8px 13px; border:1px solid #30363d; font-weight:600; }
QTabBar::tab:selected { background:#21262d; color:#58a6ff; border-bottom:2px solid #58a6ff; }
QStatusBar { background:#161b22; color:#8b949e; border-top:1px solid #30363d; }
"""


class StreamWorker(QThread):
    token = Signal(str)
    done = Signal(str)
    err = Signal(str)

    def __init__(self, qwen: QwenCore, prompt: str, sys_prompt: str, cancel_ev: threading.Event) -> None:
        super().__init__()
        self.qwen, self.prompt, self.sys_prompt, self.cancel_ev = qwen, prompt, sys_prompt, cancel_ev

    def run(self) -> None:
        try:
            full = self.qwen.chat_stream(self.prompt, system_prompt=self.sys_prompt, use_history=True, on_token=self.token.emit, cancel_event=self.cancel_ev)
            self.done.emit(full)
        except Exception as exc:
            self.err.emit(str(exc))


class AsyncTask(QThread):
    ok = Signal(str, object)
    err = Signal(str, str)

    def __init__(self, tag: str, fn: Callable[[], object]) -> None:
        super().__init__()
        self.tag, self.fn = tag, fn

    def run(self) -> None:
        try:
            self.ok.emit(self.tag, self.fn())
        except Exception as exc:
            self.err.emit(self.tag, str(exc))


class AetherSplash(QSplashScreen):
    def __init__(self, subtitle: str) -> None:
        pix = QPixmap(540, 210); pix.fill(QColor("#0d0f12"))
        p = QPainter(pix)
        p.setPen(QColor("#30363d")); p.drawRect(0, 0, 539, 209)
        p.setPen(QColor("#58a6ff")); p.setFont(QFont("Segoe UI", 20, QFont.Bold)); p.drawText(32, 68, "AETHER-MIND")
        p.setPen(QColor("#f0f6fc")); p.setFont(QFont("Segoe UI", 12, QFont.DemiBold)); p.drawText(32, 96, "By Iker Caralt Amaro")
        p.setPen(QColor("#8b949e")); p.setFont(QFont("Segoe UI", 10)); p.drawText(32, 124, subtitle)
        p.end()
        super().__init__(pix, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
        self.bar = QProgressBar(self); self.bar.setGeometry(32, 158, 476, 7); self.bar.setTextVisible(False)

    def boot(self) -> None:
        for v in (30, 65, 100):
            self.bar.setValue(v); QCoreApplication.processEvents(); time.sleep(0.05)


class AetherStudioWindow(QMainWindow):
    def __init__(self, project_name: str = "default") -> None:
        super().__init__()
        self.hw = run_hardware_doctor()
        self.memory = ProjectMemory(project_name)
        self.qwen = QwenCore(QwenConfig(model=self.hw.recommended_qwen))
        self.qwen.load_history(str(self.memory.hist_path))
        self.judge = SandboxJudge()
        self.flywheel = FlywheelStore()
        self.arm = Arm6DOF()
        self.cancel_ev = threading.Event()
        self.active_stream_buf = ""
        self.last_cad_mesh: Optional[tuple[np.ndarray, np.ndarray]] = None
        self.last_lab_metrics: Dict[str, str] = {}
        self.workers: List[QThread] = []

        self.agent = AetherAgent(self.qwen, self.memory.rag, self.judge, self.arm, memory=self.memory)

        self.setWindowTitle(f"AETHER-MIND [{self.memory.name} · Qwen2.5-Coder · {self.hw.vendor.upper()}] — By Iker Caralt Amaro")
        self.resize(1500, 930)

        root = QWidget(); lay = QVBoxLayout(root)
        # Barra superior global
        top = QFrame(); top.setObjectName("card"); tl = QHBoxLayout(top)
        tl.addWidget(QLabel(f"<b>{self.hw.vendor.upper()}</b> · {self.hw.ram_gb} GB · Docker: {'SI' if self.judge.docker_ready else 'NO'}"))
        tl.addWidget(QLabel("  Proyecto:"))
        self.lbl_proj = QLabel(f"<b style='color:#58a6ff'>{self.memory.name}</b>")
        tl.addWidget(self.lbl_proj)
        b_proj = QPushButton("Cambiar"); b_proj.clicked.connect(self._switch_project); tl.addWidget(b_proj)
        tl.addWidget(QLabel("  Qwen:"))
        self.combo_model = QComboBox()
        for m in ("qwen2.5-coder:7b", "qwen2.5-coder:3b", "qwen2.5-coder:14b", "aether-qwen"):
            self.combo_model.addItem(m)
        self.combo_model.setCurrentText(self.qwen.config.model)
        self.combo_model.currentTextChanged.connect(lambda m: setattr(self.qwen.config, "model", m))
        tl.addWidget(self.combo_model)
        b_ping = QPushButton("Check"); b_ping.clicked.connect(lambda: self.lbl_ping.setText(self.qwen.health_check()[2])); tl.addWidget(b_ping)
        self.lbl_ping = QLabel(f"Flywheel: {self.flywheel.count()}"); tl.addWidget(self.lbl_ping); tl.addStretch()
        lay.addWidget(top)

        self.tabs = QTabWidget(); lay.addWidget(self.tabs); self.setCentralWidget(root)
        self._build_chat_tab()
        self._build_cad_tab()
        self._build_eng_lab_tab()
        self._build_reflexion_tab()
        self._build_rag_tab()
        self._build_robotics_tab()
        self._setup_shortcuts()

        self.status = QStatusBar(); self.setStatusBar(self.status)
        self.status.showMessage(f"AETHER-MIND — By Iker Caralt Amaro | Ctrl+1..6 pestanas | Ctrl+L limpiar | Esc cancelar stream")

    def _setup_shortcuts(self) -> None:
        for i in range(6):
            QShortcut(QKeySequence(f"Ctrl+{i+1}"), self, lambda idx=i: self.tabs.setCurrentIndex(idx))
        QShortcut(QKeySequence("Ctrl+L"), self, self._clear_chat)
        QShortcut(QKeySequence(Qt.Key_Escape), self, self.cancel_ev.set)

    def _track(self, w: QThread) -> None:
        w.finished.connect(lambda: self.workers.remove(w) if w in self.workers else None)
        self.workers.append(w); w.start()

    def _switch_project(self) -> None:
        name, ok = QInputDialog.getText(self, "Proyecto", "Nombre del proyecto aislado:")
        if not ok or not name.strip():
            return
        self.memory = ProjectMemory(name.strip())
        self.qwen.clear_history(); self.qwen.load_history(str(self.memory.hist_path))
        self.agent = AetherAgent(self.qwen, self.memory.rag, self.judge, self.arm, memory=self.memory)
        self.lbl_proj.setText(f"<b style='color:#58a6ff'>{self.memory.name}</b>")
        self.lbl_rag.setText(f"Indice BM25+RRF ({self.memory.name}): {len(self.memory.rag.chunks)} fragmentos.")
        self._rerender_chat_history()

    def _rerender_chat_history(self) -> None:
        parts = [format_chat_message(m["role"], m["content"]) for m in self.qwen.history]
        self.chat_view.setHtml("".join(parts))
        self.chat_view.verticalScrollBar().setValue(self.chat_view.verticalScrollBar().maximum())

    def _append_card(self, role: str, content: str) -> None:
        self.chat_view.append(format_chat_message(role, content))
        self.chat_view.verticalScrollBar().setValue(self.chat_view.verticalScrollBar().maximum())

    # Tab 0: Rich Chatbot + Chips + Cancel + Checkpoints + Export MD
    def _build_chat_tab(self) -> None:
        t = QWidget(); l = QVBoxLayout(t)
        chips = QHBoxLayout()
        quick = [
            ("PID + C++", "Calcula un PID Tustin para k=2, tau=1.5, theta=0.2 y dame el codigo C++."),
            ("REBT 11kW", "Calcula la seccion de cable REBT para 11 kW trifasico a 400 V y 35 m."),
            ("Par Engranajes", "Crea un par de engranajes modulo 0.003 con z1=18 y z2=36 y par 25 Nm."),
            ("Quine-McCluskey", "Minimiza minterms [0,1,2,5,8,9,10] dont_cares [14] con n_vars=4 y dame el VHDL."),
            ("GRAFCET->ST", "Compila a Structured Text un GRAFCET de 2 pasos (Reposo->Bajar) para una prensa."),
        ]
        for label, prompt in quick:
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, pr=prompt: (self.chat_input.setText(pr), self._send_chat()))
            chips.addWidget(btn)
        chips.addStretch()
        b_md = QPushButton("Export .MD"); b_md.clicked.connect(lambda: self.status.showMessage(f"Exportado: {self.memory.export_chat_markdown(self.qwen.history)}"))
        b_snap = QPushButton("Snap"); b_snap.clicked.connect(lambda: self.status.showMessage(f"Snapshot: {self.memory.save_checkpoint('latest', self.qwen.history)}"))
        b_rev = QPushButton("Revert"); b_rev.clicked.connect(self._revert_snap)
        chips.addWidget(b_md); chips.addWidget(b_snap); chips.addWidget(b_rev)
        l.addLayout(chips)

        self.chat_view = QTextBrowser(); self.chat_view.setOpenExternalLinks(False)
        self.chat_view.setStyleSheet("background:#090b0e;")
        self._rerender_chat_history()
        l.addWidget(self.chat_view, 1)

        row = QHBoxLayout()
        self.chk_tools = QCheckBox("Agente ReAct (24 tools)"); self.chk_tools.setChecked(True)
        self.chat_input = QLineEdit(); self.chat_input.setPlaceholderText("Escribe tu pregunta, codigo o peticion de ingenieria...")
        self.chat_input.returnPressed.connect(self._send_chat)
        b_send = QPushButton("Enviar"); b_send.setObjectName("primary"); b_send.clicked.connect(self._send_chat)
        b_stop = QPushButton("Stop"); b_stop.setObjectName("danger"); b_stop.clicked.connect(self.cancel_ev.set)
        b_clear = QPushButton("Limpiar"); b_clear.clicked.connect(self._clear_chat)
        row.addWidget(self.chk_tools); row.addWidget(self.chat_input, 1); row.addWidget(b_send); row.addWidget(b_stop); row.addWidget(b_clear)
        l.addLayout(row)
        self.tabs.addTab(t, "Chat IA (Qwen)")

    def _revert_snap(self) -> None:
        try:
            self.qwen.history = self.memory.load_checkpoint("latest")
            self.qwen.save_history(str(self.memory.hist_path))
            self._rerender_chat_history()
        except Exception as exc:
            self.status.showMessage(f"Sin snapshot previo: {exc}")

    def _clear_chat(self) -> None:
        self.qwen.clear_history(); self.qwen.save_history(str(self.memory.hist_path)); self.chat_view.clear()

    def _send_chat(self) -> None:
        txt = self.chat_input.text().strip()
        if not txt:
            return
        self.chat_input.clear()
        self._append_card("user", txt)
        self.cancel_ev.clear()
        if self.chk_tools.isChecked():
            self.status.showMessage("Agente ReAct pensando...")
            w = AsyncTask("agent", lambda: self.agent.reply(txt))
            w.ok.connect(self._on_task_ok); w.err.connect(self._on_task_err)
            self._track(w)
        else:
            hits = self.memory.rag.search(txt, top_k=2) if self.memory.rag.chunks else []
            sp = self.qwen.system_prompt + ("\nContexto RAG:\n" + "\n---\n".join(f"[{c.doc_id}]\n{c.text}" for c, _ in hits) if hits else "")
            self.active_stream_buf = ""
            self.status.showMessage("Streaming desde Qwen...")
            sw = StreamWorker(self.qwen, txt, sp, self.cancel_ev)
            sw.token.connect(self._on_stream_tok)
            sw.done.connect(lambda _full: (self.qwen.save_history(str(self.memory.hist_path)), self._rerender_chat_history(), self.status.showMessage("Listo.")))
            sw.err.connect(lambda e: self._append_card("error", e))
            self._track(sw)

    @Slot(str)
    def _on_stream_tok(self, tok: str) -> None:
        self.active_stream_buf += tok
        # Renderizado incremental ligero sin bloquear la UI
        prev = "".join(format_chat_message(m["role"], m["content"]) for m in self.qwen.history[:-1] if self.qwen.history)
        if not self.qwen.history:
            prev = ""
        self.chat_view.setHtml(prev + format_chat_message("assistant", self.active_stream_buf))
        self.chat_view.verticalScrollBar().setValue(self.chat_view.verticalScrollBar().maximum())

    @Slot(str, object)
    def _on_task_ok(self, tag: str, res: object) -> None:
        if isinstance(res, AgentReply):
            for ev in res.events:
                if ev.kind == "tool_call":
                    self._append_card("tool", f"**{ev.payload['tool']}** `{json.dumps(ev.payload['args'], ensure_ascii=False)[:220]}`")
                elif ev.kind == "tool_result":
                    r = ev.payload["result"]
                    self._append_card("tool", f"Resultado `{ev.payload['tool']}`: `{json.dumps(r, ensure_ascii=False)[:320]}`")
                    if ev.payload["tool"] in ("create_gear", "create_gear_pair", "create_drilled_plate"):
                        self._render_cad_kind(ev.payload["tool"], ev.payload.get("result", {}))
                    elif ev.payload["tool"] == "move_arm" and "target_m" in r:
                        self._render_arm(np.array(r["target_m"], dtype=np.float64))
            self._append_card("assistant", res.message)
            self.qwen.save_history(str(self.memory.hist_path))
            self.lbl_ping.setText(f"Flywheel: {self.flywheel.count()}")
            self.status.showMessage("Listo.")
        elif tag == "reflex":
            self.code_out.setPlainText(res.best_code)
            self.lbl_reflex.setText(f"Solved={res.solved} | Best={res.best_reward:.1f} | " + " | ".join(f"#{a.attempt}:{a.verdict.reward:.1f}" for a in res.history))
            self.lbl_ping.setText(f"Flywheel: {self.flywheel.count()}")
        elif tag == "rag":
            self.rag_out.append(f"\n[QWEN + RRF RAG]:\n{res}\n")

    @Slot(str, str)
    def _on_task_err(self, tag: str, msg: str) -> None:
        self._append_card("error", f"({tag}) {msg}")
        self.status.showMessage(f"ERROR ({tag}): {msg}")

    # Tab 1: CAD ISO 53 (Gear, Gear Pair, Drilled Plate, STL/OBJ)
    def _build_cad_tab(self) -> None:
        t = QWidget(); l = QVBoxLayout(t)
        row = QHBoxLayout()
        b_g = QPushButton("Engranaje ISO 53"); b_g.clicked.connect(lambda: self._show_cad("gear"))
        b_p = QPushButton("Par Engranajes + Lewis"); b_p.setObjectName("primary"); b_p.clicked.connect(lambda: self._show_cad("pair"))
        b_pl = QPushButton("Placa con Taladros"); b_pl.clicked.connect(lambda: self._show_cad("plate"))
        b_stl = QPushButton("Exportar STL/OBJ"); b_stl.clicked.connect(self._export_cad_dialog)
        self.lbl_cad = QLabel("CAD listo.")
        for w in (b_g, b_p, b_pl, b_stl, self.lbl_cad):
            row.addWidget(w)
        row.addStretch()
        l.addLayout(row)
        self.cad_plot = _create_viewport(t); self.cad_plot.set_background("#0d0f12"); self.cad_plot.enable_3_lights(); self.cad_plot.add_axes()
        l.addWidget(self.cad_plot.interactor, 1)
        self.tabs.addTab(t, "CAD 3D (ISO 53)")
        self._show_cad("gear")

    def _show_cad(self, mode: str) -> None:
        if mode == "pair":
            v, f, m = make_gear_pair(0.003, 18, 36, 0.012, 20.0)
            self.lbl_cad.setText(f"Par Z18/Z36 | a={m['center_dist_mm']} mm | i={m['ratio']} | Lewis={m['lewis_stress_mpa']} MPa | {m['mass_kg']} kg")
        elif mode == "plate":
            v, f = make_drilled_plate(0.12, 0.12, 0.008, 2, 2, 0.006)
            _, mass, _ = mass_properties(v, f, 2700.0)
            self.lbl_cad.setText(f"Placa Al 6061 | 2-manifold={is_watertight(f)} | {mass:.3f} kg")
        else:
            v, f = make_involute_gear(0.003, 20, 0.012)
            _, mass, _ = mass_properties(v, f, 8000.0)
            self.lbl_cad.setText(f"Engranaje Z20 AISI 304 | 2-manifold={is_watertight(f)} | {mass:.3f} kg")
        self.last_cad_mesh = (v, f)
        self.cad_plot.clear(); self.cad_plot.add_mesh(to_pyvista(v, f), color="#95a5a6", smooth_shading=True)
        self.cad_plot.reset_camera(); self.cad_plot.render()

    def _render_cad_kind(self, tool_name: str, info: Dict[str, Any]) -> None:
        if tool_name == "create_gear_pair":
            self._show_cad("pair")
        elif tool_name == "create_drilled_plate":
            self._show_cad("plate")
        else:
            self._show_cad("gear")

    def _export_cad_dialog(self) -> None:
        if not self.last_cad_mesh:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Exportar CAD", str(export_dir() / "pieza.stl"), "STL (*.stl);;OBJ (*.obj)"
        )
        if path:
            v, f = self.last_cad_mesh
            n = export_obj(path, v, f) if path.lower().endswith(".obj") else export_stl(path, v, f)
            self.status.showMessage(f"Exportado {path} ({n} triangulos).")

    # Tab 2: Laboratorio Ingenieria (instantaneo + Export LaTeX)
    def _build_eng_lab_tab(self) -> None:
        t = QWidget(); l = QVBoxLayout(t)
        row = QHBoxLayout()
        b_ctrl = QPushButton("Control G(s)=2/(s^2+3s+2) + PID Tustin")
        b_ctrl.clicked.connect(self._lab_control)
        b_elec = QPushButton("REBT 11kW + cos(phi) + IPC-2221")
        b_elec.clicked.connect(self._lab_electro)
        b_dig = QPushButton("Quine-McCluskey + VHDL")
        b_dig.clicked.connect(self._lab_digital)
        b_tex = QPushButton("Exportar Informe LaTeX (.tex)"); b_tex.setObjectName("primary")
        b_tex.clicked.connect(self._lab_export_tex)
        for b in (b_ctrl, b_elec, b_dig, b_tex):
            row.addWidget(b)
        l.addLayout(row)
        self.lab_out = QTextEdit(); self.lab_out.setReadOnly(True); self.lab_out.setStyleSheet("font-family:Consolas,monospace; background:#090b0e;")
        l.addWidget(self.lab_out, 1)
        self.tabs.addTab(t, "Lab Ingenieria")

    def _lab_control(self) -> None:
        tf = analyze_tf([2.0], [1.0, 3.0, 2.0])
        pid = tune_pid_tustin_cpp(2.0, 1.5, 0.2, 0.01)
        self.last_lab_metrics["PID_Kp"] = str(pid["kp"])
        self.last_lab_metrics["Estable_Routh"] = str(tf["routh_hurwitz"]["stable"])
        self.lab_out.setPlainText(json.dumps(tf, indent=2) + "\n\n" + pid["cpp_code"])

    def _lab_electro(self) -> None:
        rebt = size_cable_rebt(11000.0, 400.0, 35.0, 0.85, 3.0, True)
        pfc = power_factor_correction(11000.0, 0.72, 0.95, 400.0, 50.0, True)
        ipc = ipc2221_trace_width(3.0, 10.0, 1.0, True)
        self.last_lab_metrics["REBT_mm2"] = str(rebt["S_chosen_mm2"])
        self.last_lab_metrics["Qc_VAr"] = str(pfc["Qc_VAr"])
        self.lab_out.setPlainText(json.dumps({"REBT": rebt, "PFC": pfc, "IPC2221": ipc}, indent=2))

    def _lab_digital(self) -> None:
        qm = quine_mccluskey(4, [0, 1, 2, 5, 8, 9, 10], dont_cares=[14])
        self.last_lab_metrics["QM_SOP"] = str(qm["sop"])
        self.lab_out.setPlainText(f"SOP: {qm['sop']}\n\n{qm['vhdl']}")

    def _lab_export_tex(self) -> None:
        dest = generate_latex_report(
            f"Informe {self.memory.name}", "Iker Caralt Amaro",
            [("Resultados", "Generado automaticamente desde el Laboratorio de Ingenieria de AETHER-MIND.")],
            ["G(s) = \\frac{2}{s^2 + 3s + 2}"],
            self.last_lab_metrics or {"Estado": "Verificado"},
        )
        self.status.showMessage(f"Informe LaTeX guardado en: {dest}")

    # Tab 3: Codigo + Reflexion
    def _build_reflexion_tab(self) -> None:
        t = QWidget(); l = QVBoxLayout(t); f = QFormLayout()
        self.combo_lang = QComboBox(); self.combo_lang.addItems(["cpp", "python"])
        self.in_task = QLineEdit("Implementa int safe_clamp(int x, int lo, int hi) noexcept")
        self.in_test = QLineEdit('#include <cassert>\nint main(){ assert(safe_clamp(5,0,10)==5); assert(safe_clamp(-1,0,10)==0); return 0; }')
        f.addRow("Lenguaje:", self.combo_lang); f.addRow("Tarea:", self.in_task); f.addRow("Tests:", self.in_test)
        b = QPushButton("Generar + Juez + Auto-Reparar (Reflexion x3)"); b.setObjectName("primary")
        def _launch() -> None:
            w = AsyncTask("reflex", lambda: ReflexionCoder(lambda pr: self.qwen.chat(pr, use_history=False), self.judge).solve(
                self.in_task.text(), self.combo_lang.currentText(), self.in_test.text(), max_attempts=3))
            w.ok.connect(self._on_task_ok); w.err.connect(self._on_task_err); self._track(w)
        b.clicked.connect(_launch)
        self.code_out = QTextEdit(); self.code_out.setStyleSheet("font-family:Consolas,monospace;")
        self.lbl_reflex = QLabel("Listo.")
        l.addLayout(f); l.addWidget(b); l.addWidget(self.code_out); l.addWidget(self.lbl_reflex)
        self.tabs.addTab(t, "Codigo + Reflexion")

    # Tab 4: Documentos RAG (PDF real) + Indexador de Repositorio
    def _build_rag_tab(self) -> None:
        t = QWidget(); l = QVBoxLayout(t)
        h = QHBoxLayout()
        b_load = QPushButton("Cargar Documento / PDF")
        b_load.clicked.connect(self._load_doc)
        b_repo = QPushButton("Indexar Carpeta Repo (Grafo)")
        b_repo.clicked.connect(self._index_repo_dialog)
        h.addWidget(b_load); h.addWidget(b_repo); l.addLayout(h)
        self.lbl_rag = QLabel(f"Indice BM25+RRF ({self.memory.name}): {len(self.memory.rag.chunks)} fragmentos.")
        self.in_rag = QLineEdit(); self.in_rag.setPlaceholderText("Consulta tecnica con citas...")
        b_ask = QPushButton("Buscar (RRF) + Responder con Qwen"); b_ask.setObjectName("primary"); b_ask.clicked.connect(self._ask_rag)
        self.rag_out = QTextEdit(); self.rag_out.setReadOnly(True)
        l.addWidget(self.lbl_rag); l.addWidget(self.in_rag); l.addWidget(b_ask); l.addWidget(self.rag_out)
        self.tabs.addTab(t, "Docs RAG & Repos")

    def _load_doc(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Documento", "", "Docs (*.txt *.md *.py *.cpp *.h *.rs *.pdf)")
        if path:
            n = self.memory.ingest_file(path)
            self.lbl_rag.setText(f"{Path(path).name}: +{n} chunks (total={len(self.memory.rag.chunks)})")

    def _index_repo_dialog(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Seleccionar Repositorio")
        if folder:
            idx = RepoIndexer(folder); n = idx.scan()
            self.rag_out.setPlainText(f"Repositorio indexado: {n} archivos.\n" + "\n".join(sorted(idx.files.keys())[:40]))

    def _ask_rag(self) -> None:
        q = self.in_rag.text().strip()
        if not q:
            return
        hits = self.memory.rag.search(q, top_k=3)
        self.rag_out.clear()
        for c, s in hits:
            self.rag_out.append(f"[RRF={s:.4f}] {c.doc_id}: {c.text[:160]}...")
        w = AsyncTask("rag", lambda: self.qwen.answer_with_rag(q, hits))
        w.ok.connect(self._on_task_ok); w.err.connect(self._on_task_err); self._track(w)

    # Tab 5: Robotica 6-DOF
    def _build_robotics_tab(self) -> None:
        t = QWidget(); l = QHBoxLayout(t); sp = QSplitter(Qt.Horizontal)
        self.arm_plot = _create_viewport(t); self.arm_plot.set_background("#0d0f12"); self.arm_plot.enable_3_lights(); self.arm_plot.add_axes()
        sp.addWidget(self.arm_plot.interactor)
        p = QFrame(); p.setObjectName("card"); fl = QFormLayout(p)
        self.tx = QDoubleSpinBox(); self.tx.setRange(-0.6, 0.6); self.tx.setValue(0.32); self.tx.setSingleStep(0.05)
        self.ty = QDoubleSpinBox(); self.ty.setRange(-0.6, 0.6); self.ty.setValue(0.18); self.ty.setSingleStep(0.05)
        self.tz = QDoubleSpinBox(); self.tz.setRange(0.05, 0.6); self.tz.setValue(0.30); self.tz.setSingleStep(0.05)
        b_ik = QPushButton("Resolver DLS IK + CBF-QP"); b_ik.setObjectName("primary")
        self.lbl_ik = QLabel("Listo."); b_ik.clicked.connect(self._solve_ik_ui)
        fl.addRow("Target X (m):", self.tx); fl.addRow("Target Y (m):", self.ty); fl.addRow("Target Z (m):", self.tz)
        fl.addRow(b_ik); fl.addRow("Estado:", self.lbl_ik)
        sp.addWidget(p); sp.setStretchFactor(0, 72); sp.setStretchFactor(1, 28); l.addWidget(sp)
        self.tabs.addTab(t, "Robotica 6-DOF")
        self._render_arm(np.array([0.32, 0.18, 0.30]))

    def _solve_ik_ui(self) -> None:
        tgt = np.array([self.tx.value(), self.ty.value(), self.tz.value()], dtype=np.float64)
        q_sol, ok, dist = self.arm.solve_ik_dls(tgt)
        u_s, cbf = self.arm.cbf_qp_filter(q_sol - self.arm.q)
        self.arm.q = np.clip(self.arm.q + u_s, -np.pi, np.pi)
        self._render_arm(tgt)
        self.lbl_ik.setText(f"ok={ok} | err={dist*1000:.2f} mm | CBF={cbf}")

    def _render_arm(self, target: np.ndarray) -> None:
        _, pts, _ = self.arm.fk()
        for i in range(6):
            vec = pts[i + 1] - pts[i]; ln = float(np.linalg.norm(vec))
            if ln > 1e-4:
                self.arm_plot.add_mesh(pv.Cylinder(center=0.5 * (pts[i] + pts[i + 1]), direction=vec, radius=0.024 - i * 0.002, height=ln), color="#58a6ff", name=f"lk{i}")
            self.arm_plot.add_mesh(pv.Sphere(radius=0.028, center=pts[i]), color="#1f6feb", name=f"jt{i}")
        self.arm_plot.add_mesh(pv.Sphere(radius=0.03, center=target), color="#2ea043", name="tgt")
        self.arm_plot.add_mesh(pv.Sphere(radius=self.arm.obs_radius, center=self.arm.obs_center), color="#f85149", opacity=0.55, name="obs")
        self.arm_plot.render()
