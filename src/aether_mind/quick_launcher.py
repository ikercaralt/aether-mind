"""Frameless always-on-top Desktop Quick Launcher for AETHER-MIND (Qwen2.5-Coder)."""

from __future__ import annotations
import re
import threading
from typing import Callable, Optional

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
    QPushButton, QTextBrowser, QVBoxLayout, QWidget,
)

from .chat_renderer import md_to_html
from .ollama_pull import pull_model_stream
from .qwen_core import QwenCore

_BT = "`" * 3


def extract_last_code_block(text: str) -> str:
    matches = re.findall(_BT + r"[a-zA-Z0-9_+-]*[ \t]*\r?\n(.*?)" + _BT, text, re.DOTALL)
    return matches[-1].strip() if matches else text.strip()


class _QuickStream(QThread):
    tok = Signal(str)
    done = Signal(str)
    err = Signal(str)

    def __init__(self, qwen: QwenCore, prompt: str, cancel_ev: threading.Event) -> None:
        super().__init__()
        self.qwen, self.prompt, self.cancel_ev = qwen, prompt, cancel_ev

    def run(self) -> None:
        try:
            full = self.qwen.chat_stream(self.prompt, use_history=True, on_token=self.tok.emit, cancel_event=self.cancel_ev)
            self.done.emit(full)
        except Exception as exc:
            self.err.emit(str(exc))


class _PullWorker(QThread):
    prog = Signal(str, int)
    done = Signal(bool, str)

    def __init__(self, model: str, base_url: str) -> None:
        super().__init__()
        self.model, self.base_url = model, base_url

    def run(self) -> None:
        try:
            pull_model_stream(self.model, self.base_url, on_progress=self.prog.emit)
            self.done.emit(True, f"Modelo '{self.model}' listo.")
        except Exception as exc:
            self.done.emit(False, str(exc))


class QuickLauncherWindow(QWidget):
    """Mini-app flotante de escritorio: pregunta rapida, copia de codigo y descarga de modelo."""

    def __init__(self, qwen: QwenCore, on_open_studio: Optional[Callable[[], None]] = None) -> None:
        super().__init__()
        self.qwen = qwen
        self.on_open_studio = on_open_studio
        self.cancel_ev = threading.Event()
        self.buf = ""
        self._worker: Optional[_QuickStream] = None
        self._pull_worker: Optional[_PullWorker] = None

        self.setWindowTitle("AETHER-MIND Quick")
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)
        self.resize(680, 460)
        self.setStyleSheet(
            "QWidget{background:#0d0f12;color:#e6edf3;font-family:'Segoe UI',sans-serif;font-size:12px;}"
            "QLineEdit,QTextBrowser{background:#161b22;border:1px solid #30363d;border-radius:6px;padding:8px;}"
            "QPushButton{background:#21262d;border:1px solid #363b42;border-radius:6px;padding:6px 10px;font-weight:600;}"
            "QPushButton#primary{background:#1f6feb;border-color:#388bfd;color:#fff;}"
        )

        lay = QVBoxLayout(self)
        hdr = QHBoxLayout()
        self.lbl_title = QLabel(f"<b style='color:#58a6ff;'>AETHER-MIND</b> · {self.qwen.config.model}")
        hdr.addWidget(self.lbl_title); hdr.addStretch()
        b_pull = QPushButton("Descargar Qwen")
        b_pull.clicked.connect(self._start_pull)
        hdr.addWidget(b_pull)
        b_copy = QPushButton("Copiar codigo")
        b_copy.clicked.connect(self._copy_last_code)
        hdr.addWidget(b_copy)
        if on_open_studio is not None:
            b_full = QPushButton("Abrir Studio")
            b_full.clicked.connect(on_open_studio)
            hdr.addWidget(b_full)
        lay.addLayout(hdr)

        self.prog = QProgressBar(); self.prog.setVisible(False); self.prog.setTextVisible(True)
        lay.addWidget(self.prog)

        self.out = QTextBrowser()
        self.out.setOpenExternalLinks(False)
        lay.addWidget(self.out, 1)

        row = QHBoxLayout()
        self.inp = QLineEdit(); self.inp.setPlaceholderText("Pregunta rapida a Qwen2.5-Coder (Enter enviar, Esc parar)...")
        self.inp.returnPressed.connect(self._send)
        b_send = QPushButton("Enviar"); b_send.setObjectName("primary"); b_send.clicked.connect(self._send)
        b_stop = QPushButton("Stop"); b_stop.clicked.connect(self.cancel_ev.set)
        row.addWidget(self.inp, 1); row.addWidget(b_send); row.addWidget(b_stop)
        lay.addLayout(row)

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self.cancel_ev.set()
            self.hide()
        super().keyPressEvent(event)

    def _send(self) -> None:
        txt = self.inp.text().strip()
        if not txt:
            return
        self.inp.clear()
        self.buf = ""
        self.cancel_ev.clear()
        self.out.setHtml("<div style='color:#58a6ff;font-size:11px;'>Pensando...</div>")
        self._worker = _QuickStream(self.qwen, txt, self.cancel_ev)
        self._worker.tok.connect(self._on_tok)
        self._worker.done.connect(lambda full: setattr(self, "buf", full))
        self._worker.err.connect(lambda e: self.out.setPlainText(f"Error: {e}"))
        self._worker.start()

    def _on_tok(self, tk: str) -> None:
        self.buf += tk
        self.out.setHtml(md_to_html(self.buf))
        self.out.verticalScrollBar().setValue(self.out.verticalScrollBar().maximum())

    def _copy_last_code(self) -> None:
        code = extract_last_code_block(self.buf)
        if code:
            QApplication.clipboard().setText(code)
            self.lbl_title.setText("<b style='color:#3fb950;'>Codigo copiado al portapapeles</b>")

    def _start_pull(self) -> None:
        self.prog.setVisible(True); self.prog.setValue(0)
        self._pull_worker = _PullWorker(self.qwen.config.model, self.qwen.config.base_url)
        self._pull_worker.prog.connect(lambda st, pct: (self.prog.setValue(pct), self.prog.setFormat(f"{st} ({pct}%)")))
        self._pull_worker.done.connect(lambda ok, msg: (self.lbl_title.setText(f"<b style='color:{'#3fb950' if ok else '#f85149'};'>{msg}</b>"), self.prog.setVisible(False)))
        self._pull_worker.start()
