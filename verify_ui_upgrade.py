"""Verifies chat HTML renderer, 24 typed tool schemas, fenced-JSON parsing, stream cancel & 6-tab GUI."""

from __future__ import annotations
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aether_mind.agent_tools import AetherAgent, TOOL_SCHEMAS, _parse_json_object
from aether_mind.chat_renderer import format_chat_message
from aether_mind.hybrid_rag import HybridBM25RAG
from aether_mind.qwen_core import QwenConfig, QwenCore
from aether_mind.robotics_kernel import Arm6DOF
from aether_mind.sandbox_judge import SandboxJudge


def main() -> int:
    # 1. Markdown HTML safe card rendering
    bt = "`" * 3
    rendered = format_chat_message("assistant", f"**Hola**\n{bt}cpp\nint x = 1 < 2;\n{bt}")
    assert "<b style=" in rendered and "1 &lt; 2;" in rendered and "CPP</div>" in rendered
    print("[1/4] Markdown -> Dark HTML Code Card Renderer (XSS-safe): PASS")

    # 2. All 24 typed tool schemas + fenced JSON extraction
    assert len(TOOL_SCHEMAS) == 24
    parsed = _parse_json_object(f"{bt}json\n{{\"type\":\"tool\",\"tool\":\"rebt_cable\",\"args\":{{\"power_w\":11000}}}}\n{bt}")
    assert parsed and parsed["tool"] == "rebt_cable"
    ag = AetherAgent(QwenCore(), HybridBM25RAG(), SandboxJudge(), Arm6DOF())
    r_rebt = ag.run_tool("rebt_cable", {"power_w": 11000.0, "voltage_v": 400.0, "length_m": 35.0})
    r_qm = ag.run_tool("quine_mccluskey", {"n_vars": 4, "minterms": [0, 1, 2, 5, 8, 9, 10], "dont_cares": [14]})
    assert r_rebt["S_chosen_mm2"] >= 2.5 and "entity qm_logic" in r_qm["vhdl"]
    print("[2/4] 24 Typed ReAct Tool Schemas + Fenced-JSON Parser: PASS")

    # 3. Streaming cancellation check
    ev = threading.Event()
    class _SlowOllama(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            for i in range(10):
                self.wfile.write((json.dumps({"message": {"content": f"t{i} "}, "done": False}) + "\n").encode("utf-8"))
                self.wfile.flush()
            self.wfile.write((json.dumps({"message": {"content": ""}, "done": True}) + "\n").encode("utf-8"))

    srv = HTTPServer(("127.0.0.1", 0), _SlowOllama)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        qc = QwenCore(QwenConfig(base_url=f"http://127.0.0.1:{srv.server_address[1]}"))
        seen: list[str] = []
        def _on_tok(tok: str) -> None:
            seen.append(tok)
            if len(seen) == 2:
                ev.set()
        out = qc.chat_stream("test", on_token=_on_tok, cancel_event=ev)
        assert "cancelada" in out and len(seen) == 2
    finally:
        srv.shutdown()
    print("[3/4] Streaming NDJSON Instant Cancel (Stop/Esc): PASS")

    # 4. Polished 6-Tab GUI offscreen check
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from aether_mind.studio_ui import AetherStudioWindow
    app = QApplication.instance() or QApplication(sys.argv)
    win = AetherStudioWindow()
    assert win.tabs.count() == 6
    win._lab_control(); win._lab_electro(); win._lab_digital()
    assert "entity qm_logic" in win.lab_out.toPlainText()
    print(f"[4/4] Polished 6-Tab Studio GUI (Chat HTML + CAD Pair/Plate + Eng Lab): PASS")
    print("=" * 78)
    print(" 4/4 MEJORA DEL CHATBOT Y STUDIO CERTIFICADA")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
