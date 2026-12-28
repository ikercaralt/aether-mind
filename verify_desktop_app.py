"""Offline verification: /api/pull progress stream, QuickLauncher, code extraction & icons."""

from __future__ import annotations
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aether_mind.ollama_pull import pull_model_stream
from aether_mind.qwen_core import QwenConfig, QwenCore
from aether_mind.quick_launcher import extract_last_code_block


def main() -> int:
    print("=" * 78)
    print(" AETHER-MIND DESKTOP APP VERIFICATION (3/3) — By Iker Caralt Amaro")
    print("=" * 78)

    # 1. Mock Ollama /api/pull streaming progress
    class _MockPull(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            return
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            lines = [
                {"status": "pulling manifest", "total": 100, "completed": 10},
                {"status": "downloading", "total": 100, "completed": 55},
                {"status": "success", "total": 100, "completed": 100},
            ]
            for obj in lines:
                self.wfile.write((json.dumps(obj) + "\n").encode("utf-8"))

    srv = HTTPServer(("127.0.0.1", 0), _MockPull)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    seen: list[int] = []
    try:
        ok = pull_model_stream("qwen2.5-coder:7b", f"http://127.0.0.1:{srv.server_address[1]}", on_progress=lambda _s, p: seen.append(p))
        assert ok and seen == [10, 55, 100], seen
    finally:
        srv.shutdown()
    print("[1/3] 1-Click Ollama Pull Progress Parser (10%->55%->100%): PASS")

    # 2. Extract last code block for 1-click Copy
    bt = "`" * 3
    sample = f"Ejemplo:\n{bt}cpp\nint x = 1;\n{bt}\nFinal:\n{bt}cpp\nint y = 42;\n{bt}"
    assert extract_last_code_block(sample) == "int y = 42;"
    print("[2/3] QuickLauncher 1-Click Code Block Extractor: PASS")

    # 3. QuickLauncher offscreen + icons
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from aether_mind.quick_launcher import QuickLauncherWindow
    from aether_mind.tray_host import load_desktop_icon
    app = QApplication.instance() or QApplication(sys.argv)
    ql = QuickLauncherWindow(QwenCore(QwenConfig()))
    assert not load_desktop_icon().isNull() and ql.windowTitle() == "AETHER-MIND Quick"
    print("[3/3] QuickLauncher Window + Desktop Icon OK: PASS")
    print("=" * 78)
    print(" 3/3 APP DE ESCRITORIO CERTIFICADA")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
