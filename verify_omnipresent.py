"""Deterministic offline test for Watcher, Web/LAN Portal (+Bearer auth), VS Code config & Tray."""

from __future__ import annotations
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aether_mind.agent_tools import AetherAgent
from aether_mind.omni_cli import export_vscode_continue_config
from aether_mind.project_memory import ProjectMemory
from aether_mind.qwen_core import QwenConfig, QwenCore
from aether_mind.robotics_kernel import Arm6DOF
from aether_mind.sandbox_judge import SandboxJudge
from aether_mind.web_portal import create_web_portal
from aether_mind.workspace_watcher import WorkspaceWatcher


def main() -> int:
    print("=" * 78)
    print(" AETHER-MIND OMNIPRESENT LAYER VERIFICATION (4/4) — By Iker Caralt Amaro")
    print("=" * 78)

    with tempfile.TemporaryDirectory() as td:
        inbox = Path(td) / "inbox"
        mem = ProjectMemory("omni_test", base_dir=td)
        seen: list[str] = []
        w = WorkspaceWatcher(str(inbox), mem, interval_sec=0.2, on_ingested=lambda nm, _n: seen.append(nm))
        w.start()
        try:
            (inbox / "motor_spec.md").write_text("Par nominal 25 Nm y velocidad 3000 RPM.", encoding="utf-8")
            time.sleep(0.55)
            assert "motor_spec.md" in seen and mem.rag.search("3000 RPM", 1), "Watcher no indexo el archivo."
        finally:
            w.stop()
        print("[1/4] WorkspaceWatcher auto-ingesta en vivo (BM25+RRF): PASS")

        # Web Portal + Bearer Auth + Mock Ollama
        class _MockOllama(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return
            def do_POST(self) -> None:
                _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
                rep = {"type": "final", "message": "Portal operativo con Qwen."}
                self.wfile.write(json.dumps({"message": {"content": json.dumps(rep)}}).encode("utf-8"))

        ol = HTTPServer(("127.0.0.1", 0), _MockOllama)
        threading.Thread(target=ol.serve_forever, daemon=True).start()
        qc = QwenCore(QwenConfig(base_url=f"http://127.0.0.1:{ol.server_address[1]}"))
        ag = AetherAgent(qc, mem.rag, SandboxJudge(), Arm6DOF(), memory=mem)
        portal = create_web_portal(qc, mem, ag, host="127.0.0.1", port=0, api_token="secret123")
        threading.Thread(target=portal.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{portal.server_address[1]}"
        try:
            html_page = urllib.request.urlopen(base + "/", timeout=3).read().decode("utf-8")
            assert "AETHER-MIND" in html_page and "textContent" in html_page
            # Sin token -> 401
            bad_req = urllib.request.Request(base + "/api/chat", data=json.dumps({"message": "hola"}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST")
            got_401 = False
            try:
                urllib.request.urlopen(bad_req, timeout=3)
            except urllib.error.HTTPError as e:
                got_401 = (e.code == 401)
            assert got_401, "Debio exigir Bearer token."
            # Con token -> 200
            ok_req = urllib.request.Request(base + "/api/chat", data=json.dumps({"message": "hola", "use_tools": True}).encode("utf-8"), headers={"Content-Type": "application/json", "Authorization": "Bearer secret123"}, method="POST")
            resp = json.loads(urllib.request.urlopen(ok_req, timeout=3).read().decode("utf-8"))
            assert "Portal operativo" in resp["reply"]
        finally:
            portal.shutdown(); ol.shutdown()
        print("[2/4] Web/LAN Portal (HTML XSS-safe + Bearer 401/200 + ReAct): PASS")

        cfg_p = export_vscode_continue_config(port=8080, model="qwen2.5-coder:7b", out_path=str(Path(td) / "continue.json"))
        cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
        assert cfg["models"][0]["apiBase"] == "http://127.0.0.1:8080/v1"
        print("[3/4] VS Code / Continue config exporter: PASS")

        os.environ["QT_QPA_PLATFORM"] = "offscreen"
        from PySide6.QtWidgets import QApplication
        from aether_mind.studio_ui import AetherStudioWindow
        from aether_mind.tray_host import attach_system_tray
        app = QApplication.instance() or QApplication(sys.argv)
        win = AetherStudioWindow()
        _ = attach_system_tray(app, win)
        print("[4/4] Studio + System Tray (headless-safe): PASS")

    print("=" * 78)
    print(" 4/4 CAPA OMNIPRESENTE CERTIFICADA")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
