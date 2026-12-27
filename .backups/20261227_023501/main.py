"""AETHER-MIND Desktop Entrypoint: Studio GUI | --quick | --chat | --ask | --serve | --eval | --doctor | --test."""

from __future__ import annotations
import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from aether_mind.cli_chat import run_cli_chat
from aether_mind.flywheel_eval import EvalHarness
from aether_mind.hardware_doctor import run_hardware_doctor
from aether_mind.ollama_launcher import ensure_ollama_running
from aether_mind.omni_cli import export_vscode_continue_config, run_quick_ask
from aether_mind.openai_server import create_openai_server
from aether_mind.project_memory import ProjectMemory
from aether_mind.qwen_core import QwenConfig, QwenCore
from aether_mind.sandbox_judge import SandboxJudge
from aether_mind.workspace_watcher import WorkspaceWatcher


def main() -> int:
    ap = argparse.ArgumentParser(description="AETHER-MIND Desktop — By Iker Caralt Amaro")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Abre mini-ventana flotante rapida")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--ask", default="")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--serve", type=int, default=0, help="API OpenAI local para VS Code / Continue")
    ap.add_argument("--watch", default="", help="Carpeta auto-indexada (default inbox_docs)")
    ap.add_argument("--project", default="default")
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    hw = run_hardware_doctor()
    model = args.model or hw.recommended_qwen

    if args.doctor:
        print(json.dumps(hw.to_dict(), indent=2, ensure_ascii=False)); return 0
    if args.test:
        import verify_desktop_app
        return verify_desktop_app.main()
    if args.ask:
        ensure_ollama_running()
        stdin_txt = "" if sys.stdin.isatty() else sys.stdin.read()
        return run_quick_ask(args.ask, stdin_txt, project=args.project, model=model)
    if args.chat:
        ensure_ollama_running()
        return run_cli_chat(model_override=model, project_name=args.project)
    if args.eval:
        ensure_ollama_running()
        qc = QwenCore(QwenConfig(model=model))
        rep = EvalHarness(SandboxJudge()).run(model, lambda pr: qc.chat(pr, use_history=False), n_samples=2, k=2)
        print(json.dumps(asdict(rep), indent=2)); return 0
    if args.serve > 0:
        ensure_ollama_running()
        mem = ProjectMemory(args.project)
        watcher = WorkspaceWatcher(args.watch or "inbox_docs", mem); watcher.start()
        qc = QwenCore(QwenConfig(model=model))
        export_vscode_continue_config(port=args.serve, model=model)
        print(f"[OK] API OpenAI local en http://127.0.0.1:{args.serve}/v1 (VS Code / Continue)")
        try:
            create_openai_server(qc, mem.rag, host="127.0.0.1", port=args.serve).serve_forever()
        finally:
            watcher.stop()
        return 0

    # Arranque silencioso de Ollama en escritorio
    ensure_ollama_running()

    from PySide6.QtWidgets import QApplication
    from aether_mind.quick_launcher import QuickLauncherWindow
    from aether_mind.studio_ui import AetherSplash, AetherStudioWindow, QSS
    from aether_mind.tray_host import attach_system_tray, load_desktop_icon

    app = QApplication(sys.argv)
    app.setApplicationName("AETHER-MIND")
    app.setWindowIcon(load_desktop_icon())
    app.setStyleSheet(QSS)

    if args.quick:
        ql = QuickLauncherWindow(QwenCore(QwenConfig(model=model)))
        ql.show()
        return app.exec()

    splash = AetherSplash(f"Desktop · Qwen2.5-Coder · {hw.vendor.upper()} · {hw.ram_gb} GB RAM")
    splash.show(); splash.boot()
    win = AetherStudioWindow(project_name=args.project)
    ql = QuickLauncherWindow(win.qwen, on_open_studio=lambda: (win.showNormal(), win.activateWindow()))
    watcher = WorkspaceWatcher(args.watch or "inbox_docs", win.memory, on_ingested=lambda name, n: win.status.showMessage(f"Auto-indexado {name} (+{n} chunks)"))
    watcher.start()
    _tray = attach_system_tray(app, win, on_quick_launch=lambda: (ql.showNormal(), ql.activateWindow()))
    win.show(); splash.finish(win)
    try:
        return app.exec()
    finally:
        watcher.stop()


if __name__ == "__main__":
    raise SystemExit(main())
