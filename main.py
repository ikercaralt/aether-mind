"""AETHER-MIND Desktop Entrypoint (bundle-safe paths + unified regression --test)."""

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
from aether_mind.paths import dataset_path, export_dir, inbox_dir, projects_dir
from aether_mind.project_memory import ProjectMemory
from aether_mind.qwen_core import QwenConfig, QwenCore
from aether_mind.sandbox_judge import SandboxJudge
from aether_mind.workspace_watcher import WorkspaceWatcher


def main() -> int:
    ap = argparse.ArgumentParser(description="AETHER-MIND Desktop — By Iker Caralt Amaro")
    ap.add_argument("--doctor", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--ask", default="")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--serve", type=int, default=0)
    ap.add_argument("--watch", default="")
    ap.add_argument("--project", default="default")
    ap.add_argument("--model", default="")
    args = ap.parse_args()

    hw = run_hardware_doctor()
    model = args.model or hw.recommended_qwen
    watch_path = args.watch or str(inbox_dir())
    proj_base = str(projects_dir())

    if args.doctor:
        info = hw.to_dict()
        info["user_data_dir"] = str(projects_dir().parent)
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0
    if args.test:
        import subprocess
        return subprocess.run(
            [sys.executable, "-m", "scripts.run_all_tests"],
            cwd=str(Path(__file__).resolve().parent),
            check=False,
        ).returncode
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
        ds = str(dataset_path("rlvr_prompts.jsonl"))
        rep = EvalHarness(SandboxJudge(), dataset_path=ds).run(model, lambda pr: qc.chat(pr, use_history=False), n_samples=2, k=2)
        print(json.dumps(asdict(rep), indent=2))
        return 0
    if args.serve > 0:
        ensure_ollama_running()
        mem = ProjectMemory(args.project, base_dir=proj_base)
        watcher = WorkspaceWatcher(watch_path, mem)
        watcher.start()
        qc = QwenCore(QwenConfig(model=model))
        export_vscode_continue_config(port=args.serve, model=model, out_path=str(export_dir() / "continue_vscode_config.json"))
        print(f"[OK] API OpenAI local en http://127.0.0.1:{args.serve}/v1")
        try:
            create_openai_server(qc, mem.rag, host="127.0.0.1", port=args.serve).serve_forever()
        finally:
            watcher.stop()
        return 0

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
    splash.show()
    splash.boot()
    win = AetherStudioWindow(project_name=args.project)
    ql = QuickLauncherWindow(win.qwen, on_open_studio=lambda: (win.showNormal(), win.activateWindow()))
    watcher = WorkspaceWatcher(watch_path, win.memory, on_ingested=lambda nm, n: win.status.showMessage(f"Auto-indexado {nm} (+{n} chunks)"))
    watcher.start()
    _tray = attach_system_tray(app, win, on_quick_launch=lambda: (ql.showNormal(), ql.activateWindow()))
    win.show()
    splash.finish(win)
    try:
        return app.exec()
    finally:
        watcher.stop()


if __name__ == "__main__":
    raise SystemExit(main())
