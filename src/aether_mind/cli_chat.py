"""Interactive Streaming Terminal Chatbot with Projects, Repo Graph, CAD, Flywheel, Voice & OpenAI Server."""

from __future__ import annotations
import json
from dataclasses import asdict
from pathlib import Path

from .agent_tools import AetherAgent
from .flywheel_eval import EvalHarness
from .hardware_doctor import run_hardware_doctor
from .openai_server import create_openai_server
from .project_memory import ProjectMemory
from .qwen_core import QwenConfig, QwenCore
from .robotics_kernel import Arm6DOF
from .sandbox_judge import SandboxJudge
from .voice_io import OfflineVoiceIO


def run_cli_chat(model_override: str = "", project_name: str = "default") -> int:
    hw = run_hardware_doctor()
    mem = ProjectMemory(project_name)
    qwen = QwenCore(QwenConfig(model=model_override or hw.recommended_qwen))
    qwen.load_history(str(mem.hist_path))
    judge = SandboxJudge()
    arm = Arm6DOF()
    agent = AetherAgent(qwen, mem.rag, judge, arm, memory=mem)
    voice = OfflineVoiceIO()

    print("=" * 78)
    print(f" AETHER-MIND CHATBOT [{mem.name}] | HW: {hw.vendor.upper()} | {qwen.health_check()[2]}")
    print(" Comandos: /load /rag /repo /gear_pair /plate /arm /agent /eval /exportmd /snap /revert /serve /voice /clear /exit")
    print("=" * 78)

    while True:
        try:
            u = input(f"\n[{mem.name}] Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u in ("/exit", "/quit"):
            break
        if u == "/clear":
            qwen.clear_history(); qwen.save_history(str(mem.hist_path)); print("[OK] Limpio."); continue
        if u.startswith("/project "):
            mem = ProjectMemory(u.split(" ", 1)[1].strip())
            qwen.clear_history(); qwen.load_history(str(mem.hist_path))
            agent = AetherAgent(qwen, mem.rag, judge, arm, memory=mem)
            print(f"[OK] Proyecto activo: {mem.name} (chunks={len(mem.rag.chunks)})"); continue
        if u.startswith("/load "):
            print(f"[OK] +{mem.ingest_file(u.split(' ', 1)[1].strip())} chunks"); continue
        if u.startswith("/rag "):
            for c, s in mem.rag.search(u.split(" ", 1)[1].strip(), 3):
                print(f"  [RRF={s:.4f}] {c.doc_id}: {c.text[:180]}")
            continue
        if u.startswith("/repo "):
            parts = u.split()
            print(agent.run_tool("repo_context", {"root": parts[1], "target": parts[2] if len(parts) > 2 else "main.py"})["context"]); continue
        if u.startswith("/gear_pair "):
            p = u.split()
            print(json.dumps(agent.run_tool("create_gear_pair", {"module": float(p[1]), "z1": int(p[2]), "z2": int(p[3])}), indent=2)); continue
        if u.startswith("/plate"):
            print(json.dumps(agent.run_tool("create_drilled_plate", {}), indent=2)); continue
        if u.startswith("/arm "):
            p = u.split()
            print(json.dumps(agent.run_tool("move_arm", {"x": float(p[1]), "y": float(p[2]), "z": float(p[3])}), indent=2)); continue
        if u == "/exportmd":
            print("[OK]", mem.export_chat_markdown(qwen.history)); continue
        if u.startswith("/snap "):
            print("[OK]", mem.save_checkpoint(u.split(" ", 1)[1], qwen.history)); continue
        if u.startswith("/revert "):
            qwen.history = mem.load_checkpoint(u.split(" ", 1)[1]); qwen.save_history(str(mem.hist_path)); print("[OK] Restaurado."); continue
        if u == "/eval":
            rep = EvalHarness(judge).run(qwen.config.model, lambda pr: qwen.chat(pr, use_history=False), n_samples=2, k=2)
            print(json.dumps(asdict(rep), indent=2)); continue
        if u.startswith("/voice "):
            try:
                u = voice.transcribe_wav(u.split(" ", 1)[1].strip())
                print(f"[STT] {u}")
            except Exception as exc:
                print(f"[ERROR] {exc}"); continue
        if u.startswith("/serve"):
            port = int(u.split()[1]) if len(u.split()) > 1 else 8080
            print(f"[OK] OpenAI API en http://127.0.0.1:{port}/v1 (Ctrl+C para detener)")
            srv = create_openai_server(qwen, mem.rag, port=port)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                srv.shutdown()
            continue
        if u.startswith("/agent "):
            rep = agent.reply(u.split(" ", 1)[1].strip())
            print(f"Aether > {rep.message}"); qwen.save_history(str(mem.hist_path)); continue

        try:
            hits = mem.rag.search(u, top_k=2) if mem.rag.chunks else []
            sp = qwen.system_prompt + ("\nContexto RAG:\n" + "\n---\n".join(f"[{c.doc_id}]\n{c.text}" for c, _ in hits) if hits else "")
            print("Aether > ", end="", flush=True)
            qwen.chat_stream(u, system_prompt=sp, use_history=True, on_token=lambda tk: print(tk, end="", flush=True))
            print(); qwen.save_history(str(mem.hist_path))
        except Exception as exc:
            print(f"\n[ERROR] {exc}")

    qwen.save_history(str(mem.hist_path))
    return 0
