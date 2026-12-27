"""One-line piped terminal assistant (--ask) & VS Code Continue config generator."""

from __future__ import annotations
import json
import sys
from pathlib import Path

from .hardware_doctor import run_hardware_doctor
from .project_memory import ProjectMemory
from .qwen_core import QwenConfig, QwenCore


def run_quick_ask(prompt: str, stdin_text: str = "", project: str = "default", model: str = "") -> int:
    hw = run_hardware_doctor()
    mem = ProjectMemory(project)
    qwen = QwenCore(QwenConfig(model=model or hw.recommended_qwen))
    full_prompt = f"{prompt}\n\nEntrada:\n{stdin_text.strip()}" if stdin_text.strip() else prompt
    hits = mem.rag.search(full_prompt, top_k=2) if mem.rag.chunks else []
    sys_p = qwen.system_prompt
    if hits:
        sys_p += "\nContexto RAG:\n" + "\n---\n".join(f"[{c.doc_id}]\n{c.text}" for c, _ in hits)
    qwen.chat_stream(full_prompt, system_prompt=sys_p, use_history=False, on_token=lambda tk: print(tk, end="", flush=True))
    print()
    return 0


def export_vscode_continue_config(port: int = 8080, model: str = "qwen2.5-coder:7b", out_path: str = "export/continue_vscode_config.json") -> Path:
    cfg = {
        "models": [
            {
                "title": f"AETHER-MIND ({model})",
                "provider": "openai",
                "model": model,
                "apiBase": f"http://127.0.0.1:{port}/v1",
                "apiKey": "aether-local",
            }
        ],
        "tabAutocompleteModel": {
            "title": "AETHER-MIND Autocomplete",
            "provider": "ollama",
            "model": model,
        },
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    return dest
