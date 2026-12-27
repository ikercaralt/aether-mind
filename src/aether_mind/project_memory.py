"""Isolated per-project memory: page/line cited RAG, chat checkpoints/revert & Markdown export."""

from __future__ import annotations
import json
import re
from pathlib import Path
from typing import Dict, List

from .hybrid_rag import HybridBM25RAG
from .paths import projects_dir
from .pdf_reader import load_document_pages


class ProjectMemory:
    def __init__(self, project_name: str = "default", base_dir: str | None = None) -> None:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", project_name).strip("_") or "default"
        self.name = safe
        self.dir = (Path(base_dir) if base_dir is not None else projects_dir()) / safe
        self.dir.mkdir(parents=True, exist_ok=True)
        self.rag_path = self.dir / "rag_index.json"
        self.hist_path = self.dir / "chat_history.json"
        self.ckpt_dir = self.dir / "checkpoints"
        self.rag = HybridBM25RAG()
        if self.rag_path.exists():
            self.rag.load(str(self.rag_path))

    def ingest_file(self, filepath: str) -> int:
        p = Path(filepath)
        pages = load_document_pages(str(p))
        total = 0
        for pg_num, txt in pages:
            tag = f"{p.name}:p{pg_num}" if p.suffix.lower() == ".pdf" else f"{p.name}:L1+"
            total += self.rag.add_document(tag, txt)
        self.rag.save(str(self.rag_path))
        return total

    def save_checkpoint(self, label: str, history: List[Dict[str, str]]) -> Path:
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", label) or "snap"
        out = self.ckpt_dir / f"{safe}.json"
        out.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    def load_checkpoint(self, label: str) -> List[Dict[str, str]]:
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", label) or "snap"
        p = self.ckpt_dir / f"{safe}.json"
        return json.loads(p.read_text(encoding="utf-8"))

    def export_chat_markdown(self, history: List[Dict[str, str]], out_path: str = "") -> Path:
        dest = Path(out_path) if out_path else (self.dir / "chat_export.md")
        lines = [f"# AETHER-MIND Chat — Proyecto `{self.name}`", ""]
        for m in history:
            role = "Usuario" if m.get("role") == "user" else "Aether (Qwen2.5-Coder)"
            lines += [f"## {role}", "", m.get("content", ""), ""]
        dest.write_text("\n".join(lines), encoding="utf-8")
        return dest
