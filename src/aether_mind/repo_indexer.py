"""Full repository dependency graph (#include / import) with AST-pruned context assembly."""

from __future__ import annotations
import ast
import re
from pathlib import Path
from typing import Dict, List, Set

from .ast_pruner import ASTPruner

_SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".legacy_archive", "export", "models"}
_EXTS = {".py", ".c", ".h", ".cpp", ".hpp", ".cc", ".rs"}
_INC_RE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


class RepoIndexer:
    def __init__(self, root_dir: str) -> None:
        self.root = Path(root_dir).resolve()
        self.pruner = ASTPruner()
        self.files: Dict[str, str] = {}
        self.deps: Dict[str, Set[str]] = {}
        self.rev_deps: Dict[str, Set[str]] = {}

    def scan(self) -> int:
        self.files.clear(); self.deps.clear(); self.rev_deps.clear()
        for p in self.root.rglob("*"):
            if not p.is_file() or p.suffix.lower() not in _EXTS:
                continue
            if any(part in _SKIP_DIRS for part in p.parts):
                continue
            rel = str(p.relative_to(self.root)).replace("\\", "/")
            self.files[rel] = p.read_text(encoding="utf-8", errors="ignore")
            self.deps[rel] = set()
            self.rev_deps[rel] = set()

        name_to_rel = {Path(r).name: r for r in self.files}
        mod_to_rel = {Path(r).stem: r for r in self.files if r.endswith(".py")}

        for rel, src in self.files.items():
            targets: Set[str] = set()
            if rel.endswith((".c", ".h", ".cpp", ".hpp", ".cc")):
                for inc in _INC_RE.findall(src):
                    if Path(inc).name in name_to_rel:
                        targets.add(name_to_rel[Path(inc).name])
            elif rel.endswith(".py"):
                try:
                    tree = ast.parse(src)
                    for n in ast.walk(tree):
                        if isinstance(n, ast.ImportFrom) and n.module:
                            stem = n.module.split(".")[-1]
                            if stem in mod_to_rel:
                                targets.add(mod_to_rel[stem])
                        elif isinstance(n, ast.Import):
                            for al in n.names:
                                stem = al.name.split(".")[-1]
                                if stem in mod_to_rel:
                                    targets.add(mod_to_rel[stem])
                except SyntaxError:
                    continue
            targets.discard(rel)
            self.deps[rel] = targets
            for t in targets:
                self.rev_deps[t].add(rel)
        return len(self.files)

    def _prune(self, rel: str) -> str:
        src = self.files[rel]
        if rel.endswith(".py"):
            try:
                return self.pruner.prune_python(src).skeleton
            except SyntaxError:
                return src[:600]
        return self.pruner.prune_cpp(src).skeleton

    def build_focused_context(self, target_rel: str, max_chars: int = 5000) -> str:
        target_rel = target_rel.replace("\\", "/")
        if target_rel not in self.files:
            matches = [r for r in self.files if r.endswith(target_rel)]
            if not matches:
                return f"Archivo no encontrado en indice: {target_rel}"
            target_rel = matches[0]

        ordered = [target_rel] + sorted(self.deps.get(target_rel, set())) + sorted(self.rev_deps.get(target_rel, set()))
        parts = [f"// GRAFO {target_rel} | deps={sorted(self.deps[target_rel])} | callers={sorted(self.rev_deps[target_rel])}"]
        used = len(parts[0])
        for rel in ordered:
            block = f"\n// --- {rel} (AST pruned) ---\n{self._prune(rel)}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts)
