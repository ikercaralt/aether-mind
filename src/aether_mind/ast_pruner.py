"""Extracts function signatures, structs and classes from C/C++ and Python (>80% token reduction)."""

from __future__ import annotations
import ast
import re
from dataclasses import dataclass
from typing import List


@dataclass
class PruneReport:
    language: str
    backend: str
    original_chars: int
    pruned_chars: int
    reduction_pct: float
    skeleton: str


class ASTPruner:
    def prune_python(self, code: str) -> PruneReport:
        tree = ast.parse(code)
        lines: List[str] = []
        for n in tree.body:
            if isinstance(n, (ast.Import, ast.ImportFrom)):
                lines.append(ast.unparse(n))
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                p = "async def" if isinstance(n, ast.AsyncFunctionDef) else "def"
                r = f" -> {ast.unparse(n.returns)}" if n.returns else ""
                lines.append(f"{p} {n.name}({ast.unparse(n.args)}){r}: ...")
            elif isinstance(n, ast.ClassDef):
                bs = ", ".join(ast.unparse(b) for b in n.bases)
                lines.append(f"class {n.name}({bs}):" if bs else f"class {n.name}:")
                for m in n.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        p = "async def" if isinstance(m, ast.AsyncFunctionDef) else "def"
                        r = f" -> {ast.unparse(m.returns)}" if m.returns else ""
                        lines.append(f"    {p} {m.name}({ast.unparse(m.args)}){r}: ...")
        skel = "\n".join(lines)
        return PruneReport("python", "stdlib-ast", len(code), len(skel), round((1.0 - len(skel) / max(len(code), 1)) * 100.0, 2), skel)

    def prune_cpp(self, code: str) -> PruneReport:
        clean = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        clean = re.sub(r"//.*?$", "", clean, flags=re.MULTILINE)
        out: List[str] = []
        depth = 0
        type_stack: List[int] = []
        buf: List[str] = []
        for ch in clean:
            if ch == "{":
                hdr = re.sub(r"\s+", " ", "".join(buf).strip())
                buf = []
                if re.search(r"\b(struct|class|namespace)\b", hdr) and (depth == 0 or (type_stack and depth == type_stack[-1])):
                    out.append("  " * len(type_stack) + hdr + " {")
                    depth += 1
                    type_stack.append(depth)
                else:
                    if hdr and (depth == 0 or (type_stack and depth == type_stack[-1])):
                        out.append("  " * len(type_stack) + hdr + ";")
                    depth += 1
            elif ch == "}":
                buf = []
                if type_stack and depth == type_stack[-1]:
                    type_stack.pop()
                    out.append("  " * len(type_stack) + "};")
                depth = max(0, depth - 1)
            elif ch == ";":
                stmt = re.sub(r"\s+", " ", "".join(buf).strip())
                buf = []
                if stmt and (depth == 0 or (type_stack and depth == type_stack[-1])):
                    out.append("  " * len(type_stack) + stmt + ";")
            elif ch == "\n":
                cur = "".join(buf).strip()
                if cur.startswith("#include"):
                    out.append(cur)
                    buf = []
                else:
                    buf.append(" ")
            else:
                buf.append(ch)
        skel = "\n".join(out)
        return PruneReport("cpp", "cpp-signature-lexer", len(code), len(skel), round((1.0 - len(skel) / max(len(code), 1)) * 100.0, 2), skel)
