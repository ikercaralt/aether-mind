"""
AETHER-MIND RLVR — By Iker Caralt Amaro
Module: Syntax-Tree Context Pruner (Tree-sitter when installed + deterministic AST fallback)
Extracts only function signatures, structs, and class declarations (>80% token reduction).
"""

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


class ASTContextPruner:
    """Reduce el contexto de proyectos reales C/C++/Python preservando firmas exactas."""

    def __init__(self) -> None:
        self._has_ts_cpp = False
        self._has_ts_py = False
        try:
            import tree_sitter  # noqa: F401
            import tree_sitter_cpp  # noqa: F401
            self._has_ts_cpp = True
        except Exception:
            self._has_ts_cpp = False
        try:
            import tree_sitter  # noqa: F401
            import tree_sitter_python  # noqa: F401
            self._has_ts_py = True
        except Exception:
            self._has_ts_py = False

    @staticmethod
    def _strip_cpp_comments(code: str) -> str:
        code = re.sub(r"/\*.*?\*/", "", code, flags=re.DOTALL)
        code = re.sub(r"//.*?$", "", code, flags=re.MULTILINE)
        return code

    def prune_python(self, code: str) -> PruneReport:
        tree = ast.parse(code)
        lines: List[str] = []

        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                lines.append(ast.unparse(node))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
                args = ast.unparse(node.args)
                ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
                lines.append(f"{prefix} {node.name}({args}){ret}: ...")
            elif isinstance(node, ast.ClassDef):
                bases = ", ".join(ast.unparse(b) for b in node.bases)
                hdr = f"class {node.name}({bases}):" if bases else f"class {node.name}:"
                lines.append(hdr)
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        prefix = "async def" if isinstance(item, ast.AsyncFunctionDef) else "def"
                        args = ast.unparse(item.args)
                        ret = f" -> {ast.unparse(item.returns)}" if item.returns else ""
                        lines.append(f"    {prefix} {item.name}({args}){ret}: ...")
                    elif isinstance(item, ast.AnnAssign):
                        lines.append(f"    {ast.unparse(item)}")

        skeleton = "\n".join(lines)
        orig_len = max(len(code), 1)
        red = (1.0 - (len(skeleton) / orig_len)) * 100.0
        return PruneReport("python", "stdlib-ast", len(code), len(skeleton), round(red, 2), skeleton)

    def _prune_cpp_treesitter(self, code: str) -> str:
        from tree_sitter import Language, Parser
        import tree_sitter_cpp as tscpp

        parser = Parser(Language(tscpp.language()))
        raw = code.encode("utf-8")
        tree = parser.parse(raw)
        out: List[str] = []

        def visit(node, indent: int = 0) -> None:
            pad = "  " * indent
            if node.type == "preproc_include":
                out.append(raw[node.start_byte:node.end_byte].decode("utf-8").strip())
            elif node.type in ("struct_specifier", "class_specifier"):
                header_parts = []
                body = None
                for ch in node.children:
                    if ch.type == "field_declaration_list":
                        body = ch
                    else:
                        header_parts.append(raw[ch.start_byte:ch.end_byte].decode("utf-8"))
                out.append(pad + " ".join(header_parts) + " {")
                if body is not None:
                    for ch in body.children:
                        visit(ch, indent + 1)
                out.append(pad + "};")
            elif node.type == "function_definition":
                parts = []
                for ch in node.children:
                    if ch.type == "compound_statement":
                        break
                    parts.append(raw[ch.start_byte:ch.end_byte].decode("utf-8"))
                out.append(pad + " ".join(parts).strip() + ";")
            elif node.type == "field_declaration":
                out.append(pad + raw[node.start_byte:node.end_byte].decode("utf-8").strip())
            elif node.type == "declaration":
                txt = raw[node.start_byte:node.end_byte].decode("utf-8").strip()
                if "(" in txt and ")" in txt:
                    out.append(pad + txt)
            else:
                for ch in node.children:
                    visit(ch, indent)

        visit(tree.root_node)
        return "\n".join(out)

    def _prune_cpp_brace_parser(self, code: str) -> str:
        clean = self._strip_cpp_comments(code)
        out: List[str] = []
        depth = 0
        type_depth_stack: List[int] = []
        buf: List[str] = []

        for ch in clean:
            if ch == "{":
                header = "".join(buf).strip()
                buf = []
                is_type = bool(re.search(r"\b(struct|class|namespace)\b", header))
                if is_type and (depth == 0 or (type_depth_stack and depth == type_depth_stack[-1])):
                    out.append("  " * len(type_depth_stack) + re.sub(r"\s+", " ", header) + " {")
                    depth += 1
                    type_depth_stack.append(depth)
                else:
                    if header and (depth == 0 or (type_depth_stack and depth == type_depth_stack[-1])):
                        out.append("  " * len(type_depth_stack) + re.sub(r"\s+", " ", header) + ";")
                    depth += 1
            elif ch == "}":
                buf = []
                if type_depth_stack and depth == type_depth_stack[-1]:
                    type_depth_stack.pop()
                    out.append("  " * len(type_depth_stack) + "};")
                depth = max(0, depth - 1)
            elif ch == ";":
                stmt = "".join(buf).strip()
                buf = []
                if not stmt:
                    continue
                if stmt.startswith("#include"):
                    out.append(stmt)
                elif depth == 0 or (type_depth_stack and depth == type_depth_stack[-1]):
                    out.append("  " * len(type_depth_stack) + re.sub(r"\s+", " ", stmt) + ";")
            elif ch == "\n":
                cur = "".join(buf).strip()
                if cur.startswith("#include"):
                    out.append(cur)
                    buf = []
                else:
                    buf.append(" ")
            else:
                buf.append(ch)

        return "\n".join(out)

    def prune_cpp(self, code: str) -> PruneReport:
        if self._has_ts_cpp:
            try:
                skeleton = self._prune_cpp_treesitter(code)
                backend = "tree-sitter-cpp"
            except Exception:
                skeleton = self._prune_cpp_brace_parser(code)
                backend = "deterministic-cpp-lexer"
        else:
            skeleton = self._prune_cpp_brace_parser(code)
            backend = "deterministic-cpp-lexer"

        orig_len = max(len(code), 1)
        red = (1.0 - (len(skeleton) / orig_len)) * 100.0
        return PruneReport("cpp", backend, len(code), len(skeleton), round(red, 2), skeleton)
