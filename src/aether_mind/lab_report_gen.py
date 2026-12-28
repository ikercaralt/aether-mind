"""Generates compilable IEEE/Industrial LaTeX lab reports (.tex) ready for Overleaf."""

from __future__ import annotations
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from .paths import export_dir


def _tex_escape(s: str) -> str:
    return s.replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def generate_latex_report(
    title: str,
    author: str,
    sections: List[Tuple[str, str]],
    equations: List[str],
    metrics_table: Dict[str, str],
    out_path: Optional[str] = None,
) -> Path:
    lines = [
        "\\documentclass[11pt,a4paper]{article}",
        "\\usepackage[utf8]{inputenc}",
        "\\usepackage[spanish]{babel}",
        "\\usepackage{amsmath,booktabs,geometry,hyperref}",
        "\\geometry{margin=2.2cm}",
        f"\\title{{{_tex_escape(title)}}}",
        f"\\author{{{_tex_escape(author)}}}",
        "\\date{\\today}",
        "\\begin{document}",
        "\\maketitle",
    ]
    for heading, body in sections:
        lines += [f"\\section{{{_tex_escape(heading)}}}", _tex_escape(body), ""]
    if equations:
        lines.append("\\section{Ecuaciones del Modelo}")
        for eq in equations:
            lines += ["\\begin{equation}", eq, "\\end{equation}"]
    if metrics_table:
        lines += ["\\section{Resultados Verificados}", "\\begin{tabular}{ll}", "\\toprule", "Parametro & Valor \\\\", "\\midrule"]
        for k, v in metrics_table.items():
            lines.append(f"{_tex_escape(k)} & {_tex_escape(v)} \\\\")
        lines += ["\\bottomrule", "\\end{tabular}"]
    lines.append("\\end{document}")
    dest = Path(out_path) if out_path else (export_dir() / "reports" / "aether_lab_report.tex")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return dest
