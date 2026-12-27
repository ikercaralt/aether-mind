"""Page-aware document & PDF extractor: pymupdf -> pypdf -> stdlib zlib FlateDecode."""

from __future__ import annotations
import re
import zlib
from pathlib import Path
from typing import List, Tuple


def _extract_pdf_stdlib(raw: bytes) -> List[Tuple[int, str]]:
    pages: List[Tuple[int, str]] = []
    streams = re.findall(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.DOTALL)
    for idx, blob in enumerate(streams, start=1):
        try:
            data = zlib.decompress(blob)
        except zlib.error:
            data = blob
        # Extrae literales de texto PDF: (texto) Tj
        chunks = re.findall(rb"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", data)
        if not chunks:
            chunks = re.findall(rb"\(([^()\\]{3,})\)", data)
        text = " ".join(
            c.replace(rb"\(", b"(").replace(rb"\)", b")").decode("latin-1", errors="ignore")
            for c in chunks
        ).strip()
        if len(text) >= 15:
            pages.append((len(pages) + 1, re.sub(r"\s+", " ", text)))
    if not pages:
        ascii_txt = "\n".join(s.decode("latin-1", errors="ignore") for s in re.findall(rb"[\x20-\x7E\t\n]{6,}", raw))
        return [(1, ascii_txt)] if ascii_txt.strip() else []
    return pages


def load_document_pages(filepath: str) -> List[Tuple[int, str]]:
    p = Path(filepath)
    if p.suffix.lower() == ".pdf":
        try:
            import fitz  # pymupdf
            doc = fitz.open(str(p))
            return [(i + 1, page.get_text("text")) for i, page in enumerate(doc) if page.get_text("text").strip()]
        except Exception:
            pass
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            return [(i + 1, (pg.extract_text() or "")) for i, pg in enumerate(reader.pages) if (pg.extract_text() or "").strip()]
        except Exception:
            pass
        return _extract_pdf_stdlib(p.read_bytes())

    try:
        return [(1, p.read_text(encoding="utf-8"))]
    except UnicodeDecodeError:
        return [(1, p.read_text(encoding="latin-1", errors="ignore"))]
