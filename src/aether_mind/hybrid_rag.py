"""
Scientific Hybrid Retrieval:
  - Okapi BM25 (Robertson & Zaragoza, 2009)
  - BLAKE2b Signed Feature Hashing (Weinberger et al., 2009)
  - Reciprocal Rank Fusion — RRF (Cormack et al., 2009)
  - Code-aware snake_case / camelCase tokenization
"""

from __future__ import annotations
import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")
_CAMEL_RE = re.compile(r"([a-z0-9])([A-Z])")


def _tokenize(text: str) -> List[str]:
    out: List[str] = []
    for raw in _WORD_RE.findall(text):
        low = raw.lower()
        out.append(low)
        split = _CAMEL_RE.sub(r"\1 \2", raw).replace("_", " ").lower().split()
        if len(split) > 1:
            out.extend(s for s in split if len(s) > 1)
    return out


def _blake2_embed(text: str, dim: int = 128) -> np.ndarray:
    vec = np.zeros(dim, dtype=np.float32)
    for tok in _tokenize(text):
        digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little", signed=False)
        vec[val % dim] += 1.0 if ((val >> 8) & 1) == 0 else -1.0
    nrm = float(np.linalg.norm(vec))
    return vec / nrm if nrm > 1e-9 else vec


@dataclass
class DocChunk:
    doc_id: str
    chunk_id: int
    text: str


class HybridBM25RAG:
    def __init__(self, k1: float = 1.5, b: float = 0.75, dim: int = 128, rrf_k: int = 60) -> None:
        self.k1 = k1
        self.b = b
        self.dim = dim
        self.rrf_k = rrf_k
        self.chunks: List[DocChunk] = []
        self._tf: List[Counter[str]] = []
        self._df: Counter[str] = Counter()
        self._vecs: List[np.ndarray] = []

    @staticmethod
    def load_text(filepath: str) -> str:
        p = Path(filepath)
        try:
            return p.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            raw = p.read_bytes()
            return "\n".join(s.decode("latin-1", errors="ignore") for s in re.findall(rb"[\x20-\x7E\t\n\r]{4,}", raw))

    def _index_single(self, chunk: DocChunk) -> None:
        tf = Counter(_tokenize(chunk.text))
        self.chunks.append(chunk)
        self._tf.append(tf)
        for t in tf:
            self._df[t] += 1
        self._vecs.append(_blake2_embed(chunk.text, self.dim))

    def add_document(self, doc_id: str, text: str, chunk_words: int = 140, overlap: int = 25) -> int:
        words = text.split()
        step = max(chunk_words - overlap, 10)
        added = 0
        for i in range(0, len(words), step):
            w = words[i: i + chunk_words]
            if len(w) < 4:
                continue
            self._index_single(DocChunk(doc_id=doc_id, chunk_id=len(self.chunks), text=" ".join(w)))
            added += 1
        return added

    def search(self, query: str, top_k: int = 3) -> List[Tuple[DocChunk, float]]:
        n = len(self.chunks)
        if n == 0:
            return []
        q_toks = _tokenize(query)
        avgdl = sum(sum(tf.values()) for tf in self._tf) / float(n)
        q_vec = _blake2_embed(query, self.dim)

        bm25 = np.zeros(n, dtype=np.float32)
        cos = np.zeros(n, dtype=np.float32)
        for i in range(n):
            tf = self._tf[i]
            dl = sum(tf.values())
            s = 0.0
            for qt in q_toks:
                f = tf.get(qt, 0)
                if f > 0:
                    df = self._df[qt]
                    idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
                    s += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / max(avgdl, 1e-6)))
            bm25[i] = s
            cos[i] = float(np.dot(self._vecs[i], q_vec))

        r_bm25 = {int(idx): rank for rank, idx in enumerate(np.argsort(bm25)[::-1], start=1)}
        r_cos = {int(idx): rank for rank, idx in enumerate(np.argsort(cos)[::-1], start=1)}

        fused = np.zeros(n, dtype=np.float32)
        for i in range(n):
            if bm25[i] <= 0.0 and cos[i] <= 0.0:
                continue
            fused[i] = (1.0 / (self.rrf_k + r_bm25[i])) + (1.0 / (self.rrf_k + r_cos[i]))

        order = np.argsort(fused)[::-1][:top_k]
        return [(self.chunks[int(i)], float(fused[int(i)])) for i in order if fused[int(i)] > 0.0]

    def save(self, filepath: str) -> None:
        p = Path(filepath)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=2), encoding="utf-8")

    def load(self, filepath: str) -> None:
        items = json.loads(Path(filepath).read_text(encoding="utf-8"))
        self.chunks.clear(); self._tf.clear(); self._df.clear(); self._vecs.clear()
        for it in items:
            self._index_single(DocChunk(**it))
