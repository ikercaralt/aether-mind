"""
AETHER-MIND DOCUMENT LEARNER - By Iker Caralt Amaro
Text and PDF ingestion, deterministic vector indexing and continual training.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


@dataclass
class DocumentChunk:
    doc_id: str
    chunk_id: int
    text: str
    embedding: Optional[np.ndarray] = None


class DocumentParser:
    @classmethod
    def load_text(cls, filepath: str) -> str:
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"File not found: {filepath}")
        if path.suffix.lower() == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError as error:
                raise RuntimeError("PDF support requires the 'pypdf' package") from error
            reader = PdfReader(str(path))
            return "\n".join(page.extract_text() or "" for page in reader.pages)
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return path.read_text(encoding="latin-1")

    @classmethod
    def chunk_document(
        cls,
        text: str,
        doc_name: str,
        chunk_size: int = 160,
        overlap: int = 30,
    ) -> List[DocumentChunk]:
        words = text.split()
        chunks: List[DocumentChunk] = []
        step = max(chunk_size - overlap, 10)
        for index in range(0, len(words), step):
            window = words[index:index + chunk_size]
            if len(window) < 10:
                continue
            chunks.append(
                DocumentChunk(
                    doc_id=doc_name,
                    chunk_id=len(chunks),
                    text=" ".join(window),
                )
            )
        return chunks


class NeuralVectorIndex:
    def __init__(self, embedding_dim: int = 64) -> None:
        self.embedding_dim = embedding_dim
        self.chunks: List[DocumentChunk] = []
        self.vectors: Optional[np.ndarray] = None

    def _embed_text(self, text: str) -> np.ndarray:
        vector = np.zeros(self.embedding_dim, dtype=np.float32)
        for position, word in enumerate(re.findall(r"\w+", text.lower())):
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            dimension = int.from_bytes(digest[:4], "big") % self.embedding_dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[dimension] += sign / math.sqrt(position + 1.0)
        norm = np.linalg.norm(vector)
        return vector / norm if norm > 1e-9 else vector

    def index_chunks(self, chunks: List[DocumentChunk]) -> int:
        for chunk in chunks:
            chunk.embedding = self._embed_text(chunk.text)
            self.chunks.append(chunk)
        self.vectors = np.asarray(
            [chunk.embedding for chunk in self.chunks],
            dtype=np.float32,
        )
        return len(self.chunks)

    def search(
        self,
        query: str,
        top_k: int = 3,
    ) -> List[Tuple[DocumentChunk, float]]:
        if self.vectors is None or not self.chunks:
            return []
        scores = np.dot(self.vectors, self._embed_text(query))
        indices = np.argsort(scores)[::-1][:top_k]
        return [(self.chunks[index], float(scores[index])) for index in indices]


class ContinualDocumentLearner:
    def __init__(self, model: nn.Module, tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=1.2e-3,
            weight_decay=1e-2,
        )
        self.criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_id)

    def learn_document(
        self,
        document_text: str,
        replay_corpus: Optional[List[str]] = None,
        epochs: int = 15,
    ) -> List[float]:
        del replay_corpus
        samples: List[str] = []
        words = document_text.split()
        for index in range(0, len(words), 20):
            sample = " ".join(words[index:index + 25])
            if len(sample) > 15:
                samples.append(sample)
        tensors = []
        for sample in samples:
            ids = self.tokenizer.encode(sample)
            if len(ids) > 2:
                tensors.append(torch.tensor(ids[:64], dtype=torch.long))
        if not tensors:
            return [0.0]

        self.model.train()
        history: List[float] = []
        for epoch in range(epochs):
            sequence = tensors[epoch % len(tensors)]
            inputs = sequence[:-1].unsqueeze(0)
            targets = sequence[1:].unsqueeze(0)
            self.optimizer.zero_grad()
            logits = self.model(inputs)
            loss = self.criterion(
                logits.view(-1, self.model.config.vocab_size),
                targets.view(-1),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            history.append(float(loss.item()))
        return history
