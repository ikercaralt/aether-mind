"""
AETHER-MIND AI ENGINE — By Iker Caralt Amaro
Module: Custom Deterministic Byte-Pair Encoding (BPE) Subword Tokenizer
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple


class BPETokenizer:
    """Tokenizador BPE nativo escrito en Python puro para código y comandos 3D."""

    PAD_TOKEN = "<PAD>"
    BOS_TOKEN = "<BOS>"
    EOS_TOKEN = "<EOS>"
    UNK_TOKEN = "<UNK>"
    SPECIAL_TOKENS = [PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN]

    def __init__(self) -> None:
        self.vocab: Dict[str, int] = {}
        self.inverse_vocab: Dict[int, str] = {}
        self.merges: List[Tuple[str, str]] = []
        self._init_special_tokens()

    def _init_special_tokens(self) -> None:
        self.vocab = {tok: idx for idx, tok in enumerate(self.SPECIAL_TOKENS)}
        self.inverse_vocab = {idx: tok for tok, idx in self.vocab.items()}

    @property
    def pad_id(self) -> int:
        return self.vocab[self.PAD_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.vocab[self.BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.vocab[self.EOS_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.vocab[self.UNK_TOKEN]

    def vocab_size(self) -> int:
        return len(self.vocab)

    @staticmethod
    def _tokenize_words(text: str) -> List[str]:
        pattern = re.compile(r"""[A-Za-z0-9_]+|[^\w\s]|\s+""")
        return pattern.findall(text)

    def train(self, texts: List[str], target_vocab_size: int = 512) -> None:
        self._init_special_tokens()
        self.merges = []

        char_set: Set[str] = set()
        for text in texts:
            char_set.update(text)

        for char in sorted(char_set):
            if char not in self.vocab:
                idx = len(self.vocab)
                self.vocab[char] = idx
                self.inverse_vocab[idx] = char

        word_freqs: Dict[Tuple[str, ...], int] = {}
        for text in texts:
            for word in self._tokenize_words(text):
                symbols = tuple(word)
                word_freqs[symbols] = word_freqs.get(symbols, 0) + 1

        while len(self.vocab) < target_vocab_size:
            pair_counts: Dict[Tuple[str, str], int] = {}
            for symbols, freq in word_freqs.items():
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i + 1])
                    pair_counts[pair] = pair_counts.get(pair, 0) + freq

            if not pair_counts:
                break

            best_pair = max(pair_counts, key=pair_counts.get)
            if pair_counts[best_pair] < 2 and len(self.vocab) >= 128:
                break

            merged_token = best_pair[0] + best_pair[1]
            self.merges.append(best_pair)
            new_id = len(self.vocab)
            self.vocab[merged_token] = new_id
            self.inverse_vocab[new_id] = merged_token

            new_word_freqs: Dict[Tuple[str, ...], int] = {}
            for symbols, freq in word_freqs.items():
                new_symbols: List[str] = []
                i = 0
                while i < len(symbols):
                    if i + 1 < len(symbols) and (symbols[i], symbols[i + 1]) == best_pair:
                        new_symbols.append(merged_token)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                new_word_freqs[tuple(new_symbols)] = freq
            word_freqs = new_word_freqs

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True) -> List[int]:
        token_ids: List[int] = []
        if add_bos:
            token_ids.append(self.bos_id)

        for word in self._tokenize_words(text):
            symbols = list(word)
            for pair in self.merges:
                merged = pair[0] + pair[1]
                i = 0
                new_symbols: List[str] = []
                while i < len(symbols):
                    if i + 1 < len(symbols) and symbols[i:i + 2] == [pair[0], pair[1]]:
                        new_symbols.append(merged)
                        i += 2
                    else:
                        new_symbols.append(symbols[i])
                        i += 1
                symbols = new_symbols

            token_ids.extend(self.vocab.get(symbol, self.unk_id) for symbol in symbols)

        if add_eos:
            token_ids.append(self.eos_id)
        return token_ids

    def decode(self, token_ids: List[int], skip_special_tokens: bool = True) -> str:
        pieces: List[str] = []
        for token_id in token_ids:
            token = self.inverse_vocab.get(token_id, self.UNK_TOKEN)
            if skip_special_tokens and token in self.SPECIAL_TOKENS:
                continue
            pieces.append(token)
        return "".join(pieces)

    def save(self, filepath: str) -> None:
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "vocab": self.vocab,
            "merges": [list(pair) for pair in self.merges],
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(data, file, indent=2, ensure_ascii=False)

    def load(self, filepath: str) -> None:
        with open(filepath, "r", encoding="utf-8") as file:
            data = json.load(file)
        self.vocab = {token: int(token_id) for token, token_id in data["vocab"].items()}
        self.inverse_vocab = {int(token_id): token for token, token_id in self.vocab.items()}
        self.merges = [tuple(pair) for pair in data["merges"]]
