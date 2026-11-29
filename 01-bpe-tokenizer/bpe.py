"""Byte-level byte pair encoding (BPE), the tokenizer family GPT models use.

Start from raw UTF-8 bytes (256 base tokens, so any text can be encoded),
then repeatedly merge the most frequent adjacent pair into a new token.
Text is first split into rough word chunks so merges never cross a space
boundary, which is what GPT-2 does too.
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

# words with an optional leading space, numbers, punctuation runs, whitespace
SPLIT_PATTERN = re.compile(r" ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+")


def pair_counts(chunks: list[list[int]], weights: list[int]) -> Counter:
    counts: Counter = Counter()
    for ids, w in zip(chunks, weights):
        for pair in zip(ids, ids[1:]):
            counts[pair] += w
    return counts


def merge(ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def train(self, text: str, vocab_size: int, verbose: bool = False) -> "BPETokenizer":
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256 (the byte alphabet)")
        # train on unique chunks with counts; much faster than the raw text
        chunk_counts = Counter(SPLIT_PATTERN.findall(text))
        chunks = [list(c.encode("utf-8")) for c in chunk_counts]
        weights = list(chunk_counts.values())

        for new_id in range(256, vocab_size):
            counts = pair_counts(chunks, weights)
            if not counts:
                break
            pair = max(counts, key=counts.get)
            chunks = [merge(c, pair, new_id) for c in chunks]
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            if verbose and (new_id - 256) % 100 == 0:
                print(f"merge {new_id - 256:4d}: {self.vocab[new_id]!r} (seen {counts[pair]} times)")
        return self

    def _encode_chunk(self, chunk: str) -> list[int]:
        ids = list(chunk.encode("utf-8"))
        while len(ids) >= 2:
            # apply the earliest learned merge first, same order as training
            pairs = set(zip(ids, ids[1:]))
            pair = min(pairs, key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str) -> list[int]:
        return [i for chunk in SPLIT_PATTERN.findall(text) for i in self._encode_chunk(chunk)]

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")

    def tokens(self, text: str) -> list[str]:
        return [self.vocab[i].decode("utf-8", errors="replace") for i in self.encode(text)]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"merges": [[a, b, c] for (a, b), c in self.merges.items()]}))

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        tok = cls()
        for a, b, c in json.loads(path.read_text())["merges"]:
            tok.merges[(a, b)] = c
            tok.vocab[c] = tok.vocab[a] + tok.vocab[b]
        return tok
