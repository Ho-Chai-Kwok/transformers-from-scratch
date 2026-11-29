"""Train a BPE tokenizer on Shakespeare and look at what it learned.

Run: python demo.py
"""
from __future__ import annotations

import time
import urllib.request
from pathlib import Path

from bpe import BPETokenizer

DATA = Path(__file__).resolve().parent.parent / "data" / "shakespeare.txt"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def load_text() -> str:
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, DATA)
    return DATA.read_text(encoding="utf-8")


def main() -> None:
    text = load_text()
    train_text, held_out = text[:1_000_000], text[1_000_000:]

    for size in (256, 512, 1024, 2048):
        start = time.perf_counter()
        tok = BPETokenizer().train(train_text, vocab_size=size)
        ids = tok.encode(held_out)
        assert tok.decode(ids) == held_out
        ratio = len(held_out.encode("utf-8")) / len(ids)
        print(f"vocab {size:5d}: {len(ids):6d} tokens for held-out text, {ratio:.2f} bytes per token "
              f"(trained in {time.perf_counter() - start:.1f}s)")
        if size == 1024:
            tok.save(DATA.parent / "bpe_1024.json")
            keep = tok

    print("\nhow the 1024 vocab splits a few strings:")
    for s in ["To be, or not to be", " thou art", " antidisestablishmentarianism", " 2024-11-25", " Hello, world!"]:
        print(f"  {s!r:40s} -> {keep.tokens(s)}")


if __name__ == "__main__":
    main()
