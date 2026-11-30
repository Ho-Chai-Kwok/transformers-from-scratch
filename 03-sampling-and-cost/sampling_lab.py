"""Measure what temperature and top-p actually do, using the mini-GPT from project 02.

For each setting I generate a batch of samples and measure:
- avg log-prob: how likely the model itself thinks the text is (higher = safer, more "on distribution")
- distinct-3: share of unique character 3-grams (higher = more varied)
- real words: share of generated words that appear in the training text (a rough sanity check)

Run: python sampling_lab.py   (needs ../02-mini-gpt/checkpoints/gpt.pt)
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "02-mini-gpt"))

from model import GPT, GPTConfig  # noqa: E402
from sampling import generate  # noqa: E402

CKPT = HERE.parent / "02-mini-gpt" / "checkpoints" / "gpt.pt"
DATA = HERE.parent / "data" / "shakespeare.txt"

SETTINGS = [
    {"name": "greedy", "greedy": True},
    {"name": "temp 0.3", "temperature": 0.3},
    {"name": "temp 0.7", "temperature": 0.7},
    {"name": "temp 1.0", "temperature": 1.0},
    {"name": "temp 1.5", "temperature": 1.5},
    {"name": "temp 1.0 top_p 0.9", "temperature": 1.0, "top_p": 0.9},
    {"name": "temp 1.5 top_p 0.9", "temperature": 1.5, "top_p": 0.9},
]


def distinct_n(text: str, n: int = 3) -> float:
    grams = [text[i : i + n] for i in range(len(text) - n + 1)]
    return len(set(grams)) / max(1, len(grams))


@torch.no_grad()
def avg_logprob(model: GPT, ids: torch.Tensor, prompt_len: int) -> float:
    logits, _ = model(ids[:, :-1])
    logp = F.log_softmax(logits, dim=-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
    return logp[:, prompt_len - 1 :].mean().item()


def main() -> None:
    if not CKPT.exists():
        raise SystemExit("train the model first: cd ../02-mini-gpt && python train.py")
    ckpt = torch.load(CKPT, map_location="cpu")
    model = GPT(GPTConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    chars = ckpt["chars"]
    stoi = {c: i for i, c in enumerate(chars)}
    vocab_words = set(re.findall(r"[a-z]+", DATA.read_text().lower()))

    prompt = "KING HENRY:\n"
    n_samples, length = 8, 100  # prompt + length must fit in the 128-token context
    print(f"{'setting':22s} {'avg logprob':>12s} {'distinct-3':>11s} {'real words':>11s}")
    examples = {}
    for s in SETTINGS:
        g = torch.Generator().manual_seed(0)
        start = torch.tensor([[stoi[c] for c in prompt]] * n_samples)
        out = generate(model, start, length, temperature=s.get("temperature", 1.0),
                       top_p=s.get("top_p"), greedy=s.get("greedy", False), generator=g)
        texts = ["".join(chars[i] for i in row[len(prompt):].tolist()) for row in out]
        words = [w for t in texts for w in re.findall(r"[a-z]+", t.lower())]
        real = sum(w in vocab_words for w in words) / max(1, len(words))
        lp = avg_logprob(model, out, len(prompt))
        div = sum(distinct_n(t) for t in texts) / len(texts)
        print(f"{s['name']:22s} {lp:12.3f} {div:11.3f} {real:11.3f}")
        examples[s["name"]] = texts[0]

    for name in ("greedy", "temp 0.7", "temp 1.5", "temp 1.5 top_p 0.9"):
        print(f"\n--- {name} ---\n{prompt}{examples[name][:200]}")


if __name__ == "__main__":
    main()
