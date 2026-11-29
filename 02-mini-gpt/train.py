"""Pretrain a small character-level GPT on Shakespeare.

"Pretraining" here means exactly what it means for real LLMs, just much smaller:
predict the next token on a big pile of text, nothing else.

Run: python train.py            (about 10 minutes on an M1/M2 laptop)
     python train.py --steps 300 (quick check)
"""
from __future__ import annotations

import argparse
import json
import math
import time
import urllib.request
from pathlib import Path

import torch

from model import GPT, GPTConfig
from sampling import generate

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "shakespeare.txt"
URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
CKPT = Path(__file__).resolve().parent / "checkpoints" / "gpt.pt"


class CharTokenizer:
    """One token per character. Simple, and the vocab is only about 65 symbols."""

    def __init__(self, text: str) -> None:
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[i] for i in ids)


def load_text() -> str:
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, DATA)
    return DATA.read_text(encoding="utf-8")


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_batch(data: torch.Tensor, block: int, batch: int, device: str):
    ix = torch.randint(len(data) - block - 1, (batch,))
    x = torch.stack([data[i : i + block] for i in ix])
    y = torch.stack([data[i + 1 : i + block + 1] for i in ix])  # same text shifted by one
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, splits: dict, cfg: GPTConfig, device: str, iters: int = 50) -> dict:
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, cfg.block_size, 32, device))[1].item() for _ in range(iters)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    torch.manual_seed(1337)
    device = pick_device()
    text = load_text()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    split = int(0.9 * len(data))
    splits = {"train": data[:split], "val": data[split:]}

    cfg = GPTConfig(vocab_size=len(tok.chars))
    model = GPT(cfg).to(device)
    print(f"device {device}, {model.num_params() / 1e6:.2f}M parameters, vocab {cfg.vocab_size}")
    print(f"a random model should have loss about ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.2f}\n")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    warmup = 100

    def lr_at(step: int) -> float:
        # linear warmup, then cosine decay to 10% of the peak
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    log = []
    start = time.perf_counter()
    for step in range(args.steps + 1):
        if step % 250 == 0 or step == args.steps:
            losses = estimate_loss(model, splits, cfg, device)
            log.append({"step": step, **losses})
            print(f"step {step:5d}  train {losses['train']:.3f}  val {losses['val']:.3f}  "
                  f"({time.perf_counter() - start:.0f}s)")
        if step == args.steps:
            break
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        _, loss = model(*get_batch(splits["train"], cfg.block_size, args.batch, device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    CKPT.parent.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "config": cfg.__dict__, "chars": tok.chars}, CKPT)
    (CKPT.parent / "loss_log.json").write_text(json.dumps(log, indent=2))

    prompt = torch.tensor([tok.encode("ROMEO:\n")], device=device)
    sample = generate(model, prompt, 300, temperature=0.8, top_k=40)
    print("\n--- sample (temperature 0.8, top_k 40) ---")
    print(tok.decode(sample[0].tolist()))


if __name__ == "__main__":
    main()
