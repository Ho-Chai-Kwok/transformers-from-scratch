"""Turning next-token logits into an actual token: temperature, top-k, top-p.

Kept separate from the model so the sampling project can import and test it.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


def filter_logits(logits: torch.Tensor, temperature: float = 1.0, top_k: int | None = None,
                  top_p: float | None = None) -> torch.Tensor:
    """Return logits with temperature applied and unwanted tokens set to -inf.

    temperature: divides the logits. Below 1 sharpens the distribution, above 1 flattens it.
    top_k: keep only the k most likely tokens.
    top_p: keep the smallest set of tokens whose probabilities add up to at least p (nucleus sampling).
    """
    if temperature <= 0:
        raise ValueError("use greedy decoding instead of temperature 0")
    logits = logits / temperature

    if top_k is not None:
        k = min(top_k, logits.size(-1))
        kth_value = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        cumulative = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        # drop a token if the tokens before it already reach top_p; always keep the first one
        drop = cumulative - F.softmax(sorted_logits, dim=-1) >= top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    return logits


@torch.no_grad()
def generate(model, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
             top_k: int | None = None, top_p: float | None = None, greedy: bool = False,
             generator: torch.Generator | None = None) -> torch.Tensor:
    """Autoregressive generation: predict one token, append it, repeat."""
    model.eval()
    for _ in range(max_new_tokens):
        logits = model.next_token_logits(idx)
        if greedy:
            nxt = logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(filter_logits(logits, temperature, top_k, top_p), dim=-1)
            nxt = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat([idx, nxt], dim=1)
    return idx
