"""Token and cost estimates for LLM API calls.

Two ways to count tokens:
- offline: a rough 4-characters-per-token rule, good enough for budgeting
- exact: the Anthropic token counting endpoint (needs ANTHROPIC_API_KEY, the call itself is free)

Examples:
    python cost.py --file some_doc.txt --output-tokens 800 --requests-per-day 2000
    python cost.py --file some_doc.txt --exact --model claude-sonnet-5-5
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

PRICES = Path(__file__).resolve().parent / "prices.json"


@dataclass
class Estimate:
    model: str
    input_tokens: int
    output_tokens: int
    cost_per_request: float
    fits_in_context: bool
    context_used: float


def load_prices(path: Path = PRICES) -> dict:
    return json.loads(path.read_text())["models"]


def rough_token_count(text: str) -> int:
    """English text averages roughly 4 characters per token for modern tokenizers."""
    return max(1, round(len(text) / 4))


def exact_token_count(text: str, model: str) -> int:
    from anthropic import Anthropic

    client = Anthropic()
    resp = client.messages.count_tokens(model=model, messages=[{"role": "user", "content": text}])
    return resp.input_tokens


def estimate(model: str, input_tokens: int, output_tokens: int, cached_tokens: int = 0,
             prices: dict | None = None) -> Estimate:
    """Cost of one request. cached_tokens is the part of the input served from the prompt cache."""
    prices = prices or load_prices()
    if model not in prices:
        raise KeyError(f"unknown model {model}, add it to prices.json")
    p = prices[model]
    if cached_tokens and p.get("cache_read") is None:
        raise ValueError(f"no cache price listed for {model}")
    fresh = input_tokens - cached_tokens
    cost = (fresh * p["input"] + cached_tokens * (p.get("cache_read") or 0) + output_tokens * p["output"]) / 1e6
    total = input_tokens + output_tokens
    return Estimate(model, input_tokens, output_tokens, cost, total <= p["context_window"],
                    total / p["context_window"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path, required=True)
    ap.add_argument("--output-tokens", type=int, default=500)
    ap.add_argument("--requests-per-day", type=int, default=1000)
    ap.add_argument("--cached-fraction", type=float, default=0.0, help="share of input served from cache")
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--model", default="claude-opus-5-5", help="model used for --exact counting")
    args = ap.parse_args()

    text = args.file.read_text(encoding="utf-8")
    n_in = exact_token_count(text, args.model) if args.exact else rough_token_count(text)
    print(f"{len(text):,} characters -> {n_in:,} input tokens ({'exact' if args.exact else 'rough'})\n")
    print(f"{'model':20s} {'per request':>12s} {'per day':>10s} {'per month':>11s} {'context used':>13s}")
    for model, p in load_prices().items():
        cached = int(n_in * args.cached_fraction) if p.get("cache_read") is not None else 0
        e = estimate(model, n_in, args.output_tokens, cached)
        day = e.cost_per_request * args.requests_per_day
        print(f"{model:20s} ${e.cost_per_request:11.5f} ${day:9.2f} ${day * 30:10.2f} {e.context_used:12.2%}")


if __name__ == "__main__":
    main()
