# Transformers from scratch

Three projects on how language models actually work, from turning text into tokens to generating it again. They get harder as they go.

| # | project | level | what it covers |
|---|---|---|---|
| 01 | [BPE tokenizer](01-bpe-tokenizer) | beginner | byte pair encoding, vocab size vs compression, why numbers and rare words tokenize badly |
| 02 | [Mini GPT](02-mini-gpt) | intermediate | embeddings, causal multi-head self-attention, transformer blocks, pretraining, token-by-token generation |
| 03 | [Sampling and cost](03-sampling-and-cost) | intermediate | temperature, top-k, top-p, context windows, token counting and API costs |

Plus [NOTES.md](NOTES.md) on pretraining, fine-tuning and RLHF at a concept level.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Projects 01 and 02 download Tiny Shakespeare (public domain, about 1MB) into `data/` on first run. Everything trains on a laptop. Project 03 needs the checkpoint from 02.

## The short version of what I learned

1. Tokenizers explain a lot of weird LLM behaviour. My tokenizer split a date into one token per digit because it had barely seen numbers.
2. A GPT is surprisingly little code. The attention part is about 20 lines. The hard part is scale, data and training stability.
3. Temperature is a trade between variety and nonsense. Greedy decoding loops, high temperature babbles, and top-p is a good guard rail.

Part of my [AI engineering roadmap](https://github.com/Ho-Chai-Kwok/ai-engineering-roadmap).
