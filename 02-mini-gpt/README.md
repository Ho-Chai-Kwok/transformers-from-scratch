# Mini GPT

Level: intermediate

A decoder-only transformer written out by hand in PyTorch and trained on Shakespeare. It is tiny (0.82M parameters, a 128-token context window), but structurally it's the same thing as a GPT model: token and position embeddings, a stack of blocks with causal multi-head self-attention and an MLP, and a head that predicts the next token.

## What is in here

- `model.py` - the transformer. Attention is written out step by step instead of calling `nn.MultiheadAttention`: project to queries, keys and values, split into heads, scaled dot product, causal mask, softmax, mix the values, merge the heads.
- `sampling.py` - generation one token at a time, with temperature, top-k and top-p.
- `train.py` - next-token prediction on Tiny Shakespeare with AdamW, warmup plus cosine decay and gradient clipping. Saves a checkpoint that the next project uses.
- `test_model.py` - tests that matter: changing future tokens doesn't change earlier outputs (the mask works), attention rows sum to one, the context window is enforced, and top-k and top-p keep the right tokens.

## Run it

```bash
pip install -r ../requirements.txt
python train.py               # 3000 steps, about 2 minutes on an M-series Mac, longer on CPU
python train.py --steps 300   # quick check
pytest
```

## Results

Character-level, so the vocabulary is just the 65 characters in the text. A model that knows nothing should score `ln(65) = 4.17`.

| step | train loss | val loss |
|---|---|---|
| 0 | 4.229 | 4.226 |
| 500 | 2.106 | 2.157 |
| 1000 | 1.758 | 1.887 |
| 2000 | 1.502 | 1.677 |
| 3000 | 1.431 | 1.623 |

A sample after training (temperature 0.8, top-k 40), prompted with `ROMEO:`:

```
ROMEO:

And not of my be wefe?

Clown:
Which he another hour proclet to tears of the dank
Than carish'd have with our affect needs your day.
```

It has learned the format of a play, speaker names in capitals, line lengths and lots of real words, and nothing about meaning. That's what 0.82M parameters and two minutes buys you.

## Things I learned

- **Generation is a loop.** The model only ever predicts one next token. Generating text means predicting, appending, and running the whole thing again. That's why output tokens are slower and more expensive than input tokens with real APIs.
- **The context window is a hard limit.** Positions only go up to `block_size`. Anything older gets cut off before the model sees it.
- **Initialisation matters.** My first run started at a loss of 84 instead of 4.2. PyTorch embeddings default to `N(0, 1)`, and because I tie the embedding and output weights, the first logits were huge. Switching to GPT-2's `std = 0.02` fixed it immediately.
- **Pretraining is just this, scaled up.** Predict the next token on an enormous amount of text. Everything that makes a chat model useful (following instructions, refusing harmful requests, being helpful) comes from later stages. Some notes on those are in [NOTES.md](../NOTES.md).
