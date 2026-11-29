# BPE tokenizer from scratch

Level: beginner

LLMs don't see characters or words, they see tokens, and a lot of their odd behaviour (bad at counting letters, weird with numbers, more expensive in some languages) comes straight from the tokenizer. So the first thing I built in this section was a byte-level BPE tokenizer, the same family GPT models use.

## How it works

1. Start with the 256 possible byte values as the vocabulary. Any text in any language can be written with them, so nothing is ever "unknown".
2. Split the text into rough word chunks (a word with its leading space, a number, a run of punctuation). Merges never cross these boundaries.
3. Count every adjacent pair of tokens, merge the most common pair into a new token, repeat until the vocabulary is the size you asked for.
4. To encode new text, apply the learned merges in the order they were learned.

All of it is in `bpe.py`, about 100 lines.

## Run it

```bash
pip install -r ../requirements.txt
python demo.py   # downloads Tiny Shakespeare (about 1MB) on first run
pytest
```

## What I got

Trained on the first 1,000,000 characters of Shakespeare, tested on the remaining 115,394:

| vocab size | tokens for held-out text | bytes per token | training time |
|---|---|---|---|
| 256 (bytes only) | 115,394 | 1.00 | 0.1s |
| 512 | 60,657 | 1.90 | 3.9s |
| 1024 | 50,454 | 2.29 | 10.4s |
| 2048 | 44,461 | 2.60 | 22.3s |

The first 256 merges halve the sequence length. After that the returns drop off quickly. Real models use vocabularies of 50k to 200k and get about 4 characters per token on English, but they are trained on far more varied text.

How the 1024 vocab splits a few strings:

```
'To be, or not to be'            -> ['To', ' be', ',', ' or', ' not', ' to', ' be']
' thou art'                      -> [' thou', ' art']
' antidisestablishmentarianism'  -> [' an', 't', 'id', 'is', 'est', 'ab', 'l', 'ish', 'ment', 'ar', 'i', 'an', 'is', 'm']
' 2024-11-25'                    -> [' ', '2', '0', '2', '4', '-', '1', '1', '-', '2', '5']
' Hello, world!'                 -> [' H', 'ell', 'o', ',', ' world', '!']
```

## Things I learned

- Common words become single tokens, rare words get chopped into pieces. "thou" is one token because Shakespeare says it constantly.
- The date became one token per digit, because there are almost no numbers in Shakespeare. A tokenizer is only as good as the text it was trained on, and this is a big reason models struggle with arithmetic.
- The leading space is part of the token (`' be'` and `'be'` are different tokens). That's why prompts that end in a trailing space can behave strangely.
- Tokens are what you pay for with an API. Text that tokenizes badly, like code with odd formatting or languages the tokenizer saw less of, costs more for the same content.
