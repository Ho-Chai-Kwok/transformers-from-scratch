# Sampling settings and token costs

Level: intermediate

Two practical questions that come up every time you use an LLM API: what do temperature and top-p actually change, and what will this cost me? This project answers the first with the mini GPT from project 02, and the second with a small cost calculator.

## Part 1: sampling lab

`sampling_lab.py` loads the trained mini GPT and generates 8 samples for each setting from the prompt `KING HENRY:`. For each it measures:

- **avg log-prob**: how likely the model itself finds the text. Higher means safer and more predictable.
- **distinct-3**: the share of unique 3-character sequences. Higher means more varied.
- **real words**: the share of generated words that actually appear in Shakespeare. A rough measure of whether it has gone off the rails.

| setting | avg log-prob | distinct-3 | real words |
|---|---|---|---|
| greedy | -0.888 | 0.449 | 1.000 |
| temperature 0.3 | -0.939 | 0.760 | 0.966 |
| temperature 0.7 | -1.176 | 0.911 | 0.926 |
| temperature 1.0 | -1.375 | 0.939 | 0.876 |
| temperature 1.5 | -2.267 | 0.969 | 0.548 |
| temperature 1.0, top-p 0.9 | -1.184 | 0.901 | 0.934 |
| temperature 1.5, top-p 0.9 | -1.780 | 0.968 | 0.697 |

What the samples look like:

```
greedy:      Why, then the shall the shall be the stands,
             And the stand the stand of the stand the stand

temp 0.7:    The for made of her is not let their firm; whose?

temp 1.5:    they'gMy them kindoy'd, and nele'titions to-doscle,
             Sarliks watly I hady my gareche, again;

temp 1.5,    They'll be so know!
top-p 0.9:   'Tis I let I'll sens to-dosce, at though
```

What I take from it:

- Greedy decoding gives only real words, and it gets stuck in a loop. Always picking the single most likely token is a known cause of repetition.
- Temperature trades correctness for variety, and it isn't linear. 0.3 to 1.0 costs a little quality. 1.5 breaks it: only about half the words are real.
- Top-p is the safety net. At temperature 1.0 it kept almost all the variety and pushed real words from 0.876 to 0.934, because it cuts off the long tail of unlikely tokens where the nonsense comes from.
- With big hosted models the same ideas apply, but some newer APIs no longer let you set temperature and top-p at all, and leave decoding to the provider.

## Part 2: cost calculator

`cost.py` estimates the cost of a request from a text file, using prices in `prices.json` (update these, they change). It counts tokens with a rough 4-characters-per-token rule, or exactly with Anthropic's token counting endpoint if you pass `--exact` and have an API key set.

```bash
python cost.py --file ../01-bpe-tokenizer/bpe.py --output-tokens 800 --requests-per-day 2000 --cached-fraction 0.8
```

```
3,603 characters -> 901 input tokens (rough)

model                 per request    per day   per month  context used
claude-opus-5-5      $    0.01687 $    33.74 $   1012.08        0.17%
claude-sonnet-5-5    $    0.00843 $    16.87 $    506.04        0.17%
claude-haiku-5-5     $    0.00049 $     0.98 $     29.41        0.17%
```

The thing that stood out: with 900 input tokens and 800 output tokens, output is about 95% of the Opus bill in this run (80% of the input is cached), and still over 80% without any caching, because output tokens cost five times more. Asking for shorter answers often saves more money than trimming the prompt. Prompt caching makes repeated input much cheaper, which matters once you send the same long system prompt or document every time.

## Run it

```bash
cd ../02-mini-gpt && python train.py && cd ../03-sampling-and-cost
python sampling_lab.py
python cost.py --file some_file.txt
pytest
```
