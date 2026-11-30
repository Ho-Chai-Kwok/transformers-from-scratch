# From a next-token predictor to a chat model

My notes on the stages after pretraining. I haven't trained these stages myself at real scale (that comes later in the fine-tuning repo with LoRA), so this is the concept-level picture.

## 1. Pretraining

What the mini GPT in this repo does, at a vastly bigger scale: predict the next token over trillions of tokens of text and code. The result knows a huge amount about language and the world, but it is a document completer. Ask it a question and it might continue with three more questions, because that's what text on the internet often looks like.

## 2. Supervised fine-tuning (SFT)

Keep training the same model, now on a much smaller set of example conversations written or curated by people: an instruction, then a good response. The objective doesn't change, it is still next-token prediction, but now the "documents" are dialogues. The model learns the format and the habit of answering.

## 3. Learning from preferences (RLHF and friends)

It's easier for people to say which of two answers is better than to write a perfect one. So:

1. Sample several answers to the same prompt.
2. People (or a model following written principles) rank them.
3. Train a reward model to predict those rankings.
4. Optimise the chat model to get higher reward, with a penalty for drifting too far from the SFT model so it doesn't learn to game the reward model.

DPO is a popular shortcut that skips the separate reward model and trains directly on the preference pairs. Either way, this stage is where a lot of helpfulness, tone and refusal behaviour comes from.

## Why it matters for me as an engineer

- A base model and a chat model behave very differently on the same prompt.
- Most of what I'll do at work is prompting, retrieval and evaluation on top of models that have already been through all of this. Fine-tuning is the last tool to reach for, not the first.
