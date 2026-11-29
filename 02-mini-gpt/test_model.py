import pytest
import torch

from model import GPT, GPTConfig
from sampling import filter_logits, generate

CFG = GPTConfig(vocab_size=20, block_size=16, n_layer=2, n_head=2, d_model=32, dropout=0.0)


def test_attention_cannot_see_the_future():
    torch.manual_seed(0)
    model = GPT(CFG).eval()
    x = torch.randint(0, 20, (1, 10))
    changed = x.clone()
    changed[0, 7:] = (changed[0, 7:] + 1) % 20  # change only the last 3 tokens
    a, _ = model(x)
    b, _ = model(changed)
    assert torch.allclose(a[0, :7], b[0, :7], atol=1e-6)
    assert not torch.allclose(a[0, 7:], b[0, 7:])


def test_attention_weights_are_causal_and_sum_to_one():
    model = GPT(CFG).eval()
    x = model.tok_emb(torch.randint(0, 20, (1, 6)))
    _, w = model.blocks[0].attn(x, return_weights=True)
    assert torch.allclose(w.sum(-1), torch.ones(1, 2, 6))
    assert torch.all(w[0, :, 0, 1:] == 0)


def test_context_window_is_enforced():
    with pytest.raises(ValueError):
        GPT(CFG)(torch.zeros(1, 17, dtype=torch.long))


def test_generate_appends_tokens_and_handles_long_prompts():
    model = GPT(CFG)
    out = generate(model, torch.zeros(1, 20, dtype=torch.long), max_new_tokens=5)
    assert out.shape == (1, 25)


def test_top_k_and_top_p():
    logits = torch.tensor([[4.0, 3.0, 2.0, 1.0, 0.0]])
    kept = torch.isfinite(filter_logits(logits, top_k=2))
    assert kept.tolist() == [[True, True, False, False, False]]
    # softmax of these is about [0.64, 0.24, 0.09, 0.03, 0.01]; 0.8 needs the top two
    kept = torch.isfinite(filter_logits(logits, top_p=0.8))
    assert kept.tolist() == [[True, True, False, False, False]]
    assert torch.isfinite(filter_logits(logits, top_p=0.01)).sum() == 1


def test_low_temperature_sharpens():
    logits = torch.tensor([[2.0, 1.0, 0.0]])
    cold = torch.softmax(filter_logits(logits, temperature=0.5), -1)
    hot = torch.softmax(filter_logits(logits, temperature=2.0), -1)
    assert cold[0, 0] > hot[0, 0]
