import pytest

from cost import estimate, rough_token_count
from sampling_lab import distinct_n

PRICES = {
    "cheap": {"input": 1.0, "output": 5.0, "cache_read": 0.1, "context_window": 1000},
    "nocache": {"input": 1.0, "output": 5.0, "cache_read": None, "context_window": 1000},
}


def test_cost_maths():
    e = estimate("cheap", input_tokens=1_000_000 // 1000, output_tokens=200, prices=PRICES)
    assert e.cost_per_request == pytest.approx((1000 * 1.0 + 200 * 5.0) / 1e6)


def test_cache_makes_input_cheaper():
    full = estimate("cheap", 800, 100, prices=PRICES)
    cached = estimate("cheap", 800, 100, cached_tokens=600, prices=PRICES)
    assert cached.cost_per_request < full.cost_per_request


def test_context_window_check():
    assert estimate("cheap", 900, 50, prices=PRICES).fits_in_context
    assert not estimate("cheap", 900, 200, prices=PRICES).fits_in_context


def test_errors():
    with pytest.raises(KeyError):
        estimate("missing", 1, 1, prices=PRICES)
    with pytest.raises(ValueError):
        estimate("nocache", 10, 1, cached_tokens=5, prices=PRICES)


def test_helpers():
    assert rough_token_count("abcd" * 10) == 10
    assert distinct_n("aaaaaa") < distinct_n("abcdef")
