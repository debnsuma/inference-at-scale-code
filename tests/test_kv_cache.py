"""Fast checks that need no GPU and no download."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "02-kv-cache"))
from tiny_gpt import (  # noqa: E402
    Config,
    TinyGPT,
    cache_bytes,
    formula_bytes,
    generate_cached,
    generate_naive,
)


@pytest.fixture
def model():
    torch.manual_seed(0)
    return TinyGPT(Config()).eval()


def test_cache_gives_identical_tokens(model):
    prompt = torch.randint(0, model.cfg.vocab, (2, 6))
    naive_ids, naive_logits = generate_naive(model, prompt, 24)
    cached_ids, cached_logits = generate_cached(model, prompt, 24)
    assert torch.equal(naive_ids, cached_ids)
    assert torch.allclose(naive_logits, cached_logits, atol=1e-5, rtol=1e-5)


def test_cache_does_linear_work(model):
    prompt, steps = torch.randint(0, model.cfg.vocab, (1, 5)), 10
    model.positions_processed = 0
    generate_naive(model, prompt, steps)
    assert model.positions_processed == sum(range(5, 5 + steps))
    model.positions_processed = 0
    generate_cached(model, prompt, steps)
    assert model.positions_processed == 5 + steps


def test_cache_grows_one_row_per_token(model):
    cfg = model.cfg
    _, cache = model(torch.randint(0, cfg.vocab, (1, 7)))
    assert cache[0][0].shape == (1, cfg.heads, 7, cfg.width // cfg.heads)
    _, cache = model(torch.randint(0, cfg.vocab, (1, 1)), cache)
    assert cache[0][0].shape[2] == 8


@pytest.mark.parametrize("batch,seq", [(1, 1), (1, 9), (3, 17)])
def test_formula_matches_measured_bytes(model, batch, seq):
    cfg = model.cfg
    _, cache = model(torch.randint(0, cfg.vocab, (batch, seq)))
    assert cache_bytes(cache) == formula_bytes(
        cfg.layers, cfg.heads, cfg.width // cfg.heads, seq, 4, batch)


def test_formula_known_value():
    # Llama 3 70B, 4096 tokens, 16-bit values: 2 x 80 x 8 x 128 x 4096 x 2 bytes
    assert formula_bytes(80, 8, 128, 4096, 2) == 1_342_177_280
