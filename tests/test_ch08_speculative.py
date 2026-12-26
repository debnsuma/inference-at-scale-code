"""Speculative decoding: fast checks with tiny random-weight models, no GPU, no download."""

import sys
from itertools import product
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "08-speculative-decoding"))

from spec import (  # noqa: E402
    acceptance_rate,
    expected_speedup,
    expected_tokens,
    greedy_decode,
    kind_of_work,
    lookup_greedy,
    lookup_guess,
    rollback,
    speculative_greedy,
    speculative_sample_round,
    speculative_token,
)


def tiny_model(seed: int, layers: int = 2):
    """A small random transformer of the same class as the real models."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(seed)
    cfg = Qwen3Config(vocab_size=48, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=8, max_position_embeddings=256)
    return Qwen3ForCausalLM(cfg).eval()


def noisy_copy(model, scale: float, seed: int):
    """The same model with its weights nudged: a draft that often, not always, agrees."""
    import copy

    twin = copy.deepcopy(model)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in twin.parameters():
            p.add_(scale * p.std() * torch.randn(p.shape, generator=gen))
    return twin


@pytest.fixture(scope="module")
def target():
    return tiny_model(0)


@pytest.fixture
def prompt():
    return torch.randint(0, 48, (1, 7), generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("scale", [0.0, 0.05, 0.3])
def test_greedy_output_is_identical_to_target_alone(target, prompt, k, scale):
    draft = noisy_copy(target, scale, seed=2)
    alone, _ = greedy_decode(target, prompt, 40)
    spec, _ = speculative_greedy(target, draft, prompt, 40, k)
    assert spec == alone


def test_unrelated_draft_still_gives_the_target_output(target, prompt):
    draft = tiny_model(99, layers=1)
    alone, _ = greedy_decode(target, prompt, 30)
    assert speculative_greedy(target, draft, prompt, 30, 4)[0] == alone


def test_perfect_draft_is_always_accepted(target, prompt):
    k = 4
    _, rounds = speculative_greedy(target, target, prompt, 40, k)
    assert all(r["accepted"] == k for r in rounds)
    assert len(rounds) == 8  # k + 1 tokens per round, 40 tokens
    assert acceptance_rate(rounds, k) == 1.0


def test_some_guesses_are_rejected_with_a_noisy_draft(target, prompt):
    _, rounds = speculative_greedy(target, noisy_copy(target, 0.3, seed=2), prompt, 40, 4)
    kept = [r["accepted"] for r in rounds]
    assert min(kept) < 4, "this test needs at least one rejection to exercise the rollback"
    judged = sum(kept) + sum(n < 4 for n in kept)
    assert acceptance_rate(rounds, 4) == sum(kept) / judged


def test_rollback_restores_the_cache_exactly(target, prompt):
    with torch.no_grad():
        cache = target(prompt, use_cache=True).cache
        before = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
        target(torch.tensor([[3, 4, 5]]), cache=cache, use_cache=True)
    assert cache.layers[0].keys.shape[2] == 10
    rollback(cache, 7)
    for layer, (k, v) in zip(cache.layers, before, strict=True):
        assert torch.equal(layer.keys, k) and torch.equal(layer.values, v)


def test_expected_tokens():
    assert expected_tokens(0.0, 5) == 1.0
    assert expected_tokens(1.0, 5) == 6.0
    assert expected_tokens(0.5, 2) == pytest.approx(1.75, rel=1e-12)
    # the closed form of the geometric sum
    assert expected_tokens(0.8, 4) == pytest.approx((1 - 0.8 ** 5) / (1 - 0.8), rel=1e-12)


def test_expected_speedup():
    assert expected_speedup(0.0, 4, 0.25) == pytest.approx(0.5, rel=1e-12)  # all cost, no gain
    assert expected_speedup(1.0, 4, 0.0) == pytest.approx(5.0, rel=1e-12)  # free, perfect draft
    assert expected_speedup(0.8, 4, 0.1, 1.2) == pytest.approx(3.3616 / 1.6, rel=1e-9)


@pytest.mark.parametrize("q", [[0.35, 0.30, 0.15, 0.08, 0.07, 0.05],
                               [0.05, 0.10, 0.10, 0.15, 0.20, 0.40],
                               [0.40, 0.25, 0.15, 0.10, 0.07, 0.03]])
def test_speculative_token_follows_the_target(q):
    p = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.07, 0.03])
    q = torch.tensor(q)
    n = 400_000
    tokens, accept = speculative_token(p, q, n, torch.Generator().manual_seed(0))
    freq = torch.bincount(tokens, minlength=6) / n
    assert torch.allclose(freq, p, atol=4e-3, rtol=0)  # about 5 standard errors
    # acceptance rate = overlap of the two distributions
    assert accept.float().mean().item() == pytest.approx(torch.minimum(p, q).sum().item(), abs=4e-3)


def test_speculative_rounds_follow_the_target_joint_distribution():
    P = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
    Q = torch.tensor([[0.4, 0.4, 0.2], [0.3, 0.3, 0.4], [0.3, 0.3, 0.4]])
    gen, runs, length = torch.Generator().manual_seed(0), 20_000, 3
    counts: dict = {}
    for _ in range(runs):
        seq = [0]
        while len(seq) < 1 + length:
            seq += speculative_sample_round(lambda s: P[s[-1]], lambda s: Q[s[-1]], seq, 2, gen)
        key = tuple(seq[1:1 + length])
        counts[key] = counts.get(key, 0) + 1
    for outcome in product(range(3), repeat=length):
        exact, last = 1.0, 0
        for t in outcome:
            exact *= P[last, t].item()
            last = t
        assert counts.get(outcome, 0) / runs == pytest.approx(exact, abs=0.015)


def test_lookup_guess_copies_what_followed_the_last_match():
    tokens = torch.tensor([[5, 1, 2, 3, 7, 8, 9, 4, 1, 2, 3]])
    assert lookup_guess(tokens, 2, ngram=3).tolist() == [[7, 8]]
    assert lookup_guess(tokens, 9, ngram=3).tolist() == [[7, 8, 9, 4, 1, 2, 3]]
    assert lookup_guess(torch.tensor([[1, 2, 3, 4]]), 4, ngram=2).shape == (1, 0)
    # the newest earlier match wins
    assert lookup_guess(torch.tensor([[1, 2, 6, 1, 2, 7, 1, 2]]), 1, ngram=2).tolist() == [[7]]


@pytest.mark.parametrize("k,ngram", [(1, 1), (4, 1), (8, 2), (8, 3)])
def test_lookup_output_is_identical_to_target_alone(target, k, ngram):
    # a prompt that repeats itself, so there is something to copy
    prompt = torch.tensor([[3, 9, 4, 11, 7, 3, 9, 4, 11, 7, 3, 9]])
    alone, _ = greedy_decode(target, prompt, 40)
    spec, rounds = lookup_greedy(target, prompt, 40, k, ngram)
    assert spec == alone
    assert any(r["proposed"] > 0 for r in rounds)


def test_kind_of_work_sorts_operation_names():
    assert kind_of_work("aten::mm") == "matrix multiplications"
    assert kind_of_work("aten::addmm") == "matrix multiplications"
    assert kind_of_work("aten::_flash_attention_forward") == "attention"
    assert kind_of_work("aten::_efficient_attention_forward") == "attention"
    assert kind_of_work("aten::copy_") == "copying"
    assert kind_of_work("aten::cat") == "copying"
    assert kind_of_work("aten::mul") == "everything else"
