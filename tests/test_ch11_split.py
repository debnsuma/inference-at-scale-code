"""Fast checks for the chapter on splitting prefill from decode. No GPU and no download:
a tiny random Qwen3 on the CPU, with two engines standing in for two GPUs."""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

CODE = Path(__file__).resolve().parent.parent / "11-prefill-decode-split"
sys.path.insert(0, str(CODE))  # the chapter's scripts import each other by plain name


def load(name):
    """Import a chapter module under a name of its own, so that another chapter's file with
    the same name cannot be picked up by mistake."""
    spec = importlib.util.spec_from_file_location(f"c11_{name}", CODE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


Engine = load("engine").Engine
split = load("split")
shrink = load("shrink")
Request, move_cache = split.Request, split.move_cache
serve_shared, serve_split, summarise = split.serve_shared, split.serve_split, split.summarise

VOCAB = 97


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, head_dim=16,
                      num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=256)
    return Qwen3ForCausalLM(cfg).eval()


@torch.no_grad()
def reference(model, ids):
    """Scores after every position, from the ordinary model with no cache."""
    return model(ids[None], use_cache=False).logits[0]


def greedy_alone(model, prompt, steps):
    ids = prompt.clone()
    for _ in range(steps):
        ids = torch.cat([ids, reference(model, ids)[-1].argmax().view(1)])
    return ids[len(prompt):].tolist()


def workload():
    torch.manual_seed(1)
    sizes = [(0.0, 9, 6), (0.0, 30, 4), (0.001, 5, 7), (0.002, 44, 3), (0.002, 12, 5),
             (0.004, 21, 2)]
    return [Request(i, at, torch.randint(0, VOCAB, (n,)), out)
            for i, (at, n, out) in enumerate(sizes)]


def test_engine_matches_the_ordinary_model(model):
    ids = torch.randint(0, VOCAB, (50,))
    ref = reference(model, ids)
    engine = Engine(model, slots=1, max_len=64)
    at = 0
    for n in (7, 1, 20, 12, 1, 1, 8):
        scores = engine.run_pass([(0, ids[at:at + n])])
        at += n
        assert torch.allclose(scores[0], ref[at - 1], atol=1e-4, rtol=1e-4)


def test_a_moved_cache_is_the_same_cache(model):
    """Prefill in one engine, move, decode in the other: the same scores as never moving."""
    ids = torch.randint(0, VOCAB, (40,))
    ref = reference(model, ids)
    a, b = Engine(model, slots=1, max_len=64), Engine(model, slots=3, max_len=64)
    a.run_pass([(0, ids[:30])])
    moved = move_cache(a, 0, b, 2)
    cfg = model.config
    # 2 for K and V, L layers, H_kv heads, d values per head, S tokens, 4 bytes per float32
    assert moved == 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * 30 * 4
    assert b.length[2] == 30
    for layer in range(cfg.num_hidden_layers):
        assert torch.equal(a.K[layer][0, :, :30], b.K[layer][2, :, :30])
        assert torch.equal(a.V[layer][0, :, :30], b.V[layer][2, :, :30])
    for at in range(30, 40):
        scores = b.run_pass([(2, ids[at:at + 1])])
        assert torch.allclose(scores[0], ref[at], atol=1e-4, rtol=1e-4)


def test_shared_serving_gives_every_request_its_own_answer(model):
    requests = workload()
    serve_shared(Engine(model, slots=3, max_len=64), requests, budget=8)
    for r in requests:
        assert r.tokens == greedy_alone(model, r.prompt, r.max_new)
        assert r.times == sorted(r.times) and r.times[0] >= r.arrival


@pytest.mark.parametrize("pools", [(1, 1), (2, 1), (1, 2), (2, 3)])
def test_split_serving_gives_the_same_answers(model, pools):
    """Where a token is computed changes its timing and never its value."""
    requests = workload()
    prefillers = [Engine(model, slots=1, max_len=64) for _ in range(pools[0])]
    decoders = [Engine(model, slots=len(requests), max_len=64) for _ in range(pools[1])]
    handoffs = serve_split(prefillers, decoders, requests)
    for r in requests:
        assert r.tokens == greedy_alone(model, r.prompt, r.max_new)
        assert len(r.times) == r.max_new and r.times == sorted(r.times)
        assert r.times[0] >= r.arrival
    assert sorted(h["rid"] for h in handoffs) == [r.rid for r in requests]
    assert {h["tokens"] for h in handoffs} == {len(r.prompt) for r in requests}
    assert all(0 <= h["decoder"] < pools[1] for h in handoffs)
    if pools[1] > 1:  # the least-loaded rule spreads the work
        assert len({h["decoder"] for h in handoffs}) > 1


def test_second_token_never_arrives_before_the_cache_has_landed(model):
    requests = workload()
    handoffs = serve_split([Engine(model, slots=1, max_len=64)],
                           [Engine(model, slots=len(requests), max_len=64)], requests)
    by_rid = {h["rid"]: h for h in handoffs}
    for r in requests:
        assert r.times[1] >= r.times[0] + by_rid[r.rid]["ms"] / 1000


def test_summary_on_a_hand_made_trace():
    a = Request(0, 0.0, torch.zeros(4, dtype=torch.long), 3)
    a.times, a.tokens = [0.1, 0.2, 0.3], [1, 2, 3]
    b = Request(1, 1.0, torch.zeros(4, dtype=torch.long), 3)
    b.times, b.tokens = [1.5, 1.6, 2.0], [1, 2, 3]
    s = summarise([a, b], ttft_target_ms=200, gap_target_ms=150)
    assert s["ttft_mean_ms"] == pytest.approx(300)
    assert s["worst_gap_ms"] == pytest.approx(400)
    assert s["tpot_mean_ms"] == pytest.approx((100 + 250) / 2)
    assert s["second_token_ms"] == pytest.approx(100)
    assert s["good"] == 1  # only the first met both targets
    assert s["goodput_per_s"] == pytest.approx(1 / 2.0)
    assert s["tokens_per_s"] == pytest.approx(6 / 2.0)


@pytest.mark.parametrize("bits", [8, 4])
def test_shrink_round_trip_stays_within_half_a_step(bits):
    torch.manual_seed(0)
    x = torch.randn(2, 5, 16) * 3  # (H_kv, S, d)
    small, scale = shrink.shrink(x, bits)
    back = shrink.restore(small, scale, bits, x.dtype)
    levels = 2 ** (bits - 1) - 1
    assert small.dtype == torch.uint8 if bits == 4 else small.dtype == torch.int8
    assert small.numel() * small.element_size() == x.numel() * bits // 8
    step = x.abs().amax(-1, keepdim=True) / levels
    assert torch.all((back - x).abs() <= step / 2 + 1e-5)


def test_shrink_keeps_zero_and_the_largest_value_exact():
    x = torch.tensor([[[0.0, 1.0, -2.0, 0.5]]])
    small, scale = shrink.shrink(x, 8)
    back = shrink.restore(small, scale, 8, x.dtype)
    assert back[0, 0, 0] == 0 and back[0, 0, 2] == pytest.approx(-2.0)
