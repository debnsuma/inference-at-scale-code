"""Fast checks for the engine chapter. No GPU and no download: a tiny random Qwen3."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

CODE = Path(__file__).resolve().parent.parent / "18-an-engine-end-to-end"


def load(name):
    """Import a chapter module under a name of its own, so another chapter's file with the
    same name cannot be picked up by mistake."""
    spec = importlib.util.spec_from_file_location(f"c18_{name}", CODE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


eng, work = load("engine"), load("workload")
Engine, Request, sample = eng.Engine, eng.Request, eng.sample
VOCAB = 97


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      head_dim=16, max_position_embeddings=512)
    return Qwen3ForCausalLM(cfg).eval()


def plan():
    return [(0.0, 23, 9), (0.0, 5, 12), (0.001, 40, 4), (0.002, 11, 7), (0.5, 17, 10)]


def requests():
    g = torch.Generator().manual_seed(1)
    return [Request(i, at, torch.randint(0, VOCAB, (n,), generator=g), out)
            for i, (at, n, out) in enumerate(plan())]


def serve(model, **settings):
    engine, reqs = Engine(model, **settings), requests()
    for r in reqs:
        engine.submit(r)
    engine.run()
    return engine, reqs


def plain_answer(model, prompt, max_new):
    """Greedy generation the ordinary way: the whole sequence through the model every step."""
    ids = prompt[None]
    with torch.no_grad():
        for _ in range(max_new):
            ids = torch.cat([ids, model(ids).logits[:, -1].argmax(-1, keepdim=True)], dim=1)
    return ids[0, len(prompt):].tolist()


SETTINGS = {
    "naive": {"blocks": 4, "block": 64, "use_cache": False, "max_running": 1},
    "cache": {"blocks": 4, "block": 64, "max_running": 1},
    "static": {"blocks": 4, "block": 64, "continuous": False},
    "continuous": {"blocks": 4, "block": 64},
    "chunked": {"blocks": 4, "block": 64, "token_budget": 8},
    "paged": {"blocks": 64, "block": 4, "token_budget": 8},
    "paged, tight": {"blocks": 20, "block": 4, "token_budget": 6, "max_running": 3},
}


@pytest.mark.parametrize("name", SETTINGS)
def test_every_rung_writes_the_same_tokens_as_the_plain_loop(model, name):
    _, reqs = serve(model, **SETTINGS[name])
    for r in reqs:
        assert r.state == "done"
        assert r.tokens == plain_answer(model, r.ids[:len(r.ids) - r.max_new], r.max_new)


def test_scores_match_the_library_model(model):
    engine = Engine(model, blocks=8, block=4)
    r = Request(0, 0.0, torch.arange(13), 1)
    engine.submit(r)
    engine.admit()
    engine.forward([r], 9)
    scores = engine.forward([r], 4)  # the prompt in two pieces
    with torch.no_grad():
        expected = model(torch.arange(13)[None]).logits[:, -1]
    assert torch.allclose(scores, expected, atol=1e-4, rtol=1e-4)


def test_blocks_are_never_shared_and_all_come_back(model):
    engine, reqs = Engine(model, blocks=20, block=4, token_budget=6), requests()
    for r in reqs:
        engine.submit(r)
    while engine.step():
        held = [b for r in engine.running for b in r.blocks]
        assert len(held) == len(set(held))
        assert len(held) + len(engine.free) == 20
    assert sorted(engine.free) == list(range(20))


def test_budget_and_cap_are_respected(model):
    engine, _ = serve(model, blocks=64, block=4, token_budget=6, max_running=2)
    for s in engine.trace:
        assert len(s["decode"]) + sum(n for _, n in s["prefill"]) <= 6
        assert len(s["decode"]) + len(s["prefill"]) <= 2


def test_static_batching_admits_only_into_an_empty_room(model):
    engine, _ = serve(model, blocks=4, block=64, continuous=False)
    seen, batch = set(), set()
    for s in engine.trace:
        now = set(s["decode"]) | {rid for rid, _ in s["prefill"]}
        if not now <= batch:  # somebody new: everybody before must have finished
            assert not (now & seen)
            batch = now
        seen |= now


def test_clock_and_times(model):
    engine, reqs = serve(model, blocks=64, block=4)
    for r in reqs:
        assert len(r.times) == r.max_new
        assert r.times[0] > r.arrival
        assert r.times == sorted(r.times)
    assert engine.now >= reqs[-1].arrival


def test_sample():
    scores = torch.tensor([[0.0, 5.0, 1.0], [9.0, 0.0, 1.0]])
    assert sample(scores).tolist() == [1, 0]
    torch.manual_seed(0)
    # top_p so small that only the likeliest token survives
    assert sample(scores, temperature=1.0, top_p=0.01).tolist() == [1, 0]
    draws = {sample(scores, temperature=5.0)[0].item() for _ in range(200)}
    assert draws == {0, 1, 2}


def test_summary_numbers():
    a = Request(0, 0.0, torch.zeros(3), 3, tokens=[1, 2, 3], times=[0.5, 0.55, 0.6])
    b = Request(1, 1.0, torch.zeros(3), 3, tokens=[1, 2, 3], times=[4.0, 4.3, 4.6])
    s = work.summarise([a, b])
    assert math.isclose(s["ttft_mean_ms"], (500 + 3000) / 2)
    assert math.isclose(s["tpot_mean_ms"], (50 + 300) / 2)
    assert math.isclose(s["worst_pause_ms"], 300)
    assert s["good_share"] == 0.5  # b missed both promises
    assert math.isclose(s["tokens_per_s"], 6 / 4.6)
    assert work.percentile([1, 2, 3, 4], 0.5) == 2


def test_workload_is_repeatable():
    assert work.make_plan(20, 4) == work.make_plan(20, 4)
    assert all(b > a for (a, _, _), (b, _, _) in zip(work.make_plan(20, 4),
                                                       work.make_plan(20, 4)[1:], strict=False))
