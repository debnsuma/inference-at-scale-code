"""Fast checks for the scheduling chapter. No GPU and no download: a tiny random Qwen3."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

CODE = Path(__file__).resolve().parent.parent / "07-scheduling"


def load(name: str):
    """Import a chapter module under a name of its own, so that another chapter's file with
    the same name cannot be picked up by mistake."""
    spec = importlib.util.spec_from_file_location(f"c07_{name}", CODE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


Engine = load("engine").Engine
sched = load("scheduler")
POLICIES, Request, serve = sched.POLICIES, sched.Request, sched.serve
prompt_room = sched.prompt_room
percentile, random_plan, summarise = sched.percentile, sched.random_plan, sched.summarise

VOCAB = 97


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, head_dim=16,
                      num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=256)
    return Qwen3ForCausalLM(cfg).eval()


def reference(model, ids):
    """Scores after every position, from the model's own forward pass over the whole text."""
    with torch.no_grad():
        return model(ids[None]).logits[0]


def test_whole_prefill_matches_the_model(model):
    ids = torch.randint(0, VOCAB, (40,))
    engine = Engine(model, slots=2, max_len=64)
    assert torch.allclose(engine.run_pass([(1, ids)])[0], reference(model, ids)[-1],
                          atol=1e-4, rtol=1e-4)


def test_chunks_and_decode_steps_match_the_model(model):
    """A prompt fed in uneven pieces, then single tokens, gives the scores of one big pass."""
    ids = torch.randint(0, VOCAB, (50,))
    ref = reference(model, ids)
    engine = Engine(model, slots=1, max_len=64)
    at = 0
    for n in (7, 1, 20, 12, 1, 1, 8):
        scores = engine.run_pass([(0, ids[at:at + n])])
        at += n
        assert torch.allclose(scores[0], ref[at - 1], atol=1e-4, rtol=1e-4)
    assert engine.length[0] == at == 50


def test_sequences_sharing_a_pass_do_not_affect_each_other(model):
    a, b, c = (torch.randint(0, VOCAB, (n,)) for n in (30, 22, 41))
    ra, rb, rc = (reference(model, x) for x in (a, b, c))
    engine = Engine(model, slots=4, max_len=64)
    engine.run_pass([(0, a[:20]), (3, b[:10])])
    # one pass: a decode step for a, a prompt piece for b, a whole prompt for c
    scores = engine.run_pass([(0, a[20:21]), (3, b[10:21]), (1, c)])
    for got, want in zip(scores, (ra[20], rb[20], rc[40]), strict=True):
        assert torch.allclose(got, want, atol=1e-4, rtol=1e-4)
    # one pass: decode steps for all three, in an order unlike the slot order
    scores = engine.run_pass([(1, c[40:41]), (3, b[21:22]), (0, a[21:22])])
    assert torch.allclose(scores[2], ra[21], atol=1e-4, rtol=1e-4)
    assert torch.allclose(scores[1], rb[21], atol=1e-4, rtol=1e-4)


def test_a_released_slot_can_be_reused(model):
    a, b = torch.randint(0, VOCAB, (33,)), torch.randint(0, VOCAB, (12,))
    engine = Engine(model, slots=1, max_len=64)
    engine.run_pass([(0, a)])
    engine.release(0)
    assert torch.allclose(engine.run_pass([(0, b)])[0], reference(model, b)[-1],
                          atol=1e-4, rtol=1e-4)


def greedy_alone(model, prompt, steps):
    ids = prompt.clone()
    for _ in range(steps):
        ids = torch.cat([ids, reference(model, ids)[-1].argmax().view(1)])
    return ids[len(prompt):].tolist()


def workload(model):
    torch.manual_seed(1)
    sizes = [(0.0, 9, 6), (0.0, 30, 4), (0.001, 5, 7), (0.002, 44, 3), (0.002, 12, 5)]
    return [Request(i, at, torch.randint(0, VOCAB, (n,)), out)
            for i, (at, n, out) in enumerate(sizes)]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("order", ["fcfs", "shortest"])
def test_every_policy_gives_every_request_its_own_answer(model, policy, order):
    """Scheduling changes when a token is computed, never which token it is."""
    engine = Engine(model, slots=2, max_len=64)
    requests = workload(model)
    passes = serve(engine, requests, policy, budget=8, order=order)
    for r in requests:
        assert r.tokens == greedy_alone(model, r.prompt, r.max_new)
        assert len(r.times) == r.max_new and r.times == sorted(r.times)
        assert r.times[0] >= r.arrival
    assert all(len(p["decode"]) + len(p["prefill"]) <= 2 for p in passes)  # never more than slots
    # every prompt token went through exactly once
    fed = sum(n for p in passes for _, n in p["prefill"])
    assert fed == sum(len(r.prompt) for r in requests)


def test_chunked_never_exceeds_its_budget_and_decode_first_never_mixes(model):
    engine = Engine(model, slots=2, max_len=64)
    passes = serve(engine, workload(model), "chunked", budget=8)
    assert all(len(p["decode"]) + sum(n for _, n in p["prefill"]) <= 8 for p in passes)
    passes = serve(engine, workload(model), "decode_first")
    assert all(not (p["decode"] and p["prefill"]) for p in passes)


def test_prompt_room_is_the_policy():
    assert prompt_room("prefill_first", 512, 5) == math.inf
    assert prompt_room("decode_first", 512, 5) == 0
    assert prompt_room("decode_first", 512, 0) == math.inf
    assert prompt_room("chunked", 512, 5) == 507
    assert prompt_room("chunked", 4, 5) == 0


def test_summary_on_a_hand_made_trace():
    a = Request(0, 1.0, torch.zeros(3), 3, tokens=[1, 2, 3], times=[1.5, 1.6, 2.0])
    b = Request(1, 2.0, torch.zeros(3), 2, tokens=[4, 5], times=[2.1, 2.2])
    s = summarise([a, b], [{"decode": [0], "prefill": [(1, 3)]}, {"decode": [0, 1], "prefill": []}])
    assert s["ttft_mean_ms"] == pytest.approx(300.0)
    assert s["ttft_ms"] == pytest.approx([500.0, 100.0])
    assert s["worst_stall_ms"] == pytest.approx(400.0)
    assert s["tpot_mean_ms"] == pytest.approx((250.0 + 100.0) / 2)
    assert s["tokens_per_s"] == pytest.approx(5 / 1.2)
    assert s["sequences_per_pass"] == pytest.approx(2.0)


def test_percentile_and_plan():
    assert percentile([5, 1, 3, 2, 4], 0.5) == 3
    assert percentile(list(range(1, 101)), 0.95) == 95
    assert percentile([7], 0.99) == 7
    plan = random_plan(200, rate=4.0, seed=3)
    assert plan == random_plan(200, rate=4.0, seed=3)  # the same workload every time
    arrivals = [at for at, _, _ in plan]
    assert arrivals == sorted(arrivals)
    assert all(64 <= n <= 256 or 2048 <= n <= 4096 for _, n, _ in plan)
    assert 200 / arrivals[-1] == pytest.approx(4.0, rel=0.25)
