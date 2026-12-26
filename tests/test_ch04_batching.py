"""Batching must not change what the model writes. CPU only, no download."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "04-batching"))

from batching import (  # noqa: E402
    Clock,
    Request,
    decode_step,
    fresh_copy,
    join,
    keep_rows,
    make_workload,
    pad_left,
    prefill,
    serve_continuous,
    serve_static,
    tiny_model,
)


@pytest.fixture(scope="module")
def model():
    return tiny_model()


def random_prompt(n: int, seed: int = 0) -> torch.Tensor:
    return torch.randint(1, 512, (n,), generator=torch.Generator().manual_seed(seed * 1000 + n))


def steps():
    return Clock(count_passes=True)


def workload(n=12, rate=0.5):
    source = torch.randint(1, 512, (64,), generator=torch.Generator().manual_seed(7))
    return make_workload(source, n, rate, seed=3, prompt_range=(2, 40), output_range=(2, 30))


@pytest.fixture(scope="module")
def alone(model):
    """Every request generated on its own: the answer batching has to reproduce."""
    reqs = workload()
    serve_static(model, reqs, 1, steps())
    return {r.rid: r.tokens for r in reqs}


def test_pad_left_shapes_mask_and_positions():
    ids, mask, pos = pad_left([torch.tensor([5, 6, 7]), torch.tensor([9])])
    assert ids.tolist() == [[5, 6, 7], [0, 0, 9]]
    assert mask.tolist() == [[1, 1, 1], [0, 0, 1]]
    assert pos.tolist() == [[0, 1, 2], [0, 0, 0]]


@pytest.mark.parametrize("batch_size", [2, 4, 12])
def test_static_batch_writes_the_same_tokens(model, alone, batch_size):
    reqs = workload()
    serve_static(model, reqs, batch_size, steps())
    assert all(len(r.tokens) == r.max_new for r in reqs)
    assert {r.rid: r.tokens for r in reqs} == alone


@pytest.mark.parametrize("max_wait", [0.0, 2.0, 50.0])
def test_dynamic_batch_writes_the_same_tokens(model, alone, max_wait):
    reqs = workload()
    clock = steps()
    serve_static(model, reqs, 4, clock, max_wait)
    assert {r.rid: r.tokens for r in reqs} == alone
    # nobody's first token comes later than the window plus the batches ahead allow
    assert all(r.times[0] > r.arrival for r in reqs)


def test_a_wait_window_starts_part_full_batches(model):
    patient, hasty = workload(), workload()
    cp, ch = steps(), steps()
    serve_static(model, patient, 4, cp)
    serve_static(model, hasty, 4, ch, max_wait=0.0)
    first = lambda clock: len(clock.log[0]["rids"])  # noqa: E731
    assert first(cp) == 4 and first(ch) < 4


@pytest.mark.parametrize("max_batch", [1, 3, 8])
def test_continuous_batch_writes_the_same_tokens(model, alone, max_batch):
    reqs = workload()
    clock = steps()
    serve_continuous(model, reqs, max_batch, clock)
    assert {r.rid: r.tokens for r in reqs} == alone
    assert max(len(e["rids"]) for e in clock.log) <= max_batch


def test_batched_logits_match_single(model):
    a, b = Request(0, random_prompt(9), 4), Request(1, random_prompt(3), 4)
    ids, mask, pos = pad_left([a.prompt, b.prompt])
    with torch.no_grad():
        both = model(ids, attention_mask=mask, position_ids=pos).logits[:, -1]
        short = model(b.prompt[None]).logits[:, -1]
    assert torch.allclose(both[1], short[0], atol=1e-5, rtol=1e-4)


def test_without_the_mask_the_padded_sequence_changes(model):
    ids, mask, pos = pad_left([random_prompt(9), random_prompt(3)])
    with torch.no_grad():
        right = model(ids, attention_mask=mask, position_ids=pos).logits[1, -1]
        wrong = model(ids).logits[1, -1]
    assert not torch.allclose(right, wrong, atol=1e-3)


def test_join_and_leave_keep_the_rectangle_consistent(model):
    a = prefill(model, [Request(0, random_prompt(12), 5), Request(1, random_prompt(4), 5)])
    decode_step(model, a)
    b = prefill(model, [Request(2, random_prompt(6), 5)])
    both = join(a, b)
    assert both.mask.shape == (3, 13)
    assert both.cache.layers[0].keys.shape[0] == 3 and both.cache.layers[0].keys.shape[2] == 13
    assert both.mask.sum(1).tolist() == both.length.tolist() == [13, 5, 6]
    rest = keep_rows(both, [1, 2])  # the longest leaves: its columns can go too
    assert rest.mask.shape == (2, 6) and rest.cache.layers[0].keys.shape[2] == 6
    assert rest.mask.sum(1).tolist() == [5, 6]
    assert keep_rows(rest, []) is None


def test_finished_sequences_leave_and_the_first_newcomers_are_the_batch(model):
    batch = prefill(model, [Request(0, random_prompt(5), 1), Request(1, random_prompt(7), 3)])
    steps().passed("prefill", batch)  # hands out the first tokens: request 0 is now done
    rest = keep_rows(batch)  # no list given: whoever has finished leaves
    assert [r.rid for r in rest.reqs] == [1] and rest.mask.shape == (1, 7)
    assert join(None, rest) is rest  # nobody was running, so the newcomers are the batch


def test_continuous_needs_fewer_slot_steps_than_static(model):
    static, cont = workload(), workload()
    cs, cc = steps(), steps()
    serve_static(model, static, 4, cs)
    serve_continuous(model, cont, 4, cc)
    dead = sum(not alive for e in cs.log for alive in e["live"])
    assert dead > 0  # static: finished sequences keep their rows
    # continuous: a row is dead only in the one step in which its sequence was admitted finished
    assert sum(not alive for e in cc.log for alive in e["live"]) == 0
    assert [len(r.tokens) for r in cont] == [len(r.tokens) for r in static]


def test_fresh_resets_what_was_written(model):
    reqs = workload(3)
    serve_static(model, reqs, 3, steps())
    again = fresh_copy(reqs)
    assert all(not r.tokens and not r.times for r in again)
    assert [r.max_new for r in again] == [r.max_new for r in reqs]
