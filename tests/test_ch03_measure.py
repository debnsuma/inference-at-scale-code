"""CPU-only checks of the arithmetic behind the measuring chapter."""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "03-measuring-inference"))

from metrics import percentile, poisson_arrivals, replay_queue  # noqa: E402
from roofline import flops_per_token, predict_step_ms, roofline, weight_bytes  # noqa: E402


def test_percentile_nearest_rank():
    values = list(range(1, 101))  # 1..100
    assert percentile(values, 50) == 50
    assert percentile(values, 99) == 99
    assert percentile(values, 100) == 100
    assert percentile([7], 99) == 7
    # One slow request in a hundred does not move the median, and is exactly the p100.
    assert percentile([10] * 99 + [1000], 50) == 10
    assert percentile([10] * 99 + [1000], 99) == 10
    assert percentile([10] * 98 + [1000] * 2, 99) == 1000


def test_queue_without_waiting():
    # Requests far apart never wait: TTFT is prefill, end to end is prefill + decode.
    ttft, e2e = replay_queue([0.0, 1000.0], [10.0, 20.0], [100.0, 200.0])
    assert ttft == [10.0, 20.0]
    assert e2e == [110.0, 220.0]


def test_queue_with_waiting():
    # The second request arrives at 50 while the first runs until 110: it waits 60.
    ttft, e2e = replay_queue([0.0, 50.0], [10.0, 20.0], [100.0, 200.0])
    assert ttft == [10.0, 80.0]
    assert e2e == [110.0, 280.0]


def test_queue_tail_grows_faster_than_median():
    n, service = 4000, 100.0
    stats = {}
    for load in (0.5, 0.9):
        arrivals = poisson_arrivals(n, load * 1000.0 / service, seed=3)
        ttft, _ = replay_queue(arrivals, [10.0] * n, [service - 10.0] * n)
        stats[load] = (percentile(ttft, 50), percentile(ttft, 99))
    assert stats[0.9][0] > stats[0.5][0]
    assert stats[0.9][1] - stats[0.5][1] > stats[0.9][0] - stats[0.5][0]


def test_poisson_arrivals_rate_and_order():
    times = poisson_arrivals(20000, 4.0, seed=0)
    assert times == sorted(times)
    assert times[-1] / 1000.0 == pytest.approx(20000 / 4.0, rel=0.03)
    assert times == poisson_arrivals(20000, 4.0, seed=0)  # same seed, same arrivals


def test_flops_counts_two_per_weight():
    layer = nn.Linear(8, 4, bias=False)
    assert flops_per_token(layer) == 64
    # A product really does 4 * 8 multiplications and as many additions.
    x = torch.randn(1, 8)
    by_hand = torch.stack([sum(x[0, j] * layer.weight[i, j] for j in range(8))
                           for i in range(4)])
    assert torch.allclose(layer(x)[0], by_hand, atol=1e-6, rtol=1e-5)


def test_tied_weights_are_counted_once():
    emb, head = nn.Embedding(10, 4), nn.Linear(4, 10, bias=False)
    head.weight = emb.weight
    model = nn.ModuleDict({"emb": emb, "head": head})
    assert weight_bytes(model) == 10 * 4 * 4
    assert flops_per_token(model) == 80


def test_roofline_has_two_regimes():
    bandwidth, compute = 100.0, 1000.0
    assert roofline(1, bandwidth, compute) == 100.0  # memory-bound: grows with intensity
    assert roofline(4, bandwidth, compute) == 400.0
    assert roofline(10, bandwidth, compute) == 1000.0  # the ridge
    assert roofline(500, bandwidth, compute) == 1000.0  # compute-bound: flat


KW = dict(bytes_moved=2e9, flops_token=4e9, bandwidth=2e11, compute=1e14, overhead_ms=5.0)


def test_prediction_adds_overhead_to_the_slower_of_memory_and_compute():
    ms, memory_ms, compute_ms = predict_step_ms(1, **KW)
    assert memory_ms == pytest.approx(10.0)
    assert compute_ms == pytest.approx(0.04)
    assert ms == pytest.approx(15.0)  # 5 of overhead + 10 of reading
    ms, _, compute_ms = predict_step_ms(1000, **KW)
    assert compute_ms == pytest.approx(40.0)
    assert ms == pytest.approx(45.0)  # 5 + 40 of arithmetic; the reading hides inside it


def test_batching_is_free_until_the_compute_term_wins():
    times = [predict_step_ms(b, **KW)[0] for b in (1, 2, 4, 8, 16, 32, 64, 128, 256)]
    assert times[:8] == [pytest.approx(15.0)] * 8  # 128 * 0.04 ms is still under 10 ms
    assert times[8] == pytest.approx(15.24)
    # On the flat part, tokens per second grow in proportion to the batch.
    assert 64 / times[6] == pytest.approx(64 * (1 / times[0]))
