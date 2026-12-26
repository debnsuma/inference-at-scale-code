"""Chapter 15: dropping rows from the cache does what the chapter says it does. CPU only."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "15-forgetting-tokens"))

from eviction import all_but_lowest, cache_bytes, keep_rows, priorities, window_table  # noqa: E402
from tiny_gpt import TinyGPT  # noqa: E402

S, WINDOW = 40, 8


def sliding_cache(model, ids, rule, first=0):
    """Step through the text with a cache of WINDOW rows, dropping one row when it is full."""
    cache, position, logits = model.new_cache(), torch.zeros(0, dtype=torch.long), []
    for t in range(ids.shape[1]):
        if len(position) == WINDOW:  # make room for the new row
            keep = all_but_lowest(priorities(rule, position, None, first=first)[None])
            for layer in cache.layers:
                keep_rows(layer, keep)
            position = position[keep[0]]
        out, cache, _ = model(ids[:, t:t + 1], cache, first=t)
        position = torch.cat([position, torch.tensor([t])])
        logits.append(out[:, 0])
    return torch.stack(logits, dim=1), cache, position


@pytest.mark.parametrize("rule,first", [("window", 0), ("first tokens + window", 3)])
def test_sliding_cache_equals_one_pass_with_a_table(rule, first):
    torch.manual_seed(0)
    model = TinyGPT().eval()
    ids = torch.randint(0, 256, (1, S))
    with torch.no_grad():
        stepped, cache, position = sliding_cache(model, ids, rule, first)
        table, _, _ = model(ids, allowed=window_table(S, WINDOW, first))
        full, _, _ = model(ids)
    assert torch.allclose(stepped, table, atol=1e-5, rtol=1e-5)
    assert torch.equal(stepped.argmax(-1), table.argmax(-1))
    assert not torch.allclose(stepped, full, atol=1e-3)  # forgetting does change the scores
    assert torch.allclose(stepped[:, :WINDOW], full[:, :WINDOW], atol=1e-5)  # until it starts
    assert position.tolist() == list(range(first)) + list(range(S - WINDOW + first, S))
    K = cache.layers[0].keys  # (1, H, WINDOW, d)
    assert K.shape[2] == WINDOW
    assert cache_bytes(cache) == 2 * len(cache.layers) * K.shape[1] * K.shape[3] * WINDOW * 4


def test_keep_rows_keeps_exactly_the_rows_named():
    K, V = torch.randn(2, 3, 6, 4), torch.randn(2, 3, 6, 4)
    layer = SimpleNamespace(keys=K, values=V)
    keep_rows(layer, torch.tensor([[0, 2, 5], [1, 3, 4]]))  # a different choice per sequence
    assert torch.equal(layer.keys[0], K[0][:, [0, 2, 5]])
    assert torch.equal(layer.keys[1], K[1][:, [1, 3, 4]])
    assert torch.equal(layer.values[1], V[1][:, [1, 3, 4]])


def test_all_but_lowest_drops_one_row_and_keeps_the_order():
    priority = torch.tensor([[3.0, 1.0, 2.0, 5.0], [9.0, 8.0, 7.0, 0.5]])
    assert all_but_lowest(priority).tolist() == [[0, 2, 3], [0, 1, 2]]


def test_each_rule_drops_the_row_it_should():
    position = torch.tensor([0, 1, 5, 6, 7, 8])
    score = torch.tensor([9.0, 0.1, 0.3, 4.0, 0.2, 0.0])

    def dropped(rule):
        p = priorities(rule, position, score, recent=2, first=2)
        kept = all_but_lowest(p[None])[0].tolist()
        return position[[i for i in range(6) if i not in kept]].item()

    assert dropped("window") == 0  # the oldest
    assert dropped("first tokens + window") == 5  # the oldest that is not an opening token
    assert dropped("heavy hitters + recent") == 1  # the least attended, outside the newest 2


def test_window_table_matches_its_description():
    table = window_table(6, 3)
    assert table[5].tolist() == [False, False, False, True, True, True]
    assert table[1].tolist() == [True, True, False, False, False, False]
    assert window_table(6, 3, first=1)[5].tolist() == [True, False, False, False, True, True]
    assert (window_table(50, 9, first=2).sum(dim=1) <= 9).all()  # never more rows than the cache
