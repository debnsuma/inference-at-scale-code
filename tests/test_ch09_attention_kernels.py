"""Chapter 9: tiled attention and the online softmax give the same answer as the plain way."""

import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "09-attention-kernels"))

from tiled_attention import (  # noqa: E402
    plain_attention,
    plain_traffic,
    tile_that_fits,
    tiled_attention,
    tiled_traffic,
)


@pytest.mark.parametrize("tile", [1, 3, 8, 16, 37, 64, 100])
def test_tiled_matches_plain(tile):
    torch.manual_seed(tile)
    Q, K, V = (torch.randn(64, 16, dtype=torch.float64) for _ in range(3))
    assert torch.allclose(tiled_attention(Q, K, V, tile), plain_attention(Q, K, V),
                          rtol=1e-10, atol=1e-12)


def test_tiled_matches_plain_with_heads():
    torch.manual_seed(0)
    Q, K, V = (torch.randn(2, 4, 48, 8) for _ in range(3))  # (B, H, S, d)
    assert torch.allclose(tiled_attention(Q, K, V, 16), plain_attention(Q, K, V),
                          rtol=1e-4, atol=1e-5)


def test_plain_matches_the_built_in_kernel():
    torch.manual_seed(0)
    Q, K, V = (torch.randn(1, 2, 32, 8) for _ in range(3))
    built_in = torch.nn.functional.scaled_dot_product_attention(Q, K, V, is_causal=True)
    assert torch.allclose(plain_attention(Q, K, V), built_in, rtol=1e-4, atol=1e-5)


def test_large_scores_do_not_overflow():
    torch.manual_seed(0)
    Q, K, V = (torch.randn(32, 8, dtype=torch.float64) for _ in range(3))
    Q = Q * 400  # scores in the thousands: exp() of them alone would overflow
    out = tiled_attention(Q, K, V, 8)
    assert torch.isfinite(out).all()
    assert torch.allclose(out, plain_attention(Q, K, V), rtol=1e-10, atol=1e-12)


def test_online_softmax_in_blocks():
    torch.manual_seed(0)
    x = (torch.randn(23, dtype=torch.float64) * 5).tolist()
    m, total = float("-inf"), 0.0
    for start in range(0, len(x), 4):
        block = x[start:start + 4]
        m_new = max(m, max(block))
        total = total * math.exp(m - m_new) + sum(math.exp(v - m_new) for v in block)
        m = m_new
    online = torch.tensor([math.exp(v - m) / total for v in x], dtype=torch.float64)
    whole = torch.softmax(torch.tensor(x, dtype=torch.float64), dim=0)
    assert torch.allclose(online, whole, rtol=1e-12, atol=1e-15)


def test_traffic_counts():
    S, d = 1024, 64
    assert plain_traffic(S, d) == 4 * S * S + 4 * S * d
    for T in (16, 64, 256):  # T divides S, so the loop equals the closed form exactly
        assert tiled_traffic(S, d, T) == 2 * S * S * d // T + 2 * S * d
    # Tiling moves less data than the plain way only once a tile holds more than d / 2 rows.
    assert tiled_traffic(S, d, 16) > plain_traffic(S, d) > tiled_traffic(S, d, 64)


def test_tile_that_fits():
    d, fast = 128, 32768
    T = tile_that_fits(d, fast)
    assert 4 * T * d + T * T + 2 * T <= fast
    assert 4 * (T + 1) * d + (T + 1) * (T + 1) + 2 * (T + 1) > fast
