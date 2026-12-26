"""Chapter 14: the weight quantisers. No GPU and no download needed."""

import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "14-smaller-weights"))

from quant import (  # noqa: E402
    QuantLinear,
    dequantise,
    fp8_round,
    pack4,
    quantise,
    roundtrip,
    unpack4,
)


def weights(out=24, inp=64, seed=0):
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(out, inp, generator=g) * 0.02
    w[3, 5] = 0.9  # one outlier, as real matrices have
    return w


@pytest.mark.parametrize("bits", [8, 4, 3])
@pytest.mark.parametrize("per_channel", [True, False])
def test_symmetric_integers_stay_in_range_and_error_is_half_a_step(bits, per_channel):
    w = weights()
    q, step, zero = quantise(w, bits, per_channel, symmetric=True)
    top = 2 ** (bits - 1) - 1
    assert q.min().item() >= -top and q.max().item() <= top
    assert torch.equal(q, q.round())
    assert torch.equal(zero, torch.zeros_like(zero))
    gap = (dequantise(q, step, zero) - w).abs()
    assert (gap <= step / 2 + 1e-7).all()


@pytest.mark.parametrize("bits", [8, 4])
def test_asymmetric_uses_levels_from_zero_and_keeps_zero_exact(bits):
    w = weights().abs() + 0.5  # everything on one side of zero
    q, step, zero = quantise(w, bits, per_channel=True, symmetric=False)
    assert q.min().item() == 0 and q.max().item() == 2**bits - 1
    gap = (dequantise(q, step, zero) - w).abs()
    assert (gap <= step * 0.5 + step * 0.5 + 1e-6).all()  # rounding w and rounding the zero point
    # The float 0.0 is one of the levels exactly, whatever the range.
    q0 = torch.round(torch.zeros_like(step) / step) + zero
    assert torch.equal(dequantise(q0, step, zero), torch.zeros_like(step))


def test_asymmetric_beats_symmetric_on_one_sided_values():
    w = weights().abs() + 0.5
    sym = (roundtrip(w, 4, symmetric=True) - w).norm()
    asym = (roundtrip(w, 4, symmetric=False) - w).norm()
    assert asym < sym / 2


def test_a_step_per_row_beats_one_step_when_a_row_has_an_outlier():
    w = weights()
    one = (roundtrip(w, 4, per_channel=False) - w).norm()
    rows = (roundtrip(w, 4, per_channel=True) - w).norm()
    assert rows < one
    # Rows other than the outlier's are untouched by it.
    other = torch.arange(w.shape[0]) != 3
    assert (roundtrip(w, 4)[other] != 0).float().mean() > 0.8
    assert (roundtrip(w, 4, per_channel=False)[other] != 0).float().mean() < 0.1


def test_groups_are_rows_cut_into_pieces():
    w = weights(out=8, inp=64)
    by_hand = torch.cat([roundtrip(w[:, i:i + 16], 4) for i in range(0, 64, 16)], dim=1)
    assert torch.equal(roundtrip(w, 4, group=16), by_hand)


def test_clip_saturates_the_largest_weights():
    w = weights()
    q, step, _ = quantise(w, 4, clip=0.5)
    assert q.abs().max().item() == 7
    assert torch.allclose(step, w.abs().amax(1, keepdim=True) * 0.5 / 7)
    per_row = torch.full((w.shape[0], 1), 0.5)
    assert torch.equal(roundtrip(w, 4, clip=per_row), roundtrip(w, 4, clip=0.5))


def test_pack4_round_trip_is_exact_and_halves_the_bytes():
    q = torch.randint(-7, 8, (10, 32)).to(torch.int8)
    packed = pack4(q)
    assert packed.dtype == torch.uint8 and packed.shape == (10, 16)
    assert torch.equal(unpack4(packed), q)


def test_fp8_levels():
    # 8 values from each power of two up to the next, and a gap that doubles with the binade.
    ladder = torch.linspace(1, 2, 10001)
    assert torch.equal(fp8_round(ladder).unique(), torch.arange(8, 17) / 8)
    ladder = torch.linspace(64, 128, 10001)
    assert torch.equal(fp8_round(ladder).unique(), torch.arange(8, 17) * 8.0)
    assert fp8_round(torch.tensor([1000.0, -1000.0])).tolist() == [448.0, -448.0]
    assert fp8_round(torch.tensor([2.0**-9, 2.0**-11])).tolist() == [2.0**-9, 0.0]
    x = torch.randn(1000) * 3
    assert torch.equal(fp8_round(fp8_round(x)), fp8_round(x))
    assert ((fp8_round(x) - x).abs() <= x.abs() / 16 + 2.0**-10).all()


def test_fp8_matches_the_built_in_type_if_this_build_has_it():
    x = torch.cat([torch.randn(4000) * 0.03, torch.randn(4000) * 5, torch.randn(100) * 300])
    try:
        built_in = x.to(torch.float8_e4m3fn).float()
    except (AttributeError, RuntimeError, TypeError):
        pytest.skip("this build cannot convert to the 8-bit float type")
    assert torch.equal(fp8_round(x), built_in)


@pytest.mark.parametrize("bits", [8, 4])
def test_quant_linear_gives_the_roundtrip_weights_and_stores_fewer_bytes(bits):
    torch.manual_seed(0)
    linear = nn.Linear(64, 24, bias=False)
    layer = QuantLinear(linear, bits)
    assert torch.allclose(layer.weight(), roundtrip(linear.weight.data, bits), atol=1e-7)
    x = torch.randn(5, 64)
    assert torch.allclose(layer(x), x @ roundtrip(linear.weight.data, bits).T, atol=1e-5)
    assert layer.q.numel() * layer.q.element_size() == 24 * 64 * bits // 8
    assert not list(layer.parameters())  # nothing left as a float matrix


def test_integer_multiply_equals_the_float_multiply_of_the_rounded_numbers():
    torch.manual_seed(0)
    W, a = torch.randn(12, 40) * 0.05, torch.randn(7, 40).abs()
    qW, step_W, _ = quantise(W, 8)
    qa, step_a, zero_a = quantise(a, 8, per_channel=False, symmetric=False)
    total = (qa - zero_a).to(torch.int32) @ qW.to(torch.int32).T  # exact whole numbers
    y_int = total.double() * step_a.double() * step_W.double().T
    a2 = dequantise(qa.double(), step_a.double(), zero_a.double())
    W2 = dequantise(qW.double(), step_W.double(), 0)
    y_float = a2 @ W2.T
    assert torch.allclose(y_int, y_float, rtol=1e-9, atol=1e-12)
    assert torch.allclose(y_int.float(), a @ W.T, atol=0.02)


def test_rounding_passes_the_gradient_straight_through():
    w = (torch.randn(6, 10) * 0.1).requires_grad_()
    seen = w + (roundtrip(w, 3) - w).detach()
    assert torch.equal(seen, roundtrip(w, 3))
    seen.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))
