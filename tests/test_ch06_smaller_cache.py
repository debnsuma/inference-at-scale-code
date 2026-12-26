"""Chapter 6: shared key/value heads and a low-bit cache. No GPU and no download needed."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "06-smaller-cache"))

from gqa import (  # noqa: E402
    Config,
    GroupedAttention,
    TinyGQA,
    cache_bytes,
    formula_bytes,
    generate,
    plain_attention,
    untie,
)
from kvquant import (  # noqa: E402
    QuantisedCache,
    dequantise,
    pack4,
    q_max,
    quantise,
    random_rotation,
    unpack4,
)

# ---------------------------------------------------------------- shared heads


def test_grouped_with_all_heads_is_plain_attention():
    torch.manual_seed(0)
    cfg = Config(heads=8, kv_heads=8)
    attn = GroupedAttention(cfg).eval()
    x = torch.randn(3, 11, cfg.width)
    with torch.no_grad():
        grouped, _ = attn(x)
        plain = plain_attention(x, attn.W_q.weight, attn.W_k.weight, attn.W_v.weight,
                                attn.W_o.weight, cfg.heads)
    assert torch.allclose(grouped, plain, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kv_heads", [4, 2, 1])
def test_grouped_is_plain_attention_with_tied_weights(kv_heads):
    torch.manual_seed(0)
    cfg = Config(heads=8, kv_heads=kv_heads)
    attn = GroupedAttention(cfg).eval()
    x = torch.randn(2, 9, cfg.width)
    with torch.no_grad():
        grouped, _ = attn(x)
        plain = plain_attention(x, attn.W_q.weight, untie(attn.W_k.weight, kv_heads, 8),
                                untie(attn.W_v.weight, kv_heads, 8), attn.W_o.weight, 8)
    assert torch.allclose(grouped, plain, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("kv_heads", [8, 4, 2, 1])
def test_cache_shape_and_bytes_follow_kv_heads(kv_heads):
    torch.manual_seed(0)
    cfg = Config(heads=8, kv_heads=kv_heads)
    model = TinyGQA(cfg).eval()
    with torch.no_grad():
        _, cache = model(torch.randint(0, cfg.vocab, (1, 13)))
    assert cache[0][0].shape == (1, kv_heads, 13, cfg.head_dim)
    assert cache_bytes(cache) == formula_bytes(cfg.layers, kv_heads, cfg.head_dim, 13, 4)


@pytest.mark.parametrize("kv_heads", [8, 4, 2, 1])
def test_cached_generation_matches_uncached(kv_heads):
    torch.manual_seed(0)
    cfg = Config(heads=8, kv_heads=kv_heads)
    model = TinyGQA(cfg).eval()
    prompt = torch.randint(0, cfg.vocab, (2, 6))
    slow, _ = generate(model, prompt, 20, use_cache=False)
    fast, cache = generate(model, prompt, 20, use_cache=True)
    assert torch.equal(slow, fast)
    assert cache[0][0].shape[2] == 6 + 20


def test_kv_heads_must_divide_heads():
    with pytest.raises(AssertionError):
        GroupedAttention(Config(heads=8, kv_heads=3))


# ---------------------------------------------------------------- low-bit storage


@pytest.mark.parametrize("bits", [8, 4])
def test_quantise_stays_in_range_and_error_is_half_a_step(bits):
    torch.manual_seed(0)
    x = torch.randn(5, 7, 64)
    q, scale = quantise(x, bits)
    assert q.dtype == torch.int8 and q.abs().max().item() <= q_max(bits)
    assert scale.shape == (5, 7, 1)
    # Rounding moves a value by at most half a step. The float16 scale adds a little.
    worst = (dequantise(q, scale) - x).abs() / scale.float()
    assert worst.max().item() <= 0.5 + 1e-2


def test_pack4_round_trip_is_exact():
    q = torch.randint(-7, 8, (2, 3, 5, 16), dtype=torch.int8)
    packed = pack4(q)
    assert packed.dtype == torch.uint8 and packed.shape == (2, 3, 5, 8)
    assert torch.equal(unpack4(packed), q)


def test_rotation_is_orthogonal_and_keeps_dot_products():
    R = random_rotation(32, seed=3).double()
    assert torch.allclose(R @ R.T, torch.eye(32, dtype=torch.float64), atol=1e-6)
    torch.manual_seed(0)
    a, b = torch.randn(32, dtype=torch.float64), torch.randn(32, dtype=torch.float64)
    assert torch.allclose((a @ R) @ (b @ R), a @ b, atol=1e-6, rtol=1e-6)
    assert torch.equal(random_rotation(32, seed=3), random_rotation(32, seed=3))


def test_rotation_rescues_a_vector_with_one_outlier():
    torch.manual_seed(0)
    x = torch.randn(128)
    x[50] = 150.0  # one channel far above the rest, as in real keys
    R = random_rotation(128)
    q, scale = quantise(x, 4)
    assert int((q == 0).sum()) == 127  # everything but the outlier is stored as zero
    plain = dequantise(q, scale)
    qr, sr = quantise(x @ R, 4)
    assert int((qr == 0).sum()) < 64
    rotated = dequantise(qr, sr) @ R.T
    # The outlier itself is stored exactly without rotation, so compare the other entries.
    rest = torch.arange(128) != 50
    assert (plain - x)[rest].norm().item() == pytest.approx(x[rest].norm().item(), rel=1e-4)
    assert (rotated - x).norm() / x.norm() < 0.2


def pairs(layers, tokens, kv_heads=2, d=16):
    return [(torch.randn(1, kv_heads, tokens, d), torch.randn(1, kv_heads, tokens, d))
            for _ in range(layers)]


def test_cache_at_16_bits_returns_what_was_written():
    torch.manual_seed(0)
    first, more = pairs(3, 5), pairs(3, 1)
    cache = QuantisedCache(3, 16, 16)
    cache.write(first)
    cache.write(more)
    for (K, V), (k0, v0), (k1, v1) in zip(cache.read(torch.float32), first, more, strict=True):
        assert torch.equal(K, torch.cat([k0, k1], dim=2))
        assert torch.equal(V, torch.cat([v0, v1], dim=2))
    assert cache.nbytes() == 2 * 3 * 2 * 16 * 6 * 4  # float32 rows are kept as float32


@pytest.mark.parametrize("key_bits,value_bits,per_vector", [(8, 8, 18 + 18), (4, 4, 10 + 10),
                                                            (8, 4, 18 + 10)])
def test_cache_bytes_count_integers_and_scales(key_bits, value_bits, per_vector):
    torch.manual_seed(0)
    cache = QuantisedCache(3, key_bits, value_bits, random_rotation(16))
    cache.write(pairs(3, 5))
    cache.write(pairs(3, 1))
    # d = 16 values take 16 bytes at 8 bits or 8 bytes at 4 bits, plus a 2-byte scale.
    assert cache.nbytes() == 3 * 2 * 6 * per_vector
    K, V = cache.read(torch.float32)[0]
    assert K.shape == V.shape == (1, 2, 6, 16)


def test_writing_row_by_row_equals_writing_at_once():
    torch.manual_seed(0)
    data = pairs(2, 6)
    R = random_rotation(16)
    whole, steps = QuantisedCache(2, 4, 4, R), QuantisedCache(2, 4, 4, R)
    whole.write(data)
    for t in range(6):
        steps.write([(k[:, :, t:t + 1], v[:, :, t:t + 1]) for k, v in data])
    for (Ka, Va), (Kb, Vb) in zip(whole.read(torch.float32), steps.read(torch.float32),
                                  strict=True):
        assert torch.allclose(Ka, Kb, atol=1e-6) and torch.allclose(Va, Vb, atol=1e-6)


def test_more_bits_means_less_error():
    torch.manual_seed(0)
    data = pairs(1, 32, d=64)
    errors = []
    for bits in (4, 8, 16):
        cache = QuantisedCache(1, bits, bits)
        cache.write(data)
        K, _ = cache.read(torch.float32)[0]
        errors.append(((K - data[0][0]).norm() / data[0][0].norm()).item())
    assert errors[0] > errors[1] > errors[2] == 0.0
    assert errors[1] < 0.02 and errors[0] < 0.25
