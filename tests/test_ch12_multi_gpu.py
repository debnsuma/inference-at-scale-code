"""Chapter 12: the split computations give the same answer as the unsplit ones. CPU only."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "12-multi-gpu-serving"))

from model import attention, forward, load_weights, mlp, rotation, take_shard  # noqa: E402
from moe import make_layer, moe_layer, route  # noqa: E402
from transformers import Qwen3Config, Qwen3ForCausalLM  # noqa: E402

D, HEADS, KV_HEADS, HEAD_DIM, HIDDEN = 64, 8, 4, 16, 96


def random_layer(seed=0):
    g = torch.Generator().manual_seed(seed)

    def r(*shape):
        return torch.randn(*shape, generator=g, dtype=torch.float64) / shape[-1] ** 0.5

    return {"norm1": r(D) + 1, "norm2": r(D) + 1, "q_norm": r(HEAD_DIM) + 1,
            "k_norm": r(HEAD_DIM) + 1, "Wq": r(HEADS * HEAD_DIM, D),
            "Wk": r(KV_HEADS * HEAD_DIM, D), "Wv": r(KV_HEADS * HEAD_DIM, D),
            "Wo": r(D, HEADS * HEAD_DIM),
            "Wgate": r(HIDDEN, D), "Wup": r(HIDDEN, D), "Wdown": r(D, HIDDEN)}


def test_plain_forward_matches_the_library():
    torch.manual_seed(0)
    config = Qwen3Config(hidden_size=D, intermediate_size=HIDDEN, num_hidden_layers=3,
                         num_attention_heads=HEADS, num_key_value_heads=KV_HEADS,
                         head_dim=HEAD_DIM, vocab_size=120,
                         rope_parameters={"rope_theta": 1_000_000, "rope_type": "default"})
    hf = Qwen3ForCausalLM(config).eval()
    hf.lm_head.weight = hf.model.embed_tokens.weight  # the real model shares these two
    layers, shared = load_weights("cpu", hf)
    ids = torch.randint(0, 120, (2, 9))
    with torch.no_grad():
        theirs = hf(ids).logits
        caches = [None] * 3
        prefill = forward(ids[:, :8], layers, shared, caches, torch.arange(8))
        step = forward(ids[:, 8:], layers, shared, caches, torch.tensor([8]))
    assert torch.allclose(prefill, theirs[:, 7], atol=1e-4, rtol=1e-4)
    assert torch.allclose(step, theirs[:, 8], atol=1e-4, rtol=1e-4)  # one token with the cache


@pytest.mark.parametrize("n", [1, 2, 4])
def test_shards_add_up_to_the_whole_layer(n):
    w = random_layer()
    x = torch.randn(2, 5, D, dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    pos = rotation(torch.arange(5), w, x.dtype)
    whole, _ = attention(x, w, None, pos)
    parts = [attention(x, take_shard(w, r, n), None, pos)[0] for r in range(n)]
    assert torch.allclose(sum(parts), whole, atol=1e-10, rtol=1e-10)
    parts = [mlp(x, take_shard(w, r, n)) for r in range(n)]
    assert torch.allclose(sum(parts), mlp(x, w), atol=1e-10, rtol=1e-10)


def test_shards_add_up_on_a_decode_step_and_split_the_cache():
    w, n = random_layer(), 2
    g = torch.Generator().manual_seed(2)
    x = torch.randn(1, 6, D, dtype=torch.float64, generator=g)
    new = torch.randn(1, 1, D, dtype=torch.float64, generator=g)
    old = rotation(torch.arange(6), w, x.dtype)
    now = rotation(torch.tensor([6]), w, x.dtype)
    _, cache = attention(x, w, None, old)
    whole, cache = attention(new, w, cache, now)
    total = 0
    for r in range(n):
        shard = take_shard(w, r, n)
        _, part_cache = attention(x, shard, None, old)
        part, part_cache = attention(new, shard, part_cache, now)
        total = total + part
        assert part_cache[0].shape == (1, KV_HEADS // n, 7, HEAD_DIM)  # its own heads only
        assert part_cache[0].numel() * n == cache[0].numel()
    assert torch.allclose(total, whole, atol=1e-10, rtol=1e-10)


def test_every_weight_lands_on_exactly_one_gpu():
    w, n = random_layer(), 4
    for name in ("Wq", "Wk", "Wv", "Wo", "Wgate", "Wup", "Wdown"):
        assert sum(take_shard(w, r, n)[name].numel() for r in range(n)) == w[name].numel()
    for name in ("Wq", "Wo", "Wdown"):
        dim = 1 if name in ("Wo", "Wdown") else 0
        joined = torch.cat([take_shard(w, r, n)[name] for r in range(n)], dim)
        assert torch.equal(joined, w[name])


def test_split_must_divide_the_key_value_heads():
    with pytest.raises(AssertionError):
        take_shard(random_layer(), 0, 8)  # 4 key and value heads cannot go to 8 GPUs


def test_moe_layer_matches_running_every_expert():
    router, experts = make_layer(D=32, hidden=48, experts=8)
    x = torch.randn(20, 32, generator=torch.Generator().manual_seed(3))
    chosen, weight = route(x, router, k=2)
    assert chosen.shape == (20, 2)
    assert torch.allclose(weight.sum(-1), torch.ones(20), atol=1e-6)
    dense = torch.zeros_like(x)
    for e, w in enumerate(experts):  # the slow way: every expert on every token, then mask
        y = F.silu(x @ w["Win"].T) @ w["Wout"].T
        dense += ((chosen == e) * weight).sum(-1, keepdim=True) * y
    assert torch.allclose(moe_layer(x, router, experts, k=2), dense, atol=1e-5, rtol=1e-5)
