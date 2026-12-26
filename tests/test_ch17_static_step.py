"""CPU-only checks for the chapter on overhead: the hand-written decode step with a fixed
cache must compute what the library's step computes."""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "17-less-overhead-per-step"))

from static_step import decode_step, fill_cache, new_cache, rms_norm, rope_table  # noqa: E402

PROMPT, S_MAX, STEPS = 10, 24, 6


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=101, hidden_size=64, intermediate_size=160, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    return Qwen3ForCausalLM(cfg).eval()


def prefill(model, B):
    ids = torch.randint(0, 101, (B, PROMPT), generator=torch.Generator().manual_seed(1))
    out = model(ids, use_cache=True)
    K, V = new_cache(model, B, S_MAX)
    assert fill_cache(K, V, out.cache) == PROMPT
    return out, K, V


@torch.no_grad()
@pytest.mark.parametrize("B", [1, 3])
def test_static_step_matches_the_library(model, B):
    out, K, V = prefill(model, B)
    cos, sin = rope_table(model, S_MAX)
    token = out.logits[:, -1].argmax(-1)
    for step in range(STEPS):
        out = model(token[:, None], cache=out.cache, use_cache=True)
        mine = decode_step(model, token, torch.tensor([PROMPT + step]), K, V, cos, sin)
        assert torch.allclose(mine, out.logits[:, -1], atol=1e-4, rtol=1e-4)
        assert torch.equal(mine.argmax(-1), out.logits[:, -1].argmax(-1))
        token = mine.argmax(-1)
    # The fixed cache now holds exactly the rows the library's growing cache holds.
    S = PROMPT + STEPS
    for i, layer in enumerate(out.cache.layers):
        assert torch.allclose(K[i][:, :, :S], layer.keys, atol=1e-5)
        assert torch.allclose(V[i][:, :, :S], layer.values, atol=1e-5)
        assert torch.equal(K[i][:, :, S:], torch.zeros_like(K[i][:, :, S:]))


@torch.no_grad()
def test_empty_slots_cannot_change_the_answer(model):
    out, K, V = prefill(model, 1)
    cos, sin = rope_table(model, S_MAX)
    token, pos = out.logits[:, -1].argmax(-1), torch.tensor([PROMPT])
    clean = decode_step(model, token, pos, [k.clone() for k in K], [v.clone() for v in V],
                        cos, sin)
    for k, v in zip(K, V, strict=True):
        k[:, :, PROMPT + 1:] = 1e3  # rubbish in the slots that are not filled yet
        v[:, :, PROMPT + 1:] = -1e3
    dirty = decode_step(model, token, pos, K, V, cos, sin)
    assert torch.equal(clean, dirty)


@torch.no_grad()
def test_one_tensor_for_all_layers_gives_the_same_answer(model):
    # The step indexes the cache by layer, so a single stacked tensor works as well.
    out, K, V = prefill(model, 2)
    cos, sin = rope_table(model, S_MAX)
    token, pos = out.logits[:, -1].argmax(-1), torch.tensor([PROMPT])
    stacked = decode_step(model, token, pos, torch.stack(K), torch.stack(V), cos, sin)
    assert torch.equal(stacked, decode_step(model, token, pos, K, V, cos, sin))


def test_grouped_queries_equal_repeated_keys():
    # Two query heads per key head: G queries against shared keys give the same result as
    # copying the keys once per query head.
    torch.manual_seed(0)
    B, H_kv, G, S, d = 2, 3, 2, 7, 8
    q = torch.randn(B, H_kv * G, d)
    K, V = torch.randn(B, H_kv, S, d), torch.randn(B, H_kv, S, d)
    shared = F.scaled_dot_product_attention(q.view(B, H_kv, G, d), K, V).reshape(B, H_kv * G, d)
    copied = F.scaled_dot_product_attention(q[:, :, None], K.repeat_interleave(G, dim=1),
                                            V.repeat_interleave(G, dim=1))[:, :, 0]
    assert torch.allclose(shared, copied, atol=1e-6)


def test_fused_attention_is_the_same_arithmetic():
    torch.manual_seed(0)
    q, K, V = torch.randn(4, 1, 16), torch.randn(4, 9, 16), torch.randn(4, 9, 16)
    visible = (torch.arange(9) <= 5)[None]
    scores = q @ K.transpose(-1, -2) / 16**0.5
    scores = scores.masked_fill(~visible, float("-inf"))
    by_hand = torch.softmax(scores, dim=-1) @ V
    fused = F.scaled_dot_product_attention(q, K, V, attn_mask=visible)
    assert torch.allclose(by_hand, fused, atol=1e-6)


def test_rms_norm_gives_unit_mean_square():
    x = torch.randn(5, 32) * 7
    y = rms_norm(x, torch.ones(32))
    assert torch.allclose(y.pow(2).mean(-1), torch.ones(5), atol=1e-4)
