"""Share key and value heads between query heads, and watch the cache shrink.

The same small model is built four times, always with 8 query heads, and with 8, 4, 2 and
then 1 key/value heads. Then the check that matters most: with nothing shared, the grouped
code computes exactly what ordinary multi-head attention computes.
"""

import json
from pathlib import Path

import torch
from gqa import Config, GroupedAttention, TinyGQA, cache_bytes, generate, plain_attention, untie

HEADS, TOKENS = 8, 64
rows = []
print("H =", HEADS, "query heads,", TOKENS, "tokens in the cache")
for kv_heads in [8, 4, 2, 1]:
    torch.manual_seed(0)
    cfg = Config(heads=HEADS, kv_heads=kv_heads)
    model = TinyGQA(cfg).eval()
    ids = torch.randint(0, cfg.vocab, (1, TOKENS))

    with torch.no_grad():
        _, cache = model(ids)
    K = cache[0][0]  # (B, H_kv, S, d)
    measured = cache_bytes(cache)
    # Chapter 2's formula: 2 (K and V) * L * H_kv * d * S * 4 bytes for a float32.
    formula = 2 * cfg.layers * kv_heads * cfg.head_dim * TOKENS * 4

    # Generating with the cache must still give the same tokens as generating without it.
    slow, _ = generate(model, ids[:, :8], 24, use_cache=False)
    fast, _ = generate(model, ids[:, :8], 24, use_cache=True)
    same = torch.equal(slow, fast)

    kv_weights = model.blocks[0].attn.W_k.weight.numel() + model.blocks[0].attn.W_v.weight.numel()
    print(f"H_kv = {kv_heads}: K is {tuple(K.shape)}, cache {measured} bytes, formula {formula}, "
          f"K and V weights {kv_weights}, same tokens: {same}")
    rows.append({"kv_heads": kv_heads, "k_shape": list(K.shape), "cache_bytes": measured,
                 "formula_bytes": formula, "kv_weights": kv_weights, "same_tokens": same})

# With H_kv = H there are no groups left. Is the grouped code then ordinary attention?
torch.manual_seed(1)
x = torch.randn(2, 16, 64)  # (B, S, D)
attn = GroupedAttention(Config(heads=HEADS, kv_heads=HEADS)).eval()
with torch.no_grad():
    grouped, _ = attn(x)
    plain = plain_attention(x, attn.W_q.weight, attn.W_k.weight, attn.W_v.weight,
                            attn.W_o.weight, HEADS)
gap_full = (grouped - plain).abs().max().item()
print("\nH_kv = 8: largest gap between grouped and plain multi-head attention:", gap_full)

# With H_kv < H, grouped attention is plain attention whose heads share K and V weights.
attn = GroupedAttention(Config(heads=HEADS, kv_heads=2)).eval()
with torch.no_grad():
    grouped, _ = attn(x)
    plain = plain_attention(x, attn.W_q.weight, untie(attn.W_k.weight, 2, HEADS),
                            untie(attn.W_v.weight, 2, HEADS), attn.W_o.weight, HEADS)
gap_tied = (grouped - plain).abs().max().item()
print("H_kv = 2: largest gap to plain attention with each K, V head copied 4 times:", gap_tied)

result = {"heads": HEADS, "tokens": TOKENS, "rows": rows, "gap_full": gap_full,
          "gap_tied": gap_tied}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
