"""How much of the prefill a cached prefix saves, as a function of how long the prefix is.

One prompt of S tokens is answered again and again. Each time a different share of it is
already in the tree. The time to the first token should fall with the tokens left to compute.
It does, with one exception, and the end of the script looks for the reason.
"""

import json
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F
from radix_cache import RadixCache
from serve import now, serve
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"
S = 4096
SHARES = [0, 0.125, 0.25, 0.5, 0.75, 1.0]  # part of the prompt that is already cached
REPEATS = 5

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
gen = torch.Generator().manual_seed(0)
# Random token ids: the time of a pass depends on its shape, not on what the text says.
ids = torch.randint(1000, 50000, (S,), generator=gen).tolist()


def median_ms(fn):
    times = []
    for _ in range(REPEATS):
        start = now()
        fn()
        times.append(now() - start)
    return statistics.median(times)


serve(model, RadixCache(10**9), ids[:256])  # warm up

rows = []
for share in SHARES:
    cached = round(S * share)
    times = []
    for _ in range(REPEATS):
        tree = RadixCache(budget=10**9)
        if cached:
            serve(model, tree, ids[:cached])  # an earlier request leaves the prefix behind
        first, hit, ttft = serve(model, tree, ids)
        times.append(ttft)
    ttft = statistics.median(times)
    computed = S - min(hit, S - 1)
    print(cached, "of", S, "tokens cached:", round(ttft, 1), "ms to the first token,",
          computed, "tokens computed")
    rows.append({"cached": cached, "computed": computed, "ttft_ms": ttft, "first": first})

same = len({r["first"] for r in rows}) == 1
print("the first token chosen is the same every time:", same)

# What a full hit still pays for: finding the prefix and joining its rows into one cache.
find_ms = median_ms(lambda: tree.gather(*tree.match(ids)))
print("finding", S, "cached tokens and joining their rows:", round(find_ms, 1), "ms")

held = sum(t.numel() * t.element_size() for node in tree.nodes() for K, V in node.kv
           for t in (K, V))
print("the tree holds", tree.tokens, "tokens in", round(held / 2**20), "MB:",
      round(held / tree.tokens / 1024), "KB per token")

# One attention call, two ways. Over a whole prompt the kernel is told "causal" and works the
# pattern out itself. Over the rest of a prompt, behind cached rows, the pattern has to be
# handed over as a mask of R * S entries, and the kernel that accepts a mask is a slower one.
H, d = model.config.num_attention_heads, model.config.head_dim
R = S - S // 4  # the rows left to compute when a quarter of the prompt is cached
q = torch.randn(1, H, S, d, device="cuda", dtype=torch.bfloat16)  # (1, H, S, d)
k = torch.randn(1, H, S, d, device="cuda", dtype=torch.bfloat16)
mask = torch.ones(R, S, dtype=torch.bool, device="cuda").tril(S - R)  # row i sees S - R + i + 1
whole_ms = median_ms(lambda: F.scaled_dot_product_attention(q, k, k, is_causal=True))
rest_ms = median_ms(lambda: F.scaled_dot_product_attention(q[:, :, -R:], k, k, attn_mask=mask))
print("one attention call over all", S, "rows, causal:", round(whole_ms, 2), "ms")
print("one attention call over the last", R, "rows, with a mask:", round(rest_ms, 2), "ms")

result = {"model": MODEL, "prompt_tokens": S, "rows": rows, "find_ms": find_ms,
          "same_first_token": same,
          "bytes_per_token": held / tree.tokens, "layers": model.config.num_hidden_layers,
          "kernel": {"rows": R, "whole_ms": whole_ms, "rest_ms": rest_ms}}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
