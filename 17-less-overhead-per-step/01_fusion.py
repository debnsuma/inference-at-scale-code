"""The same arithmetic in fewer kernels.

Two small pieces of a decode step, each done twice:
    1. a normalisation, as PyTorch runs it line by line, and compiled into fused kernels
    2. attention for one new token, written out by hand, and as the one fused call
       `scaled_dot_product_attention`
The tensors are tiny, so the time of each version is almost purely the cost of launching.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from launches import compiler_works, count_kernels
from static_step import rms_norm

D, H, d, S = 2048, 16, 128, 256  # the sizes of Qwen3-1.7B, 256 tokens in the cache
device = "cuda"
torch.manual_seed(0)
if not compiler_works():
    raise SystemExit


def microseconds(fn, repeats=300):
    fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        fn()
    torch.cuda.synchronize()  # wait for the GPU before reading the clock
    return (time.perf_counter() - start) / repeats * 1e6


def attention_by_hand(q, K, V, visible):
    scores = q @ K.transpose(-1, -2) / d**0.5  # (H, 1, S)
    scores = scores.masked_fill(~visible, float("-inf"))  # hide the empty slots
    weights = torch.softmax(scores, dim=-1)
    return weights @ V  # (H, 1, d)


def attention_fused(q, K, V, visible):
    return F.scaled_dot_product_attention(q, K, V, attn_mask=visible)


x = torch.randn(1, D, device=device, dtype=torch.bfloat16)  # one token
weight = torch.ones(D, device=device, dtype=torch.bfloat16)
q = torch.randn(H, 1, d, device=device, dtype=torch.bfloat16)  # one query per head
K = torch.randn(H, S, d, device=device, dtype=torch.bfloat16)
V = torch.randn(H, S, d, device=device, dtype=torch.bfloat16)
visible = (torch.arange(S, device=device) <= 200)[None]  # (1, S)

rms_norm_compiled = torch.compile(rms_norm)
rms_norm_compiled(x, weight)  # the first call compiles

versions = {
    "norm_eager": lambda: rms_norm(x, weight),
    "norm_compiled": lambda: rms_norm_compiled(x, weight),
    "attention_by_hand": lambda: attention_by_hand(q, K, V, visible),
    "attention_fused": lambda: attention_fused(q, K, V, visible),
}
result = {}
with torch.no_grad():
    for name, fn in versions.items():
        result[name] = {"kernels": count_kernels(fn), "us": microseconds(fn)}
        print(name, "|", result[name]["kernels"], "kernels |", round(result[name]["us"]),
              "microseconds")

    same_norm = torch.allclose(rms_norm(x, weight).float(), rms_norm_compiled(x, weight).float(),
                               atol=1e-2)
    same_attention = torch.allclose(attention_by_hand(q, K, V, visible).float(),
                                    attention_fused(q, K, V, visible).float(), atol=2e-2)
print("same results:", same_norm and same_attention)
result["same"] = bool(same_norm and same_attention)

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
