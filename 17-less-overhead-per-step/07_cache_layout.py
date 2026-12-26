"""A trap: the same step, compiled, with the cache laid out in two ways.

The cache of this chapter is one tensor for each layer. Stacking the layers into a single
tensor looks like a harmless tidying up, and the plain step does not care. The compiled
step does. The compiler first rewrites every in-place write as "make an updated copy",
and afterwards turns the copies it can back into in-place writes. A write into a whole
input tensor is turned back. A write into a slice of a larger tensor is not, and the
whole stacked cache is copied once for every layer.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from launches import compiler_works
from static_step import decode_step, fill_cache, new_cache, rope_table
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, S_MAX, B = 256, 512, 16

device = "cuda"
torch.set_grad_enabled(False)
if not compiler_works():
    raise SystemExit
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
prompt = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)  # (1, CONTEXT)

out = model(prompt.repeat(B, 1), use_cache=True)  # prefill B copies of the prompt
K, V = new_cache(model, B, S_MAX)  # two lists of L tensors, each (B, H_kv, S_MAX, d)
cos, sin = rope_table(model, S_MAX)
fill_cache(K, V, out.cache)
token = out.logits[:, -1].argmax(-1)  # (B,)
pos = torch.tensor([CONTEXT], device=device)
K_one, V_one = torch.stack(K), torch.stack(V)  # (L, B, H_kv, S_MAX, d): one tensor for all


def timed(fn):
    times = []
    for _ in range(23):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times[3:])


cache_gb = 2 * K_one.numel() * K_one.element_size() / 1e9
print("batch of", B, "| the cache holds", round(cache_gb, 2), "GB")
result = {"model": MODEL, "batch": B, "cache_bytes": 2 * K_one.numel() * K_one.element_size()}
for name, k, v in [("per_layer", K, V), ("stacked", K_one, V_one)]:
    plain = timed(lambda: decode_step(model, token, pos, k, v, cos, sin))  # noqa: B023
    compiled_step = torch.compile(decode_step, dynamic=False)
    compiled_step(model, token, pos, k, v, cos, sin)  # the first call compiles
    compiled = timed(lambda: compiled_step(model, token, pos, k, v, cos, sin))  # noqa: B023
    print(name, "cache | plain step:", round(plain, 1), "ms | compiled step:",
          round(compiled, 1), "ms")
    result[name] = {"eager_ms": plain, "compiled_ms": compiled}

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
