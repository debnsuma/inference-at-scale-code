"""Prefill and decode want different things from a GPU. Measure what a bigger batch buys each.

Prefill: B prompts of 2,048 tokens in one pass. Decode: one new token for each of B
sequences that already have 512 tokens of context. For both, count tokens per second.

    uv run python 11-prefill-decode-split/01_two_phases.py
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
PROMPT, CONTEXT = 2048, 512

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
ids = tok(TEXT * 400, return_tensors="pt").input_ids.to("cuda")


@torch.no_grad()
def timed(fn):
    fn()  # warm up this shape
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / 3


print("prefill:", PROMPT, "tokens per prompt")
prefill = []
for B in [1, 2, 4, 8]:
    batch = ids[:, :PROMPT].repeat(B, 1)  # (B, S)
    ms = timed(lambda batch=batch: model(batch, use_cache=True))
    rate = B * PROMPT / ms * 1000
    print(" ", B, "in one pass:", round(ms), "ms,", round(rate), "tokens/s")
    prefill.append({"batch": B, "ms": ms, "tokens_per_s": rate})

print("decode: one new token each,", CONTEXT, "tokens of context")
decode = []
for B in [1, 4, 16, 64]:
    with torch.no_grad():
        out = model(ids[:, :CONTEXT].repeat(B, 1), use_cache=True)
    nxt = out.logits[:, -1].argmax(-1, keepdim=True)  # (B, 1)
    cache_gb = sum(t.numel() * t.element_size() for layer in out.cache.layers
                   for t in (layer.keys, layer.values)) / 2**30
    ms = timed(lambda nxt=nxt, out=out: model(nxt, cache=out.cache, use_cache=True))
    rate = B / ms * 1000
    print(" ", B, "in one pass:", round(ms, 1), "ms,", round(rate), "tokens/s,",
          round(cache_gb, 2), "GB of cache held")
    decode.append({"batch": B, "ms": ms, "tokens_per_s": rate, "cache_gb": cache_gb})

for name, rows in (("prefill", prefill), ("decode", decode)):
    gain = rows[-1]["tokens_per_s"] / rows[0]["tokens_per_s"]
    print(name, "at a batch of", rows[-1]["batch"], "does", round(gain, 1),
          "times the tokens per second of a batch of 1")
result = {"model": MODEL, "prompt": PROMPT, "context": CONTEXT, "prefill": prefill,
          "decode": decode}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
