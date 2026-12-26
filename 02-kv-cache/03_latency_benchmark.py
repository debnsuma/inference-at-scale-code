"""Time each generated token of a real model, with and without the KV cache.

Without the cache every step reprocesses the whole context, so a token costs more the
longer the context is. With it, a step processes one position.
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
STEPS = 32

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()


def now():
    torch.cuda.synchronize()  # wait for the GPU before reading the clock
    return time.perf_counter() * 1000


@torch.no_grad()
def decode_without_cache(ids):
    times = []
    for _ in range(STEPS):
        start = now()
        out = model(ids, use_cache=False)  # all S positions again
        times.append(now() - start)
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)  # the context grows by one
    return sum(times) / len(times)


@torch.no_grad()
def decode_with_cache(ids):
    out = model(ids, use_cache=True)  # the prompt, once
    times = []
    for _ in range(STEPS):
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        start = now()
        out = model(next_id, cache=out.cache, use_cache=True)  # 1 position
        times.append(now() - start)
    return sum(times) / len(times)


warm = tok(TEXT, return_tensors="pt").input_ids.to("cuda")
decode_without_cache(warm)
decode_with_cache(warm)

rows = []
for S in [256, 1024, 2048, 4096, 8192]:
    ids = tok(TEXT * 1000, return_tensors="pt").input_ids[:, :S].to("cuda")  # (1, S)
    slow = decode_without_cache(ids)
    fast = decode_with_cache(ids)
    print("context of", S, "tokens")
    print("  without the cache:", round(slow, 1), "ms per token")
    print("  with the cache:", round(fast, 1), "ms per token")
    print("  speedup:", round(slow / fast, 1))
    rows.append({"context": S, "no_cache_mean_ms": slow, "cache_mean_ms": fast,
                 "speedup": slow / fast})

Path(__file__).with_suffix(".json").write_text(json.dumps({"model": MODEL, "rows": rows}, indent=2))
