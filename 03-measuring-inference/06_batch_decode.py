"""Decode B sequences in one pass and time the step, for B from 1 to 256.

Every sequence gets its own next token out of the same pass, so a step at batch B
produces B tokens. If the step takes barely longer than at B = 1, the extra tokens
were close to free.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
CONTEXT, STEPS = 64, 24

device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
prompt = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)


@torch.no_grad()
def time_decode(batch):
    # B sequences, each with CONTEXT tokens already read. They hold the same text
    # here, which changes nothing about the time: the work depends on shapes.
    ids = prompt.repeat(batch, 1)  # (B, S)
    out = model(ids, use_cache=True)  # prefill fills B caches
    nxt = out.logits[:, -1:].argmax(-1)  # (B, 1): a token for each
    for _ in range(3):  # warm up at this shape
        out = model(nxt, cache=out.cache, use_cache=True)
    times = []
    for _ in range(STEPS):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = model(nxt, cache=out.cache, use_cache=True)  # B tokens in, B tokens out
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    step_ms = statistics.median(times)
    tokens_per_s = batch * 1000 / step_ms  # all sequences together
    cache_bytes = sum(t.numel() * t.element_size()
                      for layer in out.cache.layers for t in (layer.keys, layer.values))
    return {"batch": batch, "step_ms": step_ms, "tokens_per_s": tokens_per_s,
            "cache_bytes": cache_bytes}


time_decode(1)  # warm up the model itself
print(f"{MODEL}, {CONTEXT} tokens of context per sequence")
rows = []
for B in BATCHES:
    row = time_decode(B)
    rows.append(row)
    print(f"B = {B}: one step {round(row['step_ms'], 1)} ms,",
          f"{round(row['tokens_per_s'])} tokens/s from the GPU,",
          f"{round(1000 / row['step_ms'], 1)} tokens/s for each sequence")

gain = rows[-1]["tokens_per_s"] / rows[0]["tokens_per_s"]
slower = rows[-1]["step_ms"] / rows[0]["step_ms"]
print(f"\n{BATCHES[-1]} sequences together: {round(gain)} times the tokens per second,",
      f"and a step takes {round(slower, 2)} times as long.")
result = {"model": MODEL, "context": CONTEXT, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
