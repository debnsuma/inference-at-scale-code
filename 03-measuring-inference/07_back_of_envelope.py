"""Predict the time of a decode step from numbers measured separately, then compare.

    step time = overhead + max(bytes moved / memory bandwidth,
                               B * operations per token / compute rate)

Every input is measured here before the batch is timed: the two limits of the machine,
the size of the model, and the fixed overhead of a step (the step time of a tiny twin).
"""

import copy
import json
import statistics
import time
from pathlib import Path

import torch
from roofline import (
    compute_rate,
    flops_per_token,
    memory_bandwidth,
    predict_step_ms,
    weight_bytes,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
BATCHES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
CONTEXT, STEPS = 64, 24

bandwidth, compute = memory_bandwidth(), compute_rate()
device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
prompt = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)
weights, per_token = weight_bytes(model), flops_per_token(model)


@torch.no_grad()
def decode_step(m, ids):
    """Median time of a decode step of model m in ms, and the bytes of its KV cache."""
    out = m(ids, use_cache=True)
    nxt = out.logits[:, -1:].argmax(-1)
    times = []
    for _ in range(STEPS + 3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = m(nxt, cache=out.cache, use_cache=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    cache_bytes = sum(t.numel() * t.element_size()
                      for layer in out.cache.layers for t in (layer.keys, layer.values))
    return statistics.median(times[3:]), cache_bytes


# Fixed overhead: the same step in a twin with almost nothing to compute.
small = copy.deepcopy(model.config)
small.hidden_size, small.intermediate_size, small.vocab_size = 64, 192, 1024
small.num_attention_heads, small.num_key_value_heads, small.head_dim = 4, 2, 16
twin = type(model)(small).to(device, torch.bfloat16).eval()
decode_step(model, prompt)  # warm up
overhead, _ = decode_step(twin, prompt % small.vocab_size)

print(f"weights to read: {round(weights / 1e9, 2)} GB at {round(bandwidth / 1e9)} GB/s")
print(f"work per token: {round(per_token / 1e9, 2)} GFLOP at {round(compute / 1e12, 1)} TFLOP/s")
print(f"fixed overhead: {round(overhead, 1)} ms\n")
print("step time = overhead + max(memory, compute), all in ms")

rows = []
for B in BATCHES:
    measured, cache_bytes = decode_step(model, prompt.repeat(B, 1))
    # The cache used here grows by copying. Every step reads the stored keys and values,
    # writes them into a longer tensor, and then attention reads them: three trips.
    moved = weights + 3 * cache_bytes
    predicted, memory_ms, compute_ms = predict_step_ms(B, moved, per_token, bandwidth,
                                                       compute, overhead)
    print(f"B = {B}: {round(overhead, 1)} + max({round(memory_ms, 1)}, {round(compute_ms, 1)})",
          f"= {round(predicted, 1)} predicted, {round(measured, 1)} measured")
    rows.append({"batch": B, "ms": predicted, "overhead_ms": overhead, "memory_ms": memory_ms,
                 "compute_ms": compute_ms, "measured_ms": measured,
                 "ratio": measured / predicted})

result = {"model": MODEL, "weights_bytes": weights, "flops_per_token": per_token,
          "bandwidth_bytes_per_s": bandwidth, "compute_flops_per_s": compute,
          "overhead_ms": overhead, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
