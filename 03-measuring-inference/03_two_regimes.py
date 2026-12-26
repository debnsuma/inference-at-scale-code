"""Which limit does the real model run into? Prefill and decode give different answers.

A pass that carries S tokens does S * (2 operations per weight) of arithmetic, plus the
attention arithmetic, and reads the weights once however many tokens there are.
Dividing each by the time of the pass gives the operations per second and the bytes per
second the pass achieved, to compare with the two limits of this machine.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from roofline import compute_rate, flops_per_token, memory_bandwidth, weight_bytes
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT = 256  # tokens already in the cache for the decode step
PREFILL = [16, 128, 512, 2048, 8192]

bandwidth, compute = memory_bandwidth(), compute_rate()
device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
cfg = model.config
per_token, weights = flops_per_token(model), weight_bytes(model)
all_ids = tok(TEXT * 1000, return_tensors="pt").input_ids.to(device)


def timed(fn, *args, **kwargs):
    torch.cuda.synchronize()  # a GPU call returns before the work is done
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000


def report(kind, tokens, context, ms):
    # Attention: each new token is scored against `context` keys and blended with as many
    # values, across heads that together are hidden_size wide, in every layer.
    attention = 4 * cfg.num_hidden_layers * cfg.hidden_size * tokens * context
    flops = tokens * per_token + attention
    row = {"kind": kind, "tokens": tokens, "ms": ms, "intensity": flops / weights,
           "flops_per_s": flops / (ms / 1000), "bytes_per_s": weights / (ms / 1000)}
    row["compute_share"] = row["flops_per_s"] / compute
    row["memory_share"] = row["bytes_per_s"] / bandwidth
    label = "decode step, 1 token" if kind == "decode" else f"prefill, {tokens} tokens"
    print(f"{label}: {round(ms, 1)} ms, {round(row['flops_per_s'] / 1e12, 2)} TFLOP/s",
          f"({round(row['compute_share'] * 100, 2)}% of compute),",
          f"{round(row['bytes_per_s'] / 1e9)} GB/s",
          f"({round(row['memory_share'] * 100, 1)}% of bandwidth)")
    return row


print(f"{MODEL}: {round(weights / 1e9, 2)} GB of weights,",
      f"{round(per_token / 1e9, 2)} billion operations per token")
print(f"this machine: {round(compute / 1e12, 1)} TFLOP/s, {round(bandwidth / 1e9)} GB/s\n")

rows = []
with torch.no_grad():
    # Decode: one new token, everything earlier comes from the cache.
    out = model(all_ids[:, :CONTEXT], use_cache=True)
    times = []
    for _ in range(8):
        nxt = out.logits[:, -1:].argmax(-1)
        out, ms = timed(model, nxt, cache=out.cache, use_cache=True)
        times.append(ms)
    rows.append(report("decode", 1, CONTEXT, statistics.median(times[2:])))

    # Prefill: S tokens side by side in one pass.
    for S in PREFILL:
        times = [timed(model, all_ids[:, :S], use_cache=False)[1] for _ in range(5)]
        rows.append(report("prefill", S, S, statistics.median(times[1:])))

result = {"model": MODEL, "weights_bytes": weights, "flops_per_token": per_token,
          "vocab": cfg.vocab_size, "layers": cfg.num_hidden_layers,
          "bandwidth_bytes_per_s": bandwidth, "compute_flops_per_s": compute, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
