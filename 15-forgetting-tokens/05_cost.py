"""What a capped cache costs and saves as the conversation grows.

For each context length the script holds the cache two ways, every row or only the newest
BUDGET rows, and reports the bytes held and the time of one decode step. A decode step reads
every stored row of K and V once in every layer, so the bytes held are also the bytes read.
"""

import json
import time
from pathlib import Path

import torch
from eviction import cache_bytes
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
CONTEXTS = [1024, 4096, 16384]
BUDGET = 1024  # rows the capped cache may hold
STEPS = 16  # decode steps that are timed
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
cfg = model.config
L, H_kv, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim

text = (Path(__file__).parent / "document.txt").read_text()
ids = tok(text * 10, return_tensors="pt").input_ids[:, :max(CONTEXTS) + 1].to(device)


@torch.no_grad()
def measure(S, rows):
    cache = model(ids[:, :S], use_cache=True).cache  # prefill
    for layer in cache.layers:  # keep the newest rows only
        layer.keys = layer.keys[:, :, -rows:].clone()  # (1, H_kv, rows, d)
        layer.values = layer.values[:, :, -rows:].clone()
    held = cache_bytes(cache)
    assert held == 2 * L * H_kv * d * rows * 2  # the formula of chapter 2, with rows for S
    where = torch.tensor([[S]], device=device)
    times = []
    for _ in range(STEPS + 2):
        torch.cuda.synchronize()  # wait for the GPU before reading the clock
        start = time.perf_counter()
        model(ids[:, S:S + 1], cache=cache, position_ids=where, use_cache=True)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return held, sum(times[2:]) / STEPS  # the first two steps are warm-up


rows = []
for S in CONTEXTS:
    full_bytes, full_ms = measure(S, S)
    capped_bytes, capped_ms = measure(S, BUDGET)
    print("context of", S, "tokens")
    print("  every row kept:", round(full_bytes / 2**20), "MB held and read per step,",
          round(full_ms, 1), "ms per token")
    print("  newest", BUDGET, "rows kept:", round(capped_bytes / 2**20),
          "MB held and read per step,", round(capped_ms, 1), "ms per token")
    rows.append({"context": S, "full_bytes": full_bytes, "full_ms": full_ms,
                 "capped_bytes": capped_bytes, "capped_ms": capped_ms})

result = {"model": MODEL, "budget": BUDGET, "layers": L, "kv_heads": H_kv, "head_dim": d,
          "bytes_per_row": 2 * L * H_kv * d * 2, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
