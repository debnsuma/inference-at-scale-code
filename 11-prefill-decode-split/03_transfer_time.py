"""How long does the cache take to cross from one GPU to another, and is that worth it?

For each prompt length: the time to compute the cache (prefill) and the time to copy it, three
ways. A copy that takes longer than the prefill is a bad trade: the second GPU could have
computed the cache itself.

    uv run python 11-prefill-decode-split/03_transfer_time.py
"""

import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "

if torch.cuda.device_count() < 2:
    print(f"This script needs at least 2 GPUs; this machine has {torch.cuda.device_count()}.")
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda:0").eval()


def timed(fn, repeats=5):
    fn()  # warm up
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times)


rows = []
for S in [256, 1024, 2048, 4096, 8192]:
    ids = tok(TEXT * 1000, return_tensors="pt").input_ids[:, :S].to("cuda:0")
    with torch.no_grad():
        prefill_ms = timed(lambda ids=ids: model(ids, use_cache=True), repeats=3)
        out = model(ids, use_cache=True)
    # The cache as a plain list: K and V of every layer, 2 * L tensors of (1, H_kv, S, d).
    cache = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
    nbytes = sum(t.numel() * t.element_size() for t in cache)
    packed = torch.stack(cache)  # (2 * L, 1, H_kv, S, d): the same bytes as one tensor

    direct = timed(lambda c=cache: [t.to("cuda:1") for t in c])  # GPU to GPU, tensor by tensor
    one_piece = timed(lambda p=packed: p.to("cuda:1"))  # GPU to GPU, one copy
    via_host = timed(lambda c=cache: [t.cpu().to("cuda:1") for t in c])  # through main memory

    print(S, "tokens:", round(nbytes / 2**20), "MB of cache, prefill", round(prefill_ms, 1), "ms")
    print("  GPU to GPU:", round(direct, 2), "ms")
    print("  GPU to GPU as one tensor:", round(one_piece, 2), "ms,",
          round(nbytes / 2**30 / one_piece * 1000), "GB/s")
    print("  through the host's memory:", round(via_host, 1), "ms,",
          round(nbytes / 2**30 / via_host * 1000, 1), "GB/s")
    print("  the copy is", round(100 * direct / prefill_ms, 1), "% of the prefill it carries")
    rows.append({"tokens": S, "bytes": nbytes, "prefill_ms": prefill_ms, "direct_ms": direct,
                 "one_piece_ms": one_piece, "via_host_ms": via_host})
    del out, cache, packed

# Prefill is itself a source of cache bytes. A link slower than this loses to recomputing.
rate = rows[-1]["bytes"] / 2**30 / rows[-1]["prefill_ms"] * 1000
print("prefill writes cache at", round(rate, 1), "GB/s at", rows[-1]["tokens"], "tokens")
result = {"model": MODEL, "tensors": 2 * model.config.num_hidden_layers, "rows": rows,
          "prefill_gb_per_s": rate}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
