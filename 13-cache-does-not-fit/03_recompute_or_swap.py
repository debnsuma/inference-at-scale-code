"""What it costs to bring one preempted sequence back: compute its cache again, or copy it.

For a real model and contexts of three lengths, time the two ways of getting a KV cache back
onto the GPU. Recompute is a prefill of the whole context. Swap is a copy of the cache bytes
from host memory, measured twice: with ordinary host memory, and with pinned host memory
that was set aside before the clock started.
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()


def best_ms(fn, tries=3):
    """The fastest of a few tries, in milliseconds, and what the last try returned."""
    times = []
    for _ in range(tries):
        torch.cuda.synchronize()  # wait for the GPU before reading the clock
        start = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return min(times), out


rows = []
with torch.no_grad():
    model(tok(TEXT, return_tensors="pt").input_ids.to("cuda"))  # warm up
    for S in [512, 2048, 8192]:
        ids = tok(TEXT * 1000, return_tensors="pt").input_ids[:, :S].to("cuda")  # (1, S)

        # Recompute: the whole context through the model again.
        recompute, out = best_ms(lambda ids=ids: model(ids, use_cache=True))
        cache = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
        size = sum(t.numel() * t.element_size() for t in cache)  # 2 * L tensors of (1, H_kv, S, d)

        # Swap through ordinary host memory, allocated at the moment it is needed.
        out_plain, host = best_ms(lambda cache=cache: [t.cpu() for t in cache])
        in_plain, back = best_ms(lambda host=host: [t.to("cuda") for t in host])
        exact = all(torch.equal(a, b) for a, b in zip(cache, back, strict=True))

        # Swap through pinned host memory: pages the system promises not to move, so the
        # GPU can read and write them directly. Allocated once, before the clock starts.
        pinned = [torch.empty(t.shape, dtype=t.dtype).pin_memory() for t in cache]
        out_pinned, _ = best_ms(lambda cache=cache, pinned=pinned:
                                [p.copy_(t) for p, t in zip(pinned, cache, strict=True)])
        in_pinned, back = best_ms(lambda pinned=pinned: [p.to("cuda") for p in pinned])
        exact = exact and all(torch.equal(a, b) for a, b in zip(cache, back, strict=True))

        rate = size / 2**30 / (in_pinned / 1000)
        print("context of", S, "tokens: a cache of", round(size / 2**20), "MB")
        print("  recompute (a prefill):", round(recompute, 1), "ms")
        print("  swap, ordinary memory:", round(out_plain, 1), "ms out,", round(in_plain, 1),
              "ms in")
        print("  swap, pinned memory:", round(out_pinned, 1), "ms out,", round(in_pinned, 1),
              "ms in, which is", round(rate, 1), "GB/s")
        print("  the cache that came back is identical:", exact)
        rows.append({"tokens": S, "bytes": size, "recompute_ms": recompute, "exact": exact,
                     "out_plain_ms": out_plain, "in_plain_ms": in_plain,
                     "out_pinned_ms": out_pinned, "in_pinned_ms": in_pinned,
                     "in_pinned_gb_s": rate})
        del out, cache, host, back, pinned

Path(__file__).with_suffix(".json").write_text(json.dumps({"model": MODEL, "rows": rows}, indent=2))
