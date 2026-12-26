"""Serve real tokens from both memory managers and check that nobody's answer changed.

A small transformer with random weights answers the same 600 requests twice, once with slabs
and once with blocks on demand, out of the same pool. The answers must match token for token,
and a sample is also checked against the same request generated alone. What differs is how
many decode passes the whole line of requests takes, and so how long it takes.
"""

import json
import time
from pathlib import Path

import torch
from kv_server import PagedMemory, SlabMemory, prompt_ids, serve, workload
from paged_gpt import Config, PagedGPT, generate_contiguous

BLOCK_SIZE, POOL_BLOCKS = 16, 512
REQUESTS, SCALE = 600, 1 / 8  # the lengths of 01_slab_waste.py, shrunk to suit a small model

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
# Wide and deep enough that a pass through the model, not the bookkeeping, takes the time.
model = PagedGPT(Config(width=256, heads=8, layers=6, max_len=2048)).to(device).eval()
requests = workload(REQUESTS, scale=SCALE)

runs = {}
for name, memory_class in (("slab", SlabMemory), ("paged", PagedMemory)):
    # Warm up the GPU before the clock starts.
    serve(requests[:20], memory_class(model.new_pool(POOL_BLOCKS, BLOCK_SIZE)), model)
    memory = memory_class(model.new_pool(POOL_BLOCKS, BLOCK_SIZE))
    start = time.perf_counter()
    run = serve(requests, memory, model)  # serve() waits for the GPU around every pass
    run["seconds"] = time.perf_counter() - start
    run["decode_passes"] = run["passes"] - REQUESTS - run["preempted"]  # a prefill is one pass
    run["batch"] = run["tokens"] / run["decode_passes"]  # sequences in a decode pass
    run["ms_per_decode"] = run["decode_ms"] / run["decode_passes"]
    runs[name] = run

slab, paged = runs["slab"], runs["paged"]
same = slab["outputs"] == paged["outputs"]

# A sample of the requests, each generated alone with one growing tensor per layer.
sample = requests[::40]
alone_same = True
for req in sample:
    tokens, _ = generate_contiguous(model, prompt_ids(req, model.cfg.vocab, device), req.answer + 1)
    alone_same = alone_same and tokens == paged["outputs"][req.rid]

tokens = sum(len(out) for out in paged["outputs"].values())
print("pool:", POOL_BLOCKS, "blocks of", BLOCK_SIZE, "rows.", REQUESTS, "requests,", tokens,
      "tokens to generate.")
for name, run in runs.items():
    print()
    print(name + ":", run["decode_passes"], "decode passes with", round(run["batch"], 1),
          "sequences in each, on average")
    print(name + ":", round(run["ms_per_decode"], 2), "ms for one decode pass,",
          round(run["decode_ms"] / 1000, 1), "seconds decoding")
    print(name + ":", round(run["prefill_ms"] / 1000, 1), "seconds in prefill, one pass a request")
    print(name + ":", round(run["seconds"], 1), "seconds from start to finish,", run["preempted"],
          "sequences evicted")
print()
print("every answer identical under both:", same)
print(len(sample), "answers identical to generating alone:", alone_same)
print("decode passes, slab / paged:", round(slab["decode_passes"] / paged["decode_passes"], 1))
print("seconds from start to finish, slab / paged:", round(slab["seconds"] / paged["seconds"], 1))
assert same and alone_same

del slab["outputs"], paged["outputs"]
result = {"block_size": BLOCK_SIZE, "pool_blocks": POOL_BLOCKS, "requests": REQUESTS,
          "tokens": tokens, "same_outputs": same, "sample": len(sample),
          "alone_same": alone_same, "slab": slab, "paged": paged}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
