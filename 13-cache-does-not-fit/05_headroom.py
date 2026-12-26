"""How many blocks should admission keep back? Too few and the server thrashes.

The same queue as 04_overload.py, served with different amounts of headroom: the share of the
pool that must stay free, after a newcomer is let in, for the sequences already running to
grow into. With none, a sequence is admitted the moment its prompt fits, and is often thrown
out again a few passes later.
"""

import json
from pathlib import Path

import torch
from overload_server import serve, workload
from pool_gpt import PoolGPT

BLOCK_SIZE, POOL_BLOCKS, REQUESTS = 16, 512, 300

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = PoolGPT(width=256, heads=8, layers=6).to(device).eval()
serve(workload(30), model, model.new_pool(POOL_BLOCKS, BLOCK_SIZE), "swap")  # warm up

rows = []
for headroom in [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]:
    print("headroom of", round(100 * headroom), "% of the pool")
    row = {"headroom": headroom}
    for policy in ("recompute", "swap"):
        run = serve(workload(REQUESTS), model, model.new_pool(POOL_BLOCKS, BLOCK_SIZE), policy,
                    headroom)
        lost = run["recompute_ms"] + run["swap_out_ms"] + run["swap_in_ms"]
        print("  " + policy + ":", run["preempted"], "preemptions,", round(lost),
              "ms bringing them back,", round(run["batch"], 1), "in a pass,",
              round(run["tokens_per_s"]), "tokens/s")
        del run["outputs"]
        row[policy] = {**run, "lost_ms": lost}
    rows.append(row)

Path(__file__).with_suffix(".json").write_text(
    json.dumps({"pool_blocks": POOL_BLOCKS, "requests": REQUESTS, "rows": rows}, indent=2))
