"""Hand a server more work than its cache can hold, and compare three ways of coping.

300 requests are waiting when the server starts. A small transformer with random weights
answers all of them from a pool of 512 blocks, once under each policy. Every policy must
produce the same tokens. What differs is how long the queue takes and what the time went on.
"""

import json
from pathlib import Path

import torch
from overload_server import serve, workload
from pool_gpt import PoolGPT

BLOCK_SIZE, POOL_BLOCKS = 16, 512
REQUESTS, HEADROOM = 300, 0.05

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
# Wide and deep enough that a pass through the model, not the bookkeeping, takes the time.
model = PoolGPT(width=256, heads=8, layers=6).to(device).eval()
serve(workload(30), model, model.new_pool(POOL_BLOCKS, BLOCK_SIZE), "swap")  # warm up

rows = sum(s.prompt + s.answer for s in workload(REQUESTS))
print("pool:", POOL_BLOCKS * BLOCK_SIZE, "token rows.", REQUESTS, "requests that will need",
      rows, "rows between them.")
runs, outputs = {}, {}
for policy in ("reserve", "recompute", "swap"):
    run = serve(workload(REQUESTS), model, model.new_pool(POOL_BLOCKS, BLOCK_SIZE), policy,
                HEADROOM)
    outputs[policy] = run.pop("outputs")
    lost = run["recompute_ms"] + run["swap_out_ms"] + run["swap_in_ms"]
    run["lost_ms"] = lost
    print()
    print(policy + ":", round(run["seconds"], 1), "seconds for the whole queue,",
          round(run["tokens_per_s"]), "tokens/s,", round(run["batch"], 1), "sequences in a pass")
    print(policy + ":", run["preempted"], "preemptions,", run["recomputed_tokens"],
          "token rows computed again,", round(run["bytes_moved"] / 2**20), "MB moved")
    print(policy + ":", round(lost), "ms spent bringing sequences back,",
          round(100 * lost / (run["seconds"] * 1000), 1), "% of the run")
    print(policy + ":", "first token after", round(run["first_token_median_s"], 2),
          "s for the median request")
    print(policy + ":", "longest pause inside an answer:", round(run["pause_median_ms"]),
          "ms for the median request,", round(run["pause_worst_ms"]), "ms at worst")
    runs[policy] = run

same = outputs["reserve"] == outputs["recompute"] == outputs["swap"]
print()
print("every answer identical under all three:", same)
print("recomputed sequences that came back to a different token:",
      runs["recompute"]["came_back_different"])
assert same
result = {"block_size": BLOCK_SIZE, "pool_blocks": POOL_BLOCKS, "requests": REQUESTS,
          "headroom": HEADROOM, "rows_needed": rows, "same": same, **runs}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
