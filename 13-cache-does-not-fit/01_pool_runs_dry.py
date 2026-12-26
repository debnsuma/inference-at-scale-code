"""Three requests, a pool too small for all of them, and three ways of coping.

A pool of 6 blocks of 4 token rows. Request A needs 13 rows by the time it ends, B needs 10
and C needs 7: 30 rows, and the pool has 24. The same three requests are served under each
policy and every pass is printed, so the moment the pool runs dry can be followed by eye.
"""

import json
from pathlib import Path

import torch
from overload_server import Sequence, serve
from pool_gpt import PoolGPT

BLOCK_SIZE, POOL_BLOCKS = 4, 6
NAMES = "ABC"


def requests():
    #        id, prompt, limit, answer
    return [Sequence(0, 6, 10, 8), Sequence(1, 5, 8, 6), Sequence(2, 3, 8, 5)]


def watch(step, running, waiting, events):
    said = [NAMES[rid] + " " + kind for kind, rid in events]
    print("pass", step, "| running:", " ".join(NAMES[s.rid] for s in running) or "-",
          "| waiting:", " ".join(NAMES[s.rid] for s in waiting) or "-",
          "| free blocks:", len(pool.free), "|", ", ".join(said))
    history.append({  # a picture of the pool after this pass, for the book's animation
        "step": step, "events": events,
        "running": [{"name": NAMES[s.rid], "blocks": list(s.blocks), "rows": s.length}
                    for s in running],
        "waiting": [{"name": NAMES[s.rid], "rows": s.prompt + max(0, len(s.tokens) - 1),
                     "started": bool(s.tokens), "on_host": s.saved is not None}
                    for s in waiting]})


torch.manual_seed(0)
model = PoolGPT().eval()  # two layers, random weights: runs on any laptop
result, outputs = {}, {}
for policy in ("reserve", "recompute", "swap"):
    history = []
    pool = model.new_pool(POOL_BLOCKS, BLOCK_SIZE)
    print(policy)
    run = serve(requests(), model, pool, policy, watch=watch)
    outputs[policy] = run.pop("outputs")
    print("  ", run["passes"], "decode passes,", run["preempted"], "preemptions,",
          run["recomputed_tokens"], "token rows computed again,", run["bytes_moved"],
          "bytes moved")
    print()
    result[policy] = {**run, "history": history}

same = outputs["reserve"] == outputs["recompute"] == outputs["swap"]
print("all three policies produced the same tokens:", same)
assert same
result.update(block_size=BLOCK_SIZE, pool_blocks=POOL_BLOCKS, same=same,
              requests=[{"name": NAMES[s.rid], "prompt": s.prompt, "limit": s.limit,
                         "answer": s.answer} for s in requests()])
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
