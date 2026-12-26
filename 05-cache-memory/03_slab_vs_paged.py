"""The same requests, the same pool, two ways of handing out memory.

First the four requests of 01_slab_waste.py again, this time with blocks handed out on demand.
Then the long line of requests, served once from slabs and once from blocks.
"""

import json
from pathlib import Path

from block_pool import BlockPool
from kv_server import PagedMemory, SlabMemory, serve, workload
from tiny_scenario import BLOCK, BLOCKS, record, strip

BLOCK_SIZE, POOL_BLOCKS = 16, 16384
STEPS, WARMUP = 6000, 2000

print("The same four requests,", BLOCKS, "blocks of", BLOCK, "rows.")
print("A sequence gets a new block only when its last one is full.")
print()
print("A: key and value stored  a: allocated, token will come  x: allocated, never used  .: free")
tiny = record(PagedMemory, headroom=0.0)
for snapshot in tiny:
    print(strip(snapshot))

requests = workload(40000)
slab = serve(requests, SlabMemory(BlockPool(POOL_BLOCKS, BLOCK_SIZE)), steps=STEPS, warmup=WARMUP)
paged = serve(requests, PagedMemory(BlockPool(POOL_BLOCKS, BLOCK_SIZE)), steps=STEPS, warmup=WARMUP)
del slab["outputs"], paged["outputs"]

print()
print(POOL_BLOCKS * BLOCK_SIZE, "token rows and a long line of requests,", slab["measured"],
      "steps measured.")
print("sequences running at once: slab", round(slab["mean_running"]),
      " paged", round(paged["mean_running"]))
print("requests completed: slab", slab["completed"], " paged", paged["completed"])
print("tokens generated: slab", slab["tokens"], " paged", paged["tokens"])
kinds = {"data": "holding a key and a value", "coming": "reserved, a token will come",
         "never": "reserved, never used", "slack": "at the unfilled end of a block", "free": "free"}
for kind, label in kinds.items():
    print("rows", label + ": slab", round(100 * slab["share"][kind], 1), "%  paged",
          round(100 * paged["share"][kind], 1), "%")
print("sequences evicted to make room: slab", slab["preempted"], " paged", paged["preempted"])
print("token rows computed twice: slab", slab["redone"], " paged", paged["redone"])
print("Paged allocation kept", round(paged["mean_running"] / slab["mean_running"], 1),
      "times as many sequences running in the same memory.")

result = {"block_size": BLOCK_SIZE, "pool_blocks": POOL_BLOCKS, "tiny": tiny, "slab": slab,
          "paged": paged}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
