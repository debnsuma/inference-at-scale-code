"""Where does the memory go when every sequence gets one slab sized for its longest answer?

First four requests in a pool of 48 token rows, printed row by row. Then a long line of requests
shaped like chat traffic in a pool the size of a real GPU's, with every row of the pool counted
on every step. No model runs here: memory is bookkeeping, and this script keeps the books.
"""

import json
from pathlib import Path

from block_pool import BlockPool
from kv_server import SlabMemory, serve, workload
from tiny_scenario import BLOCK, BLOCKS, REQUESTS, record, strip

# One token row of Qwen3-1.7B: K and V, 28 layers, 8 KV heads, 128 values each, 2 bytes a value.
ROW_BYTES = 2 * 28 * 8 * 128 * 2
BLOCK_SIZE, POOL_BLOCKS = 16, 16384
STEPS, WARMUP = 6000, 2000

print("Four requests,", BLOCKS * BLOCK, "token rows. A slab holds prompt + limit rows.")
for name, r in zip("ABCD", REQUESTS, strict=True):
    print(name + ": prompt", r.prompt, "+ limit", r.limit, "= slab of", r.prompt + r.limit,
          "rows. Arrives at step", max(1, r.arrival), "and answers with", r.answer, "tokens.")
print()
print("A: key and value stored  a: reserved, token will come  x: reserved, never used  .: free")
tiny = record(SlabMemory)
for snapshot in tiny:
    print(strip(snapshot))

rows = POOL_BLOCKS * BLOCK_SIZE
stats = serve(workload(20000), SlabMemory(BlockPool(POOL_BLOCKS, BLOCK_SIZE)), steps=STEPS,
              warmup=WARMUP)
share = {kind: round(100 * part, 1) for kind, part in stats["share"].items()}
waiting = round(100 * stats["waiting"] / stats["measured"])
on_gaps = round(100 * stats["waiting_on_gaps"] / max(1, stats["waiting"]))

print()
print(rows, "token rows:", round(rows * ROW_BYTES / 2**30), "GB of cache at", ROW_BYTES // 1024,
      "KB per row.")
print("A long line of requests,", stats["measured"], "steps measured.")
print("sequences running at once:", round(stats["mean_running"]))
print("rows holding a key and a value:", share["data"], "%")
print("rows reserved, a token will come:", share["coming"], "%")
print("rows reserved, never used:", share["never"], "%")
print("rows free:", share["free"], "%")
print("steps on which a request was waiting:", waiting, "%")
print("of those, steps on which the free rows would have held it in one piece:", on_gaps, "%")

del stats["outputs"]
result = {"row_bytes": ROW_BYTES, "block_size": BLOCK_SIZE, "pool_blocks": POOL_BLOCKS,
          "tiny": tiny, "tiny_block": BLOCK, "tiny_blocks": BLOCKS,
          "tiny_requests": [vars(r) for r in REQUESTS], "stats": stats}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
