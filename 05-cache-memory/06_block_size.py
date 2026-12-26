"""What paging costs, and how the size of a block trades one cost against another.

Part 1: the same long line of requests, served from blocks of 1 to 1,024 token rows. Small
blocks waste almost no rows and need long tables. Large blocks waste the unfilled end of every
sequence's last block.
Part 2: the price of reading through a table. One attention step over real cache shapes, read
from one contiguous tensor and then gathered block by block from a shuffled pool.
"""

import json
import time
from pathlib import Path

import torch
from block_pool import BlockPool
from kv_server import PagedMemory, serve, workload

POOL_ROWS = 16384 * 16
STEPS, WARMUP = 3000, 1500
SIZES = [1, 4, 16, 64, 256, 1024]
B, S, H, d = 16, 2048, 8, 128  # one layer of Qwen3-1.7B's cache: 16 sequences of 2,048 tokens
REPEATS = 30

requests = workload(40000)
fit = []
print(POOL_ROWS, "token rows,", STEPS - WARMUP, "steps measured")
for size in SIZES:
    pool = BlockPool(POOL_ROWS // size, size)
    stats = serve(requests, PagedMemory(pool), steps=STEPS, warmup=WARMUP)
    running, slack = stats["mean_running"], stats["share"]["slack"]
    entries = (1 - stats["share"]["free"]) * pool.num_blocks / running  # blocks per sequence
    print("block size", str(size) + ":", round(running), "sequences running,",
          round(100 * slack, 1), "% of rows unfilled,", round(entries, 1),
          "table entries each")
    fit.append({"block_size": size, "running": running, "slack": slack, "entries": entries,
                "preempted": stats["preempted"]})

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(0)
q = torch.randn(B, H, 1, d, device=device, dtype=torch.bfloat16)
K = torch.randn(B, H, S, d, device=device, dtype=torch.bfloat16)
V = torch.randn(B, H, S, d, device=device, dtype=torch.bfloat16)


def attend(q, K, V):
    """One decode step of attention for every sequence: one query against all its keys."""
    weights = torch.softmax(q @ K.transpose(-2, -1) / d ** 0.5, dim=-1)  # (B, H, 1, S)
    return weights @ V  # (B, H, 1, d)


def timed(fn):
    """Milliseconds for one call, averaged, waiting for the GPU before reading the clock."""
    for _ in range(5):  # warm up
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(REPEATS):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / REPEATS


contiguous_ms = timed(lambda: attend(q, K, V))
print()
print("One attention step in one layer:", B, "sequences of", S, "tokens,", H,
      "KV heads of width", d)
print("one contiguous tensor:", round(contiguous_ms, 3), "ms")
read = []
for size in SIZES[:-1]:
    n = S // size  # blocks per sequence
    # The same rows as K and V, cut into blocks and scattered across the pool as hours of
    # sequences coming and going would leave them. table[b, i] is where block i of sequence b went.
    table = torch.randperm(B * n, device=device).view(B, n)
    pool_K = torch.empty(B * n, size, H, d, device=device, dtype=torch.bfloat16)
    pool_V = torch.empty(B * n, size, H, d, device=device, dtype=torch.bfloat16)
    pool_K[table] = K.transpose(1, 2).reshape(B, n, size, H, d)
    pool_V[table] = V.transpose(1, 2).reshape(B, n, size, H, d)

    def gather(pool_K=pool_K, pool_V=pool_V, table=table):
        Kp = pool_K[table].reshape(B, S, H, d).transpose(1, 2)  # (B, H, S, d)
        Vp = pool_V[table].reshape(B, S, H, d).transpose(1, 2)
        return Kp, Vp

    Kp, Vp = gather()
    assert torch.equal(Kp, K) and torch.equal(Vp, V)  # the table returns the very same rows
    ms = timed(lambda gather=gather: attend(q, *gather()))
    print("gathered, block size", str(size) + ":", round(ms, 3), "ms,",
          round(ms / contiguous_ms, 1), "times the contiguous read")
    read.append({"block_size": size, "ms": ms, "ratio": ms / contiguous_ms})
    del pool_K, pool_V, Kp, Vp

result = {"pool_rows": POOL_ROWS, "fit": fit, "batch": B, "tokens": S, "kv_heads": H,
          "head_dim": d, "contiguous_ms": contiguous_ms, "read": read}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
