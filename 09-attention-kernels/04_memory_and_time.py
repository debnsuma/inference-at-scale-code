"""Peak memory and time of one attention layer on a GPU, three ways, as the sequence grows.

plain:  matmul, mask, softmax, matmul, each written out in full
kernel: torch's built-in scaled_dot_product_attention
tiled:  the Python loop of tiled_attention.py, running on the GPU
The shapes are those of one layer of a small language model: 16 heads of width 128.
"""

import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tiled_attention import plain_attention, tiled_attention

H, d = 16, 128
TILE = 1024
PLAIN_LIMIT = 16384  # beyond this the plain score table is too big to try on a shared GPU
GB = 2**30
dtype = torch.bfloat16  # 2 bytes per value


def measure(fn, *args):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    out = fn(*args)  # the first run is for memory, and warms the GPU up
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - before  # beyond Q, K and V
    best = float("inf")
    for _ in range(3):
        start = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()  # wait for the GPU before reading the clock
        best = min(best, (time.perf_counter() - start) * 1000)
    return best, extra, out.float()


def kernel_attention(Q, K, V):
    return F.scaled_dot_product_attention(Q, K, V, is_causal=True)


def tiled(Q, K, V):
    return tiled_attention(Q, K, V, TILE)


warm = torch.randn(1, H, 256, d, device="cuda", dtype=dtype)
for fn in (kernel_attention, tiled, plain_attention):
    fn(warm, warm, warm)  # the first call of anything on a GPU pays one-off set-up costs

rows = []
for S in [512, 1024, 2048, 4096, 8192, 16384, 32768]:
    torch.manual_seed(0)
    Q = torch.randn(1, H, S, d, device="cuda", dtype=dtype)  # (B, H, S, d)
    K = torch.randn(1, H, S, d, device="cuda", dtype=dtype)
    V = torch.randn(1, H, S, d, device="cuda", dtype=dtype)
    table = H * S * S * 2  # bytes of one full table of scores
    row = {"S": S, "table_bytes": table, "inputs_bytes": 3 * H * S * d * 2}
    print("S =", S, " one table of scores is", round(table / GB, 2), "GB")

    kernel_ms, kernel_mem, kernel_out = measure(kernel_attention, Q, K, V)
    print("  kernel:", round(kernel_ms, 2), "ms,", round(kernel_mem / GB, 3), "GB extra")
    row |= {"kernel_ms": kernel_ms, "kernel_bytes": kernel_mem}

    tiled_ms, tiled_mem, tiled_out = measure(tiled, Q, K, V)
    tiled_gap = (tiled_out - kernel_out).abs().max().item()
    print("  tiled: ", round(tiled_ms, 2), "ms,", round(tiled_mem / GB, 3), "GB extra,",
          "differs from the kernel by at most", round(tiled_gap, 3))
    row |= {"tiled_ms": tiled_ms, "tiled_bytes": tiled_mem, "tiled_gap": tiled_gap}

    if S <= PLAIN_LIMIT:
        plain_ms, plain_mem, plain_out = measure(plain_attention, Q, K, V)
        plain_gap = (plain_out - kernel_out).abs().max().item()
        print("  plain: ", round(plain_ms, 2), "ms,", round(plain_mem / GB, 3), "GB extra,",
              "differs from the kernel by at most", round(plain_gap, 3))
        row |= {"plain_ms": plain_ms, "plain_bytes": plain_mem, "plain_gap": plain_gap}
    else:
        print("  plain:  not run, it would need about", round(2 * table / GB), "GB")
    rows.append(row)

result = {"H": H, "d": d, "tile": TILE, "dtype": "bfloat16", "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
