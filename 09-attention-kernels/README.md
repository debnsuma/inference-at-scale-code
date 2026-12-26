# 9. Attention that fits in fast memory

Attention written the obvious way builds a table of `S * S` scores for every head, uses it
once and throws it away. This folder shows how to get exactly the same output without ever
holding that table, and measures what it is worth on a GPU.

The idea has two parts. A running maximum and a running sum let softmax be computed a block
of scores at a time. Add a running blend of the values, and attention itself can be done one
small tile at a time. The same three running values let a decode step read a paged cache
page by page.

## Files

| File | What it shows | Needs |
|---|---|---|
| `tiled_attention.py` | `plain_attention` and `tiled_attention` side by side, plus a count of the data each moves. The other scripts import it. | |
| `01_online_softmax.py` | Softmax of six numbers, two at a time, with a running maximum and sum | CPU |
| `02_tiled_equals_plain.py` | Tiled attention matches plain attention for any tile size | CPU |
| `03_memory_traffic.py` | Bytes moved between slow and fast memory, plain against tiled | CPU |
| `04_memory_and_time.py` | Peak memory and time on a GPU: plain, the built-in kernel, and the Python tiles | GPU |
| `05_paged_attention.py` | One query attending over scattered cache pages without copying them | CPU |

Start with `tiled_attention.py`: read `plain_attention`, then `tiled_attention`.

## Run

```bash
uv run python 09-attention-kernels/01_online_softmax.py
bash 09-attention-kernels/run.sh            # all five, keeping the output in results/
```

## What you should see

On a DGX Spark:

```
block [2.0, 6.0]  shrink the old sum by 0.0498  maximum 6.0  sum 1.0748
largest difference: 2.7755575615628914e-17

tile of 16 holds 256 scores at once, largest difference 1.1102230246251565e-15

S = 16384  one table of scores is 8.0 GB
  kernel: 12.31 ms, 0.063 GB extra
  tiled:  309.75 ms, 0.193 GB extra, differs from the kernel by at most 0.016
  plain:  415.91 ms, 16.344 GB extra, differs from the kernel by at most 0.016
```

The kernel and the Python tiles need almost no working memory. Only the kernel is also
fast, because only its tiles are small enough to stay in fast memory.

The full explanation is in the book, chapter 9.
