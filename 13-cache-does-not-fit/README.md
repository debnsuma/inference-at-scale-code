# 13. When the cache does not fit

What a server does when a running sequence asks for cache memory and there is none.

A server that hands out cache blocks on demand admits a request when its prompt fits, betting
that memory will be free by the time the answer grows. When the bet fails it has three
choices. It can avoid the bet and **reserve** room for the longest possible answer. It can
put one sequence out and **recompute** its keys and values later. Or it can **swap** them to
host memory and copy them back. The scripts measure what each one costs, and what it costs to
keep part of a single long sequence's cache off the GPU for good.

## Files

| File | What it shows | Needs |
|---|---|---|
| `swap_pool.py` | A pool of cache blocks with `swap_out` and `swap_in`, and attention's way of reading through block tables | |
| `overload_server.py` | The serving loop with the three policies. Read `serve`: admission, then who gives way when blocks are short | |
| `pool_gpt.py` | A small transformer with random weights that keeps its cache in the pool | |
| `01_pool_runs_dry.py` | Three requests and a pool too small for them, pass by pass, under each policy | CPU |
| `02_same_answer.py` | A sequence that is interrupted and brought back gives the same tokens | CPU |
| `03_recompute_or_swap.py` | Bringing one sequence of a real model back: a prefill against a copy, with ordinary and pinned host memory | GPU |
| `04_overload.py` | 300 requests against a pool that holds a seventh of what they need, under each policy | GPU |
| `05_headroom.py` | How much of the pool admission should keep free, and what happens with none | GPU |
| `06_offload.py` | Part of one long sequence's cache held in host memory, paid for on every token | GPU |

## Run

```bash
uv run python 13-cache-does-not-fit/01_pool_runs_dry.py
bash 13-cache-does-not-fit/run.sh            # all six, keeping the output in results/
```

## What you should see

On a server with A100 GPUs:

```
16 decode passes, 0 preemptions, 0 token rows computed again, 0 bytes moved
7 decode passes, 1 preemptions, 5 token rows computed again, 0 bytes moved
7 decode passes, 1 preemptions, 0 token rows computed again, 32768 bytes moved

context of 8192 tokens: a cache of 896 MB
  recompute (a prefill): 231.6 ms
  swap, ordinary memory: 65.0 ms out, 91.6 ms in
  swap, pinned memory: 36.4 ms out, 38.1 ms in, which is 23.0 GB/s

reserve: 8.7 seconds for the whole queue, 3870 tokens/s, 18.9 sequences in a pass
recompute: 5.2 seconds for the whole queue, 6518 tokens/s, 38.9 sequences in a pass
swap: 5.1 seconds for the whole queue, 6647 tokens/s, 38.9 sequences in a pass
every answer identical under all three: True

headroom of 0 % of the pool
  recompute: 320 preemptions, 1416 ms bringing them back, 39.5 in a pass, 5130 tokens/s
  swap: 320 preemptions, 407 ms bringing them back, 39.5 in a pass, 6050 tokens/s
headroom of 5 % of the pool
  recompute: 46 preemptions, 204 ms bringing them back, 38.9 in a pass, 6257 tokens/s
  swap: 46 preemptions, 81 ms bringing them back, 38.9 in a pass, 6398 tokens/s

0 of 28 layers in host memory: 27.0 ms per token, 0 MB crossing on every step
28 of 28 layers in host memory: 64.7 ms per token, 896 MB crossing on every step
```

A copy restores the cache exactly. A recompute restores it to within rounding. On a machine
where the CPU and the GPU share one memory, the copies are fast and free nothing.

The full explanation is in the book, chapter 13.
