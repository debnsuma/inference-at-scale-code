# 2. The KV cache

Why generating text is not hopelessly slow, and what the fix costs in memory.

Without a cache, every new token sends the whole sequence through the model again, even
though all but the last position were already computed. Attention needs only two tensors
from the earlier positions, the keys **K** and the values **V**. Keep them, and each step
processes one new token. The price is memory: the cache grows with every token, for every
user.

## Files

| File | What it shows | Needs |
|---|---|---|
| `tiny_gpt.py` | A complete decoder-only transformer with an optional KV cache, short enough to read in one sitting. The other scripts import it. | |
| `01_naive_loop.py` | The generation loop redoing work it has already done | CPU |
| `02_cache_equivalence.py` | With and without the cache the tokens are identical, for a fraction of the work | CPU |
| `03_latency_benchmark.py` | Time per token of a real model, with and without the cache, as the context grows, and whether both wrote the same tokens | GPU |
| `04_cache_memory.py` | The memory formula, checked byte for byte against the real cache | GPU |
| `05_serving_capacity.py` | How many conversations fit on this machine at once | GPU |

Start with `tiny_gpt.py`: read `Attention.forward`, then `generate_naive` and
`generate_cached` side by side.

## Run

```bash
uv run python 02-kv-cache/01_naive_loop.py
bash 02-kv-cache/run.sh            # all five, keeping the output in results/
```

## What you should see

On a DGX Spark:

```
the loop did 5.5 times the necessary work

same tokens: True
positions computed without a cache: 1512
positions computed with a cache: 56

context of 8192 tokens
  without the cache: 828.5 ms per token
  with the cache: 37.0 ms per token
  speedup: 22.4
  identical tokens: 32 of 32

Every new token adds 112 KB to the cache of one sequence.
context of 32768 tokens: 3584 MB per user, 30 users fit
```

The formula the memory numbers come from:

```
bytes = 2 * L * H_kv * d * S * bytes_per_value
```

2 for K and V, L layers, H_kv key/value heads, d the width of one head, S tokens so far.

The full explanation is in the book, [chapter 2](https://debnsuma.github.io/inference-at-scale/02-kv-cache.html).
