# 15. Forgetting tokens

The KV cache holds one row per token in every layer, and the number of tokens is the one
factor of its size that keeps growing while the model runs. This folder throws rows away
and measures what that does: the memory that comes back, and how often the model's next
token still matches what the full cache would have chosen. Three rules for which row to
drop are compared on a real model: the oldest (a sliding window), the oldest but never the
opening tokens, and the row that has received the least attention.

## Files

| File | What it shows | Needs |
|---|---|---|
| `eviction.py` | The shared pieces: delete rows from K and V, rank rows under each rule, the table that stands for a sliding cache | |
| `01_drop_rows.py` | A real cache sliced to its newest rows; why the new token must be told its position | GPU |
| `02_sliding_window.py` | Agreement and perplexity against window size, with and without the opening tokens | GPU |
| `03_eviction_rules.py` | The three rules side by side, deleting rows one token at a time | GPU |
| `04_layers.py` | How spread out attention is in each layer, and whether giving layers different numbers of rows helps | GPU |
| `05_cost.py` | Cache bytes and time per token as the context grows, with and without a cap | GPU |
| `tiny_gpt.py` | A small transformer with the same cache layout, used by the tests | |
| `document.txt` | The text every measurement reads | |

Start with `eviction.py`, then read the loop in `03_eviction_rules.py`.

## Run

```bash
uv run python 15-forgetting-tokens/01_drop_rows.py
bash 15-forgetting-tokens/run.sh        # all five, keeping the output in results/
```

The scripts download `Qwen/Qwen3-1.7B` the first time.

## What you should see

On a DGX Spark:

```
small cache: 256 rows per layer, 28.0 MB
same as the full cache, position given: 40.2 %
same as the full cache, position not given: 0.4 %

newest rows only
  1024 rows: 55.7 % agree, perplexity 661.35
newest rows and the first 4 tokens
  1024 rows: 89.5 % agree, perplexity 14.2

cache of 256 rows per layer, 28.0 MB
  window: 40.4 % agree, perplexity 1930.99
  first tokens + window: 64.6 % agree, perplexity 34.61
  heavy hitters + recent: 67.6 % agree, perplexity 25.13

context of 16384 tokens
  every row kept: 1792 MB held and read per step, 50.7 ms per token
  newest 1024 rows kept: 112 MB held and read per step, 26.7 ms per token
```

A plain sliding window breaks the model because it deletes the first token, where much of
the attention is parked. Keeping the opening rows repairs most of it for the same memory.

The full explanation is in the book, chapter 15.
