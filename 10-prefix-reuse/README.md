# 10. Reusing prefixes across many requests

Most prompts begin with tokens the server has read before: a system prompt, the conversation
so far, a block of examples. The keys and values of a shared beginning are the same in every
prompt that has it, so they can be computed once and reused. This folder keeps them in a
radix tree, forgets the least recently used ones when a budget is reached, and shows that
the order in which waiting requests are served decides how much a small cache finds.

## Files

| File | What it shows | Needs |
|---|---|---|
| `radix_cache.py` | The tree. Every node owns the K and V rows of its tokens. Read `match`, `split` and `evict`. | |
| `serve.py` | One request: find the prefix, pin it, prefill only the rest, keep the new rows. `run` is one pass of the model. | |
| `01_radix_tree.py` | The tree on token ids alone: lookup, block hashes for comparison, eviction around a pinned path | CPU |
| `02_hit_length.py` | Time to the first token as more of a prompt is already cached | GPU |
| `03_order_tiny.py` | Six requests and a cache for one prefix, served in two orders | CPU |
| `04_replay.py` | Chat and few-shot traffic on a real model, two orders of service, four cache budgets | GPU |
| `05_retrieval.py` | Document order in retrieval prompts, and why a document's rows cannot be reused behind a different beginning | GPU |

Start with `radix_cache.py`, then `serve.py`, then run the scripts in order.

## Run

```bash
uv run python 10-prefix-reuse/01_radix_tree.py
bash 10-prefix-reuse/run.sh            # all five, keeping the output in results/
```

Settings are constants at the top of each script.

## What you should see

On a DGX Spark:

```
block hashes find 4 tokens: whole blocks of 4 only
the radix tree finds 7 tokens: the match ends where the prompt differs

0 of 4096 tokens cached: 388.3 ms to the first token, 4096 tokens computed
2048 of 4096 tokens cached: 257.7 ms to the first token, 2048 tokens computed
4096 of 4096 tokens cached: 41.0 ms to the first token, 1 tokens computed
the tree holds 4096 tokens in 448 MB: 112 KB per token

found in the cache: 0 of 60 prompt tokens
found in the cache: 32 of 60 prompt tokens

chat: 40 requests, 35000 prompt tokens
1000 rows | arrival order | found 0% | first token 65.4 ms | longest wait 9
1000 rows | longest prefix | found 87% | first token 32.2 ms | longest wait 36

as retrieved | found 45% of 43200 prompt tokens | first token after 81.5 ms
one fixed order | found 65% of 43200 prompt tokens | first token after 59.7 ms
largest, in layer 14 : 0.371
```

The full explanation is in the book, chapter 10.
