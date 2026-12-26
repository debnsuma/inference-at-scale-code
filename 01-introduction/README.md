# 1. Inference at scale: an introduction

What happens between sending a prompt and reading the answer, and which numbers describe
what the user feels.

A language model writes its answer one token at a time. The first pass through the model
reads the whole prompt (**prefill**). Every pass after that adds one token (**decode**).
The wait before the first token is the **time to first token**, and the rhythm after that
is the **time per output token**.

## Files

| File | What it shows |
|---|---|
| `01_first_generation.py` | Generates an answer token by token with a plain loop, and times every token |
| `02_prefill_vs_decode.py` | Prefill gets slower as the prompt grows, while one decode step barely changes |

## Run

```bash
uv run python 01-introduction/01_first_generation.py
uv run python 01-introduction/02_prefill_vs_decode.py
bash 01-introduction/run.sh        # both, keeping the output in results/
```

Both scripts need a GPU and download `Qwen/Qwen3-1.7B` the first time.

## What you should see

On a DGX Spark:

```
prompt tokens: 22
time to first token: 23.7 ms
time per output token: 24.6 ms, or 41 tokens per second

prompt of 128 tokens
  prefill: 29.8 ms, so 4296 tokens/s
  one decode step: 25.1 ms, so 40 tokens/s
prompt of 8192 tokens
  prefill: 825.3 ms, so 9927 tokens/s
  one decode step: 36.2 ms, so 28 tokens/s
```

Prefill reads thousands of tokens per second. Decode writes tens. Same model, same GPU.

The full explanation is in the book, [chapter 1](https://debnsuma.github.io/inference-at-scale/01-introduction.html).
