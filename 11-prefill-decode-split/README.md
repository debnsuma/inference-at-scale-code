# 11. Splitting prefill from decode

Reading a prompt (prefill) and writing an answer (decode) want different things from a GPU.
Prefill fills the GPU with one prompt and gains nothing from a bigger batch. Decode leaves the
GPU nearly idle and gains almost everything. This folder gives each job a GPU of its own and
measures the one thing that then has to travel between them: the KV cache.

## Files

| File | What it shows | Needs |
|---|---|---|
| `01_two_phases.py` | Tokens per second against batch size, for prefill and for decode | 1 GPU |
| `02_handoff.py` | Prefill on GPU 0, copy K and V to GPU 1, decode there: the same tokens | 2 GPUs |
| `03_transfer_time.py` | Time to copy the cache against time to compute it, by three routes | 2 GPUs |
| `04_shrink_cache.py` | Sending the cache in 8 or 4 bits: bytes, time and what it does to the answer | 2 GPUs |
| `05_split_vs_shared.py` | The same requests on two GPUs: shared, shared with chunked prefill, split | 2 GPUs |
| `06_pool_ratio.py` | Four GPUs divided 1+3, 2+2 and 3+1 between the two jobs, for two kinds of traffic | 4 GPUs |
| `split.py` | The handoff (`move_cache`) and the two serving loops, `serve_shared` and `serve_split` | |
| `shrink.py` | `shrink` and `restore`: keys and values as 8-bit or 4-bit integers | |
| `engine.py` | One pass of a real model over a mixed bag of tokens, with a cache slot per conversation | |

Start with `02_handoff.py`: read `move_cache` and `apart`. Then read `serve_split` in `split.py`.
A script that needs more GPUs than the machine has says so in one line and stops.

## Run

```bash
uv run python 11-prefill-decode-split/02_handoff.py
bash 11-prefill-decode-split/run.sh        # all six, keeping the output in results/
```

## What you should see

On a server with A100 GPUs joined by NVLink:

```
prefill at a batch of 8 does 1.2 times the tokens per second of a batch of 1
decode at a batch of 64 does 62.4 times the tokens per second of a batch of 1

prefill on GPU 0: 57.1 ms
cache copied to GPU 1: 224 MB in 3.8 ms
tokens the same as doing everything on GPU 0: 32 of 32

8192 tokens: 896 MB of cache, prefill 235.0 ms
  GPU to GPU: 4.72 ms
  through the host's memory: 158.6 ms, 5.5 GB/s

split
  time to first token: mean 68 ms, 95th percentile 196 ms
  met both targets: 48 of 48 requests, 5.9 per second
```

The full explanation is in the book, chapter 11.
