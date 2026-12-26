# 18. An engine, end to end

Every idea of the book in one small serving engine, and what each adds to the others.

`engine.py` is a complete engine in about two hundred lines of plain PyTorch: a queue, a
scheduler, a pool of cache blocks, a model runner that reads and writes the KV cache at the
places the pool hands out, a sampler and a streamer. Five settings switch the techniques on
and off, so the same class is the naive loop at one extreme and a continuous-batching engine
with chunked prefill and a paged cache at the other. The scripts replay one recorded workload
against it, one technique at a time, and read off throughput, time to first token (TTFT),
time per output token (TPOT) and goodput.

## Files

- `engine.py`: the engine. Read `Request`, then `Engine.step`, then the methods it calls.
- `workload.py`: the requests every run replays, and the numbers read off a finished run.
- `01_hello_engine.py`: three questions asked at almost the same moment, answered together.
- `02_step_by_step.py`: four requests and a cramped cache, one printed line per step.
- `03_ladder.py`: the same 64 requests through six settings, from the naive loop upward.
- `04_knobs.py`: the concurrency cap, the token budget and the block size, one at a time.
- `05_library_check.py`: the same requests through the library's own loop, as a check from outside.

## Run

```bash
uv run python 18-an-engine-end-to-end/03_ladder.py
bash 18-an-engine-end-to-end/run.sh            # all five, keeping the output in results/
```

## What you should see

On a DGX Spark, `03_ladder.py` prints six blocks like these, the first and the last:

```
64 requests, 8 per second, 18472 prompt tokens, 1984 output tokens
a request is good if its first token came within 2000 ms and the rest at 100 ms per token or better

naive loop
  throughput: 26 tokens/s, finished in 75.9 s
  TTFT: mean 37101 ms, p95 64477 ms
  TPOT: mean 37.9 ms, worst pause 208 ms
  good requests: 5 %, goodput 0.04 per second
  most requests in one step: 1  answers equal to the naive loop: 64 of 64

...

+ paged cache
  throughput: 224 tokens/s, finished in 8.9 s
  TTFT: mean 181 ms, p95 406 ms
  TPOT: mean 47.6 ms, worst pause 141 ms
  good requests: 100 %, goodput 7.23 per second
  most requests in one step: 20  answers equal to the naive loop: 63 of 64
```

The full explanation is in the book, chapter 18.
