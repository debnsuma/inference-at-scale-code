"""The numbers a serving system is judged by, from one request to a busy queue.

Part 1 serves requests of different sizes on the GPU, one at a time, and prints the
numbers of each: time to first token (TTFT), time per output token (TPOT), end-to-end
latency and tokens per second.

Part 2 lets the same requests arrive at random and wait for each other. The service
times are the measured ones. The waiting is arithmetic, so thousands of arrivals are
replayed in a moment, where a live test would need hours to show the same tail.
"""

import json
import random
import time
from pathlib import Path

import torch
from metrics import percentile, poisson_arrivals, replay_queue
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
REQUESTS = 24  # measured on the GPU
ARRIVALS = 20000  # replayed through the queue at each load
TARGET_MS = 2000  # the promise: the first token within two seconds
LOADS = [0.2, 0.4, 0.6, 0.8, 0.9]  # share of the time the server is busy

device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()


def timed(fn, *args, **kwargs):
    """Call fn and return (its result, ms). A GPU call returns before the work is done,
    so wait for the GPU before each reading of the clock."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000


@torch.no_grad()
def serve(prompt_tokens, output_tokens):
    """One request alone on the GPU."""
    ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :prompt_tokens].to(device)
    out, prefill = timed(model, ids, use_cache=True)  # prefill gives the first token
    decode = 0.0
    for _ in range(output_tokens - 1):
        nxt = out.logits[:, -1:].argmax(-1)  # (1, 1)
        out, ms = timed(model, nxt, cache=out.cache, use_cache=True)
        decode += ms
    return {"prompt_tokens": prompt_tokens, "output_tokens": output_tokens,
            "prefill_ms": prefill, "decode_ms": decode,
            "tpot_ms": decode / (output_tokens - 1)}


serve(64, 4)  # warm up
rng = random.Random(0)
measured = [serve(rng.choice([64, 256, 1024, 2048]), rng.choice([16, 32, 64, 128]))
            for _ in range(REQUESTS)]

print(f"Part 1. Requests served alone (the first 6 of {REQUESTS})")
for r in measured[:6]:
    total = r["prefill_ms"] + r["decode_ms"]
    print(f"prompt {r['prompt_tokens']}, answer {r['output_tokens']} tokens:",
          f"TTFT {round(r['prefill_ms'], 1)} ms, TPOT {round(r['tpot_ms'], 1)} ms,",
          f"end to end {round(total)} ms, {round(r['output_tokens'] / total * 1000, 1)} tok/s")

mean_service = sum(r["prefill_ms"] + r["decode_ms"] for r in measured) / REQUESTS
mean_tokens = sum(r["output_tokens"] for r in measured) / REQUESTS
capacity = 1000 / mean_service  # requests per second if the server never idles
print(f"\nmean time to serve one request: {round(mean_service)} ms,",
      f"so at most {round(capacity, 2)} requests per second")

print(f"\nPart 2. The same requests arriving at random ({ARRIVALS} arrivals per load)")
print(f"target: first token within {TARGET_MS // 1000} s")
# The same stream of requests at every load, only arriving closer together.
picks = [rng.choice(measured) for _ in range(ARRIVALS)]
rows = []
for load in LOADS:
    rate = load * capacity
    ttft, e2e = replay_queue(poisson_arrivals(ARRIVALS, rate, seed=1),
                             [r["prefill_ms"] for r in picks],
                             [r["decode_ms"] for r in picks])
    on_time = sum(t <= TARGET_MS for t in ttft) / ARRIVALS
    row = {"load": load, "arrivals_per_s": rate, "ttft_mean_ms": sum(ttft) / ARRIVALS,
           "ttft_p50_ms": percentile(ttft, 50), "ttft_p90_ms": percentile(ttft, 90),
           "ttft_p99_ms": percentile(ttft, 99), "e2e_p99_ms": percentile(e2e, 99),
           "on_time": on_time, "goodput_per_s": rate * on_time,
           "tokens_per_s": rate * mean_tokens}
    rows.append(row)
    print(f"load {round(load * 100)}%: TTFT median {round(row['ttft_p50_ms'] / 1000, 2)} s,",
          f"p99 {round(row['ttft_p99_ms'] / 1000, 2)} s, on time {round(on_time * 100)}%,",
          f"goodput {round(rate * on_time, 2)} of {round(rate, 2)} requests/s")

print("\nThe requests arriving keep rising with the load. The requests served on time do not.")
result = {"model": MODEL, "requests": measured, "mean_service_ms": mean_service,
          "capacity_per_s": capacity, "ttft_target_ms": TARGET_MS, "arrivals": ARRIVALS,
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
