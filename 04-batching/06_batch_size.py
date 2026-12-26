"""What a bigger batch buys and what each user pays for it.

A burst of requests, all waiting at time 0, is served with continuous batching at several
batch limits. A bigger batch drains the queue faster, slows every user's tokens a little,
and holds more KV cache at once.
"""

import json
from pathlib import Path

import torch
from batching import Clock, fresh_copy, make_workload, serve_continuous, summarise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
REQUESTS = 48
LIMITS = [4, 8, 16, 32]

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 100, return_tensors="pt").input_ids[0]  # prompts are cut from this

burst = make_workload(source, REQUESTS, 0, seed=2)  # rate 0: everyone arrives at once
tokens = sum(r.max_new for r in burst)
serve_continuous(model, fresh_copy(burst[:6]), 3, Clock())  # warm up

rows = []
print("model:", MODEL, " a burst of", REQUESTS, "requests,", tokens, "tokens to write")
for limit in LIMITS:
    reqs, clock = fresh_copy(burst), Clock()
    serve_continuous(model, reqs, limit, clock)
    s = summarise(reqs, clock)
    peak = max(clock.log, key=lambda e: e["cache_bytes"])  # the pass that held the most cache
    s["peak_padding"] = 1 - sum(peak["lengths"]) / (len(peak["rids"]) * peak["width"])
    s["limit"] = limit
    rows.append(s)
    print(f"\nbatch limit {limit}: done in {round(s['seconds'], 1)} s, "
          f"{round(s['tokens_per_s'])} tokens/s")
    print(f"  time to first token: mean {round(s['ttft_mean'], 2)} s")
    print(f"  time per output token: mean {round(s['tpot_mean'] * 1000, 1)} ms, "
          f"99th percentile {round(s['tpot_p99'] * 1000, 1)} ms")
    print(f"  peak KV cache: {round(s['peak_cache_bytes'] / 2**20)} MB, "
          f"{round(100 * s['peak_padding'])}% of it padding")

result = {"model": MODEL, "requests": REQUESTS, "output_tokens": tokens, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
