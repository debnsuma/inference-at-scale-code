"""Replay one workload against three ways of sharing the GPU.

Requests with varied prompt and answer lengths arrive over time. The same requests are
served one at a time, in static batches, in dynamic batches (static, but a batch stops
waiting for members after MAX_WAIT) and with continuous batching. For each: tokens per
second for the operator, and time to first token and time per output token for users.
"""

import json
from pathlib import Path

import torch
from batching import Clock, fresh_copy, make_workload, serve_continuous, serve_static, summarise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
REQUESTS = 40
RATE = 4.0  # arrivals per second, on average
BATCH = 8
MAX_WAIT = 0.25  # seconds a dynamic batch waits for more members

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 100, return_tensors="pt").input_ids[0]  # prompts are cut from this

workload = make_workload(source, REQUESTS, RATE, seed=0)
span = workload[-1].arrival
tokens = sum(r.max_new for r in workload)
print("model:", MODEL)
print(f"workload: {REQUESTS} requests over {round(span, 1)} s, {tokens} tokens to write")

warm = make_workload(source, 6, 0, seed=5, output_range=(4, 12))  # warm up both paths
serve_static(model, fresh_copy(warm), 3, Clock())
serve_continuous(model, fresh_copy(warm), 3, Clock())

rows = []
for name, size in [("one at a time", 1), ("static", BATCH), ("dynamic", BATCH),
                   ("continuous", BATCH)]:
    reqs, clock = fresh_copy(workload), Clock()
    if name == "continuous":
        serve_continuous(model, reqs, size, clock)
    else:
        serve_static(model, reqs, size, clock, MAX_WAIT if name == "dynamic" else float("inf"))
    s = summarise(reqs, clock)
    decodes = [e for e in clock.log if e["kind"] == "decode"]
    # Of the slots the policy has, the share that wrote a token somebody wanted, averaged
    # over the decode passes. The rest held a finished sequence or nobody at all.
    s["slot_use"] = sum(sum(e["live"]) for e in decodes) / (size * len(decodes))
    s["batch_sizes"] = [len(e["rids"]) for e in decodes]  # sequences in each decode pass
    s["policy"] = name
    rows.append(s)
    print(f"\n{name}: done in {round(s['seconds'], 1)} s, {round(s['tokens_per_s'])} tokens/s")
    print(f"  time to first token: mean {round(s['ttft_mean'], 2)} s, "
          f"99th percentile {round(s['ttft_p99'], 2)} s")
    print(f"  time per output token: mean {round(s['tpot_mean'] * 1000, 1)} ms, "
          f"99th percentile {round(s['tpot_p99'] * 1000, 1)} ms")
    print(f"  slots writing a wanted token, averaged over decode passes: "
          f"{round(100 * s['slot_use'])}%")

result = {"model": MODEL, "requests": REQUESTS, "rate": RATE, "batch": BATCH, "span_s": span,
          "max_wait": MAX_WAIT,
          "output_tokens": tokens, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
