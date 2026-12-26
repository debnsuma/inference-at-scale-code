"""Replay the same requests at several arrival rates and watch the queue build.

Nothing about the server changes from one run to the next. Only the pace of arrivals does.

    uv run python 07-scheduling/07_load.py
"""

import json
from pathlib import Path

import torch
from engine import Engine
from scheduler import make_requests, random_plan, serve, summarise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
RATES = [1, 2, 3, 4, 5, 6]  # requests arriving per second
REQUESTS, BUDGET, SLOTS = 40, 512, 8

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
# A long run of plain English token ids. Every prompt is a slice of it.
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0].to(device)
engine = Engine(model, SLOTS, max_len=4352)
base = random_plan(REQUESTS, 1.0, seed=2)  # one request per second on average
serve(engine, make_requests(base[:12], text_ids), "chunked", BUDGET)  # warm up

results = []
for rate in RATES:
    # The same requests in the same order every time: only the gaps between them shrink.
    rows = [(at / rate, n, out) for at, n, out in base]
    requests = make_requests(rows, text_ids)
    s = summarise(requests, serve(engine, requests, "chunked", BUDGET))
    s["rate"] = rate
    s["drain_s"] = max(r.times[-1] for r in requests) - rows[-1][0]
    print(rate, "requests per second")
    print("  time to first token: mean", round(s["ttft_mean_ms"]), "ms, 95th percentile",
          round(s["ttft_p95_ms"]), "ms")
    print("  sequences per pass", round(s["sequences_per_pass"], 1), "of", SLOTS,
          "slots, time per output token", round(s["tpot_mean_ms"], 1), "ms")
    print("  still working", round(s["drain_s"], 1), "s after the last request arrived")
    results.append(s)

result = {"model": MODEL, "requests": REQUESTS, "budget": BUDGET, "slots": SLOTS,
          "rows": results}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
