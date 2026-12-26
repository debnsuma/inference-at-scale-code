"""Who goes first when several prompts are waiting? Compare two rules on a busy server.

First come, first served takes prompts in order of arrival. Shortest first gives the prompt
room of each pass to whichever prompt has the fewest tokens left to read.

    uv run python 07-scheduling/06_queue_order.py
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
REQUESTS, RATE, BUDGET = 40, 4.0, 512  # a busier server than in 04_policies.py

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
# A long run of plain English token ids. Every prompt is a slice of it.
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0].to(device)
engine = Engine(model, slots=8, max_len=4352)
rows = random_plan(REQUESTS, RATE)
is_long = [n >= 2048 for _, n, _ in rows]
serve(engine, make_requests(rows[:12], text_ids), "chunked", BUDGET)  # warm up
print(REQUESTS, "requests,", RATE, "per second,", sum(is_long), "with a long prompt")

orders = {}
for order in ("fcfs", "shortest"):
    requests = make_requests(rows, text_ids)
    s = summarise(requests, serve(engine, requests, "chunked", BUDGET, order))
    long_ms = [t for t, big in zip(s["ttft_ms"], is_long, strict=True) if big]
    short_ms = [t for t, big in zip(s["ttft_ms"], is_long, strict=True) if not big]
    s["short_mean_ms"], s["short_max_ms"] = sum(short_ms) / len(short_ms), max(short_ms)
    s["long_mean_ms"], s["long_max_ms"] = sum(long_ms) / len(long_ms), max(long_ms)
    print(order)
    print("  time to first token, all requests: mean", round(s["ttft_mean_ms"]), "ms")
    print("  short prompts: mean", round(s["short_mean_ms"]), "ms, worst",
          round(s["short_max_ms"]), "ms")
    print("  long prompts: mean", round(s["long_mean_ms"]), "ms, worst",
          round(s["long_max_ms"]), "ms")
    orders[order] = s

result = {"model": MODEL, "requests": REQUESTS, "rate": RATE, "budget": BUDGET,
          "long_prompts": sum(is_long), "orders": orders}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
