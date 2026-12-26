"""Chunked prefill has one dial, the token budget of a pass. Turn it and watch both sides.

A small budget keeps every pass short, so nobody stalls, but a long prompt needs many passes.
A large budget reads prompts quickly and makes the passes that carry them long.

    uv run python 07-scheduling/05_chunk_size.py
"""

import json
from pathlib import Path

import torch
from engine import Engine
from scheduler import Request, make_requests, random_plan, serve, summarise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
BUDGETS = [64, 256, 512, 1024, 4096]
REQUESTS, RATE = 40, 3.0  # the same workload as 04_policies.py

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
# A long run of plain English token ids. Every prompt is a slice of it.
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0].to(device)
engine = Engine(model, slots=8, max_len=4352)
rows = random_plan(REQUESTS, RATE)
is_long = [n >= 2048 for _, n, _ in rows]
serve(engine, make_requests(rows[:12], text_ids), "chunked", 512)  # warm up

# First the cost of chunking by itself: one long prompt on an idle server, read in pieces.
alone = {}
for budget in BUDGETS:
    for _ in range(2):  # the first run warms up this shape
        passes = serve(engine, [Request(0, 0.0, text_ids[:4096], 1)], "chunked", budget)
    alone[budget] = sum(p["ms"] for p in passes)
    print("one 4096-token prompt alone, budget", budget, "->", len(passes), "passes,",
          round(alone[budget]), "ms")

print("now the workload of", REQUESTS, "requests")

def mean(values):
    return sum(values) / len(values)


results = []
for budget in BUDGETS:
    requests = make_requests(rows, text_ids)
    s = summarise(requests, serve(engine, requests, "chunked", budget))
    s["budget"], s["alone_ms"] = budget, alone[budget]
    s["ttft_long_ms"] = mean([t for t, big in zip(s["ttft_ms"], is_long, strict=True) if big])
    s["ttft_short_ms"] = mean([t for t, big in zip(s["ttft_ms"], is_long, strict=True) if not big])
    print("budget", budget, "tokens per pass")
    print("  time to first token: long prompts", round(s["ttft_long_ms"]), "ms, short prompts",
          round(s["ttft_short_ms"]), "ms")
    print("  worst stall", round(s["worst_stall_ms"]), "ms, time per output token",
          round(s["tpot_mean_ms"], 1), "ms,", round(s["tokens_per_s"]), "tokens/s")
    results.append(s)

result = {"model": MODEL, "requests": REQUESTS, "rate": RATE, "rows": results}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
