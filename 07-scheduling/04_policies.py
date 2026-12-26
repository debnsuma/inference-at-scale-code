"""Replay one timed workload through three scheduling policies and compare what users felt.

The arrivals, the prompts and the answer lengths are identical for every policy. Only the
order in which the GPU does the work changes.

    uv run python 07-scheduling/04_policies.py
"""

import json
from pathlib import Path

import torch
from engine import Engine
from scheduler import POLICIES, make_requests, random_plan, serve, summarise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
REQUESTS, RATE = 40, 3.0  # how many requests, and how many arrive per second on average
BUDGET = 512  # tokens per pass when chunking

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
# A long run of plain English token ids. Every prompt is a slice of it.
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0].to(device)
engine = Engine(model, slots=8, max_len=4352)
rows = random_plan(REQUESTS, RATE)  # (arrival, prompt tokens, answer tokens), always the same
longs = sum(n >= 2048 for _, n, _ in rows)
print(REQUESTS, "requests over", round(rows[-1][0], 1), "s,", longs, "with a long prompt")

for policy in ("prefill_first", "chunked"):  # warm up on a slice of the workload
    serve(engine, make_requests(rows[:12], text_ids), policy, BUDGET)

timed, answers = {}, []
for policy in POLICIES:
    requests = make_requests(rows, text_ids)
    s = summarise(requests, serve(engine, requests, policy, BUDGET))
    timed[policy] = s
    answers.append([r.tokens for r in requests])
    print(policy)
    print("  time to first token: mean", round(s["ttft_mean_ms"]), "ms, 95th percentile",
          round(s["ttft_p95_ms"]), "ms")
    print("  time per output token: mean", round(s["tpot_mean_ms"], 1), "ms, 99th percentile gap",
          round(s["gap_p99_ms"]), "ms")
    print("  worst stall", round(s["worst_stall_ms"]), "ms,", round(s["tokens_per_s"]), "tokens/s")

same = sum(a == b == c for a, b, c in zip(*answers, strict=True))
print("answers that are token for token the same under all three:", same, "of", REQUESTS)

# Throughput only shows when the server is never idle, so hand it everything at once.
print("the same requests as a backlog, all waiting at time zero:")
backlog = {}
for policy in POLICIES:
    requests = make_requests([(0.0, n, out) for _, n, out in rows], text_ids)
    s = summarise(requests, serve(engine, requests, policy, BUDGET))
    backlog[policy] = s
    print(" ", policy, "cleared it in", round(s["seconds"], 1), "s:", round(s["tokens_per_s"]),
          "tokens/s")

result = {"model": MODEL, "requests": REQUESTS, "rate": RATE, "long_prompts": longs,
          "budget": BUDGET, "same_answers": same, "policies": timed, "backlog": backlog}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
