"""The same requests on the same two GPUs, served three ways.

    shared, whole prompts   two replicas; a prompt goes into the next pass in one piece
    shared, chunked         two replicas; a prompt goes in pieces of at most BUDGET tokens
    split                   GPU 0 only reads prompts, GPU 1 only writes answers

    uv run python 11-prefill-decode-split/05_split_vs_shared.py
"""

import json
import math
from pathlib import Path

import torch
from engine import Engine
from split import make_requests, random_plan, serve_shared, serve_split, summarise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
REQUESTS, RATE, BUDGET = 48, 8.0, 512  # RATE is requests arriving per second
TTFT_TARGET, GAP_TARGET = 250, 100  # ms: a prompt first token, and no silence longer than this

if torch.cuda.device_count() < 2:
    print(f"This script needs at least 2 GPUs; this machine has {torch.cuda.device_count()}.")
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(MODEL)
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0]
engines = []
for gpu in range(2):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    engines.append(Engine(model.to(f"cuda:{gpu}").eval(), slots=REQUESTS, max_len=4352))
rows = random_plan(REQUESTS, RATE)


def replay(way):
    requests, handoffs = make_requests(rows, text_ids), []
    if way == "split":
        handoffs = serve_split(engines[:1], engines[1:], requests)
    else:  # two replicas: requests are dealt to them in turn
        budget = BUDGET if way == "shared, chunked" else math.inf
        for i, engine in enumerate(engines):
            serve_shared(engine, requests[i::2], budget)
    return requests, handoffs


long = sum(n >= 2048 for _, n, _ in rows)
print(REQUESTS, "requests over", round(rows[-1][0], 1), "s,", long, "with a long prompt")
ways, answers = {}, {}
for way in ["shared, whole prompts", "shared, chunked", "split"]:
    replay(way)  # warm up: the first replay of each way is thrown away
    requests, handoffs = replay(way)
    s = summarise(requests, TTFT_TARGET, GAP_TARGET)
    answers[way] = [r.tokens for r in requests]
    print(way)
    print("  time to first token: mean", round(s["ttft_mean_ms"]), "ms, 95th percentile",
          round(s["ttft_p95_ms"]), "ms")
    print("  time per output token:", round(s["tpot_mean_ms"], 1), "ms, worst silence",
          round(s["worst_gap_ms"]), "ms, second token after", round(s["second_token_ms"]), "ms")
    print("  met both targets:", s["good"], "of", REQUESTS, "requests,",
          round(s["goodput_per_s"], 1), "per second")
    if handoffs:
        big = max(handoffs, key=lambda h: h["bytes"])
        s["handoff_mean_ms"] = sum(h["ms"] for h in handoffs) / len(handoffs)
        s["handoff_max_ms"], s["handoff_max_bytes"] = big["ms"], big["bytes"]
        s["handoff_bytes"] = sum(h["bytes"] for h in handoffs)
        s["prefill_busy"] = sum(h["prefill_ms"] + h["ms"] for h in handoffs) / 1000 / s["seconds"]
        print("  handoffs:", round(s["handoff_bytes"] / 2**30, 1), "GB moved in all; the largest,",
              round(big["bytes"] / 2**20), "MB, took", round(big["ms"], 1), "ms")
        print("  the prefill GPU was busy", round(100 * s["prefill_busy"]), "% of the time")
    ways[way] = s

same = sum(a == b == c for a, b, c in zip(*answers.values(), strict=True))
print("answers that are token for token the same all three ways:", same, "of", REQUESTS)
result = {"model": MODEL, "requests": REQUESTS, "rate": RATE, "budget": BUDGET, "long": long,
          "seconds": rows[-1][0], "ttft_target_ms": TTFT_TARGET, "gap_target_ms": GAP_TARGET,
          "same_answers": same, "ways": ways}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
