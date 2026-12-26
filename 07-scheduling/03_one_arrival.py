"""One long prompt arrives while three users are mid-answer. Replay that moment three ways.

    uv run python 07-scheduling/03_one_arrival.py
"""

import json
from pathlib import Path

import torch
from engine import Engine
from scheduler import POLICIES, make_requests, serve
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
BUDGET = 512  # tokens per pass when chunking
# (arrives at, in seconds; prompt tokens; answer tokens)
PLAN = [(0.0, 64, 40), (0.0, 64, 40), (0.0, 64, 40),  # three users who are being served
        (0.2, 4096, 12)]  # the newcomer, with a long document to read

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
# A long run of plain English token ids. Every prompt is a slice of it.
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0].to(device)
engine = Engine(model, slots=4, max_len=4352)
for policy in POLICIES:  # warm up
    serve(engine, make_requests(PLAN, text_ids), policy, BUDGET)

runs = {}
for policy in POLICIES:
    requests = make_requests(PLAN, text_ids)
    passes = serve(engine, requests, policy, BUDGET)
    users, new = requests[:3], requests[3]
    gaps = sorted((b - a) * 1000 for r in users for a, b in zip(r.times, r.times[1:], strict=False))
    usual, worst = gaps[len(gaps) // 2], gaps[-1]
    ttft = (new.times[0] - new.arrival) * 1000
    carrying = [p["ms"] for p in passes if any(rid == new.rid for rid, _ in p["prefill"])]
    print(policy)
    print("  newcomer's first token after", round(ttft), "ms")
    print("  users: usual gap between tokens", round(usual, 1), "ms, worst gap", round(worst), "ms")
    print("  passes that carried the prompt:", len(carrying), "taking", round(sum(carrying)),
          "ms in all")
    runs[policy] = {"ttft_ms": ttft, "usual_gap_ms": usual, "worst_gap_ms": worst,
                    "prompt_passes": len(carrying), "prompt_ms": sum(carrying),
                    "passes": passes, "user_times": users[0].times, "new_times": new.times}

result = {"model": MODEL, "budget": BUDGET, "plan": PLAN, "runs": runs}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
