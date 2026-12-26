"""The serving loop in miniature: four requests share three cache slots.

Every pass carries one token for each sequence that is writing, and the whole prompt of any
request that has just been let in. A sequence that finishes leaves, and its slot goes to
whoever is waiting. The script prints what every slot did in every pass, then checks that
sharing passes changed nobody's answer.

    uv run python 07-scheduling/01_serving_loop.py
"""

import json
from pathlib import Path

import torch
from engine import Engine
from scheduler import make_requests, serve
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
SLOTS = 3
# (arrives at, in seconds; prompt tokens; answer tokens) for requests A, B, C and D.
# D arrives just behind C, while B is still writing, so it finds every slot taken.
PLAN = [(0.00, 48, 9), (0.00, 24, 5), (0.07, 64, 7), (0.08, 32, 6)]

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
# A long run of plain English token ids. Every prompt is a slice of it.
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0].to(device)
engine = Engine(model, SLOTS, max_len=256)

serve(engine, make_requests(PLAN, text_ids), "prefill_first")  # warm up
requests = make_requests(PLAN, text_ids)
passes = serve(engine, requests, "prefill_first")  # let every newcomer in at once

name = {r.rid: "ABCD"[r.rid] for r in requests}
slot_of = {r.rid: r.slot for r in requests}
table = []
for i, p in enumerate(passes):
    cells = ["empty"] * SLOTS
    for rid in p["decode"]:
        cells[slot_of[rid]] = name[rid] + " writes"
    for rid, n in p["prefill"]:
        cells[slot_of[rid]] = name[rid] + " reads " + str(n)
    table.append(cells)
    print(f"pass {i + 1} at {round(p['start'] * 1000)} ms, took {round(p['ms'], 1)} ms: "
          + " | ".join(cells))


@torch.no_grad()
def alone(prompt, steps):
    """The same request with the GPU to itself, through the model's own cache."""
    out = model(prompt[None], use_cache=True)
    tokens = [int(out.logits[0, -1].argmax())]
    for _ in range(steps - 1):
        last = torch.tensor([[tokens[-1]]], device=device)
        out = model(last, cache=out.cache, use_cache=True)
        tokens.append(int(out.logits[0, -1].argmax()))
    return tokens


same = sum(alone(r.prompt, r.max_new) == r.tokens for r in requests)
print("answers identical to generating alone:", same, "of", len(requests))

result = {"model": MODEL, "slots": SLOTS, "plan": PLAN, "same_answers": same, "table": table}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
