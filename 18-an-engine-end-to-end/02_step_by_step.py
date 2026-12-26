"""Four requests and a cache too small for all of them: watch the engine one step at a time.

Each line is one step: who wrote a token, whose prompt was read and how much of it, who is
still waiting outside, and how many cache blocks are free.
"""

import json
from pathlib import Path

import torch
from engine import Engine, Request
from transformers import AutoModelForCausalLM, AutoTokenizer
from workload import TEXT

MODEL = "Qwen/Qwen3-1.7B"
BLOCK, BLOCKS, BUDGET = 64, 10, 128  # 10 blocks of 64 tokens; at most 128 tokens in a step
PLAN = [(96, 4), (240, 3), (150, 3), (100, 2)]  # (prompt tokens, tokens to write) of A to D
NAMES = "ABCD"

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 20, return_tensors="pt").input_ids[0].to(device)

engine = Engine(model, blocks=BLOCKS, block=BLOCK, token_budget=BUDGET)
requests = [Request(i, 0.0, source[7 * i:7 * i + n], out) for i, (n, out) in enumerate(PLAN)]
for r in requests:
    engine.submit(r)

for r, (n, out) in zip(requests, PLAN, strict=True):
    print(NAMES[r.rid], "has a prompt of", n, "tokens and writes", out, "so it needs",
          -(-(n + out) // BLOCK), "blocks")
print()

frames = []
while engine.step():
    s = engine.trace[-1]
    print("step", len(engine.trace),
          " wrote:", "".join(NAMES[i] for i in s["decode"]) or "-",
          " read:", ", ".join(f"{NAMES[i]} {n}" for i, n in s["prefill"]) or "-",
          " waiting:", "".join(NAMES[r.rid] for r in engine.queue) or "-",
          " free blocks:", len(engine.free))
    frames.append({"decode": s["decode"], "prefill": s["prefill"], "free": len(engine.free),
                   "requests": [{"state": r.state, "cached": min(r.cached, n),
                                 "written": len(r.tokens), "blocks": r.blocks}
                                for r, (n, _) in zip(requests, PLAN, strict=True)]})

print()
print("requests done:", sum(r.state == "done" for r in requests), "of", len(requests),
      " free blocks:", len(engine.free), "of", BLOCKS)

result = {"block": BLOCK, "blocks": BLOCKS, "budget": BUDGET, "plan": PLAN, "frames": frames}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
