"""Watch the autoregressive loop redo work it has already done.

Every step feeds the whole sequence through the model and keeps one row of the result.
Runs on a CPU in under a second: the model is tiny and its weights are random.
"""

import json
from pathlib import Path

import torch
from tiny_gpt import Config, TinyGPT

PROMPT_LEN, STEPS = 4, 8

torch.manual_seed(0)
model = TinyGPT(Config()).eval()
ids = torch.randint(0, model.cfg.vocab, (1, PROMPT_LEN))

steps = []
with torch.no_grad():
    for step in range(1, STEPS + 1):
        logits, _ = model(ids)  # (1, S, V): one row of logits per position
        next_id = logits[:, -1].argmax(-1, keepdim=True)  # only the last row matters
        fed = ids.shape[1]
        print("step", step, "| fed in", fed, "| used 1 | wasted", fed - 1, "|", ids[0].tolist())
        steps.append({"step": step, "positions_fed": fed, "rows_used": 1})
        ids = torch.cat([ids, next_id], dim=1)

total = sum(s["positions_fed"] for s in steps)
needed = PROMPT_LEN + STEPS - 1  # each position has to go through the model once
print()
print("positions pushed through the model:", total)
print("positions that were new:", needed)
print("the loop did", round(total / needed, 1), "times the necessary work")

result = {"prompt_len": PROMPT_LEN, "steps": steps, "total": total, "needed": needed}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
