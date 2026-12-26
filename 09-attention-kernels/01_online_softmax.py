"""Softmax without seeing all the numbers at once.

Softmax needs the sum of exp(x) over every score. Keep a running maximum and a running sum,
and the scores can arrive a block at a time and be thrown away after use.
"""

import json
import math
from pathlib import Path

import torch

scores = [1.0, 3.0, 2.0, 6.0, 4.0, 5.0]
BLOCK = 2

m = float("-inf")  # the largest score seen so far
total = 0.0  # sum of exp(score - m) over the scores seen so far
steps = []
for start in range(0, len(scores), BLOCK):
    block = scores[start:start + BLOCK]
    m_new = max(m, max(block))
    shrink = math.exp(m - m_new)  # 1 if the maximum did not move
    total = total * shrink + sum(math.exp(x - m_new) for x in block)
    m = m_new
    print("block", block, " shrink the old sum by", round(shrink, 4),
          " maximum", m, " sum", round(total, 4))
    steps.append({"block": block, "shrink": shrink, "m": m, "total": total})

online = [math.exp(x - m) / total for x in scores]
whole = torch.softmax(torch.tensor(scores, dtype=torch.float64), dim=0).tolist()
gap = max(abs(a - b) for a, b in zip(online, whole, strict=True))
print("block by block:", [round(w, 4) for w in online])
print("all at once:   ", [round(w, 4) for w in whole])
print("largest difference:", gap)
assert gap < 1e-12

# Why carry a maximum at all? Without it the exponentials overflow.
big = torch.tensor([800.0, 801.0])
print("exp of", big.tolist(), "is", torch.exp(big).tolist())
print("exp after subtracting the maximum is", torch.exp(big - big.max()).tolist())

result = {"scores": scores, "block": BLOCK, "steps": steps, "online": online, "whole": whole,
          "gap": gap}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
