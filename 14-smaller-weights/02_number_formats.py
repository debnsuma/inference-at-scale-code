"""Three ways to spend 8 bits on a weight, compared on one real matrix.

An 8-bit integer has 255 levels the same distance apart. An 8-bit float has 8 levels
between every power of two and the next, so its levels crowd together near zero and
spread out for large numbers. Which one loses less depends on where the weights are.
"""

import json
from pathlib import Path

import torch
from quant import fp8_round, roundtrip
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"
NAME = "model.layers.13.mlp.down_proj"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(device).eval()
W = model.get_submodule(NAME).weight.data  # (out, in), 32-bit floats
peak = W.abs().amax(dim=1, keepdim=True)  # (out, 1)

# The levels each format has between 0 and 1, for the book's picture.
ladder = torch.linspace(0, 1, 100001)
print("levels from zero to the largest value: 8-bit integer",
      ladder.mul(127).round().unique().numel(), "| 8-bit float",
      fp8_round(ladder * 448).unique().numel())

formats = {
    "8-bit integer, a step per row": roundtrip(W, 8),
    "8-bit float, no scale at all": fp8_round(W),
    # Stretch each row so that its largest entry lands on 448, the top of the format.
    "8-bit float, scaled per row": fp8_round(W / peak * 448) * peak / 448,
}

# Split the weights by size, relative to the largest entry of their own row.
size = W.abs() / peak
bands = {"small (under 1/16 of the row's largest)": size < 1 / 16,
         "medium": (size >= 1 / 16) & (size < 1 / 4),
         "large (over 1/4)": size >= 1 / 4}
print("share of the weights:",
      ", ".join(name.split(" ")[0] + " " + str(round(100 * m.float().mean().item(), 1)) + " %"
                for name, m in bands.items()))

rows = []
for label, W2 in formats.items():
    err = (W2 - W).abs()
    total = ((W2 - W).norm() / W.norm()).item()
    by_band = {name: (err[m].sum() / W.abs()[m].sum()).item() for name, m in bands.items()}
    print()
    print(label + ": error", round(100 * total, 2), "% of the matrix,",
          round(100 * (W2 == 0).float().mean().item(), 1), "% stored as zero")
    for name, e in by_band.items():
        print("  ", name, "weights are off by", round(100 * e, 2), "% of their own size")
    rows.append({"label": label, "error": total, "zeros": (W2 == 0).float().mean().item(),
                 "by_band": list(by_band.values())})

levels = {"int8": (ladder.mul(127).round().unique() / 127).tolist(),
          "fp8": (fp8_round(ladder * 448).unique() / 448).tolist()}
result = {"model": MODEL, "name": NAME, "rows": rows, "levels": levels,
          "band_share": [m.float().mean().item() for m in bands.values()]}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
