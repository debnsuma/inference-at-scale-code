"""Round one real weight matrix to 8 and to 4 bits in several ways, and see what each costs.

Two errors are printed for every way. The weight error is how far the rounded matrix is
from the original. The output error is how far its output is, on real inputs, which is
what the rest of the model feels.
"""

import json
from pathlib import Path

import torch
from evaluate import HELD_OUT
from quant import dequantise, quantise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
NAME = "model.layers.13.mlp.down_proj"  # any matrix of the model can go here
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()

layer = model.get_submodule(NAME)
W = layer.weight.data.float()  # (out, in)

# Real inputs for this matrix: run some text through the model and keep what reaches it.
kept = {}
hook = layer.register_forward_hook(lambda m, args, out: kept.update(x=args[0][0].float()))
ids = tok(HELD_OUT, return_tensors="pt").input_ids.to(device)
with torch.no_grad():
    model(ids)
hook.remove()
X = kept["x"]  # (S, in)
Y = X @ W.T  # (S, out)

row_peak = W.abs().amax(dim=1)  # (out,) the largest entry of each row
typical = W.abs().median().item()
print("matrix:", NAME, tuple(W.shape), "|", round(W.numel() / 1e6, 1), "million weights")
print("a typical weight:", round(typical, 4), "| largest in the matrix:",
      round(W.abs().max().item(), 3))
print("largest entry of a row: from", round(row_peak.min().item(), 3), "to",
      round(row_peak.max().item(), 3), "| middle row:", round(row_peak.median().item(), 3))


def try_one(bits, per_channel, symmetric, clip=1.0):
    q, step, zero = quantise(W, bits, per_channel, symmetric, clip)
    W2 = dequantise(q, step, zero)
    return {"bits": bits, "per_channel": per_channel, "symmetric": symmetric, "clip": clip,
            "weight_error": ((W2 - W).norm() / W.norm()).item(),
            "output_error": ((X @ W2.T - Y).norm() / Y.norm()).item(),
            "levels_used": q.unique().numel(), "zeros": (W2 == 0).float().mean().item()}


rows = []
for bits in [8, 4]:
    for per_channel in [False, True]:
        print()
        print(bits, "bits,", "a step per row" if per_channel else "one step for the matrix")
        for symmetric in [True, False]:
            r = try_one(bits, per_channel, symmetric)
            print("  symmetric:" if symmetric else "  asymmetric:",
                  "weight error", round(100 * r["weight_error"], 2), "%, output error",
                  round(100 * r["output_error"], 2), "%, stored as zero",
                  round(100 * r["zeros"]), "%")
            rows.append(r)

# Clipping: cover less than the full range, so that the levels sit closer together.
print()
print("4 bits, a step per row, symmetric, covering part of each row's range")
clips = []
for clip in [1.0, 0.8, 0.6, 0.4, 0.2]:
    r = try_one(4, True, True, clip)
    print(" ", clip, "of the range: weight error", round(100 * r["weight_error"], 2),
          "%, output error", round(100 * r["output_error"], 2), "%")
    clips.append(r)

# One row for the book's animation: the row whose largest entry is the middle one.
i = row_peak.argsort()[len(row_peak) // 2].item()
result = {"model": MODEL, "name": NAME, "shape": list(W.shape), "typical": typical,
          "matrix_peak": W.abs().max().item(), "row_peak_min": row_peak.min().item(),
          "row_peak_median": row_peak.median().item(), "row_peak_max": row_peak.max().item(),
          "rows": rows, "clips": clips, "row": [round(v, 5) for v in W[i].tolist()]}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
