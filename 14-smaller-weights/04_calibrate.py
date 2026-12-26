"""Choose how much of each row's range to cover, with and without looking at real inputs.

Covering less of the range (clipping) brings the levels closer together and squashes the
few largest weights. The right amount differs from row to row, so it is searched for:

  without data   pick the clip that leaves the rounded weights closest to the originals
  with data      pick the clip that leaves the row's OUTPUT closest, on inputs the matrix
                 really receives. This is calibration: a short text is run through the
                 model once and the input of every matrix is kept.
"""

import json
from pathlib import Path

import torch
from evaluate import CALIBRATION, HELD_OUT, score
from quant import block_linears, roundtrip
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
CLIPS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(HELD_OUT, return_tensors="pt").input_ids.to(device)
calibration_ids = tok(CALIBRATION, return_tensors="pt").input_ids.to(device)

linears = block_linears(model)
original = {name: m.weight.data.clone() for name, m in linears}

# Calibration: one pass over the calibration text, keeping what goes into every matrix.
inputs = {}
hooks = [m.register_forward_hook(lambda m, args, out, name=name: inputs.update({name: args[0][0]}))
         for name, m in linears]
with torch.no_grad():
    model(calibration_ids)
for h in hooks:
    h.remove()
print("calibration text:", calibration_ids.shape[1], "tokens | scored on", ids.shape[1],
      "tokens of other text")


def best_clip(W, bits, X=None):
    """For every row of W (out, in), the clip in CLIPS with the smallest error.

    X: (S, in) inputs seen during calibration. Without it the error is measured on the
    weights themselves; with it, on the outputs W @ x.
    """
    W = W.float()
    best_error = torch.full((W.shape[0],), float("inf"), device=W.device)
    best = torch.ones(W.shape[0], 1, device=W.device)
    for clip in CLIPS:
        gap = roundtrip(W, bits, clip=clip) - W  # (out, in)
        if X is not None:
            # (out, S): the error each row makes on each input
            gap = gap @ X.float().T
        error = gap.pow(2).sum(dim=1)
        better = error < best_error
        best_error[better] = error[better]
        best[better] = clip
    return best  # (out, 1)


base_ppl, base_choice = score(model, ids)
print("16-bit weights: perplexity", round(base_ppl, 2))

rows = []
for bits in [4, 3]:
    print()
    print(bits, "bits, a step per row")
    for label in ["full range", "clip chosen without data", "clip chosen with calibration"]:
        clips = []
        for name, m in linears:
            W = original[name]
            clip = 1.0
            if label != "full range":
                clip = best_clip(W, bits, inputs[name] if "calibration" in label else None)
                clips.append(clip.mean().item())
            m.weight.data = roundtrip(W, bits, clip=clip)
        ppl, choice = score(model, ids)
        changed = (choice != base_choice).float().mean().item()
        mean_clip = sum(clips) / len(clips) if clips else 1.0
        print(f"  {label} (average {round(mean_clip, 2)}): perplexity {round(ppl, 1)},",
              "choices changed", round(100 * changed, 1), "%")
        rows.append({"bits": bits, "label": label, "perplexity": ppl, "changed": changed,
                     "mean_clip": mean_clip})

result = {"model": MODEL, "tokens": ids.shape[1], "calibration_tokens": calibration_ids.shape[1],
          "base_perplexity": base_ppl, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
