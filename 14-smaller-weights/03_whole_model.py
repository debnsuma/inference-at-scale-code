"""Round every weight matrix of the model's blocks and ask how much the model changed.

Three scores for each way of rounding, all on text the model reads once:
  perplexity        how surprised the model is by the real next token (lower is better)
  choices changed   how often its most likely next token is no longer the original one
  bits per weight   what is stored, counting the steps and zero points
"""

import json
from pathlib import Path

import torch
from evaluate import HELD_OUT, score
from quant import block_linears, fp8_round, roundtrip
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(HELD_OUT, return_tensors="pt").input_ids.to(device)  # (1, S)

linears = block_linears(model)
original = {name: m.weight.data.clone() for name, m in linears}
in_blocks = sum(w.numel() for w in original.values())
everything = sum(p.numel() for p in model.parameters())
print("model:", MODEL, "with", round(everything / 1e9, 2), "billion weights")
print(len(linears), "weight matrices inside the blocks hold", round(in_blocks / 1e9, 2),
      "billion of them")

base_ppl, base_choice = score(model, ids)
print("text of", ids.shape[1], "tokens | 16-bit weights: perplexity", round(base_ppl, 2))

# A yardstick: change nothing in the weights and do the arithmetic in 32 bits instead of 16.
# Whatever moves here moves because two candidate tokens were almost tied.
model.float()
ppl32, choice32 = score(model, ids)
noise = (choice32 != base_choice).float().mean().item()
model.to(torch.bfloat16)
print("the same weights, arithmetic in 32 bits: perplexity", round(ppl32, 2),
      "| choices changed:", round(100 * noise, 1), "%")
print()


def fp8_per_row(w):
    peak = w.float().abs().amax(dim=1, keepdim=True)
    return (fp8_round(w.float() / peak * 448) * peak / 448).to(w.dtype)


# label -> (how to round one matrix, extra bits stored per weight for steps and zero points)
# A step or a zero point is a 16-bit number. A row of these matrices has 2,048 or 6,144
# weights, so one step per row adds under 0.01 bits per weight.
WAYS = {
    "8-bit, one step per matrix": (lambda w: roundtrip(w, 8, per_channel=False), 0),
    "8-bit, a step per row": (lambda w: roundtrip(w, 8), 0.01),
    "8-bit float, scaled per row": (fp8_per_row, 0.01),
    "4-bit, one step per matrix": (lambda w: roundtrip(w, 4, per_channel=False), 0),
    "4-bit, a step per row": (lambda w: roundtrip(w, 4), 0.01),
    "4-bit, a step per row, asymmetric": (lambda w: roundtrip(w, 4, symmetric=False), 0.02),
    "4-bit, a step per 128 weights": (lambda w: roundtrip(w, 4, group=128), 16 / 128),
    "4-bit, a step per 128, asymmetric":
        (lambda w: roundtrip(w, 4, symmetric=False, group=128), 32 / 128),
    "3-bit, a step per 128, asymmetric":
        (lambda w: roundtrip(w, 3, symmetric=False, group=128), 32 / 128),
}

rows = []
for label, (way, extra) in WAYS.items():
    for name, m in linears:
        m.weight.data = way(original[name])
    ppl, choice = score(model, ids)
    changed = (choice != base_choice).float().mean().item()
    bits = int(label[0]) + extra
    print(f"{label} ({round(bits, 2)} bits): perplexity {round(ppl, 2)},",
          "choices changed", round(100 * changed, 1), "%")
    rows.append({"label": label, "bits": bits, "perplexity": ppl, "changed": changed})

result = {"model": MODEL, "tokens": ids.shape[1], "matrices": len(linears),
          "weights_in_blocks": in_blocks, "weights": everything,
          "base_perplexity": base_ppl, "perplexity_32": ppl32, "changed_32": noise, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
