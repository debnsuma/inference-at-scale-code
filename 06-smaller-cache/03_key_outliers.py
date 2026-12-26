"""Why a low-bit cache is harder than it sounds: look at the numbers in a real cache.

A vector stored with one step is at the mercy of its largest entry. This script measures
how uneven the entries of real keys and values are, then quantises one real key, first as
it is and then after a random rotation, and counts what survives.
"""

import json
from pathlib import Path

import torch
from kvquant import dequantise, quantise, random_rotation
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "A model is trained once, but it answers requests millions of times. "
S = 512
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(TEXT * 80, return_tensors="pt").input_ids[:, :S].to(device)
with torch.no_grad():
    cache = model(ids, use_cache=True).cache


def unevenness(T):
    """T: (H_kv, S, d). How far the largest entry of a vector stands above the rest."""
    peak = T.abs().amax(dim=-1)  # (H_kv, S)
    typical = T.abs().median(dim=-1).values  # half the entries are smaller than this
    energy = T.pow(2)
    top2 = energy.topk(2, dim=-1).values.sum(-1) / energy.sum(-1)  # share held by 2 of d
    return {"peak_over_typical": (peak / typical).mean().item(), "top2_energy": top2.mean().item()}


layers = []
print("largest entry / typical entry, and share of energy in the 2 largest entries")
for i, layer in enumerate(cache.layers):
    k, v = unevenness(layer.keys[0].float()), unevenness(layer.values[0].float())
    layers.append({"layer": i, "K": k, "V": v})
    if i % 4 == 0:
        print(f"layer {i}: keys {round(k['peak_over_typical'])}x and "
              f"{round(100 * k['top2_energy'])}%, values {round(v['peak_over_typical'])}x and "
              f"{round(100 * v['top2_energy'])}%")

# One real key: layer 0, key/value head 0, the last token.
x = cache.layers[0].keys[0, 0, -1].float()  # (d,)
R = random_rotation(len(x)).to(device)
largest = x[x.abs().argsort(descending=True)[:3]].tolist()
print("\none key from layer 0. largest entries:", [round(e, 1) for e in largest],
      " median magnitude:", round(x.abs().median().item(), 2))

trials = []
for bits in [8, 4]:
    for rotate in [False, True]:
        turned = x @ R if rotate else x
        q, step = quantise(turned, bits)
        stored = dequantise(q, step)
        restored = stored @ R.T if rotate else stored
        error = ((restored - x).norm() / x.norm()).item()
        zeros = int((q == 0).sum())
        print(f"{bits} bits, rotated: {rotate}. step {round(step.item(), 2)}, "
              f"{zeros} of {len(x)} entries stored as 0, error {round(100 * error, 1)}%")
        trials.append({"bits": bits, "rotate": rotate, "step": step.item(), "zeros": zeros,
                       "levels_used": q.unique().numel(), "error": error,
                       "peak_over_typical": (turned.abs().max() / turned.abs().median()).item(),
                       "turned": turned.tolist(), "stored": stored.tolist(),
                       "restored": restored.tolist()})

# A rotation must not change what attention computes: dot products survive it.
y = cache.layers[0].keys[0, 0, 0].float()
print("\ndot product of two keys:", round((x @ y).item(), 2),
      " after rotating both:", round(((x @ R) @ (y @ R)).item(), 2))

result = {"model": MODEL, "tokens": S, "head_dim": len(x), "layers": layers,
          "vector": x.tolist(), "median_magnitude": x.abs().median().item(),
          "largest": largest, "trials": trials,
          "dot": (x @ y).item(), "dot_rotated": ((x @ R) @ (y @ R)).item()}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
