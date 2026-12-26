"""Quantise what flows through a layer as well as its weights.

Weights are known in advance. The numbers a layer receives (its activations) are different
for every prompt, so their range has to come from somewhere:
  dynamic   measured on each input as it arrives
  static    measured once, on calibration text, and fixed from then on
With weights and activations both stored as integers, the multiplication itself can be
done in integers. The last part does one layer that way and checks the answer.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F
from evaluate import CALIBRATION, HELD_OUT
from quant import dequantise, quantise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
LAYER = 13
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
mlp = model.model.layers[LAYER].mlp


def activations(text):
    """What reaches this layer's feed-forward part for a text, and two tensors inside it."""
    kept = {}
    hook = mlp.register_forward_hook(lambda m, args, out: kept.update(x=args[0][0].float()))
    with torch.no_grad():
        model(tok(text, return_tensors="pt").input_ids.to(device))
    hook.remove()
    x = kept["x"]  # (S, D)
    gate = F.silu(x @ mlp.gate_proj.weight.float().T)  # (S, 3 * D): never below -0.28
    a = gate * (x @ mlp.up_proj.weight.float().T)  # (S, 3 * D): what goes into down_proj
    return gate, a


def error(a2, a):
    return ((a2 - a).norm() / a.norm()).item()


gate_cal, a_cal = activations(CALIBRATION)
gate, a = activations(HELD_OUT)
# The very first token of any text has activations many times larger than all the others.
# It is left out here so that it does not decide every range by itself.
gate, a, gate_cal, a_cal = gate[1:], a[1:], gate_cal[1:], a_cal[1:]
result = {"model": MODEL, "layer": LAYER}

# 1. Symmetric against asymmetric, on a tensor that is almost all on one side of zero.
print("after the gate: smallest", round(gate.min().item(), 2),
      "largest", round(gate.max().item(), 2))
result["gate_range"] = [gate.min().item(), gate.max().item()]
result["one_sided"] = []
for bits in [8, 4]:
    for symmetric in [True, False]:
        q, step, zero = quantise(gate, bits, per_channel=False, symmetric=symmetric)
        e = error(dequantise(q, step, zero), gate)
        print(" ", bits, "bits,", "symmetric:" if symmetric else "asymmetric:",
              q.unique().numel(), "levels used, error", round(100 * e, 2), "%")
        result["one_sided"].append({"bits": bits, "symmetric": symmetric, "error": e,
                                    "levels_used": q.unique().numel()})

# 2. Where the range comes from. 8 bits, asymmetric, one range for the whole tensor.
W = mlp.down_proj.weight.float()  # (D, 3 * D)
y = a @ W.T  # (S, D) the exact output
print()
print("input of down_proj, 8 bits: this text spans", round(a.min().item(), 1), "to",
      round(a.max().item(), 1))
print("the calibration text spanned", round(a_cal.min().item(), 1), "to",
      round(a_cal.max().item(), 1))


def with_range(a, low, high, bits=8):
    """Quantise a to `bits` bits over the fixed range low .. high, and read it back."""
    top = 2**bits - 1
    step = (high - low) / top
    zero = torch.round(-low / step)
    q = (torch.round(a / step) + zero).clamp(0, top)
    return (q - zero) * step


low_tok, high_tok = a.amin(dim=1, keepdim=True), a.amax(dim=1, keepdim=True)  # (S, 1)
cut = torch.quantile(a_cal.abs().flatten()[::97], 0.9999)  # from a sample of the values
ranges = {
    "dynamic, one range per call": (a.min(), a.max()),
    "dynamic, one range per token": (low_tok, high_tok),
    "static, the extremes of the calibration text": (a_cal.min(), a_cal.max()),
    "static, 99.99% of the calibration text": (-cut, cut),
}
result["ranges"] = []
for label, (low, high) in ranges.items():
    a2 = with_range(a, low, high)
    e_in, e_out = error(a2, a), error(a2 @ W.T, y)
    print(" ", label + ": input error", round(100 * e_in, 2), "%, output error",
          round(100 * e_out, 2), "%")
    result["ranges"].append({"label": label, "input_error": e_in, "output_error": e_out})

# 3. The whole multiplication in integers: 8-bit weights (a step per row, symmetric) times
# 8-bit activations (one range, asymmetric). Done on the CPU, where integers can be multiplied.
qW, step_W, _ = quantise(W, 8)  # (D, 3 * D) in -127 .. 127, step_W is (D, 1)
# (S, 3 * D) in 0 .. 255, with one step and one zero point for the whole tensor
qa, step_a, zero_a = quantise(a, 8, per_channel=False, symmetric=False)
# Integers on the CPU, with the zero point taken off the activations.
qW = qW.to("cpu", torch.int32)
qa = (qa - zero_a).to("cpu", torch.int32)
total = qa @ qW.T  # (S, D) whole numbers, exact
# Two multiplications bring the totals back to floats.
y_int = total.to(device).float() * step_a * step_W.T
a2, W2 = dequantise(qa.to(device).float(), step_a, 0), dequantise(qW.to(device).float(), step_W, 0)
y_float = a2 @ W2.T  # the same rounded numbers, multiplied as floats
print()
print("integer multiply: the largest running total was", total.abs().max().item())
print("  (an 8-bit integer holds up to 127, a 32-bit one up to about 2.1 billion)")
print("  against the same rounded numbers multiplied as floats: differs by",
      round(100 * error(y_int, y_float), 4), "%")
print("  against the exact output: error", round(100 * error(y_int, y), 2), "%")
result.update(largest_total=total.abs().max().item(), int_vs_float=error(y_int, y_float),
              int_error=error(y_int, y), tokens=a.shape[0])
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
