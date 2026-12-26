"""How much does a decode step slow down when it carries more sequences?

One sequence leaves most of the GPU idle during decode. Put B sequences in the same pass
and time the step: if it barely grows, the extra B - 1 tokens were nearly free.
"""

import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from batching import Request, cache_bytes, decode_step, prefill
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT = 256  # tokens every sequence already holds
BATCHES = [1, 2, 4, 8, 16, 32, 64]
STEPS = 16

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
prompt = tok(TEXT * 100, return_tensors="pt").input_ids[0, :CONTEXT]


def timed(fn, *args):
    """Milliseconds for fn(*args). A GPU call returns early, so wait for it before each reading."""
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000


warm = prefill(model, [Request(0, prompt, STEPS)])
for _ in range(3):  # the first passes pay one-time setup costs
    decode_step(model, warm)

rows = []
print("model:", MODEL, " context:", CONTEXT, "tokens per sequence")
for B in BATCHES:
    batch = prefill(model, [Request(b, prompt, STEPS) for b in range(B)])
    decode_step(model, batch)
    step = statistics.median(timed(decode_step, model, batch) for _ in range(STEPS))
    held = cache_bytes(batch)
    print(f"batch {B}: one step {round(step, 1)} ms, {round(step / B, 2)} ms per token, "
          f"{round(B * 1000 / step)} tokens/s, KV cache {round(held / 2**20)} MB")
    rows.append({"batch": B, "step_ms": step, "per_token_ms": step / B,
                 "tokens_per_s": B * 1000 / step, "cache_bytes": held})

# One layer on its own: the largest matrix of a block applied to 1 row and to 2 rows.
weight = model.model.layers[0].mlp.gate_proj.weight
layer_us = {}
for B in (1, 2):
    x = torch.randn(B, 1, weight.shape[1], device=device, dtype=weight.dtype)
    layer_us[B] = statistics.median(timed(F.linear, x, weight) for _ in range(200)) * 1000
print(f"one layer alone: {round(layer_us[1])} microseconds for 1 row, "
      f"{round(layer_us[2])} for 2 rows")

result = {"model": MODEL, "context": CONTEXT, "rows": rows,
          "layer_us_1": layer_us[1], "layer_us_2": layer_us[2]}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
