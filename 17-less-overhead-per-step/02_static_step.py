"""A decode step we own: the same answer as the library's, on shapes that never change.

The library's step and the hand-written one in static_step.py run side by side for 32
tokens. They must pick the same tokens. Then each is timed, and its kernels are counted.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from launches import count_kernels
from static_step import decode_step, fill_cache, new_cache, rope_table
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, S_MAX, STEPS = 256, 512, 32

device = "cuda"
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)  # (1, CONTEXT)


def timed(fn):
    """Median over 20 calls of: when Python had control back, and when the GPU had finished."""
    queued, done = [], []
    for _ in range(23):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        queued.append((time.perf_counter() - start) * 1000)
        torch.cuda.synchronize()
        done.append((time.perf_counter() - start) * 1000)
    return statistics.median(queued[3:]), statistics.median(done[3:])


out = model(ids, use_cache=True)  # prefill, by the library
K, V = new_cache(model, 1, S_MAX)  # for each layer (1, H_kv, S_MAX, d), allocated once
cos, sin = rope_table(model, S_MAX)
fill_cache(K, V, out.cache)
first = out.logits[:, -1].argmax(-1)  # (1,)

# Generate with both. The library's cache grows by a row each step. Ours stays as it is.
token, same, gap = first, 0, 0.0
for step in range(STEPS):
    pos = torch.tensor([CONTEXT + step], device=device)
    out = model(token[:, None], cache=out.cache, use_cache=True)
    theirs = out.logits[:, -1]
    ours = decode_step(model, token, pos, K, V, cos, sin)
    same += int(ours.argmax(-1).item() == theirs.argmax(-1).item())
    gap = max(gap, (ours.float() - theirs.float()).abs().max().item())
    token = theirs.argmax(-1)
print("same token on", same, "of", STEPS, "steps, largest difference in a score:", round(gap, 3))
print("the library's keys are now", tuple(out.cache.layers[0].keys.shape),
      "and ours are still", tuple(K[0].shape))

pos = torch.tensor([CONTEXT], device=device)
cache = model(ids, use_cache=True).cache
steps = {
    "library": lambda: model(first[:, None], cache=cache, use_cache=True),
    "static": lambda: decode_step(model, first, pos, K, V, cos, sin),
}
result = {"model": MODEL, "context": CONTEXT, "s_max": S_MAX, "steps": STEPS,
          "same_tokens": same, "max_gap": gap}
for name, fn in steps.items():
    queued_ms, step_ms = timed(fn)
    kernels = count_kernels(fn)
    print(name, "step:", kernels, "kernels,", round(step_ms, 1), "ms, of which Python was busy for",
          round(queued_ms, 1), "ms")
    result[name] = {"kernels": kernels, "step_ms": step_ms, "queued_ms": queued_ms}

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
