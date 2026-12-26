"""How much of a decode step is the cost of asking, and not of computing?

Three numbers for the same step (one new token, a short context in the cache):
    1. when Python had finished queueing the step, and when the GPU had finished it
    2. the same step in a twin of the model that is about a thousand times smaller:
       the same layers and the same operations, with almost no numbers in them
    3. how many separate programs (kernels) the step launches on the GPU
"""

import copy
import json
import statistics
import time
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, STEPS = 256, 20

device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)


@torch.no_grad()
def decode_step(m, ids):
    """Time a decode step of model m twice over: until queued, and until done."""
    out = m(ids, use_cache=True)  # prefill
    nxt = out.logits[:, -1:].argmax(-1)
    queued, done = [], []
    for step in range(STEPS + 3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        out = m(nxt, cache=out.cache, use_cache=True)
        queued_ms = (time.perf_counter() - start) * 1000  # Python has control back
        torch.cuda.synchronize()
        done_ms = (time.perf_counter() - start) * 1000  # the GPU has really finished
        if step >= 3:  # the first steps pay one-time setup
            queued.append(queued_ms)
            done.append(done_ms)
    return statistics.median(queued), statistics.median(done)


queued_ms, step_ms = decode_step(model, ids)

# The twin: same depth, same code path, almost nothing to compute.
small = copy.deepcopy(model.config)
small.hidden_size, small.intermediate_size, small.vocab_size = 64, 192, 1024
small.num_attention_heads, small.num_key_value_heads, small.head_dim = 4, 2, 16
twin = type(model)(small).to(device, torch.bfloat16).eval()
twin_queued_ms, twin_ms = decode_step(twin, ids % small.vocab_size)

# Last, because the profiler slows down whatever runs after it: count the launches.
with torch.no_grad():
    out = model(ids, use_cache=True)
    nxt = out.logits[:, -1:].argmax(-1)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        model(nxt, cache=out.cache, use_cache=True)
        torch.cuda.synchronize()
kernels = sum("CUDA" in str(e.device_type) and not e.name.startswith("Mem")
              for e in prof.events())

weights = sum(p.numel() for p in model.parameters())
twin_weights = sum(p.numel() for p in twin.parameters())
print(f"one decode step of {MODEL}, {CONTEXT} tokens in the cache")
print("the whole step:", round(step_ms, 1), "ms")
print("Python had queued all of it after:", round(queued_ms, 1), "ms")
print("kernels launched:", kernels)
print("the same step in the tiny twin:", round(twin_ms, 1), "ms",
      f"({round(weights / twin_weights)} times fewer weights)")
print(f"\nWith almost nothing to compute, the twin still takes "
      f"{round(twin_ms / step_ms * 100)}% of the real step.")

result = {"model": MODEL, "context": CONTEXT, "step_ms": step_ms, "queued_ms": queued_ms,
          "twin_step_ms": twin_ms, "twin_queued_ms": twin_queued_ms, "kernels": kernels,
          "parameters": weights, "twin_parameters": twin_weights}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
