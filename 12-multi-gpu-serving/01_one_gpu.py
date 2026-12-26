"""The baseline: the whole model on one GPU, written out by hand.

First check that the plain forward pass in model.py picks the same tokens as the library.
Then time one decode step at several batch sizes. Every other script of the chapter is
compared with these numbers.
"""

import json
import time
from pathlib import Path

import torch
from model import MODEL, forward, load_weights
from transformers import AutoModelForCausalLM, AutoTokenizer

TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, STEPS = 256, 32

tok = AutoTokenizer.from_pretrained(MODEL)
prompt = tok(TEXT * 40, return_tensors="pt").input_ids[:, :CONTEXT].cuda()  # (1, CONTEXT)
layers, shared = load_weights("cuda")


@torch.no_grad()
def generate(ids):
    caches = [None] * len(layers)
    logits = forward(ids, layers, shared, caches, torch.arange(CONTEXT, device="cuda"))  # prefill
    tokens, times = [], []
    for step in range(STEPS):
        next_id = logits.argmax(-1, keepdim=True)  # (B, 1)
        tokens.append(next_id)
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits = forward(next_id, layers, shared, caches,
                         torch.tensor([CONTEXT + step], device="cuda"))
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return torch.cat(tokens, 1), sorted(times)[STEPS // 2]  # the middle step time, in ms


# The same 32 tokens from the library's own model.
library = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).cuda().eval()
with torch.no_grad():
    theirs = library.generate(prompt, max_new_tokens=STEPS, do_sample=False)[:, CONTEXT:]
del library
ours, _ = generate(prompt)
same = int((ours == theirs).sum())
print("tokens equal to the library's:", same, "of", STEPS)
print("they begin:", tok.decode(ours[0, :12]))

rows = []
for B in [1, 16, 256, 1024]:
    _, ms = generate(prompt.repeat(B, 1))
    print("batch", B, ":", round(ms, 1), "ms per step,", round(B * 1000 / ms), "tokens/s")
    rows.append({"batch": B, "step_ms": ms, "tokens_per_s": B * 1000 / ms})

weights = sum(t.numel() * 2 for w in layers for t in w.values()) + shared["embed"].numel() * 2
print("weights on the GPU:", round(weights / 2**30, 2), "GB")
result = {"model": MODEL, "context": CONTEXT, "same_tokens": same, "steps": STEPS,
          "rows": rows, "weights_bytes": weights}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
