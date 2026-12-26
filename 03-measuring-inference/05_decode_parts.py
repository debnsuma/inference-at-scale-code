"""Where inside the model does a decode step spend its time?

A pair of hooks around every part of every layer waits for the GPU and reads the clock,
so each part is charged exactly its own work.
"""

import json
import time
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, STEPS = 256, 20

device = "cuda"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)

spent = defaultdict(float)  # part name -> ms, summed over the timed steps
started = {}


def watch(module, part):
    def before(mod, args):
        torch.cuda.synchronize()
        started[part] = time.perf_counter()

    def after(mod, args, output):
        torch.cuda.synchronize()
        spent[part] += (time.perf_counter() - started[part]) * 1000

    module.register_forward_pre_hook(before)
    module.register_forward_hook(after)


with torch.no_grad():
    out = model(ids, use_cache=True)  # prefill
    nxt = out.logits[:, -1:].argmax(-1)
    for _ in range(3):  # warm up before the hooks go on
        out = model(nxt, cache=out.cache, use_cache=True)

    watch(model.model.embed_tokens, "embedding")
    watch(model.lm_head, "output layer")
    watch(model.model.norm, "norms")
    for layer in model.model.layers:
        watch(layer.self_attn, "attention")
        watch(layer.mlp, "feed-forward")
        watch(layer.input_layernorm, "norms")
        watch(layer.post_attention_layernorm, "norms")

    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(STEPS):
        out = model(nxt, cache=out.cache, use_cache=True)
    torch.cuda.synchronize()
    whole = (time.perf_counter() - start) * 1000 / STEPS

parts = {name: ms / STEPS for name, ms in spent.items()}  # ms per step
parts["between the parts"] = whole - sum(parts.values())

print(f"one decode step of {MODEL}, part by part ({CONTEXT} tokens in the cache)")
for name in sorted(parts, key=parts.get, reverse=True):
    print(f"{name}: {round(parts[name], 2)} ms, {round(parts[name] / whole * 100)}%")
print("all parts:", round(whole, 1), "ms (the hooks add some waiting of their own)")

result = {"model": MODEL, "context": CONTEXT, "hooked_step_ms": whole, "parts_ms": parts}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
