"""Keep part of one long sequence's cache in host memory, and pay for it on every token.

A context of 8,192 tokens is prefilled once. Then a decode step is timed with the cache of
the last 0, 7, 14, 21 or all 28 layers living in pinned host memory. A layer cannot run
attention on rows that are not on the GPU, so the rows of every offloaded layer cross the
link on every single step.
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
S, STEPS = 8192, 8

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
L = model.config.num_hidden_layers

rows = []
with torch.no_grad():
    ids = tok(TEXT * 1000, return_tensors="pt").input_ids[:, :S].to("cuda")  # (1, S)
    out = model(ids, use_cache=True)  # prefill
    next_id = out.logits[:, -1].argmax(-1, keepdim=True)
    cache = out.cache
    on_gpu = [(layer.keys, layer.values) for layer in cache.layers]  # (1, H_kv, S, d) each
    on_host = [(k.cpu().pin_memory(), v.cpu().pin_memory()) for k, v in on_gpu]
    layer_bytes = 2 * on_gpu[0][0].numel() * on_gpu[0][0].element_size()  # K and V of a layer

    for offloaded in [0, 7, 14, 21, 28]:
        times, tokens = [], []
        for _ in range(STEPS + 1):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for i, layer in enumerate(cache.layers):
                if i >= L - offloaded:  # this layer's rows live in host memory: fetch them
                    layer.keys, layer.values = (t.to("cuda") for t in on_host[i])
                else:  # this layer's rows never left the GPU
                    layer.keys, layer.values = on_gpu[i]
            logits = model(next_id, cache=cache, use_cache=True).logits
            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000)
            tokens.append(logits[:, -1].argmax().item())
            # Every step here starts from the same S rows. A real engine would also send the
            # one new row of each offloaded layer back to the host, which is 4 KB a layer.
        ms = sum(times[1:]) / STEPS  # the first step is a warm-up
        crossing = offloaded * layer_bytes
        print(offloaded, "of", L, "layers in host memory:", round(ms, 1), "ms per token,",
              round(crossing / 2**20), "MB crossing on every step")
        rows.append({"offloaded": offloaded, "ms": ms, "bytes_per_step": crossing,
                     "token": tokens[-1]})

same = len({r["token"] for r in rows}) == 1
print("the next token is the same wherever the cache lives:", same)
assert same
result = {"model": MODEL, "tokens": S, "layers": L, "layer_bytes": layer_bytes, "same": same,
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
