"""Prefill and decode are two different workloads. Measure both as the prompt grows.

Prefill handles the whole prompt in one parallel pass. Decode then produces one token per
pass. A longer prompt makes prefill slower, while a decode step barely notices.
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
DECODE_STEPS = 16

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()


def now():
    torch.cuda.synchronize()  # GPU calls return early: wait for the work before reading the clock
    return time.perf_counter() * 1000


rows = []
with torch.no_grad():
    model(tok(TEXT, return_tensors="pt").input_ids.to("cuda"))  # warm up
    for S in [128, 512, 2048, 8192]:
        ids = tok(TEXT * 1000, return_tensors="pt").input_ids[:, :S].to("cuda")  # (1, S)

        start = now()
        out = model(ids, use_cache=True)  # prefill: all S tokens in one pass
        prefill = now() - start

        steps = []
        for _ in range(DECODE_STEPS):
            next_id = out.logits[:, -1].argmax(-1, keepdim=True)  # (1, 1)
            start = now()
            out = model(next_id, cache=out.cache, use_cache=True)  # decode: one token
            steps.append(now() - start)
        decode = sum(steps) / len(steps)

        print("prompt of", S, "tokens")
        print("  prefill:", round(prefill, 1), "ms, so", round(S / prefill * 1000), "tokens/s")
        print("  one decode step:", round(decode, 1), "ms, so", round(1000 / decode), "tokens/s")
        rows.append({"prompt_tokens": S, "prefill_ms": prefill, "decode_ms": decode})

Path(__file__).with_suffix(".json").write_text(json.dumps({"model": MODEL, "rows": rows}, indent=2))
