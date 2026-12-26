"""Where does the time of a verifying pass go when the GPU is busy with a batch?

Script 01 found that with 16 conversations in a pass, checking several tokens per
conversation costs about twice a pass with one token each. This script takes the two passes
apart with PyTorch's profiler, which reports the GPU time of every operation, and sorts the
operations into four kinds of work.
"""

import json
from collections import Counter
from pathlib import Path

import torch
from spec import kind_of_work, rollback
from torch.profiler import ProfilerActivity, profile
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET = "Qwen/Qwen3-4B"
CONTEXT, BUSY = 512, 16
NEW_TOKENS = [1, 2, 16]
TEXT = "Inference is the part of machine learning that users actually touch. "

tok = AutoTokenizer.from_pretrained(TARGET)
target = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16).to("cuda").eval()
ids = tok(TEXT * 100, return_tensors="pt").input_ids[:, :CONTEXT + 32].to("cuda")
ids = ids.expand(BUSY, -1)  # (B, S)

rows = []
with torch.no_grad():
    cache = target(ids[:, :CONTEXT], use_cache=True).cache
    for n in NEW_TOKENS:
        new = ids[:, CONTEXT:CONTEXT + n]
        for _ in range(3):  # warm up this shape
            target(new, cache=cache, use_cache=True)
            rollback(cache, CONTEXT)
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            target(new, cache=cache, use_cache=True)
            torch.cuda.synchronize()
        rollback(cache, CONTEXT)
        ms = Counter()
        for op in prof.key_averages():
            if op.key.startswith("aten::"):  # GPU time each operation spent in its own kernels
                ms[kind_of_work(op.key)] += op.self_device_time_total / 1000
        print(BUSY, "conversations,", n, "new tokens each:", round(sum(ms.values()), 1),
              "ms on the GPU")
        print("  matrix multiplications", round(ms["matrix multiplications"], 1),
              "ms | attention", round(ms["attention"], 1), "ms | copying",
              round(ms["copying"], 1), "ms | other", round(ms["everything else"], 1), "ms")
        rows.append({"new_tokens": n, "total_ms": sum(ms.values()), **ms})

result = {"target": TARGET, "context": CONTEXT, "busy_batch": BUSY, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
