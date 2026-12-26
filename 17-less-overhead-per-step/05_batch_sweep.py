"""The step as the batch grows: plain, compiled, recorded, and compiled then recorded.

Overhead is paid once for a step, whatever the step carries, so removing it matters most
when the step carries little. Each batch size is a new shape: the compiler makes a new
version for it and a new recording has to be made.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from launches import compiler_works
from static_step import decode_step, fill_cache, new_cache, rope_table
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, S_MAX = 256, 512
BATCHES = [1, 4, 16, 64]

device = "cuda"
torch.set_grad_enabled(False)
if not compiler_works():
    raise SystemExit
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
prompt = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)  # (1, CONTEXT)
cos, sin = rope_table(model, S_MAX)
pos = torch.tensor([CONTEXT], device=device)

# dynamic=False: one specialised version for each shape, never a general one
compiled_step = torch.compile(decode_step, dynamic=False)


def timed(fn):
    times = []
    for _ in range(23):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times[3:])  # the first calls pay one-time setup


rows = []
for B in BATCHES:
    out = model(prompt.repeat(B, 1), use_cache=True)  # prefill B copies of the prompt
    K, V = new_cache(model, B, S_MAX)  # for each layer (B, H_kv, S_MAX, d)
    fill_cache(K, V, out.cache)
    token = out.logits[:, -1].argmax(-1)  # (B,)

    eager = timed(lambda: decode_step(model, token, pos, K, V, cos, sin))  # noqa: B023

    compiled_step(model, token, pos, K, V, cos, sin)  # compiles a version for this B
    compiled = timed(lambda: compiled_step(model, token, pos, K, V, cos, sin))  # noqa: B023

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # record the plain step for this B
        decode_step(model, token, pos, K, V, cos, sin)
    recorded = timed(graph.replay)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):  # record the compiled step: fewer kernels in the recording
        compiled_step(model, token, pos, K, V, cos, sin)
    both = timed(graph.replay)

    print("batch of", B)
    print("  plain:", round(eager, 1), "ms |", round(B / eager * 1000), "tokens/s")
    print("  compiled:", round(compiled, 1), "ms |", round(B / compiled * 1000), "tokens/s")
    print("  recorded:", round(recorded, 1), "ms |", round(B / recorded * 1000), "tokens/s")
    print("  compiled, then recorded:", round(both, 1), "ms |", round(B / both * 1000), "tokens/s")
    rows.append({"batch": B, "eager_ms": eager, "compiled_ms": compiled, "graph_ms": recorded,
                 "both_ms": both})

Path(__file__).with_suffix(".json").write_text(json.dumps({"model": MODEL, "rows": rows}, indent=2))
