"""Hand the decode step to the compiler, and count what it costs to do so.

`torch.compile` traces the Python of the step once, fuses neighbouring small operations
into single kernels, and from then on runs the result without going back through the
Python line by line. The mode "reduce-overhead" also records the kernels as a CUDA graph.
The first call pays for all of that, so the first call is timed on its own.
"""

import json
import os
import statistics
import tempfile
import time
from pathlib import Path

# The compiler keeps its work on disk. Start from an empty folder so the first call below
# shows the full cost, as on a machine that has never compiled this model.
os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp()

import torch  # noqa: E402
from launches import compiler_works, count_kernels  # noqa: E402
from static_step import decode_step, fill_cache, new_cache, rope_table  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, S_MAX, STEPS = 256, 512, 32

device = "cuda"
torch.set_grad_enabled(False)
if not compiler_works():
    raise SystemExit
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)  # (1, CONTEXT)

out = model(ids, use_cache=True)  # prefill
K, V = new_cache(model, 1, S_MAX)
cos, sin = rope_table(model, S_MAX)
fill_cache(K, V, out.cache)
first = out.logits[:, -1].argmax(-1)  # (1,)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def generate(step_fn, feed=None):
    """32 steps. Each step is fed the token it picked, or the given ones if there are any.
    Returns the tokens picked and the time of each step."""
    token, picked, times = first.clone(), [], []
    for step in range(STEPS):
        pos = torch.tensor([CONTEXT + step], device=device)
        start = now()
        token = step_fn(model, token, pos, K, V, cos, sin).argmax(-1).clone()
        times.append((now() - start) * 1000)
        picked.append(token.item())
        if feed:
            token = torch.tensor([feed[step]], device=device)
    return picked, times


eager_tokens, times = generate(decode_step)
eager_ms = statistics.median(times[3:])
pos = torch.tensor([CONTEXT], device=device)
eager_kernels = count_kernels(lambda: decode_step(model, first, pos, K, V, cos, sin))
print("plain step:", round(eager_ms, 1), "ms per token,", eager_kernels, "kernels")
result = {"model": MODEL, "steps": STEPS, "eager_ms": eager_ms, "eager_kernels": eager_kernels}

for mode in ["default", "reduce-overhead"]:
    compiled = torch.compile(decode_step, mode=mode)
    tokens, times = generate(compiled, feed=eager_tokens)  # fed the plain step's tokens
    same = sum(a == b for a, b in zip(tokens, eager_tokens, strict=True))
    step_ms = statistics.median(times[8:])
    print(f'\ntorch.compile(decode_step, mode="{mode}")')
    print("  first three calls:", [round(t / 1000, 2) for t in times[:3]], "seconds")
    print("  after that:", round(step_ms, 1), "ms per token, speedup", round(eager_ms / step_ms, 1))
    print("  same token as the plain step on", same, "of", STEPS, "steps")
    result[mode] = {"first_calls_s": [t / 1000 for t in times[:3]], "step_ms": step_ms,
                    "same_tokens": same}
    kernels = count_kernels(lambda: compiled(model, first, pos, K, V, cos, sin))  # noqa: B023
    print("  kernels launched from Python:", kernels)
    result[mode]["kernels"] = kernels

# A second process finds the compiler's work on disk. Forget what is in memory and see.
torch._dynamo.reset()
compiled = torch.compile(decode_step)
tokens, times = generate(compiled)
print("\ncompiling again with the work already on disk:", round(times[0] / 1000, 1), "s")
result["cached_first_call_s"] = times[0] / 1000

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
