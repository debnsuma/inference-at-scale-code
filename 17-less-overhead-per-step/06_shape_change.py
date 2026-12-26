"""What happens to a compiled step and to a recording when a shape changes.

The cache is given one more slot, then another, the way a growing cache would be. The
compiled step notices (it checks the shapes of its inputs before every call) and goes
back to the compiler. A recording checks nothing: it replays the kernels it recorded, on
the memory it recorded them on.
"""

import json
import os
import statistics
import tempfile
import time
from pathlib import Path

os.environ["TORCHINDUCTOR_CACHE_DIR"] = tempfile.mkdtemp()  # nothing compiled in advance

import torch  # noqa: E402
from launches import compiler_works  # noqa: E402
from static_step import decode_step, fill_cache, new_cache, rope_table  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT = 256
SLOTS = [512, 513, 514, 1024, 512]  # S_max of the cache handed to each call, in order

device = "cuda"
torch.set_grad_enabled(False)
if not compiler_works():
    raise SystemExit
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)  # (1, CONTEXT)
out = model(ids, use_cache=True)  # prefill
token = out.logits[:, -1].argmax(-1)  # (1,)
pos = torch.tensor([CONTEXT], device=device)


def cache_of(S_max):
    K, V = new_cache(model, 1, S_max)
    fill_cache(K, V, out.cache)
    return K, V, *rope_table(model, S_max)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


compiled = torch.compile(decode_step)
rows = []
for S_max in SLOTS:
    K, V, cos, sin = cache_of(S_max)
    start = now()
    logits = compiled(model, token, pos, K, V, cos, sin)
    first_s = now() - start
    times = []
    for _ in range(13):
        start = now()
        compiled(model, token, pos, K, V, cos, sin)
        times.append((now() - start) * 1000)
    step_ms = statistics.median(times[3:])
    right = decode_step(model, token, pos, K, V, cos, sin).argmax(-1).item()
    print("cache of", S_max, "slots: first call", round(first_s, 2), "s, then",
          round(step_ms, 1), "ms per step, right token:", logits.argmax(-1).item() == right)
    rows.append({"s_max": S_max, "first_s": first_s, "step_ms": step_ms,
                 "same": logits.argmax(-1).item() == right})

# A recording, made on a cache of 512 slots.
K, V, cos, sin = cache_of(512)
graph = torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    recorded = decode_step(model, token, pos, K, V, cos, sin)  # (1, V) scores
graph.replay()
before = recorded.clone()

# Now give the names new tensors: another token, and a cache of 1024 slots. The recording
# still reads the old ones, so they are kept alive here. Freed, their memory could be
# handed to something else, and the recording would read and write that instead.
old = (token, K, V, cos, sin)
token = (token + 1) % model.config.vocab_size
K, V, cos, sin = cache_of(1024)
graph.replay()
moved = (recorded.float() - before.float()).abs().max().item()
fresh = decode_step(model, token, pos, K, V, cos, sin)
off = (fresh.float() - recorded.float()).abs().max().item()
print("\nA recording made on 512 slots, replayed after its inputs were replaced by new tensors:")
print("  its scores changed by", moved)
print("  a plain step on the new inputs gives scores that differ from them by", round(off, 1))

result = {"model": MODEL, "rows": rows, "graph_moved": moved, "graph_off": off}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
