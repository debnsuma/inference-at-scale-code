"""What each saving does to the number of users that fit, and what reading it back costs.

Chapter 2 divided the memory left beside the weights by the cache of one user. This script
does the same division with the cache measured in each of this chapter's storage formats.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from kvquant import QuantisedCache, random_rotation
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "A model is trained once, but it answers requests millions of times. "
S, CONTEXTS, RESERVE = 1024, [1024, 4096, 16384, 32768], 0.10
#          label                       key bits, value bits
FORMATS = {"16-bit, shared heads":     (16, 16),
           "8-bit":                    (8, 8),
           "keys 8-bit, values 4-bit": (8, 4),
           "4-bit":                    (4, 4)}
device = "cuda"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
H, H_kv = model.config.num_attention_heads, model.config.num_key_value_heads
R = random_rotation(model.config.head_dim).to(device)


def timed(fn):
    """Milliseconds for fn(), the median of five calls. A GPU call returns before the work
    is done, so wait for the GPU before each reading of the clock."""
    samples = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


ids = tok(TEXT * 160, return_tensors="pt").input_ids[:, :S + 1].to(device)
with torch.no_grad():
    cache = model(ids[:, :S], use_cache=True).cache
exact = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]

# Memory left for caches: the whole GPU, less a reserve, less the weights (as in chapter 2).
total = torch.cuda.mem_get_info()[1]
weights = model.get_memory_footprint()
budget = total * (1 - RESERVE) - weights
print("memory", round(total / 2**30), "GB, weights", round(weights / 2**30, 2),
      "GB, left for caches", round(budget / 2**30, 1), "GB")

formats = []
for label, (key_bits, value_bits) in FORMATS.items():
    store = QuantisedCache(len(exact), key_bits, value_bits, None if key_bits == 16 else R)
    store.write(exact)
    store.read(torch.bfloat16)  # warm up
    read_ms = timed(lambda store=store: store.read(torch.bfloat16))
    formats.append({"label": label, "bytes_per_token": store.nbytes() / S, "read_ms": read_ms})

# No weights exist for this model with a K, V head per query head, so that row is the
# measured 16-bit cache scaled up by H / H_kv.
formats.insert(0, {"label": "16-bit, a K,V head per query head",
                   "bytes_per_token": formats[0]["bytes_per_token"] * H / H_kv, "read_ms": None})

print("users that fit at contexts of", CONTEXTS, "tokens")
for f in formats:
    f["users"] = [int(budget // (f["bytes_per_token"] * c)) for c in CONTEXTS]
    print(f"{f['label']}: {round(f['bytes_per_token'] / 1024, 1)} KB per token, users {f['users']}")

with torch.no_grad():
    model(ids[:, S:], cache=cache, use_cache=True)  # warm up
    decode_ms = timed(lambda: model(ids[:, S:], cache=cache, use_cache=True))
print(f"\nreading a {S}-token cache back into floats, all layers:")
for f in formats[2:]:
    print(f"{f['label']}: {round(f['read_ms'], 1)} ms")
print("one decode step of the model:", round(decode_ms, 1), "ms")

result = {"model": MODEL, "tokens": S, "contexts": CONTEXTS, "total_bytes": total,
          "weights_bytes": weights, "reserve": RESERVE, "formats": formats,
          "decode_ms": decode_ms}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
