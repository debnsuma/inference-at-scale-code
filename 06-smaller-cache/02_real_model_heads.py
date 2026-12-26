"""What does a real model do? Read the head counts from its weights and its cache.

Three pieces of evidence that the model shares key and value heads: the sizes of its
projection matrices, the shape of its cache, and an experiment that erases one key/value
head at a time and records which query heads notice.
"""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "A model is trained once, but it answers requests millions of times. "
S, LAYER = 256, 0
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
attn = model.model.layers[LAYER].self_attn
H, d = model.config.num_attention_heads, model.config.head_dim

# 1. The projection matrices. A Linear stores its weight as (outputs, inputs).
outputs = {name: getattr(attn, name + "_proj").weight.shape[0] for name in "qkv"}
for name, n in outputs.items():
    print(f"W_{name.upper()} has {n} outputs = {n // d} heads * {d}")

# 2. The cache itself.
ids = tok(TEXT * 40, return_tensors="pt").input_ids[:, :S].to(device)
with torch.no_grad():
    cache = model(ids, use_cache=True).cache
exact = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
K = exact[LAYER][0]  # (B, H_kv, S, d)
H_kv = K.shape[1]
measured = sum(t.nelement() * t.element_size() for pair in exact for t in pair)
print(f"\none layer's K after {S} tokens: {tuple(K.shape)}")
print("cache measured:", measured / 2**20, "MB")
print("with a K, V head for every query head:", measured * H // H_kv / 2**20, "MB")

# 3. Which query heads read which key/value head? Erase the stored values of one key/value
# head, decode one token, and see which heads' outputs moved. The input of the output
# projection holds the H head outputs side by side.
seen = {}
attn.o_proj.register_forward_pre_hook(lambda module, args: seen.update(x=args[0]))


def head_outputs(erase=None):
    for layer, (k, v) in zip(cache.layers, exact, strict=True):
        layer.keys, layer.values = k.clone(), v.clone()
    if erase is not None:
        cache.layers[LAYER].values[:, erase] = 0
    with torch.no_grad():
        model(ids[:, :1], cache=cache, use_cache=True)
    return seen["x"].float().view(H, d)  # (H, d): one row per query head


normal = head_outputs()
readers = []
print()
for j in range(H_kv):
    moved = (head_outputs(erase=j) - normal).abs().amax(dim=-1) > 0  # (H,)
    readers.append(torch.nonzero(moved).flatten().tolist())
    print(f"erase K,V head {j}: query heads {readers[-1]} change")

result = {"model": MODEL, "heads": H, "kv_heads": H_kv, "head_dim": d,
          "layers": len(exact), "tokens": S, "proj_outputs": outputs, "k_shape": list(K.shape),
          "cache_bytes": measured, "unshared_bytes": measured * H // H_kv, "readers": readers}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
