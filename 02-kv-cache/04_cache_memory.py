"""What the KV cache costs in memory: the formula, checked against the real tensors.

    bytes = 2 * L * H_kv * d * S * bytes_per_value        (per sequence)

2 is for K and V, L layers, H_kv key/value heads, d head width, S tokens so far.
"""

import json
from pathlib import Path

import torch
from tiny_gpt import formula_bytes
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()

cfg = model.config
L, H_kv = cfg.num_hidden_layers, cfg.num_key_value_heads
d = cfg.hidden_size // cfg.num_attention_heads  # width of one head
print("model:", MODEL, "| L =", L, "| H_kv =", H_kv, "| d =", d)

rows = []
for S in [256, 1024, 4096, 8192]:
    ids = tok(TEXT * 1000, return_tensors="pt").input_ids[:, :S].to("cuda")
    with torch.no_grad():
        cache = model(ids, use_cache=True).cache
    K = cache.layers[0].keys  # (B, H_kv, S, d)
    measured = sum(t.numel() * t.element_size() for layer in cache.layers
                   for t in (layer.keys, layer.values))
    predicted = formula_bytes(L, H_kv, d, S, K.element_size())
    assert measured == predicted
    print(S, "tokens:", round(measured / 2**20, 1), "MB measured,",
          round(predicted / 2**20, 1), "MB from the formula, K is", tuple(K.shape))
    rows.append({"tokens": S, "measured_bytes": measured, "formula_bytes": predicted})

per_token = formula_bytes(L, H_kv, d, 1, 2)
print("Every new token adds", round(per_token / 1024), "KB to the cache of one sequence.")

# The same formula for other models, from their published configurations.
MODELS = {
    "GPT-2 small": {"layers": 12, "kv_heads": 12, "head_dim": 64, "context": 1024},
    "Qwen3-1.7B": {"layers": 28, "kv_heads": 8, "head_dim": 128, "context": 32768},
    "Qwen3-4B": {"layers": 36, "kv_heads": 8, "head_dim": 128, "context": 32768},
    "Llama 3.1 8B": {"layers": 32, "kv_heads": 8, "head_dim": 128, "context": 131072},
    "Llama 3.3 70B": {"layers": 80, "kv_heads": 8, "head_dim": 128, "context": 131072},
}
table = []
print()
for name, m in MODELS.items():
    one = formula_bytes(m["layers"], m["kv_heads"], m["head_dim"], 1, 2)  # bytes per token
    full = one * m["context"]
    print(name, "|", round(one / 1024), "KB per token |",
          round(full / 2**30, 2), "GB at its full context of", m["context"])
    table.append({"model": name, **m, "bytes_per_token": one, "bytes_full_context": full})

result = {"model": MODEL, "layers": L, "kv_heads": H_kv, "head_dim": d,
          "bytes_per_token": per_token, "rows": rows, "models": table}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
