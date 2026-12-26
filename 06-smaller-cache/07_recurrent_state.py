"""A model that keeps no per-token cache in most of its layers.

Some recent models replace attention, in most layers, with a layer that folds every token
into a state of fixed size. This script reads the layer list of one small such model from
its published configuration, then runs it and weighs what it keeps between steps at three
context lengths: the part that grows with the context and the part that does not.
"""

import json
from pathlib import Path

import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3.5-0.8B"
TEXT = "A model is trained once, but it answers requests millions of times. "
device = "cuda" if torch.cuda.is_available() else "cpu"

# The library reports that it runs these layers with its plain PyTorch code, which is
# slower but computes the same state. This script measures memory, so that is fine.
transformers.logging.set_verbosity_error()

# 1. The published configuration: which kind of layer sits at each depth?
config = json.loads(Path(hf_hub_download(MODEL, "config.json")).read_text())["text_config"]
kinds = config["layer_types"]
count = {kind: kinds.count(kind) for kind in sorted(set(kinds))}
print(MODEL, "has", len(kinds), "layers:", count)
print("attention sits at depths", [i for i, k in enumerate(kinds) if k == "full_attention"])

# 2. Run it and weigh what each kind of layer keeps.
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()


def tensors(layer):
    """Every tensor one layer of the cache holds: K and V, or its recurrent state."""
    for item in vars(layer).values():
        for t in item.values() if isinstance(item, dict) else [item]:
            if torch.is_tensor(t) and t.ndim > 0:
                yield t


rows = []
for S in [256, 1024, 4096]:
    ids = tok(TEXT * 640, return_tensors="pt").input_ids[:, :S].to(device)
    with torch.no_grad():
        cache = model(ids, use_cache=True).cache
    size = {"full_attention": 0, "linear_attention": 0}
    for kind, layer in zip(kinds, cache.layers, strict=True):
        size[kind] += sum(t.nelement() * t.element_size() for t in tensors(layer))
    rows.append({"tokens": S, "attention_bytes": size["full_attention"],
                 "recurrent_bytes": size["linear_attention"]})
    print(f"{S} tokens: attention layers keep {round(size['full_attention'] / 2**20, 1)} MB, "
          f"recurrent layers keep {round(size['linear_attention'] / 2**20, 1)} MB")

state = [list(t.shape) for t in tensors(cache.layers[kinds.index("linear_attention")])]
print("state of one recurrent layer: tensors of shape", state)

per_token = (rows[2]["attention_bytes"] - rows[0]["attention_bytes"]) / (4096 - 256)
fixed = rows[0]["recurrent_bytes"]
# The same model with attention in every layer would pay the per-layer price in all of them.
all_attention = per_token / count["full_attention"] * len(kinds)
break_even = fixed / (all_attention - per_token)
print("grows by", round(per_token / 1024), "KB per token, plus", round(fixed / 2**20, 1),
      "MB that never grows")
print("with attention in every layer:", round(all_attention / 1024), "KB per token")
print("the two are equal at about", round(break_even), "tokens")

result = {"model": MODEL, "layers": len(kinds), "kinds": kinds, "count": count,
          "heads": config["num_attention_heads"], "kv_heads": config["num_key_value_heads"],
          "head_dim": config["head_dim"], "rows": rows, "state_shapes": state,
          "per_token_bytes": per_token, "fixed_bytes": fixed,
          "all_attention_per_token_bytes": all_attention, "break_even_tokens": break_even}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
