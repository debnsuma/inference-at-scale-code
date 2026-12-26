"""How many conversations fit on this machine at once?

Weights are a fixed cost. The KV cache is paid again for every concurrent sequence,
so it, not the weights, decides how many users one GPU can hold.
"""

import json
from pathlib import Path

import torch
from tiny_gpt import formula_bytes
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"
RESERVE = 0.10  # keep a tenth of memory free for activations and the runtime
GB = 2**30

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda")
cfg = model.config
d = cfg.hidden_size // cfg.num_attention_heads  # width of one head

weights = model.get_memory_footprint()
total = torch.cuda.mem_get_info()[1]  # memory of one GPU, in bytes
budget = total * (1 - RESERVE) - weights

print("GPU:", torch.cuda.get_device_name(0), "with", round(total / GB), "GB")
print("weights:", round(weights / GB, 2), "GB")
print("left for the KV cache:", round(budget / GB, 1), "GB")

rows = []
for S in [1024, 4096, 16384, 32768]:
    per_user = formula_bytes(cfg.num_hidden_layers, cfg.num_key_value_heads, d, S, 2)
    users = int(budget // per_user)
    print("context of", S, "tokens:", round(per_user / 2**20), "MB per user,", users, "users fit")
    rows.append({"context": S, "bytes_per_user": per_user, "users": users})

result = {"model": MODEL, "gpu": torch.cuda.get_device_name(0), "weights_bytes": weights,
          "total_bytes": total, "reserve": RESERVE, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
