"""Delete rows from a real model's KV cache and keep going.

The cache is a pair of tensors per layer, K and V, with one row per token. Forgetting old
tokens is a slice. Two things are measured: the memory that comes back, and what happens to
the next-token predictions, once with the new token told where it really is in the text and
once without.
"""

import json
from pathlib import Path

import torch
from eviction import cache_bytes
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
S = 1024  # tokens read before anything is dropped
WINDOW = 256  # rows the small cache may hold
STEPS = 256  # tokens to predict after that
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()

text = (Path(__file__).parent / "document.txt").read_text()
ids = tok(text, return_tensors="pt").input_ids[:, :S + STEPS].to(device)  # (1, S + STEPS)


@torch.no_grad()
def predict(window, tell_position):
    """Read S tokens, then predict the following ones, feeding in the real text each step."""
    cache = model(ids[:, :S], use_cache=True).cache  # prefill: S rows per layer
    guesses = []
    for t in range(S, S + STEPS):
        if window:
            # Keep the newest rows, leaving room for the one this step adds.
            for layer in cache.layers:  # K and V become (1, H_kv, window - 1, d)
                layer.keys = layer.keys[:, :, -(window - 1):]
                layer.values = layer.values[:, :, -(window - 1):]
        # Left alone, the model takes the number of rows in the cache as the
        # position of the new token. Once rows are dropped that is wrong.
        where = torch.tensor([[t]], device=device) if tell_position else None
        new = ids[:, t:t + 1]  # (1, 1)
        out = model(new, cache=cache, position_ids=where, use_cache=True)
        guesses.append(out.logits[0, -1].argmax().item())
    return torch.tensor(guesses), cache


full, full_cache = predict(window=None, tell_position=True)
right, small_cache = predict(window=WINDOW, tell_position=True)
wrong, _ = predict(window=WINDOW, tell_position=False)

rows_full = full_cache.layers[0].keys.shape[2]
rows_small = small_cache.layers[0].keys.shape[2]
agree_right = (right == full).float().mean().item()
agree_wrong = (wrong == full).float().mean().item()

print("full cache:", rows_full, "rows per layer,", round(cache_bytes(full_cache) / 2**20, 1), "MB")
print("small cache:", rows_small, "rows per layer,",
      round(cache_bytes(small_cache) / 2**20, 1), "MB")
print("K of one layer:", tuple(full_cache.layers[0].keys.shape), "->",
      tuple(small_cache.layers[0].keys.shape))
print()
print("next tokens predicted:", STEPS)
print("same as the full cache, position given:", round(100 * agree_right, 1), "%")
print("same as the full cache, position not given:", round(100 * agree_wrong, 1), "%")

result = {"model": MODEL, "prefill": S, "window": WINDOW, "steps": STEPS,
          "rows_full": rows_full, "rows_small": rows_small,
          "bytes_full": cache_bytes(full_cache), "bytes_small": cache_bytes(small_cache),
          "agree_right": agree_right, "agree_wrong": agree_wrong}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
