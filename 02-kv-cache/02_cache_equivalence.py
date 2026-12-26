"""Does a KV cache change the answer? Generate the same text both ways and compare.

The cache stores results, it does not approximate them, so the tokens must be identical
and the logits equal up to floating-point rounding.
"""

import json
from pathlib import Path

import torch
from tiny_gpt import Config, TinyGPT, cache_bytes, formula_bytes, generate_cached, generate_naive

PROMPT_LEN, STEPS = 8, 48

torch.manual_seed(0)
cfg = Config()
model = TinyGPT(cfg).eval()
prompt = torch.randint(0, cfg.vocab, (1, PROMPT_LEN))

model.positions_processed = 0
naive_ids, naive_logits = generate_naive(model, prompt, STEPS)
naive_work = model.positions_processed

model.positions_processed = 0
cached_ids, cached_logits = generate_cached(model, prompt, STEPS)
cached_work = model.positions_processed

same_tokens = torch.equal(naive_ids, cached_ids)
gap = (naive_logits - cached_logits).abs().max().item()
print("same tokens:", same_tokens)
print("largest logit gap:", gap)
print("positions computed without a cache:", naive_work)
print("positions computed with a cache:", cached_work)

# What the cache costs: K and V for every layer, head and position.
_, cache = model(prompt)
measured = cache_bytes(cache)
predicted = formula_bytes(cfg.layers, cfg.heads, cfg.width // cfg.heads, PROMPT_LEN, 4)
print("cache after the prompt:", measured, "bytes measured,", predicted, "bytes from the formula")
assert same_tokens and gap < 1e-4 and measured == predicted

result = {"same_tokens": same_tokens, "max_logit_gap": gap, "positions_naive": naive_work,
          "positions_cached": cached_work, "cache_bytes_measured": measured,
          "cache_bytes_formula": predicted}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
