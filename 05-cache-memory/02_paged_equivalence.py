"""Does it matter where the cache lives? The same text from one tensor and from scattered blocks.

Three sequences of different lengths are decoded together out of one block pool, so their
blocks end up interleaved. Each is also generated alone, the way the KV cache chapter did it,
with one growing tensor per layer. The tokens must be identical.
"""

import json
from pathlib import Path

import torch
from paged_gpt import PagedGPT, generate_contiguous, generate_paged

BLOCK_SIZE, POOL_BLOCKS = 4, 48
PROMPTS, STEPS = [5, 11, 20], [40, 25, 33]  # prompt tokens and generated tokens of each sequence

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = PagedGPT().to(device).eval()
prompts = [torch.randint(0, model.cfg.vocab, (1, n), device=device) for n in PROMPTS]

# Each sequence alone, with one growing tensor per layer.
alone = [generate_contiguous(model, p, n) for p, n in zip(prompts, STEPS, strict=True)]

# All three together, out of one pool of blocks.
pool = model.new_pool(POOL_BLOCKS, BLOCK_SIZE)
tokens, logits, tables = generate_paged(model, pool, prompts, STEPS)

same = all(a[0] == t for a, t in zip(alone, tokens, strict=True))
gap = max((a[1] - row).abs().max().item() for a, row in zip(alone, logits, strict=True))
stored = sum(t.length for t in tables)

print("pool:", POOL_BLOCKS, "blocks of", BLOCK_SIZE, "token rows")
print("shape of K:", tuple(pool.K.shape), "= (L, blocks, rows, H, d)")
print()
for name, table in zip("ABC", tables, strict=True):
    print("sequence", name, "has", table.length, "tokens in", len(table.blocks), "blocks:",
          table.blocks)
print()
print("blocks in use:", pool.in_use, "of", POOL_BLOCKS)
print("rows holding a token:", stored, " unfilled rows:", pool.in_use * BLOCK_SIZE - stored)
print("same tokens as one tensor per layer:", same)
print("largest difference between the scores:", gap)
assert same and gap < 1e-9

result = {"block_size": BLOCK_SIZE, "pool_blocks": POOL_BLOCKS, "prompts": PROMPTS,
          "steps": STEPS, "in_use": pool.in_use, "stored": stored, "same_tokens": same,
          "max_logit_gap": gap,
          "tables": [{"name": n, "length": t.length, "blocks": t.blocks}
                     for n, t in zip("ABC", tables, strict=True)]}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
