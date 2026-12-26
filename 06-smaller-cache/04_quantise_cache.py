"""Put a real model's cache into 8 or 4 bits and measure what moved.

For each storage format: how far the stored keys and values are from the originals, and
how much of the attention of the next token lands on different tokens than before.
"""

import json
from pathlib import Path

import torch
from kvquant import QuantisedCache, random_rotation
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
PASSAGE = (
    "The harbour town woke slowly. Fishing boats came back before sunrise, and by seven the "
    "market stalls along the quay were stacked with crates of mackerel and crab. A baker "
    "carried trays of warm loaves past the chandler's shop, where an old man mended nets and "
    "argued about the weather with anyone who stopped. Up the hill, the school bell rang "
    "twice, and children ran down the cobbled lane with their coats half on. Nobody hurried "
    "for long. By noon the fog had lifted, the ferry had come and gone, and the gulls had "
    "settled on the roof of the customs house to wait for the afternoon catch. In the evening "
    "the lighthouse lamp turned over the water, and the town went quiet again."
)
#           label                        key bits, value bits, rotate first
SETTINGS = {"16-bit, rotated":           (16, 16, True),
            "8-bit":                     (8, 8, False),
            "8-bit, rotated":            (8, 8, True),
            "4-bit":                     (4, 4, False),
            "4-bit, rotated":            (4, 4, True),
            "keys 8, values 4, rotated": (8, 4, True)}
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
# "eager" is the attention code that can hand back its weights, which we want to compare.
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                             attn_implementation="eager").to(device).eval()
ids = tok(PASSAGE, return_tensors="pt").input_ids.to(device)
S = ids.shape[1] - 1  # the last token is kept back, to be decoded on top of the cache

with torch.no_grad():
    cache = model(ids[:, :S], use_cache=True).cache
exact = [(layer.keys.clone(), layer.values.clone()) for layer in cache.layers]
R = random_rotation(exact[0][0].shape[-1]).to(device)  # one matrix for every layer and token


def attention_with(pairs):
    """Decode the last token on top of the given K, V rows. Returns the weights it gave to
    every token, for every head of every layer: (L, H, S + 1)."""
    for layer, (k, v) in zip(cache.layers, pairs, strict=True):
        layer.keys, layer.values = k.clone(), v.clone()
    with torch.no_grad():
        out = model(ids[:, S:], cache=cache, use_cache=True, output_attentions=True)
    return torch.stack(out.attentions)[:, 0, :, 0].float()


def error(stored, which):
    """Mean over layers of |stored - exact| / |exact|, for keys (0) or values (1)."""
    gaps = [(s[which].float() - e[which].float()).norm() / e[which].float().norm()
            for s, e in zip(stored, exact, strict=True)]
    return torch.stack(gaps).mean().item()


reference = attention_with(exact)
exact_bytes = sum(t.nelement() * t.element_size() for pair in exact for t in pair)
print(f"{S} tokens in the cache, {exact_bytes // S} bytes per token at 16 bits")

rows = []
for label, (key_bits, value_bits, rotate) in SETTINGS.items():
    store = QuantisedCache(len(exact), key_bits, value_bits, R if rotate else None)
    store.write(exact)  # quantise on write
    stored = store.read(torch.bfloat16)  # dequantise on read
    # Half the summed absolute difference: the share of attention that went elsewhere.
    moved = (attention_with(stored) - reference).abs().sum(-1).mean().item() / 2
    row = {"label": label, "bytes_per_token": store.nbytes() / S,
           "key_error": error(stored, 0), "value_error": error(stored, 1),
           "attention_moved": moved}
    rows.append(row)
    print(f"{label}: {round(row['bytes_per_token'])} bytes per token, "
          f"key error {round(100 * row['key_error'], 1)}%, "
          f"value error {round(100 * row['value_error'], 1)}%, "
          f"attention moved {round(100 * moved, 1)}%")

result = {"model": MODEL, "tokens": S, "bytes_per_token_16": exact_bytes / S, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
