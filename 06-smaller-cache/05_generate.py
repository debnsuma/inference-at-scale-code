"""Generate text on top of a quantised cache and compare it with the 16-bit text.

Every row the model writes is quantised into a store. Before every step the store hands
back floats. Two questions per format: for how many tokens is the text identical, and how
many next-token choices agree when the 16-bit text is fed in?
"""

import json
from pathlib import Path

import torch
from kvquant import QuantisedCache, random_rotation
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TOKENS = 128  # generated per prompt
PROMPTS = ["Explain in detail how a refrigerator keeps food cold.",
           "Write a short story about a lighthouse keeper who finds a message in a bottle.",
           "Describe step by step how to bake a loaf of bread from scratch."]
#           label                        key bits, value bits, rotate first
SETTINGS = {"16-bit, rotated":           (16, 16, True),
            "8-bit":                     (8, 8, False),
            "8-bit, rotated":            (8, 8, True),
            "4-bit":                     (4, 4, False),
            "4-bit, rotated":            (4, 4, True),
            "keys 8, values 4, rotated": (8, 4, True)}
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
L = model.config.num_hidden_layers
R = random_rotation(model.config.head_dim).to(device)


@torch.no_grad()
def decode(ids, store, follow=None):
    """Greedy decoding on top of `store`. With `follow`, those tokens are fed in instead of
    the model's own choices, so that every step can be compared with the reference text.
    Returns the token the model chose at every step."""
    out = model(ids, use_cache=True)  # prefill
    cache = out.cache
    store.write([(layer.keys, layer.values) for layer in cache.layers])  # quantise on write
    choices = []
    for step in range(TOKENS):
        choice = out.logits[:, -1].argmax(-1, keepdim=True)
        choices.append(choice.item())
        nxt = choice if follow is None else torch.tensor([[follow[step]]], device=device)
        for layer, (K, V) in zip(cache.layers, store.read(torch.bfloat16), strict=True):
            layer.keys, layer.values = K, V  # dequantise on read: the model sees floats
        out = model(nxt, cache=cache, use_cache=True)  # it adds one exact row per layer
        store.write([(layer.keys[:, :, -1:], layer.values[:, :, -1:]) for layer in cache.layers])
    return choices


prompts = []
for question in PROMPTS:
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    prompts.append(tok(text, return_tensors="pt").input_ids.to(device))

# The reference: the same loop with a store that keeps the 16-bit rows untouched.
reference = [decode(ids, QuantisedCache(L, 16, 16)) for ids in prompts]
# The first words of the first text, without the marks the model uses for bold type.
words = tok.decode(reference[0][:16]).replace("*", "").split()[:9]
print("reference text:", " ".join(words), "...")

rows = []
for label, (key_bits, value_bits, rotate) in SETTINGS.items():
    same_until, kept = [], []
    for ids, text in zip(prompts, reference, strict=True):
        store = QuantisedCache(L, key_bits, value_bits, R if rotate else None)
        choices = decode(ids, store, follow=text)
        agree = [a == b for a, b in zip(choices, text, strict=True)]
        same_until.append(agree.index(False) if False in agree else TOKENS)
        kept.append(sum(agree) / TOKENS)
    rows.append({"label": label, "same_until": same_until, "choices_kept": sum(kept) / len(kept)})
    print(f"{label}: same text for {same_until} of {TOKENS} tokens, "
          f"{round(100 * rows[-1]['choices_kept'], 1)}% of choices kept")

result = {"model": MODEL, "tokens": TOKENS, "prompts": PROMPTS, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
