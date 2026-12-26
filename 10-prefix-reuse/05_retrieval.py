"""Retrieval prompts: the same documents in a different order are a different prefix.

Thirty questions each retrieve three documents out of eight. The prompt is a system prompt,
the documents and the question. The documents are laid out in three ways and the tokens found
in the cache are counted. Then one document's cached rows are reused behind a different
document, which is the reuse a prefix cache refuses, to see what would go wrong.
"""

import json
import random
import statistics
from pathlib import Path

import torch
from radix_cache import RadixCache
from serve import serve
from transformers import AutoModelForCausalLM, DynamicCache

MODEL = "Qwen/Qwen3-1.7B"
DOC, QUESTION = 400, 40  # tokens in a document and in a question

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
rng = random.Random(0)


def text(n):
    return [rng.randrange(1000, 50000) for _ in range(n)]


system, docs = text(200), [text(DOC) for _ in range(8)]
popularity = [8, 7, 6, 5, 4, 3, 2, 1]  # document 0 is retrieved most often
shelf = [3, 6, 0, 5, 1, 7, 2, 4]  # a fixed order that knows nothing about popularity
requests = []
for _ in range(30):
    chosen = []
    while len(chosen) < 3:  # three different documents, the most relevant first
        d = rng.choices(range(8), popularity)[0]
        if d not in chosen:
            chosen.append(d)
    requests.append((chosen, text(QUESTION)))

LAYOUTS = {
    "as retrieved": lambda chosen: chosen,
    "one fixed order": lambda chosen: sorted(chosen, key=shelf.index),
    "most popular first": lambda chosen: sorted(chosen),
}

serve(model, RadixCache(10**9), system + docs[0])  # warm up
result = {"model": MODEL, "requests": len(requests), "system_tokens": len(system),
          "doc_tokens": DOC, "layouts": []}
for name, order in LAYOUTS.items():
    tree, found, total, ttfts, first_rows = RadixCache(budget=10**9), 0, 0, [], []
    for chosen, question in requests:
        used = order(chosen)
        prompt = system + [t for d in used for t in docs[d]] + question
        _, hit, ttft = serve(model, tree, prompt, text(20))
        found, total = found + hit, total + len(prompt)
        ttfts.append(ttft)
        first_rows.append({"docs": used, "hit": hit, "tokens": len(prompt)})
    print(name, "| found", str(round(100 * found / total)) + "% of", total,
          "prompt tokens | first token after", round(statistics.mean(ttfts), 1), "ms")
    result["layouts"].append({"name": name, "hit_rate": found / total, "found": found,
                              "prompt_tokens": total, "ttft_ms": statistics.mean(ttfts),
                              "tree_tokens": tree.tokens, "first": first_rows[:6]})

# The reuse a prefix cache refuses: document D was cached behind X. Use those rows behind Y.
with torch.no_grad():
    X, Y, D, question = docs[0], docs[1], docs[2], text(QUESTION)
    behind_x = model(torch.tensor([system + X + D], device="cuda"), use_cache=True).cache
    behind_y = model(torch.tensor([system + Y + D], device="cuda"), use_cache=True).cache
    cut = len(system) + DOC  # where D begins: the same position in both prompts
    gap = []  # per layer: how far D's values behind X are from D's values behind Y
    spliced = []
    for bx, by in zip(behind_x.layers, behind_y.layers, strict=True):
        vx = bx.values[:, :, cut:].float()  # (1, H_kv, DOC, d): D's values behind X
        vy = by.values[:, :, cut:].float()  # and behind Y
        gap.append(((vx - vy).norm() / vy.norm()).item())
        # Y's rows for everything before D, then D's rows as computed behind X.
        keys = torch.cat([by.keys[:, :, :cut], bx.keys[:, :, cut:]], dim=2)
        values = torch.cat([by.values[:, :, :cut], bx.values[:, :, cut:]], dim=2)
        spliced.append((keys, values))
    q = torch.tensor([question], device="cuda")
    honest = model(q, cache=behind_y, use_cache=True).logits[0]  # (QUESTION, V)
    wrong = model(q, cache=DynamicCache(spliced), use_cache=True).logits[0]
    changed = (honest.argmax(-1) != wrong.argmax(-1)).sum().item()

print()
print("document D cached behind X, reused behind Y: relative difference of its values")
for layer in [0, 1, 2, 4, 8, 16, len(gap) - 1]:
    print("  layer", layer, ":", round(gap[layer], 3))
print("  largest, in layer", gap.index(max(gap)), ":", round(max(gap), 3))
print("with the reused rows the model's first choice changes at", changed, "of", QUESTION,
      "positions")

result["splice"] = {"gap": gap, "changed": changed, "positions": QUESTION}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
