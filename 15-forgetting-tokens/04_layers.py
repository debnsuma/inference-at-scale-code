"""Do all layers deserve the same number of rows?

Part 1 measures how spread out attention is in each layer: how many rows a token needs,
on average, to account for 90% of where it looks. Part 2 spends the same total memory three
ways: the same rows for every layer, more rows for the layers whose attention is spread out,
and the opposite as a control. The rule inside each layer is heavy hitters + recent.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from eviction import all_but_lowest, cache_bytes, keep_rows, priorities
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
N = 1536  # tokens of the document that are used
SCORED = 512  # the last predictions are the ones compared
BUDGET = 128  # rows per layer, on average
SMALLEST = 16  # no layer gets fewer rows than this
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                             attn_implementation="eager").to(device).eval()

text = (Path(__file__).parent / "document.txt").read_text()
ids = tok(text, return_tensors="pt").input_ids[:, :N].to(device)  # (1, N)
target = ids[0, -SCORED:]

# Part 1: one pass with the full cache, keeping the attention weights of every layer.
with torch.no_grad():
    out = model(ids, output_attentions=True)
everything = out.logits[0, -SCORED - 1:-1].float()  # (SCORED, V)
best = everything.argmax(-1)
need, on_first = [], []
for a in out.attentions:  # a: (1, H, N, N)
    looks = a[0, :, -SCORED:].float()  # (H, SCORED, N): where late tokens look
    on_first.append(looks[:, :, 0].mean().item())  # share on the first token
    weights = looks.sort(dim=-1, descending=True).values
    rows = (weights.cumsum(-1) < 0.9).sum(-1) + 1  # rows that hold 90%
    need.append(rows.float().mean().item())
del out
L, half = len(need), len(need) // 2
print("share of attention that lands on the first token, in %")
print(f"  first token, layers 0 to {half - 1}:", *[round(100 * s) for s in on_first[:half]])
print(f"  first token, layers {half} to {L - 1}:", *[round(100 * s) for s in on_first[half:]])
print("rows that hold 90% of a token's attention")
print(f"  rows needed, layers 0 to {half - 1}:", *[round(n) for n in need[:half]])
print(f"  rows needed, layers {half} to {L - 1}:", *[round(n) for n in need[half:]])

# Part 2: three ways to hand out the same number of rows.
share = torch.tensor(need) / sum(need)
by_need = (share * (BUDGET - SMALLEST) * L).round().int() + SMALLEST  # more where it is spread
order = share.argsort()
against = torch.empty_like(by_need)
against[order] = by_need[order.flip(0)]  # the same budgets, handed to the wrong layers
PLANS = {"same for every layer": [BUDGET] * L, "by need": by_need.tolist(),
         "against need": against.tolist()}
# A single new token may look at every stored row, so there is no mask to build. Saying so
# lets the layers hold different numbers of rows.
NO_MASK = {"full_attention": None}


@torch.no_grad()
def run(budgets):
    start = min(budgets)
    out = model(ids[:, :start], use_cache=True, output_attentions=True)  # nothing to drop yet
    cache = out.cache
    position = [torch.arange(start, device=device) for _ in cache.layers]
    score = [a.float().sum(dim=(0, 1, 2)) for a in out.attentions]  # (start,)
    logits = []
    for t in range(start, N - 1):
        for i, layer in enumerate(cache.layers):
            if len(position[i]) < budgets[i]:
                continue  # this layer still has room
            p = priorities("heavy hitters + recent", position[i], score[i], budgets[i] // 2)
            keep = all_but_lowest(p[None])  # (1, rows - 1)
            keep_rows(layer, keep)
            position[i], score[i] = position[i][keep[0]], score[i][keep[0]]
        where = torch.tensor([[t]], device=device)
        out = model(ids[:, t:t + 1], cache=cache, position_ids=where, attention_mask=NO_MASK,
                    use_cache=True, output_attentions=True)
        for i, a in enumerate(out.attentions):  # a: (1, H, 1, rows of this layer)
            score[i] = F.pad(score[i], (0, 1)) + a.float().sum(dim=(0, 1, 2))
            position[i] = torch.cat([position[i], where[0]])
        if t >= N - SCORED - 1:
            logits.append(out.logits[0, -1].float())
    return torch.stack(logits), cache  # (SCORED, V)


rows = []
print()
for name, budgets in PLANS.items():
    logits, cache = run(budgets)
    agreement = (logits.argmax(-1) == best).float().mean().item()
    perplexity = math.exp(F.cross_entropy(logits, target).item())
    print(name + ":", sum(budgets), "rows in all,", round(cache_bytes(cache) / 2**20, 1), "MB,",
          round(100 * agreement, 1), "% agree, perplexity", round(perplexity, 2))
    print("  rows in layers 0, 9, 18, 27:", budgets[0], budgets[9], budgets[18], budgets[27])
    rows.append({"plan": name, "budgets": budgets, "bytes": cache_bytes(cache),
                 "agreement": agreement, "perplexity": perplexity})

result = {"model": MODEL, "tokens": N, "scored": SCORED, "budget": BUDGET, "need": need,
          "on_first": on_first,
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
