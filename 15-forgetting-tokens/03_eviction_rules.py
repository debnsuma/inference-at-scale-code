"""Three rules for which row to drop when the cache is full, on the same text, at the same size.

    window                  drop the oldest row
    first tokens + window   drop the oldest row, but never the opening tokens
    heavy hitters + recent  drop the row that has received the least attention so far,
                            but never one of the newest rows

The three rules run side by side as a batch of three copies of the text. Each layer keeps its
own rows, so under the third rule different layers end up remembering different tokens.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from eviction import all_but_lowest, cache_bytes, keep_rows, priorities
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
RULES = ["window", "first tokens + window", "heavy hitters + recent"]
N = 1536  # tokens of the document that are used
SCORED = 512  # the last predictions are the ones compared
BUDGETS = [64, 128, 256]  # rows the cache may hold, per layer
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
# "eager" attention is the plain implementation that can hand back its weights.
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                             attn_implementation="eager").to(device).eval()

text = (Path(__file__).parent / "document.txt").read_text()
ids = tok(text, return_tensors="pt").input_ids[:, :N].to(device)  # (1, N)
target = ids[0, -SCORED:]
B = len(RULES)


@torch.no_grad()
def run(budget):
    batch = ids.repeat(B, 1)  # (B, N): one copy of the text per rule
    out = model(batch[:, :budget], use_cache=True, output_attentions=True)  # nothing to drop yet
    cache = out.cache
    # For every layer and rule: where each stored row sits in the text, and the attention
    # it has received, added over heads and over the tokens that looked at it. Both (B, rows).
    pos = [torch.arange(budget, device=device).repeat(B, 1) for _ in cache.layers]
    score = [a.float().sum(dim=(1, 2)) for a in out.attentions]  # a: (B, H, budget, budget)
    half = budget // 2  # the newest rows that the third rule never drops
    logits = []
    for t in range(budget, N - 1):
        # Make room: each layer drops a row.
        for i, layer in enumerate(cache.layers):
            priority = torch.stack([
                priorities(rule, pos[i][b],
                           score[i][b], half)
                for b, rule in enumerate(RULES)])
            # (B, budget - 1) rows that stay
            keep = all_but_lowest(priority)
            keep_rows(layer, keep)
            pos[i] = pos[i].gather(1, keep)
            score[i] = score[i].gather(1, keep)
        # Decode token t at its true position.
        where = torch.full((B, 1), t,
                           device=device)
        out = model(batch[:, t:t + 1],
                    cache=cache,
                    position_ids=where,
                    use_cache=True,
                    output_attentions=True)
        # Add the attention each row received.
        for i, a in enumerate(out.attentions):
            # a: (B, H, 1, budget)
            paid = a.float().sum(dim=(1, 2))
            score[i] = F.pad(score[i], (0, 1))
            score[i] = score[i] + paid
            pos[i] = torch.cat([pos[i], where],
                               dim=1)
        if t >= N - SCORED - 1:
            logits.append(out.logits[:, -1].float())
    return torch.stack(logits, dim=1), cache, pos  # (B, SCORED, V)


with torch.no_grad():
    everything = model(ids).logits[0, -SCORED - 1:-1].float()  # the full cache: (SCORED, V)
best = everything.argmax(-1)
full_perplexity = math.exp(F.cross_entropy(everything, target).item())
print("full cache:", N, "rows, perplexity", round(full_perplexity, 2))

rows, kept = [], {}
for budget in BUDGETS:
    logits, cache, pos = run(budget)
    print()
    print("cache of", budget, "rows per layer,", round(cache_bytes(cache) / B / 2**20, 1), "MB")
    for b, rule in enumerate(RULES):
        agreement = (logits[b].argmax(-1) == best).float().mean().item()
        perplexity = math.exp(F.cross_entropy(logits[b], target).item())
        print(" ", rule + ":", round(100 * agreement, 1), "% agree, perplexity",
              round(perplexity, 2))
        rows.append({"budget": budget, "rule": rule, "agreement": agreement,
                     "perplexity": perplexity, "bytes": cache_bytes(cache) // B})
    # Which tokens each layer still holds at the end, under the heavy hitter rule.
    kept[budget] = [p[2].tolist() for p in pos]

# What did the heavy hitter rule hold on to, in a middle layer, beyond the newest rows?
middle = len(kept[BUDGETS[0]]) // 2
old = kept[BUDGETS[0]][middle][:BUDGETS[0] // 2]
print()
print("old tokens still held by layer", middle, "with", BUDGETS[0], "rows:")
words = [repr(tok.decode(ids[0, p])) for p in old]
for k in range(0, len(words), 8):  # eight to a line
    print(" ", " | ".join(words[k:k + 8]))

result = {"model": MODEL, "tokens": N, "scored": SCORED, "full_perplexity": full_perplexity,
          "rules": RULES, "rows": rows, "kept": kept, "middle_layer": middle,
          "old_tokens": [tok.decode(ids[0, p]) for p in old]}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
