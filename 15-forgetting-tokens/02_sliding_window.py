"""How much does a sliding window lose? Next-token agreement and perplexity against its size.

A cache that keeps the newest W rows lets every token look at itself and the W - 1 tokens
before it. One full pass with a table saying exactly that gives the same predictions as
stepping through the text with a sliding cache, and it takes a fraction of the time.
The same sweep is repeated with the first few tokens of the text always kept.
"""

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from eviction import window_table
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
N = 1536  # tokens of the document that are used
SCORED = 512  # the last predictions are the ones compared: by then the text is long
FIRST = 4  # opening tokens that the second sweep never drops
WINDOWS = [16, 32, 64, 128, 256, 512, 1024]
OPENINGS = [0, 1, 2, 4, 16]  # for one window size: how many opening tokens need keeping?
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()

text = (Path(__file__).parent / "document.txt").read_text()
ids = tok(text, return_tensors="pt").input_ids[:, :N].to(device)  # (1, N)
target = ids[0, -SCORED:]  # the token that really came next, for each scored prediction


@torch.no_grad()
def predict(table=None):
    """Scores for the token after each of the last SCORED positions: (SCORED, V)."""
    mask = None if table is None else table.to(device)[None, None]  # (1, 1, N, N)
    logits = model(ids, attention_mask=mask).logits[0].float()  # (N, V)
    return logits[-SCORED - 1:-1]


def perplexity(logits):
    return math.exp(F.cross_entropy(logits, target).item())


everything = predict()  # every token sees all the tokens before it
best = everything.argmax(-1)
print("document:", N, "tokens, the last", SCORED, "predictions are scored")
print("full cache:", N, "rows, perplexity", round(perplexity(everything), 2))

rows = [{"window": W, "kept_fraction": W / N} for W in WINDOWS]
for name, first in [("window", 0), ("first", FIRST)]:
    print()
    print("newest rows only" if first == 0
          else f"newest rows and the first {first} tokens")
    for row in rows:
        W = row["window"]
        # One pass, with the band in place of the triangle.
        logits = predict(window_table(N, W, first))
        agreement = (logits.argmax(-1) == best).float().mean().item()
        print(" ", W, "rows:", round(100 * agreement, 1),
              "% agree, perplexity", round(perplexity(logits), 2))
        row[name + "_agreement"] = agreement
        row[name + "_perplexity"] = perplexity(logits)

W = 256
openings = []
print()
print("a cache of", W, "rows, by how many opening tokens it never drops")
for first in OPENINGS:
    logits = predict(window_table(N, W, first))
    agreement = (logits.argmax(-1) == best).float().mean().item()
    print(" ", first, "kept:", round(100 * agreement, 1), "% agree, perplexity",
          round(perplexity(logits), 2))
    openings.append({"first": first, "agreement": agreement, "perplexity": perplexity(logits)})

result = {"model": MODEL, "tokens": N, "scored": SCORED, "first": FIRST,
          "full_perplexity": perplexity(everything), "rows": rows,
          "openings_window": W, "openings": openings}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
