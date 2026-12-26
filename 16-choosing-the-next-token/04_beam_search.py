"""Beam search on a real model, and what it costs a server.

Part one: does keeping W candidates find a likelier continuation than greedy does?
Part two: the price. Each beam is a row of the batch and a row of the KV cache, and every
step the cache rows are copied into the order of the surviving beams.
"""

import json
import statistics
import textwrap
import time
from pathlib import Path

import torch
from beams import blocks_held, cache_bytes, expand, reorder
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
PROMPT = "The best thing about living by the sea is"
TEXT = "Inference is the part of machine learning that users actually touch. "
NEW_TOKENS = 24
WIDTHS = [1, 2, 4, 8]
BLOCK = 16  # tokens per cache block, for the sharing count
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()


def now():
    torch.cuda.synchronize()  # wait for the GPU before reading the clock
    return time.perf_counter() * 1000


@torch.no_grad()
def beam_search(ids, W, steps=NEW_TOKENS):
    out = model(ids, use_cache=True)  # the prompt once, as a single row: (1, S)
    logp = out.logits[:, -1].float().log_softmax(-1)  # (1, V)
    total = torch.zeros(1, device=device)  # log-probability of each beam so far
    seqs = ids[:, :0]  # (1, 0): what each beam has written
    trace, step_ms, reorder_ms = [], [], []
    for _ in range(steps):
        parent, token, total = expand(logp, total, W)  # each (W,)
        if W > 1:  # greedy has one beam and nothing to reorder
            start = now()
            reorder(out.cache, parent)  # row i becomes a copy of row parent[i]
            reorder_ms.append(now() - start)
        seqs = torch.cat([seqs[parent], token[:, None]], dim=1)  # (W, tokens written)
        trace.append({"parent": parent.tolist(), "total": total.tolist(),
                      "token": [tok.decode(t) for t in token]})
        start = now()
        out = model(token[:, None], cache=out.cache, use_cache=True)  # W rows, 1 token each
        step_ms.append(now() - start)
        logp = out.logits[:, -1].float().log_softmax(-1)  # (W, V)
    own, shared = blocks_held(seqs.tolist(), ids.shape[1], BLOCK)
    return {"width": W, "context": ids.shape[1], "text": tok.decode(seqs[0]),
            "total_logp": total[0].item(), "trace": trace,
            "step_ms": statistics.median(step_ms[2:]),
            "reorder_ms": statistics.median(reorder_ms[2:]) if W > 1 else 0.0,
            "cache_bytes": cache_bytes(out.cache), "blocks_own": own, "blocks_shared": shared}


beam_search(tok(PROMPT, return_tensors="pt").input_ids.to(device), 2, steps=4)  # warm up

print("Part one: the likeliest continuation found, by number of beams")
ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)
quality = [beam_search(ids, W) for W in WIDTHS]
for r in quality:
    print(r["width"], "beams")
    print(textwrap.indent(textwrap.fill(" ".join(r["text"].split()), 88), "  "))
    print("  log-probability of this text:", round(r["total_logp"], 2))
small = beam_search(ids, 3, steps=6)  # a small one, to draw step by step

print()
print("Part two: what each step costs")
cost = []
for S in [256, 2048]:
    ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :S].to(device)
    for W in WIDTHS:
        r = beam_search(ids, W)
        del r["trace"]
        cost.append(r)
        print("context", S, "|", W, "beams | step", round(r["step_ms"], 1), "ms | reorder",
              round(r["reorder_ms"], 2), "ms | cache", round(r["cache_bytes"] / 2**20), "MB |",
              r["blocks_own"], "blocks, or", r["blocks_shared"], "if shared")

for r in quality:
    del r["trace"]
result = {"model": MODEL, "prompt": PROMPT, "new_tokens": NEW_TOKENS, "block": BLOCK,
          "quality": quality, "small": small, "cost": cost}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
