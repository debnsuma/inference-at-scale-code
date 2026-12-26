"""Send the cache in fewer bits. Fewer bytes cross the link, but both GPUs do extra work and
the cache that arrives is no longer exact. Measure all three: bytes, time and the answer.

The prompt is a list of items and shelves followed by a question about one of them, so the
answer has to be read out of the cache and a damaged cache has somewhere to show.

    uv run python 11-prefill-decode-split/04_shrink_cache.py
"""

import json
import random
import time
from pathlib import Path

import torch
from shrink import restore, shrink
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
ITEMS, ASK, STEPS = 270, 137, 64

if torch.cuda.device_count() < 2:
    print(f"This script needs at least 2 GPUs; this machine has {torch.cuda.device_count()}.")
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(MODEL)
gpu0 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda:0").eval()
gpu1 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda:1").eval()
rng = random.Random(0)
shelves = [rng.randint(1000, 9999) for _ in range(ITEMS)]
text = "".join(f"Item {i} is stored on shelf {shelf}.\n" for i, shelf in enumerate(shelves))
text += f"Question: on which shelf is item {ASK} stored?\nAnswer: Item {ASK} is stored on shelf"
ids = tok(text, return_tensors="pt").input_ids.to("cuda:0")  # (1, S)
S = ids.shape[1]


def now():
    torch.cuda.synchronize(0)
    torch.cuda.synchronize(1)
    return time.perf_counter() * 1000


@torch.no_grad()
def ship(bits):
    """Prefill on GPU 0, then send the cache to GPU 1 in `bits` bits per value (16 = as it is).
    Returns the first token, the cache on GPU 1, the bytes sent and the ms of each stage."""
    out = gpu0(ids, use_cache=True)
    first = out.logits[:, -1].argmax(-1, keepdim=True).to("cuda:1")
    tensors = [t for layer in out.cache.layers for t in (layer.keys, layer.values)]
    t0 = now()
    small = [shrink(t, bits) if bits < 16 else (t,) for t in tensors]  # on GPU 0
    t1 = now()
    landed = [[part.to("cuda:1") for part in parts] for parts in small]  # crosses the link
    t2 = now()
    back = [restore(*parts, bits, torch.bfloat16) if bits < 16 else parts[0]
            for parts in landed]  # on GPU 1
    t3 = now()
    for layer, k, v in zip(out.cache.layers, back[0::2], back[1::2], strict=True):
        layer.keys, layer.values = k, v
    sent = sum(part.numel() * part.element_size() for parts in small for part in parts)
    return first, out.cache, sent, (t1 - t0, t2 - t1, t3 - t2)


@torch.no_grad()
def decode(token, cache, follow=None):
    """Greedy decode on GPU 1. With `follow`, the next input is always the exact answer's
    token, so every step is asked the same question and the picks can be compared one by one."""
    picks, scores = [], []
    for i in range(STEPS):
        out = gpu1(token, cache=cache, use_cache=True)
        token = out.logits[:, -1].argmax(-1, keepdim=True)
        picks.append(token.item())
        scores.append(out.logits[0, -1].float())
        if follow:
            token = torch.tensor([[follow[i]]], device="cuda:1")
    return picks, torch.stack(scores)  # (steps, V)


ship(8), ship(4)  # warm up
first, cache, sent, ms = ship(16)
exact, exact_scores = decode(first, cache)
print("prompt of", S, "tokens; the right answer is shelf", shelves[ASK])
print("16 bits, the cache as it is:", round(sent / 2**20), "MB sent in", round(ms[1], 1), "ms")
print("  it answers:", repr(tok.decode([first.item()] + exact[:5])))
right = str(shelves[ASK]) in tok.decode([first.item()] + exact[:5])
rows = [{"bits": 16, "bytes": sent, "shrink_ms": 0, "copy_ms": ms[1], "restore_ms": 0,
         "same": STEPS, "score_change": 0, "pays_below_gb_per_s": None, "right": right}]
for bits in [8, 4]:
    first, cache, small, ms = ship(bits)
    picks, scores = decode(first, cache, follow=exact)
    same = sum(a == b for a, b in zip(picks, exact, strict=True))
    change = (scores - exact_scores).abs().mean().item()
    # Worth it only on a link slow enough that the bytes saved take longer than the extra work.
    pays_below = (sent - small) / 2**30 / (ms[0] + ms[2]) * 1000
    print(f"{bits} bits: {round(small / 2**20)} MB sent, shrink {round(ms[0], 1)} + copy "
          f"{round(ms[1], 1)} + restore {round(ms[2], 1)} = {round(sum(ms), 1)} ms")
    answer = tok.decode([first.item()] + picks[:5])
    print("  it answers:", repr(answer))
    print("  same next token on", same, "of", STEPS, "steps; a score moves by",
          round(change, 3), "on average")
    print("  pays for itself on links slower than", round(pays_below, 1), "GB/s")
    rows.append({"bits": bits, "bytes": small, "shrink_ms": ms[0], "copy_ms": ms[1],
                 "restore_ms": ms[2], "same": same, "score_change": change,
                 "pays_below_gb_per_s": pays_below, "right": str(shelves[ASK]) in answer})

result = {"model": MODEL, "tokens": S, "steps": STEPS, "items": ITEMS, "shelf": shelves[ASK],
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
