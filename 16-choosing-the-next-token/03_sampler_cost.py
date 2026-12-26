"""What choosing a token costs, next to the pass through the model that produced the scores.

Every sampler is timed on the real scores of a real decode step, for one sequence and for a
batch of 32. The last line moves the scores to the CPU first, as a simple server might.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from samplers import (
    apply_temperature,
    draw,
    greedy,
    keep_top_k,
    keep_top_p,
    penalise_repeats,
    sample,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT = 256
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()


def timed(fn, repeats=30):
    """Median time of fn in ms. The GPU is waited for before each reading of the clock."""
    times = []
    for _ in range(repeats + 3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return statistics.median(times[3:])  # the first three are warm-up


@torch.no_grad()
def measure(B):
    ids = tok(TEXT * 100, return_tensors="pt").input_ids[:, :CONTEXT].to(device).repeat(B, 1)
    state = {"out": model(ids, use_cache=True)}  # prefill: (B, S) in, the cache out

    def forward():  # one decode step: one new token per sequence, the rest from the cache
        state["out"] = model(ids[:, -1:], cache=state["out"].cache, use_cache=True)

    forward_ms = timed(forward, repeats=15)
    scores = state["out"].logits[:, -1].float()  # (B, V)
    samplers = {
        "greedy": lambda: greedy(scores),
        "temperature, draw": lambda: draw(apply_temperature(scores, 0.8)),
        "top-k 50, draw": lambda: draw(keep_top_k(scores, 50)),
        "top-p 0.9, draw": lambda: draw(keep_top_p(scores, 0.9)),
        "repetition penalty, greedy": lambda: greedy(penalise_repeats(scores, ids, 1.3)),
        "all of them": lambda: sample(scores, seen=ids, penalty=1.3, T=0.8, k=50, p=0.9),
    }
    print()
    print("batch of", B, "| V =", scores.shape[-1], "| forward pass:", round(forward_ms, 2), "ms")
    costs = {}
    for name, fn in samplers.items():
        costs[name] = timed(fn)
        print(" ", name + ":", round(costs[name], 3), "ms,",
              round(100 * costs[name] / forward_ms, 1), "% of the forward pass")

    # The same top-p filter with the scores copied to the CPU first.
    cpu_ms = timed(lambda: draw(keep_top_p(scores.cpu(), 0.9)), repeats=5)
    print("  top-p 0.9 on the CPU:", round(cpu_ms, 1), "ms,",
          round(100 * cpu_ms / forward_ms), "% of the forward pass")
    return {"batch": B, "vocabulary": scores.shape[-1], "forward_ms": forward_ms,
            "samplers": costs, "top_p_cpu_ms": cpu_ms}


rows = [measure(B) for B in [1, 32]]
result = {"model": MODEL, "context": CONTEXT, "vocabulary": rows[0]["vocabulary"], "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
