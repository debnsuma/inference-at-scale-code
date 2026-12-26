"""Measure the conflict directly: what a prompt joining a pass does to everyone else in it.

Four sequences are in the middle of their answers. Time the pass that gives each of them one
token, first on their own and then with a newcomer's whole prompt in the same pass.

    uv run python 07-scheduling/02_stall.py
"""

import json
import statistics
import time
from pathlib import Path

import torch
from engine import Engine
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
RUNNING, CONTEXT, REPEATS = 4, 256, 5
PROMPTS = [128, 512, 1024, 2048, 4096]
NEWCOMER = RUNNING  # the last slot is kept for the prompt that joins

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
# A long run of plain English token ids. Every prompt is a slice of it.
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0].to(device)
engine = Engine(model, RUNNING + 1, max_len=4352)

# Four conversations with 256 tokens of context each, ready to decode.
scores = engine.run_pass([(s, text_ids[s:s + CONTEXT]) for s in range(RUNNING)])
last = scores.argmax(-1)  # (4,) the newest token of each


def timed_pass(prompt=None, running=True):
    """One pass: a decode step for the running sequences, a newcomer's prompt, or both."""
    global last
    work = [(s, last[s:s + 1]) for s in range(RUNNING)] if running else []
    if prompt is not None:
        work.append((NEWCOMER, prompt))
    torch.cuda.synchronize()
    start = time.perf_counter()
    scores = engine.run_pass(work)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    if running:
        last = scores[:RUNNING].argmax(-1)
    engine.release(NEWCOMER)
    return ms


def median_ms(**what):
    timed_pass(**what)  # warm up this shape
    return statistics.median(timed_pass(**what) for _ in range(REPEATS))


quiet = median_ms()
print(RUNNING, "sequences decoding on their own: a step takes", round(quiet, 1), "ms")
rows = []
for n in PROMPTS:
    prompt = text_ids[:n]
    mixed = median_ms(prompt=prompt)
    solo = median_ms(prompt=prompt, running=False)
    print(f"a {n}-token prompt joins: {round(mixed, 1)} ms, {round(mixed / quiet, 1)} times "
          f"longer (prompt alone: {round(solo, 1)} ms)")
    rows.append({"prompt_tokens": n, "pass_ms": mixed, "slowdown": mixed / quiet,
                 "alone_ms": solo})

result = {"model": MODEL, "running": RUNNING, "context": CONTEXT, "decode_ms": quiet,
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
