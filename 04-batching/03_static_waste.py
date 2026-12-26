"""What one static batch wastes, measured three ways.

Eight requests of different lengths run as one static batch on the real model. A ninth
arrives just after the batch has started. The script counts the padding, the steps that
finished sequences sat through, and how long the latecomer waited.
"""

import json
from pathlib import Path

import torch
from batching import Clock, Request, make_workload, serve_static
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
BATCH = 8
LATE_S = 0.1  # the ninth request arrives this long after the batch starts

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 100, return_tensors="pt").input_ids[0]  # prompts are cut from this

serve_static(model, make_workload(source, 4, 0, seed=9), 4, Clock())  # warm up

reqs = make_workload(source, BATCH, 0, seed=1)  # all eight are waiting at time 0
late = Request(BATCH, source[:64], 16, arrival=LATE_S)
clock = Clock()
serve_static(model, reqs + [late], BATCH, clock)

log = [e for e in clock.log if late.rid not in e["rids"]]  # the passes of the first batch
decodes, width, batch_s = log[1:], log[0]["width"], log[-1]["t"]

print("model:", MODEL, " one static batch of", BATCH)
for r in reqs:
    print(f"request {r.rid}: prompt {len(r.prompt)} tokens + {width - len(r.prompt)} padding, "
          f"writes {r.max_new} tokens, done at {round(r.times[-1], 2)} s, "
          f"then idles {round(batch_s - r.times[-1], 2)} s")

# 1. Padding: cells of the prefill rectangle that hold no token.
cells = BATCH * width
pad_cells = cells - sum(len(r.prompt) for r in reqs)
# 2. Finished sequences: decode steps computed for a row whose answer was already complete.
slot_steps = BATCH * len(decodes)
dead_steps = sum(not alive for e in decodes for alive in e["live"])
idle_s = sum(batch_s - r.times[-1] for r in reqs)
# The same two wastes in memory, at the batch's last step.
end = decodes[-1]
per_cell = end["cache_bytes"] / (BATCH * end["width"])
pad_bytes = per_cell * (BATCH * end["width"] - sum(end["lengths"]))
dead_bytes = per_cell * sum(n for n, alive in zip(end["lengths"], end["live"], strict=True)
                            if not alive)
# 3. The latecomer: it could not join, so it waited for the whole batch.
late_wait = late.times[0] - late.arrival
late_prefill = clock.log[len(log)]["t"] - batch_s

MB = 2**20
print(f"\n1. padding: prompts padded to {width} tokens, {pad_cells} of {cells} prefill cells "
      f"are padding ({round(100 * pad_cells / cells)}%)")
print(f"2. held slots: {len(decodes)} decode steps, {dead_steps} of {slot_steps} slot-steps "
      f"computed a token for a finished sequence ({round(100 * dead_steps / slot_steps)}%)")
print(f"   the batch took {round(batch_s, 2)} s; finished sequences held their slots for "
      f"{round(idle_s, 1)} of its {round(BATCH * batch_s, 1)} slot-seconds")
print(f"   KV cache at the last step: {round(end['cache_bytes'] / MB)} MB, of which "
      f"{round(pad_bytes / MB)} MB padding and {round(dead_bytes / MB)} MB finished sequences")
print(f"3. waiting: the request that arrived {LATE_S} s after the start got its first token "
      f"after {round(late_wait, 2)} s")
print(f"   its own prefill took {round(late_prefill * 1000)} ms")

result = {
    "model": MODEL, "batch": BATCH, "width": width, "batch_s": batch_s,
    "requests": [{"rid": r.rid, "prompt": len(r.prompt), "max_new": r.max_new,
                  "done_s": r.times[-1]} for r in reqs],
    "cells": cells, "pad_cells": pad_cells, "decode_steps": len(decodes),
    "slot_steps": slot_steps, "dead_steps": dead_steps, "idle_slot_s": idle_s,
    "end_cache_bytes": end["cache_bytes"], "end_pad_bytes": pad_bytes,
    "end_dead_bytes": dead_bytes, "late_arrival_s": LATE_S, "late_wait_s": late_wait,
    "late_prefill_s": late_prefill,
}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
