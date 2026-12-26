"""Static and continuous batching side by side, one column per pass through the model.

Ten small requests share four slots. The clock here counts passes, not seconds, so the
schedule is exact and can be drawn: one row per slot, one column per pass.
"""

import json
from pathlib import Path

import torch
from batching import Clock, Request, serve_continuous, serve_static
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
SLOTS = 4
#           arrives at pass, prompt tokens, tokens to write
SCENARIO = [(0, 6, 12), (0, 4, 4), (0, 8, 7), (0, 5, 3), (2, 6, 5),
            (3, 4, 9), (5, 7, 3), (8, 5, 6), (9, 6, 4), (12, 4, 8)]
NAMES = "ABCDEFGHIJ"

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 4, return_tensors="pt").input_ids[0]


def requests():  # each prompt starts at a different word, so the ten texts differ
    return [Request(i, source[i:i + n], new, at) for i, (at, n, new) in enumerate(SCENARIO)]


def timeline(clock, reqs, continuous):
    """One row per slot, one character per pass: a request's letter while it writes, x while
    it holds the slot after finishing, - while it waits for someone else's prefill, and
    . while the slot is empty."""
    slot_of, written = {}, {r.rid: 0 for r in reqs}
    rows = [""] * SLOTS
    for e in clock.log:
        for rid in e["rids"]:
            if rid not in slot_of:  # a newcomer takes the lowest free slot
                slot_of[rid] = min(set(range(SLOTS)) - set(slot_of.values()))
        cells = ["."] * SLOTS
        for slot in slot_of.values():
            cells[slot] = "-"  # in the batch but not in this pass
        for rid, alive in zip(e["rids"], e["live"], strict=True):
            cells[slot_of[rid]] = NAMES[rid] if alive else "x"
            written[rid] += alive
        rows = [row + c for row, c in zip(rows, cells, strict=True)]
        done = [rid for rid in slot_of if written[rid] == reqs[rid].max_new]
        if continuous and e["kind"] == "decode":
            for rid in done:
                del slot_of[rid]  # the slot is free for the next pass
        elif not continuous and len(done) == len(slot_of):
            slot_of.clear()  # slots are released only when the whole batch is done
    return rows


alone = requests()
serve_static(model, alone, 1, Clock(count_passes=True))

print("model:", MODEL, " ", len(SCENARIO), "requests,", SLOTS, "slots")
print("letter: that request writes a token   x: finished, still holding the slot")
print("-: paused while newcomers prefill     .: empty slot")
result = {"model": MODEL, "slots": SLOTS, "names": NAMES, "tokens": sum(s[2] for s in SCENARIO),
          "scenario": [{"arrival": a, "prompt": p, "max_new": n} for a, p, n in SCENARIO]}
for name, serve in (("static", serve_static), ("continuous", serve_continuous)):
    reqs, clock = requests(), Clock(count_passes=True)
    serve(model, reqs, SLOTS, clock)
    rows = timeline(clock, reqs, name == "continuous")
    flat = "".join(rows)
    wait = sum(r.times[0] - r.arrival for r in reqs) / len(reqs)
    same = sum(a.tokens == b.tokens for a, b in zip(alone, reqs, strict=True))
    print(f"\n{name} batching")
    for i, row in enumerate(rows):
        print("  slot", i, row)
    print(f"{len(clock.log)} passes for {result['tokens']} tokens, {flat.count('x')} dead "
          f"slot-steps, mean wait for a first token {round(wait, 1)} passes")
    print(same, "of", len(reqs), "requests wrote exactly the tokens they write alone")
    result[name] = {"rows": rows, "passes": len(clock.log), "dead": flat.count("x"),
                    "stalled": flat.count("-"), "mean_first_token": wait, "same_as_alone": same}

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
