"""Turn one knob of the finished engine at a time and replay the same workload.

    max_running    the concurrency cap
    token_budget   how many tokens one step may carry, which sets the size of a prompt piece
    block          the size of a cache block
"""

import json
import math
from pathlib import Path

import torch
from engine import Engine, Request
from transformers import AutoModelForCausalLM, AutoTokenizer
from workload import TEXT, make_plan, summarise

MODEL = "Qwen/Qwen3-1.7B"
REQUESTS, RATE = 64, 12  # the requests of the ladder, arriving half as fast again
PLACES = 32768  # the same cache memory
BASE = {"max_running": 64, "token_budget": 512, "block": 16}  # the top rung of the ladder
SWEEPS = {"max_running": [4, 16, 32, 64], "token_budget": [128, 512, 2048, math.inf],
          "block": [16, 256, 4096]}

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 400, return_tensors="pt").input_ids[0].to(device)
plan = make_plan(REQUESTS, RATE)


def replay(settings):
    blocks = PLACES // settings["block"]
    engine = Engine(model, blocks=blocks, **settings)
    engine.forward([Request(-1, 0, source[:8], 1, addr=engine.every)], 8)  # warm up
    requests = [Request(i, at, source[11 * i:11 * i + n], out)
                for i, (at, n, out) in enumerate(plan)]
    for r in requests:
        engine.submit(r)
    engine.run()
    s = summarise(requests)
    s["peak_running"] = max(len(t["decode"]) + len(t["prefill"]) for t in engine.trace)
    s["step_p95_ms"] = sorted(t["ms"] for t in engine.trace)[int(0.95 * len(engine.trace))]
    # How full the pool ever was: the share of its blocks that were handed out.
    s["pool_peak"] = 1 - min(t["free_blocks"] for t in engine.trace) / blocks
    return s


print(REQUESTS, "requests,", RATE, "per second")
done, result = {}, {"base": {k: str(v) for k, v in BASE.items()}, "requests": REQUESTS,
                    "rate": RATE}
for knob, values in SWEEPS.items():
    print()
    print("knob:", knob)
    rows = []
    for value in values:
        settings = BASE | {knob: value}
        key = str(settings)
        done[key] = s = done.get(key) or replay(settings)  # the base setting is run once
        rows.append({"value": str(value)} | s)
        print(" ", value, " throughput:", round(s["tokens_per_s"]), "tokens/s, good:",
              round(100 * s["good_share"]), "%, pool at its fullest:",
              round(100 * s["pool_peak"]), "%, most at once:", s["peak_running"])
        print("      TTFT p95:", round(s["ttft_p95_ms"]), "ms, TPOT:", round(s["tpot_mean_ms"], 1),
              "ms, worst pause:", round(s["worst_pause_ms"]), "ms")
    result[knob] = rows

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
