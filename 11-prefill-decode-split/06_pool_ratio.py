"""Four GPUs, split three ways between reading prompts and writing answers, for two kinds of
traffic. How many GPUs each job needs depends on what the requests look like.

    uv run python 11-prefill-decode-split/06_pool_ratio.py
"""

import json
from pathlib import Path

import torch
from engine import Engine
from split import make_requests, random_plan, serve_split, summarise
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = ("Inference is the part of machine learning that users actually touch. A model is trained "
        "once, but it answers requests millions of times, one token at a time. ")
REQUESTS, RATE = 48, 14.0  # RATE is requests arriving per second
TTFT_TARGET, GAP_TARGET = 250, 100  # ms
MIXES = {  # every prompt is drawn from `long`, every answer from `out`
    "long prompts, short answers": {"long": (2048, 4096), "out": (8, 24)},
    "short prompts, long answers": {"long": (64, 256), "out": (64, 128)},
}
POOLS = [(1, 3), (2, 2), (3, 1)]  # (prefill GPUs, decode GPUs)

if torch.cuda.device_count() < 4:
    print(f"This script needs at least 4 GPUs; this machine has {torch.cuda.device_count()}.")
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(MODEL)
text_ids = tok(TEXT * 600, return_tensors="pt").input_ids[0]
engines = []
for gpu in range(4):
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    engines.append(Engine(model.to(f"cuda:{gpu}").eval(), slots=REQUESTS, max_len=4352))

result = {"model": MODEL, "requests": REQUESTS, "rate": RATE, "mixes": {}}
for mix, sizes in MIXES.items():
    rows = random_plan(REQUESTS, RATE, long_share=1.0, **sizes)
    # Warm up: the first requests through every GPU in both roles, results thrown away.
    serve_split(engines[:2], engines[2:], make_requests(rows[:8], text_ids))
    serve_split(engines[2:], engines[:2], make_requests(rows[:8], text_ids))
    print(mix, "-", REQUESTS, "requests,", RATE, "arriving per second")
    result["mixes"][mix] = {}
    for p, d in POOLS:
        requests = make_requests(rows, text_ids)
        handoffs = serve_split(engines[:p], engines[p:], requests)
        s = summarise(requests, TTFT_TARGET, GAP_TARGET)
        # Seconds of prefill work that arrive each second. Above p, the prefill GPUs fall behind.
        s["prefill_demand"] = sum(h["prefill_ms"] + h["ms"] for h in handoffs) / 1000 / rows[-1][0]
        print(" ", p, "prefill +", d, "decode")
        print("    time to first token: mean", round(s["ttft_mean_ms"]), "ms, 95th percentile",
              round(s["ttft_p95_ms"]), "ms")
        print("    time per output token:", round(s["tpot_mean_ms"], 1), "ms; met both targets:",
              s["good"], "of", REQUESTS, "requests")
        result["mixes"][mix][f"{p}+{d}"] = s
    print("  prefill work arriving:", round(s["prefill_demand"], 2), "GPU-seconds every second")

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
