"""The optimisation ladder: one workload, six engines, each with one more technique on.

Every rung replays the same requests, arriving at the same moments, with the same amount of
cache memory. Only the settings of the engine change.
"""

import json
from pathlib import Path

import torch
from engine import Engine, Request
from transformers import AutoModelForCausalLM, AutoTokenizer
from workload import SLO_TPOT_MS, SLO_TTFT_MS, TEXT, make_plan, summarise

MODEL = "Qwen/Qwen3-1.7B"
REQUESTS, RATE = 64, 8  # requests, and how many arrive per second on average
MAX_LEN = 4096  # the longest sequence a cache slot must be ready for
PLACES = 32768  # tokens of cache memory: the same on every rung

SLOTS = {"blocks": PLACES // MAX_LEN, "block": MAX_LEN}  # 8 slots, one request each
PAGED = {"blocks": PLACES // 16, "block": 16}  # the same memory in blocks of 16 tokens
RUNGS = [
    ("naive loop", SLOTS | {"use_cache": False, "max_running": 1}),
    ("+ KV cache", SLOTS | {"max_running": 1}),
    ("+ static batching", SLOTS | {"continuous": False}),
    ("+ continuous batching", SLOTS),
    ("+ chunked prefill", SLOTS | {"token_budget": 512}),
    ("+ paged cache", PAGED | {"token_budget": 512}),
]  # each rung is the one above it with one thing changed

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 400, return_tensors="pt").input_ids[0].to(device)
plan = make_plan(REQUESTS, RATE)

print(REQUESTS, "requests,", RATE, "per second,", sum(p for _, p, _ in plan), "prompt tokens,",
      sum(o for _, _, o in plan), "output tokens")
print("a request is good if its first token came within", SLO_TTFT_MS, "ms and the rest at",
      SLO_TPOT_MS, "ms per token or better")

rows, reference = [], None
for name, settings in RUNGS:
    engine = Engine(model, **settings)
    engine.forward([Request(-1, 0, source[:8], 1, addr=engine.every)], 8)  # warm up
    requests = [Request(i, at, source[11 * i:11 * i + n], out)
                for i, (at, n, out) in enumerate(plan)]
    for r in requests:
        engine.submit(r)
    engine.run()

    answers = [r.tokens for r in requests]
    reference = reference or answers
    s = summarise(requests)
    s["steps"] = len(engine.trace)
    s["peak_running"] = max(len(t["decode"]) + len(t["prefill"]) for t in engine.trace)
    s["name"], s["settings"] = name, {k: str(v) for k, v in settings.items()}
    s["same_answers"] = sum(a == b for a, b in zip(answers, reference, strict=True))
    s["ttft_ms"] = [(r.times[0] - r.arrival) * 1000 for r in requests]
    s["trace"] = [(round(t["start"], 4), round(t["ms"], 2), len(t["decode"]),
                   sum(n for _, n in t["prefill"])) for t in engine.trace]
    rows.append(s)
    print()
    print(name)
    print("  throughput:", round(s["tokens_per_s"]), "tokens/s, finished in",
          round(s["seconds"], 1), "s")
    print("  TTFT: mean", round(s["ttft_mean_ms"]), "ms, p95", round(s["ttft_p95_ms"]), "ms")
    print("  TPOT: mean", round(s["tpot_mean_ms"], 1), "ms, worst pause",
          round(s["worst_pause_ms"]), "ms")
    print("  good requests:", round(100 * s["good_share"]), "%, goodput",
          round(s["goodput_per_s"], 2), "per second")
    print("  most requests in one step:", s["peak_running"], " answers equal to the naive loop:",
          s["same_answers"], "of", REQUESTS)
    del engine

result = {"model": MODEL, "requests": REQUESTS, "rate": RATE, "places": PLACES,
          "max_len": MAX_LEN, "slo_ttft_ms": SLO_TTFT_MS, "slo_tpot_ms": SLO_TPOT_MS,
          "prompt_tokens": sum(p for _, p, _ in plan), "output_tokens": sum(o for _, _, o in plan),
          "long_prompts": sum(p >= 1024 for _, p, _ in plan), "plan": plan, "rungs": rows,
          "answers": reference}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
