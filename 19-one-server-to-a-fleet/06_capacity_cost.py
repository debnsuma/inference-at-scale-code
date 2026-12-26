"""From measured tokens per second to dollars per million tokens, and to a fleet size.

MEASURED here: how many tokens a second one GPU writes at several batch sizes.
ASSUMED: the price of a GPU hour. SIMULATED: how long requests wait when replicas are
kept busy for a given share of the time.
"""

import json
import math
import time
from pathlib import Path

import torch
from simulate import arrivals, simulate
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"
DOLLARS_PER_GPU_HOUR = 2.0  # ASSUMED: put in what you pay
CONTEXT = 1000  # tokens each sequence already holds
STEPS = 16
PEAK = 100  # requests a second the service must carry at its busiest (an example)
SERVICE = 0.25  # seconds of one replica for one request (an example; 01 measures yours)

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()

print("tokens a second from one GPU, and what a million of them cost at $"
      + str(DOLLARS_PER_GPU_HOUR), "an hour")
batches = []
for B in [1, 8, 32]:
    ids = torch.randint(0, model.config.vocab_size, (B, CONTEXT), device="cuda")  # (B, S)
    with torch.no_grad():
        out = model(ids, use_cache=True)
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)  # (B, 1)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(STEPS):
            out = model(next_id, cache=out.cache, use_cache=True)
            next_id = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize()
    rate = B * STEPS / (time.perf_counter() - start)
    dollars = DOLLARS_PER_GPU_HOUR / 3600 / rate * 1e6
    print("  batch of", B, ":", round(rate), "tokens a second, $" + str(round(dollars, 2)),
          "per million")
    batches.append({"batch": B, "tokens_per_s": rate, "dollars_per_million": dollars})

# A GPU costs the same busy or idle, so the bill per token grows as replicas sit idle.
# But a replica that is always busy makes requests queue. Simulate that trade.
print()
print("how busy the replicas are kept, and the wait that 1 request in 100 exceeds")
busy_rows = []
for busy in [0.5, 0.7, 0.8, 0.9]:
    row = {"busy": busy, "cost_factor": 1 / busy}
    for n in [1, 8]:
        times = arrivals(lambda t, rate=busy * n: rate, 20000 / (busy * n))  # service = 1
        waits = sorted(w for _, w, _ in simulate(times, 1.0, n)[0])
        row[f"p99_wait_n{n}"] = waits[int(0.99 * len(waits))]
    print("  busy", round(busy * 100), "% of the time: cost *", round(1 / busy, 2))
    print("    p99 wait:", round(row["p99_wait_n1"], 1), "request lengths with 1 replica,",
          round(row["p99_wait_n8"], 1), "with 8")
    busy_rows.append(row)

replicas = math.ceil(PEAK * SERVICE / 0.7)
print()
print("a plan:", PEAK, "requests a second *", SERVICE, "s each / 0.7 busy =", replicas,
      "replicas, $" + str(round(replicas * DOLLARS_PER_GPU_HOUR * 24)), "a day")

result = {"model": MODEL, "dollars_per_gpu_hour": DOLLARS_PER_GPU_HOUR, "context": CONTEXT,
          "batches": batches, "busy": busy_rows,
          "plan": {"peak": PEAK, "service_s": SERVICE, "replicas": replicas,
                   "dollars_per_day": replicas * DOLLARS_PER_GPU_HOUR * 24}}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
