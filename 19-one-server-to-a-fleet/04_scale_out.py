"""Does twice the replicas serve twice the traffic?

The fleet is run with 2, 4 and 8 replicas (as many as this machine has). Traffic and the
number of tenants grow with it, so each replica always has the same amount of work.
"""

import json
from pathlib import Path

import torch
from fleet import make_trace, prefix_aware, replay, start, summarise

SECONDS = 20
SLO = 1.0
LOAD = 0.6  # of what the replicas could do if every request were a hit
TENANTS_PER_REPLICA = 3

if __name__ == "__main__":  # the replicas are processes that import this file too
    n = torch.cuda.device_count()
    if n < 2:
        print("This script needs at least 2 GPUs; this machine has", str(n) + ".")
        raise SystemExit

    inboxes, outbox, info = start(n)
    hit_s = sum(i["hit_s"] for i in info) / n

    rows = []
    for size in [s for s in [2, 4, 8] if s <= n]:
        rate = LOAD * size / hit_s
        trace = make_trace(rate, SECONDS, TENANTS_PER_REPLICA * size)
        s = summarise(replay(trace, prefix_aware, inboxes[:size], outbox), SLO)
        print(size, "replicas, offered", round(rate, 1), "requests a second")
        print("  goodput:", round(s["goodput"], 1), "a second, p99 first token",
              round(s["ttft_p99_ms"]), "ms, prefix hits", round(s["hit_rate"] * 100), "%")
        rows.append({"replicas": size, "rate": rate, **s})

    for inbox in inboxes:
        inbox.put(None)
    result = {"seconds": SECONDS, "slo_s": SLO, "load": LOAD, "rows": rows}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
