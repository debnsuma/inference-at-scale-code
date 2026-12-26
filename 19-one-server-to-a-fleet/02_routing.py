"""Three ways to pick a replica, measured on the same traffic.

Every GPU of this machine becomes one replica. The same recorded arrivals are replayed
three times, once for each routing policy, at a light load and at a heavy one.
"""

import json
from pathlib import Path

import torch
from fleet import least_loaded, make_trace, prefix_aware, replay, round_robin, start, summarise

TENANTS = 24  # each with its own prefix; a replica keeps only 6
SECONDS = 60  # length of the replayed traffic: long enough for a steady 99th percentile
SLO = 1.0  # seconds a user will wait for the first token
LOADS = [0.3, 0.8]  # arrival rate, as a share of what the fleet could do if every request hit
POLICIES = {"round robin": round_robin, "least loaded": least_loaded,
            "prefix aware": prefix_aware}

if __name__ == "__main__":  # the replicas are processes that import this file too
    n = torch.cuda.device_count()
    if n < 2:
        print("This script needs at least 2 GPUs; this machine has", str(n) + ".")
        raise SystemExit

    inboxes, outbox, info = start(n)
    hit_s = sum(i["hit_s"] for i in info) / n
    print(n, "replicas ready, the slowest after", round(max(i["ready_s"] for i in info), 1), "s")

    runs = []
    for load in LOADS:
        rate = load * n / hit_s
        trace = make_trace(rate, SECONDS, TENANTS)
        print()
        print(len(trace), "requests in", SECONDS, "s, which is", round(rate, 1), "a second")
        for name, pick in POLICIES.items():
            s = summarise(replay(trace, pick, inboxes, outbox), SLO)
            print(name)
            print("  prefix hits:", round(s["hit_rate"] * 100), "% of requests")
            print("  first token: median", round(s["ttft_p50_ms"]), "ms, p99",
                  round(s["ttft_p99_ms"]), "ms")
            print("  goodput:", round(s["goodput"], 1), "requests a second within",
                  SLO, "s, which is", round(s["good_share"] * 100), "% of them")
            runs.append({"load": load, "rate": rate, "policy": name, **s})

    for inbox in inboxes:
        inbox.put(None)
    result = {"replicas": n, "tenants": TENANTS, "seconds": SECONDS, "slo_s": SLO,
              "replica_info": info, "runs": runs}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
