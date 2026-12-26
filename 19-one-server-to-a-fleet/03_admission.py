"""One tenant sends far more than its share. Who pays for it?

Ordinary traffic from many tenants fills half the fleet. Then one tenant floods it. The
same traffic is replayed three times: with an open door, with a limit on the fleet's
queues, and with an allowance of tokens for each tenant.
"""

import json
from pathlib import Path

import torch
from fleet import TokenBucket, make_trace, prefix_aware, replay, start, summarise
from replica import ANSWER, PREFIX, QUESTION

TENANTS = 24
NOISY = 99  # the tenant that floods
SECONDS = 15
SLO = 1.0
QUEUE_LIMIT = 1  # "full" means every replica already has this many unfinished requests
COST = PREFIX + QUESTION + ANSWER  # tokens one request asks the fleet to process
SHARE = 0.15  # the most any one tenant may use, as a share of the fleet

if __name__ == "__main__":  # the replicas are processes that import this file too
    n = torch.cuda.device_count()
    if n < 2:
        print("This script needs at least 2 GPUs; this machine has", str(n) + ".")
        raise SystemExit

    inboxes, outbox, info = start(n)
    capacity = n / (sum(i["hit_s"] for i in info) / n)  # requests a second, every one a hit

    quiet = make_trace(0.5 * capacity, SECONDS, TENANTS)
    flood = [(t, NOISY) for t, _ in make_trace(1.0 * capacity, SECONDS, 1, seed=1)]
    trace = sorted(quiet + flood)
    print(len(quiet), "requests from", TENANTS, "ordinary tenants and", len(flood),
          "from one noisy tenant, in", SECONDS, "s")

    buckets = {}

    def queue_limit(tenant, now, busy):
        return min(busy) < QUEUE_LIMIT

    def token_allowance(tenant, now, busy):
        if tenant not in buckets:  # every tenant gets the same allowance
            buckets[tenant] = TokenBucket(SHARE * capacity * COST, 4 * COST)
        return buckets[tenant].take(COST, now)

    doors = {"open door": None, "queue limit": queue_limit, "token allowance": token_allowance}
    runs = []
    for name, admit in doors.items():
        rows = replay(trace, prefix_aware, inboxes, outbox, admit)
        ordinary = summarise([r for r in rows if r["tenant"] != NOISY], SLO)
        noisy = [r for r in rows if r["tenant"] == NOISY]
        refused = sum("ttft" not in r for r in noisy) / len(noisy)
        print()
        print(name)
        print("  ordinary tenants: p99 first token", round(ordinary["ttft_p99_ms"]), "ms,",
              round(ordinary["good_share"] * 100), "% answered within", SLO, "s,",
              ordinary["rejected"], "refused")
        print("  noisy tenant:", round(refused * 100), "% of its requests refused")
        runs.append({"door": name, "ordinary": ordinary, "noisy_refused": refused})

    for inbox in inboxes:
        inbox.put(None)
    result = {"replicas": n, "seconds": SECONDS, "slo_s": SLO, "queue_limit": QUEUE_LIMIT,
              "share": SHARE, "cost_tokens": COST, "quiet_requests": len(quiet),
              "noisy_requests": len(flood), "runs": runs}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
