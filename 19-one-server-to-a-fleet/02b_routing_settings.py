"""How much does the verdict of 02_routing.py depend on the settings it was run with?

That script compares the policies at one set of choices: six prefix slots on each replica,
a spill allowance of one, a one-second target, and two loads. This one moves each choice in
turn and replays again, on a different stretch of random traffic, to show where prefix
aware routing wins, where it loses and where it makes no difference.
"""

import json
from pathlib import Path

import torch
from fleet import make_trace, prefix_aware, replay, round_robin, start, summarise

TENANTS = 24
SECONDS = 30  # each replay is short, because there are eighteen of them
SEED = 1  # not the traffic that 02_routing.py replays
LOADS = [0.3, 0.5, 0.65, 0.8, 0.95]  # share of what the fleet could do if every request hit
SLOTS, SPILL = 6, 1  # the settings of 02_routing.py
OTHERS = [(3, 1), (6, 2), (3, 2)]  # (slots, spill) to try in their place

if __name__ == "__main__":  # the replicas are processes that import this file too
    n = torch.cuda.device_count()
    if n < 2:
        print("This script needs at least 2 GPUs; this machine has", str(n) + ".")
        raise SystemExit

    inboxes, outbox, info = start(n)
    hit_s = sum(i["hit_s"] for i in info) / n
    miss_s = sum(i["miss_s"] for i in info) / n
    print(n, "replicas. If every request missed, the fleet would be full at",
          round(hit_s / miss_s * 100), "% load.")
    runs = {}

    def measure(policy, load, slots, spill):
        """One replay. Round robin has no spill, so its runs are shared between settings."""
        key = (policy, load, slots, spill if policy == "prefix aware" else None)
        if key not in runs:
            for inbox in inboxes:
                inbox.put(("slots", slots))
            pick = round_robin
            if policy == "prefix aware":
                def pick(tenant, busy):
                    return prefix_aware(tenant, busy, spill)
            rows = replay(make_trace(load * n / hit_s, SECONDS, TENANTS, SEED), pick,
                          inboxes, outbox)
            runs[key] = summarise(rows, 1.0) | {
                "policy": policy, "load": load, "slots": slots, "spill": key[3],
                "good_share_half_s": summarise(rows, 0.5)["good_share"]}
        s = runs[key]
        print(" ", policy + ": hits", round(s["hit_rate"] * 100), "%, median",
              round(s["ttft_p50_ms"]), "ms, p99", round(s["ttft_p99_ms"]), "ms, within 1 s",
              round(s["good_share"] * 100), "%, within 0.5 s",
              round(s["good_share_half_s"] * 100), "%")

    print()
    print("the load, with", SLOTS, "slots and a spill allowance of", SPILL)
    for load in LOADS:
        print(round(load * 100), "% load,", round(load * n / hit_s, 1), "requests a second")
        measure("round robin", load, SLOTS, SPILL)
        measure("prefix aware", load, SLOTS, SPILL)

    print()
    print("other slots and spill allowances, at a light and a heavy load")
    for slots, spill in OTHERS:
        for load in (LOADS[0], LOADS[3]):
            print(slots, "slots, spill", spill, "at", round(load * 100), "% load")
            measure("round robin", load, slots, spill)
            measure("prefix aware", load, slots, spill)

    for inbox in inboxes:
        inbox.put(None)
    result = {"replicas": n, "tenants": TENANTS, "seconds": SECONDS, "slots": SLOTS,
              "spill": SPILL, "full_if_all_miss": hit_s / miss_s, "runs": list(runs.values())}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
