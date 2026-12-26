"""Traffic quadruples in one second. How long do users suffer before new replicas help?

SIMULATED, from two numbers measured here on one real replica: how long a request takes
and how long a replica takes to start. The traffic, the autoscaler and the extra replicas
exist only as arithmetic in simulate.py.
"""

import json
import math
import time
from collections import deque
from pathlib import Path

from replica import Replica, load_model
from simulate import arrivals, simulate

SLO = 1.0  # seconds a user will wait for the first token
SURGE_AT = 60  # seconds of calm before traffic jumps
SECONDS = 360
BUSY_TARGET = 0.7  # the autoscaler aims to keep each replica busy this share of the time
MOST = 16  # it may never order more replicas than this
NEW_MACHINE = 120  # ASSUMED seconds to boot a machine and fetch the weights; not measured
TIMEOUT = 10  # seconds after which an impatient client gives up and sends again

# Measure the two real numbers.
begin = time.perf_counter()
model, stages = load_model("cuda:0")
replica = Replica(model)
replica.serve(0, 0)
cold = time.perf_counter() - begin  # weights already on this machine's disk
replica.serve(1, 0)
hits = [replica.serve(1, request) for request in range(1, 6)]
service = sum(h["total"] for h in hits) / len(hits)
ttft = sum(h["ttft"] for h in hits) / len(hits)
print("measured: a request takes", round(service * 1000), "ms and a replica starts in",
      round(cold, 1), "s")

calm = 0.6 * 2 / service  # two replicas, comfortably busy


def rate_at(t):
    return calm if t < SURGE_AT else 4 * calm


def make_scaler():
    recent = deque(maxlen=10)  # average over ten seconds, so one busy second orders nothing

    def scaler(in_flight):
        recent.append(in_flight)
        return min(MOST, math.ceil(sum(recent) / len(recent) / BUSY_TARGET))
    return scaler


times = arrivals(rate_at, SECONDS)
print("simulated:", len(times), "requests,", round(calm, 1), "a second, then",
      round(4 * calm, 1), "a second from second", SURGE_AT)

cases = {"spare replicas already warm": (0.0, None),
         "weights on local disk": (cold, None),
         "a new machine each time": (cold + NEW_MACHINE, None),
         "a new machine, impatient clients": (cold + NEW_MACHINE, TIMEOUT)}
rows = []
for name, (cold_s, timeout) in cases.items():
    attempts, final = simulate(times, service, 2, make_scaler(), cold_s, timeout)
    late = [a for a in attempts if a[1] + ttft > SLO]
    row = {"case": name, "cold_s": cold_s, "attempts": len(attempts),
           "late_share": len(late) / len(attempts),
           "worst_wait_s": max(a[1] for a in attempts),
           "bad_seconds": max((a[0] for a in late), default=SURGE_AT) - SURGE_AT,
           "wasted": sum(a[2] for a in attempts), "replicas_at_end": final}
    print()
    print(name, "(a replica is useful", round(cold_s, 1), "s after it is ordered)")
    print("  late:", round(row["late_share"] * 100), "% of requests, the worst waited",
          round(row["worst_wait_s"], 1), "s")
    print("  users were still waiting too long", round(row["bad_seconds"]),
          "s after the surge began")
    print("  replicas at the end:", final, " answers computed for nobody:", row["wasted"])
    rows.append(row)

result = {"service_s": service, "cold_s": cold, "new_machine_s": NEW_MACHINE,
          "timeout_s": TIMEOUT, "busy_target": BUSY_TARGET, "most": MOST,
          "calm_rate": calm, "surge_at": SURGE_AT, "slo_s": SLO,
          "requests": len(times), "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
