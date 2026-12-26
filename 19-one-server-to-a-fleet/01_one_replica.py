"""What one replica costs to start, and what it can do once it is running.

A cold start is everything between "we need another replica" and its first answer. After
that, a request is cheap if the replica still holds the tenant's prefix and expensive if not.
These few numbers are what every later decision about a fleet is built from.
"""

import json
import time
from pathlib import Path

from replica import ANSWER, MODEL, PREFIX, QUESTION, Replica, load_model

begin = time.perf_counter()
model, stages = load_model("cuda:0")
replica = Replica(model)
first = replica.serve(0, 0)  # the first request also loads GPU libraries and sizes buffers
cold = time.perf_counter() - begin

print("model:", MODEL, "with", round(model.get_memory_footprint() / 2**30, 1), "GB of weights")
print("cold start, one stage after another")
print("  read the weights into memory:", round(stages["read_s"], 1), "s")
print("  copy them to the GPU:", round(stages["to_gpu_s"], 1), "s")
print("  answer the first request:", round(first["total"], 1), "s")
print("  from nothing to the first answer:", round(cold, 1), "s")

# Steady state. A new tenant each time is always a miss; the same tenant again is a hit.
misses = [replica.serve(tenant, 0) for tenant in range(1, 7)]
hits = [replica.serve(6, request) for request in range(1, 7)]


def mean(rows, key):
    return sum(r[key] for r in rows) / len(rows)


miss = {"ttft_s": mean(misses, "ttft"), "total_s": mean(misses, "total")}
hit = {"ttft_s": mean(hits, "ttft"), "total_s": mean(hits, "total")}

print()
print("a request:", PREFIX, "prefix tokens,", QUESTION, "new tokens,", ANSWER, "generated")
print("prefix not on this replica (miss)")
print("  first token after", round(miss["ttft_s"] * 1000), "ms, done after",
      round(miss["total_s"] * 1000), "ms")
print("prefix kept from an earlier request (hit)")
print("  first token after", round(hit["ttft_s"] * 1000), "ms, done after",
      round(hit["total_s"] * 1000), "ms")
print("one replica, one request at a time, can finish")
print("  ", round(1 / miss["total_s"], 1), "requests a second if every request is a miss")
print("  ", round(1 / hit["total_s"], 1), "requests a second if every request is a hit")
print("a cold start costs as much time as", int(cold / hit["total_s"]), "answered requests")

result = {"model": MODEL, "weights_bytes": model.get_memory_footprint(), "prefix": PREFIX,
          "question": QUESTION, "answer": ANSWER, **stages, "first_s": first["total"],
          "cold_s": cold, "miss": miss, "hit": hit}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
