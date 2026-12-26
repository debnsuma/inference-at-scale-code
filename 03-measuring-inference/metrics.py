"""The numbers a serving system is judged by: percentiles, and a queue to produce a tail.

Plain Python, no GPU. The scripts of this chapter import these three functions.
"""

import math
import random


def percentile(values, q):
    """The value that q percent of the samples do not exceed (nearest-rank method)."""
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def poisson_arrivals(n, per_second, seed=0):
    """Arrival times in ms of n requests that come at random, per_second on average."""
    rng = random.Random(seed)
    now, times = 0.0, []
    for _ in range(n):
        now += rng.expovariate(per_second) * 1000
        times.append(now)
    return times


def replay_queue(arrivals, prefill_ms, decode_ms):
    """One server, one request at a time, first come first served.

    arrivals[i] is when request i arrives, prefill_ms[i] how long its prompt takes and
    decode_ms[i] how long the rest of its answer takes. Returns, for every request, the
    time to first token and the end-to-end latency, both counted from its arrival.
    """
    free_at, ttft, e2e = 0.0, [], []
    for arrive, prefill, decode in zip(arrivals, prefill_ms, decode_ms, strict=True):
        start = max(arrive, free_at)  # wait in line if the server is busy
        first_token = start + prefill
        free_at = first_token + decode
        ttft.append(first_token - arrive)
        e2e.append(free_at - arrive)
    return ttft, e2e
