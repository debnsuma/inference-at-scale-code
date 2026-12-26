"""The workload every rung of the ladder replays, and the numbers read off a finished run."""

import math
import random

TEXT = ("A serving engine answers many people at once. Each of them sent a prompt, and each "
        "of them is waiting for the next word. The engine decides, many times a second, whose "
        "tokens go through the model now and whose can wait a little longer. ")

# The promise made to every user. A request that keeps both parts counts towards goodput.
SLO_TTFT_MS = 2000  # the first token within two seconds of arriving
SLO_TPOT_MS = 100  # then at least ten tokens a second


def make_plan(n, rate, seed=0, long_share=0.15, short=(32, 384), long=(1024, 2048),
              out=(16, 48)):
    """n requests arriving at random, `rate` per second on average. Most prompts are short and
    a few are long, the way real traffic is. Returns (arrival, prompt tokens, output tokens)."""
    rng, at, rows = random.Random(seed), 0.0, []
    for _ in range(n):
        at += rng.expovariate(rate)
        lo, hi = long if rng.random() < long_share else short
        rows.append((at, rng.randint(lo, hi), rng.randint(*out)))
    return rows


def percentile(values, p):
    """The value below which a share p of the sorted values falls (nearest rank)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))]


def summarise(requests):
    """What users felt (TTFT, TPOT, the worst pause) and what the operator counts."""
    ttft = [(r.times[0] - r.arrival) * 1000 for r in requests]
    tpot = [(r.times[-1] - r.times[0]) * 1000 / (len(r.times) - 1) for r in requests]
    gaps = [(b - a) * 1000 for r in requests for a, b in zip(r.times, r.times[1:], strict=False)]
    seconds = max(r.times[-1] for r in requests) - min(r.arrival for r in requests)
    good = sum(a <= SLO_TTFT_MS and b <= SLO_TPOT_MS for a, b in zip(ttft, tpot, strict=True))
    return {
        "seconds": seconds,
        "tokens_per_s": sum(len(r.tokens) for r in requests) / seconds,
        "ttft_mean_ms": sum(ttft) / len(ttft), "ttft_p95_ms": percentile(ttft, 0.95),
        "tpot_mean_ms": sum(tpot) / len(tpot), "tpot_p95_ms": percentile(tpot, 0.95),
        "worst_pause_ms": max(gaps),
        "good_share": good / len(requests), "goodput_per_s": good / seconds,
    }
