"""A scheduler: before every pass, decide which tokens go into it.

Three policies share one loop and differ in a single number, the room a pass leaves for prompt
tokens. A workload is a list of requests with arrival times. `serve` replays it against the
real model and records when every output token appeared.
"""

import math
import random
import time
from dataclasses import dataclass, field

import torch

POLICIES = ("prefill_first", "decode_first", "chunked")


@dataclass
class Request:
    rid: int
    arrival: float  # seconds
    prompt: torch.Tensor  # (S,) token ids, already on the device
    max_new: int  # output tokens to write
    slot: int = None  # its place in the KV cache, once it has one
    fed: int = 0  # prompt tokens already prefilled
    tokens: list = field(default_factory=list)  # the answer so far
    times: list = field(default_factory=list)  # when each answer token appeared
    last: torch.Tensor = None  # newest answer token, the input of the next decode step

    @property
    def decoding(self):
        return self.fed == len(self.prompt)


def prompt_room(policy, budget, decoding):
    """How many prompt tokens the next pass may carry. This is the whole policy."""
    if policy == "prefill_first":
        return math.inf  # everything
    if policy == "decode_first":
        # wait until nobody is mid-answer
        return 0 if decoding else math.inf
    # chunked: the rest of the budget
    return max(budget - decoding, 0)


def plan(policy, budget, order, active, waiting, free):
    """Choose the work of one pass: one token for every decoding sequence, then prompt
    pieces while there is room. Moves requests from `waiting` to `active` as they start."""
    decoding = [r for r in active if r.decoding]
    room = prompt_room(policy, budget, len(decoding))
    queue = [r for r in active if not r.decoding] + waiting  # in order of arrival
    if order == "shortest":
        # the prompt with the fewest tokens left to read goes first
        queue.sort(key=lambda r: len(r.prompt) - r.fed)
    pieces = []
    for r in queue:
        if room <= 0:
            break
        if r.slot is None:
            if not free:
                continue  # no cache slot: this one keeps waiting
            r.slot = free.pop()
            waiting.remove(r)
            active.append(r)
        n = int(min(len(r.prompt) - r.fed, room))
        pieces.append((r, n))
        room -= n
    return decoding, pieces


def wait_for_gpu():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def serve(engine, requests, policy, budget=512, order="fcfs"):
    """Replay a workload. The clock advances by the measured time of each pass and jumps
    ahead when there is nothing to do. Returns one record per pass."""
    for s in range(engine.slots):
        engine.release(s)
    pending = sorted(requests, key=lambda r: r.arrival)
    active, waiting = [], []
    free = list(range(engine.slots))[::-1]  # lowest slot first
    now, passes = 0.0, []
    while pending or active or waiting:
        while pending and pending[0].arrival <= now:
            waiting.append(pending.pop(0))
        writers, pieces = plan(
            policy, budget, order, active, waiting, free)
        if not writers and not pieces:
            now = pending[0].arrival  # idle: skip ahead
            continue
        work = [(r.slot, r.last) for r in writers]
        for r, n in pieces:
            work.append((r.slot, r.prompt[r.fed:r.fed + n]))
        wait_for_gpu()
        clock = time.perf_counter()
        scores = engine.run_pass(work)
        picked = scores.argmax(-1)  # greedy: the likeliest token
        wait_for_gpu()
        ms = (time.perf_counter() - clock) * 1000
        start, now = now, now + ms / 1000
        for r, n in pieces:
            r.fed += n
        everyone = writers + [r for r, _ in pieces]
        for i, r in enumerate(everyone):
            if not r.decoding:
                continue  # prompt not all in yet: no token
            r.last = picked[i:i + 1]
            r.tokens.append(int(picked[i]))
            r.times.append(now)
            if len(r.tokens) == r.max_new:  # finished
                active.remove(r)
                engine.release(r.slot)
                free.append(r.slot)
                free.sort(reverse=True)
        passes.append({
            "start": start, "ms": ms,
            "decode": [r.rid for r in writers],
            "prefill": [(r.rid, n) for r, n in pieces]})
    return passes


def random_plan(n, rate, seed=0, long_share=0.2, short=(64, 256), long=(2048, 4096),
                out=(24, 72)):
    """n requests arriving at random, `rate` per second on average (a Poisson process: the gap
    to the next arrival is drawn afresh each time). Returns (arrival, prompt tokens, output
    tokens) for each."""
    rng, at, rows = random.Random(seed), 0.0, []
    for _ in range(n):
        at += rng.expovariate(rate)
        lo, hi = long if rng.random() < long_share else short
        rows.append((at, rng.randint(lo, hi), rng.randint(*out)))
    return rows


def make_requests(rows, text_ids):
    """Fresh requests from (arrival, prompt tokens, output tokens) rows. Each prompt is cut
    from a long run of token ids at a different place, so no two are alike."""
    return [Request(i, at, text_ids[11 * i:11 * i + n], out) for i, (at, n, out) in enumerate(rows)]


def percentile(values, p):
    """The value below which a share p of the sorted values falls (nearest rank)."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(p * len(ordered)) - 1))]


def summarise(requests, passes):
    """The numbers a user feels (TTFT, TPOT, worst stall) and the one an operator counts."""
    ttft = [(r.times[0] - r.arrival) * 1000 for r in requests]
    gaps = [(b - a) * 1000 for r in requests for a, b in zip(r.times, r.times[1:], strict=False)]
    tpot = [(r.times[-1] - r.times[0]) * 1000 / (len(r.times) - 1) for r in requests]
    seconds = max(r.times[-1] for r in requests) - min(r.arrival for r in requests)
    return {
        "ttft_mean_ms": sum(ttft) / len(ttft), "ttft_p95_ms": percentile(ttft, 0.95),
        "ttft_ms": ttft, "tpot_mean_ms": sum(tpot) / len(tpot),
        "gap_p99_ms": percentile(gaps, 0.99), "worst_stall_ms": max(gaps),
        "tokens_per_s": sum(len(r.tokens) for r in requests) / seconds, "seconds": seconds,
        "sequences_per_pass": sum(len(p["decode"]) + len(p["prefill"]) for p in passes)
        / len(passes),
    }
