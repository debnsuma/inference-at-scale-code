"""Prefill on one GPU, decode on another, and the KV cache that moves between them.

Two ways to serve the same requests with the same GPUs:

    serve_shared   every GPU does both jobs; long prompts go in pieces (chunked prefill)
    serve_split    some GPUs only read prompts, the others only write answers, and each
                   finished prompt's keys and values are copied across with move_cache

Both replay a list of timed requests against the real model. Every pass is run and timed for
real. Each GPU keeps its own clock, which advances by the measured time of its own passes, so
one Python program can drive several GPUs in turn and still report what they would do side by
side.
"""

import math
import random
import time
from dataclasses import dataclass, field

import torch


@dataclass
class Request:
    rid: int
    arrival: float  # seconds
    prompt: torch.Tensor  # (S,) token ids
    max_new: int  # output tokens to write
    slot: int = None  # its place in a KV cache
    fed: int = 0  # prompt tokens already prefilled
    last: torch.Tensor = None  # newest answer token, the input of the next decode step
    tokens: list = field(default_factory=list)  # the answer so far
    times: list = field(default_factory=list)  # when each answer token appeared

    @property
    def decoding(self):
        return self.fed == len(self.prompt)

    def give(self, token, now):
        self.last = token.view(1)
        self.tokens.append(int(token))
        self.times.append(now)


def wait(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_pass(engine, work):
    """Run one pass on one GPU. Returns its time in ms and the likeliest next token of each item."""
    wait(engine.dev)
    start = time.perf_counter()
    picked = engine.run_pass(work).argmax(-1)
    wait(engine.dev)
    return (time.perf_counter() - start) * 1000, picked


def move_cache(src, src_slot, dst, dst_slot):
    """Copy one conversation's keys and values from one engine to another, which is usually on
    another GPU. This is the whole handoff. Returns the bytes that crossed."""
    S = src.length[src_slot]
    moved = 0
    for layer in range(len(src.K)):
        pairs = ((src.K[layer], dst.K[layer]), (src.V[layer], dst.V[layer]))
        for here, there in pairs:
            piece = here[src_slot, :, :S]  # (H_kv, S, d), on the prefill GPU
            there[dst_slot, :, :S] = piece  # the copy that crosses the link
            moved += piece.numel() * piece.element_size()
    dst.length[dst_slot] = S  # the decode GPU's slot now holds S tokens
    return moved


def timed_move(src, src_slot, dst, dst_slot):
    wait(src.dev), wait(dst.dev)
    start = time.perf_counter()
    moved = move_cache(src, src_slot, dst, dst_slot)
    wait(src.dev), wait(dst.dev)
    return (time.perf_counter() - start) * 1000, moved


def serve_shared(engine, requests, budget=512):
    """One GPU does both jobs. Every pass carries one token for each sequence that is writing
    and fills the rest of its token budget with pieces of waiting prompts."""
    pending = sorted(requests, key=lambda r: r.arrival)
    active, free, now = [], list(range(engine.slots))[::-1], 0.0
    while pending or active:
        while pending and pending[0].arrival <= now and free:
            r = pending.pop(0)
            r.slot = free.pop()
            active.append(r)
        if not active:
            now = pending[0].arrival  # idle: skip ahead to the next arrival
            continue
        writers = [r for r in active if r.decoding]
        room, pieces = budget - len(writers), []
        for r in active:
            if not r.decoding and room > 0:
                n = min(len(r.prompt) - r.fed, room)
                pieces.append((r, n))
                room -= n
        work = [(r.slot, r.last) for r in writers]
        work += [(r.slot, r.prompt[r.fed:r.fed + n].to(engine.dev)) for r, n in pieces]
        ms, picked = timed_pass(engine, work)
        now += ms / 1000
        for r, n in pieces:
            r.fed += n
        for token, r in zip(picked, writers + [r for r, _ in pieces], strict=True):
            if r.decoding:  # its whole prompt is in, so this pass gave it a token
                r.give(token, now)
                if len(r.tokens) == r.max_new:
                    active.remove(r)
                    engine.release(r.slot)
                    free.append(r.slot)


def serve_split(prefillers, decoders, requests):
    """prefillers and decoders are lists of engines, one per GPU. A prefill GPU reads one whole
    prompt per pass and hands the cache over. A decode GPU only ever runs decode steps.
    Returns one record per handoff."""
    pending = sorted(requests, key=lambda r: r.arrival)
    p_clock = [0.0] * len(prefillers)  # when each prefill GPU is next free
    d_clock = [0.0] * len(decoders)
    landing = [[] for _ in decoders]  # (time the cache has arrived, request)
    active = [[] for _ in decoders]
    free = [list(range(e.slots))[::-1] for e in decoders]
    handoffs, unfinished = [], len(requests)

    def load(i):  # conversations a decode GPU holds or is about to receive
        return len(active[i]) + len(landing[i])

    while unfinished:
        # Which GPU acts next? The one whose next pass starts earliest.
        p = min(range(len(prefillers)), key=lambda i: p_clock[i])
        p_start = max(p_clock[p], pending[0].arrival) if pending else math.inf
        d_start = []
        for i in range(len(decoders)):
            soonest = min((t for t, _ in landing[i]), default=math.inf)
            d_start.append(d_clock[i] if active[i] else max(d_clock[i], soonest))
        d = min(range(len(decoders)), key=lambda i: d_start[i])

        if p_start <= d_start[d]:
            # A prefill pass: one whole prompt,
            # with the GPU to itself.
            r, src = pending.pop(0), prefillers[p]
            work = [(0, r.prompt.to(src.dev))]
            ms, picked = timed_pass(src, work)
            r.fed = len(r.prompt)
            done = p_start + ms / 1000
            # The first token comes from prefill.
            r.give(picked[0], done)
            # Routing: the decode GPU that holds
            # the fewest conversations.
            to = min(range(len(decoders)), key=load)
            dst = decoders[to]
            r.slot = free[to].pop()
            # The handoff. The prefill GPU is busy
            # until the copy has landed.
            move = timed_move(src, 0, dst, r.slot)
            move_ms, moved = move
            src.release(0)
            r.last = r.last.to(dst.dev)
            landed = done + move_ms / 1000
            landing[to].append((landed, r))
            p_clock[p] = landed
            handoffs.append({"rid": r.rid, "tokens": len(r.prompt), "bytes": moved,
                             "ms": move_ms, "prefill_ms": ms, "decoder": to})
        else:
            # A decode pass: one token for every conversation this GPU holds.
            start = d_start[d]
            here, gpu = active[d], decoders[d]
            for item in list(landing[d]):
                if item[0] <= start:  # this cache has landed: its conversation joins
                    landing[d].remove(item)
                    here.append(item[1])
            ms, picked = timed_pass(gpu, [(r.slot, r.last) for r in here])
            d_clock[d] = start + ms / 1000
            for token, r in zip(picked, list(here), strict=True):
                r.give(token, d_clock[d])
                if len(r.tokens) == r.max_new:  # finished: the slot is free again
                    here.remove(r)
                    gpu.release(r.slot)
                    free[d].append(r.slot)
                    unfinished -= 1
    return handoffs


def random_plan(n, rate, seed=0, long_share=0.3, short=(64, 256), long=(2048, 4096),
                out=(24, 72)):
    """n requests arriving at random, `rate` per second on average. Returns (arrival, prompt
    tokens, output tokens) for each."""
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


def summarise(requests, ttft_target_ms, gap_target_ms):
    """What users feel (TTFT, TPOT, the worst silence) and what an operator counts. Goodput is
    the rate of requests that met both targets: a fast first token and no long silence."""
    ttft = [(r.times[0] - r.arrival) * 1000 for r in requests]
    gaps = [[(b - a) * 1000 for a, b in zip(r.times, r.times[1:], strict=False)] for r in requests]
    tpot = [sum(g) / len(g) for g in gaps]
    seconds = max(r.times[-1] for r in requests) - min(r.arrival for r in requests)
    good = sum(t <= ttft_target_ms and max(g) <= gap_target_ms
               for t, g in zip(ttft, gaps, strict=True))
    return {
        "ttft_mean_ms": sum(ttft) / len(ttft), "ttft_p95_ms": percentile(ttft, 0.95),
        "tpot_mean_ms": sum(tpot) / len(tpot),
        "second_token_ms": sum(g[0] for g in gaps) / len(gaps),
        "worst_gap_ms": max(max(g) for g in gaps),
        "tokens_per_s": sum(len(r.tokens) for r in requests) / seconds,
        "good": good, "goodput_per_s": good / seconds, "seconds": seconds,
    }
