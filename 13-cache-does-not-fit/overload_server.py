"""A serving loop that keeps going when the block pool runs dry, in three different ways.

    reserve    admit a request only if blocks for its longest possible answer can be set aside
    recompute  admit on the prompt alone; when the pool is dry, drop the newest sequence's
               blocks and compute its keys and values again when there is room
    swap       the same, but copy the blocks to host memory and copy them back later

One trip round the loop is one decode pass: every running sequence gains one token.
"""

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field

import torch
from swap_pool import PagedKV


@dataclass(eq=False)  # two sequences are the same only if they are the same object
class Sequence:
    rid: int
    prompt: int  # tokens in the prompt
    limit: int  # the most tokens the client allows the answer to have
    answer: int  # tokens the answer turns out to have: unknown to the server until it ends
    blocks: list = field(default_factory=list)  # its block table
    length: int = 0  # tokens whose keys and values are in the pool
    tokens: list = field(default_factory=list)  # generated so far; the last is not in the cache yet
    saved: tuple = None  # its blocks in host memory, while it is swapped out
    times: list = field(default_factory=list)  # when each token was produced, in seconds


def workload(n, seed=0):
    """Chat-shaped requests: most prompts and answers are short and a few are long."""
    rng = random.Random(seed)
    requests = []
    for rid in range(n):
        prompt = round(min(400, max(8, rng.lognormvariate(math.log(60), 0.8))))
        limit = rng.choice([128, 256, 512])
        answer = round(min(limit, max(4, rng.lognormvariate(math.log(100), 0.8))))
        requests.append(Sequence(rid, prompt, limit, answer))
    return requests


def prompt_ids(seq, vocab, device):
    """The same random prompt for the same request, on every run: (1, P)."""
    gen = torch.Generator().manual_seed(seq.rid)
    return torch.randint(0, vocab, (1, seq.prompt), generator=gen).to(device)


def clock():
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # wait for the GPU before reading the time
    return time.perf_counter()


@torch.no_grad()
def serve(requests, model, pool, policy, headroom=0.0, watch=None):
    size, device = pool.block_size, pool.K.device
    assert max(s.prompt + s.limit for s in requests) <= pool.num_blocks * size
    waiting, running, done = deque(requests), [], []
    spare = math.ceil(headroom * pool.num_blocks)  # blocks kept back for sequences that grow
    if policy == "reserve":
        spare = 0  # a reserved sequence already holds every block it can grow into
    ms = dict.fromkeys(["prefill", "decode", "recompute", "swap_out", "swap_in"], 0.0)
    count = dict.fromkeys(["passes", "preempted", "recomputed_tokens", "bytes_moved",
                           "came_back_different"], 0)
    began = clock()

    def prefill(seq):
        """Run the prompt, and any tokens already generated, through the model in one pass."""
        old = torch.tensor([seq.tokens[:-1]], dtype=torch.long, device=device)
        ids = torch.cat([prompt_ids(seq, model.vocab, device), old], dim=1)  # (1, S)
        seq.blocks += pool.take(pool.blocks_for(ids.shape[1]) - len(seq.blocks))
        logits = model(ids, PagedKV(pool, [seq], ids.shape[1]))
        seq.length = ids.shape[1]
        return logits[0, -1].argmax().item()

    while waiting or running:
        events = []
        # 1. Admit from the head of the line for as long as there is room.
        while waiting:
            seq = waiting[0]
            rows = seq.prompt + max(0, len(seq.tokens) - 1)  # what it has to store now
            if policy == "reserve":
                rows = seq.prompt + seq.limit  # the most it could ever store
            need = pool.blocks_for(rows)
            if need > len(pool.free) - (spare if running else 0):
                break
            waiting.popleft()
            start = clock()
            if seq.saved:  # it was swapped out: copy its blocks back
                seq.blocks, seq.saved = pool.swap_in(seq.saved), None
                count["bytes_moved"] += pool.bytes_of(seq.blocks)
                ms["swap_in"] += (clock() - start) * 1000
            elif seq.tokens:  # its blocks were dropped: compute them again
                token = prefill(seq)
                count["came_back_different"] += token != seq.tokens[-1]
                count["recomputed_tokens"] += seq.length
                ms["recompute"] += (clock() - start) * 1000
            else:  # a new request
                if policy == "reserve":  # room for the worst case, set aside now
                    seq.blocks = pool.take(need)
                seq.tokens.append(prefill(seq))
                seq.times.append(clock() - began)
                ms["prefill"] += (clock() - start) * 1000
            running.append(seq)
            events.append(("in", seq.rid))

        # 2. Every running sequence is about to
        #    store one more token. Those whose
        #    last block is full need a new one.
        #    If the pool cannot supply them all,
        #    somebody must leave.
        full = [s for s in running
                if s.length == len(s.blocks) * size]
        while len(full) > len(pool.free):
            victim = running.pop()  # the newest
            if victim in full:
                full.remove(victim)
            start, gone = clock(), victim.blocks
            if policy == "swap":
                # the rows go to host memory
                victim.saved = pool.swap_out(gone)
                moved = pool.bytes_of(gone)
                count["bytes_moved"] += moved
                spent = (clock() - start) * 1000
                ms["swap_out"] += spent
            else:
                # the rows are forgotten
                pool.give(gone)
                victim.length = 0
            victim.blocks = []
            count["preempted"] += 1
            waiting.appendleft(victim)  # back first
            events.append(("out", victim.rid))
        for s in full:
            s.blocks += pool.take(1)

        # 3. One decode pass for all of them together: feed each its newest token.
        ids = torch.tensor([[s.tokens[-1]] for s in running], device=device)  # (B, 1)
        start = clock()
        logits = model(ids, PagedKV(pool, running, 1))  # (B, 1, V)
        now = clock()
        ms["decode"] += (now - start) * 1000
        count["passes"] += 1
        for s, token in zip(running, logits[:, -1].argmax(-1).tolist(), strict=True):
            s.tokens.append(token)
            s.length += 1
            s.times.append(now - began)

        # 4. Sequences whose answer is complete hand their blocks back.
        for s in running:
            if len(s.tokens) >= s.answer:
                pool.give(s.blocks)
                s.blocks = []
                done.append(s)
                events.append(("done", s.rid))
        running = [s for s in running if s.blocks]
        if watch:
            watch(count["passes"], running, list(waiting), events)

    seconds = clock() - began
    tokens = sum(len(s.tokens) for s in done)
    pauses = sorted(max(b - a for a, b in zip(s.times, s.times[1:], strict=False)) for s in done)
    first = sorted(s.times[0] for s in done)
    return {"seconds": seconds, "tokens": tokens, "tokens_per_s": tokens / seconds,
            "batch": (tokens - len(done)) / count["passes"], **count,
            **{k + "_ms": v for k, v in ms.items()},
            "first_token_median_s": first[len(first) // 2],
            "pause_median_ms": pauses[len(pauses) // 2] * 1000,
            "pause_worst_ms": pauses[-1] * 1000,
            "outputs": {s.rid: s.tokens for s in done}}
