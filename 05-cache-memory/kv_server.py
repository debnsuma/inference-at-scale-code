"""A serving loop small enough to read, with two ways of handing out KV cache memory.

SlabMemory reserves one contiguous run of blocks per sequence, sized for the longest the
sequence could become. PagedMemory hands out one block at a time, when the previous one fills.
`serve` runs the same requests through either, with a real model or with no model at all:
memory is bookkeeping, so the books can be kept without computing a single key.
"""

import math
import random
import time
from collections import deque
from dataclasses import dataclass, field

import torch
from block_pool import BlockTable, PagedKV


@dataclass
class Request:
    rid: int
    prompt: int  # tokens in the prompt
    limit: int  # the most tokens the client allows the answer to have
    answer: int  # tokens the answer turns out to have: unknown to the server until it ends
    arrival: int = 0  # the step at which the request reaches the server


def workload(n, seed=0, scale=1.0):
    """A mix of requests shaped like chat traffic: many short ones and a long tail.

    Prompts and answers are log-normal, which means most are short and a few are very long.
    Limits come from a short menu, because clients pick round numbers. `scale` shrinks every
    length by the same factor, for runs on a tiny model.
    """
    rng = random.Random(seed)
    limits, weights = [256, 512, 1024, 2048, 4096], [15, 25, 30, 20, 10]
    requests = []
    for rid in range(n):
        prompt = min(6000, max(24, rng.lognormvariate(math.log(400), 1.0)))
        limit = rng.choices(limits, weights)[0]
        answer = min(limit, max(8, rng.lognormvariate(math.log(180), 0.8)))
        requests.append(Request(rid, max(1, round(prompt * scale)), max(1, round(limit * scale)),
                                max(1, round(answer * scale))))
    return requests


class SlabMemory:
    """One contiguous slab per sequence, reserved in full before its first token is stored."""

    reserves_ahead = True

    def __init__(self, pool):
        self.pool = pool
        self.holes = [(0, pool.num_blocks)]  # free runs as (first block, blocks), in address order

    def blocks_for(self, req):
        return -(-(req.prompt + req.limit) // self.pool.block_size)  # room for the worst case

    def free_blocks(self):
        return sum(size for _, size in self.holes)

    def held_blocks(self):
        return self.pool.num_blocks - self.free_blocks()

    def admit(self, req):
        need = self.blocks_for(req)
        for i, (start, size) in enumerate(self.holes):  # first fit: the first hole big enough
            if size >= need:
                left = [(start + need, size - need)] if size > need else []
                self.holes[i:i + 1] = left  # what remains of the hole
                table = BlockTable(self.pool)
                table.blocks = list(range(start, start + need))  # the slab: one unbroken run
                return table
        return None  # free memory may exist, but not in one piece of this size

    def release(self, table):
        self.holes.append((table.blocks[0], len(table.blocks)))
        self.holes.sort()
        merged = [self.holes[0]]
        for start, size in self.holes[1:]:  # join holes that touch
            if merged[-1][0] + merged[-1][1] == start:
                merged[-1] = (merged[-1][0], merged[-1][1] + size)
            else:
                merged.append((start, size))
        self.holes = merged
        table.blocks, table.length = [], 0


class PagedMemory:
    """Blocks on demand. A request is admitted if its prompt fits with some headroom to spare."""

    reserves_ahead = False

    def __init__(self, pool, headroom=0.02):
        self.pool = pool
        # Running sequences keep growing after they are admitted. Keep a few blocks back for them.
        self.headroom = math.ceil(pool.num_blocks * headroom)

    def blocks_for(self, req):
        return -(-req.prompt // self.pool.block_size)  # room for what exists now

    def free_blocks(self):
        return len(self.pool.free) - self.headroom

    def held_blocks(self):
        return self.pool.in_use

    def admit(self, req):
        if self.blocks_for(req) > self.free_blocks():
            return None
        return BlockTable(self.pool)  # empty: blocks arrive as tokens do

    def release(self, table):
        table.release()


@dataclass
class Sequence:
    req: Request
    table: BlockTable
    tokens: list[int] = field(default_factory=list)  # generated so far
    steps: int = 0  # decode passes taken
    running: bool = True


def prompt_ids(req, vocab, device):
    """The same random prompt for the same request id, on every run: (1, P)."""
    gen = torch.Generator().manual_seed(req.rid)
    return torch.randint(0, vocab, (1, req.prompt), generator=gen).to(device)


def clock():
    """The time now, once the GPU has finished what it was asked to do."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


@torch.no_grad()
def serve(requests, memory, model=None, steps=None, warmup=0, watch=None):
    """Serve requests in arrival order until they are done, or for a fixed number of steps.

    One step is one decode pass: every running sequence gains one token. Statistics are
    averaged over the steps after `warmup`. `watch(step, running, waiting)` is called once per
    step for anyone who wants to look. Returns a dictionary of counts and shares.
    """
    pool, size = memory.pool, memory.pool.block_size
    queue, running, outputs = deque(requests), [], {}
    rows = {"data": 0, "final": 0}  # running totals, so that counting every row costs nothing
    total = dict.fromkeys(["running", "data", "coming", "never", "slack", "free"], 0)
    count = dict.fromkeys(["steps", "measured", "completed", "tokens", "passes", "preempted",
                           "redone", "waiting", "waiting_on_gaps", "prefill_ms", "decode_ms"], 0)

    def drop(seq):
        """Take a sequence off the books and give its memory back."""
        seq.running = False
        rows["data"] -= seq.table.length
        rows["final"] -= seq.req.prompt + seq.req.answer
        memory.release(seq.table)

    while (queue or running) and (steps is None or count["steps"] < steps):
        count["steps"] += 1
        step, measured = count["steps"], count["steps"] > warmup

        # 1. Admit in arrival order, for as long as the request at the head of the line fits.
        fresh = []
        while (queue and queue[0].arrival <= step
               and (table := memory.admit(queue[0])) is not None):
            seq = Sequence(queue.popleft(), table)
            table.append(seq.req.prompt)  # paged: the prompt's blocks are allocated here
            if model is not None:  # prefill: the whole prompt in one pass
                ids = prompt_ids(seq.req, model.cfg.vocab, pool.K.device)
                start = clock()
                logits = model(ids, PagedKV(pool, [table], seq.req.prompt))
                count["prefill_ms"] += (clock() - start) * 1000
                seq.tokens.append(logits[0, -1].argmax().item())
                count["passes"] += 1
            rows["data"] += seq.req.prompt
            rows["final"] += seq.req.prompt + seq.req.answer
            fresh.append(seq)
        if queue and queue[0].arrival <= step:  # somebody is waiting
            if not running and not fresh:
                raise RuntimeError(f"request {queue[0].rid} does not fit in an empty pool")
            count["waiting"] += measured
            # Would the head of the line fit if the free blocks were in one piece?
            fits = memory.free_blocks() >= memory.blocks_for(queue[0])
            count["waiting_on_gaps"] += measured and fits

        # 2. Every running sequence needs room for one more token. A slab always has it.
        #    A block table may need a new block, and the pool may have none left.
        for seq in running:
            while seq.running and seq.table.blocks_needed(1) > len(pool.free):
                victim = (fresh or running).pop()  # evict the newest sequence
                count["preempted"] += 1
                count["redone"] += victim.table.length  # rows that must be computed again
                drop(victim)
                queue.appendleft(victim.req)  # back to the head of the line, to start over
            if seq.running:
                seq.table.append(1)
        running = [seq for seq in running if seq.running]

        # 3. One decode pass for all of them together: feed each its newest token.
        if model is not None and running:
            newest = [[seq.tokens[-1]] for seq in running]
            ids = torch.tensor(newest, device=pool.K.device)  # (B, 1)
            start = clock()
            logits = model(ids, PagedKV(pool, [seq.table for seq in running], 1))  # (B, 1, V)
            count["decode_ms"] += (clock() - start) * 1000
            for seq, token in zip(running, logits[:, -1].argmax(-1).tolist(), strict=True):
                seq.tokens.append(token)
            count["passes"] += 1
        for seq in running:
            seq.steps += 1
        rows["data"] += len(running)
        count["tokens"] += measured * len(running)
        running += fresh

        # 4. What is every token row of the pool doing at this moment?
        if watch is not None:
            watch(step, running, [req for req in queue if req.arrival <= step])
        if measured:
            held = memory.held_blocks() * size
            count["measured"] += 1
            total["running"] += len(running)
            total["data"] += rows["data"]  # holds a key and a value that attention reads
            if memory.reserves_ahead:
                total["coming"] += rows["final"] - rows["data"]  # reserved, a token will come
                total["never"] += held - rows["final"]  # reserved, and no token ever will
            else:
                total["slack"] += held - rows["data"]  # the unfilled end of each last block
            total["free"] += pool.num_blocks * size - held

        # 5. Sequences whose answer is complete hand their memory back.
        for seq in running:
            if seq.steps == seq.req.answer:
                drop(seq)
                outputs[seq.req.rid] = seq.tokens
                count["completed"] += measured
        running = [seq for seq in running if seq.running]

    n, pool_rows = max(1, count["measured"]), pool.num_blocks * size
    share = {k: total[k] / n / pool_rows for k in ("data", "coming", "never", "slack", "free")}
    return {**count, "mean_running": total["running"] / n, "share": share, "outputs": outputs}
