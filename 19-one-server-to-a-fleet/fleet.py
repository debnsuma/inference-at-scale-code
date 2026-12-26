"""A fleet: several replicas, each a process with its own GPU, behind one small router.

The router is the only part that sees every request. For each one it picks a replica, and
the three ways of picking are the three policies below. Everything else in this file is
plumbing around that one decision.
"""

import hashlib
import itertools
import random
import time

import torch.multiprocessing as mp
from replica import Replica, load_model

SPILL = 1  # prefix_aware leaves a favourite that is this far behind the least busy replica


def favourites(tenant, n):
    """The replicas in this tenant's own order of preference. The order is a fixed
    scramble of (tenant, replica), so every router computes the same one."""
    def score(r):
        return hashlib.sha1(f"{tenant}/{r}".encode()).hexdigest()
    return sorted(range(n), key=score, reverse=True)


# The three routing policies. `busy[r]` is how many requests replica r has been sent and
# has not finished yet, which is all the router knows about its replicas.

turn = itertools.count()


def round_robin(tenant, busy):
    # each replica in turn
    return next(turn) % len(busy)


def least_loaded(tenant, busy):
    # fewest unfinished requests,
    # and a tie is broken at random
    order = list(range(len(busy)))
    random.shuffle(order)
    return min(order, key=lambda r: busy[r])


def prefix_aware(tenant, busy, spill=SPILL):
    # this tenant's favourite,
    # unless it has fallen behind
    for r in favourites(tenant, len(busy)):
        if busy[r] <= min(busy) + spill:
            return r


class TokenBucket:
    """A tenant's allowance: `rate` tokens a second, saved up to `burst` at most."""

    def __init__(self, rate, burst):
        self.rate, self.burst, self.level, self.last = rate, burst, burst, 0.0

    def take(self, cost, now):
        self.level = min(self.burst, self.level + (now - self.last) * self.rate)
        self.last = now
        if self.level < cost:
            return False  # over the allowance: refuse now, cheaply
        self.level -= cost
        return True


def make_trace(rate, seconds, tenants, seed=0):
    """(arrival time, tenant) pairs. Requests come at random moments, `rate` a second on
    average, and a few tenants send most of them, as real tenants do."""
    rng = random.Random(seed)
    share = [1 / (rank + 1) ** 0.7 for rank in range(tenants)]
    t, trace = 0.0, []
    while True:
        t += rng.expovariate(rate)
        if t > seconds:
            return trace
        trace.append((t, rng.choices(range(tenants), share)[0]))


def worker(gpu, born, inbox, outbox):
    """The whole life of one replica process: load, warm up, then serve its own queue."""
    model, stages = load_model(f"cuda:{gpu}")
    replica = Replica(model)
    first = replica.serve(-1, 0)  # the first request also pays for one-off start-up work
    miss = replica.serve(-2, 0)
    hit = replica.serve(-2, 1)
    replica.prefixes.clear()
    outbox.put({"gpu": gpu, **stages, "first_s": first["total"], "miss_s": miss["total"],
                "hit_s": hit["total"], "ready_s": time.time() - born})
    while True:
        job = inbox.get()
        if job is None:
            return
        if job == "forget":
            replica.prefixes.clear()
            continue
        if job[0] == "slots":  # an experiment asks for a smaller or larger prefix cache
            replica.slots = job[1]
            continue
        request, tenant = job
        started = time.time()
        r = replica.serve(tenant, request)
        outbox.put((request, gpu, started + r["ttft"], started + r["total"], r["hit"]))


def start(n):
    """Start n replicas at once and wait until every one is ready."""
    ctx = mp.get_context("spawn")
    outbox = ctx.Queue()
    inboxes = [ctx.Queue() for _ in range(n)]
    for gpu in range(n):
        ctx.Process(target=worker, args=(gpu, time.time(), inboxes[gpu], outbox)).start()
    info = sorted((outbox.get() for _ in range(n)), key=lambda i: i["gpu"])
    return inboxes, outbox, info


def replay(trace, pick, inboxes, outbox, admit=None):
    """Send every request of the trace at its arrival time to the replica that `pick`
    chooses, and collect what happened to it. `admit` may refuse a request at the door."""
    for inbox in inboxes:
        inbox.put("forget")  # every run starts with empty prefix caches
    busy = [0] * len(inboxes)
    rows, sent, left, t0 = {}, 0, len(trace), time.time()
    while left:
        while not outbox.empty():
            request, gpu, first, done, hit = outbox.get()
            busy[gpu] -= 1
            left -= 1
            rows[request].update(ttft=first - t0 - trace[request][0], hit=hit,
                                 done=done - t0)
        now = time.time() - t0
        if sent < len(trace) and now >= trace[sent][0]:
            arrival, tenant = trace[sent]
            rows[sent] = {"tenant": tenant, "arrival": arrival}
            if admit and not admit(tenant, now, busy):
                left -= 1  # turned away: nothing was sent to any replica
            else:
                gpu = pick(tenant, busy)
                busy[gpu] += 1
                rows[sent]["gpu"] = gpu
                inboxes[gpu].put((sent, tenant))
            sent += 1
        else:
            time.sleep(0.0005)
    return [rows[i] for i in range(len(trace))]


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def summarise(rows, slo):
    """What the users saw. Goodput counts only the requests answered within the target."""
    served = [r for r in rows if "ttft" in r]
    good = [r for r in served if r["ttft"] <= slo]
    seconds = max(r["arrival"] for r in rows)
    return {"requests": len(rows), "rejected": len(rows) - len(served),
            "ttft_p50_ms": percentile([r["ttft"] for r in served], 0.5) * 1000,
            "ttft_p99_ms": percentile([r["ttft"] for r in served], 0.99) * 1000,
            "hit_rate": sum(r["hit"] for r in served) / len(served),
            "good_share": len(good) / len(rows), "goodput": len(good) / seconds}
