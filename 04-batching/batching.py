"""Batching from scratch: padding, one pass for many sequences, moving cache rows, schedulers.

Shapes: B sequences in the batch, S tokens (columns) in the batch, H heads, d head width.

A batch is a rectangle. Sequences are rarely the same length, so shorter ones are padded on
the left and a mask records which cells are real. Everything else in this file follows from
keeping that rectangle and its mask correct while sequences come and go.
"""

import random
import time
from collections import deque
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

PAD = 0  # any token id works: the mask makes sure no real token ever looks at padding


@dataclass
class Request:
    rid: int
    prompt: torch.Tensor  # (S,) token ids
    max_new: int  # tokens to write. Stands in for the stop token
    arrival: float = 0.0  # when the request reaches the server
    tokens: list = field(default_factory=list)  # what was written
    times: list = field(default_factory=list)  # the clock when each token appeared

    @property
    def done(self):
        return len(self.tokens) >= self.max_new


@dataclass
class Batch:
    """Sequences decoding together. Row b of every tensor belongs to reqs[b]."""

    reqs: list
    cache: object  # per layer, K and V of shape (B, H, S, d)
    mask: torch.Tensor  # (B, S): 1 for a real token, 0 for padding
    last: torch.Tensor  # (B, 1): the newest token of each sequence, not yet fed back in
    length: torch.Tensor  # (B,): real tokens per sequence = the next token's position


def pad_left(prompts, device=None):
    """Stack prompts of different lengths into one rectangle, padding on the left."""
    B, S = len(prompts), max(len(p) for p in prompts)
    ids = torch.full((B, S), PAD, dtype=torch.long, device=device)
    mask = torch.zeros((B, S), dtype=torch.long, device=device)
    for b, p in enumerate(prompts):
        ids[b, S - len(p):] = p  # real tokens end in the last column, for every row
        mask[b, S - len(p):] = 1
    # Positions count real tokens only: every prompt starts at 0, after any padding.
    positions = (mask.cumsum(1) - 1).clamp(min=0)
    return ids, mask, positions  # each (B, S)


@torch.no_grad()
def prefill(model, reqs):
    """One pass over all the prompts together. Each sequence gets its first token."""
    ids, mask, positions = pad_left([r.prompt for r in reqs], model.device)
    out = model(ids, attention_mask=mask, position_ids=positions, use_cache=True)
    first = out.logits[:, -1].argmax(-1, keepdim=True)  # (B, 1), from the last column
    return Batch(reqs, out.cache, mask, first, mask.sum(1))


@torch.no_grad()
def decode_step(model, batch):
    """One pass that carries one new token for every sequence in the batch."""
    one = torch.ones_like(batch.mask[:, :1])
    batch.mask = torch.cat([batch.mask, one], dim=1)  # (B, S + 1): a real column
    out = model(batch.last, attention_mask=batch.mask,
                position_ids=batch.length[:, None], cache=batch.cache, use_cache=True)
    batch.cache = out.cache  # every K and V is one column longer
    batch.length = batch.length + 1
    batch.last = out.logits[:, -1].argmax(-1, keepdim=True)  # (B, 1)


def keep_rows(batch, keep=None):
    """Sequences leave: keep the listed rows (by default the unfinished ones), then drop the
    columns that are padding for everyone who stays."""
    if keep is None:
        keep = [i for i, r in enumerate(batch.reqs) if not r.done]
    if not keep:
        return None
    rows = torch.tensor(keep, device=batch.mask.device)
    mask = batch.mask[rows]
    cut = mask.shape[1] - int(mask.sum(1).max())  # leading columns nobody left is using
    for layer in batch.cache.layers:
        layer.keys = layer.keys[rows][:, :, cut:]  # (B', H, S', d)
        layer.values = layer.values[rows][:, :, cut:]
    return Batch([batch.reqs[i] for i in keep], batch.cache, mask[:, cut:],
                 batch.last[rows], batch.length[rows])


def join(a, b):
    """Sequences join: widen the narrower batch with padding on the left, then stack rows."""
    if a is None:  # nobody is running yet: the newcomers are the batch
        return b
    S = max(a.mask.shape[1], b.mask.shape[1])

    def widen(t, dim):
        pad = [0, 0] * (t.dim() - 1 - dim) + [S - t.shape[dim], 0]  # zeros before `dim`
        return F.pad(t, pad)

    for la, lb in zip(a.cache.layers, b.cache.layers, strict=True):
        la.keys = torch.cat([widen(la.keys, 2), widen(lb.keys, 2)])  # (Ba + Bb, H, S, d)
        la.values = torch.cat([widen(la.values, 2), widen(lb.values, 2)])
    mask = torch.cat([widen(a.mask, 1), widen(b.mask, 1)])  # (Ba + Bb, S)
    return Batch(a.reqs + b.reqs, a.cache, mask, torch.cat([a.last, b.last]),
                 torch.cat([a.length, b.length]))


def cache_bytes(batch):
    """Bytes of K and V this batch holds right now, padding included."""
    return sum(t.nelement() * t.element_size()
               for layer in batch.cache.layers for t in (layer.keys, layer.values))


class Clock:
    """Time for a replay, and a log with one entry per pass through the model.

    By default it reads real seconds, after waiting for the GPU to finish. With
    count_passes=True it counts passes instead, so a schedule can be drawn exactly.
    """

    def __init__(self, count_passes=False):
        self.count_passes, self.t, self.log = count_passes, 0.0, []
        self.start = time.perf_counter()

    def now(self):
        if self.count_passes:
            return self.t
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # a GPU call returns before the work is done
        return time.perf_counter() - self.start

    def wait_until(self, t):
        if self.count_passes:
            self.t = max(self.t, t)
        elif t > self.now():
            time.sleep(t - self.now())

    def passed(self, kind, batch):
        """Record one pass and hand each unfinished sequence its new token."""
        self.t += 1
        now = self.now()
        live = [not r.done for r in batch.reqs]
        self.log.append({"kind": kind, "t": now, "rids": [r.rid for r in batch.reqs],
                         "live": live, "width": batch.mask.shape[1],
                         "lengths": batch.length.tolist(), "cache_bytes": cache_bytes(batch)})
        for r, token, alive in zip(batch.reqs, batch.last[:, 0].tolist(), live, strict=True):
            if alive:  # a finished sequence still gets a token computed. Nobody reads it.
                r.tokens.append(token)
                r.times.append(now)


def serve_static(model, requests, batch_size, clock, max_wait=float("inf")):
    """Fill a batch, run it to the end, fill the next. batch_size=1 is one request at a time.

    With max_wait the batch also starts, part full, once its first member has waited that
    long for company. That variant is called dynamic batching.
    """
    waiting = deque(sorted(
        requests, key=lambda r: r.arrival))
    while waiting:
        # The wait window opens when the server
        # is free and a request is there.
        clock.wait_until(waiting[0].arrival)
        close = clock.now() + max_wait
        group = []
        while (waiting
               and len(group) < batch_size
               and waiting[0].arrival <= close):
            group.append(waiting.popleft())
        # A full batch starts when its last
        # member arrives. So does a batch that
        # nobody else can join. Any other waits
        # for the window to close.
        full = len(group) == batch_size
        if full or not waiting:
            close = group[-1].arrival
        clock.wait_until(close)

        # Prefill: pads to the longest prompt.
        batch = prefill(model, group)
        clock.passed("prefill", batch)
        # Decode until the longest answer is
        # done. Finished rows are still computed.
        while not all(r.done for r in group):
            decode_step(model, batch)
            clock.passed("decode", batch)


def serve_continuous(model, requests, max_batch, clock):
    """Continuous batching: after every decode step, finished sequences leave and new ones join."""
    waiting = deque(sorted(
        requests, key=lambda r: r.arrival))
    batch = None
    while waiting or batch:
        if batch is None:  # nothing to do yet
            clock.wait_until(waiting[0].arrival)

        # Admit: every free slot takes a request
        # that has already arrived.
        free = max_batch
        if batch:
            free -= len(batch.reqs)
        now = clock.now()
        new = []
        while (waiting and len(new) < free
               and waiting[0].arrival <= now):
            new.append(waiting.popleft())
        if new:
            # Their prompts go in their own pass.
            fresh = prefill(model, new)
            clock.passed("prefill", fresh)
            batch = join(batch, fresh)

        # Decode: one token for everybody.
        decode_step(model, batch)
        clock.passed("decode", batch)

        # Leave: a finished sequence gives up
        # its row before the next step.
        if any(r.done for r in batch.reqs):
            batch = keep_rows(batch)


def make_workload(source, n, rate, seed=0, prompt_range=(16, 384), output_range=(8, 128)):
    """n requests whose prompts are the first tokens of `source`, a (many,) tensor of ids.

    Lengths are skewed the way real traffic is: mostly short, a few long. Gaps between
    arrivals are random, `rate` per second on average. rate=0 means all arrive at once.
    """
    rng = random.Random(seed)

    def skewed(lo, hi):
        return int(lo + (hi - lo) * rng.random() ** 2)

    t, reqs = 0.0, []
    for rid in range(n):
        t += rng.expovariate(rate) if rate else 0.0
        reqs.append(Request(rid, source[:skewed(*prompt_range)], skewed(*output_range), t))
    return reqs


def fresh_copy(requests):
    """The same requests with nothing written yet, for replaying against another policy."""
    return [Request(r.rid, r.prompt, r.max_new, r.arrival) for r in requests]


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))]


def summarise(requests, clock):
    """Throughput for the operator; time to first token and time per output token for users."""
    ttft = [r.times[0] - r.arrival for r in requests]  # includes time spent queueing
    gaps = [b - a for r in requests for a, b in zip(r.times, r.times[1:], strict=False)]
    tokens = sum(len(r.tokens) for r in requests)
    seconds = max(r.times[-1] for r in requests) - min(r.arrival for r in requests)
    return {
        "seconds": seconds, "tokens_per_s": tokens / seconds,
        "ttft_mean": sum(ttft) / len(ttft), "ttft_p99": percentile(ttft, 99),
        "tpot_mean": sum(gaps) / len(gaps), "tpot_p99": percentile(gaps, 99),
        "peak_cache_bytes": max(e["cache_bytes"] for e in clock.log),
    }


def tiny_model(seed=0):
    """A two-layer model of the same architecture with random weights. No download, runs on
    a CPU in 32-bit floats, where the question "same tokens or not" has a clean answer."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.for_model("qwen3", vocab_size=512, hidden_size=64, intermediate_size=128,
                               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                               head_dim=16, max_position_embeddings=1024)
    torch.manual_seed(seed)
    return AutoModelForCausalLM.from_config(cfg).eval()
