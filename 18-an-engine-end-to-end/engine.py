"""A complete serving engine, small enough to read in one sitting.

    queue -> scheduler -> block pool -> model runner -> sampler -> streamer

Requests wait in a queue. Before every step the scheduler admits some of them and decides
which tokens go through the model. The block pool hands out cache memory in fixed blocks.
The model runner pushes the chosen tokens through every layer, reading and writing K and V
at the addresses the pool gave. The sampler picks one token from each row of scores, and the
streamer hands it to whoever is waiting for it.

Five settings switch the techniques of the book on and off:

    use_cache      keep K and V between steps, or push the whole sequence through every time
    max_running    how many requests may be in progress at once
    continuous     admit after every step, or only when everybody in progress has finished
    token_budget   most tokens one step may carry (writers first, then pieces of prompts)
    block          tokens per cache block (block = the longest sequence means one slot each)

The weights are those of an ordinary Hugging Face Qwen3 model. This file borrows its layers
and replaces the attention and the cache.
"""

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class Request:
    rid: int
    arrival: float  # seconds
    ids: torch.Tensor  # (S,) the prompt, then every token written so far
    max_new: int  # most tokens to write
    stop: int = None  # a token that ends the answer early
    state: str = "waiting"  # waiting -> prefill -> decode -> done
    cached: int = 0  # how many of `ids` have their K and V in the cache
    addr: torch.Tensor = None  # (S,) the place in the pool of each of its tokens
    blocks: list = field(default_factory=list)  # the cache blocks it holds
    tokens: list = field(default_factory=list)  # the answer so far
    times: list = field(default_factory=list)  # when each answer token appeared
    on_token: object = None  # the streamer: called with (request, token)


def rotate(x, cos, sin):
    """Rotary position encoding: turn each pair of features by an angle set by the position."""
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-b, a), dim=-1) * sin


def sample(scores, temperature=0.0, top_p=1.0):
    """Pick one token per row of scores. temperature 0 takes the likeliest (greedy)."""
    if temperature == 0:
        return scores.argmax(-1)
    probs = F.softmax(scores.float() / temperature, dim=-1)
    probs, order = probs.sort(-1, descending=True)
    # Keep the smallest set of likely tokens whose probabilities cover top_p.
    probs[probs.cumsum(-1) - probs > top_p] = 0
    return order.gather(-1, torch.multinomial(probs, 1))[:, 0]


class Engine:
    def __init__(self, model, blocks, block=16, use_cache=True, max_running=64,
                 continuous=True, token_budget=math.inf, temperature=0.0):
        cfg, p = model.config, next(model.parameters())
        self.body, self.head, self.dev = model.model, model.lm_head, p.device
        self.H, self.Hkv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        self.block, self.use_cache, self.max_running = block, use_cache, max_running
        self.continuous, self.token_budget, self.temperature = continuous, token_budget, temperature

        # The block pool. One long strip of token places per layer, cut into blocks.
        places = blocks * block
        shape = (self.Hkv, places, self.d)  # (H_kv, places, d)
        self.K = [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in self.body.layers]
        self.V = [torch.zeros(shape, dtype=p.dtype, device=p.device) for _ in self.body.layers]
        self.free = list(range(blocks))[::-1]
        self.within = torch.arange(block, device=p.device)
        every = torch.arange(places, device=p.device)
        cos, sin = self.body.rotary_emb(p, every[None])
        self.cos, self.sin, self.every = cos[0], sin[0], every  # (S, d), (S, d), (S,)

        self.queue, self.running, self.now, self.trace = [], [], 0.0, []

    # queue
    def submit(self, request):
        self.queue.append(request)
        self.queue.sort(key=lambda r: r.arrival)

    # scheduler
    def admit(self):
        """Move requests from the queue into progress while there is a place and memory."""
        if not self.continuous and self.running:
            return  # static batching: the door opens only when the room is empty
        while self.queue and self.queue[0].arrival <= self.now:
            r = self.queue[0]
            need = math.ceil((len(r.ids) + r.max_new) / self.block)  # blocks for all it will write
            if len(self.running) == self.max_running or len(self.free) < need:
                return  # first come, first served: nobody overtakes the head of the queue
            self.queue.pop(0)
            r.blocks = [self.free.pop() for _ in range(need)]
            table = torch.tensor(r.blocks, device=self.dev)
            r.addr = (table[:, None] * self.block + self.within).flatten()  # token -> place
            r.state = "prefill"
            self.running.append(r)

    def plan(self):
        """Choose the tokens of one step: one for every writer, then prompts while room lasts."""
        writers = [r for r in self.running if r.state == "decode"]
        room = self.token_budget - len(writers)
        pieces = []
        for r in self.running:
            if r.state == "prefill" and room > 0:
                n = int(min(len(r.ids) - r.cached, room))
                pieces.append((r, n))
                room -= n
        return writers, pieces

    # model runner
    @torch.no_grad()
    def forward(self, rows, n):
        """Push the next n tokens of each request in `rows` through the model, in one batch.
        Returns the scores for the token that follows each, shape (B, V)."""
        B, H, Hkv, d = len(rows), self.H, self.Hkv, self.d
        G = H // Hkv  # query heads that share one key head
        # 1. The new tokens of each row, and the position of each in its own sequence.
        ids = torch.stack([r.ids[r.cached:r.cached + n] for r in rows])  # (B, n)
        start = torch.tensor([r.cached for r in rows], device=self.dev)
        pos = start[:, None] + self.every[:n]  # (B, n)
        # 2. Places: where the new K and V go, and everything these rows may read,
        #    laid end to end. T is the number of tokens of all the rows together.
        write = torch.stack([r.addr[r.cached:r.cached + n] for r in rows])
        ends = [r.cached + n for r in rows]
        read = torch.cat([r.addr[:e] for r, e in zip(rows, ends, strict=True)])
        owner = torch.cat([torch.full((e,), b, device=self.dev)
                           for b, e in enumerate(ends)])  # (T,) whose token
        where = torch.cat([self.every[:e] for e in ends])  # (T,) its position
        # New token i of row b sees the tokens of row b up to its own position.
        mine = owner == self.every[:B, None, None]  # (B, 1, T)
        mask = mine & (where <= pos[:, :, None])  # (B, n, T)
        mask = mask.view(B * n, -1).repeat(G, 1)  # (G * B * n, T)

        x = self.body.embed_tokens(ids)  # (B, n, D)
        cos = self.cos[pos][:, :, None]  # (B, n, 1, d)
        sin = self.sin[pos][:, :, None]
        for layer, K, V in zip(self.body.layers, self.K, self.V, strict=True):
            att = layer.self_attn
            h = layer.input_layernorm(x)
            q = att.q_norm(att.q_proj(h).view(B, n, H, d))
            k = att.k_norm(att.k_proj(h).view(B, n, Hkv, d))
            v = att.v_proj(h).view(B, n, Hkv, d)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            # 3. New keys and values go to their places.
            K[:, write] = k.permute(2, 0, 1, 3)  # (H_kv, B, n, d)
            V[:, write] = v.permute(2, 0, 1, 3)
            # 4. Read the keys these rows may see as one run, and attend.
            keys, values = K[:, read], V[:, read]  # (H_kv, T, d)
            # Every query of the batch in one row per key head.
            q = q.view(B, n, Hkv, G, d).permute(2, 3, 0, 1, 4)
            q = q.reshape(Hkv, G * B * n, d)
            o = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            o = o.view(Hkv, G, B, n, d).permute(2, 3, 0, 1, 4)
            x = x + att.o_proj(o.reshape(B, n, H * d))
            x = x + layer.mlp(layer.post_attention_layernorm(x))
        for r in rows:
            r.cached += n
        # 5. Scores for the token that follows the last new one of each row.
        return self.head(self.body.norm(x[:, -1]))  # (B, V)

    # one step of the engine
    def step(self):
        """Admit, plan, run the model, sample, stream. False when no work is left."""
        self.admit()
        if not self.running:
            if not self.queue:
                return False
            # Idle: jump to the next arrival.
            self.now = max(self.now, self.queue[0].arrival)
            return True
        clock = self.gpu_time()
        if not self.use_cache:
            # Forget everything: the whole sequence goes in again.
            for r in self.running:
                r.cached, r.state = 0, "prefill"
        writers, pieces = self.plan()
        picked = []
        if writers:
            # Everybody who is writing, one token each, in one batch.
            scores = self.forward(writers, 1)
            tokens = sample(scores, self.temperature).tolist()
            picked += zip(writers, tokens, strict=True)
        for r, n in pieces:
            # Then each piece of a prompt, in a call of its own.
            scores = self.forward([r], n)
            if r.cached == len(r.ids):
                # The prompt is all in: this is its first token.
                token = sample(scores, self.temperature).item()
                picked.append((r, token))
        ms = (self.gpu_time() - clock) * 1000
        self.record(ms, writers, pieces)
        # The clock moves by what the step really took.
        self.now += ms / 1000

        for r, token in picked:
            new = torch.tensor([token], device=self.dev)
            r.ids = torch.cat([r.ids, new])
            r.tokens.append(token)
            r.times.append(self.now)
            r.state = "decode"
            if r.on_token:
                r.on_token(r, token)  # the streamer
            if len(r.tokens) == r.max_new or token == r.stop:
                r.state = "done"
                self.running.remove(r)
                self.free += r.blocks[::-1]  # its blocks go back
        return True

    def run(self):
        while self.step():
            pass

    def gpu_time(self):
        """The time, read only after the GPU has finished what it was given."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def record(self, ms, writers, pieces):
        """One line of the trace: what this step carried and how long it took."""
        self.trace.append({
            "start": self.now, "ms": ms, "decode": [r.rid for r in writers],
            "prefill": [(r.rid, n) for r, n in pieces],
            "waiting": sum(r.arrival <= self.now for r in self.queue),
            "free_blocks": len(self.free)})
