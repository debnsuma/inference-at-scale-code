"""A small transformer with a switch for the number of key and value heads.

Shapes use the book's letters:
    B batch, S tokens so far, D model width, H query heads, d = D / H head width.
    H_kv is the number of key and value heads, and g = H / H_kv query heads share each one.

    kv_heads = heads      multi-head attention: every query head has its own keys and values
    1 < kv_heads < heads  grouped-query attention: g query heads share one key/value head
    kv_heads = 1          multi-query attention: every query head reads the same one

Weights are random. The questions this file answers are about mechanics: what is stored,
how large it is, and whether the grouped form is the same computation when nothing is shared.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocab: int = 256
    width: int = 64  # D
    heads: int = 8  # H, query heads
    kv_heads: int = 8  # H_kv, key and value heads; must divide H
    layers: int = 2  # L
    max_len: int = 256

    @property
    def head_dim(self):  # d
        return self.width // self.heads


class GroupedAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.heads % cfg.kv_heads == 0, "H_kv must divide H"
        self.H, self.H_kv, self.d = cfg.heads, cfg.kv_heads, cfg.head_dim
        self.W_q = nn.Linear(cfg.width, self.H * self.d, bias=False)
        self.W_k = nn.Linear(cfg.width, self.H_kv * self.d, bias=False)  # narrower when shared
        self.W_v = nn.Linear(cfg.width, self.H_kv * self.d, bias=False)
        self.W_o = nn.Linear(cfg.width, cfg.width, bias=False)

    def forward(self, x, cache=None):
        """x: (B, T, D), the positions that are new this call. Returns the output for those
        positions and the K, V to keep, each (B, H_kv, S, d)."""
        B, T, _ = x.shape
        H, H_kv, d = self.H, self.H_kv, self.d
        g = H // H_kv  # query heads per K, V head
        q = self.W_q(x).view(B, T, H, d)
        k = self.W_k(x).view(B, T, H_kv, d)
        v = self.W_v(x).view(B, T, H_kv, d)
        q = q.transpose(1, 2)  # (B, H, T, d)
        k = k.transpose(1, 2)  # (B, H_kv, T, d)
        v = v.transpose(1, 2)  # (B, H_kv, T, d)

        # The cache holds H_kv heads, not H.
        if cache is not None:
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        S = k.shape[2]  # k and v: (B, H_kv, S, d)

        # Query heads 0..g-1 read K, V head 0, the
        # next g read head 1, and so on. The axis
        # of length 1 is one copy, seen by all g.
        q = q.reshape(B, H_kv, g, T, d)
        keys = k.unsqueeze(2)  # (B, H_kv, 1, S, d)
        values = v.unsqueeze(2)

        # Scores are (B, H_kv, g, T, S).
        scores = q @ keys.transpose(-2, -1) / d**0.5
        future = torch.ones(T, S, device=x.device)
        future = future.triu(S - T + 1).bool()
        scores.masked_fill_(future, -torch.inf)
        weights = F.softmax(scores, dim=-1)
        # Every query head has its own output.
        out = weights @ values  # (B, H_kv, g, T, d)

        out = out.flatten(1, 2).transpose(1, 2)
        out = out.reshape(B, T, H * d)  # (B, T, D)
        return self.W_o(out), (k, v)


def plain_attention(x, W_q, W_k, W_v, W_o, heads):
    """Ordinary multi-head attention over a whole sequence, with no grouping anywhere.

    x: (B, S, D). The four weights are (D, D) matrices as nn.Linear stores them.
    """
    B, S, D = x.shape
    d = D // heads

    def split(t):  # (B, S, D) -> (B, H, S, d)
        return t.view(B, S, heads, d).transpose(1, 2)

    q, k, v = split(x @ W_q.T), split(x @ W_k.T), split(x @ W_v.T)
    scores = q @ k.transpose(-2, -1) / d**0.5  # (B, H, S, S)
    future = torch.ones(S, S, dtype=torch.bool, device=x.device).triu(1)
    weights = F.softmax(scores.masked_fill(future, float("-inf")), dim=-1)
    out = (weights @ v).transpose(1, 2).reshape(B, S, D)
    return out @ W_o.T


def untie(W, kv_heads, heads):
    """Write a shared key or value projection as the full-size one it stands for.

    W: (H_kv * d, D). Each head's block of d rows is repeated g times, giving (H * d, D):
    ordinary attention in which g heads happen to have identical key and value weights.
    """
    d = W.shape[0] // kv_heads
    blocks = W.view(kv_heads, d, -1).repeat_interleave(heads // kv_heads, dim=0)
    return blocks.reshape(heads * d, -1)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = GroupedAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(), nn.Linear(4 * cfg.width, cfg.width)
        )

    def forward(self, x, cache=None):
        a, cache = self.attn(self.norm1(x), cache)
        x = x + a
        return x + self.mlp(self.norm2(x)), cache


class TinyGQA(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        self.tok = nn.Embedding(cfg.vocab, cfg.width)
        self.pos = nn.Embedding(cfg.max_len, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)

    def forward(self, ids, cache=None):
        """ids: (B, T) new token ids. cache: one (K, V) pair per layer, or None."""
        T = ids.shape[1]
        seen = 0 if cache is None else cache[0][0].shape[2]
        where = torch.arange(seen, seen + T, device=ids.device)
        x = self.tok(ids) + self.pos(where)  # (B, T, D)
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, layer_cache = block(x, None if cache is None else cache[i])
            new_cache.append(layer_cache)
        return self.head(self.norm(x)), new_cache  # (B, T, V)


@torch.no_grad()
def generate(model, ids, steps, use_cache):
    """Greedy generation, either rereading everything each step or reusing the cache."""
    logits, cache = model(ids)
    for _ in range(steps):
        nxt = logits[:, -1].argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        logits, cache = model(nxt, cache) if use_cache else model(ids)
    return ids, cache


def cache_bytes(cache):
    return sum(t.nelement() * t.element_size() for pair in cache for t in pair)


def formula_bytes(layers, kv_heads, head_dim, seq_len, bytes_per_value):
    """Chapter 2's formula: 2 (K and V) * L * H_kv * d * S * bytes per value."""
    return 2 * layers * kv_heads * head_dim * seq_len * bytes_per_value
