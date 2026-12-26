"""A decoder-only transformer small enough to read in one sitting, with an optional KV cache.

Shapes use the book's letters:
    B batch, S tokens so far, D model width, H heads, d = D / H head width, V vocabulary.

Weights are random. Nothing here needs a download, because the question this file
answers is about mechanics: what does a cache store, and does using it change the answer?
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class Config:
    vocab: int = 256
    width: int = 64  # D
    heads: int = 4  # H
    layers: int = 2  # L
    max_len: int = 256


class Attention(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.heads = cfg.heads
        self.W_q = nn.Linear(cfg.width, cfg.width, bias=False)
        self.W_k = nn.Linear(cfg.width, cfg.width, bias=False)
        self.W_v = nn.Linear(cfg.width, cfg.width, bias=False)
        self.W_o = nn.Linear(cfg.width, cfg.width, bias=False)

    def split(self, x: torch.Tensor) -> torch.Tensor:
        """(B, T, D) -> (B, H, T, d): give every head its own slice of the width."""
        B, T, D = x.shape
        return x.view(B, T, self.heads, D // self.heads).transpose(1, 2)

    def forward(self, x: torch.Tensor, cache: tuple | None = None):
        """x holds only the positions that are new this call: (B, T, D).

        Without a cache T is the whole sequence. With one, T is 1 during decoding.
        Returns the output for those T positions and the K, V to keep.
        """
        q = self.split(self.W_q(x))  # (B, H, T, d)
        k = self.split(self.W_k(x))  # (B, H, T, d)
        v = self.split(self.W_v(x))  # (B, H, T, d)

        if cache is not None:  # add the new rows under the stored ones
            k = torch.cat([cache[0], k], dim=2)  # (B, H, S, d)
            v = torch.cat([cache[1], v], dim=2)  # (B, H, S, d)

        T, S = q.shape[2], k.shape[2]
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5  # (B, H, T, S)
        # Position i may look at positions 0..i. The T queries are the last T positions.
        future = torch.ones(T, S, dtype=torch.bool, device=x.device).triu(S - T + 1)
        scores = scores.masked_fill(future, float("-inf"))
        weights = F.softmax(scores, dim=-1)  # (B, H, T, S): how much each position matters
        out = weights @ v  # (B, H, T, d): weighted sum of the values

        B = x.shape[0]
        out = out.transpose(1, 2).reshape(B, T, -1)  # (B, T, D)
        return self.W_o(out), (k, v)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(), nn.Linear(4 * cfg.width, cfg.width)
        )

    def forward(self, x, cache=None):
        a, cache = self.attn(self.norm1(x), cache)
        x = x + a
        return x + self.mlp(self.norm2(x)), cache


class TinyGPT(nn.Module):
    def __init__(self, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        self.tok = nn.Embedding(cfg.vocab, cfg.width)
        self.pos = nn.Embedding(cfg.max_len, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.positions_processed = 0  # how many token positions went through the stack

    def forward(self, ids: torch.Tensor, cache: list | None = None):
        """ids: (B, T) new token ids. cache: one (K, V) pair per layer, or None."""
        T = ids.shape[1]
        seen = 0 if cache is None else cache[0][0].shape[2]  # tokens already in the cache
        where = torch.arange(seen, seen + T, device=ids.device)
        x = self.tok(ids) + self.pos(where)  # (B, T, D)

        new_cache = []
        for i, block in enumerate(self.blocks):
            x, layer_cache = block(x, None if cache is None else cache[i])
            new_cache.append(layer_cache)
        self.positions_processed += T
        return self.head(self.norm(x)), new_cache  # (B, T, V)


@torch.no_grad()
def generate_naive(model: TinyGPT, ids: torch.Tensor, steps: int):
    """Feed the whole sequence back in for every new token."""
    logits_per_step = []
    for _ in range(steps):
        logits, _ = model(ids)  # all S positions, every step
        last = logits[:, -1]  # only the last row is used
        logits_per_step.append(last)
        ids = torch.cat([ids, last.argmax(-1, keepdim=True)], dim=1)
    return ids, torch.stack(logits_per_step, dim=1)


@torch.no_grad()
def generate_cached(model: TinyGPT, ids: torch.Tensor, steps: int):
    """Prefill once, then feed one token per step and reuse the stored K and V."""
    logits_per_step = []
    logits, cache = model(ids)  # prefill: the prompt, once
    for _ in range(steps):
        last = logits[:, -1]
        logits_per_step.append(last)
        nxt = last.argmax(-1, keepdim=True)
        ids = torch.cat([ids, nxt], dim=1)
        logits, cache = model(nxt, cache)  # decode: one new position
    return ids, torch.stack(logits_per_step, dim=1)


def cache_bytes(cache: list) -> int:
    return sum(t.nelement() * t.element_size() for pair in cache for t in pair)


def formula_bytes(layers: int, kv_heads: int, head_dim: int, seq_len: int,
                  bytes_per_value: int, batch: int = 1) -> int:
    """KV cache size: 2 (K and V) x L x B x H_kv x d x S x bytes per value."""
    return 2 * layers * batch * kv_heads * head_dim * seq_len * bytes_per_value
