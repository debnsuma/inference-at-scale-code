"""A small decoder-only transformer whose attention does not care where the cache lives.

The model never touches a cache tensor directly. It hands each layer's new keys and values to a
store (`kv.write`) and asks the store for everything the sequence has so far (`kv.read`). The
store can be one growing tensor per layer (ContiguousKV) or a pool of blocks reached through
block tables (PagedKV). The arithmetic is the same either way.

Weights are random and computed in 64-bit, so that two runs of the same sequence can be compared
token for token without rounding noise deciding a near tie.

Shapes: B batch, T new tokens this pass, S tokens so far, D width, H heads, d = D / H, V vocabulary.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from block_pool import BlockPool, BlockTable, ContiguousKV, PagedKV
from torch import nn


@dataclass
class Config:
    vocab: int = 256
    width: int = 64  # D
    heads: int = 4  # H
    layers: int = 2  # L
    max_len: int = 1024


class Attention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads = cfg.heads
        self.W_q = nn.Linear(cfg.width, cfg.width, bias=False)
        self.W_k = nn.Linear(cfg.width, cfg.width, bias=False)
        self.W_v = nn.Linear(cfg.width, cfg.width, bias=False)
        self.W_o = nn.Linear(cfg.width, cfg.width, bias=False)

    def split(self, x):
        """(B, T, D) -> (B, H, T, d)"""
        B, T, D = x.shape
        return x.view(B, T, self.heads, D // self.heads).transpose(1, 2)

    def forward(self, x, kv, layer, where):
        """x: the T new positions of every sequence, (B, T, D). where: their positions, (B, T)."""
        q = self.split(self.W_q(x))  # (B, H, T, d)
        k = self.split(self.W_k(x))  # (B, H, T, d)
        v = self.split(self.W_v(x))  # (B, H, T, d)

        kv.write(layer, k, v)  # store the new rows, wherever this store keeps them
        K, V = kv.read(layer)  # (B, H, S, d): all rows so far, in logical order

        scores = q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5  # (B, H, T, S)
        # A token at position p may read rows 0..p. Everything after p is hidden:
        # later tokens, and rows of the gathered blocks this sequence has not written.
        rows = torch.arange(K.shape[2], device=x.device)
        hidden = rows[None, None, :] > where[:, :, None]  # (B, T, S)
        scores = scores.masked_fill(hidden[:, None], float("-inf"))
        weights = F.softmax(scores, dim=-1)  # (B, H, T, S)
        out = weights @ V  # (B, H, T, d)

        B, T = x.shape[:2]
        return self.W_o(out.transpose(1, 2).reshape(B, T, -1))  # (B, T, D)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.width)
        self.attn = Attention(cfg)
        self.norm2 = nn.LayerNorm(cfg.width)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.width, 4 * cfg.width), nn.GELU(), nn.Linear(4 * cfg.width, cfg.width)
        )

    def forward(self, x, kv, layer, where):
        x = x + self.attn(self.norm1(x), kv, layer, where)
        return x + self.mlp(self.norm2(x))


class PagedGPT(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        self.tok = nn.Embedding(cfg.vocab, cfg.width)
        self.pos = nn.Embedding(cfg.max_len, cfg.width)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.width)
        self.head = nn.Linear(cfg.width, cfg.vocab, bias=False)
        self.double()

    def forward(self, ids, kv):
        """ids: (B, T) new token ids. kv: the store that holds every earlier token's K and V."""
        T = ids.shape[1]
        start = kv.starts().to(ids.device)  # tokens each sequence already has in the cache
        where = start[:, None] + torch.arange(T, device=ids.device)  # (B, T) positions
        x = self.tok(ids) + self.pos(where)  # (B, T, D)
        for layer, block in enumerate(self.blocks):
            x = block(x, kv, layer, where)
        return self.head(self.norm(x))  # (B, T, V)

    def new_pool(self, num_blocks, block_size):
        """A block pool with the right shape for this model, on the model's device."""
        cfg, device = self.cfg, self.head.weight.device
        return BlockPool(num_blocks, block_size, cfg.layers, cfg.heads, cfg.width // cfg.heads,
                         device)


@torch.no_grad()
def generate_contiguous(model, prompt, steps):
    """One sequence, cache held as one growing tensor per layer. prompt: (1, P)."""
    kv = ContiguousKV()
    logits = model(prompt, kv)[:, -1]  # prefill
    tokens, rows = [], []
    for _ in range(steps):
        rows.append(logits)
        nxt = logits.argmax(-1, keepdim=True)  # (1, 1)
        tokens.append(nxt.item())
        logits = model(nxt, kv)[:, -1]  # decode
    return tokens, torch.cat(rows)


@torch.no_grad()
def generate_paged(model, pool, prompts, steps):
    """Several sequences of different lengths decoded together, all from one block pool.

    prompts[i] is (1, P_i) and steps[i] the number of tokens to generate for it. Returns the
    tokens and logits of every sequence, and the block tables for inspection.
    """
    tables = [BlockTable(pool) for _ in prompts]
    last, tokens, rows = [], [[] for _ in prompts], [[] for _ in prompts]
    for table, prompt in zip(tables, prompts, strict=True):  # prefill, one sequence at a time
        table.append(prompt.shape[1])
        last.append(model(prompt, PagedKV(pool, [table], prompt.shape[1]))[:, -1])
    for step in range(max(steps)):
        live = [i for i, n in enumerate(steps) if step < n]
        for i in live:
            rows[i].append(last[i])
            tokens[i].append(last[i].argmax(-1).item())
        feed = [i for i in live if step + 1 < steps[i]]  # sequences that need another token
        if not feed:
            break
        for i in feed:
            tables[i].append(1)  # a new block only if the last one is full
        ids = torch.tensor([[tokens[i][-1]] for i in feed], device=prompts[0].device)  # (B, 1)
        logits = model(ids, PagedKV(pool, [tables[i] for i in feed], 1))[:, -1]  # (B, V)
        for row, i in enumerate(feed):
            last[i] = logits[row:row + 1]
    return tokens, [torch.cat(r) for r in rows], tables
