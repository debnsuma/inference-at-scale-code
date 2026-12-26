"""A small decoder-only transformer that keeps its KV cache in a block pool.

The model never holds a cache tensor. Each layer hands its new keys and values to the store
(`kv.write`) and asks the store for everything the sequence has so far (`kv.read`).

Weights are random and computed in 64-bit, so that a sequence that was interrupted and brought
back can be compared token for token with one that was not, without rounding noise deciding
a near tie.

Shapes: B batch, T new tokens this pass, S tokens so far, D width, H heads, d = D / H, V vocabulary.
"""

import torch
import torch.nn.functional as F
from swap_pool import BlockPool
from torch import nn


class Attention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.W_q = nn.Linear(width, width, bias=False)
        self.W_k = nn.Linear(width, width, bias=False)
        self.W_v = nn.Linear(width, width, bias=False)
        self.W_o = nn.Linear(width, width, bias=False)

    def split(self, x):
        B, T, D = x.shape
        return x.view(B, T, self.heads, D // self.heads).transpose(1, 2)  # (B, H, T, d)

    def forward(self, x, kv, layer):
        q, k, v = self.split(self.W_q(x)), self.split(self.W_k(x)), self.split(self.W_v(x))
        kv.write(layer, k, v)  # store the new rows in the pool
        K, V = kv.read(layer)  # (B, H, S, d): all rows so far, gathered through the block table
        scores = q @ K.transpose(-2, -1) / K.shape[-1] ** 0.5  # (B, H, T, S)
        # A token at position p may read rows 0..p: not later tokens, not unwritten rows.
        rows = torch.arange(K.shape[2], device=x.device)
        hidden = rows[None, None, :] > kv.where[:, :, None]  # (B, T, S)
        weights = F.softmax(scores.masked_fill(hidden[:, None], float("-inf")), dim=-1)
        B, T = x.shape[:2]
        return self.W_o((weights @ V).transpose(1, 2).reshape(B, T, -1))  # (B, T, D)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attn = Attention(width, heads)
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def forward(self, x, kv, layer):
        x = x + self.attn(self.norm1(x), kv, layer)
        return x + self.mlp(self.norm2(x))


class PoolGPT(nn.Module):
    def __init__(self, width=64, heads=4, layers=2, vocab=256, max_len=1024):
        super().__init__()
        self.width, self.heads, self.layers, self.vocab = width, heads, layers, vocab
        self.tok = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(max_len, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.double()

    def forward(self, ids, kv):
        """ids: (B, T) new token ids. kv: a PagedKV over the sequences of this batch."""
        x = self.tok(ids) + self.pos(kv.where)  # (B, T, D)
        for layer, block in enumerate(self.blocks):
            x = block(x, kv, layer)
        return self.head(self.norm(x))  # (B, T, V)

    def new_pool(self, num_blocks, block_size):
        """A block pool with the right shape for this model, on the model's device."""
        return BlockPool(num_blocks, block_size, self.layers, self.heads,
                         self.width // self.heads, self.head.weight.device)
