"""A very small transformer with a KV cache, used by the tests and the first script.

It is the model of chapter 2 with two additions that this chapter needs: a token can be told
its true position (once rows have been dropped, the length of the cache no longer says where
the next token is), and a full pass can be given a table of which token may look at which.

The cache has the same shape as the real model's: cache.layers[i].keys and .values, each
(B, H, S, d). Weights are random; this file is about mechanics.
"""

from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.W_q, self.W_k, self.W_v, self.W_o = (nn.Linear(width, width, bias=False)
                                                  for _ in range(4))
        self.mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(),
                                 nn.Linear(4 * width, width))

    def split(self, x):  # (B, T, D) -> (B, H, T, d)
        B, T, D = x.shape
        return x.view(B, T, self.heads, D // self.heads).transpose(1, 2)

    def forward(self, x, layer, allowed):
        h = self.norm1(x)
        q, k, v = self.split(self.W_q(h)), self.split(self.W_k(h)), self.split(self.W_v(h))
        if layer.keys is not None:  # the new rows go under whatever rows are still stored
            k = torch.cat([layer.keys, k], dim=2)  # (B, H, S, d)
            v = torch.cat([layer.values, v], dim=2)
        layer.keys, layer.values = k, v
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5  # (B, H, T, S)
        weights = F.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
        out = (weights @ v).transpose(1, 2).reshape(x.shape)  # (B, T, D)
        x = x + self.W_o(out)
        return x + self.mlp(self.norm2(x)), weights


class TinyGPT(nn.Module):
    def __init__(self, vocab=256, width=64, heads=4, layers=3, max_len=256):
        super().__init__()
        self.tok, self.pos = nn.Embedding(vocab, width), nn.Embedding(max_len, width)
        self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(width), nn.Linear(width, vocab, bias=False)

    def new_cache(self):
        layers = [SimpleNamespace(keys=None, values=None) for _ in self.blocks]
        return SimpleNamespace(layers=layers)

    def forward(self, ids, cache=None, first=0, allowed=None):
        """ids: (B, T) new tokens, at positions first .. first + T - 1.

        allowed: (T, S) True where a new token may look at a stored row. Left out, every new
        token sees every row above it, which is ordinary causal attention.
        Returns the scores (B, T, V), the cache, and the attention weights of every layer.
        """
        T = ids.shape[1]
        cache = cache or self.new_cache()
        x = self.tok(ids) + self.pos(torch.arange(first, first + T))  # (B, T, D)
        attentions = []
        for block, layer in zip(self.blocks, cache.layers, strict=True):
            S = T + (0 if layer.keys is None else layer.keys.shape[2])
            see = torch.ones(T, S, dtype=torch.bool).tril(S - T) if allowed is None else allowed
            x, weights = block(x, layer, see)
            attentions.append(weights)
        return self.head(self.norm(x)), cache, attentions
