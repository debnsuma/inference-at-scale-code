"""Dropping rows from a KV cache: the few functions every script of this chapter shares.

A cache is cache.layers[i].keys and cache.layers[i].values, each of shape (B, H_kv, S, d):
one row per token that is still remembered. Forgetting a token means deleting its row from
both tensors, in every layer. A rule for forgetting is a ranking of the rows: when the cache
is full, the row with the lowest priority goes.
"""

import torch


def cache_bytes(cache):
    return sum(t.numel() * t.element_size() for layer in cache.layers
               for t in (layer.keys, layer.values))


def keep_rows(layer, keep):
    """Keep only the rows listed in keep, (B, n), of one layer's K and V."""
    K = layer.keys  # (B, H_kv, S, d)
    index = keep[:, None, :, None]  # (B, 1, n, 1)
    index = index.expand(-1, K.shape[1], -1, K.shape[3])  # (B, H_kv, n, d)
    layer.keys = K.gather(2, index)  # (B, H_kv, n, d): the other rows are gone
    layer.values = layer.values.gather(2, index)


def all_but_lowest(priority):
    """priority: (B, n), one number per stored row. Returns the n - 1 rows to keep, (B, n - 1)."""
    lowest = priority.argmin(dim=1, keepdim=True)  # (B, 1)
    B, n = priority.shape
    rows = torch.arange(n, device=priority.device).expand(B, n)
    return rows[rows != lowest].view(B, n - 1)


def priorities(rule, position, score, recent=None, first=4):
    """How much each stored row is worth keeping under one rule. The lowest is dropped.

    position: (n,) where each stored row sits in the text. score: (n,) the attention the
    row has received so far, added over heads and over every token that has looked at it.
    """
    p = position.float()  # by default older means less valuable: a sliding window
    if rule == "first tokens + window":
        p[position < first] = float("inf")  # never drop the opening tokens
    if rule == "heavy hitters + recent":
        p = score.float().clone()  # the rows that later tokens keep looking at
        p[-recent:] = float("inf")  # a new row has had no time to collect attention
    return p


def window_table(S, window, first=0):
    """(S, S) True where token i may look at token j, for a cache of `window` rows that
    always keeps the first `first` tokens. One full pass with this table gives what a
    sliding cache gives one step at a time."""
    i = torch.arange(S)[:, None]
    j = torch.arange(S)[None, :]
    return (j <= i) & ((j > i - (window - first)) | (j < first))
