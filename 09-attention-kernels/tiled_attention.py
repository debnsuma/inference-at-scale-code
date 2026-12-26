"""Attention two ways: the plain way that writes the whole S * S table of scores, and the
tiled way that only ever holds one small tile of it.

Shapes: Q, K and V are (..., S, d). Any leading dimensions (batch, heads) are carried along.
"""

import torch


def plain_attention(Q, K, V):
    S, d = Q.shape[-2:]
    scores = Q @ K.transpose(-1, -2) / d**0.5  # (S, S), written to memory
    future = torch.ones(S, S, dtype=torch.bool, device=Q.device).triu(1)
    scores = scores.masked_fill(future, float("-inf"))  # a token may not look ahead
    weights = torch.softmax(scores, dim=-1)  # (S, S), written to memory again
    return weights @ V  # (S, d)


def tiled_attention(Q, K, V, tile):
    S, d = Q.shape[-2:]
    pos = torch.arange(S, device=Q.device)  # the position of every token
    out = torch.empty_like(Q)
    for i in range(0, S, tile):
        # One tile of queries, and three running values for each of its rows.
        q = Q[..., i:i + tile, :]  # (T, d)
        T = q.shape[-2]
        m = torch.full_like(q[..., :1], float("-inf"))  # largest score so far
        total = torch.zeros_like(m)  # sum of exp(score - m)
        acc = torch.zeros_like(q)  # weighted sum of values, (T, d)
        # Tiles of keys and values. From i + T on they are all in the future.
        for j in range(0, i + T, tile):
            k = K[..., j:j + tile, :]
            v = V[..., j:j + tile, :]
            # (T, T): all the scores that exist at this moment.
            scores = q @ k.transpose(-1, -2) / d**0.5
            ahead = pos[None, j:j + tile] > pos[i:i + T, None]
            scores = scores.masked_fill(ahead, float("-inf"))

            m_new = torch.maximum(m, scores.amax(-1, keepdim=True))
            shrink = torch.exp(m - m_new)  # old sums, at the new maximum
            p = torch.exp(scores - m_new)
            total = total * shrink + p.sum(-1, keepdim=True)
            acc = acc * shrink + p @ v
            m = m_new
        out[..., i:i + T, :] = acc / total  # divide once, at the end
    return out


def plain_traffic(S, d):
    """Numbers that cross between slow and fast memory in plain attention."""
    scores = 2 * S * d + S * S  # read Q and K, write the scores
    softmax = S * S + S * S  # read the scores, write the weights
    blend = S * S + S * d + S * d  # read the weights and V, write the output
    return scores + softmax + blend


def tile_that_fits(d, fast):
    """Largest T whose tile fits in `fast` numbers: q, k, v, acc (T * d each), the
    T * T scores, and the running maximum and sum."""
    T = 1
    while 4 * (T + 1) * d + (T + 1) * (T + 1) + 2 * (T + 1) <= fast:
        T += 1
    return T


def tiled_traffic(S, d, T):
    """The same count for tiled attention, by walking the same two loops."""
    moved = 0
    for i in range(0, S, T):
        rows = min(T, S - i)
        moved += rows * d  # read a tile of Q
        for j in range(0, S, T):
            cols = min(T, S - j)
            moved += 2 * cols * d  # read a tile of K and a tile of V
        moved += rows * d  # write a tile of the output
    return moved
