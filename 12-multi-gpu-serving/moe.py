"""One mixture-of-experts layer, small enough to read in a minute.

In place of one large MLP the layer has many smaller ones, the experts. A router scores the
experts for each token and the token's vector visits only the best k of them. The weights
are random: the point is where vectors travel, not what the layer has learned.
"""

import torch
import torch.nn.functional as F


def make_layer(D, hidden, experts, seed=0):
    g = torch.Generator().manual_seed(seed)
    router = torch.randn(experts, D, generator=g) / D**0.5  # (E, D)
    weights = [{"Win": torch.randn(hidden, D, generator=g) / D**0.5,  # (F, D)
                "Wout": torch.randn(D, hidden, generator=g) / hidden**0.5}  # (D, F)
               for _ in range(experts)]
    return router, weights


def route(x, router, k):
    scores = x @ router.T  # (N, E): one score per token and expert
    top, chosen = scores.topk(k, dim=-1)  # (N, k)
    return chosen, top.softmax(-1)  # which experts, and how much each one counts


def moe_layer(x, router, experts, k):
    """x: (N, D), one row per token, on its home GPU. Each expert may live on any GPU."""
    chosen, weight = route(x, router, k)
    out = torch.zeros_like(x)
    for e, w in enumerate(experts):
        rows, slot = (chosen == e).nonzero(as_tuple=True)  # who picked expert e
        if len(rows) == 0:
            continue  # nobody picked it on this step: its GPU has nothing to do
        visitors = x[rows].to(w["Win"].device)  # (n, D), out to the expert's GPU
        y = F.silu(visitors @ w["Win"].T) @ w["Wout"].T  # (n, D)
        y = weight[rows, slot, None] * y.to(x.device)  # home again, times its share
        out.index_add_(0, rows, y)
    return out
