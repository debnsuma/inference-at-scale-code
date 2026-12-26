"""Attention over a cache that is stored in scattered pages, one page at a time.

A paged cache keeps a sequence's keys and values in fixed-size pages spread around a shared
pool. The running maximum and running sum let a query walk those pages where they lie,
with no need to copy them into one long tensor first.
"""

import json
from pathlib import Path

import torch

PAGE, d = 16, 64  # tokens per page, head width
POOL_PAGES = 64
S = 200  # tokens in this sequence: 12 full pages and one holding 8

torch.manual_seed(0)
pool_K = torch.randn(POOL_PAGES, PAGE, d, dtype=torch.float64)  # the shared pool
pool_V = torch.randn(POOL_PAGES, PAGE, d, dtype=torch.float64)
table = torch.randperm(POOL_PAGES)[:(S + PAGE - 1) // PAGE].tolist()  # this sequence's pages
q = torch.randn(d, dtype=torch.float64)  # the query of the newest token
print("pages of this sequence, in order:", table)


def attend_gathered(q):
    K = pool_K[table]  # (pages, PAGE, d): copies every page of the sequence
    V = pool_V[table]
    copied = K.numel() + V.numel()
    K, V = K.reshape(-1, d)[:S], V.reshape(-1, d)[:S]  # (S, d): one long tensor each
    weights = torch.softmax(K @ q / d**0.5, dim=0)  # (S,)
    return weights @ V, copied


def attend_paged(q):
    m = torch.tensor(float("-inf"), dtype=torch.float64)  # running maximum
    total = torch.tensor(0.0, dtype=torch.float64)  # running sum
    acc = torch.zeros(d, dtype=torch.float64)  # running blend of values
    for n, page in enumerate(table):
        used = min(PAGE, S - n * PAGE)  # the last page is only partly filled
        k = pool_K[page, :used]  # (used, d): a view, nothing is copied
        v = pool_V[page, :used]
        scores = k @ q / d**0.5  # (used,)
        m_new = torch.maximum(m, scores.max())
        shrink = torch.exp(m - m_new)
        p = torch.exp(scores - m_new)
        total = total * shrink + p.sum()
        acc = acc * shrink + p @ v
        m = m_new
    return acc / total


gathered, copied = attend_gathered(q)
paged = attend_paged(q)
gap = (gathered - paged).abs().max().item()
print("gather first: copies", copied * 8, "bytes, then attends")
print("page by page: copies 0 bytes")
print("largest difference between the two outputs:", gap)
assert gap < 1e-12

result = {"page": PAGE, "d": d, "S": S, "pages": len(table), "table": table,
          "copied_bytes": copied * 8, "gap": gap}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
