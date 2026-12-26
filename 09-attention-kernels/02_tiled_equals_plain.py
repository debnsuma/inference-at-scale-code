"""Tiled attention gives the same answer as plain attention, with a fraction of the scores
in memory at any moment.
"""

import json
from pathlib import Path

import torch
from tiled_attention import plain_attention, tiled_attention

S, d = 512, 64

torch.manual_seed(0)
Q = torch.randn(S, d, dtype=torch.float64)
K = torch.randn(S, d, dtype=torch.float64)
V = torch.randn(S, d, dtype=torch.float64)

reference = plain_attention(Q, K, V)  # holds S * S scores
print("plain attention holds", S * S, "scores at once")

rows = []
for tile in [256, 64, 16, 7]:  # 7 does not divide 512: the last tile is short
    out = tiled_attention(Q, K, V, tile)
    gap = (out - reference).abs().max().item()
    print("tile of", tile, "holds", tile * tile, "scores at once, largest difference", gap)
    assert gap < 1e-12
    rows.append({"tile": tile, "scores_alive": tile * tile, "gap": gap})

# The same check in the 32-bit numbers a GPU would more likely use.
gap32 = (tiled_attention(Q.float(), K.float(), V.float(), 64)
         - plain_attention(Q.float(), K.float(), V.float())).abs().max().item()
print("in 32-bit floats, tile of 64: largest difference", gap32)

result = {"S": S, "d": d, "scores_plain": S * S, "rows": rows, "gap32": gap32}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
