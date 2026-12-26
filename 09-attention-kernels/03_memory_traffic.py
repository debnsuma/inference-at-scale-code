"""Count the bytes that travel between the big slow memory and the small fast one.

Plain attention sends the S * S table out and back three times. Tiled attention only reads
Q, K and V and writes the output, but it reads K and V once for every tile of queries.
"""

import json
from pathlib import Path

from tiled_attention import plain_traffic, tile_that_fits, tiled_traffic

S, d = 8192, 128
BYTES = 2  # 16-bit values
KB, MB = 1024, 2**20

plain = plain_traffic(S, d) * BYTES
print("S =", S, " d =", d)
print("plain attention moves", round(plain / MB), "MB for one head")

rows = []
for fast_kb in [16, 64, 256, 1024, 4096]:
    T = tile_that_fits(d, fast_kb * KB // BYTES)
    tiled = tiled_traffic(S, d, T) * BYTES
    formula = (2 * S * S * d / T + 2 * S * d) * BYTES  # the same count as one expression
    print("fast memory", fast_kb, "KB: tiles of", T, "rows, tiled moves", round(tiled / MB),
          "MB, plain / tiled =", round(plain / tiled, 2))
    rows.append({"fast_kb": fast_kb, "tile": T, "tiled_bytes": tiled, "formula_bytes": formula,
                 "ratio": plain / tiled})

result = {"S": S, "d": d, "bytes_per_value": BYTES, "plain_bytes": plain, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
