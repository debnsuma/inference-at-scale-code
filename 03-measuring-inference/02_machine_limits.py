"""Two speed limits of this machine, and a walk from one to the other.

A stack of weight matrices is multiplied by B rows at a time. The bytes of weights to
read stay the same while the arithmetic grows with B, so B is the number of operations
per byte moved: the arithmetic intensity.
"""

import json
import time
from pathlib import Path

import torch
from roofline import compute_rate, memory_bandwidth, roofline

K, D = 16, 8192  # 16 matrices of 8192 x 8192, in 16-bit numbers
ROWS = [1, 4, 16, 64, 256, 1024, 4096]

bandwidth = memory_bandwidth()  # bytes per second
compute = compute_rate()  # operations per second
print("memory bandwidth:", round(bandwidth / 1e9), "GB/s")
print("compute rate:", round(compute / 1e12, 1), "TFLOP/s")
print("the two limits meet at", round(compute / bandwidth), "operations per byte\n")

# K different matrices, so that nothing can be reused from one to the next.
weights = [torch.randn(D, D, dtype=torch.bfloat16, device="cuda") for _ in range(K)]
weight_bytes = K * D * D * 2


def one_pass(x):
    for w in weights:  # like the layers of a model: every weight is read once
        y = x @ w  # (B, D) @ (D, D) -> (B, D)
    return y


print(f"{K} matrices of {D} x {D}:", round(weight_bytes / 1e9, 1), "GB of weights, read once")
print("B rows in a pass = B operations per byte")
rows = []
for B in ROWS:
    x = torch.randn(B, D, dtype=torch.bfloat16, device="cuda")
    times = []
    for _ in range(6):
        torch.cuda.synchronize()
        start = time.perf_counter()
        one_pass(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    ms = min(times)
    flops = 2 * B * D * D * K
    intensity = flops / weight_bytes  # operations per byte of weights
    achieved = flops / (ms / 1000)
    roof = roofline(intensity, bandwidth, compute)
    limit = "memory" if intensity * bandwidth < compute else "compute"
    print(f"B = {B}: {round(ms, 2)} ms, achieved {round(achieved / 1e12, 2)} TFLOP/s,",
          f"roofline {round(roof / 1e12, 2)} TFLOP/s ({limit}-bound)")
    rows.append({"batch": B, "intensity": intensity, "ms": ms, "flops_per_s": achieved,
                 "roofline_flops_per_s": roof, "bytes_per_s": weight_bytes / (ms / 1000)})

print("\nFew rows: the time is set by reading the weights. Many rows: by the arithmetic.")
result = {"bandwidth_bytes_per_s": bandwidth, "compute_flops_per_s": compute,
          "weights_bytes": weight_bytes, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
