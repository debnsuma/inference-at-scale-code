"""Store keys and values in fewer bits for the trip between GPUs.

Each row of d values (one head of one token) is divided by its own largest value and rounded
to whole steps: 127 steps either side of zero for 8 bits, 7 for 4 bits. The receiver
multiplies back. What comes out is close to what went in, and never exactly the same.
"""

import torch


def shrink(x, bits):
    """x: (..., d) floats. Returns the small integers and one scale per row."""
    levels = 2 ** (bits - 1) - 1  # 127 for 8 bits, 7 for 4 bits
    # One step per row: the row's largest value, cut into `levels` steps. (..., 1)
    scale = x.abs().amax(-1, keepdim=True).float().clamp_min(1e-8) / levels
    q = (x.float() / scale).round().to(torch.int8)  # (..., d), whole steps
    if bits == 4:  # two 4-bit values share one byte
        q = (q + 8).to(torch.uint8)
        q = q[..., 0::2] * 16 + q[..., 1::2]  # (..., d / 2)
    return q, scale.to(x.dtype)


def restore(q, scale, bits, dtype):
    """The receiver's side: integers back to floats of the model's type."""
    if bits == 4:  # two values out of each byte: (..., d / 2) back to (..., d)
        q = torch.stack((q // 16, q % 16), dim=-1).flatten(-2).to(torch.int8) - 8
    return q.to(dtype) * scale
