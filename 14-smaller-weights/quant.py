"""Store weights in fewer bits, written from scratch.

    write:  step = the range to cover / the number of levels
            q    = round(w / step) + zero          a small integer, kept in `bits` bits
    read:   w'   = (q - zero) * step

The choices are who shares a step (the whole matrix, each output row, or each short piece
of a row), whether the levels are centred on zero (symmetric) or stretched from the
smallest value to the largest (asymmetric), and how much of the range to cover (clip).
"""

import torch
import torch.nn.functional as F
from torch import nn


def quantise(w, bits, per_channel=True, symmetric=True, clip=1.0):
    """w: (out, in) floats -> integers q (out, in), and the step and zero point to read them.

    per_channel: one step for each output row ("channel"); otherwise one for the matrix.
    clip: cover only this fraction of the range. A number, or one value per row (out, 1).
    """
    w = w.float()
    # each row, or the whole matrix
    dims = 1 if per_channel else (0, 1)
    if symmetric:
        top = 2 ** (bits - 1) - 1  # 127 or 7
        # largest weight: (out, 1) or (1, 1)
        peak = w.abs().amax(dims, True)
        step = peak * clip / top
        step = step.clamp_min(1e-12)
        zero = torch.zeros_like(step)
        q = torch.round(w / step)
        q = q.clamp(-top, top)  # -top .. top
    else:
        top = 2**bits - 1  # 255 or 15
        low = w.amin(dims, True) * clip
        high = w.amax(dims, True) * clip
        step = (high - low) / top
        step = step.clamp_min(1e-12)
        # the integer that stands for 0.0
        zero = torch.round(-low / step)
        q = torch.round(w / step) + zero
        q = q.clamp(0, top)  # 0 .. top
    return q, step, zero


def dequantise(q, step, zero):
    return (q - zero) * step


def roundtrip(w, bits, per_channel=True, symmetric=True, clip=1.0, group=0):
    """What w looks like after being written in `bits` bits and read back.

    group: cut every row into pieces of this many weights and give each piece its own step.
    """
    if group:
        pieces = w.reshape(-1, group)  # (out * in / group, group): each piece is a short row
        return roundtrip(pieces, bits, True, symmetric, clip).reshape(w.shape)
    return dequantise(*quantise(w, bits, per_channel, symmetric, clip)).to(w.dtype)


def fp8_round(w):
    """Round to the nearest 8-bit float: 1 sign bit, 4 exponent bits, 3 fraction bits.

    Between one power of two and the next there are always 8 values, so the gap between
    neighbours grows with the size of the number. The largest value is 448.
    """
    w = w.float()
    _, exponent = torch.frexp(w)  # w = m * 2**exponent with 0.5 <= |m| < 1
    exponent = exponent.clamp(min=-5)  # below 2**-6 the gap stops shrinking
    gap = 2.0 ** (exponent - 4).float()  # 8 values between 2**(e-1) and 2**e
    return (torch.round(w / gap) * gap).clamp(-448, 448)


def pack4(q):
    """Two 4-bit integers per byte: (out, in) in [-7, 7] -> (out, in / 2) uint8."""
    u = (q + 8).to(torch.uint8)  # 1 .. 15, fits in four bits
    return u[:, 0::2] * 16 + u[:, 1::2]


def unpack4(p):
    pair = torch.stack([p >> 4, p & 15], dim=-1)  # (out, in / 2, 2)
    return pair.flatten(1).to(torch.int8) - 8  # (out, in)


class QuantLinear(nn.Module):
    """A linear layer that keeps its weight as small integers and one step per row.

    The integers are turned back into floats inside every call and thrown away after it,
    so the memory the layer holds between calls is the integers and the steps. The
    matrices of this model's blocks have no bias, so none is kept.
    """

    def __init__(self, linear, bits):
        super().__init__()
        q, step, _ = quantise(linear.weight.data, bits)  # per row, symmetric
        q = q.to(torch.int8)
        self.bits = bits
        # one byte per weight, or half a byte when two are packed into one
        self.register_buffer("q", pack4(q) if bits == 4 else q)
        self.register_buffer("step", step.to(linear.weight.dtype))  # (out, 1)

    def weight(self):
        q = unpack4(self.q) if self.bits == 4 else self.q
        # (out, in) floats, for this call only
        return q.to(self.step.dtype) * self.step

    def forward(self, x):
        return F.linear(x, self.weight())


def block_linears(model):
    """The weight matrices inside the transformer blocks: (name, layer) pairs."""
    return [(name, m) for name, m in model.named_modules()
            if isinstance(m, nn.Linear) and ".layers." in name]


def swap_linears(model, bits):
    """Replace every weight matrix of the blocks with its integer form."""
    for name, linear in block_linears(model):
        parent = model.get_submodule(name.rsplit(".", 1)[0])
        setattr(parent, name.rsplit(".", 1)[1], QuantLinear(linear, bits))
