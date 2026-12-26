"""Store a KV cache in 8 or 4 bits per value instead of 16, written from scratch.

Every key or value vector of d numbers is stored as d small integers and one step:

    write:  step = largest magnitude in the vector / q_max      (kept as a 16-bit float)
            q    = round(x / step)                              (kept in `bits` bits)
    read:   x'   = q * step

q_max is the largest integer the bit width can hold with a sign: 127 for 8 bits, 7 for 4.
With a rotation, the vector is multiplied by a fixed random orthogonal matrix before it is
quantised, and by the transpose of that matrix after it is read back.
"""

import torch


def q_max(bits):
    return 2 ** (bits - 1) - 1


def quantise(x, bits):
    """x: (..., d) floats -> integers (..., d) in [-q_max, q_max] and one step per vector."""
    top = q_max(bits)
    peak = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)  # (..., 1): the largest entry
    step = (peak / top).to(torch.float16)  # round the step first, so reading uses the same one
    q = torch.round(x / step.float()).clamp(-top, top).to(torch.int8)
    return q, step


def dequantise(q, step):
    return q.float() * step.float()


def pack4(q):
    """Two 4-bit integers per byte: (..., d) int8 in [-7, 7] -> (..., d / 2) uint8."""
    u = (q + 8).to(torch.uint8)  # 1..15, fits in four bits
    return u[..., 0::2] * 16 + u[..., 1::2]


def unpack4(p):
    high, low = p // 16, p % 16
    return torch.stack([high, low], dim=-1).flatten(-2).to(torch.int8) - 8


def random_rotation(d, seed=0):
    """A (d, d) orthogonal matrix drawn at random: R @ R.T is the identity.

    Multiplying by it turns a vector without changing its length or its dot product with
    any other vector turned the same way. It is made once and never stored per token.
    """
    g = torch.Generator().manual_seed(seed)
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r))).float()  # fix the signs: a uniform draw


class QuantisedTensor:
    """One growing (B, H_kv, S, d) tensor, held in `bits` bits per value.

    bits = 16 keeps the floats as they arrive, which is what a model does by itself.
    """

    def __init__(self, bits, rotation=None):
        self.bits, self.R = bits, rotation
        self.q = None  # the stored numbers, packed two to a byte when bits == 4
        self.step = None  # (B, H_kv, S, 1) float16, one per vector

    def write(self, rows):
        """Quantise new rows (B, H_kv, T, d) and add them under the stored ones."""
        x = rows.float()
        if self.R is not None:
            x = x @ self.R  # turn every vector the same way
        if self.bits == 16:
            q, step = x.to(rows.dtype), None
        else:
            q, step = quantise(x, self.bits)
            q = pack4(q) if self.bits == 4 else q
            step = step if self.step is None else torch.cat([self.step, step], dim=2)
        self.q = q if self.q is None else torch.cat([self.q, q], dim=2)
        self.step = step

    def read(self, dtype):
        """Every stored row, back as floats (B, H_kv, S, d)."""
        if self.bits == 16:
            x = self.q.float()
        else:
            x = dequantise(unpack4(self.q) if self.bits == 4 else self.q, self.step)
        if self.R is not None:
            x = x @ self.R.T  # turn back
        return x.to(dtype)

    def nbytes(self):
        kept = [self.q] if self.step is None else [self.q, self.step]
        return sum(t.nelement() * t.element_size() for t in kept)


class QuantisedCache:
    """A KV cache for every layer of a model: quantise on write, dequantise on read.

    Keys and values may use different bit widths, because they are not equally fragile.
    """

    def __init__(self, layers, key_bits, value_bits, rotation=None):
        self.K = [QuantisedTensor(key_bits, rotation) for _ in range(layers)]
        self.V = [QuantisedTensor(value_bits, rotation) for _ in range(layers)]

    def write(self, pairs):
        """pairs: the new K and V rows of every layer, each (B, H_kv, T, d)."""
        for K, V, (k, v) in zip(self.K, self.V, pairs, strict=True):
            K.write(k)
            V.write(v)

    def read(self, dtype):
        return [(K.read(dtype), V.read(dtype)) for K, V in zip(self.K, self.V, strict=True)]

    def nbytes(self):
        return sum(t.nbytes() for t in self.K + self.V)
