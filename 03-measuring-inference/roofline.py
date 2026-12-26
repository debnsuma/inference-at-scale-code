"""The two speed limits of a GPU, the roofline they draw, and what they predict.

    memory bandwidth: bytes per second the GPU can move through its memory
    compute rate:     arithmetic operations per second it can perform

The scripts of this chapter import these to measure a machine and to size a model.
"""

import time

import torch
from torch import nn


def fastest_ms(fn, repeats=6):
    """Fastest of a few runs, in ms: the limit of the machine, not of a noisy moment."""
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return min(times)


def memory_bandwidth():
    """Copy a block far larger than any cache: every byte is read once and written once,
    and no arithmetic is needed. Returns bytes per second."""
    block = torch.empty(2 * 1024**3, dtype=torch.uint8, device="cuda")
    target = torch.empty_like(block)
    ms = fastest_ms(lambda: target.copy_(block))
    return 2 * block.numel() / (ms / 1000)  # read plus write


def compute_rate(n=16384):
    """Multiply two large square matrices: 2 * n * n * n operations on only 3 * n * n
    numbers, so memory is not what holds this back. Returns operations per second."""
    a = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    b = torch.randn(n, n, dtype=torch.bfloat16, device="cuda")
    ms = fastest_ms(lambda: a @ b)
    return 2 * n**3 / (ms / 1000)


def roofline(intensity, bandwidth, compute):
    """Best possible operations per second at a given number of operations per byte."""
    return min(compute, intensity * bandwidth)


def flops_per_token(model):
    """Arithmetic to carry one token through a model: a multiply and an add per weight.
    The output layer shares its matrix with the embedding, so this counts it once."""
    return 2 * sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))


def weight_bytes(model):
    """Bytes of weights a pass has to read, however many tokens it carries."""
    unique = {id(p): p for p in model.parameters()}
    return sum(p.numel() * p.element_size() for p in unique.values())


def predict_step_ms(batch, bytes_moved, flops_token, bandwidth, compute, overhead_ms):
    """How long one decode step should take, from numbers measured separately.

    A kernel pays its fixed cost and then works on its data, so the overhead is added.
    While it works, bytes arrive and arithmetic is done at the same time, so of memory
    and compute only the slower one counts. That is the roofline again.
    """
    memory_ms = bytes_moved / bandwidth * 1000
    compute_ms = batch * flops_token / compute * 1000
    return overhead_ms + max(memory_ms, compute_ms), memory_ms, compute_ms
