"""Two small tools for the scripts of this chapter."""

import torch
from torch.profiler import ProfilerActivity, profile


def count_kernels(fn):
    """How many separate programs (kernels) one call of fn launches on the GPU."""
    fn()  # once outside the profiler, so one-time setup is not counted
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    return sum("CUDA" in str(e.device_type) and not e.name.startswith("Mem")
               for e in prof.events())


def compiler_works():
    """torch.compile writes new GPU kernels and builds a small C helper the first time it
    is used. That needs a C compiler and the Python development headers on the machine."""
    try:
        torch.compile(lambda x: x * 2 + 1)(torch.ones(4, device="cuda"))
        return True
    except Exception as error:
        print("torch.compile does not work on this machine:", type(error).__name__)
        print("It needs a C compiler and the header files of this Python. `uv sync` in this")
        print("repository installs a Python that has them; a system Python needs python3-dev.")
        return False
