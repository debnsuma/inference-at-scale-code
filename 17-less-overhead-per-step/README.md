# 17. Less overhead per step

A decode step for one sequence is well over a thousand small programs (kernels) launched
on the GPU one after another, and each launch has a fixed price. This folder removes that
price in three ways: fusing operations into fewer kernels, compiling the step with
`torch.compile`, and recording the step once as a CUDA graph and replaying it.

All three need a step whose shapes never change, so the folder has its own decode step
for Qwen3 with a KV cache of fixed slots. Read `static_step.py` first.

## Files

| File | What it shows |
|---|---|
| `static_step.py` | One decode step written out in full, with a cache that is allocated once and written in place |
| `launches.py` | Two small tools: count the kernels of a call, and check that the compiler works |
| `01_fusion.py` | A normalisation and attention, each as separate kernels and fused |
| `02_static_step.py` | Our step picks the same tokens as the library's, on shapes that stay put |
| `03_compile.py` | `torch.compile` and its modes: time of the first call, time per step, kernels |
| `04_cuda_graph.py` | Record the step, replay it with one call, get the same tokens |
| `05_batch_sweep.py` | Plain, compiled, recorded and both, for batches of 1 to 64 |
| `06_shape_change.py` | What a compiled step and a recording do when a shape changes |
| `07_cache_layout.py` | A trap: one stacked cache tensor makes the compiled step copy it |

Everything needs a GPU. The scripts that use `torch.compile` also need a C compiler and
the header files of the Python they run under. A Python that `uv` installs itself ships
with them, and this repository asks for one (`python-preference` in `pyproject.toml`).
Under a system Python the headers are a separate package (`python3-dev` on Ubuntu). The
scripts say so in one sentence if the compiler does not work.

## Run

```bash
uv run python 17-less-overhead-per-step/04_cuda_graph.py
bash 17-less-overhead-per-step/run.sh        # all seven, keeping the output in results/
```

## What you should see

On a DGX Spark, where the GPU is busy for the whole step and the gain is small:

```
norm_eager | 8 kernels | 40 microseconds
norm_compiled | 1 kernels | 9 microseconds

library step: 1617 kernels, 25.0 ms, of which Python was busy for 8.1 ms
static step: 1694 kernels, 25.8 ms, of which Python was busy for 10.1 ms

torch.compile(decode_step, mode="default")
  first three calls: [12.46, 0.02, 0.02] seconds
  after that: 23.3 ms per token, speedup 1.1

replaying the recording: 22.9 ms per token, and Python was busy for 0.11 ms of it
same tokens: True
scores identical bit for bit on 32 of 32 steps
```

On a server with a slower processor the GPU waits for Python between kernels, and the
same scripts report a step several times faster. The book shows both.

The full explanation is in the book, chapter 17.
