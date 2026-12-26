# 12. One model on several GPUs

Four ways to place one model on several GPUs at serving time, each built by hand on the real
weights of `Qwen/Qwen3-1.7B`, with a measurement of what it buys and what it costs.

The question behind every script: for each token the model writes, what has to travel
from one GPU to another?

## Files

- `model.py`: the model as plain tensor functions (`attention`, `mlp`, the `forward` loop) and
  `take_shard`, which slices one layer for one GPU. The other scripts import it.
- `01_one_gpu.py`: the plain loop picks the same tokens as the library; baseline step times.
- `02_replicas.py`: a full copy per GPU. Nothing crosses a link. Needs 2 GPUs or more.
- `03_layer_split.py`: runs of layers on different GPUs, one small copy per hop. 2 GPUs or more.
- `04_tensor_parallel.py`: every matrix split, two all-reduces per layer. Run with `torchrun`.
- `moe.py`: one mixture-of-experts layer with random weights.
- `05_expert_placement.py`: where vectors travel when 64 experts sit on 8 GPUs. The counting
  runs anywhere, the timing needs 8 GPUs.

Start with `forward` in `model.py`. Then read `forward` in `03_layer_split.py` and
`forward_split` in `04_tensor_parallel.py` next to it: each is the same loop with one change.

## Run

```bash
uv run python 12-multi-gpu-serving/01_one_gpu.py
uv run torchrun --nproc_per_node=8 12-multi-gpu-serving/04_tensor_parallel.py
bash 12-multi-gpu-serving/run.sh            # everything, keeping the output in results/
```

A script that needs more GPUs than the machine has prints one sentence and stops.

## What you should see

On a server with 8 A100 GPUs joined by NVLink:

```
tokens equal to the library's: 32 of 32
batch 1 : 21.7 ms per step, 46 tokens/s
batch 1024 : 184.1 ms per step, 5561 tokens/s

8 replicas: 30.8 to 31.1 ms per step, 33075 tokens/s in total

copying 4096 bytes between two GPUs: 29 microseconds
copying 1 GB between two GPUs: 3.9 ms, so 257 GB/s

matrices split across 8 GPUs
batch 1 : 32.6 ms per step, 31 tokens/s
batch 1024 : 40.1 ms per step, 25565 tokens/s
batch 1 with the all-reduces switched off: 22.6 ms per step
56 all-reduces of one token's vector, nothing else: 2.32 ms
```

Splitting the matrices makes one conversation slower and a heavy batch several times faster.

The full explanation is in the book, chapter 12.
