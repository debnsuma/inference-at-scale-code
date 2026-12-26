"""Split the layers in sequence: the first layers on one GPU, the next on another.

The loop is the one in model.py with one line added: when the next layer lives on another
GPU, the activation is copied there. That copy is all that crosses the link.
"""

import json
import time
from pathlib import Path

import torch
from model import MODEL, attention, load_weights, mlp, rms_norm, rotation

CONTEXT, STEPS = 256, 32
gpus = torch.cuda.device_count()
if gpus < 2:
    print("This script needs at least 2 GPUs; this machine has", gpus)
    raise SystemExit(0)

cpu_layers, cpu_shared = load_weights("cpu")
L = len(cpu_layers)


@torch.no_grad()
def forward(ids, layers, shared, kv, pos):
    x = shared["embed"][ids]  # (B, T, D), on the first GPU
    rot = rotation(pos.to(x.device), layers[0], x.dtype)
    for i, w in enumerate(layers):
        device = w["Wq"].device
        x = x.to(device)  # a hop, when this layer lives on another GPU
        rot = rot[0].to(device), rot[1].to(device)
        h = rms_norm(x, w["norm1"])
        a, kv[i] = attention(h, w, kv[i], rot)
        x = x + a
        h = rms_norm(x, w["norm2"])
        m = mlp(h, w)
        x = x + m
    x = x.to(shared["embed"].device)  # the last hop: back to the first GPU
    x = rms_norm(x[:, -1], shared["norm"])
    return x @ shared["embed"].T  # (B, V)


def step_time(layers, shared, B):
    prompt = torch.randint(0, 150_000, (B, CONTEXT), device="cuda:0")
    caches = [None] * L
    logits = forward(prompt, layers, shared, caches, torch.arange(CONTEXT))
    times = []
    for step in range(STEPS):
        next_id = logits.argmax(-1, keepdim=True)
        for g in range(gpus):
            torch.cuda.synchronize(g)
        start = time.perf_counter()
        logits = forward(next_id, layers, shared, caches, torch.tensor([CONTEXT + step]))
        for g in range(gpus):
            torch.cuda.synchronize(g)
        times.append((time.perf_counter() - start) * 1000)
    return sorted(times)[STEPS // 2]


def copy_ms(nbytes, repeats=9):
    """The middle time of several copies of nbytes from GPU 0 to GPU 1."""
    data = torch.empty(nbytes, dtype=torch.uint8, device="cuda:0")
    data.to("cuda:1")  # warm up
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        start = time.perf_counter()
        data.to("cuda:1")
        torch.cuda.synchronize(0)
        torch.cuda.synchronize(1)
        times.append((time.perf_counter() - start) * 1000)
    return sorted(times)[repeats // 2]


# The link itself: one token's vector, and then a large block, from GPU 0 to GPU 1.
small_ms, large_ms = copy_ms(4096), copy_ms(2**30)
print("copying 4096 bytes between two GPUs:", round(small_ms * 1000), "microseconds")
print("copying 1 GB between two GPUs:", round(large_ms, 1), "ms, so",
      round(1000 / large_ms), "GB/s")

shared = {k: v.cuda(0) for k, v in cpu_shared.items()}
rows = []
for stages in [1, 2, 4, 8]:
    if stages > gpus:
        break
    # layer i goes to GPU i * stages // L: equal runs of neighbouring layers
    layers = [{k: v.to(f"cuda:{i * stages // L}") for k, v in w.items()}
              for i, w in enumerate(cpu_layers)]
    step_time(layers, shared, 1)  # warm up
    ms1, ms64 = step_time(layers, shared, 1), step_time(layers, shared, 64)
    weights = [sum(t.numel() * 2 for w in layers for t in w.values() if t.device.index == g)
               for g in range(stages)]
    weights[0] += shared["embed"].numel() * 2
    hop_bytes = shared["embed"].shape[1] * 2  # one vector of D numbers, 2 bytes each
    print(stages, "stages:", round(ms1, 1), "ms at batch 1,", round(ms64, 1), "ms at batch 64,",
          round(max(weights) / 2**30, 2), "GB on the fullest GPU")
    rows.append({"stages": stages, "step_ms_b1": ms1, "step_ms_b64": ms64,
                 "max_weights_bytes": max(weights), "hops": stages if stages > 1 else 0,
                 "hop_bytes": hop_bytes})
    del layers
    torch.cuda.empty_cache()

Path(__file__).with_suffix(".json").write_text(
    json.dumps({"model": MODEL, "context": CONTEXT, "layers": L, "rows": rows,
                "copy_small_ms": small_ms, "copy_gb_ms": large_ms}, indent=2))
