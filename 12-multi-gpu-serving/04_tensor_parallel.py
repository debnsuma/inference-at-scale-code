"""Split every layer's matrices across the GPUs. One process per GPU, started by torchrun.

Each GPU holds a share of the attention heads and a share of the MLP's hidden units, and
computes a part of each layer's output. The parts must be added before the next layer can
start, so every layer ends in two all-reduces. That is the price, and this script times it.
"""

import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist
from model import MODEL, attention, forward, load_weights, mlp, rms_norm, rotation, take_shard
from transformers import AutoTokenizer

TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, STEPS, LONG = 256, 32, 8192

rank, n = int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"])  # torchrun sets these
if n > torch.cuda.device_count():
    if rank == 0:
        print("This run needs", n, "GPUs; this machine has", torch.cuda.device_count())
    raise SystemExit(0)

device = f"cuda:{rank}"
dist.init_process_group("nccl", device_id=torch.device(device))
whole, shared = load_weights("cpu")
layers = [{k: v.to(device) for k, v in take_shard(w, rank, n).items()} for w in whole]
shared = {k: v.to(device) for k, v in shared.items()}  # the embedding is copied to every GPU
L, D = len(layers), shared["embed"].shape[1]
ids = AutoTokenizer.from_pretrained(MODEL)(TEXT * 800, return_tensors="pt").input_ids.to(device)


@torch.no_grad()
def forward_split(ids, kv, pos):
    x = shared["embed"][ids]  # (B, T, D)
    rot = rotation(pos, layers[0], x.dtype)
    for i, w in enumerate(layers):
        h = rms_norm(x, w["norm1"])
        # only my heads: a part of the answer
        a, kv[i] = attention(h, w, kv[i], rot)
        dist.all_reduce(a)  # sum over the GPUs
        x = x + a
        h = rms_norm(x, w["norm2"])
        m = mlp(h, w)  # my hidden units
        dist.all_reduce(m)
        x = x + m
    x = rms_norm(x[:, -1], shared["norm"])
    logits = x @ shared["embed"].T  # (B, V)
    next_id = logits.argmax(-1, keepdim=True)
    # GPU 0 decides, the others follow
    dist.broadcast(next_id, src=0)
    return logits, next_id


def clock():
    torch.cuda.synchronize(device)
    return time.perf_counter() * 1000


def decode(B):
    caches = [None] * L
    _, next_id = forward_split(ids[:, :CONTEXT].repeat(B, 1), caches,
                               torch.arange(CONTEXT, device=device))
    times = []
    for step in range(STEPS):
        start = clock()
        _, next_id = forward_split(next_id, caches, torch.tensor([CONTEXT + step], device=device))
        times.append(clock() - start)
    cache_bytes = sum(k.numel() + v.numel() for k, v in caches) * 2 / B / (CONTEXT + STEPS)
    return sorted(times)[STEPS // 2], cache_bytes


# Does the split model compute the same thing? GPU 0 also runs the unsplit layers and compares.
split_logits, _ = forward_split(ids[:, :CONTEXT], [None] * L, torch.arange(CONTEXT, device=device))
if rank == 0:
    whole = [{k: v.to(device) for k, v in w.items()} for w in whole]
    with torch.no_grad():
        one = forward(ids[:, :CONTEXT], whole, shared, [None] * L,
                      torch.arange(CONTEXT, device=device))
    gap = (one.float() - split_logits.float()).abs().max().item()
    same = bool(one.argmax() == split_logits.argmax())
    print("matrices split across", n, "GPUs")
    print("largest score:", round(one.max().item(), 1),
          " largest difference from the unsplit model:", round(gap, 3))
    print("same next token:", same)
    del whole, one
    torch.cuda.empty_cache()

decode(1)  # warm up
rows = []
for B in [1, 16, 256, 1024]:
    ms, cache_bytes = decode(B)
    rows.append({"batch": B, "step_ms": ms, "tokens_per_s": B * 1000 / ms})
    if rank == 0:
        print("batch", B, ":", round(ms, 1), "ms per step,", round(B * 1000 / ms), "tokens/s")

# The same step at batch 1 with the all-reduces switched off. With more than one GPU the
# tokens it picks are wrong. Only its time is of interest: what the rest of a step costs.
real_all_reduce, dist.all_reduce = dist.all_reduce, lambda part: None
alone_ms, _ = decode(1)
dist.all_reduce = real_all_reduce
if rank == 0:
    print("batch 1 with the all-reduces switched off:", round(alone_ms, 1), "ms per step")

for _ in range(2):  # the first pass at a new size is slow, so time the second
    start = clock()
    forward_split(ids[:, :LONG], [None] * L, torch.arange(LONG, device=device))
    prefill_ms = clock() - start

# The collectives of one decode step with no arithmetic between them: the floor under a step.
small = torch.zeros(1, 1, D, dtype=torch.bfloat16, device=device)
start = clock()
for _ in range(10 * 2 * L):
    dist.all_reduce(small)
floor_ms = (clock() - start) / 10

if rank == 0:
    weights = sum(t.numel() * 2 for w in layers for t in w.values())
    print("prefill of", LONG, "tokens:", round(prefill_ms, 1), "ms")
    print(2 * L, "all-reduces of one token's vector, nothing else:", round(floor_ms, 2), "ms")
    print("layer weights on this GPU:", round(weights / 2**30, 2), "GB,  cache on this GPU:",
          round(cache_bytes / 1024), "KB per token")
    result = {"model": MODEL, "gpus": n, "rows": rows, "prefill_ms": prefill_ms,
              "prefill_tokens": LONG, "floor_ms": floor_ms, "all_reduces": 2 * L, "gap": gap,
              "no_reduce_ms": alone_ms,
              "same": same, "layer_weights_bytes": weights, "cache_bytes_per_token": cache_bytes}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
dist.destroy_process_group()
