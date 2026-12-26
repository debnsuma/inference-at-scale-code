"""Independent replicas: a full copy of the model on every GPU, each with its own requests.

Each replica is a separate process that never talks to the others. The script starts 1, 2,
4 and then all of them at the same moment and adds up the tokens they produce.
"""

import json
import time
from pathlib import Path

import torch
import torch.multiprocessing as mp
from model import MODEL, forward, load_weights

CONTEXT, STEPS, BATCH = 256, 32, 128  # 8 replicas * 128 = 1024 sequences


@torch.no_grad()
def replica(gpu, go, done):
    device = f"cuda:{gpu}"
    layers, shared = load_weights(device)
    prompt = torch.randint(0, 150_000, (BATCH, CONTEXT), device=device)
    while go.get():  # one message per round; None ends the process
        caches = [None] * len(layers)
        logits = forward(prompt, layers, shared, caches, torch.arange(CONTEXT, device=device))
        torch.cuda.synchronize(device)
        start = time.perf_counter()
        for step in range(STEPS):
            next_id = logits.argmax(-1, keepdim=True)  # (BATCH, 1)
            logits = forward(next_id, layers, shared, caches,
                             torch.tensor([CONTEXT + step], device=device))
        torch.cuda.synchronize(device)
        done.put((time.perf_counter() - start) * 1000 / STEPS)  # ms per step


if __name__ == "__main__":
    gpus = torch.cuda.device_count()
    if gpus < 2:
        print("This script needs at least 2 GPUs; this machine has", gpus)
        raise SystemExit(0)
    mp.set_start_method("spawn")
    go, done = [mp.Queue() for _ in range(gpus)], mp.Queue()
    workers = [mp.Process(target=replica, args=(g, go[g], done)) for g in range(gpus)]
    for w in workers:
        w.start()
    for q in go:
        q.put(True)  # a warm-up round on every GPU
    for _ in range(gpus):
        done.get()

    rows = []
    for n in [1, 2, 4, 8]:
        if n > gpus:
            break
        for q in go[:n]:
            q.put(True)
        step_ms = [done.get() for _ in range(n)]
        total = sum(BATCH * 1000 / ms for ms in step_ms)  # each replica at its own pace
        print(n, "replicas:", round(min(step_ms), 1), "to", round(max(step_ms), 1),
              "ms per step,", round(total), "tokens/s in total")
        rows.append({"replicas": n, "fastest_ms": min(step_ms), "slowest_ms": max(step_ms),
                     "tokens_per_s": total})
    for q in go:
        q.put(None)
    for w in workers:
        w.join()
    result = {"model": MODEL, "batch": BATCH, "context": CONTEXT, "rows": rows}
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
