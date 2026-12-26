"""Place the experts of a mixture-of-experts layer on different GPUs.

First count where the vectors of one decode step have to travel when 64 experts are spread
over 8 GPUs. This is plain arithmetic on the router's choices and runs on any machine.
Then, on a machine that has the GPUs, time the layer with its experts spread out.
"""

import json
import time
from pathlib import Path

import torch
from moe import make_layer, moe_layer, route

D, HIDDEN, EXPERTS, TOP = 2048, 4096, 64, 4  # each token visits its TOP experts
GPUS = 8  # the placement being studied: expert e lives on GPU e * GPUS // EXPERTS
device = "cuda" if torch.cuda.is_available() else "cpu"

router, experts = make_layer(D, HIDDEN, EXPERTS)
router = router.to(device, torch.bfloat16)
tokens = torch.randn(256, D, generator=torch.Generator().manual_seed(1)).to(device, torch.bfloat16)

rows = []
for B in [1, 8, 64, 256]:  # one decode step of B sequences is B token vectors
    chosen, _ = route(tokens[:B], router, TOP)  # (B, TOP)
    gpu_of_visit = chosen * GPUS // EXPERTS  # (B, TOP): the GPU each visit goes to
    load = torch.bincount(gpu_of_visit.flatten(), minlength=GPUS).tolist()  # visits per GPU
    away = int((gpu_of_visit != 0).sum())  # visits that leave GPU 0, where the tokens live
    print("batch", B, ": visits per GPU", load)
    print("   vectors leaving GPU 0 per token:", round(away / B, 2), "and as many coming back")
    rows.append({"batch": B, "load": load, "away_per_token": away / B,
                 "idle_gpus": load.count(0), "chosen": chosen.tolist() if B == 1 else None})

expert_bytes = sum(t.numel() * 2 for t in experts[0].values())
print("one expert:", round(expert_bytes / 2**20), "MB;  all", EXPERTS, "experts:",
      round(EXPERTS * expert_bytes / 2**30, 2), "GB;  one GPU's share:",
      round(EXPERTS // GPUS * expert_bytes / 2**30, 2), "GB")
result = {"D": D, "experts": EXPERTS, "k": TOP, "gpus": GPUS, "rows": rows,
          "expert_bytes": expert_bytes}


@torch.no_grad()
def layer_ms(placed, B):
    times = []
    for _ in range(20):
        for g in range(torch.cuda.device_count()):
            torch.cuda.synchronize(g)
        start = time.perf_counter()
        moe_layer(tokens[:B], router, placed, TOP)
        for g in range(torch.cuda.device_count()):
            torch.cuda.synchronize(g)
        times.append((time.perf_counter() - start) * 1000)
    return sorted(times)[10]


if torch.cuda.device_count() < GPUS:
    print("Timing the spread layer needs", GPUS, "GPUs; this machine has",
          torch.cuda.device_count())
else:
    together = [{k: v.to("cuda:0", torch.bfloat16) for k, v in w.items()} for w in experts]
    spread = [{k: v.to(f"cuda:{e * GPUS // EXPERTS}", torch.bfloat16) for k, v in w.items()}
              for e, w in enumerate(experts)]
    result["timing"] = []
    for B in [1, 64, 256]:
        one, many = layer_ms(together, B), layer_ms(spread, B)
        print("batch", B, ": all experts on one GPU", round(one, 2), "ms,  spread over", GPUS,
              "GPUs", round(many, 2), "ms")
        result["timing"].append({"batch": B, "one_gpu_ms": one, "spread_ms": many})

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
