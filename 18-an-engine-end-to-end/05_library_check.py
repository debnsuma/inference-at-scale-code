"""A check from outside: the same requests through the library's own model, with the
library's own KV cache, one request at a time. Does the engine write the same tokens, and
does one of its steps cost what a plain step of the library costs?"""

import json
import time
from pathlib import Path

import torch
from engine import Engine, Request
from transformers import AutoModelForCausalLM, AutoTokenizer
from workload import TEXT, make_plan, summarise

MODEL = "Qwen/Qwen3-1.7B"
REQUESTS, RATE, PLACES = 32, 8, 32768  # the first half of the ladder's workload

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
source = tok(TEXT * 400, return_tensors="pt").input_ids[0].to(device)
plan = make_plan(64, RATE)[:REQUESTS]
prompts = [source[11 * i:11 * i + n] for i, (_, n, _) in enumerate(plan)]


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


# The library: prefill, then one token at a time with its own cache, as in chapter 1.
library, library_tpot = [], []
with torch.no_grad():
    model(prompts[0][None, :8])  # warm up
    for prompt, (_, _, n_out) in zip(prompts, plan, strict=True):
        out = model(prompt[None], use_cache=True)
        tokens, start = [], now()
        for _ in range(n_out - 1):
            tokens.append(out.logits[:, -1].argmax(-1))
            out = model(tokens[-1][None], cache=out.cache, use_cache=True)
        tokens.append(out.logits[:, -1].argmax(-1))
        library_tpot.append((now() - start) * 1000 / (n_out - 1))
        library.append([t.item() for t in tokens])


def serve(arrivals, **settings):
    engine = Engine(model, blocks=PLACES // 16, block=16, **settings)
    engine.forward([Request(-1, 0, source[:8], 1, addr=engine.every)], 8)  # warm up
    requests = [Request(i, arrivals[i], prompts[i], plan[i][2]) for i in range(REQUESTS)]
    for r in requests:
        engine.submit(r)
    engine.run()
    return requests


alone = serve([0.0] * REQUESTS, max_running=1)  # one at a time, like the library loop
together = serve([at for at, _, _ in plan], token_budget=512)  # the top rung of the ladder

lib_ms = sum(library_tpot) / REQUESTS
alone_ms = summarise(alone)["tpot_mean_ms"]
same_alone = sum(r.tokens == a for r, a in zip(alone, library, strict=True))
same_together = sum(r.tokens == a for r, a in zip(together, library, strict=True))
print(REQUESTS, "requests, each answered three ways")
print("library, one at a time:", round(lib_ms, 1), "ms per token")
print("engine, one at a time:", round(alone_ms, 1), "ms per token")
print("answers identical to the library's, engine one at a time:", same_alone, "of", REQUESTS)
print("answers identical to the library's, engine with all together:", same_together, "of",
      REQUESTS)

result = {"model": MODEL, "requests": REQUESTS, "library_tpot_ms": lib_ms,
          "engine_tpot_ms": alone_ms, "same_alone": same_alone, "same_together": same_together}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
