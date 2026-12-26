"""Prefill on GPU 0, copy the keys and values to GPU 1, decode there.

The answer must be the one a single GPU would give, because the cache is the whole memory of
the prompt: once K and V are on the second GPU, nothing else has to follow them.

    uv run python 11-prefill-decode-split/02_handoff.py
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
S, STEPS = 2048, 32

if torch.cuda.device_count() < 2:
    print(f"This script needs at least 2 GPUs; this machine has {torch.cuda.device_count()}.")
    raise SystemExit(0)

tok = AutoTokenizer.from_pretrained(MODEL)
# The same weights twice: one copy on the GPU that reads prompts, one on the GPU that writes.
gpu0 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda:0").eval()
gpu1 = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda:1").eval()


def now():
    torch.cuda.synchronize(0)  # wait for both GPUs before reading the clock
    torch.cuda.synchronize(1)
    return time.perf_counter() * 1000


def move_cache(cache, device):
    """The handoff: every layer's keys and values, copied to another GPU."""
    moved = 0
    for layer in cache.layers:
        layer.keys = layer.keys.to(device)  # (1, H_kv, S, d)
        layer.values = layer.values.to(device)
        moved += 2 * layer.keys.numel() * layer.keys.element_size()
    return moved


def pick(out):
    """The likeliest next token, read from the last row of scores: (1, 1)."""
    return out.logits[:, -1].argmax(-1, keepdim=True)


@torch.no_grad()
def decode(model, token, cache):
    tokens = []
    for _ in range(STEPS):
        out = model(token, cache=cache, use_cache=True)  # 1 position, plus the cache
        token = pick(out)
        tokens.append(token.item())
    return tokens


@torch.no_grad()
def together(ids):
    out = gpu0(ids, use_cache=True)
    return decode(gpu0, pick(out), out.cache)


@torch.no_grad()
def apart(ids):
    t0 = now()
    out = gpu0(ids, use_cache=True)  # prefill
    first = pick(out)  # the first token
    shape = tuple(out.cache.layers[0].keys.shape)
    t1 = now()
    moved = move_cache(out.cache, "cuda:1")
    t2 = now()
    first = first.to("cuda:1")
    tokens = decode(gpu1, first, out.cache)
    t3 = now()
    return tokens, {"shape": shape, "bytes": moved, "prefill_ms": t1 - t0, "move_ms": t2 - t1,
                    "decode_ms": (t3 - t2) / STEPS}


ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :S].to("cuda:0")  # (1, S)
apart(ids[:, :64])  # warm up both GPUs and the path between them
one_gpu = together(ids)
two_gpus, r = apart(ids)

print("prompt of", S, "tokens; the keys of one layer are", r["shape"])
print("prefill on GPU 0:", round(r["prefill_ms"], 1), "ms")
print("cache copied to GPU 1:", round(r["bytes"] / 2**20), "MB in", round(r["move_ms"], 1), "ms")
print("decode on GPU 1:", round(r["decode_ms"], 1), "ms per token")
same = sum(a == b for a, b in zip(one_gpu, two_gpus, strict=True))
print("tokens the same as doing everything on GPU 0:", same, "of", STEPS)
print("the answer begins:", repr(tok.decode(two_gpus[:12])))

result = {"model": MODEL, "tokens": S, "steps": STEPS, "same": same, **r}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
