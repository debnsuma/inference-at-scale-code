"""Record the kernels of one decode step once, then replay the recording.

A CUDA graph is a recording of every kernel a piece of code launched, with the addresses
of the tensors each kernel read and wrote. Replaying it is one call from Python. It works
only because the step in static_step.py uses the same tensors, of the same shapes, on
every step: new inputs are copied into the tensors the recording already points at.
"""

import json
import statistics
import textwrap
import time
from pathlib import Path

import torch
from static_step import decode_step, fill_cache, new_cache, rope_table
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
TEXT = "Inference is the part of machine learning that users actually touch. "
CONTEXT, S_MAX, STEPS = 256, 512, 32

device = "cuda"
torch.set_grad_enabled(False)
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
ids = tok(TEXT * 400, return_tensors="pt").input_ids[:, :CONTEXT].to(device)  # (1, CONTEXT)

out = model(ids, use_cache=True)  # prefill
K, V = new_cache(model, 1, S_MAX)
cos, sin = rope_table(model, S_MAX)
fill_cache(K, V, out.cache)
first = out.logits[:, -1].argmax(-1)  # (1,)


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


# The reference: 32 tokens with the plain step, timing each one.
token, eager_tokens, eager_ms, eager_scores = first.clone(), [], [], []
for step in range(STEPS):
    pos = torch.tensor([CONTEXT + step], device=device)
    start = now()
    scores = decode_step(model, token, pos, K, V, cos, sin)  # (1, V)
    token = scores.argmax(-1)
    eager_ms.append((now() - start) * 1000)
    eager_scores.append(scores)
    eager_tokens.append(token.item())

# Record. The inputs live in two tensors that stay where they are.
token = first.clone()  # (1,) the token to feed
pos = torch.tensor([CONTEXT], device=device)  # (1,) its position
graph = torch.cuda.CUDAGraph()
start = now()
with torch.cuda.graph(graph):
    # Nothing is computed in here. Every launch is written down.
    logits = decode_step(model, token, pos, K, V, cos, sin)
    next_token = logits.argmax(-1)
capture_ms = (now() - start) * 1000

# Replay. Each step puts the new inputs in place and launches
# the whole recording with one call.
graph_tokens, graph_ms, queued_ms, same_scores = [], [], [], 0
for step in range(STEPS):
    start = now()
    pos.fill_(CONTEXT + step)
    graph.replay()
    # Python has control back at once. The GPU is still working.
    queued_ms.append((time.perf_counter() - start) * 1000)
    token.copy_(next_token)
    graph_ms.append((now() - start) * 1000)
    graph_tokens.append(next_token.item())
    same_scores += int(torch.equal(logits, eager_scores[step]))  # every score, bit for bit

eager, replay = statistics.median(eager_ms[3:]), statistics.median(graph_ms[3:])
print("plain step:", round(eager, 1), "ms per token")
print("recording the step once:", round(capture_ms), "ms")
print("replaying the recording:", round(replay, 1), "ms per token, and Python was busy for",
      round(statistics.median(queued_ms[3:]), 2), "ms of it")
print("speedup:", round(eager / replay, 1))
print("same tokens:", graph_tokens == eager_tokens)
print("scores identical bit for bit on", same_scores, "of", STEPS, "steps")
print(textwrap.fill(tok.decode(graph_tokens).strip(), 88))

result = {"model": MODEL, "context": CONTEXT, "s_max": S_MAX, "eager_ms": eager,
          "capture_ms": capture_ms, "replay_ms": replay,
          "queued_ms": statistics.median(queued_ms[3:]),
          "same_tokens": graph_tokens == eager_tokens, "same_scores": same_scores,
          "steps": STEPS}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
