"""How much does it cost the large model to check several tokens instead of one?

Decode feeds one new token per pass and leaves most of the GPU idle. This script feeds
1 to 32 new tokens in one pass, on top of the same cached context, and times the pass.
It repeats that with 16 conversations in the batch, when the GPU is busier, and it times
the small draft model, to get the cost ratio between the two.
"""

import json
import statistics
from pathlib import Path

import torch
from spec import now, rollback
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET, DRAFT = "Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"
CONTEXT, BUSY = 512, 16
NEW_TOKENS = [1, 2, 4, 8, 16, 32]
TEXT = "Inference is the part of machine learning that users actually touch. "

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(TARGET)
target = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16).to(device).eval()
draft = AutoModelForCausalLM.from_pretrained(DRAFT, dtype=torch.bfloat16).to(device).eval()


@torch.no_grad()
def time_passes(model, batch):
    """Median ms of a pass over n new tokens, with CONTEXT tokens already in the cache."""
    ids = tok(TEXT * 100, return_tensors="pt").input_ids[:, :CONTEXT + 32].to(device)
    ids = ids.expand(batch, -1)  # (B, S)
    cache = model(ids[:, :CONTEXT], use_cache=True).cache
    result = []
    for n in NEW_TOKENS:
        times = []
        for _ in range(14):
            t0 = now()
            model(ids[:, CONTEXT:CONTEXT + n], cache=cache, use_cache=True)
            times.append(now() - t0)
            rollback(cache, CONTEXT)  # forget the n tokens, ready for the next measurement
        result.append(statistics.median(times[2:]))  # the first two are warm-up
    return result


def cache_bytes_per_token(model):
    cache = model(tok(TEXT, return_tensors="pt").input_ids.to(device), use_cache=True).cache
    S = cache.layers[0].keys.shape[2]
    return sum(t.nbytes for layer in cache.layers for t in (layer.keys, layer.values)) // S


target_ms, draft_ms = time_passes(target, 1), time_passes(draft, 1)
busy_ms = time_passes(target, BUSY)

print("target", TARGET, "| draft", DRAFT, "|", CONTEXT, "tokens already in the cache")
for i, n in enumerate(NEW_TOKENS):
    print(n, "new tokens: target", round(target_ms[i], 1), "ms | target with a batch of", BUSY,
          "takes", round(busy_ms[i], 1), "ms | draft", round(draft_ms[i], 1), "ms")
print("one conversation: 16 tokens cost", round(target_ms[4] / target_ms[0], 2), "times 1 token")
print("a batch of", BUSY, "conversations: 16 tokens each cost",
      round(busy_ms[4] / busy_ms[0], 2), "times 1 token each")
print("one draft pass costs", round(draft_ms[0] / target_ms[0], 2), "of one target pass")
print("layers: draft", draft.config.num_hidden_layers, "| target", target.config.num_hidden_layers)

result = {
    "target": TARGET, "draft": DRAFT, "context": CONTEXT, "busy_batch": BUSY,
    "new_tokens": NEW_TOKENS, "target_ms": target_ms, "busy_ms": busy_ms, "draft_ms": draft_ms,
    "cost_ratio": draft_ms[0] / target_ms[0],
    "target_layers": target.config.num_hidden_layers,
    "draft_layers": draft.config.num_hidden_layers,
    "target_params": sum(p.numel() for p in target.parameters()),
    "draft_params": sum(p.numel() for p in draft.parameters()),
    "target_weights_bytes": sum(p.nbytes for p in target.parameters()),
    "draft_weights_bytes": sum(p.nbytes for p in draft.parameters()),
    "target_cache_bytes_per_token": cache_bytes_per_token(target),
    "draft_cache_bytes_per_token": cache_bytes_per_token(draft),
}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
