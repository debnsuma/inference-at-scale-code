"""Does a sequence write the same tokens in a batch as it does alone?

Four prompts of different lengths are padded into one rectangle. With the mask in place,
every sequence must write exactly what it writes on its own. Without it, the padded ones
read the padding as if it were text and write something else.
"""

import json
from pathlib import Path

import torch
from batching import Clock, Request, pad_left, serve_static, tiny_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
LENGTHS = [7, 3, 5, 2]  # prompt tokens of the four requests, for the tiny model
NEW = 12  # tokens each one writes
QUESTIONS = [  # for the real model: four prompts of clearly different lengths
    "A train leaves at nine in the morning and travels for three hours and twenty minutes "
    "before it stops. Explain step by step how to work out when it arrives.",
    "Name one large river.",
    "Suggest a short name for a bakery that also sells books.",
    "Why do onions make people cry when they are cut?",
]


def generate(model, prompts, batch_size):
    """Tokens written by each prompt when served in static batches of batch_size."""
    reqs = [Request(i, p, NEW) for i, p in enumerate(prompts)]
    serve_static(model, reqs, batch_size, Clock(count_passes=True))
    return [r.tokens for r in reqs]


@torch.no_grad()
def generate_without_mask(model, prompts):
    """The mistake: pad the rectangle but tell the model nothing about it."""
    ids, _, _ = pad_left(prompts, model.device)
    out = model(ids, use_cache=True)
    written = []
    for _ in range(NEW):
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        written.append(nxt[:, 0].tolist())
        out = model(nxt, cache=out.cache, use_cache=True)
    return [list(column) for column in zip(*written, strict=True)]


@torch.no_grad()
def score_gap(model, prompts, use_mask):
    """Largest difference between a sequence's first scores in the batch and on its own."""
    ids, mask, pos = pad_left(prompts, model.device)
    out = model(ids, attention_mask=mask, position_ids=pos) if use_mask else model(ids)
    alone = [model(p[None].to(model.device)).logits[0, -1].float() for p in prompts]
    return max((out.logits[i, -1].float() - a).abs().max().item() for i, a in enumerate(alone))


def compare(name, model, prompts):
    alone = generate(model, prompts, 1)
    masked = [a == b for a, b in zip(alone, generate(model, prompts, len(prompts)), strict=True)]
    unmasked = [a == b for a, b in zip(alone, generate_without_mask(model, prompts), strict=True)]
    longest = max(len(p) for p in prompts)
    print(f"\n{name}: same tokens as when generated alone?")
    for i, p in enumerate(prompts):
        print(f"  request {i}: {longest - len(p)} cells of padding, with mask",
              "yes," if masked[i] else "NO,", "no mask", "yes" if unmasked[i] else "NO")
    return {"masked_same": masked, "unmasked_same": unmasked}


tiny = tiny_model()
tiny_prompts = [torch.randint(1, 512, (n,), generator=torch.Generator().manual_seed(n))
                for n in LENGTHS]
ids, mask, positions = pad_left(tiny_prompts)
print("Four prompts padded on the left into one rectangle. token ids, mask, positions:")
for b in range(len(LENGTHS)):
    print(f"  request {b}:", ids[b].tolist(), mask[b].tolist(), positions[b].tolist())
tiny_result = compare("tiny model, 32-bit floats", tiny, tiny_prompts)
assert all(tiny_result["masked_same"]), "a correctly masked batch must reproduce every sequence"

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
chats = [tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False,
                                 add_generation_prompt=True, enable_thinking=False)
         for q in QUESTIONS]
real_prompts = [tok(c, return_tensors="pt").input_ids[0] for c in chats]
real_result = compare(f"{MODEL}, 16-bit floats", model, real_prompts)
gap, gap_bad = score_gap(model, real_prompts, True), score_gap(model, real_prompts, False)
print("\nlargest gap in a sequence's first scores, batched against alone:")
print("  with mask", round(gap, 2), "(rounding: the same sums in a different order)")
print("  no mask", round(gap_bad, 2), "(a different computation)")

result = {"model": MODEL, "lengths": LENGTHS, "new": NEW, "tiny": tiny_result,
          "real": {**real_result, "gap_masked": gap, "gap_unmasked": gap_bad}}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
