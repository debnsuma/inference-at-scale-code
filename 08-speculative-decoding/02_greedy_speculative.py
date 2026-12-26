"""Greedy speculative decoding with two real models, checked against the target alone.

The draft proposes K tokens per round and the target verifies them in one pass. The answer
should be token for token what the target writes by itself. The check runs twice: in the
16-bit numbers the models are served in, and again in 32-bit numbers.
"""

import json
from pathlib import Path

import torch
from spec import acceptance_rate, greedy_decode, speculative_greedy
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET, DRAFT = "Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"
QUESTION = "Explain how a refrigerator keeps food cold."
NEW_TOKENS, K = 64, 4

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(TARGET)
target = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16).to(device).eval()
draft = AutoModelForCausalLM.from_pretrained(DRAFT, dtype=torch.bfloat16).to(device).eval()

text = tok.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt").input_ids.to(device)  # (1, S)


def same_prefix(a, b):
    """How many tokens two answers share before they first differ."""
    return next((i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y), len(a))


greedy_decode(target, ids, 4)  # warm up both models and both kinds of pass
speculative_greedy(target, draft, ids, 8, K)

alone, alone_ms = greedy_decode(target, ids, NEW_TOKENS)
spec, rounds = speculative_greedy(target, draft, ids, NEW_TOKENS, K)

print("prompt:", QUESTION)
for i, r in enumerate(rounds[:6]):
    n = r["accepted"]
    print("round", i + 1, "draft guesses", [tok.decode(t) for t in r["proposed"]])
    print("  target keeps", n, "and writes", repr(tok.decode(r["target"][n])))

kept = sum(r["accepted"] for r in rounds)
spec_ms = sum(r["draft_ms"] + r["verify_ms"] for r in rounds)
print("target passes:", NEW_TOKENS, "alone,", len(rounds), "with the draft")
print("guesses kept:", kept, "of", K * len(rounds))
print("time:", round(sum(alone_ms)), "ms alone,", round(spec_ms), "ms with the draft")
same = same_prefix(alone, spec)
print("same tokens as the target alone, in 16-bit numbers:", same, "of", NEW_TOKENS)

# Where the two answers part, how close were the target's two candidates? Look in 32 bits.
target.float()
draft.float()
tie = None
if same < NEW_TOKENS:
    so_far = torch.tensor([alone[:same]], device=device)
    with torch.no_grad():
        scores = target(torch.cat([ids, so_far], dim=1)).logits[0, -1]  # (V,)
    a, b = scores[alone[same]].item(), scores[spec[same]].item()
    step = 2.0 ** (torch.tensor(a).abs().log2().floor().item() - 7)  # bfloat16 keeps 8 bits
    print("token", same + 1, "differs:", repr(tok.decode(alone[same])), "alone,",
          repr(tok.decode(spec[same])), "with the draft")
    print("their 32-bit scores:", round(a, 3), "and", round(b, 3),
          "| 16-bit numbers of that size come in steps of", step)
    tie = {"position": same + 1, "gap": abs(a - b), "step": step}

# The whole comparison again in 32-bit numbers, where rounding is some 65,000 times finer.
same32 = same_prefix(greedy_decode(target, ids, NEW_TOKENS)[0],
                     speculative_greedy(target, draft, ids, NEW_TOKENS, K)[0])
print("same tokens as the target alone, in 32-bit numbers:", same32, "of", NEW_TOKENS)
assert same32 == NEW_TOKENS, "speculative decoding changed the output"

result = {
    "target": TARGET, "draft": DRAFT, "k": K, "new_tokens": NEW_TOKENS,
    "same_tokens": same, "same_tokens_32": same32, "tie": tie,
    "alone_ms": sum(alone_ms), "spec_ms": spec_ms,
    "draft_ms": sum(r["draft_ms"] for r in rounds), "rounds": len(rounds), "kept": kept,
    "alpha": acceptance_rate(rounds, K),
    "trace": [{"proposed": [tok.decode(t) for t in r["proposed"]],
               "target": [tok.decode(t) for t in r["target"]], "accepted": r["accepted"]}
              for r in rounds],
}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
