"""When does speculative decoding pay? Measure it on four kinds of prompt and several
numbers of guesses per round, and compare with the formula.

For every prompt the target first decodes alone. Then the draft and target decode together
with K guesses per round, and the two answers are compared token by token.
"""

import json
import statistics
from pathlib import Path

import torch
from spec import (
    acceptance_rate,
    expected_speedup,
    expected_tokens,
    greedy_decode,
    speculative_greedy,
)
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET, DRAFT = "Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"
NEW_TOKENS, KS = 64, [1, 2, 4, 8, 16]
PARAGRAPH = ("The harbour was quiet before dawn. Nets hung drying along the wall, and a "
             "single lamp burned in the window of the chandler's shop. By six the first "
             "boats would leave on the tide, as they had every morning for two hundred years.")
PROMPTS = {
    "copy": f"Repeat this paragraph three times, word for word:\n\n{PARAGRAPH}",
    "code": "Write a Python function that checks whether a string is a palindrome, "
            "ignoring case and punctuation. Include a docstring.",
    "explain": "Explain how a refrigerator keeps food cold.",
    "story": "Write the opening of a strange short story about a lighthouse keeper "
             "who finds a door in the sea.",
}

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(TARGET)
target = AutoModelForCausalLM.from_pretrained(TARGET, dtype=torch.bfloat16).to(device).eval()
draft = AutoModelForCausalLM.from_pretrained(DRAFT, dtype=torch.bfloat16).to(device).eval()


def chat(question):
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return tok(text, return_tensors="pt").input_ids.to(device)  # (1, S)


warm = chat("Count to ten.")
greedy_decode(target, warm, 4)
for k in KS:  # every pass shape once, so no measurement pays for one-time setup
    speculative_greedy(target, draft, warm, 2 * k + 2, k)

rows = []
for name, question in PROMPTS.items():
    ids = chat(question)
    alone, alone_ms = greedy_decode(target, ids, NEW_TOKENS)
    one_pass = statistics.median(alone_ms)
    print(name, "| target alone:", round(sum(alone_ms)), "ms")
    for k in KS:
        spec, rounds = speculative_greedy(target, draft, ids, NEW_TOKENS, k)
        kept = sum(r["accepted"] for r in rounds)
        draft_ms = sum(r["draft_ms"] for r in rounds)
        verify_ms = sum(r["verify_ms"] for r in rounds)
        alpha = acceptance_rate(rounds, k)
        per_pass = (kept + len(rounds)) / len(rounds)  # tokens written per target pass
        # The last round may write more tokens than were asked for, so compare time per token.
        speedup = (sum(alone_ms) / NEW_TOKENS) / ((draft_ms + verify_ms) / (kept + len(rounds)))
        # The formula, fed with what was measured in this very run.
        cost_ratio = draft_ms / (k * len(rounds)) / one_pass
        verify_ratio = verify_ms / len(rounds) / one_pass
        formula = expected_speedup(alpha, k, cost_ratio, verify_ratio)
        same = next((i for i in range(NEW_TOKENS) if alone[i] != spec[i]), NEW_TOKENS)
        print(" ", k, "guesses | kept", round(alpha, 2), "| tokens/pass", round(per_pass, 2),
              "| speed-up", round(speedup, 2), "| formula", round(formula, 2), "| same", same)
        rows.append({"prompt": name, "k": k, "alpha": alpha, "tokens_per_pass": per_pass,
                     "formula_tokens": expected_tokens(alpha, k), "speedup": speedup,
                     "formula_speedup": formula, "cost_ratio": cost_ratio, "same_tokens": same,
                     "wasted": 1 - kept / (k * len(rounds))})

result = {"target": TARGET, "draft": DRAFT, "new_tokens": NEW_TOKENS, "ks": KS,
          "prompts": list(PROMPTS), "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
