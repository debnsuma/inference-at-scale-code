"""Speculation without a second model: guess by copying from the text itself.

When an answer repeats parts of its prompt (editing code, quoting a document), the next
tokens are often already on the page. Find the last few tokens earlier in the text, propose
what followed them, and let the target verify as before. This script compares that with
the draft model on three kinds of prompt.
"""

import json
from pathlib import Path

import torch
from spec import greedy_decode, lookup_greedy, speculative_greedy
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGET, DRAFT = "Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"
NEW_TOKENS, K, NGRAM = 96, 8, 3
CODE = '''def mean_price(items):
    x = 0
    for item in items:
        x = x + item.price * item.quantity
    count = sum(item.quantity for item in items)
    return x / count if count else 0.0
'''
REPORT = ("The pump station at Mill Lane failed on Tuesday night after a power cut. The backup "
          "generator started but ran out of fuel within two hours, because the tank had not "
          "been refilled after the test in March. Engineers restored the supply by six on "
          "Wednesday morning. About four hundred homes were without water for nine hours.")
PROMPTS = {
    "edit": f"Rename the variable x to total. Return the whole function.\n\n{CODE}",
    "summarise": f"Summarise this report in two sentences.\n\n{REPORT}",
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


warm = chat("Count to ten, twice.")  # every kind of pass once before anything is timed
greedy_decode(target, warm, 4)
lookup_greedy(target, warm, 40, K, NGRAM)
speculative_greedy(target, draft, warm, 2 * K + 2, K)

rows = []
for name, question in PROMPTS.items():
    ids = chat(question)
    alone, alone_ms = greedy_decode(target, ids, NEW_TOKENS)
    per_token = sum(alone_ms) / NEW_TOKENS

    spec, rounds = lookup_greedy(target, ids, NEW_TOKENS, K, NGRAM)
    written = sum(r["accepted"] + 1 for r in rounds)
    matched = sum(r["proposed"] > 0 for r in rounds)  # rounds where there was text to copy
    kept = sum(r["accepted"] for r in rounds)
    lookup_speedup = per_token / (sum(r["ms"] for r in rounds) / written)

    _, d_rounds = speculative_greedy(target, draft, ids, NEW_TOKENS, K)
    d_written = sum(r["accepted"] + 1 for r in d_rounds)
    d_ms = sum(r["draft_ms"] + r["verify_ms"] for r in d_rounds)
    draft_speedup = per_token / (d_ms / d_written)

    same = next((i for i in range(NEW_TOKENS) if alone[i] != spec[i]), NEW_TOKENS)
    print(name, "| target passes:", NEW_TOKENS, "alone,", len(rounds), "with lookup,",
          len(d_rounds), "with the draft model")
    print("  lookup found text to copy in", matched, "rounds and", kept, "copied tokens were kept")
    print("  speed-up:", round(lookup_speedup, 2), "with lookup,", round(draft_speedup, 2),
          "with the draft model | same first tokens", same)
    rows.append({"prompt": name, "rounds": len(rounds), "matched_rounds": matched, "kept": kept,
                 "tokens_per_pass": written / len(rounds), "speedup": lookup_speedup,
                 "draft_rounds": len(d_rounds), "draft_speedup": draft_speedup,
                 "same_tokens": same})

result = {"target": TARGET, "draft": DRAFT, "new_tokens": NEW_TOKENS, "k": K, "ngram": NGRAM,
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
