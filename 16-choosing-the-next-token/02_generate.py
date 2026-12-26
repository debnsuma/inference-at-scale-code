"""The same prompt, the same model, seven ways of choosing each token.

For every setting the script writes one continuation and reports three things about it: how
many tokens the rule left to choose from, how often the text repeats itself, and how likely
the model itself found the tokens that were chosen.
"""

import json
import textwrap
from pathlib import Path

import torch
from samplers import draw, filter_scores, greedy
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
PROMPT = "The best thing about living by the sea is"
NEW_TOKENS = 80
SETTINGS = {
    "greedy": {"T": 0},
    "greedy, repetition penalty 1.3": {"T": 0, "penalty": 1.3},
    "temperature 1": {"T": 1.0},
    "temperature 1.5": {"T": 1.5},
    "temperature 1.5, top-k 50": {"T": 1.5, "k": 50},
    "temperature 1.5, top-p 0.9": {"T": 1.5, "p": 0.9},
    "temperature 0.8, top-p 0.9": {"T": 0.8, "p": 0.9},
}
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
prompt_ids = tok(PROMPT, return_tensors="pt").input_ids.to(device)  # (1, S)


@torch.no_grad()
def generate(setting):
    torch.manual_seed(0)  # the same random draws for every setting
    ids, logp, choices = prompt_ids, 0.0, 0
    out = model(ids, use_cache=True)
    for _ in range(NEW_TOKENS):
        scores = out.logits[:, -1].float()  # (1, V)
        edited = filter_scores(scores, seen=ids, **setting)  # (1, V), removed tokens at -inf
        next_id = greedy(edited) if setting["T"] == 0 else draw(edited)  # (1, 1)
        choices += 1 if setting["T"] == 0 else int((edited > -torch.inf).sum())
        logp += scores.log_softmax(-1)[0, next_id.item()].item()  # by the unedited model
        ids = torch.cat([ids, next_id], dim=1)
        out = model(next_id, cache=out.cache, use_cache=True)
    return ids[0, prompt_ids.shape[1]:].tolist(), logp / NEW_TOKENS, choices / NEW_TOKENS


def repeated_trigrams(tokens):
    """The share of three-token runs that already appeared earlier in the same text."""
    runs = [tuple(tokens[i:i + 3]) for i in range(len(tokens) - 2)]
    return 1 - len(set(runs)) / len(runs)


rows = []
for name, setting in SETTINGS.items():
    tokens, mean_logp, choices = generate(setting)
    text = tok.decode(tokens)
    repeats = repeated_trigrams(tokens)
    print()
    print(name)
    print(textwrap.indent(textwrap.fill(" ".join(text.split())[:250], 88), "  "))  # the start
    print("  tokens to choose from, on average:", round(choices),
          "| repeated three-token runs:", round(repeats * 100), "%",
          "| mean log-probability:", round(mean_logp, 2))
    rows.append({"name": name, "text": text, "repeated_trigrams": repeats, "choices": choices,
                 "distinct_tokens": len(set(tokens)), "mean_logp": mean_logp})

result = {"model": MODEL, "prompt": PROMPT, "new_tokens": NEW_TOKENS, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
