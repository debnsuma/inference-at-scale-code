"""Speculative sampling keeps the target's distribution exactly. Check it by counting.

A vocabulary of six tokens, a target distribution p and a draft distribution q. Draw many
tokens with the accept-or-resample rule and compare how often each one comes up with p.
Then do the same for whole rounds of several tokens. No GPU and no model are needed.
"""

import json
from collections import Counter
from itertools import product
from pathlib import Path

import torch
from spec import speculative_sample_round, speculative_token

N = 1_000_000
gen = torch.Generator().manual_seed(0)

p = torch.tensor([0.40, 0.25, 0.15, 0.10, 0.07, 0.03])  # target
drafts = {
    "close": torch.tensor([0.35, 0.30, 0.15, 0.08, 0.07, 0.05]),
    "poor": torch.tensor([0.05, 0.10, 0.10, 0.15, 0.20, 0.40]),
}


def rounded(values):
    return [round(v, 3) for v in values.tolist()]


def frequencies(tokens):
    return rounded(torch.bincount(tokens, minlength=len(p)) / N)


print("target p:", rounded(p))
cases = {}
for name, q in drafts.items():
    tokens, accept = speculative_token(p, q, N, gen)
    freq, rate = frequencies(tokens), accept.float().mean().item()
    print(name, "draft q:", rounded(q))
    print("  output:", freq, "| accepted", round(rate, 3),
          "| overlap of p and q", round(torch.minimum(p, q).sum().item(), 3))
    assert max(abs(f - v) for f, v in zip(freq, p.tolist(), strict=True)) < 0.003
    cases[name] = {"q": rounded(q), "freq": freq, "accept_rate": rate,
                   "overlap": torch.minimum(p, q).sum().item()}

# The tempting shortcut: after a rejection, just draw from p. It does not give p back.
q = drafts["poor"]
x = torch.multinomial(q, N, replacement=True, generator=gen)
accept = torch.rand(N, generator=gen) < (p[x] / q[x]).clamp(max=1.0)
redraw = torch.multinomial(p, N, replacement=True, generator=gen)
shortcut = frequencies(torch.where(accept, x, redraw))
print("shortcut, poor draft, redraw from p:", shortcut, "| not p")

# Whole rounds. The "models" are tables: the next-token distribution depends on the last token.
P = torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.1, 0.2, 0.7]])
Q = torch.tensor([[0.4, 0.4, 0.2], [0.3, 0.3, 0.4], [0.3, 0.3, 0.4]])
RUNS, K, LENGTH = 40_000, 3, 3
counts = Counter()
for _ in range(RUNS):
    seq = [0]
    while len(seq) < 1 + LENGTH:
        seq += speculative_sample_round(lambda s: P[s[-1]], lambda s: Q[s[-1]], seq, K, gen)
    counts[tuple(seq[1:1 + LENGTH])] += 1
worst = 0.0
for outcome in product(range(3), repeat=LENGTH):  # every possible sequence
    exact = (P[0, outcome[0]] * P[outcome[0], outcome[1]] * P[outcome[1], outcome[2]]).item()
    worst = max(worst, abs(counts[outcome] / RUNS - exact))
print("rounds of 3 guesses,", RUNS, "runs, all 27 sequences of 3 tokens:")
print("  largest gap between measured and exact probability:", round(worst, 4))
assert worst < 0.01

result = {"draws": N, "p": rounded(p), "cases": cases, "shortcut_freq": shortcut,
          "sequence_runs": RUNS, "sequence_gap": worst}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
