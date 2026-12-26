"""Replay two workloads on a real model, in two orders of service, at several cache budgets.

Chat: ten conversations of four turns behind two system prompts. Every turn sends the whole
conversation so far, and a user sends the next turn as soon as the answer arrives.
Few-shot: forty questions, each behind one of four long blocks of examples, all waiting.
"""

import json
import random
import statistics
from pathlib import Path

import torch
from radix_cache import RadixCache
from serve import serve
from transformers import AutoModelForCausalLM

MODEL = "Qwen/Qwen3-1.7B"
BUDGETS = [1000, 2000, 4000, 8000]  # token rows the tree may keep
PATIENCE = 12  # for the third order: nobody is passed over for more than this many requests

model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()
rng = random.Random(0)


def text(n):
    """n random token ids: the time of a pass depends on its shape, not on what the text says."""
    return [rng.randrange(1000, 50000) for _ in range(n)]


# A workload is a list of chains. A chain is a list of (new prompt tokens, answer) links, and
# the prompt of a link is everything before it in the chain followed by its new tokens.
systems = [text(600), text(600)]
chat = [[(systems[c % 2] + text(50), text(100))] + [(text(50), text(100)) for _ in range(3)]
        for c in range(10)]
examples = [text(1200) for _ in range(4)]
few_shot = [[(examples[rng.randrange(4)] + text(60), text(40))] for _ in range(40)]


def pick(waiting, tree, order, step):
    """Which waiting request to serve next. A request is (prompt, answer, later links, since),
    and waiting is in order of arrival."""
    if order == "arrival order":
        return 0  # the one that has waited longest
    if order == "longest prefix, patient" and step - waiting[0][3] >= PATIENCE:
        return 0  # somebody has been passed over for long enough
    hits = [tree.walk(prompt)[1] for prompt, *_ in waiting]  # what each would find
    return hits.index(max(hits))  # the longest; a tie goes to the earliest arrival


def replay(chains, order, budget):
    tree = RadixCache(budget)
    # Every chain's first link is waiting: (prompt, answer, later links, since).
    waiting = [(c[0][0], c[0][1], c[1:], 0) for c in chains]
    found, total, step, ttfts, waits = 0, 0, 0, [], []
    while waiting:
        i = pick(waiting, tree, order, step)
        prompt, answer, later, since = waiting.pop(i)
        _, hit, ttft = serve(model, tree, prompt, answer)
        found, total = found + hit, total + len(prompt)
        ttfts.append(ttft)
        waits.append(step - since)  # requests served while this one waited
        step += 1
        if later:  # the user reads the answer and sends the next turn
            (new, next_answer), later = later[0], later[1:]
            waiting.append((prompt + answer + new, next_answer, later, step))
    return {"order": order, "budget": budget, "requests": step,
            "prompt_tokens": total, "found": found, "hit_rate": found / total,
            "ttft_ms": statistics.mean(ttfts), "longest_wait": max(waits)}


replay(chat[:2], "arrival order", 10**9)  # warm up

result = {"model": MODEL, "patience": PATIENCE}
for name, chains in [("chat", chat), ("few_shot", few_shot)]:
    rows = [replay(chains, order, budget) for budget in BUDGETS
            for order in ["arrival order", "longest prefix"]]
    if name == "chat":  # in the few-shot queue everybody waits from the start
        rows.append(replay(chains, "longest prefix, patient", BUDGETS[0]))
    print(name + ":", rows[0]["requests"], "requests,", rows[0]["prompt_tokens"], "prompt tokens")
    for r in rows:
        found = str(round(100 * r["hit_rate"])) + "%"
        print(" ", r["budget"], "rows |", r["order"], "| found", found, "| first token",
              round(r["ttft_ms"], 1), "ms | longest wait", r["longest_wait"])
    result[name] = rows

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
