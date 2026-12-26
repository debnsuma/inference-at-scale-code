"""Output that cannot break its format: mask the scores with a grammar before choosing.

Before every choice, each token the grammar forbids gets a score of -inf. The script
measures how often free sampling breaks the format, and what the mask costs per step when
it is worked out on the spot and when it is looked up in a table built once.
"""

import json
import statistics
import time
from pathlib import Path

import torch
from grammar import DONE, INDEX, START, STATES, compile_table, token_row, walk
from samplers import sample
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
QUESTION = ("Invent a fictional person. Reply with a JSON object holding their name and "
            "their age, and nothing else.")
OFF_TOPIC = "Write a short poem about the sea."
SAMPLES, MAX_STEPS = 16, 40
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()
EOS = tok.convert_tokens_to_ids("<|im_end|>")  # the token that ends the model's turn
V = model.config.vocab_size
vocab = tok.batch_decode([[i] for i in range(len(tok))])  # the text of every token
vocab += [""] * (V - len(vocab))  # ids the tokenizer never uses


def now():
    torch.cuda.synchronize()  # wait for the GPU before reading the clock
    return time.perf_counter() * 1000


start = time.perf_counter()
table = compile_table(vocab, EOS).to(device)  # (states, V): next state, or -1 if forbidden
compile_s = time.perf_counter() - start
print("grammar:", len(STATES), "states *", V, "tokens, compiled in", round(compile_s, 1), "s")


def slow_mask(states):
    """Work the mask out on the spot: walk the vocabulary for every sequence."""
    rows = [token_row(s, vocab, EOS) for s in states.tolist()]
    return torch.tensor(rows, device=device) >= 0  # (B, V)


def fast_mask(states):
    """Look the mask up: one row of the table for every sequence."""
    return table[states] >= 0  # (B, V)


@torch.no_grad()
def generate(question, B, mask=None, T=1.0):
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids.to(device).repeat(B, 1)  # (B, S)
    torch.manual_seed(0)
    states = torch.full((B,), INDEX[START], device=device)  # where each sequence is
    written, log, mask_ms, step_ms = [], [], [], []
    out = model(ids, use_cache=True)
    for _ in range(MAX_STEPS):
        scores = out.logits[:, -1].float()  # (B, V)
        if mask:
            probs = scores[0].softmax(-1)  # what the model wanted, before the mask
            start = now()
            allowed = mask(states)  # (B, V) of True and False
            scores = scores.masked_fill(~allowed, -torch.inf)
            mask_ms.append(now() - start)
            legal = probs[allowed[0]].sum().item()  # what it gave to legal tokens
        next_id = sample(scores, T=T)  # (B, 1)
        if mask:
            log.append({"allowed": int(allowed[0].sum()), "legal_mass": legal,
                        "token": vocab[next_id[0].item()]})
            states = table[states, next_id[:, 0]]  # the grammar moves with the token
        written.append(next_id)
        start = now()
        out = model(next_id, cache=out.cache, use_cache=True)
        step_ms.append(now() - start)
    texts = []
    for row in torch.cat(written, dim=1).tolist():  # (B, MAX_STEPS)
        row = row[:row.index(EOS)] if EOS in row else row  # stop at the end of the turn
        texts.append(tok.decode(row))
    return {"texts": texts, "log": log, "step_ms": statistics.median(step_ms[2:]),
            "mask_ms": statistics.median(mask_ms[2:]) if mask else 0.0}


def valid_json(text):
    """Does it parse, with a text name and a whole-number age and nothing else?"""
    try:
        person = json.loads(text)
        return (set(person) == {"name", "age"} and isinstance(person["name"], str)
                and type(person["age"]) is int)  # not true or false, which Python counts as int
    except (ValueError, TypeError):
        return False


def report(name, run):
    run["parse"] = sum(valid_json(t) for t in run["texts"])
    run["match"] = sum(walk(START, t) == DONE for t in run["texts"])
    print()
    print(name)
    print("  first sample:", repr(run["texts"][0][:70]))
    print("  parse as the object asked for:", run["parse"], "of", len(run["texts"]),
          "| match the grammar exactly:", run["match"], "of", len(run["texts"]))
    return run


generate(QUESTION, 2, fast_mask)  # warm up
free = report("free sampling, T = 1", generate(QUESTION, SAMPLES))
held = report("the same with the mask, T = 1", generate(QUESTION, SAMPLES, fast_mask))
slow = report("greedy, mask worked out every step", generate(QUESTION, 1, slow_mask, T=0))
fast = report("greedy, mask looked up in the table", generate(QUESTION, 1, fast_mask, T=0))
poem = report("asked for a poem, held to the grammar", generate(OFF_TOPIC, 1, fast_mask, T=0))
assert slow["texts"] == fast["texts"]  # two ways to the same mask

print()
print("one decode step, 1 sequence:", round(fast["step_ms"], 1), "ms")
print("  mask worked out on the spot:", round(slow["mask_ms"], 1), "ms per step")
print("  mask looked up in the table:", round(fast["mask_ms"], 3), "ms per step")
print("one decode step,", SAMPLES, "sequences:", round(held["step_ms"], 1), "ms")
print("  mask looked up in the table:", round(held["mask_ms"], 3), "ms per step")
steps = [s for s in fast["log"] if s["token"] != vocab[EOS]]
narrow = sum(s["allowed"] <= 3 for s in steps)
print("steps where the grammar left at most 3 tokens to choose from:", narrow, "of", len(steps))

result = {"model": MODEL, "states": len(STATES), "vocabulary": V, "compile_s": compile_s,
          "table_bytes": table.numel() * table.element_size(), "samples": SAMPLES,
          "free": free, "held": held, "slow": slow, "fast": fast, "poem": poem,
          "narrow_steps": narrow, "content_steps": len(steps)}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
