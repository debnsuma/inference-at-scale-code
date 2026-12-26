"""Generate an answer one token at a time and time every token.

Two numbers describe what the user feels:
    time to first token (TTFT): the wait before anything appears
    time per output token (TPOT): the rhythm of the text after that
"""

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
QUESTION = "In two sentences, why is the sky blue?"
MAX_NEW_TOKENS = 64

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to("cuda").eval()


def now():
    torch.cuda.synchronize()  # GPU calls return early: wait for the work before reading the clock
    return time.perf_counter() * 1000


text = tok.apply_chat_template([{"role": "user", "content": QUESTION}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt").input_ids.to("cuda")

times, pieces = [], []
with torch.no_grad():
    model(ids[:, :4])  # warm up, so one-time setup is not counted

    # Prefill: the whole prompt goes through the model in one pass.
    start = now()
    out = model(ids, use_cache=True)
    for _ in range(MAX_NEW_TOKENS):
        times.append(now() - start)
        next_id = out.logits[:, -1].argmax(-1, keepdim=True)  # greedy: take the likeliest
        if next_id.item() == tok.eos_token_id:
            break
        piece = tok.decode(next_id[0])
        pieces.append(piece)
        print(piece, end="", flush=True)
        # Decode: one new token in, the rest comes from the cache.
        start = now()
        out = model(next_id, cache=out.cache, use_cache=True)

ttft = times[0]
tpot = sum(times[1:]) / len(times[1:])
print("\n")
print("prompt tokens:", ids.shape[1])
print("time to first token:", round(ttft, 1), "ms")
print("time per output token:", round(tpot, 1), "ms, or", round(1000 / tpot), "tokens per second")
print("whole answer:", round(sum(times)), "ms for", len(pieces), "tokens")

result = {"model": MODEL, "question": QUESTION, "prompt_tokens": ids.shape[1],
          "output_tokens": len(pieces), "ttft_ms": ttft, "tpot_ms": tpot, "token_ms": times,
          "answer": "".join(pieces)}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
