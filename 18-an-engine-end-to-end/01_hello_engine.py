"""Three people ask a question at almost the same moment. One engine answers all three,
and each of them sees their own answer arrive a token at a time."""

import json
import textwrap
from pathlib import Path

import torch
from engine import Engine, Request
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
QUESTIONS = ["In one sentence, why is the sky blue?",
             "Name three prime numbers.",
             "In one sentence, what does a cache do?"]
GAP = 0.05  # seconds between one question arriving and the next
SHOWN = 5  # pieces of each answer to print as they stream

device = "cuda" if torch.cuda.is_available() else "cpu"
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()

engine = Engine(model, blocks=64, block=16, token_budget=256)
engine.forward([Request(-1, 0, torch.zeros(8, dtype=torch.long, device=device), 1,
                        addr=engine.every)], 8)  # warm up


def stream(request, token):
    """The streamer: a server would write the piece to the user's connection. This one
    prints the first few pieces of each answer, with the engine's clock."""
    if len(request.tokens) <= SHOWN:
        print(round(engine.now * 1000), "ms  user", request.rid, repr(tok.decode([token])))


requests = []
for i, question in enumerate(QUESTIONS):
    text = tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt").input_ids[0].to(device)
    requests.append(Request(i, i * GAP, ids, 48, stop=tok.eos_token_id, on_token=stream))
    engine.submit(requests[-1])

engine.run()

print()
answers = []
for r, question in zip(requests, QUESTIONS, strict=True):
    answers.append(tok.decode(r.tokens, skip_special_tokens=True))
    print("user", r.rid, "asked:", question)
    print(textwrap.fill("  answer: " + answers[-1], 90, subsequent_indent="    "))
    print("  first token after", round((r.times[0] - r.arrival) * 1000), "ms,",
          len(r.tokens), "tokens")
print("steps of the engine:", len(engine.trace))

result = {"model": MODEL, "questions": QUESTIONS, "answers": answers,
          "ttft_ms": [(r.times[0] - r.arrival) * 1000 for r in requests],
          "tokens": [len(r.tokens) for r in requests], "steps": len(engine.trace)}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
