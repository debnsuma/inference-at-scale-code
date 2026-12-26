"""What each sampler does to the distribution of a real model.

Two prompts: one where the model is nearly sure of the next token, one where many tokens
are plausible. The same filters behave very differently on the two.
"""

import json
from pathlib import Path

import torch
from samplers import apply_temperature, keep_top_k, keep_top_p
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "Qwen/Qwen3-1.7B"
PROMPTS = {"sure": "Thank you very",
           "open": "Once upon a time, there was a"}
TEMPERATURES = [0.5, 1.0, 1.5]
K, P = 10, 0.9
device = "cuda" if torch.cuda.is_available() else "cpu"

tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(device).eval()

result = {"model": MODEL, "k": K, "p": P, "prompts": {}}
for name, prompt in PROMPTS.items():
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)  # (1, S)
    with torch.no_grad():
        scores = model(ids).logits[:, -1].float()  # (1, V): only the last row is needed
    V = scores.shape[-1]
    probs = scores.softmax(-1)
    top = probs[0].topk(40)  # the 40 likeliest tokens, for the figures
    words = [tok.decode(i) for i in top.indices[:10]]
    print()
    print("prompt:", repr(prompt), "| V =", V)

    by_T = {}
    for T in TEMPERATURES:
        p_T = apply_temperature(scores, T).softmax(-1)[0]
        entropy = -(p_T * p_T.clamp_min(1e-30).log2()).sum().item()  # in bits
        by_T[str(T)] = {"probs": p_T[top.indices[:10]].tolist(), "entropy_bits": entropy}
        print("T =", T, "| top token", repr(words[0]), round(p_T[top.indices[0]].item(), 3),
              "| entropy", round(entropy, 2), "bits")

    kept_k = keep_top_k(scores, K)
    kept_p = keep_top_p(scores, P)
    k_mass = probs[kept_k > -torch.inf].sum().item()  # probability the k tokens held
    nucleus = int((kept_p > -torch.inf).sum())  # how many tokens the nucleus holds
    p_mass = probs[kept_p > -torch.inf].sum().item()
    print("top-k with k =", K, "keeps", K, "tokens holding", round(k_mass, 3), "of the probability")
    print("top-p with p =", P, "keeps", nucleus, "tokens holding", round(p_mass, 3))

    result["prompts"][name] = {
        "prompt": prompt, "vocabulary": V, "words": words, "sorted_probs": top.values.tolist(),
        "by_temperature": by_T, "top_k_mass": k_mass, "nucleus_size": nucleus,
        "nucleus_mass": p_mass, "above_1_in_1000": int((probs > 0.001).sum())}

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
