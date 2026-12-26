"""Answer one request, computing only the part of the prompt the tree does not hold."""

import time

import torch
from radix_cache import rows
from transformers import DynamicCache


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # wait for the GPU before reading the clock
    return time.perf_counter() * 1000


def run(model, tokens, past=None):
    """One pass of the model over `tokens`, behind the cached rows in `past`."""
    ids = torch.tensor([list(tokens)], device=model.device)  # (1, T)
    return model(ids, cache=past, use_cache=True)


@torch.no_grad()
def serve(model, tree, prompt, answer=()):
    """prompt and answer are lists of token ids. Returns the first token the model chose, how
    many prompt tokens were found in the tree, and the time to that first token in ms.

    The answer is given, not generated. Its tokens go through the model in one pass, which
    leaves the same rows in the cache as decoding them one by one and keeps a replay short.
    """
    start = now()
    # The longest cached prefix. Pin it: nobody
    # may evict it while this request runs.
    path, hit = tree.match(prompt)
    tree.pin(path)
    # The last token always runs: its output
    # is the first token of the answer.
    reuse = min(hit, len(prompt) - 1)
    past = None
    if reuse:  # per layer: (1, H_kv, reuse, d)
        joined = tree.gather(path, reuse)
        past = DynamicCache(joined)
    # Prefill only the rest of the prompt.
    out = run(model, prompt[reuse:], past)
    first = out.logits[0, -1].argmax().item()
    ttft = now() - start

    if answer:  # its tokens leave rows as well
        out = run(model, answer, out.cache)
    # Keep the rows the tree does not hold yet:
    # row `hit` onwards of (1, H_kv, S + A, d).
    full = [(layer.keys, layer.values)
            for layer in out.cache.layers]
    new = (list(prompt) + list(answer))[hit:]
    if new:
        # Least recently used leaves go first.
        tree.evict(room=len(new))
        kept = rows(full, hit, hit + len(new))
        tree.insert(path, new, kept)
    tree.unpin(path)
    # A pinned path may have pushed the tree
    # over its budget.
    tree.evict()
    return first, hit, ttft
