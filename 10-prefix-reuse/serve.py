"""Answer one request, computing only the part of the prompt the tree does not hold."""

import time

import torch
from radix_cache import rows
from transformers import DynamicCache


def now():
    if torch.cuda.is_available():
        torch.cuda.synchronize()  # wait for the GPU before reading the clock
    return time.perf_counter() * 1000


@torch.no_grad()
def serve(model, tree, prompt, answer=()):
    """prompt and answer are lists of token ids. Returns the first token the model chose, how
    many prompt tokens were found in the tree, and the time to that first token in ms.

    The answer is given, not generated. Its tokens go through the model in one pass, which
    leaves the same rows in the cache as decoding them one by one and keeps a replay short.
    """
    start = now()
    # The longest cached prefix. Pin it: nobody may evict it while this request needs it.
    path, hit = tree.match(prompt)
    tree.pin(path)
    # The last token always runs, because its output is the answer.
    reuse = min(hit, len(prompt) - 1)
    rest = torch.tensor([prompt[reuse:]], device=model.device)  # (1, S - reuse)
    if reuse:
        past = DynamicCache(tree.gather(path, reuse))  # (1, H_kv, reuse, d)
        out = model(rest, cache=past, use_cache=True)  # prefill only the rest
    else:
        out = model(rest, use_cache=True)  # nothing cached
    first = out.logits[0, -1].argmax().item()
    ttft = now() - start

    # The tokens of the answer leave rows in the cache as well.
    if answer:
        ids = torch.tensor([list(answer)], device=model.device)
        out = model(ids, cache=out.cache, use_cache=True)
    # Keep the rows the tree does not hold yet: (1, H_kv, S + A, d), from row `hit` on.
    full = [(layer.keys, layer.values) for layer in out.cache.layers]
    new = (list(prompt) + list(answer))[hit:]
    if new:
        tree.evict(room=len(new))  # least recently used leaves first
        tree.insert(path, new, rows(full, hit, hit + len(new)))
    tree.unpin(path)
    tree.evict()  # a pinned path may have forced the tree over its budget
    return first, hit, ttft
