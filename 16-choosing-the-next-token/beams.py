"""The three pieces of beam search that are not the model.

A beam is one candidate continuation. W beams are W rows of a batch: W rows of scores come
out of every pass, and W rows of keys and values sit in the KV cache.
"""


def expand(logp, total, W):
    """Choose the W best one-token extensions of the current beams.

    logp: (W_now, V) log-probabilities of the next token after each beam
    total: (W_now,) log-probability of each beam so far
    Returns, for each of the W new beams: the beam it extends, the token it adds, its score.
    """
    V = logp.shape[-1]
    candidates = (total[:, None] + logp).flatten()  # every beam with every token
    total, flat = candidates.topk(min(W, len(candidates)))  # the first step has 1 beam
    return flat // V, flat % V, total  # parent, token, total: each (W,)


def reorder(cache, parent):
    """Give new beam i the keys and values of the beam it extends. This copies every row."""
    for layer in cache.layers:
        layer.keys = layer.keys[parent]  # (W, H_kv, S, d)
        layer.values = layer.values[parent]


def cache_bytes(cache):
    return sum(t.numel() * t.element_size()
               for layer in cache.layers for t in (layer.keys, layer.values))


def blocks_held(seqs, prompt_len, block):
    """Count cache blocks of `block` tokens: one private copy per beam, or identical ones shared.

    seqs: one list of written tokens per beam. Two beams hold the same keys and values in a
    block exactly when every token up to the end of that block is the same for both.
    """
    S = prompt_len + len(seqs[0])
    per_beam = -(-S // block)  # blocks that cover S tokens, rounded up
    distinct = set()
    for written in seqs:
        for j in range(per_beam):
            end = min((j + 1) * block, S) - prompt_len  # written tokens up to this block's end
            distinct.add((j, tuple(written[:max(end, 0)])))
    return len(seqs) * per_beam, len(distinct)
