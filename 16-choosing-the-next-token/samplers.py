"""Every way of choosing the next token used in this chapter, in plain PyTorch.

Each function takes scores of shape (B, V): one row per sequence, one number per token of
the vocabulary. The filters return scores of the same shape. A token is removed by setting
its score to -inf, which softmax turns into a probability of exactly 0.
"""

import torch


def greedy(scores):
    """The token with the highest score. No randomness at all."""
    return scores.argmax(-1, keepdim=True)  # (B, 1)


def apply_temperature(scores, T):
    """T below 1 sharpens the distribution, T above 1 flattens it. The order never changes."""
    return scores / T


def keep_top_k(scores, k):
    """Keep the k highest scores of every row and remove the rest."""
    kth = scores.topk(k, dim=-1).values[:, -1:]  # (B, 1): the k-th highest of each row
    return scores.masked_fill(scores < kth, -torch.inf)


def keep_top_p(scores, p):
    """Nucleus: keep the smallest set of tokens whose probabilities add up to at least p."""
    ordered, order = scores.sort(dim=-1, descending=True)  # (B, V), likeliest first
    probs = ordered.softmax(-1)
    above = probs.cumsum(-1) - probs  # probability of everything ranked above each token
    ordered = ordered.masked_fill(above >= p, -torch.inf)  # the set was big enough already
    # Put the surviving scores back where they were before the sort.
    return torch.full_like(scores, -torch.inf).scatter(-1, order, ordered)


def penalise_repeats(scores, seen, penalty):
    """Lower the score of every token already in the sequence. seen: (B, S) token ids."""
    picked = scores.gather(-1, seen)  # (B, S)
    # A score can be negative, so dividing would raise it. Push both signs downward.
    picked = torch.where(picked > 0, picked / penalty, picked * penalty)
    return scores.scatter(-1, seen, picked)


def draw(scores):
    """Turn scores into probabilities and draw one token from them."""
    probs = scores.softmax(-1)  # (B, V), each row adds up to 1
    return torch.multinomial(probs, 1)  # (B, 1)


def filter_scores(scores, seen=None, penalty=1.0, T=1.0, k=0, p=1.0):
    """Every edit, in the order servers apply them. Each one can be switched off."""
    scores = scores.float()  # the model writes 16-bit scores; edit them in 32 bits
    if penalty != 1.0:
        scores = penalise_repeats(scores, seen, penalty)
    if T > 0:
        scores = apply_temperature(scores, T)
    if k > 0:
        scores = keep_top_k(scores, k)
    if p < 1.0:
        scores = keep_top_p(scores, p)
    return scores


def sample(scores, T=1.0, **settings):
    """Edit the scores, then choose. T = 0 means greedy: no draw at all."""
    scores = filter_scores(scores, T=T, **settings)
    return greedy(scores) if T == 0 else draw(scores)
