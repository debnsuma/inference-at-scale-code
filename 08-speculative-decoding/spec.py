"""Speculative decoding, written out in full.

A small draft model guesses a few tokens ahead. The large target model checks all of the
guesses in one pass and keeps the longest run it agrees with. Both models carry a KV cache,
and after a wrong guess both caches are rolled back to the last token that was kept.

Shapes use the book's letters: B batch, H heads, S tokens so far, d head width, V vocabulary.
"""

import time

import torch


def now():
    """Milliseconds on the clock, read only after the GPU has finished its queued work."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() * 1000


def rollback(cache, length):
    """Make a KV cache forget every token after the first `length`.

    A cache row belongs to one token and depends only on the tokens before it, so the rows
    of the tokens we keep are still exactly right. Only the rows after them are dropped.
    """
    for layer in cache.layers:
        layer.keys = layer.keys[:, :, :length]  # (B, H, S, d) -> (B, H, length, d)
        layer.values = layer.values[:, :, :length]


@torch.no_grad()
def greedy_decode(model, ids, new_tokens):
    """The target model on its own: one pass, one token. Returns tokens and ms per pass."""
    cache = model(ids[:, :-1], use_cache=True).cache  # prefill all but the newest token
    newest, tokens, pass_ms = ids[:, -1:], [], []
    for _ in range(new_tokens):
        t0 = now()
        out = model(newest, cache=cache, use_cache=True)  # 1 token in
        newest = out.logits[:, -1].argmax(-1, keepdim=True)  # 1 token out
        tokens.append(newest.item())
        pass_ms.append(now() - t0)
    return tokens, pass_ms


@torch.no_grad()
def speculative_greedy(target, draft, ids, new_tokens, k):
    """Greedy speculative decoding: the draft proposes k tokens, the target checks them.

    Returns the tokens the target would write alone, and one record per round.
    """
    prompt_len = ids.shape[1]
    # Both caches hold every committed token except the newest, which is the next input.
    t_cache = target(ids[:, :-1], use_cache=True).cache
    d_cache = draft(ids[:, :-1], use_cache=True).cache
    d_len = prompt_len - 1  # how many tokens the draft's cache covers
    tokens, rounds = ids, []
    goal = prompt_len + new_tokens

    while tokens.shape[1] < goal:
        S = tokens.shape[1]
        t0 = now()

        # Draft: k cheap passes, each fed
        # its own guess. It starts from
        # what it has not read yet.
        guess = tokens[:, d_len:]
        proposal = []
        for _ in range(k):
            out = draft(guess, cache=d_cache, use_cache=True)
            guess = out.logits[:, -1].argmax(-1, keepdim=True)
            proposal.append(guess)
        proposal = torch.cat(proposal, dim=1)  # (1, k)
        t1 = now()

        # Target: one pass over the
        # newest token and all k guesses.
        inputs = torch.cat([tokens[:, -1:], proposal], dim=1)
        out = target(inputs, cache=t_cache, use_cache=True)
        choice = out.logits[0].argmax(-1)
        # Keep guesses up to the first
        # one the target disagrees with.
        agree = (choice[:k] == proposal[0]).long()
        n = int(agree.cumprod(0).sum())
        t2 = now()

        # Commit the n kept guesses and
        # one token from the target:
        # its correction, or the token
        # after the last guess.
        own = choice[n:n + 1].unsqueeze(0)
        tokens = torch.cat([tokens, proposal[:, :n], own], dim=1)

        # Roll back: drop the cache rows
        # of the discarded guesses.
        rollback(t_cache, S + n)
        d_len = min(S + k - 1, S + n)
        rollback(d_cache, d_len)

        rounds.append({"proposed": proposal[0].tolist(), "target": choice.tolist(),
                       "accepted": n, "draft_ms": t1 - t0, "verify_ms": t2 - t1})

    return tokens[0, prompt_len:goal].tolist(), rounds


def acceptance_rate(rounds, k):
    """Of the guesses the target actually judged, the share it kept.

    In a round with a rejection the target judged the kept guesses and the first wrong one.
    The guesses after that were never judged.
    """
    kept = sum(r["accepted"] for r in rounds)
    rejected = sum(r["accepted"] < k for r in rounds)
    return kept / (kept + rejected)


def expected_tokens(alpha, k):
    """Tokens written per round if each guess is accepted with probability alpha.

    1 + alpha + alpha**2 + ... + alpha**k. The target's own token always counts,
    and guess number i survives only if all i guesses up to it were right.
    """
    return sum(alpha ** i for i in range(k + 1))


def expected_speedup(alpha, k, cost_ratio, verify_ratio=1.0):
    """Speed-up over the target alone. A round costs k draft passes and one target pass.

    cost_ratio: time of a draft pass / time of a one-token target pass.
    verify_ratio: time of the target's pass over k + 1 tokens / its one-token pass.
    """
    return expected_tokens(alpha, k) / (k * cost_ratio + verify_ratio)


def speculative_token(p, q, n, gen):
    """Draw n tokens by the accept-or-resample rule. p is the target's distribution over the
    vocabulary, q the draft's, both of shape (V,). Returns the tokens and which were accepted.
    """
    x = torch.multinomial(q, n, replacement=True, generator=gen)  # the draft's guesses
    accept = torch.rand(n, generator=gen) < (p[x] / q[x]).clamp(max=1.0)
    residual = (p - q).clamp(min=0.0)  # where the target wants more than the draft gave
    if residual.sum() == 0:  # p equals q, so nothing is ever rejected
        return x, accept
    residual = residual / residual.sum()
    fix = torch.multinomial(residual, n, replacement=True, generator=gen)
    return torch.where(accept, x, fix), accept


def speculative_sample_round(p_next, q_next, prefix, k, gen):
    """One round of speculative sampling. p_next(tokens) and q_next(tokens) return the
    target's and the draft's distribution for the next token. Returns the tokens written.
    """
    guesses = []
    for _ in range(k):  # the draft samples k tokens, each from its own distribution
        q = q_next(prefix + guesses)
        guesses.append(int(torch.multinomial(q, 1, generator=gen)))
    written = []
    for x in guesses:  # the target judges them in order
        p, q = p_next(prefix + written), q_next(prefix + written)
        if torch.rand((), generator=gen) < min(1.0, float(p[x] / q[x])):
            written.append(x)
            continue
        residual = (p - q).clamp(min=0.0)
        written.append(int(torch.multinomial(residual / residual.sum(), 1, generator=gen)))
        return written  # everything after a rejection is discarded
    p = p_next(prefix + written)  # every guess survived: one more token, from the target
    written.append(int(torch.multinomial(p, 1, generator=gen)))
    return written


def lookup_guess(tokens, k, ngram=3):
    """Guess without a model, by copying. Find the most recent earlier place where the last
    `ngram` tokens of the text occurred, and propose the tokens that followed them there.
    Returns between 0 and k tokens, shape (1, m).
    """
    seq = tokens[0].tolist()
    tail = seq[-ngram:]
    for start in range(len(seq) - ngram - 1, -1, -1):  # newest match first
        if seq[start:start + ngram] == tail:
            return tokens[:, start + ngram:start + ngram + k]
    return tokens[:, :0]  # nothing to copy: the round is an ordinary decode step


@torch.no_grad()
def lookup_greedy(target, ids, new_tokens, k, ngram=3):
    """Speculative decoding with copied guesses. One model, one cache, same verification."""
    prompt_len = ids.shape[1]
    cache = target(ids[:, :-1], use_cache=True).cache
    tokens, rounds = ids, []
    goal = prompt_len + new_tokens

    while tokens.shape[1] < goal:
        S = tokens.shape[1]
        t0 = now()
        proposal = lookup_guess(tokens, k, ngram)  # (1, m)
        m = proposal.shape[1]
        inputs = torch.cat([tokens[:, -1:], proposal], dim=1)  # (1, m + 1)
        out = target(inputs, cache=cache, use_cache=True)
        choice = out.logits[0].argmax(-1)
        agree = (choice[:m] == proposal[0]).long()
        n = int(agree.cumprod(0).sum())
        tokens = torch.cat([tokens, proposal[:, :n], choice[n:n + 1].unsqueeze(0)], dim=1)
        rollback(cache, S + n)
        rounds.append({"proposed": m, "accepted": n, "ms": now() - t0})

    return tokens[0, prompt_len:goal].tolist(), rounds


def kind_of_work(op):
    """Sort a PyTorch operation, by its name, into one of four kinds of work in a pass."""
    if "attention" in op:
        return "attention"
    if op in ("aten::mm", "aten::addmm", "aten::bmm"):
        return "matrix multiplications"
    if op in ("aten::copy_", "aten::cat"):
        return "copying"
    return "everything else"
