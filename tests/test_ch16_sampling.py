"""Chapter 16: the samplers, the beam step and the grammar masks, checked on small cases."""

import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "16-choosing-the-next-token"))

from beams import blocks_held, expand  # noqa: E402
from grammar import DONE, INDEX, START, STATES, compile_table, token_row, walk  # noqa: E402
from samplers import (  # noqa: E402
    apply_temperature,
    filter_scores,
    greedy,
    keep_top_k,
    keep_top_p,
    penalise_repeats,
    sample,
)


def scores(B=3, V=50, seed=0):
    return torch.randn(B, V, generator=torch.Generator().manual_seed(seed)) * 3


def test_temperature_keeps_the_order_and_changes_the_spread():
    s = scores()
    for T in (0.5, 1.5):
        assert torch.equal(apply_temperature(s, T).argsort(-1), s.argsort(-1))
    top = [apply_temperature(s, T).softmax(-1).max(-1).values for T in (0.5, 1.0, 1.5)]
    assert (top[0] > top[1]).all() and (top[1] > top[2]).all()


def test_top_k_keeps_exactly_k():
    s = scores()
    kept = keep_top_k(s, 7)
    assert ((kept > -torch.inf).sum(-1) == 7).all()
    assert torch.equal(kept.argmax(-1), s.argmax(-1))
    assert torch.equal(kept[kept > -torch.inf], s[kept > -torch.inf])  # survivors are untouched


def test_top_p_keeps_the_smallest_set_that_reaches_p():
    s, p = scores(), 0.8
    kept = keep_top_p(s, p) > -torch.inf
    probs = s.softmax(-1)
    for b in range(s.shape[0]):
        mass = probs[b][kept[b]].sum()
        assert mass >= p - 1e-6
        assert mass - probs[b][kept[b]].min() < p  # dropping the smallest falls short of p
        assert probs[b][kept[b]].min() >= probs[b][~kept[b]].max()  # the likeliest are kept


def test_top_p_on_a_hand_made_row():
    s = torch.tensor([[0.5, 0.3, 0.15, 0.05]]).log()
    assert (keep_top_p(s, 0.7) > -torch.inf).tolist() == [[True, True, False, False]]
    assert (keep_top_p(s, 0.85) > -torch.inf).tolist() == [[True, True, True, False]]


def test_repetition_penalty_lowers_seen_tokens_of_either_sign():
    s = torch.tensor([[2.0, -2.0, 1.0, -1.0]])
    out = penalise_repeats(s, torch.tensor([[0, 1]]), 2.0)
    assert torch.allclose(out, torch.tensor([[1.0, -4.0, 1.0, -1.0]]), atol=1e-6)


def test_sample_with_temperature_zero_is_greedy_and_filters_bound_the_draw():
    s = scores(B=4, V=200)
    assert torch.equal(sample(s, T=0), greedy(s))
    torch.manual_seed(0)
    allowed = keep_top_k(s, 5) > -torch.inf
    for _ in range(50):
        pick = sample(s, T=1.3, k=5)
        assert allowed.gather(-1, pick).all()


def test_beam_expand_with_enough_beams_matches_brute_force():
    V, steps, W = 4, 3, 16  # 16 beams hold every two-token prefix, so the search is exhaustive
    g = torch.Generator().manual_seed(1)
    table = torch.randn(V, V, generator=g).log_softmax(-1)  # next-token log-probs given the last
    first = torch.randn(V, generator=g).log_softmax(-1)
    best = max(first[a] + table[a, b] + table[b, c]
               for a, b, c in itertools.product(range(V), repeat=steps))
    logp, total, seqs = first[None], torch.zeros(1), torch.zeros(1, 0, dtype=torch.long)
    for _ in range(steps):
        parent, token, total = expand(logp, total, W)
        seqs = torch.cat([seqs[parent], token[:, None]], dim=1)
        logp = table[token]
    assert torch.allclose(total[0], best, atol=1e-5)
    assert (total[:-1] >= total[1:]).all()  # best beam first


def test_blocks_held_counts_shared_blocks_once():
    # prompt of 4 tokens, blocks of 4: block 0 is the prompt, block 1 the written tokens
    assert blocks_held([[1, 2], [1, 3]], 4, 4) == (4, 3)
    assert blocks_held([[1, 2], [1, 2]], 4, 4) == (4, 2)
    # prompt of 2: block 0 holds the prompt and two written tokens
    assert blocks_held([[1, 2, 5], [1, 2, 6]], 2, 4) == (4, 3)
    assert blocks_held([[1, 9, 5], [1, 2, 5]], 2, 4) == (4, 4)


def test_grammar_accepts_and_rejects():
    assert walk(START, '{"name": "Ada Lovelace", "age": 36}') == DONE
    assert walk(START, '{"name": "Ada", "age": 7}') == DONE
    for bad in ('{"name": "", "age": 36}', '{"name": "Ada", "age": 1234}',
                '{"name": "Ada", "age": }', '{"name":"Ada", "age": 3}',
                '{"name": "Ada", "age": 36} ', '{"name": "Ada3", "age": 36}'):
        assert walk(START, bad) != DONE
    assert walk(START, '{"name": "Ad') is not None  # a legal beginning is not yet complete


def test_table_agrees_with_walking_and_any_legal_path_ends_valid():
    vocab = ['{"', "name", '": "', '"', ", ", '"age": ', "Ada", " ", "3", "36", "}", "x!", "",
             '", "age": ', '{"name": "', "<eos>", "A", '6}', ":", "age"]
    eos = vocab.index("<eos>")
    table = compile_table(vocab, eos)
    assert table.shape == (len(STATES), len(vocab))
    for s in range(len(STATES)):
        assert table[s].tolist() == token_row(s, vocab, eos)
    assert (table[:, vocab.index("")] == -1).all() and (table[:, vocab.index("x!")] == -1).all()
    assert (table[:, eos] >= 0).nonzero().flatten().tolist() == [INDEX[DONE]]
    g = torch.Generator().manual_seed(0)
    for _ in range(20):  # random legal choices always spell an object the grammar accepts
        s, text = INDEX[START], ""
        for _ in range(60):
            legal = (table[s] >= 0).nonzero().flatten()
            pick = legal[torch.randint(len(legal), (1,), generator=g)].item()
            if pick == eos:
                break
            text, s = text + vocab[pick], table[s, pick].item()
        assert walk(START, text) == DONE


def test_filter_scores_applies_temperature_before_top_p():
    s = scores(B=2, V=300)
    cold = (filter_scores(s, T=0.5, p=0.9) > -torch.inf).sum(-1)
    hot = (filter_scores(s, T=2.0, p=0.9) > -torch.inf).sum(-1)
    assert (hot > cold).all()  # flatter probabilities need more tokens to reach p
    assert torch.equal(filter_scores(s), s)  # every edit switched off changes nothing
