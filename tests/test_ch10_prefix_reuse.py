"""CPU checks for chapter 10: the radix tree finds, keeps and forgets the right rows, and a
prompt answered from reused rows gets the same answer as one computed from scratch."""

import random
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, Qwen3Config

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "10-prefix-reuse"))

from radix_cache import RadixCache  # noqa: E402
from serve import serve  # noqa: E402


def fake_rows(ids):
    """Stand-in keys and values, two layers, whose rows spell the token ids they belong to."""
    K = torch.tensor(ids, dtype=torch.float32).reshape(1, 1, -1, 1)
    return [(K.clone(), -K.clone()), (K + 0.5, K - 0.5)]


def store(tree, ids):
    path, hit = tree.match(ids)
    if hit < len(ids):
        tree.insert(path, ids[hit:], fake_rows(ids[hit:]))
    return hit


def longest_prefix(ids, stored):
    best = 0
    for other in stored:
        n = 0
        while n < len(ids) and n < len(other) and ids[n] == other[n]:
            n += 1
        best = max(best, n)
    return best


def test_match_is_the_longest_prefix_to_the_token():
    rng = random.Random(1)
    tree, stored = RadixCache(budget=10**9), []
    for _ in range(300):
        ids = [rng.randrange(3) for _ in range(rng.randint(1, 12))]
        assert tree.walk(ids)[1] == longest_prefix(ids, stored)
        assert store(tree, ids) == longest_prefix(ids, stored)
        stored.append(ids)
    # every shared beginning is stored once: the tree holds one row per distinct prefix
    assert tree.tokens == len({tuple(ids[:n]) for ids in stored for n in range(1, len(ids) + 1)})
    assert tree.tokens == sum(len(node.tokens) for node in tree.nodes())


def test_rows_follow_their_tokens_through_every_split():
    rng = random.Random(2)
    tree, stored = RadixCache(budget=10**9), []
    for _ in range(200):
        ids = [rng.randrange(4) for _ in range(rng.randint(1, 10))]
        store(tree, ids)
        stored.append(ids)
    for ids in stored:
        path, hit = tree.match(ids)
        assert hit == len(ids)
        (K0, V0), (K1, V1) = tree.gather(path, hit)
        want = torch.tensor(ids, dtype=torch.float32)
        assert torch.equal(K0.flatten(), want) and torch.equal(V0.flatten(), -want)
        assert torch.equal(K1.flatten(), want + 0.5) and torch.equal(V1.flatten(), want - 0.5)
        assert torch.equal(tree.gather(path, hit - 1)[0][0].flatten(), want[:-1])


def test_eviction_takes_the_least_recently_used_leaf_and_respects_the_budget():
    tree = RadixCache(budget=10**9)
    for ids in ([1, 2, 3, 4], [1, 2, 5, 6], [7, 8, 9]):
        store(tree, ids)
    tree.match([1, 2, 3, 4])  # the oldest sequence is used again
    tree.budget = 7
    tree.evict()
    assert tree.tokens == 7
    assert tree.walk([1, 2, 5, 6])[1] == 2  # its leaf was the least recently used
    assert tree.walk([1, 2, 3, 4])[1] == 4 and tree.walk([7, 8, 9])[1] == 3
    tree.evict(room=3)  # room for three more tokens
    assert tree.tokens == 4 and tree.walk([7, 8, 9])[1] == 0
    tree.budget = 0
    tree.evict()  # leaves first, then what they hung from
    assert tree.tokens == 0 and not tree.root.children


def test_a_pinned_path_is_never_evicted():
    tree = RadixCache(budget=10**9)
    for ids in ([1, 2, 3, 4], [1, 2, 5, 6], [7, 8, 9]):
        store(tree, ids)
    path, hit = tree.match([1, 2, 3, 4])
    tree.pin(path)
    tree.budget = 0
    tree.evict()
    assert tree.tokens == 4 and tree.walk([1, 2, 3, 4])[1] == 4
    tree.unpin(path)
    tree.evict()
    assert tree.tokens == 0


def tiny_model():
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    return AutoModelForCausalLM.from_config(cfg).eval()


def test_reused_rows_give_the_same_answer_as_a_full_prefill():
    model, rng = tiny_model(), random.Random(3)
    tree = RadixCache(budget=10**9)
    system = [rng.randrange(200) for _ in range(30)]
    history = system + [rng.randrange(200) for _ in range(9)]
    for turn in range(4):
        answer = [rng.randrange(200) for _ in range(7)]
        first, hit, _ = serve(model, tree, history, answer)
        assert hit == (0 if turn == 0 else len(history) - 9)  # all but the new question
        with torch.no_grad():
            plain = model(torch.tensor([history + answer]), use_cache=True)
        assert first == plain.logits[0, len(history) - 1].argmax().item()
        path, n = tree.match(history + answer)
        assert n == len(history) + len(answer)
        for (K, V), layer in zip(tree.gather(path, n), plain.cache.layers, strict=True):
            assert torch.allclose(K, layer.keys, atol=1e-5, rtol=1e-4)
            assert torch.allclose(V, layer.values, atol=1e-5, rtol=1e-4)
        history = history + answer + [rng.randrange(200) for _ in range(9)]
    # a second conversation behind the same system prompt reuses exactly the system prompt
    other = system + [rng.randrange(200) for _ in range(9)]
    assert serve(model, tree, other)[1] >= len(system)
    # a prompt that is cached in full still runs its last token and gets the same answer
    again, hit, _ = serve(model, tree, other)
    assert hit == len(other) and again == serve(model, RadixCache(10**9), other)[0]


def test_a_small_budget_changes_the_speed_but_never_the_answer():
    model, rng = tiny_model(), random.Random(4)
    prefixes = [[rng.randrange(200) for _ in range(20)] for _ in range(3)]
    prompts = [prefixes[i % 3] + [rng.randrange(200) for _ in range(5)] for i in range(12)]
    small, big = RadixCache(budget=30), RadixCache(budget=10**9)
    for prompt in prompts:
        a, hit_small, _ = serve(model, small, prompt, [1, 2, 3])
        b, hit_big, _ = serve(model, big, prompt, [1, 2, 3])
        assert a == b and hit_small <= hit_big
        assert small.tokens <= 30
    assert big.tokens == 3 * 20 + 12 * 8
