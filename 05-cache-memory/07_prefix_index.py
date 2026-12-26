"""Find shared prefixes without being told where they are, and count the prefill they save.

Sixty conversations of several turns, behind three different system prompts, arrive mixed
together. Every prompt repeats the whole conversation so far, so most of it is already in the
cache if the server can find it. Two indexes look for it: hashes of whole blocks, and a radix
tree. Only token ids are handled here: what is counted is prompt tokens that need no prefill.
"""

import json
import random
from pathlib import Path

from prefix_index import BlockHashIndex, RadixTree

BLOCK_SIZE = 16
BUDGETS = [4000, 8000, 16000, 32000, 64000]  # tokens of cache the index may keep

# A tree small enough to read: three sequences that begin alike.
small = RadixTree()
for ids in ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 9, 9], [1, 2, 7]):
    small.insert(ids)
tiny_tree = small.show()


def draw(nodes, depth=0):
    for node in nodes:
        print("    " * depth + str(node["tokens"]))
        draw(node["children"], depth + 1)


print("Three sequences in a radix tree: 1 2 3 4 5 6, 1 2 3 4 9 9 and 1 2 7")
draw(tiny_tree)
print("longest cached prefix of [1, 2, 3, 8]:", small.match([1, 2, 3, 8]), "tokens")

# The workload: (prompt, answer) pairs as lists of token ids, in the order they arrive.
rng = random.Random(0)


def tokens(n):
    return [rng.randrange(50000) for _ in range(n)]


systems = [tokens(700), tokens(450), tokens(300)]
turns = []
for c in range(60):
    history = list(systems[c % 3])
    for turn in range(rng.randint(1, 6)):
        prompt = history + tokens(rng.randint(20, 80))  # everything so far, then a question
        answer = tokens(rng.randint(50, 250))
        turns.append((c, turn, prompt, answer))
        history = prompt + answer
turns.sort(key=lambda t: (t[1], rng.random()))  # conversations take turns, in a mixed order
prompt_tokens = sum(len(prompt) for _, _, prompt, _ in turns)


def replay(index, budget):
    """Serve every turn in order. Returns the prompt tokens that were found in the cache."""
    found = 0
    for _, _, prompt, answer in turns:
        found += index.match(prompt)
        index.insert(prompt + answer)  # after the answer, the whole sequence is in the cache
        index.evict(budget)
    return found


print()
print(len(turns), "requests,", prompt_tokens, "prompt tokens in all")
rows = []
for budget in BUDGETS:
    by_hash = replay(BlockHashIndex(BLOCK_SIZE), budget)
    by_tree = replay(RadixTree(), budget)
    by_hash, by_tree = by_hash / prompt_tokens, by_tree / prompt_tokens
    print("cache of", budget, "tokens: block hashes save", round(100 * by_hash, 1),
          "% of prefill, radix tree", round(100 * by_tree, 1), "%")
    rows.append({"budget": budget, "hash": by_hash, "tree": by_tree})

result = {"block_size": BLOCK_SIZE, "requests": len(turns), "prompt_tokens": prompt_tokens,
          "tiny_tree": tiny_tree, "tiny_match": small.match([1, 2, 3, 8]), "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
