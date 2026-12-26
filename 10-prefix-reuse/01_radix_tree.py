"""The cache index of this chapter on token ids alone: no model, no keys, no values.

Three sequences go into a radix tree. A fourth prompt is looked up in the tree and in an
index of block hashes. Then the tree is asked to shrink while one request is reading it.
"""

import json
from pathlib import Path

from radix_cache import RadixCache

BLOCK = 4  # tokens in one cache block, for the hash index


def add(tree, ids):
    """Look ids up and store whatever part of it is new."""
    path, hit = tree.match(ids)
    if hit < len(ids):
        tree.insert(path, ids[hit:], None)
    return path, hit


def draw(nodes, depth=0):
    for node in nodes:
        print("    " * depth + str(node["tokens"]), "| readers:", node["refs"],
              "| last used at", node["used"])
        draw(node["children"], depth + 1)


def block_keys(ids):
    """One key per full block. Each key folds in the key of the block before it."""
    key = 0
    for start in range(0, len(ids) - BLOCK + 1, BLOCK):
        key = hash((key, tuple(ids[start:start + BLOCK])))
        yield key


tree = RadixCache(budget=100)
stored = [[1, 2, 3, 4, 5, 6, 7, 8], [1, 2, 3, 4, 5, 6, 9, 9], [1, 2, 3, 7, 7]]
for ids in stored:
    add(tree, ids)
print("Three sequences in the tree:", tree.tokens, "tokens stored for",
      sum(len(ids) for ids in stored), "tokens of text")
draw(tree.show())

# The same lookup, two ways.
prompt = [1, 2, 3, 4, 5, 6, 9, 5, 5, 5]
known = {key for ids in stored for key in block_keys(ids)}
blocks = 0
for key in block_keys(prompt):
    if key not in known:
        break
    blocks += 1
_, by_tree, _ = tree.walk(prompt)
print()
print("prompt:", prompt)
print("block hashes find", blocks * BLOCK, "tokens: whole blocks of", BLOCK, "only")
print("the radix tree finds", by_tree, "tokens: the match ends where the prompt differs")

# A request reads the second sequence while the tree has to shrink to 8 tokens.
path, hit = tree.match(stored[1])
tree.pin(path)
before = tree.show()
tree.budget = 8
tree.evict()
print()
print("Shrunk to a budget of 8 tokens while a request reads", stored[1])
draw(tree.show())
after = tree.show()
tree.unpin(path)

result = {"stored": stored, "prompt": prompt, "block": BLOCK, "by_hash": blocks * BLOCK,
          "by_tree": by_tree, "text_tokens": sum(len(ids) for ids in stored),
          "before": before, "after": after, "tokens_after": tree.tokens}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
