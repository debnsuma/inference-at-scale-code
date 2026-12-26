"""Why the order of service matters, on six requests and a cache with room for one prefix.

Three requests begin with prefix A and three with prefix B, and they arrive alternately.
Token ids only: what is counted is how many prompt tokens are found in the tree.
"""

import json
from pathlib import Path

from radix_cache import RadixCache

A, B = [1] * 8, [2] * 8  # two prefixes of 8 tokens (the values do not matter, only equality)
REQUESTS = [("A1", A + [11, 11]), ("B1", B + [21, 21]), ("A2", A + [12, 12]),
            ("B2", B + [22, 22]), ("A3", A + [13, 13]), ("B3", B + [23, 23])]
BUDGET = 12  # room for one prefix and two questions


def pick(waiting, tree, order):
    """Which waiting request to serve next."""
    if order == "first come, first served":
        return 0  # the one that has waited longest
    # The one with the longest cached prefix. Ties go to the one that has waited longest.
    return max(range(len(waiting)), key=lambda i: (tree.walk(waiting[i][1])[1], -i))


def replay(order):
    tree, waiting, steps = RadixCache(BUDGET), list(REQUESTS), []
    while waiting:
        name, ids = waiting.pop(pick(waiting, tree, order))
        path, hit = tree.match(ids)
        tree.pin(path)
        tree.evict(room=len(ids) - hit)
        tree.insert(path, ids[hit:], None)
        tree.unpin(path)
        tree.evict()
        held = [p for p, prefix in (("A", A), ("B", B)) if tree.walk(prefix)[1] == len(prefix)]
        print(" ", name, "finds", hit, "of", len(ids), "tokens. The tree now holds prefix",
              " and ".join(held), "in", tree.tokens, "tokens")
        steps.append({"name": name, "hit": hit, "tokens": len(ids), "held": held,
                      "tree_tokens": tree.tokens})
    return steps


result = {"budget": BUDGET, "prefix": len(A), "requests": [name for name, _ in REQUESTS],
          "orders": {}}
for order in ["first come, first served", "longest cached prefix first"]:
    print(order)
    steps = replay(order)
    found, total = sum(s["hit"] for s in steps), sum(s["tokens"] for s in steps)
    print("  found in the cache:", found, "of", total, "prompt tokens")
    result["orders"][order] = {"steps": steps, "found": found, "total": total}

Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
