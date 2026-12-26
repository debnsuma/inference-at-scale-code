"""A radix tree of token ids whose nodes own keys and values.

Every cached sequence is a path from the root. A node holds a run of tokens and the K and V
rows the model computed for exactly those tokens, in every layer. Sequences that begin alike
share the nodes of that beginning, so the rows of a common prefix are stored once.

    match    the longest cached prefix of a prompt, to the token
    pin      mark a path as being read, so that it cannot be evicted meanwhile
    gather   join the rows along a path into one cache the model can read
    insert   hang newly computed rows below the end of a path
    evict    drop the least recently used leaves until the tree fits its budget
"""

import torch


class Node:
    def __init__(self, tokens, kv, parent):
        self.tokens = tokens  # the run of token ids on the way into this node
        self.kv = kv  # K and V of every layer, each (1, H_kv, n, d). None in a dry run
        self.parent, self.children = parent, {}  # children by their first token
        self.refs = 0  # requests reading this node right now
        self.used = 0  # the clock when a request last walked through this node


def rows(kv, a, b):
    """A private copy of rows a to b of every layer's K and V."""
    return kv and [(K[:, :, a:b].clone(), V[:, :, a:b].clone()) for K, V in kv]


class RadixCache:
    def __init__(self, budget):
        self.root = Node([], None, None)
        self.budget, self.tokens, self.clock = budget, 0, 0  # both count token rows

    def walk(self, ids):
        """Follow ids down from the root without changing anything. Returns the nodes passed,
        the tokens matched in all, and the tokens matched inside the last node."""
        node, path, hit, n = self.root, [], 0, 0
        while hit < len(ids) and ids[hit] in node.children:
            node = node.children[ids[hit]]
            run, n = node.tokens, 0
            while n < len(run) and hit < len(ids) and run[n] == ids[hit]:
                n, hit = n + 1, hit + 1
            path.append(node)
            if n < len(run):  # ids leaves the tree part of the way along this run
                break
        return path, hit, n

    def match(self, ids):
        """The longest cached prefix of ids, as (path, tokens matched). A node that is matched
        only part of the way is split there, so the path always ends where the match ends."""
        self.clock += 1
        path, hit, n = self.walk(ids)
        if path and n < len(path[-1].tokens):
            self.split(path[-1], n)
        for node in path:
            node.used = self.clock
        return path, hit

    def split(self, node, n):
        """Cut a node after its first n tokens. The node keeps the head. A new child takes the
        tail and the children. Requests run one at a time here, so the node is never pinned."""
        tail = Node(node.tokens[n:], rows(node.kv, n, len(node.tokens)), node)
        tail.children, tail.used = node.children, node.used
        for child in tail.children.values():
            child.parent = tail
        node.tokens, node.kv = node.tokens[:n], rows(node.kv, 0, n)
        node.children = {tail.tokens[0]: tail}

    def pin(self, path):
        for node in path:
            node.refs += 1

    def unpin(self, path):
        for node in path:
            node.refs -= 1

    def gather(self, path, n):
        """The first n rows along a path, as one (K, V) per layer: (1, H_kv, n, d)."""
        layers = zip(*[node.kv for node in path], strict=True)  # per layer, each node's K and V
        return [(torch.cat([K for K, _ in parts], dim=2)[:, :, :n],
                 torch.cat([V for _, V in parts], dim=2)[:, :, :n]) for parts in layers]

    def insert(self, path, tokens, kv):
        """Hang new tokens, with their rows, below the end of a path."""
        parent = path[-1] if path else self.root
        leaf = Node(tokens, kv, parent)
        leaf.used = self.clock
        parent.children[tokens[0]] = leaf
        self.tokens += len(tokens)

    def nodes(self, node=None):
        node = node or self.root
        for child in node.children.values():
            yield child
            yield from self.nodes(child)

    def evict(self, room=0):
        """Drop the least recently used leaves until `room` more tokens fit in the budget. Only
        a leaf may go, because an inner node is the beginning of something still cached, and
        never a leaf that a request is reading."""
        while self.tokens + room > self.budget:
            free = [node for node in self.nodes()
                    if not node.children and node.refs == 0]
            if not free:
                break
            leaf = min(free, key=lambda node: node.used)
            del leaf.parent.children[leaf.tokens[0]]
            self.tokens -= len(leaf.tokens)

    def show(self, node=None):
        """The tree as nested lists, for printing and for the figures of the book."""
        node = node or self.root
        return [{"tokens": c.tokens, "refs": c.refs, "used": c.used, "children": self.show(c)}
                for c in node.children.values()]
