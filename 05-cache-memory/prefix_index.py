"""Two ways for a server to find out that a new prompt begins like something it has cached.

BlockHashIndex gives every full block a key made from its own tokens and the key of the block
before it. Two sequences share a block only if everything up to the end of that block is equal.
RadixTree stores every cached sequence in a tree of token runs, so that sequences with a
common beginning share the nodes of that beginning. It finds the longest shared prefix to the
token. Both forget the least recently used entries when they hold more than a budget.
"""


class BlockHashIndex:
    def __init__(self, block_size):
        self.block_size, self.clock = block_size, 0
        self.used = {}  # key of a cached block -> (when it was last used, how deep it is)

    def keys(self, ids):
        """One key per full block. Each key depends on every token up to the end of its block."""
        key = 0
        for start in range(0, len(ids) - self.block_size + 1, self.block_size):
            key = hash((key, tuple(ids[start:start + self.block_size])))
            yield key

    def match(self, ids):
        """Tokens at the start of ids that are already cached: a whole number of blocks."""
        self.clock += 1
        blocks = 0
        for key in self.keys(ids):
            if key not in self.used:
                break
            blocks += 1
            self.used[key] = (self.clock, blocks)
        return blocks * self.block_size

    def insert(self, ids):
        for depth, key in enumerate(self.keys(ids), start=1):
            self.used[key] = (self.clock, depth)

    @property
    def tokens(self):
        return len(self.used) * self.block_size

    def evict(self, budget):
        """Forget the least recently used blocks, the deepest first, until the budget is met."""
        while self.tokens > budget:
            oldest = min(self.used, key=lambda k: (self.used[k][0], -self.used[k][1]))
            del self.used[oldest]


class Node:
    def __init__(self, tokens, parent=None):
        self.tokens = tokens  # the run of tokens on the way into this node
        self.parent, self.children, self.used = parent, {}, 0  # children by their first token


def common(a, b):
    """How many leading items two lists share."""
    n = 0
    while n < len(a) and n < len(b) and a[n] == b[n]:
        n += 1
    return n


class RadixTree:
    def __init__(self):
        self.root, self.tokens, self.clock = Node([]), 0, 0

    def walk(self, ids):
        """Follow ids down the tree. Returns the last node reached, the tokens matched in all,
        and how many of that node's own tokens matched."""
        node, done = self.root, 0
        while done < len(ids) and ids[done] in node.children:
            node = node.children[ids[done]]
            node.used = self.clock
            n = common(node.tokens, ids[done:])
            done += n
            if n < len(node.tokens):  # ids leaves the tree part of the way along this run
                return node, done, n
        return node, done, len(node.tokens)

    def match(self, ids):
        """Length of the longest cached prefix of ids, to the token."""
        self.clock += 1
        return self.walk(ids)[1]

    def insert(self, ids):
        node, done, n = self.walk(ids)
        if n < len(node.tokens):  # split the run: the shared part stays, the rest moves down
            tail = Node(node.tokens[n:], node)
            tail.children, tail.used = node.children, node.used
            for child in tail.children.values():
                child.parent = tail
            node.tokens, node.children = node.tokens[:n], {tail.tokens[0]: tail}
        if done < len(ids):  # what is new hangs below as a leaf
            leaf = Node(list(ids[done:]), node)
            leaf.used = self.clock
            node.children[ids[done]] = leaf
            self.tokens += len(leaf.tokens)

    def leaves(self, node=None):
        node = node or self.root
        if not node.children and node is not self.root:
            yield node
        for child in node.children.values():
            yield from self.leaves(child)

    def evict(self, budget):
        """Forget the least recently used leaves until the budget is met. Only a leaf can go:
        an inner node is the beginning of something still cached."""
        while self.tokens > budget:
            leaf = min(self.leaves(), key=lambda n: n.used)
            del leaf.parent.children[leaf.tokens[0]]
            self.tokens -= len(leaf.tokens)

    def show(self, node=None):
        """The tree as nested lists of token runs, for printing."""
        node = node or self.root
        return [{"tokens": c.tokens, "children": self.show(c)} for c in node.children.values()]
