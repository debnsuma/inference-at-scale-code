"""Paged memory for the KV cache: a pool of fixed-size blocks and one block table per sequence.

The pool is one big tensor cut into blocks of `block_size` token rows. A sequence does not own
a stretch of that tensor. It owns a block table: a short list saying which physical block holds
its tokens 0 to 15, which holds 16 to 31, and so on. Attention reads and writes through the list.

Shapes use the book's letters: B batch, S tokens so far, H heads, d head width, L layers.
"""

import torch


class OutOfBlocks(RuntimeError):
    """Every block of the pool is in use."""


class BlockPool:
    """All the KV memory of the server, cut into blocks, with a count of who uses each block."""

    def __init__(self, num_blocks, block_size, layers=0, heads=0, head_dim=0, device="cpu"):
        self.num_blocks, self.block_size = num_blocks, block_size
        self.refs = [0] * num_blocks  # how many block tables point at each block
        # A stack of free blocks: the block freed last is the first to be handed out again.
        self.free = list(range(num_blocks - 1, -1, -1))
        self.K = self.V = None  # with layers=0 the pool only keeps the books: enough to count
        if layers:
            shape = (layers, num_blocks, block_size, heads, head_dim)  # (L, blocks, rows, H, d)
            self.K = torch.zeros(shape, device=device, dtype=torch.float64)
            self.V = torch.zeros(shape, device=device, dtype=torch.float64)

    @property
    def in_use(self):
        return self.num_blocks - len(self.free)

    def allocate(self):
        if not self.free:
            raise OutOfBlocks
        block = self.free.pop()
        self.refs[block] = 1
        return block

    def share(self, block):
        self.refs[block] += 1

    def release(self, block):
        self.refs[block] -= 1
        if self.refs[block] == 0:  # nobody points here any more
            self.free.append(block)  # so the block can be handed out again

    def copy(self, block):
        """Copy-on-write: give the caller a private copy of a shared block and drop its share."""
        mine = self.allocate()
        if self.K is not None:
            self.K[:, mine] = self.K[:, block]
            self.V[:, mine] = self.V[:, block]
        self.release(block)
        return mine


class BlockTable:
    """Where one sequence keeps its tokens: position p is row p % size of blocks[p // size]."""

    def __init__(self, pool):
        self.pool = pool
        self.blocks = []  # physical block of each logical block, in order
        self.length = 0  # tokens stored so far

    def tail_is_shared(self):
        """True if the next token would land in a half-filled block that another table also uses."""
        return self.length % self.pool.block_size != 0 and self.pool.refs[self.blocks[-1]] > 1

    def blocks_needed(self, n=1):
        """How many free blocks appending n tokens would take."""
        size = self.pool.block_size
        fresh = max(0, -(-(self.length + n) // size) - len(self.blocks))
        return fresh + self.tail_is_shared()

    def append(self, n=1):
        """Make room for n more tokens. A block is allocated only when the last one is full."""
        if self.blocks_needed(n) > len(self.pool.free):
            raise OutOfBlocks
        if self.tail_is_shared():
            self.blocks[-1] = self.pool.copy(self.blocks[-1])  # write into a private copy
        while len(self.blocks) * self.pool.block_size < self.length + n:
            self.blocks.append(self.pool.allocate())
        self.length += n

    def fork(self, length=None):
        """A second sequence that starts with the same tokens. It points at the same blocks.

        With `length`, the new sequence shares only that many tokens from the start.
        """
        child = BlockTable(self.pool)
        child.length = self.length if length is None else length
        child.blocks = self.blocks[:-(-child.length // self.pool.block_size)]
        for block in child.blocks:
            self.pool.share(block)
        return child

    def release(self):
        for block in self.blocks:
            self.pool.release(block)
        self.blocks, self.length = [], 0


class PagedKV:
    """The keys and values of a batch of sequences, written and read through their block tables.

    The tables must already have room for the `new` tokens of this pass: call table.append(new)
    first. Sequences in a batch may have different lengths.
    """

    def __init__(self, pool, tables, new):
        size, dev = pool.block_size, pool.K.device
        self.pool, self.tables, self.new = pool, tables, new
        # Where the new tokens of each sequence go: a physical block and a row inside it.
        where = [[t.length - new + j for j in range(new)] for t in tables]
        to_block = [[t.blocks[p // size] for p in ps] for t, ps in zip(tables, where, strict=True)]
        self.to_block = torch.tensor(to_block, device=dev)  # (B, T)
        self.to_row = torch.tensor([[p % size for p in ps] for ps in where], device=dev)  # (B, T)
        # Every block table, cut to the blocks that hold tokens and padded to the longest one.
        used = [t.blocks[:-(-t.length // size)] for t in tables]
        longest = max(len(u) for u in used)
        padded = [u + [0] * (longest - len(u)) for u in used]
        self.table = torch.tensor(padded, device=dev)  # (B, n): one row of block numbers each

    def starts(self):
        """Tokens each sequence had in the cache before this pass: (B,)."""
        return torch.tensor([t.length - self.new for t in self.tables], device=self.pool.K.device)

    def write(self, layer, k, v):
        """Store the new rows: (B, H, T, d)."""
        K = self.pool.K[layer]
        V = self.pool.V[layer]
        at = (self.to_block, self.to_row)
        K[at] = k.transpose(1, 2)
        V[at] = v.transpose(1, 2)

    def read(self, layer):
        """All rows, in logical order."""
        # The table is the index: (B, n) block
        # numbers in, (B, n, rows, H, d) out.
        K = self.pool.K[layer][self.table]
        V = self.pool.V[layer][self.table]
        B, n, rows, H, d = K.shape
        # Lay the blocks end to end. S is whole
        # blocks: attention masks the rows that
        # no token has written yet.
        flat = (B, n * rows, H, d)
        K = K.reshape(flat).transpose(1, 2)
        V = V.reshape(flat).transpose(1, 2)
        return K, V  # (B, H, S, d)


class ContiguousKV:
    """The cache of the KV cache chapter: one tensor per layer that grows by concatenation.

    Used here as the reference that paged attention must match.
    """

    def __init__(self):
        self.layers = {}  # layer -> (K, V)

    def starts(self):
        """Tokens already in the cache, the same for every sequence of the batch: (1,)."""
        return torch.tensor([self.layers[0][0].shape[2] if self.layers else 0])

    def write(self, layer, k, v):
        if layer in self.layers:
            k = torch.cat([self.layers[layer][0], k], dim=2)  # (B, H, S, d)
            v = torch.cat([self.layers[layer][1], v], dim=2)
        self.layers[layer] = (k, v)

    def read(self, layer):
        return self.layers[layer]
