"""A pool of KV cache blocks that can send a sequence's blocks to host memory and bring them back.

The pool is one big tensor on the GPU, cut into blocks of `block_size` token rows. A sequence
owns a list of block numbers, its block table: tokens 0 to 15 live in the first block of the
list, 16 to 31 in the second, and so on. Attention reads and writes through the list, so the
blocks of a sequence can sit anywhere in the pool. That is what makes swapping possible: a
sequence can leave, and come back later into whichever blocks happen to be free.

Shapes use the book's letters: B batch, T new tokens, S tokens so far, H heads, d head width,
L layers.
"""

import torch


class BlockPool:
    def __init__(self, num_blocks, block_size, layers, heads, head_dim, device="cpu"):
        self.num_blocks, self.block_size = num_blocks, block_size
        shape = (layers, num_blocks, block_size, heads, head_dim)  # (L, blocks, rows, H, d)
        self.K = torch.zeros(shape, dtype=torch.float64, device=device)
        self.V = torch.zeros(shape, dtype=torch.float64, device=device)
        self.free = list(range(num_blocks - 1, -1, -1))  # block numbers nobody is using

    def blocks_for(self, tokens):
        return -(-tokens // self.block_size)  # rounded up

    def take(self, n):
        return [self.free.pop() for _ in range(n)]

    def give(self, blocks):
        self.free.extend(blocks)

    def bytes_of(self, blocks):
        per_block = 2 * self.K[:, 0].numel() * self.K.element_size()  # K and V, every layer
        return len(blocks) * per_block

    def swap_out(self, blocks):
        """Copy these blocks to host memory and hand them back to the pool."""
        saved_K = self.K[:, blocks].cpu()  # (L, n, rows, H, d), now in host memory
        saved_V = self.V[:, blocks].cpu()
        self.give(blocks)
        return saved_K, saved_V

    def swap_in(self, saved):
        """Copy saved blocks back from host memory, into blocks that are free now."""
        saved_K, saved_V = saved
        blocks = self.take(saved_K.shape[1])
        self.K[:, blocks] = saved_K.to(self.K.device)
        self.V[:, blocks] = saved_V.to(self.V.device)
        return blocks


class PagedKV:
    """The keys and values of a batch of sequences, written and read through their block tables.

    Each sequence has `.blocks` (its block table) and `.length` (tokens already stored). The
    tables must already have room for the T new tokens of this pass.
    """

    def __init__(self, pool, seqs, new):
        size, dev = pool.block_size, pool.K.device
        self.pool = pool
        # Where the new tokens of each sequence go: a physical block and a row inside it.
        where = [[s.length + j for j in range(new)] for s in seqs]
        self.where = torch.tensor(where, device=dev)  # (B, T) positions
        to_block = [[s.blocks[p // size] for p in ps] for s, ps in zip(seqs, where, strict=True)]
        self.to_block = torch.tensor(to_block, device=dev)  # (B, T)
        self.to_row = self.where % size  # (B, T)
        # Every block table, cut to the blocks that hold tokens and padded to the longest one.
        used = [s.blocks[:pool.blocks_for(s.length + new)] for s in seqs]
        longest = max(len(u) for u in used)
        self.table = torch.tensor([u + [0] * (longest - len(u)) for u in used], device=dev)

    def write(self, layer, k, v):
        """Store the new rows: (B, H, T, d)."""
        self.pool.K[layer][self.to_block, self.to_row] = k.transpose(1, 2)
        self.pool.V[layer][self.to_block, self.to_row] = v.transpose(1, 2)

    def read(self, layer):
        """All rows of every sequence, in logical order: (B, H, S, d), S in whole blocks."""
        K = self.pool.K[layer][self.table]  # (B, n, rows, H, d)
        V = self.pool.V[layer][self.table]
        B, n, rows, H, d = K.shape
        flat = (B, n * rows, H, d)  # the blocks of a sequence laid end to end
        return K.reshape(flat).transpose(1, 2), V.reshape(flat).transpose(1, 2)
