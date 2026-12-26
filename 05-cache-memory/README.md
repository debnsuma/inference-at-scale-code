# Paging the KV cache

A server cannot know how long an answer will be, so reserving one contiguous slab of cache
per sequence wastes most of the memory. This folder builds the alternative from scratch: a
pool of fixed-size blocks, a block table per sequence, attention that reads keys and values
through the table, and prefix sharing with reference counts and copy-on-write.

## Files

- `block_pool.py`: the block pool, the block table, and the two KV stores (paged, contiguous).
- `paged_gpt.py`: a small transformer whose attention reads and writes through a store.
- `kv_server.py`: a request mix, slab and paged memory managers, and one serving loop for both.
- `prefix_index.py`: two ways to find a cached prefix: hashes of whole blocks, and a radix tree.
- `tiny_scenario.py`: four requests in 48 token rows, small enough to print.
- `01_slab_waste.py`: where the memory goes under slab allocation.
- `02_paged_equivalence.py`: paged attention gives the same tokens as contiguous attention.
- `03_slab_vs_paged.py`: the same requests and pool, served from slabs and from blocks.
- `04_serve_real_tokens.py`: both policies serving real tokens on the GPU, timed.
- `05_prefix_sharing.py`: forked block tables, copy-on-write, and the memory sharing saves.
- `06_block_size.py`: the cost of the table and the choice of block size.
- `07_prefix_index.py`: prefill saved by each prefix index, at several cache sizes.

## Run it

From the repository root:

    bash 05-cache-memory/run.sh

or one script at a time, for example `uv run python 05-cache-memory/03_slab_vs_paged.py`.
Scripts 01, 03, 05 and 07 need no GPU. The tests are in `tests/test_ch05_paging.py`.

## What you should see

    sequences running at once: slab 110  paged 302
    rows holding a key and a value: slab 34.6 %  paged 97.0 %
    Paged allocation kept 2.7 times as many sequences running in the same memory.

and, from script 02, `same tokens as one tensor per layer: True`.

The full explanation is in the book, chapter 5.
