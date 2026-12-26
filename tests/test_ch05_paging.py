"""Fast checks for the chapter on KV cache memory. No GPU and no download."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "05-cache-memory"))

from block_pool import BlockPool, BlockTable, ContiguousKV, OutOfBlocks, PagedKV  # noqa: E402
from kv_server import PagedMemory, Request, SlabMemory, serve, workload  # noqa: E402
from paged_gpt import PagedGPT, generate_contiguous, generate_paged  # noqa: E402
from prefix_index import BlockHashIndex, RadixTree  # noqa: E402
from tiny_scenario import BLOCK, BLOCKS, REQUESTS, record  # noqa: E402


@pytest.fixture
def model():
    torch.manual_seed(0)
    return PagedGPT().eval()


def test_pool_hands_out_every_block_once_and_reuses_the_last_freed():
    pool = BlockPool(4, 8)
    blocks = [pool.allocate() for _ in range(4)]
    assert sorted(blocks) == [0, 1, 2, 3] and pool.in_use == 4
    with pytest.raises(OutOfBlocks):
        pool.allocate()
    pool.release(blocks[1])
    pool.release(blocks[3])
    assert pool.in_use == 2
    assert pool.allocate() == blocks[3]  # a stack: freed last, reused first


@pytest.mark.parametrize("size", [1, 4, 16])
def test_table_allocates_a_block_only_when_the_last_is_full(size):
    pool = BlockPool(64, size)
    table = BlockTable(pool)
    for length in range(1, 40):
        table.append()
        assert table.length == length
        assert len(table.blocks) == -(-length // size) == pool.in_use
    table.release()
    assert pool.in_use == 0 and all(r == 0 for r in pool.refs)


def test_append_changes_nothing_when_the_pool_is_too_small():
    pool = BlockPool(2, 4)
    table = BlockTable(pool)
    table.append(5)
    with pytest.raises(OutOfBlocks):
        table.append(4)  # would need a third block
    assert table.length == 5 and len(table.blocks) == 2


def test_paged_generation_matches_contiguous(model):
    prompts = [torch.randint(0, model.cfg.vocab, (1, n)) for n in (3, 9, 14)]
    steps = [20, 7, 13]
    pool = model.new_pool(32, 4)
    tokens, logits, tables = generate_paged(model, pool, prompts, steps)
    for prompt, n, got, rows in zip(prompts, steps, tokens, logits, strict=True):
        want, want_rows = generate_contiguous(model, prompt, n)
        assert got == want  # integers: exact
        assert torch.allclose(rows, want_rows, atol=1e-12, rtol=1e-12)
    assert [t.length for t in tables] == [3 + 19, 9 + 6, 14 + 12]


def test_single_paged_pass_matches_a_pass_with_no_cache_at_all(model):
    ids = torch.randint(0, model.cfg.vocab, (1, 23))
    with torch.no_grad():
        want = model(ids, ContiguousKV())  # the whole sequence at once: nothing cached
        pool = model.new_pool(16, 4)
        table = BlockTable(pool)
        table.append(10)
        first = model(ids[:, :10], PagedKV(pool, [table], 10))
        table.append(13)
        rest = model(ids[:, 10:], PagedKV(pool, [table], 13))
    assert torch.allclose(torch.cat([first, rest], dim=1), want, atol=1e-12, rtol=1e-12)


def test_fork_shares_blocks_and_copies_only_a_half_filled_one(model):
    pool = model.new_pool(32, 4)
    prefix = BlockTable(pool)
    prefix.append(10)  # two full blocks and half of a third
    system = torch.randint(0, model.cfg.vocab, (1, 10))
    with torch.no_grad():
        model(system, PagedKV(pool, [prefix], 10))
    before = pool.K[:, prefix.blocks].clone()

    child = prefix.fork()
    assert child.blocks == prefix.blocks and pool.in_use == 3
    assert [pool.refs[b] for b in prefix.blocks] == [2, 2, 2]

    child.append(1)  # lands in the half-filled block: it must be copied first
    assert child.blocks[:2] == prefix.blocks[:2] and child.blocks[2] != prefix.blocks[2]
    assert [pool.refs[b] for b in prefix.blocks] == [2, 2, 1] and pool.in_use == 4
    assert torch.equal(pool.K[:, child.blocks[2], :2], before[:, 2, :2])  # the copy has the rows

    q = torch.randint(0, model.cfg.vocab, (1, 1))
    with torch.no_grad():
        shared = model(q, PagedKV(pool, [child], 1))
        want = model(torch.cat([system, q], dim=1), ContiguousKV())[:, -1:]
    assert torch.allclose(shared, want, atol=1e-12, rtol=1e-12)
    assert torch.equal(pool.K[:, prefix.blocks], before)  # the prefix was not written to

    child.release()
    prefix.release()
    assert pool.in_use == 0


def test_slab_memory_is_first_fit_and_joins_neighbouring_holes():
    memory = SlabMemory(BlockPool(10, 4))
    a = memory.admit(Request(0, prompt=4, limit=8, answer=1))  # 3 blocks
    b = memory.admit(Request(1, prompt=4, limit=12, answer=1))  # 4 blocks
    c = memory.admit(Request(2, prompt=4, limit=8, answer=1))  # 3 blocks
    assert (a.blocks, b.blocks, c.blocks) == ([0, 1, 2], [3, 4, 5, 6], [7, 8, 9])
    memory.release(a)
    memory.release(c)
    assert memory.holes == [(0, 3), (7, 3)] and memory.free_blocks() == 6
    assert memory.admit(Request(3, prompt=4, limit=12, answer=1)) is None  # 4 blocks: no hole fits
    memory.release(b)
    assert memory.holes == [(0, 10)]


@pytest.mark.parametrize("memory_class", [SlabMemory, PagedMemory])
def test_every_row_is_counted_once_and_all_memory_comes_back(memory_class):
    pool = BlockPool(256, 16)
    memory = memory_class(pool)
    stats = serve(workload(300, seed=1, scale=1 / 8), memory)
    assert stats["completed"] == 300
    assert sum(stats["share"].values()) == pytest.approx(1.0, abs=1e-12)
    assert memory.free_blocks() + getattr(memory, "headroom", 0) == pool.num_blocks


def test_both_memory_managers_serve_the_same_tokens(model):
    requests = workload(40, seed=2, scale=1 / 16)
    outputs = [serve(requests, cls(model.new_pool(256, 4)), model)["outputs"]
               for cls in (SlabMemory, PagedMemory)]
    assert outputs[0] == outputs[1]
    assert all(len(outputs[0][r.rid]) == r.answer + 1 for r in requests)


def test_the_four_request_example():
    def admitted(history):
        return next(s["step"] for s in history if any(q["name"] == "D" for q in s["sequences"]))

    slab, paged = record(SlabMemory), record(PagedMemory, headroom=0.0)
    assert admitted(paged) == 5  # the step D arrives
    assert admitted(slab) == 10  # only once B, in the middle, has gone
    waiting = [s for s in slab if "D" in s["waiting"]]
    assert [s["step"] for s in waiting] == [5, 6, 7, 8, 9]
    # At steps 8 and 9 there are 36 free rows for D's slab of 24, split in two by B.
    for snapshot in waiting[-2:]:
        held = sorted(b for q in snapshot["sequences"] for b in q["blocks"])
        assert held == [5, 6, 7] and (BLOCKS - len(held)) * BLOCK == 36
    assert REQUESTS[3].prompt + REQUESTS[3].limit == 24
    assert (slab[-1]["step"], paged[-1]["step"]) == (14, 9)
    # With blocks, D is handed two of the blocks A gave back one step earlier.
    a_blocks = next(q["blocks"] for q in paged[3]["sequences"] if q["name"] == "A")
    d_blocks = next(q["blocks"] for q in paged[4]["sequences"] if q["name"] == "D")
    assert len(a_blocks) == 3 and len(d_blocks) == 2 and set(d_blocks) <= set(a_blocks)


def test_radix_tree_finds_the_longest_prefix_and_splits_runs():
    tree = RadixTree()
    tree.insert([1, 2, 3, 4, 5, 6])
    assert tree.match([1, 2, 3, 4, 5, 6, 7]) == 6 and tree.tokens == 6
    tree.insert([1, 2, 3, 4, 9, 9])  # splits the run after 4
    tree.insert([1, 2, 7])  # splits it again after 2
    assert tree.tokens == 9  # every token stored once: 6 + 2 + 1
    assert tree.show() == [{"tokens": [1, 2], "children": [
        {"tokens": [3, 4], "children": [{"tokens": [5, 6], "children": []},
                                        {"tokens": [9, 9], "children": []}]},
        {"tokens": [7], "children": []}]}]
    assert [tree.match(ids) for ids in ([1, 2, 3, 8], [1, 2, 7, 7], [5], [1, 2, 3, 4, 9])] \
        == [3, 3, 0, 5]


def test_radix_tree_evicts_the_least_recently_used_leaf():
    tree = RadixTree()
    tree.insert([1, 2, 3])
    tree.insert([1, 2, 4, 4])
    tree.match([1, 2, 3])  # the first leaf is now the more recent
    tree.evict(4)
    assert tree.tokens == 3 and tree.match([1, 2, 4, 4]) == 2 and tree.match([1, 2, 3]) == 3


def test_block_hashes_match_whole_blocks_and_never_past_a_difference():
    index = BlockHashIndex(4)
    index.insert(list(range(10)))  # two full blocks, and two tokens that are not indexed
    assert index.tokens == 8
    assert index.match(list(range(10))) == 8
    assert index.match([0, 1, 2, 3, 4, 5, 99, 7]) == 4
    assert index.match([99, 1, 2, 3, 4, 5, 6, 7]) == 0  # the second block alone is not enough
    index.evict(4)
    assert index.match(list(range(10))) == 4  # the deeper block went first


def test_a_prefix_found_by_the_tree_gives_the_same_answer_as_starting_from_nothing(model):
    pool = model.new_pool(32, 4)
    old = torch.randint(0, model.cfg.vocab, (1, 14))
    new = torch.cat([old[:, :10], torch.randint(0, model.cfg.vocab, (1, 5))], dim=1)
    tree = RadixTree()
    cached = BlockTable(pool)
    cached.append(14)
    with torch.no_grad():
        model(old, PagedKV(pool, [cached], 14))
        tree.insert(old[0].tolist())
        hit = tree.match(new[0].tolist())
        assert hit >= 10  # ten tokens are shared, in the middle of the third block
        table = cached.fork(hit)
        table.append(15 - hit)
        got = model(new[:, hit:], PagedKV(pool, [table], 15 - hit))
        want = model(new, ContiguousKV())[:, hit:]
    assert torch.allclose(got, want, atol=1e-12, rtol=1e-12)
    assert table.blocks[:2] == cached.blocks[:2] and table.blocks[2] != cached.blocks[2]
