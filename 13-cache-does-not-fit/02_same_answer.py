"""Interrupt a sequence half-way, bring it back, and check that its answer did not change.

One sequence is generated three times: left alone, dropped and recomputed, and swapped to
host memory and back. While it is away the whole pool is wiped, so nothing can survive on
the GPU by accident, and two of its old blocks are given to somebody else.
"""

import json
from pathlib import Path

import torch
from overload_server import Sequence
from pool_gpt import PoolGPT
from swap_pool import PagedKV

PROMPT, STEPS, LEAVE_AT = 21, 24, 10
BLOCK_SIZE, POOL_BLOCKS = 4, 24

torch.manual_seed(0)
model = PoolGPT().eval()
prompt = torch.randint(0, model.vocab, (1, PROMPT))


@torch.no_grad()
def generate(interrupt):
    pool = model.new_pool(POOL_BLOCKS, BLOCK_SIZE)
    seq = Sequence(0, PROMPT, STEPS, STEPS, blocks=pool.take(pool.blocks_for(PROMPT)))
    logits = model(prompt, PagedKV(pool, [seq], PROMPT))[:, -1]  # prefill
    seq.length = PROMPT
    ids, rows, moved = prompt, [], None
    for step in range(STEPS):
        rows.append(logits)
        nxt = logits.argmax(-1, keepdim=True)  # (1, 1)
        if step == LEAVE_AT and interrupt:
            before = list(seq.blocks)
            if interrupt == "swap":
                saved = pool.swap_out(seq.blocks)  # the rows go to host memory
            else:
                pool.give(seq.blocks)  # the rows are forgotten
            pool.K.zero_()
            pool.V.zero_()
            pool.take(2)  # another sequence takes two of the freed blocks
            if interrupt == "swap":
                seq.blocks = pool.swap_in(saved)
            else:
                seq.blocks, seq.length = pool.take(pool.blocks_for(ids.shape[1])), 0
                model(ids, PagedKV(pool, [seq], ids.shape[1]))  # prompt and answer so far
                seq.length = ids.shape[1]
            moved = (before, list(seq.blocks))
        if seq.length == len(seq.blocks) * BLOCK_SIZE:  # the last block is full
            seq.blocks += pool.take(1)
        logits = model(nxt, PagedKV(pool, [seq], 1))[:, -1]  # decode
        seq.length += 1
        ids = torch.cat([ids, nxt], dim=1)
    return ids[0, PROMPT:].tolist(), torch.cat(rows), moved


alone, alone_logits, _ = generate(None)
result = {"steps": STEPS, "leave_at": LEAVE_AT}
for how in ("swap", "recompute"):
    tokens, logits, (before, after) = generate(how)
    gap = (logits - alone_logits).abs().max().item()
    print(how)
    print("  blocks before it left:", before)
    print("  blocks after it came back:", after)
    print("  same tokens as the uninterrupted run:", tokens == alone)
    print("  largest difference in any score:", gap)
    assert tokens == alone
    result[how] = {"same": tokens == alone, "gap": gap, "before": before, "after": after}

assert result["swap"]["gap"] == 0.0  # a copy is exact
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
