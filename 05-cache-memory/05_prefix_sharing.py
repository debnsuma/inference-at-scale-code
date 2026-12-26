"""Many conversations begin with the same system prompt. Store its keys and values once.

Part 1 checks the mechanism on a small model: eight users whose prompts start with the same
50 tokens, served once with a private copy of everything and once with the prefix shared
through reference counts and copy-on-write. The answers must match token for token.
Part 2 counts what sharing saves at the size of a real model. Only the books are kept there.
"""

import json
from pathlib import Path

import torch
from block_pool import BlockPool, BlockTable, PagedKV
from paged_gpt import PagedGPT

ROW_BYTES = 2 * 28 * 8 * 128 * 2  # one token row of Qwen3-1.7B
BLOCK_SIZE = 16
SYSTEM, USERS, ANSWER = 50, 8, 24  # tokens in the shared prefix, users, tokens generated for each
BIG_SYSTEM, TURN = 1500, 300  # part 2: a long system prompt, then a question and its answer


@torch.no_grad()
def answer(model, pool, table, question, steps):
    """Prefill `question` on top of whatever `table` already holds, then decode greedily."""
    table.append(question.shape[1])
    logits = model(question, PagedKV(pool, [table], question.shape[1]))[:, -1]
    tokens = []
    for _ in range(steps):
        nxt = logits.argmax(-1, keepdim=True)
        tokens.append(nxt.item())
        table.append(1)
        logits = model(nxt, PagedKV(pool, [table], 1))[:, -1]
    return tokens


def blocks_used(users, system, turn, share):
    """Blocks holding `users` conversations of `system` + `turn` tokens. Books only, no tensors."""
    pool = BlockPool(users * (system + turn) // BLOCK_SIZE + 2 * users + 2, BLOCK_SIZE)
    prefix = BlockTable(pool)
    if share:
        prefix.append(system)
    for _ in range(users):
        table = prefix.fork() if share else BlockTable(pool)
        table.append(turn if share else system + turn)
    return pool.in_use


torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = PagedGPT().to(device).eval()
system = torch.randint(0, model.cfg.vocab, (1, SYSTEM), device=device)
questions = [torch.randint(0, model.cfg.vocab, (1, 6 + 3 * u), device=device) for u in range(USERS)]

# Private: every user prefills the system prompt and the question into blocks of their own.
pool = model.new_pool(256, BLOCK_SIZE)
private = [answer(model, pool, BlockTable(pool), torch.cat([system, q], dim=1), ANSWER)
           for q in questions]
private_blocks = pool.in_use

# Shared: the system prompt is prefilled once. Each user forks its table and adds a question.
pool = model.new_pool(256, BLOCK_SIZE)
prefix = BlockTable(pool)
prefix.append(SYSTEM)
with torch.no_grad():
    model(system, PagedKV(pool, [prefix], SYSTEM))
shared, tables = [], []
for q in questions:
    table = prefix.fork()  # no copying: the new table points at the same blocks
    shared.append(answer(model, pool, table, q, ANSWER))
    tables.append(table)
shared_blocks = pool.in_use
refs = [pool.refs[b] for b in prefix.blocks]
copied = sum(t.blocks[len(prefix.blocks) - 1] != prefix.blocks[-1] for t in tables)
same = private == shared

print(USERS, "users, a shared prefix of", SYSTEM, "tokens, blocks of", BLOCK_SIZE, "rows")
print("table of the prefix:", prefix.blocks, "used by", refs, "tables")
for name, table in zip("ABC", tables, strict=False):
    print("table of user", name + ":", table.blocks)
print("users who copied the half-filled last block of the prefix:", copied)
print("blocks in use with private copies:", private_blocks)
print("blocks in use with the prefix shared:", shared_blocks)
print("same answers:", same)
assert same

print()
print("At full size: a system prompt of", BIG_SYSTEM, "tokens, then", TURN, "tokens of question")
print("and answer for each user, at", ROW_BYTES // 1024, "KB per token row.")
rows = []
for users in [1, 8, 32, 128]:
    a = blocks_used(users, BIG_SYSTEM, TURN, share=False) * BLOCK_SIZE * ROW_BYTES
    b = blocks_used(users, BIG_SYSTEM, TURN, share=True) * BLOCK_SIZE * ROW_BYTES
    print(users, "users: private", round(a / 2**30, 2), "GB, shared", round(b / 2**30, 2),
          "GB. Prompt tokens prefilled:", users * BIG_SYSTEM, "or", BIG_SYSTEM)
    rows.append({"users": users, "private_bytes": a, "shared_bytes": b})

result = {"block_size": BLOCK_SIZE, "system": SYSTEM, "users": USERS, "answer": ANSWER,
          "prefix_blocks": prefix.blocks, "prefix_refs": refs, "tables": [t.blocks for t in tables],
          "copied": copied, "private_blocks": private_blocks, "shared_blocks": shared_blocks,
          "same_tokens": same, "big_system": BIG_SYSTEM, "turn": TURN, "row_bytes": ROW_BYTES,
          "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2))
