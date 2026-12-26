"""Four requests and a pool of 48 token rows: small enough to follow one row at a time.

A, B and C arrive together. D arrives at step 5, just after A has finished. The same four
requests are served by both memory managers, and every step is recorded so it can be printed.
"""

from block_pool import BlockPool
from kv_server import Request, serve

BLOCK, BLOCKS = 4, 12  # 12 blocks of 4 token rows
NAMES = "ABCD"
REQUESTS = [
    Request(0, prompt=6, limit=14, answer=3),
    Request(1, prompt=4, limit=8, answer=8),
    Request(2, prompt=6, limit=10, answer=6),
    Request(3, prompt=8, limit=16, answer=4, arrival=5),
]


def record(memory_class, **options):
    """Serve the four requests and return what the pool looked like at every step."""
    pool = BlockPool(BLOCKS, BLOCK)
    history = []

    def watch(step, running, waiting):
        history.append({
            "step": step,
            "waiting": [NAMES[r.rid] for r in waiting],
            "sequences": [{"name": NAMES[s.req.rid], "blocks": list(s.table.blocks),
                           "rows": s.table.length, "final": s.req.prompt + s.req.answer,
                           "done": s.steps == s.req.answer} for s in running]})

    serve(REQUESTS, memory_class(pool, **options), watch=watch)
    return history


def strip(snapshot):
    """One line per step. A capital is a row holding a key and a value, a small letter a
    reserved row that a token will fill, x a reserved row no token will ever fill, and . a
    free row."""
    cells = ["." * BLOCK for _ in range(BLOCKS)]
    for seq in snapshot["sequences"]:
        coming = seq["name"].lower() * (seq["final"] - seq["rows"])
        marks = (seq["name"] * seq["rows"] + coming).ljust(len(seq["blocks"]) * BLOCK, "x")
        for i, block in enumerate(seq["blocks"]):
            cells[block] = marks[i * BLOCK:(i + 1) * BLOCK]
    waiting = ", ".join(snapshot["waiting"]) or "nobody"
    return f"{' '.join(cells)}   step {snapshot['step']}, waiting: {waiting}"
