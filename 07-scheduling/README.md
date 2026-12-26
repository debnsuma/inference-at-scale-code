# Scheduling: what the GPU works on next

A server puts many conversations into each pass through the model. A sequence that is writing
needs one token per pass. A newcomer needs its whole prompt read first. A long prompt in a
pass delays everyone in it, so the server has to decide, before every pass, which tokens go
in. This folder builds that decision from scratch on a real model and measures three policies:
prefill first, decode first, and chunked prefill.

- `engine.py`: runs one pass over a mixed bag of tokens, with a KV cache slot per conversation.
- `scheduler.py`: the three policies, the serving loop, a random workload, and the metrics.
- `01_serving_loop.py`: four requests share three slots; prints what each slot did in each pass.
- `02_stall.py`: times a decode step with and without a long prompt joining the same pass.
- `03_one_arrival.py`: one long prompt arrives mid-answer, replayed under all three policies.
- `04_policies.py`: the same 40 timed requests through each policy, then as a backlog.
- `05_chunk_size.py`: chunked prefill at several token budgets.
- `06_queue_order.py`: first come, first served against shortest prompt first.
- `07_load.py`: the same requests at rising arrival rates.

Run one script, or all of them, from the repository root:

    uv run python 07-scheduling/02_stall.py
    bash 07-scheduling/run.sh

On a DGX Spark, `02_stall.py` prints lines like these:

    4 sequences decoding on their own: a step takes 22.4 ms
    a 4096-token prompt joins: 524.6 ms, 23.4 times longer (prompt alone: 534.6 ms)

and `03_one_arrival.py` shows the worst gap between a user's tokens falling from about half a
second under prefill first to a few hundredths of a second under chunked prefill.

The full explanation is in the book, chapter 7.
