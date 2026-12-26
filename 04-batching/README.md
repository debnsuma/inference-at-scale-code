# Batching

A decode step for one sequence leaves most of a GPU idle, so a pass that carries many
sequences costs little more than a pass that carries one. This folder builds batching from
scratch on a real model: first static batching, where a group of requests enters together
and leaves together, then continuous batching, where finished sequences leave and waiting
requests join after every decode step.

- `batching.py`: the whole idea in one file. Left padding with a mask, one prefill and one
  decode pass for a batch, moving rows of the KV cache when sequences join or leave, and
  the static and continuous schedulers.
- `01_step_vs_batch.py`: time of one decode step for 1 to 64 sequences.
- `02_padding_and_masks.py`: a batched sequence writes the same tokens as it does alone,
  and what happens when the mask is left out.
- `03_static_waste.py`: padding, dead slots and waiting in one static batch.
- `04_slot_timeline.py`: both schedulers on ten small requests, printed as slot timelines.
- `05_workload_replay.py`: one workload served one at a time, in static batches, in dynamic
  batches (static with a wait window) and continuously.
- `06_batch_size.py`: throughput, latency and cache memory as the batch limit grows.

Run everything from the repository root with `bash 04-batching/run.sh`, or one script
with `uv run python 04-batching/04_slot_timeline.py`. The first run downloads the model.

What you should see from the timeline script:

    static batching
      slot 0 AAAAAAAAAAAAEEEEExxxxIIIIxxxx
      slot 1 BBBBxxxxxxxxFFFFFFFFFJJJJJJJJ
    continuous batching
      slot 0 AAA-A-AAA-AA-AAAJJJJJJJJ
      slot 1 BBB-BFFFF-FF-FFF........

A letter is a request writing a token and `x` is a finished request still holding its
slot. Static batching is full of them. Continuous batching has none.

The full explanation is in the book, chapter 4.
