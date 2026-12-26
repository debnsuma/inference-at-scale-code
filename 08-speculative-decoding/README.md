# Speculative decoding

A large model writes one token per pass, and for one conversation most of the GPU waits
while it does. Here a small draft model guesses the next few tokens, the large target model
checks all of the guesses in a single pass, and the guesses are kept up to the first one
the target disagrees with. The text that comes out is the target's own.

- `spec.py`: the idea itself. The greedy loop with two KV caches and the rollback after a
  wrong guess, the accept-or-resample rule for sampling, and the formula for the speed-up.
- `01_verify_cost.py`: times one pass of the target over 1 to 32 new tokens, and one pass
  of the draft.
- `02_greedy_speculative.py`: decodes one answer with and without the draft and compares
  the two, token by token.
- `03_sampling_exact.py`: counts a million draws to check that speculative sampling keeps
  the target's distribution. Needs no GPU.
- `04_speedup_sweep.py`: four kinds of prompt, five numbers of guesses per round, measured
  and compared with the formula.
- `05_prompt_lookup.py`: guesses copied from the prompt, with no second model, against the
  draft model.
- `06_busy_pass.py`: takes a verifying pass for a batch of 16 conversations apart with the
  profiler, to see where its time goes.

Run everything from the repository root:

    bash 08-speculative-decoding/run.sh

The first run downloads `Qwen/Qwen3-4B` and `Qwen/Qwen3-0.6B`. To try other models, edit
`TARGET` and `DRAFT` at the top of a script.

On a DGX Spark the second script prints, among other lines:

    round 1 draft guesses ['A', ' refrigerator', ' keeps', ' food']
      target keeps 4 and writes ' cold'
    round 2 draft guesses [' through', ' a', ' combination', ' of']
      target keeps 0 and writes ' by'
    target passes: 64 alone, 21 with the draft
    time: 3242 ms alone, 1918 ms with the draft
    same tokens as the target alone, in 16-bit numbers: 64 of 64

Whether it pays depends on the prompt and on the hardware. Scripts 04 and 05 show both.

The full explanation is in the book, chapter 8.
