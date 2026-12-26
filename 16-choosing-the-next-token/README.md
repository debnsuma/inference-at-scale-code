# 16. Choosing the next token

A model returns a row of scores, one per token of the vocabulary. Something else has to turn
that row into one token. This folder writes every common way of doing it by hand, in plain
PyTorch on the scores of a real model, and measures what each costs a server: the time of
the sampler next to the decode step, what beam search does to the batch and the KV cache,
and the cost per step of a mask that holds the output to a grammar.

## Files

| File | What it shows | Needs |
|---|---|---|
| `samplers.py` | Greedy, temperature, top-k, top-p, repetition penalty and the draw, a few lines each. Start here. | |
| `beams.py` | The beam step, the cache reorder it forces, and a count of cache blocks that beams could share | |
| `grammar.py` | A small JSON grammar as a state machine over characters, and the token masks made from it | |
| `01_distributions.py` | What temperature, top-k and top-p do to the scores after a sure prompt and an open one | GPU |
| `02_generate.py` | The same prompt continued under seven settings, with repetition and likelihood measured | GPU |
| `03_sampler_cost.py` | Time of each sampler next to the decode step, for 1 and 32 sequences, on GPU and CPU | GPU |
| `04_beam_search.py` | Beam search by hand: the text it finds, then step time, reorder time and cache per beam | GPU |
| `05_constrained_output.py` | Free sampling against masked sampling, and the mask worked out per step or looked up | GPU |

## Run

```bash
uv run python 16-choosing-the-next-token/01_distributions.py
bash 16-choosing-the-next-token/run.sh        # all five, keeping the output in results/
```

## What you should see

On a DGX Spark:

```
prompt: 'Once upon a time, there was a' | V = 151936
top-k with k = 10 keeps 10 tokens holding 0.396 of the probability
top-p with p = 0.9 keeps 1191 tokens holding 0.9

temperature 1.5
  tokens to choose from, on average: 151936 | repeated three-token runs: 0 % | mean log-probability: -9.3

batch of 32 | V = 151936 | forward pass: 32.17 ms
  all of them: 6.672 ms, 20.7 % of the forward pass
  top-p 0.9 on the CPU: 94.9 ms, 295 % of the forward pass

context 2048 | 1 beams | step 27.3 ms | reorder 0.0 ms | cache 227 MB | 130 blocks, or 130 if shared
context 2048 | 8 beams | step 44.8 ms | reorder 14.71 ms | cache 1813 MB | 1040 blocks, or 137 if shared

  parse as the object asked for: 14 of 16 | match the grammar exactly: 5 of 16
  parse as the object asked for: 16 of 16 | match the grammar exactly: 16 of 16
  mask worked out on the spot: 22.1 ms per step
  mask looked up in the table: 0.062 ms per step
```

The full explanation is in the book, chapter 16.
