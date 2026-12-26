# Chapter 6: a smaller cache for every token

Every token a model reads leaves a row of keys and values in the KV cache. This folder
makes that row smaller in two ways: fewer key and value heads (grouped-query attention),
and fewer bits per stored number (8 or 4 instead of 16). Everything is measured, including
where the cheap version stops working.

## Files

- `gqa.py`: a small transformer with a switch for the number of key and value heads.
- `kvquant.py`: quantise on write, dequantise on read, and a random rotation, from scratch.
- `01_shared_heads.py`: the small model with 8, 4, 2 and 1 key/value heads; cache size measured.
- `02_real_model_heads.py`: which query heads of a real model read which key/value head.
- `03_key_outliers.py`: the few giant entries in real keys, and what they do to a 4-bit ruler.
- `04_quantise_cache.py`: error of the stored cache and how much attention moves, per format.
- `05_generate.py`: text generated on a quantised cache against the 16-bit text.
- `06_capacity.py`: users that fit on this GPU for each cache format.
- `07_recurrent_state.py`: a model whose layers mostly keep a fixed state and no per-token rows.

## Run it

From the repository root, on a machine with a GPU:

    uv run python 06-smaller-cache/01_shared_heads.py
    bash 06-smaller-cache/run.sh        # all of them, in order

Scripts 02 to 06 download `Qwen/Qwen3-1.7B` on first use, and script 07 downloads
`Qwen/Qwen3.5-0.8B`. Script 01 needs no download and no GPU.

## What you should see

    H = 8, H_kv = 8: K is (1, 8, 64, 8), cache 65536 bytes, formula 65536 bytes, ...
    H = 8, H_kv = 1: K is (1, 1, 64, 8), cache 8192 bytes, formula 8192 bytes, ...
    erase K,V head 0: query heads [0, 1] change

The cache shrinks in step with the key and value heads. In the real model each key/value
head is read by two neighbouring query heads. A plain 4-bit cache breaks the text almost
at once, a rotation repairs much of the damage, and keys need more bits than values.

The full explanation is in the book, chapter 6.
