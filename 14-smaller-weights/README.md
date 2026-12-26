# 14. Smaller weights

Storing a model's weights in 8 or 4 bits instead of 16, written from scratch.

Every weight is replaced by a small integer and read back by multiplying with a step. The
decisions are who shares a step (the whole matrix, a row, a piece of a row), whether the
levels are centred on zero or stretched from the smallest value to the largest, how much of
the range to cover, and whether the stored number is an integer or a small float. Each is
tried on the real weights of `Qwen/Qwen3-1.7B`, and judged by what the model then does:
its perplexity, and how often its most likely next token changes.

## Files

| File | What it shows | Needs |
|---|---|---|
| `quant.py` | The quantisers: `quantise`, `dequantise`, 8-bit float rounding, 4-bit packing, and `QuantLinear`, a layer that keeps integers. The other scripts import it. | |
| `evaluate.py` | Two passages of text and the `score` function (perplexity and next-token choices) | |
| `01_one_matrix.py` | One matrix rounded to 8 and 4 bits: one step or a step per row, symmetric or asymmetric, clipped | GPU |
| `02_number_formats.py` | 8-bit integer against 8-bit float, by the size of the weight | GPU |
| `03_whole_model.py` | All 196 matrices rounded nine ways: perplexity and choices changed | GPU |
| `04_calibrate.py` | Clip chosen per row, without data and with a calibration text | GPU |
| `05_memory_and_speed.py` | The model held in 32, 16, 8 and 4 bits: bytes, decode and prefill time | GPU |
| `06_activations.py` | Quantising what flows through a layer: static and dynamic ranges, integer arithmetic | GPU |
| `07_train_with_rounding.py` | A small network rounded after training, and trained with the rounding in place | CPU |

Start with `quant.py`: read `quantise` and `dequantise`, then `QuantLinear`.

## Run

```bash
uv run python 14-smaller-weights/01_one_matrix.py
bash 14-smaller-weights/run.sh            # all seven, keeping the output in results/
```

## What you should see

On a DGX Spark:

```
4 bits, one step for the matrix
  symmetric: weight error 91.64 %, output error 92.59 %, stored as zero 96 %
4 bits, a step per row
  symmetric: weight error 19.91 %, output error 22.51 %, stored as zero 29 %

the same weights, arithmetic in 32 bits: perplexity 20.3 | choices changed: 2.5 %
8-bit, a step per row (8.01 bits): perplexity 20.34, choices changed 2.9 %
4-bit, a step per row (4.01 bits): perplexity 36.25, choices changed 40.5 %
4-bit, a step per 128 weights (4.12 bits): perplexity 25.05, choices changed 25.6 %

4 bits, a step per row
  clip chosen without data (average 0.65): perplexity 1602.2, choices changed 58.6 %
  clip chosen with calibration (average 0.66): perplexity 24.7, choices changed 23.9 %

16-bit float: 3.2 GB of weights, 3.21 GB in use on the GPU
  decode: 24.8 ms per token, 40 tokens per second | prefill of 1024 tokens: 75 ms
8-bit integer: 1.89 GB of weights, 1.89 GB in use on the GPU
  decode: 58.6 ms per token, 17 tokens per second | prefill of 1024 tokens: 121 ms

2 bits: rounded after training 55.7 % | trained with rounding 70.6 %
```

Memory always falls with the bits. Time does not: `QuantLinear` turns the integers back
into 16-bit floats inside every call, so it shows the memory of a packed format and not the
speed of a kernel that multiplies straight from the packed bytes.

The full explanation is in the book, chapter 14.
