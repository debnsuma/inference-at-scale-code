# Inference at Scale: the code

Short scripts that show how LLM inference works, one idea at a time, on a real GPU.

This is the code for the book **[Inference at Scale](https://debnsuma.github.io/inference-at-scale/)**.
The scripts can be read and run on their own. To learn the idea behind each one, with
diagrams and the maths, read the matching chapter of the book.

## How the code is written

- **One folder per chapter, one idea per script.** The scripts are numbered in the order
  they are meant to be read.
- **Every script is complete.** It loads the model, does one thing, and prints what it
  measured. Nothing is hidden in a shared package. Settings are constants at the top of
  the file, so change them and run again.
- **Each folder has a README** that says what the idea is, what each file does, and what
  you should see when you run it.

## Chapters

| Folder | Idea | Book chapter |
|---|---|---|
| [01-introduction](01-introduction) | What happens between a prompt and its answer, and what the user feels | [1. Inference at scale: an introduction](https://debnsuma.github.io/inference-at-scale/01-introduction.html) |
| [02-kv-cache](02-kv-cache) | Why generation is not hopelessly slow, and what the fix costs in memory | [2. The KV cache](https://debnsuma.github.io/inference-at-scale/02-kv-cache.html) |

## Run it

You need Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/). A few scripts use a tiny
model with random weights and run on a CPU; the folder README says which.

```bash
git clone https://github.com/debnsuma/inference-at-scale-code.git
cd inference-at-scale-code
make setup                                   # uv sync: creates .venv with the pinned packages

uv run python 02-kv-cache/01_naive_loop.py   # one script
bash 02-kv-cache/run.sh                      # one chapter
make run                                     # everything
make test                                    # fast checks, no GPU and no download
```

The first script that uses a real model downloads `Qwen/Qwen3-1.7B` once (about 4 GB). No
account or token is needed. To try another model, change `MODEL` at the top of a script.

## Results

`run.sh` keeps what each script printed, and the numbers it saved, in
`results/<your-gpu>/<chapter>/`. The folders already there are from the two machines the
code is tested on: a DGX Spark (one GPU, 120 GB shared with the CPU) and a server with
eight A100 80 GB GPUs. The charts and tables in the book are drawn from these files.

Its companion, [Distributed Training at Scale](https://debnsuma.github.io/distributed-training-at-scale/),
covers how the model is trained in the first place.
