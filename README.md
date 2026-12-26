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

| Folder | What it is about | Book chapter |
|---|---|---|
| [01-introduction](01-introduction) | You type a question and words start to appear. | [1. Inference at scale: an introduction](https://debnsuma.github.io/inference-at-scale/01-introduction.html) |
| [02-kv-cache](02-kv-cache) | Left to itself, a language model rereads everything it has written before adding each new word. | [2. The KV cache](https://debnsuma.github.io/inference-at-scale/02-kv-cache.html) |
| [03-measuring-inference](03-measuring-inference) | Before a serving system can be made faster, someone has to say what "fast" means and find out what is holding it back. | [3. Measuring inference](https://debnsuma.github.io/inference-at-scale/03-measuring-inference.html) |
| [04-batching](04-batching) | A GPU that writes one token for one user is doing almost nothing. | [4. Batching](https://debnsuma.github.io/inference-at-scale/04-batching.html) |
| [05-cache-memory](05-cache-memory) | A server cannot know how long an answer will be until the answer is finished. | [5. Paging the KV cache](https://debnsuma.github.io/inference-at-scale/05-cache-memory.html) |
| [06-smaller-cache](06-smaller-cache) | Every token a model reads leaves a row behind in the KV cache, and the size of that row decides how many people one GPU can serve. | [6. A smaller cache for every token](https://debnsuma.github.io/inference-at-scale/06-smaller-cache.html) |
| [07-scheduling](07-scheduling) | A GPU that serves many people is never short of things to do. | [7. Scheduling: what the GPU works on next](https://debnsuma.github.io/inference-at-scale/07-scheduling.html) |
| [08-speculative-decoding](08-speculative-decoding) | A large model writes one token per pass, and most of the GPU waits while it does. | [8. Speculative decoding](https://debnsuma.github.io/inference-at-scale/08-speculative-decoding.html) |
| [09-attention-kernels](09-attention-kernels) | Attention, written the obvious way, builds an enormous table of scores, uses it for a moment and throws it away. | [9. Attention that fits in fast memory](https://debnsuma.github.io/inference-at-scale/09-attention-kernels.html) |
| [10-prefix-reuse](10-prefix-reuse) | Most prompts a server receives begin with words it has already read: the same instructions, the same examples, the same conversation as a minute ago. | [10. Reusing prefixes across many requests](https://debnsuma.github.io/inference-at-scale/10-prefix-reuse.html) |
| [11-prefill-decode-split](11-prefill-decode-split) | Reading a prompt and writing an answer are two different jobs, and a GPU that does both is never quite right for either. | [11. Splitting prefill from decode](https://debnsuma.github.io/inference-at-scale/11-prefill-decode-split.html) |
| [12-multi-gpu-serving](12-multi-gpu-serving) | A server with eight GPUs does not make a model eight times faster by itself. | [12. One model on several GPUs](https://debnsuma.github.io/inference-at-scale/12-multi-gpu-serving.html) |
| [13-cache-does-not-fit](13-cache-does-not-fit) | A server that hands out cache memory on demand has made a promise it may not be able to keep. | [13. When the cache does not fit](https://debnsuma.github.io/inference-at-scale/13-cache-does-not-fit.html) |
| [14-smaller-weights](14-smaller-weights) | A model's weights are the largest fixed thing a server holds, and every token it writes is paid for by reading all of them once. | [14. Smaller weights](https://debnsuma.github.io/inference-at-scale/14-smaller-weights.html) |
| [15-forgetting-tokens](15-forgetting-tokens) | Every way of shrinking the KV cache met so far keeps a row for every token and makes the rows cheaper. | [15. Forgetting tokens](https://debnsuma.github.io/inference-at-scale/15-forgetting-tokens.html) |
| [16-choosing-the-next-token](16-choosing-the-next-token) | A language model never writes a word. | [16. Choosing the next token](https://debnsuma.github.io/inference-at-scale/16-choosing-the-next-token.html) |
| [17-less-overhead-per-step](17-less-overhead-per-step) | A decode step for one user is made of well over a thousand small requests to the GPU, and on some machines the requests cost more than the work. | [17. Less overhead per step](https://debnsuma.github.io/inference-at-scale/17-less-overhead-per-step.html) |
| [18-an-engine-end-to-end](18-an-engine-end-to-end) | Every earlier chapter took one idea out of a serving system and studied it alone: a cache, a batch, a block of memory, a schedule. | [18. An engine, end to end](https://debnsuma.github.io/inference-at-scale/18-an-engine-end-to-end.html) |
| [19-one-server-to-a-fleet](19-one-server-to-a-fleet) | However well one server is tuned, there is a number of requests a second beyond which it cannot go. | [19. From one server to a fleet](https://debnsuma.github.io/inference-at-scale/19-one-server-to-a-fleet.html) |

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
