# 3. Measuring inference

What limits a language model server, and how to find out. The scripts measure the numbers
a server is judged by, the two speed limits of a GPU (memory bandwidth and compute rate),
and where the time of one decode step goes. Then they show the consequence: many sequences
can share one decode step at little extra cost, and its time can be predicted.

| File | What it shows |
|---|---|
| `01_request_metrics.py` | TTFT, TPOT, end-to-end latency, then percentiles and goodput as a queue fills |
| `02_machine_limits.py` | memory bandwidth, compute rate, and a walk along the roofline between them |
| `03_two_regimes.py` | prefill presses against the compute limit, a decode step does not |
| `04_decode_overhead.py` | a decode step, the moment Python had queued it, and a tiny twin of the model |
| `05_decode_parts.py` | the same step timed part by part: attention, feed-forward, norms, output layer |
| `06_batch_decode.py` | one decode step for 1 to 256 sequences at once |
| `07_back_of_envelope.py` | the step time predicted from the machine's limits, beside the measurement |
| `metrics.py` | percentile, random arrivals, a first-come first-served queue |
| `roofline.py` | the two limits, the roofline, the size of a pass, the prediction |

Run one script, or all of them (about three minutes on one GPU):

    uv run python 03-measuring-inference/06_batch_decode.py
    bash 03-measuring-inference/run.sh

The model is downloaded on first use. On a DGX Spark, `06_batch_decode.py` prints lines like

    B = 1: one step 24.7 ms, 40 tokens/s from the GPU, 40.5 tokens/s for each sequence
    B = 64: one step 28.4 ms, 2251 tokens/s from the GPU, 35.2 tokens/s for each sequence
    B = 256: one step 59.2 ms, 4321 tokens/s from the GPU, 16.9 tokens/s for each sequence

and `04_decode_overhead.py` shows how much of a step is the cost of asking for it:

    the whole step: 25.0 ms
    Python had queued all of it after: 8.1 ms
    the same step in the tiny twin: 8.1 ms (1190 times fewer weights)

The full explanation is in the book, [chapter 3](https://debnsuma.github.io/inference-at-scale/03-measuring-inference.html).
