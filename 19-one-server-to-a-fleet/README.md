# 19. From one server to a fleet

What changes when one server becomes several: where each request is sent, whether it is
accepted at all, how many servers should be running, and what a token costs in the end.

A **replica** is a full copy of the model on one GPU. Here every GPU of the machine becomes
one replica, a process of its own, and a small router replays recorded traffic to them in
real time. Each request starts with its tenant's long prefix, and a replica that has kept
that prefix's keys and values answers much sooner. Parts that need more machines than one
box has (a fleet growing under a surge, hours at different levels of idleness) are simulated
from numbers measured on a real replica, and say so in their output.

## Files

| File | What it shows | Needs |
|---|---|---|
| `replica.py` | One replica: load the model, answer a request, keep a few prefixes | |
| `fleet.py` | The router, the three routing policies, the token bucket, the replay loop | |
| `simulate.py` | A fleet as bookkeeping: who waits for whom, with cold starts and retries | |
| `01_one_replica.py` | A cold start stage by stage, and a request with and without its prefix | 1 GPU |
| `02_routing.py` | Round robin, least loaded and prefix aware on the same traffic | 2+ GPUs |
| `03_admission.py` | A noisy tenant, met with an open door, a queue limit, a token allowance | 2+ GPUs |
| `04_scale_out.py` | 2, 4 and 8 replicas: does goodput grow with the fleet? | 2+ GPUs |
| `05_autoscale.py` | Simulated: a surge, and how long a cold start leaves users waiting | 1 GPU |
| `06_capacity_cost.py` | Tokens per second to dollars per million tokens and a fleet size | 1 GPU |

Start with `Replica.serve` in `replica.py`, then the three policies at the top of `fleet.py`.
On a machine with one GPU, scripts 02 to 04 print one sentence and stop.

## Run

```bash
uv run python 19-one-server-to-a-fleet/01_one_replica.py
bash 19-one-server-to-a-fleet/run.sh      # all six, keeping the output in results/
```

## What you should see

On a server with eight A100 GPUs:

```
a request: 8000 prefix tokens, 24 new tokens, 12 generated
prefix not on this replica (miss)
  first token after 257 ms, done after 561 ms
prefix kept from an earlier request (hit)
  first token after 32 ms, done after 337 ms

362 requests in 20 s, which is 18.5 a second
round robin
  prefix hits: 32 % of requests
  first token: median 1671 ms, p99 3760 ms
prefix aware
  prefix hits: 66 % of requests
  first token: median 558 ms, p99 1361 ms

token allowance
  ordinary tenants: p99 first token 814 ms, 99 % answered within 1.0 s, 0 refused
  noisy tenant: 83 % of its requests refused

8 replicas, offered 14.1 requests a second
  goodput: 13.3 a second, p99 first token 822 ms, prefix hits 73 %
```

The full explanation is in the book, chapter 19.
