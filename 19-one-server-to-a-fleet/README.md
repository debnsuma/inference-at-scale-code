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
| `02b_routing_settings.py` | The same comparison at five loads and with other slots and spill allowances | 2+ GPUs |
| `03_admission.py` | A noisy tenant, met with an open door, a queue limit, a token allowance | 2+ GPUs |
| `04_scale_out.py` | 2, 4 and 8 replicas: does goodput grow with the fleet? | 2+ GPUs |
| `05_autoscale.py` | Simulated: a surge, and how long a cold start leaves users waiting | 1 GPU |
| `06_capacity_cost.py` | Tokens per second to dollars per million tokens and a fleet size | 1 GPU |

Start with `Replica.serve` in `replica.py`, then the three policies at the top of `fleet.py`.
On a machine with one GPU, scripts 02 to 04 print one sentence and stop.
The two routing scripts take the longest: between them they replay two dozen stretches of
traffic of half a minute to a minute each.

## Run

```bash
uv run python 19-one-server-to-a-fleet/01_one_replica.py
bash 19-one-server-to-a-fleet/run.sh      # all seven, keeping the output in results/
```

## What you should see

On a server with eight A100 GPUs:

```
a request: 8000 prefix tokens, 24 new tokens, 12 generated
prefix not on this replica (miss)
  first token after 257 ms, done after 548 ms
prefix kept from an earlier request (hit)
  first token after 30 ms, done after 321 ms

1132 requests in 60 s, which is 19.5 a second
round robin
  prefix hits: 34 % of requests
  first token: median 3788 ms, p99 10103 ms
prefix aware
  prefix hits: 75 % of requests
  first token: median 473 ms, p99 1495 ms
  goodput: 16.8 requests a second within 1.0 s, which is 89 % of them

80 % load, 19.3 requests a second
  round robin: hits 33 %, median 1893 ms, p99 4866 ms, within 1 s 21 %, within 0.5 s 10 %
  prefix aware: hits 77 %, median 336 ms, p99 1272 ms, within 1 s 96 %, within 0.5 s 67 %
3 slots, spill 2 at 30 % load
  round robin: hits 12 %, median 258 ms, p99 375 ms, within 1 s 100 %, within 0.5 s 100 %
  prefix aware: hits 73 %, median 256 ms, p99 1184 ms, within 1 s 98 %, within 0.5 s 79 %

token allowance
  ordinary tenants: p99 first token 842 ms, 100 % answered within 1.0 s, 0 refused
  noisy tenant: 84 % of its requests refused

8 replicas, offered 14.3 requests a second
  goodput: 13.4 a second, p99 first token 790 ms, prefix hits 74 %
```

The full explanation is in the book, chapter 19.
