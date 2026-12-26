"""A fleet on paper, for questions that need more machines or more time than we have.

Each replica serves one request at a time and every request takes `service` seconds, a
number measured on a real replica. Nothing here touches a GPU: it is bookkeeping about who
waits for whom.
"""

import heapq
import random


def arrivals(rate_at, seconds, seed=0):
    """Random arrival times. `rate_at(t)` is the average number of requests a second at t."""
    rng, t, times = random.Random(seed), 0.0, []
    while True:
        t += rng.expovariate(rate_at(t))
        if t > seconds:
            return times
        times.append(t)


def simulate(times, service, replicas, scaler=None, cold=0.0, timeout=None, retries=2):
    """Returns one row per attempt: (arrival, seconds waited before a replica started on it,
    whether the client had given up by then), and the number of replicas at the end.

    scaler(in_flight) is asked once a second how many replicas it wants. A replica it
    orders can take work `cold` seconds later. With a timeout, a client that has waited
    that long gives up and sends the request again, `retries` times at most; the replica
    still does the abandoned one.
    """
    free_at = [0.0] * replicas  # the moment each replica finishes what it already has
    todo = [(t, 0) for t in times]  # (arrival, how often this user has already retried)
    heapq.heapify(todo)
    rows, spans, check = [], [], 1.0
    while todo:
        t, tries = heapq.heappop(todo)
        while scaler and check <= t:
            in_flight = sum(a <= check < end for a, end in spans)  # waiting or being served
            for _ in range(scaler(in_flight) - len(free_at)):
                free_at.append(check + cold)  # ordered now, useful after its cold start
            check += 1.0
        r = min(range(len(free_at)), key=free_at.__getitem__)  # the replica free soonest
        begin = max(t, free_at[r])
        free_at[r] = begin + service
        spans.append((t, begin + service))
        gave_up = timeout is not None and begin - t > timeout
        if gave_up and tries < retries:
            heapq.heappush(todo, (t + timeout, tries + 1))  # the same user, asking again
        rows.append((t, begin - t, gave_up))
    return rows, len(free_at)
