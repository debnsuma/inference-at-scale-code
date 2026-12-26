"""Fast checks for the fleet chapter. No GPU and no download: a tiny random model, fake
replicas made of threads, and the simulator against a formula from queueing theory."""

import queue
import sys
import threading
import time
from pathlib import Path

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

CODE = Path(__file__).resolve().parent.parent / "19-one-server-to-a-fleet"
for name in ("replica", "fleet", "simulate"):  # another chapter may own a file of this name
    sys.modules.pop(name, None)
sys.path.insert(0, str(CODE))

import fleet  # noqa: E402
import replica  # noqa: E402
import simulate  # noqa: E402

sys.path.remove(str(CODE))


@pytest.fixture()
def small(monkeypatch):
    """A replica around a tiny model, with a request small enough for a CPU."""
    monkeypatch.setattr(replica, "PREFIX", 40)
    monkeypatch.setattr(replica, "QUESTION", 6)
    monkeypatch.setattr(replica, "ANSWER", 5)
    monkeypatch.setattr(replica, "SLOTS", 2)
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=97, hidden_size=64, intermediate_size=128, head_dim=16,
                      num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=256)
    return replica.Replica(Qwen3ForCausalLM(cfg).eval())


def greedy(model, tenant, request):
    """The same answer with no cache at all: the whole prompt again for every token."""
    ids = torch.cat([replica.random_ids(40, tenant, 97),
                     replica.random_ids(6, 10_000 + request, 97)], dim=1)
    tokens = []
    with torch.no_grad():
        for _ in range(5):
            tokens.append(model(ids).logits[0, -1].argmax().item())
            ids = torch.cat([ids, torch.tensor([[tokens[-1]]])], dim=1)
    return tokens


def test_a_hit_gives_the_same_tokens_as_a_miss(small):
    miss = small.serve(3, 0)
    hit = small.serve(3, 0)
    assert (miss["hit"], hit["hit"]) == (False, True)
    assert miss["tokens"] == hit["tokens"] == greedy(small.model, 3, 0)


def test_a_kept_prefix_serves_a_different_question_correctly(small):
    small.serve(3, 0)
    for request in (1, 2, 3):  # the prefix is reused again and again and must stay intact
        r = small.serve(3, request)
        assert r["hit"] and r["tokens"] == greedy(small.model, 3, request)
        assert small.prefixes[3].get_seq_length() == 40


def test_the_least_recently_used_prefix_is_dropped(small):
    small.serve(1, 0)
    small.serve(2, 0)
    small.serve(1, 1)  # tenant 1 is now the most recently used
    small.serve(3, 0)  # two slots only: tenant 2 has to go
    assert list(small.prefixes) == [1, 3]
    assert small.serve(2, 1)["hit"] is False


def test_a_replica_keeps_only_as_many_prefixes_as_it_has_slots(small):
    small.slots = 1
    small.serve(1, 0)
    small.serve(2, 0)
    assert list(small.prefixes) == [2]


def test_round_robin_takes_each_replica_in_turn():
    picks = [fleet.round_robin(0, [0, 0, 0]) for _ in range(6)]
    assert sorted(picks[:3]) == [0, 1, 2] and picks[:3] == picks[3:]


def test_least_loaded_picks_the_emptiest():
    assert fleet.least_loaded(0, [3, 1, 2, 5]) == 1
    assert {fleet.least_loaded(0, [1, 0, 0]) for _ in range(50)} == {1, 2}  # ties: either


def test_favourites_are_stable_when_a_replica_leaves():
    for tenant in range(50):
        eight, seven = fleet.favourites(tenant, 8), fleet.favourites(tenant, 7)
        assert sorted(eight) == list(range(8))
        assert seven == [r for r in eight if r != 7]  # only replica 7's tenants move
    firsts = {fleet.favourites(tenant, 8)[0] for tenant in range(200)}
    assert firsts == set(range(8))  # every replica is somebody's favourite


def test_prefix_aware_spills_only_when_the_favourite_is_behind():
    order = fleet.favourites(5, 4)
    busy = [0, 0, 0, 0]
    assert fleet.prefix_aware(5, busy) == order[0]
    busy[order[0]] = fleet.SPILL
    assert fleet.prefix_aware(5, busy) == order[0]  # still within the allowance
    busy[order[0]] = fleet.SPILL + 1
    assert fleet.prefix_aware(5, busy) == order[1]  # too far behind: the second choice
    assert fleet.prefix_aware(5, busy, spill=fleet.SPILL + 1) == order[0]  # a larger allowance


def test_token_bucket_refills_at_its_rate():
    bucket = fleet.TokenBucket(rate=10, burst=20)
    assert bucket.take(20, now=0.0)
    assert not bucket.take(1, now=0.0)
    assert bucket.take(5, now=0.5)  # half a second at 10 a second
    assert not bucket.take(1, now=0.5)
    assert not bucket.take(21, now=100.0)  # never more than the burst
    assert bucket.take(20, now=100.0)


def test_trace_is_ordered_seeded_and_about_the_right_size():
    trace = fleet.make_trace(rate=50, seconds=40, tenants=10)
    assert trace == fleet.make_trace(rate=50, seconds=40, tenants=10)
    times = [t for t, _ in trace]
    assert times == sorted(times) and times[-1] <= 40
    assert abs(len(trace) - 2000) < 200  # 50 a second for 40 seconds, give or take
    counts = [sum(tenant == k for _, tenant in trace) for k in range(10)]
    assert counts[0] > 2 * counts[9]  # a few tenants send most of the traffic


def test_summarise_counts_only_what_met_the_target():
    rows = [{"arrival": 1.0, "ttft": 0.1, "hit": True}, {"arrival": 2.0, "ttft": 0.9, "hit": False},
            {"arrival": 4.0}]  # the last one was refused
    s = fleet.summarise(rows, slo=0.5)
    assert (s["requests"], s["rejected"]) == (3, 1)
    assert s["hit_rate"] == 0.5
    assert s["good_share"] == pytest.approx(1 / 3)
    assert s["goodput"] == pytest.approx(1 / 4.0)
    assert fleet.percentile(list(range(100)), 0.99) == 99


def fake_fleet(n, seconds):
    """Threads that behave like replica processes: take a job, sleep, report."""
    inboxes, outbox = [queue.Queue() for _ in range(n)], queue.Queue()

    def work(gpu):
        while True:
            job = inboxes[gpu].get()
            if job is None:
                return
            if job == "forget":
                continue
            started = time.time()
            time.sleep(seconds)
            outbox.put((job[0], gpu, started + seconds / 2, started + seconds, True))

    for gpu in range(n):
        threading.Thread(target=work, args=(gpu,), daemon=True).start()
    return inboxes, outbox


def test_replay_sends_everything_and_measures_the_wait():
    inboxes, outbox = fake_fleet(2, 0.02)
    trace = [(0.01 * i, i % 3) for i in range(20)]
    rows = fleet.replay(trace, fleet.least_loaded, inboxes, outbox)
    assert len(rows) == 20 and all(r["ttft"] >= 0.009 for r in rows)
    assert {r["gpu"] for r in rows} == {0, 1}
    for inbox in inboxes:
        inbox.put(None)


def test_replay_one_slow_replica_makes_requests_queue():
    inboxes, outbox = fake_fleet(1, 0.03)
    trace = [(0.0, 0)] * 5  # five at once, one replica: the last waits for four others
    rows = fleet.replay(trace, fleet.round_robin, inboxes, outbox)
    assert max(r["ttft"] for r in rows) > 4 * 0.03
    inboxes[0].put(None)


def test_replay_refused_requests_reach_no_replica():
    inboxes, outbox = fake_fleet(2, 0.01)
    trace = [(0.005 * i, i % 2) for i in range(10)]
    rows = fleet.replay(trace, fleet.least_loaded, inboxes, outbox,
                        admit=lambda tenant, now, busy: tenant == 0)
    assert all(("ttft" in r) == (r["tenant"] == 0) for r in rows)
    for inbox in inboxes:
        inbox.put(None)


def test_simulator_matches_the_queueing_formula():
    # One server, fixed service time s, random arrivals: mean wait = busy * s / (2 * (1 - busy)).
    for busy in (0.5, 0.8):
        times = simulate.arrivals(lambda t, rate=busy: rate, 100_000 / busy)
        rows, _ = simulate.simulate(times, 1.0, 1)
        mean = sum(wait for _, wait, _ in rows) / len(rows)
        assert mean == pytest.approx(busy / (2 * (1 - busy)), rel=0.05)


def test_simulator_no_waiting_when_requests_are_far_apart():
    rows, replicas = simulate.simulate([0.0, 5.0, 10.0], 1.0, 1)
    assert [wait for _, wait, _ in rows] == [0.0, 0.0, 0.0] and replicas == 1


def test_simulator_a_new_replica_helps_only_after_its_cold_start():
    times = [0.5 + 0.5 * i for i in range(40)]  # two a second, one replica does one a second
    slow, _ = simulate.simulate(times, 1.0, 1)
    fast, final = simulate.simulate(times, 1.0, 1, scaler=lambda in_flight: 2, cold=3.0)
    assert final == 2
    assert max(w for _, w, _ in fast) < max(w for _, w, _ in slow)
    early = [w for (t, w, _), (_, w0, _) in zip(fast, slow, strict=True) if t < 2.0 and w != w0]
    assert early == []  # before the order and the cold start nothing changes


def test_simulator_retries_add_work_and_are_bounded():
    times = [0.0] * 10  # ten at once, one replica, one second each
    rows, _ = simulate.simulate(times, 1.0, 1, timeout=2.0, retries=2)
    assert len(rows) > 10 and sum(gave_up for _, _, gave_up in rows) > 0
    same, _ = simulate.simulate(times, 1.0, 1, timeout=2.0, retries=0)
    assert len(same) == 10
    assert len(rows) <= 10 * 3  # nobody asks more than three times
