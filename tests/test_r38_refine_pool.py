"""In-memory capacity snapshots and in-process HTTPX mock traffic only."""

import sqlite3
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import httpx
import pytest

from scripts.r38_refine import pool
from scripts.r38_supervision import transport

HOLD = transport.RESERVE
PINNED_REFUSAL = "Budget insufficient including pending requests"


def forbidden(*args, **kwargs):
    pytest.fail("No real submission or ledger access")


class Budget:
    """Atomic holds in a Python mapping. Exercise SQL on read-only synthetic CTE rows."""

    def __init__(self):
        self.lock = Lock()
        self.rows = {}
        self.max_reserved = 0
        self.max_pending = 0
        self.sent = Counter()
        self.refusals = 0
        self.reads = 0
        self.clients = 0
        self.open = 0

    def reserve(self, key):
        with self.lock:
            assert key not in self.rows
            used = sum(row[1] for row in self.rows.values())
            if used + HOLD > transport.LIMIT:
                self.refusals += 1
                raise ValueError(PINNED_REFUSAL)
            self.rows[key] = ("pending", HOLD, None, None)
            self.max_reserved = max(self.max_reserved, used + HOLD)
            self.max_pending = max(
                self.max_pending, sum(r[0] == "pending" for r in self.rows.values())
            )

    def settle(self, key, cost):
        with self.lock:
            assert self.rows[key] == ("pending", HOLD, None, None)
            self.rows[key] = ("answered", cost, "body", "digest")

    def on_send(self, request):
        key = int(request.content)
        assert request.url == httpx.URL("https://fake.invalid/test")
        with self.lock:
            assert self.rows[key][0] == "pending"
            self.sent[key] += 1
        return httpx.Response(200)

    def run(self, client, key, *, cost=1, pause=0.0, status="parsed"):
        self.reserve(key)
        client.post("https://fake.invalid/test", content=str(key).encode())
        if pause:
            time.sleep(pause)
        self.settle(key, cost)
        return status, cost


@pytest.fixture(autouse=True)
def budget(monkeypatch, tmp_path):
    budget = Budget()
    original_connect, original_client = sqlite3.connect, httpx.Client
    path = tmp_path / "synthetic ledger.sqlite3"

    def connect(database, *, uri, timeout, isolation_level):
        assert database == path.resolve().as_uri() + "?mode=ro"
        assert uri and isolation_level is None and timeout == 60
        db = original_connect(":memory:")
        budget.open += 1

        def execute(query, params):
            with budget.lock:
                budget.reads += 1
                rows = list(budget.rows.values())
            source = (
                ("values " + ",".join(["(?,?,?,?)"] * len(rows)))
                if rows
                else "select null,null,null,null where 0"
            )
            prefix = f"with calls(status,cost,result,digest) as ({source}) "
            return db.execute(prefix + query, [v for row in rows for v in row] + list(params))

        def close():
            db.close()
            budget.open -= 1

        return SimpleNamespace(execute=execute, close=close)

    def client(**kwargs):
        assert kwargs["trust_env"] is False
        assert kwargs["headers"]["Authorization"] == "Bearer mock-secret"
        budget.clients += 1
        return original_client(transport=httpx.MockTransport(budget.on_send), **kwargs)

    monkeypatch.setattr(transport, "DB", path)
    monkeypatch.setattr(transport, "LIMIT", 4 * HOLD)
    for fn in ("init", "reserve", "finish", "submit", "records"):
        monkeypatch.setattr(transport, fn, forbidden)
    monkeypatch.setattr(sqlite3, "connect", connect)
    monkeypatch.setattr(pool, "httpx", SimpleNamespace(Client=client))
    monkeypatch.setattr(pool, "os", SimpleNamespace(environ={"OPENROUTER_API_KEY": "mock-secret"}))
    monkeypatch.setattr(pool, "_POLL_SECONDS", 0.002)
    yield budget
    assert not path.exists() and budget.open == 0


def test_empty_or_invalid_never_opens_client(budget):
    pool.dispatch([], 5, forbidden)
    for workers in (True, -1, 0, 0.5):
        with pytest.raises(ValueError, match="worker"):
            pool.dispatch([1], workers, forbidden)
    assert not budget.clients and not budget.reads


@pytest.mark.parametrize(
    "bad",
    [
        ("pending", HOLD - 1, None, None),
        ("pending", HOLD, "body", None),
        ("pending", HOLD, None, "digest"),
        ("answered", -1, "body", "digest"),
        ("answered", HOLD + 1, "body", "digest"),
        ("answered", 1.25, "body", "digest"),
        ("answered", 0, None, "digest"),
        ("answered", 0, "body", None),
        (None, 0, None, None),
    ],
)
def test_inconsistent_rows_block_before_work(budget, bad):
    budget.rows[-1] = bad
    with pytest.raises(ValueError, match="ledger"):
        pool.dispatch([1], 10, forbidden)
    assert budget.clients == 0


def test_shared_settled_spend_closes_window_without_partial_holds(budget, monkeypatch):
    monkeypatch.setattr(transport, "LIMIT", 2 * HOLD - 1)
    budget.reserve(-1)
    budget.settle(-1, HOLD - 1)
    # Exactly one whole reservation fits, even though ten workers are permitted.
    jobs = list(range(10))
    with pytest.raises(pool.BudgetBlocked, match="9 unsent"):
        pool.dispatch(jobs, 10, budget.run)
    assert budget.sent == {9: 1} and budget.max_reserved == transport.LIMIT
    assert jobs == list(range(10))
    monkeypatch.setattr(pool.os, "environ", {})
    with pytest.raises(pool.BudgetBlocked, match="full reservation"):
        pool.dispatch([1], 1, forbidden)
    assert budget.clients == 1


def test_wait_for_other_dispatcher_without_releasing_stale_holds(budget, monkeypatch):
    monkeypatch.setattr(transport, "LIMIT", HOLD)
    budget.reserve(-1)
    monkeypatch.setattr(pool, "_STALL_TIMEOUT", 0.01)
    with pytest.raises(pool.BudgetBlocked, match="1 pending, 1 unsent"):
        pool.dispatch([1], 1, forbidden)
    assert budget.rows == {-1: ("pending", HOLD, None, None)}
    assert budget.clients == 0


def test_external_settlement_opens_space_without_a_local_active_job(budget, monkeypatch):
    monkeypatch.setattr(transport, "LIMIT", HOLD + 3)
    budget.reserve(-1)
    waits = []

    def settle_elsewhere(delay):
        assert not budget.clients
        waits.append(delay)
        budget.settle(-1, 3)

    monkeypatch.setattr(
        pool, "time", SimpleNamespace(monotonic=time.monotonic, sleep=settle_elsewhere)
    )
    pool.dispatch([1], 3, budget.run)
    assert waits == [pool._POLL_SECONDS] and budget.sent == {1: 1}
    assert budget.max_reserved == transport.LIMIT


def test_combined_spend_already_above_cap_fails_closed(budget, monkeypatch):
    for key in (-1, -2):
        budget.reserve(key)
    monkeypatch.setattr(transport, "LIMIT", 2 * HOLD - 1)
    with pytest.raises(ValueError, match="ledger"):
        pool.dispatch([1], 1, forbidden)
    assert not budget.clients


def test_concurrent_calls_finishing_together_do_not_skip_work(budget, monkeypatch, capsys):
    monkeypatch.setattr(transport, "LIMIT", 3 * HOLD + 100)
    gate = Barrier(3, timeout=5)

    def work(client, job):
        budget.reserve(job)
        client.post("https://fake.invalid/test", content=str(job).encode())
        gate.wait()
        budget.settle(job, 1)
        return ("parsed", "invalid", "incomplete")[job % 3], 1

    pool.dispatch(range(30), 12, work)
    assert budget.sent == {i: 1 for i in range(30)}
    assert budget.max_pending == 3 and budget.refusals == 0
    text = capsys.readouterr().out
    assert "30/30" in text and "mock-secret" not in text


def test_provisional_slot_held_while_worker_is_preparing(budget, monkeypatch):
    monkeypatch.setattr(transport, "LIMIT", 2 * HOLD + 1)
    entered, release = Event(), Event()

    def work(client, job):
        if job == 2:
            entered.set()
            assert release.wait(5)
        elif job == 1:
            assert entered.wait(5)
        else:
            release.set()
        return budget.run(client, job, cost=0)

    pool.dispatch([0, 1, 2], 5, work)
    assert budget.sent == {0: 1, 1: 1, 2: 1} and budget.refusals == 0


def test_two_dispatchers_racing_for_slot_retry_only_before_http(budget, monkeypatch):
    monkeypatch.setattr(transport, "LIMIT", HOLD + 10)
    # Both processes have read the same free slot. Only one can atomically claim it.
    gate = Barrier(2, timeout=5)
    lost = Event()
    tries = Counter()

    def work(client, job):
        tries[job] += 1
        if tries[job] == 1:
            gate.wait()
        try:
            budget.reserve(job)
        except ValueError:
            lost.set()
            raise
        assert lost.wait(5)
        client.post("https://fake.invalid/test", content=str(job).encode())
        budget.settle(job, 1)
        return "parsed", 1

    with ThreadPoolExecutor(max_workers=2) as runners:
        results = [runners.submit(pool.dispatch, [i], 2, work) for i in range(2)]
        for result in results:
            result.result(timeout=10)
    assert budget.refusals == 1 and budget.max_pending == 1
    assert sorted(tries.values()) == [1, 2] and budget.sent == {0: 1, 1: 1}


def test_never_retry_post_send_or_unrecognized_errors(budget):
    def after(client, job):
        budget.run(client, job)
        raise ValueError(PINNED_REFUSAL)

    def before(client, job):
        raise ValueError("unrecognized failure")

    with pytest.raises(ValueError, match="Budget insufficient"):
        pool.dispatch([1], 1, after)
    with pytest.raises(ValueError, match="unrecognized"):
        pool.dispatch([2], 1, before)
    assert budget.sent == {1: 1}


def test_fatal_status_drains_already_paid_workers_and_stops(budget):
    gate = Barrier(2, timeout=5)

    def work(client, job):
        status = "unconfirmed" if job == 5 else "parsed"
        gate.wait()
        return budget.run(client, job, status=status, pause=0 if job == 5 else 0.05)

    with pytest.raises(ValueError, match="unconfirmed"):
        pool.dispatch(range(6), 2, work)
    assert budget.sent == {5: 1, 4: 1}
    assert all(r[0] == "answered" for r in budget.rows.values())


def test_both_failures_retained(budget):
    def work(client, job):
        return budget.run(client, job, status="wrong_model")

    with pytest.raises(ExceptionGroup) as caught:
        pool.dispatch([1, 2], 2, work)
    assert len(caught.value.exceptions) == 2 and budget.sent == {1: 1, 2: 1}


@pytest.mark.parametrize(
    "result", [("parsed", True), ("invalid", -1), ("parsed", HOLD + 1), ("unknown", 0)]
)
def test_invalid_callback_never_starts_another_job(budget, result):
    starts = []

    def work(client, job):
        starts.append(job)
        return result

    with pytest.raises(ValueError):
        pool.dispatch([1, 2], 1, work)
    assert starts == [2]
