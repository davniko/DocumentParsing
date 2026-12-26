"""Bound concurrent R38 requests by the shared ledger. Never write a reservation here."""

from __future__ import annotations

import os
import sqlite3
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing
from threading import Event, local

import httpx

from scripts.r38_supervision import transport
from scripts.r38_supervision.store import check

_REQUEST_TIMEOUT = 600
_SQL_TIMEOUT = 60
# If all capacity is held elsewhere, allow a full network timeout and one
# settlement lock timeout. Never clear a pending reservation, even after this wait.
_STALL_TIMEOUT = _REQUEST_TIMEOUT + _SQL_TIMEOUT
_POLL_SECONDS = 1
_REFUSAL = "Budget insufficient including pending requests"
_DEFERRED = object()
_CONTINUE = {"parsed", "invalid", "incomplete"}


class BudgetBlocked(RuntimeError):
    """Unsent jobs remain. Resume via the caller's ledger preflight."""


def _capacity(db):
    """One read transaction per refill, including all dispatchers and pending calls."""
    hold = transport.RESERVE
    used, pending, bad = transport.capacity(db)
    check(not bad and 0 <= used <= transport.LIMIT, "Corrupt or over-budget ledger")
    return (transport.LIMIT - used) // hold, pending


def dispatch(jobs, workers, work):
    """Call work(client, job) once per admitted request. Only pre-wire refusals may retry.

    The callback owns one transport reservation and settlement. It returns an
    outcome and cost in nanodollars. The caller's job list remains unchanged.
    """
    check(type(workers) is int and workers > 0, "Invalid worker count")
    queue = deque(jobs)
    if not queue:
        return
    count = len(queue)
    workers = min(workers, count)
    current = local()

    def sending(request):
        # Both transport.submit and recheck.submit reserve before client.post.
        # A local work item stops needing provisional room once the hold is in
        # SQLite. This hook fires before HTTPX hands the request to its transport.
        current.sent.set()

    def execute(client, job, sent):
        current.sent = sent
        try:
            return work(client, job)
        except ValueError as exc:
            # Another process can win the last slot after our snapshot. The
            # existing atomic reserve check is authoritative. Fail closed if its
            # signal changes or if the callback has begun any HTTP request.
            if not sent.is_set() and exc.args == (_REFUSAL,):
                return _DEFERRED
            raise
        finally:
            del current.sent

    active = {}
    totals = Counter()
    failures = []
    total = 0
    start = progress = time.monotonic()
    client = None
    print(f"{count} requests scheduled, at most {workers} outstanding", flush=True)
    with ExitStack() as stack:
        db = stack.enter_context(
            closing(
                sqlite3.connect(
                    transport.DB.resolve().as_uri() + "?mode=ro",
                    uri=True,
                    timeout=_SQL_TIMEOUT,
                    isolation_level=None,
                )
            )
        )
        while active or (queue and not failures):
            polling = False
            if queue and not failures and len(active) < workers:
                # Count provisional holds BEFORE reading SQLite. A worker passing
                # the hook during the read can only reduce this wave, never grow it.
                preparing = sum(not sent.is_set() for _, sent in active.values())
                slots, pending = _capacity(db)
                room = min(workers - len(active), len(queue), max(0, slots - preparing))
                if not active and not room and not pending:
                    raise BudgetBlocked(
                        f"Insufficient budget for a full reservation, {len(queue)} unsent"
                    )
                if not active and time.monotonic() - progress >= _STALL_TIMEOUT:
                    raise BudgetBlocked(
                        f"No reservation progress, {pending} pending, {len(queue)} unsent"
                    )
                if room and client is None:
                    client = stack.enter_context(
                        httpx.Client(
                            timeout=_REQUEST_TIMEOUT,
                            trust_env=False,
                            headers={
                                "Content-Type": "application/json",
                                "Authorization": "Bearer " + os.environ["OPENROUTER_API_KEY"],
                            },
                            event_hooks={"request": [sending]},
                        )
                    )
                    pool = stack.enter_context(ThreadPoolExecutor(max_workers=workers))
                for _ in range(room):
                    job = queue.pop()
                    sent = Event()
                    active[pool.submit(execute, client, job, sent)] = (job, sent)
                if not active:
                    time.sleep(_POLL_SECONDS)
                    continue
                polling = bool(queue and len(active) < workers)

            completed, _ = wait(
                active, timeout=_POLL_SECONDS if polling else None, return_when=FIRST_COMPLETED
            )
            if not completed:
                continue
            # Drain the entire completed set. On an error stop scheduling, but
            # let other paid work settle and collect every outstanding result.
            for future in completed:
                job, _ = active.pop(future)
                try:
                    result = future.result()
                    if result is _DEFERRED:
                        queue.append(job)
                        continue
                    outcome, cost = result
                    check(
                        type(cost) is int and 0 <= cost <= transport.RESERVE,
                        "Invalid callback cost",
                    )
                    check(
                        outcome in _CONTINUE
                        or outcome
                        in {"missing_reasoning", "wrong_model", "unconfirmed", "http_error"},
                        "Unknown paid outcome",
                    )
                    totals[outcome] += 1
                    total += cost
                    progress = time.monotonic()
                    check(outcome in _CONTINUE, f"Paid batch stopped on {outcome}")
                except Exception as exc:
                    failures.append(exc)
            print(
                f"{time.monotonic() - start:.1f}s {totals.total()}/{count} {dict(totals)} "
                f"${total / transport.NANO:.6f} {len(active)} outstanding",
                flush=True,
            )
    if failures:
        if len(failures) == 1:
            raise failures[0]
        raise ExceptionGroup("Paid batch stopped", failures)
    check(totals.total() == count, "Missing paid result")
