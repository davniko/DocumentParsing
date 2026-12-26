"""Blind focused readings on an exact, sealed extraction. Decisions stay private.

Run python -m scripts.r38_refine.focused --through N --sha256 H --workers W
where H is the SHA-256 of extraction-NNNNN/summary.json. First omit --send to
build the exact requests without spending. --covers-only selects actual primary
faces. --limit K takes the K highest priority remaining jobs, ties by address hash.
Use --send once for fresh reads and --repair --send for one validation repair.
Rerun the same command after interruption only once outstanding calls have settled.
An updated parent can add eligible pages, never rebill a completed page.
For fresh crops the parent must include all full reviews for the selected pages.

For offline reconstruction, call index(records) on a verified scope.snapshot
prefix. Pass each returned list in order to replay, together with the current
page, proposal, cell review (or None), Controls.spans, Inventory authority and
upright BGR image. The original parent fixes the proposal and comparison
versions. Reviews added later are removed from the planning inputs. A changed
proposal, unreproducible request or ambiguous history blocks publication.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from contextlib import contextmanager

import cv2
import httpx

from scripts.r38_supervision import acquire, controls, reader, release, transport
from scripts.r38_supervision.store import PARENT, ROOT, address, check, encode, sha

from . import focus, focus_plan, pool, resolution, resolution_evidence, scope

TASK = "focus_review"
_FAILURES = {"incomplete", "http_error", "unconfirmed", "wrong_model", "missing_reasoning"}
_BINDING = {
    "task",
    "selection",
    "membership",
    "through",
    "extraction_sha256",
    "sha256",
    "page_index",
    "raster",
    "proposal_sha256",
    "review_sha256",
    "pair_sha256",
    "job_sha256",
    "request_sha256",
    "attempt",
}


def modules():
    return [sys.modules[__name__], focus, focus_plan, resolution, resolution_evidence]


def _prefixes(records, boundaries):
    """Hash each settled prefix as sha(encode(records[:through])) without a bulk copy."""
    digest = hashlib.sha256(b"[")
    result = {}
    for pos, entry in enumerate(records, 1):
        check(entry[0] == pos and entry[2] != "pending", "Unsettled extraction prefix")
        if pos > 1:
            digest.update(b",")
        digest.update(encode(entry)[:-1])
        if pos in boundaries:
            part = digest.copy()
            part.update(b"]\n")
            result[pos] = part.hexdigest()
            if result.keys() == boundaries:
                break
    check(result.keys() == boundaries, "Unknown extraction prefix")
    return result


class _Parent:
    """Verify one snapshot at a time. Retain offsets only for large page proposals."""

    def __init__(self, through, digest, prefix):
        self.through, self.digest = through, digest
        name = f"extraction-{through:05d}"
        self.directory = ROOT / name
        meta = acquire.pinned(name, digest)
        check(
            meta["parents"]
            == {**release.PARENTS, scope.ORIGINAL: scope.RECEIPT, "membership": scope.MEMBERSHIP}
            and meta["use"] == "private_review_only"
            and meta["counts"]["calls"] == through
            and meta["ledger_sha256"] == prefix,
            "Detached focused extraction",
        )
        self.files = meta["files"]
        self.pairs = {}
        self.checks = {}
        for name, target in (("pairs", self.pairs), ("cell_reviews", self.checks)):
            for _, _, row in self.rows(name):
                b = row["binding"]
                k = address(b)
                check(
                    k not in target
                    and row["training_approved"] is False
                    and b["selection"] == PARENT
                    and row["status"] != "pending"
                    and 0 < row["call_id"] <= through,
                    "Detached parent comparison",
                )
                if name == "pairs":
                    target[k] = (
                        sha(encode(row)),
                        row["parsed"] is not None,
                        tuple(b["first_page"][:2]),
                    )
                else:
                    check(b["task"] == "cell_review", "Foreign comparison")
                    target[k] = row
        self.pages = {}
        for offset, raw, row in self.rows("proposals"):
            key = row["source_sha256"], row["source_page_index"]
            pair = self.pairs.get(key)
            digest = row["proposal_sha256"]
            check(
                key not in self.pages
                and address(row["native_ref"]) == key
                and row["training_approved"] is False
                and digest == sha(encode({k: v for k, v in row.items() if k != "proposal_sha256"}))
                and (("sequence_check" in row) == bool(pair))
                and (not pair or row["sequence_check"]["evidence_sha256"] == pair[0])
                and (
                    key not in self.checks
                    or self.checks[key]["binding"]["proposal_sha256"] == digest
                ),
                "Changed extraction proposal or comparison",
            )
            self.pages[key] = (digest, offset, len(raw), sha(raw), bool(row["regions"]))
        check(
            len(self.pages) == meta["counts"]["attempted"]
            and len(self.pairs) == meta["counts"]["pair_pages"]
            and len(self.checks) == meta["counts"]["cell_reviews"]
            and self.pairs.keys() <= self.pages.keys()
            and self.checks.keys() <= self.pages.keys(),
            "Incomplete focused inputs",
        )

    def rows(self, name):
        filename = name + ".jsonl"
        digest = hashlib.sha256()
        offset = 0
        with (self.directory / filename).open("rb") as stream:
            for raw in stream:
                digest.update(raw)
                yield offset, raw, json.loads(raw)
                offset += len(raw)
        check(digest.hexdigest() == self.files[filename], "Changed extraction table")

    def get(self, key):
        _, start, length, digest, _ = self.pages[key]
        with (self.directory / "proposals.jsonl").open("rb") as stream:
            stream.seek(start)
            raw = stream.read(length)
        check(sha(raw) == digest, "Changed extraction record")
        return json.loads(raw)

    def verify_binding(self, key, b):
        check(
            key in self.pages
            and self.pages[key][4]
            and self.pages[key][0] == b["proposal_sha256"]
            and (self.pairs[key][0] if key in self.pairs else None) == b["pair_sha256"]
            and (sha(encode(self.checks[key])) if key in self.checks else None)
            == b["review_sha256"],
            "Changed parent inputs for existing focused call",
        )


def index(records):
    """Validate cross-parent uniqueness and historical snapshot pins before replay."""
    result = defaultdict(list)
    parents = defaultdict(set)
    for entry in records:
        serial, b, _, _, _ = entry
        if b.get("task") != TASK:
            continue
        check(
            set(b) == _BINDING
            and b["selection"] == PARENT
            and b["membership"] == scope.MEMBERSHIP
            and type(b["page_index"]) is int
            and type(b["attempt"]) is int
            and type(b["through"]) is int
            and 0 < b["through"] < serial,
            "Invalid focus binding",
        )
        key = address(b)
        prior = result[key]
        check(
            len(prior) < 2
            and b["attempt"] == len(prior) + 1
            and (
                not prior
                or all(b[k] == prior[0][1][k] for k in _BINDING - {"request_sha256", "attempt"})
            ),
            "Repeated or detached focused attempt",
        )
        prior.append(entry)
        parents[b["through"], b["extraction_sha256"]].add(key)
    if parents:
        prefixes = _prefixes(records, {n for n, _ in parents})
        for (n, digest), keys in parents.items():
            source = _Parent(n, digest, prefixes[n])
            for key in keys:
                source.verify_binding(key, result[key][0][1])
            del source
    return dict(result)


def _prior(cell_review, through):
    while cell_review and cell_review["call_id"] > through:
        cell_review = cell_review["previous_attempt"]
    return cell_review


_ERROR = re.compile(
    r"missing_content|malformed_or_duplicate_json|line_target_set|region_target_set|"
    r"R[0-9]{2,}:(?:missing_evidence|invalid_peer|unexpected_peer)|"
    r"(?:missing_evidence|hidden_region|invalid_column|partial_whole_line|empty_piece|"
    r"invalid_piece|incomplete_split)=[0-9]+"
)


def payload(page, proposal, image, job, authority, errors=None):
    messages = focus.messages(page, proposal, image, job, authority)
    messages[0]["content"] += "\nUse this exact output schema.\n" + json.dumps(
        focus.Review.model_json_schema(), separators=(",", ":")
    )
    if errors:
        issues = []
        for e in errors:
            check(e.startswith("schema:") or _ERROR.fullmatch(e), "Untrusted focus feedback")
            issues.append("schema_mismatch" if e.startswith("schema:") else e)
        messages.append(
            dict(
                role="user",
                content="Recheck these structural errors and return the full answer. "
                + json.dumps(list(dict.fromkeys(issues))),
            )
        )
    body = dict(
        model=reader.MODEL_ID,
        max_tokens=transport.OUTPUT_LIMIT,
        reasoning={"effort": "xhigh"},
        provider=transport.routing(True),
        response_format=dict(type="json_schema", json_schema=focus.JSON_SCHEMA_SPEC),
        messages=messages,
    )
    return json.dumps(body, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def binding(job, proposal, through, digest, raw, attempt):
    return dict(
        task=TASK,
        selection=PARENT,
        membership=scope.MEMBERSHIP,
        through=through,
        extraction_sha256=digest,
        sha256=job["sha256"],
        page_index=job["page_index"],
        raster=job["raster"],
        proposal_sha256=job["proposal_sha256"],
        review_sha256=job["review_sha256"],
        pair_sha256=proposal["sequence_check"]["evidence_sha256"]
        if "sequence_check" in proposal
        else None,
        job_sha256=job["job_sha256"],
        request_sha256=sha(raw),
        attempt=attempt,
    )


def _validate(page, proposal, job, proofs, entry):
    serial, b, status, cost, data = entry
    if status == "answered":
        check(
            data["model"] == reader.MODEL_ID
            and data["finish_reason"] == "stop"
            and type(data["reasoning_tokens"]) is int
            and data["reasoning_tokens"] > 0,
            "Unusable focused response",
        )
        result = focus.validate(page, proposal, job, data["content"], verified_spans=proofs)
    else:
        check(status in _FAILURES, "Unknown or pending focus response")
        result = dict(
            decisions=None,
            errors=["api:" + status],
            review_reasons=[],
            diagnostics={},
            training_approved=False,
            reuse_approved=False,
            job_sha256=job["job_sha256"],
        )
    return dict(
        **result,
        call_id=serial,
        binding=b,
        status=status,
        cost_or_reservation_nano=cost,
        response_sha256=sha(encode(data)),
    )


def replay(page, proposal, cell_review, proofs, authority, image, entries):
    """Rebuild the exact request and revalidate every attempt returned by index."""
    check(entries, "Missing focused attempts")
    b = entries[0][1]
    check(
        proposal["proposal_sha256"] == b["proposal_sha256"], "Changed proposal after focused call"
    )
    upstream = _prior(cell_review, b["through"])
    job = focus.plan(page, proposal, upstream, proofs, authority)
    previous = None
    for attempt, entry in enumerate(entries, 1):
        check(
            attempt == 1
            or (attempt == 2 and previous["status"] == "answered" and previous["errors"]),
            "Unjustified focus retry",
        )
        raw = payload(
            page, proposal, image, job, authority, previous["errors"] if previous else None
        )
        check(
            binding(job, proposal, b["through"], b["extraction_sha256"], raw, attempt) == entry[1],
            "Detached focused request",
        )
        previous = dict(**_validate(page, proposal, job, proofs, entry), previous_attempt=previous)
    return previous


def _complete(plan, source):
    """Nonfaces require all primary packet members and a valid pair for every later one."""
    ready = set()
    for doc in plan.corpus.db.documents:
        if doc["use"] != "bill" or tuple(doc["owner"]) not in plan.pages:
            continue
        owner = tuple(doc["owner"])
        keys = [
            (r["source_sha256"], r["source_page_index"])
            for r in doc["pages"]
            if r["artwork"] == "primary"
        ]
        check(
            keys
            and keys[0] == owner
            and doc["sequence_observed"] is True
            and doc["training_approved"] is False,
            "Detached focused sequence",
        )
        for key in keys:
            plan.guard(key)
            if key in source.pairs:
                check(source.pairs[key][2] == owner and key != owner, "Changed focused pair owner")
        if all(k in source.pages and source.pages[k][4] for k in keys) and all(
            k in source.pairs and source.pairs[k][1] for k in keys[1:]
        ):
            ready.update(keys[1:])
    return ready


def schedule(plan, source, control, existing, *, repair, covers_only):
    """Order by observed priority, independently of split size or historical label grade."""
    check(
        existing.keys() <= source.pages.keys() & plan.pages.keys(),
        "Missing previously focused page",
    )
    complete = _complete(plan, source)
    stats = Counter()
    ranked = []
    for key in sorted(source.pages):
        if key not in plan.pages:
            check(plan.authority[key]["limited_review_eligible"] is True, "Foreign extraction page")
            stats["limited"] += 1
            continue
        plan.guard(key)
        history = existing.get(key)
        digest, _, _, _, usable = source.pages[key]
        if history:
            check(history[0][1]["proposal_sha256"] == digest, "Changed proposal after focused call")
            check(history[-1][2] != "pending", "Pending focus call")
        face = plan.authority[key]["role"] == "F"
        if not usable or (not face and key not in complete):
            check(not history, "Previously focused packet no longer complete")
            stats["reader_failed" if not usable else "awaiting_pairs"] += 1
            continue
        selected = not covers_only or face
        if not history and (repair or not selected):
            continue
        page = plan.corpus.page(key)
        authority = plan.authority[key]
        proposal = source.get(key)
        review = source.checks.get(key)
        proofs = control.spans(key, page)
        through = source.through
        parent = source.digest
        errors = None
        if history:
            previous = replay(
                page, proposal, review, proofs, authority, plan.corpus.image(key), history
            )
            stats["replayed"] += 1
            if not (
                selected
                and repair
                and len(history) == 1
                and previous["status"] == "answered"
                and previous["errors"]
            ):
                continue
            through, parent = (
                previous["binding"]["through"],
                previous["binding"]["extraction_sha256"],
            )
            review = _prior(review, through)
            errors = previous["errors"]
        job = focus.plan(page, proposal, review, proofs, authority)
        if not (job["line_ids"] or job["region_ids"]):
            check(not history, "Lost focus questions")
            stats["no_targets"] += 1
            continue
        ranked.append((key, job, through, parent, errors))
    ranked.sort(key=lambda t: (-t[1]["priority"], sha(encode(t[0]))))
    return ranked, stats


def _submit(client, record, raw):
    req = json.loads(raw, object_pairs_hook=transport._unique)
    check(
        set(record) == _BINDING
        and record["task"] == TASK
        and record["selection"] == PARENT
        and record["membership"] == scope.MEMBERSHIP
        and record["attempt"] in (1, 2)
        and record["request_sha256"] == sha(raw)
        and set(req)
        == {"model", "max_tokens", "reasoning", "provider", "response_format", "messages"}
        and req["model"] == reader.MODEL_ID
        and req["max_tokens"] == transport.OUTPUT_LIMIT
        and req["provider"] == transport.routing(True)
        and req["provider"]["zdr"] is True
        and req["provider"]["data_collection"] == "deny"
        and req["provider"]["require_parameters"] is True
        and req["reasoning"] == {"effort": "xhigh"}
        and json.dumps(req["response_format"])
        == json.dumps(dict(type="json_schema", json_schema=focus.JSON_SCHEMA_SPEC)),
        "Unsafe focused request",
    )
    del req
    serial = transport.reserve(record)
    try:
        response = client.post(transport.URL, content=raw, follow_redirects=False)
        status, data, cost = transport.extract(response)
    except (
        httpx.HTTPError,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        ArithmeticError,
    ) as exc:
        status, data, cost = "unconfirmed", {"error_type": type(exc).__name__}, transport.RESERVE
    transport.finish(serial, status, data, cost)
    return serial, record, status, cost, data


def _work(client, plan, source, control, item):
    key, job, through, digest, errors = item
    plan.guard(key)
    proposal = source.get(key)
    page = plan.corpus.page(key)
    proofs = control.spans(key, page)
    authority = plan.authority[key]
    check(
        job
        == focus.plan(page, proposal, _prior(source.checks.get(key), through), proofs, authority),
        "Changed scheduled focus job",
    )
    raw = payload(page, proposal, plan.corpus.image(key), job, authority, errors)
    record = binding(job, proposal, through, digest, raw, 2 if errors else 1)
    if client is None:
        return record["request_sha256"], len(raw)
    entry = _submit(client, record, raw)
    result = _validate(page, proposal, job, proofs, entry)
    outcome = entry[2]
    if outcome == "answered":
        outcome = "invalid" if result["errors"] else "parsed"
    return outcome, entry[3]


@contextmanager
def _single_sender(send):
    # The unique SQLite binding includes the parent, so concurrent jobs with
    # different parents need a common lock. No lock file or database edit.
    if not send:
        yield
        return
    fd = os.open(transport.DB.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def run(through, sha256, workers, limit=None, repair=False, send=False, covers_only=False):
    check(
        type(through) is int
        and through > 0
        and re.fullmatch("[0-9a-f]{64}", sha256)
        and type(workers) is int
        and workers > 0
        and (limit is None or (type(limit) is int and limit > 0)),
        "Invalid focused run",
    )
    begin = time.monotonic()
    with _single_sender(send):
        records = scope.snapshot()
        history = index(records)
        source = _Parent(through, sha256, _prefixes(records, {through})[through])
        plan = scope.Inventory(acquire.Corpus())
        control = controls.Controls()
        ranked, stats = schedule(
            plan, source, control, history, repair=repair, covers_only=covers_only
        )
        jobs = ranked[:limit]
        # A crop terminates full-cell work on that page. Refuse stale first
        # crops even after the full reviewer has released the shared lock.
        # Repairs and replays still bind the original comparison via _prior.
        fresh = {job[0] for job in jobs if job[0] not in history}
        check(
            not any(
                b.get("task") == "cell_review" and address(b) in fresh
                for serial, b, *_ in records
                if serial > through
            ),
            "Selected focus page has a later full review. Use a settled extraction including it",
        )
        spent = sum(r[3] for r in records)
        print(
            json.dumps(
                dict(
                    through=through,
                    eligible=len(ranked),
                    selected=len(jobs),
                    dispositions=dict(stats),
                    tiers=dict(Counter(t[1]["tier"] for t in jobs)),
                    arms=dict(Counter(t[1]["arm"] for t in jobs)),
                    cost_or_reservation_nano=spent,
                    limit_nano=transport.LIMIT,
                    reserve_nano=transport.RESERVE,
                    free_slots_at_snapshot=(transport.LIMIT - spent) // transport.RESERVE,
                    planning_seconds=round(time.monotonic() - begin, 3),
                ),
                sort_keys=True,
            ),
            flush=True,
        )

        def work(client, item):
            return _work(client, plan, source, control, item)

        if send:
            # pool.dispatch consumes from the right.
            if jobs:
                pool.dispatch(list(reversed(jobs)), workers, work)
        else:
            start = time.monotonic()
            checks = [work(None, t) for t in jobs]
            check(len({d for d, _ in checks}) == len(jobs), "Duplicate focused request")
            print(
                json.dumps(
                    dict(
                        request_bytes=sum(n for _, n in checks),
                        preparation_seconds=round(time.monotonic() - start, 3),
                    )
                ),
                flush=True,
            )


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--send", action="store_true")
    parser.add_argument("--covers-only", action="store_true")
    run(**vars(parser.parse_args()))
