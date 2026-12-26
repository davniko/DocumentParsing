"""Run and independently replay versioned, validator-directed DeepSeek reads."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import cv2

from scripts.r38_supervision import acquire, reader, transport
from scripts.r38_supervision.store import address, check, sha

from . import interruption, pool, reading, scope

_EXHAUSTED = ["completion_length"]


def request(page, image, errors):
    if errors == interruption.REPLAY:
        return reading.payload(page, image)
    if errors != _EXHAUSTED:
        return reading.payload(page, image, errors)
    # A confirmed length termination can occur before a single answer token.
    # Keep both views, all IDs, the full grammar, output allowance and reasoning
    # effort. No previous reasoning, transcription or controls enter the request.
    request = json.loads(reading.payload(page, image))
    system = request["messages"][0]
    system["content"] = (
        "Your previous attempt ran out of completion space. Reserve room for the entire "
        "answer. Plan with compact index sets, not transcriptions. Visit each cell once. "
        "When uncertain about a local attribute, mark it unresolved and continue. "
        "Check each required ID set once and immediately emit the complete JSON object.\n"
        + system["content"]
    )
    return json.dumps(request, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def rejection(page, entry):
    if interruption.identified(entry):
        return interruption.REPLAY
    _, _, status, _, data = entry
    if status == "answered":
        return acquire.validation(page, entry)["errors"]
    if (
        status == "incomplete"
        and isinstance(data, dict)
        and data.get("model") == reader.MODEL_ID
        and data.get("finish_reason") == "length"
        and data.get("completion_tokens") == transport.OUTPUT_LIMIT
        and type(data.get("reasoning_tokens")) is int
        and 0 < data["reasoning_tokens"] <= transport.OUTPUT_LIMIT
    ):
        return _EXHAUSTED
    return None


def index(records):
    """Separate the immutable original and the additional reads without changing spend history."""
    first = scope.original()["counts"]["calls"]
    check(len(records) >= first, "Missing baseline reads")
    prior = acquire.index(records[:first])
    extra = defaultdict(list)
    for entry in records[first:]:
        binding = entry[1]
        if "first_page" in binding or "task" in binding:
            continue
        check(
            set(binding)
            == {"selection", "sha256", "page_index", "raster", "request_sha256", "attempt"}
            and binding["selection"] == scope.PARENT
            and type(binding["page_index"]) is int
            and type(binding["attempt"]) is int,
            "Invalid page binding",
        )
        key = address(binding)
        check(
            binding["attempt"] == len(prior.get(key, ())) + len(extra[key]) + 1,
            "Nonconsecutive page reads",
        )
        extra[key].append(entry)
    return prior, dict(extra)


def feedback(plan, key):
    old = plan.original.get(key)
    if old is None:
        return None
    check(
        plan.pages[key] == "recovery" and old["reader_errors"] and not old["regions"],
        "Cannot overwrite a successful read",
    )
    return old["reader_errors"]


def replay(plan, key, page, image, history):
    plan.guard(key)
    check((page["source_sha256"], page["source_page_index"]) == key, "Detached source page")
    errors = feedback(plan, key)
    for i, entry in enumerate(history):
        _, binding, status, _, _ = entry
        check(i == 0 or (i == 1 and errors), "Unjustified reread")
        check(
            status
            in {
                "answered",
                "incomplete",
                "http_error",
                "unconfirmed",
                "wrong_model",
                "missing_reasoning",
            }
            and binding["selection"] == scope.PARENT
            and address(binding) == key
            and binding["raster"] == page["raster_sha256"]
            and binding["request_sha256"] == sha(request(page, image, errors)),
            "Detached refinement request",
        )
        errors = rejection(page, entry)
    return errors


def schedule(plan, lane, records, repair):
    prior, extra = index(records)
    check(extra.keys() <= plan.pages.keys(), "Foreign page reads")
    keys = plan.lane(lane)
    # Other lanes may still be running. Never start work around an unresolved call
    # in this lane, even when it falls beyond this run's limit.
    check(
        all(entry[2] != "pending" for key in keys for entry in extra.get(key, ())),
        "Unsettled page reads in selected lane",
    )
    jobs = []
    for key in keys:
        plan.guard(key)
        new = extra.get(key, ())
        if new:
            # Reconstruct every completed request, including successes and failed
            # transports. A skipped job must not conceal a changed image or prompt.
            page = plan.corpus.page(key)
            errors = replay(plan, key, page, plan.corpus.image(key), new)
            if not repair or len(new) != 1 or not errors:
                continue
        elif repair:
            continue
        else:
            errors = feedback(plan, key)
        jobs.append((key, len(prior.get(key, ())) + len(new) + 1, errors))
    return jobs


def run(lane, workers, repair, limit, send, inventory=False):
    check(workers > 0 and (limit is None or limit > 0), "Invalid run size")
    corpus = acquire.Corpus()
    plan = scope.Inventory(corpus) if inventory else scope.Plan(corpus)
    records = scope.snapshot()
    jobs = schedule(plan, lane, records, repair)[:limit]
    print(
        lane,
        len(jobs),
        dict(Counter(corpus.groups[k]["role"] for k, _, _ in jobs)),
        "prior committed",
        sum(r[3] for r in records) / transport.NANO,
        flush=True,
    )

    def work(client, job):
        key, attempt, errors = job
        plan.guard(key)
        page = corpus.page(key)
        raw = request(page, corpus.image(key), errors)
        if client is None:
            return sha(raw)
        serial, status, data, cost = transport.submit(
            client, key, page["raster_sha256"], raw, attempt
        )
        if status != "answered":
            return status, cost
        v = acquire.validation(page, (serial, None, status, cost, data))
        return ("invalid" if v["errors"] else "parsed"), cost

    if not send:
        check(len({work(None, j) for j in jobs}) == len(jobs), "Duplicate request bytes")
        return
    if jobs:
        pool.dispatch(jobs, workers, work)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "lane", choices=("recovery", "comparison", "extension", "known_form", "sparse_review")
    )
    parser.add_argument(
        "--inventory", action="store_true", help="Include independent bill annotation lanes"
    )
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--send", action="store_true")
    run(**vars(parser.parse_args()))
