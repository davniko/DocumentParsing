"""Blind page comparisons for authorized bill owners, including partial artwork chains."""

from __future__ import annotations

import argparse
import os

import cv2

from scripts.r38_supervision import acquire, sequence, transport
from scripts.r38_supervision.store import address, check, sha

from . import dispatch, pool, scope


def members(plan):
    corpus = plan.corpus
    links = {}
    seen = set()
    for doc in corpus.db.documents:
        if doc["use"] != "bill" or tuple(doc["owner"]) not in plan.pages:
            continue
        first = tuple(doc["owner"])
        plan.guard(first)
        base = corpus.groups[first]
        check(
            doc["sequence_observed"] is True
            and doc["training_approved"] is False
            and doc["split"] == base["split"]
            and base["role"] == "F",
            "Restricted sequence",
        )
        for idx, p in enumerate(doc["pages"]):
            key = p["source_sha256"], p["source_page_index"]
            check(p["page_index"] == idx and (idx == 0) == (key == first), "Detached sequence")
            if p["artwork"] != "primary":
                check(
                    p["artwork"] in ("repeat", "reserved")
                    and p["role"] == "L"
                    and key not in corpus.db.pages,
                    "Forbidden artwork",
                )
                continue
            plan.guard(key)
            g = corpus.groups[key]
            native = corpus.db.pages[key]
            check(
                key not in seen
                and address(g) == address(native) == key
                and g["owner"] == doc["owner"]
                and g["use"] == "bill"
                and g["role"] == p["role"]
                and all(g[k] == base[k] for k in ("split", "split_group_id", "isolation_group_id"))
                and native["pdf_id"] == doc["pdf_id"]
                and native["logical_index"] == idx
                and native["raster_sha256"] == p["raster_sha256"],
                "Detached pair",
            )
            seen.add(key)
            if idx:
                links[key] = first
    check(
        seen == {k for k in plan.pages if corpus.groups[k]["use"] == "bill"}, "Missing bill pages"
    )
    return links


def history(plan, records):
    links = members(plan)
    pairs = acquire.index((r for r in records if "task" not in r[1]), pairs=True)
    prior, new = dispatch.index(records)
    singles = {**prior, **new}
    check(pairs.keys() <= links.keys(), "Foreign pair")
    tasks = []
    for k, h in pairs.items():
        check(1 <= len(h) <= 2 and k in singles and links[k] in singles, "Unbound pair")
        tasks.append((k, links[k], *reversed(h)))
    missing = [
        (k, v, ())
        for k, v in links.items()
        if k not in pairs
        and k in singles
        and v in singles
        and all(singles[x][-1][2] != "pending" for x in (k, v))
    ]
    return tasks, missing


def run(lane, workers, repair, send, inventory=False):
    check(workers > 0, "Invalid worker count")
    corpus = acquire.Corpus()
    plan = scope.Inventory(corpus) if inventory else scope.Plan(corpus)
    keys = set(plan.lane(lane))
    tasks, missing = history(plan, scope.snapshot())
    jobs = []
    for item in tasks:
        if item[0] not in keys:
            continue
        evidence = sequence.replay(corpus, item)
        if (
            repair
            and evidence["status"] == "answered"
            and evidence["errors"]
            and not evidence["previous_attempt"]
        ):
            jobs.append((item[0], item[1], evidence["errors"]))
    if not repair:
        jobs.extend(job for job in missing if job[0] in keys)
    print("New comparisons", len(jobs), flush=True)

    def work(client, job):
        key, first, errors = job
        a, b, raw = sequence.packet(corpus, key, first, errors)
        if client is None:
            return sha(raw)
        _, status, data, cost = transport.submit(
            client,
            key,
            b["raster_sha256"],
            raw,
            2 if errors else 1,
            first_page=[*first, a["raster_sha256"]],
        )
        if status != "answered":
            return status, cost
        v = sequence.validation(a, b, status, data)
        return ("invalid" if v["errors"] else "parsed"), cost

    if send and jobs:
        pool.dispatch(jobs, workers, work)
    elif not send:
        check(len({work(None, j) for j in jobs}) == len(jobs), "Duplicate comparisons")


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane")
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--send", action="store_true")
    run(**vars(parser.parse_args()))
