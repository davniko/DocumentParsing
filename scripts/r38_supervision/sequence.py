"""Blind checks of complete development sequences, separate from single-page proposals."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter

import cv2
from PIL import Image

from . import acquire, sequence_reader, transport
from .store import address, check, encode, sha


def members(corpus):
    """Use only the original owner chain, never filename, visual similarity or page adjacency."""
    result = {}
    seen = set()
    for doc in corpus.db.documents:
        if doc["owner"] is None or tuple(doc["owner"]) not in corpus.development:
            continue
        first = tuple(doc["owner"])
        check(
            doc["use"] == "bill"
            and doc["split"] in ("train", "expansion")
            and doc["sequence_observed"] is True
            and doc["training_approved"] is False,
            "Restricted sequence",
        )
        for idx, page in enumerate(doc["pages"]):
            key = page["source_sha256"], page["source_page_index"]
            check(
                key not in seen
                and key in corpus.development
                and page["page_index"] == idx
                and page["artwork"] == "primary"
                and (first == key) == (idx == 0),
                "Partial or duplicate packet",
            )
            g = corpus.groups[key]
            check(
                g["use"] == "bill"
                and g["split"] == doc["split"]
                and g["owner"] == doc["owner"]
                and g["development_eligible"] is True
                and g["training_approved"] is False
                and address(g) == address(corpus.db.pages[key]) == key
                and g["split_group_id"] == corpus.groups[first]["split_group_id"]
                and g["isolation_group_id"] == corpus.groups[first]["isolation_group_id"]
                and corpus.db.pages[key]["raster_sha256"] == page["raster_sha256"]
                and corpus.db.pages[key]["pdf_id"] == doc["pdf_id"],
                "Detached pair",
            )
            seen.add(key)
            if idx:
                result[key] = first
    check(seen == corpus.development.keys(), "Missing or unowned packet")
    return result


def packet(corpus, key, first, feedback=()):
    a = corpus.page(first)
    b = corpus.page(key)
    check(
        a["pdf_id"] == b["pdf_id"]
        and (a["source_sha256"], a["source_page_index"]) == first
        and (b["source_sha256"], b["source_page_index"]) == key
        and a["page_index"] == 0 < b["page_index"]
        and a["n_pages"] == b["n_pages"]
        and b["page_index"] < b["n_pages"],
        "Mismatched reader pair",
    )
    messages = sequence_reader.build_messages(
        a,
        Image.fromarray(corpus.image(first)[:, :, ::-1]),
        b,
        Image.fromarray(corpus.image(key)[:, :, ::-1]),
    )
    if feedback:
        messages.append(
            dict(
                role="user",
                content="Recheck the comparison. The following validation "
                "issues occurred. Cite decisive lines from both sheets for a relationship. Use "
                "null when the evidence cannot establish it. " + json.dumps(feedback),
            )
        )
    return a, b, transport.pair_payload(messages)


def validation(a, b, status, data):
    if status != "answered":
        return dict(parsed=None, diagnostics={}, errors=["api:" + status], review_reasons=[])
    check(
        data["model"] == transport.reader.MODEL_ID and data["finish_reason"] == "stop",
        "Invalid pair response",
    )
    return sequence_reader.validate_pair(
        a, b, data["content"], reasoning_tokens=data["reasoning_tokens"]
    )


def replay(corpus, item):
    key, first, entry, *history = item
    prior = None
    if history:
        (previous,) = history
        prior = replay(corpus, (key, first, previous))
        check(prior["status"] == "answered" and prior["errors"], "Unjustified pair retry")
    serial, binding, status, cost, data = entry
    check(status != "pending", "Pending pair")
    a, b, raw = packet(corpus, key, first, prior["errors"] if prior else ())
    check(
        address(binding) == key
        and binding["first_page"] == [*first, a["raster_sha256"]]
        and binding["raster"] == b["raster_sha256"]
        and transport.matches_price_request(raw, binding["request_sha256"])
        and binding["attempt"] == 1 + len(history),
        "Detached pair response",
    )
    result = validation(a, b, status, data)
    return dict(
        result,
        previous_attempt=prior,
        call_id=serial,
        binding=binding,
        status=status,
        cost_or_reservation_nano=cost,
        response_sha256=sha(encode(data)),
        training_approved=False,
    )


def jobs(corpus, records):
    pairs = members(corpus)
    history = acquire.index(records, pairs=True)
    check(history.keys() <= pairs.keys(), "Foreign pair")
    seen = []
    for key, entries in history.items():
        check(1 <= len(entries) <= 2, "Unexpected pair count")
        seen.append((key, pairs[key], *reversed(entries)))
    return seen, [(k, v) for k, v in pairs.items() if k not in history]


def run(workers, *, repair=False):
    check(workers > 0, "Invalid worker count")
    corpus = acquire.Corpus()
    transport.init()
    prior, remaining = jobs(corpus, transport.records())
    checked = [replay(corpus, item) for item in prior]
    print("Existing outcomes", dict(Counter(x["status"] for x in checked)))
    if repair:
        remaining = [
            (item[0], item[1], row["errors"])
            for item, row in zip(prior, checked, strict=True)
            if row["status"] == "answered" and row["errors"] and not row["previous_attempt"]
        ]
    else:
        remaining = [(*item, ()) for item in remaining]
    if not remaining:
        return

    def work(client, item):
        key, first, feedback = item
        a, b, raw = packet(corpus, key, first, feedback)
        _, status, data, cost = transport.submit(
            client,
            key,
            b["raster_sha256"],
            raw,
            2 if feedback else 1,
            first_page=[*first, a["raster_sha256"]],
        )
        v = validation(a, b, status, data)
        return ("invalid" if v["errors"] else "parsed") if status == "answered" else status, cost

    acquire.dispatch(remaining, workers, work)


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--repair", action="store_true")
    args = parser.parse_args()
    run(args.workers, repair=args.repair)
