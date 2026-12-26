"""Direct checks of layout attributes missing from the semantic review.

No labels, confidence scores, corrections or role indications from previous
readers enter these requests. Run on a ranked, hash-pinned list of physical
page keys. Both full cell reviews and attribute reviews may refer to a page,
but neither is allowed to change the page proposal or consume the other answer.

--repair requests attempt two. --clarify selects only twice structurally rejected,
answered rows from the pinned parent. It requires the updated extraction receipt
and a normal shortlist restricted to reviewed addresses. Run without --send for
full request replay and a preflight digest. Neither flag retries an API failure.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from scripts.r38_supervision import acquire, controls, reader, transport
from scripts.r38_supervision.store import PARENT, address, check, code, encode, read_checked, sha

from . import attribute_chain, attributes, focused, pairing, pool, recheck, revisit, scope

TASK = recheck.ATTRIBUTE_TASK

CLARIFY = """
Independent review with exact citation limits. Read this entire page afresh.
The extra map lists every original nonblank native OCR ID with positive-area
intersection with each proposed box using unrounded coordinates. These are
only candidates. A line may touch multiple boxes or be unrelated to them all.
Judge ownership from the actual words and image. Do not select by proximity
or invent, move, renumber, duplicate or borrow any ID to satisfy a requirement.

For each supplied cell, use only its listed IDs in line_ids. If evidence for
a text-based decision is unavailable use basis null, both heads null and [].
An empty candidate list never proves the cell is blank. Keep genuine structural
problems visible with both heads null. For an independently clear blank use
basis blank, [] and both heads "none". For entry_only cite entries and set both
heads to "none". For dynamic cite packet-dependent material and set
static_chrome_kind to null. For fixed, mixed and issuer cite local evidence
and use a supported positive chrome kind or null, never "none". For graphic
only use brand_chrome or null for kind, and "none" or null for placement.
The string "none" asserts an absence. JSON null means unknown.

For groups each header ID must belong to the selected header region's list
when region_id is given. Never drop an actual column, relabel its anchor,
or borrow an ID from another cell to complete a table. If the full grouping
is uncertain or cannot be cited, use groups null. Cite separate table line_ids
for supported page-level flags, including context for an absence. If evidence
IDs are unavailable use present null, headings null, region_id null, groups
null, line_ids []. Do not turn uncertainty into a negative. Give no carrier
or bill classification without all required evidence and distinct citations.
"""


def modules():
    return [sys.modules[__name__], attributes, attribute_chain, revisit]


def payload(page, proposal, image, errors, *, units=recheck.UNITS, clarify=False):
    messages = attributes.messages(page, proposal, image, errors)
    if units is not None:
        check(units == recheck.UNITS, "Unknown review inventory unit")
        messages[0]["content"] += recheck.TABLE_BANDS
    if clarify:
        check(errors and units == recheck.UNITS, "Invalid clarification context")
        lines, boxes = attributes._bind(page, proposal)
        choices = {
            rid: [i for i in lines if attributes._cited([i], lines, box)]
            for rid, box in boxes.items()
        }
        messages[0]["content"] += CLARIFY
        messages[1]["content"].insert(
            1,
            dict(
                type="text",
                text="Cell citation candidates " + json.dumps(choices, separators=(",", ":")),
            ),
        )
    # The routing schema need not be visible to the reasoning model. Show the
    # compact form to avoid spending an attempt on a misunderstood wire type.
    messages[0]["content"] += "\nRequired output grammar:\n" + json.dumps(
        attributes.Review.model_json_schema(), separators=(",", ":")
    )
    obj = dict(
        model=reader.MODEL_ID,
        max_tokens=transport.OUTPUT_LIMIT,
        reasoning={"effort": "xhigh"},
        provider=transport.routing(True),
        response_format=dict(type="json_schema", json_schema=attributes.JSON_SCHEMA_SPEC),
        messages=messages,
    )
    return json.dumps(obj, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def binding(page, proposal, raw, attempt, *, previous=None):
    b = dict(recheck.binding(page, proposal, raw, attempt), task=TASK, membership=scope.MEMBERSHIP)
    if attempt == 3:
        b.update(
            clarification=attribute_chain.VERSION,
            previous_sha256=attribute_chain.previous_digest(previous),
        )
        for item in (previous, previous["previous_attempt"]):
            check(
                all(
                    item["binding"][k] == b[k]
                    for k in (
                        "selection",
                        "task",
                        "membership",
                        "sha256",
                        "page_index",
                        "proposal_sha256",
                        "raster",
                    )
                )
                and all(e in attributes._ERRORS for e in item["errors"]),
                "Detached or nonstructural clarification parent",
            )
    return b


def verify_clarification(record, raw, proof):
    """Rebuild the blinded request before reservation, including all membership pins."""
    check(proof is not None, "Missing clarification evidence")
    page, proposal, image, previous = proof
    check(
        record == binding(page, proposal, raw, 3, previous=previous)
        and raw == payload(page, proposal, image, previous["errors"], clarify=True),
        "Changed attribute clarification",
    )


def index(records):
    prior = defaultdict(list)
    for entry in records:
        b = entry[1]
        if b.get("task") != TASK:
            continue
        key = address(b)
        check(
            b["selection"] == PARENT
            and b["membership"] == scope.MEMBERSHIP
            and type(b["page_index"]) is type(b["attempt"]) is int
            and len(prior[key]) < 3
            and b["attempt"] == len(prior[key]) + 1
            and (
                not prior[key] or (prior[key][-1][2] == "answered" and prior[key][-1][0] < entry[0])
            )
            and entry[2] in {"answered", *focused._FAILURES},
            "Pending, repeated or unknown attribute review",
        )
        attribute_chain.version(b)
        prior[key].append(entry)
    return dict(prior)


def validate(page, proposal, entry):
    serial, b, status, cost, data = entry
    check(status in {"answered", *focused._FAILURES}, "Invalid attribute status")
    if status == "answered":
        check(
            data["model"] == reader.MODEL_ID
            and data["finish_reason"] == "stop"
            and type(data["reasoning_tokens"]) is int
            and data["reasoning_tokens"] > 0,
            "Missing attribute reasoning or wrong model",
        )
        v = attributes.validate(page, proposal, data["content"])
    else:
        v = dict(errors=["api:" + status], review_reasons=[], diagnostics={}, decisions=None)
    check(bool(v["errors"]) == (v["decisions"] is None), "Ambiguous attribute outcome")
    return dict(
        **v,
        call_id=serial,
        binding=b,
        status=status,
        cost_or_reservation_nano=cost,
        response_sha256=sha(encode(data)),
        training_approved=False,
    )


def replay(plan, key, page, proposal, image, entries):
    recheck.authorize(plan, key, page, proposal)
    check(
        proposal["stratum"] != "exposed" and 1 <= len(entries) <= 3,
        "Invalid attribute review source",
    )
    prior = None
    for attempt, entry in enumerate(entries, 1):
        check(
            attempt == 1
            or (prior["status"] == "answered" and prior["errors"] and prior["call_id"] < entry[0]),
            "Unjustified attribute repair",
        )
        raw = payload(
            page,
            proposal,
            image,
            prior["errors"] if prior else None,
            units=recheck.recorded_units(entry[1]),
            clarify=attempt == 3,
        )
        recheck.check_replay(entry[1], binding(page, proposal, raw, attempt, previous=prior))
        prior = dict(**validate(page, proposal, entry), previous_attempt=prior)
    return prior


def source_page(plan, source, control, key):
    lane = plan.authority[key]["annotation_lane"]
    check(lane in ("development", "known_form"), "Restricted attribute lane")
    page, p, _ = revisit._bound(plan, source, control, key, lane)
    check(p["stratum"] != "exposed", "Exposed attribute candidate")
    return page, p


def candidates(records, source, control, plan, ranked, repair, *, clarify=False):
    prior = index(records)
    singles = defaultdict(list)
    for entry in records:
        b = entry[1]
        if "task" not in b and "first_page" not in b:
            singles[address(b)].append(entry)
    pairs = {t[0]: t for t in pairing.history(plan, records)[0]}
    check(
        (ranked.keys() | prior.keys()) <= plan.pages.keys()
        and ranked.keys() <= source.pages.keys(),
        "Unlisted attribute review page",
    )
    sealed = {}
    if clarify:
        check(
            not repair
            and "attribute_reviews.jsonl" in source.files
            and ranked.keys() <= prior.keys(),
            "Clarification requires previously reviewed pages",
        )
        for _, _, row in source.rows("attribute_reviews"):
            key = address(row["binding"])
            if key in ranked:
                check(key not in sealed, "Duplicate sealed attribute row")
                sealed[key] = sha(encode(row))
        check(ranked.keys() == sealed.keys(), "Unsealed clarification page")
    selected = []
    for key, digest in ranked.items():
        check(
            source.pages[key][0] == digest and source.pages[key][4],
            "Wrong proposal hash or failed reading",
        )
        page, p = source_page(plan, source, control, key)
        revisit._stable(plan, source, key, p, singles[key], pairs.get(key))
        if key in prior:
            last = replay(plan, key, page, p, plan.corpus.image(key), prior[key])
            if clarify:
                pinned = last
                while pinned and pinned["call_id"] > source.through:
                    pinned = pinned["previous_attempt"]
                check(pinned and sha(encode(pinned)) == sealed[key], "Changed sealed review")
                if len(prior[key]) == 2 and last["status"] == "answered" and last["errors"]:
                    check(pinned is last, "Second review not yet sealed")
                    selected.append((key, last))
            if repair and len(prior[key]) == 1 and last["status"] == "answered" and last["errors"]:
                selected.append((key, last["errors"]))
        elif not repair:
            selected.append((key, None))
    return selected


def run(
    through,
    sha256,
    shortlist,
    shortlist_sha256,
    workers,
    limit=None,
    repair=False,
    send=False,
    *,
    clarify=False,
):
    check(
        type(through) is int
        and through > 0
        and revisit._digest(sha256)
        and type(workers) is int
        and workers > 0
        and (limit is None or (type(limit) is int and limit > 0))
        and type(send) is type(repair) is type(clarify) is bool
        and not (clarify and repair),
        "Invalid attribute run",
    )
    with focused._single_sender(send):
        ranked = revisit._shortlist(shortlist, shortlist_sha256)
        records = scope.snapshot()
        source = revisit._parent(records, through, sha256)
        pins = code(*modules(), recheck, transport, reader)
        check(
            pins.items() <= acquire.pinned(source.directory.name, sha256)["code"].items(),
            "Changed attribute contract",
        )
        control = controls.Controls()
        plan = scope.Inventory(acquire.Corpus())
        jobs = candidates(records, source, control, plan, ranked, repair, clarify=clarify)

        def prepare(job):
            k, err = job
            page, p = source_page(plan, source, control, k)
            image = plan.corpus.image(k)
            if clarify:
                raw = payload(page, p, image, err["errors"], clarify=True)
                return binding(page, p, raw, 3, previous=err), raw, page, p, (page, p, image, err)
            raw = payload(page, p, image, err)
            return binding(page, p, raw, 2 if err else 1), raw, page, p, None

        bound = []
        size = 0
        requests = {b["request_sha256"] for _, b, *_ in records if b.get("task") == TASK}
        for job in jobs[:limit]:
            b, raw, *_ = prepare(job)
            check(b["request_sha256"] not in requests, "Duplicate attribute payload")
            requests.add(b["request_sha256"])
            size += len(raw)
            bound.append((job, b))
        report = dict(
            through=through,
            sha256=sha256,
            shortlist_sha256=shortlist_sha256,
            listed=len(ranked),
            eligible=len(jobs),
            selected=len(bound),
            send=send,
            repair=repair,
            lanes=dict(Counter(plan.authority[j[0]]["annotation_lane"] for j, b in bound)),
            roles=dict(Counter(plan.authority[j[0]]["role"] for j, b in bound)),
            request_bytes=size,
            ordered_bindings_sha256=sha(encode([b for _, b in bound])),
            cost_or_reservation_nano=sum(row[3] for row in records),
            limit_nano=transport.LIMIT,
        )
        if clarify:
            report["clarification"] = attribute_chain.VERSION
        print(json.dumps(report, sort_keys=True), flush=True)

        def work(client, item):
            job, expected = item
            b, raw, page, p, proof = prepare(job)
            check(b == expected, "Changed attribute request")
            entry = (
                recheck.submit(client, b, raw, clarification=proof)
                if clarify
                else recheck.submit(client, b, raw)
            )
            result = validate(page, p, entry)
            status = entry[2]
            if status == "answered":
                status = "invalid" if result["errors"] else "parsed"
            return status, entry[3]

        if send and bound:
            read_checked(shortlist, shortlist_sha256)
            check(pins == code(*modules(), recheck, transport, reader), "Changed attribute source")
            keys = {j[0] for j, b in bound}
            before = revisit._selected_history(records, keys)
            n = len(records)
            del records
            current = scope.snapshot()
            check(
                len(current) >= n and revisit._selected_history(current, keys) == before,
                "Changed history on selected attribute pages",
            )
            del current
            pool.dispatch(list(reversed(bound)), workers, work)
        return report


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--shortlist-sha256", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--limit", type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repair", action="store_true")
    mode.add_argument("--clarify", action="store_true")
    parser.add_argument("--send", action="store_true")
    run(**vars(parser.parse_args()))
