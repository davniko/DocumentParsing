"""One independent final attempt for the authenticated 12803 failed-cell panel.

Run with --through 12803 --sha256 EXTRACTION --plan-sha256 PLAN --workers N.
Without --send the entire panel is verified and the selected requests prepared,
without opening an API client or reserving any money. --limit takes a prefix
of remaining jobs. A settled third attempt always retires that address, even
if it failed. An unsettled reservation blocks the run. The two older attempts
stay byte-replayable, including the original costs and rejection histories.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import cv2

from scripts.r38_supervision import acquire, controls, reader, sequence, transport
from scripts.r38_supervision.store import (
    PARENT,
    address,
    check,
    code,
    encode,
    read_checked,
    sha,
)

from . import (
    abstention,
    attribute_review,
    focused,
    interruption,
    pairing,
    pool,
    recheck,
    revisit,
    scope,
)
from . import (
    cell_clarification_plan as authority,
)

VERSION = "native_partition_v1"
# Hash of the entire settled ledger prefix authenticated by extraction-12803.
LEDGER = "42b2c9e803139606630e95d0bc0ec6ed428c29bb9ea4f5768653147e7cc9dac8"

GUIDE = """
Audit the original page independently. The checklist contains only physical cell
IDs and native OCR IDs. Initial locations are suggestions, never semantic labels.
Check the image and OCR before deciding. Preserve all genuine repetitions, even
identical text in distinct native lines. Never change a judgment to obtain a
simpler partition. Be concise, use only visible evidence and keep uncertainty.

Before returning JSON make three checks in order.

1. Return each required R ID exactly once, including empty or suspect cells.
Do not invent or drop IDs. A role can have only one primary. If several cells
have that same role, preserve them. Link repeat, distinct or fragment to that
role's primary, never to another peer. If role or relationship is unclear, use
null for the unknown label and unresolved for an unknown instance, peer null.

2. Reconcile ownership against the exact required native IDs. Gaps are real.
For each native ID choose ONE whole-line array in ONE cell, OR just ONE splits
object. Moving a line means removing the old claim. A split ID never occurs
in any whole-line array. Split pieces cover the original OCR in order, copying
every non-space character once, even duplicates, with no fixes or ellipses.
If the ink itself or the split is unclear use a single whole unresolved claim.
A whole unresolved ownership claim is complete. Do not copy that ID to
unresolved_cargo. In a split, only actual entry pieces can have cargo refs.

3. Build cargo references last, from the final entry pieces only. In both
cargo[].refs and unresolved_cargo, only entry is legal. Never cite fixed,
issuer, status, counter, notice or unresolved ink. An ID with exactly one entry
piece uses the integer ID. For multiple entry pieces use [ID, piece_index]
where index starts at zero over ALL pieces including non-entry pieces.
For every entry in cargo_canvas and container_schedule_band put its reference
once in a supported cargo record OR once in unresolved_cargo if grouping is
unclear. Never both. Other entries outside those cells need no cargo reference
unless specifically part of cargo. An uncertain continuation uses null.
If nothing qualifies use empty arrays. Do not infer cross-page evidence.
"""


def modules():
    return [sys.modules[__name__], authority, interruption, abstention]


def instruct(messages, page, proposal):
    """Add only IDs already visible in the original blind request."""
    ids = list(reader._native(page))
    groups = {
        r["id"]: sorted(
            i for k in ("static", "clerk", "mixed", "unresolved") for i in r[k + "_line_ids"]
        )
        for r in proposal["regions"]
    }
    check(
        len(groups) == len(proposal["regions"])
        and sorted(i for group in groups.values() for i in group) == sorted(ids),
        "Incomplete initial partition",
    )
    roster = {
        "required_regions": list(groups),
        "required_native_ids": ids,
        "initial_locations": groups,
    }
    messages[0]["content"] += GUIDE
    messages[1]["content"].insert(
        1,
        {
            "type": "text",
            "text": "Ownership checklist " + json.dumps(roster, separators=(",", ":")),
        },
    )


_CONTEXT = {
    "clarification": VERSION,
    "membership": scope.MEMBERSHIP,
    "through": authority.THROUGH,
    "extraction_sha256": authority.EXTRACTION,
    "certificate_sha256": authority.CERTIFICATE,
    "ledger_sha256": LEDGER,
}
_EXTRA = _CONTEXT.keys() | {"plan_sha256", "previous_sha256"}
_STANDARD = {
    "task",
    "selection",
    "region_units",
    "sha256",
    "page_index",
    "raster",
    "proposal_sha256",
    "request_sha256",
    "attempt",
}


def version(b):
    n = b["attempt"]
    check(type(n) is int and 1 <= n <= 3, "Bad cell review attempt")
    if n < 3:
        check(_EXTRA.isdisjoint(b), "Unexpected cell clarification")
        return
    check(
        b.keys() == _STANDARD | _EXTRA
        and b["task"] == recheck.TASK
        and b["selection"] == PARENT
        and b["region_units"] == recheck.UNITS
        and type(b["page_index"]) is type(b["through"]) is int
        and b["page_index"] >= 0
        and all(b[k] == v for k, v in _CONTEXT.items())
        and all(
            revisit._digest(b[k])
            for k in (
                "plan_sha256",
                "previous_sha256",
                "request_sha256",
                "sha256",
                "raster",
                "proposal_sha256",
            )
        ),
        "Bad cell clarification binding",
    )


def previous_digest(previous):
    """Require the failed outcomes and authenticate any closed billing incident."""
    first = previous["previous_attempt"] if previous else None
    check(
        first
        and first["previous_attempt"] is None
        and type(first["call_id"]) is type(previous["call_id"]) is int
        and 0 < first["call_id"] < previous["call_id"] <= authority.THROUGH,
        "Expected two original cell attempts",
    )
    for n, item in enumerate((first, previous), 1):
        b = item["binding"]
        version(b)
        check(
            b["attempt"] == n
            and b["task"] == recheck.TASK
            and b["selection"] == PARENT
            and item["decisions"] is None
            and item["training_approved"] is False
            and not item.get("derivation")
            and isinstance(item["errors"], list)
            and item["errors"]
            and all(type(e) is str and e for e in item["errors"]),
            "Completed or unbound review cannot be clarified",
        )
        if item["status"] == "answered":
            check(
                all(not s.startswith("api:") for s in item["errors"]),
                "Nonstructural review rejection",
            )
            continue
        check(
            n == 2
            and item["status"] in {"incomplete", "unconfirmed"}
            and item["errors"] == ["api:" + item["status"]],
            "Unapproved cell failure",
        )
        if item["status"] == "unconfirmed":
            cost, data = interruption.stopped_entry(
                item["call_id"],
                b,
                json.loads(
                    read_checked(interruption.STOP / "incident.json", interruption.STOP_RECEIPT)
                ),
                json.loads(
                    read_checked(interruption.STOP / "billing.json", interruption.BILLING_RECEIPT)
                ),
            )
            check(
                data["category"] == "cell_repair"
                and item["cost_or_reservation_nano"] == cost
                and item["response_sha256"] == sha(encode(data)),
                "Unconfirmed worker receipt",
            )
    return sha(encode(previous))


def _link(key, b, ids, requests):
    version(b)
    check(b["attempt"] == 3 and key == address(b), "Missing third attempt")
    row = authority.verify(b["plan_sha256"], key)
    check(
        address(row) == key
        and row["training_approved"] is False
        and row["annotation_lane"] in recheck.LANES
        and row["role"] in ("F", "R", "L")
        and row["proposal_sha256"] == b["proposal_sha256"]
        and row["raster_sha256"] == b["raster"]
        and row["prior_review_sha256"] == b["previous_sha256"]
        and row["prior_call_ids"] == ids
        and row["prior_request_sha256"] == requests
        and b["request_sha256"] not in requests,
        "Detached plan or cell history",
    )
    return row


def verify_prior(key, binding, previous):
    digest = previous_digest(previous)
    check(binding.get("previous_sha256") == digest, "Changed prior cell responses")
    history = (previous["previous_attempt"], previous)
    check(
        all(
            all(
                item["binding"][k] == binding[k]
                for k in (
                    "selection",
                    "task",
                    "sha256",
                    "page_index",
                    "raster",
                    "proposal_sha256",
                )
            )
            for item in history
        ),
        "Changed original cell identity",
    )
    return _link(
        key,
        binding,
        [item["call_id"] for item in history],
        [item["binding"]["request_sha256"] for item in history],
    )


def binding(page, proposal, raw, previous, plan_sha256):
    b = dict(
        recheck.binding(page, proposal, raw, 3),
        **_CONTEXT,
        previous_sha256=sha(encode(previous)),
        plan_sha256=plan_sha256,
    )
    verify_prior(address(b), b, previous)
    return b


def check_history(entries, third):
    serial, b, status, _, _ = third
    check(
        len(entries) == 2
        and type(serial) is int
        and serial > authority.THROUGH
        and status in {"answered", *focused._FAILURES}
        and entries[0][2] == "answered"
        and entries[1][2] in {"answered", "incomplete", "unconfirmed"}
        and all(
            type(e[0]) is int and e[1]["attempt"] == n and address(e[1]) == address(b)
            for n, e in enumerate(entries, 1)
        ),
        "Pending or invalid cell clarification history",
    )
    row = _link(
        address(b),
        b,
        [e[0] for e in entries],
        [e[1]["request_sha256"] for e in entries],
    )
    check(row["prior_status"] == entries[1][2], "Changed cell failure outcome")
    _failure(entries[1])


def _failure(entry):
    if entry[2] == "unconfirmed":
        check(
            entry[4].get("error_type") == "WorkerStopped"
            and entry[4].get("category") == "cell_repair",
            "Unsupported worker interruption",
        )
        # This verifies the incident, cost and exact ledger binding. Only first
        # bill calls are eligible for interruption.identified's *own* retry path.
        check(
            interruption.identified(entry) is False,
            "Unexpected single-page interruption",
        )
    elif entry[2] == "incomplete":
        d = entry[4]
        check(
            d["model"] == reader.MODEL_ID
            and type(d["finish_reason"]) is str
            and d["finish_reason"].strip()
            and (d["finish_reason"] != "stop" or not (d["content"] or "").strip()),
            "Unsupported incomplete response",
        )


def _unresolved(page, proposal, spans, previous, entry):
    _failure(entry)
    previous_digest(previous)
    if abstention.candidate(previous):
        _, derived = abstention.reconcile(page, proposal, spans, previous, entry)
        check(derived is None, "Comparison already reconciled")


def verify_submission(record, raw, proof):
    """A changed raster cannot be bound merely by repeating its original digest."""
    check(proof is not None, "Missing cell clarification evidence")
    page, proposal, image, entries, spans = proof
    check(len(entries) == 2, "Wrong prior history")
    previous = recheck.replay(page, proposal, image, entries, spans)
    _unresolved(page, proposal, spans, previous, entries[1])
    check(
        record == binding(page, proposal, raw, previous, record["plan_sha256"])
        and raw == recheck.payload(page, proposal, image, None, clarify=True),
        "Changed cell clarification",
    )


def _parent(records):
    """Use the archived request contracts, plus the separately sealed third reader."""
    n = authority.THROUGH
    prefix = focused._prefixes(records, {n})[n]
    check(prefix == LEDGER, "Changed original ledger")
    parent = focused._Parent(n, authority.EXTRACTION, prefix)
    original = acquire.pinned(parent.directory.name, authority.EXTRACTION)
    check(
        _stable_code().items() <= original["code"].items(),
        "Changed original request contract",
    )
    return parent


def _stable_code():
    # The plan pins the amended recheck implementation. Both historical
    # requests are reconstructed in full and compared to their own hashes.
    return code(
        recheck.adjudicate,
        recheck.adjudicate_schema,
        recheck.development,
        recheck.focus_plan,
        reader,
        sequence,
        sequence.sequence_reader,
        transport,
        controls,
        scope,
        acquire,
        revisit.resolution_evidence,
        focused,
        interruption,
        pool,
        pairing,
        *attribute_review.modules(),
    )


def _prior_attribute(plan, k, page, p, image, entries, row):
    if not entries:
        check(
            row["prior_attribute_call_id"] is row["prior_attribute_sha256"] is None,
            "Missing earlier attribute",
        )
        return
    attr = attribute_review.replay(plan, k, page, p, image, entries)
    a, z = row["prior_call_ids"]
    check(
        len(entries) == 1
        and a < attr["call_id"] < z
        and row["prior_status"] == "unconfirmed"
        and attr["status"] == "answered"
        and attr["decisions"]
        and not attr["errors"]
        and attr["call_id"] == row["prior_attribute_call_id"]
        and sha(encode(attr)) == row["prior_attribute_sha256"],
        "Changed or later attribute answer",
    )


def _page(plan, source, control, k, row):
    lane = row["annotation_lane"]
    check(
        lane in recheck.LANES
        and k in plan.pages
        and k in source.pages
        and k in source.checks
        and source.pages[k][4]
        and plan.authority[k]["role"] == row["role"]
        and row["proposal_sha256"] == source.pages[k][0]
        and address(row) == k
        and row["training_approved"] is False,
        "Unlisted or restricted cell clarification",
    )
    page, p, spans = revisit._bound(plan, source, control, k, lane)
    check(
        p["stratum"] != "exposed" and page["raster_sha256"] == row["raster_sha256"],
        "Diagnostic or changed source",
    )
    return page, p, spans, plan.corpus.image(k)


def _schedule(plan, source, control, rows, records, pin):
    """Replay the entire roster including previously settled rows before limiting."""
    reviews = recheck.index(records)
    attrs = attribute_review.index(records)
    singles = defaultdict(list)
    for entry in records:
        b = entry[1]
        k = address(b)
        if k not in rows:
            continue
        if "task" not in b:
            if "first_page" not in b:
                singles[k].append(entry)
        else:
            check(
                b["task"] in (recheck.TASK, attribute_review.TASK),
                "Existing focused or limited work on selected page",
            )
    pairs = {t[0]: t for t in pairing.history(plan, records)[0]}
    jobs = []
    for k, row in rows.items():
        page, p, spans, image = _page(plan, source, control, k, row)
        revisit._stable(plan, source, k, p, singles[k], pairs.get(k))
        entries = reviews.get(k, ())
        check(
            len(entries) in (2, 3) and entries[1][2] == row["prior_status"],
            "Incomplete prior history",
        )
        _prior_attribute(plan, k, page, p, image, attrs.get(k), row)
        last = recheck.replay(page, p, image, entries, spans)
        previous = last if len(entries) == 2 else last["previous_attempt"]
        check(
            previous == source.checks[k] and sha(encode(previous)) == row["prior_review_sha256"],
            "Prior answers differ from sealed comparison",
        )
        _unresolved(page, p, spans, previous, entries[1])
        if len(entries) == 3:
            check(last["binding"]["plan_sha256"] == pin, "Changed plan on resume")
        else:
            jobs.append((k, entries))
    return jobs


def _prepare(plan, source, control, rows, pin, job):
    k, entries = job
    page, p, spans, image = _page(plan, source, control, k, rows[k])
    raw = recheck.payload(page, p, image, None, clarify=True)
    b = binding(page, p, raw, source.checks[k], pin)
    return b, raw, (page, p, image, entries, spans)


def run(through, sha256, plan_sha256, workers, limit=None, send=False):
    check(
        type(through) is int
        and through == authority.THROUGH
        and sha256 == authority.EXTRACTION
        and revisit._digest(plan_sha256)
        and type(workers) is int
        and workers > 0
        and (limit is None or (type(limit) is int and limit > 0))
        and type(send) is bool,
        "Invalid cell clarification run",
    )
    with focused._single_sender(send):
        pins = code(*authority.modules(), *modules()) | _stable_code()
        check(authority.run("verify") == plan_sha256, "Unexpected clarification plan")
        rows = authority.authorized(plan_sha256)
        check(rows, "Empty clarification plan")
        records = scope.snapshot()
        source = _parent(records)
        plan = scope.Inventory(acquire.Corpus())
        control = controls.Controls()
        jobs = _schedule(plan, source, control, rows, records, plan_sha256)
        requests = {b["request_sha256"] for _, b, *_ in records if b.get("task") == recheck.TASK}
        bound = []
        size = 0
        for job in jobs[:limit]:
            b, raw, proof = _prepare(plan, source, control, rows, plan_sha256, job)
            check(b["request_sha256"] not in requests, "Duplicate cell request")
            size += len(raw)
            requests.add(b["request_sha256"])
            bound.append((job, b))
            del proof, raw
        report = {
            "through": through,
            "extraction_sha256": sha256,
            "plan_sha256": plan_sha256,
            "ledger_sha256": LEDGER,
            "clarification": VERSION,
            "send": send,
            "listed": len(rows),
            "eligible": len(jobs),
            "selected": len(bound),
            "lanes": dict(Counter(rows[k]["annotation_lane"] for (k, _), _b in bound)),
            "roles": dict(Counter(rows[k]["role"] for (k, _), _b in bound)),
            "prior_status": dict(Counter(rows[k]["prior_status"] for (k, _), _b in bound)),
            "earlier_attributes": sum(
                rows[k]["prior_attribute_call_id"] is not None for (k, _), _b in bound
            ),
            "request_bytes": size,
            "ordered_bindings_sha256": sha(encode([b for _, b in bound])),
            "cost_or_reservation_nano": sum(e[3] for e in records),
            "limit_nano": transport.LIMIT,
            "reserve_nano": transport.RESERVE,
        }
        print(json.dumps(report, sort_keys=True), flush=True)

        def work(client, item):
            job, expected = item
            b, raw, proof = _prepare(plan, source, control, rows, plan_sha256, job)
            check(b == expected, "Cell clarification changed after preflight")
            entry = recheck.submit(client, b, raw, clarification=proof)
            page, p, _, _, spans = proof
            result = recheck.validate(page, p, entry, spans)
            status = entry[2]
            if status == "answered":
                status = "invalid" if result["errors"] else "parsed"
            return status, entry[3]

        if send and bound:
            before = revisit._selected_history(records, rows.keys())
            n = len(records)
            del records
            current = scope.snapshot()
            check(
                len(current) >= n
                and revisit._selected_history(current, rows.keys()) == before
                and focused._prefixes(current, {through})[through] == LEDGER,
                "Changed clarification history",
            )
            del current
            check(
                authority.run("verify") == plan_sha256
                and pins == code(*authority.modules(), *modules()) | _stable_code(),
                "Changed clarification code or plan",
            )
            pool.dispatch(list(reversed(bound)), workers, work)
        return report


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--send", action="store_true")
    run(**vars(parser.parse_args()))
