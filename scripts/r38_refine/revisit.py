"""Run full cell checks in the order of a sealed, private Stage 3 shortlist.

Use --through N --sha256 H for the inventory extraction and --shortlist FILE
--shortlist-sha256 S for ranked JSONL rows {sha256, page_index, proposal_sha256}.
Both hashes cover the original file bytes. File order is priority order. The
whole list is checked before --limit selects the first remaining jobs.

Each shortlist is for one lane. The default is development. Explicitly pass
--lane known_form for boundary-review bills in the independent inventory.
Later pages must have a successful, reproducible pair in this extraction. Prior
focus calls retire a page. Otherwise --repair permits one structural repair of
an answered, invalid full review using the same shortlist and lane. Reuse a
settled parent produced under this review contract for resume and repair.
Dry run prepares the exact requests without
a reservation. --send uses the shared focus lock, pool and unchanged cell
review contract. No shortlist, ranking or history enters the model prompt.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2

from scripts.r38_supervision import acquire, controls, sequence, transport
from scripts.r38_supervision.store import address, check, code, encode, read_checked, sha

from . import focused, limited, pairing, pool, recheck, resolution_evidence, scope


def _digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def _shortlist(path, digest):
    check(_digest(digest), "Invalid shortlist pin")
    rows = {}
    for raw in read_checked(path, digest).splitlines():
        row = json.loads(raw.decode("utf-8"), object_pairs_hook=transport._unique)
        check(
            isinstance(row, dict)
            and set(row) == {"sha256", "page_index", "proposal_sha256"}
            and _digest(row["sha256"])
            and type(row["page_index"]) is int
            and row["page_index"] >= 0
            and _digest(row["proposal_sha256"]),
            "Malformed shortlist row",
        )
        key = address(row)
        check(key not in rows, "Duplicate shortlist address")
        rows[key] = row["proposal_sha256"]
    check(rows, "Empty shortlist")
    return rows


def _parent(records, through, digest):
    prefix = focused._prefixes(records, {through})[through]
    source = focused._Parent(through, digest, prefix)
    # Subsequent publication code can evolve. The actual request, response,
    # and comparison contracts must still match this extraction.
    meta = acquire.pinned(source.directory.name, digest)
    required = code(
        recheck,
        recheck.adjudicate,
        recheck.adjudicate_schema,
        recheck.development,
        recheck.focus_plan,
        recheck.reader,
        resolution_evidence,
        scope,
        sequence,
        sequence.sequence_reader,
        transport,
        controls,
    )
    check(required.items() <= meta["code"].items(), "Changed review or comparison contract")
    return source


def _bound(plan, source, control, key, lane):
    plan.guard(key)
    page = plan.corpus.page(key)
    proposal = source.get(key)
    recheck.authorize(plan, key, page, proposal)
    check(
        plan.authority[key]["annotation_lane"] == lane
        and proposal["proposal_sha256"] == source.pages[key][0],
        "Changed full review lane or proposal",
    )
    spans = control.spans(key, page)
    arm, _ = resolution_evidence.source(page, proposal, spans)
    check(arm == lane, "Wrong full review lane")
    return page, proposal, spans


def _stable(plan, source, key, proposal, singles, task):
    attempts = proposal["attempts"]
    check(
        attempts
        and len(attempts) == len(singles)
        and attempts[-1]["status"] == "answered"
        and not attempts[-1]["errors"],
        "Missing or superseded page reading",
    )
    for row, (serial, binding, status, cost, data) in zip(attempts, singles, strict=True):
        check(
            row["call_id"] == serial <= source.through
            and row["binding"] == binding
            and binding["raster"] == proposal["raster_sha256"]
            and row["status"] == status != "pending"
            and row["cost_or_reservation_nano"] == cost
            and row["response_sha256"] == sha(encode(data))
            and row["training_approved"] is False,
            "Detached page history",
        )
    owner = tuple(plan.authority[key]["owner"])
    if proposal["role"] == "F":
        check(
            owner == key
            and proposal["page_index"] == 0
            and task is None
            and key not in source.pairs,
            "Invalid cover or unexpected pair",
        )
        return
    check(
        proposal["role"] in ("R", "L")
        and proposal["page_index"] > 0
        and owner != key
        and owner in source.pages
        and key in source.pairs
        and source.pairs[key][1:] == (True, owner)
        and task
        and task[:2] == (key, owner)
        and task[2][0] <= source.through,
        "Need a settled successful pair in the sealed extraction",
    )
    pair = sequence.replay(plan.corpus, task)
    check(
        pair["status"] == "answered"
        and pair["parsed"]
        and not pair["errors"]
        and pair["call_id"] == proposal["sequence_check"]["call_id"]
        and sha(encode(pair)) == source.pairs[key][0],
        "Changed or unsuccessful page comparison",
    )


def schedule(plan, source, control, ranked, records, repair, *, lane="development"):
    """Check all ranks, even skipped jobs, against the entire live ledger."""
    check(
        lane in recheck.LANES and ranked.keys() <= source.pages.keys() & plan.pages.keys(),
        "Unknown or unauthorized shortlist page",
    )
    reviews = recheck.index(records)
    crops = focused.index(records)
    check(
        reviews.keys() | crops.keys() <= plan.pages.keys()
        and limited.index(records).keys().isdisjoint(plan.pages)
        and all(plan.authority[k]["annotation_lane"] in recheck.LANES for k in reviews)
        and all(e[2] != "pending" for group in (reviews, crops) for h in group.values() for e in h),
        "Pending or foreign review history",
    )
    singles = defaultdict(list)
    for entry in records:
        b = entry[1]
        if "task" not in b and "first_page" not in b:
            singles[address(b)].append(entry)
        elif b.get("task") == recheck.TASK:
            check(
                type(b["attempt"]) is type(b["page_index"]) is int
                and b["raster"] == plan.authority[address(b)]["raster_sha256"]
                and entry[2] in {"answered", *focused._FAILURES},
                "Changed or unknown full review binding",
            )
    tasks, _ = pairing.history(plan, records)
    pairs = {t[0]: t for t in tasks}
    stats = Counter()
    jobs = []
    for key, digest in ranked.items():
        check(
            source.pages[key][0] == digest
            and source.pages[key][4]
            and plan.authority[key]["annotation_lane"] == lane,
            "Wrong shortlist digest, failed read or ineligible lane",
        )
        page, proposal, spans = _bound(plan, source, control, key, lane)
        _stable(plan, source, key, proposal, singles[key], pairs.get(key))
        history = reviews.get(key)
        previous = None
        image = None
        if history or key in crops:
            image = plan.corpus.image(key)
        if history:
            previous = recheck.replay(page, proposal, image, history, spans)
            stats["replayed"] += 1
        check(
            focused._prior(previous, source.through) == source.checks.get(key),
            "Changed parent review",
        )
        if key in crops:
            focused.replay(page, proposal, previous, spans, plan.authority[key], image, crops[key])
            stats["already_focused"] += 1
        elif proposal["stratum"] == "exposed":
            # Keep the diagnostic panel reproducible without issuing new reads.
            stats["diagnostic"] += 1
        elif previous:
            if (
                repair
                and len(history) == 1
                and previous["status"] == "answered"
                and previous["errors"]
            ):
                jobs.append((key, previous["errors"]))
            else:
                stats["already_reviewed"] += 1
        elif not repair:
            jobs.append((key, None))
        else:
            stats["not_attempted"] += 1
    return jobs, stats


def _prepare(plan, source, control, job, lane):
    key, errors = job
    page, proposal, spans = _bound(plan, source, control, key, lane)
    raw = recheck.payload(page, proposal, plan.corpus.image(key), errors)
    binding = recheck.binding(page, proposal, raw, 2 if errors else 1)
    return binding, raw, page, proposal, spans


def _preflight(plan, source, control, jobs, records, lane):
    # Pin every selected body before the first reservation. Retain only
    # bindings, never the many megabytes of encoded private images per page.
    seen = {e[1]["request_sha256"] for e in records if e[1].get("task") == recheck.TASK}
    bound = []
    size = 0
    for job in jobs:
        binding, raw, *_ = _prepare(plan, source, control, job, lane)
        digest = binding["request_sha256"]
        check(digest not in seen, "Duplicate full review request")
        seen.add(digest)
        bound.append((job, binding))
        size += len(raw)
    return bound, size


def _selected_history(records, keys):
    return [sha(encode(e)) for e in records if address(e[1]) in keys]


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
    lane="development",
):
    check(
        type(through) is int
        and through > 0
        and _digest(sha256)
        and lane in recheck.LANES
        and type(workers) is int
        and workers > 0
        and (limit is None or (type(limit) is int and limit > 0))
        and type(repair) is type(send) is bool,
        "Invalid revisit run",
    )
    start = time.monotonic()
    with focused._single_sender(send):
        ranked = _shortlist(shortlist, shortlist_sha256)
        records = scope.snapshot()
        source = _parent(records, through, sha256)
        plan = scope.Inventory(acquire.Corpus())
        control = controls.Controls()
        jobs, stats = schedule(plan, source, control, ranked, records, repair, lane=lane)
        selected, size = _preflight(plan, source, control, jobs[:limit], records, lane)
        spent = sum(r[3] for r in records)
        report = dict(
            through=through,
            lane=lane,
            extraction_sha256=sha256,
            shortlist_sha256=shortlist_sha256,
            listed=len(ranked),
            eligible=len(jobs),
            selected=len(selected),
            dispositions=dict(stats),
            roles=dict(Counter(plan.authority[job[0]]["role"] for job, _ in selected)),
            ordered_bindings_sha256=sha(encode([b for _, b in selected])),
            request_bytes=size,
            repair=repair,
            send=send,
            cost_or_reservation_nano=spent,
            limit_nano=transport.LIMIT,
            reserve_nano=transport.RESERVE,
            free_slots_at_snapshot=(transport.LIMIT - spent) // transport.RESERVE,
            preparation_seconds=round(time.monotonic() - start, 3),
        )
        print(json.dumps(report, sort_keys=True), flush=True)

        def work(client, item):
            job, expected = item
            binding, raw, page, proposal, spans = _prepare(plan, source, control, job, lane)
            check(binding == expected, "Review request changed after preflight")
            entry = recheck.submit(client, binding, raw)
            result = recheck.validate(page, proposal, entry, spans)
            status = result["status"]
            if status == "answered":
                status = "invalid" if result["errors"] else "parsed"
            return status, entry[3]

        if send and selected:
            read_checked(shortlist, shortlist_sha256)
            # Other stages may append while we prepare. Refuse changed inputs.
            keys = {job[0] for job, _ in selected}
            before = _selected_history(records, keys)
            count = len(records)
            del records
            current = scope.snapshot()
            check(
                len(current) >= count and _selected_history(current, keys) == before,
                "New work appeared for shortlisted pages",
            )
            del current
            # The dispatch pool consumes jobs from the right.
            pool.dispatch(list(reversed(selected)), workers, work)
        return report


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--shortlist", type=Path, required=True)
    parser.add_argument("--shortlist-sha256", required=True)
    parser.add_argument("--lane", choices=recheck.LANES, default="development")
    parser.add_argument("--workers", type=int, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--send", action="store_true")
    run(**vars(parser.parse_args()))
