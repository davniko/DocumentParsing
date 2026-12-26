"""Publish a reproducible extraction snapshot without overwriting the original blind panel."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2

from scripts.r38_supervision import (
    documents,
    extents,
    pixels,
    projection,
    queues,
    release,
    sequence,
)
from scripts.r38_supervision.store import ROOT, check, code, encode, publish, sha

from . import (
    adjudicate,
    adjudicate_schema,
    attribute_review,
    cell_history,
    dispatch,
    focused,
    limited,
    pairing,
    pool,
    reading,
    recheck,
    scope,
)


def modules():
    return [
        *release.modules(),
        sys.modules[__name__],
        adjudicate,
        adjudicate_schema,
        *attribute_review.modules(),
        *cell_history.modules(),
        dispatch,
        *focused.modules(),
        *limited.modules(),
        pairing,
        pool,
        reading,
        recheck,
        recheck.development,
        scope,
    ]


def evaluate(evidence, plan, key, earlier, entries):
    """Use the original measurement and hygiene contracts on a new authenticated reading."""
    plan.guard(key)
    corpus = evidence.corpus
    page = corpus.page(key)
    image = corpus.image(key)
    dispatch.replay(plan, key, page, image, entries)
    spans = evidence.history.spans(key, page)
    validated, history = release.attempts(page, earlier + entries, spans)
    obs = validated["parsed"]
    vector = evidence.vec.get(key)
    independent = []
    measured = None
    if obs is not None:
        measured = pixels.measure_page(
            image,
            page,
            obs["regions"],
            dpi=page["effective_dpi"],
            vectors=vector,
            wired=evidence.wired[key]["candidates"],
        )
        independent = evidence.history.issues(key, page, obs)
    result = projection.build_proposal(page, validated, measured, evidence.vec.pages[key], vector)
    extent = extents.audit(page, result) if obs else None
    issues = list(independent)
    if extent and extent["polygon_center_outside"]:
        issues.append("polygon_center_outside")
    if extent and extent["polygon_tolerant_spills"]:
        issues.append("polygon_beyond_tolerance")
    result.update(
        extent_audit=extent,
        native_ref=corpus.db.pages[key],
        stratum=evidence.panels[key],
        split_binding=corpus.groups[key],
        attempts=history,
        control_line_ids=sorted({s["native_idx"] for s in spans}),
        control_spans=len(spans),
        control_issues=independent,
    )
    return key, release.gate(result, evidence.baseline(key), issues)


def trace_calls(records, proposals, pairs, checks):
    """Reconcile every call by identity and billed amount, including invalid attempts."""
    seen = {}

    def add(row):
        serial = row["call_id"]
        check(
            serial not in seen and row["training_approved"] is False, "Duplicate call or approval"
        )
        seen[serial] = (
            row["binding"],
            row["status"],
            row["cost_or_reservation_nano"],
            row["response_sha256"],
        )

    for row in proposals.values():
        for attempt in row["attempts"]:
            add(attempt)
    for group in (pairs, checks):
        for row in group:
            while row:
                add(row)
                row = row["previous_attempt"]
    check(
        len(seen) == len(records)
        and all(seen.get(i) == (b, s, c, sha(encode(r))) for i, b, s, c, r in records),
        "Detached calls",
    )


def run(mode, through, workers, inventory=False):
    check(workers > 0, "Invalid worker count")
    pins = code(*modules())
    records = scope.snapshot(through)
    old, new = dispatch.index(records)
    ev = release.Evidence()
    plan = scope.Inventory(ev.corpus) if inventory else scope.Plan(ev.corpus)
    check(
        old.keys() == plan.original.keys() and new.keys() <= plan.pages.keys(),
        "Foreign page history",
    )
    ev.panels.update({k: plan.pages[k] for k in new if k not in old})
    proposals = dict(plan.original)

    def measure(k):
        return evaluate(ev, plan, k, old.get(k, []), new[k])

    partial = limited.index(records)
    check(inventory or not partial, "Limited evidence requires membership")
    if partial:
        visibility = limited.Plan(ev.corpus)
        check(
            partial.keys() <= visibility.pages.keys() and partial.keys().isdisjoint(plan.pages),
            "Foreign or overlapping limited history",
        )
        ev.panels.update({k: "limited_" + visibility.pages[k]["use"] for k in partial})

    target = focused.index(records)
    check(not target or (inventory and target.keys() <= plan.pages.keys()), "Invalid focus scope")
    reviews = recheck.index(records)
    supplemental = attribute_review.index(records)
    check(
        not supplemental or (inventory and supplemental.keys() <= plan.pages.keys()),
        "Invalid attribute scope",
    )

    def audit(k):
        plan.guard(k)
        check(k in proposals, "Review without page proposal")
        page = ev.corpus.page(k)
        if inventory:
            recheck.authorize(plan, k, page, proposals[k])
        return recheck.replay(
            page, proposals[k], ev.corpus.image(k), reviews[k], ev.history.spans(k, page)
        )

    tasks, _ = pairing.history(plan, records)

    def inspect_attributes(k):
        plan.guard(k)
        p = proposals[k]
        check(
            p["regions"]
            and p["use"] == "bill"
            and (
                p["role"] == "F"
                or (
                    k in paired
                    and paired[k]["parsed"]
                    and not paired[k]["errors"]
                    and paired[k]["call_id"] < supplemental[k][0][0]
                )
            ),
            "Unusable attribute source or unsettled pair",
        )
        return attribute_review.replay(
            plan, k, ev.corpus.page(k), p, ev.corpus.image(k), supplemental[k]
        )

    with ThreadPoolExecutor(max_workers=workers) as pool:
        proposals.update(pool.map(measure, sorted(new)))
        if partial:
            proposals.update(
                pool.map(lambda k: limited.evaluate(ev, visibility, k, partial[k]), sorted(partial))
            )
        pairs = list(pool.map(lambda job: sequence.replay(ev.corpus, job), tasks))
    for pair in pairs:
        k = pair["binding"]["sha256"], pair["binding"]["page_index"]
        row = proposals[k]
        if "sequence_check" in row:
            check(
                row["sequence_check"]["evidence_sha256"] == sha(encode(pair)),
                "Altered original comparison",
            )
        else:
            release.reconcile(pair, proposals)
    # Both full and cropped reviews bind the entire proposal, including its
    # page comparison. Later full reviews can address newly extracted pages.

    def inspect(k):
        plan.guard(k)
        p = proposals[k]
        check(p["regions"] and p["use"] == "bill", "Unusable targeted source")
        page = ev.corpus.page(k)
        return focused.replay(
            page,
            p,
            by_page.get(k),
            ev.history.spans(k, page),
            plan.authority[k],
            ev.corpus.image(k),
            target[k],
        )

    paired = {(r["binding"]["sha256"], r["binding"]["page_index"]): r for r in pairs}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        checks = list(pool.map(audit, sorted(reviews)))
        by_page = dict(zip(sorted(reviews), checks, strict=True))
        crops = list(pool.map(inspect, sorted(target)))
        attributes = list(pool.map(inspect_attributes, sorted(supplemental)))
    by_attribute = dict(zip(sorted(supplemental), attributes, strict=True))
    for k, item in by_page.items():
        if item["binding"]["attempt"] == 3:
            check(inventory, "Clarified cells require an authenticated inventory")
            cell_history.attempts(k, item, plan.authority[k], by_attribute.get(k), k in target)
    trace_calls(records, proposals, pairs, checks + crops + attributes)
    pages = list(ev.inventory(proposals))
    docs = documents.assemble(ev.corpus.db, ev.corpus.groups, proposals)
    routing = list(queues.route(pages, proposals))
    counts = release.counts(pages, docs, records, proposals)
    if attributes:
        counts.update(
            attribute_reviews=len(attributes),
            attribute_decisions=sum(bool(r["decisions"]) for r in attributes),
        )
    counts.update(
        queues=dict(Counter(r["queue"] for r in routing)),
        pair_calls=sum(1 + bool(p["previous_attempt"]) for p in pairs),
        pair_pages=len(pairs),
        pairs_parsed=sum(bool(p["parsed"]) for p in pairs),
        cell_reviews=len(checks),
        cell_decisions=sum(bool(r["decisions"]) for r in checks),
        limited_pages=len(partial),
        limited_parsed=sum(bool(proposals[k]["regions"]) for k in partial),
        focused_reviews=len(crops),
        focused_decisions=sum(bool(r["decisions"]) for r in crops),
    )
    check(
        counts["occurrences"] == 4700
        and counts["attempted"] == sum(d["n_proposals"] for d in docs)
        and code(*modules()) == pins,
        "Coverage or code changed",
    )
    receipt = publish(
        mode,
        ROOT / f"extraction-{through:05d}",
        dict(
            pages=pages,
            documents=docs,
            proposals=proposals.values(),
            pairs=pairs,
            queues=routing,
            cell_reviews=checks,
            focused_reviews=crops,
            **({"attribute_reviews": attributes} if attributes else {}),
        ),
        parents={
            **release.PARENTS,
            scope.ORIGINAL: scope.RECEIPT,
            **({"membership": scope.MEMBERSHIP} if inventory else {}),
        },
        code=pins,
        counts=counts,
        ledger_sha256=sha(encode(records)),
        use="private_review_only",
    )
    print(json.dumps(dict(receipt=receipt, counts=counts)))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--inventory", action="store_true")
    parser.add_argument("--workers", type=int, required=True)
    run(**vars(parser.parse_args()))
