"""Offline publication of candidate supervision and the unresolved evidence inventory.

Inputs are immutable receipts and a particular prefix of the private payment ledger.
No network, inference, default labels, confidence weighting or training approval.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import cv2

from . import (
    acquire,
    cells,
    controls,
    documents,
    extents,
    pixels,
    pixels_lines,
    pixels_support,
    projection,
    queues,
    reader,
    reader_schema,
    sequence,
    sequence_reader,
    skew_audit,
    transport,
    vectors,
)
from .store import ROOT, check, code, encode, publish, sha

PARENTS = {
    **acquire.PINS,
    "cells": "9921213b0d02b9fc32c79a8b2a4b5a79cad64aee6a327845af9b5b2b5f2be865",
    "vectors": "997d7ed224e1eb1dd28716dcfee0fe4a3ee39570b3ad7320b50e86744969e941",
    "skew_audit": "ba371d78fa004449cf158d419a5b5bafc5fd6cc40de9fcf7be19dc1a5274809e",
    "history": controls.HISTORY_PIN,
}


def modules():
    return [
        sys.modules[__name__],
        acquire,
        controls,
        documents,
        extents,
        pixels,
        pixels_lines,
        pixels_support,
        projection,
        queues,
        sequence,
        sequence_reader,
        reader,
        reader_schema,
        transport,
    ]


def status(errors, reasons):
    if errors:
        return "reader_failed"
    return "needs_review" if reasons else "checks_passed_pending_audit"


def attempts(page, entries, spans):
    """The latest inspected response stands. No choosing a result against the controls."""
    timeline = []
    for entry in entries:
        serial, b, status_, cost, data = entry
        check(status_ != "pending", "Pending response in requested release")
        v = acquire.validation(page, entry, spans)
        timeline.append(
            dict(
                call_id=serial,
                binding=b,
                status=status_,
                cost_or_reservation_nano=cost,
                response_sha256=sha(encode(data)),
                metadata={k: x for k, x in data.items() if k != "content"},
                errors=v["errors"],
                review_reasons=v["review_reasons"],
                diagnostics=v["diagnostics"],
                training_approved=False,
            )
        )
    return v, timeline


def gate(result, base_issues, independent):
    issues = set(result["review_reasons"]).union(base_issues, independent)
    if result["pixel_audit"] is not None:
        audit = result["pixel_audit"]
        if audit["strict_full_in_pct"] < 92:
            issues.add("strict_containment_below_92pct")
        if audit["strict_spills"]:
            issues.add("native_box_protrudes")
        if audit["shared_wall_gap_after"] not in (0, None):
            issues.add("unresolved_shared_wall")
    result.update(
        review_reasons=sorted(issues), stage_status=status(result["reader_errors"], issues)
    )
    check(result["training_approved"] is False, "Training flag in diagnostic release")
    result["proposal_sha256"] = sha(encode(result))
    return result


class Evidence:
    def __init__(self):
        for stage, pin in PARENTS.items():
            acquire.pinned(stage, pin)
        self.corpus = acquire.Corpus()
        self.vec = vectors.VectorIndex()
        self.wired = cells.records()
        self.skew = skew_audit.records()
        self.history = controls.Controls()
        check(
            self.vec.pages.keys()
            == self.wired.keys()
            == self.skew.keys()
            == self.corpus.groups.keys(),
            "Incomplete evidence",
        )
        self.panels = {**dict.fromkeys(self.corpus.pilot, "exposed"), **self.corpus.development}

    def baseline(self, key):
        vec = self.vec.pages[key]
        frame = self.corpus.transforms[key]
        n = len(self.wired[key]["candidates"])
        issues = set(self.skew[key]["review_reasons"] + vec["review_reasons"])
        if frame["bow_curvature_norm"] is None:
            issues.add("curvature_unmeasured")
        if n == 0:
            issues.add("wired_empty")
        if n == 300:  # RT-DETR-L proposal cap in the selected wired detector
            issues.add("wired_at_capacity")
        return sorted(issues)

    def evaluate(self, item):
        key, entries = item
        check(key in self.panels, "Off-panel submission")
        g = self.corpus.groups[key]
        check(
            g["training_approved"] is False
            and g["use"] == "bill"
            and g["split"] in ("train", "expansion")
            and g["development_eligible"] is True
            and (key not in self.corpus.pilot or (g["split"] == "train" and g["role"] == "F")),
            "Out-of-scope proposal",
        )
        page = self.corpus.page(key)
        image = self.corpus.image(key)
        acquire.verify_lineage(key, page, image, entries)
        spans = self.history.spans(key, page)
        validated, history = attempts(page, entries, spans)
        obs = validated["parsed"]
        vector = self.vec.get(key)
        measured = None
        independent = []
        if obs is not None:
            measured = pixels.measure_page(
                image,
                page,
                obs["regions"],
                dpi=page["effective_dpi"],
                vectors=vector,
                wired=self.wired[key]["candidates"],
            )
            independent = self.history.issues(key, page, obs)
        result = projection.build_proposal(page, validated, measured, self.vec.pages[key], vector)
        extent = extents.audit(page, result) if obs else None
        additional = []
        if extent and extent["polygon_center_outside"]:
            additional.append("polygon_center_outside")
        if extent and extent["polygon_tolerant_spills"]:
            additional.append("polygon_beyond_tolerance")
        result.update(
            extent_audit=extent,
            native_ref=self.corpus.db.pages[key],
            stratum=self.panels[key],
            split_binding=self.corpus.groups[key],
            attempts=history,
            control_line_ids=sorted({s["native_idx"] for s in spans}),
            control_spans=len(spans),
            control_issues=independent,
        )
        return key, gate(result, self.baseline(key), independent + additional)

    def inventory(self, proposals):
        for key, p in self.corpus.groups.items():
            row = proposals.get(key)
            frame = self.corpus.transforms[key]
            yield dict(
                **p,
                stratum=self.panels.get(key),
                native_ref=self.corpus.db.pages[key],
                primitive_sha256=self.vec.pages[key]["primitive_sha256"],
                pdf_rotate_meta=self.vec.pages[key]["pdf_rotate_meta"],
                deskew_applied=frame["deskew_applied"],
                wired_cells=len(self.wired[key]["candidates"]),
                baseline_issues=self.baseline(key),
                stage_status=row["stage_status"] if row else "unrequested",
                review_reasons=row["review_reasons"] if row else self.baseline(key),
                proposal_sha256=row["proposal_sha256"] if row else None,
            )


def counts(pages, docs, records, proposals):
    scopes = {}
    for name in sorted(set(p["stratum"] for p in pages if p["stratum"])):
        rows = [p for p in pages if p["stratum"] == name]
        scopes[name] = dict(Counter(p["stage_status"] for p in rows))
    valid = [r for r in proposals.values() if not r["reader_errors"]]
    return dict(
        pages=len(pages),
        documents=len(docs),
        occurrences=sum(x["n_occurrences"] for x in docs),
        page_status=dict(Counter(p["stage_status"] for p in pages)),
        document_status=dict(Counter(d["stage_status"] for d in docs)),
        panel_status=scopes,
        calls=len(records),
        calls_by_outcome=dict(Counter(e[2] for e in records)),
        cost_or_reservation_nano=sum(e[3] for e in records),
        attempted=len(proposals),
        parsed=len(valid),
        training_approved=0,
        measured_regions=sum(len(r["regions"]) for r in valid),
        strict_spills=sum(len(r["pixel_audit"]["strict_spills"]) for r in valid),
        tolerance_spills=sum(len(r["pixel_audit"]["post_snap_spills"]) for r in valid),
        measured_lines=sum(r["pixel_audit"]["nonblank_lines"] for r in valid),
        control_lines_checked=sum(len(r["control_line_ids"]) for r in valid),
        control_issues=sum(bool(r["control_issues"]) for r in valid),
    )


def reconcile(result, proposals):
    """Attach competing evidence to review. Never replace a page-local classification."""
    binding = result["binding"]
    k = (binding["sha256"], binding["page_index"])
    first = tuple(binding["first_page"][:2])
    check(k in proposals and first in proposals, "Pair without individual page evidence")
    row = proposals[k]
    check("sequence_check" not in row, "Duplicate pair adjudication")
    check(
        proposals[first]["pdf_id"] == row["pdf_id"]
        and row["page_index"] > 0 == proposals[first]["page_index"],
        "Mismatched pair owner",
    )
    findings = []
    parsed = result["parsed"]
    if parsed is None:
        findings.append("pair_read_rejected")
    else:
        if parsed["page_role"] != row["page_role"]:
            findings.append("pair_role_disagreement")
        if parsed["relationship"] == "repeat":
            findings.append("pair_possible_copy")
        if parsed["same_shipment"] is False:
            findings.append("pair_shipment_disagreement")
        if row["role"] == "R" and (
            parsed["relationship"] != "continuation" or parsed["same_shipment"] is not True
        ):
            findings.append("pair_continuation_unconfirmed")
        if row["role"] == "L" and parsed["page_role"] != "legal_terms":
            findings.append("pair_terms_unconfirmed")
        if parsed["page_role"] is None:
            findings.append("pair_role_unconfirmed")
        if parsed["same_shipment"] is True and not result["diagnostics"]["exact_reference"]:
            findings.append("pair_no_exact_reference")
    del row["proposal_sha256"]
    row["sequence_check"] = dict(
        call_id=result["call_id"], evidence_sha256=sha(encode(result)), issues=findings
    )
    gate(row, [], findings)


def run(mode, through, workers):
    check(through > 0 and workers > 0, "Missing snapshot boundary")
    pins = code(*modules())
    records = [r for r in transport.records() if r[0] <= through]
    check(
        [r[0] for r in records] == list(range(1, through + 1))
        and all(r[2] != "pending" for r in records)
        and sum(r[3] for r in records) <= transport.LIMIT,
        "Missing, unsettled or over-budget prefix",
    )
    ev = Evidence()
    jobs = acquire.index(records)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        proposals = dict(pool.map(ev.evaluate, sorted(jobs.items())))
        pairs = []
        if any("first_page" in r[1] for r in records):
            tasks, _ = sequence.jobs(ev.corpus, records)
            pairs = list(pool.map(lambda job: sequence.replay(ev.corpus, job), tasks))
            for result in pairs:
                reconcile(result, proposals)
    n_pairs = sum(1 + bool(p["previous_attempt"]) for p in pairs)
    check(
        sum(len(h) for h in jobs.values()) + n_pairs == through,
        "Unaccounted ledger rows",
    )
    pages = list(ev.inventory(proposals))
    routing = list(queues.route(pages, proposals))
    docs = documents.assemble(ev.corpus.db, ev.corpus.groups, proposals)
    stats = counts(pages, docs, records, proposals)
    stats.update(
        queues=dict(Counter(r["queue"] for r in routing)),
        pair_calls=n_pairs,
        pair_pages=len(pairs),
        pairs_parsed=sum(bool(p["parsed"]) for p in pairs),
    )
    check(
        stats["occurrences"] == 4700
        and stats["attempted"] == sum(d["n_proposals"] for d in docs)
        and code(*modules()) == pins,
        "Coverage or code changed",
    )
    root = ROOT / f"review-{through:05d}"
    digest = publish(
        mode,
        root,
        dict(
            pages=pages, documents=docs, proposals=proposals.values(), pairs=pairs, queues=routing
        ),
        parents=PARENTS,
        code=pins,
        counts=stats,
        ledger_sha256=sha(encode(records)),
        use="private_review_only",
    )
    print(json.dumps(dict(receipt=digest, counts=stats)))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    run(args.mode, args.through, args.workers)
