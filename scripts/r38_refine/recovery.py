"""Reproduce a private review overlay for exhausted bill and pair reads.

The original extraction, failures, spend and adjudications are immutable.
Derivations are separately bound to the exact rejected answer and snapshot.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

import cv2

from scripts.r38_supervision import documents, extents, pixels, projection, release, sequence
from scripts.r38_supervision.store import ROOT, address, check, code, encode, publish, sha

from . import audit, dispatch, evidence, pairing, recovery_rules, review, scope


def modules():
    return [sys.modules[__name__], recovery_rules, *review.modules(), *audit.modules()]


def _decision(key, task, entry, errors, source):
    serial, binding, status, _, data = entry
    check(address(binding) == key and errors and status != "pending", "Detached failed call")
    return dict(
        sha256=key[0],
        page_index=key[1],
        task=task,
        call_id=serial,
        response_sha256=sha(encode(data)),
        source_sha256=source,
        original_errors=errors,
        decision="unresolved" if status == "answered" else "no_complete_answer",
        training_approved=False,
    )


def _project(s, key, page, image, old, validated, receipt):
    """Run the same physical checks as review.evaluate, preserving the failed attempts."""
    ev = s.ev
    obs = validated["parsed"]
    vector = ev.vec.get(key)
    measured = pixels.measure_page(
        image,
        page,
        obs["regions"],
        dpi=page["effective_dpi"],
        vectors=vector,
        wired=ev.wired[key]["candidates"],
    )
    independent = ev.history.issues(key, page, obs)
    updated = projection.build_proposal(page, validated, measured, ev.vec.pages[key], vector)
    extent = extents.audit(page, updated)
    reasons = [*independent, "derived_reader_recovery"]
    if extent["polygon_center_outside"]:
        reasons.append("polygon_center_outside")
    if extent["polygon_tolerant_spills"]:
        reasons.append("polygon_beyond_tolerance")
    updated.update(
        extent_audit=extent,
        native_ref=old["native_ref"],
        stratum=old["stratum"],
        split_binding=old["split_binding"],
        attempts=old["attempts"],
        control_line_ids=old["control_line_ids"],
        control_spans=old["control_spans"],
        control_issues=independent,
        recovery_derivation=receipt,
    )
    release.gate(updated, ev.baseline(key), reasons)
    if key in s.pairs:
        pair = s.pairs[key]
        check(
            old["sequence_check"]["evidence_sha256"] == sha(encode(pair))
            and address(pair["binding"]) == key,
            "Detached comparison",
        )
        first = tuple(pair["binding"]["first_page"][:2])
        release.reconcile(pair, {key: updated, first: s.proposals[first]})
    check(
        updated["stage_status"] == "needs_review"
        and all(
            updated[field] is updated["reader_evidence"][field] is None
            and updated["masks"]["controls"][field] == "unresolved"
            for field in receipt["withheld_unknown_notes"]
        ),
        "Improperly promoted derivation",
    )
    return updated


def _bill(s, key, earlier, entries, digest):
    s.plan.guard(key)
    old = s.proposals[key]
    check(
        old["stage_status"] == "reader_failed"
        and old["regions"] is None
        and key not in s.checks
        and key not in s.focus
        and key not in s.attributes
        and old["use"] == "bill"
        and s.members[key]["annotation_eligible"] is True,
        "Cannot replace this page",
    )
    history = earlier + entries
    entry = history[-1]
    decision = _decision(key, "bill", entry, old["reader_errors"], old["proposal_sha256"])
    if len(entries) < 2:
        if entry[2] == "answered":
            decision["decision"] = "no_repair_in_prefix"
        return decision
    corpus = s.ev.corpus
    page, image = corpus.page(key), corpus.image(key)
    dispatch.replay(s.plan, key, page, image, entries)
    spans = s.ev.history.spans(key, page)
    before, attempts = release.attempts(page, history, spans)
    check(
        attempts == old["attempts"]
        and before["errors"] == old["reader_errors"]
        and old["control_spans"] == len(spans)
        and old["control_line_ids"] == sorted({p["native_idx"] for p in spans}),
        "Detached failure history",
    )
    if entry[2] != "answered":
        return decision
    derivation = recovery_rules.bill(page, entry[4], spans)
    if derivation is None:
        return decision
    validated, receipt = derivation
    receipt.update(
        extraction_sha256=digest,
        original_proposal_sha256=old["proposal_sha256"],
        call_id=entry[0],
    )
    updated = _project(s, key, page, image, old, validated, receipt)
    s.proposals[key] = updated
    s.pages[key] = {
        **s.pages[key],
        **{name: updated[name] for name in ("proposal_sha256", "stage_status", "review_reasons")},
    }
    decision.update(
        decision="derived_review_only",
        derived_proposal_sha256=updated["proposal_sha256"],
        derivation=receipt,
    )
    return decision


def _pair(s, task):
    key, first, entry, *prior = task
    pair = s.pairs[key]
    corpus = s.ev.corpus
    source = sha(encode(pair))
    check(
        pair["parsed"] is None
        and sequence.replay(corpus, task) == pair
        and s.proposals[key]["sequence_check"]["evidence_sha256"] == source,
        "Detached failed comparison",
    )
    result = _decision(key, "pair", entry, pair["errors"], source)
    if entry[2] == "answered":
        if not prior:
            result["decision"] = "no_repair_in_prefix"
        else:
            result["reference_issues"] = recovery_rules.reference_issues(
                corpus.page(first), corpus.page(key), entry[4], pair["errors"]
            )
    return result


def derive(through, digest):
    """Return a fresh Evidence instance with review-only replacements, plus the failed-call log."""
    s = evidence.Evidence(through, digest)
    records = scope.snapshot(through)
    check(sha(encode(records)) == s.meta["ledger_sha256"], "Ledger prefix changed")
    review.trace_calls(
        records,
        s.proposals,
        s.pairs.values(),
        [*s.checks.values(), *s.focus.values(), *s.attributes.values()],
    )
    earlier, new = dispatch.index(records)
    tasks, _ = pairing.history(s.plan, records)
    check(
        set(s.work) == earlier.keys() | new.keys() and {t[0] for t in tasks} == s.pairs.keys(),
        "Detached release inventory",
    )
    decisions = [_pair(s, job) for job in tasks if s.pairs[job[0]]["errors"]]
    for key in s.work:
        if s.proposals[key]["reader_errors"]:
            decisions.append(_bill(s, key, earlier.get(key, []), new.get(key, []), digest))
    touched = {
        s.proposals[address(d)]["pdf_id"]
        for d in decisions
        if d["decision"] == "derived_review_only"
    }
    if touched:
        check(
            s.work == evidence.eligible(s.plan, s.members, s.pages, s.proposals),
            "Derivation changed eligibility",
        )
        corpus = s.ev.corpus
        updated = documents.assemble(corpus.db, corpus.groups, s.proposals)
        changed = {doc["pdf_id"] for doc in updated if doc != s.docs[doc["pdf_id"]]}
        check(changed == touched and len(updated) == len(s.docs), "Document overlay escaped scope")
        s.docs = {doc["pdf_id"]: doc for doc in updated}
    return s, sorted(decisions, key=lambda d: d["call_id"])


def run(mode, through, digest):
    pins = code(*modules())
    s, decisions = derive(through, digest)
    proposals = []
    measurements = []
    counts = Counter()
    for d in decisions:
        if d["decision"] != "derived_review_only":
            continue
        key = address(d)
        row = s.measure(key)
        p = s.proposals[key]
        check(
            address(row) == key
            and row["proposal_sha256"] == p["proposal_sha256"] == d["derived_proposal_sha256"]
            and row["semantic"] is not None
            and row["training_approved"] is False,
            "Unbound review measurement",
        )
        counts.update(audit.counts(row))
        proposals.append(p)
        measurements.append(row)
    docs = [s.docs[pdf_id] for pdf_id in sorted({p["pdf_id"] for p in proposals})]
    packets = [s.sequence(doc) for doc in docs]
    check(
        all(p["training_approved"] is False for p in packets)
        and len({d["call_id"] for d in decisions}) == len(decisions)
        and pins == code(*modules()),
        "Invalid review or code change",
    )
    outcomes = Counter(d["task"] + "_" + d["decision"] for d in decisions)
    receipt = publish(
        mode,
        ROOT / f"recovery-{through:05d}",
        dict(
            decisions=decisions,
            proposals=proposals,
            documents=docs,
            measurements=measurements,
            packets=packets,
        ),
        parents={
            s.name: digest,
            "membership": scope.MEMBERSHIP,
            "invariance_membership": evidence.PEERS,
        },
        code=pins,
        opencv=cv2.__version__,
        ledger_sha256=s.meta["ledger_sha256"],
        counts=dict(outcomes=outcomes, measurements=counts, documents=len(docs)),
        use="private_review_only",
        transfer_approved=False,
    )
    print(json.dumps(dict(receipt=receipt, outcomes=outcomes)))


if __name__ == "__main__":
    os.umask(0o077)
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("build", "verify"))
    parser.add_argument("--through", type=int, required=True)
    parser.add_argument("--sha256", dest="digest", required=True)
    run(**vars(parser.parse_args()))
