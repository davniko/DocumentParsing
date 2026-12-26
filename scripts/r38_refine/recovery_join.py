"""Private, read-only join of review overlays to verified_inputs.Inputs.

Keys are physical (source SHA, original page index). Never replace an audit
measurement, order a new read, infer missing labels or grant a loss mask. Keep
the three separate receipts for source, failed reading and recovered evidence.
References to a derived bill address the pinned recovery files only. A reduced
focus read cannot be substituted for an accepted full-page measurement.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from copy import copy

from scripts.r38_supervision import acquire, documents, transport
from scripts.r38_supervision.store import PARENT, ROOT, address, check, encode, sha, table

from . import (
    abstention,
    audit,
    evidence,
    focus,
    focus_compare,
    focus_recovery,
    focused,
    recovery_rules,
    scope,
)

_FILES = {"decisions", "proposals", "measurements", "documents", "packets"}


def modules():
    return [sys.modules[__name__], focus_recovery, recovery_rules, *audit.modules()]


def _load(inputs, digest):
    s = inputs.s
    through = s.meta["counts"]["calls"]
    name = f"recovery-{through:05d}"
    meta = acquire.pinned(name, digest)
    check(
        s.name == f"extraction-{through:05d}"
        and inputs.name == f"audit-{through:05d}"
        and meta["parents"]
        == {
            s.name: inputs.parents[s.name],
            "membership": scope.MEMBERSHIP,
            "invariance_membership": evidence.PEERS,
        }
        and meta["use"] == "private_review_only"
        and meta["transfer_approved"] is False
        and meta["ledger_sha256"] == s.meta["ledger_sha256"]
        and set(meta["files"]) == {n + ".jsonl" for n in _FILES},
        "Detached recovery inventory",
    )

    def fetch(n):
        return table(ROOT / name, n + ".jsonl", meta["files"])

    decisions = evidence.unique(fetch("decisions"), lambda d: (address(d), d["task"]))
    derived = evidence.unique(fetch("proposals"), evidence.origin)
    measures = evidence.unique(fetch("measurements"))
    docs = evidence.unique(fetch("documents"), lambda r: r["pdf_id"])
    packets = evidence.unique(fetch("packets"), lambda r: r["pdf_id"])
    failures = {(k, "bill") for k in s.work if s.proposals[k]["reader_errors"]}
    failures.update((k, "pair") for k, v in s.pairs.items() if v["errors"])
    stats = Counter(d["task"] + "_" + d["decision"] for d in decisions.values())
    counts = Counter()
    for row in measures.values():
        counts.update(audit.counts(row))
    check(
        decisions.keys() == failures
        and len({d["call_id"] for d in decisions.values()}) == len(decisions)
        and derived.keys()
        == measures.keys()
        == {
            k
            for (k, task), d in decisions.items()
            if task == "bill" and d["decision"] == "derived_review_only"
        }
        and docs.keys() == packets.keys() == {p["pdf_id"] for p in derived.values()}
        and meta["counts"]
        == dict(outcomes=dict(stats), measurements=dict(counts), documents=len(docs)),
        "Incomplete or contradictory recovery inventory",
    )
    return decisions, derived, measures, docs, packets


def _calls(s, decisions):
    """Inputs already verified the full prefix. Reread only needed sealed answers."""
    expected = {}

    def add(key, request):
        serial = request["call_id"]
        binding = request["binding"]
        check(
            serial not in expected
            and type(serial) is int
            and 0 < serial <= s.meta["counts"]["calls"]
            and address(binding) == key
            and binding["selection"] == PARENT
            and binding["raster"] == s.proposals[key]["raster_sha256"]
            and request["training_approved"] is False
            and request["status"] != "pending",
            "Detached or duplicate recovery call",
        )
        expected[serial] = request

    for k, task in decisions:
        add(k, s.pairs[k] if task == "pair" else s.proposals[k]["attempts"][-1])
    for key, review in s.focus.items():
        while review is not None:
            add(key, review)
            review = review["previous_attempt"]
    result = {}
    if expected:
        # Never create a database or read submissions beyond this audit.
        with closing(sqlite3.connect(transport.DB.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            for i, request in expected.items():
                row = db.execute(
                    "SELECT binding,status,cost,result,digest FROM calls WHERE id=?", (i,)
                ).fetchone()
                check(row is not None, "Missing recovery call")
                binding, status, cost, raw, digest = row
                payload = json.loads(raw) if raw is not None else None
                check(
                    json.loads(binding) == request["binding"]
                    and status == request["status"]
                    and cost == request["cost_or_reservation_nano"]
                    and (sha(raw.encode()) if raw is not None else None) == digest
                    and sha(encode(payload)) == request["response_sha256"],
                    "Changed recovery call",
                )
                result[i] = (i, request["binding"], status, cost, payload)
    return result


def _measurement(inputs, key, expected_file):
    """Use the authenticated row range. Inputs.measurements checks the whole shard."""
    bound = inputs.pages[key]
    ref = bound["measurement"]
    check(
        ref["file"] == expected_file
        and expected_file in inputs.receipts
        and type(ref["offset"]) is type(ref["length"]) is int
        and ref["offset"] >= 0
        and ref["length"] > 0,
        "Invalid targeted measurement address",
    )
    path = inputs.directory / expected_file
    check(path.is_file() and not path.is_symlink(), "Unexpected measurement file")
    with path.open("rb") as stream:
        stream.seek(ref["offset"])
        chunk = stream.read(ref["length"])
    check(
        len(chunk) == ref["length"] and sha(chunk) == ref["sha256"], "Changed targeted measurement"
    )
    row = json.loads(chunk)
    check(
        address(row) == key
        and row["training_approved"] is False
        and all(
            row[k] == bound[k]
            for k in ("pdf_id", "logical_index", "proposal_sha256", "annotation_lane")
        )
        and (row["semantic"] is None) == (bound["decision"] == "bill_reader_failed"),
        "Detached targeted measurement",
    )
    return row


def _documents(s, derived, docs, packets):
    # Rebuild only touched documents. Include every original occurrence, even legal repeats.
    merged = copy(s)
    merged.proposals = {**s.proposals, **derived}
    corpus = s.plan.corpus
    native = {doc["pdf_id"]: doc for doc in corpus.db.documents if doc["pdf_id"] in docs}
    check(native.keys() == docs.keys(), "Detached recovered document")
    for pdf_id, doc in docs.items():
        source = native[pdf_id]
        members = source["pages"]
        split = corpus.groups[evidence.origin(members[0])]
        pages = []
        for member in members:
            key = evidence.origin(member)
            if member["artwork"] == "primary":
                documents._check_binding(corpus.db, source, member, corpus.groups[key])
            pages.append(documents._page(corpus.db, member, merged.proposals.get(key)))
        check(
            doc == documents._document(source, split, pages)
            and doc != s.docs[pdf_id]
            and merged.sequence(doc) == packets[pdf_id],
            "Detached recovery packet",
        )


def _derived(key, p, review, derived, measurement, docs, packets):
    receipt = review["derivation"]
    refs = measurement["semantic"]["refs"]
    check(
        derived["proposal_sha256"]
        == review["derived_proposal_sha256"]
        == sha(encode({k: v for k, v in derived.items() if k != "proposal_sha256"}))
        == measurement["proposal_sha256"]
        == refs["proposal_sha256"]
        and evidence.origin(derived) == address(measurement) == address(refs) == key
        and derived["stage_status"] == measurement["stage_status"] == "needs_review"
        and derived["regions"]
        and not derived["reader_errors"]
        and derived["recovery_derivation"] == receipt
        and all(
            derived[k] == p[k]
            for k in (
                "pdf_id",
                "page_index",
                "use",
                "split",
                "role",
                "native_ref",
                "split_binding",
                "stratum",
                "attempts",
                "control_spans",
                "control_line_ids",
            )
        )
        and measurement["pdf_id"] == p["pdf_id"]
        and measurement["logical_index"] == p["page_index"]
        and measurement["annotation_lane"] == refs["arm"]
        and refs["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and refs["review_sha256"]
        is measurement["targeted"]
        is measurement["comparison_derivation"]
        is None
        and measurement["semantic"]["training_approved"]
        is measurement["semantic"]["reuse_approved"]
        is False
        and all(
            derived[f] is derived["reader_evidence"][f] is None
            and derived["masks"]["controls"][f] == "unresolved"
            for f in receipt["withheld_unknown_notes"]
        ),
        "Detached or promoted bill recovery",
    )
    return dict(
        proposal_sha256=derived["proposal_sha256"],
        measurement_sha256=sha(encode(measurement)),
        document_sha256=sha(encode(docs[p["pdf_id"]])),
        packet_sha256=sha(encode(packets[p["pdf_id"]])),
    )


def _failure(s, key, task, entry, p, decision, digest, initial):
    source = s.pairs[key] if task == "pair" else p
    errors = source["errors"] if task == "pair" else p["reader_errors"]
    expected = sha(encode(source)) if task == "pair" else p["proposal_sha256"]
    check(
        decision["call_id"] == entry[0]
        and decision["original_errors"] == errors
        and decision["response_sha256"] == sha(encode(entry[4]))
        and decision["source_sha256"] == expected
        and errors,
        "Detached recovery failure",
    )
    info = {}
    state = "no_complete_answer"
    if task == "pair":
        check(
            source["parsed"] is None and p["sequence_check"]["evidence_sha256"] == expected,
            "Rejected comparison was promoted",
        )
        repair = source["previous_attempt"] is not None
    else:
        check(
            p["regions"] is None
            and p["stage_status"] == "reader_failed"
            and p["attempts"][-1]["errors"] == errors
            and key not in s.focus
            and key not in s.checks,
            "Reader failure mismatch",
        )
        repair = sum(row["call_id"] > initial for row in p["attempts"]) >= 2
    if entry[2] == "answered":
        state = "no_repair_in_prefix"
        if repair:
            state = "unresolved"
            corpus = s.plan.corpus
            page = corpus.page(key)
            if task == "pair":
                first = tuple(source["binding"]["first_page"][:2])
                s.plan.guard(first)
                info["reference_issues"] = recovery_rules.reference_issues(
                    corpus.page(first), page, entry[4], errors
                )
            else:
                proofs = s.ev.history.spans(key, page)
                observed = recovery_rules.bill(page, entry[4], proofs)
                if observed:
                    state = "derived_review_only"
                    receipt = observed[1]
                    receipt.update(
                        extraction_sha256=digest,
                        call_id=entry[0],
                        original_proposal_sha256=expected,
                    )
                    info["derivation"] = receipt
    check(
        decision["decision"] == state
        and all(decision.get(k) == info.get(k) for k in ("derivation", "reference_issues"))
        and ("derived_proposal_sha256" in decision) == (state == "derived_review_only"),
        "Changed recovery disposition",
    )


def _comparison(s, key, page, p, proofs, m):
    old = s.checks[key]
    effective, receipt = abstention.reconcile(page, p, proofs, old, s.rejections[key])
    check(
        receipt == m["comparison_derivation"]
        and m["semantic"]["refs"]["review_sha256"] == sha(encode(effective)),
        "Detached cell derivation",
    )
    return dict(
        call_id=old["call_id"],
        original_review_sha256=sha(encode(old)),
        effective_review_sha256=sha(encode(effective)),
        derivation=receipt,
        withheld_line_ids=receipt["lines"] if receipt else [],
        loss_mask=False,
    )


def _focused(s, key, page, proposal, proofs, m, calls):
    result = s.focus[key]
    prior = focused._prior(s.checks.get(key), result["binding"]["through"])
    job = focus.plan(page, proposal, prior, proofs, s.members[key])
    attempt = result
    previous = None
    entries = []
    while attempt:
        entries.append(calls[attempt["call_id"]])
        attempt = attempt["previous_attempt"]
    for entry in reversed(entries):
        previous = dict(
            **focused._validate(page, proposal, job, proofs, entry), previous_attempt=previous
        )
    check(
        result == previous
        and m["targeted"] == focus_compare.analyze(page, m, proposal, result, job),
        "Detached focused comparison",
    )
    recovered = focus_recovery.reconcile(page, proposal, proofs, result, entries[0], job)
    answers = result["decisions"] if recovered is None else recovered["retained_decisions"]
    lines = [] if answers is None else answers["lines"]
    regions = [] if answers is None else answers["regions"]
    withheld = sorted(set(job["line_ids"]) - {r["native_idx"] for r in lines})
    unknown = sorted(
        r["native_idx"]
        for r in lines
        if any(
            q["region_id"] is None or q["column"] is None or q["kind"] == "unresolved"
            for q in r["spans"]
        )
    )
    return dict(
        call_id=result["call_id"],
        review_sha256=sha(encode(result)),
        job_sha256=job["job_sha256"],
        targeted_sha256=sha(encode(m["targeted"])),
        original_errors=result["errors"],
        failed=result["decisions"] is None,
        line_ids=job["line_ids"],
        region_ids=job["region_ids"],
        failed_line_ids=withheld,
        abstained_line_ids=unknown,
        failed_region_ids=sorted(set(job["region_ids"]) - {r["id"] for r in regions}),
        abstained_region_ids=sorted(
            r["id"] for r in regions if r["semantic_role"] is None or r["relation"] == "unresolved"
        ),
        recovery=recovered,
        loss_mask=False,
    )


def join(inputs, recovery_digest):
    """Return a sparse physical-page index and flat review counts. No in-place changes.

    A row may carry several kinds of evidence. A failed bill covers the page,
    a failed pair only the sequence claim. Focus failure and abstention lists
    are native IDs for that read only. The original measurements remain primary.
    """
    s = inputs.s
    log, derived, measures, docs, packets = _load(inputs, recovery_digest)
    target = {k for k, _ in log} | s.focus.keys() | s.rejections.keys()
    check(target <= set(s.work), "Recovery outside bill audit")
    files = {k: inputs.filename(i) for i, group in enumerate(inputs.blocks) for k in group}
    initial = scope.original()["counts"]["calls"]
    calls = _calls(s, log)
    _documents(s, derived, docs, packets)
    joined = {}
    totals = Counter(
        pages=len(target),
        documents_with_derivations=len(docs),
        limited_reader_failed_out_of_scope=sum(
            row["decision"] == "limited_reader_failed" for row in inputs.pages.values()
        ),
    )
    for k in sorted(target):
        s.plan.guard(k)
        p = s.proposals[k]
        bound = inputs.pages[k]
        check(
            p["proposal_sha256"]
            == bound["proposal_sha256"]
            == sha(encode({name: v for name, v in p.items() if name != "proposal_sha256"}))
            and p["training_approved"] is bound["training_approved"] is False
            and p["use"] == bound["use"] == "bill"
            and address(p["native_ref"]) == k
            and p["native_ref"] == s.plan.corpus.db.pages[k]
            and p["split_binding"] == s.plan.corpus.groups[k]
            and not bound["annotation_holds"],
            "Unbound recovery source",
        )
        m = _measurement(inputs, k, files[k])
        row = dict(
            **{
                name: bound[name]
                for name in (
                    "sha256",
                    "page_index",
                    "role",
                    "pdf_id",
                    "logical_index",
                    "annotation_lane",
                    "split",
                    "split_group_id",
                    "isolation_group_id",
                    "proposal_sha256",
                )
            },
            native_record_sha256=p["native_ref"]["record_sha256"],
            audit_sha256=inputs.parents[inputs.name],
            measurement_sha256=bound["measurement"]["sha256"],
            recovery_sha256=recovery_digest,
            bill=None,
            pair=None,
            comparison=None,
            focus=None,
            bill_failed=(k, "bill") in log,
            pair_failed=(k, "pair") in log,
            loss_mask=False,
            training_approved=False,
            reuse_approved=False,
            transfer_approved=False,
        )
        check(
            (m["targeted"] is not None) == (k in s.focus)
            and (m["comparison_derivation"] is None or k in s.rejections),
            "Unbound review overlay",
        )
        for task in ("bill", "pair"):
            if (k, task) not in log:
                continue
            d = log[k, task]
            _failure(s, k, task, calls[d["call_id"]], p, d, inputs.parents[s.name], initial)
            row[task] = dict(decision=d, loss_mask=False, derived=None)
            totals[task + "_failed"] += 1
            totals[task + "_" + d["decision"]] += 1
            if task == "bill" and k in derived:
                row[task]["derived"] = _derived(k, p, d, derived[k], measures[k], docs, packets)
        if k in s.rejections or k in s.focus:
            page = s.plan.corpus.page(k)
            proofs = s.ev.history.spans(k, page)
            if k in s.rejections:
                item = row["comparison"] = _comparison(s, k, page, p, proofs, m)
                totals["cell_derived"] += int(item["derivation"] is not None)
                totals["cell_withheld_lines"] += len(item["withheld_line_ids"])
            if k in s.focus:
                item = row["focus"] = _focused(s, k, page, p, proofs, m, calls)
                totals["focus_pages"] += 1
                totals["focus_failed"] += int(item["failed"])
                for field in (
                    "line_ids",
                    "region_ids",
                    "failed_line_ids",
                    "failed_region_ids",
                    "abstained_line_ids",
                    "abstained_region_ids",
                ):
                    totals["focus_" + field.removesuffix("_ids") + "s"] += len(item[field])
                if item["recovery"]:
                    totals["focus_partial_pages"] += 1
                    totals["focus_retained_lines"] += len(item["recovery"]["retained_line_ids"])
                    totals["focus_retained_regions"] += len(item["recovery"]["retained_region_ids"])
        joined[k] = row
    return joined, dict(totals)
