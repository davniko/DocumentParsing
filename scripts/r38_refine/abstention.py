"""Preserve an explicit unknown when repeated in the cargo abstention list.

Only a whole-line abstention made twice can be reconciled. A reference inside
a proposed record, a split piece or an ambiguous value is never removed.
Original paid answers, rejection reasons and digests remain in the extraction.
"""

from __future__ import annotations

import json

from scripts.r38_supervision import reader
from scripts.r38_supervision.store import check, encode, sha

from . import adjudicate


def candidate(review):
    return (
        review["status"] == "answered"
        and review["previous_attempt"] is not None
        # The final blind clarification stands or fails as recorded.
        and "clarification" not in review["binding"]
        and bool(review["errors"])
        and all(s.startswith("ambiguous_or_nonentry_ref=") for s in review["errors"])
    )


def reconcile(page, proposal, proofs, review, entry):
    """Return a separate derived comparison or leave the rejection unchanged."""
    serial, binding, status, cost, data = entry
    check(
        candidate(review)
        and serial == review["call_id"]
        and review["binding"] == binding
        and review["status"] == status
        and cost == review["cost_or_reservation_nano"]
        and review["response_sha256"] == sha(encode(data))
        and review["decisions"] is None
        and review["training_approved"] is False,
        "Unbound rejected comparison",
    )
    content = data["content"]
    first = adjudicate.validate(page, proposal, content, verified_spans=proofs)
    check(first["errors"] == review["errors"], "Changed comparison error evidence")
    parsed = json.loads(content, object_pairs_hook=reader._read_json)
    unresolved = parsed["unresolved_cargo"]
    if not unresolved or any(type(i) is not int for i in unresolved):
        return review, None
    ids = set(unresolved)
    if (
        len(ids) != len(unresolved)
        or sorted(first["errors"]) != sorted(f"ambiguous_or_nonentry_ref={i}" for i in ids)
        or not ids.issubset({i for r in parsed["regions"] for i in r["unresolved"]})
        or any(split["native_idx"] in ids for split in parsed["splits"])
        or any(
            (ref if type(ref) is int else ref[0]) in ids
            for record in parsed["cargo"]
            for ref in record["refs"]
        )
    ):
        return review, None
    # The affected IDs remain in their explicitly unresolved region sets.
    # No line becomes entered, absent, or part of any cargo record.
    corrected = encode(dict(parsed, unresolved_cargo=[]))
    result = adjudicate.validate(page, proposal, corrected.decode(), verified_spans=proofs)
    check(result["decisions"] and not result["errors"], "Unresolved comparison after deduplication")
    receipt = dict(
        reason="same_whole_line_abstained_twice",
        lines=unresolved,
        original_review_sha256=sha(encode(review)),
        derived_content_sha256=sha(corrected),
        original_errors=review["errors"],
        training_approved=False,
    )
    derived = dict(review, **result, derivation=receipt)
    return derived, receipt
