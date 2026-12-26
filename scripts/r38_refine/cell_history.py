"""Reconcile cell comparisons across immutable proposals, calls and page occurrences.

Only a planned clarification can follow two failures. The plan binds the
old readings, including any successful independent attribute question.
An attribute task cannot repair a cell answer and no new grants arise here.
"""

from __future__ import annotations

import sys

from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import attribute_chain, cell_clarification, focused, recheck, revisit, scope


def modules():
    return [
        sys.modules[__name__],
        attribute_chain,
        focused,
        recheck,
        revisit,
        scope,
        *cell_clarification.modules(),
    ]


def _clarification(key, cell, attribute):
    b = cell["binding"]
    plan = cell_clarification.verify_prior(key, b, cell["previous_attempt"])
    check(cell["call_id"] > b["through"], "Clarification in its own parent")
    prior_id = plan["prior_attribute_call_id"]
    if prior_id is None:
        check(
            plan["prior_attribute_sha256"] is None
            and all(a["call_id"] > cell["call_id"] for a in attribute_chain.attempts(attribute)),
            "Unplanned earlier attribute reading",
        )
    else:
        check(
            attribute is not None
            and prior_id == attribute["call_id"] < cell["call_id"]
            and sha(encode(attribute)) == plan["prior_attribute_sha256"]
            and attribute["binding"]["task"] == recheck.ATTRIBUTE_TASK
            and attribute["binding"]["membership"] == scope.MEMBERSHIP
            and address(attribute["binding"]) == key
            and all(
                attribute["binding"][k] == b[k] for k in ("selection", "raster", "proposal_sha256")
            )
            and attribute["status"] == "answered"
            and not attribute["errors"]
            and attribute["decisions"]
            and attribute["training_approved"] is False,
            "Missing or changed independent attribute answer",
        )
    return plan


def compatible_order(cell, attribute):
    """Later attributes as usual, earlier only for a roster-bound clarification."""
    if cell["binding"].get("attempt") != 3:
        return attribute["call_id"] > cell["call_id"]
    _clarification(address(cell["binding"]), cell, attribute)
    return cell["status"] == "answered" and not cell["errors"] and bool(cell["decisions"])


def attempts(key, latest, member, attribute, has_focus):
    """All calls, oldest first. Pair and attribute retries have separate rules."""
    rows = []
    while latest is not None:
        check(
            type(latest) is dict and "previous_attempt" in latest and len(rows) < 3,
            "Invalid cell history",
        )
        rows.append(latest)
        latest = latest["previous_attempt"]
    rows.reverse()
    for n, item in enumerate(rows, 1):
        b, prior = item["binding"], item["previous_attempt"]
        check(
            b.get("task") == recheck.TASK
            and address(b) == key
            and b["selection"] == PARENT
            and b["attempt"] == n
            and type(item["call_id"]) is int
            and item["call_id"] > 0
            and item["training_approved"] is False
            and isinstance(item["errors"], list)
            and bool(item["errors"]) == (item["decisions"] is None)
            and (
                item["status"] == "answered"
                or (
                    item["status"] in focused._FAILURES
                    and item["errors"] == ["api:" + item["status"]]
                )
            )
            and (
                prior is None
                or (
                    prior["call_id"] < item["call_id"]
                    and prior["errors"]
                    and (n == 3 or prior["status"] == "answered")
                )
            ),
            "Detached cell history or invalid repair",
        )
        cell_clarification.version(b)
        if n == 3:
            plan = _clarification(key, item, attribute)
            check(
                not has_focus
                and member["annotation_eligible"] is True
                and member["use"] == "bill"
                and member["annotation_lane"] == plan["annotation_lane"]
                and member["role"] == plan["role"]
                and not member["annotation_holds"],
                "Unapproved cell clarification scope",
            )
    return rows


def verify_calls(source, calls):
    """Audit all settled cell charges and retain earlier failures under their own IDs."""
    remaining = {i for i, b, *_ in calls if b.get("task") == recheck.TASK}
    for key, record in source.checks.items():
        check(
            key in source.proposals and key in source.members and key in source.pages,
            "Missing cell source",
        )
        history = attempts(
            key,
            record,
            source.members[key],
            source.attributes.get(key),
            key in source.focus,
        )
        for item in history:
            serial = item["call_id"]
            check(serial in remaining, "Unknown or duplicated cell call")
            call_id, binding, status, cost, data = calls[serial - 1]
            check(
                serial == call_id
                and item["binding"] == binding
                and binding["proposal_sha256"] == source.proposals[key]["proposal_sha256"]
                and binding["raster"] == source.pages[key]["native_ref"]["raster_sha256"]
                and status == item["status"]
                and type(item["cost_or_reservation_nano"]) is int
                and item["cost_or_reservation_nano"] == cost
                and item["response_sha256"] == sha(encode(data)),
                "Unbound cell review",
            )
            remaining.remove(serial)
        if len(history) == 3:
            # Matching a digest alone cannot establish that the registered answer
            # produced these decisions. Replay its validation against the same OCR.
            source.plan.guard(key)
            page = source.ev.corpus.page(key)
            spans = source.ev.history.spans(key, page)
            entry = calls[record["call_id"] - 1]
            latest = recheck.validate(page, source.proposals[key], entry, spans)
            check(
                encode(latest)
                == encode({k: v for k, v in record.items() if k != "previous_attempt"}),
                "Changed cell clarification outcome",
            )
    counts = source.meta["counts"]
    check(
        not remaining
        and len(source.checks) == counts["cell_reviews"]
        and sum(bool(r["decisions"]) for r in source.checks.values()) == counts["cell_decisions"],
        "Missing cell review",
    )
