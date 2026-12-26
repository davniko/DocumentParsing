"""Private, read-only isolation of intact targets in a failed focused retry.

A line transcription error does not invalidate another line's entry in the wire
array. Region references point only to other requested regions. Require a complete
and valid region graph and native target set before isolating entire invalid lines.
Never repair characters, splice attempts, change owners or invent abstentions.
The paid answer stays failed. This sidecar is not a request, replay or approval.
"""

from __future__ import annotations

from scripts.r38_supervision.store import PARENT, address, check, encode, sha

from . import focus, focused

# Only this closed set fails inside focus._line at one specific native ID.
_LOCAL = frozenset({"partial_whole_line", "empty_piece", "invalid_piece", "incomplete_split"})


def candidate(review):
    """Only final answered retries with exclusively local transcription failures."""
    return (
        review["status"] == "answered"
        and review["previous_attempt"] is not None
        and bool(review["errors"])
        and all(error.partition("=")[0] in _LOCAL for error in review["errors"])
    )


def reconcile(page, proposal, proofs, review, entry, job):
    """Return separate evidence for untouched answers or None if ineligible.

    Use the original focused.replay result, its final ledger entry, and the original
    dispatch job. The caller must have verified the transport and ledger lineage.
    Review prose is omitted. Retained line spans and section claims are indexed
    by their original native IDs. All removed IDs remain explicitly failed.
    """
    if not candidate(review):
        return None
    prior = review["previous_attempt"]
    serial, binding, _, _, data = entry
    check(
        address(binding) == address(job)
        and binding["task"] == focused.TASK
        and binding["selection"] == PARENT
        and binding["attempt"] == 2
        and prior["binding"]["attempt"] == 1
        and prior["previous_attempt"] is None
        and prior["status"] == "answered"
        and prior["errors"]
        and prior["decisions"] is None
        and prior["training_approved"] is prior["reuse_approved"] is False
        and binding["through"] < prior["call_id"] < serial
        and all(
            binding[k] == prior["binding"][k]
            for k in binding
            if k not in ("attempt", "request_sha256")
        )
        and all(
            binding[k] == job[k]
            for k in ("job_sha256", "proposal_sha256", "review_sha256", "raster")
        )
        and focused._validate(page, proposal, job, proofs, entry)
        == {k: v for k, v in review.items() if k != "previous_attempt"},
        "Detached focus recovery",
    )
    errors = []
    raw = focus._read(data["content"], errors)
    check(raw and not errors, "Changed focused wire data")
    omitted = {int(reason.partition("=")[2]) for reason in review["errors"]}
    check(omitted <= set(job["line_ids"]), "Foreign transcription error")
    keep = [i for i in job["line_ids"] if i not in omitted]
    if not keep and not job["region_ids"]:
        return None

    # Private validation view only. Keep the same pixels, visible boxes, signals
    # and region targets. A reduced line set is never bound to the paid request.
    view = {k: v for k, v in job.items() if k != "job_sha256"}
    view["line_ids"] = keep
    view["job_sha256"] = sha(encode(view))
    raw["lines"] = [r for r in raw["lines"] if r["native_idx"] not in omitted]
    reduced = focus.validate(page, proposal, view, encode(raw).decode(), verified_spans=proofs)
    check(not reduced["errors"] and reduced["decisions"], "Residual focused subset failure")
    decisions = {
        group: [{k: v for k, v in item.items() if k != "evidence"} for item in items]
        for group, items in reduced["decisions"].items()
    }
    return dict(
        scope="intact_targets_from_failed_retry",
        sha256=job["sha256"],
        page_index=job["page_index"],
        arm=job["arm"],
        proposal_sha256=job["proposal_sha256"],
        original_job_sha256=job["job_sha256"],
        original_review_sha256=sha(encode(review)),
        original_response_sha256=review["response_sha256"],
        call_id=serial,
        original_errors=review["errors"],
        failed_line_ids=sorted(omitted),
        retained_line_ids=keep,
        retained_region_ids=job["region_ids"],
        retained_decisions=decisions,
        review_reasons=reduced["review_reasons"],
        original_failed=True,
        training_approved=False,
        reuse_approved=False,
        loss_mask=False,
    )
