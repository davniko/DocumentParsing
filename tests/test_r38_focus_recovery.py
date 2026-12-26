"""Lossless subset checks for a failed focused retry. No transport."""

from copy import deepcopy

import pytest
from test_r38_focus import case as case
from test_r38_focus import piece
from test_r38_focus import response as response

from scripts.r38_refine import focus_recovery, focused
from scripts.r38_supervision import reader, store


def _args(case, response):
    page, p, proofs, job, _ = case
    prior = None
    for attempt, obj in enumerate(({}, response), 1):
        data = dict(
            model=reader.MODEL_ID,
            finish_reason="stop",
            reasoning_tokens=1,
            content=store.encode(obj).decode(),
        )
        b = focused.binding(job, p, 10, "extraction", store.encode(obj), attempt)
        entry = (10 + attempt, b, "answered", 1, data)
        prior = dict(**focused._validate(page, p, job, proofs, entry), previous_attempt=prior)
    return page, p, proofs, prior, entry, job


@pytest.mark.parametrize(
    "bad", ["wrong_case", "missing_punctuation", "blank", "extra", "incomplete"]
)
def test_failed_line_wholly_withheld(case, response, bad):
    line = response["lines"][2]
    if bad == "wrong_case":
        line["pieces"][0]["text"] = "header A |"
    if bad == "missing_punctuation":
        line["pieces"][0]["text"] = "Header A"
    if bad == "blank":
        line["pieces"][1]["text"] = None
    if bad == "extra":
        line["pieces"] = [piece("R03", "fixed", "Header A | Header B!")]
    if bad == "incomplete":
        line["pieces"][1]["text"] = "Header"
    args = _args(case, response)
    before = deepcopy(args)
    out = focus_recovery.reconcile(*args)
    assert args == before
    assert out["original_failed"] is True
    assert out["retained_line_ids"] == [0, 2]
    assert out["failed_line_ids"] == [3]
    assert out["retained_region_ids"] == ["R04", "R05"]
    assert out["retained_decisions"]["lines"][1]["spans"] == [
        dict(region_id="R02", kind="fixed", start=2, end=7, column="none"),
        dict(region_id="R02", kind="entry", start=8, end=11, column="none"),
    ]
    assert out["original_review_sha256"] == store.sha(store.encode(args[3]))
    assert out["original_job_sha256"] == args[-1]["job_sha256"]
    assert "Printed caption" not in repr(out) and "β" not in repr(out)
    assert out["training_approved"] is out["reuse_approved"] is out["loss_mask"] is False


def test_retain_unknowns_and_conflicts(case, response):
    response["lines"][2]["pieces"][0]["text"] = "wrong"
    response["lines"][1]["pieces"][1]["kind"] = "fixed"
    response["lines"][0]["pieces"] = [piece(None, "unresolved", column=None)]
    out = focus_recovery.reconcile(*_args(case, response))
    assert "positive_entry_conflict=2" in out["review_reasons"]
    assert "unknown_kind=0" in out["review_reasons"]
    assert "unknown_region=0" in out["review_reasons"]


@pytest.mark.parametrize(
    "reason", ["valid", "targets", "peer", "duplicate", "first", "owner", "empty"]
)
def test_no_cross_target_rescue(case, response, reason):
    if reason != "valid":
        response["lines"][2]["pieces"][1]["text"] = "wrong"
    if reason == "targets":
        response["lines"].pop(0)
    if reason == "peer":
        response["regions"][1]["peer"] = None
    if reason == "duplicate":
        response["lines"].append(response["lines"][0])
    if reason == "owner":
        response["lines"][0]["pieces"][0]["region_id"] = "R06"
    if reason == "empty":
        response["regions"][0]["evidence"] = " "
    args = _args(case, response)
    if reason == "first":
        args[3]["previous_attempt"] = None
    assert focus_recovery.reconcile(*args) is None


@pytest.mark.parametrize(
    "field", ["response", "digest", "prior", "job", "binding", "cost", "proof"]
)
def test_detached_inputs(case, response, field):
    response["lines"][2]["pieces"][0]["text"] = "wrong"
    _, _, proofs, review, entry, job = args = _args(case, response)
    if field == "response":
        entry[-1]["content"] = "{}"
    if field == "digest":
        review["response_sha256"] = "wrong"
    if field == "prior":
        review["previous_attempt"]["binding"]["job_sha256"] = "wrong"
    if field == "job":
        job["line_ids"].pop()
    if field == "binding":
        entry[1]["job_sha256"] = "wrong"
    if field == "cost":
        review["cost_or_reservation_nano"] = 0
    if field == "proof":
        proofs[0]["text"] = "incorrect"
    with pytest.raises(ValueError):
        focus_recovery.reconcile(*args)
