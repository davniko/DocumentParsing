"""Earlier refusals are local negative evidence even when a retry succeeds."""

from types import SimpleNamespace

import pytest

from scripts.r38_refine import evidence, observations
from scripts.r38_supervision.store import encode, sha


def _review(serial, previous=None, *, errors=(), status="answered"):
    return dict(
        binding=dict(attempt=serial),
        call_id=serial,
        status=status,
        errors=list(errors),
        decisions=None if errors else {"valid": True},
        previous_attempt=previous,
    )


def test_ledger_selects_only_prior_answers_of_usable_retries():
    calls = [(n, {}, "answered", 1, {"response": n}) for n in range(1, 4)]
    first = _review(1, errors=["failure"])
    candidate = _review(2, first, errors=["ambiguous_or_nonentry_ref=9"])
    assert evidence._rejected_cells({"k": first}, calls) == {}
    assert evidence._rejected_cells({"k": _review(2, first)}, calls) == {"k": {1: calls[0][4]}}
    assert evidence._rejected_cells({"k": candidate}, calls) == {"k": {1: calls[0][4]}}
    assert evidence._rejected_cells({"k": _review(3, candidate)}, calls) == {
        "k": {1: calls[0][4], 2: calls[1][4]}
    }
    failed = _review(2, first, errors=["api:timeout"], status="timeout")
    assert evidence._rejected_cells({"k": failed}, calls) == {}
    assert evidence._rejected_cells({"k": _review(3, failed)}, calls) == {"k": {1: calls[0][4]}}


@pytest.mark.parametrize("kind", ["direct", "reconciled", "planned"])
@pytest.mark.parametrize(
    "mutation",
    ["ok", "missing", "extra", "response", "call", "review", "plan", "original", "positive"],
)
def test_observation_rebinds_original_and_effective_retry(kind, mutation):
    prior = dict(_review(1, errors=["failure"]), response_sha256="one")
    current = _review(2, prior)
    if kind == "planned":
        prior = _review(2, prior, errors=["api:timeout"], status="timeout")
        current = _review(3, prior)
        current["binding"]["plan_sha256"] = "bound"
    if kind == "reconciled":
        current = _review(2, prior, errors=["ambiguous_or_nonentry_ref=9"])
    s = SimpleNamespace(
        checks={"k": current},
        rejected_cells={"k": {1: {}}},
        rejections={"k": ()} if kind == "reconciled" else {},
    )
    original = sha(encode(current))
    effective = original
    receipt = None
    if kind == "reconciled":
        m = dict(comparison_derivation=None)
        observations._bind_prior(s, "k", m, {})
        effective = "derived"
        receipt = dict(original_review_sha256=original, training_approved=False)
    m = dict(
        comparison_derivation=receipt,
        semantic=dict(refs=dict(call_id=current["call_id"], review_sha256=effective)),
    )
    h = dict(
        attempts=[dict(call_id=1, response_sha256="one")],
        proposal_sha256="proposal",
        review_sha256=effective,
        plan_sha256="bound" if kind == "planned" else None,
        training_approved=False,
    )
    if kind != "planned":
        h["original_review_sha256"] = original
    row = dict(cell_history=h, proposal_sha256="proposal")
    if mutation == "ok":
        observations._bind_prior(s, "k", m, row)
        return
    if mutation == "missing":
        del row["cell_history"]
    elif mutation == "extra":
        h["attempts"] *= 2
    elif mutation == "response":
        h["attempts"][0]["response_sha256"] = "other"
    elif mutation == "call":
        m["semantic"]["refs"]["call_id"] += 1
    elif mutation == "review":
        h["review_sha256"] = "other"
    elif mutation == "plan":
        h["plan_sha256"] = "other"
    elif mutation == "original":
        current["call_id"] += 1
        m["semantic"]["refs"]["call_id"] += 1
    elif mutation == "positive":
        h["training_approved"] = True
    with pytest.raises(ValueError, match="Detached cell clarification evidence"):
        observations._bind_prior(s, "k", m, row)
