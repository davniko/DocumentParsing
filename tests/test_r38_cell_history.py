"""A failed primary comparison, its repair and a final planned cell reading."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
from test_r38_recheck import A, synthetic

from scripts.r38_refine import (
    abstention,
    audit,
    distribution,
    header_bands,
    ml_cargo_boxes,
    occurrence,
    recheck,
    review,
    scope,
)
from scripts.r38_refine import (
    cell_clarification as cc,
)
from scripts.r38_refine import (
    cell_history as history,
)
from scripts.r38_supervision.store import PARENT, check, encode, sha


@pytest.fixture
def case(monkeypatch):
    page, p, obj = synthetic(A)
    p.update(
        attempts=[
            dict(
                binding=dict(
                    sha256=A[0],
                    page_index=A[1],
                    selection=PARENT,
                    raster=page["raster_sha256"],
                    attempt=1,
                ),
                call_id=1,
                status="answered",
                training_approved=False,
            )
        ],
        stratum="extension",
    )
    del p["proposal_sha256"]
    p["proposal_sha256"] = sha(encode(p))
    calls = [(i, {}, "answered", 0, None) for i in range(1, cc.authority.THROUGH + 2)]

    def receipt(i, b, content, previous):
        data = dict(
            model=recheck.reader.MODEL_ID,
            finish_reason="stop",
            reasoning_tokens=30,
            content=encode(content).decode(),
        )
        entry = calls[i - 1] = (i, b, "answered", i, data)
        return dict(**recheck.validate(page, p, entry, []), previous_attempt=previous)

    first = receipt(2, recheck.binding(page, p, b"first", 1), {}, None)
    prior = receipt(4, recheck.binding(page, p, b"repair", 2), {}, first)
    pin = "5" * 64
    member = dict(
        annotation_lane="development",
        role="F",
        use="bill",
        annotation_eligible=True,
        limited_review_eligible=False,
        annotation_holds=[],
        raster_sha256=page["raster_sha256"],
    )
    plan = dict(
        sha256=A[0],
        page_index=A[1],
        role="F",
        annotation_lane="development",
        prior_call_ids=[2, 4],
        prior_request_sha256=[
            first["binding"]["request_sha256"],
            prior["binding"]["request_sha256"],
        ],
        prior_review_sha256=sha(encode(prior)),
        proposal_sha256=p["proposal_sha256"],
        raster_sha256=page["raster_sha256"],
        training_approved=False,
        prior_attribute_call_id=None,
        prior_attribute_sha256=None,
    )

    def question(digest, key):
        check(digest == pin and key == A, "Unknown planned cell")
        return plan

    monkeypatch.setattr(cc.authority, "verify", question)
    cell = receipt(len(calls), cc.binding(page, p, b"blind", prior, pin), obj, prior)
    assert cell["decisions"] and not cell["errors"] and prior["errors"] and first["errors"]
    attr = dict(
        binding=dict(
            sha256=A[0],
            page_index=A[1],
            task=recheck.ATTRIBUTE_TASK,
            selection=PARENT,
            raster=page["raster_sha256"],
            proposal_sha256=p["proposal_sha256"],
            membership=scope.MEMBERSHIP,
            attempt=1,
        ),
        call_id=3,
        errors=[],
        status="answered",
        decisions={"regions": [{}]},
        previous_attempt=None,
        training_approved=False,
    )
    row = dict(proposal_sha256=p["proposal_sha256"], review_call_id=len(calls))
    src = NS(
        meta=dict(counts=dict(cell_reviews=1, cell_decisions=1)),
        checks={A: cell},
        attributes={},
        focus={},
        members={A: member},
        pages={A: dict(native_ref=member)},
        proposals={A: p},
        pairs={},
        ev=NS(corpus=NS(page=lambda key: page), history=NS(spans=lambda k, pg: [])),
        plan=NS(guard=lambda k: check(k == A, "Wrong page")),
    )
    return NS(
        cell=cell,
        prior=prior,
        first=first,
        attr=attr,
        plan=plan,
        calls=calls,
        src=src,
        member=member,
        row=row,
        p=p,
    )


def _attach(case):
    case.plan.update(prior_attribute_call_id=3, prior_attribute_sha256=sha(encode(case.attr)))
    case.src.attributes[A] = case.attr
    case.row.update(attribute_call_id=3)


@pytest.mark.parametrize("with_attribute", [True, False])
def test_three_billed_attempts_one_final_decision(case, with_attribute):
    if with_attribute:
        _attach(case)
        assert history.compatible_order(case.cell, case.attr)
    before = deepcopy(case.cell)
    history.verify_calls(case.src, case.calls)
    links = occurrence._readings(case.src, A, case.member, case.row, True, {})
    assert links["review_call_ids"] == [2, 4, len(case.calls)]
    assert links["attribute_call_ids"] == ([3] if with_attribute else [])
    billing = {}
    counts = distribution.review_history(case.cell, case.p, billing, "cell")
    assert counts["cell_calls"] == 3 and sorted(billing) == links["review_call_ids"]
    assert counts["cell_cost_or_reservation_nano"] == sum(billing.values())
    review.trace_calls([case.calls[i - 1] for i in billing], {}, [], [case.cell])
    assert before == case.cell


@pytest.mark.parametrize(
    "mutation",
    [
        lambda c: c.cell.update(previous_attempt=c.first),
        lambda c: c.cell.update(previous_attempt=None),
        lambda c: c.first.update(previous_attempt=deepcopy(c.first)),
        lambda c: c.cell.update(call_id=cc.authority.THROUGH),
        lambda c: c.cell["binding"].update(plan_sha256="b" * 64),
        lambda c: c.cell["binding"].update(region_units="changed"),
        lambda c: c.first["binding"].update(previous_sha256="a" * 64),
        lambda c: c.first["binding"].update(attempt=True),
        lambda c: c.cell.update(training_approved=True),
        lambda c: c.first.update(decisions={}, errors=[]),
        lambda c: c.prior.update(derivation={"copied": True}),
        lambda c: c.prior.update(status="pending"),
        lambda c: c.member.update(annotation_holds=["boundary"]),
        lambda c: c.member.update(use="local"),
        lambda c: c.member.update(annotation_lane="known_form"),
        lambda c: c.member.update(role="L"),
        lambda c: c.src.focus.update({A: {"legacy": True}}),
        lambda c: c.src.attributes.clear(),
        lambda c: c.attr.update(decisions={"regions": ["changed"]}),
        lambda c: c.attr.update(call_id=5),
        lambda c: c.attr["binding"].update(proposal_sha256="x" * 64),
        lambda c: c.cell.update(decisions={"fake": True}),
        lambda c: c.cell.update(review_reasons=["invented"]),
        lambda c: c.cell.update(response_sha256="0" * 64),
        lambda c: c.cell.update(cost_or_reservation_nano=8),
        lambda c: c.calls[-1][-1].update(content="{}"),
        lambda c: c.calls.append((len(c.calls) + 1, c.cell["binding"], "answered", 1, {})),
        lambda c: c.src.meta["counts"].update(cell_decisions=0),
    ],
)
def test_changed_lineage_contradiction_or_approval_is_rejected(case, mutation):
    _attach(case)
    mutation(case)
    with pytest.raises(ValueError):
        history.verify_calls(case.src, case.calls)


def test_later_attributes_allowed_but_unplanned_reverse_order_rejected(case):
    assert not history.compatible_order(case.prior, case.attr)
    with pytest.raises(ValueError, match="Unplanned earlier"):
        history.compatible_order(case.cell, case.attr)
    case.attr["call_id"] = len(case.calls) + 1
    assert history.compatible_order(case.cell, case.attr)
    case.attr.update(
        previous_attempt=dict(case.attr, call_id=3, errors=["rejected"], decisions=None)
    )
    case.attr["binding"] = dict(case.attr["binding"], attempt=2)
    with pytest.raises(ValueError, match="Unplanned earlier"):
        history.compatible_order(case.cell, case.attr)


def test_failed_clarification_never_becomes_a_derived_cell(case):
    _attach(case)
    case.cell.update(decisions=None, errors=["ambiguous_or_nonentry_ref=9"])
    assert not history.compatible_order(case.cell, case.attr)
    assert not abstention.candidate(case.cell)


def test_history_modules_bound_by_all_consumers():
    for source in (review, audit, header_bands, ml_cargo_boxes):
        assert set(history.modules()) <= set(source.modules())
