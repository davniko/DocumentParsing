"""Private-data-free checks of attribute ledgers and optional snapshot tables."""

from collections import Counter
from copy import deepcopy

import pytest
from test_r38_distribution import limited_view

from document_ocr.atomic import ArtifactReadError
from scripts.r38_refine import distribution as audit
from scripts.r38_supervision import store

MEMBERSHIP = "a" * 64
KEY = ("source", 4)


def _sample(known=False, role="F"):
    binding = dict(sha256=KEY[0], page_index=KEY[1])
    group = dict(
        binding,
        training_approved=False,
        development_eligible=not known,
        disposition="boundary_review" if known else "development",
        use="bill",
        split="expansion" if known else "train",
        role=role,
        owner=list(KEY),
        split_group_id="s",
        isolation_group_id="i",
        family_group_id="f",
    )
    member = dict(
        group,
        annotation_lane="known_form" if known else "development",
        annotation_eligible=True,
        transfer_approved=False,
        limited_review_eligible=False,
        annotation_holds=[],
        shipment_boundaries=[],
        logical_index=0,
        pdf_id="bill",
        raster_only=False,
        raster_sha256="raster",
    )
    # Reuse the two-line synthetic geometry in the basic distribution suite.
    p, _ = limited_view()
    del p["scope_limits"]
    p.update(
        source_sha256=KEY[0],
        source_page_index=KEY[1],
        page_index=0,
        pdf_id="bill",
        split_binding=group,
        training_approved=False,
        use="bill",
        split=group["split"],
        role=group["role"],
        stratum="known_form" if known else "extension",
        raster_only=False,
        raster_sha256="raster",
        native_ref=dict(
            binding, pdf_id="bill", logical_index=0, raster_sha256="raster", record_sha256="n"
        ),
        attempts=[
            dict(call_id=1, binding=binding, cost_or_reservation_nano=1, training_approved=False)
        ],
        cargo_logical_records=[],
        unresolved_record_line_ids=[],
    )
    p["masks"].update(cargo_logical_records=[], regions=["unresolved"] + ["unused"] * 51)
    p["diagnostics"].update(
        mixed_split_count=0,
        exact_mixed_split_count=0,
        entered_cargo_count=0,
        recorded_cargo_count=0,
        unresolved_record_count=0,
    )
    p["proposal_sha256"] = store.sha(store.encode(p))
    b = dict(
        binding,
        task="attribute_review",
        proposal_sha256=p["proposal_sha256"],
        selection=store.PARENT,
        raster=p["raster_sha256"],
        membership=MEMBERSHIP,
        attempt=1,
        request_sha256="b" * 64,
    )
    first = dict(
        call_id=4,
        binding=b,
        training_approved=False,
        errors=["invalid"],
        status="answered",
        cost_or_reservation_nano=4,
        decisions=None,
        previous_attempt=None,
        response_sha256="c" * 64,
    )
    final = dict(
        first,
        call_id=5,
        binding=dict(b, attempt=2, request_sha256="d" * 64),
        errors=[],
        decisions={"uninterpreted": "must_remain_private"},
        cost_or_reservation_nano=5,
        previous_attempt=first,
        response_sha256="e" * 64,
    )
    return final, p, member


@pytest.mark.parametrize("known", [False, True])
def test_retry_charged_once_and_final_response_only(known):
    row, p, member = _sample(known)
    snapshot = deepcopy((row, p, member))
    calls = {}
    c = audit.attribute_counts(row, p, member, MEMBERSHIP, calls)
    assert c == dict(
        attribute_reviews=1,
        attribute_decisions=1,
        attribute_calls=2,
        attribute_cost_or_reservation_nano=9,
    )
    assert calls == {4: 4, 5: 5}
    assert (row, p, member) == snapshot
    with pytest.raises(ValueError, match="Duplicate"):
        audit.attribute_counts(row, p, member, MEMBERSHIP, calls)
    with pytest.raises(ValueError, match="detached"):
        audit.ledger({}, [row], KEY, Counter(), "page")


@pytest.mark.parametrize(
    "status", ["unconfirmed", "incomplete", "http_error", "wrong_model", "missing_reasoning"]
)
def test_failed_reread_has_cost_and_no_decision(status):
    row, p, member = _sample()
    failed = dict(row["previous_attempt"], status=status, errors=["api:" + status])
    c = audit.attribute_counts(failed, p, member, MEMBERSHIP, {})
    assert c["rejected"] == c["attribute_reviews"] == c["attribute_calls"] == 1
    assert c["attribute_decisions"] == 0 and c["attribute_cost_or_reservation_nano"] == 4


@pytest.mark.parametrize(
    "change",
    [
        {"annotation_lane": "sparse_review"},
        {"annotation_eligible": False},
        {"annotation_holds": ["hold"]},
        {"shipment_boundaries": ["blocked"]},
        {"raster_only": True},
        {"transfer_approved": True},
        {"limited_review_eligible": True},
        {"logical_index": 3},
        {"training_approved": True},
        {"split": "val"},
        {"use": "local"},
        {"owner": ["other", 3]},
        {"disposition": "boundary_review"},
    ],
)
def test_membership_authority_required(change):
    row, p, member = _sample()
    member.update(change)
    with pytest.raises(ValueError, match="Restricted"):
        audit.attribute_counts(row, p, member, MEMBERSHIP, {})


@pytest.mark.parametrize(
    "change",
    [
        {"stratum": "exposed"},
        {"stratum": "sparse_review"},
        {"stratum": "known_form"},
        {"regions": []},
        {"reader_errors": ["rejected"]},
        {"stage_status": "unrequested"},
        {"split": "val"},
        {"use": "fixed"},
        {"raster_only": True},
        {"training_approved": True},
    ],
)
def test_unapproved_or_unparsed_bill_never_counted(change):
    row, p, member = _sample()
    p.update(change)
    with pytest.raises(ValueError, match="Restricted"):
        audit.attribute_counts(row, p, member, MEMBERSHIP, {})


@pytest.mark.parametrize(
    "change",
    [
        {"binding.task": "cell_review"},
        {"binding.sha256": "other"},
        {"binding.selection": "changed"},
        {"binding.membership": "changed"},
        {"binding.proposal_sha256": "changed"},
        {"binding.raster": "other"},
        {"binding.attempt": 1},
        {"binding.request_sha256": "bad"},
        {"training_approved": True},
        {"call_id": 4},
        {"errors": ["unexpected"]},
        {"decisions": []},
        {"decisions": {}},
        {"decisions": None},
        {"response_sha256": "bad"},
        {"status": "pending"},
        {"previous_attempt.binding.attempt": True},
        {"previous_attempt.binding.membership": "bad"},
        {"previous_attempt.training_approved": True},
        {"previous_attempt.errors": []},
        {"previous_attempt.decisions": {"unexpected": True}},
        {"previous_attempt.call_id": 1},
        {"previous_attempt.previous_attempt": {}},
        {"previous_attempt.status": "unconfirmed"},
    ],
)
def test_all_attempts_are_bound_and_settled(change):
    row, p, member = _sample()
    for path, new in change.items():
        fields = path.split(".")
        target = row
        for field in fields[:-1]:
            target = target[field]
        target[fields[-1]] = new
    with pytest.raises(ValueError):
        audit.attribute_counts(row, p, member, MEMBERSHIP, {})


@pytest.mark.parametrize(
    "present,counts",
    [
        (True, {}),
        (False, dict(attribute_reviews=1, attribute_decisions=1)),
        (False, dict(attribute_decisions=0)),
        (True, dict(attribute_reviews=1)),
        (True, dict(attribute_reviews=1, attribute_decisions=2)),
        (True, dict(attribute_reviews=True, attribute_decisions=0)),
        (True, dict(attribute_reviews=2, attribute_decisions=1)),
    ],
)
def test_file_and_receipt_counts_must_match(tmp_path, present, counts):
    tables = {name[:-6]: [] for name in audit.FILES}
    if present:
        tables["attribute_reviews"] = [_sample()[0]]
    digest = store.publish(
        "build",
        tmp_path,
        tables,
        use="private_review_only",
        counts=counts,
        parents=dict(membership=MEMBERSHIP),
    )
    with pytest.raises(ValueError, match="attribute"):
        audit.release(tmp_path, digest)


def test_pinned_attribute_file_is_required_and_private(tmp_path):
    tables = {name[:-6]: [] for name in audit.FILES}
    tables["attribute_reviews"] = [_sample()[0]]
    digest = store.publish(
        "build",
        tmp_path,
        tables,
        use="private_review_only",
        counts=dict(attribute_reviews=1, attribute_decisions=1),
        parents=dict(membership=MEMBERSHIP),
    )
    _, rows, extra = audit.release(tmp_path, digest)
    assert rows["attribute_reviews"] == tables["attribute_reviews"] and not extra
    path = tmp_path / "attribute_reviews.jsonl"
    path.write_bytes(b"")
    with pytest.raises(ValueError, match="Changed input"):
        audit.release(tmp_path, digest)
    path.unlink()
    with pytest.raises(ArtifactReadError):
        audit.release(tmp_path, digest)


def _run(monkeypatch, known, *, changes=None, duplicate=False, role="F"):
    review, p, member = _sample(known, role)
    group = p["split_binding"]
    page = dict(
        group,
        stage_status=p["stage_status"],
        stratum=p["stratum"],
        native_ref=p["native_ref"],
        proposal_sha256=p["proposal_sha256"],
        wired_cells=0,
        deskew_applied=False,
        primitive_sha256="primitive",
    )
    order = dict(
        source_sha256=KEY[0],
        source_page_index=KEY[1],
        page_index=0,
        artwork="primary",
        role=role,
        native_record_sha256="n",
        stage_status=p["stage_status"],
        proposal_sha256=p["proposal_sha256"],
    )
    masks = dict.fromkeys(
        (
            "doc_type",
            "capture_profile",
            "carrier_tier",
            "transport",
            "negotiability",
            "gold_r35_target",
            "clerk_style_fingerprint",
        ),
        "unresolved",
    )
    doc = dict(
        group,
        source_sha256=KEY[0],
        pdf_id="bill",
        n_occurrences=1,
        n_primary=1,
        n_proposals=1,
        n_reader_failed=0,
        pages=[order],
        sequence_observed=True,
        capture_profile=None,
        doc_type=None,
        stage_status=p["stage_status"],
        masks=dict(masks, page_role_sequence=["unresolved"]),
    )
    src = dict(
        origin="historical", cohort="sample", direct_boundary_hits=[], isolation_boundaries=[]
    )
    inventory = dict(
        membership={KEY: member},
        native={KEY: p["native_ref"]},
        splits={KEY[0]: src},
        vectors={KEY: dict(primitive_sha256="primitive", source_kind="pdf")},
    )
    monkeypatch.setattr(
        store, "primary", lambda: [dict(group, raster_sha256="raster", nonblank_lines=2)]
    )
    monkeypatch.setattr(audit, "reference", lambda _, stage, *args: inventory[stage])
    monkeypatch.setattr(audit, "native_lines", lambda *args: {0: "Heading", 4: "Line"})
    first = review["previous_attempt"]
    cell = dict(
        first,
        call_id=2,
        binding=dict(first["binding"], task="cell_review"),
        cost_or_reservation_nano=2,
    )
    focus = dict(
        first,
        call_id=3,
        binding=dict(first["binding"], task="focus_review", through=2, job_sha256="job"),
        cost_or_reservation_nano=3,
        job_sha256="job",
        reuse_approved=False,
    )
    tables = dict(
        pages=[page],
        documents=[doc],
        proposals=iter([p]),
        pairs=[],
        queues=[dict(group, pdf_id="bill", logical_index=0, queue="review")],
        cell_reviews=[cell],
        focused_reviews=[focus],
        attribute_reviews=[review] * (2 if duplicate else 1),
    )
    counts = dict(
        pages=1,
        documents=1,
        occurrences=1,
        attempted=1,
        parsed=1,
        measured_lines=2,
        measured_regions=1,
        strict_spills=0,
        tolerance_spills=0,
        control_lines_checked=0,
        control_issues=0,
        pair_pages=0,
        pair_calls=0,
        pairs_parsed=0,
        cell_reviews=1,
        cell_decisions=0,
        focused_reviews=1,
        focused_decisions=0,
        attribute_reviews=1,
        attribute_decisions=1,
        calls=5,
        cost_or_reservation_nano=15,
    )
    if changes:
        counts.update(changes)
    return audit.analyze(dict(counts=counts, parents=dict(membership=MEMBERSHIP)), tables)


@pytest.mark.parametrize("known", [False, True])
def test_aggregate_overlap_and_ledger_without_decision_text(monkeypatch, known):
    rows, summary = _run(monkeypatch, known)
    c = summary["attribute_reviews"]
    assert c["attribute_calls"] == 2
    assert c["attribute_decisions"] == c["attribute_reviews"] == 1
    assert c["also_cell_reviewed"] == c["also_focused_reviewed"] == c["also_both_reviewed"] == 1
    assert (
        summary["primary"]["parsed"]
        == summary["cell_reviews"]["rejected"]
        == summary["focused_reviews"]["rejected"]
        == 1
    )
    public = list(rows["attribute_reviews"])
    assert b"must_remain_private" not in store.encode(public)
    assert next(q for q in public if not q["by"])["distinct"]["packets"] == 1
    assert any(q["by"] == {"sample": "known_form" if known else "other_reads"} for q in public)


@pytest.mark.parametrize(
    "change",
    [
        {"attribute_reviews": 2},
        {"attribute_decisions": 0},
        {"calls": 4},
        {"cost_or_reservation_nano": 14},
    ],
)
def test_attempt_and_decision_denominators_reconcile(monkeypatch, change):
    with pytest.raises(ValueError, match=r"counts disagree|ledger"):
        _run(monkeypatch, False, changes=change)


def test_duplicate_binding_refused(monkeypatch):
    with pytest.raises(ValueError, match="Duplicate"):
        _run(monkeypatch, True, duplicate=True)


@pytest.mark.parametrize("role", ["L", "R"])
def test_nonface_must_have_a_successful_prior_pair(monkeypatch, role):
    with pytest.raises(ValueError, match="unsettled pair"):
        _run(monkeypatch, True, role=role)
    review, p, member = _sample(True, role)
    p["sequence_check"] = dict(call_id=4)
    with pytest.raises(ValueError, match="Invalid attribute"):
        audit.attribute_counts(review, p, member, MEMBERSHIP, {})


def _clarified():
    last, p, m = _sample()
    last.update(errors=["header_citations"], decisions=None)
    third = dict(
        last,
        call_id=6,
        status="answered",
        errors=[],
        decisions={"validated": True},
        cost_or_reservation_nano=8,
        previous_attempt=last,
        binding=dict(
            last["binding"],
            attempt=3,
            clarification=audit.attribute_chain.VERSION,
            region_units="table_bands_v1",
            previous_sha256=store.sha(store.encode(last)),
            request_sha256="e" * 64,
        ),
    )
    return third, p, m


def test_three_attempt_histories_count_all_charges_and_one_review():
    latest, p, m = _clarified()
    calls = {}
    stats = audit.attribute_counts(latest, p, m, MEMBERSHIP, calls)
    assert stats["attribute_calls"] == 3 and stats["attribute_decisions"] == 1
    assert stats["attribute_reviews"] == stats["attribute_clarifications"] == 1
    assert calls == {4: 4, 5: 5, 6: 8} and stats["attribute_cost_or_reservation_nano"] == 17
    latest.update(status="http_error", errors=["api:http_error"], decisions=None)
    stats = audit.attribute_counts(latest, p, m, MEMBERSHIP, {})
    assert stats["attribute_decisions"] == 0 and stats["attribute_calls"] == 3


@pytest.mark.parametrize(
    "event", ["order", "third", "drift", "parsed", "api", "version", "duplicate", "extra"]
)
def test_third_receipt_does_not_override_a_settled_outcome(event):
    r, p, m = _clarified()
    prev = r["previous_attempt"]
    if event == "order":
        r["call_id"] = prev["call_id"]
    if event == "third":
        del r["binding"]["previous_sha256"]
    if event == "drift":
        prev["previous_attempt"]["response_sha256"] = "9" * 64
    if event == "parsed":
        prev.update(errors=[], decisions={"settled": True})
        r["binding"]["previous_sha256"] = store.sha(store.encode(prev))
    if event == "api":
        prev.update(status="incomplete", errors=["api:incomplete"])
        r["binding"]["previous_sha256"] = store.sha(store.encode(prev))
    if event == "version":
        r["binding"]["clarification"] = "unknown"
    if event == "duplicate":
        prev["binding"]["attempt"] = 1
    if event == "extra":
        r = dict(r, previous_attempt=r, call_id=7)
    with pytest.raises(ValueError):
        audit.attribute_counts(r, p, m, MEMBERSHIP, {})
