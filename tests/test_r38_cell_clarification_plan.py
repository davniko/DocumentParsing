"""Receipt, rights, provenance and no-positive controls for the blind roster."""

import json
from types import SimpleNamespace as NS

import pytest

from scripts.r38_refine import cell_clarification_plan as plan
from scripts.r38_supervision.store import PARENT, address, encode, sha


def _attempt(item, call_id, previous=None):
    binding = dict(
        sha256=item["sha256"],
        page_index=item["page_index"],
        proposal_sha256=item["proposal_sha256"],
        selection=PARENT,
        task="cell_review",
        request_sha256=sha(encode(call_id)),
        raster=item["raster_sha256"],
        attempt=1 if previous is None else 2,
    )
    return dict(
        binding=binding,
        call_id=call_id,
        status="answered",
        decisions=None,
        errors=["missing_native=[8]"],
        training_approved=False,
        response_sha256=sha(encode(binding)),
        cost_or_reservation_nano=1,
        previous_attempt=previous,
    )


@pytest.fixture
def case():
    common = dict(
        sha256="a" * 64,
        page_index=0,
        role="F",
        use="bill",
        logical_index=0,
        split="train",
        split_group_id="s",
        isolation_group_id="i",
        training_approved=False,
        annotation_lane="development",
        pdf_id="p",
        proposal_sha256="b" * 64,
    )
    stored = dict(**common, owner=list(address(common)), raster_sha256="c" * 64)
    member = dict(
        **stored,
        annotation_eligible=True,
        development_eligible=True,
        disposition="development",
        limited_review_eligible=False,
        transfer_approved=False,
        raster_only=False,
        annotation_holds=[],
        shipment_boundaries=[],
    )
    native = dict(**common, record_sha256="d" * 64, raster_sha256=stored["raster_sha256"])
    page = dict(
        **stored,
        native_ref=native,
        stage_status="needs_review",
        development_eligible=True,
        disposition="development",
        stratum="comparison",
    )
    prior = _attempt(stored, 7, _attempt(stored, 3))
    occ = dict(
        **stored,
        attribute_call_ids=[],
        attribute_status="unrequested",
        focus_call_ids=[],
        review_call_ids=[3, 7],
        artwork="primary",
        source_decision="bill_measured",
        stage_status="needs_review",
        route="review",
        target_present=False,
    )
    holds = ["failed_cell_adjudication", "substantial_overlap_pairs"]
    measurement = dict(
        **common,
        comparison_derivation=None,
        targeted=None,
        semantic=dict(
            refs=dict(review_sha256=sha(encode(prior)), call_id=7),
            page_role=dict(second=None),
            regions=[dict(second=None)],
        ),
    )
    trace = dict(**common, remaining=holds)

    def ref(name, data):
        return dict(file=name, offset=0, length=len(encode(data)), sha256=sha(encode(data)))

    mref = ref("measurements/0000.jsonl", measurement)
    audit = dict(**common, measurement=mref, decision="bill_measured", annotation_holds=[])
    row = dict(
        **common,
        native_record_sha256=native["record_sha256"],
        raster_sha256=stored["raster_sha256"],
        route="review",
        target=None,
        source_decision="bill_measured",
        annotation_holds=[],
        transfer_approved=False,
        review_call_id=7,
        attribute_call_id=None,
        measurement=mref,
        stage2_screen=holds,
        blocks=holds,
        first_screen=dict(usable_second=False, has_crop=False, after=holds),
    )
    item = dict(
        **common,
        owner=None,
        parent_route="review",
        target=None,
        scope="held",
        remaining=holds,
        trace=ref("proofs/0000.jsonl", trace),
        parent_row_sha256=sha(encode(row)),
    )
    return NS(
        item=item,
        row=row,
        member=member,
        page=page,
        occ=occ,
        audit=audit,
        measurement=measurement,
        trace=trace,
        prior=prior,
    )


def _fixture(monkeypatch, root, x):
    """Build a synthetic immutable chain including real range reads."""

    def stage(name, rows, parents, **kwargs):
        path = root / name
        path.mkdir()
        files = {}
        for file, records in rows.items():
            raw = b"".join(map(encode, records))
            target = path / file
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(raw)
            files[file] = sha(raw)
        raw = encode(
            dict(
                files=files,
                parents=parents,
                selection_sha256=PARENT,
                training_approved=False,
                code={"retired_producer.py": "8" * 64},
                **kwargs,
            )
        )
        (path / "summary.json").write_bytes(raw)
        return sha(raw)

    monkeypatch.setattr(plan, "ROOT", root)
    member = stage("membership", {"pages.jsonl": [x.member]}, {})
    monkeypatch.setattr(plan.scope, "MEMBERSHIP", member)
    ex = stage(
        "extraction-12803",
        {
            "pages.jsonl": [x.page],
            "attribute_reviews.jsonl": [],
            "focused_reviews.jsonl": [],
            "cell_reviews.jsonl": [x.prior],
        },
        {"membership": member},
        counts=dict(calls=12803),
        use="private_review_only",
    )
    monkeypatch.setattr(plan, "EXTRACTION", ex)
    audit = stage(
        "audit-12803",
        {"pages.jsonl": [x.audit], "measurements/0000.jsonl": [x.measurement]},
        {"membership": member, "extraction-12803": ex},
    )
    db = stage(
        "dataset-12803",
        {"manifest.jsonl": [x.row]},
        {"audit-12803": audit, "extraction-12803": ex},
        through=12803,
        final=True,
    )
    common = dict(final=True, transfer_certified=False, unrestricted_training=False)
    cert = stage(
        "certificate-12803",
        {"occurrences.jsonl": [x.occ]},
        {"dataset-12803": db},
        counts=dict(primaries=1, calls=dict(cell_review=12803)),
        use="scope_integrity_and_coverage_only",
        **common,
    )
    common.update(through=12803, protocol="r38_conditional_cell_observations_v1")
    parents = {"certificate-12803": cert, "dataset-12803": db}
    local = stage(
        "local-release-12803",
        {"index.jsonl": [x.item], "proofs/0000.jsonl": [x.trace]},
        parents,
        **common,
    )
    top = stage(
        "local-certificate-12803",
        {},
        {**parents, "local-release-12803": local},
        counts=dict(primary=1),
        use="local_scope_integrity_only",
        field_supervision_approved=False,
        **common,
    )
    monkeypatch.setattr(plan, "CERTIFICATE", top)
    expected = plan._history(x.row, x.occ, x.prior, None)
    monkeypatch.setattr(plan, "_ROSTER", sha(encode(expected)))
    return expected


def test_sealed_plan_current_issuance_historical_replay(tmp_path, monkeypatch, case):
    entry = _fixture(monkeypatch, tmp_path, case)
    k = address(entry)
    assert entry["prior_request_sha256"] == [sha(encode(i)) for i in [3, 7]]
    assert entry["prior_review_sha256"] == sha(encode(case.prior))
    assert entry["prior_attribute_sha256"] is entry["prior_attribute_call_id"] is None
    pin = plan.run("build")
    assert pin == plan.run("verify")
    assert plan.authorized(pin) == {k: entry}
    assert plan.verify(pin, k) == entry
    with pytest.raises(ValueError):
        plan.verify(pin, (k[0], False))
    with pytest.raises(ValueError):
        plan.verify(pin, (k[0], 1))
    with pytest.raises(ValueError):
        plan.authorized("0" * 64)

    monkeypatch.setattr(plan, "code", lambda *_: {"updated.py": "f" * 64})
    with pytest.raises(ValueError):
        plan.run("verify")
    assert plan.verify(pin, k) == entry and plan.authorized(pin) == {k: entry}


@pytest.mark.parametrize(
    "file",
    [
        "local-certificate-12803/summary.json",
        "certificate-12803/occurrences.jsonl",
        "local-release-12803/index.jsonl",
        "dataset-12803/manifest.jsonl",
        "membership/pages.jsonl",
        "extraction-12803/summary.json",
        "extraction-12803/cell_reviews.jsonl",
        "extraction-12803/attribute_reviews.jsonl",
        "extraction-12803/focused_reviews.jsonl",
        "audit-12803/measurements/0000.jsonl",
        "local-release-12803/proofs/0000.jsonl",
    ],
)
def test_changed_source_refuses_full_authorization(tmp_path, monkeypatch, case, file):
    _fixture(monkeypatch, tmp_path, case)
    pin = plan.run("build")
    (tmp_path / file).write_bytes(b"{}\n")
    with pytest.raises(ValueError):
        plan.authorized(pin)


@pytest.mark.parametrize("attack", ["add", "approval", "replace"])
def test_caller_supplied_receipt_cannot_extend_roster(tmp_path, monkeypatch, case, attack):
    entry = _fixture(monkeypatch, tmp_path, case)
    plan.run("build")
    root = tmp_path / plan._NAME
    path = root / "summary.json"
    summary = json.loads(path.read_bytes())
    if attack == "approval":
        summary["training_approved"] = True
    else:
        replacement = dict(entry, prior_call_ids=[1, 7])
        raw = (encode(entry) if attack == "add" else b"") + encode(replacement)
        (root / "plan.jsonl").write_bytes(raw)
        summary["files"]["plan.jsonl"] = sha(raw)
    path.write_bytes(encode(summary))
    with pytest.raises(ValueError):
        plan.verify(sha(path.read_bytes()), address(entry))


@pytest.mark.parametrize(
    "part,name,value",
    [
        ("member", "annotation_holds", ["withheld"]),
        ("member", "annotation_eligible", False),
        ("member", "shipment_boundaries", ["different_bill"]),
        ("member", "development_eligible", False),
        ("member", "limited_review_eligible", True),
        ("member", "raster_only", True),
        ("page", "stratum", "exposed"),
        ("page", "training_approved", True),
        ("page", "split", "val"),
        ("page", "proposal_sha256", "x" * 64),
        ("page", "role", "R"),
        ("occ", "artwork", "repeat"),
        ("occ", "stage_status", "reader_failed"),
        ("audit", "decision", "restricted"),
        ("item", "annotation_lane", "sparse_review"),
        ("row", "transfer_approved", True),
        ("row", "raster_sha256", "x" * 64),
    ],
)
def test_source_and_rights(case, part, name, value):
    def validate():
        plan._rights(case.row, case.item, case.member, case.page, case.occ, case.audit)

    validate()
    getattr(case, part)[name] = value
    with pytest.raises(ValueError):
        validate()


@pytest.mark.parametrize(
    "problem",
    [
        "crop",
        "second",
        "derivation",
        "targeted",
        "role",
        "resolved",
        "review",
        "digest",
        "local",
        "owner",
        "issued",
        "trace",
        "focus",
        "primary",
    ],
)
def test_no_local_positive_or_effective_second_review(case, problem):
    x = case

    def validate():
        plan._held(x.row, x.item, x.occ, x.trace, x.measurement, x.prior)

    validate()
    sem = x.measurement["semantic"]
    if problem == "crop":
        x.row["first_screen"]["has_crop"] = True
    if problem == "second":
        sem["regions"][0]["second"] = {}
    if problem == "derivation":
        x.measurement["comparison_derivation"] = {"reason": "reconciled"}
    if problem == "targeted":
        x.measurement["targeted"] = {}
    if problem == "role":
        sem["page_role"]["second"] = "cover_bl"
    if problem == "resolved":
        x.row["first_screen"]["usable_second"] = True
    if problem == "review":
        sem["refs"]["call_id"] = 8
    if problem == "digest":
        sem["refs"]["review_sha256"] = "f" * 64
    if problem == "local":
        x.item["target"] = {}
    if problem == "owner":
        x.item["owner"] = "other"
    if problem == "issued":
        x.item["scope"] = "local"
    if problem == "trace":
        x.trace["remaining"] = []
    if problem == "focus":
        x.occ["focus_call_ids"] = [5]
    if problem == "primary":
        x.occ["target_present"] = True
    x.item["parent_row_sha256"] = sha(encode(x.row))
    with pytest.raises(ValueError):
        validate()


@pytest.mark.parametrize(
    "problem",
    [
        "prior_positive",
        "current_positive",
        "effective",
        "not_two",
        "not_complete",
        "after_cutoff",
        "wrong_address",
        "changed_attempt",
        "different_request",
        "outcome",
        "unauthorized_failure",
        "api_as_structural",
        "costly_unknown",
        "wrong_task",
    ],
)
def test_review_failure_is_real_and_bounded(case, problem):
    x = case.prior
    first = x["previous_attempt"]
    if problem == "prior_positive":
        first.update(decisions={"accepted": True})
    if problem == "current_positive":
        x.update(errors=[])
    if problem == "effective":
        x.update(derivation={"reason": "reconciled"})
    if problem == "not_two":
        first["previous_attempt"] = {}
    if problem == "not_complete":
        x["previous_attempt"] = None
    if problem == "after_cutoff":
        x["call_id"] = 12804
        case.occ["review_call_ids"] = [3, 12804]
    if problem == "wrong_address":
        x["binding"]["page_index"] = 2
    if problem == "changed_attempt":
        x["binding"]["attempt"] = 3
    if problem == "different_request":
        first["binding"]["raster"] = "d" * 64
    if problem == "outcome":
        x.update(status="incomplete", errors=["api:unconfirmed"])
    if problem == "unauthorized_failure":
        first.update(status="incomplete", errors=["api:incomplete"])
    if problem == "api_as_structural":
        x.update(errors=["api:incomplete"])
    if problem == "costly_unknown":
        x.update(status="failed", errors=["api:failed"])
    if problem == "wrong_task":
        x["binding"]["task"] = "attribute_review"
    with pytest.raises(ValueError):
        plan._history(case.row, case.occ, x, None)


def test_confirmed_incomplete_and_duplicate_address(case):
    case.prior.update(status="incomplete", errors=["api:incomplete"])
    grant = plan._history(case.row, case.occ, case.prior, None)
    assert grant["prior_status"] == "incomplete"
    with pytest.raises(ValueError, match="Repeated"):
        plan._select([case.prior, case.prior], {address(case.row)}, bound=True)


@pytest.fixture
def stopped(tmp_path, monkeypatch, case):
    """Bind the simulated stopped repair to real incident settlement arithmetic."""
    source = plan.interruption
    monkeypatch.setattr(plan, "ROOT", tmp_path)
    root = tmp_path / "interruption-05437"
    root.mkdir()
    prior = case.prior
    b = prior["binding"]
    incident = dict(
        selection=PARENT,
        usage="interrupted_workers",
        failed=dict(cell_repair={"7": sha(encode(b))}),
        first="2026-12-23T01:00:00",
        last="2026-12-23T01:01:00",
        confirmed_nano=1,
        old_unconfirmed_nano=0,
        spend_or_reserved_nano=source.transport.RESERVE + 1,
    )
    raw = encode(incident)
    (root / "incident.json").write_bytes(raw)
    monkeypatch.setattr(source, "STOP_RECEIPT", sha(raw))
    readings = [
        dict(
            timestamp_utc=f"2026-12-23T01:{minute}:00+00:00",
            zero_byok=True,
            period="current_utc_day",
            source="https://openrouter.ai/api/v1/key",
            field="usage_daily",
            usage_nano=2,
        )
        for minute in ("13", "14")
    ]
    bill = dict(incident_sha256=source.STOP_RECEIPT, observations=readings)
    raw = encode(bill)
    (root / "billing.json").write_bytes(raw)
    monkeypatch.setattr(source, "BILLING_RECEIPT", sha(raw))
    cost, data = source.stopped_entry(7, b, incident, bill)
    prior.update(
        status="unconfirmed",
        errors=["api:unconfirmed"],
        cost_or_reservation_nano=cost,
        response_sha256=sha(encode(data)),
    )
    return root


@pytest.mark.parametrize("fault", ["cost", "digest", "incident", "budget", "binding"])
def test_worker_stopped_requires_signed_proof(case, stopped, fault):
    h = plan._history(case.row, case.occ, case.prior, None)
    assert h["prior_status"] == "unconfirmed"
    if fault == "cost":
        case.prior["cost_or_reservation_nano"] += 1
    if fault == "digest":
        case.prior["response_sha256"] = "f" * 64
    if fault == "incident":
        (stopped / "incident.json").write_bytes(b"{}")
    if fault == "budget":
        (stopped / "billing.json").write_bytes(b"{}")
    if fault == "binding":
        case.prior["binding"]["request_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        plan._history(case.row, case.occ, case.prior, None)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "address",
        "proposal",
        "raster",
        "unparsed",
        "prior",
        "late",
        "membership",
        "status",
    ],
)
def test_preexisting_attribute_requires_exact_independent_lineage(case, stopped, fault):
    attr = _attempt(case.member, 4)
    attr.update(decisions={"answer": True}, errors=[])
    attr["binding"].update(task="attribute_review", membership=plan.scope.MEMBERSHIP)
    case.occ.update(attribute_status="parsed", attribute_call_ids=[4])
    case.row.update(attribute_call_id=4)
    grant = plan._history(case.row, case.occ, case.prior, attr)
    assert grant["prior_attribute_sha256"] == sha(encode(attr))
    assert grant["prior_attribute_call_id"] == 4
    if fault == "missing":
        attr = None
    if fault == "address":
        attr["binding"]["page_index"] = 3
    if fault == "proposal":
        attr["binding"]["proposal_sha256"] = "9" * 64
    if fault == "raster":
        attr["binding"]["raster"] = "9" * 64
    if fault == "unparsed":
        attr.update(errors=["bad"])
    if fault == "prior":
        attr.update(previous_attempt={})
    if fault == "late":
        attr["call_id"] = 9
        case.occ["attribute_call_ids"] = [9]
        case.row["attribute_call_id"] = 9
    if fault == "membership":
        attr["binding"]["membership"] = "0" * 64
    if fault == "status":
        case.occ["attribute_status"] = "unrequested"
    with pytest.raises(ValueError):
        plan._history(case.row, case.occ, case.prior, attr)
