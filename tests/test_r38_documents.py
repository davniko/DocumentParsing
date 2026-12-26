"""One packet with an external rider exercises both page addressing systems."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts.r38_supervision.documents import assemble
from scripts.r38_supervision.store import encode, sha


def seal(row):
    row["proposal_sha256"] = sha(encode({k: v for k, v in row.items() if k != "proposal_sha256"}))
    return row


def proposal(raw, *, failed=False, **attrs):
    controls = dict(
        doc_type="MBL",
        carrier_tier="large_carrier",
        capture_profile="digital",
        page_role="cover_bl" if raw["role"] == "F" else "continuation_rider",
        negotiability="negotiable",
        transport="ocean",
    )
    controls.update(attrs)
    if failed:
        controls = dict.fromkeys(controls)
    reasons = (
        ["reader_failed"] if failed else [k + ":unknown" for k, v in controls.items() if v is None]
    )
    result = {k: v for k, v in raw.items() if k != "ocr_lines"}
    result.update(
        **controls,
        masks=dict(
            controls={k: "proposed" if v is not None else "unresolved" for k, v in controls.items()}
        ),
        stage_status="reader_failed"
        if failed
        else "needs_review"
        if reasons
        else "checks_passed_pending_audit",
        review_reasons=reasons,
        reader_errors=["transport_timeout"] if failed else [],
        reader_evidence=None
        if failed
        else {
            k: dict(observation="Observation", line_ids=[1]) if v is not None else None
            for k, v in controls.items()
        },
    )
    return seal(result)


def packet(scope="bill", extra=()):
    ref = scope == "reference"
    owner = None if ref else ["face", 7]
    doc = dict(
        pdf_id="face.reference" if ref else "face.7",
        source_sha256="face",
        owner=owner,
        split="expansion",
        use="fixed" if ref else scope,
        group_id="group",
        pages=[],
        sequence_observed=not ref,
        training_approved=False,
    )
    pages, selected, splits, raw = {}, {}, {}, {}
    for n, (s, i) in enumerate([("face", 7)] if ref else [("face", 7), ("rider", 3)]):
        key = s, i
        role = "reference" if ref else "F" if not n else "R"
        logical = i if ref else n
        member = dict(
            source_sha256=s,
            source_page_index=i,
            page_index=logical,
            role=role,
            raster_sha256=s,
            artwork="primary",
        )
        doc["pages"].append(member)
        pages[key] = dict(
            sha256=s,
            page_index=i,
            logical_index=logical,
            pdf_id=doc["pdf_id"],
            raster_sha256=s,
            record_sha256=s + "native",
        )
        core = dict(
            sha256=s,
            page_index=i,
            split="expansion",
            owner=owner,
            use=doc["use"],
            role=role,
            training_approved=False,
        )
        selected[key] = dict(**core, artwork="primary", raster_sha256=s, group_id="group")
        splits[key] = dict(
            **core,
            split_group_id="shipment",
            isolation_group_id="buffer",
            development_eligible=True,
            disposition="development",
            family_group_id=None,
        )
        raw[key] = dict(
            **member,
            pdf_id=doc["pdf_id"],
            n_pages=None if ref else 2 + len(extra),
            training_approved=False,
            ocr_lines=[dict(native_idx=0, text=" "), dict(native_idx=1, text="Test observation")],
        )
    for n, name in enumerate(extra, 2):
        doc["pages"].append(
            dict(
                source_sha256="face", source_page_index=10 + n, page_index=n, role="L", artwork=name
            )
        )
    db = SimpleNamespace(documents=[doc], pages=pages, selected=selected, get=raw.__getitem__)
    return db, splits, {key: proposal(r) for key, r in raw.items()}


def test_reconciled_without_approval_or_copying_observation():
    db, s, p = packet()
    original = deepcopy(p)
    (r,) = assemble(db, s, p)
    assert p == original
    assert r["stage_status"] == "checks_passed_pending_audit"
    assert r["review_status"] is None and r["training_approved"] is False
    assert r["doc_type"] == "MBL" and r["carrier_tier"] == "large_carrier"
    assert r["gold_r35_target"] is None and r["clerk_style_fingerprint"] is None
    assert r["masks"]["gold_r35_target"] == "unresolved"
    assert r["page_role_sequence"] == ["cover_bl", "continuation_rider"]
    assert r["n_occurrences"] == r["n_proposals"] == r["n_primary"] == 2
    assert r["pages"][1]["source_page_index"] == 3 and r["pages"][1]["page_index"] == 1
    assert r["pages"][1]["proposal_sha256"] == p["rider", 3]["proposal_sha256"]
    assert b"Observation" not in encode(r)


def test_unknown_missing_failed_or_wrong_role_cover_never_filled_from_rider():
    db, s, p = packet()
    (r,) = assemble(db, s, {})
    assert r["stage_status"] == "unrequested" and r["page_role_sequence"] == [None, None]
    (r,) = assemble(db, s, {("rider", 3): p["rider", 3]})
    assert r["stage_status"] == "incomplete" and r["doc_type"] is None
    assert r["n_proposals"] == 1 and r["capture_profile"] is None
    key = "face", 7
    p[key] = proposal(db.get(key), failed=True)
    (r,) = assemble(db, s, p)
    assert r["stage_status"] == "reader_failed" and r["n_reader_failed"] == 1
    assert r["doc_type"] is None and r["carrier_tier"] is None
    p[key] = proposal(db.get(key), doc_type=None)
    (r,) = assemble(db, s, p)
    assert r["doc_type"] is None and r["masks"]["doc_type"] == "unresolved"
    p[key] = proposal(db.get(key), page_role="legal_terms")
    (r,) = assemble(db, s, p)
    assert r["page_role_sequence"] == [None, "continuation_rider"]
    assert r["doc_type"] is None and "page[0]:role_conflict" in r["review_reasons"]


def test_mixed_capture_and_cover_contradictions():
    db, s, p = packet()
    key = "rider", 3
    p[key] = proposal(
        db.get(key), capture_profile="photocopy", doc_type="HBL", carrier_tier="nvocc_forwarder"
    )
    (r,) = assemble(db, s, p)
    for k in ("doc_type", "carrier_tier", "capture_profile"):
        assert r[k] is None and k + ":conflict" in r["review_reasons"]
    assert r["stage_status"] == "needs_review"
    assert r["pages"][1]["controls"]["doc_type"]["value"] == "HBL"
    p[key] = proposal(db.get(key), transport="road")
    (r,) = assemble(db, s, p)
    assert r["doc_type"] is None and "transport:non_ocean_review" in r["review_reasons"]


@pytest.mark.parametrize("use", ["local", "fixed", "reference"])
def test_limited_scopes_never_become_whole_bill_controls(use):
    db, s, p = packet(use)
    (r,) = assemble(db, s, p)
    assert r["doc_type"] is r["carrier_tier"] is r["capture_profile"] is None
    assert r["n_pages"] is r["page_role_sequence"] is None
    assert r["stage_status"] == "needs_review"
    assert r["sequence_observed"] is (use != "reference")
    if use == "reference":
        assert r["pages"][0]["page_index"] == 7


def test_duplicates_and_withheld_keep_order_without_artwork():
    db, s, p = packet(extra=("repeat", "reserved"))
    (r,) = assemble(db, s, p)
    assert r["stage_status"] == "incomplete" and r["n_pages"] == 4
    assert r["page_role_sequence"][-2:] == [None, None] and r["capture_profile"] is None
    assert all(
        row["proposal_sha256"] is None and "native_record_sha256" not in row
        for row in r["pages"][-2:]
    )
    with pytest.raises(ValueError, match="unexpected proposal"):
        assemble(db, s, {**p, ("face", 12): p["rider", 3]})


@pytest.mark.parametrize(
    "field,value",
    [
        ("source_page_index", 0),
        ("page_index", 2),
        ("pdf_id", "rider.3"),
        ("raster_sha256", "other"),
        ("training_approved", True),
    ],
)
def test_wrong_binding_after_rehash(field, value):
    db, s, p = packet()
    row = p["face", 7]
    row[field] = value
    seal(row)
    with pytest.raises(ValueError, match="Proposal belongs"):
        assemble(db, s, p)


def test_disallowed_proof_blank_tampering_and_unresolved_masks():
    db, s, p = packet()
    row = p["face", 7]
    row["masks"]["controls"]["doc_type"] = "unresolved"
    with pytest.raises(ValueError, match="digest"):
        assemble(db, s, p)
    seal(row)
    (r,) = assemble(db, s, p)
    assert r["doc_type"] is None
    for ids in ([0], [2], [True], [1, 1], []):
        row["reader_evidence"]["doc_type"]["line_ids"] = ids
        seal(row)
        with pytest.raises(ValueError, match="detached control"):
            assemble(db, s, p)


@pytest.mark.parametrize(
    "field,value",
    [
        ("split_group_id", "other"),
        ("isolation_group_id", "other"),
        ("owner", None),
        ("use", "local"),
        ("role", "F"),
        ("disposition", "transfer_reserve"),
        ("training_approved", True),
    ],
)
def test_cross_scope_and_wrong_owner(field, value):
    db, s, p = packet()
    s["rider", 3][field] = value
    with pytest.raises(ValueError):
        assemble(db, s, p)
