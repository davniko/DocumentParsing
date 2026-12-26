"""Offline synthetic sheets. Names here are from the cited public registers."""

import json

import pytest
from test_r38_rule_audit import _sign
from test_r38_verified_columns import _scene

from scripts.r38_refine import principal
from scripts.r38_supervision import controls
from scripts.r38_supervision.store import encode, sha


def _seal(m, p, page, local):
    p["native_ref"]["record_sha256"] = controls._raw_hash(page)
    m["semantic"]["refs"]["native_record_sha256"] = p["native_ref"]["record_sha256"]
    _sign(p)
    for r in (m, m["allocation"], m["ink"], m["rules"], m["semantic"]["refs"], local["controls"]):
        r["proposal_sha256"] = p["proposal_sha256"]
    m["allocation"]["ink_sha256"] = sha(encode(m["ink"]))


def _sheet(
    declaration="Carrier: Maersk A/S", title="Sea Waybill", extra="COPY", lane="development"
):
    (m, p, page, _, owners), _ = _scene(lane=lane)
    p.update(
        stratum="comparison",
        transport="ocean",
        doc_type="SWB",
        carrier_tier="large_carrier",
        reader_evidence=dict(carrier_tier=dict(line_ids=[0]), doc_type=dict(line_ids=[1])),
    )
    p["masks"]["controls"] = dict.fromkeys(("carrier_tier", "doc_type", "transport"), "proposed")
    local = dict(
        owners=owners,
        controls=dict(
            controls=dict(page_role="cover_bl", carrier_tier=None, doc_type=None),
            masks=dict(page_role=True),
            evidence=dict(page_role=dict(source="cited_face")),
            training_approved=False,
            reuse_approved=False,
        ),
    )
    sem = m["semantic"]
    for j, role in enumerate(("carrier_header_info", "document_title")):
        p["regions"][j].update(semantic_role=role, static_line_ids=[0] if not j else [1, 2])
        sem["regions"][j].update(fields=dict(semantic_role="candidate"), second=None)
        sem["regions"][j]["first"]["semantic_role"] = role
    m["typography"] = dict(pdf_source="pdf", lines=[], training_approved=False)
    for i, t in enumerate((declaration, title, extra)):
        page["ocr_lines"][i]["text"] = t
        rid = "R01" if not i else "R02"
        s = sem["spans"][i]
        s.update(
            first=dict(kind="fixed", mask="proposed", region_id=rid),
            second=None,
            status="candidate",
            end=len(t),
            proof_indices=[],
        )
        owners["spans"][i].update(
            kind="unresolved",
            proof_indices=[],
            region_id=rid,
            end=len(t),
            layout_supported=False,
            reasons=["no_fine_class"],
        )
        runs = [[0, 8], [9, len(t)]] if not i else [[0, len(t)]]
        m["typography"]["lines"].append(
            dict(
                native_idx=i,
                id=rid,
                axis_status="pdf_direction",
                pdf_direction="horizontal",
                pdf_status="exact_sequence",
                runs=[dict(span=span) for span in runs],
                pieces=[dict(kind="fixed", pdf_box_status="observed", span=[0, len(t)])],
            )
        )
    _seal(m, p, page, local)
    return m, p, page, local


def test_fixed_scale_directory_and_cover_only():
    assert len(set(principal._OPERATORS.values())) == 10
    assert principal in principal.modules()
    for official in principal._OPERATORS:
        assert principal._declaration("CARRIER: " + official)
    args = _sheet(lane="boundary_review")
    before = encode(args)
    d = principal.analyze(*args)
    assert encode(args) == before
    assert d["carrier_tier"] == "large_carrier"
    assert d["doc_type"] == "SWB"
    assert d["training_approved"] is d["reuse_approved"] is False
    assert d["counts"] == {"carrier_tier": 1, "doc_type": 1}
    for field, i in [("carrier_tier", 0), ("doc_type", 1)]:
        assert d["proof"][field]["source"] == "single_read_corroborated"
        assert d["proof"][field]["line_ids"] == [i]
    assert "MAERSK" not in json.dumps(d).upper()


@pytest.mark.parametrize(
    "statement",
    [
        "Carrier: Ocean Network Express Pte. Ltd. c/o Demo",
        "Carrier: Maersk A/S AND Hapag-Lloyd AG",
        "Carrier: Maersk A/S Agency",
        "Carrier: Not Maersk A/S",
        "Carrier: Maersk",
        "MAERSK A/S",
        "Agent for carrier: Maersk A/S",
        "Vessel: Maersk A/S",
        "Carrier: ONE",
        "Carrier: Other Firm",
        "Carrier: MY MAERSK A/S",
        "Carrier: Hapag-Lloyd AG AU CAPITAL DE 123 EUR",
        "Carrier: CMA CGM SOCIÉTÉ ANONYME AU CAPITAL DE EUR",
        "Carrier: CMA CGM SOCIÉTÉ ANONYME AU CAPITAL DE 123 EUR AND OTHERS",
        "Carrier: CMA CGM SOCIÉTÉ ANONYME AU CAPITAL DE 123 AGENT EUR",
    ],
)
def test_uncertain_or_competing_issuer_rejected(statement):
    d = principal.analyze(*_sheet(declaration=statement))
    assert d["carrier_tier"] is d["proof"]["carrier_tier"]["source"] is None
    assert d["doc_type"] == "SWB"


def test_complete_statutory_suffix_conveys_no_scale_or_value():
    out = [
        principal.analyze(
            *_sheet(declaration="Carrier: CMA CGM SOCIÉTÉ ANONYME AU CAPITAL DE " + amount)
        )
        for amount in ("1 EUR", "987 654 EUROS")
    ]
    assert all(r["carrier_tier"] == "large_carrier" for r in out)
    assert out[0]["proof"] == out[1]["proof"]
    assert "987" not in str(out[1]["proof"])


@pytest.mark.parametrize(
    "extra",
    [
        "CARRIER: OTHER COMPANY",
        "HAPAG-LLOYD AG",
        "Sample as carrier",
        "Agency as agent:",
    ],
)
def test_second_entity_or_capacity_conflict(extra):
    m, p, page, local = _sheet(extra=extra)
    p["reader_evidence"]["carrier_tier"]["line_ids"].append(2)
    _seal(m, p, page, local)
    assert principal.analyze(m, p, page, local)["carrier_tier"] is None


@pytest.mark.parametrize(
    "defect",
    [
        "pdf",
        "stamp",
        "runs",
        "heading",
        "gap",
        "citation",
        "proposal",
        "role",
        "mixed",
        "other_reader",
        "ownership",
        "moved",
        "focus",
        "conflict",
    ],
)
def test_no_ocr_only_or_uncorroborated_principal(defect):
    m, p, page, local = _sheet()
    t = m["typography"]["lines"][0]
    r = p["regions"][0]
    s = m["semantic"]["spans"][0]
    if defect == "pdf":
        t["pdf_status"] = "no_candidates"
    elif defect == "stamp":
        t["pieces"][0]["kind"] = "entry"
    elif defect == "runs":
        t["runs"] = []
    elif defect == "heading":
        t["runs"] = [dict(span=[0, len(page["ocr_lines"][0]["text"])])]
    elif defect == "gap":
        t["runs"][1]["span"][0] += 1
    elif defect == "citation":
        p["reader_evidence"]["carrier_tier"]["line_ids"] = [2]
    elif defect == "proposal":
        p["carrier_tier"] = "nvocc_forwarder"
    elif defect == "role":
        r["semantic_role"] = "vessel_only"
    elif defect == "mixed":
        r["mixed_line_ids"] = [2]
    elif defect == "other_reader":
        s["second"] = dict(kind="entry")
    elif defect == "ownership":
        local["owners"]["spans"][0]["reasons"] = ["disputed_cell"]
    elif defect == "moved":
        t["id"] = "R02"
    elif defect == "focus":
        m["targeted"] = dict(regions=[dict(region_id="R01", semantic_role=dict(status="conflict"))])
    else:
        local["controls"]["controls"]["carrier_tier"] = "boutique_charter"
    _seal(m, p, page, local)
    result = principal.analyze(m, p, page, local)
    assert result["carrier_tier"] is None
    assert result["doc_type"] == "SWB"


@pytest.mark.parametrize(
    "title,extra,label,expected",
    [
        ("MULTIMODAL TRANSPORT DOCUMENT", "COPY", "MTD", "MTD"),
        ("Master Bill of Lading", "ORIGINAL", "MBL", "MBL"),
        ("House Bill of Lading", "COPY", "HBL", None),
        ("BILL OF LADING", "COPY", "MBL", None),
        ("Sea Waybill", "Or Combined Transport", "SWB", None),
        ("Sea Waybill", "Master Bill of Lading", "SWB", None),
        ("Sea Waybill", "COPY", "MTD", None),
        ("Combined Transport Sea Waybill", "ORIGINAL", "SWB", None),
    ],
)
def test_title_type_not_imputed_from_carrier(title, extra, label, expected):
    m, p, page, local = _sheet(title=title, extra=extra)
    p["doc_type"] = label
    _seal(m, p, page, local)
    assert principal.analyze(m, p, page, local)["doc_type"] == expected


def test_house_title_needs_no_tier_but_block_conflicting_issuer():
    m, p, page, local = _sheet(title="House Bill of Lading", declaration="Carrier: Demo")
    p.update(doc_type="HBL", carrier_tier=None)
    _seal(m, p, page, local)
    d = principal.analyze(m, p, page, local)
    assert d["doc_type"] == "HBL" and d["carrier_tier"] is None
    m, p, page, local = _sheet(title="House Bill of Lading")
    p.update(doc_type="HBL")
    _seal(m, p, page, local)
    d = principal.analyze(m, p, page, local)
    assert d["doc_type"] is d["carrier_tier"] is None


@pytest.mark.parametrize("defect", ["uncited", "marker", "multimodal", "bad_pdf", "competitor"])
def test_whole_title_and_all_competitors_checked(defect):
    m, p, page, local = _sheet()
    if defect == "uncited":
        p["reader_evidence"]["doc_type"]["line_ids"] = [2]
    elif defect == "marker":
        p["reader_evidence"]["doc_type"] = None
    elif defect == "bad_pdf":
        m["typography"]["lines"][1]["pdf_status"] = "text_disagrees"
    else:
        page["ocr_lines"][2]["text"] = (
            "Multimodal transport option" if defect == "multimodal" else "Master bill of lading"
        )
        p["regions"][1]["static_line_ids"] = [1]
        p["regions"][0]["static_line_ids"] = [0, 2]
    _seal(m, p, page, local)
    assert principal.analyze(m, p, page, local)["doc_type"] is None


@pytest.mark.parametrize("defect", ["sparse", "exposed", "role", "scan", "no_transport"])
def test_no_inheritance_or_unsupported_controls(defect):
    m, p, page, local = _sheet(lane="sparse_review" if defect == "sparse" else "development")
    if defect == "exposed":
        p["stratum"] = "exposed"
    elif defect == "role":
        local["controls"]["controls"]["page_role"] = None
    elif defect == "scan":
        m["typography"]["pdf_source"] = "image"
    elif defect == "no_transport":
        p["transport"] = None
    _seal(m, p, page, local)
    d = principal.analyze(m, p, page, local)
    assert not any(d["counts"].values())


@pytest.mark.parametrize("defect", ["ocr", "proposal", "local", "approval", "split"])
def test_detached_or_protected_evidence_fails_closed(defect):
    m, p, page, local = _sheet()
    if defect == "ocr":
        page["ocr_lines"][0]["text"] += " CORRUPT"
    elif defect == "proposal":
        p["doc_type"] = "MBL"
    elif defect == "local":
        local["controls"]["proposal_sha256"] = "bad"
    elif defect == "approval":
        local["owners"]["training_approved"] = True
    else:
        page["split"] = "valid"
    with pytest.raises(ValueError):
        principal.analyze(m, p, page, local)
