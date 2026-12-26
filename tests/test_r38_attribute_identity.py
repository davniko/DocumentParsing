"""Identity evidence from simulated grounded, conflicting and abstaining readers."""

import json

import pytest
from test_r38_principal import _seal, _sheet

from scripts.r38_refine import attribute_identity as identity
from scripts.r38_refine import principal
from scripts.r38_supervision.store import encode


def _update(p, m, row, d, page):
    local = row["local"]
    _seal(m, p, page, local)
    row["proposal_sha256"] = p["proposal_sha256"]
    local["principal"] = principal.analyze(m, p, page, local)


def _fixture(title="Sea Waybill", role="SWB", basis="waybill_title", issuer="Carrier: Maersk A/S"):
    m, p, page, local = _sheet(title=title, declaration=issuer)
    page["ocr_lines"][2]["text"] = "Example"
    p.update({k: v for k, v in page.items() if k != "ocr_lines"})
    ref = p["native_ref"]
    ref.update(raster_sha256=page["raster_sha256"], logical_index=0, pdf_id=p["pdf_id"])
    p["doc_type"] = role
    p["form_style"] = None
    p["reader_evidence"]["transport"] = dict(line_ids=[1])
    p["regions"][0].update(box_norm_canonical=[0.1, 0.1, 0.3, 0.2])
    p["regions"][1].update(
        static_line_ids=[1], region_kind="brand_header", box_norm_canonical=[0.4, 0.1, 0.8, 0.2]
    )
    row = dict(
        sha256=ref["sha256"],
        page_index=ref["page_index"],
        local=local,
        training_approved=False,
        reuse_approved=False,
        scope=dict(page_role="cover_bl"),
    )
    d = dict(
        doc_type=role,
        doc_basis=basis,
        doc_ids=[1],
        carrier_tier=None,
        carrier_ids=[],
        carrier_basis=None,
        form_style=None,
        form_cells=[],
        missing=[],
        regions=[
            dict(
                id="R01",
                basis="issuer",
                static_chrome_kind="brand_chrome",
                caption_placement="none",
                line_ids=[0],
            ),
            dict(
                id="R02",
                basis="fixed",
                static_chrome_kind="caption_only",
                caption_placement="top_left",
                line_ids=[1],
            ),
        ],
    )
    args = p, m, row, d, page
    _update(*args)
    return args


def test_joint_support_and_no_literal_reuse():
    args = _fixture()
    p, m, row, d, page = args
    d.update(carrier_tier="large_carrier", carrier_ids=[0, 2], carrier_basis="line_and_scale")
    before = encode(args)
    out = identity.analyze(*args)
    assert before == encode(args)
    assert identity in identity.modules()
    assert out["training_approved"] is out["reuse_approved"] is False
    assert out["conflicts"] == []
    assert out["carrier_tier"] == "large_carrier" and out["doc_type"] == "SWB"
    assert out["proof"]["carrier_tier"]["source"] == "single_read_corroborated"
    assert out["proof"]["carrier_tier"]["paired_ids"] == [0]
    assert out["proof"]["doc_type"]["source"] == "paired_corroborated"
    assert "MAERSK" not in json.dumps(out).upper()
    for decision in (None, dict(d, doc_type=None, doc_ids=[], doc_basis=None)):
        out = identity.analyze(p, m, row, decision, page if decision else None)
        assert out["doc_type"] == "SWB" and out["carrier_tier"] == "large_carrier"
        assert out["proof"]["doc_type"]["source"] == "single_read_corroborated"


def test_only_independently_confirmed_issuer_can_disambiguate_generic_bill():
    args = _fixture("Bill of Lading", "MBL", "bill_and_ocean_issuer")
    p, _, _, d, _ = args
    d["doc_ids"] = [1, 0]
    assert identity.analyze(*args)["doc_type"] is None
    p["reader_evidence"]["doc_type"]["line_ids"] = [0, 1]
    _update(*args)
    out = identity.analyze(*args)
    assert out["doc_type"] == "MBL"
    assert out["proof"]["doc_type"]["line_ids"] == [1, 0]
    d.update(carrier_tier="nvocc_forwarder", carrier_ids=[0], carrier_basis="issuer_forwarder")
    out = identity.analyze(*args)
    assert out["carrier_tier"] is out["doc_type"] is None
    assert out["conflicts"] == ["carrier_tier"]


def test_disagreement_masks_only_affected_control():
    args = _fixture()
    d = args[3]
    d.update(doc_type="MTD", doc_ids=[1], doc_basis="multimodal_title")
    out = identity.analyze(*args)
    assert out["doc_type"] is None and out["carrier_tier"] == "large_carrier"
    assert out["conflicts"] == ["doc_type"]
    assert out["proof"]["doc_type"]["line_ids"] == []
    d["regions"][0]["basis"] = "extra"
    d["regions"][0].update(static_chrome_kind=None, caption_placement=None)
    out = identity.analyze(*args)
    assert out["conflicts"] == ["carrier_tier", "doc_type"]
    assert out["carrier_tier"] is out["doc_type"] is None


@pytest.mark.parametrize(
    "tier,basis",
    [
        ("large_carrier", "line_and_scale"),
        ("boutique_charter", "issuer_charter"),
        ("nvocc_forwarder", "issuer_forwarder"),
    ],
)
def test_repeated_claim_does_not_certify_tier(tier, basis):
    args = _fixture(issuer="As Agent For Example")
    p, _, _, d, _ = args
    p["carrier_tier"] = tier
    d.update(carrier_tier=tier, carrier_basis=basis, carrier_ids=[0, 2])
    _update(*args)
    out = identity.analyze(*args)
    assert out["carrier_tier"] is None and out["conflicts"] == []


@pytest.mark.parametrize(
    "defect",
    [
        "unrecognised",
        "uncited",
        "missing",
        "partial",
        "pdf",
        "disputed",
        "scope",
        "option",
        "mask",
        "transport",
    ],
)
def test_no_overreach_on_bare_agreement(defect):
    args = _fixture("Express Sea Waybill" if defect != "unrecognised" else "Copy Waybill")
    p, m, row, d, page = args
    assert row["local"]["principal"]["doc_type"] is None
    if defect == "uncited":
        d["doc_ids"] = [2]
    if defect == "missing":
        d["missing"] = None
    if defect == "partial":
        p["regions"][1]["mixed_line_ids"] = [2]
    if defect == "pdf":
        m["typography"]["lines"][1]["pdf_status"] = "text_disagrees"
    if defect == "disputed":
        row["local"]["owners"]["spans"][1]["reasons"] = ["disputed_cell"]
    if defect == "scope":
        row["scope"]["page_role"] = "legal_terms"
    if defect == "option":
        page["ocr_lines"][2]["text"] = "Combined transport option"
    if defect == "mask":
        p["masks"]["controls"]["doc_type"] = "unresolved"
    if defect == "transport":
        p["transport"] = None
    _update(*args)
    assert identity.analyze(*args)["doc_type"] is None


def test_plain_waybill_requires_cited_ocean_context():
    args = _fixture("Non-Negotiable Waybill")
    assert identity.analyze(*args)["doc_type"] is None
    p, m, _, _, _ = args
    review = {}
    for j, role in enumerate(("vessel_voyage", "port_loading", "port_discharge"), 3):
        rid = f"R{j:02}"
        p["regions"].append(
            dict(id=rid, semantic_role=role, static_line_ids=[j], clerk_line_ids=[j + 10])
        )
        m["semantic"]["regions"].append(
            dict(
                region_id=rid,
                first=dict(semantic_role=role),
                fields=dict(semantic_role="candidate"),
            )
        )
        review[rid] = dict(basis="mixed", line_ids=[j, j + 10])
    p["reader_evidence"]["transport"]["line_ids"] = [3, 4, 5]
    assert identity._ocean(p, m, review)
    review["R04"]["line_ids"] = [4]
    assert not identity._ocean(p, m, review)


def test_paired_title_still_checks_explicit_issuer_counterevidence():
    args = _fixture("House Bill of Lading", "HBL", "house_title")
    p, _, _, _, _ = args
    p["carrier_tier"] = None
    p["reader_evidence"]["carrier_tier"] = None
    p["masks"]["controls"]["carrier_tier"] = "unresolved"
    _update(*args)
    assert identity.analyze(*args)["doc_type"] is None


def test_scan_title_requires_local_ownership_and_second_matching_role():
    args = _fixture("Multimodal Bill of Lading", "MTD", "multimodal_title")
    _, m, row, _, _ = args
    typed = m["typography"]["lines"][1]
    typed.update(pdf_status="no_candidates", axis_status="polygon_axis_only", runs=[])
    assert identity.analyze(*args)["doc_type"] is None
    cell = m["semantic"]["regions"][1]
    cell.update(
        fields=dict(semantic_role="matched_proposal", region_kind="matched_proposal"),
        second=dict(instance="primary"),
    )
    span = m["semantic"]["spans"][1]
    span.update(status="matched_proposal", second=dict(kind="fixed", region_id="R02"))
    atom = row["local"]["owners"]["spans"][1]
    atom.update(kind="fixed", layout_supported=True, reasons=[])
    assert identity.analyze(*args)["doc_type"] == "MTD"
    typed.update(pdf_status="text_disagrees")
    assert identity.analyze(*args)["doc_type"] is None


@pytest.mark.parametrize(
    "defect", ["detached", "raw", "invalid_id", "duplicate", "ordered", "held", "foreign"]
)
def test_reject_invalid_bindings(defect):
    args = _fixture()
    p, _, row, d, page = args
    if defect == "detached":
        row["local"]["principal"]["proposal_sha256"] = "changed"
    if defect == "raw":
        page["ocr_lines"][0]["text"] = "changed"
    if defect == "invalid_id":
        d["doc_ids"] = [740]
    if defect == "duplicate":
        d["doc_ids"] = [1, 1]
    if defect == "ordered":
        d["regions"].reverse()
    if defect == "held":
        p["split_binding"]["split"] = "held"
    if defect == "foreign":
        row["page_index"] += 1
    with pytest.raises(ValueError):
        identity.analyze(*args)
