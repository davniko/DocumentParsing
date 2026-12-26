"""Synthetic scope, join and cross-page safety controls. No reads or calls."""

from copy import deepcopy

import pytest
from test_r38_verified_packet import _case

from scripts.r38_refine import packet, page_scope
from scripts.r38_supervision.store import encode


def _sample(monkeypatch, roles="FRL"):
    (doc, proposals, pairs, native), _, _, run = _case(monkeypatch, roles)
    for p in proposals:
        p.update(raster_only=False, transport="ocean", review_reasons=[])
        p["reader_evidence"]["transport"] = dict(observation="Cited mode", line_ids=[1])
        p["masks"]["controls"]["transport"] = "proposed"

    def observe(j):
        links, _ = run()
        p = proposals[j]
        result = packet.analyze(doc, proposals, pairs, native_pages=native)
        return p, result, links[p["source_sha256"], p["source_page_index"]]

    return doc, proposals, pairs, observe


def test_positive_packet_can_never_certify_identity_or_confer_permission(monkeypatch):
    _, _, _, observe = _sample(monkeypatch)
    for j in (0, 1, 2):
        args = observe(j)
        prior = deepcopy(args)
        result = page_scope.analyze(*args)
        assert prior == args and result == page_scope.analyze(*args)
        assert not result["blocks"] and result["page_role"] == args[0]["page_role"]
        assert result["annotation_lane"] == "development"
        assert all(
            result[field] is False
            for field in (
                "identity_certified",
                "inheritance_allowed",
                "unseen_evaluation_allowed",
                "training_approved",
                "transfer_approved",
                "reuse_approved",
            )
        )
        assert b"Cited mode" not in encode(result)


@pytest.mark.parametrize("j", [1, 2])
@pytest.mark.parametrize("failed", [True, False])
def test_absent_pair_does_not_discard_cited_individual_role(monkeypatch, j, failed):
    _, p, pairs, observe = _sample(monkeypatch)
    if failed:
        pairs[j - 1].update(parsed=None, errors=["malformed"])
    else:
        del p[j]["sequence_check"]
        pairs.pop(j - 1)
    result = page_scope.analyze(*observe(j))
    assert not result["blocks"] and result["page_role"] == p[j]["page_role"]
    assert "page_local_role_only" in result["warnings"]
    assert ("pair_read_failed" in result["warnings"]) is failed
    assert not result["inheritance_allowed"]


@pytest.mark.parametrize(
    "fault", ["subtype", "other", "different_shipment", "copy", "opaque", "cover"]
)
def test_conflicting_local_evidence_not_resolved_by_link(monkeypatch, fault):
    doc, p, pairs, observe = _sample(monkeypatch)
    pair = pairs[0]["parsed"]
    if fault == "subtype":
        pair["page_role"] = "hybrid_rider"
    elif fault == "other":
        pair.update(page_role="other", relationship="other")
    elif fault == "different_shipment":
        pair.update(same_shipment=False, relationship="other")
    elif fault == "copy":
        pair.update(relationship="repeat")
    elif fault == "opaque":
        del p[1]["sequence_check"]
        pairs.pop(0)
        p[1]["masks"]["controls"]["page_role"] = "unresolved"
        doc["pages"][1]["controls"]["page_role"]["mask"] = "unresolved"
    else:
        pair["page_role"] = "cover_bl"
    result = page_scope.analyze(*observe(1))
    assert result["blocks"] and result["page_role"] is None


@pytest.mark.parametrize("mode", ["road", "air", "other"])
def test_non_ocean_claim_blocks_its_own_page(monkeypatch, mode):
    doc, p, _, observe = _sample(monkeypatch)
    p[0]["transport"] = mode
    doc["review_reasons"].append("transport:non_ocean_review")
    assert "scope_or_transport" in page_scope.analyze(*observe(0))["blocks"]
    result = page_scope.analyze(*observe(1))
    assert not result["blocks"] and "packet_non_ocean_review" in result["warnings"]
    p[1]["transport"] = None
    p[1]["reader_evidence"]["transport"] = None
    p[1]["masks"]["controls"]["transport"] = "unresolved"
    assert "unresolved_transport" in page_scope.analyze(*observe(1))["blocks"]
    doc["review_reasons"].clear()
    result = page_scope.analyze(*observe(1))
    assert not result["blocks"] and "unresolved_transport" in result["warnings"]


def test_held_legal_occurrence_and_prior_exposure_only_warn(monkeypatch):
    _, p, _, observe = _sample(monkeypatch, "FRS")
    p[0]["stratum"] = "exposed"
    result = page_scope.analyze(*observe(1))
    assert not result["blocks"]
    assert {"packet_exposed", "packet_sequence_only"} <= set(result["warnings"])
    assert not result["unseen_evaluation_allowed"]


def test_bill_reference_conflict_is_never_an_inherited_answer(monkeypatch):
    _, _, _, observe = _sample(monkeypatch)
    p, pkt, link = observe(1)
    pkt["restrictions"] = link["limits"] = ["competing_bill_values"]
    link["bill"]["packet_identity"] = pkt["pages"][1]["identity_support"] = "conflict"
    link["bill"]["reasons"].append("different_bill_citation")
    result = page_scope.analyze(p, pkt, link)
    assert not result["blocks"]
    assert {
        "packet_competing_bill_values",
        "conflicting_membership",
        "different_bill_citation",
    } <= set(result["warnings"])
    assert not result["identity_certified"] and not result["inheritance_allowed"]


def test_reader_failure_holds_affected_page_only(monkeypatch):
    doc, p, _, observe = _sample(monkeypatch)
    doc["pages"][2].update(stage_status="reader_failed", controls={})
    p[2].update(
        reader_errors=["parse"],
        stage_status="reader_failed",
        regions=None,
        reader_evidence=None,
        page_role=None,
        cargo_logical_records=None,
    )
    result = page_scope.analyze(*observe(2))
    assert result["blocks"] == ["reader_errors"] and result["page_role"] is None
    result = page_scope.analyze(*observe(0))
    assert not result["blocks"] and "packet_reader_failed" in result["warnings"]


@pytest.mark.parametrize(
    "disposition,lane", [("boundary_review", "known_form"), ("sparse_review", "sparse_review")]
)
def test_annotation_lane_persists_on_page(monkeypatch, disposition, lane):
    doc, p, _, observe = _sample(monkeypatch)
    doc.update(development_eligible=False, disposition=disposition)
    for row in p:
        row["split_binding"].update(development_eligible=False, disposition=disposition)
    result = page_scope.analyze(*observe(1))
    assert result["annotation_lane"] == lane and not result["blocks"]
    assert "lane_" + lane in result["warnings"]


@pytest.mark.parametrize(
    "fault",
    ["stale", "approved", "protected", "limited", "raster", "native", "link", "receipt", "unknown"],
)
def test_detached_or_restricted_inputs_cannot_reach_local_policy(monkeypatch, fault):
    _, _, _, observe = _sample(monkeypatch)
    p, pk, link = observe(1)
    if fault == "stale":
        p["transport"] = "air"
    elif fault == "approved":
        link["training_approved"] = True
    elif fault == "protected":
        pk["split"] = "val"
    elif fault == "limited":
        p["use"] = "local"
    elif fault == "raster":
        p["raster_only"] = True
    elif fault == "native":
        p["native_ref"]["logical_index"] = 9
    elif fault == "link":
        link["page_index"] = 7
    else:
        pk["restrictions"] = link["limits"] = [
            "receipts_only" if fault == "receipt" else "new_hold"
        ]
    with pytest.raises(ValueError):
        page_scope.analyze(p, pk, link)
