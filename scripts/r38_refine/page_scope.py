"""A5 page-local packet restrictions for sealed, independently eligible bills.

Run on verified_inputs.Inputs, alongside the membership, geometry, semantic
and ownership gates. Inputs verifies the source and recomputes packet evidence.
This module checks the three-way join and distinguishes a local reading from
whole-bill claims. It supplies no cover inheritance, neighboring-page style,
identity certification, unseen evaluation permission, or training approval.

An unpaired or failed comparison cannot supply an exact page role. The local
observation can still supply one if its native citations and independently
staged page function agree. An explicit contradiction keeps the page in
review. A competing identifier elsewhere only limits packet use. In
particular, terms can carry an identifier and two bills may share stationery.
"""

from __future__ import annotations

from scripts.r38_supervision.store import address, check, encode, sha

_ROLES = {
    "F": {"cover_bl"},
    "R": {"continuation_rider", "hybrid_rider"},
    "L": {"legal_terms"},
}
_LANES = {
    "development": "development",
    "boundary_review": "known_form",
    "sparse_review": "sparse_review",
}
_WARN = {
    "partial_reads",
    "sequence_only",
    "reader_failed",
    "exposed",
    "repeated_raster",
    "competing_bill_values",
    "non_ocean_review",
}


def _bind(p, packet, link):
    """Programming errors, protected inputs and stale joins are fatal."""
    split = p["split_binding"]
    disposition = split["disposition"]
    ref = p["native_ref"]
    check(
        p["use"] == split["use"] == packet["use"] == "bill"
        and p["split"] == split["split"] == packet["split"] in ("train", "expansion")
        and disposition == packet["disposition"]
        and disposition in _LANES
        and split["development_eligible"] is (disposition == "development")
        and split["split_group_id"]
        and split["isolation_group_id"]
        and p["raster_only"]
        is p["training_approved"]
        is split["training_approved"]
        is packet["training_approved"]
        is packet["identity_certified"]
        is link["loss_mask"]
        is link["training_approved"]
        is link["reuse_approved"]
        is False,
        "Ineligible packet scope",
    )
    limits = set(packet["restrictions"])
    expected = set() if disposition == "development" else {"disposition:" + disposition}
    check(
        limits - _WARN == expected
        and packet["restrictions"] == link["limits"]
        and packet["scope"] == ("exposed" if "exposed" in limits else disposition)
        and (p["stratum"] != "exposed" or "exposed" in limits),
        "Unverified or contradictory packet scope",
    )
    j = p["page_index"]
    pages = packet["pages"]
    check(type(j) is int and 0 <= j < len(pages) == p["n_pages"], "Invalid logical page")
    page = pages[j]
    bill = link["bill"]
    check(
        address(split)
        == address(ref)
        == address(link)
        == (p["source_sha256"], p["source_page_index"])
        == (page["source_sha256"], page["source_page_index"])
        and link["owner"]
        == split["owner"]
        == [pages[0]["source_sha256"], pages[0]["source_page_index"]]
        and p["pdf_id"] == ref["pdf_id"] == packet["pdf_id"]
        and p["raster_sha256"] == ref["raster_sha256"]
        and page["page_index"] == ref["logical_index"] == j
        and page["artwork"] == "primary"
        and page["role"] == p["role"] == split["role"] == link["role"] in _ROLES
        and (j == 0) == (p["role"] == "F")
        and page["local_role"] == p["page_role"]
        and page["stage_status"] == p["stage_status"]
        and bool(p["reader_errors"]) == (p["stage_status"] == "reader_failed")
        and page["identity_support"] == bill["packet_identity"]
        and page["role_support"] == bill["packet_role"]
        and p["proposal_sha256"]
        == link["proposal_sha256"]
        == page["proposal_sha256"]
        == sha(encode({k: v for k, v in p.items() if k != "proposal_sha256"})),
        "Detached packet observation",
    )
    return page, limits


def _cited(p, field):
    proof = p["reader_evidence"][field]
    return (
        p["masks"]["controls"][field] == "proposed"
        and proof is not None
        and bool(proof["line_ids"])
        and bool(proof["observation"].strip())
    )


def _local(p, page, limits, blocks, warnings):
    role = p["page_role"]
    if (
        role == "other"
        or page["pair_role"] == "other"
        or p["transport"] in {"road", "air", "other"}
    ):
        blocks.add("scope_or_transport")
    elif p["transport"] != "ocean" or not _cited(p, "transport"):
        if p["role"] == "F" or "non_ocean_review" in limits:
            blocks.add("unresolved_transport")
        else:
            warnings.add("unresolved_transport")
    if "non_ocean_ocr_cue" in p["review_reasons"]:
        warnings.add("non_ocean_ocr_cue")

    if role not in _ROLES[p["role"]]:
        blocks.add("mis_staged_page" if role else "page_role_evidence")
    if (
        not _cited(p, "page_role")
        or page["local_line_ids"] != p["reader_evidence"]["page_role"]["line_ids"]
    ):
        blocks.add("page_role_evidence")
    if page["same_shipment"] is False:
        blocks.add("different_shipment_claim")
    if page["relationship"] == "repeat" or "no_distinct_body_entry" in page["reasons"]:
        blocks.add("possible_copy")
    if "entered_cargo_on_terms" in page["reasons"]:
        blocks.add("entered_cargo_on_terms")
    # A missing read cannot disagree with local evidence. In contrast,
    # resolving a disagreement by choosing the local subtype would invent a
    # precise conditioning label (e.g. hybrid vs continuation).
    if (
        page["role_support"] == "unresolved"
        and p["role"] != "F"
        and ("no_pair_read" in page["reasons"] or "pair_read_failed" in page["reasons"])
    ):
        check(
            page["pair_role"] is page["relationship"] is page["same_shipment"] is None,
            "Comparison claim despite missing pair",
        )
        if not blocks:
            warnings.add("page_local_role_only")
    elif page["page_role"] != role or page["pair_role"] not in (None, role):
        blocks.add("page_role_evidence")


def analyze(p, packet, link):
    """Consume one sealed individual read, its packet and verified_packet row.

    blocks concerns this scope gate only. A non-null page_role still needs to
    clear the caller's independent semantic review. Preserve the membership
    lane and exposure flags outside this function. Do not feed claims to a
    blind reader or treat any page's positive evidence as another's controls.
    """
    page, limits = _bind(p, packet, link)
    blocks = set()
    warnings = {"packet_" + x for x in limits & _WARN}
    if p["reader_errors"]:
        blocks.add("reader_errors")
    else:
        _local(p, page, limits, blocks, warnings)
    if page["identity_support"] == "conflict":
        warnings.add("conflicting_membership")
    if "different_bill_citation" in link["bill"]["reasons"]:
        warnings.add("different_bill_citation")
    if "pair_read_failed" in page["reasons"]:
        warnings.add("pair_read_failed")
    lane = _LANES[packet["disposition"]]
    if lane != "development":
        warnings.add("lane_" + lane)
    return dict(
        blocks=sorted(blocks),
        warnings=sorted(warnings),
        page_role=None if blocks else p["page_role"],
        annotation_lane=lane,
        identity_certified=False,
        inheritance_allowed=False,
        unseen_evaluation_allowed=False,
        transfer_approved=False,
        training_approved=False,
        reuse_approved=False,
    )
