"""Separate a local printed freight structure from its purpose and page control.

The legacy kind included paying instructions, individual totals and even
non-freight references. Its presence alone proves no grid. Every such kind
is accounted for, including those for which the new readings abstain.
"""

from scripts.r38_refine import masks
from scripts.r38_supervision.store import check

from . import review_evidence as evidence
from .claims import Claim

DIGEST = "7bd8eac3128a8caab332197ee75df08df3673a4bf60d3c935703bba76b2199a9"
STRUCTURE = {"grid": "freight_table", "list": "freight_list", "panel": "freight_panel"}
PURPOSES = {"freight_payable", "freight_totals", "freight_charges"}
LEGACY = "freight_table"
UNSPECIFIED = "freight_unspecified"


def _design(row):
    a, b = row["visual"]
    paid = row["answers"]["freight"]
    if paid["status"] == "answered" and a == b == paid["answer"] and a in STRUCTURE:
        return a
    return None


def _decision(v, design, headings, established):
    """Return a positive local kind or preserve only the observed broad type."""
    role, old = v["semantic_role"], v["region_kind"]
    if old is None and (not established or v["kind_family"] is not None):
        return None
    if role in PURPOSES and design:
        if design == "grid":
            if role == "freight_charges" and headings >= 2:
                return LEGACY
        elif headings < 2:
            return STRUCTURE[design]
    # The historical type was already supplied. Its finer interpretation
    # remains deliberately unknown. Never create it on a previously empty slot.
    return UNSPECIFIED if old == LEGACY else None


def _located(page, rid, first, review, role):
    """New typing requires existing attribution to that printed field."""
    return (
        evidence.isolated(page.observation, review, rid)
        and review["second"]["semantic_role"] == first["semantic_role"] == role
        and bool(first["static_line_ids"])
        and not first["unresolved_line_ids"]
        and evidence.assigned(page.measurement["semantic"]["spans"], rid)
    )


def claims(page, targets):
    prior = {
        rid
        for rid, token in zip(targets["region_order"], targets["regions"], strict=True)
        if token["values"]["region_kind"] == LEGACY
    }
    for row, v in evidence.observations(page, targets, "freight", DIGEST):
        rid = row["rid"]
        first, review = evidence.paired(page, rid)
        old = v["region_kind"]
        check(old is None or old == LEGACY, "Freight review outside its source types")
        prior.discard(rid)
        coords = [v[k] for k in masks.XY]
        box = first["box_norm_canonical"] if None in coords else coords
        check(row["box"] == box, "Changed freight crop")
        headings = len(first["table_column_headers"] or [])
        design = _design(row)
        established = old == LEGACY or _located(page, rid, first, review, v["semantic_role"])
        value = _decision(v, design, headings, established)
        if value is not None and value != old:
            yield Claim(
                ("region", rid, "region_kind"),
                value,
                "freight_structure",
                dict(**evidence.receipt(row), headings=headings, agreed=design),
            )
    check(not prior, "Unreviewed legacy freight classification")


def verify(page, targets, event):
    """Check incoming structure evidence without granting a page-wide absence."""
    _, rid, _ = event["path"]
    w = event["witness"]
    row = evidence.bound(page, rid, w, "freight", DIGEST)
    old, kind = event["before"], event["after"]
    v = targets["regions"][targets["region_order"].index(rid)]["values"]
    region, review = evidence.paired(page, rid)
    check(
        w["agreed"] == _design(row)
        and w["headings"] == len(region["table_column_headers"] or [])
        and old in (None, LEGACY)
        and kind == v["region_kind"],
        "Changed regional freight evidence",
    )
    if kind == UNSPECIFIED:
        check(old == LEGACY, "Unsupported broad freight kind")
    else:
        check(
            w["agreed"] in ("panel", "list")
            and STRUCTURE[w["agreed"]] == kind
            and w["headings"] < 2
            and v["semantic_role"] in PURPOSES
            and (old == LEGACY or _located(page, rid, region, review, v["semantic_role"])),
            "Unsupported local panel",
        )


def verify_retained(page, targets):
    """Unchanged grid tokens have no change event. Verify their positive evidence too."""
    for rid, token in zip(targets["region_order"], targets["regions"], strict=True):
        v = token["values"]
        if v["region_kind"] != LEGACY:
            continue
        row = evidence._load("freight", DIGEST)[page.key][rid]
        region, _ = evidence.paired(page, rid)
        check(
            row["raster_sha256"] == page.manifest["raster_sha256"]
            and row["proposal_sha256"] == page.manifest["proposal_sha256"]
            and v["semantic_role"] == "freight_charges"
            and _design(row) == "grid"
            and len(region["table_column_headers"] or []) >= 2,
            "Missing proof for retained charges grid",
        )
