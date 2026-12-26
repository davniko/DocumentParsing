"""Page-local positive freight control for an already issued charges grid.

The observation means this sheet has a dedicated table with printed freight
headings. Its body can be blank. A payment mention, cargo rate, single label
or another page's table is insufficient. Neither absence, a column split nor
any other page or packet attribute is granted here.
"""

from scripts.r38_refine import (
    allocation_support,
    attribute_identity,
    attribute_targets,
    cell_objections,
    local_controls,
    page_controls,
    page_scope,
    rejected_attributes,
    track_scope,
)
from scripts.r38_supervision.store import check, encode, sha

from .claims import Claim

_FIELD = "has_freight_table"
_HEADER = dict(
    semantic_role="freight_charges",
    region_kind="freight_table",
    static_chrome_kind="freight_col_hdrs",
)


def _used(data):
    return [
        i
        for i, t in enumerate(data["tables"]["freight"])
        if t["values"]["used"] is True and t["mask"]["used"] is True
    ]


def _scope(p, m, o, role, stable):
    # Page function was independently issued on this very sheet. A disputed
    # auxiliary citation cannot prove anything here. Keep it out of both
    # supporting sets, and never relax the grid's own citation requirements.
    frame = o["local"]["controls"]
    paired = m["semantic"]["page_role"]
    cited = frame["evidence"]["page_role"]
    if (
        p["role"] not in ("F", "R")
        or role not in page_scope._ROLES[p["role"]]
        or not (
            role
            == p["page_role"]
            == o["scope"]["page_role"]
            == frame["controls"]["page_role"]
            == paired["first"]
            == paired["second"]
        )
        or paired["status"] != "matched_proposal"
        or cited["source"] != page_controls._SHEETS[p["role"]]
        or cited["comparison"] != paired["status"]
        or not page_scope._cited(p, "page_role")
        or cited["local_ids"] != p["reader_evidence"]["page_role"]["line_ids"]
        or o["scope"]["blocks"]
        or frame["blocks"]
        or m["targeted"] is not None
        or p["transport"] != "ocean"
        or p[_FIELD] is not True
        or frame["controls"][_FIELD] is not True
        or frame["evidence"][_FIELD]["source"] != "verified_freight_headers"
        or not page_scope._cited(p, _FIELD)
    ):
        return None
    evidence = {}
    native = {s["native_idx"] for s in m["semantic"]["spans"]}
    for name in ("page_role", "transport"):
        ids = attribute_identity._ids(p, name)
        if not page_scope._cited(p, name) or not ids <= native or not ids & stable:
            return None
        evidence[name] = dict(retained=sorted(ids & stable), excluded=sorted(ids - stable))
    return evidence


def _header(p, m, decision, rid, data, final):
    """Require the same whole printed band on the issue and both blind readings."""
    i = next(i for i, r in enumerate(p["regions"]) if r["id"] == rid)
    h, q, cell = p["regions"][i], m["semantic"]["regions"][i], decision["regions"][i]
    check(q["region_id"] == cell["id"] == rid, "Detached freight readings")
    t = decision["tables"]["freight"]
    groups = h["table_column_headers"]
    ids = {j for g in groups for j in g}
    if (
        not ids
        or not h["table_columns_resolved"]
        or any(h[k] != v for k, v in _HEADER.items())
        or any(q["fields"][k] != "matched_proposal" for k in ("semantic_role", "region_kind"))
        or set(h["static_line_ids"]) != ids
        or any(h[k + "_line_ids"] for k in ("clerk", "mixed", "unresolved"))
        or decision[_FIELD] is not True
        or t["present"] is not True
        or t["headings"] is not True
        or t["region_id"] not in (None, rid)
        or not ids <= set(t["line_ids"])
        or cell["basis"] != "fixed"
        or cell["static_chrome_kind"] != _HEADER["static_chrome_kind"]
        or set(cell["line_ids"]) != ids
        or any(ids.intersection(c["line_ids"]) for c in decision["regions"] if c["id"] != rid)
        or any(
            ids.intersection(v["line_ids"]) for k, v in decision["tables"].items() if k != "freight"
        )
    ):
        return None
    for target in (data, final):
        tok = target["regions"][target["region_order"].index(rid)]
        if any(tok["values"][k] != v or tok["mask"][k] is not True for k, v in _HEADER.items()):
            return None
        if _used(target) != list(range(len(groups))) or len(groups) < 2:
            return None
    # The direct reader may affirm the headings but abstain on partitioning
    # them. Only accept that if the complete fixed band above agrees exactly.
    if t["groups"] is None and t["region_id"] is None:
        return "whole_band"
    if t["groups"] == groups and t["region_id"] == rid:
        return "ordered_groups"
    return None


def claims(page):
    """Read authenticated v1 inputs only. No claim may depend on another v2 grant."""
    if page.ml is None:
        return
    final = page.ml["targets"]
    c = final["conditioning"]
    role = c["values"]["page_role"]
    if (
        c["values"][_FIELD] is not None
        or c["mask"][_FIELD] is not False
        or role is None
        or c["mask"]["page_role"] is not True
        or len(_used(final)) < 2
        or page.local_index["scope"] != "local"
    ):
        return
    p, m, o = page.proposal, page.measurement, page.observation
    data, proof = page.local["targets"], page.local_trace["proof"]
    excluded, tracks = set(proof["erased"]), set(proof["erased_tracks"])
    check(
        page.ml["field_supervision_approved"] is True
        and page.ml["joint_conditioning_approved"] is page.ml["training_approved"] is False
        and proof["target_sha256"] == sha(encode(data))
        and proof["controls"]["proposal_sha256"] == p["proposal_sha256"]
        and data["conditioning"]["values"]["page_role"] == role
        and data["conditioning"]["mask"]["page_role"] is True
        and data["conditioning"]["values"][_FIELD] is None
        and data["conditioning"]["mask"][_FIELD] is False
        and local_controls.expected(data, proof["controls"], excluded, tracks, role)
        == data["conditioning"]["values"],
        "Detached local freight control",
    )
    report = proof["tables"]
    check(
        report == track_scope.analyze(p, m, o, attribute=page.attribute),
        "Changed freight restrictions",
    )
    decision, _, _ = attribute_targets.decide(p, o, page.attribute)
    source = o["local"]["columns"]["tables"]["freight"]
    rid = source["header_id"]
    if (
        not decision
        or decision["missing"] != []
        or proof["masked_role"]
        or proof.get("function")
        or "maritime" in proof
        or {"page_objections", "localized_objections"} & proof["cells"].keys()
        or "freight" in tracks
        or report["tracks"]["freight"]["blocked"]
        or _FIELD in report["withheld_conditioning"]
        or source["status"] != "supported_groups"
        or rid in rejected_attributes.conflicts(o)[0]
    ):
        return
    history = cell_objections.conflicts(o)
    if history and (
        history["withhold_page_role"]
        or history["page_role_conflict"]
        or rid in history["blocked_regions"]
        or rid in history["withheld_fields"]
    ):
        return
    band = _header(p, m, decision, rid, data, final)
    if not band:
        return
    frame = allocation_support.prepare(p, m, o, page.manifest, data, proof, page.native)
    if rid not in frame.eligible or rid not in frame.centers:
        return
    wall = proof.get("wall")
    alt = wall["alternate"] if wall and wall["resolved"] else o["alternate"]
    if not frame.moved:
        alt = None
    elif (
        "freight" in alt["invalidations"]["tables"]
        or _FIELD in alt["invalidations"]["conditioning"]
    ):
        return
    rows = {name: data["regions"][i] for i, name in enumerate(data["region_order"])}
    unsafe, stable, clean = local_controls._dependencies(p, m, o, rows, excluded, alt)
    scope = _scope(p, m, o, role, stable)
    if not scope:
        return
    witness = local_controls._freight(p, m, o, page.native, data, rows, unsafe, clean, decision)
    if witness:
        yield Claim(
            ("control", _FIELD),
            True,
            "local_printed_charges_grid",
            dict(
                **witness,
                scope=scope,
                header_agreement=band,
                first_citations=sorted(attribute_identity._ids(p, _FIELD)),
                blind_citations=sorted(decision["tables"]["freight"]["line_ids"]),
            ),
        )
