"""Independent cells on a verified later sheet with a compound elsewhere.

The original page classifications and staging remain unchanged. A later-sheet
witness can establish the domain without settling that conflict or granting
a global target. This path requires the two cell readings, complete attributed
intervals, a separate placement check against all proposals and detections,
then physical isolation with every other candidate removed. No table actor,
compound, repeated role, blank box or source text is recovered.
"""

from __future__ import annotations

import sys

import numpy as np

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    allocation_support,
    attribute_style,
    cardinality,
    component_scope,
    defect_scope,
    independent_boxes,
    local_isolation,
    ml_boxes,
    page_resolution,
    resolution,
    verified_columns,
)


def modules():
    return [
        sys.modules[__name__],
        *independent_boxes.modules(),
        *ml_boxes.modules(),
        *attribute_style.modules(),
        resolution,
        resolution.evidence,
        verified_columns,
    ]


# resolution._span_state distinguishes an issuer from other fixed ink
# and a generated counter, status or notice from other entered material.
# An interval boundary can differ only if the underlying classes agree
# at every nonblank position. No fixed/entered contradiction is accepted.
_COMPATIBLE = {
    "different_boundaries",
    "issuer_specific",
    *("variable:" + kind for kind in resolution._DERIVED),
}
_COMPOUNDS = {"multiple_compounds", "unlocalized_or_core_compound", "compound_table_anchor"}


def _permitted(p, m, o, row, cells, function):
    if (
        not function
        or p["role"] not in {"R", "L"}
        or function["function"] not in {"continuation", "later_sheet"}
        or (p["role"] == "L" and function["function"] != "later_sheet")
        or not cells["blockers"]
        or set(cells["blockers"]) - _COMPOUNDS
        or not {"instance_compound", "attribute_compound"}.intersection(cells["local_only_reasons"])
        or not any("compound" in reasons for reasons in cells["reasons"].values())
        or m["targeted"]
        or m["comparison_derivation"] is not None
        or p["stratum"] in {"exposed", "sparse_review"}
        or p["transport"] != "ocean"
        or p["reader_errors"]
        or p["page_index"] <= 0
        or (o["alternate"] and o["alternate"]["changes"])
        or set(o["scope"]["warnings"]) - {"lane_known_form", "packet_sequence_only"}
        or set(row["warnings"]) & defect_scope._UNSAFE
    ):
        return False
    roles = {function[k] for k in ("local_role", "cell_role", "pair_role")}
    allowed = page_resolution._RIDERS | ({"legal_terms"} if p["role"] == "L" else set())
    retired = set(function["remove_blocks"])
    return (
        roles <= allowed
        and "page_role_evidence" in retired
        and retired <= page_resolution._ROLE
        and set(o["scope"]["blocks"]) <= retired
        and function["evidence"]["identity_support"] == "bill_field_match"
        and m["semantic"]["page_role"]["status"] in {"matched_proposal", "disputed"}
    )


def _bound(p, m, o, row, function, cell):
    key = address(row)
    refs = m["semantic"]["refs"]
    check(
        address(function) == address(m) == address(o) == address(refs) == key
        and function["stage"] == p["role"] == row["role"]
        and function["annotation_lane"]
        == row["annotation_lane"]
        == o["annotation_lane"]
        in {"development", "known_form"}
        and function["proposal_sha256"] == p["proposal_sha256"] == row["proposal_sha256"]
        and function["local_role"] == p["page_role"]
        and function["cell_role"] == m["semantic"]["page_role"]["second"]
        and function["pair_call_id"] is not None
        and all(
            function[k] is False
            for k in (
                "training_approved",
                "transfer_approved",
                "reuse_approved",
                "identity_certified",
                "loss_mask",
            )
        )
        and refs["call_id"] == cell["call_id"] == row["review_call_id"]
        and refs["review_sha256"] == sha(encode(cell))
        and row["measurement"]["sha256"] == sha(encode(m))
        and row["observation"]["sha256"] == sha(encode(o))
        and row["route"] == "review"
        and row["source_decision"] == "bill_measured"
        and not row["annotation_holds"]
        and row["training_approved"] is row["transfer_approved"] is False,
        "Unbound later component evidence",
    )


def _kind(r, q, p, local, i):
    second = q["second"]
    if (
        not second
        or second["instance"] != "primary"
        or second["peer"] is not None
        or q["first_same_role"]
        or q["second_same_role"]
        or r["semantic_role"] in cardinality.CORE | cardinality.ANCHORS
        or r["table_column_headers"]
        or not r["table_columns_resolved"]
        or any("vector_conflict" in e for e in r["edge_details"].values())
        or set(r["ownership_confidence_mask"].values()) != {"proposed"}
        or local["owners"]["captions"][i].get("incoming_disputes")
        or any(
            "distinct_group" in (local[h]["regions"][i]["proof"] or {}) for h in ("fill", "chrome")
        )
        or not all(
            r[k] and r[k] == second[k] and q["fields"][k] == "matched_proposal"
            for k in ("semantic_role", "region_kind", "orientation")
        )
    ):
        return False
    # Projection marks a whole canonical slot unresolved for *any* missing
    # attribute. Mixed captions can have no whole-line height. Preserve that
    # uncertainty unless local A4 evidence independently supplies the height.
    missing = {
        v for v in p["review_reasons"] if v.startswith(r["id"] + ":") and v.endswith(":unknown")
    }
    reasons = set(q["reasons"])
    if q["canonical_mask"] == "proposed":
        return not missing and reasons <= _COMPATIBLE
    return (
        q["canonical_mask"] == "unresolved"
        and r["caption_h_norm"] is None
        and missing == {r["id"] + ":caption_h_norm:unknown"}
        and "unresolved_canonical_slot" in reasons
        and reasons - {"unresolved_canonical_slot"} <= _COMPATIBLE
    )


def _confirmed(a, span):
    b = span["second"]
    return (
        b
        and span["first"]["region_id"] == b["region_id"] == a["region_id"]
        and span["placement_status"] == "matched_proposal"
        and span["ownership_status"] in {"matched_proposal", "candidate"}
        and span["ownership_status"] == resolution._span_state(span["first"], b, True)
        and a["layout_supported"]
        and not a["reasons"]
        and a["kind"] == b["kind"] != "unresolved"
    )


def _direct(r, atoms, claim):
    """A third observation, if present, must support this same physical unit.

    The attribute reader normally cites representative IDs. Require the
    complete assignment here. Never use its chrome decision to pick a role.
    """
    fixed = any(a["kind"] in {"fixed", "issuer"} for a in atoms)
    entered = any(a["kind"] not in {"fixed", "issuer"} for a in atoms)
    if fixed and entered:
        expected = {"mixed"}
    elif fixed:
        expected = {"fixed", "issuer"}
    else:
        expected = {"entry_only"} if all(a["kind"] == "entry" for a in atoms) else set()
    return (
        claim["id"] == r["id"]
        and claim["basis"] in expected
        and sorted(claim["line_ids"]) == sorted({a["native_idx"] for a in atoms})
        and all(r[k] and r[k] == claim[k] for k in ("static_chrome_kind", "caption_placement"))
    )


def _candidates(p, m, o, page, cells, decision):
    base = local_isolation._bind(p, m, o, page)
    boxes = np.asarray([o["screen"]["boxes"][rid] for rid in base.index])
    refs = ml_boxes._compartments(m, base.extent)
    supported, contested = allocation_support._placements(m, base)
    eligible = independent_boxes._unlinked(p, m, o, decision) & supported.keys()
    eligible.difference_update(
        contested, m["allocation"]["allocation_px"], component_scope.disputed_types(o)
    )
    for key in ("blocked_regions", "disputed_roles", "disputed_kinds", "unknown_slots"):
        eligible.difference_update(cells[key])
    unsafe = set(p["diagnostics"]["conflicting_native_ids"])
    unsafe.update(
        t["native_idx"] for t in m["typography"]["lines"] if t["pdf_status"] == "text_disagrees"
    )
    unsafe.update(
        t["native_idx"]
        for t in m["variation"]["evidence"]
        if "ocr_disagreement" in t["peer_group_counts"]
    )
    owners = o["local"]["owners"]
    groups = verified_columns._atoms(m, owners, page)
    semantic = m["semantic"]
    accepted = {}
    for rid in sorted(eligible):
        i = base.index[rid]
        r, q = p["regions"][i], semantic["regions"][i]
        ids = base.own[i]
        if (
            not ids
            or not unsafe.isdisjoint(ids)
            or not _kind(r, q, p, o["local"], i)
            or not np.array_equal(boxes[i], base.rects[i] / base.extent)
            or not independent_boxes._isolated(base, i, boxes, refs)
        ):
            continue
        atom_ids = [j for n in ids for j in groups[n]]
        atoms = [owners["spans"][j] for j in atom_ids]
        if not all(
            a["region_id"] == rid and _confirmed(a, semantic["spans"][a["semantic_index"]])
            for a in atoms
        ):
            continue
        if decision and not _direct(r, atoms, decision["regions"][i]):
            continue
        accepted[rid] = dict(
            region_index=i, native_ids=list(ids), atom_indices=atom_ids, reasons=list(q["reasons"])
        )
    return accepted


def select(s, p, m, o, row, proof, decision):
    """Run only after the caller has independently established the sheet's function."""
    cells, function = proof["cells"], proof.get("function")
    if not _permitted(p, m, o, row, cells, function):
        return cells
    key = address(row)
    review = s.checks.get(key)
    if not review or review["errors"] or not review["decisions"]:
        return cells
    if key in s.attributes and (not decision or decision["missing"] != []):
        return cells
    # A direct objection localizes the veto only. The original two
    # readings and the attribute answer must still confirm each survivor.
    if "instance_compound" not in cells["local_only_reasons"]:
        attribute = s.attributes.get(key)
        if not attribute or not decision:
            return cells
        compounds = {r["id"] for r in decision["regions"] if r["basis"] == "compound"}
        check(
            attribute["call_id"] == row["attribute_call_id"]
            and attribute["decisions"] == decision
            and compounds
            == {rid for rid, reasons in cells["reasons"].items() if "compound" in reasons}
            and compounds
            and compounds <= set(cells["blocked_regions"]),
            "Detached direct compound objection",
        )
    _bound(p, m, o, row, function, review)
    page = s.ev.corpus.page(key)
    if decision and attribute_style.analyze(p, m, o, decision, page)["blocks"]:
        return cells
    # Recreate the two taxonomies from the original independent reads.
    check(
        resolution.analyze(page, p, review, s.ev.history.spans(key, page)) == m["semantic"],
        "Changed later-sheet reading or ownership partition",
    )
    candidates = _candidates(p, m, o, page, cells, decision)
    if not candidates:
        return cells
    veto = {r["id"] for r in p["regions"]} - candidates.keys()
    physical = local_isolation.isolate(p, m, o, page, veto)
    if not candidates.keys() - set(physical["blocked_regions"]):
        return cells
    reasons = {k: cells["reasons"].get(k, ["unconfirmed_later_component"]) for k in sorted(veto)}
    return dict(
        cells,
        blockers=[],
        page_objections=list(cells["blockers"]),
        reasons=reasons,
        blocked_regions=sorted(veto),
        independent_primaries=sorted(candidates),
        later_components=candidates,
    )


def validate(cells, data, lost):
    """No neighbouring slot, page head or condition receives this exception."""
    if "later_components" not in cells:
        return
    witnesses = cells["later_components"]
    active = set(data["region_order"]) - lost
    check(
        active
        and active <= witnesses.keys() == set(cells["independent_primaries"])
        and set(cells["page_objections"]) <= _COMPOUNDS <= component_scope._LOCAL
        and set(cells["blocked_regions"]) == set(data["region_order"]) - witnesses.keys()
        and not any(data["page"]["mask"].values())
        and not any(data["conditioning"]["mask"].values())
        and not any(any(t["mask"].values()) for slots in data["tables"].values() for t in slots),
        "Unbound later-sheet components",
    )
