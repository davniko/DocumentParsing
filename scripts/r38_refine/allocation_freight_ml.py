"""ML-only evidence for a page without a freight charge schedule.

Called on a sealed allocation release, after the strict table decisions.
Pass 1 explicitly answers the table question. Pass 2 independently classifies
the supplied cells and assigns every native line. Those readers share cell
coordinates. This conditional target is not a second explicit no, does not
prove all cells exist, and grants no inventory or training permission.

Only the joint missing freight flag and seven wholly unknown freight slots
are eligible. The caller applies both together and retains this provenance.
Never use the omitted-role argument for cargo or container tracks.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from itertools import pairwise

from scripts.r38_supervision.store import address, check

from . import allocation_inventory, attribute_tables, attribute_targets, masks, track_scope


def modules():
    return [
        sys.modules[__name__],
        *allocation_inventory.modules(),
        *track_scope.modules(),
        *attribute_tables.modules(),
        attribute_targets,
    ]


def _no(reason):
    return dict(accepted=False, reason=reason, evidence={})


def _restricted(proof):
    if proof is None:
        return False
    return (
        proof["masked_role"]
        or proof.get("function")
        or proof.get("maritime")
        or proof["erased"]
        or proof["erased_tracks"]
        or "secondary" in proof
        or "page_objections" in proof["cells"]
        or "localized_objections" in proof["cells"]
    )


def _payment(r, token, box, atoms, native, rectangles, blind):
    # The broad freight_table family also describes payment instructions.
    # A payment location or a charter clause can have multiple wrapped
    # caption lines, but cannot justify discounting parallel charge columns.
    labels = r["static_line_ids"]
    entries = r["clerk_line_ids"]
    if not (
        labels
        and len(entries) <= 1
        and not r["mixed_line_ids"]
        and not r["unresolved_line_ids"]
        and not r["table_column_headers"]
        and r["table_columns_resolved"]
        and r["orientation"] == "horizontal"
        and r["static_chrome_kind"] == "caption_only"
        and token["static_chrome_kind"] in (None, "caption_only")
        and token["semantic_role"] in (None, "freight_payable")
    ):
        return False
    if blind and (
        blind["static_chrome_kind"] != "caption_only"
        or blind["basis"] != ("mixed" if entries else "fixed")
    ):
        return False
    owned = set(labels + entries)
    for i in owned:
        a = atoms[i]
        if (
            len(a) != 1
            or a[0]["first"]["mask"] != "proposed"
            or a[0]["second"]["kind"] != ("fixed" if i in labels else "entry")
        ):
            return False
    # Shared horizontal extent identifies a stacked caption. One active
    # value can be below or inline, but cannot share the caption's centre.
    if max(native[i][0] for i in labels) >= min(native[i][2] for i in labels):
        return False
    if entries:
        x, y, u, v = native[entries[0]]
        if any((u + x) / 2 <= native[i][2] and (y + v) / 2 <= native[i][3] for i in labels):
            return False
    x, y, u, v = box
    inside = {
        i
        for i, (left, top, right, bottom) in native.items()
        if x <= (left + right) / 2 <= u and y <= (top + bottom) / 2 <= v
    }
    return inside == owned and not any(
        x < z["box_px"][0] and z["box_px"][2] < u and y < z["box_px"][1] and z["box_px"][3] < v
        for z in rectangles
    )


def _inventory(p, m, o, boxes, values, d, page):
    actors, _, owners = track_scope._links(p, m, d)
    if actors["freight"]:
        return _no("charge_anchor")
    native = {i: t["box_deskewed"] for i, t in enumerate(page["ocr_lines"]) if t["text"].strip()}
    cites = attribute_tables._freight_ids(p)
    check(owners.keys() == native.keys() and cites <= owners.keys(), "Missing freight reading")
    if (
        not native
        or p["diagnostics"]["conflicting_native_ids"]
        or o["screen"]["cardinality"]["unresolved_instances"]
    ):
        return _no("incomplete_inventory")
    cells = {c["id"]: c for c in d["regions"]} if d else {}
    if d and any(owners[i] != rid for rid, cell in cells.items() for i in cell["line_ids"]):
        return _no("attribute_placement_conflict")
    atoms = defaultdict(list)
    for a in m["semantic"]["spans"]:
        if not (
            a["placement_status"] == "matched_proposal"
            and a["second"]
            and a["first"]["region_id"] == a["second"]["region_id"]
        ):
            return _no("unconfirmed_assignment")
        atoms[a["native_idx"]].append(a)
    scaled = {
        rid: [x * n for x, n in zip(box, page["deskew_wh"] * 2, strict=True)]
        for rid, box in boxes.items()
    }
    if allocation_inventory._unrepresented(m, o, scaled):
        return _no("unassigned_rectangle")
    payments = []
    broad = []
    for r, s in zip(p["regions"], m["semantic"]["regions"], strict=True):
        rid = r["id"]
        check(
            s["region_id"] == rid
            and s["first"]["semantic_role"] == r["semantic_role"]
            and s["first"]["region_kind"] == r["region_kind"],
            "Detached cell reading",
        )
        q = s["second"]
        if (
            not q
            or q["instance"] not in ("primary", "distinct", "repeat")
            or not q["semantic_role"]
            or not r["semantic_role"]
        ):
            return _no("unresolved_cell")
        v = values[rid]
        cell = cells.get(rid)
        roles = {r["semantic_role"], q["semantic_role"], v["semantic_role"]} - {None}
        if roles.intersection({"freight_charges", "freight_totals"}) or "freight_col_hdrs" in (
            r["static_chrome_kind"],
            v["static_chrome_kind"],
            cell["static_chrome_kind"] if cell else None,
        ):
            return _no("charge_signal")
        is_broad = "freight_table" in (r["region_kind"], q["region_kind"], v["region_kind"])
        if is_broad or "freight_payable" in roles:
            if not (
                roles == {"freight_payable"}
                and _payment(r, v, scaled[rid], atoms, native, m["rules"]["rectangles"], cell)
            ):
                return _no("uncertain_freight_cell")
            payments.append(rid)
            if v["region_kind"] == "freight_table":
                broad.append(rid)
    # A pair of adjacent caption/value columns is compatible with a table.
    # Multiple vertically separate fields are acceptable only if they
    # contain one scalar in total, e.g. charter date and empty advance box.
    if payments and (
        sum(len(r["clerk_line_ids"]) for r in p["regions"] if r["id"] in payments) != 1
        or any(
            a[3] > b[1]
            for a, b in pairwise(sorted((scaled[i] for i in payments), key=lambda q: q[1]))
        )
    ):
        return _no("possible_charge_series")
    return dict(
        accepted=True,
        reason="paired_no_charge_schedule",
        evidence=dict(
            paired_cells=len(values),
            native_lines=len(owners),
            line_ids=sorted(cites),
            payment_ids=payments,
            broad_payment_kind_ids=broad,
            blind_negative=d is not None,
            visual_only_first=not cites,
        ),
    )


def analyze(p, m, o, row, data, proof, review, page, *, strict, merged):
    """Offer a freight negative given two authenticated targets and the strict trace."""
    check(
        address(row)
        == address(o)
        == address(m)
        == address(p["native_ref"])
        == (page["source_sha256"], page["source_page_index"])
        and p["proposal_sha256"]
        == row["proposal_sha256"]
        == o["proposal_sha256"]
        == m["proposal_sha256"]
        and row["source_decision"] == "bill_measured"
        and not row["annotation_holds"]
        and row["use"] == p["use"] == page["use"] == "bill"
        and row["split"] == p["split"] == page["split"] in ("train", "expansion")
        and row["annotation_lane"] == o["annotation_lane"] in ("development", "known_form")
        and row["attribute_call_id"] == (review["call_id"] if review is not None else None)
        and p["stratum"] not in ("exposed", "sparse_review")
        and row["training_approved"] is False
        and p["role"] in ("F", "R", "L"),
        "Detached or restricted freight source",
    )
    if _restricted(proof):
        return _no("restricted_context")
    if (
        p["has_freight_table"] is not False
        or p["freight_columns"] != []
        or p["masks"]["controls"]["has_freight_table"] != "proposed"
        or not p["reader_evidence"]["has_freight_table"]
    ):
        return _no("no_explicit_negative")
    if (
        strict["tables"]["freight"]["start"] is not None
        or strict["has_freight_table"] is not None
        or any(
            t["conditioning"]["values"]["has_freight_table"] is not None
            or any(any(slot["mask"].values()) for slot in t["tables"]["freight"])
            for t in (data, merged)
        )
    ):
        return _no("already_observed")
    status = o["local"]["columns"]["tables"]["freight"]
    if (
        status["status"] != "proposed_empty"
        or p["pixel_audit"]["table_evidence"]["freight"]
        or "freight" in p["pixel_audit"]["internal_header_rules"]
    ):
        return _no("possible_table")
    role = m["semantic"]["page_role"]
    if m["targeted"] or not (
        role["status"] == "matched_proposal"
        and p["page_role"] is not None
        and role["first"]
        == role["second"]
        == p["page_role"]
        == data["conditioning"]["values"]["page_role"]
        == merged["conditioning"]["values"]["page_role"]
    ):
        return _no("unresolved_sheet_context")
    masks.validate(merged)
    check(data["region_order"] == merged["region_order"], "Changed freight region order")
    boxes = allocation_inventory._frame(o, row, data, proof)
    values = {}
    for i, rid in enumerate(merged["region_order"]):
        if not all(any(t["regions"][i]["mask"].values()) for t in (data, merged)):
            return _no("withheld_cell")
        values[rid] = merged["regions"][i]["values"]
    d, blocks, _ = attribute_targets.decide(p, o, review)
    if review is not None and (
        not d
        or blocks
        or not attribute_tables._intact(d)
        or d["tables"]["freight"]["present"] is not False
    ):
        return _no("blind_inventory_veto")
    if d:
        attribute_tables._bind(p, m, o, d, page)
    return _inventory(p, m, o, boxes, values, d, page)
