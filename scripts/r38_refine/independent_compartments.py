"""ML-only coordinates for a physically witnessed, categorically disputed cell.

A role or visual kind disagreement creates an unknown slot. On a component
page the local reader erases that slot entirely. Keep the erasure in force.
This view may record just the four *independently observed* positions. It
does not identify the slot, interpret its contents, or repair surrounding
cells, tables or page controls.
"""

from __future__ import annotations

import sys

import numpy as np

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    allocation_support,
    attribute_chrome,
    attribute_tables,
    attribute_targets,
    cardinality,
    component_scope,
    geometry_checks,
    independent_boxes,
    local_isolation,
    masks,
    ml_boxes,
    verified_columns,
    verified_rules,
)

_OBJECTIONS = ["not_confirmed_primary", "unconfirmed_type"]
_CATEGORIES = {"region_kind": "disputed_kinds", "semantic_role": "disputed_roles"}


def modules():
    return [
        sys.modules[__name__],
        component_scope,
        verified_columns,
        attribute_tables,
        *attribute_chrome.modules(),
        *independent_boxes.modules(),
        *local_isolation.modules(),
    ]


def _bound(p, m, o, row, data, proof, review, page):
    """The allocation reader already bound the page. Bind the local erasure too."""
    check(
        address(p["native_ref"])
        == address(row)
        == address(m)
        == address(o)
        == (page["source_sha256"], page["source_page_index"])
        and p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        == row["proposal_sha256"]
        and row["raster_sha256"] == p["raster_sha256"] == page["raster_sha256"]
        and row["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and row["review_call_id"] == m["semantic"]["refs"]["call_id"]
        and row["attribute_call_id"] == (review["call_id"] if review else None)
        and proof["physical"]
        and all(t["proposal_sha256"] == p["proposal_sha256"] for t in proof["physical"])
        and proof["target_sha256"] == sha(encode(data))
        and row["source_decision"] == "bill_measured"
        and row["role"] == p["role"] == page["role"] == "F"
        and row["split"] == p["split"] == page["split"] in ("train", "expansion")
        and row["use"] == p["use"] == page["use"] == "bill"
        and row["annotation_lane"] == m["annotation_lane"] in {"development", "known_form"}
        and row["route"] == "review"
        and not row["annotation_holds"]
        and p["stratum"] not in {"exposed", "sparse_review"}
        and row["training_approved"] is row["transfer_approved"] is False
        and not any(data["conditioning"]["mask"].values())
        and not any(any(s["mask"].values()) for slots in data["tables"].values() for s in slots),
        "Detached compartment scope",
    )


def _disputed(r, q, i, cells):
    """A positive primary in both partitions. No other uncertainty is cleared."""
    rid = r["id"]
    a, b = q["first"], q["second"]
    if (
        not b
        or b["instance"] != "primary"
        or b["peer"] is not None
        or q["status"] != "disputed"
        or q["canonical_mask"] != "proposed"
        or q["canonical_slot"] != i
        or q["first_same_role"]
        or q["second_same_role"]
        or q["fields"]["orientation"] != "matched_proposal"
        or not (r["orientation"] == a["orientation"] == b["orientation"] == "horizontal")
        or r["table_column_headers"]
        or set(r["ownership_confidence_mask"].values()) != {"proposed"}
        or r["static_chrome_kind"] in attribute_tables._HEADER.values()
        or {a["semantic_role"], b["semantic_role"]}
        & (cardinality.CORE | cardinality.ANCHORS | {"margin_sidebar"})
        or {a["region_kind"], b["region_kind"]}
        & (verified_columns._TABLE_KINDS | {"margin_sidebar"})
    ):
        return None
    disputed = []
    for field, names in _CATEGORIES.items():
        if not (a[field] and b[field] and a[field] == r[field]):
            return None
        differs = a[field] != b[field]
        if (rid in cells[names]) != differs or q["fields"][field] != (
            "disputed" if differs else "matched_proposal"
        ):
            return None
        if differs:
            disputed.append(field)
    if len(disputed) != 1:
        return None
    field = disputed[0]
    # Rereading fixed print as issuer print is compatible with allocation.
    reason = field + ":disputed"
    if not {reason} <= set(q["reasons"]) <= {reason, "issuer_specific"}:
        return None
    return field


def _owners(r, i, local, decision):
    rid = r["id"]
    if local["owners"]["captions"][i].get("incoming_disputes"):
        return False
    for head in ("fill", "chrome"):
        proof = local[head]["regions"][i]["proof"]
        if proof and "distinct_group" in proof:
            return False
    own = {int(v) for v in r["ownership_confidence_mask"]}
    atoms = [s for s in local["owners"]["spans"] if s["region_id"] == rid]
    if (
        not own
        or {s["native_idx"] for s in atoms} != own
        or not all(
            s["layout_supported"]
            and not s["reasons"]
            and s["basis"] == "reread"
            and s["kind"] in {"entry", "fixed", "issuer"}
            for s in atoms
        )
    ):
        return False
    if decision:
        me = decision["regions"][i]
        return bool(
            me["basis"] in ("fixed", "mixed", "issuer")
            and me["line_ids"]
            and set(me["line_ids"]) <= own
            and me["static_chrome_kind"] not in attribute_tables._HEADER.values()
            and not attribute_chrome._conflicts(r, me)
        )
    return True


def _disconnected(p, m, o, row, proof, base, frame, candidates):
    # No incidence at all in the physical graph, across raw, measured and
    # final frames. Even a hidden peer is a veto, never positive support.
    start = local_isolation._post(base, m["allocation"], o["screen"])
    final, moved = allocation_support._frame(base, p, m, o, row, proof)
    check(
        moved == frame.moved
        and all(
            np.array_equal(final[i] / base.extent, frame.boxes[rid])
            for rid, i in base.index.items()
        ),
        "Detached compartment frame",
    )
    adj = local_isolation._interactions(base, start, final)
    free = {rid for rid in candidates if not adj[base.index[rid]].any()}
    cuts = verified_rules._cuts(m, p, p["deskew_wh"])
    if free:
        for a, b, _ in local_isolation._dependencies(p, m, o, base, cuts, start, final):
            free.difference_update((a, b))
    return free, cuts


def _walls(base, i, p, m, o, cuts, erased):
    observed = o["local"]["rules"]["regions"][i]
    actual = verified_rules._region(i, m, p, p["deskew_wh"], cuts)
    check(observed == actual, "Detached compartment edges")
    statuses = []
    for j, s in enumerate(masks.SIDES):
        e = actual["edges"][s]
        if (
            e["status"] not in ("pdf_and_raster", "paired_raster")
            or not e["coordinate_mask"]
            or "shared_wall" in e["proof"]
            or e["center_px"] != base.rects[i, j]
        ):
            return None
        statuses.append(e["status"])
    snaps = independent_boxes._snaps(base, i, m, o, (), erased)
    if snaps is None:
        return None
    return dict(walls=statuses, snapped_sides=snaps)


def analyze(p, m, o, row, data, proof, review, page, *, frame):
    """Read an authenticated allocation frame. Never repair a type or an edge."""
    if (
        not proof
        or p["role"] != "F"
        or "function" in proof
        or "maritime" in proof
        or not proof["masked_role"]
        or m["targeted"]
        or p["reader_errors"]
        or p["transport"] != "ocean"
        or p["page_index"] != 0
        or m["semantic"]["page_role"]["status"] != "matched_proposal"
    ):
        return {}
    cells = proof["cells"]
    if (
        cells["blockers"]
        or "localized_objections" in cells
        or "later_components" in cells
        or not cells.get("page_objections")
        or set(cells["page_objections"]) - component_scope._LOCAL
    ):
        return {}
    tables = proof["tables"]
    erased = set(proof["erased"])
    wanted = erased & set(cells["blocked_regions"]) & set(cells["unknown_slots"])
    wanted.difference_update(
        cells["independent_primaries"],
        tables["blocked_regions"],
        frame.moved,
        frame.eligible,
        m["allocation"]["allocation_px"],
    )
    for track in tables["tracks"].values():
        wanted.difference_update(track["region_ids"])
    wanted = {
        r
        for r in wanted
        if cells["reasons"][r] == _OBJECTIONS
        and all(step["reasons"][r] == [{"reason": "requested"}] for step in proof["physical"])
    }
    if not wanted:
        return {}
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    if blocks - {"attribute_compound"} or (review and (not decision or decision["missing"] != [])):
        return {}
    if decision and any(
        c["basis"] == "compound"
        and (c["id"] not in erased or "compound" not in cells["reasons"].get(c["id"], ()))
        for c in decision["regions"]
    ):
        return {}
    disputed = {}
    for i, r in enumerate(p["regions"]):
        rid = r["id"]
        if rid not in wanted:
            continue
        q = m["semantic"]["regions"][i]
        check(q["region_id"] == rid, "Misordered compartment claim")
        field = _disputed(r, q, i, cells)
        if (
            field
            and _owners(r, i, o["local"], decision)
            and all(
                e["status"] in ("pdf_and_raster", "paired_raster")
                and "shared_wall" not in e["proof"]
                for e in o["local"]["rules"]["regions"][i]["edges"].values()
            )
        ):
            disputed[rid] = field
    if not disputed:
        return {}
    _bound(p, m, o, row, data, proof, review, page)
    base = geometry_checks.Baseline(page, p)
    supported, contested = allocation_support._placements(m, base)
    candidates = (
        disputed.keys()
        & independent_boxes._unlinked(p, m, o, decision)
        & supported.keys() - contested
    )
    if not candidates:
        return {}
    derived = m["comparison_derivation"]
    if derived is not None:
        # Cargo abstention reconciliation does not establish a placement.
        check(
            derived["reason"] == "same_whole_line_abstained_twice"
            and derived["training_approved"] is False,
            "Unrecognized derived comparison",
        )
        candidates = {
            rid
            for rid in candidates
            if not set(base.own[base.index[rid]]).intersection(derived["lines"])
        }
        if not candidates:
            return {}
    slots = dict(
        zip(data["region_order"], data["regions"][: len(data["region_order"])], strict=True)
    )
    check(
        slots.keys() == frame.boxes.keys() == base.index.keys()
        and len(slots) == len(data["region_order"]),
        "Detached compartment slots",
    )
    rects = np.asarray([frame.boxes[rid] for rid in base.index])
    references = ml_boxes._compartments(m, base.extent)
    free, cuts = _disconnected(p, m, o, row, proof, base, frame, candidates)
    out = {}
    for rid in sorted(free):
        i = base.index[rid]
        r = base.regions[i]
        check(
            not any(slots[rid]["mask"].values())
            and all(v is None for v in slots[rid]["values"].values()),
            "Compartment slot is not empty",
        )
        if (
            not np.array_equal(rects[i], base.rects[i] / base.extent)
            or frame.boxes[rid] != r["box_norm_canonical"]
            or frame.boxes[rid] != o["screen"]["boxes"][rid]
            or set(base.own[i]).intersection(p["diagnostics"]["conflicting_native_ids"])
            or not independent_boxes._isolated(base, i, rects, references)
        ):
            continue
        walls = _walls(base, i, p, m, o, cuts, erased)
        if walls is None:
            continue
        out[rid] = dict(
            source="independent_geometry",
            reason="independently_measured_compartment",
            coordinates=dict(zip(masks.XY, frame.boxes[rid], strict=True)),
            evidence=dict(
                native_ids=base.own[i],
                prior_veto="category_dispute",
                disputed_field=disputed[rid],
                region_index=i,
                attribute_line_ids=decision["regions"][i]["line_ids"] if decision else None,
                **walls,
            ),
        )
    return out
