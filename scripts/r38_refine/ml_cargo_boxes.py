"""Allocation points for independently typed cargo components on disputed covers.

The local grant concerns two region types. Each coordinate set needs *its
own* complete placement, ownership and isolation proof. Neither the regional
frame used by other estimators nor the prior masks change here. A pass cannot
establish a physical border, column, neighboring position or page condition.
"""

from __future__ import annotations

import sys
from dataclasses import replace

import numpy as np

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    allocation_support,
    attribute_chrome,
    cell_history,
    defect_scope,
    geometry_checks,
    independent_boxes,
    local_isolation,
    masks,
    ml_boxes,
    verified_columns,
)


def modules():
    return [
        sys.modules[__name__],
        defect_scope,
        attribute_chrome,
        verified_columns,
        *independent_boxes.modules(),
        *cell_history.modules(),
        *ml_boxes.modules(),
    ]


def _bind(s, p, m, o, row, data, proof, review, page, frame, merged):
    """Consume only authenticated local decisions after allocation_support.prepare.

    The source stream has already verified the full measurement, observation
    and local proof. Rebind the signed review digests here without serializing
    and validating the entire page a second time.
    """
    pair, src = proof["cells"]["cargo_types"], proof["cargo_components"]
    cell = s.checks.get(address(row))
    refs = m["semantic"]["refs"]
    check(
        pair == {src["header"]: "cargo_header", src["body"]: "cargo_canvas"}
        and len(pair) == 2
        and pair.keys() == src["native_ids"].keys()
        and proof["cells"]["page_objections"]
        and proof["masked_role"] is True
        and proof["erased_tracks"] == sorted(masks.TABLES)
        and src["physical"]["blocked_regions"] == proof["erased"]
        and src["prior"] == sorted(set(proof["erased"]) | pair.keys())
        and src["physical"]["proposal_sha256"] == p["proposal_sha256"]
        and not proof.get("function")
        and "maritime" not in proof
        and not m["targeted"]
        and not frame.moved
        and pair.keys().isdisjoint(proof["erased"])
        and pair.keys().isdisjoint(frame.eligible)
        and pair.keys().isdisjoint(frame.centers)
        and proof["target_sha256"] == sha(encode(data))
        and row["role"] == p["role"] == page["role"] == "F"
        and p["transport"] == "ocean"
        and p["page_index"] == 0
        and p["page_role"] == "cover_bl"
        and row["split"] == p["split"] == page["split"] in ("train", "expansion")
        and row["use"] == p["use"] == page["use"] == "bill"
        and row["source_decision"] == "bill_measured"
        and row["route"] == "review"
        and not row["annotation_holds"]
        and row["annotation_lane"] in ("development", "known_form")
        and row["training_approved"] is row["transfer_approved"] is False
        and p["stratum"] not in {"exposed", "sparse_review"}
        and cell
        and review
        and address(row)
        == address(m)
        == address(o)
        == address(cell["binding"])
        == address(review["binding"])
        == (page["source_sha256"], page["source_page_index"])
        and row["proposal_sha256"]
        == p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        == cell["binding"]["proposal_sha256"]
        == review["binding"]["proposal_sha256"]
        and row["review_call_id"] == cell["call_id"] == refs["call_id"]
        and row["attribute_call_id"] == review["call_id"]
        and cell_history.compatible_order(cell, review)
        and not (cell["errors"] or review["errors"])
        and review["decisions"]
        and review["decisions"]["missing"] == []
        and src["cell_review_sha256"] == refs["review_sha256"] == sha(encode(cell))
        and src["attribute_review_sha256"]
        == proof["tables"]["attribute_sha256"]
        == sha(encode(review)),
        "Detached cargo allocation",
    )
    for rid, role in pair.items():
        for targets in (data, merged):
            slot = targets["regions"][targets["region_order"].index(rid)]
            check(
                {k: v for k, v in slot["values"].items() if v is not None}
                == dict(semantic_role=role, region_kind=role),
                "Unexpected field on typed cargo component",
            )
    return verified_columns._atoms(m, o["local"]["owners"], page)


def _agreed(r, i, m, local, direct, own, by_line):
    rid = r["id"]
    q = m["semantic"]["regions"][i]
    check(q["region_id"] == direct["id"] == rid, "Detached cargo decision")
    heading = r["semantic_role"] == "cargo_header"
    expected = "fixed" if heading else "entry"
    if (
        q["canonical_mask"] != "proposed"
        or q["first_same_role"]
        or q["second_same_role"]
        or q["second"]["instance"] != "primary"
        or q["second"]["peer"] is not None
        or any(
            q["fields"][k] != "matched_proposal" or q["second"][k] != r[k]
            for k in ("region_kind", "semantic_role", "orientation")
        )
        or set(r["ownership_confidence_mask"].values()) != {"proposed"}
        or local["owners"]["captions"][i].get("incoming_disputes")
        or any(
            "distinct_group" in (local[k]["regions"][i]["proof"] or {}) for k in ("chrome", "fill")
        )
        or direct["basis"] != ("fixed" if heading else "entry_only")
        or direct["static_chrome_kind"] != ("cargo_col_hdrs" if heading else "none")
        or direct["static_chrome_kind"] != r["static_chrome_kind"]
        or attribute_chrome._conflicts(r, direct)
        or not direct["line_ids"]
        or not set(direct["line_ids"]) <= set(own)
        or sorted(r["static_line_ids" if heading else "clerk_line_ids"]) != own
    ):
        return False
    # Direct citations are representative. The two span partitions have to
    # agree throughout the entire cell.
    for idx in own:
        for j in by_line[idx]:
            atom = local["owners"]["spans"][j]
            t = m["semantic"]["spans"][atom["semantic_index"]]
            if not (
                atom["layout_supported"]
                and not (atom["reasons"] or t["reasons"])
                and atom["region_id"] == t["second"]["region_id"] == rid
                and atom["kind"] == t["first"]["kind"] == t["second"]["kind"] == expected
                and t["first"]["mask"] == "proposed"
            ):
                return False
    return True


def _eligible(s, p, m, o, row, data, proof, review, page, frame, merged):
    by_line = _bind(s, p, m, o, row, data, proof, review, page, frame, merged)
    base = geometry_checks.Baseline(page, p)
    supported, disputed = allocation_support._placements(m, base)
    disputed.update(o["screen"]["cardinality"]["unresolved_instances"])
    unsafe = defect_scope._unsafe_lines(p, m)
    rects = np.asarray([frame.boxes[rid] for rid in base.index])
    refs = ml_boxes._compartments(m, base.extent)
    # Include the pre-repair geometry and erased peers. Removing *both*
    # original exclusions together could hide a dependence on the other one.
    prior = set(proof["cargo_components"]["prior"])
    final = base.rects.copy()
    for rid, box in m["allocation"]["allocation_px"].items():
        final[base.index[rid]] = box
    interactions = local_isolation._interactions(base, base.rects, final)
    for rid, role in proof["cells"]["cargo_types"].items():
        i = base.index[rid]
        r = p["regions"][i]
        own = base.own[i]
        check(
            own == proof["cargo_components"]["native_ids"][rid]
            and r["semantic_role"] == r["region_kind"] == role,
            "Detached typed cargo membership",
        )
        if (
            not own
            or rid not in supported
            or rid in disputed
            or not unsafe.isdisjoint(own)
            or rid in m["allocation"]["allocation_px"]
            or frame.boxes[rid] != r["box_norm_canonical"]
            or frame.boxes[rid] != o["screen"]["boxes"][rid]
            or not np.array_equal(rects[i], base.rects[i] / base.extent)
            or interactions[i].any()
            or not _agreed(r, i, m, o["local"], review["decisions"]["regions"][i], own, by_line)
            or not independent_boxes._isolated(base, i, rects, refs)
            or independent_boxes._snaps(base, i, m, o, [], prior) != []
        ):
            continue
        yield rid


def analyze(s, p, m, o, row, data, proof, review, page, *, frame, merged):
    if not proof or "cargo_types" not in proof["cells"]:
        return ml_boxes.analyze(p, m, page, frame, merged)
    pair = proof["cells"]["cargo_types"]
    src = proof["cargo_components"]
    eligible = frozenset(_eligible(s, p, m, o, row, data, proof, review, page, frame, merged))
    # The ordinary all-peer ML tests still apply. Extend access only within
    # this call. No additional center bounds leave this method.
    transient = replace(frame, eligible=frame.eligible | eligible)
    accepted, veto, near = ml_boxes.analyze(p, m, page, transient, merged)
    for rid in eligible.intersection(accepted):
        ev = accepted[rid]["evidence"]
        check(
            ev["native_ids"] == src["native_ids"][rid]
            and accepted[rid]["coordinates"].keys() == set(masks.XY),
            "Incomplete cargo point support",
        )
        ev.update(
            placement_paired=True,
            cargo_component=dict(
                role=pair[rid],
                cell_review_sha256=src["cell_review_sha256"],
                attribute_review_sha256=src["attribute_review_sha256"],
            ),
        )
    return accepted, veto, near
