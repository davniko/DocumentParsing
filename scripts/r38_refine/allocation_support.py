"""Spatial supervision from confirmed native assignments in the issued frame.

A box must contain each of its assigned native vertex means (A3.1). This
provides inequalities for unknown positions. Neither a detector envelope nor
the rectangle implied by the extreme centers is an observed form boundary.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from scripts.r38_supervision.store import address, check, sha

from . import local_isolation, masks, relocalized


@dataclass(frozen=True)
class Frame:
    boxes: dict
    eligible: frozenset[str]
    requested: frozenset[tuple[str, str]]
    centers: dict
    moved: frozenset[str]


def _placements(m, base):
    """Use placement agreement, independently of the fixed/entered attribution."""
    events = defaultdict(list)
    dispute = set()
    for a in m["semantic"]["spans"]:
        rid = a["first"]["region_id"]
        other = a["second"]
        events[rid].append(a)
        if a["placement_status"] == "disputed":
            dispute.add(rid)
            if other:
                dispute.add(other["region_id"])
        if other and other["region_id"] != rid:
            dispute.update((rid, other["region_id"]))
    check(events.keys() <= base.index.keys() and dispute <= base.index.keys(), "Foreign placement")
    supported = {}
    seen = set()
    for r in m["semantic"]["regions"]:
        rid = r["region_id"]
        check(rid in base.index and rid not in seen, "Unknown or repeated placement region")
        seen.add(rid)
        other = r["second"]
        if not other or other["instance"] not in ("primary", "distinct", "repeat"):
            if other:
                dispute.add(rid)
            continue
        hits = events[rid]
        if not hits or not all(
            t["placement_status"] == "matched_proposal"
            and t["second"]
            and t["second"]["region_id"] == rid
            for t in hits
        ):
            continue
        ids = base.own[base.index[rid]]
        check(set(ids) == {t["native_idx"] for t in hits}, "Detached center assignment")
        supported[rid] = ids
    check(seen == base.index.keys(), "Incomplete placement audit")
    return supported, dispute


def _frame(base, p, m, o, row, proof):
    start = local_isolation._post(base, m["allocation"], o["screen"])
    wall = proof and proof.get("wall")
    joint = bool(wall and wall["resolved"])
    alt = wall["alternate"] if joint else o["alternate"]
    pin = (proof if proof is not None else row)["alternate_sha256"]
    if pin is None:
        check(
            not joint
            and (
                not alt
                or not alt["changes"]
                or (proof is None and "conflicting_alternate" in row["warnings"])
            ),
            "Lost alternate allocation",
        )
        return start, frozenset()
    check(
        alt
        and alt["changes"]
        and alt["observation_sha256"] == pin
        and joint == (alt.get("mechanism") == "joint_drawn_wall"),
        "Wrong effective frame",
    )
    rects = local_isolation._alternate(base, p, m, dict(o, alternate=alt), start)
    return rects, frozenset(c["region_id"] for c in alt["changes"])


def prepare(p, m, o, row, data, proof, page):
    """Reconstruct *all* original peers, including removed cells, before selecting keys."""
    check(
        row["use"] == "bill"
        and row["split"] in ("train", "expansion")
        and row["annotation_lane"] == o["annotation_lane"] in ("development", "known_form")
        and not row["annotation_holds"]
        and row["source_decision"] == "bill_measured"
        and row["training_approved"] is False
        and row["transfer_approved"] is False
        and (row["route"] == "measurements" if proof is None else row["route"] == "review")
        and row["proposal_sha256"] == p["proposal_sha256"]
        and address(row) == address(o),
        "Unissued or detached spatial source",
    )
    base = local_isolation._bind(p, m, o, page)
    rects, moved = _frame(base, p, m, o, row, proof)
    boxes = relocalized._boxes(base, rects)
    order = data["region_order"]
    tokens = dict(zip(order, data["regions"][: len(order)], strict=True))
    check(tokens.keys() == boxes.keys() and len(tokens) == len(order), "Wrong allocation inventory")
    active = {k for k, t in tokens.items() if any(t["mask"].values())}
    excluded = set(proof["erased"]) if proof else set()
    check(excluded <= boxes.keys() - active, "Unmasked exclusion")
    for rid in active:
        check(
            all(
                tokens[rid]["values"][field] in (None, coordinate)
                for field, coordinate in zip(masks.XY, boxes[rid], strict=True)
            ),
            "Wrong active coordinate",
        )
    summary = base.summary(rects)
    check(
        not any(active.intersection(pair) for pair in summary["substantial_overlap_pairs"])
        and not set(summary["polygon_center_outside"]).intersection(
            i for rid in active for i in base.own[base.index[rid]]
        ),
        "Exposed geometry conflict",
    )
    supported, dispute = _placements(m, base)
    dispute.update(o["screen"]["cardinality"]["unresolved_instances"])
    if proof:
        dispute.update(proof["cells"]["blocked_regions"])
        # A pair of independently confirmed cargo types does not independently
        # prove coordinates, centres, neighbouring walls or border attributes.
        dispute.update(proof["cells"].get("cargo_types", {}))
    eligible = frozenset(active - dispute - moved)
    requested = frozenset(
        (rid, side)
        for rid in eligible
        for side, field in zip(masks.SIDES, masks.XY, strict=True)
        if not tokens[rid]["mask"][field]
    )
    centers = {}
    for rid in sorted((active - dispute) & supported.keys()):
        xy = base.centers[supported[rid], :2] / base.extent[:2]
        low, high = xy.min(axis=0), xy.max(axis=0)
        x, y, u, v = boxes[rid]
        check(
            x <= low[0] <= high[0] <= u and y <= low[1] <= high[1] <= v,
            "Contradictory center bound",
        )
        centers[rid] = [*low.tolist(), *high.tolist()]
    return Frame(boxes, eligible, requested, centers, moved)


def paint_source(data, proof):
    """Keep the original paint evidence independent of the cargo type grant.

    The fill and tint estimators query unmasked cells without using Frame.
    Explicitly restore their prior mask and bind their paint receipts to
    this projection. The parent digest still covers the full local tensor.
    """
    types = proof["cells"].get("cargo_types") if proof else None
    if not types:
        return data
    slots = list(data["regions"])
    for rid, role in types.items():
        i = data["region_order"].index(rid)
        values = {k: v for k, v in slots[i]["values"].items() if v is not None}
        check(values == dict(semantic_role=role, region_kind=role), "Expanded cargo grant")
        slots[i] = masks.token(dict.fromkeys(masks.REGION), masks.REGION)
    return dict(data, regions=slots)


def bind_image(image, page, m):
    check(
        image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and sha(memoryview(np.ascontiguousarray(image))) == m["rules"]["deskewed_bgr_sha256"],
        "Changed upright image",
    )


def inequalities(data, frame):
    """Sparse upper bounds on left/top, lower bounds on right/bottom.

    Use after position recovery. A scalar with a point witness is never
    counted again as a bound. No assumption about the unseen other side.
    """
    out = {}
    for i, rid in enumerate(data["region_order"]):
        if rid not in frame.centers:
            continue
        limits = frame.centers[rid]
        bounded = {
            name: v
            for name, v in zip(masks.XY, limits, strict=True)
            if not data["regions"][i]["mask"][name]
        }
        if bounded:
            out[rid] = bounded
    return out


def drawn(data, frame, o, positions):
    """Positive border observation when no line weight can be determined.

    Explicit categorical labels answer this question already. For everything
    else, allow a measured stroke center at the issued location. Open-space
    support is never itself a negative border label.
    """
    edges = {r["id"]: r["edges"] for r in o["local"]["rules"]["regions"]}
    check(edges.keys() == frame.boxes.keys(), "Detached raster topology")
    additions = {(r["id"], r["side"]): r["source"] for r in positions}
    out = {}
    for i, rid in enumerate(data["region_order"]):
        if rid not in frame.eligible:
            continue
        token = data["regions"][i]["values"]
        for field, side in zip(masks.XY, masks.SIDES, strict=True):
            x = token[field]
            if x is None or token["border_" + side] is not None:
                continue
            e = edges[rid][side]
            if e["status"] == "paired_raster":
                check(
                    e["coordinate_mask"] is True
                    and e["weight_mask"] is False
                    and e["weight"] is None
                    and e["reasons"] == ["physical_weight_unresolved"]
                    and math.isclose(x, e["coordinate_norm"], rel_tol=0, abs_tol=1e-12)
                    and (rid, side) not in additions,
                    "Detached raster-only border",
                )
                out.setdefault(rid, {})[side] = "paired_raster"
            elif additions.get((rid, side)) == "ruled":
                out.setdefault(rid, {})[side] = "ruled"
    return out
