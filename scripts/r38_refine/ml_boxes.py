"""An assigned layout rectangle is a separate observation from a physical rule.

Read the effective allocation *after* joint repairs. Never infer where a
physical rule is printed from a proposed extent. Even a discarded neighbor
can be a competing owner. An unmatched detection is not a blank region.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import check

from . import masks, verified_rules


def modules():
    return [sys.modules[__name__], extents, verified_rules, masks]


def _inventory(p, page):
    ids = [i for i, line in enumerate(page["ocr_lines"]) if line["text"].strip()]
    owners = {}
    seen = []
    for r in p["regions"]:
        keys = sorted(
            i for k in ("static", "mixed", "clerk", "unresolved") for i in r[k + "_line_ids"]
        )
        check(
            r["id"] not in owners and set(map(str, keys)) == r["ownership_confidence_mask"].keys(),
            "Invalid allocation assignment",
        )
        owners[r["id"]] = keys
        seen.extend(keys)
    check(ids and sorted(seen) == ids, "Unbound OCR inventory")
    centers = extents._geometry(page)[2][ids, :2] / page["deskew_wh"]
    return owners, np.asarray(ids), centers


def _compartments(m, size):
    # Independent rectangle detector. A second four-sided, declared and
    # visible compartment containing the exact same native lines can mean
    # two nested panels. The IDs alone cannot then choose the intended one.
    candidates = defaultdict(list)
    for i, r in enumerate(m["rules"]["rectangles"]):
        if r["native_centers"] and r["all_pdf_corroborated"]:
            candidates[tuple(r["native_centers"])].append((i, np.asarray(r["box_px"]) / size))
    return candidates


def _narrow(r, depths, i, adjacent):
    """Audit small crossings separately from the point targets.

    Both limits come from A3.1. Compare via the original endpoints so
    a shared 0.003 limit does not fail on subtractive round-off.
    """
    a = (r[i, 2:] - r[i, :2]).prod()
    b = (r[adjacent, 2:] - r[adjacent, :2]).prod(axis=1)
    span = depths[i, adjacent]
    ratio = span.prod(axis=1) / np.minimum(a, b)
    low = np.maximum(r[i, :2], r[adjacent, :2])
    high = np.minimum(r[i, 2:], r[adjacent, 2:])
    if (ratio > 0.05).any() or (high > low + verified_rules._SHARED).all(axis=1).any():
        return None
    return dict(max_fraction=float(ratio.max()), max_depth=float(span.min(axis=1).max()))


def analyze(p, m, page, frame, merged):
    owners, ids, centers = _inventory(p, page)
    references = _compartments(m, np.tile(page["deskew_wh"], 2))
    order = merged["region_order"]
    check(set(order) == owners.keys() == frame.boxes.keys(), "Wrong ML frame")
    r = np.asarray([frame.boxes[key] for key in order])
    check(
        r.shape == (len(order), 4)
        and (r >= 0).all()
        and (r <= 1).all()
        and (r[:, 2:] > r[:, :2]).all(),
        "Invalid allocation extent",
    )
    # Exact positive area in normalized training coordinates. A shared
    # boundary is fine. Never erase a peer from the intersection matrix.
    hi = np.minimum(r[:, None, 2:], r[None, :, 2:])
    lo = np.maximum(r[:, None, :2], r[None, :, :2])
    overlaps = (hi > lo).all(axis=2)
    np.fill_diagonal(overlaps, False)
    inside = ((centers >= r[:, None, :2]) & (centers <= r[:, None, 2:])).all(axis=2)
    by_id = {c["id"]: c for c in p["regions"]}
    accepted, veto, near = {}, {}, {}
    for i, key in enumerate(order):
        slot = merged["regions"][i]
        missing = {h: frame.boxes[key][j] for j, h in enumerate(masks.XY) if not slot["mask"][h]}
        if not missing or not any(slot["mask"].values()):
            continue
        if key not in frame.eligible:
            veto[key] = "changed_frame" if key in frame.moved else "placement_or_instance_dispute"
            continue
        own = owners[key]
        if not own:
            veto[key] = "no_attributed_line"
            continue
        found = ids[inside[i]].tolist()
        check(set(own) <= set(found), "Lost an assigned OCR center")
        if found != own:
            veto[key] = "foreign_center"
            continue
        edges = by_id[key]["edge_details"]
        if any(
            edges[s]["status"] in {"ownership_conflict", "centre_conflict"}
            for s, h in zip(masks.SIDES, masks.XY, strict=True)
            if h in missing
        ):
            veto[key] = "conflicting_edge_search"
            continue
        refs = references[tuple(own)]
        if any(np.max(np.abs(b - r[i])) > verified_rules._SHARED for _, b in refs):
            veto[key] = "competing_physical_compartment"
            continue
        if overlaps[i].any():
            veto[key] = "overlapping_peer"
            adjacent = np.flatnonzero(overlaps[i])
            limits = _narrow(r, hi - lo, i, adjacent)
            if limits:
                # Not applied as a point label. Keep the competing peer
                # identifiers for an explicit boundary-tolerance study.
                near[key] = dict(peers=[order[j] for j in adjacent], **limits)
            continue
        accepted[key] = dict(
            source="allocated_region",
            coordinates=missing,
            reason="isolated_exact_native_membership",
            evidence=dict(
                native_ids=own,
                peer_count=len(order) - 1,
                placement_paired=key in frame.centers,
                corroborated_compartments=[j for j, _ in refs],
                side_status={
                    s: edges[s]["status"]
                    for s, h in zip(masks.SIDES, masks.XY, strict=True)
                    if h in missing
                },
            ),
        )
    return accepted, veto, near
