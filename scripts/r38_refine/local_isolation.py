"""Identify cells independent of known bad regions on a held bill page.

The caller supplies authenticated observations after the inventory and
eligibility checks. It must include all disputed semantic endpoints in
excluded. This is a geometric and evidence dependency veto only. It never
authorizes a whole form, table, count, absence, relation, or training use.
"""

from __future__ import annotations

import sys
from collections import defaultdict, deque

import numpy as np

from scripts.r38_supervision import controls, extents, pixels
from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    distinct_groups,
    geometry,
    geometry_checks,
    ink_layout,
    joint_allocation,
    relocalized,
    verified_rules,
)
from .ink_layout import SIDES


def modules():
    return [
        sys.modules[__name__],
        geometry,
        ink_layout,
        verified_rules,
        *distinct_groups.modules(),
        *joint_allocation.modules(),
    ]


def _bind(p, m, o, page):
    verified_rules._bind(m, p, page)
    screen, local = o["screen"], o["local"]
    check(
        p["regions"]
        and local
        and address(m) == address(p["native_ref"]) == address(o) == address(screen)
        and p["native_ref"]["record_sha256"] == controls._raw_hash(page)
        and all(m[k] == o[k] for k in ("pdf_id", "logical_index", "annotation_lane"))
        and screen["annotation_lane"] == m["annotation_lane"]
        and screen["proposal_sha256"] == o["proposal_sha256"] == p["proposal_sha256"]
        and screen["training_approved"] is o["training_approved"] is o["reuse_approved"] is False,
        "Detached local observation",
    )
    base = geometry_checks.Baseline(page, p)
    ids = [i for i, line in enumerate(page["ocr_lines"]) if line["text"].strip()]
    extents._partition(p, ids, base.extent)
    check(sorted(p["reader_to_canonical"]) == list(base.index), "Invalid reader identifiers")
    for obj in (local["rules"], local["fill"], local["chrome"]):
        check(
            obj["proposal_sha256"] == p["proposal_sha256"]
            and obj["training_approved"] is obj["reuse_approved"] is False
            and [r["id"] for r in obj["regions"]] == list(base.index),
            "Detached local witnesses",
        )
    return base


def _post(base, allocation, screen):
    before = base.summary(base.rects)
    if allocation["allocation_px"]:
        start = base.rects.copy()
        for rid, box in allocation["allocation_px"].items():
            start[base.index[rid]] = box
        check(base.guard(start) is None, "Unsafe physical allocation")
        after = base.summary(start)
    else:
        start, after = base.rects, before
    check(
        before == allocation["before"]
        and after == allocation["after"]
        and relocalized._boxes(base, start) == screen["boxes"],
        "Detached physical allocation",
    )
    return start


def _joint(base, m, o, start, final, moved):
    alt = o["alternate"]
    plan = joint_allocation._plan(base, start, m, o["local"])
    check(
        alt["mechanism"] == "joint_drawn_wall"
        and plan is not None
        and plan[1]
        and np.array_equal(plan[0], final)
        and joint_allocation._geometry(base, start, final, plan[1]) is None,
        "Unbound joint resolution",
    )
    walls = []
    for slot, edge in moved.items():
        for w in edge["proof"]["paired"]:
            anchor = w["region_index"], SIDES.index(w["side"])
            gap = tuple(w["opposite"]["ownership_gap_px"])
            check(
                w["edge"]["center_px"] == edge["center_px"]
                and w["edge"]["proof"]["ownership_gap_px"] == list(gap),
                "Unbound joint witness",
            )
            walls.append(joint_allocation._Wall(anchor, slot, gap))
    resized = {(i, j) for i, s in moved for j in (1 - s % 2, 3 - s % 2)}
    checked = [(v["region_index"], SIDES.index(v["side"])) for v in alt["perpendicular"]]
    lost = relocalized._walls(start) - relocalized._walls(final)
    check(
        len(walls) == len(plan[1])
        and set(walls) == set(plan[1])
        and len(checked) == len(resized)
        and set(checked) == resized
        and len(lost) == len(alt["junctions"])
        and all(
            [(hit["region_index"], SIDES.index(hit["side"])) for hit in proof[:2]] == list(pair)
            and len(proof) == 4
            for pair, proof in zip(sorted(lost), alt["junctions"], strict=True)
        ),
        "Detached joint witnesses",
    )


def _alternate(base, p, m, o, start):
    alt = o["alternate"]
    if alt is None:
        return start
    check(
        alt["scope"] == "conditional_physical_alternate"
        and ("mechanism" in alt) == ("junctions" in alt) == ("perpendicular" in alt)
        and alt["proposal_sha256"] == p["proposal_sha256"]
        and alt["primitive_sha256"] == p["primitive_sha256"]
        and alt["deskewed_bgr_sha256"] == m["rules"]["deskewed_bgr_sha256"]
        and alt["training_approved"] is alt["reuse_approved"] is False
        and alt["observation_sha256"]
        == sha(encode({k: v for k, v in alt.items() if k != "observation_sha256"})),
        "Detached isolation alternate",
    )
    g = alt["geometry"]
    if not alt["changes"]:
        check(g is None and "mechanism" not in alt, "Undeclared geometry changes")
        return start
    final = start.copy()
    moved = {}
    for c in alt["changes"]:
        edge = c["edge"]
        j = SIDES.index(c["side"])
        key = base.index[c["region_id"]], j
        check(
            c["previous_px"] == start[key] == final[key] != edge["center_px"]
            and edge["coordinate_mask"] is True
            and ("paired" in edge["proof"]) == ("mechanism" in alt)
            and edge["coordinate_norm"] == edge["center_px"] / base.extent[j],
            "Detached or repeated alternate edge",
        )
        final[key] = edge["center_px"]
        moved[key] = edge
    check(
        not relocalized._wall_conflicts(base, start, final, moved),
        "Contradictory alternate walls",
    )
    if "mechanism" in alt:
        _joint(base, m, o, start, final, moved)
    else:
        check(relocalized._guard(base, start, final) is None, "Unsafe isolation alternate")
    check(
        g["original_boxes"] == o["screen"]["boxes"]
        and g["alternate_boxes"] == relocalized._boxes(base, final)
        and g["before"] == m["allocation"]["after"]
        and g["after"] == base.summary(final)
        and g["order"] == relocalized._order(start / base.extent, base),
        "Detached alternate frame",
    )
    return final


def _interactions(base, start, final):
    """Prove separation on one common directed axis in every coherent frame.

    Enlarge each cell to contain all its owned native envelopes, including
    unresolved lines and overhangs. For example, right(A) <= left(B) in
    each frame implies that inequality throughout a simultaneous linear
    interpolation. Mixing A's previous and B's updated edge would create
    false intersections wherever an ordinary shared wall moved together.
    """
    raw = np.asarray([r["box_norm_raw_vlm"] for r in base.regions]) * base.extent
    frames = [raw, base.rects]
    if start is not base.rects:
        frames.append(start)
    if final is not start:
        frames.append(final)
    rects = np.stack(frames)
    owned = base.boxes[base.ids]
    for j in range(4):
        op = np.minimum if j < 2 else np.maximum
        op.at(rects[:, :, j], (slice(None), base.owners), owned[:, j])
    order = (rects[:, :, None, 2:] <= rects[:, None, :, :2]).all(axis=0).any(axis=2)
    interacting = ~(order | order.T)
    np.fill_diagonal(interacting, False)
    return interacting


def _alignment(base, omitted):
    """Replay the actual wall alignment with retained participants only.

    A snapped edge can depend on a neighbor without recording an explicit
    proof reference. An unchanged replay preserves independent evidence
    even when two cells share a long common edge.
    """
    active = []
    for r in sorted(base.regions, key=lambda x: x["reader_id"]):
        if r["id"] in omitted:
            continue
        edges = r["edge_details"].copy()
        bounds = base.rects[base.index[r["id"]]].tolist()
        for j, side in enumerate(SIDES):
            e = edges[side]
            if e["status"] == "observed":
                bounds[j] = e["measured_px"]
                edges[side] = dict(e, canonical_px=bounds[j])
        active.append(dict(id=r["id"], edge_details=edges, bounds_px=bounds))
    for axis in (0, 1):
        pixels._share(active, axis, base.extent[axis])
    for r in active:
        i = base.index[r["id"]]
        for j, side in enumerate(SIDES):
            e = r["edge_details"][side]
            if e["status"] == "observed" and e["canonical_px"] != base.rects[i, j]:
                yield (
                    r["id"],
                    dict(
                        reason="alignment_changed",
                        side=side,
                        original_px=float(base.rects[i, j]),
                        without_blocked_px=e["canonical_px"],
                    ),
                )


def _dependencies(p, m, o, base, cuts, start, final):
    """Yield directed witness -> claimant edges. Ordinary contact adds none."""
    for change in m["allocation"]["changes"]:
        if change["kind"] == "separate_on_paper":
            a, b = [v["region_id"] for v in change["sides"]]
            yield a, b, "paired_allocation"
            yield b, a, "paired_allocation"
    if final is not start:
        for left, right in sorted(relocalized._walls(start) | relocalized._walls(final)):
            for src, dst in ((left, right), (right, left)):
                if start[dst] != final[dst]:
                    yield base.regions[src[0]]["id"], base.regions[dst[0]]["id"], "changed_wall"
    local = o["local"]
    groups = None
    for i, cell in enumerate(local["rules"]["regions"]):
        rid = cell["id"]
        truth = None
        for j, side in enumerate(SIDES):
            e = cell["edges"][side]
            if e["mask"] or e["coordinate_mask"] or e["weight_mask"] or "shared_wall" in e["proof"]:
                if truth is None:
                    truth = verified_rules._region(i, m, p, p["deskew_wh"], cuts)
                check(e == truth["edges"][side], "Detached isolated rule")
            if "shared_wall" in e["proof"]:
                peer = verified_rules._facing(base.regions, i, j)
                check(peer is not None, "Missing shared wall witness")
                yield base.regions[peer]["id"], rid, "shared_wall_reference"
        for head in ("fill", "chrome"):
            proof = local[head]["regions"][i]["proof"]
            if proof is None or "distinct_group" not in proof:
                continue
            if groups is None:
                groups = distinct_groups.bound(
                    distinct_groups.evidence(m, p, o["screen"], local["owners"], o["alternate"]),
                    m,
                    p,
                )
            check(
                rid in groups and groups[rid].proof() == proof["distinct_group"],
                "Detached local group witness",
            )
            for peer in groups[rid].members:
                if peer != rid:
                    yield peer, rid, head + "_group"


def isolate(p, m, o, page, excluded):
    """Return deterministic mask vetoes. All input objects remain unchanged.

    Reasons give every direct objection and a path to a seed for each
    propagated one. Alignment rounds remove all newly unsupported cells
    simultaneously and repeat until no coordinate depends on a masked cell.
    """
    base = _bind(p, m, o, page)
    ids = list(base.index)
    check(
        isinstance(excluded, (set, frozenset)) and excluded <= base.index.keys(),
        "Unknown or invalid isolation exclusions",
    )
    a = m["allocation"]
    cuts = verified_rules._cuts(m, p, page["deskew_wh"])
    start = _post(base, a, o["screen"])
    final = _alternate(base, p, m, o, start)
    check(not list(_alignment(base, set())), "Detached canonical alignment")
    reasons = defaultdict(list)
    for rid in sorted(excluded):
        reasons[rid].append(dict(reason="requested"))
    # Never erase an original objection because a different physical view
    # resolves it. Whole-page joint resolution is a separate decision.
    for left, right in a["after"]["substantial_overlap_pairs"]:
        reasons[left].append(dict(reason="substantial_overlap", peer=right))
        reasons[right].append(dict(reason="substantial_overlap", peer=left))
    outside = set(a["after"]["polygon_center_outside"])
    for rid, own in zip(ids, base.own, strict=True):
        for idx in own:
            if idx in outside:
                reasons[rid].append(dict(reason="polygon_center_outside", native_idx=idx))
    if reasons:
        adj = _interactions(base, start, final)
        graph = defaultdict(list)
        for peer, rid, reason in _dependencies(p, m, o, base, cuts, start, final):
            graph[peer].append((rid, reason))
        for i, row in enumerate(adj):
            graph[ids[i]].extend((ids[j], "interacting_geometry") for j in np.flatnonzero(row))
        queue = deque(sorted(reasons))
        step = 0
        while queue:
            while queue:
                peer = queue.popleft()
                for rid, reason in graph[peer]:
                    if rid not in reasons:
                        reasons[rid].append(dict(reason=reason, peer=peer))
                        queue.append(rid)
            step += 1
            omitted = sorted(reasons)
            for rid, reason in _alignment(base, reasons):
                if rid not in reasons:
                    queue.append(rid)
                reasons[rid].append(dict(reason, round=step, omitted=omitted))
    return dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        blocked_regions=sorted(reasons),
        reasons={rid: reasons[rid] for rid in sorted(reasons)},
    )
