"""An isolated positive rectangle on an otherwise vetoed sheet.

A5.1 page objections remain in the source and receipt. There is no attempt
to reconstruct an omitted region or infer the missing end of a fragment.
An identified error disables every implicated component, including both
readers' candidate role families. All cells without *complete* support are
then disabled BEFORE physical and semantic propagation by the caller.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict

from scripts.r38_supervision.store import check, encode, sha

from . import (
    attribute_style,
    cardinality,
    cell_scope,
    component_scope,
    local_controls,
    local_targets,
    masks,
    open_edges,
    track_scope,
)

_LOCALIZED = {"instance_fragment", "instance_artifact", "attribute_extra"}
_VISUAL = {"attribute_missing_regions", "attribute_fragment"}
_UNSAFE = {
    "packet_competing_bill_values",
    "different_bill_citation",
    "packet_non_ocean_review",
    "exposed_packet",
    "conflicting_membership",
    "packet_reader_failed",
    "visual:cropped",
    "visual:obscured",
}


def modules():
    # The existing rectangle review also imports the local decision graph.
    # Pin its evidence predicates once, without traversing that graph again.
    from . import isolated_rects

    return [sys.modules[__name__], isolated_rects, open_edges]


def applies(p, m, o, row, cells):
    obstacles = set(cells["blockers"])
    # Do not combine two different exception paths. Each requires its own
    # source authority and an independently supported set of survivors.
    if (
        bool(obstacles & _LOCALIZED) == bool(obstacles & _VISUAL)
        or obstacles - _LOCALIZED - _VISUAL - component_scope._LOCAL
    ):
        return False
    role = m["semantic"]["page_role"]
    return (
        p["stratum"] != "exposed"
        and not m["targeted"]
        and not o["scope"]["blocks"]
        and set(o["scope"]["warnings"]) <= {"lane_known_form", "packet_sequence_only"}
        and _UNSAFE.isdisjoint(row["warnings"])
        and p["transport"] == "ocean"
        and role["status"] == "matched_proposal"
        and role["first"] == role["second"] == o["scope"]["page_role"] == p["page_role"]
        and p["page_role"] is not None
    )


def _envelopes(p, o, page, owners):
    """Include every placement, occupied extent and side search interval."""
    scale = tuple(page["deskew_wh"]) * 2
    aligned = [o["screen"]["boxes"]]
    if o["alternate"] and o["alternate"]["changes"]:
        aligned.append(o["alternate"]["geometry"]["alternate_boxes"])
    owned = defaultdict(list)
    for i, rid in owners.items():
        owned[rid].append(page["ocr_lines"][i]["box_deskewed"])
    envelopes = {}
    for r in p["regions"]:
        rid = r["id"]
        frames = [r["box_norm_raw_vlm"], r["box_norm_canonical"], *(g[rid] for g in aligned)]
        boxes = [[z * d for z, d in zip(box, scale, strict=True)] for box in frames] + owned[rid]
        hull = []
        for j, side in enumerate(masks.SIDES):
            edge = r["edge_details"][side]
            values = [a[j] for a in boxes]
            if "search_px" in edge:
                values.extend(edge["search_px"])
            hull.append(math.floor(min(values)) if j < 2 else math.ceil(max(values)))
        envelopes[rid] = hull
    return envelopes


def _visual(p, o, page, decision, owners, claims):
    """Bound objections without ever interpreting absent OCR as empty space.

    An omitted box has no slot ID. Grow it by a full review-grid unit before
    rounding outward to pixels. A populated or ambiguous omission requires
    separate review. For a known split endpoint, the other part is unknown.
    Remove its entire row AND column strips, including distant candidates.
    """
    if not decision or decision["missing"] is None:
        return None
    hulls = _envelopes(p, o, page, owners)
    sizes = tuple(page["deskew_wh"]) * 2
    missing = []
    for report in decision["missing"]:
        coords = report["box_1000"]
        if (
            report["line_ids"]
            or len(coords) != 4
            or not all(type(v) is int and 0 <= v <= 1000 for v in coords)
            or coords[0] >= coords[2]
            or coords[1] >= coords[3]
        ):
            return None
        x, y, u, v = box = [
            (q - 1) * s // 1000 if j < 2 else ((q + 1) * s + 999) // 1000
            for j, (q, s) in enumerate(zip(coords, sizes, strict=True))
        ]
        if not open_edges._inside(page, *box) or box in missing:
            return None
        for i in owners:
            a, b, c, d = page["ocr_lines"][i]["box_deskewed"]
            if 2 * x <= a + c <= 2 * u and 2 * y <= b + d <= 2 * v:
                return None
        missing.append(box)
    fragments = []
    for r in decision["regions"]:
        if r["basis"] != "fragment":
            continue
        rid = r["id"]
        group = claims[rid]
        if (
            not r["line_ids"]
            or set(r["line_ids"]) != {i for i, k in owners.items() if k == rid}
            or len(group) != 2
            or group[1]["instance"] != "primary"
            or group[1]["peer"] is not None
            or any(not group[0][f] or group[0][f] != group[1][f] for f in local_targets.TYPES)
        ):
            return None
        fragments.append(rid)
    return dict(
        decision_sha256=sha(encode(decision)),
        envelopes_px=hulls,
        missing_px=missing,
        fragments=fragments,
    )


def _direct(witness, decision, o):
    i = witness["region_index"]
    cell = decision["regions"][i]
    edges = o["local"]["rules"]["regions"][i]["edges"]
    return (
        cell["id"] == witness["id"]
        and cell["basis"] in {"fixed", "mixed", "issuer", "entry_only"}
        and sorted(cell["line_ids"]) == witness["native_ids"]
        and all(
            "rules" in witness["edges"][side]
            and edges[side]["status"] in {"pdf_and_raster", "paired_raster"}
            for side in masks.SIDES
        )
    )


def _defects(claims, decision, owners, links, expected, *, visual=None):
    """Require a located defect. Flood its peers and either reading of a role."""
    if any(len(group) != 2 for group in claims.values()):
        return None
    starts = defaultdict(set)
    if visual:
        hulls = visual["envelopes_px"]
        for x, y, u, v in visual["missing_px"]:
            # Keep even an empty set of affected IDs. The source of a
            # detached omission is its measured range, not a guessed slot.
            starts["attribute_missing_regions"].update(
                rid
                for rid, (a, b, c, d) in hulls.items()
                if a <= u and c >= x and b <= v and d >= y
            )
        for key in visual["fragments"]:
            x, y, u, v = hulls[key]
            starts["attribute_fragment"].update(
                rid
                for rid, (a, b, c, d) in hulls.items()
                if (a <= u and c >= x) or (b <= v and d >= y)
            )
    for rid, (_, claim) in claims.items():
        peer = claim["peer"]
        if claim["instance"] == "fragment":
            if not peer or peer == rid or peer not in claims:
                return None
            target = claims[peer][1]
            if (
                target["instance"] != "primary"
                or target["peer"] is not None
                or not target["semantic_role"]
                or target["semantic_role"] != claim["semantic_role"]
            ):
                return None
            starts["instance_fragment"].update((rid, peer))
        elif claim["instance"] == "artifact":
            if peer is not None:
                return None
            starts["instance_artifact"].add(rid)
    if decision:
        if decision["missing"] and not visual:
            return None
        for claim in decision["regions"]:
            key = claim["id"]
            if claim["basis"] == "fragment" and not visual:
                return None
            if claim["basis"] == "extra":
                if not claim["line_ids"] or any(owners[n] != key for n in claim["line_ids"]):
                    return None
                starts["attribute_extra"].add(key)
            for n in claim["line_ids"]:
                if owners[n] != key:
                    starts["cross_region_citation"].update((key, owners[n]))
    if set(starts) & (_LOCALIZED | _VISUAL) != expected:
        return None
    families = {k: {r["semantic_role"] for r in pair} - {None} for k, pair in claims.items()}
    active = set().union(*starts.values())
    done = set()
    while active - done:
        fresh = active - done
        done.update(fresh)
        labels = set().union(*(families[r] for r in fresh))
        active.update(k for k, roles in families.items() if roles & labels)
        active.update(v for k in fresh for v in links[k])
    return {k: sorted(v) for k, v in starts.items()}, active


def _unsafe_lines(p, m):
    ids = set(p["diagnostics"]["conflicting_native_ids"])
    ids.update(
        r["native_idx"] for r in m["typography"]["lines"] if r["pdf_status"] == "text_disagrees"
    )
    ids.update(
        r["native_idx"]
        for r in m["variation"]["evidence"]
        if "ocr_disagreement" in r["peer_group_counts"]
    )
    for a in m["semantic"]["spans"]:
        if (
            a["ownership_status"] != "matched_proposal"
            or a["placement_status"] != "matched_proposal"
            or not a["second"]
            or a["second"]["region_id"] != a["first"]["region_id"]
        ):
            ids.add(a["native_idx"])
    return ids


def prepare(p, m, o, row, page, decision, cells):
    """Produce strict pre-closure seeds and a source projection. No veto is waived here."""
    from . import isolated_rects

    if not applies(p, m, o, row, cells):
        return None
    if decision and attribute_style.analyze(p, m, o, decision, page)["blocks"]:
        return None
    claims = cell_scope._claims(m["semantic"], m["targeted"])
    _, links, owners = track_scope._links(p, m, decision)
    expected = (_LOCALIZED | _VISUAL).intersection(cells["blockers"])
    visual = None
    if expected & _VISUAL:
        visual = _visual(p, o, page, decision, owners, claims)
        if not visual:
            return None
    defects = _defects(claims, decision, owners, links, expected, visual=visual)
    if defects is None:
        return None
    starts, affected = defects
    veto = defaultdict(set, {k: set(v) for k, v in cells["reasons"].items()})
    check(set(veto) == set(cells["blocked_regions"]), "Detached cell objections")
    for key in affected:
        veto[key].add("linked_defect")
    for key in cells["unknown_slots"]:
        veto[key].add("unknown_slot")
    for key, group in claims.items():
        if any(c["semantic_role"] in cardinality.CORE | cardinality.ANCHORS for c in group):
            veto[key].add("core_or_anchor")
    for record in m["semantic"]["regions"]:
        key = record["region_id"]
        if record["canonical_mask"] != "proposed":
            veto[key].add("unconfirmed_slot")
    for region in p["regions"]:
        if any("vector_conflict" in e for e in region["edge_details"].values()):
            veto[region["id"]].add("physical_conflict")
    unsafe = _unsafe_lines(p, m)
    for i, rid in owners.items():
        if i in unsafe:
            veto[rid].add("disputed_line")
    alt = o["alternate"] if o["alternate"] and o["alternate"]["changes"] else None
    data = local_targets.assemble(p, m, o, row, decision, page, None, alternate=alt)
    if data is None:
        return None
    candidates = list(
        isolated_rects._rectangles(p, m, o, row, page, claims, data, set(veto), owners, alt)
    )
    if visual:
        candidates = [w for w in candidates if _direct(w, decision, o)]
    if not candidates:
        return None
    ids = {w["id"] for w in candidates}
    for rid in claims.keys() - ids - veto.keys():
        veto[rid].add("incomplete_rectangle")
    check(
        ids.isdisjoint(veto) and ids | veto.keys() == claims.keys(), "Incomplete rectangle census"
    )
    scoped = dict(
        cells,
        blockers=[],
        localized_objections=cells["blockers"],
        localized_sources=starts,
        dependent_regions=sorted(affected),
        rectangle_candidates=candidates,
        blocked_regions=sorted(veto),
        reasons={k: sorted(v) for k, v in veto.items()},
    )
    if visual:
        scoped["visual_exclusions"] = visual
    return data, scoped


def project(data, lost, tracks):
    data = local_targets.restrict(data, excluded=lost, tracks=tracks, mask_role=True)
    data["page"] = local_targets.blank(masks.PAGE)
    for cell in data["regions"]:
        for name in masks.REGION:
            if name not in local_targets.SHAPE:
                cell["values"][name] = None
                cell["mask"][name] = False
    return data


def validate(data, cells, lost, tracks):
    """Every positive must be one full, independently cited typed rectangle."""
    witnesses = {w["id"]: w for w in cells["rectangle_candidates"]}
    check(
        set(cells["localized_objections"]) & (_LOCALIZED | _VISUAL)
        and bool(set(cells["localized_objections"]) & _VISUAL) == ("visual_exclusions" in cells)
        and set(cells["localized_objections"]) <= _LOCALIZED | _VISUAL | component_scope._LOCAL
        and not cells["blockers"]
        and set(cells["dependent_regions"]) <= set(cells["blocked_regions"]) <= lost
        and set(data["region_order"]) - lost <= witnesses.keys()
        and tracks == set(masks.TABLES)
        and not any(data["conditioning"]["mask"].values())
        and not any(data["page"]["mask"].values())
        and not any(any(t["mask"].values()) for slots in data["tables"].values() for t in slots),
        "Contaminated independent rectangle scope",
    )
    for i, rid in enumerate(data["region_order"]):
        slot = data["regions"][i]
        fields = {k for k, b in slot["mask"].items() if b}
        if rid in lost:
            check(not fields, "Leaking lost rectangle")
            continue
        w = witnesses[rid]
        check(
            fields == set(local_targets.SHAPE)
            and all(slot["values"][k] == w[k] for k in local_targets.TYPES)
            and [slot["values"][f] for f in masks.XY] == w["box"]
            and w["semantic_role"] not in cardinality.CORE | cardinality.ANCHORS
            and w["native_ids"]
            and w["atom_indices"]
            and all(w["edges"][side] for side in masks.SIDES),
            "Detached independent rectangle",
        )


def finish(p, m, o, page, packet, decision, review, data, cells, tables, issues, closure):
    """Check all physical, track and source obligations after the independent closure."""
    lost, tracks, _, steps = closure
    validate(data, cells, lost, tracks)
    alt = o["alternate"] if o["alternate"] and o["alternate"]["changes"] else None
    boxes = alt["geometry"]["alternate_boxes"] if alt else o["screen"]["boxes"]
    check(
        steps
        and all({a, b} <= lost for a, b in m["allocation"]["after"]["substantial_overlap_pairs"]),
        "Missing physical erasure",
    )
    controls = local_controls.analyze(
        p, m, o, page, packet, data, decision, excluded=lost, tracks=tracks, alternate=alt
    )
    track_scope.validate(p, m, o, tables, data, attribute=review)
    stats = local_targets.validate(
        data, boxes, cells, excluded=lost, tracks=tracks, role=None, controls=controls
    )
    check(stats["cells"] == stats["typed_box"] > 0, "Empty or partial component projection")
    return dict(
        cells=cells,
        tables=tables,
        controls=controls,
        issues=sorted(issues),
        retired=[],
        physical=steps,
        alternate_sha256=alt["observation_sha256"] if alt else None,
        erased=sorted(lost),
        erased_tracks=sorted(tracks),
        masked_role=True,
        counts=dict(stats),
        target_sha256=sha(encode(data)),
    )
