"""Page-local count evidence, conditional on authenticated observations.

A lower bound counts distinct, isolated, measured fields witnessed by both a
fixed inscription and an entry. Zero means no such witness. A reviewed count
is a candidate under the reader's grouping convention. Both readers saw the
same page, and the attribute question supplied the proposed IDs. None of these
reports certifies exhaustive coverage, ordering, a stopping point or a loss.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from itertools import combinations

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import address, check, encode, sha

from . import cardinality, masks

_PROTOCOL = "r38_conditional_inventory_observations_v1"
_INSTANCES = {"primary", "distinct", "repeat"}
_BASES = {"fixed", "issuer", "mixed", "entry_only", "dynamic", "graphic"}


def modules():
    return [sys.modules[__name__], cardinality, masks, extents]


def _intersects(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _frame(o, row, data, proof):
    """Use exactly the issued allocation, including a jointly resolved wall."""
    initial = o["screen"]["boxes"]
    alt = o["alternate"]
    if proof is not None:
        check(
            row["route"] == "review" and proof["target_sha256"] == sha(encode(data)),
            "Detached local inventory",
        )
        if proof.get("wall") and proof["wall"]["resolved"]:
            alt = proof["wall"]["alternate"]
    else:
        check(row["route"] in {"measurements", "joint"}, "Missing isolation proof")
    changed = alt is not None and bool(alt["changes"])
    receipt = row if proof is None else proof
    check(
        receipt["alternate_sha256"] == (alt["observation_sha256"] if changed else None)
        and (not changed or initial == alt["geometry"]["original_boxes"]),
        "Wrong inventory frame",
    )
    boxes = alt["geometry"]["alternate_boxes"] if changed else initial
    order = data["region_order"]
    check(boxes.keys() == initial.keys() == set(order), "Bad inventory IDs")
    for rid, token in zip(order, data["regions"][: len(order)], strict=True):
        x, y, u, v = boxes[rid]
        check(
            0 <= x < u <= 1
            and 0 <= y < v <= 1
            and all(
                token["values"][k] in (None, b) for k, b in zip(masks.XY, boxes[rid], strict=True)
            ),
            "Unbound inventory coordinates",
        )
    return boxes


def _unrepresented(m, o, boxes):
    """Report only a physical conflict. A table subcell need not be another region."""
    flags = []
    observed = o["local"]["rules"]["rectangles"]
    for i, (q, r) in enumerate(zip(observed, m["rules"]["rectangles"], strict=True)):
        check(
            q["index"] == i and q["edges"].keys() == set(masks.SIDES),
            "Detached rectangle",
        )
        if not all(q["edges"][s]["coordinate_mask"] for s in masks.SIDES):
            continue
        if not any(_intersects(r["box_px"], box) for box in boxes.values()):
            flags.append(
                dict(
                    rectangle_index=i,
                    pdf_and_raster=r["all_pdf_corroborated"]
                    and all(e["status"] == "pdf_and_raster" for e in q["edges"].values()),
                    no_native_intersection=not r["native_centers"]
                    and not r["envelope_intersections"],
                )
            )
    return flags


def _anchors(page, m, o, owners, boxes, blocked):
    """Check all native lines, including mixed spans and incoming competing owners."""
    _, bounds, means = extents._geometry(page)
    check(
        owners.keys() == {i for i, line in enumerate(page["ocr_lines"]) if line["text"].strip()},
        "Incomplete count observation",
    )
    geometry = {r["native_idx"]: r for r in m["typography"]["lines"]}
    check(
        len(geometry) == len(m["typography"]["lines"]) and geometry.keys() == owners.keys(),
        "Missing or duplicate native envelope",
    )
    sem = m["semantic"]
    for r in sem["spans"]:
        rid = owners[r["native_idx"]]
        other = r["second"]
        if not other or other["region_id"] != rid or r["placement_status"] != "matched_proposal":
            blocked[rid].add("placement")
            if other:
                blocked[other["region_id"]].add("placement")
    if m["targeted"]:
        for r in m["targeted"]["spans"]:
            other = r["focus"]
            if other and other["region_id"] != owners[r["native_idx"]]:
                blocked[owners[r["native_idx"]]].add("focus_placement")
                if other["region_id"] is not None:
                    blocked[other["region_id"]].add("focus_placement")
    assigned = defaultdict(list)
    foreign = set()
    for i, rid in owners.items():
        rec = geometry[i]
        rect = rec["polygon_box_px"]
        check(rec["id"] == rid and bounds[i].tolist() == rect, "Detached native polygon")
        # A long slanted polygon can put its vertex mean and envelope midpoint
        # on different sides of a boundary. Require both to be unambiguous.
        mx, my = means[i, :2].tolist()
        x, y = (rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2
        assigned[rid].append(i)
        for key, box in boxes.items():
            a, b, u, v = box
            mid = a < x < u and b < y < v
            mean = a < mx < u and b < my < v
            if (rid == key and not (mid and mean)) or (rid != key and (mid or mean)):
                blocked[key].add("native_center")
                blocked[rid].add("native_center")
            if rid != key and _intersects(rect, box):
                foreign.add(key)
    atoms = defaultdict(list)
    for j, a in enumerate(o["local"]["owners"]["spans"]):
        rid = a["region_id"]
        check(owners[a["native_idx"]] == rid, "Detached ownership evidence")
        atoms[rid].append((j, a))
    return assigned, foreign, atoms


def _direct(decision, owners, blocked, issues):
    if decision is None:
        issues.add("no_direct_decision")
        return
    if decision["missing"] != []:
        issues.add("uncertain_inventory" if decision["missing"] is None else "reported_omission")
    # An empty drawn cell is possible, but cannot provide the requested native anchor.
    for q in decision["regions"]:
        rid = q["id"]
        if q["basis"] not in _BASES:
            blocked[rid].add("direct_cell")
        for i in q["line_ids"]:
            if owners[i] != rid:
                blocked[rid].add("direct_assignment")
                blocked[owners[i]].add("direct_assignment")
    check(decision["tables"].keys() == set(masks.TABLES), "Missing direct table")
    for t in decision["tables"].values():
        if t["present"] is True and t["region_id"] is None:
            issues.add("unlocated_table")
        for group in t["groups"] or ():
            for i in group:
                if owners[i] != t["region_id"]:
                    issues.add("table_assignment")


def _positive(r, token, owned, native_ids):
    """A distinct positive field has a measured rectangle and both kinds of ink."""
    other = r["second"]
    if (
        r["status"] != "matched_proposal"
        or r["canonical_mask"] != "proposed"
        or other["instance"] != "primary"
        or other["peer"] is not None
        or r["first_same_role"]
        or r["second_same_role"]
        or other["semantic_role"] in cardinality.ANCHORS
        or not all(token["mask"][k] for k in (*masks.XY, "semantic_role"))
        or not (
            r["first"]["semantic_role"]
            == token["values"]["semantic_role"]
            == other["semantic_role"]
        )
        or any(
            not a["layout_supported"] or a["reasons"] or a["kind"] == "unresolved" for _, a in owned
        )
        or {a["native_idx"] for _, a in owned} != set(native_ids)
    ):
        return None
    fixed = [i for i, a in owned if a["kind"] == "fixed"]
    entry = [i for i, a in owned if a["kind"] == "entry"]
    if fixed and entry:
        return dict(
            id=r["region_id"],
            semantic_role=other["semantic_role"],
            fixed_atoms=fixed,
            entry_atoms=entry,
            native_ids=sorted(native_ids),
        )
    return None


def analyze(p, m, o, row, data, proof, review, page):
    """Inspect an issued target. Caller verifies receipts, scope and release eligibility."""
    masks.validate(data)
    check(
        address(row)
        == address(o)
        == address(m)
        == address(p["native_ref"])
        == (page["source_sha256"], page["source_page_index"])
        and row["proposal_sha256"]
        == p["proposal_sha256"]
        == o["proposal_sha256"]
        == m["proposal_sha256"]
        and row["annotation_lane"] in {"development", "known_form"}
        and row["split"] in {"train", "expansion"}
        and row["use"] == "bill"
        and page["deskew_wh"] == p["deskew_wh"]
        and row["attribute_call_id"] == (review["call_id"] if review is not None else None),
        "Detached inventory source",
    )
    decision = None
    if review is not None:
        check(
            address(review["binding"]) == address(row)
            and review["binding"]["proposal_sha256"] == p["proposal_sha256"]
            and bool(review["errors"]) == (review["decisions"] is None),
            "Detached direct inventory reading",
        )
        decision = review["decisions"]
    sem = m["semantic"]
    regions = {r["region_id"]: r for r in sem["regions"]}
    check(
        list(regions) == [r["id"] for r in p["regions"]]
        and len(regions) == len(sem["regions"])
        and set(regions) == set(data["region_order"])
        and (decision is None or list(regions) == [q["id"] for q in decision["regions"]]),
        "Unbound region list",
    )
    boxes = _frame(o, row, data, proof)
    scaled = {
        rid: [s * d for s, d in zip(box, page["deskew_wh"] * 2, strict=True)]
        for rid, box in boxes.items()
    }
    blocks = defaultdict(set)
    issues = set()
    check(
        row["review_call_id"] is not None or all(not r["second"] for r in regions.values()),
        "Detached cell review",
    )
    if proof is not None and (proof["erased"] or proof["erased_tracks"]):
        issues.add("local_erasures")
        for rid in proof["erased"]:
            blocks[rid].add("erased")
    if (
        sem["page_role"]["status"] != "matched_proposal"
        or not data["conditioning"]["mask"]["page_role"]
        or not (
            sem["page_role"]["first"]
            == sem["page_role"]["second"]
            == data["conditioning"]["values"]["page_role"]
        )
    ):
        issues.add("page_role")
    for rid, other in combinations(boxes, 2):
        if _intersects(boxes[rid], boxes[other]):
            blocks[rid].add("overlap")
            blocks[other].add("overlap")
    gaps = _unrepresented(m, o, scaled)
    if gaps:
        issues.add("unrepresented_rectangle")
    owners = {}
    for region in p["regions"]:
        for kind in ("static", "clerk", "mixed", "unresolved"):
            for i in region[kind + "_line_ids"]:
                check(type(i) is int and i not in owners, "Duplicate or invalid native pointer")
                owners[i] = region["id"]
    check(
        owners.keys() == {s["native_idx"] for s in sem["spans"]}
        and all(s["first"]["region_id"] == owners[s["native_idx"]] for s in sem["spans"]),
        "Detached native partition",
    )
    assigned, foreign, atoms = _anchors(page, m, o, owners, scaled, blocks)
    _direct(decision, owners, blocks, issues)
    card = o["screen"]["cardinality"]
    if card["blockers"]:
        issues.add("cardinality")
    for group in card["groups"]:
        if group["review"] != "supported_occurrences":
            for rid in (
                *group["first"],
                *(group["second"] if group["second"] is not None else ()),
                *(rid for ids in group["crop_overlays"] for rid in ids),
            ):
                blocks[rid].add("disputed_group")
    for rid in card["unresolved_instances"]:
        blocks[rid].add("unresolved_instance")
    # An explicit entry-only or dynamic reading cannot corroborate a
    # positive based on a stationary caption. It need not dispute the count.
    no_fixed = (
        {q["id"] for q in decision["regions"] if q["basis"] in {"entry_only", "dynamic", "graphic"}}
        if decision
        else set()
    )
    positives = []
    for rid, token in zip(data["region_order"], data["regions"][: len(regions)], strict=True):
        r = regions[rid]
        if not assigned[rid]:
            blocks[rid].add("no_native_witness")
        if not r["second"] or r["second"]["instance"] not in _INSTANCES:
            blocks[rid].add("instance")
        if not any(token["mask"].values()):
            blocks[rid].add("unobserved_cell")
        if rid not in blocks and rid not in foreign and rid not in no_fixed:
            witness = _positive(r, token, atoms[rid], assigned[rid])
            if witness:
                positives.append(witness)
    check(
        blocks.keys() <= regions.keys()
        and len({c["semantic_role"] for c in positives}) == len(positives),
        "Conflicting inventory references",
    )
    if blocks:
        issues.add("unresolved_cells")
    return dict(
        protocol=_PROTOCOL,
        proposal_sha256=p["proposal_sha256"],
        lower_bound=len(positives),
        positive_fields=positives,
        positive_basis="distinct_primary_role_measured_extent_fixed_and_entry",
        reviewed_basis="all_cells_anchored_and_direct_review" if not issues else None,
        reviewed_count=None if issues else len(regions),
        reviewed_ids=None if issues else sorted(regions),
        review_call_id=row["review_call_id"],
        attribute_call_id=row["attribute_call_id"],
        page_role=data["conditioning"]["values"]["page_role"],
        unresolved=sorted(issues),
        cell_vetoes={k: sorted(v) for k, v in sorted(blocks.items())},
        unrepresented_rectangles=gaps,
        training_approved=False,
        inventory_approved=False,
    )
