"""An allocated box can survive a propagation veto without becoming a verified cell.

Read the signed pre-overlay local target and the effective frame. A unique
paired placement with exact OCR membership can support four approximate ML
coordinates. No support ever flows back into the parent, to another region,
or to a role, inventory, adjacency, rule, control, style or absence target.
"""

from __future__ import annotations

import sys
from collections import defaultdict

import numpy as np

from scripts.r38_supervision.store import address, check, encode, sha

from . import (
    allocation_support,
    attribute_targets,
    cardinality,
    geometry_checks,
    local_isolation,
    masks,
    ml_boxes,
    track_scope,
    verified_rules,
)


def modules():
    return [
        sys.modules[__name__],
        allocation_support,
        attribute_targets,
        cardinality,
        geometry_checks,
        local_isolation,
        masks,
        ml_boxes,
        track_scope,
        verified_rules,
    ]


def _vetoes(proof, frame):
    cells, tables = proof["cells"], proof["tables"]
    if cells["blockers"] or "localized_objections" in cells:
        return {}
    wanted = set(proof["erased"]) - frame.moved
    for name in ("blocked_regions", "disputed_roles", "disputed_kinds", "unknown_slots"):
        wanted.difference_update(cells[name])
    wanted.difference_update(cells["reasons"])
    if "page_objections" in cells:
        wanted.intersection_update(cells["independent_primaries"])
    wanted.difference_update(tables["blocked_regions"])
    for track in tables["tracks"].values():
        wanted.difference_update(track["region_ids"])
    prior = defaultdict(list)
    for step in proof["physical"]:
        for rid in wanted & step["reasons"].keys():
            causes = step["reasons"][rid]
            if not prior[rid]:
                # A pre-existing request is a semantic/table veto. Only a
                # later fixed-point round can repeat a prior physical loss.
                prior[rid].extend(causes)
            else:
                prior[rid].extend(t for t in causes if t["reason"] != "requested")
    return {
        rid: events
        for rid, events in prior.items()
        if {t["reason"] for t in events} in ({"interacting_geometry"}, {"alignment_changed"})
    }


def _unlinked(p, m, o, decision):
    actors, links, owners = track_scope._links(p, m, decision)
    banned = set().union(*actors.values(), o["screen"]["cardinality"]["unresolved_instances"])
    if decision:
        for t in decision["tables"].values():
            banned.update(owners[i] for i in t["line_ids"])
        for r in decision["regions"]:
            for i in r["line_ids"]:
                if owners[i] != r["id"]:
                    banned.update((owners[i], r["id"]))
    return {rid for rid, ids in links.items() if not ids - {rid}} - banned


def _paired(r, claim, local, i):
    second = claim["second"]
    if (
        not second
        or claim["canonical_mask"] != "proposed"
        or second["instance"] != "primary"
        or second["peer"] is not None
        or claim["first_same_role"]
        or claim["second_same_role"]
        or r["semantic_role"] in cardinality.ANCHORS
        or set(r["ownership_confidence_mask"].values()) != {"proposed"}
        or local["owners"]["captions"][i].get("incoming_disputes")
    ):
        return False
    if any(
        not r[f] or r[f] != second[f] or claim["fields"][f] != "matched_proposal"
        for f in ("semantic_role", "region_kind")
    ):
        return False
    for head in ("fill", "chrome"):
        proof = local[head]["regions"][i]["proof"]
        if proof and "distinct_group" in proof:
            return False
    return True


def _isolated(base, i, rects, references):
    """Use every other proposal, every assigned envelope and every vertex mean."""
    rect = rects[i]
    if geometry_checks.intersects(rects, rect).sum() != 1:
        return False
    own = base.owners == i
    for bounds in (base.boxes, base.poly):
        native = bounds[base.ids]
        if (
            (native[own] - rect * base.extent) * (1, 1, -1, -1) < 0
        ).any() or geometry_checks.intersects(native[~own], rect * base.extent).any():
            return False
    centers = base.centers[base.ids, :2] / base.extent[:2]
    inside = ((centers >= rect[:2]) & (centers <= rect[2:])).all(axis=1)
    if not np.array_equal(inside, own):
        return False
    # Actual four-wall PDF compartments are a stronger check than the
    # generic shared-wall tolerance. Do not retain a competing position.
    refs = references[tuple(base.own[i])]
    limit = np.minimum(verified_rules._PIXEL, verified_rules._SHARED * base.extent)
    return all((np.abs(b * base.extent - base.rects[i]) <= limit).all() for _, b in refs)


def _snaps(base, i, m, o, events, erased):
    """An omitted neighbor cannot be the sole witness to a snapped coordinate."""
    r = base.regions[i]
    rid = r["id"]
    replay = defaultdict(set)
    for item in events:
        if item["reason"] == "alignment_changed":
            check(
                item["original_px"] == base.rects[i, masks.SIDES.index(item["side"])]
                and item["original_px"] != item["without_blocked_px"],
                "Detached independent alignment",
            )
            replay[item["side"]].add(item["without_blocked_px"])
        else:
            check(
                item["peer"] in base.index and item["peer"] != rid, "Detached physical interaction"
            )
    for other, item in local_isolation._alignment(base, erased - {rid}):
        if other == rid:
            replay[item["side"]].add(item["without_blocked_px"])
    snapped = []
    for j, side in enumerate(masks.SIDES):
        e = r["edge_details"][side]
        x, n = base.rects[i, j], base.extent[j]
        original = o["local"]["rules"]["regions"][i]["edges"][side]
        band = m["rules"]["regions"][i]["edges"][side]
        if "shared_wall" in original["proof"] or "vector_conflict" in e:
            return None
        clear = band["status"] == "weak_or_open" and not band["paths"]
        if e["status"] == "no_supported_rule" and not replay[side] and clear:
            continue
        if e["status"] != "observed":
            return None
        if e["measured_px"] == x and not replay[side]:
            if clear or original["status"] in ("paired_raster", "pdf_and_raster"):
                continue
            return None
        candidates = replay[side] | {x, e["measured_px"]}
        if (
            max(candidates) - min(candidates)
            > min(verified_rules._PIXEL, verified_rules._SHARED * n)
            or original["status"] not in ("paired_raster", "pdf_and_raster")
            or original["center_px"] != x
            or not all(verified_rules._positive(band, {}, n, c, e)["mask"] for c in candidates)
        ):
            return None
        snapped.append(side)
    return snapped


def analyze(p, m, o, row, data, proof, review, page, *, frame):
    """Read authenticated inputs from allocation_support.prepare, without reopening cells."""
    if (
        not proof
        or "function" in proof
        or "maritime" in proof
        or m["targeted"]
        or p["role"] not in ("F", "R")
    ):
        return {}
    events = _vetoes(proof, frame)
    if not events:
        return {}
    check(
        address(p["native_ref"]) == address(row) == address(m) == address(o)
        and p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        == row["proposal_sha256"]
        and address(row) == (page["source_sha256"], page["source_page_index"])
        and row["raster_sha256"] == p["raster_sha256"] == page["raster_sha256"]
        and row["native_record_sha256"] == p["native_ref"]["record_sha256"]
        and row["review_call_id"] == m["semantic"]["refs"]["call_id"]
        and row["attribute_call_id"] == (review["call_id"] if review else None)
        and all(step["proposal_sha256"] == p["proposal_sha256"] for step in proof["physical"])
        and proof["target_sha256"] == sha(encode(data))
        and row["source_decision"] == "bill_measured"
        and row["role"] == p["role"] == page["role"]
        and row["split"] == p["split"] == page["split"] in ("train", "expansion")
        and row["use"] == p["use"] == page["use"] == "bill"
        and row["annotation_lane"] == m["annotation_lane"] in {"development", "known_form"}
        and row["route"] == "review"
        and not row["annotation_holds"]
        and p["stratum"] != "exposed"
        and row["training_approved"] is row["transfer_approved"] is False,
        "Unbound independent geometry",
    )
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    if blocks:
        return {}
    candidates = events.keys() & _unlinked(p, m, o, decision)
    if not candidates:
        return {}
    base = geometry_checks.Baseline(page, p)
    supported, contested = allocation_support._placements(m, base)
    slots = dict(
        zip(data["region_order"], data["regions"][: len(data["region_order"])], strict=True)
    )
    check(
        slots.keys() == base.index.keys() == frame.boxes.keys()
        and len(slots) == len(data["region_order"])
        and candidates <= slots.keys()
        and not candidates.intersection(frame.eligible),
        "Detached independent slots",
    )
    rects = np.asarray([frame.boxes[rid] for rid in base.index])
    check(
        rects.shape == (len(slots), 4)
        and (rects >= 0).all()
        and (rects <= 1).all()
        and (rects[:, 2:] > rects[:, :2]).all(),
        "Invalid independent allocation",
    )
    references = ml_boxes._compartments(m, base.extent)
    erased = set(proof["erased"])
    out = {}
    for rid in sorted(candidates & supported.keys() - contested):
        token = slots[rid]
        check(
            not any(token["mask"].values()) and all(v is None for v in token["values"].values()),
            "Independent geometry cannot modify active cells",
        )
        i = base.index[rid]
        r, q = p["regions"][i], m["semantic"]["regions"][i]
        check(rid == q["region_id"], "Wrong independent region order")
        if (
            rid in m["allocation"]["allocation_px"]
            or not np.array_equal(rects[i], base.rects[i] / base.extent)
            or frame.boxes[rid] != r["box_norm_canonical"]
            or frame.boxes[rid] != o["screen"]["boxes"][rid]
            or set(base.own[i]).intersection(p["diagnostics"]["conflicting_native_ids"])
            or not _paired(r, q, o["local"], i)
            or not _isolated(base, i, rects, references)
        ):
            continue
        snaps = _snaps(base, i, m, o, events[rid], erased)
        if snaps is None:
            continue
        out[rid] = dict(
            source="independent_geometry",
            coordinates=dict(zip(masks.XY, frame.boxes[rid], strict=True)),
            reason="isolated_assignment_after_physical_veto",
            evidence=dict(
                native_ids=base.own[i], prior_veto=events[rid][0]["reason"], snapped_sides=snaps
            ),
        )
    return out
