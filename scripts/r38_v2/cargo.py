"""Role and kind for a jointly witnessed, physically withheld cargo pair.

Only on an authenticated conditional-fields page. The immutable local proof still
excludes both cells. Never feed these claims to the box, table or paint readers.
The physical tests below only check that a veto cannot reassign the cargo lines.
Neither a whitespace boundary nor an exact position is being certified.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from scripts.r38_refine import (
    cargo_components,
    defect_scope,
    geometry_checks,
    local_isolation,
    masks,
    rejected_attributes,
    verified_rules,
)
from scripts.r38_supervision.store import address, check, encode, sha

from .claims import Claim

_ROLES = ("cargo_header", "cargo_canvas")
_FIELDS = ("semantic_role", "region_kind")


def _scope(page):
    row = page.manifest
    ml = page.ml
    return (
        ml is not None
        and row["role"] == "F"
        and row["use"] == "bill"
        and row["logical_index"] == 0
        and row["route"] == "review"
        and row["source_decision"] == "bill_measured"
        and not row["annotation_holds"]
        and row["split"] == ml["split"] in ("train", "expansion")
        and row["annotation_lane"] == ml["annotation_lane"] in ("development", "known_form")
        and page.index["scope"] == page.local_index["scope"] == "local"
        and ml["view"] == "conditional_fields"
        and ml["field_supervision_approved"] is True
        and row["training_approved"] is ml["training_approved"] is False
        and row["transfer_approved"] is ml["transfer_approved"] is False
        and row["review_call_id"] is not None
        and row["attribute_call_id"] is not None
    )


def _vacant(ml, pair):
    t = ml["targets"]
    if (
        any(t["conditioning"]["mask"].values())
        or any(any(v["mask"].values()) for g in t["tables"].values() for v in g)
        or any(v["values"][k] in _ROLES for v in t["regions"] for k in _FIELDS)
        or pair.intersection(ml["bounds"])
        or pair.intersection(ml["drawn"])
    ):
        return False
    for rid in pair:
        i = t["region_order"].index(rid)
        slot = t["regions"][i]
        if any(
            slot["mask"][k] is not False or slot["values"][k] is not None for k in masks.REGION
        ) or any(ml["border_present"][rid][k] is not None for k in masks.SIDES):
            return False
    return True


def _history(o, review, attr, pair):
    """Prior rejected answers can veto a claim but can never corroborate one."""
    for history, final in ((o.get("cell_history"), review), (o["attribute_history"], attr)):
        if history is None:
            if final["previous_attempt"] is not None:
                return False
            continue
        failures = []
        prev = final["previous_attempt"]
        while prev is not None:
            if prev["status"] == "answered":
                failures.append((prev["call_id"], prev["response_sha256"]))
            prev = prev["previous_attempt"]
        check(
            failures
            and failures[::-1]
            == [(item["call_id"], item["response_sha256"]) for item in history["attempts"]]
            and history["review_sha256"] == sha(encode(final))
            and history["proposal_sha256"] == o["proposal_sha256"]
            and history["training_approved"] is False,
            "Detached cargo review history",
        )
        if history["blocked_tracks"] or history["blocked_regions"]:
            return False
    cell = o.get("cell_history")
    if cell and (
        cell["page_role_conflict"]
        or cell["withhold_page_role"]
        or cell["disputed_spans"]
        or pair.intersection(cell["withheld_fields"])
        or any(q["id"] in pair for q in cell["objections"])
    ):
        return False
    if o["attribute_history"]:
        rejected_attributes.conflicts(o)
        for past in o["attribute_history"]["attempts"]:
            if (
                "missing_reports" not in past
                or past["missing_reports"]
                or past["invalid_missing"]
                or pair.intersection(past["invalid_cell_citations"])
                or pair.intersection(past["verified_bands"])
                or pair.intersection(past.get("center_objections", {}))
            ):
                return False
    return True


def _assignment(base, o, claim, w):
    """Bind all citations to the original native partition, including uncited spans."""
    slots = o["local"]["columns"]["tables"]["cargo"]["slots"]
    if [v["native_ids"] for v in slots if v["used"]] != claim["groups"]:
        return False
    for rid, cited in ((w["header"], w["header_ids"]), (w["body"], w["entry_ids"])):
        own = base.own[base.index[rid]]
        if own != w["native_ids"][rid] or not set(cited) <= set(own).intersection(
            claim["line_ids"]
        ):
            return False
        atoms = [a for a in o["local"]["owners"]["spans"] if a["region_id"] == rid]
        if {a["native_idx"] for a in atoms} != set(own) or any(
            a["layout_supported"] is not True or a["reasons"] for a in atoms
        ):
            return False
    return True


def _apart(a, b):
    """Require the same separating axis and direction in every frame."""
    return (
        (a[..., 2:] <= b[..., :2]).all(axis=0).any(axis=-1)
        | (b[..., 2:] <= a[..., :2]).all(axis=0).any(axis=-1)
    ).all()


def _separate(base, pair, frames):
    # The other cargo cell can meet a detector tail but never its center,
    # its actual detection/polygon, or the area allocated to the first cell.
    ix = [base.index[rid] for rid in pair]
    if (
        not (frames[..., :2] < frames[..., 2:]).all()
        or not (frames >= 0).all()
        or not (frames <= base.extent).all()
        or not _apart(frames[:, ix[0]], frames[:, ix[1]])
    ):
        return False
    others = [j for j in range(len(base.index)) if j not in ix]
    foreign = base.ids[~np.isin(base.owners, ix)]
    xy = base.centers[base.ids, :2]
    for j in ix:
        own = base.own[j]
        box = frames[:, j, None]
        inside = ((xy >= box[..., :2]) & (xy <= box[..., 2:])).all(axis=-1)
        if not (inside == (base.owners == j)).all() or not _apart(box, frames[:, others]):
            return False
        peer = base.ids[base.owners != j]
        for envelopes in (base.boxes, base.poly):
            if (
                not _apart(box, envelopes[None, foreign])
                or not _apart(frames[:, others, None], envelopes[None, own])
                or not _apart(envelopes[None, own, None], envelopes[None, peer])
            ):
                return False
    return True


def _shared(base, m, rects, held, body, adjustment):
    """Prove the two raster peaks refer to one declared path.

    A second printed band can make the coordinate ambiguous. Every declaration
    must keep every center on its original side, including those on the peer.
    """
    j = base.index[body]
    if adjustment["side"] != "bottom" or adjustment["original_px"] != rects[j, 3]:
        return None
    neighbors = [
        k
        for rid, k in base.index.items()
        if rid in held
        and base.regions[k]["semantic_role"] == "freight_charges"
        and rects[k, 1] == rects[j, 3]
        and min(rects[k, 2], rects[j, 2]) > max(rects[k, 0], rects[j, 0])
    ]
    if len(neighbors) != 1 or not base.own[neighbors[0]]:
        return None
    k = neighbors[0]
    old = rects[j, 3]
    new = adjustment["without_blocked_px"]
    if not 0 < old - new <= min(verified_rules._PIXEL, verified_rules._SHARED * base.extent[1]):
        return None
    last = base.centers[base.own[j], 1].max()
    first = base.centers[base.own[k], 1].min()
    matches = []
    alternatives = set()
    for i, side in ((j, "bottom"), (k, "top")):
        edge = base.regions[i]["edge_details"][side]
        if (
            edge["status"] != "observed"
            or edge["canonical_px"] != old
            or len(edge.get("vector_matches", ())) != 1
            or (i == j and edge["measured_px"] != new)
        ):
            return None
        paths = m["rules"]["regions"][i]["edges"][side]["paths"]
        candidates = [p for p in paths if verified_rules._match_path(edge, p, {})]
        if (
            len(candidates) != 1
            or any(not last < p["center_px"] < first for p in paths)
            or abs(candidates[0]["center_px"] - old) > verified_rules._PIXEL
        ):
            return None
        alternatives.update(p["center_px"] for p in paths)
        matches.append(
            (
                edge["span_px"],
                edge["vector_matches"][0]["object_id"],
                candidates[0]["center_px"],
                candidates[0]["width_pt"],
            )
        )
    replay = rects.copy()
    replay[j, 3] = new
    if (
        matches[0] != matches[1]
        or not matches[0][1]
        or base.summary(replay) != base.summary(rects)
        or base._order(replay) != base._order(rects)
        or (geometry_checks._overlaps(replay) > geometry_checks._overlaps(rects)).any()
    ):
        return None
    evidence = dict(
        peer=base.regions[k]["id"],
        path_center_px=matches[0][2],
        compared_px=sorted(alternatives),
        shift_px=float(old - new),
    )
    return replay, evidence


def _physical(p, m, o, native, base, w, pair, held):
    replay = local_isolation.isolate(p, m, o, native, held)
    blocked = set(replay["blocked_regions"])
    if not held < blocked <= held | pair:
        return None
    reasons = [q["reason"] for rid in pair for q in replay["reasons"].get(rid, ())]
    if set(reasons) - {"interacting_geometry", "alignment_changed"}:
        return None
    rects = local_isolation._post(base, m["allocation"], o["screen"])
    cuts = verified_rules._cuts(m, p, native["deskew_wh"])
    if any(
        src in held and dst in pair
        for src, dst, _ in local_isolation._dependencies(p, m, o, base, cuts, rects, rects)
    ):
        return None
    raw = np.asarray([r["box_norm_raw_vlm"] for r in base.regions]) * base.extent
    frames = [raw, base.rects, rects]
    shifts = list(local_isolation._alignment(base, held))
    if shifts:
        if len(shifts) != 1 or shifts[0][0] != w["body"] or reasons.count("alignment_changed") != 1:
            return None
        result = _shared(base, m, rects, held, w["body"], shifts[0][1])
        if not result:
            return None
        changed, evidence = result
        frames.append(changed)
        rule = "cargo_shared_stroke"
    else:
        if set(reasons) != {"interacting_geometry"}:
            return None
        # Demonstrate the actual final-frame hull objection, not just a
        # stale interaction from an unverified original placement.
        hull = rects.copy()
        np.minimum.at(hull[:, :2], base.owners, base.boxes[base.ids, :2])
        np.maximum.at(hull[:, 2:], base.owners, base.boxes[base.ids, 2:])
        peers = sorted(
            rid
            for rid in held
            if geometry_checks.intersects(
                hull[[base.index[i] for i in pair]], hull[base.index[rid]]
            ).any()
        )
        if not peers:
            return None
        rule = "cargo_separate_native"
        evidence = dict(hull_peers=peers)
    if not _separate(base, pair, np.stack(frames)):
        return None
    return rule, evidence


def claims(page):
    """Derive two categorical fields on each of two erased slots or none."""
    if not _scope(page):
        return ()
    proof = page.local_trace["proof"]
    cells = proof["cells"]
    if (
        not cells.get("page_objections")
        or "cargo_types" in cells
        or proof["masked_role"] is not True
        or proof["erased_tracks"] != sorted(masks.TABLES)
        or proof["tables"]["tracks"]["cargo"]["blocked"]
        or proof["tables"]["tracks"]["cargo"]["observation_status"] != "supported_groups"
    ):
        return ()
    p = page.proposal
    actors = [v for v in p["regions"] if v["semantic_role"] in _ROLES]
    pair = {v["id"] for v in actors}
    lost = set(proof["erased"])
    if (
        len(actors) != 2
        or {v["semantic_role"] for v in actors} != set(_ROLES)
        or any(v["semantic_role"] != v["region_kind"] for v in actors)
        or not pair <= lost.intersection(cells["blocked_regions"])
        or any(cells["reasons"].get(rid) != ["dependent_role"] for rid in pair)
        or not _vacant(page.ml, pair)
    ):
        return ()
    if any(
        not v or v["status"] != "answered" or v["errors"] or not v["decisions"]
        for v in (page.cell, page.attribute)
    ):
        return ()
    m, o = page.measurement, page.observation
    if m["comparison_derivation"] or not _history(o, page.cell, page.attribute, pair):
        return ()
    base = geometry_checks.Baseline(page.native, p)
    if not defect_scope._unsafe_lines(p, m).isdisjoint(
        ix for rid in pair for ix in base.own[base.index[rid]]
    ):
        return ()
    check(
        all(
            address(v) == page.key and v["proposal_sha256"] == p["proposal_sha256"]
            for v in (page.manifest, page.local_trace, page.ml, m, o)
        )
        and proof["target_sha256"] == sha(encode(page.local["targets"]))
        and list(base.index) == page.ml["targets"]["region_order"],
        "Detached cargo parent",
    )
    s = SimpleNamespace(checks={page.key: page.cell}, attributes={page.key: page.attribute})
    w = cargo_components.witness(
        p, m, o, page.manifest, page.native, proof, lost, page.attribute, s
    )
    if not w or not _assignment(base, o, page.attribute["decisions"]["tables"]["cargo"], w):
        return ()
    physical = _physical(p, m, o, page.native, base, w, pair, lost - pair)
    if not physical:
        return ()
    rule, details = physical
    witness = dict(
        header=w["header"],
        body=w["body"],
        heading_ids=w["header_ids"],
        entry_ids=w["entry_ids"],
        cell_review_sha256=w["cell_review_sha256"],
        attribute_review_sha256=w["attribute_review_sha256"],
        **details,
    )
    return tuple(
        Claim(("region", w[kind], field), role, rule, witness)
        for kind, role in zip(("header", "body"), _ROLES, strict=True)
        for field in _FIELDS
    )
