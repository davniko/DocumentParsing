"""ML-only independent allocations with measured evidence for enclosure.

Leave the signed local and later-component readers intact. No coordinates
are moved. Polygon support uses the unsimplified deskew observation, ink
support uses already measured physical sides. An unrelated compound can
only coexist with the *original* stronger rectangle check. No transfer of
absence, tables, actor identity, print, or global controls.
"""

from __future__ import annotations

import sys

import numpy as np

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import check, encode, sha

from . import (
    allocation_support,
    attribute_chrome,
    attribute_targets,
    geometry_checks,
    independent_boxes,
    ink,
    local_isolation,
    masks,
    ml_boxes,
    track_scope,
    verified_rules,
)


def modules():
    return [
        sys.modules[__name__],
        extents,
        ink,
        *attribute_chrome.modules(),
        *independent_boxes.modules(),
    ]


def _separated(line, rid, affected, r, rect, extent, measured, observed):
    """Cover every protruding side, including corner cases; no borrowed walls."""
    if (
        line["region_id"] != rid
        or line["center_outside"] is not False
        or line["status"] not in {"padding_consistent", "rule_separated"}
        or not line["dark_pixels"]
        or line["dark_beyond_pixels"] != 0
        or line["sides"].keys() != {masks.SIDES[j] for j in affected}
    ):
        return None
    proof = {}
    for j in affected:
        side = masks.SIDES[j]
        a = line["sides"][side]
        if (
            a["uncertainty"] is not None
            or a["weak_outside"]
            or a["dark_outside"]
            or not a["dark_inside"]
            or a["crossing_components"]
        ):
            return None
        edge = r["edge_details"][side]
        band = measured[side]
        if a["status"] == "rule_separated":
            e = observed[side]
            if (
                a["wall_status"] != "observed"
                or edge["status"] != "observed"
                or not a["dark_on_rule"]
                or a["weak_wall_to_interior"] is not False
                or not e["mask"]
                or not e["coordinate_mask"]
                or e["status"] not in ("paired_raster", "pdf_and_raster")
                or "shared_wall" in e["proof"]
                or e["center_px"] != rect[j]
                or not verified_rules._positive(band, {}, extent[j], rect[j], edge)["mask"]
            ):
                return None
        elif a["status"] == "padding_consistent":
            if (
                a["weak_edge_pixels"]
                or a["wall_status"] != "no_supported_rule"
                or edge["status"] != "no_supported_rule"
                or r["vlm_borders"][side] is not False
                or band["status"] != "weak_or_open"
                or band["paths"]
            ):
                return None
        else:
            return None
        proof[side] = a["status"]
    return proof if line["status"] in proof.values() else None


def _enclosed(base, i, rects, references, lines, m, o):
    """Keep isolation and compartment tests. Resolve only envelope disputes."""
    box = rects[i]
    if geometry_checks.intersects(rects, box).sum() != 1:
        return None
    own = base.owners == i
    centers = base.centers[base.ids, :2] / base.extent[:2]
    inside = ((centers >= box[:2]) & (centers <= box[2:])).all(axis=1)
    if not np.array_equal(inside, own):
        return None
    # Compare in the original deskewed pixel frame. Normalizing then
    # multiplying back can make a coincident boundary cross by one ULP.
    rect = base.rects[i]
    limit = np.minimum(verified_rules._PIXEL, verified_rules._SHARED * base.extent)
    if not all(
        (np.abs(b * base.extent - rect) <= limit).all() for _, b in references[tuple(base.own[i])]
    ):
        return None
    foreign = base.ids[~own]
    if geometry_checks.intersects(base.poly[foreign], rect).any():
        return None
    # A transformed bounding rectangle can include empty corners outside
    # the enclosing box of the transformed OCR vertices. Never discount
    # foreign polygon intersections, even if an adjacent rule is strong.
    spill = (base.boxes[base.ids[own]] - rect) * (1, 1, -1, -1) < 0
    outside = base.ids[own][spill.any(axis=1)].tolist()
    incoming = foreign[geometry_checks.intersects(base.boxes[foreign], rect)].tolist()
    r = base.regions[i]
    rid = r["id"]
    separated = []
    for native in base.own[i]:
        affected = np.flatnonzero((base.poly[native] - rect) * (1, 1, -1, -1) < 0)
        if native not in outside:
            if len(affected) or native in lines:
                return None
            continue
        line = lines.get(native)
        if not line or line["region_id"] != rid:
            return None
        if not len(affected):
            if line["status"] != "box_only" or line["sides"] or line["center_outside"] is not False:
                return None
            continue
        sides = _separated(
            line,
            rid,
            affected,
            r,
            rect,
            base.extent,
            m["rules"]["regions"][i]["edges"],
            o["local"]["rules"]["regions"][i]["edges"],
        )
        if not sides:
            return None
        separated.append(dict(native_idx=native, sides=sides))
    normalized = box * base.extent
    nominal = (base.boxes[base.ids[own]] - normalized) * (1, 1, -1, -1) < 0
    nominal_out = base.ids[own][nominal.any(axis=1)].tolist()
    nominal_in = foreign[geometry_checks.intersects(base.boxes[foreign], normalized)].tolist()
    if not (nominal_out or nominal_in):
        # This module may resolve a demonstrable enclosure veto only.
        return None
    if separated:
        method = "separated_ink"
    elif outside or incoming:
        method = "polygon_envelope"
    else:
        method = "pixel_round_trip"
    return dict(
        method=method,
        normalized_outside=nominal_out,
        normalized_incoming=nominal_in,
        outside=outside,
        incoming=incoming,
        separated=separated,
    )


def _component(p, m, o, row, proof, base, decision):
    """Expand all ambiguous actors through table, OCR and physical dependencies."""
    cells = proof["cells"]
    compounds = {r["id"] for r in decision["regions"] if r["basis"] == "compound"}
    if (
        not compounds
        or decision["missing"] != []
        or not cells.get("page_objections")
        or not compounds <= set(cells["blocked_regions"]) & set(proof["erased"])
        or any("compound" not in cells["reasons"].get(rid, ()) for rid in compounds)
    ):
        return None
    actors, links, owners = track_scope._links(p, m, decision)
    for name, t in decision["tables"].items():
        actors[name].update(owners[u] for u in t["line_ids"])
        for rid in actors[name]:
            links[rid].update(actors[name])
    for r in decision["regions"]:
        rid = r["id"]
        for native in r["line_ids"]:
            other = owners[native]
            links[rid].add(other)
            links[other].add(rid)
    start = local_isolation._post(base, m["allocation"], o["screen"])
    final, _ = allocation_support._frame(base, p, m, o, row, proof)
    cuts = verified_rules._cuts(m, p, p["deskew_wh"])
    for a, b, _ in local_isolation._dependencies(p, m, o, base, cuts, start, final):
        links[a].add(b)
        links[b].add(a)
    for i, adj in enumerate(local_isolation._interactions(base, start, final)):
        links[base.regions[i]["id"]].update(base.regions[j]["id"] for j in np.flatnonzero(adj))
    denied = set(compounds)
    pending = list(compounds)
    while pending:
        others = links[pending.pop()] - denied
        pending.extend(others)
        denied.update(others)
    return dict(method="separate_compound", compounds=sorted(compounds), excluded=sorted(denied))


def _separate(component, base, i, decision, events, proof, o):
    r = base.regions[i]
    rid = r["id"]
    me = decision["regions"][i]
    own = [s for s in o["local"]["owners"]["spans"] if s["region_id"] == rid]
    if (
        rid not in proof["cells"]["independent_primaries"]
        or rid in component["excluded"]
        or any(e.get("peer") in component["excluded"] for e in events)
        or me["basis"] not in ("fixed", "mixed", "issuer")
        or not me["line_ids"]
        or not set(me["line_ids"]) <= set(base.own[i])
        or attribute_chrome._conflicts(r, me)
        or sorted(s["native_idx"] for s in own) != base.own[i]
        or any(not s["layout_supported"] or s["reasons"] for s in own)
    ):
        return None
    return dict(component, cited=me["line_ids"])


def analyze(p, m, o, row, data, proof, review, page, *, frame):
    """Preserve prior results verbatim. Supplement only authenticated local covers."""
    prior = independent_boxes.analyze(p, m, o, row, data, proof, review, page, frame=frame)
    if (
        not proof
        or p["role"] != "F"
        or m["targeted"]
        or "function" in proof
        or "maritime" in proof
        or "localized_objections" in proof["cells"]
    ):
        return prior
    events = independent_boxes._vetoes(proof, frame)
    remaining = events.keys() - prior.keys()
    if not remaining:
        return prior
    # The original reader performed the page / target binding before any
    # attribute veto. The only separable veto is a named remote compound.
    decision, blocks, _ = attribute_targets.decide(p, o, review)
    if review and (not decision or decision["missing"] != []):
        return prior
    if blocks and blocks != {"attribute_compound"}:
        return prior
    # Reject semantic and inventory vetoes before replaying geometry.
    remaining = {
        r["id"]
        for i, r in enumerate(p["regions"])
        if r["id"] in remaining
        and r["id"] not in m["allocation"]["allocation_px"]
        and r["id"] == m["semantic"]["regions"][i]["region_id"]
        and independent_boxes._paired(r, m["semantic"]["regions"][i], o["local"], i)
        and (not decision or not attribute_chrome._conflicts(r, decision["regions"][i]))
    }
    if not remaining:
        return prior
    remaining &= independent_boxes._unlinked(p, m, o, decision)
    if not remaining:
        return prior
    base = geometry_checks.Baseline(page, p)
    supported, contested = allocation_support._placements(m, base)
    remaining &= supported.keys() - contested
    if not remaining:
        return prior
    slots = dict(
        zip(data["region_order"], data["regions"][: len(data["region_order"])], strict=True)
    )
    check(
        slots.keys() == base.index.keys() == frame.boxes.keys()
        and len(slots) == len(data["region_order"])
        and remaining <= slots.keys()
        and not remaining.intersection(frame.eligible),
        "Detached enclosure slots",
    )
    rects = np.asarray([frame.boxes[rid] for rid in base.index])
    check(
        rects.shape == (len(slots), 4)
        and (rects >= 0).all()
        and (rects <= 1).all()
        and (rects[:, 2:] > rects[:, :2]).all(),
        "Invalid enclosure frame",
    )
    references = ml_boxes._compartments(m, base.extent)
    component = None
    if not blocks:
        audit = m["ink"]
        lines = {t["native_idx"]: t for t in audit["lines"]}
        check(
            audit["proposal_sha256"] == p["proposal_sha256"]
            and audit["training_approved"] is False
            and audit["deskewed_bgr_sha256"] == m["rules"]["deskewed_bgr_sha256"]
            and sha(encode(audit)) == m["allocation"]["ink_sha256"]
            and len(lines) == len(audit["lines"])
            and sorted(lines) == base.before["strict_spills"],
            "Detached enclosure ink",
        )
    erased = set(proof["erased"])
    for rid in sorted(remaining):
        i = base.index[rid]
        r, q = base.regions[i], m["semantic"]["regions"][i]
        token = slots[rid]
        check(
            q["region_id"] == rid
            and not any(token["mask"].values())
            and all(v is None for v in token["values"].values()),
            "Detached enclosure parent",
        )
        if (
            not np.array_equal(rects[i], base.rects[i] / base.extent)
            or frame.boxes[rid] != r["box_norm_canonical"]
            or frame.boxes[rid] != o["screen"]["boxes"][rid]
            or set(base.own[i]).intersection(p["diagnostics"]["conflicting_native_ids"])
        ):
            continue
        if blocks:
            if (
                q["status"] != "matched_proposal"
                or q["reasons"]
                or not independent_boxes._isolated(base, i, rects, references)
            ):
                continue
            if component is None:
                component = _component(p, m, o, row, proof, base, decision)
                if component is None:
                    return prior
            support = _separate(component, base, i, decision, events[rid], proof, o)
        else:
            support = _enclosed(base, i, rects, references, lines, m, o)
        if support is None:
            continue
        snaps = independent_boxes._snaps(base, i, m, o, events[rid], erased)
        if snaps is None:
            continue
        prior[rid] = dict(
            source="independent_geometry",
            coordinates=dict(zip(masks.XY, frame.boxes[rid], strict=True)),
            reason="independent_enclosure_after_physical_veto",
            evidence=dict(
                native_ids=base.own[i],
                prior_veto=events[rid][0]["reason"],
                snapped_sides=snaps,
                enclosure=support,
            ),
        )
    return prior
