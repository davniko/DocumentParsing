"""Conditional cuts witnessed by a perpendicular native PDF stroke.

An open side can hit the antialiased edge of a rule that continues through
several cells. Reader intent on the cut, occupancy, inverse and directional
screens, and paper requirements still apply. The crossing itself requires an
independent unique opaque path predicting the complete measured footprint
and byte-identical rendered profiles in two disjoint control strips. No
estimate of antialias spread, rounding tolerance, or search for a white
subinterval. This does not assert an absent stroke on any other span.

Supply authenticated measurements and the original VectorIndex.get result.
The caller guards inventory and audit pins. No change of coordinates, prior
observations, packet decisions or permissions. Proof references use the same
roots as clear_ends. No PDF text or rendered pixels are exported.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from scripts.r38_refine import (
    clear_ends,
    geometry_checks,
    open_edges,
    rule_audit,
    verified_fill,
    verified_rules,
)
from scripts.r38_refine.ink_layout import SIDES
from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import check


def _candidate(slot, prior, opened, drawn):
    side = SIDES[slot]
    return (
        opened["edges"][side]["reasons"] == ["nonpaper_cut"]
        and not any(
            o["edges"][side]["coordinate_mask"] or o["edges"][side]["weight_mask"]
            for o in (prior, opened, drawn)
        )
        and any(
            prior["edges"][SIDES[j]]["status"] == "pdf_and_raster"
            for j in (1 - slot % 2, 3 - slot % 2)
        )
    )


def needs_assets(m, p, rules, opens, more):
    """Cheap prefilter only. Do not fetch more assets on noncandidate pages."""
    check(
        all(o["proposal_sha256"] == p["proposal_sha256"] for o in (m, rules, opens, more)),
        "Detached path screen",
    )
    if p["regions"] is None or p["raster_only"] or p["deskew_applied"]:
        return False
    return any(
        _candidate(slot, prior, opened, drawn)
        for prior, opened, drawn in zip(
            rules["regions"], opens["regions"], more["regions"], strict=True
        )
        for slot in range(4)
    )


def _motion(base, rects, more):
    """Exclude cells that can move and any cell with which they overlap.

    Relocalization only considers white measured footprints and its guard
    forbids any increase of pairwise intersection. A disjoint cell therefore
    cannot move into the occupancy margin of an accepted cut.
    """
    affected = set()
    for i, region in enumerate(more["regions"]):
        if any(e["reasons"] == ["white_measured_footprint"] for e in region["edges"].values()):
            affected.update(
                base.regions[k]["id"]
                for k in np.flatnonzero(geometry_checks.intersects(rects, rects[i]))
            )
    return affected


def _cross(view, index, axis, band, endpoint, controls):
    """Project the single original segment, independent of directional width."""
    start, stop = controls
    (path,) = band["paths"]
    if len(path["witnesses"]) != 1:
        return None
    witness = path["witnesses"][0]
    # Include partial competitors. Do not pick among parallel declarations,
    # including clipped, dashed or hairline paths, by their order or score.
    lo, hi = band["band_px"]
    candidates = [
        (a, b, center, obj)
        for a, b, center, obj in index.rules[axis]
        if a < stop and b > start and lo <= center <= hi
    ]
    if len(candidates) != 1:
        return None
    a, b, center, obj = candidates[0]
    width = obj["width_px"]
    if not (
        obj["object_id"] == witness["object_id"]
        and [a, b] == witness["span_px"]
        and a <= start < stop <= b
        and len(obj["object_id"]) == 1
        and obj["kind"] == witness["kind"] == "stroke"
        and obj["rgba"] == [0, 0, 0, 255]
        and not obj["clipped"]
        and not obj["dashed"]
        and obj["p1"][axis] == obj["p2"][axis] == center == path["center_px"]
        and obj["width_pt"] == path["width_pt"]
        and width is not None
        and width == path["width_px"]
        and width > 0
    ):
        return None
    left, right = center - width / 2, center + width / 2
    if not (
        left <= endpoint <= right
        and (lo, hi) == (math.floor(left), math.ceil(right))
        and 0 < lo < hi < view.shape[1]
    ):
        return None
    # Match the entire measured band, including antialias samples. Require
    # every fully covered sample to be black and both neighboring rows to
    # be white. A continuation, fill step or changing profile vetoes the cut.
    patch = view[start:stop, lo - 1 : hi + 1]
    profile = patch[0, 1:-1, 0]
    if (
        profile.min() != 0
        or profile.max() >= 255 - rule_audit._DARK
        or not (patch[:, 1:-1] == profile[None, :, None]).all()
        or patch[:, [0, -1]].min() != 255
        or view[start:stop, math.ceil(left) : math.floor(right)].any()
    ):
        return None
    return dict(
        object_id=list(obj["object_id"]),
        center_px=center,
        width_px=width,
        declared_span_px=[a, b],
        projected_band_px=[lo, hi],
        exact_profile=True,
    )


def _observe(m, p, page, image, index, base, rects, i, slot, prior, old):
    r = base.regions[i]
    side = SIDES[slot]
    axis = slot % 2
    audit = m["rules"]["regions"][i]
    b = audit["edges"][side]
    proof = dict(
        source=f"proposal/regions/{i}/edge_details/{side}",
        band=f"row/rules/regions/{i}/edges/{side}",
        primitive_sha256=p["primitive_sha256"],
        endpoints=[],
    )
    failure = open_edges._screen(i, r, slot, b, proof) or open_edges._space(
        base, rects, i, slot, proof
    )
    check(failure is None, "Detached opening evidence")
    rect = rects[i]
    x = float(rect[slot])
    n = page["deskew_wh"][axis]
    radius = max(1, n * open_edges._RADIUS)
    a, c = math.floor(x - radius), math.ceil(x + radius)
    lo, hi = math.floor(rect[1 - axis]), math.ceil(rect[3 - axis])
    length = hi - lo
    check(
        [a, c] == old["proof"]["corridor_px"] and [lo, hi] == old["proof"]["span_px"],
        "Detached path interval",
    )
    proof["original_span_px"] = [lo, hi]
    # The original cut must be free of any parallel declaration over the
    # interval, including those too short or too pale for the outer scan.
    if (
        "vector_matches" in r["edge_details"][side]
        or b["pdf_status"] != "no_matching_declaration"
        or any(a <= center <= c and u < hi and v > lo for u, v, center, _ in index.rules[axis])
    ):
        return clear_ends._result("contrary_declaration", proof)
    view = image if axis else image.transpose(1, 0, 2)
    start, stop = a - (c - a), c + (c - a)
    if start < 0 or stop > len(view):
        return clear_ends._result("unobserved_flank", proof)
    proof["flank_intervals_px"] = [[start, a], [c, stop]]
    for j in (1 - axis, 3 - axis):
        cross = SIDES[j]
        if prior["edges"][cross]["status"] != "pdf_and_raster":
            continue
        band = audit["edges"][cross]
        hit = _cross(view, index, 1 - axis, band, rect[j], (start, stop))
        if not hit:
            return clear_ends._result("unproved_native_crossing", proof)
        proof["endpoints"].append(dict(side=cross, **hit))
        if j < 2:
            lo = hit["projected_band_px"][1]
        else:
            hi = hit["projected_band_px"][0]
    # Keep the entire complement of the projected path, including every
    # pixel on any end with no confirmed path. Same minimum as clear_ends.
    if hi - lo < max(8, rule_audit._OVERLAP * length):
        return clear_ends._result("insufficient_interior", proof)
    if view[a:c, lo:hi].min() != 255:
        return clear_ends._result("unexplained_ink", proof)
    reason = open_edges._paper(
        page,
        image,
        p["pixel_audit"]["page_bg_lab"],
        m["ink"]["probe_height_px"],
        axis,
        x,
        (lo, hi),
        proof,
    )
    if reason:
        return clear_ends._result(reason, proof)
    check(
        proof["uniform_bgr"] and proof["corridor_px"] == [a, c] and proof["endpoints"],
        "Incomplete path proof",
    )
    proof["pure_white"] = True
    return clear_ends._result(None, proof, x=x, n=n, status="pdf_crossing")


def analyze(m, p, page, image, rules, opens, more, ends, *, vector):
    """Only add a local cut when the original and perpendicular evidence bind."""
    verified_fill._bind(m, p, page, image, vector)
    check(
        all(
            o["training_approved"] is o["reuse_approved"] is False
            and o["proposal_sha256"] == p["proposal_sha256"]
            and (o["regions"] is None) == (p["regions"] is None)
            for o in (rules, opens, more, ends)
        )
        and all(
            o["deskewed_bgr_sha256"] == m["rules"]["deskewed_bgr_sha256"]
            for o in (opens, more, ends)
        ),
        "Detached path supplements",
    )
    out = dict(
        proposal_sha256=p["proposal_sha256"],
        deskewed_bgr_sha256=m["rules"]["deskewed_bgr_sha256"],
        training_approved=False,
        reuse_approved=False,
        regions=None,
        counts={},
        review_reasons=[],
    )
    if p["regions"] is None:
        out["review_reasons"] = ["reader_failed"]
        return out
    base = geometry_checks.Baseline(page, p)
    rects = base.rects.copy()
    cuts = verified_rules._cuts(m, p, page["deskew_wh"])
    for rid, box in m["allocation"]["allocation_px"].items():
        rects[base.index[rid]] = box
    check(
        base.guard(rects) is None and base.summary(rects) == m["allocation"]["after"],
        "Inconsistent path allocation",
    )
    disputed = clear_ends._disputed(m, base)
    motion = _motion(base, rects, more)
    supported = (
        not page["raster_only"]
        and not page["deskew_applied"]
        and page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and vector["source_kind"] == "pdf"
        and not vector["review_reasons"]
        and not vector["counts"].get("text_clip")
    )
    index = None
    regions = []
    counts = Counter()
    for i, (r, prior, opened, drawn, end) in enumerate(
        zip(
            p["regions"],
            rules["regions"],
            opens["regions"],
            more["regions"],
            ends["regions"],
            strict=True,
        )
    ):
        check(
            r["id"] == prior["id"] == opened["id"] == drawn["id"] == end["id"],
            "Detached path region",
        )
        edges = {}
        verified = False
        for slot, side in enumerate(SIDES):
            if not _candidate(slot, prior, opened, drawn):
                e = clear_ends._result("outside_scope", {})
            elif end["edges"][side]["coordinate_mask"] or end["edges"][side]["weight_mask"]:
                e = clear_ends._result("already_observed", {})
            elif not supported:
                e = clear_ends._result("unsupported_path_frame", {})
            elif r["id"] in motion:
                e = clear_ends._result("possible_relocalization", {})
            elif r["id"] in disputed or r["unresolved_line_ids"]:
                e = clear_ends._result("unresolved_placement", {})
            else:
                if index is None:
                    index = Corroboration(page, vector, None)
                if not verified:
                    check(
                        prior == verified_rules._region(i, m, p, page["deskew_wh"], cuts),
                        "Detached path witness",
                    )
                    verified = True
                e = _observe(
                    m, p, page, image, index, base, rects, i, slot, prior, opened["edges"][side]
                )
            edges[side] = e
            counts[e["status"]] += 1
            counts.update("reason/" + reason for reason in e["reasons"])
        regions.append(dict(id=r["id"], edges=edges))
    out.update(regions=regions, counts=dict(sorted(counts.items())))
    return out
