"""Second, coordinate-only view of issued whitespace allocations.

A proposed side need not be a printed stroke. Require *positive* support from
visible text associated with the cell. Facing text can corroborate an edge
but never substitute for it. Include excluded neighbors as obstacles,
then remeasure the cut and margin on the original aligned image. Never infer
the kind of a stroke, semantic labels, an empty cell or a different position.

Use only behind the caller's authenticated source, image, isolation and issue
checks. 'boxes' includes the final normalized extents of ALL regions. 'eligible'
is the set of released unchanged regions, never a list of transparent obstacles.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from scripts.r38_refine import (
    clear_ends,
    geometry_checks,
    ink,
    open_edges,
    rule_audit,
    verified_rules,
)
from scripts.r38_refine.ink_layout import SIDES
from scripts.r38_supervision.store import check


def _assignment(base, rects, i, disputed):
    r = base.regions[i]
    if r["id"] in disputed:
        return "assignment_dispute"
    if r["orientation"] != "horizontal" or "margin_sidebar" in (
        r["region_kind"],
        r["semantic_role"],
    ):
        return "outside_horizontal_scope"
    own = base.own[i]
    if not own:
        return "empty_assignment"
    box = rects[i]
    if ((box - base.boxes[own]) * (1, 1, -1, -1) > 0).any():
        return "incomplete_containment"
    hits = geometry_checks.intersects(rects, box)
    hits[i] = False
    if hits.any():
        return "intersecting_region"
    # Check every native center, including blank-text detections and regions
    # removed by the local projection. Never borrow another owner's context.
    hits = ((box - base.centers) * (1, 1, -1, -1) <= 0).all(axis=1)
    hits[own] = False
    if hits.any():
        return "foreign_center"
    return None


def _inverse(r, side, band):
    e = r["edge_details"][side]
    check(
        band["source_status"] == e["status"]
        and band["source_weight"] == e["weight"] == r["borders"][side],
        "Detached allocation source",
    )
    if e["status"] != "no_supported_rule" or e["weight"] != "none":
        return "not_open_proposal"
    check(
        e["span_px"] == band["span_px"] and band["span_source"] == "original_search",
        "Detached allocation interval",
    )
    if (
        "vector_conflict" in e
        or band["paths"]
        or band["status"] != "weak_or_open"
        or band["center_px"] is not None
    ):
        return "contrary_physical_evidence"
    length = band["span_px"][1] - band["span_px"][0]
    if (
        e["peak_continuity"] >= open_edges._MIN_LINE
        or band["peak_samples"] >= open_edges._MIN_LINE * length
    ):
        return "possible_partial_line"
    return None


def _contrast(image, paper, height, x, y, u, v):
    # The same two morphology operations and full halo as ink._contrast.
    pad = max(3, height | 1) - 1
    a, b = max(0, x - pad), max(0, y - pad)
    weak, dark = ink._contrast(image[b : v + pad, a : u + pad], paper, height)
    roi = np.s_[y - b : v - b, x - a : u - a]
    return weak[roi], dark[roi]


def _anchor(base, page, image, paper, height, slot, cut, span, i, rects, live):
    """A local limit on slack, tied to measured ink, not to page templates.

    Keep at most a native line height between the cut and an owned printed
    mark. This bounds slack in units of measured row height. For any one
    support pixel, moving a feasible cut a full row outward violates this
    bound, moving it a full row inward reaches or passes that pixel.
    Report facing text only within A3.1 alignment tolerance of the cut.
    """
    axis = slot % 2
    sign = 1 if slot >= 2 else -1
    radius = base.extent[axis] * open_edges._RADIUS
    opposite = (slot + 2) % 4
    lo, hi = span
    anchor = None

    def candidates():
        yield i, slot, sign, height
        # A visible neighbor constrains this cut only across the common span.
        if anchor is None:
            return
        gap = sign * (rects[:, opposite] - cut)
        for k in np.flatnonzero((gap >= 0) & (gap <= radius)):
            if k in live and rects[k, 1 - axis] < hi and lo < rects[k, 3 - axis]:
                yield k, opposite, -sign, radius

    for k, outer, direction, limit in candidates():
        own = base.own[k]
        distance = direction * (cut - base.poly[own, outer])
        for pos in np.argsort(distance, kind="stable"):
            if distance[pos] > limit:
                break
            idx = own[pos]
            line = page["ocr_lines"][idx]
            transform = np.asarray(page["deskew_M_fwd"])
            polygon = np.asarray(line["polygon_raw"]) @ transform[:, :2].T + transform[:, 2]
            roi, mask, xs, ys = ink._samples(polygon)
            x, y, u, v = roi[1].start, roi[0].start, roi[1].stop, roi[0].stop
            if not open_edges._inside(page, x, y, u, v):
                continue
            along, across = (xs[None, :], ys[:, None]) if axis else (ys[:, None], xs[None, :])
            slack = direction * (cut - across)
            mask &= (slack >= 0) & (slack <= limit) & (along >= lo) & (along < hi)
            if not mask.any():
                continue
            _, dark = _contrast(image, paper, height, x, y, u, v)
            # Ignore a lone isolated dark sample even inside an OCR polygon.
            pixels = (dark & mask).view(np.uint8)
            supported = pixels & (
                cv2.boxFilter(
                    pixels, cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
                )
                > 1
            )
            if supported.any():
                gap = float(np.min(np.broadcast_to(slack, mask.shape)[supported.astype(bool)]))
                support = dict(
                    region_id=base.regions[k]["id"],
                    native_idx=idx,
                    ink_distance_px=gap,
                    limit_px=float(limit),
                    kind=(
                        "opposing_text"
                        if k != i
                        else "tight_text"
                        if gap <= radius
                        else "line_height_text"
                    ),
                )
                if k != i:
                    anchor["facing"] = support
                    return anchor
                anchor = support
                break
    return anchor


def _corridor(page, image, paper, height, rect, slot, proof, band, prior):
    """Check the entire blank margin as well as both flanks of the cut."""
    axis = slot % 2
    cut = rect[slot]
    radius = max(1, page["deskew_wh"][axis] * open_edges._RADIUS)
    start, stop = math.floor(cut - radius), math.ceil(cut + radius)
    lo, hi = math.floor(rect[1 - axis]), math.ceil(rect[3 - axis])
    # Include every pixel center lying between the farthest detection and
    # cut. Always test the samples directly on either side of the cut.
    limit = proof["outermost_owned_px"]
    a = min(math.floor(cut - 1), math.ceil(limit - 0.5))
    b = max(math.ceil(cut + 1), math.floor(limit - 0.5) + 1)
    # A halo distinguishes a true isolated speck from an edge clipped by
    # a crop or the last sample of a stroke.
    left, right = min(a - 1, start), max(b + 1, stop)
    strip = (lo - 1, left, hi + 1, right) if axis else (left, lo - 1, right, hi + 1)
    if not open_edges._inside(page, *strip):
        return "outside_observed_raster"
    weak, _ = _contrast(image, paper, height, *strip)
    if not axis:
        weak = weak.T
    peak = int(weak[start - left : stop - left, 1:-1].sum(axis=1).max())
    proof.update(peak_samples=peak, margin_test_px=[a, b], span_px=[lo, hi])
    if peak >= open_edges._MIN_LINE * (hi - lo):
        return "nearby_linear_mark"
    # A real transverse wall can continue across empty space. Remove only
    # its authenticated dark band, never a guessed endpoint or an interior
    # stripe. Each sample across the *whole* tested area must support it.
    ends = []
    begin, end = lo, hi
    for high in (0, 1):
        j = 1 - axis + 2 * high
        s = SIDES[j]
        e = prior["edges"][s]
        w = band["edges"][s]
        if (
            e["status"] not in ("pdf_and_raster", "paired_raster")
            or not e["coordinate_mask"]
            or w["status"] != "dark_band"
            or abs(e["center_px"] - rect[j]) > verified_rules._PIXEL
            or abs(w["center_px"] - rect[j]) > verified_rules._PIXEL
        ):
            continue
        x, y = w["band_px"]
        edge = min(hi, y) if not high else max(lo, x)
        if not (x <= rect[j] <= y):
            continue
        sl = slice(1 + edge - lo, 1 + hi - lo) if high else slice(1, 1 + edge - lo)
        if weak[:, sl].size and weak[:, sl].all():
            ends.append(s)
            if high:
                end = edge
            else:
                begin = edge
    if ends:
        if end - begin < max(8, (hi - lo) * rule_audit._OVERLAP):
            return "short_transverse_interior"
        proof["transverse_bands"] = ends
    roi = np.s_[a - left : b - left, 1 + begin - lo : 1 + end - lo]
    occupied = weak[roi]
    if occupied.any():
        # A connected two-pixel mark already exceeds the one-pixel
        # speckle model. Never waive a crossing, a glyph or a watermark.
        support = cv2.boxFilter(
            weak.view(np.uint8), cv2.CV_16U, (3, 3), normalize=False, borderType=cv2.BORDER_CONSTANT
        )
        if np.any(occupied & (support[roi] > 1)):
            return "connected_margin_ink"
        proof["isolated_samples"] = int(occupied.sum())
    return None


def analyze(p, m, o, page, image, *, boxes, requested, eligible):
    """Return one coordinate-only judgement per requested (region ID, side)."""
    check(
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3),
        "Wrong allocation raster",
    )
    base = geometry_checks.Baseline(page, p)
    original = o["screen"]["boxes"]
    check(
        boxes.keys() == original.keys() == base.index.keys()
        and eligible <= boxes.keys()
        and all(rid in boxes and side in SIDES for rid, side in requested),
        "Invalid allocation requests",
    )
    if not requested:
        return {}
    rects = np.asarray([boxes[r["id"]] for r in base.regions], dtype=float) * base.extent
    check(
        (rects >= 0).all() and (rects <= base.extent).all() and (rects[:, :2] < rects[:, 2:]).all(),
        "Invalid allocation boxes",
    )
    cuts = verified_rules._cuts(m, p, page["deskew_wh"])
    disputed = clear_ends._disputed(m, base)
    seen = set()
    for atom in m["semantic"]["spans"]:
        seen.add(atom["native_idx"])
        if atom["placement_status"] not in ("candidate", "matched_proposal"):
            disputed.add(atom["first"]["region_id"])
            if atom["second"]:
                disputed.add(atom["second"]["region_id"])
    check(
        seen == set(base.ids)
        and len(base.ids) == len(seen)
        and seen == {j for j, t in enumerate(page["ocr_lines"]) if t["text"].strip()},
        "Incomplete allocation observations",
    )
    # A stable four-band detection with the same nonblank native set
    # supplies a competing physical box even when its walls lie beyond the
    # inverse detector's search radius. Neither promote nor snap to it.
    competing = {
        tuple(sorted(idx for idx in ref["native_centers"] if idx in seen))
        for ref in m["rules"]["rectangles"]
    }
    conflicts = set(p["diagnostics"]["conflicting_native_ids"])
    withheld = {}
    for i, r in enumerate(base.regions):
        rid = r["id"]
        if rid not in eligible or list(boxes[rid]) != list(original[rid]):
            withheld[i] = "ineligible_or_changed"
        elif base.own[i] and tuple(base.own[i]) in competing:
            withheld[i] = "competing_ruled_rectangle"
        elif conflicts.intersection(base.own[i]):
            withheld[i] = "conflicting_native"
        else:
            issue = _assignment(base, rects, i, disputed)
            if issue:
                withheld[i] = issue
    live = set(range(len(base.regions))) - withheld.keys()
    paper = p["pixel_audit"]["page_bg_lab"]
    height = m["ink"]["probe_height_px"]
    out = {}
    for rid, side in sorted(requested):
        i = base.index[rid]
        j = SIDES.index(side)
        r = base.regions[i]
        audit = m["rules"]["regions"][i]
        prior = o["local"]["rules"]["regions"][i]
        check(audit["id"] == prior["id"] == rid, "Misaligned allocation evidence")
        proof = {"reader_border": r["vlm_borders"][side], "line_height_px": height}
        reason = withheld.get(i) or _inverse(r, side, audit["edges"][side])
        key = (rid, side)
        if reason is None and key in cuts:
            indexes, _, safe = cuts[key]
            if not safe or any(
                base.index[s["region_id"]] not in live
                for g in indexes
                for s in m["allocation"]["changes"][g]["sides"]
            ):
                reason = "unconfirmed_seam"
        if reason is None:
            reason = open_edges._space(base, rects, i, j, proof)
        if reason is None:
            axis = j % 2
            anchor = _anchor(
                base,
                page,
                image,
                paper,
                height,
                j,
                rects[i, j],
                rects[i, [1 - axis, 3 - axis]],
                i,
                rects,
                live,
            )
            if anchor is None:
                reason = "unconstrained_whitespace"
            else:
                proof["anchor"] = anchor
                reason = _corridor(page, image, paper, height, rects[i], j, proof, audit, prior)
        out[key] = dict(accepted=reason is None, reason=reason or "bounded_whitespace", proof=proof)
    return out
