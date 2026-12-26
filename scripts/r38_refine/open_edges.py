"""Measure unchanged and allocation-refined open boundaries on the aligned raster.

Accept a local coordinate only at a cut already justified by the proposal or
the nonregressing geometry overlay. No new cuts, snapping, edits or extensions
are made here. Require direct paper evidence under the entire cut, no nearby
line or contrary declaration, contained owned detections and a margin free of
foreign regions and detections. In addition, the 'none' border observation
requires bitwise uniform paper across the full local corridor. This is a
statement about visible ink there, not the underlying PDF, the absence of a
line elsewhere, or what an empty form would show underneath an overprint.

Use the direct Evidence.measure result or a verified, content-bound replay
with the same proposal, aligned page and BGR frame. Inventory.guard is the
caller's responsibility. Masks concern evidence only, conditional on correct
region assignments. Proof paths start at row/ or proposal/. All spans are
half-open in pixel coordinates on deskew_wh.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from scripts.r38_refine import geometry_checks, ink, verified_rules
from scripts.r38_refine.ink_layout import SIDES
from scripts.r38_supervision.store import check, sha

# Search the A3.1 shared-wall neighborhood. Reserve at least the two
# samples straddling a whole-pixel cut, exactly as geometry._extend does.
_RADIUS = 0.003
# A dashed stroke in pixels_lines.scan may have as little as 25% occupancy.
# Veto even this much aligned support, without requiring proven periodicity.
_MIN_LINE = 0.25


def _inside(page, x, y, u, v):
    """Exclude the artificial paper introduced by the deskew warp."""
    if not (0 <= x < u <= page["deskew_wh"][0] and 0 <= y < v <= page["deskew_wh"][1]):
        return False
    if not page["deskew_applied"]:
        return True
    # Cubic interpolation needs source samples out to two pixels. An affine
    # image of the strip remains convex, so its extreme corners suffice.
    inv = np.asarray(page["deskew_M_inv"])
    points = np.asarray([[x, y], [x, v], [u, y], [u, v]]) @ inv[:, :2].T + inv[:, 2]
    extent = np.asarray([page["width_raw"], page["height_raw"]])
    return bool((points >= 2).all() and (points <= extent - 2).all())


def _contrast(image, paper, height, x, y, u, v):
    # A closing composes two radius-r operations. Keep the full 2r halo,
    # clipped only at the original image bounds. The BGR→Lab transform and
    # per-pixel distance to paper have no other spatial dependencies.
    pad = max(3, height | 1) - 1
    a, b = max(0, x - pad), max(0, y - pad)
    patch = image[b : v + pad, a : u + pad]
    weak, _ = ink._contrast(patch, paper, height)
    return weak[y - b : v - b, x - a : u - a]


def _paper(page, image, paper, height, axis, cut, span, proof):
    """Return a rejection reason or None. Keep photometric tests independent of ownership."""
    n = page["deskew_wh"][axis]
    radius = max(1, n * _RADIUS)
    start, stop = math.floor(cut - radius), math.ceil(cut + radius)
    lo, hi = math.floor(span[0]), math.ceil(span[1])
    strip = (lo, start, hi, stop) if axis else (start, lo, stop, hi)
    proof.update(corridor_px=[start, stop], span_px=[lo, hi])
    if not _inside(page, *strip):
        return "outside_observed_raster"
    x, y, u, v = strip
    weak = _contrast(image, paper, height, *strip)
    pixels = image[y:v, x:u]
    if not axis:
        weak = weak.T
        pixels = pixels.transpose(1, 0, 2)
    a, c = math.floor(cut - 1) - start, math.ceil(cut + 1) - start
    peak = int(weak.sum(axis=1).max())
    proof.update(cut_px=[a + start, c + start], peak_samples=peak)
    if weak[a:c].any():
        return "nonpaper_cut"
    if peak >= _MIN_LINE * (hi - lo):
        return "nearby_linear_mark"
    # Weak ink uses the same Lab contrast threshold as the original ink
    # analysis. Do not let even a one-level pale line against digital paper
    # pass because it was below that threshold. Check each whole longitudinal
    # row against one paper color, including all three channels.
    uniform = bool((pixels == pixels[0, 0]).all())
    proof["uniform_bgr"] = uniform
    if not uniform:
        # A channel median is a possible background only. Require >75% exact
        # agreement on *every* slice, including those outside the cut itself.
        color = np.median(pixels.reshape(-1, 3), axis=0)
        changed = np.any(pixels != color, axis=2)
        proof["peak_nonuniform_samples"] = int(changed.sum(axis=1).max())
        if proof["peak_nonuniform_samples"] >= _MIN_LINE * (hi - lo):
            return "nonuniform_corridor"
    return None


def _space(base, rects, i, slot, proof):
    axis = slot % 2
    sign = 1 if slot >= 2 else -1
    rect = rects[i]
    cut = rect[slot]
    owned = base.own[i]
    limit = float(sign * np.max(sign * base.boxes[owned, slot]))
    proof["outermost_owned_px"] = limit
    if sign * (cut - limit) < 0:
        return "owned_extent_outside"
    # The paper guard tests both flanks of the cut. For allocations, test
    # the entire non-owned margin as well, even when no movement is necessary.
    # Touching the neighbor at a shared line is allowed, crossing it is not.
    zone = rect.copy()
    zone[axis], zone[axis + 2] = sorted((cut, limit))
    # A margin of zero still has a cut to test for straddling detections.
    # A positive-area intersection test would silently miss them all.
    proof["margin_px"] = abs(cut - limit)

    def crosses(boxes):
        return ((boxes[:, :2] < zone[2:]) & (boxes[:, 2:] > zone[:2])).all(axis=1)

    others = crosses(rects)
    others[i] = False
    if others.any():
        return "foreign_region"
    hits = crosses(base.boxes)
    hits[owned] = False
    if hits.any():
        return "foreign_detection"
    return None


def _screen(i, r, s, b, proof):
    side = SIDES[s]
    e = r["edge_details"][side]
    check(
        b["source_status"] == e["status"]
        and b["source_weight"] == e["weight"] == r["borders"][side],
        "Detached open-side evidence",
    )
    if e["status"] != "no_supported_rule":
        return "not_open_proposal"
    if not geometry_checks.available(r, side):
        return "unconfirmed_open_assignment"
    check(
        e["span_px"] == b["span_px"] and b["span_source"] == "original_search",
        "Detached open-side span",
    )
    if b["status"] != "weak_or_open" or b["paths"]:
        return "contrary_or_missing_inverse_evidence"
    length = b["span_px"][1] - b["span_px"][0]
    if b["peak_samples"] >= _MIN_LINE * length or e["peak_continuity"] >= _MIN_LINE:
        return "possible_partial_line"
    proof["owner_mask"] = f"proposal/regions/{i}/ownership_confidence_mask"
    return None


def _side(row, proposal, page, image, base, rects, cuts, i, slot):
    r = base.regions[i]
    side = SIDES[slot]
    axis = slot % 2
    b = row["rules"]["regions"][i]["edges"][side]
    check(
        b["query_px"] == r["box_norm_canonical"][slot] * page["deskew_wh"][axis],
        "Detached cut coordinate",
    )
    proof = dict(
        source=f"proposal/regions/{i}/edge_details/{side}",
        band=f"row/rules/regions/{i}/edges/{side}",
    )
    reason = _screen(i, r, slot, b, proof)
    key = (r["id"], side)
    cut = float(rects[i, slot])
    if reason is None and key in cuts:
        indices, position, safe = cuts[key]
        check(cut == position, "Detached cut change")
        proof["allocation"] = [f"row/allocation/changes/{j}" for j in indices]
        if not safe:
            reason = "unconfirmed_seam"
    if reason is None:
        reason = _space(base, rects, i, slot, proof)
    if reason is None:
        span = [float(rects[i, 1 - axis]), float(rects[i, 3 - axis])]
        reason = _paper(
            page,
            image,
            proposal["pixel_audit"]["page_bg_lab"],
            row["ink"]["probe_height_px"],
            axis,
            cut,
            span,
            proof,
        )
    ok = reason is None
    uniform = ok and proof["uniform_bgr"]
    if not ok:
        status = "unresolved"
    elif uniform:
        status = "uniform_paper"
    else:
        status = "clear_cut"
        reason = "border_unresolved"
    return dict(
        status=status,
        mask=ok,
        coordinate_mask=ok,
        weight_mask=uniform,
        weight="none" if uniform else None,
        center_px=cut if ok else None,
        coordinate_norm=cut / page["deskew_wh"][axis] if ok else None,
        proof=proof,
        reasons=[reason] if reason else [],
    )


def analyze(row: dict, proposal: dict, page: dict, image: np.ndarray) -> dict:
    """Return open-boundary observations only. Never change the inputs or grant approval."""
    verified_rules._bind(row, proposal, page)
    check(
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and sha(memoryview(np.ascontiguousarray(image))) == row["rules"]["deskewed_bgr_sha256"],
        "Detached aligned raster",
    )
    out = dict(
        proposal_sha256=proposal["proposal_sha256"],
        deskewed_bgr_sha256=row["rules"]["deskewed_bgr_sha256"],
        training_approved=False,
        reuse_approved=False,
        regions=None,
        counts={},
        review_reasons=[],
    )
    if proposal["regions"] is None:
        out["review_reasons"] = ["reader_failed"]
        return out
    cuts = verified_rules._cuts(row, proposal, page["deskew_wh"])
    base = geometry_checks.Baseline(page, proposal)
    rects = base.rects.copy()
    for rid, box in row["allocation"]["allocation_px"].items():
        rects[base.index[rid]] = box
    check(
        base.guard(rects) is None and base.summary(rects) == row["allocation"]["after"],
        "Inconsistent open-side allocation",
    )
    counts = Counter()
    regions = []
    for i, r in enumerate(base.regions):
        edges = {
            s: _side(row, proposal, page, image, base, rects, cuts, i, j)
            for j, s in enumerate(SIDES)
        }
        for e in edges.values():
            counts[e["status"]] += 1
            counts.update("reason/" + reason for reason in e["reasons"])
        regions.append(dict(id=r["id"], edges=edges))
    out.update(regions=regions, counts=dict(sorted(counts.items())))
    return out
