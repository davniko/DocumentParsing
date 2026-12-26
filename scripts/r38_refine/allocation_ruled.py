"""Corroborate an existing side coordinate without deciding the border class.

A reader displacement is not a measurement. Re-observe the center on both
flanks of the original prediction and require an independent inverse band,
a directional measurement, or an exact PDF path in addition. Width disagreements
are immaterial only for a *single* observed stripe. Never average distinct rails.

Input identities, image hashes, previous masks, erasure and eligibility are
verified by the caller. This module never modifies a box or approves a page.
"""

from __future__ import annotations

import math
from collections import defaultdict

import cv2
import numpy as np

from scripts.r38_supervision import pixels_lines
from scripts.r38_supervision.store import check

from . import open_edges, rule_audit, verified_rules
from .ink_layout import SIDES

# Reuse the 3-pixel median flank of drawn_edges and the 3-pixel closing
# in Direction.from_lab. The latter bridges at most two missing samples.
_FLANK = 3
_CLOSE = np.ones((1, 3), np.uint8)
# The directional scan requires 16 px in edge mode, 6.5 Lab units for
# narrow ticks and 45% of local peak for the directional width. Use L
# alone against *both* flanks. Color contrast alone cannot qualify.
_MIN_LENGTH = 16
_CONTRAST = 6.5
_FRACTION = 0.45
_MAX_WIDTH = 8  # Same broad-panel veto as rule_audit._declarations.


def _profile(page, image, axis, x, span):
    """Measure narrow, aligned dark runs independently at each original sample."""
    view = image if axis else image.transpose(1, 0, 2)
    radius = len(view) * rule_audit._RADIUS
    a = math.ceil(x - radius - 0.5)
    b = math.floor(x + radius - 0.5) + 1
    lo, hi = span
    n = hi - lo
    roi = (lo, a - _FLANK, hi, b + _FLANK) if axis else (a - _FLANK, lo, b + _FLANK, hi)
    if n < _MIN_LENGTH or b - a < 3 or not open_edges._inside(page, *roi):
        return "short_or_padded", {}
    light = cv2.cvtColor(view[a - _FLANK : b + _FLANK, lo:hi], cv2.COLOR_BGR2LAB)[:, :, 0]
    left = np.partition(light[:_FLANK], 1, axis=0)[1]
    right = np.partition(light[-_FLANK:], 1, axis=0)[1]
    delta = np.minimum(left, right).astype(np.int16) - light[_FLANK:-_FLANK]
    active = delta > _CONTRAST
    # A second material stripe is a competing position even if it is
    # intermittent. Do not select whichever happens to be nearer.
    rows = np.flatnonzero(active.sum(axis=1) >= open_edges._MIN_LINE * n)
    if not len(rows):
        return "no_stripe", {}
    if rows[-1] - rows[0] + 1 != len(rows):
        return "multiple_stripes", {}
    if rows[0] == 0 or rows[-1] + 1 == len(active):
        return "touches_window", {}
    runs = active & (delta >= delta.max(axis=0) * _FRACTION)
    start = runs.argmax(axis=0)
    stop = len(runs) - runs[::-1].argmax(axis=0)
    width = stop - start
    center = a + (start + stop) / 2
    single = (start > 0) & (stop < len(runs)) & (width == runs.sum(axis=0)) & (width <= _MAX_WIDTH)
    if not single.any():
        return "no_single_run", {}
    measured = float(np.median(center[single]))
    aligned = single & (abs(width - np.median(width[single])) <= verified_rules._WIDTH_PX)
    aligned &= (abs(center - measured) <= verified_rules._PIXEL) & (
        abs(center - x) <= verified_rules._PIXEL
    )
    count = int(aligned.sum())
    proof = dict(length_px=n, supported_px=count, run_center_px=measured)
    if count >= open_edges._MIN_LINE * n and pixels_lines._periodic(aligned):
        # Periodic intersections with perpendicular rules can erase the
        # local contrast of a continuous stripe. Require actual gaps in
        # the ink as well, using a fixed background across the segment.
        background = float(np.median(np.minimum(left, right)))
        core = np.abs(np.arange(a, b) + 0.5 - x) <= verified_rules._PIXEL
        ink = background - light[_FLANK:-_FLANK][core].min(axis=0) > _CONTRAST
        if not pixels_lines._periodic(ink):
            return "intersections_or_uncertain_gaps", proof
        return "periodic", proof
    # The unclosed measurements must have a strict majority and be
    # distributed over the edge. A contiguous missing fifth cannot be
    # hidden by applying the continuous-rule threshold after closing.
    closed = cv2.morphologyEx(aligned[None, :].astype(np.uint8), cv2.MORPH_CLOSE, _CLOSE)[0]
    proof["closed_px"] = int(closed.sum())
    if (
        count * 2 <= n
        or proof["closed_px"] < verified_rules._SUPPORT * n
        or not all(part.any() for part in np.array_split(aligned, 5))
    ):
        return "insufficient_support", proof
    # The median profile includes every sample, even those discarded
    # above. Its center must independently agree within the same bound.
    profile = np.median(delta, axis=1)
    peak = np.flatnonzero((profile > _CONTRAST) & (profile >= _FRACTION * profile.max()))
    if not len(peak) or peak[-1] - peak[0] + 1 != len(peak) or len(peak) > _MAX_WIDTH:
        return "unstable_profile", proof
    proof["profile_center_px"] = float(a + (peak[0] + peak[-1] + 1) / 2)
    return "continuous", proof


def _side(p, page, image, r, band, j, rectangles):
    side = SIDES[j]
    axis = j % 2
    n = p["deskew_wh"][axis]
    x = r["box_norm_canonical"][j] * n
    bound = min(verified_rules._PIXEL, n * verified_rules._SHARED)
    e = r["edge_details"][side]
    check(
        band["query_px"] == x
        and band["source_status"] == e["status"]
        and band["source_weight"] == e["weight"] == r["borders"][side],
        "Detached ruled side",
    )
    if r["vlm_borders"][side] is not True:
        return "no_drawn_claim", {}
    if band["status"] not in {"dark_band", "weak_or_open"}:
        return "ambiguous_band", {}
    observed = e["status"] == "observed"
    dark = band["status"] == "dark_band"
    if not observed and not (
        dark and e["status"] in {"no_supported_rule", "ambiguous_line_support"}
    ):
        return "no_independent_measurement", {}
    check(
        e["span_px"] == band["span_px"] and band["span_source"] == "original_search",
        "Changed ruled extent",
    )
    paths = band["paths"]
    centers = [x, *(v["center_px"] for v in paths)]
    if dark:
        centers.append(band["center_px"])
    if observed:
        centers.append(e["measured_px"])
        centers.extend(e["measured_px"] + v["offset_px"] for v in e.get("vector_matches", ()))
        if e["width_px"] > _MAX_WIDTH or e.get("vector_conflict") == "dash":
            return "ambiguous_stroke", {}
    if max(centers) - min(centers) > bound:
        return "displaced_rule", {}
    # A large snap needs a separate stable detected cell with the exact
    # same nonempty ownership set. Veto competing cells with those IDs.
    owned = tuple(
        sorted(i for k in ("static", "clerk", "mixed", "unresolved") for i in r[k + "_line_ids"])
    )
    matches = rectangles.get(owned, ())
    centers.extend(rect[j] for rect in matches)
    if max(centers) - min(centers) > bound:
        return "competing_rectangle", {}
    delta = abs(x - r["box_norm_raw_vlm"][j] * n)
    if not matches and delta > verified_rules._SHARED * n:
        return "unconfirmed_large_snap", {}
    signal, proof = _profile(page, image, axis, x, e["span_px"])
    if signal not in {"periodic", "continuous"}:
        return signal, proof
    centers.append(proof["run_center_px"])
    if signal == "continuous":
        centers.append(proof["profile_center_px"])
    spread = max(centers) - min(centers)
    if spread > bound:
        return "center_disagreement", proof
    if signal == "periodic":
        if e["weight"] != "dashed" or paths:
            return "unconfirmed_periodicity", proof
        reason = "periodic_center"
    elif e["weight"] == "dashed":
        return "unconfirmed_periodicity", proof
    elif dark:
        reason = "inverse_band_center"
    elif paths:
        reason = "declared_center"
    elif e["support_px"] >= verified_rules._SUPPORT * proof["length_px"]:
        reason = "directional_center"
    else:
        return "weak_directional_support", proof
    return reason, dict(
        proof,
        source_status=e["status"],
        canonical_px=x,
        spread_px=spread,
        path_count=len(paths),
        matching_rectangles=len(matches),
        reader_shift_px=delta,
    )


def analyze(p, m, o, page, image, *, boxes, requested, eligible):
    """Return one coordinate-only decision for each requested (region ID, side)."""
    check(
        p["proposal_sha256"]
        == m["proposal_sha256"]
        == o["proposal_sha256"]
        == m["rules"]["proposal_sha256"]
        and p["deskew_wh"] == page["deskew_wh"]
        and isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3),
        "Detached ruled inputs",
    )
    pairs = {r["id"]: (r, b) for r, b in zip(p["regions"], m["rules"]["regions"], strict=True)}
    check(
        len(pairs) == len(p["regions"])
        and eligible <= pairs.keys()
        and eligible <= boxes.keys()
        and all(rid == b["id"] for rid, (_, b) in pairs.items())
        and all(rid in pairs and s in SIDES for rid, s in requested),
        "Unknown ruled side",
    )
    rectangles = defaultdict(list)
    for rect in m["rules"]["rectangles"]:
        if rect["native_centers"]:
            rectangles[tuple(rect["native_centers"])].append(rect["box_px"])
    output = {}
    for rid, s in sorted(requested):
        r, b = pairs[rid]
        if rid not in eligible or p["form_style"] == "borderless_overlay":
            reason, proof = "ineligible", {}
        elif boxes[rid] != o["screen"]["boxes"][rid] or boxes[rid] != r["box_norm_canonical"]:
            reason, proof = "changed_extent", {}
        else:
            reason, proof = _side(p, page, image, r, b["edges"][s], SIDES.index(s), rectangles)
        output[rid, s] = dict(
            accepted=reason
            in {"periodic_center", "declared_center", "directional_center", "inverse_band_center"},
            reason=reason,
            **proof,
        )
    return output
