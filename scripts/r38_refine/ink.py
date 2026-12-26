"""Look for boundary ink on the unchanged deskewed BGR raster.

Evidence refers to pixel cells in this image. A crossing component need not be
a character, much less evidence of a particular fact or owner. A clear strip
tests current vacancy only. It never authorizes writing or erasing an entry.
"""

from __future__ import annotations

import math
from collections import Counter

import cv2
import numpy as np

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import check, encode, sha

from . import ink_layout
from .ink_layout import SIDES

# Reuse the two independently inspected R38 contrast levels from pixels_lines.
# Weak evidence vetoes an empty-space claim. Strong evidence requires actual
# local darkening in the lightness channel and never follows chroma alone.
_WEAK = 5.5
_STRONG = 14
_PRIORITY = (
    "crossing_dark_component",
    "dark_beyond_boundary",
    "uncertain",
    "rule_separated",
    "padding_consistent",
)


def _contrast(image, paper, height):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    light = cv2.extractChannel(lab, 0)
    # A line-height closing suppresses paper gradients, retaining features
    # narrower than the typical observed line. Odd support centers the operator.
    k = max(3, height | 1)
    local = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, np.ones((k, k), np.uint8))
    # Exclude visually distinct fills, logos and reversed print from vacancy.
    # Work in rows to avoid materializing a float32 Lab page plus its square.
    weak = local > (_WEAK * 255 / 100)
    # OpenCV stores L* scaled to [0,255] and offsets a*, b* by 128.
    light0, a0, b0 = paper
    check(0 <= light0 <= 100 and -128 <= a0 <= 127 and -128 <= b0 <= 127, "Invalid Lab paper")

    intensity = np.arange(256, dtype=np.float32)
    lookup = np.column_stack(
        (
            (intensity * (100 / 255) - light0) ** 2,
            (intensity - 128 - a0) ** 2,
            (intensity - 128 - b0) ** 2,
        )
    ).reshape(256, 1, 3)
    for start in range(0, len(lab), 256):
        s = slice(start, start + 256)
        x, y, z = cv2.split(cv2.LUT(lab[s], lookup))
        weak[s] |= x + y + z > _WEAK**2
    return weak, local > (_STRONG * 255 / 100)


def _samples(xy):
    """Sample polygon at pixel centers with a half-open even-odd scanline fill."""
    x, y = np.floor(xy.min(axis=0)).astype(int)
    u, v = np.ceil(xy.max(axis=0)).astype(int)
    xs = np.arange(x, u) + 0.5
    ys = np.arange(y, v) + 0.5
    mask = np.zeros((v - y, u - x), bool)
    for (a, b), (c, d) in zip(xy, np.roll(xy, -1, axis=0), strict=True):
        if b == d:
            continue
        rows = (ys >= min(b, d)) & (ys < max(b, d))
        cross = a + (ys[rows] - b) * (c - a) / (d - b)
        mask[rows] ^= xs < cross[:, None]
    return np.s_[y:v, x:u], mask, xs, ys


def _side(edge, dist, mask, weak, strong, foreign, labels):
    # Positive distances point out of the region. Reserve the *whole*
    # measured stroke, including any center shift from wall sharing. Require a
    # full pixel beyond it plus one sample of resampling/antialiasing fringe.
    measured = edge["status"] == "observed"
    radius = (
        edge["width_px"] / 2 + abs(edge["canonical_px"] - edge["measured_px"]) if measured else 0
    )
    outside = mask & (dist >= radius + 1.5)
    inside = mask & (dist <= -radius - 1.5)
    weak_out = int(np.count_nonzero(outside & weak))
    strong_out = int(np.count_nonzero(outside & strong))
    strong_in = int(np.count_nonzero(inside & strong))
    # A straight dark line over the word could be a rule. Track both the
    # unrestricted signal and what remains outside other OCR envelopes.
    isolated = int(np.count_nonzero(outside & strong & ~foreign))
    connected = 0
    if strong_in and isolated:
        left = np.unique(labels[inside & strong & ~foreign])
        right = np.unique(labels[outside & strong & ~foreign])
        connected = int(np.count_nonzero(np.intersect1d(left, right)))
    # To call a rule separate, require a dark pixel on its measured footprint
    # and no 8-connected path, even via weak signals, to the interior. Testing
    # one fixed row alone misses gaps on a mildly bowed or antialiased edge.
    guard = int(np.count_nonzero(mask & (dist >= -1.5) & weak))
    footprint = mask & (np.abs(dist) <= radius)
    rule_dark = bool(measured and np.any(footprint & strong))
    bridge = None
    if rule_dark:
        _, components = cv2.connectedComponents((weak & mask).view(np.uint8), connectivity=8)
        on_rule = np.unique(components[footprint & weak])
        body = np.unique(components[inside & weak])
        bridge = bool(np.intersect1d(on_rule, body).size)
    uncertainty = None
    if connected and not measured:
        status = "crossing_dark_component"
    elif isolated:
        status = "dark_beyond_boundary"
    elif strong_out:
        uncertainty = "competing_detection"
    elif not strong_in:
        uncertainty = "no_dark_body"
    elif weak_out:
        uncertainty = "low_contrast_outside"
    elif "vector_conflict" in edge:
        uncertainty = "vector_conflict"
    elif not measured and edge["status"] != "no_supported_rule":
        uncertainty = "unresolved_edge"
    elif not measured and not guard:
        status = "padding_consistent"
    elif not measured:
        uncertainty = "boundary_fringe"
    elif not rule_dark:
        uncertainty = "unconfirmed_wall"
    elif bridge:
        uncertainty = "wall_contact"
    else:
        status = "rule_separated"
    return dict(
        status="uncertain" if uncertainty else status,
        uncertainty=uncertainty,
        wall_status=edge["status"],
        wall_radius_px=radius,
        dark_inside=strong_in,
        dark_outside=strong_out,
        weak_outside=weak_out,
        dark_outside_single_detection=isolated,
        crossing_components=connected,
        weak_edge_pixels=guard,
        weak_wall_to_interior=bridge,
        dark_on_rule=rule_dark,
    )


def _line(page, r, rect, spill, weak, dark, native):
    i = spill["native_idx"]
    m = np.asarray(page["deskew_M_fwd"])
    poly = np.asarray(page["ocr_lines"][i]["polygon_raw"]) @ m[:, :2].T + m[:, 2]
    roi, mask, xs, ys = _samples(poly)
    foreign = native[roi] > 1
    strong = dark[roi] & mask
    _, labels = cv2.connectedComponents((strong & ~foreign).view(np.uint8), connectivity=8)
    sides = {}
    beyond = np.zeros_like(mask)
    for j, key in enumerate(SIDES):
        if spill["spill_px"][j] > 0:
            samples = ys[:, None] if j % 2 else xs
            dist = (samples - rect[j]) * (1 if j >= 2 else -1)
            sides[key] = _side(
                r["edge_details"][key], dist, mask, weak[roi], strong, foreign, labels
            )
            beyond |= dist >= sides[key]["wall_radius_px"] + 1.5
    statuses = {s["status"] for s in sides.values()}
    status = next(k for k in _PRIORITY if k in statuses)
    center = bool(max(spill["center_spill_px"]))
    if center and status in ("rule_separated", "padding_consistent"):
        status = "uncertain"
    return dict(
        native_idx=i,
        region_id=r["id"],
        ownership=spill["ownership"],
        status=status,
        center_outside=center,
        mask_pixels=int(np.count_nonzero(mask)),
        dark_pixels=int(np.count_nonzero(strong)),
        dark_beyond_pixels=int(np.count_nonzero(strong & beyond)),
        sides=sides,
    )


def _reference(page, shape):
    # Use enclosing boxes conservatively for occupancy including blank OCR.
    # Derive the probe height from the transformed vertices, avoiding inflated
    # heights of tilted long lines when enclosing a rectangle twice.
    heights = []
    native = np.zeros(shape, np.int32)
    m = np.asarray(page["deskew_M_fwd"])
    for line in page["ocr_lines"]:
        x, y, u, v = ink_layout._outer(line["box_deskewed"])
        check(0 <= x < u <= shape[1] and 0 <= y < v <= shape[0], "Bad aligned native box")
        native[y:v, x:u] += 1
        if line["text"].strip():
            xy = np.asarray(line["polygon_raw"]) @ m[:, :2].T
            heights.append(float(np.min(np.ptp(xy, axis=0))))
    height = math.ceil(float(np.median(heights)))
    check(height > 0, "Invalid page line height")
    return height, native


def analyze(page, proposal, image):
    """Audit one stored nonempty proposal with Corpus.page and Corpus.image.

    Caller must supply the original registered raster through the pinned
    corpus reader. Shape and frame metadata are checked here. We return a
    digest of BGR bytes for reproducibility. Only the reader can verify the
    pre-deskew file against raster_sha256.
    """
    check(
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3),
        "Invalid deskewed image",
    )
    check(
        proposal["proposal_sha256"]
        == sha(encode({k: v for k, v in proposal.items() if k != "proposal_sha256"})),
        "Changed proposal",
    )
    audit = extents.audit(page, proposal)
    check(audit == proposal["extent_audit"], "Changed containment evidence")
    regions = proposal["regions"]
    rects = []
    owners = {}
    for r in regions:
        rect = []
        for i, k in enumerate(SIDES):
            edge = r["edge_details"][k]
            if edge["status"] == "observed":
                center = edge["measured_px"]
                radius = edge["width_px"] / 2
                lo, hi = edge["span_px"]
                check(
                    0 < radius <= center <= page["deskew_wh"][i % 2] - radius
                    and type(lo) is type(hi) is int
                    and 0 <= lo < hi <= page["deskew_wh"][1 - i % 2],
                    "Invalid physical stroke",
                )
                rect.append(edge["canonical_px"])
            else:
                rect.append(r["box_norm_raw_vlm"][i] * page["deskew_wh"][i % 2])
        rects.append(rect)
        for kind in ("static", "clerk", "mixed", "unresolved"):
            for idx in r[kind + "_line_ids"]:
                owners[idx] = (r, rect, kind)
    height, native = _reference(page, image.shape[:2])
    weak, dark = _contrast(image, proposal["pixel_audit"]["page_bg_lab"], height)
    lines = []
    for spill in audit["spill_measurements"]:
        r, rect, _ = owners[spill["native_idx"]]
        lines.append(_line(page, r, rect, spill, weak, dark, native))
    for i in audit["box_only_spills"]:
        r, _, kind = owners[i]
        lines.append(
            dict(
                native_idx=i,
                region_id=r["id"],
                ownership=kind,
                status="box_only",
                center_outside=False,
                mask_pixels=None,
                dark_pixels=None,
                dark_beyond_pixels=None,
                sides={},
            )
        )
    lines.sort(key=lambda t: t["native_idx"])
    check(
        [line["native_idx"] for line in lines] == sorted(proposal["pixel_audit"]["strict_spills"]),
        "Incomplete boundary audit",
    )
    overlaps, walls, spaces = ink_layout.measure(regions, rects, height, weak, dark, native)
    expected = {
        f"post_snap_overlap:{a}:{b}"
        for hit in overlaps
        if hit["above_gate"]
        for a, b in [hit["regions"]]
    }
    check(
        expected == {s for s in proposal["review_reasons"] if s.startswith("post_snap_overlap:")},
        "Overlap gates disagree",
    )
    counts = dict(sorted(Counter(line["status"] for line in lines).items()))
    for r, space in zip(regions, spaces, strict=True):
        # A nonempty gap may be a single column of pixels. Record which
        # actual clerk envelope sizes fit this witness (each in isolation).
        witness = space["vacancy_px"]
        fits = None
        if witness and r["clerk_line_ids"]:
            fits = []
            for idx in r["clerk_line_ids"]:
                x, y, u, v = page["ocr_lines"][idx]["box_deskewed"]
                if u - x <= witness[2] - witness[0] and v - y <= witness[3] - witness[1]:
                    fits.append(idx)
        space["clerk_envelopes_fitting_individually"] = fits
    reasons = ["ink_" + s for s in _PRIORITY[:3] if s in counts]
    if expected:
        reasons.append("substantial_overlap")
    if any(w["status"] != "continuous_dark_support" for w in walls):
        reasons.append("shared_stroke_review")
    return dict(
        proposal_sha256=proposal["proposal_sha256"],
        deskewed_bgr_sha256=sha(memoryview(np.ascontiguousarray(image))),
        training_approved=False,
        counts=counts,
        lines=lines,
        probe_height_px=height,
        overlaps=overlaps,
        shared_walls=walls,
        regions=spaces,
        review_reasons=reasons,
    )
