"""Measure intersections, shared physical rules and vacant runs on a filled bill."""

from __future__ import annotations

import math
from itertools import combinations

import cv2
import numpy as np

from scripts.r38_supervision.store import check

SIDES = ("left", "top", "right", "bottom")


def _inner(rect):
    """Only whole unit pixel cells within the supplied rectangle."""
    x, y, u, v = rect
    return math.ceil(x), math.ceil(y), math.floor(u), math.floor(v)


def _outer(rect):
    x, y, u, v = rect
    return math.floor(x), math.floor(y), math.ceil(u), math.ceil(v)


def _line_witness(free, height):
    """Widest clear strip at a measured height. Ties resolve top to bottom then left."""
    if height > len(free) or not free.size:
        return None
    fit = cv2.erode(
        free,
        np.ones((height, 1), np.uint8),
        anchor=(0, 0),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # Pad the rows separately so a run cannot wrap from one row to the next.
    transitions = np.diff(fit.view(np.int8), axis=1, prepend=np.int8(0), append=np.int8(0))
    y, x = np.nonzero(transitions == 1)
    if not len(y):
        return None
    u = np.nonzero(transitions == -1)[1]
    i = int(np.argmax(u - x))
    return int(x[i]), int(y[i]), int(u[i]), int(y[i]) + height


def _vacancy(region, bounds, height, occupied, weak, native):
    # The entire observed stroke, including any pre-sharing measured offset,
    # constrains the interior independently of the canonical center coordinate.
    rect = list(bounds)
    observed = 0
    for i, side in enumerate(SIDES):
        e = region["edge_details"][side]
        if e["status"] == "observed":
            observed += 1
            r = e["width_px"] / 2
            rect[i] = (
                max(rect[i], e["measured_px"] + r) if i < 2 else min(rect[i], e["measured_px"] - r)
            )
    x, y, u, v = _inner(rect)
    item = dict(
        region_id=region["id"],
        observed_edges=observed,
        test_height_px=height,
        vacancy_px=None,
        clear_pixels=0,
        interior_px=None,
    )
    if u <= x or v <= y:
        return dict(item, status="no_whole_pixel_interior")
    item["interior_px"] = [x, y, u, v]
    roi = np.s_[y:v, x:u]
    # Keep every detected line, including blank slots and the clerk's text.
    # This never infers what would remain if an entry were erased.
    free = (weak[roi] == 0) & (native[roi] == 0) & (occupied[roi] == 1)
    item["clear_pixels"] = int(np.count_nonzero(free))
    if region["orientation"] != "horizontal":
        return dict(item, status="orientation_outside_horizontal_test")
    witness = _line_witness(free.view(np.uint8), height)
    if witness is None:
        return dict(item, status="no_clear_run_at_test_height")
    a, b, c, d = witness
    check(free[b:d, a:c].all(), "Invalid vacancy witness")
    item["vacancy_px"] = [x + a, y + b, x + c, y + d]
    return dict(item, status="clear_run_at_test_height")


def _intersection(a, b, p, q, weak, native):
    first, second = a["box_norm_canonical"], b["box_norm_canonical"]
    bounds = [
        max(first[0], second[0]),
        max(first[1], second[1]),
        min(first[2], second[2]),
        min(first[3], second[3]),
    ]

    def area(rect):
        return (rect[2] - rect[0]) * (rect[3] - rect[1])

    if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
        return None
    covered = area(bounds)
    smaller = min(area(first), area(second))
    x, y, u, v = _inner([max(p[0], q[0]), max(p[1], q[1]), min(p[2], q[2]), min(p[3], q[3])])
    roi = np.s_[y:v, x:u]
    exempt = any(r[k] == "margin_sidebar" for r in (a, b) for k in ("region_kind", "semantic_role"))
    return dict(
        regions=[a["id"], b["id"]],
        intersection_norm=bounds,
        fraction_smaller=covered / smaller,
        iou=covered / (area(first) + area(second) - covered),
        sidebar=exempt,
        above_gate=not exempt and covered > 0.05 * smaller,
        whole_pixels=weak[roi].size,
        contrast_pixels=int(np.count_nonzero(weak[roi])),
        native_envelope_pixels=int(np.count_nonzero(native[roi])),
    )


def _walls(a, b, dark):
    """Test facing strokes with physical support on a common projected interval.

    Neither a neighboring open edge nor an absent segment is evidence of a wall.
    Count columns or rows of independent dark support at the shared stroke only.
    """
    for axis in (0, 1):
        for first, second in ((a, b), (b, a)):
            p = first["edge_details"][SIDES[axis + 2]]
            q = second["edge_details"][SIDES[axis]]
            if p["status"] != "observed" or q["status"] != "observed":
                continue
            lo = max(p["span_px"][0], q["span_px"][0])
            hi = min(p["span_px"][1], q["span_px"][1])
            gap = q["canonical_px"] - p["canonical_px"]
            if hi <= lo or abs(gap) > (p["width_px"] + q["width_px"]) / 2:
                continue
            start = math.ceil(max(r["measured_px"] - r["width_px"] / 2 for r in (p, q)))
            stop = math.floor(min(r["measured_px"] + r["width_px"] / 2 for r in (p, q)))
            arr = dark if axis else dark.T
            count = (
                int(np.count_nonzero(np.any(arr[start:stop, lo:hi], axis=0))) if stop > start else 0
            )
            if gap:
                status = "distinct_centers"
            elif stop <= start:
                status = "no_common_whole_pixel"
            elif "vector_conflict" in p or "vector_conflict" in q:
                status = "vector_conflict"
            elif count == hi - lo:
                status = "continuous_dark_support"
            elif count:
                status = "partial_dark_support"
            else:
                status = "no_dark_support"
            yield dict(
                regions=[first["id"], second["id"]],
                axis="y" if axis else "x",
                gap_px=gap,
                span_px=[lo, hi],
                dark_samples=count,
                status=status,
            )


def measure(regions, rects, height, weak, dark, native):
    occupied = np.zeros_like(native)
    overlaps = []
    shared = []
    for rect in rects:
        x, y, u, v = _outer(rect)
        occupied[y:v, x:u] += 1
    for (a, p), (b, q) in combinations(zip(regions, rects, strict=True), 2):
        hit = _intersection(a, b, p, q, weak, native)
        if hit:
            overlaps.append(hit)
        shared.extend(_walls(a, b, dark))
    rows = [
        _vacancy(r, rect, height, occupied, weak, native)
        for r, rect in zip(regions, rects, strict=True)
    ]
    return overlaps, shared, rows
