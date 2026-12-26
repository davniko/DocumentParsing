"""Audit native OCR polygon containment without changing the physical proposal.

The raw detector box is already an axis-aligned envelope. Rotating that
envelope and enclosing it again can create apparent spills. For containment in
an axis-aligned region it suffices to check extrema of *transformed vertices*.
Neither a detector polygon nor its vertex mean is a glyph or ink measurement.
"""

from __future__ import annotations

import numpy as np

from . import frames
from .store import check

_SIDES = ("left", "top", "right", "bottom")
_SIGN = (1, 1, -1, -1)


def _geometry(page):
    lines = page["ocr_lines"]
    check(lines, "Missing native observations")
    for idx, line in enumerate(lines):
        check(
            all(type(line[k]) is int and line[k] == idx for k in ("native_idx", "detection_index"))
            and isinstance(line["text"], str)
            and len(line["polygon_raw"]) >= 3,
            "Invalid native observation",
        )

    # Keep variable-length polygons. The arithmetic mean of vertices is a
    # diagnostic point, not the area centroid of an arbitrary polygon.
    sizes = np.array([len(line["polygon_raw"]) for line in lines])
    starts = np.cumsum(sizes) - sizes
    points = np.concatenate([line["polygon_raw"] for line in lines])
    wh = [page["width_raw"], page["height_raw"]]
    check(
        points.shape == (sizes.sum(), 2)
        and points.dtype.kind in "iuf"
        and (points >= 0).all()
        and (points <= wh).all(),
        "Invalid native polygon",
    )

    def bounds(xy):
        return np.column_stack((np.minimum.reduceat(xy, starts), np.maximum.reduceat(xy, starts)))

    raw = bounds(points)
    check(
        (raw[:, :2] < raw[:, 2:]).all()
        and np.array_equal(raw, [line["box_raw"] for line in lines]),
        "Detached polygon envelope",
    )
    error, corners, boxes = frames.projection(page, lines)
    check(
        abs(error - page["inverse_error_px"]) < 1e-8
        and np.array_equal(corners, [line["raw_box_corners_deskewed"] for line in lines])
        and np.array_equal(boxes, [line["box_deskewed"] for line in lines]),
        "Detached deskewed boxes",
    )
    m = np.asarray(page["deskew_M_fwd"])
    deskewed = points @ m[:, :2].T + m[:, 2]
    centers = np.add.reduceat(deskewed, starts) / sizes[:, None]
    return boxes, bounds(deskewed), np.tile(centers, (1, 2))


def _partition(proposal, ids, extent):
    raw, physical, owners = [], [], {}
    for j, r in enumerate(proposal["regions"]):
        check(
            r["id"] == f"R{j + 1:02d}" == proposal["reader_to_canonical"][r["reader_id"]]
            and r["box_norm_raw_vlm"] == [x / 1000 for x in r["box_1000"]],
            "Detached reader region",
        )
        before = np.asarray(r["box_norm_raw_vlm"]) * extent
        # Recover exact measured edges for strict tests. Undoing normalization
        # by multiplication can otherwise turn a coincident edge into a spill.
        after = []
        for i, side in enumerate(_SIDES):
            detail = r["edge_details"][side]
            observed = detail["status"] == "observed"
            check(observed == ("canonical_px" in detail), "Unbound physical edge")
            after.append(detail["canonical_px"] if observed else before[i])
        after = np.asarray(after)
        for rect in (before, after):
            check(
                (rect[:2] >= 0).all() and (rect[:2] < rect[2:]).all() and (rect <= extent).all(),
                "Invalid region extent",
            )
        check(np.array_equal(after / extent, r["box_norm_canonical"]), "Detached physical region")
        raw.append(before)
        physical.append(after)
        for kind in ("static", "clerk", "mixed", "unresolved"):
            for idx in r[kind + "_line_ids"]:
                check(type(idx) is int and idx not in owners, "Invalid native ownership")
                owners[idx] = (j, kind)
    check(owners.keys() == set(ids), "Incomplete native partition")
    order = [owners[i][0] for i in ids]
    return np.asarray(raw)[order], np.asarray(physical)[order], owners


def audit(page, proposal):
    """Measure a validated nonempty projection against its aligned native page.

    All ID lists follow the original detection order, including gaps for blanks.
    Distances are nonnegative overhangs in deskewed pixels and fractions of
    page width or height. No tolerance is applied to strict or center tests.
    """
    check(
        proposal["regions"]
        and not proposal["reader_errors"]
        and page["training_approved"] is proposal["training_approved"] is False
        and all(type(page[k]) is int and page[k] >= 0 for k in ("page_index", "source_page_index"))
        and all(
            type(page[k]) is type(proposal[k]) and page[k] == proposal[k]
            for k in (
                "pdf_id",
                "page_index",
                "source_sha256",
                "source_page_index",
                "raster_sha256",
                "page_sha256",
                "clockwise_degrees",
                "ocr_pipeline",
                "split",
                "use",
                "role",
                "width_raw",
                "height_raw",
                "deskew_wh",
                "deskew_M_fwd",
                "deskew_M_inv",
                "inverse_error_px",
            )
        ),
        "Detached page or unresolved projection",
    )
    boxes, polygons, centers = _geometry(page)
    ids = [i for i, line in enumerate(page["ocr_lines"]) if line["text"].strip()]
    n = len(ids)
    px = proposal["pixel_audit"]
    check(
        type(px["nonblank_lines"]) is int
        and n > 0
        and n == px["nonblank_lines"]
        and px["tolerance_norm"] == 0.012,
        "Detached pixel coverage",
    )
    tolerance = px["tolerance_norm"]
    extent = np.tile(page["deskew_wh"], 2)
    raw, physical, owners = _partition(proposal, ids, extent)

    def spills(rects, shapes):
        return np.maximum((rects - shapes[ids]) * _SIGN, 0)

    def indices(mask):
        return [ids[i] for i in np.flatnonzero(mask)]

    box = spills(physical, boxes)
    for name, threshold in (("strict_spills", 0), ("post_snap_spills", tolerance)):
        check(
            all(type(i) is int for i in px[name])
            and sorted(px[name]) == indices((box / extent > threshold).any(axis=1)),
            "Mismatched pixel spills",
        )
    poly = spills(physical, polygons)
    center = spills(physical, centers)
    initial = spills(raw, polygons).any(axis=1)
    strict = poly.any(axis=1)
    tolerant = (poly / extent > tolerance).any(axis=1)
    details = []
    for pos in np.flatnonzero(strict):
        i = ids[pos]
        j, kind = owners[i]
        details.append(
            dict(
                native_idx=i,
                region_id=proposal["regions"][j]["id"],
                ownership=kind,
                spill_px=poly[pos].tolist(),
                spill_norm=(poly[pos] / extent).tolist(),
                center_spill_px=center[pos].tolist(),
                center_spill_norm=(center[pos] / extent).tolist(),
            )
        )
    return dict(
        nonblank_lines=n,
        side_order=list(_SIDES),
        tolerance_norm=tolerance,
        polygon_spills=indices(strict),
        polygon_tolerant_spills=indices(tolerant),
        polygon_center_outside=indices(center.any(axis=1)),
        polygon_full_in_pct=100 * (n - len(details)) / n,
        polygon_tolerant_full_in_pct=100 * (n - int(tolerant.sum())) / n,
        box_only_spills=indices(box.any(axis=1) & ~strict),
        raw_polygon_spills=indices(initial),
        new_after_snap=indices(strict & ~initial),
        recovered_after_snap=indices(initial & ~strict),
        spill_measurements=details,
    )
