"""A5 conditional region background evidence on the original deskewed BGR.

The original pixels._fill estimates paper from a bright subset on a sparse
grid. Independently count exact colors at every interior pixel, including OCR,
strokes and artwork. Require a strict page mode and local dominance in both
directions. A colored background also needs opaque PDF paint at the supporting
pixels and two reads agreeing on the header distinction. A failed test masks
the field. Even a confirmed relative "none" says nothing about blankness,
the original unfilled stationery, or whether the region can take entries.

The caller authenticates the audit row or supplies Evidence.measure directly.
No PDF text, modified pixels or training targets are emitted.
"""

from __future__ import annotations

import math
import sys
from collections import Counter

import cv2
import numpy as np

from scripts.r38_supervision import vectors_native
from scripts.r38_supervision.store import address, check, encode, sha

from . import distinct_groups, verified_rules

# Preserve pixels._fill's calibrated perimeter, minimum interior and CIELAB
# class threshold. A local band always spans the full transverse dimension.
_INSET = 6
_MIN = 12
_DELTA = 7


def modules():
    return [sys.modules[__name__], verified_rules, vectors_native, *distinct_groups.modules()]


def _bind(m, p, page, image, vector):
    verified_rules._bind(m, p, page)
    check(
        image.dtype == np.uint8
        and image.shape == (*reversed(page["deskew_wh"]), 3)
        and sha(memoryview(np.ascontiguousarray(image))) == m["rules"]["deskewed_bgr_sha256"]
        and vector["training_approved"] is False
        and address(vector) == address(m)
        and vector["owner"] == p["split_binding"]["owner"]
        and all(
            vector[k] == page[k]
            for k in (
                "split",
                "use",
                "role",
                "width_raw",
                "height_raw",
                "raster_sha256",
                "page_sha256",
            )
        )
        and sha(encode(vector)) == p["primitive_sha256"],
        "Detached background raster or paint evidence",
    )
    if p["regions"]:
        sem = m["semantic"]
        check(
            sem["training_approved"] is sem["reuse_approved"] is False
            and sem["refs"]["proposal_sha256"] == p["proposal_sha256"]
            and [r["id"] for r in p["regions"]] == [s["region_id"] for s in sem["regions"]],
            "Detached cell readings",
        )


def _lab(bgr):
    light, a, b = map(int, cv2.cvtColor(np.array([[bgr]], np.uint8), cv2.COLOR_BGR2LAB)[0, 0])
    return [light * 100 / 255, a - 128, b - 128]


def _paper(image, reference):
    total = image.shape[0] * image.shape[1]
    # Pure white dominates most of the audited pages. If it wins the strict
    # majority outright, no other BGR value could be the mode.
    bgr = (255, 255, 255)
    count = cv2.countNonZero(cv2.inRange(image, bgr, bgr))
    # A true strict majority must win each channel. Joint support still has
    # to be checked, since the channel modes can describe different pixels.
    if 2 * count <= total:
        bgr = tuple(
            int(cv2.calcHist([image], [i], None, [256], [0, 256]).argmax()) for i in range(3)
        )
        count = cv2.countNonZero(cv2.inRange(image, bgr, bgr))
    supported = 2 * count > total and _lab(bgr) == reference
    return dict(bgr=list(bgr), pixels=count, total=total, supported=supported)


def _panels(page, vector):
    # Only parallel-sided visible-paint candidates, never a path's axis-aligned
    # bounding box as evidence of its actual color or coverage.
    matrix = np.asarray(page["deskew_M_fwd"], dtype=np.float64)
    for fill in vectors_native.iter_fills(vector):
        points = np.asarray(fill["quad"]) @ matrix[:, :2].T + matrix[:, 2]
        x, y = points.min(axis=0)
        u, v = points.max(axis=0)
        if u - x >= _MIN and v - y >= _MIN:
            yield (x, y, u, v), points, fill


def _painted(mask, box, points):
    """Union exact pixel-center membership of a convex PDF quadrilateral."""
    x, y, u, v = box
    cols = np.arange(x, u, dtype=np.float64) + 0.5
    rows = np.arange(y, v, dtype=np.float64) + 0.5
    # Limit work and temporary arrays to the intersected pixel-center span.
    a, b = points.min(axis=0)
    c, d = points.max(axis=0)
    i, j = cols.searchsorted(a), cols.searchsorted(c, side="right")
    top, bottom = rows.searchsorted(b), rows.searchsorted(d, side="right")
    if i >= j or top >= bottom:
        return
    dx, dy = points[1] - points[0]
    ex, ey = points[3] - points[0]
    sign = np.sign(dx * ey - dy * ex)
    check(bool(sign), "Collapsed PDF panel")
    local = np.ones((bottom - top, j - i), dtype=bool)
    for (a, b), (c, d) in zip(points, np.roll(points, -1, axis=0), strict=True):
        local &= sign * (c - a) * (rows[top:bottom, None] - b) >= sign * (d - b) * (
            cols[None, i:j] - a
        )
    mask[top:bottom, i:j] |= local


def _support(mask):
    """Every possible strip must agree, even if a large region average agrees.

    Also veto any interior square at the minimum resolvable fill size with no
    supporting pixels, including a local contrasting panel or an obstruction.
    Smaller marks can be text and are counted against the strip majorities.
    """
    h, w = mask.shape
    n = cv2.countNonZero(mask)
    proof = dict(exact_pixels=n, interior_pixels=h * w)
    if 2 * n <= h * w:
        return False, proof
    for axis, label, length in ((0, "vertical", h), (1, "horizontal", w)):
        sums = cv2.reduce(mask, axis, cv2.REDUCE_SUM, dtype=cv2.CV_32S).ravel()
        prefix = np.empty(len(sums) + 1, dtype=np.int64)
        prefix[0] = 0
        np.cumsum(sums, out=prefix[1:])
        minimum = int((prefix[_MIN:] - prefix[:-_MIN]).min())
        proof[label + "_band_min"] = minimum
        if 2 * minimum <= _MIN * length:
            return False, proof
    # Binary 0/1 input. A complete window has at most 144 hits, safe in uint8.
    hits = cv2.boxFilter(mask, -1, (_MIN, _MIN), anchor=(0, 0), normalize=False)
    low = int(cv2.minMaxLoc(hits[: h - _MIN + 1, : w - _MIN + 1])[0])
    proof["square_min"] = low
    return low > 0, proof


def _inside(box, page):
    x, y, u, v = box
    a, b = page["deskew_M_inv"]
    for left, top in ((x, y), (x, v), (u, y), (u, v)):
        if not (
            0 <= a[0] * left + a[1] * top + a[2] <= page["width_raw"]
            and 0 <= b[0] * left + b[1] * top + b[2] <= page["height_raw"]
        ):
            return False
    return True


def _class(r):
    kind, role = r["region_kind"], r["semantic_role"]
    if kind in ("cargo_header", "brand_header") or role in ("cargo_header", "container_header"):
        return "shaded_header"
    return "light_tint" if kind is not None and role is not None else None


def _region(r, comparison, page, image, paper, panels, allocation, *, group=None):
    rid = r["id"]
    style = r["fill_style"]
    proof = {}

    def result(reason, value=None):
        return dict(id=rid, fill_style=value, mask=value is not None, reason=reason, proof=proof)

    if style is None:
        return result("unresolved_proposal")
    check(
        style in ("none", "light_tint", "shaded_header") and math.isfinite(r["fill_de"]),
        "Unknown fill candidate",
    )
    if not paper["supported"]:
        return result("uncertain_page_paper")
    if rid in allocation:
        return result("changed_allocation")
    w, h = page["deskew_wh"]
    a, b, c, d = r["box_norm_canonical"]
    check(0 <= a < c <= 1 and 0 <= b < d <= 1, "Invalid fill region")
    box = (
        round(a * w) + _INSET,
        round(b * h) + _INSET,
        round(c * w) - _INSET,
        round(d * h) - _INSET,
    )
    proof["interior_px"] = list(box)
    x, y, u, v = box
    if u - x < _MIN or v - y < _MIN or not _inside(box, page):
        return result("insufficient_source_interior")
    if (r["fill_de"] < _DELTA) != (style == "none"):
        return result("contrast_disagreement")
    base = tuple(paper["bgr"])
    color = base
    paint = None
    ids = []
    for (left, top, right, bottom), points, f in panels:
        if min(u, right) - max(x, left) < _MIN or min(v, bottom) - max(y, top) < _MIN:
            continue
        rgba = f["rgba"]
        if rgba is not None and tuple(rgba[2::-1]) == base:
            continue
        if (
            style == "none"
            or rgba is None
            or rgba[3] != 255
            or f["clipped"]
            or (ids and tuple(rgba[2::-1]) != color)
        ):
            proof["contrary_object"] = list(f["object_id"])
            return result("ambiguous_pdf_paint")
        if paint is None:
            color = tuple(rgba[2::-1])
            paint = np.zeros((v - y, u - x), dtype=bool)
        _painted(paint, box, points)
        ids.append(list(f["object_id"]))
    if style != "none" and not ids:
        return result("no_opaque_panel")
    delta = math.dist(_lab(base), _lab(color)) if ids else 0.0
    proof.update(bgr=list(color), delta_e=delta, pdf_objects=ids)
    if ids and delta < _DELTA:
        return result("weak_declared_contrast")
    exact = cv2.inRange(image[y:v, x:u], color, color)
    exact &= 1
    if paint is not None:
        exact &= paint
    ok, counts = _support(exact)
    proof.update(counts)
    if not ok:
        return result("inconsistent_local_paint")
    if style == "none":
        return result("paper_dominates", "none")
    first = comparison["first"]
    check(
        all(first[k] == r[k] for k in ("region_kind", "semantic_role")), "Detached header reading"
    )
    if not _agree(comparison, style, group):
        return result("paint_confirmed_class_unresolved")
    if group is not None:
        proof["distinct_group"] = group.proof()
    return result("paint_and_class_agree", style)


def _agree(comparison, style, group):
    """The paint class needs a complete header/non-header distinction.

    Unlike chrome, no ancillary uncertainty is accepted for two-read fills.
    """
    second = comparison["second"]
    if not second or not _class(comparison["first"]) == _class(second) == style:
        return False
    if group is not None:
        return not distinct_groups.ANCILLARY.intersection(comparison["reasons"])
    return comparison["status"] == "matched_proposal" and second["instance"] == "primary"


def analyze(m, p, page, image, *, vector, groups=None):
    """Confirm a subset of existing physical region backgrounds, without edits."""
    _bind(m, p, page, image, vector)
    members = distinct_groups.bound(groups, m, p)
    proof = dict(
        proposal_sha256=p["proposal_sha256"],
        primitive_sha256=p["primitive_sha256"],
        deskewed_bgr_sha256=m["rules"]["deskewed_bgr_sha256"],
        training_approved=False,
        reuse_approved=False,
        interior_margin_px=_INSET,
        minimum_span_px=_MIN,
        regions=None,
        paper=None,
    )
    if p["regions"] is None:
        return dict(proof, counts={"reader_failed": 1})
    paper = _paper(image, p["pixel_audit"]["page_bg_lab"])
    panels = list(_panels(page, vector)) if paper["supported"] else []
    regions = [
        _region(
            r,
            s,
            page,
            image,
            paper,
            panels,
            m["allocation"]["allocation_px"],
            group=members.get(r["id"]),
        )
        for r, s in zip(p["regions"], m["semantic"]["regions"], strict=True)
    ]
    counts = Counter(r["reason"] for r in regions)
    return dict(proof, regions=regions, paper=paper, counts=dict(counts))
