"""Reversible page geometry for the R38 supervision contract, sections 3.2 and 4.3.

The page is already in its verified displayed orientation. Positive optical skew
means a baseline descends to the right in raster coordinates. The forward
matrix maps raw pixel coordinates to the expanded deskewed canvas. Invert
individual corners, never the bounding rectangle of transformed corners.
Only coordinates are reversible. Resampling does not preserve original pixels.

Detector scales and cutoffs reproduce the Gap 4 panel probe. Support is measured
evidence, not a calibrated probability. No long rule means no bow measurement.
"""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any, NamedTuple

import cv2
import numpy as np

_ROTATE_ABOVE_DEG = 0.25
_DISAGREEMENT_DEG = 0.50
_MAX_BOW = 0.005
_MIN_LINE_WIDTHS = 0.8
_PREFER_LINE_WIDTHS = 2.5
_RADON_LIMIT_DEG = 5


def _dimensions(image: np.ndarray) -> tuple[int, int]:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
        or min(image.shape[:2]) == 0
    ):
        raise ValueError("Expected a non-empty H x W x 3 uint8 BGR page")
    return image.shape[1], image.shape[0]


def _reduce(gray: np.ndarray, longest: int) -> np.ndarray:
    h, w = gray.shape
    if max(h, w) <= longest:
        return gray
    scale = longest / max(h, w)
    wh = max(1, int(w * scale)), max(1, int(h * scale))
    return cv2.resize(gray, wh, interpolation=cv2.INTER_AREA)


class _Lines(NamedTuple):
    angle: float | None
    widths: float
    count: int
    inlier_fraction: float | None


def _lines(gray: np.ndarray) -> _Lines:
    small = _reduce(gray, 1400)
    width = small.shape[1]
    segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(small)[0]
    if segments is None:
        return _Lines(None, 0.0, 0, None)
    xy = segments.reshape(-1, 4).astype(np.float64)
    dx, dy = (xy[:, 2:] - xy[:, :2]).T
    length = np.hypot(dx, dy)
    # Fold all four axes onto zero, downweight verticals as in the pilot.
    direction = np.degrees(np.arctan2(dy, dx))
    deviation = (direction + 45) % 90 - 45
    keep = (length >= width * 0.06) & (np.abs(deviation) <= 6)
    if not keep.any():
        return _Lines(None, 0.0, 0, None)
    angle = deviation[keep]
    weight = length[keep] * np.where(np.abs(dx[keep]) < np.abs(dy[keep]), 0.7, 1.0)
    total = float(weight.sum())
    order = angle.argsort()
    median = angle[order[np.searchsorted(weight[order].cumsum(), total / 2)]]
    inliers = np.abs(angle - median) <= 0.6
    fraction = float(weight[inliers].sum()) / total
    widths = total / width
    # A divided vote between two different axes cannot establish a single skew.
    estimate = None
    if widths >= _MIN_LINE_WIDTHS and fraction > 0.5:
        estimate = round(float(np.average(angle[inliers], weights=weight[inliers])), 3)
    return _Lines(estimate, widths, len(angle), fraction)


class _Projection(NamedTuple):
    angle: float | None
    contrast: float | None
    ink: int
    status: str


def _projection(gray: np.ndarray) -> _Projection:
    small = _reduce(gray, 900)
    ink = cv2.subtract(cv2.medianBlur(small, 21), small)
    bw = cv2.threshold(ink, 22, 1, cv2.THRESH_BINARY)[1]
    count = cv2.countNonZero(bw)
    if count == 0:
        return _Projection(None, None, 0, "no_ink")
    h, w = bw.shape
    # Integer ticks of 0.05 degrees. Coarse spacing 0.25, refine within 0.35.
    ticks = 20
    limit = _RADON_LIMIT_DEG * ticks
    strips = (0, w // 3, 2 * w // 3, w)
    scores: dict[int, float] = {}
    rotated = np.empty_like(bw)

    def score(tick: int) -> float:
        if tick not in scores:
            matrix = cv2.getRotationMatrix2D((w / 2, h / 2), tick / ticks, 1)
            cv2.warpAffine(bw, matrix, (w, h), dst=rotated, flags=cv2.INTER_NEAREST)
            strength = 0.0
            for left, right in pairwise(strips):
                # Binary ink, at most 300 px per strip. Integers remain exact.
                profile = rotated[:, left:right].sum(axis=1, dtype=np.int32)
                diff = np.diff(profile)
                strength += float(diff @ diff)
            scores[tick] = strength
        return scores[tick]

    coarse = max(range(-limit, limit + 1, 5), key=score)
    background = float(np.median(list(scores.values())))
    low, high = max(-limit, coarse - 7), min(limit, coarse + 7)
    # Keep the coarser angle on ties, notably the zero-degree raster plateau.
    for candidate in range(low, high + 1):
        score(candidate)
    peak = max(scores, key=scores.__getitem__)
    strength = scores[peak]
    if strength == 0:
        return _Projection(None, None, count, "flat")
    contrast = 1 - background / strength
    # Require the directional excess to exceed the background itself. In the
    # panel contrast was >= 0.805, versus <= 0.444 on noise, an isolated dot,
    # vertical stroke and diagonal-only controls. A flat scan used to yield -5.
    if contrast <= 0.5:
        return _Projection(None, contrast, count, "weak_peak")
    if any(
        value == strength and abs(tick - peak) > _DISAGREEMENT_DEG * ticks
        for tick, value in scores.items()
    ):
        return _Projection(None, contrast, count, "ambiguous_peak")
    status = "search_limit" if abs(peak) == limit else "measured"
    return _Projection(peak / ticks, contrast, count, status)


class _Signals(NamedTuple):
    lines: _Lines
    projection: _Projection
    angle: float | None
    source: str | None
    disagreement: float | None


def _measure(gray: np.ndarray) -> _Signals:
    lines = _lines(gray)
    projection = _projection(gray)
    disagreement = None
    if lines.angle is not None and projection.angle is not None:
        disagreement = round(abs(lines.angle - projection.angle), 3)
    if lines.angle is not None and lines.widths >= _PREFER_LINE_WIDTHS:
        return _Signals(lines, projection, lines.angle, "lsd", disagreement)
    if projection.angle is not None:
        return _Signals(lines, projection, projection.angle, "radon", disagreement)
    return _Signals(lines, projection, None, None, disagreement)


def _bow(gray: np.ndarray) -> tuple[float | None, int]:
    """90th percentile midline deflection relative to the endpoints and page height."""
    small = _reduce(gray, 1200)
    h, w = small.shape
    response = cv2.subtract(cv2.blur(small, (1, 15)), small)
    horizontal = cv2.morphologyEx(
        cv2.threshold(response, 14, 255, cv2.THRESH_BINARY)[1],
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 18), 1)),
    )
    _, labels, stats, _ = cv2.connectedComponentsWithStats(horizontal)
    deflections = []
    for index, (x, y, width, height, area) in enumerate(stats[1:], start=1):
        if width < w * 0.55 or height > h * 0.04 or area < 40:
            continue
        ys, xs = np.where(labels[y : y + height, x : x + width] == index)
        relative = xs / float(width)
        left = ys[relative < 0.15]
        middle = ys[(relative > 0.42) & (relative < 0.58)]
        right = ys[relative > 0.85]
        if left.size and middle.size and right.size:
            ends = (np.median(left) + np.median(right)) / 2
            deflections.append(abs(np.median(middle) - ends) / h)
    if not deflections:
        return None, 0
    return float(np.percentile(deflections, 90)), len(deflections)


def _geometry(w: int, h: int, angle: float) -> tuple[np.ndarray, list[int]]:
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    cosine, sine = np.abs(matrix[0, :2])
    wh = [math.ceil(h * sine + w * cosine), math.ceil(h * cosine + w * sine)]
    matrix[:, 2] += ((wh[0] - w) / 2, (wh[1] - h) / 2)
    return matrix, wh


def _fill(image: np.ndarray) -> list[int]:
    # Sample the original top and bottom paper bands, preserving background tint.
    strips = np.concatenate((image[:20], image[-20:])).reshape(-1, 3)
    return [int(v) for v in np.percentile(strips, 80, axis=0)]


def rectify(image: np.ndarray, analysis: dict[str, Any]) -> np.ndarray:
    """Replay the stored affine on its original BGR raster without redetecting skew."""
    w, h = _dimensions(image)
    if (w, h) != (analysis["width_raw"], analysis["height_raw"]):
        raise ValueError("Deskew record and raw raster dimensions disagree")
    angle = analysis["optical_skew_deg"]
    if angle is not None and (type(angle) not in (int, float) or not abs(angle) <= 6):
        raise ValueError("Invalid optical skew")
    apply = angle is not None and abs(angle) > _ROTATE_ABOVE_DEG
    expected, wh = _geometry(w, h, angle if apply else 0)
    forward = np.asarray(analysis["deskew_M_fwd"], dtype=np.float64)
    inverse = np.asarray(analysis["deskew_M_inv"], dtype=np.float64)
    if (
        analysis["deskew_applied"] is not apply
        or analysis["deskew_wh"] != wh
        or forward.shape != (2, 3)
        or inverse.shape != (2, 3)
        or not np.allclose(forward, expected, rtol=0, atol=1e-10)
        or not np.allclose(inverse, cv2.invertAffineTransform(expected), rtol=0, atol=1e-10)
    ):
        raise ValueError("Inconsistent deskew transform")
    fill = analysis["deskew_fill_bgr"]
    if not apply:
        if fill is not None:
            raise ValueError("Unexpected fill on identity transform")
        return image.copy()
    if (
        not isinstance(fill, list)
        or len(fill) != 3
        or any(type(c) is not int or not 0 <= c <= 255 for c in fill)
    ):
        raise ValueError("Missing or invalid deskew_fill_bgr")
    return cv2.warpAffine(
        image,
        forward,
        tuple(wh),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(fill),
    )


def analyze(image: np.ndarray) -> dict[str, Any]:
    """Estimate skew, store reversible geometry, and remeasure the actual rectified page.

    Page identity and PDF rotation metadata belong to the caller. A null optical
    angle carries an identity transform and mandatory review, never a guess.
    """
    w, h = _dimensions(image)
    if min(h, w) * min(1.0, 900 / max(h, w)) < 3:
        raise ValueError("Page too narrow for three independent Radon strips")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raw = _measure(gray)
    apply = raw.angle is not None and abs(raw.angle) > _ROTATE_ABOVE_DEG
    matrix, wh = _geometry(w, h, raw.angle if apply else 0)
    result: dict[str, Any] = {
        "width_raw": w,
        "height_raw": h,
        "aspect_ratio": w / h,
        "optical_skew_deg": raw.angle,
        "skew_source": raw.source,
        "lsd_deg": raw.lines.angle,
        "lsd_wt": raw.lines.widths,
        "lsd_segment_count": raw.lines.count,
        "lsd_inlier_fraction": raw.lines.inlier_fraction,
        "radon_deg": raw.projection.angle,
        "radon_peak_contrast": raw.projection.contrast,
        "radon_ink_px": raw.projection.ink,
        "radon_status": raw.projection.status,
        "signal_disagree_deg": raw.disagreement,
        "deskew_applied": apply,
        "deskew_wh": wh,
        "deskew_M_fwd": matrix.tolist(),
        "deskew_M_inv": cv2.invertAffineTransform(matrix).tolist(),
        "deskew_fill_bgr": _fill(image) if apply else None,
    }
    reasons = []
    if raw.angle is None:
        reasons.append("skew_unresolved")
    if raw.disagreement is not None and raw.disagreement > _DISAGREEMENT_DEG:
        reasons.append("skew_signal_disagreement")
    if raw.projection.status == "search_limit":
        reasons.append("skew_search_limit")
    residual = raw
    if apply:
        del gray
        gray = cv2.cvtColor(rectify(image, result), cv2.COLOR_BGR2GRAY)
        residual = _measure(gray)
        if residual.angle is None:
            reasons.append("skew_residual_unresolved")
        elif abs(residual.angle) > _ROTATE_ABOVE_DEG:
            reasons.append("skew_residual")
        if residual.disagreement is not None and residual.disagreement > _DISAGREEMENT_DEG:
            reasons.append("skew_residual_disagreement")
    bow, count = _bow(gray)
    if bow is not None and bow > _MAX_BOW:
        reasons.append("bow_curvature")
    result.update(
        post_deskew_residual_deg=residual.angle,
        post_deskew_signal_disagree_deg=residual.disagreement,
        bow_curvature_norm=bow,
        bow_rule_count=count,
        review_reasons=reasons,
    )
    return result
