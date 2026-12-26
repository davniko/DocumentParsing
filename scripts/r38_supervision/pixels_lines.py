"""Directional line evidence in the displayed, deskewed raster.

All arrays have shape (normal, along). A horizontal line uses (row, column),
a vertical line uses (column, row). Coordinates denote pixel edges, so a
one-pixel-wide rule occupying index i has centre i + 0.5. Thresholds for
contrast, continuity, line lengths and thickness follow the R38 12-page
stress probe. Width classes describe raster appearance unless separately
corroborated with PDF path geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def stroke(points: float) -> str:
    if points < 0.62:
        return "hairline"
    return "thin" if points < 1.15 else "medium"


def _contrast(lab: np.ndarray, shift: int) -> np.ndarray:
    """Positive luminance difference and either direction of chroma contrast.

    Compare against mean of the two perpendicular background samples.
    Require both samples in frame. Process slices to bound scratch memory
    on large security-paper scans. OpenCV encodes L* as [0,255].
    """
    out = np.zeros(lab.shape[:2], np.float32)
    rows = max(1, (1 << 20) // lab.shape[1])
    for y in range(shift, len(lab) - shift, rows):
        end = min(y + rows, len(lab) - shift)
        a = lab[y - shift : end - shift]
        b = lab[y + shift : end + shift]
        fg = lab[y:end]
        diff = cv2.addWeighted(a, 0.5, b, 0.5, 0, dtype=cv2.CV_32F)
        cv2.subtract(diff, fg, dst=diff, dtype=cv2.CV_32F)
        light, green, blue = cv2.split(diff)
        light *= 100.0 / 255.0
        np.maximum(light, 0, out=light)
        # cv2.magnitude can dispatch different approximate kernels even on
        # identical input in concurrent workers. A single ULP shifted a real
        # contrast peak across the 93.7255 rounding boundary and invalidated
        # the page receipt. Compute the norm in a fixed order, reusing planes.
        np.square(green, out=green)
        np.square(blue, out=blue)
        np.add(green, blue, out=green)
        np.square(light, out=blue)
        np.add(green, blue, out=green)
        de = np.sqrt(green, out=green)
        # delta L* >4.5 on at least one side, i.e. >=12 in uint8.
        flank = cv2.max(cv2.extractChannel(a, 0), cv2.extractChannel(b, 0))
        darker = cv2.subtract(flank, cv2.extractChannel(fg, 0))
        keep = cv2.bitwise_or(
            cv2.compare(de, 14, cv2.CMP_GT),
            cv2.bitwise_and(
                cv2.compare(darker, 12, cv2.CMP_GE), cv2.compare(light, 2.5, cv2.CMP_GT)
            ),
        )
        cv2.copyTo(de, keep, out[y:end])
    return out


def _odd(length: float) -> int:
    # Preserve the geometric centre through both stages of a morphology.
    return round(length) | 1


def _morph(src, op, width, height):
    return cv2.morphologyEx(src, op, cv2.getStructuringElement(cv2.MORPH_RECT, (width, height)))


def _periodic(row: np.ndarray) -> bool:
    """Require repeated on/off runs across the span, allowing cropped end dashes."""
    changes = np.diff(row.astype(np.int8), prepend=0, append=0)
    starts = np.flatnonzero(changes == 1)
    if len(starts) < 4:  # Need at least three periods.
        return False
    ends = np.flatnonzero(changes == -1)
    gaps = starts[1:] - ends[:-1]
    widths = (ends - starts)[1:-1]
    # Do not call scan breaks bridged by the 3-pixel closing a dash.
    if min(gaps.min(), widths.min()) < 3 or ends[-1] - starts[0] < len(row) * 0.75:
        return False
    return all(x.max() - x.min() <= 2 for x in (gaps, widths))  # ±1px per end


@dataclass
class Direction:
    contrast: np.ndarray
    opened: np.ndarray
    thin: np.ndarray
    text: np.ndarray
    dpi: float
    kernel: int
    shift: int

    @classmethod
    def from_lab(cls, lab, text, dpi, vertical):
        scale = dpi / 200
        shift = max(7, _odd(9 * scale))
        if vertical:
            lab = cv2.transpose(lab)
            text = text.T
        contrast = _contrast(lab, shift)
        ink = (contrast > 5.5).astype(np.uint8)
        # Reject thick logos and fill steps before bridging small scan breaks.
        thick = _morph(ink, cv2.MORPH_OPEN, 1, shift)
        thin = cv2.subtract(ink, thick)
        length = max(20, 26 * scale) if vertical else max(28, 36 * scale)
        kernel = _odd(length)
        opened = _morph(_morph(thin, cv2.MORPH_CLOSE, 3, 1), cv2.MORPH_OPEN, kernel, 1)
        return cls(contrast, opened, thin, text, dpi, kernel, shift)

    def _measure(self, row, lo, hi, active, is_dashed):
        """Locate the peak in its ±1px jitter band, then measure that run alone."""
        left = max(0, row - self.shift)
        right = min(len(self.contrast), row + self.shift + 1)
        profile = np.median(self.contrast[left:right, lo:hi][:, active], axis=1)
        start = max(0, row - left - 1)
        peak = start + int(np.argmax(profile[start : row - left + 2]))
        if profile[peak] <= 5.5:
            return None
        threshold = max(5.0, float(profile[peak]) * 0.45)
        a = b = peak
        while a > 0 and profile[a - 1] >= threshold:
            a -= 1
        while b + 1 < len(profile) and profile[b + 1] >= threshold:
            b += 1
        width = b + 1 - a
        if width >= self.shift:
            return None
        if is_dashed:
            # H13 contains printed ====== rows with no OCR region. Two
            # synchronised parallel dash trains are not a single dashed wall.
            for idx in (*range(a - 1), *range(b + 2, len(profile))):
                other = self.thin[left + idx, lo:hi]
                if other[active].mean() >= 0.9 and _periodic(other):
                    return None
        points = width * 72 / self.dpi
        return {
            "weight": "dashed" if is_dashed else stroke(points),
            "measured_px": left + (a + b + 1) * 0.5,
            "width_px": width,
            "apparent_pt": round(points, 4),
            "peak_de": round(float(profile[peak]), 3),
            "support_px": int(active.sum()),
        }

    def scan(self, normal, span, *, mode, threshold, centre=None):
        """Measure inside the given finite interval, with no rescue outside it.

        mode='tick' examines short inter-column gaps with no text inside,
        'ray' takes the first outward wall, 'edge' prefers nearby physical
        rules, and 'body' scans the full inter-column interval.
        """
        length = span[1] - span[0]
        trim = max(3, round(length * 0.14)) if mode == "tick" else min(14, length * 0.05)
        lo, hi = round(span[0] + trim), round(span[1] - trim)
        # Valid search coordinates require background support on both sides.
        first = max(self.shift, int(np.ceil(normal[0] - 0.5)))
        last = min(len(self.contrast) - self.shift, int(np.floor(normal[1] - 0.5)) + 1)
        out = {
            "search_px": [round(x, 3) for x in normal],
            "span_px": [lo, hi],
            "mode": mode,
            "weight": None,
        }
        if first >= last or hi - lo < (8 if mode == "tick" else 16):
            return {**out, "status": "insufficient_support"}
        region = np.s_[first:last, lo:hi]
        if mode == "tick":
            mask = self.thin[region] & (self.contrast[region] > 6.5)
            # A deskewed enclosing OCR rectangle can extend beyond the
            # glyphs and across a true tick. Retain independently opened
            # vertical strokes in that case, never raw letter fragments.
            mask[(self.text[region] != 0) & (self.opened[region] == 0)] = 0
        else:
            mask = self.opened[region]
        # Three-pixel transverse max tolerates a 1px wobble. Use a single
        # vectorized projection instead of re-slicing every candidate row.
        support = cv2.dilate(mask, np.ones((3, 1), np.uint8))
        occupancy = support.sum(axis=1) / (hi - lo)
        out["peak_continuity"] = round(float(occupancy.max()), 4)
        chosen = np.flatnonzero(occupancy >= threshold)
        if mode == "ray":
            if centre > normal[0]:
                chosen = chosen[::-1]
        elif mode == "edge":
            dist = np.abs(first + chosen + 0.5 - centre)
            radius = max(1, centre - normal[0], normal[1] - centre)
            scores = occupancy[chosen] * (1 - 0.18 * dist / radius)
            chosen = chosen[np.argsort(-scores, kind="stable")]
        else:
            chosen = chosen[np.argsort(-occupancy[chosen], kind="stable")]
        for pos in chosen:
            active = support[pos] != 0
            row = int(first + pos)
            # Ignore a line-like patch contained almost wholly in an OCR
            # word (e.g. H13 logo). Keep crossing strokes outside the ink.
            if np.count_nonzero(self.text[row, lo:hi][active]) > 0.75 * active.sum():
                continue
            dashed = _periodic(self.thin[row, lo:hi]) if occupancy[pos] < 1 else False
            detail = self._measure(row, lo, hi, active, dashed)
            if detail is None or not normal[0] <= detail["measured_px"] <= normal[1]:
                continue
            if mode == "tick" and detail["width_px"] > 6.5 * self.dpi / 200:
                continue
            return {
                **out,
                **detail,
                "status": "observed",
                "continuity": round(float(occupancy[pos]), 4),
            }
        # The long opening erases short, regularly interrupted strokes.
        # Test periodicity only outside OCR spans to reject rows of '='.
        clean = self.thin[region] & (self.text[region] == 0)
        counts = clean.sum(axis=1)
        for pos in np.flatnonzero((counts >= (hi - lo) * 0.25) & (counts < hi - lo)):
            if not _periodic(clean[pos]):
                continue
            active = clean[pos] != 0
            detail = self._measure(int(first + pos), lo, hi, active, True)
            if detail and normal[0] <= detail["measured_px"] <= normal[1]:
                return {
                    **out,
                    **detail,
                    "status": "observed",
                    "continuity": round(float(active.mean()), 4),
                }
        if len(chosen):
            return {**out, "status": "ambiguous_line_support"}
        return {**out, "weight": "none", "status": "no_supported_rule"}
