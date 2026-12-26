"""Isolated test of a chromatic false peak in directional rule measurement.

The original contrast is a distance to the *average* of two offset samples.
Even when the center and everything up to one flank is white, a colored
object at the other flank can thus generate a parallel response on paper.

Suppress that response only where a continuous run of neutral white in
OpenCV's quantized uint8 Lab image reaches a full sample offset. This
retains a white reverse stroke between two inked flanks. Near-white scans
and isolated speckles can still produce ambiguous responses. A veto does
not prove a missing border, and another peak in a search window may belong
to a different cell. The independent physical audit remains necessary.

These functions are for offline comparisons only. They neither alter the
pinned detector nor replace any observation or call external services.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from scripts.r38_supervision import pixels_lines as lines
from scripts.r38_supervision.store import check

# OpenCV's uint8 Lab encoding of L*=100, a*=b*=0. This is a measurement in
# the sensor's quantized color space, not a claim about exact RGB values.
_WHITE = (255, 128, 128)


def contrast(lab: np.ndarray, shift: int) -> np.ndarray:
    """Compare along the first axis, matching pixels_lines._contrast."""
    check(
        isinstance(lab, np.ndarray)
        and lab.ndim == 3
        and lab.shape[2] == 3
        and lab.dtype == np.uint8
        and lab.shape[1] > 0
        and type(shift) is int
        and 0 < 2 * shift < len(lab),
        "Expected a uint8 Lab strip with two in-frame flanks",
    )
    out = lines._contrast(lab, shift)
    white = cv2.inRange(lab, _WHITE, _WHITE)
    # At origin j, erosion witnesses *every* sample in [j, j+shift].
    # A pixel at i can therefore be rejected by origins i-shift or i.
    reach = cv2.erode(
        white,
        np.ones((shift + 1, 1), np.uint8),
        anchor=(0, 0),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask = cv2.bitwise_or(reach[: -2 * shift], reach[shift:-shift])
    interior = out[shift:-shift]
    cv2.subtract(interior, interior, dst=interior, mask=mask)
    return out


def direction(lab: np.ndarray, text: np.ndarray, dpi: float, vertical: bool) -> lines.Direction:
    """A fresh comparison detector, using the existing scan and morphology settings.

    Kept separate because Direction.from_lab has no contrast argument. The
    original constructor and all existing detector objects remain untouched.
    """
    check(
        isinstance(lab, np.ndarray)
        and lab.dtype == np.uint8
        and lab.ndim == 3
        and lab.shape[2] == 3
        and min(lab.shape[:2]) > 0
        and isinstance(text, np.ndarray)
        and text.shape == lab.shape[:2]
        and text.dtype == np.uint8
        and type(dpi) in (float, int)
        and math.isfinite(dpi)
        and dpi > 0
        and type(vertical) is bool,
        "Expected aligned Lab and text masks with positive dpi and a boolean direction",
    )
    scale = dpi / 200
    shift = max(7, lines._odd(9 * scale))
    if vertical:
        lab = cv2.transpose(lab)
        text = text.T
    result = contrast(lab, shift)
    ink = (result > 5.5).astype(np.uint8)
    thick = lines._morph(ink, cv2.MORPH_OPEN, 1, shift)
    thin = cv2.subtract(ink, thick)
    kernel = lines._odd(max(20, 26 * scale) if vertical else max(28, 36 * scale))
    opened = lines._morph(lines._morph(thin, cv2.MORPH_CLOSE, 3, 1), cv2.MORPH_OPEN, kernel, 1)
    return lines.Direction(result, opened, thin, text, dpi, kernel, shift)
