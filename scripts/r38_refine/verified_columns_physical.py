"""Reprobe exact column gaps independently of OCR text masks and detected cells.

An open finding is local to the same finite span as the original measurement.
It says nothing about an outside border, writable area, faint unresolved page
elements elsewhere, or what the form looked like before capture.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from scripts.r38_supervision.pixels_support import Corroboration
from scripts.r38_supervision.store import check, encode, sha

from . import rule_audit, verified_rules

# pixels_support and rule_audit only measure strokes >= 8 pixels long.
_MIN_LENGTH = 8


def _paper(roi):
    """Bound even disconnected support, counting every nonwhite BGR pixel.

    Pool one pixel to either side as in pixels_lines.Direction.scan. At *every*
    possible x demand less than the 25% minimum dash support and a first-to-last
    marked extent shorter than the minimum measurable stroke. Thus two sparse
    marks far apart can already withhold a negative. No OCR/text suppression.
    """
    marked = cv2.bitwise_not(cv2.inRange(roi, (255, 255, 255), (255, 255, 255)))
    support = cv2.dilate(marked, np.ones((1, 3), np.uint8))
    counts = np.count_nonzero(support, axis=0)
    peak = int(counts.max())
    extent = 0
    if peak:
        spread = len(roi) - support.argmax(axis=0) - support[::-1].argmax(axis=0)
        extent = int(spread[counts > 0].max())
    return dict(
        nonwhite_peak_px=peak,
        nonwhite_extent_px=extent,
        clear=4 * peak < len(roi) and extent < _MIN_LENGTH,
    )


class Inspection:
    def __init__(self, row, p, page, image, vector):
        check(
            isinstance(image, np.ndarray)
            and image.dtype == np.uint8
            and image.shape == (*reversed(page["deskew_wh"]), 3)
            and sha(memoryview(np.ascontiguousarray(image))) == row["rules"]["deskewed_bgr_sha256"]
            and vector["training_approved"] is False
            and vector["owner"] == p["split_binding"]["owner"]
            and sha(encode(vector)) == p["primitive_sha256"],
            "Detached column raster or vector",
        )
        self.image = image
        self.gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        index = Corroboration(page, vector, None)
        self.paths = index.rules[0]
        self.rules = rule_audit._declarations(index)[0]

    def contrast(self, box):
        """A uniform rectangle cannot establish visible header print."""
        x, y, u, v = box
        h, w = self.gray.shape
        check(0 <= x < u <= w and 0 <= y < v <= h, "Invalid header sample box")
        low, high, *_ = cv2.minMaxLoc(
            self.gray[math.floor(y) : math.ceil(v), math.floor(x) : math.ceil(u)]
        )
        return int(high - low)

    def internal(self, spans):
        """Refuse a grouped label straddling a declared, dark vertical band."""
        conflicts = []
        for k, (left, top, right, bottom) in enumerate(spans):
            for a, b, x, obj in self.paths:
                if not left < x < right or min(b, bottom) - max(a, top) < rule_audit._OVERLAP * (
                    bottom - top
                ):
                    continue
                band = rule_audit._profile(self.gray, 0, x, [top, bottom])
                if band["status"] in {"dark_band", "multiple_bands"}:
                    conflicts.append(dict(k=k, object_id=obj["object_id"], x_px=x, band=band))
        return conflicts

    def _open(self, d):
        a, b = d["search_px"]
        lo, hi = d["span_px"]
        x, u = math.floor(a), math.ceil(b)
        if not (
            0 <= x < u <= self.image.shape[1]
            and 0 <= lo < hi <= len(self.image)
            and hi - lo >= _MIN_LENGTH
        ):
            return dict(status="insufficient_frame", weight=None)
        probe = _paper(self.image[lo:hi, x:u])
        paths = [
            obj["object_id"]
            for start, end, center, obj in self.paths
            if x <= center <= u and min(hi, end) - max(lo, start) >= _MIN_LENGTH
        ]
        safe = probe["clear"] and d["peak_continuity"] == 0 and not paths
        return dict(
            status="open_gap" if safe else "uncertain_gap",
            weight="none" if safe else None,
            sampled_box_px=[x, lo, u, hi],
            possible_paths=paths,
            **probe,
        )

    def segment(self, d, previous):
        """Direct dark-band check on the gap span instead of a nearby rectangle."""
        if d["status"] == "no_supported_rule":
            check(d["weight"] == "none", "Inconsistent open proposal")
            return self._open(d)
        if d["status"] != "observed":
            return dict(status=d["status"], weight=None)
        x = d["measured_px"]
        check(d["search_px"][0] <= round(x, 3) <= d["search_px"][1], "Detached column position")
        band = rule_audit._edge(self.gray, self.rules, 0, x, d["span_px"])
        check(band["span_px"] == d["span_px"], "Detached column support")
        result = verified_rules._positive(band, {}, self.gray.shape[1], x, d)
        # Do not let a local remeasurement overrule a contrary earlier proof.
        if (
            not previous["coordinate_mask"] and previous["reasons"] != ["no_local_vertical_band"]
        ) or (previous["weight_mask"] and result["weight"] != previous["weight"]):
            return dict(status="contrary_segment_evidence", weight=None, band=band)
        return dict(
            status=result["status"],
            weight=result["weight"],
            band=band,
            local=result,
        )
