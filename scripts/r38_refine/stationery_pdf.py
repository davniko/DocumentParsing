"""Private PDF interventions for the stationery audit.

Use an independent in-memory copy, opening only the named physical page.
Suppress one aligned line at a time. Baseline and restored BGR pixels must
match the original selection exactly. No edited PDF or image is saved.
"""

from __future__ import annotations

import ctypes as ct
import math
from collections import defaultdict
from dataclasses import dataclass

import cv2
import numpy as np
import pypdfium2 as pdf
from pypdfium2 import raw

from scripts.r38_refine import typography
from scripts.r38_supervision import frames, store, vectors_native
from scripts.r38_supervision.store import address, check


def hull(boxes):
    return tuple(
        op(axis) for op, axis in zip((min, min, max, max), zip(*boxes, strict=True), strict=True)
    )


def inside(box, outer):
    x, y, u, v = box
    a, b, c, d = outer
    return a <= x < u <= c and b <= y < v <= d


def crop(array, box):
    x, y, u, v = box
    return array[y:v, x:u]


def difference(image, other):
    # Test every channel, including single-code-point chromatic differences.
    diff = cv2.absdiff(image, other)
    return cv2.bitwise_not(cv2.inRange(diff, (0, 0, 0), (0, 0, 0)))


def bounds(mask):
    x, y, w, h = cv2.boundingRect(mask)
    return (x, y, x + w, y + h) if w and h else None


@dataclass
class Print:
    proof: dict
    box: tuple
    image: np.ndarray
    without: np.ndarray
    digits: tuple | None

    def patch(self, box, *, off=False):
        check(inside(box, self.box), "Requested patch outside measured print")
        x, y, _, _ = self.box
        a, b, c, d = box
        return crop(self.without if off else self.image, (a - x, b - y, c - x, d - y))


def _bitmap(page, dpi):
    bitmap = page.render(
        scale=dpi / 72,
        rotation=0,
        may_draw_forms=True,
        fill_color=(255, 255, 255, 255),
        draw_annots=True,
        limit_image_cache=True,
    )
    try:
        return bitmap.to_numpy()[:, :, :3].copy()
    finally:
        bitmap.close()


def _object(page, path):
    obj = raw.FPDFPage_GetObject(page, path[0])
    check(bool(obj), "Missing PDF display object")
    for pos in path[1:]:
        check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_FORM, "Invalid PDF form path")
        obj = raw.FPDFFormObj_GetObject(obj, pos)
        check(bool(obj), "Missing nested PDF object")
    check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_TEXT, "Expected PDF text")
    return obj


def _ptr(o):
    return ct.cast(o, ct.c_void_p).value


def _char_box(t, j, m, loose):
    left, b, r, u = t.get_charbox(j, loose=loose)
    x, y = vectors_native.point(m, left, b)
    a, c = vectors_native.point(m, r, u)
    # PDF display rotation is orthogonal. Round outwards to intersected
    # whole pixels. No search radius or estimated glyph advance.
    return math.floor(min(x, a)), math.floor(min(y, c)), math.ceil(max(x, a)), math.ceil(max(y, c))


def _characters(page, v, lines, requests):
    """Match both the source text objects and the indexed painted characters."""
    groups, blocked, _ = typography._candidates(lines, v)
    candidates = {}
    wanted = defaultdict(list)
    for i in requests:
        if i in blocked:
            continue
        status, direction, runs = typography._align(v, groups[i], lines[i], np.eye(2, 3))
        if (status, direction) != ("exact_sequence", "horizontal"):
            continue
        objects = [_object(page, v["objects"][r["object_index"]]["object_id"]) for r in runs]
        candidates[i] = runs, objects
        for o in objects:
            wanted[_ptr(o)]
    result = {}
    textpage = page.get_textpage()
    try:
        for j in range(textpage.count_chars()):
            ptr = _ptr(raw.FPDFText_GetTextObject(textpage, j))
            if ptr in wanted:
                ch = chr(raw.FPDFText_GetUnicode(textpage, j))
                if not ch.isspace():
                    wanted[ptr].append((ch, j))
        for i, (runs, objects) in candidates.items():
            text = lines[i]["text"]
            chars = [pair for obj in objects for pair in wanted[_ptr(obj)]]
            offsets = [k for k, ch in enumerate(text) if not ch.isspace()]
            if "".join(c for c, _ in chars) != "".join(text[k] for k in offsets):
                continue
            matrix = v["frame"]["pdf_to_raster"]
            cells = {
                k: hull([_char_box(textpage, j, matrix, loose) for loose in (False, True)])
                for k, (_, j) in zip(offsets, chars, strict=True)
            }
            result[i] = runs, objects, cells
    finally:
        textpage.close()
    return result


def _suppress(page, objects, dpi, original):
    try:
        for obj in objects:
            check(raw.FPDFPageObj_SetIsActive(obj, False), "Cannot disable text object")
        off = _bitmap(page, dpi)
    finally:
        for obj in objects:
            check(raw.FPDFPageObj_SetIsActive(obj, True), "Cannot restore text object")
    check(np.array_equal(original, _bitmap(page, dpi)), "PDF intervention not reversible")
    return off


def observe(selected, page_data, v, requests, windows):
    """Return exact visual witnesses or explicit per-line abstentions."""
    check(
        address(selected)
        == address(v)
        == (page_data["source_sha256"], page_data["source_page_index"])
        and selected["raster_sha256"] == page_data["raster_sha256"] == v["raster_sha256"]
        and selected["use"] == page_data["use"] == v["use"] == "bill"
        and selected["training_approved"]
        is page_data["training_approved"]
        is v["training_approved"]
        is False
        and selected["split"] == v["split"] == page_data["split"] in ("train", "expansion")
        and v["source_kind"] == "pdf"
        and selected["artwork"] == "primary"
        and not selected["raster_only"],
        "Detached original intervention",
    )
    result = {}
    reasons = dict.fromkeys(requests, "no_exact_pdf_chars")
    dpi = page_data["effective_dpi"]
    if not dpi or selected["clockwise_degrees"] != 0:
        return result, dict.fromkeys(requests, "unsupported_frame")
    lines = page_data["ocr_lines"]
    original = frames.image(selected)
    canvas = 0, 0, original.shape[1], original.shape[0]
    doc = pdf.PdfDocument(store.read_checked(selected["source_path"], selected["sha256"]))
    try:
        doc.init_forms()
        page = doc[selected["page_index"]]
        try:
            if not np.array_equal(original, _bitmap(page, dpi)):
                return result, dict.fromkeys(requests, "render_mismatch")
            for i, (runs, objects, cells) in _characters(page, v, lines, requests).items():
                envelope = hull([lines[i]["box_raw"], *cells.values()])
                if not inside(envelope, canvas):
                    reasons[i] = "outside_canvas"
                    continue
                off = _suppress(page, objects, dpi, original)
                mask = difference(original, off)
                delta = bounds(mask)
                if not delta or not inside(delta, envelope):
                    reasons[i] = "empty_or_uncontained_change"
                    continue
                if any(not cv2.countNonZero(crop(mask, b)) for b in cells.values()):
                    reasons[i] = "missing_character_ink"
                    continue
                span = requests[i]
                digits = None
                if span:
                    a, b = span
                    digits = hull([cells[k] for k in range(a, b)])
                proof = dict(
                    native_idx=i,
                    object_indices=[r["object_index"] for r in runs],
                    changed_box_px=delta,
                    changed_pixels=cv2.countNonZero(mask),
                )
                # Check intervention containment against the unexpanded original
                # line first. A wider peer crop is for comparing background only.
                if i in windows:
                    check(inside(windows[i], canvas), "Peer measurement outside canvas")
                    envelope = hull([envelope, windows[i]])
                result[i] = Print(
                    proof,
                    envelope,
                    crop(original, envelope).copy(),
                    crop(off, envelope).copy(),
                    digits,
                )
                del reasons[i]
        finally:
            page.close()
    finally:
        doc.close()
    return result, reasons
