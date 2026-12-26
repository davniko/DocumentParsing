"""Isolate a spurious cargo-header alarm caused by a PDF wall at a contrast flank.

The original detector can report a stroke *beside* a saturated wall. Test that
mechanism by removing just the wall in memory, then separately removing an
exactly located printed line to inspect what is behind its glyphs. Both
interventions must restore every source pixel. No pixel or target changes.

Only a caller holding the authenticated observation can use a verified result
to retire that one structural objection. Nothing here proves table roles,
column positions, unused slots, or approval. Run in one PDFium worker process.
"""

from __future__ import annotations

import sys
from itertools import pairwise

import cv2
import numpy as np
import pypdfium2 as pdf
from pypdfium2 import raw

from scripts.r38_supervision import controls, frames, pixels, pixels_lines, pixels_support
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import masks, rule_audit, typography, verified_fill, verified_rules
from . import stationery_pdf as paint

# Minimum measurable stroke and extension used by pixels._internal_rules.
_TICK = 8


def modules():
    return [
        sys.modules[__name__],
        controls,
        frames,
        pixels,
        pixels_lines,
        pixels_support,
        masks,
        rule_audit,
        paint,
        typography,
        *verified_fill.modules(),
    ]


def _alarms(image, spans, mask, dpi, xs, j):
    scan = pixels.Direction.from_lab(cv2.cvtColor(image, cv2.COLOR_BGR2LAB), mask, dpi, True)
    _, top, _, bottom = map(round, spans[j])
    return (
        pixels._internal_rules(spans, scan),
        scan.shift,
        bool(scan.opened[xs, top:bottom].any()),
    )


def _path(page, oid):
    obj = raw.FPDFPage_GetObject(page, oid[0])
    check(bool(obj), "Missing wall on original page")
    for sub in oid[1:]:
        check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_FORM, "Changed PDF form")
        obj = raw.FPDFFormObj_GetObject(obj, sub)
        check(bool(obj), "Missing wall in PDF form")
    check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_PATH, "Changed wall object")
    return obj


def _wall(paths, spans, j, xs, shift):
    """Only one declared vertical inside ANY label, exactly at the alarm's flank."""
    hits = [
        (i, start, end, x, obj)
        for i, (left, t, right, b) in enumerate(spans)
        for start, end, x, obj in paths
        if left <= x < right and min(end, b) - max(start, t) >= _TICK
    ]
    if len(hits) != 1:
        return None
    i, start, end, x, obj = hits[0]
    left, t, right, b = spans[j]
    if (
        i != j
        or obj["clipped"]
        or obj["dashed"]
        or not obj["rgba"]
        or obj["rgba"][3] != 255
        or min(end, b) - max(start, t) < rule_audit._OVERLAP * (b - t)
    ):
        return None
    offset = -shift if x < xs[0] else shift
    if not (xs[0] + offset <= x < xs[-1] + offset + 1 and min(x - left, right - x) < shift):
        return None
    return obj["object_id"], offset


def _footprint(original, off, xs, offset, t, b):
    """A contiguous strip only, no other use of this PDF object in the render."""
    diff = paint.difference(original, off)
    box = paint.bounds(diff)
    if not box:
        return None
    x, y, u, v = box
    if (
        x != xs[0] + offset
        or u != xs[-1] + offset + 1
        or not (u < xs[0] or x > xs[-1] + 1)
        or min(v, b) - max(y, t) < rule_audit._OVERLAP * (b - t)
        or not paint.crop(diff, box).all()
    ):
        return None
    return box


def _support(without_text, xs, wall, t, b):
    """With every non-white color counted, exclude long, short and dashed strokes."""
    _, start, _, stop = wall
    peak = 0
    for x in xs:
        # As in Direction.scan pool one pixel on either side. Use the actual
        # painted wall span for the 25% minimum dash support. Also inspect the
        # entire original alarm interval and tail for even one contiguous tick.
        ink = np.any(without_text[:, x - 1 : x + 2] != 255, axis=(1, 2))
        count = int(ink[start:stop].sum())
        if 4 * count >= stop - start:
            return None
        piece = ink[min(start, t) : max(stop, b + _TICK)]
        # Demand a full tick of blank paper beyond the detector tail, too.
        if (
            np.lib.stride_tricks.sliding_window_view(piece, _TICK).all(axis=1).any()
            or b + 2 * _TICK > len(ink)
            or ink[b + _TICK : b + 2 * _TICK].any()
        ):
            return None
        peak = max(peak, count)
    return peak


def _characters(docpage, vector, page, spans, j, xs, ids, wall, image):
    """The wall may touch the OCR fringe, never the printed text."""
    x, _, u, _ = wall
    lines = page["ocr_lines"]
    touch = [
        i
        for i in ids
        if lines[i]["box_raw"][0] < max(xs[-1] + 1, u) and lines[i]["box_raw"][2] > min(xs[0], x)
    ]
    if len(touch) != 1:
        return None
    i = touch[0]
    match = paint._characters(docpage, vector, lines, [i])
    if i not in match:
        return None
    runs, objects, cells = match[i]
    off = paint._suppress(docpage, objects, page["effective_dpi"], image)
    mask = paint.difference(image, off)
    delta = paint.bounds(mask)
    if (
        not delta
        or not paint.inside(delta, paint.hull([lines[i]["box_raw"], *cells.values()]))
        or any(not paint.crop(mask, cell).any() for cell in cells.values())
        or not mask[:, xs].any(axis=0).all()
        or not (delta[2] <= x if xs[-1] < x else delta[0] >= u)
    ):
        return None
    _, t, _, b = map(round, spans[j])
    peak = _support(off, xs, wall, t, b)
    if peak is None:
        return None
    return dict(
        native_idx=i,
        object_indices=[r["object_index"] for r in runs],
        changed_box_px=list(delta),
        residual_peak_px=peak,
        residual_span_px=wall[3] - wall[1],
    )


def _inspect(selected, page, image, vector, p, hdr, alarms):
    w, h = page["deskew_wh"]
    dpi = page["effective_dpi"]
    lines, _ = pixels._validate(
        page, [dict(r, borders=r["vlm_borders"]) for r in p["regions"]], w, h
    )
    groups = hdr["table_column_headers"]
    spans = [paint.hull([lines[i] for i in g]) for g in groups]
    if any(a[2] >= b[0] for a, b in pairwise(spans)):
        return None, "overlapping_groups"
    j = alarms[0]["k"]
    xs = [a["x_px"] for a in alarms]
    if any(a["k"] != j for a in alarms) or xs != list(range(xs[0], xs[-1] + 1)):
        return None, "multiple_alarm_bands"
    mask, _ = pixels._text_mask(page, lines, w, h)
    calibration = w / 8.27
    original, shift, opened = _alarms(image, spans, mask, calibration, xs, j)
    check(
        original == alarms and opened and p["pixel_audit"]["calibration_dpi"] == calibration,
        "Changed original cargo alarm",
    )
    paths = pixels_support.Corroboration(page, vector, None).rules[0]
    candidate = _wall(paths, spans, j, xs, shift)
    if not candidate:
        return None, "no_isolated_flanking_wall"
    oid, offset = candidate
    _, t, _, b = map(round, spans[j])
    doc = pdf.PdfDocument(read_checked(selected["source_path"], selected["sha256"]))
    try:
        doc.init_forms()
        docpage = doc[selected["page_index"]]
        try:
            if not np.array_equal(image, paint._bitmap(docpage, dpi)):
                return None, "original_render_differs"
            off = paint._suppress(docpage, [_path(docpage, oid)], dpi, image)
            wall = _footprint(image, off, xs, offset, t, b)
            if wall is None:
                return None, "ambiguous_paint_change"
            remaining, _, opened = _alarms(off, spans, mask, calibration, xs, j)
            if remaining or opened:
                return None, "alarm_persists"
            glyphs = _characters(docpage, vector, page, spans, j, xs, groups[j], wall, image)
            if not glyphs:
                return None, "unresolved_text_or_residual_stroke"
            return dict(
                wall_object_id=list(oid),
                wall_box_px=list(wall),
                offset_px=offset,
                region_id=hdr["id"],
                original_alarms=alarms,
                without_wall=remaining,
                glyphs=glyphs,
            ), None
        finally:
            docpage.close()
    finally:
        doc.close()


def analyze(m, p, page, *, originals):
    """Return conditional physical evidence for an otherwise resolved cargo header."""
    if p["reader_errors"] or not (alarms := p["pixel_audit"]["internal_header_rules"].get("cargo")):
        return None
    verified_rules._bind(m, p, page)
    key = address(m)
    row = dict(
        sha256=key[0],
        page_index=key[1],
        proposal_sha256=p["proposal_sha256"],
        primitive_sha256=p["primitive_sha256"],
        training_approved=False,
        reuse_approved=False,
    )
    headers = [r for r in p["regions"] if r["semantic_role"] == "cargo_header"]
    if (
        p["cargo_columns"] is not None
        or len(headers) != 1
        or sum(r["semantic_role"] == "cargo_canvas" for r in p["regions"]) > 1
        or headers[0]["table_columns_resolved"] is not True
        or not 1 <= len(headers[0]["table_column_headers"]) <= masks.TRACK_COUNT
        or any(
            not set(g) <= set(headers[0]["static_line_ids"])
            for g in headers[0]["table_column_headers"]
        )
    ):
        return dict(row, verified=False, reasons=["unresolved_table"], proof=None)
    if (
        page["raster_only"]
        or page["deskew_applied"]
        or page["clockwise_degrees"]
        or not page["effective_dpi"]
    ):
        return dict(row, verified=False, reasons=["unsupported_frame"], proof=None)
    vector = originals.vec.get(key)
    selected = originals.corpus.db.selected[key]
    check(
        address(selected) == address(vector) == key
        and selected["artwork"] == "primary"
        and selected["training_approved"] is selected["raster_only"] is False
        and all(
            selected[k] == page[k]
            for k in ("use", "split", "role", "page_sha256", "raster_sha256", "clockwise_degrees")
        )
        and controls._raw_hash(page) == p["native_ref"]["record_sha256"]
        and page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and all(line["box_raw"] == line["box_deskewed"] for line in page["ocr_lines"])
        and sha(encode(vector)) == p["primitive_sha256"],
        "Detached original source for cargo inspection",
    )
    if vector["source_kind"] != "pdf" or not vector["fonts"]:
        return dict(row, verified=False, reasons=["missing_native_paint"], proof=None)
    image = frames.image(selected)
    verified_fill._bind(m, p, page, image, vector)
    proof, reason = _inspect(selected, page, image, vector, p, headers[0], alarms)
    return dict(row, verified=proof is not None, reasons=[reason] if reason else [], proof=proof)
