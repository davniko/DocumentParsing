"""ML-only A1 font evidence. No transcription, styling or role permission.

A digital overlay may have a strict majority of the PDF text but not of all
observed print. Challenge an active value only with nonuniform native lines
that demonstrably depend on raster objects and do not change when all digital
text is suppressed. This veto cannot replace the original value or infer any
raster typeface. The original observation and target stay immutable.

A wide PDF text object may span several native detections. Locate its individual
characters using their real PDFium boxes, never interpolated advances. Require
whole-line equality, unique glyph attribution and ink removed by a reversible
intervention. Recount independently, without carrying forward any font votes.
Count unmatched characters from BOTH inventories against a majority. Subtract
only evidenced duplicates when joining their denominators.

The caller supplies authenticated ML parents and uses the serial PDFium lane.
All measurements refer to raw native raster coordinates before deskew.
"""

from __future__ import annotations

import math
import sys
from collections import defaultdict

import cv2
import numpy as np
import pypdfium2 as pdf
from pypdfium2 import raw

from scripts.r38_supervision import fonts, frames, projection, vectors_native
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import allocation_captions, font_family, stationery_pdf, typography


def modules():
    return [
        sys.modules[__name__],
        fonts,
        frames,
        projection,
        vectors_native,
        font_family,
        stationery_pdf,
        typography,
        *allocation_captions.modules(),
    ]


def _text(s):
    return "".join(s.split())


def _native(lines):
    return sum(len(_text(line["text"])) for line in lines)


def needs_assets(p, m, o, row, data, proof, review, page):
    """Run physical checks only if they could change this page's supervision."""
    if proof is not None and "localized_objections" in proof["cells"]:
        return False
    f = o["font"]
    original = data["page"]["values"]["base_font_family"]
    if (
        f["reason"] not in ("verified_visible_majority", "insufficient_visible_majority")
        or p["raster_only"]
        or p["clockwise_degrees"]
        or not page["effective_dpi"]
        or m["typography"]["pdf_source"] != "pdf"
    ):
        return False
    c = f["counts"]
    if original is not None:
        # A negative finding can remove an active value, including on an
        # otherwise restricted grant. It cannot provide any new permission.
        check(
            original == f["base_font_family"] == f["visible_majority"]
            and data["page"]["mask"]["base_font_family"] is f["family_mask"] is True,
            "Detached prior page font",
        )
        margin = 2 * c["visible_chars"][original] - c["in_frame_chars"]
        check(margin > 0, "Invalid prior font majority")
        return (
            sum(
                sum(part["nonspace_chars"] for part in t["pieces"])
                for t in m["typography"]["lines"]
                if t["pdf_status"] == "no_candidates"
            )
            >= margin
        )
    winner = f["mapped_majority"]
    if (
        (proof is not None and ("maritime" in proof or "page_objections" in proof["cells"]))
        or f["reason"] != "insufficient_visible_majority"
        or winner not in font_family.FAMILIES
        or f["reader_conflict"]
        or p["reader_font_family"] not in (None, winner)
        or f["capture_tension"]
        or data["page"]["mask"]["base_font_family"]
        or f["base_font_family"] is not None
        or f["family_mask"]
    ):
        return False
    native = _native(page["ocr_lines"])
    return 2 * min(c["mapped_chars"][winner], native) > max(native, c["in_frame_chars"])


def _bind(p, m, o, row, data, proof, review, page, vector, selected):
    allocation_captions._issued(p, m, o, row, data, proof, page, review)
    f = o["font"]
    check(
        address(selected) == address(vector) == address(row) == address(f)
        and vector["source_kind"] == "pdf"
        and selected["artwork"] == "primary"
        and selected["owner"] == p["split_binding"]["owner"]
        and all(
            selected[k] == vector[k] == page[k] == p[k]
            for k in (
                "training_approved",
                "raster_only",
                "split",
                "role",
                "use",
                "clockwise_degrees",
                "raster_sha256",
                "page_sha256",
            )
        )
        and p["primitive_sha256"] == f["primitive_sha256"] == sha(encode(vector))
        and f["proposal_sha256"] == row["proposal_sha256"]
        and f["raster_sha256"] == row["raster_sha256"]
        and f["reader_font_family"] == p["reader_font_family"]
        and not f["reader_conflict"]
        and p["reader_font_family"] in (None, f["mapped_majority"])
        and p["effective_dpi"] == page["effective_dpi"]
        and f["training_approved"] is False
        and f["fonts_receipt"] == font_family.FONTS
        and f["addendum_sha256"] == font_family.ADDENDUM_PIN
        and math.isfinite(page["effective_dpi"])
        and page["effective_dpi"] > 0,
        "Detached font intervention",
    )
    receipt = fonts.evidence(vector)
    check(
        receipt["projection"] == p["font_audit"]
        and all(f[k] == v for k, v in font_family.votes(receipt, m["typography"]).items())
        and f["visible_majority"] == data["page"]["values"]["base_font_family"],
        "Changed typography inventory",
    )
    nonblank = {
        i: len(_text(t["text"])) for i, t in enumerate(page["ocr_lines"]) if t["text"].strip()
    }
    printed = {
        line["native_idx"]: sum(piece["nonspace_chars"] for piece in line["pieces"])
        for line in m["typography"]["lines"]
    }
    check(printed == nonblank, "Changed native font denominator")


def _supports(obj, vector, family):
    if typography._exclusion(obj):
        return False
    desc = vector["fonts"][obj["font_index"]]
    if not desc or font_family.classify(desc["base"])[1] != family:
        return False
    # The substitute name cannot nominate a family. A different or unknown
    # substitute is a veto, even if the declared name alone would be mappable.
    if desc["embedded"] != 1:
        substitute = {
            "Helvetica": "Chrom Sans OTF",
            "Times-Roman": "Chrom Serif OTF",
            "Courier": "Chrom Fixed OTF",
        }
        if desc["embedded"] != 0 or desc["family"] != substitute[family]:
            return False
    elif font_family.classify(desc["family"])[1] not in (None, family):
        return False
    a, b, c, d, _, _ = vectors_native.compose(vector["frame"]["pdf_to_raster"], obj["ctm"])
    xs, ys = zip(*obj["quad_raster"], strict=True)
    return (
        a > 0
        and b == c == 0
        and d < 0
        and obj["font_size"] > 0
        and 0 <= min(xs) < max(xs) <= vector["width_raw"]
        and 0 <= min(ys) < max(ys) <= vector["height_raw"]
    )


def _glyphs(source, vector, refs, family):
    pointers = {stationery_pdf._ptr(ptr): i for i, ptr in refs.items()}
    if len(pointers) != len(refs):
        return [], set()
    eligible = {i for i in refs if _supports(vector["objects"][i], vector, family)}
    if not eligible:
        return [], set()
    matrix = vector["frame"]["pdf_to_raster"]
    chars = defaultdict(list)
    glyphs = []
    t = source.get_textpage()
    try:
        for j in range(t.count_chars()):
            i = pointers.get(stationery_pdf._ptr(raw.FPDFText_GetTextObject(t, j)))
            if i is None:
                continue
            ch = chr(raw.FPDFText_GetUnicode(t, j))
            if ch.isspace():
                continue
            if (
                raw.FPDFText_IsGenerated(t, j) != 0
                or raw.FPDFText_HasUnicodeMapError(t, j) != 0
                or ch in ("\x00", "\ufffd")
            ):
                eligible.discard(i)
            chars[i].append(ch)
            glyphs.append((i, j, ch, stationery_pdf._char_box(t, j, matrix, False)))
    finally:
        t.close()
    # The object and character inventories must agree exactly before any
    # fragment of an object can be credited. Keep competing glyphs as vetoes.
    ok = {i for i in eligible if _text(vector["objects"][i]["text"]) == "".join(chars[i])}
    return glyphs, ok


def _lines(native, glyphs, ok, prior):
    if not ok:
        return {}
    old = set(prior.values())
    boxes = np.asarray([line["box_raw"] for line in native])
    polygons = [np.asarray(line["polygon_raw"], np.float32) for line in native]
    left, top, right, bottom = boxes.T
    tied = set()
    assigned = defaultdict(list)
    for obj, j, ch, rect in glyphs:
        x, y, u, v = rect
        cx, cy = (x + u) / 2, (y + v) / 2
        possible = np.flatnonzero((left <= cx) & (cx <= right) & (top <= cy) & (cy <= bottom))
        hits = [int(i) for i in possible if cv2.pointPolygonTest(polygons[i], (cx, cy), False) >= 0]
        if len(hits) != 1 or obj not in ok:
            tied.update(hits)
            continue
        idx = hits[0]
        if prior.get(obj, idx) != idx or (idx in old and obj not in prior):
            tied.add(idx)
            continue
        assigned[idx].append((cx, j, obj, ch, rect))
    out = {}
    for i, chars in assigned.items():
        if i in tied or len({c[0] for c in chars}) != len(chars):
            continue
        chars.sort()
        if "".join(c[3] for c in chars) == _text(native[i]["text"]):
            out[i] = chars
    return out


def _measure(source, vector, page, sel, typed, f, refs):
    family = f["mapped_majority"]
    glyphs, ok = _glyphs(source, vector, refs, family)
    prior = {r["object_index"]: t["native_idx"] for t in typed["lines"] for r in t["runs"]}
    old = set(prior.values())
    native = page["ocr_lines"]
    matched = _lines(native, glyphs, ok, prior)
    c = f["counts"]
    total = c["in_frame_chars"]
    observed = _native(native)
    bound = total + observed - c["matched_chars"]
    candidate = sum(map(len, matched.values()))
    if 2 * candidate <= bound - sum(len(g) for i, g in matched.items() if i not in old):
        return None
    image = frames.image(sel)
    dpi = page["effective_dpi"]
    if not np.array_equal(image, stationery_pdf._bitmap(source, dpi)):
        return None
    canvas = 0, 0, image.shape[1], image.shape[0]
    ids = sorted({c[2] for chars in matched.values() for c in chars})
    off = stationery_pdf._suppress(source, [refs[i] for i in ids], dpi, image)
    delta = stationery_pdf.difference(image, off)
    records = []
    n = new = 0
    for i, chars in sorted(matched.items()):
        if not all(
            stationery_pdf.inside(box, canvas) and cv2.countNonZero(stationery_pdf.crop(delta, box))
            for *_, box in chars
        ):
            continue
        n += len(chars)
        if i not in old:
            new += len(chars)
        records.append(
            dict(
                native_idx=i,
                glyph_indices=[z[1] for z in chars],
                object_indices=sorted({z[2] for z in chars}),
                additional=i not in old,
            )
        )
    denominator = bound - new
    check(
        denominator >= max(total, observed) and n <= min(observed, c["mapped_chars"][family]),
        "Duplicate font evidence",
    )
    if not new or 2 * n <= denominator:
        return None
    return dict(
        value=family,
        source="pdf_glyph_ink",
        reason="exact_native_glyph_majority",
        evidence=dict(
            original_value=None,
            prior_font_sha256=sha(encode(f)),
            in_frame_chars=total,
            native_chars=observed,
            prior_matched_chars=c["matched_chars"],
            additional_matched_chars=new,
            denominator=denominator,
            visible_chars=n,
            disabled_objects=ids,
            delta_sha256=sha(memoryview(delta)),
            changed_pixels=cv2.countNonZero(delta),
            lines=records,
        ),
    )


def _image(source, path):
    obj = raw.FPDFPage_GetObject(source, path[0])
    check(bool(obj), "Missing PDF image object")
    for pos in path[1:]:
        check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_FORM, "Invalid image form path")
        obj = raw.FPDFFormObj_GetObject(obj, pos)
        check(bool(obj), "Missing nested image object")
    check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_IMAGE, "Expected PDF raster object")
    return obj


def _varies(a):
    return not (a == a[0, 0]).all()


def _possible(vector, page, typed, f, rasters):
    """Can even the full projected image envelopes overturn this majority?"""
    if not rasters:
        return False
    rects = []
    for j in rasters:
        xs, ys = zip(*vector["objects"][j]["quad_raster"], strict=True)
        rects.append(
            (math.floor(min(xs)), math.floor(min(ys)), math.ceil(max(xs)), math.ceil(max(ys)))
        )
    c = f["counts"]
    margin = 2 * c["visible_chars"][f["base_font_family"]] - c["in_frame_chars"]
    for t in typed["lines"]:
        if t["pdf_status"] != "no_candidates":
            continue
        line = page["ocr_lines"][t["native_idx"]]
        x, y, u, v = line["box_raw"]
        if any(
            x < right and left < u and y < bottom and top < v for left, top, right, bottom in rects
        ):
            margin -= len(_text(line["text"]))
            if margin <= 0:
                return True
    return False


def _withdraw(source, vector, page, sel, typed, f, refs, rasters):
    original = f["base_font_family"]
    c = f["counts"]
    visible = c["visible_chars"][original]
    total = c["in_frame_chars"]
    baseline = frames.image(sel)
    dpi = page["effective_dpi"]
    if not np.array_equal(baseline, stationery_pdf._bitmap(source, dpi)):
        return None
    # The binary difference would conflate a patterned background with a
    # constant patch if every pixel changed. Compare the full BGR difference.
    images = [_image(source, vector["objects"][j]["object_id"]) for j in rasters]
    raster_delta = cv2.absdiff(baseline, stationery_pdf._suppress(source, images, dpi, baseline))
    candidates = []
    native = page["ocr_lines"]
    canvas = 0, 0, baseline.shape[1], baseline.shape[0]
    for t in typed["lines"]:
        if t["pdf_status"] != "no_candidates":
            continue
        i = t["native_idx"]
        box = native[i]["box_raw"]
        if (
            stationery_pdf.inside(box, canvas)
            and _varies(stationery_pdf.crop(baseline, box))
            and _varies(stationery_pdf.crop(raster_delta, box))
        ):
            candidates.append(dict(native_idx=i, nonspace_chars=len(_text(native[i]["text"]))))
    if total + sum(t["nonspace_chars"] for t in candidates) < 2 * visible:
        return None
    raster_hash = sha(memoryview(raster_delta))
    del raster_delta
    text_delta = stationery_pdf.difference(
        baseline, stationery_pdf._suppress(source, list(refs.values()), dpi, baseline)
    )
    lines = [
        t
        for t in candidates
        if not cv2.countNonZero(stationery_pdf.crop(text_delta, native[t["native_idx"]]["box_raw"]))
    ]
    n = sum(t["nonspace_chars"] for t in lines)
    if total + n < 2 * visible:
        return None
    return dict(
        value=None,
        source="pdf_raster_ink",
        reason="insufficient_majority_with_raster_print",
        evidence=dict(
            original_value=original,
            prior_font_sha256=sha(encode(f)),
            in_frame_chars=total,
            native_chars=_native(native),
            raster_chars=n,
            visible_chars=visible,
            denominator=total + n,
            lines=lines,
            raster_objects=rasters,
            text_objects=list(refs),
            raster_delta_sha256=raster_hash,
            text_delta_sha256=sha(memoryview(text_delta)),
        ),
    )


def _read(source, vector, page, sel, typed, f, rasters):
    refs = {
        i: stationery_pdf._object(source, obj["object_id"])
        for i, obj in enumerate(vector["objects"])
        if obj["kind"] == "text" and obj["active"] and obj["render_mode"] not in (3, 7)
    }
    if f["base_font_family"] is not None:
        return _withdraw(source, vector, page, sel, typed, f, refs, rasters)
    return _measure(source, vector, page, sel, typed, f, refs)


def analyze(p, m, o, row, data, proof, review, page, *, vector, selected):
    """Return one witness (addition or withdrawal), or None for no change."""
    if not needs_assets(p, m, o, row, data, proof, review, page):
        return None
    _bind(p, m, o, row, data, proof, review, page, vector, selected)
    rasters = [
        i for i, obj in enumerate(vector["objects"]) if obj["kind"] == "image" and obj["active"]
    ]
    if o["font"]["base_font_family"] is not None and not _possible(
        vector, page, m["typography"], o["font"], rasters
    ):
        return None
    doc = pdf.PdfDocument(read_checked(selected["source_path"], selected["sha256"]))
    try:
        doc.init_forms()
        source = doc[selected["page_index"]]
        try:
            return _read(source, vector, page, selected, m["typography"], o["font"], rasters)
        finally:
            source.close()
    finally:
        doc.close()
