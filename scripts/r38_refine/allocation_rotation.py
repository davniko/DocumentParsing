"""CCW direction for a paired, active margin sidebar, independent of transcription.

A vertical detector gives an axis only. For each native line, require an
upright-frame PDF advance upwards, glyph ascent leftwards, visible ink and
a uniform background when the actual objects are disabled. The baseline
and restoration must match the source raster byte for byte. Clipping is
permitted because we measure the rendered difference, never the assumed
paint extent. A disagreement on the literal OCR text neither proves nor
disproves direction. No PDF text, ownership or reuse target is issued.

Caller supplies the authenticated original observation and issued labels,
an allocation_support.prepare frame, and the original selected assets.
Use in the existing single-process PDFium lane. All object interventions
are on a private in-memory document. There are no disk writes.
"""

from __future__ import annotations

import math
import sys
from statistics import median

import cv2
import numpy as np
import pypdfium2 as pdf

from scripts.r38_supervision import projection, vectors_native
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import allocation_captions, allocation_support, attribute_targets, stationery_pdf

_CCW = "rotated_ccw_90"
_BAR = "margin_sidebar"
_PLACEMENT = "rotated_sidebar"
_TYPES = ("region_kind", "semantic_role")


def modules():
    return [
        sys.modules[__name__],
        allocation_support,
        stationery_pdf,
        vectors_native,
        projection,
        *allocation_captions.modules(),
    ]


def _paired(r, reading, cap, slot, supplement):
    """Unresolved attribution still permits direction, never height."""
    rid = r["id"]
    other = reading["second"]
    v = slot["values"]
    check(
        reading["region_id"] == cap["region_id"] == rid
        and all(reading["first"][k] == r[k] for k in (*_TYPES, "orientation")),
        "Detached sidebar reading",
    )
    if not (
        r["orientation"] == _CCW
        and r["caption_placement"] == _PLACEMENT
        and other
        and other["instance"] == "primary"
        and other["orientation"] == _CCW
        and all(r[k] == v[k] == other[k] == _BAR for k in _TYPES)
        and all(reading["fields"][k] == "matched_proposal" for k in (*_TYPES, "orientation"))
        and set(reading["reasons"]) <= {"issuer_specific", "ownership:unresolved"}
        and not cap.get("incoming_disputes")
        and cap["orientation_source"] == "vertical_sign_unverified"
        and cap["orientation"] is cap["caption_h_norm"] is None
        and v["caption_placement"] in (None, _PLACEMENT)
        and v["orientation"] is v["caption_h_norm"] is None
        and not slot["mask"]["orientation"]
        and not slot["mask"]["caption_h_norm"]
    ):
        return False
    if supplement is None:
        return True
    check(supplement["id"] == rid, "Detached sidebar attribute review")
    return (
        supplement["caption_placement"] in (None, _PLACEMENT)
        and supplement["basis"] in (None, "fixed", "issuer")
        and set(supplement["line_ids"]) <= set(map(int, r["ownership_confidence_mask"]))
    )


def _plan(p, m, o, row, data, proof, review, page, frame):
    if (
        p["deskew_applied"]
        or p["clockwise_degrees"]
        or p["raster_only"]
        or m["typography"]["pdf_source"] != "pdf"
        or not page["effective_dpi"]
        or not any(r["orientation"] == _CCW for r in p["regions"])
    ):
        return
    allocation_captions._issued(p, m, o, row, data, proof, page, review)
    d, _, _ = attribute_targets.decide(p, o, review)
    if (review and not d) or not m["semantic"]["refs"]["review_sha256"]:
        return
    check(
        p["deskew_M_fwd"] == page["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and p["deskew_wh"] == page["deskew_wh"] == [page["width_raw"], page["height_raw"]]
        and math.isfinite(page["effective_dpi"])
        and page["effective_dpi"] > 0,
        "Expected unaltered raster for sidebar intervention",
    )
    ids = data["region_order"]
    tokens = dict(zip(ids, data["regions"][: len(ids)], strict=True))
    check(tokens.keys() == frame.boxes.keys() and len(tokens) == len(ids), "Detached sidebar slots")
    owners = o["local"]["owners"]
    typ = {r["native_idx"]: r for r in m["typography"]["lines"]}
    focus = {f["region_id"] for f in m["targeted"]["regions"]} if m["targeted"] else set()
    for i, (r, reading, cap) in enumerate(
        zip(p["regions"], m["semantic"]["regions"], owners["captions"], strict=True)
    ):
        rid = r["id"]
        if rid not in frame.eligible or rid not in frame.centers or rid in focus:
            continue
        history = o.get("cell_history")
        if history and "orientation" in history["withheld_fields"].get(rid, ()):
            continue
        slot = tokens[rid]
        if not _paired(r, reading, cap, slot, d["regions"][i] if d else None):
            continue
        lines = sorted(map(int, r["ownership_confidence_mask"]))
        if not lines or set(lines).intersection(p["diagnostics"]["conflicting_native_ids"]):
            continue
        check(
            all(
                typ[j]["id"] == rid
                and typ[j]["orientation"] == _CCW
                and typ[j]["polygon_box_px"] == page["ocr_lines"][j]["box_raw"]
                for j in lines
            ),
            "Detached sidebar lines",
        )
        if all(typ[j]["axis_status"] == "polygon_axis_only" for j in lines):
            yield r, lines, cap, slot["values"]


def needs_assets(p, m, o, row, data, proof, review, page, *, frame):
    candidates = _plan(p, m, o, row, data, proof, review, page, frame)
    return next(candidates, None) is not None


def _objects(v, line):
    """A PDF basis in y-down raster space must actually be a CCW quarter turn."""
    x, y, u, bottom = line["box_raw"]
    if u - x >= bottom - y:
        return []
    polygon = np.asarray(line["polygon_raw"], np.float32)
    matrix = v["frame"]["pdf_to_raster"]
    ids = []
    for j, obj in enumerate(v["objects"]):
        if obj["kind"] != "text" or not obj["active"]:
            continue
        q = obj["quad_raster"]
        cx, cy = (sum(a) / len(q) for a in zip(*q, strict=True))
        if not (
            x <= cx <= u
            and y <= cy <= bottom
            and cv2.pointPolygonTest(polygon, (cx, cy), False) > 0
        ):
            continue
        dx, dy, ux, uy, *_ = vectors_native.compose(matrix, obj["ctm"])
        # Text space +x is advance, +y is ascent. In particular do not
        # accept a clockwise line, a reflection, a skew or a clip operator.
        if not (
            dx == uy == 0
            and dy < 0
            and ux < 0
            and obj["font_size"] > 0
            and obj["render_mode"] == 0
            and obj["text"]
            and obj["text"].strip()
        ):
            return []
        ids.append(j)
    return ids


def _isolated(delta, box, others, without):
    """Test the union. An OCR box may cut a glyph along the short axis."""
    if not delta:
        return False
    x, y, u, v = delta
    a, b, c, d = box
    if not (
        u - x < v - y
        and b <= y < (b + d) / 2 < v <= d
        and a < (x + u) / 2 < c
        and x < (a + c) / 2 < u
    ):
        return False
    for left, t, r, h in others:
        if max(x, left) < min(u, r) and max(y, t) < min(v, h):
            return False
    union = stationery_pdf.hull([delta, box])
    patch = stationery_pdf.crop(without, union)
    return bool((patch == patch[0, 0]).all())


def _evidence(source, page, vector, image, i, objects):
    refs = [stationery_pdf._object(source, vector["objects"][j]["object_id"]) for j in objects]
    without = stationery_pdf._suppress(source, refs, page["effective_dpi"], image)
    changed = stationery_pdf.difference(image, without)
    delta = stationery_pdf.bounds(changed)
    native = page["ocr_lines"]
    box = native[i]["box_raw"]
    others = (line["box_raw"] for j, line in enumerate(native) if i != j)
    if not _isolated(delta, box, others, without):
        return None
    return dict(
        native_idx=i,
        object_indices=objects,
        polygon_box_px=list(box),
        delta_px=list(delta),
        delta_sha256=sha(memoryview(changed)),
        changed_pixels=cv2.countNonZero(changed),
    )


def _height(r, cap, v, lines, owners):
    """A3.2/A3.3 require supported whole stationery lines, not object thickness."""
    bucket = v["n_static_lines_bucket"]
    if bucket is None or bucket == "0" or cap["reasons"] != ["vertical_sign_unverified"]:
        return []
    fixed = cap["stationery_line_ids"]
    check(
        cap["masks"]["n_static_lines_bucket"]
        and bucket == cap["n_static_lines_bucket"] == projection._bucket(len(fixed))
        and fixed
        and set(fixed) <= set(lines),
        "Detached sidebar count",
    )
    whole = sorted(set(fixed).intersection(r["static_line_ids"]))
    spans = [s for s in owners["spans"] if s["native_idx"] in whole]
    if (
        not whole
        or {s["native_idx"] for s in spans} != set(whole)
        or not all(
            s["region_id"] == r["id"]
            and s["layout_supported"]
            and not s["reasons"]
            and s["kind"] in {"fixed", "issuer"}
            for s in spans
        )
    ):
        return []
    return whole


def _reading(records, ids, size):
    height = None
    if ids:
        width = {e["native_idx"]: e["polygon_box_px"][2] - e["polygon_box_px"][0] for e in records}
        height = median(width[i] for i in ids) / size[1]
        check(0 < height <= 1, "Invalid sidebar height")
    return dict(
        orientation=_CCW,
        caption_h_norm=height,
        evidence=dict(
            source="pdf_advance_visible_ink",
            deskew_wh=list(size),
            height_source="ocr_whole_line" if ids else None,
            height_line_ids=ids,
            lines=records,
        ),
    )


def _measure(plans, source, page, vector, image, owners):
    if not np.array_equal(image, stationery_pdf._bitmap(source, page["effective_dpi"])):
        return {}
    out = {}
    for (r, lines, cap, v), objects in plans:
        records = []
        for i, ids in zip(lines, objects, strict=True):
            result = _evidence(source, page, vector, image, i, ids)
            if result is None:
                break
            records.append(result)
        else:
            ids = _height(r, cap, v, lines, owners)
            out[r["id"]] = _reading(records, ids, page["deskew_wh"])
    return out


def analyze(p, m, o, row, data, proof, review, page, *, frame, image, vector, selected):
    """Return only positive observations on the original authenticated active cells."""
    candidates = list(_plan(p, m, o, row, data, proof, review, page, frame))
    if not candidates:
        return {}
    check(
        address(selected) == address(vector) == address(row)
        and vector["source_kind"] == "pdf"
        and selected["artwork"] == "primary"
        and selected["owner"] == p["split_binding"]["owner"]
        and all(
            selected[k] == vector[k] == page[k]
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
        and p["primitive_sha256"] == sha(encode(vector)),
        "Detached sidebar assets",
    )
    allocation_support.bind_image(image, page, m)
    plans = []
    used = set()
    for plan in candidates:
        objects = [_objects(vector, page["ocr_lines"][i]) for i in plan[1]]
        if not all(objects):
            continue
        for indices in objects:
            if used.intersection(indices):
                return {}
            used.update(indices)
        plans.append((plan, objects))
    if not plans:
        return {}
    doc = pdf.PdfDocument(read_checked(selected["source_path"], selected["sha256"]))
    try:
        doc.init_forms()
        source = doc[selected["page_index"]]
        try:
            return _measure(plans, source, page, vector, image, o["local"]["owners"])
        finally:
            source.close()
    finally:
        doc.close()
