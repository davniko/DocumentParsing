"""Private conditional observations on *already issued* cargo groups.

Inputs are the authenticated allocation replay and its unchanged prepare()
frame. No region, table or anchor can be reactivated. A positive band is
binary evidence only. A tick's x_start may be recovered on the exact PDF
render, without implying a body divider. Only a separate, directly reviewed
group inventory can close the unknown suffix. No page/training grants.
"""

from __future__ import annotations

import math
import sys

import cv2
import numpy as np
import pypdfium2 as pdf
from pypdfium2 import raw

from scripts.r38_supervision import pixels, pixels_support, vectors_native
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import (
    allocation_absence,
    allocation_captions,
    allocation_support,
    attribute_tables,
    attribute_targets,
    masks,
    rule_audit,
    stationery_pdf,
    track_scope,
    verified_columns_physical,
    verified_rules,
)

_SEGMENTS = (("header", "hdr_left_divider"), ("body", "body_left_divider"))
# Native tick mode in pixels._columns. Only evaluate the finite header part
# occupied by the PDF stroke after the original full gap test has fired.
_TICK = 0.58


def modules():
    return [
        sys.modules[__name__],
        allocation_support,
        pixels,
        pixels_support,
        vectors_native,
        verified_columns_physical,
        verified_rules,
        rule_audit,
        stationery_pdf,
        *allocation_captions.modules(),
        *allocation_absence.modules(),
    ]


def _header(data, source, frame, proof):
    """Require both active typed anchors. An erased peer cannot be restored."""
    head, body = source["header_id"], source["body_id"]
    ids = {head, body}
    if not (len(ids) == 2 and ids <= frame.eligible and ids <= frame.centers.keys()):
        return False
    if proof and (
        "cargo" in proof["erased_tracks"]
        or ids.intersection(proof["erased"])
        or "maritime" in proof
        or "localized_objections" in proof["cells"]
        or "page_objections" in proof["cells"]
    ):
        return False
    for rid, role in zip((head, body), pixels._TABLES["cargo"], strict=True):
        token = data["regions"][data["region_order"].index(rid)]["values"]
        if token["semantic_role"] != role or token["region_kind"] != role:
            return False
    return True


def _pairs(source, merged, p):
    slots = merged["tables"]["cargo"]
    used = [s for s in source["slots"] if s["used"] is True]
    check(
        len(used) == sum(s["values"]["used"] is True for s in slots)
        and all(
            slot["values"] == {k: s[k] for k in masks.COLUMN} and slot["mask"] == s["masks"]
            for slot, s in zip(slots[: len(used)], used, strict=True)
        ),
        "Changed positive cargo groups",
    )
    for k in range(1, len(used)):
        e = p["pixel_audit"]["table_evidence"]["cargo"][k - 1]
        a, b = used[k - 1]["box_px"][2], used[k]["box_px"][0]
        check(
            k == e["k"] == used[k]["k"]
            and a < b
            and all(
                "search_px" not in e[name]
                or e[name]["search_px"] == [round(a - 2, 3), round(b + 2, 3)]
                for name, _ in _SEGMENTS
            ),
            "Detached cargo gap",
        )
        yield used[k], e, (a, b)


def _paired(u, e, gap, w):
    """Both the raw directional scan and the unmasked profile must agree."""
    x = u["x_start"]
    if x is None:
        return
    for name, field in _SEGMENTS:
        s = u["segments"][name]
        if s["status"] != "paired_raster":
            continue
        band, local, d = s["band"], s["local"], e[name]
        check(
            u[field] is s["weight"] is None
            and d["status"] == "observed"
            and band["status"] == "dark_band"
            and band["span_px"] == d["span_px"]
            and local == verified_rules._positive(band, {}, w, d["measured_px"], d)
            and local["status"] == "paired_raster"
            and local["coordinate_mask"]
            and local["reasons"] == ["physical_weight_unresolved"],
            "Unbound paired divider",
        )
        lo, hi = band["band_px"]
        # The source scanner extends into each OCR box by two pixels. Its
        # tolerance is not proof of a separator isolated from both labels.
        if gap[0] < lo <= x * w <= hi < gap[1] and abs(d["measured_px"] - x * w) <= min(
            verified_rules._PIXEL, verified_rules._SHARED * w
        ):
            yield dict(
                k=u["k"],
                field=field,
                source="paired_raster",
                evidence=dict(
                    segment=name,
                    band_px=[lo, hi],
                    span_px=band["span_px"],
                    x_start=x,
                    center_px=d["measured_px"],
                ),
            )


def _tick(u, e, gap, p):
    if u["x_start"] is not None or u["hdr_left_divider"] is not None:
        return None
    d = e["header"]
    head, body = u["segments"]["header"], u["segments"]["body"]
    x = p["cargo_columns"][u["k"]]["x_start"]
    if not (
        x is not None
        and d["status"] == "observed"
        and head["status"] == "unresolved"
        and head["local"]["reasons"] in (["weak_or_open"], ["multiple_declarations"])
        and d["weight"] != "dashed"
        and d["peak_continuity"] >= _TICK
        and "vector_conflict" not in d
        and e["body"]["status"] == "no_supported_rule"
        and not e["body"]["peak_continuity"]
        and body["status"] in {"open_gap", "uncertain_gap"}
        and not body["possible_paths"]
        and p["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and p["effective_dpi"]
        and p["clockwise_degrees"] == p["raster_pdf_rotation"] == 0
        and not p["deskew_applied"]
    ):
        return None
    refs = d.get("vector_matches")
    w = p["deskew_wh"][0]
    cx = d["measured_px"]
    if not (
        x == cx / w
        and gap[0] < cx < gap[1]
        and refs
        and len({r["width_pt"] for r in refs}) == 1
        and all(
            not r["clipped"]
            and not r["dashed"]
            and abs(r["offset_px"]) <= min(verified_rules._PIXEL, w * verified_rules._SHARED)
            for r in refs
        )
    ):
        return None
    return dict(k=u["k"], x_start=x, raw=d, gap=gap)


def _path_plan(item, rules, gray):
    d = item["raw"]
    a, b = d["search_px"]
    y, v = d["span_px"]
    # Include every competing PDF line meeting the native minimum stroke
    # length anywhere in the gap. Do not select only the nearest object.
    minimum = verified_columns_physical._MIN_LENGTH
    candidates = [
        (lo, hi, x, r)
        for lo, hi, x, r in rules
        if a <= x <= b and min(hi, v) - max(lo, y) >= minimum
    ]
    wanted = sorted(tuple(m["object_id"]) for m in d["vector_matches"])
    if sorted(tuple(r["object_id"]) for _, _, _, r in candidates) != wanted:
        return None
    if any(
        r["kind"] != "stroke"
        or r["dashed"]
        or r["clipped"]
        or r["rgba"] is None
        or r["rgba"][3] != 255
        or min(r["rgba"][:3]) >= 255 - rule_audit._DARK
        or r["p1"][0] != r["p2"][0]
        for _, _, _, r in candidates
    ):
        return None
    low = max(y, math.ceil(max(a for a, _, _, _ in candidates)))
    high = min(v, math.floor(min(b for _, b, _, _ in candidates)))
    if high - low < max(minimum, (v - y) * _TICK):
        return None
    cx = d["measured_px"]
    band = rule_audit._profile(gray, 0, cx, [low, high])
    if band["status"] != "dark_band":
        return None
    left, right = band["band_px"]
    x1, x2 = item["gap"]
    if not (x1 < left <= cx <= right < x2 and all(left < x < right for _, _, x, _ in candidates)):
        return None
    return dict(
        object_ids=[list(i) for i in sorted(set(wanted))],
        band_px=[left, right],
        span_px=[low, high],
        measured_px=cx,
        search_px=d["search_px"],
        source_span_px=d["span_px"],
    )


def _path(page, ids):
    obj = raw.FPDFPage_GetObject(page, ids[0])
    check(obj, "Missing PDF path")
    for pos in ids[1:]:
        check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_FORM, "Invalid nested path")
        obj = raw.FPDFFormObj_GetObject(obj, pos)
        check(obj, "Missing PDF child")
    check(raw.FPDFPageObj_GetType(obj) == raw.FPDF_PAGEOBJ_PATH, "Not a path")
    return obj


def _change(roi, off, witness):
    """The entire visible raster band must disappear, on every interior row."""
    left, right = witness["band_px"]
    a, b = witness["span_px"]
    check(
        0 <= left < right <= roi.shape[1] and 0 <= a < b <= roi.shape[0],
        "Bad intervention span",
    )
    before = roi[a:b, left:right]
    after = off[a:b, left:right]
    delta = cv2.subtract(after, before)
    return bool(
        (delta > rule_audit._DARK).any(axis=1).all()
        and rule_audit._profile(off, 0, (left + right) / 2, [a, b])["status"] == "weak_or_open"
    )


def _starts(p, page, image, gray, vector, selected, items):
    """Reversible per-path-set tests, confined to PDFium's single process lane."""
    check(
        address(selected) == address(vector) == address(p["native_ref"])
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
        and p["primitive_sha256"] == sha(encode(vector))
        and page["deskew_M_fwd"] == p["deskew_M_fwd"]
        and page["effective_dpi"] == p["effective_dpi"] > 0,
        "Detached cargo path assets",
    )
    if vector["source_kind"] != "pdf":
        return []
    rules = pixels_support.Corroboration(page, vector, None).rules[0]
    plans = []
    for item in items:
        witness = _path_plan(item, rules, gray)
        if witness:
            plans.append(
                dict(
                    k=item["k"],
                    x_start=item["x_start"],
                    source="pdf_header_tick",
                    evidence=witness,
                )
            )
    if not plans:
        return []
    dpi = page["effective_dpi"]
    doc = pdf.PdfDocument(read_checked(selected["source_path"], selected["sha256"]))
    try:
        doc.init_forms()
        src = doc[selected["page_index"]]
        try:
            if not np.array_equal(image, stationery_pdf._bitmap(src, dpi)):
                return []
            result = []
            for plan in plans:
                w = plan["evidence"]
                objects = [_path(src, ids) for ids in w["object_ids"]]
                off = stationery_pdf._suppress(src, objects, dpi, image)
                if _change(gray, cv2.cvtColor(off, cv2.COLOR_BGR2GRAY), w):
                    result.append(plan)
            return result
        finally:
            src.close()
    finally:
        doc.close()


def _banner(r, cell, t, owners, page, gray):
    """One fixed spanning title, physically separated above every group."""
    groups = t["groups"]
    ids = set(r["static_line_ids"])
    grouped = {i for g in groups for i in g}
    if not (
        1 < len(groups) < masks.TRACK_COUNT
        and all(groups)
        and len(grouped) == sum(map(len, groups))
        and len(ids) == len(grouped) + 1
        and grouped < ids
        and not r["mixed_line_ids"]
        and not r["clerk_line_ids"]
        and not r["unresolved_line_ids"]
        and r["orientation"] == "horizontal"
        and cell["basis"] == "fixed"
        and r["caption_placement"] == cell["caption_placement"] == "top_center"
        and r["static_chrome_kind"] == cell["static_chrome_kind"] == "cargo_col_hdrs"
        # Require every column citation in the table, and every fixed
        # line (including the title) in the separate cell reading.
        and grouped <= set(t["line_ids"])
        and ids <= set(cell["line_ids"])
    ):
        return None
    (extra,) = ids - grouped
    native = page["ocr_lines"]
    atoms = [a for a in owners if a["region_id"] == r["id"]]
    if not (
        {a["native_idx"] for a in atoms} == ids
        and all(a["layout_supported"] and a["kind"] == "fixed" and not a["reasons"] for a in atoms)
        and [(a["start"], a["end"]) for a in atoms if a["native_idx"] == extra]
        == [(0, len(native[extra]["text"]))]
    ):
        return None
    w = page["deskew_wh"][0]
    left, _, right, _ = r["box_norm_canonical"]
    a, _, b, bottom = native[extra]["box_deskewed"]
    top = min(native[i]["box_deskewed"][1] for i in grouped)
    if not (a < (left + right) * w / 2 < b and bottom < top):
        return None
    band = rule_audit._profile(gray, 1, (bottom + top) / 2, [left * w, right * w])
    if band["status"] != "dark_band" or not bottom <= band["center_px"] <= top:
        return None
    return dict(
        start=len(groups),
        source="separated_banner",
        evidence=dict(header_id=r["id"], line_id=extra, groups=groups, separator=band),
    )


def _suffix(p, m, o, review, page, gray, source, slots):
    # The caller binds the authenticated parent absence decision. Recheck
    # its complete positive criteria before testing the one extra title.
    d, blocks, _ = attribute_targets.decide(p, o, review)
    if not d or blocks or not attribute_tables._intact(d) or m["targeted"]:
        return None
    cells = {r["id"]: r for r in d["regions"]}
    if (
        allocation_absence._closed("cargo", slots, source, p, m, d, cells)["reason"]
        != "open_header_inventory"
    ):
        return None
    h = next(r for r in p["regions"] if r["id"] == source["header_id"])
    return _banner(
        h,
        cells[h["id"]],
        d["tables"]["cargo"],
        o["local"]["owners"]["spans"],
        page,
        gray,
    )


def _source(o, row, data, proof, review, frame):
    if row["role"] not in {"F", "R"} or data["tables"]["cargo"][0]["values"]["used"] is not True:
        return None
    if review and (review["errors"] or review["decisions"] is None):
        return None
    source = o["local"]["columns"]["tables"]["cargo"]
    if (
        source["status"] != "supported_groups"
        or source["reasons"]
        or not _header(data, source, frame, proof)
    ):
        return None
    return source


def _open(row, proof, review, trace):
    return bool(
        row["role"] == "F"
        and proof is None
        and review
        and not row["alternate_sha256"]
        and trace["absence"]["tables"]["cargo"]["reason"] == "open_header_inventory"
    )


def needs_image(p, m, o, row, data, proof, review, page, *, frame, merged, trace):
    source = _source(o, row, data, proof, review, frame)
    return bool(
        source
        and row["role"] == "F"
        and (
            _open(row, proof, review, trace)
            or any(_tick(u, e, gap, p) for u, e, gap in _pairs(source, merged, p))
        )
    )


def analyze(
    p,
    m,
    o,
    row,
    data,
    proof,
    review,
    page,
    *,
    frame,
    merged,
    trace,
    image,
    vector,
    selected,
):
    """Report only new cargo observations. vector is the lazy source_vector callback."""
    result = dict(drawn=[], starts=[], suffix=None)
    source = _source(o, row, data, proof, review, frame)
    if source is None:
        return result
    allocation_captions._issued(p, m, o, row, data, proof, page, review)
    check(
        address(trace) == address(row)
        and row["role"] == p["role"] == page["role"]
        and o["local"]["columns"]["proposal_sha256"] == p["proposal_sha256"]
        and "restricted" not in trace
        and (
            review is None
            or (
                address(review["binding"]) == address(row)
                and review["binding"]["proposal_sha256"] == p["proposal_sha256"]
            )
        ),
        "Detached cargo evidence",
    )
    track_scope._positive("cargo", p, m, source)
    items = []
    for u, e, gap in _pairs(source, merged, p):
        result["drawn"].extend(_paired(u, e, gap, page["deskew_wh"][0]))
        if row["role"] == "F":
            item = _tick(u, e, gap, p)
            if item:
                items.append(item)
    banner = _open(row, proof, review, trace)
    if not banner and not items:
        return result
    check(image is not None, "Missing cargo raster")
    allocation_support.bind_image(image, page, m)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if banner:
        slots = merged["tables"]["cargo"]
        check(masks.table(source) == slots, "Changed banner prefix or suffix")
        result["suffix"] = _suffix(p, m, o, review, page, gray, source, slots)
    if items:
        result["starts"] = _starts(p, page, image, gray, vector(), selected, items)
        for start in result["starts"]:
            result["drawn"].append(
                dict(
                    k=start["k"],
                    field="hdr_left_divider",
                    source="pdf_header_tick",
                    evidence=dict(x_start=start["x_start"]),
                )
            )
    return result
