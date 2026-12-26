"""A visible-group count witness for text-only legal sheets.

The unit is a legal column (including its internal article headings), an
optional single-line title, and optional individual issuer and form-code
blocks below the prose. Both readers must agree on every instance and its
assigned lines. The attribute review separately checks for omitted groups.
No inference about hidden form fields, role correctness, text, table counts,
or a permissible training mask follows from this observation.

Use the authenticated observations row and its corresponding audit and
proposal. The caller verifies the attribute ledger and passes decisions only.
PDFium interventions require process isolation, as in stationery_pdf.
"""

from __future__ import annotations

import sys
from itertools import combinations, pairwise

import cv2
import numpy as np

from scripts.r38_supervision import controls, vectors
from scripts.r38_supervision.store import address, check, encode, read_checked, sha

from . import masks
from . import stationery_pdf as pdf

_COLUMNS = ("legal_col_1", "legal_col_2", "legal_col_3")
_FOOT = {"carrier_header_info", "other_static_box"}
_TITLE = "document_title"


def modules():
    return [sys.modules[__name__], controls, vectors, masks, pdf]


def _role(r, attr, other, chrome):
    """Only agreement about the number/identity of blocks enters the count."""
    role = r["semantic_role"]
    lines = r["static_line_ids"]
    basis = attr["basis"]
    kind = attr["static_chrome_kind"]
    if not (
        lines
        and len(lines) == len(set(lines))
        and attr["line_ids"]
        and set(attr["line_ids"]) <= set(lines)
        and not r["clerk_line_ids"]
        and not r["unresolved_line_ids"]
        and not r["mixed_line_ids"]
        and r["table_columns_resolved"]
        and not r["table_column_headers"]
        and all(r["borders"][k] == "none" for k in masks.SIDES)
        and other
        and other["instance"] == "primary"
        and other["peer"] is None
        and other["orientation"] == r["orientation"] == "horizontal"
        and role == other["semantic_role"]
    ):
        return False
    if role in _COLUMNS:
        return (
            len(lines) > 1
            and basis == "fixed"
            and r["region_kind"] == other["region_kind"] == "legal_clause"
            and kind == r["static_chrome_kind"] == chrome["static_chrome_kind"] == "legal_prose"
            and attr["caption_placement"]
            == r["caption_placement"]
            == chrome["caption_placement"]
            == "full_cell_prose"
        )
    if role == _TITLE:
        # A multi-line banner may contain a subtitle or a dynamic notice.
        return (
            len(lines) == 1
            and basis == "fixed"
            and r["region_kind"] == other["region_kind"] == "brand_header"
            and kind in ("caption_only", "brand_chrome")
            and r["static_chrome_kind"] in ("caption_only", "brand_chrome")
        )
    if role == "carrier_header_info":
        return (
            basis == "issuer"
            and set(attr["line_ids"]) == set(lines)
            and kind == r["static_chrome_kind"] == "brand_chrome"
            and r["region_kind"] == other["region_kind"] == "brand_header"
        )
    # A single isolated form-code mark has one extent even when its style
    # (brand vs sidebar) differs. Do not decide the disputed kind or placement.
    return (
        role == "other_static_box"
        and len(lines) == 1
        and basis == "fixed"
        and kind == r["static_chrome_kind"] == "form_code_stamp"
        and {r["region_kind"], other["region_kind"]} <= {"brand_header", "margin_sidebar"}
    )


def _reason(p, m, row, d):
    if p["role"] != "L" or p["page_index"] <= 0 or not p["regions"]:
        return "not_legal"
    if not d:
        return "attribute_unavailable"
    s = m["semantic"]
    control = row["local"]["controls"]
    proof = control["evidence"]["page_role"]
    if not (
        p["page_role"]
        == row["scope"]["page_role"]
        == s["page_role"]["first"]
        == s["page_role"]["second"]
        == "legal_terms"
        and s["refs"]["review_sha256"]
        and proof["source"] == "cited_terms"
        and proof["local_ids"]
        and proof["local_ids"] == p["reader_evidence"]["page_role"]["line_ids"]
        and not row["scope"]["blocks"]
        and not row["screen"]["blocks"]
        and not control["blocks"]
        and not m["targeted"]
        and not p["visual_defects"]
    ):
        return "terms_unconfirmed"
    if not (
        p["form_style"] == d["form_style"] == "borderless_overlay"
        and d["missing"] == []
        and p["has_freight_table"] is d["has_freight_table"] is False
        and all(
            d["tables"][k]["present"] is False and p[k + "_columns"] == [] for k in masks.TABLES
        )
        and not s["records"]
        and not s["refs"]["proof_spans"]
        and not p["cargo_logical_records"]
        and not p["unresolved_record_line_ids"]
        and not m["rules"]["rectangles"]
        and not m["rules"]["eligible_paths"]
        and not m["rules"]["excluded_paths"]
        and not p["pixel_audit"]["internal_header_rules"]
        and not any(p["pixel_audit"]["table_evidence"].values())
    ):
        return "competing_evidence"
    if not (
        p["vector_limitations"] == ["no_native_paths"]
        and p["clockwise_degrees"] == p["pdf_rotate_meta"] == 0
        and p["deskew_M_fwd"] == [[1, 0, 0], [0, 1, 0]]
        and p["effective_dpi"]
        and m["typography"]["pdf_source"] == "pdf"
        and m["typography"]["text_objects"] == {"candidate": p["pixel_audit"]["nonblank_lines"]}
    ):
        return "unsupported_source"
    roles = set()
    for r, a, b, c in zip(
        p["regions"], s["regions"], d["regions"], row["local"]["chrome"]["regions"], strict=True
    ):
        check(
            r["id"] == a["region_id"] == b["id"] == c["id"]
            and all(r[k] == a["first"][k] for k in ("semantic_role", "orientation", "region_kind")),
            "Detached legal cell",
        )
        role = r["semantic_role"]
        if (
            role in roles
            or not _role(r, b, a["second"], c)
            or r["box_norm_canonical"] != row["screen"]["boxes"][r["id"]]
        ):
            return "unconfirmed_grouping"
        roles.add(role)
    if "legal_col_1" not in roles or ("legal_col_3" in roles and "legal_col_2" not in roles):
        return "incomplete_columns"
    return None


def needs_assets(p, m, row, decision):
    return _reason(p, m, row, decision) is None


def _bind(p, m, row, page, image, v, selected):
    key = address(m)
    H, W = image.shape[:2]
    check(
        key
        == address(v)
        == address(selected)
        == address(p["split_binding"])
        == (page["source_sha256"], page["source_page_index"])
        and all(selected[k] == v[k] for k in vectors.IDENTITY_FIELDS)
        and selected["artwork"] == "primary"
        and selected["use"] == p["use"] == "bill"
        and selected["role"] == p["role"] == "L"
        and selected["split"] == p["split"] in ("train", "expansion")
        and selected["training_approved"] is selected["raster_only"] is False
        and selected["raster_sha256"] == p["raster_sha256"]
        and selected["clockwise_degrees"] == page["clockwise_degrees"]
        and p["split_binding"]["disposition"]
        == ("development" if row["annotation_lane"] == "development" else "boundary_review")
        and all(p[k] == page[k] for k in page if k not in ("ocr_lines", "review_reasons"))
        and p["native_ref"]["record_sha256"] == controls._raw_hash(page)
        and sha(encode({k: x for k, x in p.items() if k != "proposal_sha256"}))
        == p["proposal_sha256"]
        and p["primitive_sha256"] == sha(encode(v))
        and image.shape == (H, W, 3)
        and page["deskew_wh"] == [W, H]
        and image.dtype == np.uint8
        and image.flags.c_contiguous
        and sha(memoryview(image)) == m["rules"]["deskewed_bgr_sha256"],
        "Unbound legal inventory assets",
    )


def _layout(p):
    """Require disjoint columns with a common vertical band and separate accessories."""
    rects = {}
    by_role = {}
    for r in p["regions"]:
        box = [x * y for x, y in zip(r["box_norm_canonical"], p["deskew_wh"] * 2, strict=True)]
        if not pdf.inside(box, (0, 0, *p["deskew_wh"])):
            return None
        by_role[r["semantic_role"]] = rects[r["id"]] = box
    for (x, y, u, v), (a, b, c, d) in combinations(rects.values(), 2):
        if max(x, a) < min(u, c) and max(y, b) < min(v, d):
            return None
    cols = [by_role[k] for k in _COLUMNS if k in by_role]
    if max(c[1] for c in cols) >= min(c[3] for c in cols) or any(
        a[2] >= b[0] for a, b in pairwise(cols)
    ):
        return None
    if _TITLE in by_role and by_role[_TITLE][3] >= min(c[1] for c in cols):
        return None
    for name in _FOOT & by_role.keys():
        x, y, u, _ = by_role[name]
        # Open envelopes can have different side padding. Compare their
        # alignment, and verify exact paint containment in each own box.
        if not any(a < (x + u) / 2 < c and d < y for a, _, c, d in cols):
            return None
    return rects


def _objects(p, m, page, v, boxes):
    """Match text objects by geometry, independently of transcription equality."""
    native = page["ocr_lines"]
    objs = v["objects"]
    n = len(objs)
    s = m["semantic"]
    if not (
        v["source_kind"] == "pdf"
        and v["limitations"] == ["no_native_paths"]
        and not v["review_reasons"]
        and v["counts"] == {"text": n, "fonts": len(v["fonts"])}
        and n
        == len(native)
        == len(s["spans"])
        == len(m["typography"]["lines"])
        == p["pixel_audit"]["nonblank_lines"]
        and n > 0
    ):
        return None
    owners = {}
    for r in p["regions"]:
        for i in r["static_line_ids"]:
            if i in owners:
                return None
            owners[i] = r["id"]
    if set(owners) != set(range(n)):
        return None
    expected = {}
    unmatched = []
    for i, (native_line, t, a) in enumerate(
        zip(native, m["typography"]["lines"], s["spans"], strict=True)
    ):
        rid = owners[i]
        first, second = a["first"], a["second"]
        if not (
            i == native_line["native_idx"] == t["native_idx"] == a["native_idx"]
            and native_line["text"].strip()
            and second
            and rid == t["id"] == first["region_id"] == second["region_id"]
            and a["start"] == first["start"] == second["start"] == 0
            and a["end"] == first["end"] == second["end"] == len(native_line["text"])
            and first["kind"] == "fixed"
            and first["mask"] == "proposed"
            and second["kind"] in {"fixed", "issuer"}
            and not a["proof_indices"]
            and pdf.inside(native_line["box_raw"], boxes[rid])
        ):
            return None
        if t["pdf_status"] == "text_disagrees":
            unmatched.append(i)
        elif t["pdf_status"] != "exact_sequence":
            return None
        obj_ids = [run["object_index"] for run in t["runs"]] + t["unaligned_objects"]
        if len(obj_ids) != 1 or obj_ids[0] in expected:
            return None
        expected[obj_ids[0]] = i
    if set(expected) != set(range(n)):
        return None
    ocr = np.asarray([native_line["box_raw"] for native_line in native])
    groups = {rid: [] for rid in boxes}
    previous = {}
    for j, obj in enumerate(objs):
        i = expected[j]
        rid = owners[i]
        if not (
            obj["object_id"] == [j]
            and obj["kind"] == "text"
            and obj["active"]
            and not obj["clipped"]
            and obj["render_mode"] == 0
            and obj["text"].strip()
            and obj["fill_rgba"]
            and obj["fill_rgba"][3] == 255
        ):
            return None
        a, b, c, d, *_ = obj["ctm"]
        q = np.asarray(obj["quad_raster"])
        x, y = q.min(axis=0)
        u, w = q.max(axis=0)
        center = q.mean(axis=0)
        hits = ((ocr[:, :2] < center) & (center < ocr[:, 2:])).all(axis=1)
        if not (
            a > 0
            and d > 0
            and b == c == 0
            and hits[i]
            and np.count_nonzero(hits) == 1
            and pdf.inside((x, y, u, w), boxes[rid])
        ):
            return None
        if rid in previous:
            # Consecutive objects in each uninterrupted stack must advance
            # downwards and share an x interval. No side-by-side subcolumns.
            left, right, bottom = previous[rid]
            if y <= bottom or min(right, u) <= max(left, x) or groups[rid][-1] + 1 != j:
                return None
        previous[rid] = x, u, w
        groups[rid].append(j)
    return groups, unmatched


def _pixels(p, selected, image, groups, boxes):
    """Intervene on the original PDF in memory. Confirm exact restoration every time."""
    dpi = p["effective_dpi"]
    doc = pdf.pdf.PdfDocument(read_checked(selected["source_path"], selected["sha256"]))
    try:
        doc.init_forms()
        sheet = doc[selected["page_index"]]
        try:
            n = sum(map(len, groups.values()))
            if (
                pdf.raw.FPDFPage_GetAnnotCount(sheet) != 0
                or pdf.raw.FPDFPage_CountObjects(sheet) != n
                or not np.array_equal(pdf._bitmap(sheet, dpi), image)
            ):
                return None
            objects = [pdf._object(sheet, [i]) for i in range(n)]
            blank = pdf._suppress(sheet, objects, dpi, image)
            if blank.min() != 255:
                return None
            total = pdf.difference(image, blank)
            union = np.zeros_like(total)
            blocks = []
            for rid, js in groups.items():
                off = pdf._suppress(sheet, [objects[j] for j in js], dpi, image)
                delta = pdf.difference(image, off)
                extent = pdf.bounds(delta)
                if (
                    not extent
                    or not pdf.inside(extent, boxes[rid])
                    or cv2.countNonZero(cv2.bitwise_and(delta, union))
                    or cv2.countNonZero(cv2.bitwise_and(delta, pdf.difference(off, blank)))
                ):
                    return None
                cv2.bitwise_or(delta, union, dst=union)
                blocks.append(
                    dict(
                        region_id=rid,
                        object_indices=js,
                        changed_box_px=list(extent),
                        changed_pixels=cv2.countNonZero(delta),
                        mask_sha256=sha(memoryview(delta)),
                    )
                )
            if not np.array_equal(total, union):
                return None
            return dict(
                groups=blocks,
                changed_pixels=cv2.countNonZero(total),
                residual_pixels=0,
                union_sha256=sha(memoryview(total)),
                all_suppressed_white=True,
            )
        finally:
            sheet.close()
    finally:
        doc.close()


def analyze(p, m, row, decision, page=None, *, image=None, vector=None, selected=None):
    """Report only a page-local count witness. No training permission or new labels."""
    check(
        address(row) == address(m) == address(p["native_ref"])
        and p["proposal_sha256"] == m["proposal_sha256"] == row["proposal_sha256"]
        and m["annotation_lane"] == row["annotation_lane"] in {"development", "known_form"}
        and p["training_approved"]
        is row["training_approved"]
        is row["reuse_approved"]
        is m["training_approved"]
        is p["raster_only"]
        is False
        and p["use"] == "bill"
        and p["split"] in ("train", "expansion")
        and p["stratum"] not in ("exposed", "sparse_review"),
        "Restricted legal inventory source",
    )
    reason = _reason(p, m, row, decision)
    check(
        all((x is not None) == (reason is None) for x in (image, vector, selected))
        and (reason is not None or page is not None),
        "Wrong legal inventory assets",
    )
    proof = None
    if reason is None:
        _bind(p, m, row, page, image, vector, selected)
        boxes = _layout(p)
        allocation = _objects(p, m, page, vector, boxes) if boxes else None
        if not allocation:
            reason = "unconfirmed_text_partition"
        else:
            groups, unmatched = allocation
            proof = _pixels(p, selected, image, groups, boxes)
            if proof:
                proof.update(
                    text_disagreement_native_ids=unmatched,
                    cell_review_sha256=m["semantic"]["refs"]["review_sha256"],
                    attribute_decision_sha256=sha(encode(decision)),
                    primitive_sha256=p["primitive_sha256"],
                    deskewed_bgr_sha256=m["rules"]["deskewed_bgr_sha256"],
                )
            else:
                reason = "unconfirmed_paint"
    return dict(
        sha256=row["sha256"],
        page_index=row["page_index"],
        annotation_lane=row["annotation_lane"],
        proposal_sha256=p["proposal_sha256"],
        scope="visible_legal_groups_only",
        closed=proof is not None,
        status=reason or "closed_visible_legal",
        count=len(proof["groups"]) if proof else None,
        proof=proof,
        training_approved=False,
        reuse_approved=False,
        transfer_approved=False,
    )
