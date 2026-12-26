"""One-sided evidence of absent table tracks on all-text terms sheets.

Consume pinned observations (before target projection) and the corresponding
VectorIndex.pages summary, never a target with nulls. Require a positive
inventory of *all* PDF objects and nonblank native lines with the same single
stack geometry in each view. Roles distinguish a prose block from a one-column
table. A title line may be fixed print or a notice under the second reading:
neither interpretation changes this observation. Do not decide which is right.

This is conditional evidence under the cited readings, not an exhaustive
raster audit, caption release, packet decision or training authorization.
"""

from __future__ import annotations

import sys
from itertools import pairwise

from scripts.r38_supervision.store import address, check, encode, sha

from . import masks, verified_columns, verified_rules


def modules():
    return [sys.modules[__name__], masks, verified_columns, verified_rules]


def _bind(m, p, local, v):
    b = p["split_binding"]
    key = address(m)
    check(
        address(p["native_ref"])
        == address(v)
        == address(b)
        == key
        == (p["source_sha256"], p["source_page_index"])
        and p["proposal_sha256"] == m["proposal_sha256"] == m["rules"]["proposal_sha256"]
        and p["pdf_id"] == m["pdf_id"] == p["native_ref"]["pdf_id"]
        and p["page_index"] == m["logical_index"] == p["native_ref"]["logical_index"]
        and p["role"] == b["role"] == v["role"]
        and p["split"] == v["split"] == b["split"] in ("train", "expansion")
        and p["use"] == b["use"] == v["use"] == "bill"
        and b["disposition"] in verified_rules._LANES
        and verified_rules._LANES[b["disposition"]] == m["annotation_lane"]
        and b["owner"] == v["owner"]
        and p["raster_only"] is v["raster_only"] is False
        and v["primitive_sha256"] == p["primitive_sha256"]
        and v["raster_sha256"] == p["raster_sha256"] == p["native_ref"]["raster_sha256"]
        and all(x["training_approved"] is False for x in (b, v, m, p))
        and (local is None)
        == (m["semantic"] is None)
        == (p["regions"] is None)
        == bool(p["reader_errors"]),
        "Detached or restricted table evidence",
    )
    if local is None:
        return
    sem = m["semantic"]
    refs = sem["refs"]
    style = local["style"]
    check(
        address(refs) == address(style) == key
        and refs["native_record_sha256"]
        == p["native_ref"]["record_sha256"]
        == style["native_record_sha256"]
        and refs["proposal_sha256"] == p["proposal_sha256"]
        and style["primitive_sha256"] == p["primitive_sha256"]
        and style["deskew_wh"] == p["deskew_wh"]
        and m["annotation_lane"] == refs["arm"] == style["annotation_lane"]
        and all(refs[f] == b[f] for f in ("split", "split_group_id", "isolation_group_id"))
        and local["opens"]["deskewed_bgr_sha256"] == m["rules"]["deskewed_bgr_sha256"]
        and all(
            local[k]["proposal_sha256"] == p["proposal_sha256"]
            and local[k]["training_approved"] is local[k]["reuse_approved"] is False
            for k in ("style", "controls", "opens", "chrome")
        )
        and sem["training_approved"]
        is sem["reuse_approved"]
        is m["typography"]["training_approved"]
        is m["rules"]["training_approved"]
        is False,
        "Detached legal observations",
    )


def _paper(m, p, local):
    raw = m["rules"]
    ctrl = local["controls"]
    physical = ctrl["evidence"]["form_style"]
    return (
        not ctrl["blocks"]
        and not raw["rectangles"]
        and sum(raw["detector_counts"].values()) == p["pixel_audit"]["wired_cells"]
        and not raw["eligible_paths"]
        and not raw["excluded_paths"]
        and not (set(raw["detector_counts"]) - {"incomplete_bands"})
        and physical["source"] == "uniform_open_boundaries"
        and not physical["strokes"]
        and not physical["confirmed_dividers"]
        and not p["pixel_audit"]["internal_header_rules"]
        and all(not p["pixel_audit"]["table_evidence"][name] for name in masks.TABLES)
        and all(
            r["id"] == o["id"]
            and all(
                o["edges"][s]["status"] == "uniform_paper"
                and o["edges"][s]["proof"]["uniform_bgr"] is True
                for s in masks.SIDES
            )
            for r, o in zip(p["regions"], local["opens"]["regions"], strict=True)
        )
    )


def _cells(m, p, local):
    roles = {}
    legal = []
    for j, (r, q, c) in enumerate(
        zip(p["regions"], m["semantic"]["regions"], local["chrome"]["regions"], strict=True)
    ):
        role = r["semantic_role"]
        second = q["second"]
        if not (
            second
            and r["id"] == q["region_id"] == c["id"]
            and all(
                r[k] == q["first"][k] == second[k]
                for k in ("semantic_role", "region_kind", "orientation")
            )
            and second["instance"] == "primary"
            and second["peer"] is None
            and r["orientation"] == "horizontal"
            and r["table_columns_resolved"]
            and not r["table_column_headers"]
            and r["static_line_ids"]
            and r["static_chrome_kind"] not in {"cargo_col_hdrs", "freight_col_hdrs"}
            and not r["mixed_line_ids"]
            and not r["clerk_line_ids"]
            and not r["unresolved_line_ids"]
        ):
            return None
        if role in verified_columns._LEGAL and r["region_kind"] == "legal_clause":
            # The positive chrome proof requires fixed prose straddling
            # both halves of this particular cell, independent of title.
            proof = c["proof"]
            if not (
                proof
                and proof["kind_basis"] == "fixed_legal_lines"
                and proof["placement_basis"] == "legal_rows_both_halves"
                and proof["region_index"] == j
                and proof["stationery_line_ids"] == sorted(r["static_line_ids"])
            ):
                return None
            legal.append(j)
        elif role != "document_title" or r["region_kind"] != "brand_header":
            return None
        for i in r["static_line_ids"]:
            check(type(i) is int and i >= 0 and i not in roles, "Duplicate or invalid legal line")
            roles[i] = (r["id"], role)
    if not legal:
        return None
    return roles, legal


def _stack(boxes):
    """One shared x interval. Every y row disjoint, allowing touching boundaries."""
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][1])
    left = max(b[0] for b in boxes)
    right = min(b[2] for b in boxes)
    if left >= right or any(boxes[i][3] > boxes[j][1] for i, j in pairwise(order)):
        return None
    return dict(order=order, common_x_px=[left, right])


def _inventory(m, p, local, v, roles):
    s = m["semantic"]
    n = len(roles)
    typed = m["typography"]
    lines = local["style"]["lines"]
    if not (
        n
        == p["pixel_audit"]["nonblank_lines"]
        == len(lines)
        == len(s["spans"])
        == len(typed["lines"])
        and v["source_kind"] == typed["pdf_source"] == "pdf"
        and v["counts"] == {"fonts": len(typed["fonts"]), "text": n}
        and typed["text_objects"] == {"candidate": n}
        and v["limitations"] == p["vector_limitations"] == ["no_native_paths"]
        and not v["review_reasons"]
    ):
        return None
    ids = []
    objects = []
    notices = []
    ocr = []
    pdf = []
    for j, (line, q, a) in enumerate(zip(lines, typed["lines"], s["spans"], strict=True)):
        i = line["native_idx"]
        if i not in roles:
            return None
        rid, role = roles[i]
        start, end = 0, line["length"]
        first, second = a["first"], a["second"]
        if not (
            second
            and i == q["native_idx"] == a["native_idx"]
            and rid == line["region_id"] == q["id"] == first["region_id"] == second["region_id"]
            and start == a["start"] == first["start"] == second["start"]
            and end == a["end"] == first["end"] == second["end"]
            and end > 0
            and not a["proof_indices"]
            and first["kind"] == "fixed"
            and first["mask"] == "proposed"
            and (
                second["kind"] == "fixed"
                or (role == "document_title" and second["kind"] == "notice")
            )
            and line["pdf_status"] == q["pdf_status"] == "exact_sequence"
            and line["pdf_direction"] == q["pdf_direction"] == "horizontal"
            and line["polygon_box_px"] == q["polygon_box_px"]
            and line["runs"] == q["runs"]
            and len(line["runs"]) == 1
            and line["runs"][0]["span"] == [start, end]
        ):
            return None
        if second["kind"] != "fixed":
            notices.append(j)
        run = line["runs"][0]
        objects.append(run["object_index"])
        ids.append(i)
        ocr.append(line["polygon_box_px"])
        pdf.append(run["box_px"])
    if sorted(objects) != list(range(n)) or set(ids) != roles.keys():
        return None
    bounds = {
        r["id"]: [
            v * scale for v, scale in zip(r["box_norm_canonical"], p["deskew_wh"] * 2, strict=True)
        ]
        for r in p["regions"]
    }
    for i, polygon, run in zip(ids, ocr, pdf, strict=True):
        x, y, u, w = bounds[roles[i][0]]
        if not all(x <= a < c <= u and y <= b < d <= w for a, b, c, d in (polygon, run)):
            return None
    native, declared = _stack(ocr), _stack(pdf)
    if not native or not declared or native["order"] != declared["order"]:
        return None
    # A title can introduce prose, but an interrupting row may be a
    # column-heading band, even if both readers called it a title.
    prose = [roles[ids[j]][1] != "document_title" for j in native["order"]]
    if prose != sorted(prose):
        return None
    return dict(
        native_ids=ids,
        object_indices=objects,
        title_notice_disputes=notices,
        native_stack=native,
        pdf_stack=declared,
    )


def _observe(m, p, local, v):
    if local is None:
        return "reader_failed", None
    if p["role"] != "L" or p["page_role"] != "legal_terms" or p["page_index"] <= 0:
        return "not_terms", None
    check(
        p["proposal_sha256"] == sha(encode({k: x for k, x in p.items() if k != "proposal_sha256"})),
        "Changed legal proposal",
    )
    s = m["semantic"]
    role = s["page_role"]
    citation = local["controls"]["evidence"]["page_role"]
    if not (
        role["first"] == role["second"] == "legal_terms"
        and s["refs"]["review_sha256"]
        and citation["source"] == "cited_terms"
        and citation["local_ids"]
        and citation["local_ids"] == p["reader_evidence"]["page_role"]["line_ids"]
    ):
        return "terms_unconfirmed", None
    if (
        p["visual_defects"]
        or m["targeted"]
        or p["has_freight_table"] is not False
        or any(p[name + "_columns"] != [] for name in masks.TABLES)
        or p["cargo_logical_records"] != []
        or p["unresolved_record_line_ids"]
        or s["records"]
        or s["refs"]["proof_spans"]
    ):
        return "competing_evidence", None
    if not _paper(m, p, local):
        return "unconfirmed_open_structure", None
    cells = _cells(m, p, local)
    if not cells:
        return "unconfirmed_legal_regions", None
    roles, legal = cells
    cited = set(citation["local_ids"])
    if not cited <= roles.keys() or not any(roles[i][1] in verified_columns._LEGAL for i in cited):
        return "terms_unconfirmed", None
    inventory = _inventory(m, p, local, v, roles)
    if not inventory:
        return "incomplete_print_inventory", None
    return "all_text_legal_stack", dict(
        **inventory,
        legal_region_indices=legal,
        review_sha256=s["refs"]["review_sha256"],
        role_native_ids=citation["local_ids"].copy(),
        detector_counts=m["rules"]["detector_counts"].copy(),
        tables=list(masks.TABLES),
    )


def analyze(m, p, local, *, vector_summary):
    """Conditional absence evidence for all three tracks. No [EMPTY] region claim."""
    _bind(m, p, local, vector_summary)
    reason, evidence = _observe(m, p, local, vector_summary)
    return dict(
        sha256=m["sha256"],
        page_index=m["page_index"],
        annotation_lane=m["annotation_lane"],
        proposal_sha256=p["proposal_sha256"],
        native_record_sha256=p["native_ref"]["record_sha256"],
        primitive_sha256=p["primitive_sha256"],
        absence_confirmed=evidence is not None,
        reason=reason,
        counts={reason: 1},
        evidence=evidence,
        loss_mask=False,
        training_approved=False,
        reuse_approved=False,
        transfer_approved=False,
    )
