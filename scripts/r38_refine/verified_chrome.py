"""Conditional evidence for two V7 region fields, never for literal reuse.

The second read labels the role, kind, axis and ownership, not either chrome
head. Test the first claim against those observations and measured geometry.
Do not fill an abstention from a likely role or promote the page. A caption
position concerns visible print, including a supported dynamic suffix. The
static class requires positive stationery or a separately witnessed zero.

Inputs are a trusted verified_inputs measurement and its proposal and aligned
page, ownership.analyze output and optionally no_caption.analyze output.
Proof indices refer to the unmodified region order and owners.spans.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from itertools import pairwise
from unicodedata import bidirectional

from scripts.r38_supervision import extents
from scripts.r38_supervision.store import check

from . import distinct_groups, no_caption, typography, verified_columns, verified_style

_FIELDS = distinct_groups.FIELDS
_STATIONERY = {"issuer", "fixed"}
_FIELD_BOXES = {"party_box", "route_box", "ref_box", "execution_box"}
# The legacy proposal mask also folds missing fill, borders, caption height,
# etc. into the same flag. Check the actual evidence for these two heads.
_ANCILLARY = distinct_groups.ANCILLARY


def _result(rid, reason, kind=None, placement=None, proof=None):
    return dict(
        id=rid,
        static_chrome_kind=kind,
        caption_placement=placement,
        masks=dict(static_chrome_kind=kind is not None, caption_placement=placement is not None),
        reasons=[reason] if reason else [],
        proof=proof,
    )


def _zero(i, r, s, c, z, m, page, by_cell):
    ids = sorted(r["clerk_line_ids"])
    witness = z["proof"]
    check(
        z["source"] == ("entry_removed_white" if ids else "blank_white")
        and z["n_static_lines_bucket"] == "0"
        and z["caption_h_norm"] == 0.0
        and z["masks"]["n_static_lines_bucket"] is z["masks"]["caption_h_norm"] is True
        and witness is not None
        and witness["wall_index"] == i
        and witness["residual_nonwhite_pixels"] == 0
        and witness["native_ids"] == ids
        and [t["native_idx"] for t in witness["interventions"]] == ids
        and all(t["changed_pixels"] > 0 for t in witness["interventions"])
        and no_caption._agreement(r, s, c) is None
        and no_caption._entered(m, page, r, by_cell) == witness["entry_proof_indices"]
        and witness["entry_proof_indices"] is not None,
        "Detached negative chrome witness",
    )
    return _result(r["id"], None, "none", "none", dict(zero_index=i, basis=z["source"]))


def _inline(a, b):
    """Disjoint left and right intervals with both midlines in the other line."""
    return a[2] <= b[0] and b[1] <= (a[1] + a[3]) / 2 <= b[3] and a[1] <= (b[1] + b[3]) / 2 <= a[3]


def _mixed(line, typed, parts):
    # Do not apportion a box by character count. Where exact separate PDF
    # objects exist they must demonstrate left-to-right alignment themselves.
    if (
        len(parts) != 2
        or parts[0]["kind"] != "fixed"
        or parts[1]["kind"] not in {"entry", "counter", "status", "notice"}
    ):
        return None
    a, b = (verified_style._fragment(typed["runs"], s["start"], s["end"])["box_px"] for s in parts)
    if a is not None and b is not None:
        return "separate_pdf_runs" if _inline(a, b) else None
    # A fused OCR line gives ordinal, not metric, evidence. Never claim
    # physical fragment bounds or height here. Reject ambiguous bidi text.
    classes = {bidirectional(ch) for ch in line["text"]}
    if "L" in classes and classes <= {"L", "EN", "ES", "ET", "CS", "ON", "WS", "NSM"}:
        return "mixed_ltr_native_order"
    return None


def _columns(m, r, boxes, fixed):
    groups = r["table_column_headers"]
    if not r["table_columns_resolved"] or len(groups) < 2 or not all(groups):
        return False
    claims = {i: j for j, g in enumerate(groups) for i in g}
    if claims.keys() != set(fixed) or len(claims) != sum(map(len, groups)):
        return False
    if verified_columns._headers(m, r["id"], claims)[1]:
        return False
    spans = []
    for group in groups:
        x, y, u, v = zip(*(boxes[i] for i in group), strict=True)
        if max(x) >= min(u):
            return False
        spans.append([min(x), min(y), max(u), max(v)])
    return max(s[1] for s in spans) < min(s[3] for s in spans) and all(
        a[2] < b[0] for a, b in pairwise(spans)
    )


def _kind(m, p, r, kinds, boxes, fixed):
    role, box, direction = (r[k] for k in _FIELDS)
    proposed = r["static_chrome_kind"]
    if proposed == "caption_only" and "fixed" in kinds and "issuer" not in kinds:
        if box in _FIELD_BOXES or (role == "page_number" and "counter" in kinds):
            return "field_stationery"
    elif (
        proposed == "brand_chrome"
        and box == "brand_header"
        and role in {"brand_logo", "carrier_header_info"}
        and "issuer" in kinds
        and kinds <= _STATIONERY
    ):
        return "issuer_header"
    elif (
        proposed == "legal_prose"
        and box == "legal_clause"
        and role in verified_columns._LEGAL
        and direction == "horizontal"
        and kinds == {"fixed"}
        and len(fixed) > 1
    ):
        return "fixed_legal_lines"
    elif (
        proposed == "rotated_legal"
        and direction == "rotated_ccw_90"
        and role in verified_columns._LEGAL
        and kinds == {"fixed"}
    ):
        return "rotated_legal_text"
    elif direction == "horizontal" and "fixed" in kinds and kinds <= {"fixed", "entry"}:
        cargo = (
            proposed == "cargo_col_hdrs"
            and kinds == {"fixed"}
            and (
                (role == "cargo_header" and box == "cargo_header")
                or (role == "container_header" and box in {"cargo_header", "container_band"})
            )
        )
        freight = (
            proposed == "freight_col_hdrs"
            and role == "freight_charges"
            and box == "freight_table"
            and p["has_freight_table"] is True
        )
        if (cargo or freight) and _columns(m, r, boxes, fixed):
            return "aligned_heading_groups"
    # No separate stamp/form-code identity in the second taxonomy.
    return None


def _placement(r, bounds, boxes, fixed, parts, page, typed, basis):
    x, y, u, v = bounds
    cx, cy = (x + u) / 2, (y + v) / 2
    proposed = r["caption_placement"]
    if r["orientation"] == "rotated_ccw_90":
        if (
            proposed == "rotated_sidebar"
            and r["region_kind"] == "margin_sidebar"
            and r["semantic_role"] == "margin_sidebar"
            and v - y > u - x
            and fixed
        ):
            return "pdf_sidebar_advance"
        return None
    if proposed == "full_cell_prose" and basis == "fixed_legal_lines":
        rows = [boxes[i] for i in fixed if boxes[i][0] < cx < boxes[i][2]]
        if any(b[3] <= cy for b in rows) and any(b[1] >= cy for b in rows):
            return "legal_rows_both_halves"
    if len(fixed) != 1 or basis != "field_stationery":
        return None
    i = fixed[0]
    rect = boxes[i]
    others = [boxes[j] for j in parts if j != i]
    if i in r["mixed_line_ids"]:
        if proposed == "inline_left" and all(rect[3] <= b[1] for b in others):
            return _mixed(page["ocr_lines"][i], typed[i], parts[i])
        return None
    if proposed == "inline_left":
        same = [b for b in others if b[1] < rect[3]]
        if len(same) == 1 and _inline(rect, same[0]):
            return "separate_native_lines"
    # A top label must be above the entered block. A label spanning the
    # horizontal midline is not evidence for left alignment. For a centered
    # label allow only half a pixel per independently rounded center.
    if (rect[1] + rect[3]) / 2 < cy and all(rect[3] <= b[1] for b in others):
        if proposed == "top_left" and rect[2] <= cx:
            return "upper_left_footprint"
        if proposed == "top_center" and abs((rect[0] + rect[2]) / 2 - cx) <= 1:
            return "upper_center_quantized"
    return None


def _region(i, m, p, page, owners, indices, by_cell, typed, centers, focus, zero, group):
    r = p["regions"][i]
    rid = r["id"]
    s = m["semantic"]["regions"][i]
    c = owners["captions"][i]
    check(
        s["region_id"] == c["region_id"] == rid
        and all(s["first"][k] == r[k] for k in _FIELDS)
        and (zero is None or zero["region_id"] == rid),
        "Detached chrome observation",
    )
    second = s["second"]
    if not m["semantic"]["refs"]["review_sha256"] or not second:
        return _result(rid, "no_second_read")
    if (
        (group is None and (second["instance"] != "primary" or set(s["reasons"]) - _ANCILLARY))
        or any(r[k] is None or r[k] != second[k] for k in _FIELDS)
        or c.get("incoming_disputes")
    ):
        return _result(rid, "disputed_or_incomplete_cell")
    if focus and (
        focus["semantic_role"]["status"] not in {"not_requested", "compatible"}
        or (focus["focus"] and focus["focus"]["relation"] != "alone")
    ):
        return _result(rid, "focus_disagreement")
    if zero is not None and zero["source"] is not None:
        if group is not None:
            return _result(rid, "disputed_or_incomplete_cell")
        return _zero(i, r, s, c, zero, m, page, by_cell)
    atoms = by_cell[rid]
    if not atoms:
        return _result(rid, "unproved_absence")
    if c["orientation"] != r["orientation"]:
        return _result(rid, "unsupported_direction")
    parts = defaultdict(list)
    for atom in atoms:
        other = m["semantic"]["spans"][atom["semantic_index"]]["second"]
        if (
            not atom["layout_supported"]
            or atom["reasons"]
            or other is None
            or other["kind"] != atom["kind"]
            or other["region_id"] != rid
        ):
            return _result(rid, "unconfirmed_ownership")
        parts[atom["native_idx"]].append(atom)
    fixed = sorted(j for j, group in parts.items() if any(a["kind"] in _STATIONERY for a in group))
    check(fixed == sorted(c["stationery_line_ids"]), "Detached chrome line IDs")
    if not fixed:
        return _result(rid, "no_stationery_or_zero_witness")
    if not c["masks"]["n_static_lines_bucket"]:
        return _result(rid, "unconfirmed_ownership")
    bounds = verified_columns._bounds(m, page, r)
    x, y, u, v = bounds
    if not (
        0 <= x < u <= page["deskew_wh"][0]
        and 0 <= y < v <= page["deskew_wh"][1]
        and all(x <= centers[j, 0] <= u and y <= centers[j, 1] <= v for j in parts)
    ):
        return _result(rid, "unsupported_allocation")
    boxes = {j: typed[j]["polygon_box_px"] for j in parts}
    kinds = {a["kind"] for a in atoms}
    basis = _kind(m, p, r, kinds, boxes, fixed)
    location = _placement(r, bounds, boxes, fixed, parts, page, typed, basis)
    kind = r["static_chrome_kind"] if basis else None
    place = r["caption_placement"] if location else None
    proof = dict(
        region_index=i,
        owner_indices=sorted(q for j in parts for q in indices[j]),
        stationery_line_ids=fixed,
        bounds_px=bounds,
        kind_basis=basis,
        placement_basis=location,
    )
    if group is not None and (kind or place):
        proof["distinct_group"] = group.proof()
    reason = "unconfirmed_chrome" if not basis else ("unconfirmed_placement" if not place else None)
    return _result(rid, reason, kind, place, proof)


def analyze(m, p, page, owners, zeros, *, groups=None):
    """Report each head separately. A mask is evidential support, never permission."""
    verified_style._bind(m, p, page)
    members = distinct_groups.bound(groups, m, p)
    check(
        not page["raster_only"]
        and owners["training_approved"] is owners["reuse_approved"] is False
        and (
            zeros is None
            or (
                zeros["proposal_sha256"] == p["proposal_sha256"]
                and zeros["training_approved"] is zeros["reuse_approved"] is False
                and (zeros["regions"] is None) == (p["regions"] is None)
            )
        )
        and (owners["spans"] is None) == (owners["captions"] is None) == (p["regions"] is None),
        "Detached or restricted chrome evidence",
    )
    result = dict(
        proposal_sha256=p["proposal_sha256"],
        training_approved=False,
        reuse_approved=False,
        regions=None,
        counts={"reader_failed": 1},
    )
    if p["regions"] is None:
        return result
    n = len(p["regions"])
    check(
        n == len(m["semantic"]["regions"]) == len(owners["captions"])
        and (zeros is None or n == len(zeros["regions"])),
        "Incomplete chrome evidence",
    )
    indices = verified_columns._atoms(m, owners, page)
    partition = typography._ownership(page["ocr_lines"], p["regions"])
    typed = {t["native_idx"]: t for t in m["typography"]["lines"]}
    check(typed.keys() == indices.keys() == partition.keys(), "Incomplete chrome lines")
    by_cell = defaultdict(list)
    for a in owners["spans"]:
        j = a["native_idx"]
        check(a["region_id"] == typed[j]["id"] == partition[j][0]["id"], "Moved ownership")
        by_cell[a["region_id"]].append(a)
    _, boxes, centers = extents._geometry(page)
    check(
        all(boxes[j].tolist() == t["polygon_box_px"] for j, t in typed.items()),
        "Changed chrome line bounds",
    )
    focused = {f["region_id"]: f for f in m["targeted"]["regions"]} if m["targeted"] else {}
    rows = []
    counts = Counter()
    for i, r in enumerate(p["regions"]):
        zero = zeros["regions"][i] if zeros is not None else None
        item = _region(
            i,
            m,
            p,
            page,
            owners,
            indices,
            by_cell,
            typed,
            centers,
            focused.get(r["id"]),
            zero,
            members.get(r["id"]),
        )
        rows.append(item)
        counts.update(item["reasons"])
        for field in ("static_chrome_kind", "caption_placement"):
            if item[field] is not None:
                counts[field] += 1
                counts[field + "_" + item[field]] += 1
    return dict(result, regions=rows, counts=dict(counts))
