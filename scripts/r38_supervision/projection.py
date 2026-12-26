"""Project one private, annotated page to R38 candidate fields.

The caller supplies hash-checked inputs and retains the native observation.
Slot masks describe availability, never approval. Private mixed spans and
reader observations are retained for review only. No caption is cleared for
reuse by this stage, even if the reader called the entire line static.
"""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from statistics import median

from .reader import post_snap_reasons
from .reader_schema import PageEvidence
from .store import check

_CONTROLS = tuple(PageEvidence.model_fields)
_TABLES = {
    "cargo_columns": "cargo_header",
    "container_columns": "container_header",
    "freight_columns": "freight_charges",
}
_WEIGHTS = {"none", "hairline", "thin", "medium"}
_STROKES = _WEIGHTS | {"dashed", None}
_REGION_FIELDS = (
    "region_kind",
    "semantic_role",
    "orientation",
    "static_chrome_kind",
    "caption_placement",
    "fill_style",
    "caption_h_norm",
    "n_static_lines_bucket",
)
_PDF_FONTS = {
    **{
        family + suffix: family
        for family in ("Helvetica", "Courier")
        for suffix in ("", "-Bold", "-Oblique", "-BoldOblique")
    },
    **{f"Times-{style}": "Times-Roman" for style in ("Roman", "Bold", "Italic", "BoldItalic")},
}


def _native_font(data):
    """Evidence about declared PDF fonts only. A text object is not proof of visibility.

    Require a strict majority of in-frame nonspace characters. Count unsupported
    typefaces and clipped runs against that majority. Do not equate lookalikes
    with standard PDF faces or classify a scan from its invisible OCR overlay.
    """
    counts = Counter()
    for obj in data["objects"]:
        if obj["kind"] != "text" or not obj["active"] or obj["render_mode"] in (3, 7):
            continue
        x, y = zip(*obj["quad_raster"], strict=True)
        if (
            min(x) >= data["width_raw"]
            or min(y) >= data["height_raw"]
            or max(x) <= 0
            or max(y) <= 0
        ):
            continue
        colors = [obj[k] for k in ("fill_rgba", "stroke_rgba") if k in obj]
        if colors and all(c is not None and c[3] == 0 for c in colors):
            continue
        if not isinstance(obj["text"], str):
            return None, {"status": "undecodable_text"}
        n = len("".join(obj["text"].split()))
        if not n:
            continue
        font = data["fonts"][obj["font_index"]]
        base = font["base"] if font else None
        family = None
        if isinstance(base, str) and not obj["clipped"] and any(c and c[3] for c in colors):
            family = _PDF_FONTS.get(re.sub(r"^[A-Z]{6}\+", "", base))
        counts[family or "unsupported"] += n
    winner = next(
        (f for f, n in counts.items() if f != "unsupported" and 2 * n > counts.total()), None
    )
    return winner, {"declared_family": winner, "nonspace_chars": dict(counts)}


def _binding(page, summary, data):
    check(
        (page["source_sha256"], page["source_page_index"])
        == (summary["sha256"], summary["page_index"])
        and all(
            summary[k] == page[k]
            for k in (
                "raster_sha256",
                "page_sha256",
                "width_raw",
                "height_raw",
                "clockwise_degrees",
                "role",
                "use",
                "split",
                "raster_only",
            )
        )
        and all(
            data[k] == v
            for k, v in summary.items()
            if k not in ("primitive_sha256", "primitive_ref")
        )
        and all(row["training_approved"] is False for row in (page, summary, data)),
        "Detached page and vector evidence",
    )


def _bucket(n):
    if n <= 2:
        return str(n)
    return "3_5" if n <= 5 else "6_15" if n <= 15 else "16_plus"


def _caption(r, lines, height):
    """Use whole static OCR boxes only. Mixed substrings have no measured height."""
    fixed = r["static_line_ids"]
    mixed = r["mixed_line_ids"]
    uncertain = "unresolved" in r["ownership_confidence_mask"].values()
    r["n_static_lines_bucket"] = None if uncertain else _bucket(len(fixed))
    r["caption_h_norm"] = None
    if not uncertain:
        if fixed:
            boxes = [lines[i]["box_deskewed"] for i in fixed]
            r["caption_h_norm"] = median(b[3] - b[1] for b in boxes) / height
        elif not mixed and r["caption_placement"] == "none":
            r["caption_h_norm"] = 0.0
    r["sanitized_static_texts"] = None


def _regions(page, parsed, measured, review):
    regions = deepcopy(measured["regions"])
    nonblank = {i for i, line in enumerate(page["ocr_lines"]) if line["text"].strip()}
    claimed = []
    for raw, r in zip(parsed["regions"], regions, strict=True):
        check(
            all(r["vlm_borders" if k == "borders" else k] == v for k, v in raw.items())
            and r["box_norm_raw_vlm"] == [x / 1000 for x in raw["box_1000"]],
            "Detached reader and pixel region",
        )
        check(
            r["fill_style"] in {"none", "light_tint", "shaded_header", None}
            and r["borders"].keys() == {"left", "top", "right", "bottom"}
            and all(
                weight in _STROKES and weight == r["edge_details"][side]["weight"]
                for side, weight in r["borders"].items()
            ),
            "Unexpected physical edge or fill",
        )
        ids = [
            i
            for group in ("static", "mixed", "clerk", "unresolved")
            for i in r[group + "_line_ids"]
        ]
        mask = r["ownership_confidence_mask"]
        check(
            mask.keys() == set(map(str, ids))
            and set(mask.values()) <= {"proposed", "unresolved"}
            and all(mask[str(i)] == "unresolved" for i in r["unresolved_line_ids"]),
            "Invalid ownership mask",
        )
        claimed.extend(ids)
    check(
        Counter(claimed) == Counter(nonblank)
        and len(nonblank) == measured["pixel_audit"]["nonblank_lines"],
        "Detached native partition",
    )

    def order(r):
        left, top, right, bottom = r["box_norm_canonical"]
        return top, left, bottom, right, r["id"]

    regions.sort(key=order)
    ids, slots = {}, []
    for n, r in enumerate(regions, 1):
        rid = f"R{n:02d}"
        ids[r["id"]] = rid
        r["reader_id"], r["id"] = r["id"], rid
        _caption(r, page["ocr_lines"], page["deskew_wh"][1])
        missing = [k for k in _REGION_FIELDS if r[k] is None]
        missing.extend("borders." + k for k, v in r["borders"].items() if v is None)
        missing.extend(
            "borders." + k for k, detail in r["edge_details"].items() if "vector_conflict" in detail
        )
        if not r["table_columns_resolved"]:
            missing.append("table_column_headers")
        if "unresolved" in r["ownership_confidence_mask"].values():
            missing.append("ownership")
        review.update(f"{rid}:{k}:unknown" for k in missing)
        slots.append("unresolved" if missing else "proposed")
    review.update(post_snap_reasons({**measured, "regions": regions}))
    if len(slots) > 52:
        # Preserve *all* physical regions for review. No target can be packed.
        review.add("region_slots_exceeded")
        slots = ["unresolved"] * 52
    return regions, ids, slots + ["unused"] * (52 - len(slots))


def _columns(name, columns, obs, review):
    """Preserve zero columns, a single open column, and unknown tracks distinctly."""
    headers = [r for r in obs["regions"] if r["semantic_role"] == _TABLES[name]]
    if (
        columns == []
        and headers
        and (name != "freight_columns" or obs["has_freight_table"] is not False)
    ):
        columns = None
    if columns is None:
        review.add(f"{name}:unknown")
        return None, ["unresolved"] * 7
    check(
        len(columns) <= 7
        and (not headers or len(headers) == 1)
        and len(columns) == (len(headers[0]["table_column_headers"]) if headers else 0),
        "Detached table tracks",
    )
    slots = []
    prior = None
    for k, col in enumerate(columns):
        x = col["x_start"]
        dividers = (col["hdr_left_divider"], col["body_left_divider"])
        check(
            col["k"] == k
            and all(v in _STROKES for v in dividers)
            and (k or dividers == ("none", "none"))
            and (x is None or (type(x) in (float, int) and 0 <= x <= 1)),
            "Invalid column evidence",
        )
        missing = [key for key, value in col.items() if value is None]
        # The divider interval uses the current and preceding header groups.
        header = headers[0]
        for group in header["table_column_headers"][max(0, k - 1) : k + 1]:
            if any(header["ownership_confidence_mask"][str(i)] == "unresolved" for i in group):
                missing.append("header_ownership")
        if x is not None:
            if prior is not None and x <= prior:
                missing.append("nonincreasing_track")
            prior = x
        review.update(f"{name}[{k}].{key}:unknown" for key in missing)
        slots.append("unresolved" if missing else "proposed")
    return columns, slots + ["unused"] * (7 - len(slots))


def build_proposal(page, validation, measured, vector_summary, vector_evidence):
    """Assemble a private review record. Source indices differ from logical indices."""
    _binding(page, vector_summary, vector_evidence)
    obs = validation["parsed"]
    check(
        (obs is None) == bool(validation["errors"]) == (measured is None),
        "Reader outcome and physical evidence disagree",
    )
    review = set(page["review_reasons"]) | set(vector_summary["review_reasons"])
    native_font, font_audit = _native_font(vector_evidence)
    rotate = vector_summary["pdf_rotate_meta"]
    if rotate is not None and page["raster_pdf_rotation"] not in (rotate, None):
        review.add("rotation_disagreement")
    result = {k: v for k, v in page.items() if k not in ("ocr_lines", "review_reasons")}
    result.update(
        pdf_rotate_meta=rotate,
        primitive_sha256=vector_summary["primitive_sha256"],
        reader_errors=validation["errors"],
        reader_review_reasons=validation["review_reasons"],
        diagnostics=validation["diagnostics"],
        reader_evidence=obs["evidence"] if obs else None,
        reader_font_family=obs["base_font_family"] if obs else None,
        font_audit=font_audit,
        vector_limitations=vector_summary["limitations"],
        visual_defects=obs["visual_defects"] if obs else None,
        cargo_logical_records=obs["cargo_logical_records"] if obs else None,
        unresolved_record_line_ids=obs["unresolved_record_line_ids"] if obs else None,
        pixel_audit=measured["pixel_audit"] if measured else None,
        regions=None,
        reader_to_canonical={},
    )
    masks = {"sanitized_static_texts": "withheld_pending_privacy_review"}
    if obs is None:
        review.add("reader_failed")
        review.update(validation["review_reasons"])
        review.update(validation["errors"])
        masks["regions"] = ["unresolved"] * 52
        for k in _TABLES:
            result[k] = None
            masks[k] = ["unresolved"] * 7
    else:
        regions, ids, masks["regions"] = _regions(page, obs, measured, review)
        result.update(regions=regions, reader_to_canonical=ids)
        for reason in validation["review_reasons"]:
            prefix, sep, suffix = reason.partition(":")
            review.add(ids.get(prefix, prefix) + sep + suffix)
        review.update(measured["review_reasons"])
        for k in _TABLES:
            result[k], masks[k] = _columns(k, measured[k], obs, review)
        if native_font and obs["base_font_family"] not in (native_font, None):
            review.add("base_font_family:reader_vector_conflict")
            native_font = None
    for name in _CONTROLS:
        result[name] = obs[name] if obs else None
    result["base_font_family"] = native_font
    for name in ("default_border_weight", "outer_margins_norm"):
        result[name] = measured[name] if measured else None
    check(result["default_border_weight"] in _WEIGHTS | {None}, "Invalid default weight")
    masks["cargo_logical_records"] = None
    if obs:
        masks["cargo_logical_records"] = []
        conflicts = set(validation["diagnostics"]["conflicting_native_ids"])
        for i, record in enumerate(obs["cargo_logical_records"]):
            unknown = record["continuation"] is None or bool(
                conflicts.intersection(record["line_ids"])
            )
            if unknown:
                review.add(f"cargo_logical_records[{i}]:unknown")
            masks["cargo_logical_records"].append("unresolved" if unknown else "proposed")
    masks["controls"] = {}
    for name in (*_CONTROLS, "default_border_weight", "outer_margins_norm", "visual_defects"):
        missing = result[name] is None
        if missing:
            review.add(f"{name}:unknown")
        masks["controls"][name] = "unresolved" if missing else "proposed"
    if obs and obs["form_style"] == "borderless_overlay":
        borders = [v for r in result["regions"] for v in r["borders"].values()]
        dividers = [
            col[edge]
            for name in _TABLES
            if result[name] is not None
            for col in result[name]
            for edge in ("hdr_left_divider", "body_left_divider")
        ]
        if any(v not in (None, "none") for v in borders + dividers):
            masks["controls"]["form_style"] = "unresolved"
            review.add("form_style:borderless_with_measured_rules")
    result.update(masks=masks, review_reasons=sorted(review), training_approved=False)
    return result
