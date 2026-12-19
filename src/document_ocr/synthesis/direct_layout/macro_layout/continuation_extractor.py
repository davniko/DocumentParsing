"""14-Slot Visual-Cell-Aware Continuation-Page Blueprint Extractor (`p2..p5`).

Extracts `ContinuationPageBlueprint` records from every subsequent page (`page_index >= 1`) of
multi-page B/L documents (`gold_real`, `silver_r33`, and `visual_caption_unlabeled`). Reuses
`detect_ruled_form_cells`, `_zone_box_from_items`, and `_extract_cargo_columns` from `extractor.py`
to keep visual snapping and cargo column inference 100% consistent with Page 0.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from document_ocr.spatial_inputs.paddle import PaddlePage, pages_from_record
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    CONT_SLOT_NAMES,
    MAX_TOTAL_PAGES,
    ContinuationPageBlueprint,
    ContinuationPageCondition,
    Page0StyleSummary,
    PrevPageSummary,
    RiderArchetype,
    _clamp,
    project_continuation_blueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import (
    _BL_CAP_RE,
    _CONSIGNEE_CAP_RE,
    _FREIGHT_TERMS_CAP_RE,
    _ISO_CTR_RE,
    _ISSUE_SOB_DATE_CAP_RE,
    _NOTIFY_CAP_RE,
    _PKG_VAL_RE,
    _PLACE_ISSUE_CAP_RE,
    _ROUTE_CAP_RE,
    _SHIPPER_CAP_RE,
    _SIGNATURE_CAP_RE,
    _TITLE_RE,
    _TOTALS_CAP_RE,
    _VOL_VAL_RE,
    _WEIGHT_VAL_RE,
    VisualFormStructure,
    _extract_cargo_columns,
    _norm_box,
    _resolve_raster_path,
    _zone_box_from_items,
    detect_ruled_form_cells,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    LabelSource,
    MacroLayoutBlueprint,
    MacroZoneBox,
)
from document_ocr.synthesis.direct_layout.zone_mix import (
    _CARGO_BANNER_RE,
    _CARGO_COL_HEADER_RE,
)

_PAGE_NUM_RE = re.compile(
    r"\b(?:PAGE\s*\d+\s*(?:OF|/)\s*\d+|PAGE\s*[:#]?\s*\d+|P\.\s*\d+\s*/\s*\d+|"
    r"SHEET\s*\d+\s*(?:OF|/)\s*\d+|CONTINUATION\s+SHEET|ATTACHMENT\s+SHEET|"
    r"RIDER\s+(?:SHEET|PAGE))\b",
    re.I,
)
_LEGAL_CLAUSE_RE = re.compile(
    r"\b(?:TERMS\s+AND\s+CONDITIONS|GENERAL\s+AVERAGE|CLAUSE\s+PARAMOUNT|"
    r"HAGUE[- ]VISBY|LIMITATION\s+OF\s+LIABILITY|CARRIER'?S?\s+RESPONSIBILITY|"
    r"MERCHANT'?S?\s+RESPONSIBILITY|JURISDICTION|ARBITRATION|BOTH[- ]TO[- ]BLAME|"
    r"NEW\s+JASON\s+CLAUSE|HIMALAYA\s+CLAUSE|CARRIER\s+SHALL\s+NOT\s+BE\s+LIABLE|"
    r"DEFINITIONS|MATTERS\s+AFFECTING\s+PERFORMANCE|DANGEROUS\s+GOODS\s+CLAUSE|"
    r"FREIGHT\s+AND\s+CHARGES\s+CLAUSE|LIEN|PERISHABLE|DECK\s+CARGO|"
    r"IN\s+NO\s+EVENT\s+SHALL|RECEIVED\s+BY\s+THE\s+CARRIER\s+IN\s+APPARENT)\b",
    re.I,
)
_FREIGHT_LINE_RE = re.compile(
    r"\b(?:OCEAN\s+FREIGHT|BAF|CAF|THC|TERMINAL\s+HANDLING|DOCUMENTATION\s+FEE|"
    r"SEAL\s+FEE|ISPS|DEMURRAGE|DETENTION|SURCHARGE|FREIGHT\s+CHARGES|"
    r"REVENUE\s+TONS|BASIS|RATE|PREPAID|COLLECT|CURRENCY|USD|EUR|AED|SAR|EGP|"
    r"CHARGES\s+CODE|PAYABLE\s+AT|EXCHANGE\s+RATE)\b",
    re.I,
)
_CTR_TABLE_HEADER_RE = re.compile(
    r"\b(?:CONTAINER\s*(?:NO|NUM|NUMBER|LIST|DETAILS|SIZE|TYPE)|SEAL\s*(?:NO|NUMBER)|"
    r"TARE\s*WEIGHT|VGM|EQUIPMENT\s*NO|40'?HC|20'?GP|40'?DV|20'?DV|40'?RH|45'?HC)\b",
    re.I,
)
_END_MARKER_RE = re.compile(
    r"\b(?:END\s+OF\s+(?:BILL\s+OF\s+LADING|ATTACHMENT|RIDER|MANIFEST|DESCRIPTION|"
    r"CONTINUATION)|ABOVE\s+PARTICULARS|PARTICULARS\s+ABOVE\s+DECLARED|"
    r"CONTINUED\s+ON\s+NEXT\s+PAGE|TO\s+BE\s+CONTINUED)\b",
    re.I,
)
_CONT_BANNER_RE = re.compile(
    r"\b(?:TERMS\s+AND\s+CONDITIONS|STANDARD\s+(?:TRADING\s+)?CONDITIONS|"
    r"CONTINUATION\s+SHEET|ATTACHMENT\s+SHEET|RIDER\s+SHEET|"
    r"FREIGHT\s+(?:SCHEDULE|MANIFEST|STATEMENT)|CONTAINER\s+(?:LIST|MANIFEST|ATTACHMENT))\b",
    re.I,
)
_CARGO_HDR_ANY_RE = re.compile(
    r"(?:MARKS\s*(?:&|AND)\s*NO|NO\.?\s*(?:&|AND)?\s*(?:KIND\s+OF\s+)?PKG|"
    r"DESCRIPTION\s+OF\s+(?:GOODS|PACKAGES|CARGO)|GROSS\s+WEIGHT|MEASUREMENT)",
    re.I,
)


def _detect_two_column_split(
    body_items: list[tuple[tuple[float, float, float, float], str]],
) -> tuple[bool, float]:
    """Detect clean two-column layout (dominant in 82% of real `legal_terms` pages)."""
    if len(body_items) < 12:
        return False, 0.50

    best_g = 0.50
    best_score = -1e9
    best_lr = (0, 0, 0)
    for gx in np.linspace(0.42, 0.58, 17):
        g = float(gx)
        left_n = sum(1 for b, _ in body_items if b[2] <= g + 0.015)
        right_n = sum(1 for b, _ in body_items if b[0] >= g - 0.015)
        cross_n = sum(1 for b, _ in body_items if b[0] < g - 0.015 and b[2] > g + 0.015)
        if left_n >= 6 and right_n >= 6:
            score = min(left_n, right_n) - 3.0 * cross_n - 5.0 * abs(g - 0.50)
            if score > best_score:
                best_score = score
                best_g = g
                best_lr = (left_n, right_n, cross_n)

    left_n, right_n, cross_n = best_lr
    total = max(len(body_items), 1)
    # Require strong bilateral column balance and low cross-gutter spanning.
    is_two_col = (
        left_n >= 8
        and right_n >= 8
        and (left_n + right_n) / total >= 0.72
        and cross_n / total <= 0.16
        and min(left_n, right_n) / max(left_n, right_n, 1) >= 0.30
    )
    return is_two_col, round(best_g, 4)


def classify_continuation_archetype(
    page: PaddlePage,
    *,
    target: Mapping[str, Any] | None = None,
) -> RiderArchetype:
    """Classify a continuation page (`page_index >= 1`) into one of 8 empirical archetypes."""
    pw, ph = float(page.width), float(page.height)
    items = [(_norm_box(r, pw, ph), str(r.text or "").strip()) for r in page.regions]
    items = [(b, t) for b, t in items if t]
    n_reg = len(items)
    if n_reg <= 10:
        return "sparse_overflow"

    full_text = " ".join(t for _, t in items)
    body_items = [(b, t) for b, t in items if 0.08 <= 0.5 * (b[1] + b[3]) <= 0.94]

    n_legal = len(_LEGAL_CLAUSE_RE.findall(full_text))
    n_ctrs = len({re.sub(r"\s+", "", m.upper()) for m in _ISO_CTR_RE.findall(full_text)})
    n_freight = sum(1 for _, t in items if _FREIGHT_LINE_RE.search(t))
    n_weights = len(_WEIGHT_VAL_RE.findall(full_text))
    n_pkgs = len(_PKG_VAL_RE.findall(full_text))
    n_vols = len(_VOL_VAL_RE.findall(full_text))
    n_party_caps = sum(
        1
        for _, t in items
        if _SHIPPER_CAP_RE.search(t) or _CONSIGNEE_CAP_RE.search(t) or _NOTIFY_CAP_RE.search(t)
    )
    n_cargo_hdrs = sum(
        1 for _, t in items if _CARGO_HDR_ANY_RE.search(t) or _CARGO_BANNER_RE.search(t)
    )
    n_ctr_hdrs = sum(1 for _, t in items if _CTR_TABLE_HEADER_RE.search(t))
    avg_chars = float(np.mean([len(t) for _, t in body_items])) if body_items else 0.0
    is_two_col, _ = _detect_two_column_split(body_items)

    # 1. Legal Terms & Conditions (dense boilerplate, frequently 2-column, zero containers/cargo).
    if (
        (n_legal >= 3 and n_ctrs == 0 and n_weights <= 1)
        or (is_two_col and n_reg >= 40 and n_ctrs == 0 and n_legal >= 1 and avg_chars >= 28.0)
        or (n_legal >= 6 and n_ctrs <= 1)
    ):
        return "legal_terms"

    # 2. Freight & Charges Schedule (heavy freight tariff terminology, low container count).
    if n_freight >= 6 and n_ctrs <= 1 and n_pkgs <= 2 and (n_freight / max(n_reg, 1)) >= 0.14:
        return "freight_schedule"

    # 3. Dedicated Container List vs Tabular Container+Cargo Continuation.
    if n_ctrs >= 3 or (n_ctrs >= 2 and n_ctr_hdrs >= 2):
        if n_pkgs + n_weights + n_vols >= 3 or n_cargo_hdrs >= 2:
            return "tabular_ctr_cargo"
        return "container_list"

    # 4. Party + Cargo Continuation (repeats shipper/consignee/notify blocks alongside cargo).
    if n_party_caps >= 2 and (n_cargo_hdrs >= 1 or n_weights >= 1 or n_pkgs >= 1 or n_ctrs >= 1):
        return "party_cargo_cont"

    # 5. Sparse Overflow (very few non-header lines).
    if n_reg <= 18 and n_ctrs == 0 and n_freight < 4 and n_legal < 2:
        return "sparse_overflow"

    # 6. Goods Description Continuation (standard multi-line cargo/HS/marks continuation).
    if n_cargo_hdrs >= 1 or n_weights >= 1 or n_pkgs >= 1 or n_vols >= 1 or n_ctrs >= 1:
        return "goods_desc_cont"

    # If target cargo descriptions match text on this page, classify as goods_desc_cont.
    if target:
        for g in target.get("goodsItemDetails") or []:
            if isinstance(g, dict) and isinstance(g.get("description"), str):
                tok = g["description"].strip()[:18].lower()
                if len(tok) >= 6 and tok in full_text.lower():
                    return "goods_desc_cont"

    return "mixed_continuation"


def _assign_continuation_slots(
    page: PaddlePage,
    archetype: RiderArchetype,
) -> tuple[
    dict[str, list[tuple[tuple[float, float, float, float], str]]],
    bool,
    float,
]:
    """Assign every OCR region on a continuation page into the 14 fine continuation slots."""
    pw, ph = float(page.width), float(page.height)
    all_items = [(_norm_box(r, pw, ph), str(r.text or "").strip()) for r in page.regions]
    all_items = [(b, t) for b, t in all_items if t]

    assigned: dict[str, list[tuple[tuple[float, float, float, float], str]]] = {
        s: [] for s in CONT_SLOT_NAMES
    }
    if not all_items:
        return assigned, False, 0.50

    body_candidates: list[tuple[tuple[float, float, float, float], str]] = []

    # Pass 1: Detect clear header-repeat slots (top band y < 0.25) and footer slots (y > 0.72).
    for b, t in all_items:
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])

        # Page number indicator can appear in top header or bottom footer margin.
        if (cy <= 0.16 or cy >= 0.88) and _PAGE_NUM_RE.search(t):
            assigned["page_num_indicator"].append((b, t))
            continue

        # Top repeat header band (y < 0.26).
        if cy <= 0.26:
            if cy <= 0.14 and _BL_CAP_RE.search(t):
                assigned["bl_number_repeat"].append((b, t))
                continue
            if cy <= 0.13 and (_TITLE_RE.search(t) or _CONT_BANNER_RE.search(t)):
                assigned["header_banner_repeat"].append((b, t))
                continue
            if _SHIPPER_CAP_RE.search(t) or _CONSIGNEE_CAP_RE.search(t) or _NOTIFY_CAP_RE.search(t):
                assigned["party_repeat_header"].append((b, t))
                continue
            if _ROUTE_CAP_RE.search(t):
                assigned["vessel_route_repeat"].append((b, t))
                continue

        # Cargo column headers (typically y in [0.06, 0.42]).
        if 0.05 <= cy <= 0.44 and (
            _CARGO_HDR_ANY_RE.search(t)
            or _CARGO_BANNER_RE.search(t)
            or _CARGO_COL_HEADER_RE.match(t.strip())
        ):
            assigned["cargo_col_headers"].append((b, t))
            continue

        # Bottom footer band (y >= 0.72).
        if cy >= 0.72:
            if _SIGNATURE_CAP_RE.search(t):
                assigned["signature_stamp"].append((b, t))
                continue
            if _PLACE_ISSUE_CAP_RE.search(t) or _ISSUE_SOB_DATE_CAP_RE.search(t):
                assigned["place_date_issue"].append((b, t))
                continue
            if _TOTALS_CAP_RE.search(t) or _END_MARKER_RE.search(t):
                assigned["totals_or_end_marker"].append((b, t))
                continue

        # Mid-page totals / end-of-continuation markers (y >= 0.45).
        if cy >= 0.45 and (_END_MARKER_RE.search(t) or _TOTALS_CAP_RE.search(t)):
            assigned["totals_or_end_marker"].append((b, t))
            continue

        body_candidates.append((b, t))

    # Attach short value lines sitting right below top header repeat captions (e.g., B/L number
    # value directly beneath "B/L NO." or vessel name right under "VESSEL/VOYAGE").
    still_body: list[tuple[tuple[float, float, float, float], str]] = []
    hdr_anchors: dict[str, list[tuple[float, float]]] = {
        sname: [(0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])) for b, _ in assigned[sname]]
        for sname in (
            "bl_number_repeat",
            "party_repeat_header",
            "vessel_route_repeat",
            "header_banner_repeat",
        )
    }
    for b, t in body_candidates:
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        if cy <= 0.24 and not _ISO_CTR_RE.search(t) and not _LEGAL_CLAUSE_RE.search(t):
            best_h: str | None = None
            best_d = 1e9
            for sname, pts in hdr_anchors.items():
                for ax, ay in pts:
                    dy = cy - ay
                    dx = abs(cx - ax)
                    if -0.006 <= dy <= 0.048 and dx <= 0.22:
                        d = max(0.0, dy) * 2.0 + dx * 0.6
                        if d < best_d:
                            best_d = d
                            best_h = sname
            if best_h is not None and best_d < 0.16:
                assigned[best_h].append((b, t))
                continue
        still_body.append((b, t))

    # Detect two-column split on the body items (dominant on legal_terms pages).
    is_two_col, gutter_x = _detect_two_column_split(still_body)

    # Pass 2: Route remaining body items according to archetype + content signals.
    if archetype == "legal_terms":
        for b, t in still_body:
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            if is_two_col and cy <= 0.10 and b[0] < gutter_x - 0.05 and b[2] > gutter_x + 0.05:
                assigned["header_banner_repeat"].append((b, t))
            elif is_two_col and cx >= gutter_x:
                assigned["legal_clauses_col2"].append((b, t))
            else:
                assigned["legal_clauses_col1"].append((b, t))
    elif archetype == "freight_schedule":
        for b, t in still_body:
            if _LEGAL_CLAUSE_RE.search(t):
                assigned["legal_clauses_col1"].append((b, t))
            else:
                assigned["freight_tariff_table"].append((b, t))
    elif archetype == "container_list":
        for b, t in still_body:
            if _FREIGHT_TERMS_CAP_RE.search(t) or (
                _FREIGHT_LINE_RE.search(t) and not _ISO_CTR_RE.search(t)
            ):
                assigned["freight_tariff_table"].append((b, t))
            else:
                assigned["container_list_block"].append((b, t))
    else:
        # Cargo / tabular_ctr_cargo / party_cargo_cont / mixed / sparse_overflow:
        # Separate explicit container rows, freight rows, and legal boilerplate cleanly from
        # general goods description body.
        ctr_ys = [
            0.5 * (b[1] + b[3])
            for b, t in still_body
            if _ISO_CTR_RE.search(t) or _CTR_TABLE_HEADER_RE.search(t)
        ]
        ctr_y_min = min(ctr_ys) - 0.012 if ctr_ys else 2.0
        ctr_y_max = max(ctr_ys) + 0.025 if ctr_ys else -1.0

        for b, t in still_body:
            cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
            if _LEGAL_CLAUSE_RE.search(t):
                if is_two_col and cx >= gutter_x:
                    assigned["legal_clauses_col2"].append((b, t))
                else:
                    assigned["legal_clauses_col1"].append((b, t))
            elif _FREIGHT_TERMS_CAP_RE.search(t) or (
                _FREIGHT_LINE_RE.search(t)
                and not _ISO_CTR_RE.search(t)
                and not _WEIGHT_VAL_RE.search(t)
                and not _PKG_VAL_RE.search(t)
            ):
                assigned["freight_tariff_table"].append((b, t))
            elif (
                _ISO_CTR_RE.search(t)
                or _CTR_TABLE_HEADER_RE.search(t)
                or (
                    archetype == "tabular_ctr_cargo"
                    and ctr_y_min <= cy <= ctr_y_max
                    and cx <= 0.45
                )
            ):
                assigned["container_list_block"].append((b, t))
            else:
                assigned["cargo_goods_body"].append((b, t))

    return assigned, is_two_col, gutter_x


def extract_continuation_blueprint(
    rec: Mapping[str, Any],
    *,
    page_index: int,
    p0_blueprint: MacroLayoutBlueprint,
    prev_summary: PrevPageSummary,
    label_source: LabelSource,
    blueprint_id: str | None = None,
    visual_form: VisualFormStructure | None = None,
) -> ContinuationPageBlueprint:
    """Extract a validated 14-slot `ContinuationPageBlueprint` from page `page_index >= 1`."""
    pages = pages_from_record(rec)
    total_pages = min(MAX_TOTAL_PAGES, len(pages))
    if not (1 <= page_index < total_pages):
        raise ValueError(
            f"page_index={page_index} out of bounds for total_pages={total_pages} "
            f"(doc={rec.get('documentId')!r})"
        )
    page = pages[page_index]
    pw, ph = float(page.width), float(page.height)
    aspect = float(_clamp(pw / max(ph, 1.0), 0.50, 1.50))

    raw_target = rec.get("target") or {}
    target = (
        dict(raw_target["documentPatch"])
        if isinstance(raw_target, dict) and "documentPatch" in raw_target
        else (dict(raw_target) if isinstance(raw_target, dict) else {})
    )
    archetype = classify_continuation_archetype(page, target=target)
    assigned, is_two_col, gutter_x = _assign_continuation_slots(page, archetype)
    visual_cells = visual_form.cells if visual_form is not None else ()

    slots: dict[str, MacroZoneBox] = {
        sname: _zone_box_from_items(assigned[sname], visual_cells, compact_fine_slot=True)
        for sname in CONT_SLOT_NAMES
    }

    cargo_body_all = assigned["cargo_goods_body"] + assigned["container_list_block"]
    cargo_cols = _extract_cargo_columns(assigned["cargo_col_headers"], cargo_body_all, visual_form)

    # Page-level margins & typography directly from OCR regions on page `k`.
    all_boxes = [_norm_box(r, pw, ph) for r in page.regions if str(r.text or "").strip()]
    if all_boxes:
        left_m = _clamp(min(b[0] for b in all_boxes), 0.0, 0.45)
        right_m = _clamp(max(b[2] for b in all_boxes), 0.55, 1.0)
        top_m = _clamp(min(b[1] for b in all_boxes), 0.0, 0.45)
        bot_m = _clamp(max(b[3] for b in all_boxes), 0.55, 1.0)
        hs = [max(0.004, b[3] - b[1]) for b in all_boxes]
        med_fh = float(_clamp(float(np.median(hs)), 0.003, 0.060))
        ys_mid = sorted(0.5 * (b[1] + b[3]) for b in all_boxes)
        distinct_ys: list[float] = []
        for y in ys_mid:
            if not distinct_ys or (y - distinct_ys[-1]) >= 0.45 * med_fh:
                distinct_ys.append(y)
        if len(distinct_ys) >= 2:
            diffs = [distinct_ys[i + 1] - distinct_ys[i] for i in range(len(distinct_ys) - 1)]
            med_lp = float(_clamp(float(np.median(diffs)), med_fh * 1.05, 0.090))
        else:
            med_lp = float(_clamp(med_fh * 1.35, 0.004, 0.090))
    else:
        left_m, right_m, top_m, bot_m = 0.04, 0.96, 0.03, 0.95
        med_fh, med_lp = 0.0105, 0.0145

    p0_style = Page0StyleSummary.from_page0_blueprint(p0_blueprint)
    cond = ContinuationPageCondition(
        doc_condition=p0_blueprint.condition,
        archetype=archetype,
        page_index=page_index,
        total_pages=total_pages,
        p0_style=p0_style,
        prev_summary=prev_summary,
    )
    doc_id = str(rec.get("documentId") or p0_blueprint.source_document_id)
    raw_cbp = ContinuationPageBlueprint(
        blueprint_id=blueprint_id or f"cbp_{label_source}_{doc_id}_p{page_index}",
        source_document_id=doc_id,
        page_index=page_index,
        total_pages=total_pages,
        label_source=label_source,
        page_aspect_ratio=round(aspect, 4),
        condition=cond,
        slots=slots,
        cargo_columns=cargo_cols,
        left_margin=round(left_m, 4),
        right_margin=round(right_m, 4),
        top_margin=round(top_m, 4),
        bottom_margin=round(bot_m, 4),
        median_font_h=round(med_fh, 5),
        median_line_pitch=round(med_lp, 5),
        n_regions=min(500, len(all_boxes)),
        is_two_column=bool(
            is_two_col
            or (slots["legal_clauses_col1"].present and slots["legal_clauses_col2"].present)
        ),
        gutter_x=round(_clamp(gutter_x, 0.25, 0.75), 4),
        visual_cell_count=len(visual_cells),
    )
    return project_continuation_blueprint(raw_cbp)


def extract_document_continuation_blueprints(
    rec: Mapping[str, Any],
    p0_blueprint: MacroLayoutBlueprint,
    *,
    label_source: LabelSource,
    rasters_roots: tuple[Path, ...] = (),
    raster_id_map: Mapping[str, str] | None = None,
) -> list[ContinuationPageBlueprint]:
    """Extract ordered `[p1..p_{N-1}]` continuation blueprints autoregressively for one document."""
    pages = pages_from_record(rec)
    total_pages = min(MAX_TOTAL_PAGES, len(pages))
    if total_pages < 2:
        return []

    doc_id = str(rec.get("documentId") or p0_blueprint.source_document_id)
    raster_id = raster_id_map.get(doc_id, doc_id) if raster_id_map is not None else doc_id

    prev_summary = PrevPageSummary.from_page0_blueprint(p0_blueprint)
    out: list[ContinuationPageBlueprint] = []
    for p_idx in range(1, total_pages):
        visual_form: VisualFormStructure | None = None
        if rasters_roots:
            png_name = f"{p_idx + 1:06d}.png"
            candidate_png = _resolve_raster_path(rasters_roots, raster_id, png_name)
            if candidate_png is not None:
                visual_form = detect_ruled_form_cells(
                    candidate_png,
                    ocr_regions=list(pages[p_idx].regions),
                    page_w=float(pages[p_idx].width),
                    page_h=float(pages[p_idx].height),
                )
        cbp = extract_continuation_blueprint(
            rec,
            page_index=p_idx,
            p0_blueprint=p0_blueprint,
            prev_summary=prev_summary,
            label_source=label_source,
            visual_form=visual_form,
        )
        out.append(cbp)
        prev_summary = PrevPageSummary.from_continuation_blueprint(cbp)
    return out


def extract_dataset_continuation_blueprints(
    records: Sequence[Mapping[str, Any]],
    p0_blueprints: Sequence[MacroLayoutBlueprint],
    *,
    label_source: LabelSource,
    rasters_root: Path | Sequence[Path] | None = None,
    raster_id_map: Mapping[str, str] | None = None,
    max_workers: int | None = None,
) -> list[ContinuationPageBlueprint]:
    """Batch-extract continuation blueprints for all multi-page records in parallel."""
    if len(records) != len(p0_blueprints):
        raise ValueError(
            f"records ({len(records)}) and p0_blueprints ({len(p0_blueprints)}) must align 1-to-1"
        )
    if not records:
        return []

    if rasters_root is None:
        rasters_roots: tuple[Path, ...] = ()
    elif isinstance(rasters_root, Path):
        rasters_roots = (rasters_root,)
    else:
        rasters_roots = tuple(rasters_root)

    pairs = [
        (rec, p0)
        for rec, p0 in zip(records, p0_blueprints, strict=True)
        if len(rec.get("pages") or []) >= 2
    ]
    if not pairs:
        return []

    workers = (
        max_workers if max_workers is not None else min(8, max(1, os.cpu_count() or 4))
    )
    if workers <= 1 or len(pairs) < 8 or not rasters_roots:
        nested = [
            extract_document_continuation_blueprints(
                rec,
                p0,
                label_source=label_source,
                rasters_roots=rasters_roots,
                raster_id_map=raster_id_map,
            )
            for rec, p0 in pairs
        ]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            nested = list(
                pool.map(
                    lambda pair: extract_document_continuation_blueprints(
                        pair[0],
                        pair[1],
                        label_source=label_source,
                        rasters_roots=rasters_roots,
                        raster_id_map=raster_id_map,
                    ),
                    pairs,
                )
            )

    return [cbp for doc_list in nested for cbp in doc_list]
