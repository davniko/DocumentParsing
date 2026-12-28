"""Calibrated Vector Executor for Layer 2 Reverse-KIE `ClerkExecutionPlan`.

Renders `(BlankPageGeometry, ClerkExecutionPlan, R35Target) -> VectorDocumentSpec` with:
  - Empirically calibrated clerk typography (`7.4-8.2 pt` -> real `h03≈65% / h04≈30%` height bins)
  - Exact AFM glyph-width wrapping (`fit_text_into_box`), `below_caption` & `inline_beside_caption`
  - True 2D cargo geometry: `columnar_row`, `span_band` (with automatic interior vertical-rule
    clipping), lossless `equipment_table` interpolation from `R35Target`, and `bottom_pinned` blocks
  - Fit-first 1-page packing with graceful stepdown (`7.8 -> 7.2 -> 6.8 pt`) before rider overflow
  - Authentic `hybrid_rider` continuation sheets with repeated headers & strictly post-pagination
    `SEE ATTACHED` / `PAGE k OF N` markers
  - Loud geometric verification (`validate_page_geometry`) with zero overlapping text lines.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from document_ocr.synthesis.flow_v8.clerk_v2.auditor import (
    extract_container_parts_from_target,
    format_container_row_from_target,
)
from document_ocr.synthesis.flow_v8.clerk_v2.real_projector import (
    BlankColumnGeom,
    BlankPageGeometry,
    BlankRegionGeom,
)
from document_ocr.synthesis.flow_v8.clerk_v2.schema import (
    CargoBlock,
    CellEntry,
    ClerkExecutionPlan,
    TextAlign,
)
from document_ocr.synthesis.flow_v8.evidence_gate import _ISSUE_DATE_CUE_RE
from document_ocr.synthesis.vector_pdf._font_widths import (
    compute_horizontal_scale_tz,
    estimate_text_width_pt,
)
from document_ocr.synthesis.vector_pdf.metrics import fit_text_into_box
from document_ocr.synthesis.vector_pdf.renderer import (
    is_winansi_encodable,
    normalize_winansi_text,
)
from document_ocr.synthesis.vector_pdf.schema import (
    BorderWeight,
    PdfFontFamily,
    RegionBorders,
    VectorDocumentSpec,
    VectorPageSpec,
    VectorRect,
    VectorRule,
    VectorTextLine,
    validate_page_geometry,
)


@dataclass(frozen=True, slots=True)
class ExecutionResult:
    """Output of `execute_clerk_plan` including exact pagination and fit telemetry."""

    doc_spec: VectorDocumentSpec
    page_count: int
    overflow_occurred: bool
    used_cargo_font_pt: float
    bottom_pinned_placed: int
    cover_text_lines: int
    total_text_lines: int


@dataclass(frozen=True, slots=True)
class _RiderRow:
    """One structured item queued for continuation rider or tabular Container Manifest pages."""

    kind: Literal["container", "text"]
    cid: str = ""
    size_type: str = ""
    seals: tuple[str, ...] = ()
    pkg_text: str = ""
    remarks: tuple[str, ...] = ()
    s0: int = 0
    s1: int = 0
    align: TextAlign = "left"
    text: str = ""


_ATOMIC_SINGLE_LINE_ROLES: frozenset[str] = frozenset(
    {
        "bl_number",
        "booking_ref",
        "issue_date",
        "date_of_issue",
        "on_board_date",
        "num_originals",
        "scac_code",
        "page_number",
    }
)

_COMPACT_FIT_ROLES: frozenset[str] = frozenset(
    {
        "port_loading",
        "port_discharge",
        "place_receipt",
        "place_delivery",
        "final_dest",
        "vessel_voyage",
        "vessel_only",
        "voyage_only",
        "issue_place_date",
    }
)

_DATE_ROLES: frozenset[str] = frozenset(
    {
        "issue_place_date",
        "issue_date",
        "date_of_issue",
        "place_of_issue",
        "place_issue",
        "on_board_date",
    }
)

_OVERFLOW_ROLE_LABELS: Mapping[str, str] = {
    "issue_place_date": "DATE OF ISSUE",
    "issue_date": "DATE OF ISSUE",
    "date_of_issue": "DATE OF ISSUE",
    "place_of_issue": "PLACE OF ISSUE",
    "place_issue": "PLACE OF ISSUE",
    "on_board_date": "SHIPPED ON BOARD",
}


def _resolve_container_pkg_noun(r35_target: Mapping[str, Any] | None) -> str:
    """Return safe package noun for per-container split counts (neutral `'PKGS'` for mixed additive families)."""
    fams: list[str] = []
    for g in (r35_target or {}).get("goodsItemDetails") or []:
        if not isinstance(g, Mapping):
            continue
        for p in g.get("numberAndTypeOfPackages") or []:
            if isinstance(p, Mapping) and p.get("packageFamily"):
                fams.append(str(p["packageFamily"]).strip().upper())
    unique_fams = {f for f in fams if f}
    if len(unique_fams) == 1:
        fam = next(iter(unique_fams))
        if fam not in ("PACKAGE", "OTHER_PACKAGE_TYPE"):
            return fam.replace("_", " ") + "S"
    return "PKGS"


def _make_container_rider_row(
    container: Mapping[str, Any],
    plan: ClerkExecutionPlan,
    placement_qty: int | None,
    pkg_noun: str,
) -> _RiderRow:
    cid, sz_str, seals, pkg_text, remarks = extract_container_parts_from_target(
        container,
        plan,
        placement_qty=placement_qty,
        pkg_noun=pkg_noun,
    )
    return _RiderRow(
        kind="container",
        cid=cid,
        size_type=sz_str,
        seals=seals,
        pkg_text=pkg_text,
        remarks=remarks,
    )


def _pick_clerk_font_family(seed: int) -> tuple[PdfFontFamily, PdfFontFamily]:
    """Sample realistic B/L clerk font family calibrated to `extraction-12823` digital train fronts (`43.8%` mono overlay, `52.4%` prop)."""
    rng = random.Random(seed ^ 0x51A7E2)
    choice = rng.choices(
        [("Helvetica", "Helvetica-Bold"), ("Courier", "Courier-Bold"), ("Times-Roman", "Times-Bold")],
        weights=[0.48, 0.44, 0.08],
        k=1,
    )[0]
    return choice


def _pick_entry_font_pt(seed: int) -> float:
    """Sample calibrated real clerk base font size across `extraction-12823` train IQR `[7.1, 8.8] pt` (mode `7.95 pt`)."""
    rng = random.Random(seed ^ 0x9E3779B9)
    return round(rng.triangular(7.10, 8.80, 7.95), 2)


def _role_font_spec(
    role: str,
    base_fs: float,
    font_family: PdfFontFamily,
    bold_family: PdfFontFamily,
    seed: int,
) -> tuple[PdfFontFamily, float]:
    """Apply measured `extraction-12823` within-doc role multipliers (`1.00x` ordinary ERP fields; slight bump on B/L No., originals, signature)."""
    if role == "bl_number":
        use_bold = (seed & 1) == 0
        return (bold_family if use_bold else font_family), min(10.2, round(base_fs * 1.07, 2))
    if role == "num_originals":
        return font_family, min(10.0, round(base_fs * 1.12, 2))
    if role == "signature":
        return font_family, min(10.2, round(base_fs * 1.12, 2))
    return font_family, base_fs


def _clean_text(text: str, *, sanitize_non_winansi: bool = False) -> str:
    if sanitize_non_winansi and not is_winansi_encodable(text):
        # Explicit opt-in ONLY for rendering noisy raw multilingual OCR from real scans in Stage 2.0 round-trip
        kept = "".join(ch if is_winansi_encodable(ch) else " " for ch in text)
        text = " ".join(kept.split())
    return normalize_winansi_text(text).strip()


def _wrap_lines_to_width(
    raw_lines: Sequence[str],
    avail_w_pt: float,
    font_family: PdfFontFamily,
    font_size_pt: float,
    *,
    atomic_tokens: bool = False,
    sanitize_non_winansi: bool = False,
) -> list[str]:
    """Wrap logical input lines strictly to `avail_w_pt` using exact AFM advances."""
    out: list[str] = []
    safe_w = max(14.0, avail_w_pt)
    for raw in raw_lines:
        txt = _clean_text(raw, sanitize_non_winansi=sanitize_non_winansi)
        if not txt:
            continue
        fit = fit_text_into_box(
            txt,
            safe_w,
            1000.0,
            font_family=font_family,
            font_size_pt=font_size_pt,
            min_font_size_pt=font_size_pt,
            atomic_tokens=atomic_tokens,
        )
        out.extend(fit.lines)
    return out


def _make_text_line(
    text: str,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    font_family: PdfFontFamily,
    font_size_pt: float,
    page_w_pt: float,
    align: TextAlign = "left",
    color_rgb: tuple[float, float, float] = (0.06, 0.06, 0.06),
    region_id: str = "",
    min_tz_pct: float = 74.0,
    sanitize_non_winansi: bool = False,
) -> VectorTextLine:
    """Create one physically valid `VectorTextLine` with safe horizontal scale `Tz` if slightly tight."""
    clean = _clean_text(text, sanitize_non_winansi=sanitize_non_winansi)
    bw = max(4.0, (x1 - x0) * page_w_pt)
    nat_w = estimate_text_width_pt(clean, font_family, font_size_pt)
    if nat_w <= bw + 0.2:
        tz = 100.0
    else:
        tz = max(min_tz_pct, min(100.0, compute_horizontal_scale_tz(clean, bw, font_family, font_size_pt)))
    return VectorTextLine(
        text=clean,
        x1=max(0.002, min(0.996, x0)),
        y1=max(0.002, min(0.996, y0)),
        x2=max(0.004, min(0.998, x1)),
        y2=max(0.004, min(0.998, y1)),
        font_family=font_family,
        font_size_pt=round(font_size_pt, 2),
        align=align,
        color_rgb=color_rgb,
        match_box_width_tz=False,
        explicit_tz_pct=round(tz, 1),
        region_id=region_id,
    )


def _rects_overlap_y(a_y0: float, a_y1: float, b_y0: float, b_y1: float, tol: float = 0.0005) -> bool:
    return min(a_y1, b_y1) - max(a_y0, b_y0) > tol


def _rects_overlap(
    a: tuple[float, float, float, float],
    b: tuple[float, float, float, float],
    tol: float = 0.0004,
) -> bool:
    return (min(a[2], b[2]) - max(a[0], b[0]) > tol) and (min(a[3], b[3]) - max(a[1], b[1]) > tol)


def _filter_non_overlapping_lines(
    candidates: Sequence[VectorTextLine],
    existing: Sequence[VectorTextLine],
) -> list[VectorTextLine]:
    """Guarantee strict zero-overlap invariant while preserving reading order."""
    accepted: list[VectorTextLine] = []
    occupied = [(ln.x1, ln.y1, ln.x2, ln.y2) for ln in existing]
    for cand in candidates:
        cb = (cand.x1, cand.y1, cand.x2, cand.y2)
        if cb[2] <= cb[0] + 1e-4 or cb[3] <= cb[1] + 1e-4:
            continue
        if any(_rects_overlap(cb, ob) for ob in occupied):
            continue
        accepted.append(cand)
        occupied.append(cb)
    return accepted


def _expand_cargo_block_lines(
    blk: CargoBlock,
    col_geoms: Sequence[BlankColumnGeom],
    plan: ClerkExecutionPlan,
    r35_target: Mapping[str, Any] | None,
    font_family: PdfFontFamily,
    font_size_pt: float,
    page_w_pt: float,
) -> tuple[str, list[tuple[int, int, TextAlign, list[str]]]]:
    """Expand one `CargoBlock` into wrapped render segments `(col_start, col_end, align, lines)`."""
    n_cols = len(col_geoms)
    pad_pt = 2.4

    if blk.layout_mode == "columnar_row":
        segs: list[tuple[int, int, TextAlign, list[str]]] = []
        for cc in blk.column_cells:
            ci = max(0, min(n_cols - 1, cc.col_idx))
            cg = col_geoms[ci]
            avail_w = max(18.0, (cg.x1 - cg.x0) * page_w_pt - 2.0 * pad_pt)
            wrapped = _wrap_lines_to_width(cc.lines, avail_w, font_family, font_size_pt)
            if wrapped:
                segs.append((ci, ci, cc.align, wrapped))
        return "columnar", segs

    if blk.layout_mode == "span_band":
        s0 = max(0, min(n_cols - 1, blk.span_col_start if blk.span_col_start is not None else 0))
        s1 = max(s0, min(n_cols - 1, blk.span_col_end if blk.span_col_end is not None else n_cols - 1))
        avail_w = max(24.0, (col_geoms[s1].x1 - col_geoms[s0].x0) * page_w_pt - 2.0 * pad_pt)
        wrapped = _wrap_lines_to_width(blk.span_lines, avail_w, font_family, font_size_pt)
        return "span", [(s0, s1, blk.span_align, wrapped)] if wrapped else []

    # equipment_table: lossless interpolation from authoritative R35Target
    et = blk.equipment_table
    assert et is not None
    s0 = max(0, min(n_cols - 1, et.span_col_start))
    s1 = max(s0, min(n_cols - 1, et.span_col_end if et.span_col_end >= s0 else n_cols - 1))
    avail_w = max(40.0, (col_geoms[s1].x1 - col_geoms[s0].x0) * page_w_pt - 2.0 * pad_pt)

    containers = list((r35_target or {}).get("containerInformation") or [])
    placements: dict[str, int] = {}
    pkg_noun = _resolve_container_pkg_noun(r35_target)
    for g in (r35_target or {}).get("goodsItemDetails") or []:
        for pl in g.get("splitGoodsPlacement") or []:
            eid = str(pl.get("equipmentIdentifier") or "").upper()
            if eid and pl.get("packageQuantity") is not None:
                placements[eid] = int(pl["packageQuantity"])

    raw_rows: list[str] = []
    if et.header_line.strip():
        raw_rows.append(et.header_line.strip())
    idxs = et.container_indices if et.container_indices else list(range(len(containers)))
    for ci in idxs:
        if 0 <= ci < len(containers):
            c = containers[ci]
            eid = str(c.get("equipmentIdentifier") or "").upper()
            raw_rows.append(
                format_container_row_from_target(
                    c,
                    plan,
                    placements.get(eid) if et.include_packages else None,
                    pkg_noun=pkg_noun,
                )
            )
    if et.include_totals_row and len(idxs) >= 2:
        raw_rows.append(f"{et.totals_prefix} {len(idxs)} CONTAINERS")
    wrapped = _wrap_lines_to_width(raw_rows, avail_w, font_family, font_size_pt)
    return "span", [(s0, s1, "left", wrapped)] if wrapped else []


def _clip_vertical_divider(
    x: float,
    y_start: float,
    y_end: float,
    blocked_intervals: Sequence[tuple[float, float]],
    weight: BorderWeight = "hairline",
) -> list[VectorRule]:
    """Emit vertical column-divider segments clipped cleanly around any span_band y-intervals."""
    if y_end - y_start < 0.004:
        return []
    merged: list[tuple[float, float]] = []
    for by0, by1 in sorted(blocked_intervals):
        if by1 <= y_start or by0 >= y_end:
            continue
        c0 = max(y_start, by0 - 0.002)
        c1 = min(y_end, by1 + 0.002)
        if merged and c0 <= merged[-1][1] + 0.001:
            merged[-1] = (merged[-1][0], max(merged[-1][1], c1))
        else:
            merged.append((c0, c1))

    rules: list[VectorRule] = []
    cur = y_start
    for by0, by1 in merged:
        if by0 - cur >= 0.006:
            rules.append(VectorRule(x1=x, y1=cur, x2=x, y2=by0, weight=weight))
        cur = max(cur, by1)
    if y_end - cur >= 0.006:
        rules.append(VectorRule(x1=x, y1=cur, x2=x, y2=y_end, weight=weight))
    return rules


def _place_region_entry(
    region: BlankRegionGeom,
    entry: CellEntry,
    *,
    font_family: PdfFontFamily,
    entry_fs_pt: float,
    page_w_pt: float,
    page_h_pt: float,
) -> tuple[list[VectorTextLine], list[str]]:
    """Place typed lines cleanly inside a bounded cover box, returning `(placed_lines, overflow_lines)` (zero silent drops)."""
    if not entry.lines:
        return [], []
    x0, y0, x1, y1 = region.box
    pad_x = 3.8 / page_w_pt
    pad_y = 2.4 / page_h_pt

    has_cap = bool(region.static_spans) or (region.caption_bottom_y > y0 + 1e-4)
    cap_y = region.caption_bottom_y + 1.8 / page_h_pt if has_cap else y0 + pad_y
    below_avail_h_pt = (y1 - pad_y - cap_y) * page_h_pt
    inline_avail_w_pt = (x1 - pad_x - (region.caption_right_x + 4.0 / page_w_pt)) * page_w_pt

    is_atomic = region.semantic_role in _ATOMIC_SINGLE_LINE_ROLES
    is_date_role = region.semantic_role in _DATE_ROLES
    min_tz = 60.0 if (is_atomic or region.semantic_role in _COMPACT_FIT_ROLES) else 74.0

    use_inline = (
        entry.anchor_mode == "inline_beside_caption"
        and region.allows_inline_beside_caption
        and has_cap
        and inline_avail_w_pt >= 38.0
    )
    # Auto-drop from inline to full-width below_caption if inline slot would wrap a short single line across 2+ narrow lines!
    if use_inline and below_avail_h_pt >= 8.0:
        inline_wrapped = _wrap_lines_to_width(
            entry.lines,
            inline_avail_w_pt,
            font_family,
            min(entry_fs_pt, 7.2),
            atomic_tokens=is_atomic,
        )
        full_wrapped = _wrap_lines_to_width(
            entry.lines,
            max(14.0, (x1 - x0 - 2.0 * pad_x) * page_w_pt),
            font_family,
            entry_fs_pt,
            atomic_tokens=is_atomic,
        )
        if len(inline_wrapped) > len(full_wrapped):
            use_inline = False
    # Conversely, if below_caption has < 6.5pt vertical room below caption (short 1-line box), never clamp upward onto the caption!
    if (not use_inline) and has_cap and below_avail_h_pt < 6.5 and inline_avail_w_pt >= 28.0:
        use_inline = True

    if use_inline:
        tx0 = min(x1 - 24.0 / page_w_pt, region.caption_right_x + 4.0 / page_w_pt)
        tx1 = x1 - pad_x
        ty0 = max(y0 + pad_y, region.static_spans[0].box[1]) if region.static_spans else (y0 + pad_y)
    else:
        tx0 = x0 + pad_x
        tx1 = x1 - pad_x
        ty0 = min(y1 - 6.0 / page_h_pt, max(y0 + pad_y, cap_y))

    ty1 = y1 - pad_y
    avail_w_pt = max(14.0, (tx1 - tx0) * page_w_pt)
    avail_h_pt = max(6.5, (ty1 - ty0) * page_h_pt)

    # Degenerate narrow sliver box (< 54pt wide) cannot legibly hold a full date without mangling word-by-word:
    # spill the intact date cleanly to cargo overflow instead!
    if is_date_role and avail_w_pt < 54.0:
        joined_d = _clean_text(" ".join(entry.lines))
        return [], ([joined_d] if joined_d else [])

    # Calibrated real ERP typography: prefer real 1.18x line pitch (`med 9.36pt`), stepping down gently if box is tight
    chosen_fs = entry_fs_pt
    chosen_pitch_mult = 1.18
    wrapped: list[str] = []
    for fs_cand, pitch_mult in (
        (entry_fs_pt, 1.18),
        (entry_fs_pt, 1.10),
        (max(7.0, entry_fs_pt - 0.7), 1.08),
        (max(6.2, entry_fs_pt - 1.5), 1.06),
        (5.6, 1.04),
    ):
        lines_cand = _wrap_lines_to_width(
            entry.lines,
            avail_w_pt,
            font_family,
            fs_cand,
            atomic_tokens=is_atomic,
        )
        pitch_pt = fs_cand * pitch_mult
        req_h_pt = fs_cand * 1.02 + max(0, len(lines_cand) - 1) * pitch_pt
        chosen_fs = fs_cand
        chosen_pitch_mult = pitch_mult
        wrapped = lines_cand
        if req_h_pt <= avail_h_pt + 0.4:
            break

    # B/L number is an atomic cover identifier — never split or spill a single-line B/L into overflow!
    if region.semantic_role == "bl_number" and len(entry.lines) == 1 and len(wrapped) > 1:
        cleaned_bl = _clean_text(entry.lines[0])
        if cleaned_bl:
            wrapped = [cleaned_bl]
            min_tz = 55.0

    line_h_norm = (chosen_fs * 1.02) / page_h_pt
    pitch_norm = (chosen_fs * chosen_pitch_mult) / page_h_pt

    placed: list[VectorTextLine] = []
    overflow: list[str] = []
    cur_y = ty0
    for li, txt in enumerate(wrapped):
        if li > 0 and cur_y + line_h_norm > ty1 + 0.002:
            overflow.extend(wrapped[li:])
            break
        ly0 = cur_y
        ly1 = min(ty1, cur_y + line_h_norm)
        if ly1 - ly0 < 3.5 / page_h_pt:
            overflow.extend(wrapped[li:])
            break
        placed.append(
            _make_text_line(
                txt,
                tx0,
                ly0,
                tx1,
                ly1,
                font_family=font_family,
                font_size_pt=chosen_fs,
                page_w_pt=page_w_pt,
                align=entry.align,
                region_id=region.region_id,
                min_tz_pct=min_tz,
            )
        )
        cur_y += pitch_norm

    # Never split a date across cover box + overflow (e.g. 'FEB 13,' in box and '2025' in overflow!):
    # squeeze onto 1 readable line if possible, else spill the ENTIRE intact date cleanly to overflow!
    if is_date_role and overflow:
        joined_d = _clean_text(" ".join(entry.lines))
        if joined_d:
            fit_fs = min(chosen_fs, 6.2)
            nat_w = estimate_text_width_pt(joined_d, font_family, fit_fs)
            if nat_w * 0.58 <= avail_w_pt and (ty1 - ty0) * page_h_pt >= 5.2:
                return [
                    _make_text_line(
                        joined_d,
                        tx0,
                        ty0,
                        tx1,
                        min(ty1, ty0 + (fit_fs * 1.02) / page_h_pt),
                        font_family=font_family,
                        font_size_pt=fit_fs,
                        page_w_pt=page_w_pt,
                        align=entry.align,
                        region_id=region.region_id,
                        min_tz_pct=58.0,
                    )
                ], []
            return [], [joined_d]
    return placed, overflow


def _resolve_rider_col_map(col_geoms: Sequence[BlankColumnGeom]) -> dict[str, int]:
    """Map semantic cargo/manifest column roles onto available column indices."""
    cmap: dict[str, int] = {}
    for idx, cg in enumerate(col_geoms):
        rh = cg.role_hint
        if rh in ("marks", "container") and "marks" not in cmap:
            cmap["marks"] = idx
        elif rh == "equipment_type" and "type" not in cmap:
            cmap["type"] = idx
        elif rh == "seal" and "seal" not in cmap:
            cmap["seal"] = idx
        elif rh == "packages" and "packages" not in cmap:
            cmap["packages"] = idx
        elif rh == "description" and "description" not in cmap:
            cmap["description"] = idx
        elif rh in ("gross_weight", "net_weight", "tare_weight") and "weight" not in cmap:
            cmap["weight"] = idx
        elif rh == "measurement" and "measurement" not in cmap:
            cmap["measurement"] = idx
    if "marks" not in cmap and col_geoms:
        cmap["marks"] = 0
    return cmap


def _layout_container_row_into_columns(
    row: _RiderRow,
    col_geoms: Sequence[BlankColumnGeom],
    *,
    font_family: PdfFontFamily,
    fs_pt: float,
    page_w_pt: float,
) -> list[tuple[int, TextAlign, list[str]]]:
    """Lay out one structured container `_RiderRow` across column cells within one vertical band."""
    if not col_geoms:
        return []
    if len(col_geoms) == 1:
        avail_w = max(24.0, (col_geoms[0].x1 - col_geoms[0].x0) * page_w_pt - 5.0)
        parts = [row.cid, row.size_type, *row.seals, row.pkg_text, *row.remarks]
        flat = "  ".join(p for p in parts if p)
        return [(0, "left", _wrap_lines_to_width([flat], avail_w, font_family, fs_pt, atomic_tokens=True))]

    cmap = _resolve_rider_col_map(col_geoms)
    c_marks = cmap["marks"]
    c_type = cmap.get("type")
    c_seal = cmap.get("seal")
    c_pkg = cmap.get("packages")
    c_desc = cmap.get("description")
    c_wt = cmap.get("weight")

    cell_raw: dict[int, tuple[TextAlign, list[str]]] = {}

    def _add(ci: int, txt: str, align: TextAlign = "left") -> None:
        if not txt.strip():
            return
        if ci not in cell_raw:
            cell_raw[ci] = (align, [txt.strip()])
        else:
            cell_raw[ci][1].append(txt.strip())

    marks_w = max(24.0, (col_geoms[c_marks].x1 - col_geoms[c_marks].x0) * page_w_pt - 5.0)
    if c_type is not None and c_type != c_marks:
        _add(c_marks, row.cid, "left")
        if row.size_type:
            _add(c_type, row.size_type, "center")
    elif row.size_type and estimate_text_width_pt(f"{row.cid} {row.size_type}", font_family, fs_pt) <= marks_w:
        _add(c_marks, f"{row.cid} {row.size_type}", "left")
    else:
        _add(c_marks, row.cid, "left")
        if row.size_type:
            _add(c_marks, row.size_type, "left")

    seal_col = c_seal if c_seal is not None else c_marks
    for sl in row.seals:
        _add(seal_col, sl, "left")

    if row.pkg_text:
        pkg_col = c_pkg if c_pkg is not None else (c_desc if c_desc is not None else c_marks)
        pkg_align: TextAlign = "right" if (c_pkg is not None and pkg_col == c_pkg) else "left"
        _add(pkg_col, row.pkg_text, pkg_align)

    for rm in row.remarks:
        if rm.startswith("VGM ") and c_wt is not None:
            _add(c_wt, rm, "right")
        elif c_desc is not None:
            _add(c_desc, rm, "left")
        else:
            fallback_c = c_wt if c_wt is not None else (len(col_geoms) - 1)
            _add(fallback_c, rm, "right" if fallback_c == c_wt else "left")

    laid_out: list[tuple[int, TextAlign, list[str]]] = []
    for ci in sorted(cell_raw):
        align, raw_ls = cell_raw[ci]
        avail_w = max(18.0, (col_geoms[ci].x1 - col_geoms[ci].x0) * page_w_pt - 5.0)
        wrapped = _wrap_lines_to_width(raw_ls, avail_w, font_family, fs_pt, atomic_tokens=True)
        if wrapped:
            laid_out.append((ci, align, wrapped))
    return laid_out


def _build_layer1c_rider_page(
    *,
    rider_geom: BlankPageGeometry,
    font_family: PdfFontFamily,
    bold_family: PdfFontFamily,
    entry_fs_pt: float,
    header_values: Mapping[str, Sequence[str]],
    rider_rows: Sequence[_RiderRow],
    seed: int,
) -> tuple[VectorPageSpec, list[_RiderRow]]:
    """Fill one verbatim Layer 1C / Flow V8.3 blank rider sheet with multi-column container & prose rows."""
    assert rider_geom.prebuilt_blank_page is not None
    pbp = rider_geom.prebuilt_blank_page
    page_w_pt = float(pbp.page_width_pt or rider_geom.page_width_pt)
    aspect_ratio = float(pbp.aspect_ratio or rider_geom.aspect_ratio)
    page_h_pt = page_w_pt / aspect_ratio

    rects: list[VectorRect] = list(pbp.rects)
    rules: list[VectorRule] = list(pbp.rules)
    static_lines: list[VectorTextLine] = list(pbp.text_lines)
    clerk_lines: list[VectorTextLine] = []

    sig_reg: BlankRegionGeom | None = None
    cargo_reg: BlankRegionGeom | None = None
    for reg in rider_geom.regions:
        if reg.region_id == rider_geom.cargo_region_id or reg.semantic_role == "cargo_canvas":
            cargo_reg = reg
            continue
        if not reg.is_fillable:
            continue
        if reg.semantic_role == "signature":
            sig_reg = reg
            continue
        if reg.semantic_role == "page_number":
            tok = "@@PG@@" if "PAGE" in (reg.caption_text or "").upper() else "@@PGL@"
            p_placed, _ = _place_region_entry(
                reg,
                CellEntry(region_id=reg.region_id, lines=[tok], anchor_mode="inline_beside_caption"),
                font_family=font_family,
                entry_fs_pt=min(entry_fs_pt, 7.8),
                page_w_pt=page_w_pt,
                page_h_pt=page_h_pt,
            )
            clerk_lines.extend(p_placed)
            continue
        vals = [v for v in (header_values.get(reg.semantic_role) or ()) if str(v).strip()]
        if not vals:
            continue
        role_ff, role_fs = _role_font_spec(reg.semantic_role, entry_fs_pt, font_family, bold_family, seed)
        anchor = "inline_beside_caption" if reg.allows_inline_beside_caption else "below_caption"
        placed, _ = _place_region_entry(
            reg,
            CellEntry(region_id=reg.region_id, lines=list(vals), anchor_mode=anchor),
            font_family=role_ff,
            entry_fs_pt=min(role_fs, 8.2),
            page_w_pt=page_w_pt,
            page_h_pt=page_h_pt,
        )
        clerk_lines.extend(placed)

    col_geoms = rider_geom.cargo_columns
    if cargo_reg is None or not col_geoms:
        # Defensive guard: no cargo region on blank rider -> consume nothing so caller falls back cleanly
        page_spec = VectorPageSpec(
            aspect_ratio=aspect_ratio,
            page_width_pt=page_w_pt,
            rects=tuple(rects),
            rules=tuple(rules),
            text_lines=tuple(static_lines) + tuple(_filter_non_overlapping_lines(clerk_lines, static_lines)),
            page_role=pbp.page_role,
        )
        validate_page_geometry(page_spec)
        return page_spec, list(rider_rows)

    _cx0, cy0, _cx1, cy1 = cargo_reg.box
    pad_y_norm = 3.0 / page_h_pt
    pad_x_norm = 2.4 / page_w_pt
    body_y0 = (
        max(cy0 + pad_y_norm, rider_geom.cargo_reserved_top_y + 2.5 / page_h_pt)
        if rider_geom.cargo_reserved_top_y is not None
        else cy0 + pad_y_norm
    )
    body_y1 = (
        min(cy1 - pad_y_norm, rider_geom.cargo_reserved_bot_y - 2.5 / page_h_pt)
        if rider_geom.cargo_reserved_bot_y is not None
        else cy1 - pad_y_norm
    )
    line_h_norm = (entry_fs_pt * 1.04) / page_h_pt
    pitch_norm = (entry_fs_pt * 1.18) / page_h_pt

    cmap = _resolve_rider_col_map(col_geoms)
    wide_col_idx = cmap.get("description")
    if wide_col_idx is None:
        wide_col_idx = max(range(len(col_geoms)), key=lambda i: col_geoms[i].x1 - col_geoms[i].x0)

    cur_y = body_y0
    consumed = 0
    partial_remainder: _RiderRow | None = None
    for row in rider_rows:
        if row.kind == "container":
            cells = _layout_container_row_into_columns(
                row,
                col_geoms,
                font_family=font_family,
                fs_pt=entry_fs_pt,
                page_w_pt=page_w_pt,
            )
            n_lines = max((len(ls) for _, _, ls in cells), default=1)
            row_h = n_lines * pitch_norm
            if consumed > 0 and cur_y + row_h > body_y1:
                break
            for ci, align, ls in cells:
                lx0 = col_geoms[ci].x0 + pad_x_norm
                lx1 = col_geoms[ci].x1 - pad_x_norm
                cy_col = cur_y
                for txt in ls:
                    if cy_col + line_h_norm <= body_y1 + 0.002:
                        clerk_lines.append(
                            _make_text_line(
                                txt,
                                lx0,
                                cy_col,
                                lx1,
                                min(body_y1, cy_col + line_h_norm),
                                font_family=font_family,
                                font_size_pt=entry_fs_pt,
                                page_w_pt=page_w_pt,
                                align=align,
                                region_id=cargo_reg.region_id,
                                min_tz_pct=65.0,
                            )
                        )
                    cy_col += pitch_norm
            cur_y += row_h + pitch_norm * 0.30
            consumed += 1
        else:
            # Keep prose lines strictly inside drawn column boundaries on Layer 1C riders!
            if len(col_geoms) >= 3 and (row.s1 > row.s0 or row.s0 >= len(col_geoms)):
                t_ci = wide_col_idx
                lx0 = col_geoms[t_ci].x0 + pad_x_norm
                lx1 = col_geoms[t_ci].x1 - pad_x_norm
                t_align: TextAlign = "left"
            else:
                s0 = max(0, min(len(col_geoms) - 1, row.s0))
                s1 = max(s0, min(len(col_geoms) - 1, row.s1))
                lx0 = col_geoms[s0].x0 + pad_x_norm
                lx1 = col_geoms[s1].x1 - pad_x_norm
                t_align = row.align
            avail_w = max(24.0, (lx1 - lx0) * page_w_pt)
            wrapped_t = _wrap_lines_to_width([row.text], avail_w, font_family, entry_fs_pt)
            if not wrapped_t:
                consumed += 1
                continue
            row_h = len(wrapped_t) * pitch_norm
            if consumed > 0 and cur_y + row_h > body_y1:
                break
            # Emit every wrapped line that fits; if an oversized row still exceeds body_y1, preserve
            # its exact tail onto the next rider page (ZERO silent content loss!).
            emitted_n = 0
            for txt in wrapped_t:
                if cur_y + line_h_norm > body_y1 + 0.002:
                    break
                clerk_lines.append(
                    _make_text_line(
                        txt,
                        lx0,
                        cur_y,
                        lx1,
                        min(body_y1, cur_y + line_h_norm),
                        font_family=font_family,
                        font_size_pt=entry_fs_pt,
                        page_w_pt=page_w_pt,
                        align=t_align,
                        region_id=cargo_reg.region_id,
                    )
                )
                cur_y += pitch_norm
                emitted_n += 1
            if emitted_n == 0:
                break
            consumed += 1
            if emitted_n < len(wrapped_t):
                partial_remainder = _RiderRow(
                    kind="text",
                    s0=row.s0,
                    s1=row.s1,
                    align=row.align,
                    text=" ".join(wrapped_t[emitted_n:]),
                )
                break

    remaining = ([partial_remainder] if partial_remainder is not None else []) + list(rider_rows[consumed:])

    # Place signature inside Layer 1C's rider signature box ONLY on the final rider page!
    if not remaining and sig_reg is not None and header_values.get("signature"):
        sig_placed, _ = _place_region_entry(
            sig_reg,
            CellEntry(region_id=sig_reg.region_id, lines=list(header_values["signature"])[:2]),
            font_family=font_family,
            entry_fs_pt=min(entry_fs_pt, 8.2),
            page_w_pt=page_w_pt,
            page_h_pt=page_h_pt,
        )
        clerk_lines.extend(sig_placed)

    all_lines = list(static_lines) + _filter_non_overlapping_lines(clerk_lines, static_lines)
    page_spec = VectorPageSpec(
        aspect_ratio=aspect_ratio,
        page_width_pt=page_w_pt,
        rects=tuple(rects),
        rules=tuple(rules),
        text_lines=tuple(all_lines),
        page_role=pbp.page_role,
    )
    validate_page_geometry(page_spec)
    return page_spec, remaining


def _build_container_manifest_page(
    *,
    aspect_ratio: float,
    page_w_pt: float,
    font_family: PdfFontFamily,
    bold_family: PdfFontFamily,
    entry_fs_pt: float,
    bl_number: str,
    vessel_voyage: str,
    pol: str,
    pod: str,
    rider_rows: Sequence[_RiderRow],
    total_container_count: int,
    seed: int,
) -> tuple[VectorPageSpec, list[_RiderRow]]:
    """Build one crisp 5-column tabular Container Load List / Manifest sheet (real B/L manifest style)."""
    page_h_pt = page_w_pt / aspect_ratio
    rects: list[VectorRect] = []
    rules: list[VectorRule] = []
    static_lines: list[VectorTextLine] = []
    clerk_lines: list[VectorTextLine] = []

    mx0, mx1 = 0.045, 0.955
    title_txt = (
        "CONTAINER LOAD LIST / MANIFEST"
        if (seed & 1) == 0
        else "ATTACHED CONTAINER LIST - BILL OF LADING"
    )
    static_lines.append(
        _make_text_line(
            title_txt,
            mx0,
            0.032,
            mx1,
            0.056,
            font_family=bold_family,
            font_size_pt=10.5,
            page_w_pt=page_w_pt,
            align="center",
            region_id="manifest_title",
        )
    )

    hy0, hy1 = 0.066, 0.114
    rects.append(
        VectorRect(
            x1=mx0,
            y1=hy0,
            x2=mx1,
            y2=hy1,
            borders=RegionBorders(top="thin", right="thin", bottom="thin", left="thin"),
            region_id="manifest_hdr",
        )
    )
    hdr_slots: list[tuple[str, str]] = [("B/L NO.", bl_number or "")]
    if vessel_voyage:
        hdr_slots.append(("VESSEL / VOYAGE", vessel_voyage))
    if pol:
        hdr_slots.append(("PORT OF LOADING", pol))
    if pod:
        hdr_slots.append(("PORT OF DISCHARGE", pod))
    hdr_slots.append(("PAGE", "@@PGL@"))

    slot_w = (mx1 - mx0) / max(1, len(hdr_slots))
    for si, (cap, val) in enumerate(hdr_slots):
        sx0 = mx0 + si * slot_w
        sx1 = sx0 + slot_w
        if si > 0:
            rules.append(VectorRule(x1=sx0, y1=hy0, x2=sx0, y2=hy1, weight="hairline"))
        static_lines.append(
            _make_text_line(
                cap,
                sx0 + 0.006,
                hy0 + 0.004,
                sx1 - 0.006,
                hy0 + 0.016,
                font_family=bold_family,
                font_size_pt=6.3,
                page_w_pt=page_w_pt,
                region_id=f"rider_hdr_{si}",
            )
        )
        if val:
            clerk_lines.append(
                _make_text_line(
                    val,
                    sx0 + 0.006,
                    hy0 + 0.021,
                    sx1 - 0.006,
                    hy1 - 0.005,
                    font_family=font_family,
                    font_size_pt=min(entry_fs_pt, 8.0),
                    page_w_pt=page_w_pt,
                    region_id=f"rider_hdr_{si}",
                    min_tz_pct=65.0,
                )
            )

    manifest_cols = (
        BlankColumnGeom(0, 0.045, 0.245, "CONTAINER NO.", "container", False),
        BlankColumnGeom(1, 0.245, 0.375, "SIZE / TYPE", "equipment_type", True),
        BlankColumnGeom(2, 0.375, 0.560, "SEAL NO.", "seal", True),
        BlankColumnGeom(3, 0.560, 0.710, "PACKAGES", "packages", True),
        BlankColumnGeom(4, 0.710, 0.955, "REMARKS / VGM / TEMP", "description", True),
    )

    chy0, chy1 = 0.122, 0.148
    rects.append(
        VectorRect(
            x1=mx0,
            y1=chy0,
            x2=mx1,
            y2=chy1,
            borders=RegionBorders(top="thin", right="thin", bottom="thin", left="thin"),
            fill_rgb=(0.94, 0.95, 0.97),
            region_id="manifest_col_hdr",
        )
    )
    for cg in manifest_cols:
        if cg.has_left_divider:
            rules.append(VectorRule(x1=cg.x0, y1=chy0, x2=cg.x0, y2=chy1, weight="hairline"))
        static_lines.append(
            _make_text_line(
                cg.header_text,
                cg.x0 + 0.005,
                chy0 + 0.006,
                cg.x1 - 0.005,
                chy1 - 0.004,
                font_family=bold_family,
                font_size_pt=6.5,
                page_w_pt=page_w_pt,
                align="center" if cg.col_idx in (1, 3) else "left",
                region_id="manifest_col_hdr",
            )
        )

    body_y0 = chy1 + 0.005
    body_y1 = 0.935
    line_h_norm = (entry_fs_pt * 1.04) / page_h_pt
    pitch_norm = (entry_fs_pt * 1.18) / page_h_pt
    pad_x_norm = 2.4 / page_w_pt

    # Place container rows in crisp ruled grid first, then any prose overflow below a horizontal rule!
    ctr_rows = [r for r in rider_rows if r.kind == "container"]
    txt_rows = [r for r in rider_rows if r.kind == "text"]

    cur_y = body_y0
    table_top_y = chy1
    table_bot_y = chy1
    consumed_ctr = 0
    for row in ctr_rows:
        cells = _layout_container_row_into_columns(
            row,
            manifest_cols,
            font_family=font_family,
            fs_pt=entry_fs_pt,
            page_w_pt=page_w_pt,
        )
        n_lines = max((len(ls) for _, _, ls in cells), default=1)
        row_h = n_lines * pitch_norm
        if consumed_ctr > 0 and cur_y + row_h + 0.025 > body_y1:
            break
        for ci, align, ls in cells:
            lx0 = manifest_cols[ci].x0 + pad_x_norm
            lx1 = manifest_cols[ci].x1 - pad_x_norm
            cy_col = cur_y
            for txt in ls:
                if cy_col + line_h_norm <= body_y1:
                    clerk_lines.append(
                        _make_text_line(
                            txt,
                            lx0,
                            cy_col,
                            lx1,
                            min(body_y1, cy_col + line_h_norm),
                            font_family=font_family,
                            font_size_pt=entry_fs_pt,
                            page_w_pt=page_w_pt,
                            align=align,
                            region_id="manifest_body",
                            min_tz_pct=65.0,
                        )
                    )
                cy_col += pitch_norm
        cur_y += row_h + pitch_norm * 0.34
        table_bot_y = cur_y - pitch_norm * 0.14
        rules.append(VectorRule(x1=mx0, y1=table_bot_y, x2=mx1, y2=table_bot_y, weight="hairline"))
        consumed_ctr += 1

    # Draw outer + column vertical rules strictly over the container rows table height
    if consumed_ctr > 0 and table_bot_y > table_top_y + 0.005:
        rules.append(VectorRule(x1=mx0, y1=table_top_y, x2=mx0, y2=table_bot_y, weight="thin"))
        rules.append(VectorRule(x1=mx1, y1=table_top_y, x2=mx1, y2=table_bot_y, weight="thin"))
        for cg in manifest_cols[1:]:
            rules.append(VectorRule(x1=cg.x0, y1=table_top_y, x2=cg.x0, y2=table_bot_y, weight="hairline"))

    rem_ctr = ctr_rows[consumed_ctr:]
    if not rem_ctr and total_container_count >= 2 and cur_y + line_h_norm <= body_y1:
        cur_y += pitch_norm * 0.25
        clerk_lines.append(
            _make_text_line(
                f"TOTAL: {total_container_count} CONTAINERS",
                mx0 + pad_x_norm,
                cur_y,
                mx1 - pad_x_norm,
                min(body_y1, cur_y + line_h_norm),
                font_family=bold_family,
                font_size_pt=entry_fs_pt,
                page_w_pt=page_w_pt,
                align="left",
                region_id="manifest_totals",
            )
        )
        cur_y += pitch_norm * 1.25

    consumed_txt = 0
    partial_txt_remainder: _RiderRow | None = None
    if not rem_ctr and txt_rows:
        avail_w_prose = max(40.0, (mx1 - mx0 - 2.0 * pad_x_norm) * page_w_pt)
        for tr in txt_rows:
            wrapped_t = _wrap_lines_to_width([tr.text], avail_w_prose, font_family, entry_fs_pt)
            if not wrapped_t:
                consumed_txt += 1
                continue
            row_h = len(wrapped_t) * pitch_norm
            if (consumed_ctr > 0 or consumed_txt > 0) and cur_y + row_h > body_y1:
                break
            emitted_n = 0
            for txt in wrapped_t:
                if cur_y + line_h_norm > body_y1 + 0.002:
                    break
                clerk_lines.append(
                    _make_text_line(
                        txt,
                        mx0 + pad_x_norm,
                        cur_y,
                        mx1 - pad_x_norm,
                        min(body_y1, cur_y + line_h_norm),
                        font_family=font_family,
                        font_size_pt=entry_fs_pt,
                        page_w_pt=page_w_pt,
                        align="left",
                        region_id="manifest_notes",
                    )
                )
                cur_y += pitch_norm
                emitted_n += 1
            if emitted_n == 0:
                break
            consumed_txt += 1
            if emitted_n < len(wrapped_t):
                partial_txt_remainder = _RiderRow(
                    kind="text",
                    s0=tr.s0,
                    s1=tr.s1,
                    align=tr.align,
                    text=" ".join(wrapped_t[emitted_n:]),
                )
                break

    remaining = [
        *rem_ctr,
        *([partial_txt_remainder] if partial_txt_remainder is not None else []),
        *txt_rows[consumed_txt:],
    ]
    all_lines = list(static_lines) + _filter_non_overlapping_lines(clerk_lines, static_lines)
    page_spec = VectorPageSpec(
        aspect_ratio=aspect_ratio,
        page_width_pt=page_w_pt,
        rects=tuple(rects),
        rules=tuple(rules),
        text_lines=tuple(all_lines),
        page_role="continuation_rider",
    )
    validate_page_geometry(page_spec)
    return page_spec, remaining


def _build_hybrid_rider_page(
    *,
    page_num: int,
    total_pages: int,
    aspect_ratio: float,
    page_w_pt: float,
    form_style: str,
    font_family: PdfFontFamily,
    bold_family: PdfFontFamily,
    entry_fs_pt: float,
    bl_number: str,
    vessel_voyage: str,
    pol: str,
    pod: str,
    repeat_roles: Sequence[str],
    col_geoms: Sequence[BlankColumnGeom],
    rider_lines_queue: Sequence[_RiderRow],
    include_signature: bool,
    signature_lines: Sequence[str],
) -> tuple[VectorPageSpec, list[_RiderRow]]:
    """Build one clean multi-column fallback continuation/hybrid rider sheet consuming from `rider_lines_queue`."""
    page_h_pt = page_w_pt / aspect_ratio
    rects: list[VectorRect] = []
    rules: list[VectorRule] = []
    static_lines: list[VectorTextLine] = []
    clerk_lines: list[VectorTextLine] = []

    mx0, mx1 = 0.045, 0.955
    # Title banner
    static_lines.append(
        _make_text_line(
            "ATTACHMENT / CONTINUATION SHEET - BILL OF LADING",
            mx0,
            0.032,
            mx1,
            0.056,
            font_family=bold_family,
            font_size_pt=10.5,
            page_w_pt=page_w_pt,
            align="center",
            region_id="rider_title",
        )
    )

    # Compact hybrid header bar (matching extraction-12823 riders: bl_number 97%, page_number 64%, vessel/ports 40%)
    hy0, hy1 = 0.068, 0.118
    hdr_border = RegionBorders(
        top="thin",
        bottom="thin",
        left="thin" if form_style == "full_ruled" else "none",
        right="thin" if form_style == "full_ruled" else "none",
    )
    rects.append(VectorRect(x1=mx0, y1=hy0, x2=mx1, y2=hy1, borders=hdr_border, region_id="rider_hdr"))

    hdr_slots: list[tuple[str, str]] = [("B/L NO.", bl_number or "")]
    if ("vessel_voyage" in repeat_roles or "vessel_only" in repeat_roles) and vessel_voyage:
        hdr_slots.append(("VESSEL / VOYAGE", vessel_voyage))
    if "port_loading" in repeat_roles and pol:
        hdr_slots.append(("PORT OF LOADING", pol))
    if "port_discharge" in repeat_roles and pod:
        hdr_slots.append(("PORT OF DISCHARGE", pod))
    hdr_slots.append(("PAGE", "@@PGL@"))

    slot_w = (mx1 - mx0) / max(1, len(hdr_slots))
    for si, (cap, val) in enumerate(hdr_slots):
        sx0 = mx0 + si * slot_w
        sx1 = sx0 + slot_w
        if si > 0 and form_style == "full_ruled":
            rules.append(VectorRule(x1=sx0, y1=hy0, x2=sx0, y2=hy1, weight="hairline"))
        static_lines.append(
            _make_text_line(
                cap,
                sx0 + 0.006,
                hy0 + 0.004,
                sx1 - 0.006,
                hy0 + 0.017,
                font_family=bold_family,
                font_size_pt=6.4,
                page_w_pt=page_w_pt,
                region_id=f"rider_hdr_{si}",
            )
        )
        if val:
            clerk_lines.append(
                _make_text_line(
                    val,
                    sx0 + 0.006,
                    hy0 + 0.022,
                    sx1 - 0.006,
                    hy1 - 0.005,
                    font_family=font_family,
                    font_size_pt=entry_fs_pt,
                    page_w_pt=page_w_pt,
                    region_id=f"rider_hdr_{si}",
                    min_tz_pct=65.0,
                )
            )

    # Rider cargo header bar
    chy0, chy1 = 0.124, 0.152
    rects.append(
        VectorRect(
            x1=mx0,
            y1=chy0,
            x2=mx1,
            y2=chy1,
            borders=RegionBorders(top="thin", bottom="thin"),
            fill_rgb=(0.95, 0.95, 0.96),
            region_id="rider_cargo_hdr",
        )
    )
    for cg in col_geoms:
        if cg.header_text:
            static_lines.append(
                _make_text_line(
                    cg.header_text,
                    max(mx0 + 0.004, cg.x0 + 0.004),
                    chy0 + 0.006,
                    min(mx1 - 0.004, cg.x1 - 0.004),
                    chy1 - 0.004,
                    font_family=bold_family,
                    font_size_pt=6.6,
                    page_w_pt=page_w_pt,
                    region_id="rider_cargo_hdr",
                )
            )

    # Rider cargo body (multi-column structured container rows + span-clipped vertical dividers!)
    body_y0 = chy1 + 0.006
    body_y1 = 0.875 if include_signature else 0.935
    line_h_norm = (entry_fs_pt * 1.05) / page_h_pt
    pitch_norm = (entry_fs_pt * 1.18) / page_h_pt
    pad_x_norm = 2.4 / page_w_pt

    span_blocked_y: list[tuple[float, float]] = []
    cur_y = body_y0
    consumed = 0
    partial_remainder: _RiderRow | None = None
    for row in rider_lines_queue:
        if row.kind == "container":
            cells = _layout_container_row_into_columns(
                row,
                col_geoms,
                font_family=font_family,
                fs_pt=entry_fs_pt,
                page_w_pt=page_w_pt,
            )
            n_lines = max((len(ls) for _, _, ls in cells), default=1)
            row_h = n_lines * pitch_norm
            if consumed > 0 and cur_y + row_h > body_y1:
                break
            for ci, align, ls in cells:
                lx0 = max(mx0 + 0.004, col_geoms[ci].x0 + pad_x_norm)
                lx1 = min(mx1 - 0.004, col_geoms[ci].x1 - pad_x_norm)
                cy_col = cur_y
                for txt in ls:
                    if cy_col + line_h_norm <= body_y1 + 0.002:
                        clerk_lines.append(
                            _make_text_line(
                                txt,
                                lx0,
                                cy_col,
                                lx1,
                                min(body_y1, cy_col + line_h_norm),
                                font_family=font_family,
                                font_size_pt=entry_fs_pt,
                                page_w_pt=page_w_pt,
                                align=align,
                                region_id="rider_cargo",
                                min_tz_pct=65.0,
                            )
                        )
                    cy_col += pitch_norm
            cur_y += row_h + pitch_norm * 0.30
            consumed += 1
        else:
            s0 = max(0, min(len(col_geoms) - 1, row.s0))
            s1 = max(s0, min(len(col_geoms) - 1, row.s1))
            lx0 = max(mx0 + 0.004, col_geoms[s0].x0 + pad_x_norm)
            lx1 = min(mx1 - 0.004, col_geoms[s1].x1 - pad_x_norm)
            avail_w = max(24.0, (lx1 - lx0) * page_w_pt)
            wrapped_t = _wrap_lines_to_width([row.text], avail_w, font_family, entry_fs_pt)
            if not wrapped_t:
                consumed += 1
                continue
            row_h = len(wrapped_t) * pitch_norm
            if consumed > 0 and cur_y + row_h > body_y1:
                break
            sy_start = cur_y
            emitted_n = 0
            for txt in wrapped_t:
                if cur_y + line_h_norm > body_y1 + 0.002:
                    break
                clerk_lines.append(
                    _make_text_line(
                        txt,
                        lx0,
                        cur_y,
                        lx1,
                        min(body_y1, cur_y + line_h_norm),
                        font_family=font_family,
                        font_size_pt=entry_fs_pt,
                        page_w_pt=page_w_pt,
                        align=row.align,
                        region_id="rider_cargo",
                    )
                )
                cur_y += pitch_norm
                emitted_n += 1
            if emitted_n > 0 and s1 > s0:
                span_blocked_y.append((sy_start, cur_y))
            if emitted_n == 0:
                break
            consumed += 1
            if emitted_n < len(wrapped_t):
                partial_remainder = _RiderRow(
                    kind="text",
                    s0=row.s0,
                    s1=row.s1,
                    align=row.align,
                    text=" ".join(wrapped_t[emitted_n:]),
                )
                break

    for cg in col_geoms[1:]:
        if cg.has_left_divider and form_style == "full_ruled":
            rules.extend(_clip_vertical_divider(cg.x0, chy1, min(body_y1, max(cur_y + 0.02, chy1 + 0.25)), span_blocked_y, weight="hairline"))

    remaining = ([partial_remainder] if partial_remainder is not None else []) + list(rider_lines_queue[consumed:])

    if include_signature and not remaining:
        sig_y0, sig_y1 = 0.885, 0.945
        rules.append(VectorRule(x1=0.56, y1=sig_y0, x2=mx1, y2=sig_y0, weight="thin"))
        static_lines.append(
            _make_text_line(
                "SIGNED FOR THE CARRIER",
                0.565,
                sig_y0 + 0.005,
                mx1 - 0.005,
                sig_y0 + 0.017,
                font_family=bold_family,
                font_size_pt=6.4,
                page_w_pt=page_w_pt,
                region_id="rider_sig",
            )
        )
        sy = sig_y0 + 0.022
        for sl in signature_lines[:2]:
            clerk_lines.append(
                _make_text_line(
                    sl,
                    0.565,
                    sy,
                    mx1 - 0.005,
                    min(sig_y1, sy + line_h_norm),
                    font_family=font_family,
                    font_size_pt=entry_fs_pt,
                    page_w_pt=page_w_pt,
                    region_id="rider_sig",
                )
            )
            sy += pitch_norm

    all_lines = list(static_lines) + _filter_non_overlapping_lines(clerk_lines, static_lines)
    page_spec = VectorPageSpec(
        aspect_ratio=aspect_ratio,
        page_width_pt=page_w_pt,
        rects=tuple(rects),
        rules=tuple(rules),
        text_lines=tuple(all_lines),
        page_role="continuation_rider",
    )
    validate_page_geometry(page_spec)
    return page_spec, remaining


def execute_clerk_plan(
    blank_geom: BlankPageGeometry,
    plan: ClerkExecutionPlan,
    r35_target: Mapping[str, Any] | None = None,
    *,
    document_id: str | None = None,
    seed: int = 0,
    entry_font_pt: float | None = None,
    sanitize_non_winansi: bool = False,
) -> ExecutionResult:
    """Execute `(BlankPageGeometry, ClerkExecutionPlan)` into a validated `VectorDocumentSpec`."""
    if sanitize_non_winansi:
        # Clean noisy raw multilingual OCR from real scans ONCE at entry when explicitly opted in
        blank_geom = BlankPageGeometry(
            page_id=blank_geom.page_id,
            aspect_ratio=blank_geom.aspect_ratio,
            form_style=blank_geom.form_style,
            page_role=blank_geom.page_role,
            regions=tuple(
                BlankRegionGeom(
                    region_id=r.region_id,
                    semantic_role=r.semantic_role,
                    box=r.box,
                    borders=r.borders,
                    caption_text=_clean_text(r.caption_text, sanitize_non_winansi=True),
                    static_spans=tuple(
                        type(sp)(
                            text=_clean_text(sp.text, sanitize_non_winansi=True),
                            box=sp.box,
                            region_id=sp.region_id,
                            bold=sp.bold,
                        )
                        for sp in r.static_spans
                        if _clean_text(sp.text, sanitize_non_winansi=True)
                    ),
                    caption_bottom_y=r.caption_bottom_y,
                    caption_right_x=r.caption_right_x,
                    is_fillable=r.is_fillable,
                    allows_inline_beside_caption=r.allows_inline_beside_caption,
                )
                for r in blank_geom.regions
            ),
            cargo_region_id=blank_geom.cargo_region_id,
            cargo_columns=tuple(
                BlankColumnGeom(
                    col_idx=c.col_idx,
                    x0=c.x0,
                    x1=c.x1,
                    header_text=_clean_text(c.header_text, sanitize_non_winansi=True),
                    role_hint=c.role_hint,
                    has_left_divider=c.has_left_divider,
                )
                for c in blank_geom.cargo_columns
            ),
            freight_region_id=blank_geom.freight_region_id,
            freight_columns=blank_geom.freight_columns,
            extra_static_spans=tuple(
                type(sp)(
                    text=_clean_text(sp.text, sanitize_non_winansi=True),
                    box=sp.box,
                    region_id=sp.region_id,
                    bold=sp.bold,
                )
                for sp in blank_geom.extra_static_spans
                if _clean_text(sp.text, sanitize_non_winansi=True)
            ),
            page_width_pt=blank_geom.page_width_pt,
            prebuilt_blank_page=blank_geom.prebuilt_blank_page,
            cargo_reserved_top_y=blank_geom.cargo_reserved_top_y,
            cargo_reserved_bot_y=blank_geom.cargo_reserved_bot_y,
            freight_column_geoms=blank_geom.freight_column_geoms,
            prebuilt_legal_pages=blank_geom.prebuilt_legal_pages,
            duplex_legal_after_cover=blank_geom.duplex_legal_after_cover,
            prebuilt_rider_geometries=blank_geom.prebuilt_rider_geometries,
        )
        plan_dict = plan.model_dump()
        def _clean_obj(o: Any) -> Any:
            if isinstance(o, str):
                return _clean_text(o, sanitize_non_winansi=True)
            if isinstance(o, list):
                return [_clean_obj(x) for x in o]
            if isinstance(o, dict):
                return {k: _clean_obj(v) for k, v in o.items()}
            return o
        for ce in plan_dict.get("cover_entries") or []:
            ce["lines"] = [s for s in (_clean_obj(ce.get("lines") or [])) if s]
        for blk in plan_dict.get("cargo_blocks") or []:
            if blk.get("span_lines"):
                blk["span_lines"] = [s for s in _clean_obj(blk["span_lines"]) if s] or ["."]
            for cc in blk.get("column_cells") or []:
                cc["lines"] = [s for s in _clean_obj(cc.get("lines") or []) if s]
        if plan_dict.get("freight_plan", {}).get("summary_lines"):
            plan_dict["freight_plan"]["summary_lines"] = [
                s for s in _clean_obj(plan_dict["freight_plan"]["summary_lines"]) if s
            ]
        plan = ClerkExecutionPlan.model_validate(plan_dict)
    doc_id = document_id or blank_geom.page_id
    page_w_pt = blank_geom.page_width_pt
    page_h_pt = page_w_pt / blank_geom.aspect_ratio
    font_family, bold_family = _pick_clerk_font_family(seed)
    base_entry_fs = entry_font_pt if entry_font_pt is not None else _pick_entry_font_pt(seed)

    rects: list[VectorRect] = []
    rules: list[VectorRule] = []
    static_lines: list[VectorTextLine] = []
    clerk_lines: list[VectorTextLine] = []

    region_by_id = {r.region_id: r for r in blank_geom.regions}

    # 1. Draw blank form geometry (verbatim Layer 1C blank spec when provided, else synthesize rects + spans)
    if blank_geom.prebuilt_blank_page is not None:
        pbp: VectorPageSpec = blank_geom.prebuilt_blank_page
        rects.extend(pbp.rects)
        rules.extend(pbp.rules)
        static_lines.extend(pbp.text_lines)
    else:
        for reg in blank_geom.regions:
            x0, y0, x1, y1 = reg.box
            rects.append(
                VectorRect(
                    x1=x0,
                    y1=y0,
                    x2=x1,
                    y2=y1,
                    borders=reg.borders,
                    region_id=reg.region_id,
                )
            )
            for sp in reg.static_spans:
                ff_sp = bold_family if (sp.bold or reg.semantic_role in ("document_title", "cargo_header")) else "Helvetica"
                sh_pt = max(4.5, min(13.5, (sp.box[3] - sp.box[1]) * page_h_pt * 0.92))
                bw_sp = max(6.0, (sp.box[2] - sp.box[0]) * page_w_pt)
                nat_sp = estimate_text_width_pt(sp.text, ff_sp, sh_pt)
                if nat_sp > bw_sp * 1.05 and sh_pt > 4.5:
                    sh_pt = max(4.5, sh_pt * (bw_sp / max(1.0, nat_sp)))
                static_lines.append(
                    _make_text_line(
                        sp.text,
                        sp.box[0],
                        sp.box[1],
                        sp.box[2],
                        sp.box[3],
                        font_family=ff_sp,
                        font_size_pt=sh_pt,
                        page_w_pt=page_w_pt,
                        color_rgb=(0.14, 0.14, 0.16),
                        region_id=reg.region_id,
                        min_tz_pct=55.0,
                    )
                )

        for sp in blank_geom.extra_static_spans:
            sh_pt = max(4.6, min(13.5, (sp.box[3] - sp.box[1]) * page_h_pt * 0.92))
            static_lines.append(
                _make_text_line(
                    sp.text,
                    sp.box[0],
                    sp.box[1],
                    sp.box[2],
                    sp.box[3],
                    font_family=bold_family if sp.box[1] < 0.08 else "Helvetica",
                    font_size_pt=sh_pt,
                    page_w_pt=page_w_pt,
                    color_rgb=(0.14, 0.14, 0.16),
                    region_id=sp.region_id,
                )
            )

        # Deduplicate any overlapping static OCR lines from noisy real scans cleanly
        clean_static: list[VectorTextLine] = []
        for sl in static_lines:
            if not any(
                _rects_overlap((sl.x1, sl.y1, sl.x2, sl.y2), (ex.x1, ex.y1, ex.x2, ex.y2))
                for ex in clean_static
            ):
                clean_static.append(sl)
        static_lines = clean_static

    # 2. Place bounded cover cell entries (defer ALL page_number slots until post-pagination!)
    page_num_regions: list[BlankRegionGeom] = []
    entry_by_rid = {ce.region_id: ce for ce in plan.cover_entries}
    tr_tgt = (r35_target or {}).get("transport") or {}
    rt_tgt = (r35_target or {}).get("route") or {}
    bl_number_txt = str((r35_target or {}).get("billOfLadingNumber") or "")
    vessel_only_txt = str(tr_tgt.get("vesselName") or "") if isinstance(tr_tgt, Mapping) else ""
    voyage_only_txt = str(tr_tgt.get("voyageNumber") or "") if isinstance(tr_tgt, Mapping) else ""
    vessel_voy_txt = " / ".join(p for p in (vessel_only_txt, voyage_only_txt) if p)
    pol_txt = (
        str(rt_tgt["portOfLoading"].get("name") or "")
        if isinstance(rt_tgt, Mapping) and isinstance(rt_tgt.get("portOfLoading"), Mapping)
        else ""
    )
    pod_txt = (
        str(rt_tgt["portOfDischarge"].get("name") or "")
        if isinstance(rt_tgt, Mapping) and isinstance(rt_tgt.get("portOfDischarge"), Mapping)
        else ""
    )
    place_deliv_txt = (
        str(rt_tgt["placeOfDelivery"].get("name") or "")
        if isinstance(rt_tgt, Mapping) and isinstance(rt_tgt.get("placeOfDelivery"), Mapping)
        else ""
    )
    num_orig_txt = ""
    sig_lines: list[str] = []

    cover_box_overflow: list[tuple[str, list[str]]] = []
    for reg in blank_geom.regions:
        if not reg.is_fillable:
            continue
        if reg.semantic_role == "page_number":
            page_num_regions.append(reg)
            continue
        ce = entry_by_rid.get(reg.region_id)
        if ce is None or not ce.lines:
            continue
        if reg.semantic_role == "bl_number" and not bl_number_txt:
            bl_number_txt = ce.lines[0]
        elif reg.semantic_role == "vessel_voyage":
            vessel_voy_txt = " ".join(ce.lines)
        elif reg.semantic_role == "vessel_only":
            vessel_only_txt = " ".join(ce.lines)
            if not vessel_voy_txt:
                vessel_voy_txt = vessel_only_txt
        elif reg.semantic_role == "voyage_only":
            voyage_only_txt = " ".join(ce.lines)
        elif reg.semantic_role == "port_loading":
            pol_txt = " ".join(ce.lines)
        elif reg.semantic_role == "port_discharge":
            pod_txt = " ".join(ce.lines)
        elif reg.semantic_role == "place_delivery":
            place_deliv_txt = " ".join(ce.lines)
        elif reg.semantic_role == "num_originals":
            num_orig_txt = " ".join(ce.lines)
        elif reg.semantic_role == "signature":
            sig_lines = list(ce.lines)
        role_ff, role_fs = _role_font_spec(reg.semantic_role, base_entry_fs, font_family, bold_family, seed)
        # When Layer 1C's issue_place_date caption omits 'of' (e.g. 'Place & Date Issue') on a bill whose
        # issueDate differs from shippedOnBoardDate, put 'DATE OF ISSUE:' on its own line above the date
        # (if 2 lines fit) so Gate-0's spatial date-caption distance resolves strictly to issueDate, not SOB!
        eff_ce = ce
        iss_raw_t = str((r35_target or {}).get("issueDate") or "").strip()
        sob_raw_t = str((r35_target or {}).get("shippedOnBoardDate") or "").strip()
        need_2line_iss = bool(
            reg.semantic_role in ("issue_place_date", "issue_date", "date_of_issue")
            and iss_raw_t
            and sob_raw_t
            and iss_raw_t != sob_raw_t
            and not _ISSUE_DATE_CUE_RE.search(reg.caption_text or "")
        )
        if need_2line_iss and len(ce.lines) == 1:
            ln0 = ce.lines[0]
            if _ISSUE_DATE_CUE_RE.search(ln0):
                cleaned_val = _ISSUE_DATE_CUE_RE.sub("", ln0).strip(" :,-")
                if cleaned_val:
                    eff_ce = ce.model_copy(update={"lines": ["DATE OF ISSUE:", cleaned_val]})
        placed, box_ovf = _place_region_entry(
            reg,
            eff_ce,
            font_family=role_ff,
            entry_fs_pt=role_fs,
            page_w_pt=page_w_pt,
            page_h_pt=page_h_pt,
        )
        clerk_lines.extend(placed)
        if box_ovf:
            cover_box_overflow.append((reg.semantic_role, box_ovf))
        elif need_2line_iss and len(placed) == 1:
            # Box was only 1 line tall (squeezed onto 1 line beside a nearby SOB box) -> add safe cargo confirmation!
            cover_box_overflow.append(("issue_date", [placed[0].text]))

    # 3. Freight compartment placement (column-aligned when Layer 1C monetary grid columns exist!)
    if blank_geom.freight_region_id and blank_geom.freight_region_id in region_by_id:
        freg = region_by_id[blank_geom.freight_region_id]
        fcols = blank_geom.freight_column_geoms
        _fx0, fy0, _fx1, fy1 = freg.box
        f_pad_x = 2.4 / page_w_pt
        f_top = max(fy0 + 2.0 / page_h_pt, freg.caption_bottom_y + 2.2 / page_h_pt if freg.static_spans else fy0 + 2.0 / page_h_pt)
        f_bot = fy1 - 2.0 / page_h_pt

        if plan.freight_plan.mode == "ledger" and plan.freight_plan.rows and len(fcols) >= 2:
            # Place each FreightRow strictly inside Layer 1C's drawn freight column boundaries + reconciled TOTAL row!
            f_fs = min(base_entry_fs, 7.0)
            f_lh = (f_fs * 1.04) / page_h_pt
            f_pitch = (f_fs * 1.18) / page_h_pt
            avail_f_rows = max(1, int(((f_bot - f_top) * page_h_pt) / (f_fs * 1.18)))
            if len(plan.freight_plan.rows) + 1 > avail_f_rows:
                f_fs = 6.2
                f_lh = (f_fs * 1.04) / page_h_pt
                f_pitch = (f_fs * 1.15) / page_h_pt
            f_by_role: dict[str, BlankColumnGeom] = {}
            for fc in fcols:
                if fc.role_hint not in f_by_role:
                    f_by_role[fc.role_hint] = fc
            desc_fc = f_by_role.get("charge_description") or fcols[0]
            cy_f = f_top
            total_amt = 0.0
            total_curr = plan.freight_plan.rows[0].currency or "USD"
            total_pay = plan.freight_plan.rows[0].pay_mode
            for fr in plan.freight_plan.rows:
                if cy_f + f_lh * 2.0 > f_bot + 0.002:
                    break
                total_amt += float(fr.amount)
                settle_role = "prepaid" if fr.pay_mode == "PREPAID" else "collect"
                settle_fc = f_by_role.get(settle_role) or f_by_role.get("amount") or fcols[-1]
                has_curr_col = "currency" in f_by_role
                amt_str = f"{fr.amount:,.2f}" if has_curr_col else f"{fr.currency} {fr.amount:,.2f}"
                cell_pairs: list[tuple[BlankColumnGeom, str, TextAlign]] = [
                    (desc_fc, fr.charge_description[:28], "left"),
                ]
                if "basis" in f_by_role:
                    cell_pairs.append((f_by_role["basis"], fr.basis[:10], "center"))
                if "rated_quantity" in f_by_role:
                    cell_pairs.append((f_by_role["rated_quantity"], f"{fr.qty:g}", "right"))
                if "rate" in f_by_role:
                    cell_pairs.append((f_by_role["rate"], f"{fr.rate:,.2f}", "right"))
                if has_curr_col:
                    cell_pairs.append((f_by_role["currency"], fr.currency[:4], "center"))
                cell_pairs.append((settle_fc, amt_str, "right"))
                used_fcols: set[int] = set()
                for fc_obj, ctxt, calign in cell_pairs:
                    if fc_obj.col_idx in used_fcols or not ctxt.strip():
                        continue
                    used_fcols.add(fc_obj.col_idx)
                    clerk_lines.append(
                        _make_text_line(
                            ctxt,
                            fc_obj.x0 + f_pad_x,
                            cy_f,
                            fc_obj.x1 - f_pad_x,
                            min(f_bot, cy_f + f_lh),
                            font_family=font_family,
                            font_size_pt=f_fs,
                            page_w_pt=page_w_pt,
                            align=calign,
                            region_id=freg.region_id,
                            min_tz_pct=65.0,
                        )
                    )
                cy_f += f_pitch

            # Emit reconciled TOTAL line in exact settlement column (Gate-0 settlement parity!)
            if cy_f + f_lh <= f_bot + 0.002 and total_amt > 0.0:
                settle_fc = (
                    f_by_role.get("prepaid" if total_pay == "PREPAID" else "collect")
                    or f_by_role.get("amount")
                    or fcols[-1]
                )
                has_curr_col = "currency" in f_by_role
                tot_str = f"{total_amt:,.2f}" if has_curr_col else f"{total_curr} {total_amt:,.2f}"
                clerk_lines.append(
                    _make_text_line(
                        f"TOTAL {total_pay}",
                        desc_fc.x0 + f_pad_x,
                        cy_f,
                        desc_fc.x1 - f_pad_x,
                        min(f_bot, cy_f + f_lh),
                        font_family=bold_family,
                        font_size_pt=f_fs,
                        page_w_pt=page_w_pt,
                        align="left",
                        region_id=freg.region_id,
                        min_tz_pct=65.0,
                    )
                )
                if has_curr_col:
                    clerk_lines.append(
                        _make_text_line(
                            total_curr[:4],
                            f_by_role["currency"].x0 + f_pad_x,
                            cy_f,
                            f_by_role["currency"].x1 - f_pad_x,
                            min(f_bot, cy_f + f_lh),
                            font_family=bold_family,
                            font_size_pt=f_fs,
                            page_w_pt=page_w_pt,
                            align="center",
                            region_id=freg.region_id,
                            min_tz_pct=65.0,
                        )
                    )
                if settle_fc.col_idx != desc_fc.col_idx:
                    clerk_lines.append(
                        _make_text_line(
                            tot_str,
                            settle_fc.x0 + f_pad_x,
                            cy_f,
                            settle_fc.x1 - f_pad_x,
                            min(f_bot, cy_f + f_lh),
                            font_family=bold_family,
                            font_size_pt=f_fs,
                            page_w_pt=page_w_pt,
                            align="right",
                            region_id=freg.region_id,
                            min_tz_pct=65.0,
                        )
                    )
        else:
            flines: list[str] = []
            if plan.freight_plan.mode == "text_only":
                flines = list(plan.freight_plan.summary_lines)
            elif plan.freight_plan.mode == "ledger":
                for r in plan.freight_plan.rows:
                    flines.append(
                        f"{r.charge_description[:24]:24s} {r.basis[:8]:8s} {r.rate:7.2f} x {r.qty:g}  "
                        f"{r.currency} {r.amount:9.2f} {r.pay_mode}"
                    )
                flines.extend(plan.freight_plan.summary_lines)
            if flines:
                # If Layer 1C drew vertical freight grid dividers, keep text_only strictly inside the wide left column!
                if len(fcols) >= 2 and blank_geom.prebuilt_blank_page is not None:
                    wide_fc = max(fcols, key=lambda c: c.x1 - c.x0)
                    f_sub = BlankRegionGeom(
                        region_id=freg.region_id,
                        semantic_role=freg.semantic_role,
                        box=(wide_fc.x0, f_top, wide_fc.x1, f_bot),
                        borders=freg.borders,
                        caption_text="",
                        static_spans=(),
                        caption_bottom_y=f_top,
                        caption_right_x=wide_fc.x0,
                        is_fillable=True,
                        allows_inline_beside_caption=False,
                    )
                    placed_f, _ = _place_region_entry(
                        f_sub,
                        CellEntry(region_id=freg.region_id, lines=flines, anchor_mode="below_caption", align="left"),
                        font_family=font_family,
                        entry_fs_pt=min(base_entry_fs, 7.6),
                        page_w_pt=page_w_pt,
                        page_h_pt=page_h_pt,
                    )
                else:
                    placed_f, _ = _place_region_entry(
                        freg,
                        CellEntry(region_id=freg.region_id, lines=flines, anchor_mode="below_caption", align="left"),
                        font_family=font_family,
                        entry_fs_pt=min(base_entry_fs, 7.8),
                        page_w_pt=page_w_pt,
                        page_h_pt=page_h_pt,
                    )
                clerk_lines.extend(placed_f)

    # 4. 2D Cargo Canvas Layout with Fit-First 1-Page Packing, Span Clipping & Bottom-Pinning!
    cargo_reg = region_by_id.get(blank_geom.cargo_region_id or "")
    col_geoms = blank_geom.cargo_columns
    rider_queue: list[_RiderRow] = []
    used_cargo_fs = base_entry_fs
    bottom_pinned_placed = 0
    overflow_occurred = False
    span_blocked_y: list[tuple[float, float]] = []

    containers_all = list((r35_target or {}).get("containerInformation") or [])
    pkg_noun_global = _resolve_container_pkg_noun(r35_target)
    placements_global: dict[str, int] = {}
    for g in (r35_target or {}).get("goodsItemDetails") or []:
        if not isinstance(g, Mapping):
            continue
        for pl in g.get("splitGoodsPlacement") or []:
            if isinstance(pl, Mapping):
                eid = str(pl.get("equipmentIdentifier") or "").upper()
                if eid and pl.get("packageQuantity") is not None:
                    placements_global[eid] = int(pl["packageQuantity"])

    if cargo_reg is not None and col_geoms:
        _cx0, cy0, _cx1, cy1 = cargo_reg.box
        pad_y_norm = 3.0 / page_h_pt
        if blank_geom.cargo_reserved_top_y is not None:
            body_top = max(cy0 + pad_y_norm, blank_geom.cargo_reserved_top_y + 2.5 / page_h_pt)
        else:
            body_top = max(
                cy0 + pad_y_norm,
                cargo_reg.caption_bottom_y + 2.0 / page_h_pt if (cargo_reg.static_spans and blank_geom.prebuilt_blank_page is None) else cy0 + pad_y_norm,
            )
        if blank_geom.cargo_reserved_bot_y is not None:
            body_bot = min(cy1 - pad_y_norm, blank_geom.cargo_reserved_bot_y - 2.5 / page_h_pt)
        else:
            body_bot = cy1 - pad_y_norm
        avail_cargo_h = max(0.04, body_bot - body_top)

        top_blocks = [b for b in plan.cargo_blocks if b.vertical_anchor == "top_flow"]
        bot_blocks = [b for b in plan.cargo_blocks if b.vertical_anchor == "bottom_pinned"]

        # On multi-column forms with a narrow marks/container col 0 and wide description col, shift
        # full-width prose clauses/summaries to start at `desc_col` so marks col stays clean (matching
        # real `R2 C0 = 4.3%`) and eliminating synthetic `dx=0.000` straight-down `order[52]` stacks!
        desc_col_idx: int | None = None
        if len(col_geoms) >= 3 and col_geoms[0].role_hint in ("marks", "container"):
            for cg in col_geoms[1:]:
                if cg.role_hint == "description":
                    desc_col_idx = cg.col_idx
                    break

        def _maybe_shift_clause_span(blk: CargoBlock) -> CargoBlock:
            if (
                desc_col_idx is not None
                and blk.layout_mode == "span_band"
                and blk.record_type in ("clause", "summary")
                and (blk.span_col_start is None or blk.span_col_start == 0)
            ):
                s1 = blk.span_col_end if blk.span_col_end is not None else len(col_geoms) - 1
                s1 = max(desc_col_idx, min(len(col_geoms) - 1, s1))
                shifted_w_pt = (col_geoms[s1].x1 - col_geoms[desc_col_idx].x0) * page_w_pt
                if shifted_w_pt >= 175.0:
                    return blk.model_copy(update={"span_col_start": desc_col_idx, "span_col_end": s1})
            return blk

        top_blocks = [_maybe_shift_clause_span(b) for b in top_blocks]
        bot_blocks = [_maybe_shift_clause_span(b) for b in bot_blocks]

        # Append any genuinely clipped cover-box lines as a safe continuation clause (zero silent drops!)
        if cover_box_overflow:
            ovf_lines = [
                (
                    " ".join(ovf_ls)
                    if (
                        ovf_role in _OVERFLOW_ROLE_LABELS
                        and _OVERFLOW_ROLE_LABELS[ovf_role] in " ".join(ovf_ls).upper()
                    )
                    else (
                        f"{_OVERFLOW_ROLE_LABELS[ovf_role]}: {' '.join(ovf_ls)}"
                        if ovf_role in _OVERFLOW_ROLE_LABELS
                        else f"{ovf_role.replace('_', ' ').upper()} (CONT.): {' '.join(ovf_ls)}"
                    )
                )
                for ovf_role, ovf_ls in cover_box_overflow
                if ovf_ls
            ]
            if ovf_lines:
                top_blocks.append(
                    _maybe_shift_clause_span(
                        CargoBlock(
                            record_type="clause",
                            layout_mode="span_band",
                            vertical_anchor="top_flow",
                            gap_lines_before=1,
                            span_col_start=0,
                            span_col_end=len(col_geoms) - 1,
                            span_lines=ovf_lines,
                        )
                    )
                )

        def _measure_layout(fs_pt: float) -> tuple[float, float, list[Any], list[Any]]:
            pitch = (fs_pt * 1.18) / page_h_pt
            exp_top = []
            h_top = 0.0
            for b in top_blocks:
                kind, segs = _expand_cargo_block_lines(b, col_geoms, plan, r35_target, font_family, fs_pt, page_w_pt)
                if not segs:
                    continue
                n_rows = max(len(ls) for _, _, _, ls in segs)
                gap_h = b.gap_lines_before * pitch * 0.55
                blk_h = n_rows * pitch
                exp_top.append((b, kind, segs, gap_h, blk_h))
                h_top += gap_h + blk_h
            exp_bot = []
            h_bot = 0.0
            for b in bot_blocks:
                kind, segs = _expand_cargo_block_lines(b, col_geoms, plan, r35_target, font_family, fs_pt, page_w_pt)
                if not segs:
                    continue
                n_rows = max(len(ls) for _, _, _, ls in segs)
                blk_h = n_rows * pitch
                exp_bot.append((b, kind, segs, 0.0, blk_h))
                h_bot += blk_h + pitch * 0.25
            return h_top, h_bot, exp_top, exp_bot

        # Real ERP systems hold steady cargo font size and spill cleanly to riders (proven on Real-Train-600);
        # allow at most ONE gentle -0.4pt stepdown (never cramming down to 6.2pt!).
        chosen = _measure_layout(base_entry_fs)
        used_cargo_fs = base_entry_fs
        if chosen[0] + chosen[1] > avail_cargo_h and not plan.rider_plan.rider_container_indices:
            gentle_fs = max(7.2, round(base_entry_fs - 0.4, 2))
            if gentle_fs < base_entry_fs:
                cand = _measure_layout(gentle_fs)
                if cand[0] + cand[1] <= avail_cargo_h:
                    chosen = cand
                    used_cargo_fs = gentle_fs

        h_top, h_bot, exp_top, exp_bot = chosen
        line_h_norm = (used_cargo_fs * 1.02) / page_h_pt
        pitch_norm = (used_cargo_fs * 1.18) / page_h_pt
        pad_x_norm = 2.0 / page_w_pt

        # Reserve bottom band ONLY if bottom blocks fit cleanly below top_flow (or within 45% of canvas)
        place_bottom_on_cover = bool(exp_bot) and (h_top + h_bot + pitch_norm * 0.5 <= avail_cargo_h)
        top_limit_y = (body_bot - h_bot - pitch_norm * 0.5) if place_bottom_on_cover else body_bot

        # Emit top_flow blocks (spilling clean overflow lines/containers to structured `rider_queue`!)
        cur_y = body_top
        for blk_obj, kind, segs, gap_h, _blk_h in exp_top:
            if cur_y > body_top:
                cur_y += gap_h
            if blk_obj.layout_mode == "equipment_table" and blk_obj.equipment_table is not None:
                # Emit container-by-container so a container NEVER splits mid-row across cover and rider,
                # and overflowing containers spill cleanly as structured multi-column `_RiderRow` rows!
                et = blk_obj.equipment_table
                s0 = max(0, min(len(col_geoms) - 1, et.span_col_start))
                s1 = max(s0, min(len(col_geoms) - 1, et.span_col_end if et.span_col_end >= s0 else len(col_geoms) - 1))
                lx0 = col_geoms[s0].x0 + pad_x_norm
                lx1 = col_geoms[s1].x1 - pad_x_norm
                avail_w_et = max(40.0, (col_geoms[s1].x1 - col_geoms[s0].x0) * page_w_pt - 4.8)
                span_y_start = cur_y
                emitted_any = False
                if et.header_line.strip():
                    hdr_ls = _wrap_lines_to_width([et.header_line.strip()], avail_w_et, font_family, used_cargo_fs)
                    if cur_y + len(hdr_ls) * pitch_norm <= top_limit_y + 0.002:
                        for txt in hdr_ls:
                            clerk_lines.append(
                                _make_text_line(
                                    txt,
                                    lx0,
                                    cur_y,
                                    lx1,
                                    cur_y + line_h_norm,
                                    font_family=font_family,
                                    font_size_pt=used_cargo_fs,
                                    page_w_pt=page_w_pt,
                                    align="left",
                                    region_id=cargo_reg.region_id,
                                )
                            )
                            cur_y += pitch_norm
                            emitted_any = True
                idxs_et = et.container_indices if et.container_indices else list(range(len(containers_all)))
                spilled_et = False
                for ci in idxs_et:
                    if not (0 <= ci < len(containers_all)):
                        continue
                    c_obj = containers_all[ci]
                    eid = str(c_obj.get("equipmentIdentifier") or "").upper()
                    pq = placements_global.get(eid) if et.include_packages else None
                    row_txt = format_container_row_from_target(c_obj, plan, pq, pkg_noun=pkg_noun_global)
                    row_ls = _wrap_lines_to_width([row_txt], avail_w_et, font_family, used_cargo_fs)
                    req_h_row = max(1, len(row_ls)) * pitch_norm
                    if spilled_et or cur_y + req_h_row > top_limit_y + 0.001:
                        spilled_et = True
                        overflow_occurred = True
                        rider_queue.append(_make_container_rider_row(c_obj, plan, pq, pkg_noun_global))
                        continue
                    for txt in row_ls:
                        clerk_lines.append(
                            _make_text_line(
                                txt,
                                lx0,
                                cur_y,
                                lx1,
                                cur_y + line_h_norm,
                                font_family=font_family,
                                font_size_pt=used_cargo_fs,
                                page_w_pt=page_w_pt,
                                align="left",
                                region_id=cargo_reg.region_id,
                            )
                        )
                        cur_y += pitch_norm
                        emitted_any = True
                if et.include_totals_row and len(idxs_et) >= 2:
                    tot_txt = f"{et.totals_prefix} {len(idxs_et)} CONTAINERS"
                    if spilled_et or cur_y + line_h_norm > top_limit_y + 0.001:
                        overflow_occurred = True
                        rider_queue.append(_RiderRow(kind="text", s0=s0, s1=s1, align="left", text=tot_txt))
                    else:
                        clerk_lines.append(
                            _make_text_line(
                                tot_txt,
                                lx0,
                                cur_y,
                                lx1,
                                cur_y + line_h_norm,
                                font_family=font_family,
                                font_size_pt=used_cargo_fs,
                                page_w_pt=page_w_pt,
                                align="left",
                                region_id=cargo_reg.region_id,
                            )
                        )
                        cur_y += pitch_norm
                        emitted_any = True
                if emitted_any and s1 > s0:
                    span_blocked_y.append((span_y_start, cur_y))
            elif kind == "span":
                s0, s1, align, ls = segs[0]
                lx0 = col_geoms[s0].x0 + pad_x_norm
                lx1 = col_geoms[s1].x1 - pad_x_norm
                span_y_start = cur_y
                emitted_any = False
                for txt in ls:
                    if cur_y + line_h_norm > top_limit_y:
                        overflow_occurred = True
                        rider_queue.append(_RiderRow(kind="text", s0=s0, s1=s1, align=align, text=txt))
                        continue
                    clerk_lines.append(
                        _make_text_line(
                            txt,
                            lx0,
                            cur_y,
                            lx1,
                            cur_y + line_h_norm,
                            font_family=font_family,
                            font_size_pt=used_cargo_fs,
                            page_w_pt=page_w_pt,
                            align=align,
                            region_id=cargo_reg.region_id,
                        )
                    )
                    cur_y += pitch_norm
                    emitted_any = True
                if emitted_any and s1 > s0:
                    span_blocked_y.append((span_y_start, cur_y))
            else:
                # Columnar row: advance all columns in parallel from block_y0
                blk_y0 = cur_y
                max_y_end = blk_y0
                for s0, _s1, align, ls in segs:
                    lx0 = col_geoms[s0].x0 + pad_x_norm
                    lx1 = col_geoms[s0].x1 - pad_x_norm
                    cy_col = blk_y0
                    for txt in ls:
                        if cy_col + line_h_norm > top_limit_y:
                            overflow_occurred = True
                            rider_queue.append(_RiderRow(kind="text", s0=s0, s1=s0, align=align, text=txt))
                            continue
                        clerk_lines.append(
                            _make_text_line(
                                txt,
                                lx0,
                                cy_col,
                                lx1,
                                cy_col + line_h_norm,
                                font_family=font_family,
                                font_size_pt=used_cargo_fs,
                                page_w_pt=page_w_pt,
                                align=align,
                                region_id=cargo_reg.region_id,
                            )
                        )
                        cy_col += pitch_norm
                    max_y_end = max(max_y_end, cy_col)
                cur_y = max_y_end

        # Emit bottom_pinned blocks with capped natural whitespace gap (eliminating synthetic dy > 0.05 `order[52]` teleports!)
        if exp_bot:
            if place_bottom_on_cover:
                max_pin_gap = min(0.036, pitch_norm * 2.8)
                natural_bot_y = max(cur_y + pitch_norm * 0.85, min(body_bot - h_bot, cur_y + max_pin_gap))
                bot_y = min(body_bot - h_bot, natural_bot_y)
                for _b, kind, segs, _, _ in exp_bot:
                    bottom_pinned_placed += 1
                    if kind == "span":
                        s0, s1, align, ls = segs[0]
                        lx0 = col_geoms[s0].x0 + pad_x_norm
                        lx1 = col_geoms[s1].x1 - pad_x_norm
                        sy_start = bot_y
                        for txt in ls:
                            if bot_y + line_h_norm <= body_bot + 0.002:
                                clerk_lines.append(
                                    _make_text_line(
                                        txt,
                                        lx0,
                                        bot_y,
                                        lx1,
                                        min(body_bot, bot_y + line_h_norm),
                                        font_family=font_family,
                                        font_size_pt=used_cargo_fs,
                                        page_w_pt=page_w_pt,
                                        align=align,
                                        region_id=cargo_reg.region_id,
                                    )
                                )
                                bot_y += pitch_norm
                        if s1 > s0:
                            span_blocked_y.append((sy_start, bot_y))
                    else:
                        by0 = bot_y
                        max_by = by0
                        for s0, _s1, align, ls in segs:
                            lx0 = col_geoms[s0].x0 + pad_x_norm
                            lx1 = col_geoms[s0].x1 - pad_x_norm
                            cy_col = by0
                            for txt in ls:
                                if cy_col + line_h_norm <= body_bot + 0.002:
                                    clerk_lines.append(
                                        _make_text_line(
                                            txt,
                                            lx0,
                                            cy_col,
                                            lx1,
                                            min(body_bot, cy_col + line_h_norm),
                                            font_family=font_family,
                                            font_size_pt=used_cargo_fs,
                                            page_w_pt=page_w_pt,
                                            align=align,
                                            region_id=cargo_reg.region_id,
                                        )
                                    )
                                    cy_col += pitch_norm
                            max_by = max(max_by, cy_col)
                        bot_y = max_by + pitch_norm * 0.35
            else:
                overflow_occurred = True
                for _b, _kind, segs, _, _ in exp_bot:
                    for s0, s1, align, ls in segs:
                        for txt in ls:
                            rider_queue.append(_RiderRow(kind="text", s0=s0, s1=s1, align=align, text=txt))

        # Draw cargo column vertical dividers clipped cleanly behind all span_band y-intervals!
        for cg in col_geoms[1:]:
            if cg.has_left_divider:
                rules.extend(_clip_vertical_divider(cg.x0, cy0, cy1, span_blocked_y, weight="hairline"))

    # 5. Append explicitly routed rider containers & clauses as structured `_RiderRow` items
    if plan.rider_plan.rider_container_indices and containers_all and col_geoms:
        for ci in plan.rider_plan.rider_container_indices:
            if 0 <= ci < len(containers_all):
                c_obj = containers_all[ci]
                eid = str(c_obj.get("equipmentIdentifier") or "").upper()
                rider_queue.append(
                    _make_container_rider_row(
                        c_obj,
                        plan,
                        placements_global.get(eid),
                        pkg_noun_global,
                    )
                )
    for rc in plan.rider_plan.rider_extra_clauses:
        if rc.strip() and col_geoms:
            rider_queue.append(_RiderRow(kind="text", s0=0, s1=len(col_geoms) - 1, align="left", text=_clean_text(rc)))

    # 6. Post-Pagination Rider (Layer 1C verbatim / Container Manifest / Multi-Column Hybrid) + Legal + Exact `PAGE k OF N`!
    raw_rider_pages: list[VectorPageSpec] = []
    if rider_queue and col_geoms:
        n_rider_ctrs = sum(1 for r in rider_queue if r.kind == "container")
        use_container_manifest = n_rider_ctrs >= 3 and (seed % 7) == 0
        prebuilt_riders = blank_geom.prebuilt_rider_geometries
        rider_hdr_values: dict[str, list[str]] = {
            "bl_number": [bl_number_txt] if bl_number_txt else [],
            "vessel_voyage": [vessel_voy_txt] if vessel_voy_txt else [],
            "vessel_only": [vessel_only_txt] if vessel_only_txt else [],
            "voyage_only": [voyage_only_txt] if voyage_only_txt else [],
            "port_loading": [pol_txt] if pol_txt else [],
            "port_discharge": [pod_txt] if pod_txt else [],
            "place_delivery": [place_deliv_txt] if place_deliv_txt else [],
            "num_originals": [num_orig_txt] if num_orig_txt else [],
            "signature": list(sig_lines),
        }

        est_rows_per_rider = max(14, int((0.72 * page_h_pt) / (used_cargo_fs * 1.45)))
        max_rider_pages = 24
        rem: list[_RiderRow] = list(rider_queue)
        p_idx = 2
        r_sheet_idx = 0
        while rem and r_sheet_idx < max_rider_pages:
            prev_len = len(rem)
            prev_head_text = rem[0].text if rem and rem[0].kind == "text" else ""
            if use_container_manifest:
                rp_spec, rem = _build_container_manifest_page(
                    aspect_ratio=blank_geom.aspect_ratio,
                    page_w_pt=page_w_pt,
                    font_family=font_family,
                    bold_family=bold_family,
                    entry_fs_pt=used_cargo_fs,
                    bl_number=bl_number_txt,
                    vessel_voyage=vessel_voy_txt,
                    pol=pol_txt,
                    pod=pod_txt,
                    rider_rows=rem,
                    total_container_count=n_rider_ctrs,
                    seed=seed + r_sheet_idx,
                )
            elif prebuilt_riders:
                r_geom = prebuilt_riders[min(r_sheet_idx, len(prebuilt_riders) - 1)]
                rp_spec, rem = _build_layer1c_rider_page(
                    rider_geom=r_geom,
                    font_family=font_family,
                    bold_family=bold_family,
                    entry_fs_pt=used_cargo_fs,
                    header_values=rider_hdr_values,
                    rider_rows=rem,
                    seed=seed + r_sheet_idx,
                )
                made_progress = (len(rem) < prev_len) or (
                    bool(rem) and rem[0].kind == "text" and len(rem[0].text) < len(prev_head_text)
                )
                if not made_progress:
                    # Fallback if a degenerate blank rider had no usable cargo height
                    is_last = len(rem) <= est_rows_per_rider
                    rp_spec, rem = _build_hybrid_rider_page(
                        page_num=p_idx,
                        total_pages=p_idx,
                        aspect_ratio=blank_geom.aspect_ratio,
                        page_w_pt=page_w_pt,
                        form_style=blank_geom.form_style,
                        font_family=font_family,
                        bold_family=bold_family,
                        entry_fs_pt=used_cargo_fs,
                        bl_number=bl_number_txt,
                        vessel_voyage=vessel_voy_txt,
                        pol=pol_txt,
                        pod=pod_txt,
                        repeat_roles=plan.rider_plan.repeat_header_roles,
                        col_geoms=col_geoms,
                        rider_lines_queue=rem,
                        include_signature=(is_last and ("signature" in plan.rider_plan.repeat_header_roles or bool(sig_lines))),
                        signature_lines=sig_lines,
                    )
            else:
                is_last = len(rem) <= est_rows_per_rider
                rp_spec, rem = _build_hybrid_rider_page(
                    page_num=p_idx,
                    total_pages=p_idx,
                    aspect_ratio=blank_geom.aspect_ratio,
                    page_w_pt=page_w_pt,
                    form_style=blank_geom.form_style,
                    font_family=font_family,
                    bold_family=bold_family,
                    entry_fs_pt=used_cargo_fs,
                    bl_number=bl_number_txt,
                    vessel_voyage=vessel_voy_txt,
                    pol=pol_txt,
                    pod=pod_txt,
                    repeat_roles=plan.rider_plan.repeat_header_roles,
                    col_geoms=col_geoms,
                    rider_lines_queue=rem,
                    include_signature=(is_last and ("signature" in plan.rider_plan.repeat_header_roles or bool(sig_lines))),
                    signature_lines=sig_lines,
                )
            made_progress_final = (len(rem) < prev_len) or (
                bool(rem) and rem[0].kind == "text" and len(rem[0].text) < len(prev_head_text)
            )
            if not made_progress_final:
                raise RuntimeError(
                    f"Rider pagination stalled on sheet {r_sheet_idx + 1} with {len(rem)} unplaced row(s)."
                )
            raw_rider_pages.append(rp_spec)
            p_idx += 1
            r_sheet_idx += 1
        if rem:
            raise RuntimeError(
                f"Rider pagination exceeded maximum {max_rider_pages} sheets with {len(rem)} unplaced row(s)."
            )

    # Assemble secondary pages identically to `packets.py` (preserving reverse-side Layer 1C `legal_terms` sheets!)
    legal_list: list[VectorPageSpec] = list(blank_geom.prebuilt_legal_pages)
    secondary_raw: list[tuple[str, VectorPageSpec]] = []
    if blank_geom.duplex_legal_after_cover and legal_list:
        secondary_raw.append(("legal", legal_list.pop(0)))
        for rp in raw_rider_pages:
            secondary_raw.append(("rider", rp))
            if legal_list:
                secondary_raw.append(("legal", legal_list.pop(0)))
        for lp in legal_list:
            secondary_raw.append(("legal", lp))
    else:
        for rp in raw_rider_pages:
            secondary_raw.append(("rider", rp))
        for lp in legal_list:
            secondary_raw.append(("legal", lp))

    def _fit_rider_page_counter(
        ln: VectorTextLine,
        abs_p: int,
        tot_p: int,
        *,
        prefer_long: bool,
        pw_pt: float,
    ) -> VectorTextLine:
        """Fit final `PAGE k OF N` / `k OF N` / `k/N` strictly inside `ln`'s horizontal ink bounds."""
        slot_w_pt = max(6.0, (ln.x2 - ln.x1) * pw_pt)
        cands = (
            (f"PAGE {abs_p} OF {tot_p}", f"{abs_p} OF {tot_p}", f"{abs_p}/{tot_p}")
            if prefer_long
            else (f"{abs_p} OF {tot_p}", f"{abs_p}/{tot_p}")
        )
        for cand in cands:
            for fs_try in (ln.font_size_pt, max(5.4, round(ln.font_size_pt - 1.0, 2)), 4.8):
                nat_w = estimate_text_width_pt(cand, ln.font_family, fs_try)
                if nat_w * 0.65 <= slot_w_pt + 0.1:
                    return _make_text_line(
                        cand,
                        ln.x1,
                        ln.y1,
                        ln.x2,
                        ln.y2,
                        font_family=ln.font_family,
                        font_size_pt=fs_try,
                        page_w_pt=pw_pt,
                        align=ln.align,
                        color_rgb=ln.color_rgb,
                        region_id=ln.region_id,
                        min_tz_pct=65.0,
                    )
        return _make_text_line(
            f"{abs_p}/{tot_p}",
            ln.x1,
            ln.y1,
            ln.x2,
            ln.y2,
            font_family=ln.font_family,
            font_size_pt=4.8,
            page_w_pt=pw_pt,
            align=ln.align,
            color_rgb=ln.color_rgb,
            region_id=ln.region_id,
            min_tz_pct=55.0,
        )

    final_page_count = 1 + len(secondary_raw)
    secondary_pages: list[VectorPageSpec] = []
    for abs_page_num, (kind_pg, pg_spec) in enumerate(secondary_raw, start=2):
        if kind_pg == "rider":
            patched_list: list[VectorTextLine] = []
            for ln in pg_spec.text_lines:
                if ln.text == "@@PGL@":
                    patched_list.append(
                        _fit_rider_page_counter(
                            ln,
                            abs_page_num,
                            final_page_count,
                            prefer_long=True,
                            pw_pt=pg_spec.page_width_pt,
                        )
                    )
                elif ln.text == "@@PG@@" or (
                    ln.region_id.startswith("rider_hdr_") and ln.text.startswith("PAGE ")
                ):
                    patched_list.append(
                        _fit_rider_page_counter(
                            ln,
                            abs_page_num,
                            final_page_count,
                            prefer_long=False,
                            pw_pt=pg_spec.page_width_pt,
                        )
                    )
                else:
                    patched_list.append(ln)
            patched_spec = VectorPageSpec(
                aspect_ratio=pg_spec.aspect_ratio,
                page_width_pt=pg_spec.page_width_pt,
                rects=pg_spec.rects,
                rules=pg_spec.rules,
                text_lines=tuple(patched_list),
                page_role=pg_spec.page_role,
            )
            validate_page_geometry(patched_spec, check_horizontal_ink_bounds=True)
            secondary_pages.append(patched_spec)
        else:
            secondary_pages.append(pg_spec)

    # Emit cover page_number across ALL cover page_number slots ONLY post-pagination with true final_page_count!
    for pn_reg in page_num_regions:
        p_txt = f"1 OF {final_page_count}" if final_page_count > 1 else "1 OF 1"
        p_placed, _ = _place_region_entry(
            pn_reg,
            CellEntry(region_id=pn_reg.region_id, lines=[p_txt], anchor_mode="inline_beside_caption"),
            font_family=font_family,
            entry_fs_pt=base_entry_fs,
            page_w_pt=page_w_pt,
            page_h_pt=page_h_pt,
        )
        clerk_lines.extend(p_placed)

    # Emit cover continuation notice ONLY when a rider page actually exists (not purely for legal T&C back pages)!
    if raw_rider_pages and cargo_reg is not None and plan.rider_plan.cover_continuation_notice.strip():
        cx0, _cy0, cx1, cy1 = cargo_reg.box
        notice_h = (used_cargo_fs * 1.05) / page_h_pt
        notice_y0 = min(cy1 - notice_h - 0.002, (blank_geom.cargo_reserved_bot_y - notice_h - 0.003) if blank_geom.cargo_reserved_bot_y is not None else cy1 - notice_h - 0.002)
        notice_line = _make_text_line(
            plan.rider_plan.cover_continuation_notice,
            cx0 + 0.008,
            notice_y0,
            cx1 - 0.008,
            notice_y0 + notice_h,
            font_family=bold_family,
            font_size_pt=min(7.5, used_cargo_fs),
            page_w_pt=page_w_pt,
            align="center",
            region_id=cargo_reg.region_id,
        )
        clerk_lines.append(notice_line)

    # Place optional free stamps strictly in unoccupied whitespace (zero collisions!)
    if plan.free_stamps and cargo_reg is not None:
        cx0, _cy0, cx1, cy1 = cargo_reg.box
        occupied_now = [(ln.x1, ln.y1, ln.x2, ln.y2) for ln in (*static_lines, *clerk_lines)]
        for st in plan.free_stamps:
            sw = min(0.32, max(0.14, (estimate_text_width_pt(st.text, bold_family, 8.8) + 12.0) / page_w_pt))
            sh = 14.0 / page_h_pt
            if st.zone == "cargo_lower_right":
                sx0, sy0 = cx1 - sw - 0.012, cy1 - sh - 0.012
            elif st.zone == "cargo_lower_center":
                sx0, sy0 = 0.5 * (cx0 + cx1 - sw), cy1 - sh - 0.012
            elif st.zone == "footer_right":
                sx0, sy0 = 0.94 - sw, 0.89
            else:
                sx0, sy0 = 0.94 - sw, 0.14
            sb = (sx0, sy0, sx0 + sw, sy0 + sh)
            if not any(_rects_overlap(sb, ob, tol=0.002) for ob in occupied_now):
                if st.boxed:
                    rects.append(
                        VectorRect(
                            x1=sb[0],
                            y1=sb[1],
                            x2=sb[2],
                            y2=sb[3],
                            borders=RegionBorders(top="thin", right="thin", bottom="thin", left="thin"),
                            stroke_rgb=(0.15, 0.20, 0.45),
                            region_id="free_stamp",
                        )
                    )
                st_line = _make_text_line(
                    st.text,
                    sb[0] + 0.004,
                    sb[1] + 0.002,
                    sb[2] - 0.004,
                    sb[3] - 0.002,
                    font_family=bold_family,
                    font_size_pt=8.4,
                    page_w_pt=page_w_pt,
                    align="center",
                    color_rgb=(0.12, 0.18, 0.42),
                    region_id="free_stamp",
                )
                clerk_lines.append(st_line)
                occupied_now.append(sb)

    # Final strict zero-overlap filter on cover
    clean_clerk = _filter_non_overlapping_lines(clerk_lines, static_lines)
    cover_all_lines = tuple(static_lines) + tuple(clean_clerk)
    cover_spec = VectorPageSpec(
        aspect_ratio=blank_geom.aspect_ratio,
        page_width_pt=page_w_pt,
        rects=tuple(rects),
        rules=tuple(rules),
        text_lines=cover_all_lines,
        page_role="cover_bl",
    )
    validate_page_geometry(cover_spec)

    doc_spec = VectorDocumentSpec(document_id=doc_id, pages=(cover_spec, *secondary_pages))
    return ExecutionResult(
        doc_spec=doc_spec,
        page_count=final_page_count,
        overflow_occurred=overflow_occurred,
        used_cargo_font_pt=used_cargo_fs,
        bottom_pinned_placed=bottom_pinned_placed,
        cover_text_lines=len(cover_all_lines),
        total_text_lines=sum(len(p.text_lines) for p in doc_spec.pages),
    )
