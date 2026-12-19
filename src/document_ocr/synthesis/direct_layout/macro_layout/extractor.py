"""Hybrid Visual-Form + Semantic Macro-Layout Extractor for Track 3 (Pure NumPy + PIL).

Extracts complete `MacroLayoutBlueprint` instances from BOTH:
  - Gold labeled real B/Ls (`real-train.jsonl`), AND
  - Silver R33-predicted unlabeled real B/Ls (`filtered-bl-swb-max5-1918-ppocr6-v1`).

Combines three complementary signals with zero OpenCV or PyTorch dependencies:
  1. Pure-NumPy/PIL morphological ruled-line & form-cell detection on rendered PDF rasters
     (`detect_ruled_form_cells`) — captures true table gridlines, form boxes, and logo/stamp ink.
  2. Optional PaddleX `PP-DocLayout` box import (`load_paddlex_layout_boxes`) for `table`, `seal`,
     `doc_title`, and `image`/`figure` priors when a PaddleX layout pass is supplied.
  3. Target-grounded + caption-anchored Page-0 semantic zone assignment covering all 10 B/L macro
     zones, per-zone typography (`font_height_norm`, `line_pitch_norm`, `align`), 5-column cargo
     sub-grid, placement regimes, conditioning vector, and baseline row-sharing hints.
"""

from __future__ import annotations

import json
import os
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from document_ocr.spatial_inputs.paddle import (
    PaddlePage,
    PaddleRegion,
    pages_from_record,
    serialize,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import pages_to_dicts
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    FINE_FOOTER_SLOTS,
    FINE_ROUTE_SLOTS,
    FINE_SLOT_NAMES,
    MACRO_ZONE_NAMES,
    AlignMode,
    AuxLayoutSlots,
    BlPlacement,
    CargoColumnSubGrid,
    CarrierTier,
    ContainerBucket,
    CorridorMode,
    DeliveryAgentPlacement,
    FormStyle,
    LabelSource,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    NegotiabilityMode,
    NotifyPlacement,
    PageBucket,
    RowSharingHints,
    UpperTopology,
    project_fine_slots_minimal,
)
from document_ocr.synthesis.direct_layout.quadrant_mix import (
    QuadrantMixConfig,
    find_clean_quadrant,
)
from document_ocr.synthesis.direct_layout.zone_mix import (
    _CARGO_BANNER_RE,
    _CARGO_COL_HEADER_RE,
    _EGYPT_CORRIDOR_RE,
    _UAE_CORRIDOR_RE,
    ZoneMixConfig,
    _detect_brands,
    _norm_alnum,
    find_clean_seam,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order

_DEFAULT_ZONE_CFG = ZoneMixConfig()
_DEFAULT_QUAD_CFG = QuadrantMixConfig()

_MAJOR_LINERS: frozenset[str] = frozenset(
    {
        "MAERSK",
        "MSC",
        "CMA_CGM",
        "HAPAG_LLOYD",
        "COSCO",
        "OOCL",
        "ONE",
        "EVERGREEN",
        "YANG_MING",
        "HMM",
        "ZIM",
        "WAN_HAI",
        "PIL",
    }
)
_REGIONAL_LINERS: frozenset[str] = frozenset(
    {
        "EMIRATES_SHIPPING",
        "SEA_LEAD",
        "ARKAS",
        "TURKON",
        "GRIMALDI",
        "MESSINA",
        "TARROS",
        "KMTC",
        "SINOKOR",
        "SITC",
        "RCL",
        "TS_LINES",
        "SAFEEN",
        "BORCHARD",
        "CU_LINES",
    }
)

_TITLE_RE = re.compile(
    r"\b(?:BILL\s+OF\s+LADING|SEA\s*WAYBILL|WAYBILL|COMBINED\s+TRANSPORT|"
    r"MULTIMODAL\s+TRANSPORT|HOUSE\s+BILL|ORIGINAL|NON[- ]NEGOTIABLE)\b",
    re.I,
)
_BL_CAP_RE = re.compile(
    r"\b(?:B/?L\s*(?:NO|NUM|NUMBER|#|:)|BILL\s+OF\s+LADING\s*(?:NO|NUM|NUMBER)|"
    r"WAYBILL\s*(?:NO|NUM)|SWB\s*NO|BOOKING\s*(?:NO|REF)|EXPORT\s+REF|DOCUMENT\s+NO)\b",
    re.I,
)
_BL_PURE_CAP_RE = re.compile(
    r"\b(?:B/?L\s*(?:NO|NUM|NUMBER|#|:)|BILL\s+OF\s+LADING\s*(?:NO|NUM|NUMBER)|"
    r"WAYBILL\s*(?:NO|NUM)|SWB\s*NO|DOCUMENT\s+NO)\b",
    re.I,
)
_BOOKING_REF_CAP_RE = re.compile(
    r"\b(?:BOOKING\s*(?:NO|NUM|REF|#)|BKG\s*NO|EXPORT\s+REF|SHIPPER'?S?\s+REF|"
    r"CARRIER'?S?\s+REF|REFERENCE\s*(?:NO|NUM|#)|CUSTOMER\s+REF)\b",
    re.I,
)
_SHIPPER_CAP_RE = re.compile(r"\b(?:SHIPPER|EXPORTER)\b", re.I)
_CONSIGNEE_CAP_RE = re.compile(r"\bCONSIGNEE\b|TO\s+(?:THE\s+)?ORDER\s+OF", re.I)
_NOTIFY_CAP_RE = re.compile(r"\bNOTIFY\s*(?:PARTY|ADDRESS)?\b|ALSO\s+NOTIFY", re.I)
_DELIVERY_CAP_RE = re.compile(
    r"\b(?:DELIVERY\s+AGENT|FOR\s+DELIVERY\s+(?:OF\s+GOODS\s+)?APPLY|"
    r"DISCHARGE\s+AGENT|DESTINATION\s+AGENT|FORWARDING\s+AGENT|RELEASE\s+AGENT)\b",
    re.I,
)
_FORWARDING_AGENT_CAP_RE = re.compile(
    r"\b(?:FORWARDING\s+AGENT|FMC\s*NO|EXPORT\s+INSTRUCTIONS|"
    r"POINT\s+AND\s+COUNTRY\s+OF\s+ORIGIN)\b",
    re.I,
)
_ROUTE_CAP_RE = re.compile(
    r"\b(?:OCEAN\s+VESSEL|VESSEL|VOYAGE|PRE[- ]?CARRIAGE|PLACE\s+OF\s+RECEIPT|"
    r"PORT\s+OF\s+LOAD(?:ING)?|PORT\s+OF\s+DISCHARGE|PLACE\s+OF\s+DELIVERY|FINAL\s+DESTINATION)\b",
    re.I,
)
_ROUTE_BAND_Y_RE = re.compile(
    r"\b(?:OCEAN\s+VESSEL|VESSEL|VOYAGE|PRE[- ]?CARRIAGE|"
    r"PORT\s+OF\s+LOAD(?:ING)?|PORT\s+OF\s+DISCHARGE)\b",
    re.I,
)
_PRE_CARRIAGE_CAP_RE = re.compile(
    r"\b(?:PRE[- ]?CARRIAGE(?:\s+BY)?|FEEDER\s+VESSEL|INITIAL\s+CARRIAGE)\b",
    re.I,
)
_POR_CAP_RE = re.compile(r"\b(?:PLACE\s+OF\s+RECEIPT|RECEIPT\s+AT)\b", re.I)
_VESSEL_VOY_CAP_RE = re.compile(r"\b(?:OCEAN\s+VESSEL|VESSEL|VOYAGE)\b", re.I)
_POL_CAP_RE = re.compile(
    r"\b(?:PORT\s+OF\s+LOAD(?:ING)?|LOAD(?:ING)?\s+PORT|LOADING\s+PIER|\bPOL\b)",
    re.I,
)
_POD_CAP_RE = re.compile(r"\b(?:PORT\s+OF\s+DISCHARGE|DISCHARGE\s+PORT|\bPOD\b)", re.I)
_PFD_CAP_RE = re.compile(r"\b(?:PLACE\s+OF\s+DELIVERY|FINAL\s+DESTINATION|DELIVERY\s+AT)\b", re.I)
_FOOTER_CAP_RE = re.compile(
    r"\b(?:PLACE\s+AND\s+DATE\s+OF\s+ISSUE|DATE\s+OF\s+ISSUE|SHIPPED\s+ON\s+BOARD|"
    r"FREIGHT\s+(?:PREPAID|COLLECT|PAYABLE)|NUMBER\s+OF\s+ORIGINAL|"
    r"SIGNED\s+FOR|AS\s+AGENT|IN\s+WITNESS\s+WHEREOF)\b",
    re.I,
)
_FREIGHT_TERMS_CAP_RE = re.compile(
    r"\b(?:FREIGHT\s+(?:PREPAID|COLLECT|PAYABLE|CHARGES|AND\s+CHARGES|&\s*CHARGES|"
    r"TERM|DETAILS|AS\s+ARRANGED)|OCEAN\s+FREIGHT|PAYMENT\s+TERMS|CHARGES\s+CODE|"
    r"PREPAID\s+AT|COLLECT\s+AT|PAYABLE\s+AT|RATE\s+PER|REVENUE\s+TONS|"
    r"AMOUNT\s+(?:PREPAID|COLLECT))\b",
    re.I,
)
_TOTALS_CAP_RE = re.compile(
    r"\b(?:TOTAL\s+(?:NO\.?\s+OF\s+)?(?:CONTAINERS?|PACKAGES?|PKGS?|CARTONS?|CTNS?|"
    r"WEIGHT|GROSS(?:\s+WEIGHT)?|CBM|VOLUME|MEASUREMENT|PREPAID|COLLECT|CHARGES|"
    r"IN\s+WORDS)|CONTAINER\s+SUMMARY|"
    r"SAY\s+(?:TOTAL\s+)?(?:ONE|TWO|THREE|FOUR|FIVE|SIX|SEVEN|EIGHT|NINE|TEN|"
    r"ELEVEN|TWELVE|\d+))\b",
    re.I,
)
_PLACE_ISSUE_CAP_RE = re.compile(
    r"\b(?:PLACE\s+(?:AND\s+DATE\s+)?OF\s+ISSUE|ISSUED\s+AT|PLACE\s+OF\s+B/?L\s+ISSUE)\b",
    re.I,
)
_ISSUE_SOB_DATE_CAP_RE = re.compile(
    r"\b(?:DATE\s+OF\s+ISSUE|SHIPPED\s+ON\s+BOARD|LADEN\s+ON\s+BOARD|"
    r"ON\s+BOARD\s+DATE|DATED|ISSUE\s+DATE)\b",
    re.I,
)
_SIGNATURE_CAP_RE = re.compile(
    r"\b(?:SIGNED\s+(?:FOR|BY|ON\s+BEHALF)|AS\s+AGENT|IN\s+WITNESS\s+WHEREOF|"
    r"NUMBER\s+OF\s+ORIGINAL|AUTHORIZED\s+SIGNATURE|BY\s+THE\s+CARRIER)\b",
    re.I,
)
_NON_NEG_TEXT_RE = re.compile(
    r"\b(?:SEA\s*WAYBILL|NON[- ]NEGOTIABLE|EXPRESS\s+RELEASE|TELEX\s+RELEASE|WAYBILL)\b",
    re.I,
)
_NEG_TEXT_RE = re.compile(
    r"\b(?:TO\s+(?:THE\s+)?ORDER\s+OF|ORIGINAL\s+BILL\s+OF\s+LADING|NEGOTIABLE)\b",
    re.I,
)
_MARKS_COL_RE = re.compile(r"MARKS\s*(?:&|AND)\s*NO|CONTAINER\s+NO", re.I)
_PKGS_COL_RE = re.compile(r"NO\.?\s*(?:&|AND)?\s*(?:KIND\s+OF\s+)?PKG|PACKAGES|QUANTITY", re.I)
_DESC_COL_RE = re.compile(r"DESCRIPTION\s+OF\s+(?:GOODS|PACKAGES|CARGO)|PARTICULARS", re.I)
_WEIGHT_COL_RE = re.compile(r"GROSS\s+WEIGHT|\bWEIGHT\b|\bKGS?\b|\bLBS?\b|\bMT\b", re.I)
_VOL_COL_RE = re.compile(r"MEASUREMENT|\bVOLUME\b|\bVOL\.?\b|\bCBM\b|\bM3\b", re.I)
_SEAL_COL_RE = re.compile(r"\bSEAL\s*(?:NO|NUM|NUMBER)S?\b", re.I)
_ISO_CTR_RE = re.compile(r"\b[A-Z]{4}\s?\d{7}\b")
_WEIGHT_VAL_RE = re.compile(r"\b\d[\d.,]*\s*(?:KGS?|MT|LBS?|TONS?)\b", re.I)
_VOL_VAL_RE = re.compile(r"\b\d[\d.,]*\s*(?:CBM|M3|CU\.?\s*M)\b", re.I)
_PKG_VAL_RE = re.compile(
    r"\b\d+\s*(?:CTNS?|CARTONS?|PKGS?|PACKAGES?|PALLETS?|PLTS?|BAGS?|DRUMS?|ROLLS?|CASES?|PCS)\b",
    re.I,
)


@dataclass(frozen=True)
class VisualFormStructure:
    """Ruled form lines, closed cells, and non-text visual ink regions from Page-0 raster."""

    horizontal_lines: tuple[tuple[float, float, float], ...]  # (y, x1, x2)
    vertical_lines: tuple[tuple[float, float, float], ...]  # (x, y1, y2)
    cells: tuple[tuple[float, float, float, float], ...]  # (x1, y1, x2, y2)
    form_style: FormStyle
    logo_rect: tuple[float, float, float, float] | None
    stamp_rect: tuple[float, float, float, float] | None
    table_rects: tuple[tuple[float, float, float, float], ...] = ()


@dataclass(frozen=True)
class PaddleXLayoutBox:
    """Normalized layout box imported from PaddleX `PP-DocLayout` JSON output."""

    label: str
    box: tuple[float, float, float, float]  # normalized (x1, y1, x2, y2)
    score: float


def _merge_1d_runs(
    binary_2d: np.ndarray,
    *,
    min_run_px: int,
    max_gap_px: int = 2,
    merge_coord_px: int = 4,
) -> list[tuple[float, float, float]]:
    """Find contiguous dark line runs along rows; returns normalized `(pos, start, end)`."""
    h, w = binary_2d.shape
    raw_segments: list[tuple[int, int, int]] = []
    # Bridge tiny 1-2px anti-aliasing gaps horizontally before finding runs.
    bridged = binary_2d.copy()
    if max_gap_px >= 1 and w > 2:
        bridged[:, 1:-1] |= binary_2d[:, :-2] & binary_2d[:, 2:]
    if max_gap_px >= 2 and w > 4:
        bridged[:, 2:-2] |= binary_2d[:, :-4] & binary_2d[:, 4:]

    # Fast row filter: only inspect rows with at least `min_run_px` dark pixels.
    row_sums = bridged.sum(axis=1)
    candidate_rows = np.flatnonzero(row_sums >= min_run_px)
    for row_idx in candidate_rows:
        row = bridged[row_idx]
        # Run start/end via diff on padded uint8 row.
        padded = np.empty(w + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = row.astype(np.int8)
        padded[-1] = 0
        diffs = np.diff(padded)
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        for s, e in zip(starts, ends, strict=True):
            if int(e - s) >= min_run_px:
                raw_segments.append((int(row_idx), int(s), int(e)))

    if not raw_segments:
        return []

    # Merge multi-pixel-thick rules at adjacent coordinates with overlapping spans.
    raw_segments.sort(key=lambda seg: (seg[0], seg[1]))
    merged: list[list[float]] = []
    for coord, s, e in raw_segments:
        placed = False
        for grp in reversed(merged):
            if coord - grp[3] > merge_coord_px:
                break
            ov = min(e, grp[2]) - max(s, grp[1])
            if ov >= 0.5 * min(e - s, grp[2] - grp[1]):
                grp[0] = (grp[0] * grp[4] + coord) / (grp[4] + 1.0)
                grp[1] = min(grp[1], float(s))
                grp[2] = max(grp[2], float(e))
                grp[3] = float(coord)
                grp[4] += 1.0
                placed = True
                break
        if not placed:
            merged.append([float(coord), float(s), float(e), float(coord), 1.0])

    return [(grp[0] / h, grp[1] / w, grp[2] / w) for grp in merged]


def _assemble_form_cells(
    h_lines: list[tuple[float, float, float]],
    v_lines: list[tuple[float, float, float]],
) -> list[tuple[float, float, float, float]]:
    """Construct elementary closed/semi-closed form cells from ruled horizontal & vertical lines."""
    if len(h_lines) < 2:
        return []

    # Include implicit page margins as fallback vertical borders when ruled horizontally.
    xs_all = sorted({round(vl[0], 3) for vl in v_lines})
    if not xs_all or xs_all[0] > 0.08:
        xs_all = [0.02, *xs_all]
    if xs_all[-1] < 0.92:
        xs_all.append(0.98)

    ys_sorted = sorted(h_lines, key=lambda seg: seg[0])
    cells: list[tuple[float, float, float, float]] = []
    seen: set[tuple[int, int, int, int]] = set()

    for i in range(len(ys_sorted)):
        y1, hx1_a, hx2_a = ys_sorted[i]
        for j in range(i + 1, min(len(ys_sorted), i + 12)):
            y2, hx1_b, hx2_b = ys_sorted[j]
            dy = y2 - y1
            if dy < 0.018:
                continue
            if dy > 0.42:
                break
            span_x1 = max(hx1_a, hx1_b)
            span_x2 = min(hx2_a, hx2_b)
            if span_x2 - span_x1 < 0.10:
                continue

            # Find vertical lines spanning at least 65% of [y1, y2] inside [span_x1, span_x2].
            active_xs = [span_x1, span_x2]
            for vx, vy1, vy2 in v_lines:
                if span_x1 + 0.03 <= vx <= span_x2 - 0.03:
                    ov = min(vy2, y2) - max(vy1, y1)
                    if ov >= 0.65 * dy:
                        active_xs.append(vx)
            active_xs = sorted(set(round(x, 4) for x in active_xs))

            for k in range(len(active_xs) - 1):
                cx1, cx2 = active_xs[k], active_xs[k + 1]
                if cx2 - cx1 < 0.06:
                    continue
                key = (int(cx1 * 200), int(y1 * 200), int(cx2 * 200), int(y2 * 200))
                if key not in seen:
                    seen.add(key)
                    cells.append((round(cx1, 4), round(y1, 4), round(cx2, 4), round(y2, 4)))

    # Keep only reasonably sized elementary cells (deduplicated, sorted top-left).
    cells.sort(key=lambda c: (c[1], c[0]))
    return cells[:160]


def _detect_non_text_ink_slot(
    dark: np.ndarray,
    ocr_regions: list[PaddleRegion] | None,
    page_w: float,
    page_h: float,
    *,
    h_lines: list[tuple[float, float, float]] = (),
    v_lines: list[tuple[float, float, float]] = (),
    y_min: float,
    y_max: float,
    min_w: float = 0.06,
    min_h: float = 0.025,
) -> tuple[float, float, float, float] | None:
    """Detect the strongest non-text graphic/logo/stamp ink cluster inside `[y_min, y_max]`."""
    h, w = dark.shape
    mask = dark.copy()
    # Erase detected thin ruled lines (+/- 3px) so logos/stamps touching borders stay isolated.
    for ly, lx1, lx2 in h_lines:
        ry = round(ly * h)
        mask[
            max(0, ry - 3) : min(h, ry + 4),
            max(0, int(lx1 * w)) : min(w, int(lx2 * w) + 1),
        ] = False
    for lx, ly1, ly2 in v_lines:
        rx = round(lx * w)
        mask[
            max(0, int(ly1 * h)) : min(h, int(ly2 * h) + 1),
            max(0, rx - 3) : min(w, rx + 4),
        ] = False

    # Mask out OCR text boxes slightly dilated so only logos/stamps/graphics remain.
    if ocr_regions:
        for reg in ocr_regions:
            rx1 = max(0, int((reg.box[0] / page_w - 0.004) * w))
            ry1 = max(0, int((reg.box[1] / page_h - 0.004) * h))
            rx2 = min(w, int((reg.box[2] / page_w + 0.004) * w))
            ry2 = min(h, int((reg.box[3] / page_h + 0.004) * h))
            mask[ry1:ry2, rx1:rx2] = False

    # Suppress thin 1-2px ruled borders by requiring 3x3 local density >= 4 dark pixels.
    ys0, ys1 = int(y_min * h), int(y_max * h)
    band = mask[ys0:ys1, :]
    if band.shape[0] < 8 or band.shape[1] < 16:
        return None

    # Coarse 16x40 grid density pooling inside the band for fast, noise-free blob detection.
    gh, gw = max(4, min(16, band.shape[0] // 4)), 40
    bh, bw = band.shape[0] // gh, band.shape[1] // gw
    cropped = band[: gh * bh, : gw * bw]
    density = cropped.reshape(gh, bh, gw, bw).mean(axis=(1, 3))
    hot = density >= 0.09
    if not np.any(hot):
        return None

    # Pick largest connected bounding box of hot coarse cells via simple BFS.
    visited = np.zeros_like(hot, dtype=bool)
    best_rect: tuple[float, float, float, float] | None = None
    best_score = 0.0
    for r in range(gh):
        for c in range(gw):
            if not hot[r, c] or visited[r, c]:
                continue
            stack = [(r, c)]
            visited[r, c] = True
            rmin = rmax = r
            cmin = cmax = c
            mass = 0.0
            while stack:
                cr, cc = stack.pop()
                mass += float(density[cr, cc])
                rmin, rmax = min(rmin, cr), max(rmax, cr)
                cmin, cmax = min(cmin, cc), max(cmax, cc)
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = cr + dr, cc + dc
                    if 0 <= nr < gh and 0 <= nc < gw and hot[nr, nc] and not visited[nr, nc]:
                        visited[nr, nc] = True
                        stack.append((nr, nc))
            nx1 = cmin / gw
            nx2 = (cmax + 1) / gw
            ny1 = y_min + (rmin / gh) * (y_max - y_min)
            ny2 = y_min + ((rmax + 1) / gh) * (y_max - y_min)
            if (
                (nx2 - nx1) >= min_w
                and (ny2 - ny1) >= min_h
                and (nx2 - nx1) <= 0.45
                and mass > best_score
            ):
                best_score = mass
                best_rect = (round(nx1, 4), round(ny1, 4), round(nx2, 4), round(ny2, 4))
    return best_rect


def detect_ruled_form_cells(
    raster_path: Path,
    *,
    ocr_regions: list[PaddleRegion] | None = None,
    page_w: float | None = None,
    page_h: float | None = None,
    target_width_px: int = 800,
) -> VisualFormStructure:
    """Detect ruled horizontal/vertical form lines, cells, logo, and stamp slots from a PNG."""
    if not raster_path.exists():
        raise FileNotFoundError(f"Page raster not found: {raster_path}")

    with Image.open(raster_path) as img:
        orig_w, orig_h = img.size
        scale = min(1.0, target_width_px / max(orig_w, 1))
        new_w = max(64, round(orig_w * scale))
        new_h = max(64, round(orig_h * scale))
        gray = img.convert("L").resize((new_w, new_h), Image.Resampling.BILINEAR)
        arr = np.asarray(gray, dtype=np.uint8)

    # Adaptive dark-ink threshold resilient to scanned light-gray paper backgrounds.
    bg_est = float(np.percentile(arr, 85))
    ink_thresh = min(210.0, max(120.0, bg_est - 38.0))
    dark = arr < ink_thresh

    h_lines = _merge_1d_runs(dark, min_run_px=int(0.18 * new_w), max_gap_px=2, merge_coord_px=4)
    v_lines = _merge_1d_runs(dark.T, min_run_px=int(0.065 * new_h), max_gap_px=2, merge_coord_px=4)
    cells = _assemble_form_cells(h_lines, v_lines)

    if len(h_lines) >= 6 and len(v_lines) >= 3:
        style: FormStyle = "ruled_grid"
    elif len(h_lines) >= 3:
        style = "semi_ruled"
    else:
        style = "open_text"

    pw = float(page_w or orig_w)
    ph = float(page_h or orig_h)
    logo_rect = _detect_non_text_ink_slot(
        dark,
        ocr_regions,
        pw,
        ph,
        h_lines=h_lines,
        v_lines=v_lines,
        y_min=0.005,
        y_max=0.16,
        min_w=0.05,
        min_h=0.022,
    )
    stamp_rect = _detect_non_text_ink_slot(
        dark,
        ocr_regions,
        pw,
        ph,
        h_lines=h_lines,
        v_lines=v_lines,
        y_min=0.70,
        y_max=0.985,
        min_w=0.07,
        min_h=0.030,
    )

    return VisualFormStructure(
        horizontal_lines=tuple(h_lines),
        vertical_lines=tuple(v_lines),
        cells=tuple(cells),
        form_style=style,
        logo_rect=logo_rect,
        stamp_rect=stamp_rect,
    )


def load_paddlex_layout_boxes(
    json_path: Path,
    *,
    page_w: float,
    page_h: float,
    min_score: float = 0.35,
) -> list[PaddleXLayoutBox]:
    """Load PaddleX `PP-DocLayout` JSON layout boxes (`table`, `seal`, `doc_title`, `image`)."""
    if not json_path.exists():
        raise FileNotFoundError(f"PaddleX layout JSON not found: {json_path}")
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    raw_boxes = payload.get("boxes", payload) if isinstance(payload, dict) else payload
    if not isinstance(raw_boxes, list):
        raise ValueError(f"Unexpected PaddleX JSON layout payload in {json_path}")

    out: list[PaddleXLayoutBox] = []
    for item in raw_boxes:
        if not isinstance(item, dict):
            continue
        score = float(item.get("score", 1.0))
        if score < min_score:
            continue
        coord = item.get("coordinate") or item.get("bbox")
        if not isinstance(coord, list) or len(coord) != 4:
            continue
        x1, y1, x2, y2 = (float(v) for v in coord)
        if x2 > 1.5 or y2 > 1.5:
            x1, y1, x2, y2 = x1 / page_w, y1 / page_h, x2 / page_w, y2 / page_h
        x1, y1 = max(0.0, min(1.0, x1)), max(0.0, min(1.0, y1))
        x2, y2 = max(0.0, min(1.0, x2)), max(0.0, min(1.0, y2))
        if x2 > x1 + 1e-3 and y2 > y1 + 1e-3:
            out.append(
                PaddleXLayoutBox(
                    label=str(item.get("label") or "").strip().lower(),
                    box=(round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
                    score=score,
                )
            )
    return out


def _unwrap_target(rec: dict[str, Any]) -> dict[str, Any]:
    target = rec.get("target") or {}
    if isinstance(target, dict) and "documentPatch" in target:
        return dict(target["documentPatch"])
    return dict(target) if isinstance(target, dict) else {}


def _party_needles(party: Any) -> list[str]:
    if not isinstance(party, dict):
        return []
    out: list[str] = []
    for key in ("name", "address", "taxId", "vatNumber"):
        val = party.get(key)
        if isinstance(val, str) and len(val.strip()) >= 4:
            for part in re.split(r"[\n,;]+", val):
                n = _norm_alnum(part)[:24]
                if len(n) >= 5:
                    out.append(n)
    return out


def _collect_zone_needles(target: dict[str, Any]) -> dict[str, list[str]]:
    needles: dict[str, list[str]] = defaultdict(list)
    bl = target.get("billOfLadingNumber")
    if isinstance(bl, str) and len(_norm_alnum(bl)) >= 4:
        needles["bl_number"].append(_norm_alnum(bl))

    parties = target.get("parties") or {}
    needles["shipper"].extend(_party_needles(parties.get("shipper")))
    needles["consignee"].extend(_party_needles(parties.get("consignee")))
    for np_item in parties.get("notifyParties") or []:
        needles["notify"].extend(_party_needles(np_item))
    needles["delivery_agent"].extend(_party_needles(parties.get("deliveryAgent")))

    transport = target.get("transport") or {}
    for tk in ("vesselName", "voyageNumber"):
        val = transport.get(tk)
        if isinstance(val, str) and len(_norm_alnum(val)) >= 3:
            needles["route_vessel"].append(_norm_alnum(val))

    route = target.get("route") or {}
    for rk in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery"):
        loc = route.get(rk)
        if isinstance(loc, dict) and isinstance(loc.get("name"), str):
            n = _norm_alnum(loc["name"])
            if len(n) >= 4:
                needles["route_vessel"].append(n)

    for ctr in target.get("containerInformation") or []:
        if isinstance(ctr, dict):
            eq = ctr.get("equipmentIdentifier")
            if isinstance(eq, str) and len(_norm_alnum(eq)) >= 6:
                needles["cargo_body"].append(_norm_alnum(eq))
            for seal in ctr.get("sealNumbers") or []:
                if isinstance(seal, str) and len(_norm_alnum(seal)) >= 4:
                    needles["cargo_body"].append(_norm_alnum(seal))

    for g in target.get("goodsItemDetails") or []:
        if isinstance(g, dict) and isinstance(g.get("description"), str):
            n = _norm_alnum(g["description"])[:24]
            if len(n) >= 5:
                needles["cargo_body"].append(n)

    issue = target.get("issueDetails") or {}
    if isinstance(issue, dict):
        for ik in ("placeOfIssue", "dateOfIssue"):
            val = issue.get(ik)
            if isinstance(val, str) and len(_norm_alnum(val)) >= 4:
                needles["footer_issue"].append(_norm_alnum(val))
    for dk in ("placeOfIssue", "dateOfIssue", "shippedOnBoardDate"):
        val = target.get(dk)
        if isinstance(val, str) and len(_norm_alnum(val)) >= 4:
            needles["footer_issue"].append(_norm_alnum(val))

    return dict(needles)


def _norm_box(reg: PaddleRegion, pw: float, ph: float) -> tuple[float, float, float, float]:
    return (
        max(0.0, min(1.0, float(reg.box[0]) / pw)),
        max(0.0, min(1.0, float(reg.box[1]) / ph)),
        max(0.0, min(1.0, float(reg.box[2]) / pw)),
        max(0.0, min(1.0, float(reg.box[3]) / ph)),
    )


def _match_any_needle(norm_txt: str, needles: list[str]) -> bool:
    if len(norm_txt) < 3:
        return False
    for n in needles:
        if len(n) >= 5 and (n in norm_txt or (len(norm_txt) >= 6 and norm_txt in n)):
            return True
        if 3 <= len(n) < 5 and n == norm_txt:
            return True
    return False


def _estimate_gutter_x(
    upper_boxes: list[tuple[tuple[float, float, float, float], str]],
) -> float:
    """Locate the upper-half vertical gutter separating left party column and right B/L column."""
    if len(upper_boxes) < 6:
        return 0.50
    best_x = 0.50
    best_score = -1.0
    for gx in np.linspace(0.40, 0.60, 21):
        g = float(gx)
        left_n = sum(1 for b, _ in upper_boxes if b[2] <= g + 0.015)
        right_n = sum(1 for b, _ in upper_boxes if b[0] >= g - 0.015)
        crossing = sum(1 for b, _ in upper_boxes if b[0] < g - 0.015 and b[2] > g + 0.015)
        if left_n >= 3 and right_n >= 2:
            score = min(left_n, right_n) - 2.5 * crossing - 4.0 * abs(g - 0.50)
            if score > best_score:
                best_score = score
                best_x = g
    return round(best_x, 4)


def _assign_page0_zones(
    page0: PaddlePage,
    target: dict[str, Any],
    *,
    seam_y: float,
) -> tuple[dict[str, list[tuple[tuple[float, float, float, float], str]]], float, float]:
    """Assign Page-0 OCR regions into the 10 semantic macro zones."""
    pw, ph = float(page0.width), float(page0.height)
    needles = _collect_zone_needles(target)
    all_items = [(_norm_box(r, pw, ph), str(r.text or "").strip()) for r in page0.regions]
    all_items = [(b, t) for b, t in all_items if t]

    upper_items = [(b, t) for b, t in all_items if 0.5 * (b[1] + b[3]) < seam_y]
    gutter_x = _estimate_gutter_x(upper_items)

    # Estimate footer_y from footer captions or bottom issue needles.
    footer_ys: list[float] = []
    for b, t in all_items:
        cy = 0.5 * (b[1] + b[3])
        if cy >= max(seam_y + 0.12, 0.64):
            nt = _norm_alnum(t)
            if _FOOTER_CAP_RE.search(t) or _match_any_needle(nt, needles.get("footer_issue", [])):
                footer_ys.append(b[1])
    footer_y = max(seam_y + 0.14, min(footer_ys)) if footer_ys else max(seam_y + 0.25, 0.82)
    footer_y = float(max(0.66, min(0.95, footer_y)))

    # Locate key vertical caption anchors in upper half to group address continuation lines.
    anchors: dict[str, list[tuple[float, float]]] = defaultdict(list)
    assigned: dict[str, list[tuple[tuple[float, float, float, float], str]]] = {
        z: [] for z in MACRO_ZONE_NAMES
    }
    unassigned_upper: list[tuple[tuple[float, float, float, float], str]] = []

    for b, t in all_items:
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        nt = _norm_alnum(t)

        # Lower half: cargo header, cargo body, footer_issue
        if cy >= seam_y - 0.008:
            if cy >= footer_y - 0.006:
                assigned["footer_issue"].append((b, t))
            elif cy <= seam_y + 0.055 and (
                _CARGO_BANNER_RE.search(t) or _CARGO_COL_HEADER_RE.match(t.strip())
            ):
                assigned["cargo_header"].append((b, t))
            else:
                assigned["cargo_body"].append((b, t))
            continue

        # Upper half direct needle & caption assignment
        if cy < 0.085 and _TITLE_RE.search(t):
            assigned["header_banner"].append((b, t))
            anchors["header_banner"].append((cx, cy))
        elif _match_any_needle(nt, needles.get("bl_number", [])) or _BL_CAP_RE.search(t):
            assigned["bl_number"].append((b, t))
            anchors["bl_number"].append((cx, cy))
        elif _match_any_needle(nt, needles.get("route_vessel", [])) or _ROUTE_CAP_RE.search(t):
            assigned["route_vessel"].append((b, t))
            anchors["route_vessel"].append((cx, cy))
        elif _match_any_needle(nt, needles.get("shipper", [])) or _SHIPPER_CAP_RE.search(t):
            assigned["shipper"].append((b, t))
            anchors["shipper"].append((cx, cy))
        elif _match_any_needle(nt, needles.get("consignee", [])) or _CONSIGNEE_CAP_RE.search(t):
            assigned["consignee"].append((b, t))
            anchors["consignee"].append((cx, cy))
        elif _match_any_needle(nt, needles.get("notify", [])) or _NOTIFY_CAP_RE.search(t):
            assigned["notify"].append((b, t))
            anchors["notify"].append((cx, cy))
        elif _match_any_needle(nt, needles.get("delivery_agent", [])) or _DELIVERY_CAP_RE.search(t):
            assigned["delivery_agent"].append((b, t))
            anchors["delivery_agent"].append((cx, cy))
        else:
            unassigned_upper.append((b, t))

    # Compute reliable route_min_y strictly from lower-upper vessel/port rows (never high right-col
    # 'Place of Receipt' boilerplate that sits beside Shipper/Consignee!).
    route_band_ys = [
        b[1]
        for b, t in assigned["route_vessel"]
        if 0.5 * (b[1] + b[3]) >= 0.24
        and (0.5 * (b[0] + b[2]) < gutter_x or _ROUTE_BAND_Y_RE.search(t))
    ]
    route_min_y = max(0.25, min(route_band_ys)) if route_band_ys else max(0.28, seam_y - 0.08)

    # Monotonic left-column party caption boundaries keep every address continuation atomic.
    left_band_starts: list[tuple[float, str]] = []
    for zname, cap_re in (
        ("shipper", _SHIPPER_CAP_RE),
        ("consignee", _CONSIGNEE_CAP_RE),
        ("notify", _NOTIFY_CAP_RE),
    ):
        ys_cap = [
            b[1]
            for b, t in assigned[zname]
            if 0.5 * (b[0] + b[2]) < gutter_x and b[1] < route_min_y and cap_re.search(t)
        ]
        if not ys_cap:
            ys_cap = [
                b[1]
                for b, _ in assigned[zname]
                if 0.5 * (b[0] + b[2]) < gutter_x and b[1] < route_min_y
            ]
        if ys_cap:
            left_band_starts.append((min(ys_cap), zname))
    left_band_starts.sort(key=lambda pair: pair[0])

    # Assign remaining upper-half address/boilerplate lines cleanly by band or nearest same-side!
    for b, t in unassigned_upper:
        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        if cy >= route_min_y - 0.008:
            assigned["route_vessel"].append((b, t))
            continue
        if cy < 0.065 and not assigned["shipper"]:
            assigned["header_banner"].append((b, t))
            continue

        if cx < gutter_x and left_band_starts:
            chosen_left = left_band_starts[0][1]
            for band_y, band_zone in left_band_starts:
                if cy >= band_y - 0.006:
                    chosen_left = band_zone
            assigned[chosen_left].append((b, t))
            continue

        # Right column: prefer nearest right-side anchor.
        best_z: str | None = None
        best_d = 1e9
        for z in ("bl_number", "delivery_agent", "notify", "header_banner"):
            for ax, ay in anchors.get(z, ()):
                d = abs(cy - ay) * 2.2 + abs(cx - ax) * 0.6
                if d < best_d:
                    best_d = d
                    best_z = z
        if best_z is not None and best_d < 0.35:
            assigned[best_z].append((b, t))
        elif cx >= gutter_x:
            assigned["bl_number"].append((b, t))
        else:
            assigned["shipper"].append((b, t))

    return assigned, gutter_x, footer_y


def _snap_to_visual_cell(
    raw_rect: tuple[float, float, float, float],
    items: list[tuple[tuple[float, float, float, float], str]],
    cells: tuple[tuple[float, float, float, float], ...],
    *,
    compact_fine_slot: bool = False,
) -> tuple[tuple[float, float, float, float], bool]:
    """Snap a zone's tight OCR hull to its enclosing ruled form cell when tightly matched."""
    if not cells or not items:
        return raw_rect, False
    rx1, ry1, rx2, ry2 = raw_rect
    raw_area = max((rx2 - rx1) * (ry2 - ry1), 1e-5)

    # Single-field fine slots (e.g., port_of_loading, pre_carriage, freight_terms) often hold a
    # short 1-3 line value inside a wider ruled box (4-7x text area). Allow snapping ONLY to
    # compact elementary cells (area <= 0.048) enclosing >= 80% of centroids so large multi-field
    # boxes are never selected.
    allow_compact = compact_fine_slot and len(items) <= 4
    max_area_ratio = 7.5 if allow_compact else 3.8
    min_iou = 0.16 if allow_compact else 0.35
    min_enclose_frac = 0.80 if allow_compact else 0.75

    best_cell: tuple[float, float, float, float] | None = None
    best_iou = 0.0
    for cell in cells:
        cx1, cy1, cx2, cy2 = cell
        # Require cell to enclose at least 75%-80% of the zone's OCR centroids.
        inside = sum(
            1
            for b, _ in items
            if cx1 - 0.01 <= 0.5 * (b[0] + b[2]) <= cx2 + 0.01
            and cy1 - 0.01 <= 0.5 * (b[1] + b[3]) <= cy2 + 0.01
        )
        if inside / len(items) < min_enclose_frac:
            continue
        cell_area = max((cx2 - cx1) * (cy2 - cy1), 1e-5)
        compact_ok = (
            allow_compact and cell_area <= 0.048 and cell_area <= raw_area * max_area_ratio
        )
        if cell_area > raw_area * 3.8 and not compact_ok:
            continue
        ix1, iy1 = max(rx1, cx1), max(ry1, cy1)
        ix2, iy2 = min(rx2, cx2), min(ry2, cy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        iou = inter / max(raw_area + cell_area - inter, 1e-6)
        req_iou = min_iou if (allow_compact and cell_area <= 0.048) else 0.35
        if iou > best_iou and iou >= req_iou:
            best_iou = iou
            best_cell = cell

    if best_cell is not None:
        return best_cell, True
    return raw_rect, False


def _zone_box_from_items(
    items: list[tuple[tuple[float, float, float, float], str]],
    visual_cells: tuple[tuple[float, float, float, float], ...],
    *,
    compact_fine_slot: bool = False,
) -> MacroZoneBox:
    if not items:
        return MacroZoneBox(present=False)

    x1 = min(b[0] for b, _ in items)
    y1 = min(b[1] for b, _ in items)
    x2 = max(b[2] for b, _ in items)
    y2 = max(b[3] for b, _ in items)
    if x2 - x1 < 0.01:
        x2 = min(0.99, x1 + 0.04)
    if y2 - y1 < 0.008:
        y2 = min(0.99, y1 + 0.018)

    snapped_rect, was_snapped = _snap_to_visual_cell(
        (x1, y1, x2, y2), items, visual_cells, compact_fine_slot=compact_fine_slot
    )
    sx1, sy1, sx2, sy2 = snapped_rect

    hs = [max(0.005, b[3] - b[1]) for b, _ in items]
    med_h = float(np.median(hs))
    med_h = float(max(0.005, min(0.045, med_h)))

    # Estimate vertical line pitch from sorted distinct line centers.
    ys_mid = sorted(0.5 * (b[1] + b[3]) for b, _ in items)
    distinct_ys: list[float] = []
    for y in ys_mid:
        if not distinct_ys or (y - distinct_ys[-1]) >= 0.45 * med_h:
            distinct_ys.append(y)
    if len(distinct_ys) >= 2:
        diffs = [distinct_ys[i + 1] - distinct_ys[i] for i in range(len(distinct_ys) - 1)]
        med_pitch = float(np.median(diffs))
    else:
        med_pitch = med_h * 1.35
    med_pitch = float(max(med_h * 1.05, min(0.065, med_pitch)))

    # Alignment heuristic comparing left-edge vs center vs right-edge dispersion.
    if len(items) >= 3:
        x1s = [b[0] for b, _ in items]
        x2s = [b[2] for b, _ in items]
        cxs = [0.5 * (b[0] + b[2]) for b, _ in items]
        s_left = float(np.std(x1s))
        s_right = float(np.std(x2s))
        s_center = float(np.std(cxs))
        if s_center + 0.008 < min(s_left, s_right):
            align: AlignMode = "center"
        elif s_right + 0.010 < s_left:
            align = "right"
        else:
            align = "left"
    else:
        align = "left"

    return MacroZoneBox(
        present=True,
        x1=round(max(0.0, min(0.98, sx1)), 5),
        y1=round(max(0.0, min(0.98, sy1)), 5),
        x2=round(max(sx1 + 0.01, min(1.0, sx2)), 5),
        y2=round(max(sy1 + 0.008, min(1.0, sy2)), 5),
        font_height_norm=round(med_h, 5),
        line_pitch_norm=round(med_pitch, 5),
        align=align,
        n_lines_est=min(200, len(distinct_ys)),
        visual_cell_snapped=was_snapped,
    )


def _extract_cargo_columns(
    cargo_header_items: list[tuple[tuple[float, float, float, float], str]],
    cargo_body_items: list[tuple[tuple[float, float, float, float], str]],
    visual_form: VisualFormStructure | None,
) -> CargoColumnSubGrid:
    """Infer the 5-column Page-0 cargo table sub-grid from headers, values, and ruled lines."""
    all_cargo = cargo_header_items + cargo_body_items
    marks_xs: list[float] = []
    pkgs_xs: list[float] = []
    desc_xs: list[float] = []
    weight_xs: list[float] = []
    vol_xs: list[float] = []
    has_seal_col = False

    for b, t in cargo_header_items:
        cx = 0.5 * (b[0] + b[2])
        if _SEAL_COL_RE.search(t):
            has_seal_col = True
        if _MARKS_COL_RE.search(t) and cx < 0.35:
            marks_xs.append(b[0])
        elif _PKGS_COL_RE.search(t) and 0.12 <= cx <= 0.45:
            pkgs_xs.append(b[0])
        elif _DESC_COL_RE.search(t) and 0.25 <= cx <= 0.72:
            desc_xs.append(b[0])
        elif _WEIGHT_COL_RE.search(t) and cx >= 0.58:
            weight_xs.append(b[0])
        elif _VOL_COL_RE.search(t) and cx >= 0.72:
            vol_xs.append(b[0])

    for b, t in cargo_body_items:
        if _ISO_CTR_RE.search(t) and b[0] < 0.35:
            marks_xs.append(b[0])
        if _PKG_VAL_RE.search(t) and 0.14 <= b[0] <= 0.44:
            pkgs_xs.append(b[0])
        if _WEIGHT_VAL_RE.search(t) and b[0] >= 0.58:
            weight_xs.append(b[0])
        if _VOL_VAL_RE.search(t) and b[0] >= 0.72:
            vol_xs.append(b[0])

    x_left = min((b[0] for b, _ in all_cargo), default=0.03)
    x_right = max((b[2] for b, _ in all_cargo), default=0.97)
    x_left = float(max(0.015, min(0.12, x_left)))
    x_right = float(max(0.86, min(0.985, x_right)))

    m_x1 = x_left
    p_x1 = float(np.median(pkgs_xs)) if pkgs_xs else 0.22
    d_x1 = float(np.median(desc_xs)) if desc_xs else max(p_x1 + 0.11, 0.35)
    w_x1 = float(np.median(weight_xs)) if weight_xs else 0.72
    v_x1 = float(np.median(vol_xs)) if vol_xs else max(w_x1 + 0.12, 0.86)

    # Enforce strict monotonic order with guaranteed minimum widths inside [m_x1, x_right].
    p_x1 = min(max(p_x1, m_x1 + 0.10), x_right - 0.39, 0.36)
    d_x1 = min(max(d_x1, p_x1 + 0.08), x_right - 0.31, 0.50)
    w_x1 = min(max(w_x1, d_x1 + 0.18), x_right - 0.13, 0.82)
    v_x1 = min(max(v_x1, w_x1 + 0.07), x_right - 0.06)

    has_h = bool(visual_form and len(visual_form.horizontal_lines) >= 3)
    has_v = bool(visual_form and len(visual_form.vertical_lines) >= 2)

    return CargoColumnSubGrid(
        marks_x1=round(m_x1, 4),
        marks_x2=round(p_x1, 4),
        pkgs_x1=round(p_x1, 4),
        pkgs_x2=round(d_x1, 4),
        desc_x1=round(d_x1, 4),
        desc_x2=round(w_x1, 4),
        weight_x1=round(w_x1, 4),
        weight_x2=round(v_x1, 4),
        volume_x1=round(v_x1, 4),
        volume_x2=round(x_right, 4),
        has_dedicated_seal_col=has_seal_col,
        has_horizontal_rules=has_h,
        has_vertical_rules=has_v,
    )


def _collect_fine_slot_needles(target: dict[str, Any]) -> dict[str, list[str]]:
    """Extract normalized ground-truth text needles for each individual fine-grained field slot."""
    needles: dict[str, list[str]] = defaultdict(list)

    bl = target.get("billOfLadingNumber")
    if isinstance(bl, str) and len(_norm_alnum(bl)) >= 4:
        needles["bl_number"].append(_norm_alnum(bl))

    parties = target.get("parties") or {}
    needles["delivery_agent"].extend(_party_needles(parties.get("deliveryAgent")))
    needles["forwarding_agent"].extend(_party_needles(parties.get("forwardingAgent")))

    transport = target.get("transport") or {}
    for tk in ("vesselName", "voyageNumber"):
        val = transport.get(tk)
        if isinstance(val, str) and len(_norm_alnum(val)) >= 3:
            needles["vessel_voyage"].append(_norm_alnum(val))

    route = target.get("route") or {}
    route_key_map = (
        ("placeOfReceipt", "place_of_receipt"),
        ("portOfLoading", "port_of_loading"),
        ("portOfDischarge", "port_of_discharge"),
        ("placeOfDelivery", "place_of_delivery"),
    )
    for rk, slot in route_key_map:
        loc = route.get(rk)
        if isinstance(loc, dict) and isinstance(loc.get("name"), str):
            n = _norm_alnum(loc["name"])
            if len(n) >= 4:
                needles[slot].append(n)

    freight = target.get("freight") or {}
    if isinstance(freight, dict):
        fp = freight.get("paymentPlace")
        if isinstance(fp, dict) and isinstance(fp.get("name"), str):
            n = _norm_alnum(fp["name"])
            if len(n) >= 4:
                needles["freight_terms"].append(n)

    issue = target.get("issueDetails") or {}
    if isinstance(issue, dict):
        poi = issue.get("placeOfIssue")
        if isinstance(poi, str) and len(_norm_alnum(poi)) >= 4:
            needles["place_of_issue"].append(_norm_alnum(poi))
        doi = issue.get("dateOfIssue")
        if isinstance(doi, str) and len(_norm_alnum(doi)) >= 4:
            needles["issue_sob_date"].append(_norm_alnum(doi))

    poi_top = target.get("placeOfIssue")
    if isinstance(poi_top, dict) and isinstance(poi_top.get("name"), str):
        n = _norm_alnum(poi_top["name"])
        if len(n) >= 4:
            needles["place_of_issue"].append(n)
    elif isinstance(poi_top, str) and len(_norm_alnum(poi_top)) >= 4:
        needles["place_of_issue"].append(_norm_alnum(poi_top))

    for dk in ("issueDate", "dateOfIssue", "shippedOnBoardDate"):
        val = target.get(dk)
        if isinstance(val, str) and len(_norm_alnum(val)) >= 4:
            needles["issue_sob_date"].append(_norm_alnum(val))

    return dict(needles)


def _find_enclosing_small_cell(
    box: tuple[float, float, float, float],
    visual_cells: tuple[tuple[float, float, float, float], ...],
    *,
    max_cell_area: float = 0.085,
) -> int | None:
    """Return index of the smallest ruled form cell enclosing `box`'s centroid, if compact."""
    if not visual_cells:
        return None
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    best_idx: int | None = None
    best_area = max_cell_area
    for idx, cell in enumerate(visual_cells):
        cx1, cy1, cx2, cy2 = cell
        if cx1 - 0.006 <= cx <= cx2 + 0.006 and cy1 - 0.006 <= cy <= cy2 + 0.006:
            area = (cx2 - cx1) * (cy2 - cy1)
            if 0.0005 <= area < best_area:
                best_area = area
                best_idx = idx
    return best_idx


def _prune_slot_outliers(
    items: list[tuple[tuple[float, float, float, float], str]],
    *,
    anchor_re: re.Pattern[str] | None = None,
    max_dx: float = 0.24,
    max_dy: float = 0.12,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Keep spatially coherent OCR cluster anchored on caption matches to prevent stray cross-page
    needle hits from inflating a single slot's hull across the full page width."""
    if len(items) <= 1:
        return items
    seeds = [it for it in items if anchor_re is not None and anchor_re.search(it[1])]
    if seeds:
        best_seed = max(
            seeds,
            key=lambda s: (
                sum(
                    1
                    for b, _ in items
                    if abs(0.5 * (b[0] + b[2]) - 0.5 * (s[0][0] + s[0][2])) <= max_dx
                    and -0.025 <= (0.5 * (b[1] + b[3]) - 0.5 * (s[0][1] + s[0][3])) <= max_dy
                ),
                -s[0][1],
            ),
        )
        sx = 0.5 * (best_seed[0][0] + best_seed[0][2])
        sy = 0.5 * (best_seed[0][1] + best_seed[0][3])
        kept = [
            it
            for it in items
            if abs(0.5 * (it[0][0] + it[0][2]) - sx) <= max_dx
            and -0.025 <= (0.5 * (it[0][1] + it[0][3]) - sy) <= max_dy
        ]
        return kept or [best_seed]

    cxs = np.array([0.5 * (b[0] + b[2]) for b, _ in items], dtype=np.float64)
    cys = np.array([0.5 * (b[1] + b[3]) for b, _ in items], dtype=np.float64)
    mx, my = float(np.median(cxs)), float(np.median(cys))
    kept = [
        it
        for it in items
        if abs(0.5 * (it[0][0] + it[0][2]) - mx) <= max_dx
        and abs(0.5 * (it[0][1] + it[0][3]) - my) <= max_dy
    ]
    return kept or items


def _partition_band_to_fine_slots(
    items: list[tuple[tuple[float, float, float, float], str]],
    slot_specs: Sequence[tuple[str, re.Pattern[str]]],
    fine_needles: dict[str, list[str]],
    visual_cells: tuple[tuple[float, float, float, float], ...],
    *,
    default_slot: str | None,
    max_attach_dist: float = 0.18,
) -> dict[str, list[tuple[tuple[float, float, float, float], str]]]:
    """Partition OCR items inside a coarse band across fine slots via captions, needles & cells."""
    slot_names = [s for s, _ in slot_specs]
    out: dict[str, list[tuple[tuple[float, float, float, float], str]]] = {
        s: [] for s in slot_names
    }
    if not items:
        return out

    anchors: dict[str, list[tuple[float, float]]] = defaultdict(list)
    cell_owner: dict[int, str] = {}
    unassigned: list[tuple[tuple[float, float, float, float], str]] = []

    # Pass 1: direct caption regex or ground-truth needle assignment (recording ruled-cell owners).
    for b, t in items:
        nt = _norm_alnum(t)
        matched_slot: str | None = None
        for sname, cap_re in slot_specs:
            if cap_re.search(t):
                matched_slot = sname
                break
        if matched_slot is None:
            for sname, _ in slot_specs:
                if _match_any_needle(nt, fine_needles.get(sname, [])):
                    matched_slot = sname
                    break
        if matched_slot is not None:
            out[matched_slot].append((b, t))
            anchors[matched_slot].append((0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])))
            cid = _find_enclosing_small_cell(b, visual_cells)
            if cid is not None and cid not in cell_owner:
                cell_owner[cid] = matched_slot
        else:
            unassigned.append((b, t))

    # Pass 2: attach unassigned value lines to their shared ruled cell or nearest caption anchor.
    for b, t in unassigned:
        cid = _find_enclosing_small_cell(b, visual_cells)
        if cid is not None and cid in cell_owner:
            out[cell_owner[cid]].append((b, t))
            continue

        cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
        best_slot: str | None = None
        best_dist = 1e9
        for sname, pts in anchors.items():
            for ax, ay in pts:
                # Strongly prefer values directly below a caption (dy >= 0) or inline to the right.
                dy = cy - ay
                dx = cx - ax
                if -0.008 <= dy <= 0.055 and abs(dx) <= 0.22:
                    d = max(0.0, dy) * 2.0 + abs(dx) * 0.7
                elif abs(dy) <= 0.014 and 0.0 <= dx <= 0.26:
                    d = abs(dy) * 2.5 + dx * 0.6
                else:
                    d = abs(dy) * 3.0 + abs(dx) * 1.4 + 0.15
                if d < best_dist:
                    best_dist = d
                    best_slot = sname
        if best_slot is not None and best_dist <= max_attach_dist:
            out[best_slot].append((b, t))
        elif default_slot is not None and not out[default_slot]:
            out[default_slot].append((b, t))

    return out


def _assign_fine_slots(
    assigned_coarse: dict[str, list[tuple[tuple[float, float, float, float], str]]],
    target: dict[str, Any],
    visual_cells: tuple[tuple[float, float, float, float], ...],
) -> dict[str, list[tuple[tuple[float, float, float, float], str]]]:
    """Split coarse Page-0 zone items into all 21 clean, outlier-pruned fine-grained slots."""
    fine_needles = _collect_fine_slot_needles(target)
    fine_items: dict[str, list[tuple[tuple[float, float, float, float], str]]] = {
        s: [] for s in FINE_SLOT_NAMES
    }

    # Clean cargo_header vs cargo_body separation so cargo_body never starts above cargo_header.
    ch_items = list(assigned_coarse["cargo_header"])
    cb_items = list(assigned_coarse["cargo_body"])
    if ch_items and cb_items:
        ch_y2 = max(b[3] for b, _ in ch_items)
        cb_below = [(b, t) for b, t in cb_items if 0.5 * (b[1] + b[3]) >= ch_y2 - 0.004]
        if cb_below:
            cb_items = cb_below

    fine_items["header_banner"] = _prune_slot_outliers(
        assigned_coarse["header_banner"], max_dx=0.35, max_dy=0.075
    )
    fine_items["shipper"] = _prune_slot_outliers(
        assigned_coarse["shipper"], anchor_re=_SHIPPER_CAP_RE, max_dx=0.26, max_dy=0.14
    )
    fine_items["consignee"] = _prune_slot_outliers(
        assigned_coarse["consignee"], anchor_re=_CONSIGNEE_CAP_RE, max_dx=0.26, max_dy=0.14
    )
    fine_items["notify"] = _prune_slot_outliers(
        assigned_coarse["notify"], anchor_re=_NOTIFY_CAP_RE, max_dx=0.26, max_dy=0.13
    )
    fine_items["cargo_header"] = ch_items
    fine_items["cargo_body"] = cb_items

    # Split `bl_number` into pure `bl_number` vs `booking_export_ref`.
    bl_split = _partition_band_to_fine_slots(
        assigned_coarse["bl_number"],
        [
            ("booking_export_ref", _BOOKING_REF_CAP_RE),
            ("bl_number", _BL_PURE_CAP_RE),
        ],
        fine_needles,
        visual_cells,
        default_slot="bl_number",
        max_attach_dist=0.18,
    )
    fine_items["bl_number"] = _prune_slot_outliers(
        bl_split["bl_number"], anchor_re=_BL_PURE_CAP_RE, max_dx=0.25, max_dy=0.09
    )
    fine_items["booking_export_ref"] = _prune_slot_outliers(
        bl_split["booking_export_ref"], anchor_re=_BOOKING_REF_CAP_RE, max_dx=0.25, max_dy=0.08
    )

    # Split `delivery_agent` into `delivery_agent` vs `forwarding_agent`.
    da_split = _partition_band_to_fine_slots(
        assigned_coarse["delivery_agent"],
        [
            ("forwarding_agent", _FORWARDING_AGENT_CAP_RE),
            ("delivery_agent", _DELIVERY_CAP_RE),
        ],
        fine_needles,
        visual_cells,
        default_slot="delivery_agent",
        max_attach_dist=0.20,
    )
    fine_items["forwarding_agent"] = _prune_slot_outliers(
        da_split["forwarding_agent"], anchor_re=_FORWARDING_AGENT_CAP_RE, max_dx=0.26, max_dy=0.12
    )
    fine_items["delivery_agent"] = _prune_slot_outliers(
        da_split["delivery_agent"], anchor_re=_DELIVERY_CAP_RE, max_dx=0.26, max_dy=0.14
    )

    # Split `route_vessel` across all 6 route/vessel field cells (no fallback dumping into vessel).
    route_specs = [
        ("pre_carriage", _PRE_CARRIAGE_CAP_RE),
        ("place_of_receipt", _POR_CAP_RE),
        ("vessel_voyage", _VESSEL_VOY_CAP_RE),
        ("port_of_loading", _POL_CAP_RE),
        ("port_of_discharge", _POD_CAP_RE),
        ("place_of_delivery", _PFD_CAP_RE),
    ]
    assert tuple(s for s, _ in route_specs) == FINE_ROUTE_SLOTS
    route_split = _partition_band_to_fine_slots(
        assigned_coarse["route_vessel"],
        route_specs,
        fine_needles,
        visual_cells,
        default_slot=None,
        max_attach_dist=0.15,
    )
    for sname, cre in route_specs:
        fine_items[sname] = _prune_slot_outliers(
            route_split[sname], anchor_re=cre, max_dx=0.22, max_dy=0.065
        )

    # Split `footer_issue` across all 5 footer cells WITHOUT dumping unmatched left-side boilerplate
    # into `signature_stamp` (root cause of 59% raw footer overlap in v4 blueprints).
    footer_specs = [
        ("freight_terms", _FREIGHT_TERMS_CAP_RE),
        ("declared_totals", _TOTALS_CAP_RE),
        ("place_of_issue", _PLACE_ISSUE_CAP_RE),
        ("issue_sob_date", _ISSUE_SOB_DATE_CAP_RE),
        ("signature_stamp", _SIGNATURE_CAP_RE),
    ]
    assert tuple(s for s, _ in footer_specs) == FINE_FOOTER_SLOTS
    footer_split = _partition_band_to_fine_slots(
        assigned_coarse["footer_issue"],
        footer_specs,
        fine_needles,
        visual_cells,
        default_slot=None,
        max_attach_dist=0.16,
    )
    if not footer_split["signature_stamp"] and assigned_coarse["footer_issue"]:
        sig_cands = [
            it for it in assigned_coarse["footer_issue"] if it[0][1] >= 0.84 and it[0][0] >= 0.40
        ]
        if not sig_cands:
            sig_cands = sorted(assigned_coarse["footer_issue"], key=lambda it: -it[0][3])[:4]
        footer_split["signature_stamp"] = sig_cands
    for sname, cre in footer_specs:
        dx = 0.28 if sname in ("freight_terms", "signature_stamp") else 0.22
        dy = 0.13 if sname in ("freight_terms", "signature_stamp") else 0.08
        fine_items[sname] = _prune_slot_outliers(
            footer_split[sname], anchor_re=cre, max_dx=dx, max_dy=dy
        )

    return fine_items


def _infer_condition(
    rec: dict[str, Any],
    target: dict[str, Any],
    visual_form: VisualFormStructure | None,
) -> LayoutCondition:
    pages = rec.get("pages") or []
    full_text = " ".join(str(r.get("text") or "") for p in pages for r in (p.get("regions") or []))
    vessel = str((target.get("transport") or {}).get("vesselName") or "")
    brands = _detect_brands(full_text, exclude_vessel=vessel)
    if any(b in _MAJOR_LINERS for b in brands):
        tier: CarrierTier = "major_liner"
    elif any(b in _REGIONAL_LINERS for b in brands):
        tier = "regional_liner"
    else:
        tier = "forwarder_hbl"

    n_pages = len(pages)
    if n_pages <= 1:
        page_bucket: PageBucket = "1_page"
    elif n_pages == 2:
        page_bucket = "2_page"
    else:
        page_bucket = "3plus_page"

    if isinstance(target.get("containerInformation"), list):
        n_ctrs = len(target["containerInformation"])
    elif isinstance(target.get("containerCount"), int) and not isinstance(
        target.get("containerCount"), bool
    ):
        n_ctrs = max(0, int(target["containerCount"]))
    else:
        # Unlabeled or partial targets without container list: count distinct ISO 6346 codes.
        n_ctrs = len({re.sub(r"\s+", "", m.upper()) for m in _ISO_CTR_RE.findall(full_text)})

    if n_ctrs == 0:
        ctr_bucket: ContainerBucket = "0_ctr"
    elif n_ctrs == 1:
        ctr_bucket = "1_ctr"
    elif n_ctrs <= 4:
        ctr_bucket = "2_4_ctr"
    else:
        ctr_bucket = "5plus_ctr"

    neg_raw = str(target.get("negotiability") or "").lower()
    if neg_raw == "negotiable":
        neg: NegotiabilityMode = "negotiable"
    elif neg_raw in ("non_negotiable", "non-negotiable", "waybill") or _NON_NEG_TEXT_RE.search(
        full_text
    ):
        neg = "non_negotiable"
    elif _NEG_TEXT_RE.search(full_text):
        neg = "negotiable"
    else:
        neg = "unknown"

    if _EGYPT_CORRIDOR_RE.search(full_text):
        corridor: CorridorMode = "egypt_acid"
    elif _UAE_CORRIDOR_RE.search(full_text):
        corridor = "uae"
    else:
        corridor = "other"

    form_style: FormStyle = visual_form.form_style if visual_form is not None else "semi_ruled"

    return LayoutCondition(
        carrier_tier=tier,
        page_bucket=page_bucket,
        container_bucket=ctr_bucket,
        negotiability=neg,
        corridor=corridor,
        form_style=form_style,
    )


def extract_macro_blueprint(
    rec: dict[str, Any],
    *,
    label_source: LabelSource,
    blueprint_id: str | None = None,
    visual_form: VisualFormStructure | None = None,
    paddlex_boxes: list[PaddleXLayoutBox] | None = None,
) -> MacroLayoutBlueprint:
    """Extract a validated 10-zone + 21-fine-slot `MacroLayoutBlueprint` from a B/L record."""
    pages = pages_from_record(rec)
    if not pages:
        raise ValueError(f"Record {rec.get('documentId')!r} has no OCR pages")
    page0 = pages[0]
    pw, ph = float(page0.width), float(page0.height)
    aspect = float(max(0.50, min(1.50, pw / max(ph, 1.0))))
    target = _unwrap_target(rec)

    seam_y = find_clean_seam(rec, config=_DEFAULT_ZONE_CFG)
    if seam_y is None:
        # Geometric cargo seam detection from cargo banner caption or standard B/L midpoint.
        banner_ys = [
            float(r.box[1]) / ph
            for r in page0.regions
            if 0.22 <= float(r.box[1]) / ph <= 0.62 and _CARGO_BANNER_RE.search(r.text)
        ]
        seam_y = min(banner_ys) - 0.006 if banner_ys else 0.42
    seam_y = float(max(0.22, min(0.65, seam_y)))

    assigned, gutter_x, footer_y = _assign_page0_zones(page0, target, seam_y=seam_y)
    visual_cells = visual_form.cells if visual_form is not None else ()

    zones: dict[str, MacroZoneBox] = {
        zname: _zone_box_from_items(assigned[zname], visual_cells) for zname in MACRO_ZONE_NAMES
    }
    fine_assigned = _assign_fine_slots(assigned, target, visual_cells)
    claimed_cells: set[tuple[float, float, float, float]] = set()
    fine_slots: dict[str, MacroZoneBox] = {}
    for sname in FINE_SLOT_NAMES:
        avail_cells = tuple(c for c in visual_cells if c not in claimed_cells)
        box = _zone_box_from_items(fine_assigned[sname], avail_cells, compact_fine_slot=True)
        if box.present and box.visual_cell_snapped:
            claimed_cells.add((round(box.x1, 4), round(box.y1, 4), round(box.x2, 4), round(box.y2, 4)))
        fine_slots[sname] = box

    cargo_cols = _extract_cargo_columns(
        assigned["cargo_header"], assigned["cargo_body"], visual_form
    )
    condition = _infer_condition(rec, target, visual_form)

    # Placement classifications
    nz = zones["notify"]
    if not nz.present:
        notify_p: NotifyPlacement = "absent"
    elif nz.cx >= gutter_x:
        notify_p = "right_column"
    elif nz.cy >= seam_y - 0.04:
        notify_p = "bottom_left"
    else:
        notify_p = "left_stack"

    dz = zones["delivery_agent"]
    if not dz.present:
        deliv_p: DeliveryAgentPlacement = "absent"
    elif dz.cx < gutter_x:
        deliv_p = "bottom_left"
    elif dz.cy < 0.20:
        deliv_p = "right_upper"
    else:
        deliv_p = "right_mid"

    bz = zones["bl_number"]
    if not bz.present or (bz.cx >= gutter_x and bz.cy < 0.16):
        bl_p: BlPlacement = "top_right"
    elif bz.cx >= gutter_x:
        bl_p = "mid_right"
    elif bz.cx < 0.35:
        bl_p = "top_left"
    else:
        bl_p = "top_center"

    # Merge logo & stamp slots from visual raster detection and/or PaddleX layout boxes.
    logo_rect = visual_form.logo_rect if visual_form is not None else None
    stamp_rect = visual_form.stamp_rect if visual_form is not None else None
    if paddlex_boxes:
        for pb in paddlex_boxes:
            if pb.label in ("image", "figure", "header_image") and pb.box[1] < 0.18:
                logo_rect = pb.box
            elif pb.label in ("seal", "stamp") and pb.box[1] > 0.65:
                stamp_rect = pb.box

    aux_slots = AuxLayoutSlots(
        notify_placement=notify_p,
        delivery_agent_placement=deliv_p,
        bl_placement=bl_p,
        logo_rect=logo_rect,
        stamp_rect=stamp_rect,
        has_rider_pages=len(pages) > 1,
        n_pages=min(20, len(pages)),
    )

    same_pairs: list[tuple[str, str]] = []
    for a, b in (
        ("header_banner", "bl_number"),
        ("shipper", "bl_number"),
        ("shipper", "delivery_agent"),
        ("consignee", "bl_number"),
        ("consignee", "delivery_agent"),
        ("notify", "delivery_agent"),
    ):
        if zones[a].present and zones[b].present:
            ov = min(zones[a].y2, zones[b].y2) - max(zones[a].y1, zones[b].y1)
            shorter = min(zones[a].height, zones[b].height)
            if shorter > 0 and ov >= 0.35 * shorter:
                same_pairs.append((a, b))

    upper_topo: UpperTopology = (
        "quadrant_split"
        if find_clean_quadrant(rec, config=_DEFAULT_QUAD_CFG) is not None
        else "unified_upper"
    )
    doc_id = str(rec.get("documentId") or "unknown")
    raw_bp = MacroLayoutBlueprint(
        blueprint_id=blueprint_id or f"bp_{label_source}_{doc_id}",
        source_document_id=doc_id,
        label_source=label_source,
        page_aspect_ratio=round(aspect, 4),
        upper_topology=upper_topo,
        p0_region_count=max(1, min(500, len(page0.regions))),
        condition=condition,
        zones=zones,
        fine_slots=fine_slots,
        cargo_columns=cargo_cols,
        aux_slots=aux_slots,
        row_hints=RowSharingHints(
            same_row_zone_pairs=tuple(same_pairs),
            gutter_x=gutter_x,
            seam_y=round(seam_y, 4),
            footer_y=round(footer_y, 4),
        ),
        visual_cell_count=len(visual_cells),
    )
    return project_fine_slots_minimal(raw_bp)


def build_doc_to_raster_id_map(r30_sources_dir: Path) -> dict[str, str]:
    """Build exact `doc_<id> -> pdf_<source_sha256>` map from Paddle migration source metadata."""
    if not r30_sources_dir.is_dir():
        raise FileNotFoundError(f"R30 sources metadata directory not found: {r30_sources_dir}")
    mapping: dict[str, str] = {}
    for fp in sorted(r30_sources_dir.glob("*.json")):
        payload = json.loads(fp.read_text(encoding="utf-8"))
        src = payload.get("source") or {}
        doc_id = str(payload.get("documentId") or src.get("id") or "")
        sha = str(src.get("source_sha256") or "")
        if doc_id and sha:
            mapping[doc_id] = f"pdf_{sha}"
    return mapping


def load_ppocr_records_by_ids(
    ppocr_dir: Path,
    pdf_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Load unlabeled multi-page OCR records directly from PaddleOCR page JSON directories."""
    pages_root = ppocr_dir / "pages"
    if not pages_root.is_dir():
        raise FileNotFoundError(f"PaddleOCR pages directory not found: {pages_root}")
    out: list[dict[str, Any]] = []
    for pdf_id in pdf_ids:
        doc_dir = pages_root / pdf_id
        if not doc_dir.is_dir():
            raise FileNotFoundError(f"Missing PaddleOCR page directory for {pdf_id}: {doc_dir}")
        pfiles = sorted(doc_dir.glob("*.json"))
        pages: list[PaddlePage] = []
        for p_idx, pf in enumerate(pfiles):
            res = json.loads(pf.read_text(encoding="utf-8"))["result"]
            pw, ph = float(res["width"]), float(res["height"])
            regs: list[PaddleRegion] = []
            for idx, ln in enumerate(res.get("lines") or []):
                txt = str(ln.get("text") or "").strip()
                bb = ln.get("bbox")
                if not txt or not bb or len(bb) != 4:
                    continue
                x1, y1, x2, y2 = (float(v) for v in bb)
                x1 = max(0.0, min(pw - 1.0, x1))
                y1 = max(0.0, min(ph - 1.0, y1))
                x2 = max(x1 + 1.0, min(pw, x2))
                y2 = max(y1 + 1.0, min(ph, y2))
                regs.append(PaddleRegion(idx, txt, (x1, y1, x2, y2)))
            pages.append(PaddlePage(p_idx, pw, ph, tuple(rectangle_order(regs))))
        if not pages:
            raise ValueError(f"PaddleOCR directory {doc_dir} contained zero valid pages")
        out.append(
            {
                "documentId": pdf_id,
                "pages": pages_to_dicts(pages),
                "joinedRawText": serialize(pages, geometry="none"),
                "target": {},
            }
        )
    return out


def _resolve_raster_path(
    rasters_roots: Sequence[Path],
    raster_id: str,
    filename: str = "000001.png",
) -> Path | None:
    """Locate a page raster PNG across one or more PaddleOCR raster root directories."""
    for root in rasters_roots:
        candidate = root / raster_id / filename
        if candidate.exists():
            return candidate
    return None


def _extract_single_dataset_blueprint(
    rec: dict[str, Any],
    *,
    label_source: LabelSource,
    rasters_roots: tuple[Path, ...],
    paddlex_root: Path | None,
    raster_id_map: Mapping[str, str] | None,
) -> MacroLayoutBlueprint:
    doc_id = str(rec.get("documentId") or "")
    raster_id = raster_id_map.get(doc_id, doc_id) if raster_id_map is not None else doc_id
    visual_form: VisualFormStructure | None = None
    if rasters_roots:
        candidate_png = _resolve_raster_path(rasters_roots, raster_id, "000001.png")
        if candidate_png is not None:
            pages = pages_from_record(rec)
            visual_form = detect_ruled_form_cells(
                candidate_png,
                ocr_regions=list(pages[0].regions),
                page_w=float(pages[0].width),
                page_h=float(pages[0].height),
            )
    paddlex_boxes: list[PaddleXLayoutBox] | None = None
    if paddlex_root is not None:
        candidate_px = paddlex_root / raster_id / "000001.json"
        if candidate_px.exists():
            pages = pages_from_record(rec)
            paddlex_boxes = load_paddlex_layout_boxes(
                candidate_px,
                page_w=float(pages[0].width),
                page_h=float(pages[0].height),
            )
    return extract_macro_blueprint(
        rec,
        label_source=label_source,
        visual_form=visual_form,
        paddlex_boxes=paddlex_boxes,
    )


def extract_dataset_blueprints(
    records: list[dict[str, Any]],
    *,
    label_source: LabelSource,
    rasters_root: Path | Sequence[Path] | None = None,
    paddlex_root: Path | None = None,
    raster_id_map: Mapping[str, str] | None = None,
    max_workers: int | None = None,
) -> list[MacroLayoutBlueprint]:
    """Batch-extract `MacroLayoutBlueprint`s in parallel across CPU threads preserving order."""
    if not records:
        return []
    if rasters_root is None:
        rasters_roots: tuple[Path, ...] = ()
    elif isinstance(rasters_root, Path):
        rasters_roots = (rasters_root,)
    else:
        rasters_roots = tuple(rasters_root)
    workers = (
        max_workers
        if max_workers is not None
        else min(8, max(1, os.cpu_count() or 4))
    )
    if workers <= 1 or len(records) < 16 or (not rasters_roots and paddlex_root is None):
        return [
            _extract_single_dataset_blueprint(
                rec,
                label_source=label_source,
                rasters_roots=rasters_roots,
                paddlex_root=paddlex_root,
                raster_id_map=raster_id_map,
            )
            for rec in records
        ]

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(
            pool.map(
                lambda r: _extract_single_dataset_blueprint(
                    r,
                    label_source=label_source,
                    rasters_roots=rasters_roots,
                    paddlex_root=paddlex_root,
                    raster_id_map=raster_id_map,
                ),
                records,
            )
        )
