"""Track 3 Dual-Topology Realizer (Upgrade B): `MacroLayoutBlueprint` -> Real-OCR B/L.

Bridges `MacroLayoutCVAE` and `MacroLayoutFlow` blueprints to authentic OCR-space training
documents with ZERO synthetic-font giveaway, ZERO detached party addresses, ZERO right-margin
clamping crushes, and built-in Gate-0 + Gate-B forensic purity enforcement.

Supports BOTH learned real-world upper topologies under one unified pipeline:
  - `upper_topology == "quadrant_split"`: 3-donor `(Left+Route A, Banner+Right/BL B, Lower C)`
    mapped onto learned `page_aspect_ratio`, `gutter_x`, outer margins, `bl_placement`,
    `logo_rect` whitespace reservation, unified upper `y_scale` with shared top baseline
    (preserving `same_line_rate` & `row_ymid_diff`), and 5-column `CargoColumnSubGrid` warp.
  - `upper_topology == "unified_upper"`: 2-donor `(Full Upper A, Lower C)` unlocking all clean-
    seam non-quadrant real templates (wide banners, top-left/top-center B/Ls, boutique forms
    without a zero-crossing upper gutter), mapped onto learned `page_aspect_ratio`, outer margins,
    `seam_y`, and 5-column `CargoColumnSubGrid` warp.

Upgrade B spatial fidelity fixes:
  - `max_x_scale = 1.00`: never artificially inflates narrow boutique OCR token widths.
  - `max_spacing_y_scale = 1.00`: preserves natural compact lower-frame height instead of
    stretching footers down to `0.982`, restoring authentic `dates_issue` vertical spread.
  - Shared upper vertical compression & pitch-snapped top baselines across `left_a` and `right_b`.
  - Exact `has_exporter_country_conflict` fail-closed guard alongside zero-collision, zero-
    duplicate-header, zero-rider-B/L, brand, corridor, negotiability, and 100% grounding checks.
"""

from __future__ import annotations

import copy
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from document_ocr.hashing import canonical_json_bytes
from document_ocr.label_schemas.bill_of_lading_r34 import BillOfLadingR34DirectTarget
from document_ocr.spatial_inputs.paddle import (
    PaddlePage,
    PaddleRegion,
    pages_from_record,
    serialize,
    validate,
)
from document_ocr.spatial_inputs.paddle_layout_jitter import (
    PaddleLayoutJitterPolicy,
    apply_paddle_layout_jitter,
    pages_to_dicts,
)
from document_ocr.synthesis.direct_layout.blueprint import verify_target_grounding
from document_ocr.synthesis.direct_layout.hybrid_pool import (
    DonorTemplateEntry,
    HybridTemplatePool,
    PageBucket,
    _brands_compatible,
)
from document_ocr.synthesis.direct_layout.macro_layout.extractor import _unwrap_target
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    FINE_FOOTER_SLOTS,
    MacroLayoutBlueprint,
    MacroZoneBox,
)
from document_ocr.synthesis.direct_layout.ocr_noise import (
    PaddleOcrBoxNoisePolicy,
    apply_paddle_ocr_box_noise,
)
from document_ocr.synthesis.direct_layout.quadrant_mix import (
    QuadrantGeometry,
    QuadrantMixConfig,
    _party_quadrant,
    _split_upper_quadrants,
    find_clean_quadrant,
)
from document_ocr.synthesis.direct_layout.zone_mix import (
    _CONSIGNEE_VAT_COUNTRY_RE,
    _EGYPT_CORRIDOR_RE,
    _EXPLICIT_NEG_FOOTER_RE,
    _EXPORTER_COUNTRY_CODE_RE,
    _EXPORTER_COUNTRY_NAME_RE,
    _NON_NEG_FOOTER_RE,
    _UAE_CORRIDOR_RE,
    _UPPER_ORIG_BOX_RE,
    _WAYBILL_BANNER_RE,
    ZoneMixConfig,
    _check_party_side,
    _detect_brands,
    _load_country_registry,
    _lower_has_donor_party_leak,
    _median_box_height_norm,
    _norm_alnum,
    _resolve_party_country,
    _rewrite_stale_literals,
    _upper_destination_corridor,
    _upper_freight_conflict,
    _upper_has_stale_cargo_residue,
    find_clean_seam,
    has_amputated_party_details,
    has_duplicate_cargo_header,
    has_exporter_country_conflict,
    has_lower_route_leak,
    has_rider_bl_conflict,
    has_severe_box_collision,
    has_unanchored_optional_party,
    has_ungrounded_target_countries,
    has_unowned_right_column_address_leak,
)
from document_ocr.synthesis.paddle_reflow import rectangle_order
from document_ocr.synthesis.r34_fields import (
    freight_arrangement_survived,
    reconcile_surviving_number_of_originals,
    reconcile_surviving_service_mode,
)

_DEFAULT_ZONE_CFG = ZoneMixConfig()
_DEFAULT_QUAD_CFG = QuadrantMixConfig()
_TAX_OR_ACID_LINE_RE = re.compile(
    r"\b(?:ACID|TAX\s*ID|VAT|REGISTRATION\s+NUMBER|IMPORTER\s+ID|EXPORTER\s+ID)\b",
    re.I,
)
_GENERIC_VESSEL_WORDS: frozenset[str] = frozenset(
    {"VALUE", "TOTAL", "CARGO", "FREIGHT", "VESSEL", "OCEAN", "SHIPPING", "EXPORT", "IMPORT"}
)


@dataclass(frozen=True)
class RealizationConfig:
    """Controls bounded Dual-Topology placement and fail-closed purity guards."""

    min_font_scale: float = 0.95
    max_font_scale: float = 1.05
    min_x_scale: float = 0.85
    max_x_scale: float = 1.00
    min_spacing_y_scale: float = 0.84
    max_spacing_y_scale: float = 1.00
    min_font_height_ratio: float = 0.82
    max_font_height_ratio: float = 1.22
    min_box_width_px: float = 4.0
    min_box_height_px: float = 4.0
    zone_gap_norm: float = 0.007
    max_attempts_per_blueprint: int = 32
    avoid_logo_stamp_overlap: bool = True
    align_cargo_columns: bool = True
    enable_unified_upper_topology: bool = True
    allow_quadrant_split: bool = True
    prefer_unified_only_prob: float | None = None
    reject_lower_route_leak: bool = True
    require_optional_party_header_anchor: bool = True
    reject_right_column_address_leak: bool = True
    require_grounded_countries: bool = False
    enforce_carrier_tier_alignment: bool = True
    balance_carriers: bool = True
    max_donor_uses: int | None = None
    max_single_record_donor_uses: int | None = None

    def __post_init__(self) -> None:
        if self.prefer_unified_only_prob is not None and not (
            0.0 <= self.prefer_unified_only_prob <= 1.0
        ):
            raise ValueError(
                "prefer_unified_only_prob must be in [0.0, 1.0], "
                f"got {self.prefer_unified_only_prob!r}"
            )


def _merge_canonical_target(
    target_a: dict[str, Any],
    target_b: dict[str, Any],
    target_c: dict[str, Any],
    opt_owners: dict[str, dict[str, Any] | None],
    *,
    donor_svc_inputs: Sequence[tuple[dict[str, Any] | None, str, str]],
    donor_orig_inputs: Sequence[tuple[int | None, str, str]],
    header_text: str,
    kept_c: str,
    full_c: str,
) -> dict[str, Any] | None:
    """Assemble and validate canonical R33/R34 ground truth strictly from surviving donor zones."""
    combined: dict[str, Any] = {}
    for k in (
        "billOfLadingNumber",
        "originalBillOfLadingNumber",
        "masterBillOfLadingNumber",
        "bookingNumber",
    ):
        if k in target_b:
            combined[k] = copy.deepcopy(target_b[k])
    for k in ("negotiability", "parties", "route", "transport"):
        if k in target_a:
            combined[k] = copy.deepcopy(target_a[k])

    ok_svc, merged_svc = reconcile_surviving_service_mode(donor_svc_inputs)
    if not ok_svc:
        return None
    if merged_svc is not None:
        combined["serviceMode"] = merged_svc

    parties_out = combined.setdefault("parties", {})
    for role in ("deliveryAgent", "forwardingAgent"):
        if opt_owners.get(role) is None:
            parties_out.pop(role, None)
        else:
            parties_out[role] = copy.deepcopy(opt_owners[role])

    if not freight_arrangement_survived(
        target_c.get("freight"), kept_text=kept_c, full_text=full_c
    ):
        return None

    for k in (
        "containerInformation",
        "goodsItemDetails",
        "freight",
        "placeOfIssue",
        "issueDate",
        "shippedOnBoardDate",
        "declaredTotals",
        "totalNumberOfPackages",
        "totalGrossWeight",
        "totalNetWeight",
        "totalVolume",
    ):
        if k in target_c:
            combined[k] = copy.deepcopy(target_c[k])

    ok_orig, resolved_orig = reconcile_surviving_number_of_originals(
        donor_orig_inputs,
        negotiability=combined.get("negotiability"),
        header_text=header_text,
    )
    if not ok_orig:
        return None
    if resolved_orig is not None:
        combined["numberOfOriginals"] = resolved_orig

    # Fail-closed guard: breakbulk serviceMode cannot pair with containerized cargo.
    if (
        isinstance(combined.get("serviceMode"), dict)
        and combined["serviceMode"].get("loadMode") == "BREAKBULK"
        and combined.get("containerInformation")
    ):
        return None

    try:
        validated = BillOfLadingR34DirectTarget.model_validate_json(
            canonical_json_bytes(combined), strict=True
        )
        return validated.canonical_target()
    except Exception:
        return None


def _regions_to_norm_items(
    regions: list[PaddleRegion],
    pw: float,
    ph: float,
) -> list[tuple[tuple[float, float, float, float], str]]:
    return [
        (
            (
                max(0.0, min(1.0, float(r.box[0]) / pw)),
                max(0.0, min(1.0, float(r.box[1]) / ph)),
                max(0.0, min(1.0, float(r.box[2]) / pw)),
                max(0.0, min(1.0, float(r.box[3]) / ph)),
            ),
            str(r.text),
        )
        for r in regions
    ]


def _estimate_median_row_pitch(
    items: list[tuple[tuple[float, float, float, float], str]],
) -> float:
    """Estimate median vertical step between distinct rows in normalized page units."""
    if len(items) < 2:
        return 0.016
    hs = [max(0.005, b[3] - b[1]) for b, _ in items]
    med_h = float(np.median(hs))
    ys = sorted(0.5 * (b[1] + b[3]) for b, _ in items)
    distinct: list[float] = []
    for y in ys:
        if not distinct or (y - distinct[-1]) >= 0.50 * med_h:
            distinct.append(y)
    if len(distinct) < 2:
        return max(0.012, med_h * 1.35)
    diffs = [distinct[i + 1] - distinct[i] for i in range(len(distinct) - 1)]
    return float(max(0.010, min(0.045, np.median(diffs))))


def _rect_intersects(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> bool:
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _nudge_away_from_reserved(
    box: tuple[float, float, float, float],
    reserved: tuple[float, float, float, float],
    *,
    min_width: float = 0.16,
) -> tuple[float, float, float, float]:
    """Shift a normalized zone target rect cleanly outside a reserved logo/stamp rect."""
    x1, y1, x2, y2 = box
    rx1, _ry1, rx2, ry2 = reserved
    if not _rect_intersects(box, reserved):
        return box
    if rx2 < 0.45 and (x2 - rx2) >= min_width:
        return (rx2 + 0.008, y1, x2, y2)
    if rx1 > 0.55 and (rx1 - x1) >= min_width:
        return (x1, y1, rx1 - 0.008, y2)
    if ry2 < 0.14 and (y2 - ry2) >= 0.03:
        return (x1, ry2 + 0.006, x2, y2)
    return box


def _place_atomic_block(
    items: list[tuple[tuple[float, float, float, float], str]],
    ref_zone: MacroZoneBox,
    *,
    y_start_norm: float,
    x_min_norm: float,
    x_max_norm: float,
    y_spacing_scale: float = 1.0,
    allow_align: bool = False,
    page_w: float,
    page_h: float,
    cfg: RealizationConfig,
    reserved_rects: Sequence[tuple[float, float, float, float]],
) -> tuple[list[PaddleRegion], float] | None:
    """Place an atomic OCR block strictly inside `[x_min_norm, x_max_norm]` without width crush.

    Never inflates widths above `cfg.max_x_scale` (`1.00` default) so narrow boutique OCR boxes
    keep authentic proportions; returns `None` if fitting requires `scale_x < cfg.min_x_scale`.
    """
    if not items:
        return [], y_start_norm

    sx1 = min(b[0] for b, _ in items)
    sy1 = min(b[1] for b, _ in items)
    sx2 = max(b[2] for b, _ in items)
    sy2 = max(b[3] for b, _ in items)
    src_w = max(sx2 - sx1, 0.02)
    src_h = max(sy2 - sy1, 0.015)

    dx1, dy1, dx2 = x_min_norm, y_start_norm, x_max_norm
    if cfg.avoid_logo_stamp_overlap and reserved_rects:
        cand = (dx1, dy1, dx2, min(0.985, dy1 + src_h * y_spacing_scale))
        for res in reserved_rects:
            nudged = _nudge_away_from_reserved(cand, res, min_width=src_w * cfg.min_x_scale)
            if (nudged[2] - nudged[0]) >= src_w * cfg.min_x_scale:
                cand = nudged
        dx1, dy1, dx2, _ = cand

    avail_w = dx2 - dx1
    if avail_w < 0.04:
        return None

    if src_w > avail_w:
        scale_x = avail_w / src_w
        if scale_x < cfg.min_x_scale:
            return None
    else:
        scale_x = float(min(cfg.max_x_scale, max(0.96, avail_w / max(src_w, 0.22))))
        if src_w * scale_x > avail_w:
            scale_x = avail_w / src_w

    used_w = src_w * scale_x
    slack_w = max(0.0, avail_w - used_w)

    if allow_align and ref_zone.align == "center":
        origin_x = dx1 + 0.5 * slack_w
    elif allow_align and ref_zone.align == "right":
        origin_x = dx1 + slack_w
    else:
        origin_x = dx1 + min(slack_w, max(0.0, (ref_zone.x1 - dx1) * 0.35))

    src_hs = [max(0.005, b[3] - b[1]) for b, _ in items]
    src_med_h = float(np.median(src_hs))
    desired_font_scale = ref_zone.font_height_norm / max(src_med_h, 1e-4)
    font_scale = float(max(cfg.min_font_scale, min(cfg.max_font_scale, desired_font_scale)))
    scale_y = float(max(cfg.min_spacing_y_scale, min(cfg.max_spacing_y_scale, y_spacing_scale)))

    out_regions: list[PaddleRegion] = []
    max_y2_norm = dy1
    for b, txt in items:
        rx1 = origin_x + (b[0] - sx1) * scale_x
        ry1 = dy1 + (b[1] - sy1) * scale_y
        bw = (b[2] - b[0]) * scale_x
        bh = (b[3] - b[1]) * font_scale
        rx2 = rx1 + max(bw, cfg.min_box_width_px / page_w)
        ry2 = ry1 + max(bh, cfg.min_box_height_px / page_h)
        if rx2 > x_max_norm + 0.004 or rx1 < x_min_norm - 0.004:
            return None
        rx1 = max(0.005, min(0.992, rx1))
        rx2 = max(rx1 + cfg.min_box_width_px / page_w, min(0.996, rx2))
        max_y2_norm = max(max_y2_norm, ry2)

        px1 = round(rx1 * page_w, 2)
        py1 = round(min(0.994, ry1) * page_h, 2)
        px2 = round(min(page_w, max(px1 + cfg.min_box_width_px, rx2 * page_w)), 2)
        py2 = round(min(page_h, max(py1 + cfg.min_box_height_px, min(0.998, ry2) * page_h)), 2)
        out_regions.append(PaddleRegion(0, txt, (px1, py1, px2, py2)))

    return out_regions, max_y2_norm


def _adjust_cargo_column_x(
    items: list[tuple[tuple[float, float, float, float], str]],
    blueprint: MacroLayoutBlueprint,
) -> list[tuple[tuple[float, float, float, float], str]]:
    """Gently remap cargo-table x-coordinates toward the learned 5-column sub-grid boundaries."""
    if len(items) < 4:
        return items
    src_x1 = min(b[0] for b, _ in items)
    src_x2 = max(b[2] for b, _ in items)
    src_span = max(src_x2 - src_x1, 0.25)

    cc = blueprint.cargo_columns
    src_knots = np.asarray(
        [
            src_x1,
            src_x1 + 0.20 * src_span,
            src_x1 + 0.34 * src_span,
            src_x1 + 0.72 * src_span,
            src_x1 + 0.86 * src_span,
            src_x2,
        ],
        dtype=np.float64,
    )
    dst_knots = np.asarray(
        [cc.marks_x1, cc.pkgs_x1, cc.desc_x1, cc.weight_x1, cc.volume_x1, cc.volume_x2],
        dtype=np.float64,
    )
    blended_knots = 0.65 * src_knots + 0.35 * dst_knots
    warped: list[tuple[tuple[float, float, float, float], str]] = []
    for b, txt in items:
        nx1 = float(np.interp(b[0], src_knots, blended_knots))
        nx2_mapped = float(np.interp(b[2], src_knots, blended_knots))
        bw = b[2] - b[0]
        nx2 = min(0.985, max(nx1 + 0.008, min(nx1 + bw, nx2_mapped + 0.004)))
        warped.append(((nx1, b[1], nx2, b[3]), txt))
    return warped


def _place_unified_lower_frame(
    *,
    lower_items: list[tuple[tuple[float, float, float, float], str]],
    blueprint: MacroLayoutBlueprint,
    start_y_norm: float,
    x_min_norm: float,
    x_max_norm: float,
    page_w: float,
    page_h: float,
    cfg: RealizationConfig,
) -> tuple[list[PaddleRegion], float] | None:
    """Place Donor C's lower half coherently with 5-column cargo warp and natural footer span.

    Caps `y_scale <= cfg.max_spacing_y_scale` (`1.00`) and `scale_x <= cfg.max_x_scale` (`1.00`)
    so compact lower frames retain authentic mid-lower footer coordinates (`dates_issue`) and
    narrow boutique column widths instead of stretching to fill the bottom margin.
    """
    if len(lower_items) < 6:
        return None

    sy1 = min(b[1] for b, _ in lower_items)
    sy2 = max(b[3] for b, _ in lower_items)
    natural_h = max(sy2 - sy1, 0.08)

    footer_ratio = 0.72
    if blueprint.fine_slots:
        present_f = [
            blueprint.fine_slots[s]
            for s in FINE_FOOTER_SLOTS
            if s in blueprint.fine_slots and blueprint.fine_slots[s].present
        ]
        cb = blueprint.fine_slots.get("cargo_body")
        if present_f and cb is not None and cb.present:
            bp_footer_y1 = min(f.y1 for f in present_f)
            bp_footer_y2 = max(f.y2 for f in present_f)
            bp_lower_span = max(bp_footer_y2 - cb.y1, 0.12)
            raw_ratio = (bp_footer_y1 - cb.y1) / bp_lower_span
            footer_ratio = float(max(0.55, min(0.86, raw_ratio)))
    footer_cutoff_y = sy1 + footer_ratio * natural_h
    cargo_rows = [it for it in lower_items if 0.5 * (it[0][1] + it[0][3]) < footer_cutoff_y]
    footer_rows = [it for it in lower_items if 0.5 * (it[0][1] + it[0][3]) >= footer_cutoff_y]
    warped_cargo = (
        _adjust_cargo_column_x(cargo_rows, blueprint)
        if cfg.align_cargo_columns and len(cargo_rows) >= 6
        else cargo_rows
    )
    all_items = warped_cargo + footer_rows

    avail_h = 0.982 - start_y_norm
    if avail_h < natural_h * cfg.min_spacing_y_scale:
        return None
    y_scale = float(max(cfg.min_spacing_y_scale, min(cfg.max_spacing_y_scale, avail_h / natural_h)))

    src_hs = [max(0.005, b[3] - b[1]) for b, _ in all_items]
    src_med_h = float(np.median(src_hs))
    bp_h = blueprint.zones["cargo_body"].font_height_norm
    font_scale = float(
        max(cfg.min_font_scale, min(cfg.max_font_scale, bp_h / max(src_med_h, 1e-4)))
    )

    sx1 = min(b[0] for b, _ in all_items)
    sx2 = max(b[2] for b, _ in all_items)
    src_span_x = max(sx2 - sx1, 0.30)
    avail_x = x_max_norm - x_min_norm
    scale_x = float(max(0.88, min(cfg.max_x_scale, avail_x / src_span_x)))
    if src_span_x * scale_x > avail_x:
        scale_x = avail_x / src_span_x
        if scale_x < 0.82:
            return None

    out_regions: list[PaddleRegion] = []
    max_y2 = start_y_norm
    for b, txt in all_items:
        rx1 = x_min_norm + (b[0] - sx1) * scale_x
        ry1 = start_y_norm + (b[1] - sy1) * y_scale
        bw = (b[2] - b[0]) * scale_x
        bh = (b[3] - b[1]) * font_scale
        rx2 = min(0.992, rx1 + max(bw, cfg.min_box_width_px / page_w))
        ry2 = ry1 + max(bh, cfg.min_box_height_px / page_h)
        rx1 = max(0.006, min(rx2 - 0.004, rx1))
        max_y2 = max(max_y2, ry2)

        px1 = round(rx1 * page_w, 2)
        py1 = round(min(0.994, ry1) * page_h, 2)
        px2 = round(min(page_w, max(px1 + cfg.min_box_width_px, rx2 * page_w)), 2)
        py2 = round(min(page_h, max(py1 + cfg.min_box_height_px, min(0.998, ry2) * page_h)), 2)
        out_regions.append(PaddleRegion(0, txt, (px1, py1, px2, py2)))

    if max_y2 > 0.995:
        return None
    return out_regions, max_y2


def _effective_donor_cap(
    donor: DonorTemplateEntry,
    max_donor_uses: int | None,
    max_single_record_donor_uses: int | None,
) -> int | None:
    """Return effective reuse cap, tightening 1-record real donors separately from multi-record."""
    if max_single_record_donor_uses is not None:
        records = getattr(donor, "records", None)
        if records is not None and len(records) <= 1:
            if max_donor_uses is None:
                return max_single_record_donor_uses
            return min(max_donor_uses, max_single_record_donor_uses)
    return max_donor_uses


def _pick_donor_record(
    donor: DonorTemplateEntry,
    rng: random.Random,
    used_record_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Select an entity-fresh unused descendant record first on multi-record donors."""
    if used_record_ids is not None and len(donor.records) > 1:
        fresh = [
            rec
            for rec in donor.records
            if str(rec.get("documentId") or "") not in used_record_ids
        ]
        if fresh:
            return rng.choice(fresh)
    return rng.choice(donor.records)


def _choose_balanced_donor(
    cands: Sequence[DonorTemplateEntry],
    rng: random.Random,
    donor_uses: dict[str, int] | None,
    max_donor_uses: int | None,
    max_single_record_donor_uses: int | None = None,
    *,
    balance_carriers: bool = True,
) -> DonorTemplateEntry | None:
    """Select a donor inversely weighted by prior uses and tempered carrier-brand frequency."""
    if not cands:
        return None
    if donor_uses is None:
        eligible = list(cands)
    else:
        eligible = [
            d
            for d in cands
            if (cap := _effective_donor_cap(d, max_donor_uses, max_single_record_donor_uses))
            is None
            or donor_uses.get(d.template_id, 0) < cap
        ]
    if not eligible:
        return None
    carrier_counts = Counter(d.carrier_brand for d in eligible) if balance_carriers else None
    weights: list[float] = []
    for d in eligible:
        w = 1.0 / (1.0 + float(donor_uses.get(d.template_id, 0))) if donor_uses is not None else 1.0
        if carrier_counts is not None:
            # Tempered inverse-sqrt carrier weighting keeps major liners prominent while preventing
            # 90-template carriers (e.g. Maersk) from crowding out 6-25 template carriers.
            # Unbranded boutique forwarders (`NON_MAJOR_FWD`) span dozens of distinct local
            # forwarders rather than a single monolithic brand, so scale their group count gently.
            raw_count = float(carrier_counts[d.carrier_brand])
            eff_count = (
                max(1.0, raw_count / 10.0) if d.carrier_brand == "NON_MAJOR_FWD" else raw_count
            )
            w /= eff_count**0.5
        weights.append(w)
    return rng.choices(eligible, weights=weights, k=1)[0]


def _has_ungrounded_place_of_issue_country(
    lower_and_rider_pages: Sequence[PaddlePage],
    merged_target: dict[str, Any],
) -> bool:
    """Return True if `target.placeOfIssue.country` is not grounded in lower/footer OCR text.

    Excludes exporter/consignee country metadata lines so Donor C's `placeOfIssue.country`
    cannot pass via an unrelated shipper/consignee country stamp after literal rewriting.
    """
    poi = merged_target.get("placeOfIssue")
    if not isinstance(poi, dict):
        return False
    raw_country = poi.get("country")
    if not isinstance(raw_country, str) or not raw_country.strip():
        return False
    country = raw_country.strip()
    country_norm = _norm_alnum(country)
    if len(country_norm) < 2:
        return False

    eligible_lines = [
        r.text
        for page in lower_and_rider_pages
        for r in page.regions
        if not (
            _EXPORTER_COUNTRY_NAME_RE.search(r.text)
            or _EXPORTER_COUNTRY_CODE_RE.search(r.text)
            or _CONSIGNEE_VAT_COUNTRY_RE.search(r.text)
        )
    ]
    lower_text = " ".join(eligible_lines)
    if country_norm in _norm_alnum(lower_text):
        return False

    registry = _load_country_registry()
    try:
        iso2 = registry.resolve(country)
    except ValueError:
        return True
    return not bool(registry.find_spans(lower_text, iso2))


def _filter_by_carrier_tier(
    cands: Sequence[DonorTemplateEntry],
    target_tier: str,
) -> list[DonorTemplateEntry]:
    """Filter candidate donors to match `target_tier` when available (non-empty)."""
    if target_tier not in ("major_liner", "regional_liner", "forwarder_hbl"):
        return list(cands)
    matched = [d for d in cands if d.carrier_tier == target_tier]
    return matched if matched else list(cands)


def _pick_lower_donor(
    blueprint: MacroLayoutBlueprint,
    donors: Sequence[DonorTemplateEntry],
    rng: random.Random,
    *,
    donor_uses: dict[str, int] | None = None,
    max_donor_uses: int | None = None,
    max_single_record_donor_uses: int | None = None,
    required_page_bucket: PageBucket | None = None,
    enforce_carrier_tier_alignment: bool = True,
    balance_carriers: bool = True,
) -> DonorTemplateEntry | None:
    donors = [d for d in donors if d.lower_c_eligible]
    if not donors:
        return None
    cond = blueprint.condition
    tier_donors = (
        _filter_by_carrier_tier(donors, cond.carrier_tier)
        if enforce_carrier_tier_alignment
        else list(donors)
    )
    target_pb: PageBucket = required_page_bucket or cond.page_bucket
    avail_lower = max(0.36, 0.975 - min(blueprint.row_hints.seam_y, 0.48))
    max_span = avail_lower / 0.84

    def _neg_ok(d: DonorTemplateEntry) -> bool:
        return (
            cond.negotiability == "unknown"
            or not d.negotiability
            or d.negotiability == cond.negotiability
        )

    def _find_fit(pool_cands: Sequence[DonorTemplateEntry]) -> list[DonorTemplateEntry]:
        fit = [
            d
            for d in pool_cands
            if _neg_ok(d)
            and d.container_bucket == cond.container_bucket
            and d.page_bucket == target_pb
            and d.lower_span_y <= max_span
        ]
        if not fit and target_pb == "3plus_page":
            fit = [
                d
                for d in pool_cands
                if _neg_ok(d)
                and d.container_bucket == cond.container_bucket
                and d.page_bucket == "3plus_page"
                and d.lower_span_y <= 0.72
            ]
        if not fit and target_pb == "3plus_page":
            fit = [
                d
                for d in pool_cands
                if _neg_ok(d)
                and d.container_bucket == cond.container_bucket
                and d.page_bucket == "2_page"
                and d.lower_span_y <= max_span
            ]
        if not fit and target_pb == "1_page":
            fit = [
                d
                for d in pool_cands
                if _neg_ok(d)
                and d.container_bucket == cond.container_bucket
                and d.page_bucket == "1_page"
                and d.lower_span_y <= 0.72
            ]
        if not fit:
            fit = [
                d
                for d in pool_cands
                if _neg_ok(d)
                and d.container_bucket == cond.container_bucket
                and d.lower_span_y <= max_span
            ]
        return fit

    c_fit = _find_fit(tier_donors)
    if not c_fit and len(tier_donors) < len(donors):
        c_fit = _find_fit(donors)
    if not c_fit:
        c_fit = (
            [d for d in tier_donors if _neg_ok(d) and d.lower_span_y <= max_span]
            or [d for d in donors if _neg_ok(d) and d.lower_span_y <= max_span]
            or [d for d in donors if _neg_ok(d)]
            or list(donors)
        )
    return _choose_balanced_donor(
        c_fit,
        rng,
        donor_uses,
        max_donor_uses,
        max_single_record_donor_uses,
        balance_carriers=balance_carriers,
    )


def _originals_compatible(
    d_upper: DonorTemplateEntry,
    d_lower: DonorTemplateEntry,
) -> bool:
    """Return True if upper donor's waybill/originals metadata agrees with lower donor."""
    u_orig = d_upper.number_of_originals
    l_orig = d_lower.number_of_originals
    if u_orig is not None and l_orig is not None and u_orig != l_orig:
        return False
    if d_upper.upper_has_waybill_banner and l_orig is not None and l_orig > 0:
        return False
    return not (d_upper.upper_has_explicit_orig_box and l_orig is None)


def _pick_compatible_quadrant_donors(
    blueprint: MacroLayoutBlueprint,
    pool: HybridTemplatePool,
    rng: random.Random,
    *,
    donor_uses: dict[str, int] | None = None,
    max_donor_uses: int | None = None,
    max_single_record_donor_uses: int | None = None,
    required_donor_c_page_bucket: PageBucket | None = None,
    enforce_carrier_tier_alignment: bool = True,
    balance_carriers: bool = True,
) -> tuple[DonorTemplateEntry, DonorTemplateEntry, DonorTemplateEntry] | None:
    """Sample a quadrant-clean, coherent, bucket-compatible `(A, B, C)` donor triple."""
    cond = blueprint.condition
    donors = pool.entries
    quad_donors = [d for d in donors if d.has_clean_quadrant]
    quad_a_donors = [d for d in quad_donors if d.quad_a_eligible]
    if not donors or not quad_donors or not quad_a_donors:
        return None

    donor_c = _pick_lower_donor(
        blueprint,
        donors,
        rng,
        donor_uses=donor_uses,
        max_donor_uses=max_donor_uses,
        max_single_record_donor_uses=max_single_record_donor_uses,
        required_page_bucket=required_donor_c_page_bucket,
        enforce_carrier_tier_alignment=enforce_carrier_tier_alignment,
        balance_carriers=balance_carriers,
    )
    if donor_c is None:
        return None

    a_cands = [
        d
        for d in quad_a_donors
        if d.template_id != donor_c.template_id
        and _brands_compatible(d.left_brands, donor_c.lower_brands)
        and _originals_compatible(d, donor_c)
        and (
            cond.negotiability == "unknown"
            or not d.negotiability
            or d.negotiability == cond.negotiability
        )
        and (
            not donor_c.negotiability
            or not d.negotiability
            or d.negotiability == donor_c.negotiability
        )
        and (not (donor_c.lower_has_egypt and d.upper_corridor != "egypt"))
        and 0.82 <= (donor_c.lower_h / max(d.upper_h, 1e-4)) <= 1.22
    ]
    if enforce_carrier_tier_alignment and cond.carrier_tier == "forwarder_hbl":
        a_cands = _filter_by_carrier_tier(a_cands, "forwarder_hbl")
    donor_a = _choose_balanced_donor(
        a_cands,
        rng,
        donor_uses,
        max_donor_uses,
        max_single_record_donor_uses,
        balance_carriers=balance_carriers,
    )
    if donor_a is None:
        return None

    b_cands = [
        d
        for d in quad_donors
        if d.template_id not in (donor_a.template_id, donor_c.template_id)
        and _brands_compatible(donor_a.left_brands, d.right_brands, donor_c.lower_brands)
        and _originals_compatible(d, donor_c)
        and (
            d.number_of_originals is None
            or donor_a.number_of_originals is None
            or d.number_of_originals == donor_a.number_of_originals
        )
        and (
            not d.negotiability
            or not donor_a.negotiability
            or d.negotiability == donor_a.negotiability
        )
        and 0.82 <= (d.right_h / max(donor_a.upper_h, 1e-4)) <= 1.22
    ]
    if enforce_carrier_tier_alignment and cond.carrier_tier == "forwarder_hbl":
        b_cands = _filter_by_carrier_tier(b_cands, "forwarder_hbl")
    donor_b = (
        _choose_balanced_donor(
            b_cands,
            rng,
            donor_uses,
            max_donor_uses,
            max_single_record_donor_uses,
            balance_carriers=balance_carriers,
        )
        or donor_a
    )
    return donor_a, donor_b, donor_c


def _pick_compatible_unified_pair(
    blueprint: MacroLayoutBlueprint,
    pool: HybridTemplatePool,
    rng: random.Random,
    *,
    donor_uses: dict[str, int] | None = None,
    max_donor_uses: int | None = None,
    max_single_record_donor_uses: int | None = None,
    required_donor_c_page_bucket: PageBucket | None = None,
    enforce_carrier_tier_alignment: bool = True,
    balance_carriers: bool = True,
    prefer_unified_only_prob: float = 0.65,
) -> tuple[DonorTemplateEntry, DonorTemplateEntry] | None:
    """Sample a coherent `(Full-Upper A, Lower C)` pair, balancing unified-only donors."""
    cond = blueprint.condition
    donors = pool.entries
    if not donors:
        return None

    donor_c = _pick_lower_donor(
        blueprint,
        donors,
        rng,
        donor_uses=donor_uses,
        max_donor_uses=max_donor_uses,
        max_single_record_donor_uses=max_single_record_donor_uses,
        required_page_bucket=required_donor_c_page_bucket,
        enforce_carrier_tier_alignment=enforce_carrier_tier_alignment,
        balance_carriers=balance_carriers,
    )
    if donor_c is None:
        return None
    a_cands = [
        d
        for d in donors
        if d.upper_a_eligible
        and d.template_id != donor_c.template_id
        and _brands_compatible(d.upper_brands, donor_c.lower_brands)
        and _originals_compatible(d, donor_c)
        and (
            cond.negotiability == "unknown"
            or not d.negotiability
            or d.negotiability == cond.negotiability
        )
        and (
            not donor_c.negotiability
            or not d.negotiability
            or d.negotiability == donor_c.negotiability
        )
        and (not (donor_c.lower_has_egypt and d.upper_corridor != "egypt"))
        and 0.82 <= (donor_c.lower_h / max(d.upper_h, 1e-4)) <= 1.22
    ]
    if not a_cands:
        return None
    if enforce_carrier_tier_alignment and cond.carrier_tier == "forwarder_hbl":
        a_cands = _filter_by_carrier_tier(a_cands, "forwarder_hbl")

    # Prefer donors that cannot serve as Donor A in quadrant_split only when quadrant_split is
    # active (or explicitly requested); when unified_upper handles 100% of docs, sample uniformly
    # across all eligible upper donors so quadrant-eligible templates are never starved.
    if prefer_unified_only_prob > 0.0:
        unified_only = [d for d in a_cands if not d.quad_a_eligible]
        chosen_pool = (
            unified_only
            if unified_only and rng.random() < prefer_unified_only_prob
            else a_cands
        )
    else:
        chosen_pool = a_cands
    donor_a = _choose_balanced_donor(
        chosen_pool,
        rng,
        donor_uses,
        max_donor_uses,
        max_single_record_donor_uses,
        balance_carriers=balance_carriers,
    )
    if donor_a is None:
        donor_a = _choose_balanced_donor(
            a_cands,
            rng,
            donor_uses,
            max_donor_uses,
            max_single_record_donor_uses,
            balance_carriers=balance_carriers,
        )
    if donor_a is None:
        return None
    return donor_a, donor_c


def _align_rider_page_to_page0(
    page: PaddlePage,
    *,
    page_index: int,
    target_w: float,
    target_h: float,
    target_left_margin: float,
    cfg: RealizationConfig,
) -> PaddlePage | None:
    """Align a subsequent rider page (`p1..pN`) onto Page 0's exact canvas aspect ratio & margin.

    In 100% of real multi-page B/Ls (`n=170` eval, `MAE=0.0001`), subsequent pages share Page 0's
    exact paper aspect ratio and strongly track Page 0's left frame margin (`r=+0.748`). Copying
    Donor C's raw `(width, height)` verbatim creates fake cross-page aspect jumps (`47.7% > 0.02`).
    """
    src_w = float(page.width)
    src_h = float(page.height)
    if src_w <= 1.0 or src_h <= 1.0:
        return None
    if not page.regions:
        return PaddlePage(page_index, target_w, target_h, ())

    items = _regions_to_norm_items(list(page.regions), src_w, src_h)
    sx1 = min(b[0] for b, _ in items)
    sy1 = min(b[1] for b, _ in items)
    sx2 = max(b[2] for b, _ in items)
    sy2 = max(b[3] for b, _ in items)
    src_span_x = max(sx2 - sx1, 0.05)
    src_span_y = max(sy2 - sy1, 0.05)

    # Gently blend rider left margin toward Page 0's left margin without inflating box widths.
    desired_x1 = max(0.012, min(0.12, 0.5 * sx1 + 0.5 * target_left_margin))
    avail_w = 0.988 - desired_x1
    scale_x = min(cfg.max_x_scale, avail_w / src_span_x) if src_span_x > avail_w else 1.0
    if scale_x < cfg.min_x_scale:
        desired_x1 = min(sx1, 0.015)
        avail_w = 0.988 - desired_x1
        scale_x = min(1.0, avail_w / src_span_x)
        if scale_x < cfg.min_x_scale:
            return None

    desired_y1 = max(0.008, min(0.92, sy1))
    avail_h = 0.990 - desired_y1
    scale_y = min(1.0, avail_h / src_span_y) if src_span_y > avail_h else 1.0
    if scale_y < cfg.min_spacing_y_scale:
        desired_y1 = 0.012
        avail_h = 0.980
        scale_y = min(1.0, avail_h / src_span_y)
        if scale_y < cfg.min_spacing_y_scale:
            return None

    # Keep physical vertical character height faithful when canvas aspect ratio changes.
    aspect_ratio_shift = (src_w / src_h) / max(target_w / target_h, 1e-4)
    font_h_scale = float(max(0.92, min(1.08, aspect_ratio_shift)))

    out_regs: list[PaddleRegion] = []
    for idx, (b, txt) in enumerate(items):
        rx1 = desired_x1 + (b[0] - sx1) * scale_x
        ry1 = desired_y1 + (b[1] - sy1) * scale_y
        bw = (b[2] - b[0]) * scale_x
        bh = (b[3] - b[1]) * min(scale_y, font_h_scale)
        rx1 = max(0.004, min(0.992, rx1))
        ry1 = max(0.004, min(0.992, ry1))
        rx2 = min(0.996, rx1 + max(bw, cfg.min_box_width_px / target_w))
        ry2 = min(0.996, ry1 + max(bh, cfg.min_box_height_px / target_h))

        px1 = round(rx1 * target_w, 2)
        py1 = round(ry1 * target_h, 2)
        px2 = round(min(target_w, max(px1 + cfg.min_box_width_px, rx2 * target_w)), 2)
        py2 = round(min(target_h, max(py1 + cfg.min_box_height_px, ry2 * target_h)), 2)
        out_regs.append(PaddleRegion(idx, txt, (px1, py1, px2, py2)))

    return PaddlePage(page_index, target_w, target_h, tuple(out_regs))


def _finalize_realized_pages(
    *,
    p0_upper: list[PaddleRegion],
    p0_lower_regs: list[PaddleRegion],
    pages_c_riders: Sequence[PaddlePage],
    page_w: float,
    page_h: float,
    left_margin: float,
    cfg: RealizationConfig,
    target_a: dict[str, Any],
    target_c: dict[str, Any],
    merged_target: dict[str, Any],
    host_shipper_country: str | None,
    host_shipper_iso2: str | None,
    host_consignee_country: str | None,
    host_consignee_iso2: str | None,
    rec_a_corridor: str,
    vessel_a: str,
    doc_id: str,
    blueprint: MacroLayoutBlueprint,
    donor_ids: list[str],
    donor_record_ids: list[str] | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None,
    noise_policy: PaddleOcrBoxNoisePolicy | None,
    extra_leak_check: tuple[list[PaddleRegion], dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """Apply rider-page alignment, literal rewriting, jitter, and multi-page Gate-0/B checks."""
    aligned_riders: list[PaddlePage] = []
    for p_idx, rider in enumerate(pages_c_riders, start=1):
        aligned = _align_rider_page_to_page0(
            rider,
            page_index=p_idx,
            target_w=page_w,
            target_h=page_h,
            target_left_margin=left_margin,
            cfg=cfg,
        )
        if aligned is None:
            return None
        aligned_riders.append(aligned)

    lower_and_rider_pages = [
        PaddlePage(0, page_w, page_h, tuple(p0_lower_regs)),
        *aligned_riders,
    ]

    if _lower_has_donor_party_leak(lower_and_rider_pages, target_c.get("parties") or {}):
        return None
    if extra_leak_check is not None:
        leak_regs, leak_parties = extra_leak_check
        leak_page = PaddlePage(0, page_w, page_h, tuple(leak_regs))
        if _lower_has_donor_party_leak([leak_page], leak_parties):
            return None

    tr_a = target_a.get("transport") or {}
    tr_c = target_c.get("transport") or {}
    route_a = target_a.get("route") or {}
    route_c = target_c.get("route") or {}
    host_bl = str(merged_target.get("billOfLadingNumber") or "")
    donor_bl = str(target_c.get("billOfLadingNumber") or "")
    host_booking = str(merged_target.get("bookingNumber") or "")
    pol_a = str((route_a.get("portOfLoading") or {}).get("name") or "")
    pol_c = str((route_c.get("portOfLoading") or {}).get("name") or "")
    pod_a = str((route_a.get("portOfDischarge") or {}).get("name") or "")
    pod_c = str((route_c.get("portOfDischarge") or {}).get("name") or "")
    del_a = str((route_a.get("placeOfDelivery") or {}).get("name") or "")
    del_c = str((route_c.get("placeOfDelivery") or {}).get("name") or "")
    por_a = str((route_a.get("placeOfReceipt") or {}).get("name") or "")
    por_c = str((route_c.get("placeOfReceipt") or {}).get("name") or "")
    fd_a = str((route_a.get("finalDestination") or {}).get("name") or "")
    fd_c = str((route_c.get("finalDestination") or {}).get("name") or "")
    poi_c_obj = target_c.get("placeOfIssue")
    poi_c = (
        str(poi_c_obj.get("name") or "") if isinstance(poi_c_obj, dict) else str(poi_c_obj or "")
    )
    protected_lits: list[str] = []
    for role in ("deliveryAgent", "forwardingAgent"):
        p_obj = (merged_target.get("parties") or {}).get(role)
        if isinstance(p_obj, dict):
            for fk in ("name", "addressLine"):
                if p_obj.get(fk):
                    protected_lits.append(str(p_obj[fk]))

    lower_and_rider_pages = _rewrite_stale_literals(
        lower_and_rider_pages,
        replacements=[
            (donor_bl, host_bl),
            (str(target_c.get("bookingNumber") or ""), host_booking),
            (str(tr_c.get("vesselName") or ""), str(tr_a.get("vesselName") or "")),
            (str(tr_c.get("voyageNumber") or ""), str(tr_a.get("voyageNumber") or "")),
        ],
        host_bl=host_bl or None,
        donor_bl=donor_bl or None,
        host_shipper_country=host_shipper_country,
        host_shipper_iso2=host_shipper_iso2,
        host_consignee_country=host_consignee_country,
        host_consignee_iso2=host_consignee_iso2,
        donor_pol=pol_c or None,
        host_pol=pol_a or None,
        donor_pod=pod_c or None,
        host_pod=pod_a or None,
        donor_place_of_delivery=del_c or None,
        host_place_of_delivery=del_a or None,
        donor_place_of_receipt=por_c or None,
        host_place_of_receipt=por_a or None,
        donor_final_destination=fd_c or None,
        host_final_destination=fd_a or None,
        lower_place_of_issue=poi_c or None,
        protected_literals=protected_lits,
    )
    if cfg.reject_lower_route_leak and has_lower_route_leak(
        lower_and_rider_pages[0].regions,
        page_h=page_h,
        donor_route=route_c,
        host_route=route_a,
        lower_place_of_issue=poi_c or None,
    ):
        return None
    # Fail closed if Host A omits billOfLadingNumber or vesselName while Donor C's literal remains
    # unrewritable on lower/rider pages (prevents hallucinated B/L or vessel against empty GT).
    donor_bl_s = donor_bl.strip()
    if not host_bl and len(_norm_alnum(donor_bl_s)) >= 6:
        bl_pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(donor_bl_s)}(?![A-Za-z0-9])", re.I)
        if any(
            bl_pat.search(r.text)
            and not _TAX_OR_ACID_LINE_RE.search(r.text)
            for pg in lower_and_rider_pages
            for r in pg.regions
        ):
            return None
    vessel_c_s = str(tr_c.get("vesselName") or "").strip()
    if (
        not vessel_a
        and len(vessel_c_s) >= 5
        and vessel_c_s.upper() not in _GENERIC_VESSEL_WORDS
    ):
        ves_pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(vessel_c_s)}(?![A-Za-z0-9])", re.I)
        if any(ves_pat.search(r.text) for pg in lower_and_rider_pages for r in pg.regions):
            return None
    voy_a_s = str(tr_a.get("voyageNumber") or "").strip()
    voy_c_s = str(tr_c.get("voyageNumber") or "").strip()
    if not voy_a_s and (
        len(voy_c_s) >= 5
        or (
            len(voy_c_s) == 4
            and any(ch.isdigit() for ch in voy_c_s)
            and any(ch.isalpha() for ch in voy_c_s)
        )
    ):
        voy_pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(voy_c_s)}(?![A-Za-z0-9])", re.I)
        if any(voy_pat.search(r.text) for pg in lower_and_rider_pages[1:] for r in pg.regions):
            return None
    pod_c_s = pod_c.strip()
    if not pod_a and len(pod_c_s) >= 4:
        pod_pat = re.compile(rf"(?<![A-Za-z0-9]){re.escape(pod_c_s)}(?![A-Za-z0-9])", re.I)
        if any(pod_pat.search(r.text) for pg in lower_and_rider_pages[1:] for r in pg.regions):
            return None
    if _has_ungrounded_place_of_issue_country(lower_and_rider_pages, merged_target):
        return None

    # Fail-closed realized upper-OCR guards for R34 `numberOfOriginals` & unrewritable country.
    upper_blob = " ".join(r.text for r in p0_upper)
    merged_orig = merged_target.get("numberOfOriginals")
    if _WAYBILL_BANNER_RE.search(upper_blob) and merged_orig not in (None, 0):
        return None
    if _UPPER_ORIG_BOX_RE.search(upper_blob) and merged_orig is None:
        return None
    if not host_shipper_iso2:
        upper_norm = _norm_alnum(upper_blob)
        for pg in lower_and_rider_pages:
            for r in pg.regions:
                m_exp = _EXPORTER_COUNTRY_NAME_RE.search(r.text)
                if m_exp:
                    val = m_exp.group(2).strip()
                    if val.upper() not in ("NOT SPECIFIED", "N/A", "NONE", "UNKNOWN"):
                        val_norm = _norm_alnum(val)
                        if len(val_norm) >= 3 and val_norm not in upper_norm:
                            return None

    p0_all = rectangle_order(p0_upper + list(lower_and_rider_pages[0].regions))
    rider_pages = [
        PaddlePage(
            p.index,
            p.width,
            p.height,
            tuple(rectangle_order(list(p.regions))),
        )
        for p in lower_and_rider_pages[1:]
    ]
    pages_tuple: tuple[PaddlePage, ...] = (
        PaddlePage(0, page_w, page_h, tuple(p0_all)),
        *rider_pages,
    )
    validate(pages_tuple)

    noise_receipt = None
    if noise_policy is not None:
        pages_tuple, noise_receipt = apply_paddle_ocr_box_noise(
            pages_tuple, policy=noise_policy, identity=doc_id
        )
    jitter_receipt = None
    if jitter_policy is not None:
        pages_tuple, jitter_receipt = apply_paddle_layout_jitter(
            pages_tuple, policy=jitter_policy, identity=doc_id
        )

    # === Built-in Fail-Closed Gate B & Gate 0 Purity Guards (ALL Pages 0..N-1) ===
    if (
        any(has_severe_box_collision(p) for p in pages_tuple)
        or has_duplicate_cargo_header(pages_tuple[0])
        or has_rider_bl_conflict(pages_tuple, host_bl)
        or has_exporter_country_conflict(pages_tuple, host_shipper_iso2)
    ):
        return None

    full_text = " ".join(r.text for p in pages_tuple for r in p.regions)
    if len(_detect_brands(full_text, exclude_vessel=vessel_a)) >= 2:
        return None
    if rec_a_corridor != "egypt" and _EGYPT_CORRIDOR_RE.search(full_text):
        return None
    neg = str(merged_target.get("negotiability") or "")
    if neg == "negotiable" and _NON_NEG_FOOTER_RE.search(full_text):
        return None
    if (
        neg == "non_negotiable"
        and _EXPLICIT_NEG_FOOTER_RE.search(full_text)
        and not _NON_NEG_FOOTER_RE.search(full_text)
    ):
        return None
    # Fail-closed guard: explicit Sea Waybill title cannot pair with positive numberOfOriginals.
    orig_count = merged_target.get("numberOfOriginals")
    if isinstance(orig_count, int) and orig_count > 0 and _NON_NEG_FOOTER_RE.search(full_text):
        return None

    raw_text = serialize(pages_tuple, geometry="none")
    if verify_target_grounding(raw_text, merged_target):
        return None
    if cfg.require_grounded_countries and has_ungrounded_target_countries(
        raw_text, merged_target
    ):
        return None

    if blueprint.label_source == "generated_dit_flow":
        gen_tag = "macro_layout_dit_flow"
    elif blueprint.label_source == "inpainted_dit_flow":
        gen_tag = "macro_layout_inpaint_flow"
    elif blueprint.label_source == "flowedit_dit_flow":
        gen_tag = "macro_layout_flowedit_flow"
    elif blueprint.label_source == "generated_flow":
        gen_tag = "macro_layout_flow"
    else:
        gen_tag = "macro_layout_cvae"
    out_rec: dict[str, Any] = {
        "documentId": doc_id,
        "sourceDocumentId": f"{gen_tag}_{blueprint.blueprint_id}",
        "generator": gen_tag,
        "generatorMode": gen_tag,
        "upperTopology": blueprint.upper_topology,
        "macroBlueprintId": blueprint.blueprint_id,
        "donorIds": donor_ids,
        "pages": pages_to_dicts(pages_tuple),
        "joinedRawText": raw_text,
        "positionedText": serialize(pages_tuple, geometry="centroid"),
        "bboxText": serialize(pages_tuple, geometry="bbox"),
        "target": merged_target,
        "ocrNoise": noise_receipt,
        "layoutJitter": jitter_receipt,
    }
    if donor_record_ids is not None:
        out_rec["donorRecordIds"] = list(donor_record_ids)
    return out_rec


def _realize_unified_upper_attempt(
    blueprint: MacroLayoutBlueprint,
    pool: HybridTemplatePool,
    *,
    rng: random.Random,
    doc_id: str,
    cfg: RealizationConfig,
    jitter_policy: PaddleLayoutJitterPolicy | None,
    noise_policy: PaddleOcrBoxNoisePolicy | None,
    donor_uses: dict[str, int] | None = None,
    used_record_ids: set[str] | None = None,
    required_donor_c_page_bucket: PageBucket | None = None,
) -> dict[str, Any] | None:
    """2-donor `(Full Upper A, Lower C)` realization for wide/left-B/L non-quadrant topologies."""
    eff_prefer_unified = (
        cfg.prefer_unified_only_prob
        if cfg.prefer_unified_only_prob is not None
        else (0.65 if cfg.allow_quadrant_split else 0.0)
    )
    picked = _pick_compatible_unified_pair(
        blueprint,
        pool,
        rng,
        donor_uses=donor_uses,
        max_donor_uses=cfg.max_donor_uses,
        max_single_record_donor_uses=cfg.max_single_record_donor_uses,
        required_donor_c_page_bucket=required_donor_c_page_bucket,
        enforce_carrier_tier_alignment=cfg.enforce_carrier_tier_alignment,
        balance_carriers=cfg.balance_carriers,
        prefer_unified_only_prob=eff_prefer_unified,
    )
    if picked is None:
        return None
    donor_a, donor_c = picked
    rec_a = _pick_donor_record(donor_a, rng, used_record_ids)
    rec_c = _pick_donor_record(donor_c, rng, used_record_ids)

    seam_a = find_clean_seam(rec_a, config=_DEFAULT_ZONE_CFG)
    seam_c = find_clean_seam(rec_c, config=_DEFAULT_ZONE_CFG)
    if seam_a is None or seam_c is None:
        return None

    target_a = _unwrap_target(rec_a)
    target_c = _unwrap_target(rec_c)

    # Exact optional-party ownership across upper A vs lower C.
    opt_owners: dict[str, dict[str, Any] | None] = {}
    roles_a: list[str] = ["shipper", "consignee", "notifyParties"]
    roles_c: list[str] = []
    for role in ("deliveryAgent", "forwardingAgent"):
        sa = _check_party_side(rec_a, role, seam_a)
        sc = _check_party_side(rec_c, role, seam_c)
        if "ambiguous" in (sa, sc) or (sa == "upper" and sc == "lower"):
            return None
        if sa == "upper":
            opt_owners[role] = copy.deepcopy((target_a.get("parties") or {}).get(role))
            roles_a.append(role)
        elif sc == "lower":
            opt_owners[role] = copy.deepcopy((target_c.get("parties") or {}).get(role))
            roles_c.append(role)
        else:
            opt_owners[role] = None

    pages_a = pages_from_record(rec_a)
    pages_c = pages_from_record(rec_c)
    pw_a, ph_a = float(pages_a[0].width), float(pages_a[0].height)
    pw_c, ph_c = float(pages_c[0].width), float(pages_c[0].height)

    upper_a_raw = [r for r in pages_a[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph_a < seam_a]
    lower_c_raw = [r for r in pages_c[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph_c >= seam_c]
    if len(upper_a_raw) < 10 or len(lower_c_raw) < 10:
        return None
    if _upper_has_stale_cargo_residue(upper_a_raw, target_a):
        return None

    h_a = _median_box_height_norm(upper_a_raw, ph_a)
    h_c = _median_box_height_norm(lower_c_raw, ph_c)
    if not (cfg.min_font_height_ratio <= h_c / max(h_a, 1e-4) <= cfg.max_font_height_ratio):
        return None

    vessel_a = str((target_a.get("transport") or {}).get("vesselName") or "")
    vessel_c = str((target_c.get("transport") or {}).get("vesselName") or "")
    kept_a_lines = "\n".join(r.text for r in upper_a_raw)
    kept_c_lines = "\n".join(
        [*(r.text for r in lower_c_raw), *(r.text for p in pages_c[1:] for r in p.regions)]
    )
    full_a_text = str(rec_a.get("joinedRawText") or serialize(pages_a, geometry="none"))
    full_c_text = str(rec_c.get("joinedRawText") or serialize(pages_c, geometry="none"))
    if has_amputated_party_details(kept_a_lines, full_a_text, target_a.get("parties"), roles_a):
        return None
    if has_amputated_party_details(kept_c_lines, full_c_text, target_c.get("parties"), roles_c):
        return None
    if cfg.require_optional_party_header_anchor:
        lower_c_all = [*lower_c_raw, *(r for p in pages_c[1:] for r in p.regions)]
        for role in ("deliveryAgent", "forwardingAgent"):
            if role in roles_a and has_unanchored_optional_party(
                upper_a_raw, opt_owners.get(role), role=role
            ):
                return None
            if role in roles_c and has_unanchored_optional_party(
                lower_c_all, opt_owners.get(role), role=role
            ):
                return None
    blob_a = " ".join(r.text for r in upper_a_raw)
    blob_c = (
        " ".join(r.text for r in lower_c_raw)
        + " "
        + " ".join(r.text for p in pages_c[1:] for r in p.regions)
    )
    if _upper_freight_conflict(blob_a, target_c):
        return None

    merged_target = _merge_canonical_target(
        target_a,
        target_a,
        target_c,
        opt_owners,
        donor_svc_inputs=[
            (target_a.get("serviceMode"), kept_a_lines, full_a_text),
            (target_c.get("serviceMode"), kept_c_lines, full_c_text),
        ],
        donor_orig_inputs=[
            (target_a.get("numberOfOriginals"), kept_a_lines, full_a_text),
            (target_c.get("numberOfOriginals"), kept_c_lines, full_c_text),
        ],
        header_text=kept_a_lines,
        kept_c=kept_c_lines,
        full_c=full_c_text,
    )
    if merged_target is None:
        return None

    brands_a = _detect_brands(blob_a, exclude_vessel=vessel_a)
    brands_c = _detect_brands(blob_c, exclude_vessel=vessel_c)
    if brands_a and brands_c and not (brands_a & brands_c):
        return None

    rec_a_corridor = _upper_destination_corridor(target_a)
    lower_has_egypt = bool(_EGYPT_CORRIDOR_RE.search(blob_c))
    lower_has_uae = bool(_UAE_CORRIDOR_RE.search(blob_c))
    if lower_has_egypt and rec_a_corridor != "egypt":
        return None
    if lower_has_uae and rec_a_corridor == "egypt" and not lower_has_egypt:
        return None

    host_shipper_country, host_shipper_iso2 = _resolve_party_country(target_a, "shipper")
    host_consignee_country, host_consignee_iso2 = _resolve_party_country(target_a, "consignee")
    if (_EXPORTER_COUNTRY_CODE_RE.search(blob_c) or _EXPORTER_COUNTRY_NAME_RE.search(blob_c)) and (
        host_shipper_country is None or host_shipper_iso2 is None
    ):
        return None
    if _CONSIGNEE_VAT_COUNTRY_RE.search(blob_c) and (
        host_consignee_country is None or host_consignee_iso2 is None
    ):
        return None

    # === Blueprint-Guided 2-Donor Unified-Upper Realization ===
    tz = blueprint.zones
    page_w = 1654.0
    aspect = float(max(0.64, min(0.86, blueprint.page_aspect_ratio)))
    page_h = round(page_w / aspect, 1)
    left_margin = float(max(0.016, min(0.055, tz["shipper"].x1)))
    right_margin = float(max(0.935, min(0.984, max(tz["bl_number"].x2, 0.945))))
    gap = cfg.zone_gap_norm

    upper_items = _regions_to_norm_items(upper_a_raw, pw_a, ph_a)
    lower_items = _regions_to_norm_items(lower_c_raw, pw_c, ph_c)
    u_nat = max(b[3] for b, _ in upper_items) - min(b[1] for b, _ in upper_items)
    c_lower_nat = max(b[3] for b, _ in lower_items) - min(b[1] for b, _ in lower_items)

    max_seam_allowed = min(0.60, 0.982 - c_lower_nat * cfg.min_spacing_y_scale)
    top_y = float(max(0.012, min(0.040, min(b[1] for b, _ in upper_items))))
    u_avail = max_seam_allowed - top_y - gap * 1.4
    if u_avail < u_nat * cfg.min_spacing_y_scale:
        return None
    u_y_scale = min(1.0, u_avail / max(u_nat, 0.05)) if u_nat > u_avail else 1.0

    upper_placed = _place_atomic_block(
        upper_items,
        tz["shipper"],
        y_start_norm=top_y,
        x_min_norm=left_margin,
        x_max_norm=right_margin,
        y_spacing_scale=u_y_scale,
        page_w=page_w,
        page_h=page_h,
        cfg=cfg,
        reserved_rects=(),
    )
    if upper_placed is None:
        return None
    p0_upper, upper_end = upper_placed

    min_lower_y = upper_end + gap * 1.4
    desired_seam = max(min_lower_y, min(blueprint.row_hints.seam_y, min_lower_y + 0.035))
    lower_start_y = (
        desired_seam
        if (desired_seam + c_lower_nat * cfg.min_spacing_y_scale <= 0.978)
        else min_lower_y
    )
    lower_placed = _place_unified_lower_frame(
        lower_items=lower_items,
        blueprint=blueprint,
        start_y_norm=lower_start_y,
        x_min_norm=left_margin,
        x_max_norm=right_margin,
        page_w=page_w,
        page_h=page_h,
        cfg=cfg,
    )
    if lower_placed is None:
        return None
    p0_lower_regs, _ = lower_placed

    return _finalize_realized_pages(
        p0_upper=p0_upper,
        p0_lower_regs=p0_lower_regs,
        pages_c_riders=pages_c[1:],
        page_w=page_w,
        page_h=page_h,
        left_margin=left_margin,
        cfg=cfg,
        target_a=target_a,
        target_c=target_c,
        merged_target=merged_target,
        host_shipper_country=host_shipper_country,
        host_shipper_iso2=host_shipper_iso2,
        host_consignee_country=host_consignee_country,
        host_consignee_iso2=host_consignee_iso2,
        rec_a_corridor=rec_a_corridor,
        vessel_a=vessel_a,
        doc_id=doc_id,
        blueprint=blueprint,
        donor_ids=[donor_a.template_id, donor_c.template_id],
        donor_record_ids=[
            str(rec_a.get("documentId") or ""),
            str(rec_c.get("documentId") or ""),
        ],
        jitter_policy=jitter_policy,
        noise_policy=noise_policy,
    )


def _realize_quadrant_split_attempt(
    blueprint: MacroLayoutBlueprint,
    pool: HybridTemplatePool,
    *,
    rng: random.Random,
    doc_id: str,
    cfg: RealizationConfig,
    jitter_policy: PaddleLayoutJitterPolicy | None,
    noise_policy: PaddleOcrBoxNoisePolicy | None,
    donor_uses: dict[str, int] | None = None,
    used_record_ids: set[str] | None = None,
    required_donor_c_page_bucket: PageBucket | None = None,
) -> dict[str, Any] | None:
    """3-donor `(Left+Route A, Banner+Right/BL B, Lower C)` realization with shared baselines."""
    picked = _pick_compatible_quadrant_donors(
        blueprint,
        pool,
        rng,
        donor_uses=donor_uses,
        max_donor_uses=cfg.max_donor_uses,
        max_single_record_donor_uses=cfg.max_single_record_donor_uses,
        required_donor_c_page_bucket=required_donor_c_page_bucket,
        enforce_carrier_tier_alignment=cfg.enforce_carrier_tier_alignment,
        balance_carriers=cfg.balance_carriers,
    )
    if picked is None:
        return None
    donor_a, donor_b, donor_c = picked
    rec_a = _pick_donor_record(donor_a, rng, used_record_ids)
    rec_b = _pick_donor_record(donor_b, rng, used_record_ids)
    rec_c = _pick_donor_record(donor_c, rng, used_record_ids)

    geom_a = find_clean_quadrant(rec_a, config=_DEFAULT_QUAD_CFG)
    geom_b = find_clean_quadrant(rec_b, config=_DEFAULT_QUAD_CFG)
    seam_c = find_clean_seam(rec_c, config=_DEFAULT_ZONE_CFG)
    if geom_a is None or geom_b is None or seam_c is None:
        return None

    geom_c_proxy = QuadrantGeometry(
        seam_y=seam_c, route_y1=seam_c * 0.7, x_gutter=0.5, banner_cutoff_y=0.065
    )
    opt_owners: dict[str, dict[str, Any] | None] = {}
    roles_a: list[str] = ["shipper", "consignee", "notifyParties"]
    roles_b: list[str] = []
    roles_c: list[str] = []
    target_a = _unwrap_target(rec_a)
    target_b = _unwrap_target(rec_b)
    target_c = _unwrap_target(rec_c)
    for role in ("deliveryAgent", "forwardingAgent"):
        qa = _party_quadrant(rec_a, role, geom_a)
        qb = _party_quadrant(rec_b, role, geom_b)
        qc = _party_quadrant(rec_c, role, geom_c_proxy)
        if "ambiguous" in (qa, qb, qc) or qa == "upper_right":
            return None
        kept: list[tuple[str, dict[str, Any]]] = []
        if qa in ("upper_left", "route_band"):
            kept.append(("a", copy.deepcopy((target_a.get("parties") or {})[role])))
        if qb == "upper_right":
            kept.append(("b", copy.deepcopy((target_b.get("parties") or {})[role])))
        if qc == "lower":
            kept.append(("c", copy.deepcopy((target_c.get("parties") or {})[role])))
        if len(kept) > 1:
            return None
        if kept:
            src, val = kept[0]
            opt_owners[role] = val
            if src == "a":
                roles_a.append(role)
            elif src == "b":
                roles_b.append(role)
            else:
                roles_c.append(role)
        else:
            opt_owners[role] = None

    if target_a.get("negotiability") != target_b.get("negotiability"):
        return None

    pages_a = pages_from_record(rec_a)
    pages_b = pages_from_record(rec_b)
    pages_c = pages_from_record(rec_c)
    pw_a, ph_a = float(pages_a[0].width), float(pages_a[0].height)
    pw_b, ph_b = float(pages_b[0].width), float(pages_b[0].height)
    pw_c, ph_c = float(pages_c[0].width), float(pages_c[0].height)

    _, left_a_raw, _, route_a_raw = _split_upper_quadrants(pages_a[0], geom_a)
    banner_b_raw, _, right_b_raw, _ = _split_upper_quadrants(pages_b[0], geom_b)
    lower_c_raw = [r for r in pages_c[0].regions if (r.box[1] + r.box[3]) * 0.5 / ph_c >= seam_c]
    if len(left_a_raw) < 5 or len(right_b_raw) < 3 or len(route_a_raw) < 3 or len(lower_c_raw) < 10:
        return None

    if _upper_has_stale_cargo_residue(left_a_raw + route_a_raw, target_a):
        return None
    if _upper_has_stale_cargo_residue(banner_b_raw + right_b_raw, target_b):
        return None

    h_a = _median_box_height_norm(left_a_raw + route_a_raw, ph_a)
    h_b = _median_box_height_norm(right_b_raw, ph_b)
    h_c = _median_box_height_norm(lower_c_raw, ph_c)
    if not (cfg.min_font_height_ratio <= h_b / max(h_a, 1e-4) <= cfg.max_font_height_ratio):
        return None
    if not (cfg.min_font_height_ratio <= h_c / max(h_a, 1e-4) <= cfg.max_font_height_ratio):
        return None

    vessel_a = str((target_a.get("transport") or {}).get("vesselName") or "")
    vessel_b = str((target_b.get("transport") or {}).get("vesselName") or "")
    vessel_c = str((target_c.get("transport") or {}).get("vesselName") or "")
    kept_a_lines = "\n".join(r.text for r in left_a_raw + route_a_raw)
    kept_b_lines = "\n".join(r.text for r in banner_b_raw + right_b_raw)
    kept_c_lines = "\n".join(
        [*(r.text for r in lower_c_raw), *(r.text for p in pages_c[1:] for r in p.regions)]
    )
    full_a_text = str(rec_a.get("joinedRawText") or serialize(pages_a, geometry="none"))
    full_b_text = str(rec_b.get("joinedRawText") or serialize(pages_b, geometry="none"))
    full_c_text = str(rec_c.get("joinedRawText") or serialize(pages_c, geometry="none"))
    if has_amputated_party_details(kept_a_lines, full_a_text, target_a.get("parties"), roles_a):
        return None
    if has_amputated_party_details(kept_b_lines, full_b_text, target_b.get("parties"), roles_b):
        return None
    if has_amputated_party_details(kept_c_lines, full_c_text, target_c.get("parties"), roles_c):
        return None
    if cfg.reject_right_column_address_leak and has_unowned_right_column_address_leak(
        right_b_raw, opt_owners
    ):
        return None
    if cfg.require_optional_party_header_anchor:
        upper_left_all = left_a_raw + route_a_raw
        upper_right_all = banner_b_raw + right_b_raw
        lower_c_all = [*lower_c_raw, *(r for p in pages_c[1:] for r in p.regions)]
        for role in ("deliveryAgent", "forwardingAgent"):
            if role in roles_a and has_unanchored_optional_party(
                upper_left_all, opt_owners.get(role), role=role
            ):
                return None
            if role in roles_b and has_unanchored_optional_party(
                upper_right_all, opt_owners.get(role), role=role
            ):
                return None
            if role in roles_c and has_unanchored_optional_party(
                lower_c_all, opt_owners.get(role), role=role
            ):
                return None
    blob_a = " ".join(r.text for r in left_a_raw + route_a_raw)
    blob_b = " ".join(r.text for r in banner_b_raw + right_b_raw)
    blob_c = (
        " ".join(r.text for r in lower_c_raw)
        + " "
        + " ".join(r.text for p in pages_c[1:] for r in p.regions)
    )
    if _upper_freight_conflict(blob_a + " " + blob_b, target_c):
        return None

    merged_target = _merge_canonical_target(
        target_a,
        target_b,
        target_c,
        opt_owners,
        donor_svc_inputs=[
            (target_a.get("serviceMode"), kept_a_lines, full_a_text),
            (target_b.get("serviceMode"), kept_b_lines, full_b_text),
            (target_c.get("serviceMode"), kept_c_lines, full_c_text),
        ],
        donor_orig_inputs=[
            (target_a.get("numberOfOriginals"), kept_a_lines, full_a_text),
            (target_b.get("numberOfOriginals"), kept_b_lines, full_b_text),
            (target_c.get("numberOfOriginals"), kept_c_lines, full_c_text),
        ],
        header_text=kept_b_lines + "\n" + kept_a_lines,
        kept_c=kept_c_lines,
        full_c=full_c_text,
    )
    if merged_target is None:
        return None

    brand_sets = [
        bs
        for bs in (
            _detect_brands(blob_a, exclude_vessel=vessel_a),
            _detect_brands(blob_b, exclude_vessel=vessel_b),
            _detect_brands(blob_c, exclude_vessel=vessel_c),
        )
        if bs
    ]
    if len(brand_sets) >= 2 and not set.intersection(*brand_sets):
        return None

    rec_a_corridor = _upper_destination_corridor(target_a)
    lower_has_egypt = bool(_EGYPT_CORRIDOR_RE.search(blob_c)) or bool(
        _EGYPT_CORRIDOR_RE.search(blob_b)
    )
    lower_has_uae = bool(_UAE_CORRIDOR_RE.search(blob_c))
    if lower_has_egypt and rec_a_corridor != "egypt":
        return None
    if lower_has_uae and rec_a_corridor == "egypt" and not lower_has_egypt:
        return None

    host_shipper_country, host_shipper_iso2 = _resolve_party_country(target_a, "shipper")
    host_consignee_country, host_consignee_iso2 = _resolve_party_country(target_a, "consignee")
    if (_EXPORTER_COUNTRY_CODE_RE.search(blob_c) or _EXPORTER_COUNTRY_NAME_RE.search(blob_c)) and (
        host_shipper_country is None or host_shipper_iso2 is None
    ):
        return None
    if _CONSIGNEE_VAT_COUNTRY_RE.search(blob_c) and (
        host_consignee_country is None or host_consignee_iso2 is None
    ):
        return None

    # === Blueprint-Guided Quadrant-Split Placement with Shared Upper Baselines ===
    tz = blueprint.zones
    page_w = 1654.0
    aspect = float(max(0.64, min(0.86, blueprint.page_aspect_ratio)))
    page_h = round(page_w / aspect, 1)
    gutter_x = float(max(0.43, min(0.58, blueprint.row_hints.gutter_x)))
    left_margin = float(max(0.016, min(0.055, tz["shipper"].x1)))
    right_margin = float(max(0.935, min(0.984, max(tz["bl_number"].x2, 0.945))))
    gap = cfg.zone_gap_norm

    reserved_rects: list[tuple[float, float, float, float]] = []
    if blueprint.aux_slots.logo_rect is not None:
        reserved_rects.append(blueprint.aux_slots.logo_rect)

    banner_items = _regions_to_norm_items(banner_b_raw, pw_b, ph_b)
    left_items = _regions_to_norm_items(left_a_raw, pw_a, ph_a)
    right_items = _regions_to_norm_items(right_b_raw, pw_b, ph_b)
    route_items = _regions_to_norm_items(route_a_raw, pw_a, ph_a)
    lower_items = _regions_to_norm_items(lower_c_raw, pw_c, ph_c)

    p0_upper: list[PaddleRegion] = []
    left_y = 0.016
    right_y = 0.016

    if banner_items:
        hb_placed = _place_atomic_block(
            banner_items,
            tz["header_banner"],
            y_start_norm=max(0.012, min(0.036, tz["header_banner"].y1)),
            x_min_norm=left_margin,
            x_max_norm=right_margin,
            allow_align=True,
            page_w=page_w,
            page_h=page_h,
            cfg=cfg,
            reserved_rects=reserved_rects,
        )
        if hb_placed is None:
            return None
        hb_regs, hb_end = hb_placed
        p0_upper.extend(hb_regs)
        if hb_regs:
            if min(r.box[0] / page_w for r in hb_regs) < gutter_x:
                left_y = max(left_y, hb_end + gap)
            if max(r.box[2] / page_w for r in hb_regs) > gutter_x:
                right_y = max(right_y, hb_end + gap)

    c_lower_nat = max(b[3] for b, _ in lower_items) - min(b[1] for b, _ in lower_items)
    route_nat = max(b[3] for b, _ in route_items) - min(b[1] for b, _ in route_items)
    left_nat = max(b[3] for b, _ in left_items) - min(b[1] for b, _ in left_items)
    right_nat = max(b[3] for b, _ in right_items) - min(b[1] for b, _ in right_items)

    max_seam_allowed = min(0.60, 0.982 - c_lower_nat * cfg.min_spacing_y_scale)
    party_max_y = max_seam_allowed - route_nat * cfg.min_spacing_y_scale - 2.0 * gap
    col_top = max(left_y, right_y)
    if party_max_y - col_top < 0.14:
        return None

    # Shared unified vertical compression across left & right upper columns keeps baselines synced!
    left_avail = party_max_y - col_top
    right_avail = party_max_y - col_top
    if (
        left_nat * cfg.min_spacing_y_scale > left_avail
        or right_nat * cfg.min_spacing_y_scale > right_avail
    ):
        return None
    left_y_scale = min(1.0, left_avail / max(left_nat, 0.04)) if left_nat > left_avail else 1.0
    right_y_scale = min(1.0, right_avail / max(right_nat, 0.04)) if right_nat > right_avail else 1.0
    shared_upper_y_scale = max(cfg.min_spacing_y_scale, min(left_y_scale, right_y_scale))

    left_slack = max(0.0, left_avail - left_nat * shared_upper_y_scale)
    left_start = col_top + min(0.4 * left_slack, max(0.0, tz["shipper"].y1 - col_top))

    # Snap right_start to left_start (or exact integer multiple of left row pitch for mid_right)
    # so cross-column OCR rows preserve authentic horizontal baseline alignment (`same_line_rate`).
    right_slack = max(0.0, right_avail - right_nat * shared_upper_y_scale)
    left_pitch = _estimate_median_row_pitch(left_items) * shared_upper_y_scale
    if blueprint.aux_slots.bl_placement == "mid_right" and right_slack >= left_pitch:
        raw_shift = min(0.55 * right_slack, max(0.0, tz["bl_number"].y1 - left_start))
        n_rows = max(0, round(raw_shift / max(left_pitch, 0.010)))
        right_start = min(col_top + right_slack, left_start + n_rows * left_pitch)
    else:
        right_start = min(col_top + right_slack, left_start)

    left_placed = _place_atomic_block(
        left_items,
        tz["shipper"],
        y_start_norm=left_start,
        x_min_norm=left_margin,
        x_max_norm=gutter_x - 0.008,
        y_spacing_scale=shared_upper_y_scale,
        page_w=page_w,
        page_h=page_h,
        cfg=cfg,
        reserved_rects=reserved_rects,
    )
    if left_placed is None:
        return None
    left_regs, left_end = left_placed
    p0_upper.extend(left_regs)

    right_placed = _place_atomic_block(
        right_items,
        tz["bl_number"],
        y_start_norm=right_start,
        x_min_norm=gutter_x + 0.008,
        x_max_norm=right_margin,
        y_spacing_scale=shared_upper_y_scale,
        page_w=page_w,
        page_h=page_h,
        cfg=cfg,
        reserved_rects=reserved_rects,
    )
    if right_placed is None:
        return None
    right_regs, right_end = right_placed
    p0_upper.extend(right_regs)

    route_start = max(left_end, right_end) + gap
    route_avail = max_seam_allowed - route_start - gap
    if route_avail < route_nat * cfg.min_spacing_y_scale:
        return None
    route_y_scale = min(1.0, route_avail / max(route_nat, 0.03)) if route_nat > route_avail else 1.0
    route_placed = _place_atomic_block(
        route_items,
        tz["route_vessel"],
        y_start_norm=route_start,
        x_min_norm=left_margin,
        x_max_norm=right_margin,
        y_spacing_scale=route_y_scale,
        page_w=page_w,
        page_h=page_h,
        cfg=cfg,
        reserved_rects=(),
    )
    if route_placed is None:
        return None
    route_regs, route_end = route_placed
    p0_upper.extend(route_regs)

    min_lower_y = route_end + gap * 1.4
    desired_seam = max(min_lower_y, min(blueprint.row_hints.seam_y, min_lower_y + 0.035))
    lower_start_y = (
        desired_seam
        if (desired_seam + c_lower_nat * cfg.min_spacing_y_scale <= 0.978)
        else min_lower_y
    )
    lower_placed = _place_unified_lower_frame(
        lower_items=lower_items,
        blueprint=blueprint,
        start_y_norm=lower_start_y,
        x_min_norm=left_margin,
        x_max_norm=right_margin,
        page_w=page_w,
        page_h=page_h,
        cfg=cfg,
    )
    if lower_placed is None:
        return None
    p0_lower_regs, _ = lower_placed

    extra_leak = (
        (right_regs, target_b.get("parties") or {})
        if donor_b.template_id != donor_a.template_id
        else None
    )
    return _finalize_realized_pages(
        p0_upper=p0_upper,
        p0_lower_regs=p0_lower_regs,
        pages_c_riders=pages_c[1:],
        page_w=page_w,
        page_h=page_h,
        left_margin=left_margin,
        cfg=cfg,
        target_a=target_a,
        target_c=target_c,
        merged_target=merged_target,
        host_shipper_country=host_shipper_country,
        host_shipper_iso2=host_shipper_iso2,
        host_consignee_country=host_consignee_country,
        host_consignee_iso2=host_consignee_iso2,
        rec_a_corridor=rec_a_corridor,
        vessel_a=vessel_a,
        doc_id=doc_id,
        blueprint=blueprint,
        donor_ids=[donor_a.template_id, donor_b.template_id, donor_c.template_id],
        donor_record_ids=[
            str(rec_a.get("documentId") or ""),
            str(rec_b.get("documentId") or ""),
            str(rec_c.get("documentId") or ""),
        ],
        jitter_policy=jitter_policy,
        noise_policy=noise_policy,
        extra_leak_check=extra_leak,
    )


def realize_macro_blueprint(
    blueprint: MacroLayoutBlueprint,
    pool: HybridTemplatePool,
    *,
    rng: random.Random,
    sample_id: str | None = None,
    config: RealizationConfig | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
    noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    donor_uses: dict[str, int] | None = None,
    used_record_ids: set[str] | None = None,
    required_donor_c_page_bucket: PageBucket | None = None,
) -> dict[str, Any] | None:
    """Realize a `MacroLayoutBlueprint` into a Gate-0 & Gate-B verified synthetic OCR record."""
    cfg = config or RealizationConfig()
    doc_id = sample_id or f"macro_{blueprint.blueprint_id}"
    use_unified = cfg.enable_unified_upper_topology and (
        not cfg.allow_quadrant_split or blueprint.upper_topology == "unified_upper"
    )
    eff_bp = (
        blueprint.model_copy(update={"upper_topology": "unified_upper"})
        if use_unified and blueprint.upper_topology != "unified_upper"
        else blueprint
    )

    for _attempt in range(cfg.max_attempts_per_blueprint):
        if use_unified:
            rec = _realize_unified_upper_attempt(
                eff_bp,
                pool,
                rng=rng,
                doc_id=doc_id,
                cfg=cfg,
                jitter_policy=jitter_policy,
                noise_policy=noise_policy,
                donor_uses=donor_uses,
                used_record_ids=used_record_ids,
                required_donor_c_page_bucket=required_donor_c_page_bucket,
            )
        else:
            rec = _realize_quadrant_split_attempt(
                eff_bp,
                pool,
                rng=rng,
                doc_id=doc_id,
                cfg=cfg,
                jitter_policy=jitter_policy,
                noise_policy=noise_policy,
                donor_uses=donor_uses,
                used_record_ids=used_record_ids,
                required_donor_c_page_bucket=required_donor_c_page_bucket,
            )
        if rec is not None:
            return rec
    return None


def realize_blueprint_batch(
    blueprints: list[MacroLayoutBlueprint],
    pool: HybridTemplatePool,
    *,
    seed: int = 3561,
    config: RealizationConfig | None = None,
    jitter_policy: PaddleLayoutJitterPolicy | None = None,
    noise_policy: PaddleOcrBoxNoisePolicy | None = None,
    donor_uses: dict[str, int] | None = None,
    used_record_ids: set[str] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Realize `MacroLayoutBlueprint`s and report acceptance, page-bucket, and donor telemetry."""
    rng = random.Random(seed)
    realized: list[dict[str, Any]] = []
    topo_counts: dict[str, int] = {"quadrant_split": 0, "unified_upper": 0}
    page_counts: dict[str, int] = {"1_page": 0, "2_page": 0, "3plus_page": 0}
    active_donor_uses = donor_uses if donor_uses is not None else {}
    active_used_records = used_record_ids if used_record_ids is not None else set()
    for bp in blueprints:
        rec = realize_macro_blueprint(
            bp,
            pool,
            rng=rng,
            sample_id=f"macro_{bp.blueprint_id}",
            config=config,
            jitter_policy=jitter_policy,
            noise_policy=noise_policy,
            donor_uses=active_donor_uses,
            used_record_ids=active_used_records,
        )
        if rec is not None:
            realized.append(rec)
            topo = str(rec.get("upperTopology") or "quadrant_split")
            topo_counts[topo] = topo_counts.get(topo, 0) + 1
            n_pg = len(rec.get("pages") or [])
            pb = "1_page" if n_pg <= 1 else ("2_page" if n_pg == 2 else "3plus_page")
            page_counts[pb] = page_counts.get(pb, 0) + 1
            for did in set(rec.get("donorIds") or ()):
                active_donor_uses[str(did)] = active_donor_uses.get(str(did), 0) + 1
            for rid in rec.get("donorRecordIds") or ():
                if rid:
                    active_used_records.add(str(rid))

    stats = {
        "requested_blueprints": len(blueprints),
        "realized_docs": len(realized),
        "realize_accept_rate_pct": round(100.0 * len(realized) / max(len(blueprints), 1), 1),
        "upper_topology_dist": topo_counts,
        "page_bucket_dist": page_counts,
        "unique_donors_used": len(active_donor_uses),
        "unique_donor_records_used": len(active_used_records),
        "max_single_donor_uses": max(active_donor_uses.values()) if active_donor_uses else 0,
    }
    return realized, stats
