"""Flow-faithful typography, neighbor cell tiling, print margins, and non-ASCII helpers.

Replaces hardcoded Page-0 topology grids and fixed `[0.032, 0.968]` clamping with a
pure Flow-driven realization layer:
  - Preserves Stage-1 Flow slot coordinates, right-rail banners, route grids, margins,
    and left/right footer bimodality via minimal-displacement non-overlap projection.
  - Tiles Flow's tight OCR-text bboxes cleanly to their natural neighbor cell boundaries
    inside Flow's own page hull (`_tile_flow_slots_to_neighbors`) so ruled forms render as
    connected tables without floating postage stamps, clipped text, or empty right margins
    — with ZERO hardcoded grid overrides.
  - Honors Flow's per-slot `font_height_norm` with calibrated PP-OCRv6 cap-height physics
    (`~0.82 * CSS pt`) and realistic per-document caption/body font-scale variation.
  - Preserves Flow v5's true learned page margins with zero-mean scanner/printer jitter
    (no downward `scale_y` double-shrink!).
  - Generates authentic rotated vertical margin labels (`~13%` of Page 0s) and authentic
    international/bilingual typographic glyphs (`N°`, `°C`, `–`, European diacritics,
    optional bilingual Asia-corridor captions) strictly in non-target elements.
"""

from __future__ import annotations

import html as html_lib
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    FINE_SLOT_NAMES,
    AuxLayoutSlots,
    CargoColumnSubGrid,
    MacroLayoutBlueprint,
    MacroZoneBox,
    project_fine_slots_minimal,
)

_UPPER_BAND_SLOTS: frozenset[str] = frozenset(
    {
        "header_banner",
        "bl_number",
        "booking_export_ref",
        "shipper",
        "consignee",
        "notify",
        "forwarding_agent",
        "delivery_agent",
        "pre_carriage",
        "place_of_receipt",
        "vessel_voyage",
        "port_of_loading",
        "port_of_discharge",
        "place_of_delivery",
    }
)

_FOOTER_BAND_SLOTS: frozenset[str] = frozenset(
    {
        "freight_terms",
        "declared_totals",
        "place_of_issue",
        "issue_sob_date",
        "signature_stamp",
    }
)

_MIN_READABLE_H: dict[str, float] = {
    "header_banner": 0.032,
    "shipper": 0.062,
    "consignee": 0.058,
    "notify": 0.048,
    "booking_export_ref": 0.028,
    "bl_number": 0.030,
    "delivery_agent": 0.056,
    "forwarding_agent": 0.048,
    "pre_carriage": 0.024,
    "place_of_receipt": 0.026,
    "vessel_voyage": 0.028,
    "port_of_loading": 0.026,
    "port_of_discharge": 0.026,
    "place_of_delivery": 0.026,
    "freight_terms": 0.036,
    "declared_totals": 0.028,
    "place_of_issue": 0.028,
    "issue_sob_date": 0.034,
    "signature_stamp": 0.052,
}

_MAX_TILE_H: dict[str, float] = {
    "header_banner": 0.072,
    "bl_number": 0.062,
    "booking_export_ref": 0.058,
    "shipper": 0.125,
    "consignee": 0.125,
    "notify": 0.110,
    "forwarding_agent": 0.095,
    "delivery_agent": 0.115,
    "pre_carriage": 0.042,
    "place_of_receipt": 0.046,
    "vessel_voyage": 0.048,
    "port_of_loading": 0.044,
    "port_of_discharge": 0.044,
    "place_of_delivery": 0.044,
    "freight_terms": 0.105,
    "declared_totals": 0.068,
    "place_of_issue": 0.058,
    "issue_sob_date": 0.068,
    "signature_stamp": 0.135,
}

_MIN_READABLE_W: dict[str, float] = {
    "bl_number": 0.18,
    "booking_export_ref": 0.18,
    "shipper": 0.36,
    "consignee": 0.36,
    "notify": 0.32,
    "forwarding_agent": 0.28,
    "delivery_agent": 0.30,
    "vessel_voyage": 0.22,
    "port_of_loading": 0.18,
    "port_of_discharge": 0.18,
    "place_of_delivery": 0.18,
    "place_of_receipt": 0.18,
    "place_of_issue": 0.18,
    "issue_sob_date": 0.18,
    "freight_terms": 0.22,
    "signature_stamp": 0.26,
}

_INTL_DIACRITIC_HQ_LINES: tuple[str, ...] = (
    "Zentrale: Hafenstraße 42, 20457 Hamburg - Tel: +49 40 3118 0",
    "Siège Social: 18 Quai de la Joliette, 13002 Marseille - Société Anonyme",
    "Sede Operativa: Via Marittima 14, 16126 Genova - Reg. N° GE-482910",
    "Huvudkontor: Skeppsbron 28, 211 20 Malmö - Sverige | Org.nr 556412-8810",
    "Biuro Główne: ul. Portowa 11, 80-542 Gdańsk - Polska | KRS 0000419283",
    "Escritório Central: Av. Atlântica 910, Santos, São Paulo - Brasil",
    "Oficina Central: Calle Náutica 25, 46024 Valencia - España | CIF B-98120411",
    "Merkez Ofis: Rıhtım Cad. N° 64, Karaköy, İstanbul - Türkiye",
    "Geschäftsstelle: Seestraße 88, 8002 Zürich - Schweiz | § 412 HGB",
    "Bureau Maritime: 400 Rue Saint-Jacques, Montréal, QC - Canada",
    "航运有限公司 | 提单条款详见承运人官网 (Terms & Conditions on Reverse)",
    "海运代理有限公司 | 注册地址: 上海市虹口区东大名路 888 号",
)

# Authentic bilingual Chinese/English captions observed frequently in REAL-749 Asia-corridor B/Ls
_BILINGUAL_CN_CAPTIONS: dict[str, str] = {
    "shipper": "Shipper / 托运人",
    "consignee": "Consignee / 收货人",
    "notify": "Notify Party / 通知方",
    "bl_number": "B/L N° / 提单号",
    "booking_export_ref": "Booking N° / 订舱号",
    "vessel_voyage": "Vessel & Voyage / 船名航次",
    "port_of_loading": "Port of Loading / 装货港",
    "port_of_discharge": "Port of Discharge / 卸货港",
    "place_of_delivery": "Place of Delivery / 交货地",
    "place_of_issue": "Place of Issue / 签发地",
    "freight_terms": "Freight Payable at / 运费支付",
    "signature_stamp": "Signed for the Carrier / 承运人签章",
}

_EURO_NON_ASCII_CAPTIONS: dict[str, tuple[str, ...]] = {
    "bl_number": ("B/L N°", "Bill of Lading N°", "N° de Connaissement / B/L N°"),
    "booking_export_ref": ("Booking N°", "Réf. / Booking N°", "Export Ref. N°"),
    "vessel_voyage": ("Vessel / Voyage N°", "Ocean Vessel & Voy. N°"),
    "shipper": ("Shipper / Expéditeur", "Shipper / Absender"),
    "consignee": ("Consignee / Destinataire", "Consignee / Empfänger"),
    "notify": ("Notify Party / Partie à Notifier",),
    "place_of_issue": ("Place of Issue / Lieu d'Émission",),
}

_VERTICAL_FORM_REV_CODES: tuple[str, ...] = (
    "ZIC 01.12b",
    "FORM BL-2024 REV.03",
    "MTB-STD 08/25",
    "CSL-WB 04.22",
    "GLF-DOC-9104 REV.2",
    "UNLK-2021/A4",
    "STD-CTBL-09/24",
    "MAR-FORM-4418",
)

_VERTICAL_MARGIN_CLAUSES: tuple[str, ...] = (
    "SUBJECT TO CARRIER STANDARD TERMS AND CONDITIONS PRINTED ON REVERSE",
    "FOR TERMS AND CONDITIONS OF CARRIAGE SEE REVERSE SIDE OR CARRIER WEBSITE",
    "ALL DISPUTES SUBJECT TO JURISDICTION CLAUSE ON REVERSE HEREOF",
    "STANDARD TERMS AND CONDITIONS AVAILABLE AT ANY AUTHORIZED AGENCY OFFICE",
)


@dataclass(frozen=True, slots=True)
class PageTypographyProfile:
    """Per-document typographic and print-surface parameters grounded in Flow & real B/Ls."""

    body_scale: float
    caption_ratio: float
    caption_min_pt: float
    caption_max_pt: float
    preprinted_overlay: bool
    overlay_dx_px: float
    overlay_dy_px: float
    show_page_frame: bool
    emit_p0_page_num: bool
    emit_rotated_margin: bool
    rotated_margin_side: str
    use_non_ascii_glyphs: bool
    non_ascii_style: str  # "none" | "euro" | "bilingual_cn"
    use_collapsed_grid: bool
    ruled_cells: bool
    print_scale_x: float
    print_scale_y: float
    print_shift_x: float
    print_shift_y: float


def sample_page_typography_profile(
    page0: MacroLayoutBlueprint,
    *,
    theme_show_frame: bool,
    theme_ruled_cells: bool,
    rng: random.Random,
) -> PageTypographyProfile:
    """Sample realistic per-document print/typography parameters calibrated to REAL-749."""
    # Real B/Ls exhibit wide per-doc typography spread (box_h_p10/p50/p90 = 0.0075/0.0097/0.0126)
    body_scale = round(rng.uniform(0.98, 1.28), 3)
    caption_ratio = round(rng.uniform(0.64, 0.90), 3)
    caption_min_pt = round(rng.uniform(5.0, 6.0), 2)
    caption_max_pt = round(rng.uniform(7.2, 9.2), 2)

    preprinted_overlay = bool(theme_ruled_cells and rng.random() < 0.22)
    overlay_dx_px = round(rng.uniform(4.0, 10.5), 1) if preprinted_overlay else 0.0
    overlay_dy_px = round(rng.uniform(1.5, 4.5), 1) if preprinted_overlay else 0.0

    # Collapse inter-box gaps via crisp contiguous border geometry on ~55% of ruled forms
    use_collapsed_grid = bool(theme_ruled_cells and rng.random() < 0.55)
    show_page_frame = bool(theme_show_frame and rng.random() < 0.65)

    # Match REAL-749: Page 0 prints "Page 1 of N" / "Sheet 1 of N" on ~14% combined
    emit_p0_page_num = rng.random() < 0.14

    # Match REAL-749: ~13.1% of Page 0 documents have rotated vertical margin text
    emit_rotated_margin = rng.random() < 0.145
    rotated_margin_side = "right" if rng.random() < 0.72 else "left"

    # Match REAL-749: non_ascii_frac ~0.012 across Page-0 docs (Euro diacritics / N° / °C / bilingual CN)
    na_roll = rng.random()
    if na_roll < 0.15:
        use_non_ascii_glyphs = True
        non_ascii_style = "bilingual_cn"
    elif na_roll < 0.44:
        use_non_ascii_glyphs = True
        non_ascii_style = "euro"
    else:
        use_non_ascii_glyphs = False
        non_ascii_style = "none"

    # Centered horizontal scanner/printer margin distribution (matches REAL-749 min_x1=0.042±0.029,
    # max_x2=0.955±0.029) with zero-mean vertical jitter preserving Flow v5's max_y2=0.955±0.038!
    if rng.random() < 0.78:
        print_scale_x = round(max(0.895, min(1.015, rng.gauss(0.962, 0.028))), 4)
        print_scale_y = round(max(0.955, min(1.020, rng.gauss(0.998, 0.016))), 4)
        # Center scaling around x=0.50 so left & right margins stay symmetric
        print_shift_x = round(max(-0.018, min(0.060, 0.5 * (1.0 - print_scale_x) + rng.gauss(0.002, 0.010))), 4)
        print_shift_y = round(max(-0.014, min(0.018, 0.5 * (1.0 - print_scale_y) + rng.gauss(0.0, 0.007))), 4)
    else:
        print_scale_x = 1.0
        print_scale_y = 1.0
        print_shift_x = 0.0
        print_shift_y = 0.0

    return PageTypographyProfile(
        body_scale=body_scale,
        caption_ratio=caption_ratio,
        caption_min_pt=caption_min_pt,
        caption_max_pt=caption_max_pt,
        preprinted_overlay=preprinted_overlay,
        overlay_dx_px=overlay_dx_px,
        overlay_dy_px=overlay_dy_px,
        show_page_frame=show_page_frame,
        emit_p0_page_num=emit_p0_page_num,
        emit_rotated_margin=emit_rotated_margin,
        rotated_margin_side=rotated_margin_side,
        use_non_ascii_glyphs=use_non_ascii_glyphs,
        non_ascii_style=non_ascii_style,
        use_collapsed_grid=use_collapsed_grid,
        ruled_cells=theme_ruled_cells,
        print_scale_x=print_scale_x,
        print_scale_y=print_scale_y,
        print_shift_x=print_shift_x,
        print_shift_y=print_shift_y,
    )


def decorate_caption_non_ascii(
    caption: str,
    slot_name: str,
    profile: PageTypographyProfile | None,
    rng: random.Random,
) -> str:
    """Apply authentic non-target real-B/L non-ASCII phrasing (`N°`, bilingual CN/EU captions)."""
    if profile is None or not profile.use_non_ascii_glyphs or not caption:
        return caption
    if profile.non_ascii_style == "bilingual_cn":
        if slot_name in _BILINGUAL_CN_CAPTIONS and rng.random() < 0.42:
            return _BILINGUAL_CN_CAPTIONS[slot_name]
    elif profile.non_ascii_style == "euro":
        pool = _EURO_NON_ASCII_CAPTIONS.get(slot_name)
        if pool and rng.random() < 0.34:
            return rng.choice(pool)
        if "NO." in caption.upper() and rng.random() < 0.35:
            return caption.replace("NO.", "N°").replace("No.", "N°")
    return caption


def _clamp_box_sheet_safe(box: MacroZoneBox) -> MacroZoneBox:
    """Keep a Flow box strictly inside the physical printable sheet `[0.008, 0.992]`."""
    if not box.present:
        return box
    x1 = max(0.008, min(0.945, float(box.x1)))
    x2 = max(x1 + 0.025, min(0.992, float(box.x2)))
    y1 = max(0.008, min(0.955, float(box.y1)))
    y2 = max(y1 + 0.014, min(0.990, float(box.y2)))
    return box.model_copy(
        update={
            "x1": round(x1, 4),
            "y1": round(y1, 4),
            "x2": round(x2, 4),
            "y2": round(y2, 4),
        }
    )


def _apply_affine_to_box(
    box: MacroZoneBox,
    *,
    sx: float,
    sy: float,
    dx: float,
    dy: float,
) -> MacroZoneBox:
    if not box.present:
        return box
    nx1 = max(0.008, min(0.945, box.x1 * sx + dx))
    nx2 = max(nx1 + 0.024, min(0.992, box.x2 * sx + dx))
    ny1 = max(0.008, min(0.955, box.y1 * sy + dy))
    ny2 = max(ny1 + 0.014, min(0.990, box.y2 * sy + dy))
    return box.model_copy(
        update={
            "x1": round(nx1, 4),
            "y1": round(ny1, 4),
            "x2": round(nx2, 4),
            "y2": round(ny2, 4),
            "font_height_norm": round(max(0.005, box.font_height_norm * sy), 4),
            "line_pitch_norm": round(max(0.006, box.line_pitch_norm * sy), 4),
        }
    )


def apply_print_transform_to_cargo_columns(
    cc: CargoColumnSubGrid,
    profile: PageTypographyProfile,
) -> CargoColumnSubGrid:
    """Apply the document's coherent print-margin affine transform to Flow `cargo_columns`."""
    sx = profile.print_scale_x
    dx = profile.print_shift_x
    if sx == 1.0 and dx == 0.0:
        return cc

    def _tx(v: float) -> float:
        return round(max(0.008, min(0.992, v * sx + dx)), 4)

    return cc.model_copy(
        update={
            "marks_x1": _tx(cc.marks_x1),
            "marks_x2": _tx(cc.marks_x2),
            "pkgs_x1": _tx(cc.pkgs_x1),
            "pkgs_x2": _tx(cc.pkgs_x2),
            "desc_x1": _tx(cc.desc_x1),
            "desc_x2": _tx(cc.desc_x2),
            "weight_x1": _tx(cc.weight_x1),
            "weight_x2": _tx(cc.weight_x2),
            "volume_x1": _tx(cc.volume_x1),
            "volume_x2": _tx(cc.volume_x2),
        }
    )


def apply_print_transform_to_aux_slots(
    aux: AuxLayoutSlots,
    profile: PageTypographyProfile,
) -> AuxLayoutSlots:
    """Apply the document's coherent print-margin affine transform to Flow `aux_slots`."""
    sx, sy = profile.print_scale_x, profile.print_scale_y
    dx, dy = profile.print_shift_x, profile.print_shift_y
    if sx == 1.0 and sy == 1.0 and dx == 0.0 and dy == 0.0:
        return aux

    def _trect(
        rect: tuple[float, float, float, float] | None,
    ) -> tuple[float, float, float, float] | None:
        if rect is None:
            return None
        x1, y1, x2, y2 = rect
        nx1 = round(max(0.008, min(0.950, x1 * sx + dx)), 4)
        ny1 = round(max(0.008, min(0.955, y1 * sy + dy)), 4)
        nx2 = round(max(nx1 + 0.020, min(0.992, x2 * sx + dx)), 4)
        ny2 = round(max(ny1 + 0.015, min(0.990, y2 * sy + dy)), 4)
        return (nx1, ny1, nx2, ny2)

    return aux.model_copy(
        update={
            "logo_rect": _trect(aux.logo_rect),
            "stamp_rect": _trect(aux.stamp_rect),
        }
    )


def _tile_flow_slots_to_neighbors(
    out: dict[str, MacroZoneBox],
    *,
    hull_x1: float,
    hull_x2: float,
    hull_y2: float,
    ruled_cells: bool,
    collapsed_grid: bool,
) -> dict[str, MacroZoneBox]:
    """Expand Flow's tight text bboxes cleanly to their natural neighbor cell boundaries.

    100% Flow-driven (ZERO hardcoded grid coordinates!):
      - Preserves every Flow slot's presence, ordering, right-rail vs top banner, column gutter,
        and 1-col vs 2-col footer topology.
      - Converts tight OCR text-extent bboxes (e.g., short `"TOKYO"` -> `w=0.09`, `"TO ORDER"` -> `w=0.11`)
        into full connected form cells by expanding strictly into empty whitespace up to the
        nearest actual Flow neighbor (or Flow's own outer hull `[hull_x1, hull_x2]`).
    """
    non_cargo = [k for k in FINE_SLOT_NAMES if k not in ("cargo_header", "cargo_body") and out[k].present]
    h_gap = 0.0012 if collapsed_grid else (0.0030 if ruled_cells else 0.0065)
    v_gap = 0.0012 if collapsed_grid else (0.0028 if ruled_cells else 0.0055)

    # Guard rare (<3%) left-column vertical inversion where Flow placed consignee below a route slot
    cng = out.get("consignee")
    if cng is not None and cng.present:
        for rk in ("pre_carriage", "place_of_receipt", "vessel_voyage", "port_of_loading", "port_of_discharge"):
            rb = out.get(rk)
            if (
                rb is not None
                and rb.present
                and min(cng.x2, rb.x2) > max(cng.x1, rb.x1) + 0.04
                and cng.y1 > rb.y1 + 0.01
            ):
                c_h = max(cng.height, 0.060)
                r_h = max(rb.height, 0.026)
                top_y = min(cng.y1, rb.y1)
                cng = cng.model_copy(
                    update={"y1": round(top_y, 4), "y2": round(min(0.44, top_y + c_h), 4)}
                )
                out["consignee"] = cng
                ry1 = round(min(0.44, top_y + c_h + v_gap), 4)
                out[rk] = rb.model_copy(
                    update={"y1": ry1, "y2": round(min(0.48, ry1 + r_h), 4)}
                )

    # Ensure outer hull spans realistically across Flow's page width (preserving natural margins!)
    nc_x1 = min((out[k].x1 for k in non_cargo), default=hull_x1)
    nc_x2 = max((out[k].x2 for k in non_cargo), default=hull_x2)
    eff_x1 = max(0.010, min(nc_x1, 0.095))
    eff_x2 = min(0.990, max(nc_x2, 0.905))

    # 1. Gentle left-margin snap ONLY for tiny (<1.8%) border jitter on ruled/semi-ruled forms
    if ruled_cells:
        for k in non_cargo:
            b = out[k]
            if b.x1 - eff_x1 <= 0.018 and b.x1 > eff_x1 + 0.002:
                # Only snap left if no neighbor sits to its left on the same row
                has_left = any(
                    ok != k
                    and out[ok].present
                    and min(b.y2, out[ok].y2) > max(b.y1, out[ok].y1) + 0.002
                    and out[ok].x2 <= b.x1 + 0.005
                    for ok in non_cargo
                )
                if not has_left:
                    out[k] = b.model_copy(update={"x1": round(eff_x1, 4)})

    # 2. Horizontal neighbor tiling: expand `x2` cleanly to the nearest right neighbor or `eff_x2`
    # Process left-to-right so left column cells stop cleanly at right-column neighbors!
    for k in sorted(non_cargo, key=lambda s: (out[s].y1, out[s].x1)):
        b = out[k]
        right_wall = eff_x2
        for ok in non_cargo:
            if ok == k:
                continue
            ob = out[ok]
            if min(b.y2, ob.y2) > max(b.y1, ob.y1) + 0.002 and ob.x1 >= b.x2 - 0.006:
                right_wall = min(right_wall, ob.x1 - h_gap)
        if right_wall > b.x2 + 0.002:
            if ruled_cells:
                # Avoid letting a lone left-column party cell span across the center gutter into empty upper-right!
                if k in ("shipper", "consignee", "notify") and b.x1 < eff_x1 + 0.12 and right_wall > 0.56:
                    # Find natural right-column x1 from any upper-right slot, else ~0.50
                    ur_x1s = [
                        out[u].x1
                        for u in ("bl_number", "booking_export_ref", "forwarding_agent", "delivery_agent", "header_banner")
                        if out[u].present and out[u].x1 >= 0.42
                    ]
                    gutter_lim = (min(ur_x1s) - h_gap) if ur_x1s else min(right_wall, eff_x1 + 0.47 * (eff_x2 - eff_x1))
                    target_x2 = min(right_wall, max(b.x2, gutter_lim))
                else:
                    target_x2 = right_wall
            else:
                # Open-text forms keep organic breathing space while still eliminating narrow slivers
                min_w = _MIN_READABLE_W.get(k, 0.20)
                cap_w = max(min_w, b.width * 1.55)
                if k in ("header_banner", "bl_number", "booking_export_ref", "signature_stamp", "place_of_issue", "issue_sob_date", "freight_terms"):
                    # Let rightmost open-text header/footer slots still use generous right-side width!
                    cap_w = max(cap_w, 0.44)
                target_x2 = min(right_wall, b.x1 + cap_w)
            if target_x2 > b.x2 + 0.002:
                out[k] = b.model_copy(update={"x2": round(target_x2, 4)})

    # 3. Vertical neighbor tiling: expand `y2` cleanly down to the nearest below neighbor (within band!)
    upper_present = [k for k in _UPPER_BAND_SLOTS if out[k].present and out[k].y1 < 0.62]
    footer_present = [k for k in _FOOTER_BAND_SLOTS if out[k].present and out[k].y1 >= 0.52]
    ch = out["cargo_header"]
    upper_floor = min(
        0.47,
        (ch.y1 - v_gap) if ch.present and ch.y1 > 0.25 else max((out[k].y2 for k in upper_present), default=0.39) + 0.025,
    )
    footer_floor = min(0.985, max(hull_y2, 0.948))

    for band_keys, band_floor in ((upper_present, upper_floor), (footer_present, footer_floor)):
        for k in sorted(band_keys, key=lambda s: out[s].y1):
            b = out[k]
            below_wall = band_floor
            for ok in band_keys:
                if ok == k:
                    continue
                ob = out[ok]
                if min(b.x2, ob.x2) > max(b.x1, ob.x1) + 0.004 and ob.y1 >= b.y2 - 0.005:
                    below_wall = min(below_wall, ob.y1 - v_gap)
            max_h = _MAX_TILE_H.get(k, 0.09)
            target_y2 = min(below_wall, b.y1 + max_h)
            if target_y2 > b.y2 + 0.002:
                out[k] = b.model_copy(update={"y2": round(target_y2, 4)})

    return out


def prepare_page0_flow_slots(
    page0: MacroLayoutBlueprint,
    *,
    profile: PageTypographyProfile | None = None,
) -> dict[str, MacroZoneBox]:
    """Prepare Flow's Page-0 fine slots with ZERO hardcoded grids and ZERO margin clamping.

    Preserves Flow's native margins, right-rail banners (`43.5%` of real B/Ls), route grid
    arrangements, and left/right footer bimodality while guaranteeing:
      1. Every present slot sits cleanly inside the printable sheet `[0.008, 0.992]`.
      2. A non-overlapping `header_banner` exists in Flow's own top whitespace if Flow omitted it.
      3. Flow's tight OCR text-extent boxes tile cleanly to their actual neighbor boundaries
         inside Flow's own page hull (eliminating floating postage stamps & narrow-box clipping).
      4. Every present slot meets physical legibility minimums AFTER print-jitter transform.
      5. Strict zero overlap (`< 1e-9`) across all non-cargo slots via minimal-displacement
         projection (`project_fine_slots_minimal`).
      6. `cargo_header` and `cargo_body` span cleanly between Flow's `upper_bottom` and `footer_top`.
    """
    raw = page0.fine_slots or {}
    out: dict[str, MacroZoneBox] = {}
    for name in FINE_SLOT_NAMES:
        b = raw.get(name)
        if b is None:
            out[name] = MacroZoneBox(present=False)
        else:
            out[name] = _clamp_box_sheet_safe(b)

    present_boxes = [b for b in out.values() if b.present]
    hull_x1 = min((b.x1 for b in present_boxes), default=0.032)
    hull_x2 = max((b.x2 for b in present_boxes), default=0.968)
    hull_y1 = min((b.y1 for b in present_boxes), default=0.024)
    hull_y2 = max((b.y2 for b in present_boxes), default=0.955)

    # Guarantee `header_banner` ONLY if Flow omitted it — anchored to Flow's actual hull!
    hb = out.get("header_banner")
    if hb is None or not hb.present:
        left_top = min(
            (out[k].y1 for k in ("shipper", "consignee") if out[k].present),
            default=0.075,
        )
        right_top = min(
            (
                out[k].y1
                for k in ("bl_number", "booking_export_ref", "forwarding_agent", "delivery_agent")
                if out[k].present
            ),
            default=0.075,
        )
        shipper_x2 = out["shipper"].x2 if out["shipper"].present else 0.49
        banner_h = 0.040
        by1_cand = round(max(0.012, min(hull_y1, left_top, right_top - 0.032)), 4)
        if left_top < 0.064 and (right_top - by1_cand) >= 0.028:
            bx1 = round(max(shipper_x2 + 0.006, 0.48), 4)
            bx2 = round(max(bx1 + 0.24, hull_x2), 4)
            out["header_banner"] = MacroZoneBox(
                present=True,
                x1=bx1,
                y1=by1_cand,
                x2=min(0.990, bx2),
                y2=round(min(right_top - 0.003, by1_cand + banner_h), 4),
                font_height_norm=0.016,
                line_pitch_norm=0.020,
                align="left",
            )
        else:
            by1 = round(max(0.010, min(0.024, hull_y1)), 4)
            out["header_banner"] = MacroZoneBox(
                present=True,
                x1=round(hull_x1, 4),
                y1=by1,
                x2=round(hull_x2, 4),
                y2=round(by1 + banner_h, 4),
                font_height_norm=0.016,
                line_pitch_norm=0.020,
                align="left",
            )

    # Apply coherent zero-mean scanner/printer jitter FIRST so legibility floors apply after!
    if profile is not None and (
        profile.print_scale_x != 1.0
        or profile.print_scale_y != 1.0
        or profile.print_shift_x != 0.0
        or profile.print_shift_y != 0.0
    ):
        out = {
            k: _apply_affine_to_box(
                v,
                sx=profile.print_scale_x,
                sy=profile.print_scale_y,
                dx=profile.print_shift_x,
                dy=profile.print_shift_y,
            )
            for k, v in out.items()
        }
        present_after = [b for b in out.values() if b.present]
        hull_x1 = min((b.x1 for b in present_after), default=0.032)
        hull_x2 = max((b.x2 for b in present_after), default=0.968)
        hull_y2 = max((b.y2 for b in present_after), default=0.955)

    # Tile Flow's tight OCR boxes cleanly to their natural neighbor boundaries inside Flow's hull
    ruled_cells = bool(profile.ruled_cells) if profile is not None else (page0.condition.form_style != "open_text")
    collapsed_grid = bool(profile.use_collapsed_grid) if profile is not None else False
    out = _tile_flow_slots_to_neighbors(
        out,
        hull_x1=hull_x1,
        hull_x2=hull_x2,
        hull_y2=hull_y2,
        ruled_cells=ruled_cells,
        collapsed_grid=collapsed_grid,
    )

    # Enforce physical legibility minimums AFTER tiling & affine transform (kills shallow-box clipping!)
    for k, min_h in _MIN_READABLE_H.items():
        b = out.get(k)
        if b is not None and b.present and b.height < min_h:
            ny2 = min(0.988, b.y1 + min_h)
            ny1 = max(0.008, ny2 - min_h) if (ny2 - b.y1) < min_h else b.y1
            out[k] = b.model_copy(update={"y1": round(ny1, 4), "y2": round(ny2, 4)})

    for k, min_w in _MIN_READABLE_W.items():
        b = out.get(k)
        if b is None or not b.present or b.width >= min_w:
            continue
        right_lim = min(0.990, max(hull_x2, b.x2))
        for ok, ob in out.items():
            if ok == k or not ob.present or ok in ("cargo_header", "cargo_body"):
                continue
            if min(b.y2, ob.y2) > max(b.y1, ob.y1) + 0.003 and ob.x1 >= b.x2 - 0.005:
                right_lim = min(right_lim, ob.x1 - 0.002)
        new_x2 = min(right_lim, max(b.x2, b.x1 + min_w))
        if new_x2 > b.x2 + 0.001:
            out[k] = b.model_copy(update={"x2": round(new_x2, 4)})

    # Resolve any residual overlap with minimal displacement (zero row-stretching, zero grid override!)
    out = dict(
        project_fine_slots_minimal(
            page0.model_copy(update={"fine_slots": out}),
            gap=0.0005,
        ).fine_slots
    )

    # Keep cargo_header & cargo_body cleanly nested between upper slots and footer slots
    upper_present = [k for k in _UPPER_BAND_SLOTS if out[k].present and out[k].y1 < 0.62]
    footer_present = [k for k in _FOOTER_BAND_SLOTS if out[k].present and out[k].y1 >= 0.52]
    upper_bottom = max((out[k].y2 for k in upper_present), default=0.38)
    footer_top = min((out[k].y1 for k in footer_present), default=0.80)

    min_cargo_span = 0.23
    if footer_top - upper_bottom < min_cargo_span:
        deficit = min_cargo_span - (footer_top - upper_bottom)
        if footer_present:
            max_ftr_y2 = max(out[k].y2 for k in footer_present)
            down_room = max(0.0, 0.986 - max_ftr_y2)
            shift_down = min(deficit, down_room)
            if shift_down > 0.002:
                for k in footer_present:
                    b = out[k]
                    out[k] = b.model_copy(
                        update={
                            "y1": round(b.y1 + shift_down, 4),
                            "y2": round(min(0.988, b.y2 + shift_down), 4),
                        }
                    )
                footer_top = min(out[k].y1 for k in footer_present)
        if footer_top - upper_bottom < min_cargo_span and upper_present:
            target_ub = max(0.30, footer_top - min_cargo_span)
            top_u = min(out[k].y1 for k in upper_present)
            cur_u = max(0.05, upper_bottom - top_u)
            new_u = max(0.05, target_ub - top_u)
            sc_u = min(1.0, new_u / cur_u)
            for k in upper_present:
                b = out[k]
                ny1 = top_u + (b.y1 - top_u) * sc_u
                ny2 = max(ny1 + 0.022, top_u + (b.y2 - top_u) * sc_u)
                out[k] = b.model_copy(update={"y1": round(ny1, 4), "y2": round(ny2, 4)})
            out = dict(
                project_fine_slots_minimal(
                    page0.model_copy(update={"fine_slots": out}),
                    gap=0.0005,
                ).fine_slots
            )
            upper_bottom = max(out[k].y2 for k in upper_present)
            footer_top = min((out[k].y1 for k in footer_present), default=0.80)

    # Anchor cargo_header and cargo_body to Flow's exact horizontal hull
    ch = out["cargo_header"]
    cb = out["cargo_body"]
    eff_hull_x1 = min((b.x1 for b in out.values() if b.present), default=0.032)
    eff_hull_x2 = max((b.x2 for b in out.values() if b.present), default=0.968)
    ch_x1 = min(ch.x1, eff_hull_x1 + 0.015) if ch.present else eff_hull_x1
    ch_x2 = max(ch.x2, eff_hull_x2 - 0.015) if ch.present else eff_hull_x2
    ch_h = max(0.024, min(0.036, ch.height if ch.present else 0.028))
    ch_y1 = max(upper_bottom + 0.003, ch.y1 if ch.present else upper_bottom + 0.004)
    if ch_y1 + ch_h + 0.16 > footer_top:
        ch_y1 = max(upper_bottom + 0.002, footer_top - ch_h - 0.16)
    out["cargo_header"] = MacroZoneBox(
        present=True,
        x1=round(ch_x1, 4),
        y1=round(ch_y1, 4),
        x2=round(ch_x2, 4),
        y2=round(ch_y1 + ch_h, 4),
        font_height_norm=ch.font_height_norm if ch.present else 0.009,
        line_pitch_norm=ch.line_pitch_norm if ch.present else 0.012,
        align="left",
    )
    cb_x1 = ch_x1
    cb_x2 = ch_x2
    cb_y1 = round(ch_y1 + ch_h + 0.002, 4)
    cb_y2 = round(max(cb_y1 + 0.14, min(footer_top - 0.003, cb.y2 if cb.present else footer_top - 0.004)), 4)
    out["cargo_body"] = MacroZoneBox(
        present=True,
        x1=round(cb_x1, 4),
        y1=cb_y1,
        x2=round(cb_x2, 4),
        y2=cb_y2,
        font_height_norm=cb.font_height_norm if cb.present else 0.010,
        line_pitch_norm=cb.line_pitch_norm if cb.present else 0.014,
        align="left",
    )
    return out


def compute_flow_target_pt(
    box: MacroZoneBox,
    *,
    page_h_mm: float,
    default_max_pt: float,
    theme_scale: float,
    profile: PageTypographyProfile | None,
) -> tuple[float, float]:
    """Compute `(target_body_pt, caption_pt)` from Flow's `font_height_norm` and doc profile.

    Calibrated to PP-OCRv6 tight glyph cap-height physics (`cap_h ~ 0.80 * CSS pt` on A4),
    matching REAL-749's `box_h_p10 / p50 / p90 = 0.0075 / 0.0097 / 0.0126`.
    """
    doc_scale = profile.body_scale if profile is not None else 1.0
    if box.font_height_norm > 0.003:
        flow_pt = (box.font_height_norm * page_h_mm * 2.83465) / 0.82
        blended = 0.58 * flow_pt + 0.42 * default_max_pt
        target_pt = max(6.4, min(default_max_pt * 1.28, blended * theme_scale * doc_scale))
    else:
        target_pt = max(6.4, default_max_pt * theme_scale * doc_scale)

    if profile is not None:
        cap_pt = max(
            profile.caption_min_pt,
            min(profile.caption_max_pt, target_pt * profile.caption_ratio),
        )
    else:
        cap_pt = max(5.2, min(7.8, target_pt * 0.66))
    return round(target_pt, 2), round(cap_pt, 2)


def compute_hull_frame_style(slots: Mapping[str, MacroZoneBox]) -> str:
    """Compute dynamic `.page-frame` CSS geometry hugging Flow's actual rendered hull."""
    boxes = [b for b in slots.values() if b.present]
    if not boxes:
        return "left:2.4%;top:2.0%;width:95.2%;height:94.5%;"
    x1 = max(0.006, min(b.x1 for b in boxes) - 0.005)
    y1 = max(0.006, min(b.y1 for b in boxes) - 0.005)
    x2 = min(0.994, max(b.x2 for b in boxes) + 0.005)
    y2 = min(0.994, max(b.y2 for b in boxes) + 0.005)
    return (
        f"left:{x1 * 100:.2f}%;top:{y1 * 100:.2f}%;"
        f"width:{max(10.0, (x2 - x1) * 100):.2f}%;height:{max(10.0, (y2 - y1) * 100):.2f}%;"
    )


def build_rotated_margin_strip_html(
    slots: Mapping[str, MacroZoneBox],
    *,
    profile: PageTypographyProfile,
    doc_type: str,
    neg: str,
    num_orig: int | None,
    rng: random.Random,
    bare_waybill: bool = False,
) -> str:
    """Render an authentic rotated vertical margin label outside Flow's active text hull."""
    if not profile.emit_rotated_margin:
        return ""

    boxes = [b for b in slots.values() if b.present]
    hull_x1 = min((b.x1 for b in boxes), default=0.032)
    hull_x2 = max((b.x2 for b in boxes), default=0.968)

    side = profile.rotated_margin_side
    if side == "right" and hull_x2 > 0.966 and hull_x1 >= 0.030:
        side = "left"
    elif side == "left" and hull_x1 < 0.030 and hull_x2 <= 0.966:
        side = "right"

    if side == "right":
        if hull_x2 > 0.976:
            return ""
        left_pct = min(98.0, max(hull_x2 * 100.0 + 0.5, 96.0))
    else:
        if hull_x1 < 0.022:
            return ""
        left_pct = max(0.4, min(hull_x1 * 100.0 - 2.0, 1.3))

    kind = rng.choices(["status", "clause", "rev_code"], weights=[0.42, 0.36, 0.22], k=1)[0]
    if kind == "status":
        if doc_type == "SEA_WAYBILL":
            text = rng.choice(
                ["WAYBILL - NON-NEGOTIABLE", "NON-NEGOTIABLE WAYBILL"]
                if bare_waybill
                else ["SEA WAYBILL - NON-NEGOTIABLE", "NON-NEGOTIABLE WAYBILL"]
            )
        elif neg == "negotiable":
            text = rng.choice(["NEGOTIABLE BILL OF LADING", "ORIGINAL BILL OF LADING"])
        elif isinstance(num_orig, int) and num_orig >= 1:
            text = rng.choice(["BILL OF LADING - TERMS ON REVERSE", "STRAIGHT BILL OF LADING"])
        else:
            text = rng.choice(["COPY NON-NEGOTIABLE", "NON-NEGOTIABLE COPY"])
        top_pct = rng.uniform(28.0, 48.0)
        font_pt = rng.uniform(6.6, 8.4)
    elif kind == "clause":
        text = rng.choice(_VERTICAL_MARGIN_CLAUSES)
        top_pct = rng.uniform(22.0, 40.0)
        font_pt = rng.uniform(5.8, 7.0)
    else:
        text = rng.choice(_VERTICAL_FORM_REV_CODES)
        top_pct = rng.uniform(74.0, 86.0)
        font_pt = rng.uniform(6.0, 7.2)

    rot_css = "writing-mode:vertical-rl;transform:rotate(180deg);" if side == "left" else "writing-mode:vertical-rl;"
    return (
        f'<div class="rot-margin" style="position:absolute;left:{left_pct:.2f}%;top:{top_pct:.1f}%;'
        f'{rot_css}font-size:{font_pt:.1f}pt;letter-spacing:0.35px;color:#333333;'
        f'white-space:nowrap;line-height:1.05;pointer-events:none;">'
        f"{html_lib.escape(text)}</div>"
    )


def sample_intl_non_ascii_hq_line(rng: random.Random) -> str:
    """Return an authentic international European/Latin/CN carrier HQ line with real glyphs."""
    return rng.choice(_INTL_DIACRITIC_HQ_LINES)


def compute_clean_flow_cargo_widths(
    cc: CargoColumnSubGrid,
    *,
    cb_box: MacroZoneBox,
    hull_x1: float,
    hull_x2: float,
) -> tuple[float, float, float, float, float, float, float]:
    """Derive `(cargo_x1, cargo_x2, w_marks, w_pkgs, w_desc, w_wt, w_vol)` directly from Flow.

    Preserves Flow's actual learned margins and column proportions while keeping readable
    minimum widths for `pkgs` (`>=10.5%`) and `vol` (`>=11.2%`) so words like `"PACKAGES"`
    and measurements like `"14.342CBM"` never wrap mid-word or clip on the right edge.
    """
    x1_ref = cb_box.x1 if cb_box.present else hull_x1
    x2_ref = cb_box.x2 if cb_box.present else hull_x2
    cargo_x1 = max(0.008, min(x1_ref, cc.marks_x1 if cc.marks_x1 >= 0.008 else x1_ref))
    cargo_x2 = min(0.992, max(x2_ref, cc.volume_x2 if cc.volume_x2 <= 0.992 else x2_ref))
    if cargo_x2 - cargo_x1 < 0.78:
        cargo_x1 = max(0.008, hull_x1)
        cargo_x2 = min(0.992, hull_x2)

    raw_span = max(cc.volume_x2 - cc.marks_x1, 0.50)

    def _pct(a: float, b: float) -> float:
        return ((max(b - a, 0.04)) / raw_span) * 100.0

    w_marks = max(10.5, min(21.0, _pct(cc.marks_x1, cc.marks_x2)))
    w_pkgs = max(8.0, min(11.8, _pct(cc.pkgs_x1, cc.pkgs_x2)))
    w_desc = max(38.0, min(58.0, _pct(cc.desc_x1, cc.desc_x2)))
    w_wt = max(11.0, min(16.5, _pct(cc.weight_x1, cc.weight_x2)))
    w_vol = max(11.0, min(15.5, _pct(cc.volume_x1, cc.volume_x2)))
    tot = w_marks + w_pkgs + w_desc + w_wt + w_vol
    w_marks, w_pkgs, w_desc, w_wt, w_vol = (
        100.0 * w / tot for w in (w_marks, w_pkgs, w_desc, w_wt, w_vol)
    )
    return (
        round(cargo_x1, 4),
        round(cargo_x2, 4),
        round(w_marks, 2),
        round(w_pkgs, 2),
        round(w_desc, 2),
        round(w_wt, 2),
        round(w_vol, 2),
    )


def pick_authentic_stamp_html(
    aux_stamp_rect: tuple[float, float, float, float] | None,
    *,
    cb_y1: float,
    cb_body_y2: float,
    hull_x1: float,
    hull_x2: float,
    footer_boxes: Sequence[MacroZoneBox],
    doc_type: str,
    neg: str,
    num_orig: int | None,
    frt_arr: str,
    carrier_code: str | None,
    show_giant_wordmark: bool,
    rng: random.Random,
    bare_waybill: bool = False,
) -> str:
    """Render an authentic maritime ink stamp in open lower-right cargo whitespace.

    Never overlaps left/center cargo description text (`x >= 0.60, y >= lower 45% of cargo`)
    and never emits synthetic `"CARRIER AUTHENTICATED"` / `"PORT AUTHORITY STAMP"` tells.
    """
    cb_h = max(0.08, cb_body_y2 - cb_y1)
    safe_y_min = cb_y1 + 0.56 * cb_h
    safe_y_max = max(safe_y_min + 0.005, cb_body_y2 - 0.068)
    if cb_h < 0.14 or safe_y_min >= cb_body_y2 - 0.055:
        return ""

    if aux_stamp_rect is None:
        if rng.random() > 0.14:
            return ""
        sx1 = rng.uniform(max(0.60, hull_x2 - 0.34), min(0.76, hull_x2 - 0.18))
        sy1 = rng.uniform(safe_y_min, safe_y_max)
        sw = rng.uniform(0.15, 0.21)
        sh = 0.055
    else:
        x1, y1, x2, y2 = aux_stamp_rect
        sx1 = max(0.60, min(max(0.60, hull_x2 - 0.18), x1))
        sy1 = max(safe_y_min, min(safe_y_max, y1))
        sw = max(0.14, min(0.22, x2 - x1))
        sh = max(0.045, min(0.068, y2 - y1))

    for fb in footer_boxes:
        if not fb.present:
            continue
        if min(sx1 + sw, fb.x2) > max(sx1, fb.x1) + 0.004 and min(sy1 + sh, fb.y2) > max(sy1, fb.y1) + 0.004:
            return ""

    stamp_col = rng.choice(["#1d4ed8", "#b91c1c", "#1e3a8a", "#0f766e", "#374151"])
    angle = rng.uniform(-7.0, 5.5)

    cands: list[tuple[str, str]] = [
        ("SHIPPED ON BOARD", "CLEAN ON BOARD"),
        ("RECEIVED FOR SHIPMENT", "CARRIER TERMS APPLY"),
    ]
    if frt_arr == "PREPAID":
        cands.append(("FREIGHT PREPAID", "OCEAN FREIGHT"))
    elif frt_arr == "COLLECT":
        cands.append(("FREIGHT COLLECT", "PAYABLE AT DESTINATION"))
    if doc_type == "SEA_WAYBILL":
        wb_lbl = "WAYBILL" if bare_waybill else "SEA WAYBILL"
        cands.extend(
            [
                (wb_lbl, "NON-NEGOTIABLE"),
                ("EXPRESS RELEASE", "NON-NEGOTIABLE"),
            ]
        )
    elif neg == "negotiable":
        cands.extend(
            [
                ("ORIGINAL", "NEGOTIABLE"),
                ("FIRST ORIGINAL", "BILL OF LADING"),
            ]
        )
    else:
        if isinstance(num_orig, int) and num_orig >= 1:
            cands.append(("ORIGINAL", "NON-NEGOTIABLE"))
        else:
            cands.extend(
                [
                    ("COPY NON-NEGOTIABLE", "FOR CUSTOMS USE"),
                    ("TELEX RELEASE", "SURRENDERED"),
                ]
            )
    lbl, sub = rng.choice(cands)
    if carrier_code and rng.random() < 0.25:
        sub = f"{carrier_code} MARITIME AGENCY"
    large = show_giant_wordmark and rng.random() < 0.60
    lbl_pt = round(rng.uniform(19.0, 24.5), 1) if large else 9.4
    sub_pt = 6.6 if large else 5.8
    return (
        f'<div class="stamp-box" style="left:{sx1 * 100:.2f}%;top:{sy1 * 100:.2f}%;width:{sw * 100:.2f}%;">'
        f'<div style="transform:rotate({angle:.1f}deg);opacity:{0.42 if large else 0.36:.2f};'
        f'border:{1.8 if large else 1.4:.1f}px solid {stamp_col};border-radius:3px;padding:2.5px 5px;'
        f'text-align:center;color:{stamp_col};font-weight:800;'
        f'font-family:Liberation Sans,sans-serif;background:transparent;">'
        f'<div style="font-size:{lbl_pt:.1f}pt;letter-spacing:0.6px;line-height:1.05;">{html_lib.escape(lbl)}</div>'
        f'<div style="font-size:{sub_pt:.1f}pt;margin-top:1px;border-top:0.8px solid {stamp_col};'
        f'padding-top:1px;">{html_lib.escape(sub)}</div>'
        f"</div></div>"
    )
