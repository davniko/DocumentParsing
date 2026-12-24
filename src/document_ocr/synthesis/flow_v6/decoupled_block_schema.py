"""Canonical Decoupled Blank-Form + BlockClerkFlow Schema (Stage 1B + Stage 2A + Stage 2B).

Strictly separates every Bill of Lading page into two independent generative layers matching
real maritime document production:

  1. **Blank-Form Static Furniture (`BlankFormPagePlan` — Stage 1B `BlankFormFurnitureFlow`):**
     - `LeafCaptionBlock` (1 per Flow v6.1 Guillotine leaf, strictly in leaf-local coordinates
       `dx_rel, dy_rel, w_rel` so captions never float outside their cell).
     - `MacroStaticBlock` (`13` canonical semantic furniture roles: `header_title`,
       `carrier_brand_hq`, `upper_right_legal`, `bottom_left_legal`, `bottom_right_legal`,
       `mid_full_receipt_strip`, `freight_header_block`, `signature_furniture`,
       `bottom_terms_bar`, `rotated_margin`, `cont_legal_col_0..2`).
  2. **Pure Data-Entry Clerk (`ClerkStylePlan` Stage 2A + `ClerkBlockPlan` Stage 2B `BlockClerkFlow`):**
     - `8` coherent document-wide discrete clerk formatting choices (`cargo_layout_mode`,
       `party_id_style`, `merge_vessel_voyage`, `merge_issue_place_date`, `sob_placement`,
       `freight_terms_placement`, `clerk_font_family`, `n_cargo_remarks_blocks`).
     - `37` canonical semantic `ClerkBlockSpec` roles (`~15-24` active per Page 0), each flowing
       `6-D` continuous geometry `(x1, y1, w, h, font_h, pitch_ratio)` + discrete `align`,
       guaranteeing 100% shipment completeness by construction (zero `EOS` token / rescue hacks).

Also encodes the empirically calibrated Chromium -> PP-OCRv6 affine font-height law
(`box_h_pt = 1.327 + 0.881 * font_pt`) measured at 200 DPI across 4.5pt-12.5pt.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from document_ocr.synthesis.flow_v6.guillotine_schema import (
    GuillotinePageRecord,
    resolve_flat_tree_boxes,
)

# ---------------------------------------------------------------------------
# Empirically Calibrated Chromium -> PP-OCRv6 Affine Font-Height Law (200 DPI)
# ---------------------------------------------------------------------------

# Empirically calibrated Chromium -> PP-OCRv6 Affine Font-Height Law (200 DPI):
#   box_h_pt = 1.327 + 0.881 * font_pt (verified on 75 disjoint Real-149 docs:
#   174-D AUC = 0.5377, Footer AUC = 0.5261, 26-D AUC = 0.7145).
PPOCR6_BOX_H_PAD_PT: float = 1.327
PPOCR6_BOX_H_SCALE: float = 0.881


def ppocr6_box_h_to_font_pt(
    box_h_norm: float,
    page_h_pt: float,
    *,
    pitch_norm: float | None = None,
    is_multiline: bool = False,
    min_pt: float = 4.4,
    max_pt: float = 13.5,
) -> float:
    """Invert the empirical PP-OCRv6 DBNet box-height law (`box_h_pt = 1.327 + 0.881 * font_pt`).

    When `is_multiline=True` and `pitch_norm` is supplied, also enforces a `>= 22%` vertical air
    gap (`font_pt <= pitch_pt * 0.78`) so tight paragraphs never merge in PP-OCRv6 detection.
    """
    raw_pt = (max(0.003, float(box_h_norm)) * float(page_h_pt) - PPOCR6_BOX_H_PAD_PT) / PPOCR6_BOX_H_SCALE
    if is_multiline and pitch_norm is not None and pitch_norm > 0.0:
        pitch_pt = float(pitch_norm) * float(page_h_pt)
        raw_pt = min(raw_pt, pitch_pt * 0.78)
    return round(max(min_pt, min(max_pt, raw_pt)), 2)


# ---------------------------------------------------------------------------
# Layer 1 Vocabularies: Blank-Form Static Furniture (Stage 1B)
# ---------------------------------------------------------------------------

LEAF_CAPTION_STYLES: tuple[str, ...] = (
    "none",
    "plain_title",
    "numbered_prefix",
    "upper_bold",
    "multi_line_wrap",
)
LEAF_CAPTION_STYLE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(LEAF_CAPTION_STYLES)}

MACRO_STATIC_ROLES: tuple[str, ...] = (
    "header_title",
    "header_aux_meta",
    "carrier_brand_hq",
    "upper_right_legal",
    "route_aux_captions",
    "cargo_particulars_banner",
    "bottom_left_legal",
    "bottom_right_legal",
    "mid_full_receipt_strip",
    "freight_header_block",
    "footer_aux_captions",
    "signature_furniture",
    "bottom_terms_bar",
    "rotated_margin",
    "cont_legal_col_0",
    "cont_legal_col_1",
    "cont_legal_col_2",
)
MACRO_STATIC_ROLE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(MACRO_STATIC_ROLES)}

# Canonical subset of ClerkBlockSpec roles strictly anchored inside their enclosing Guillotine leaf cell
CELL_LOCKED_CLERK_ROLES: frozenset[str] = frozenset(
    {
        "bl_number",
        "booking_no",
        "shipper_block",
        "consignee_block",
        "notify_block",
        "delivery_agent_block",
        "forwarding_agent_block",
        "vessel_voyage_block",
        "vessel_only_block",
        "voyage_only_block",
        "place_receipt_block",
        "port_loading_block",
        "port_discharge_block",
        "place_delivery_block",
        "goods_marks_block",
        "goods_pkgs_block",
        "goods_desc_block",
        "goods_gross_wt_block",
        "goods_vol_block",
    }
)
CORNER_ID_CLERK_ROLES: frozenset[str] = frozenset(
    {"shipper_id_corner", "consignee_id_corner", "notify_id_corner"}
)

ALIGN_CHOICES: tuple[str, ...] = ("left", "center", "right")
ALIGN_CHOICE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(ALIGN_CHOICES)}

# ---------------------------------------------------------------------------
# Layer 2 Vocabularies: Clerk Style Plan (Stage 2A) & Clerk Blocks (Stage 2B)
# ---------------------------------------------------------------------------

CARGO_LAYOUT_MODES: tuple[str, ...] = (
    "column_aligned",
    "edi_80col_mono",
    "open_canvas_mid_table",
    "hapag_stacked_ctr",
    "inline_slash",
    "rider_deferred",
)
CARGO_LAYOUT_MODE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(CARGO_LAYOUT_MODES)}

PARTY_ID_STYLES: tuple[str, ...] = ("inline_below", "right_corner")
PARTY_ID_STYLE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(PARTY_ID_STYLES)}

STAMP_ZONE_CHOICES: tuple[str, ...] = ("cargo_canvas", "footer_cell")
STAMP_ZONE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(STAMP_ZONE_CHOICES)}

CLERK_FONT_FAMILIES: tuple[str, ...] = ("sans_reg", "sans_med", "mono_edi", "serif")
CLERK_FONT_FAMILY_TO_ID: dict[str, int] = {k: i for i, k in enumerate(CLERK_FONT_FAMILIES)}

CLERK_BLOCK_ROLES: tuple[str, ...] = (
    # Header & references (4)
    "bl_number",
    "booking_no",
    "alt_doc_ref",
    "carrier_name",
    # Parties (6 core + 3 corner ID micro-blocks)
    "shipper_block",
    "consignee_block",
    "notify_block",
    "delivery_agent_block",
    "forwarding_agent_block",
    "consolidator_block",
    "shipper_id_corner",
    "consignee_id_corner",
    "notify_id_corner",
    # Transport & route (9)
    "vessel_voyage_block",
    "vessel_only_block",
    "voyage_only_block",
    "place_receipt_block",
    "port_loading_block",
    "port_discharge_block",
    "place_delivery_block",
    "transshipment_block",
    "service_mode_block",
    # Cargo & equipment (8)
    "goods_marks_block",
    "goods_pkgs_block",
    "goods_desc_block",
    "goods_gross_wt_block",
    "goods_vol_block",
    "container_manifest_block",
    "cargo_remarks_0",
    "cargo_remarks_1",
    # Execution & freight (7)
    "sob_stamp_block",
    "freight_terms_block",
    "freight_place_block",
    "issue_combined_block",
    "issue_place_block",
    "issue_date_block",
    "num_originals_block",
)
CLERK_BLOCK_ROLE_TO_ID: dict[str, int] = {k: i for i, k in enumerate(CLERK_BLOCK_ROLES)}

# Canonical home leaf-role priority per Clerk Block (used as soft encoder anchor, never a hard override!)
CLERK_BLOCK_HOME_LEAF_ROLES: dict[str, tuple[str, ...]] = {
    "bl_number": ("bl_number", "header_banner", "booking_export_ref"),
    "booking_no": ("booking_export_ref", "export_refs_aux", "bl_number"),
    "alt_doc_ref": ("export_refs_aux", "booking_export_ref", "bl_number"),
    "carrier_name": ("header_banner", "signature_stamp", "carrier_notice_aux"),
    "shipper_block": ("shipper",),
    "consignee_block": ("consignee",),
    "notify_block": ("notify",),
    "delivery_agent_block": ("delivery_agent", "forwarding_agent", "export_refs_aux", "cargo_canvas"),
    "forwarding_agent_block": ("forwarding_agent", "export_refs_aux", "delivery_agent"),
    "consolidator_block": ("consolidator", "forwarding_agent", "export_refs_aux"),
    "shipper_id_corner": ("shipper",),
    "consignee_id_corner": ("consignee",),
    "notify_id_corner": ("notify",),
    "vessel_voyage_block": ("vessel_voyage", "pre_carriage"),
    "vessel_only_block": ("vessel_voyage", "pre_carriage"),
    "voyage_only_block": ("vessel_voyage", "port_of_loading"),
    "place_receipt_block": ("place_of_receipt", "pre_carriage"),
    "port_loading_block": ("port_of_loading", "place_of_receipt"),
    "port_discharge_block": ("port_of_discharge", "place_of_delivery"),
    "place_delivery_block": ("place_of_delivery", "final_destination_aux", "port_of_discharge"),
    "transshipment_block": ("transshipment_aux", "port_of_discharge"),
    "service_mode_block": ("service_mode_aux", "cargo_canvas", "vessel_voyage"),
    "goods_marks_block": ("cargo_col_marks", "cargo_canvas"),
    "goods_pkgs_block": ("cargo_col_packages", "cargo_canvas"),
    "goods_desc_block": ("cargo_col_description", "cargo_canvas"),
    "goods_gross_wt_block": ("cargo_col_weight", "cargo_canvas"),
    "goods_vol_block": ("cargo_col_measurement", "cargo_canvas"),
    "container_manifest_block": ("rider_canvas", "equipment_alloc_strip", "cargo_canvas"),
    "cargo_remarks_0": ("cargo_canvas", "cargo_col_description", "cargo_totals_bar"),
    "cargo_remarks_1": ("cargo_canvas", "cargo_totals_bar", "cargo_col_marks"),
    "sob_stamp_block": ("shipped_on_board", "cargo_canvas", "place_and_date_combined", "signature_stamp"),
    "freight_terms_block": ("freight_terms_cell", "freight_table_band", "cargo_canvas", "freight_payable_at"),
    "freight_place_block": ("freight_payable_at", "freight_table_band", "place_of_issue"),
    "issue_combined_block": ("place_and_date_combined", "place_of_issue", "date_of_issue", "signature_stamp"),
    "issue_place_block": ("place_of_issue", "place_and_date_combined", "signature_stamp"),
    "issue_date_block": ("date_of_issue", "place_and_date_combined", "signature_stamp"),
    "num_originals_block": ("num_originals", "place_and_date_combined", "witness_legal_footer"),
}

# Continuous normalization bounds (strictly invertible)
FONT_H_MIN: float = 0.0040
FONT_H_MAX: float = 0.0280
PITCH_RATIO_MIN: float = 0.90
PITCH_RATIO_MAX: float = 2.40
MAX_N_LINES_NORM: float = 24.0


def clamp01(v: float) -> float:
    return max(0.0, min(1.0, float(v)))


def norm_font_h(fh: float) -> float:
    return clamp01((float(fh) - FONT_H_MIN) / (FONT_H_MAX - FONT_H_MIN))


def denorm_font_h(u: float) -> float:
    return FONT_H_MIN + clamp01(u) * (FONT_H_MAX - FONT_H_MIN)


def norm_pitch_ratio(pr: float) -> float:
    return clamp01((float(pr) - PITCH_RATIO_MIN) / (PITCH_RATIO_MAX - PITCH_RATIO_MIN))


def denorm_pitch_ratio(u: float) -> float:
    return PITCH_RATIO_MIN + clamp01(u) * (PITCH_RATIO_MAX - PITCH_RATIO_MIN)


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LeafCaptionBlock:
    """Blank-Form static caption anchored strictly inside a Flow v6.1 leaf cell."""

    leaf_idx: int
    leaf_role: str
    exists: bool
    dx_rel: float  # (x1 - leaf_x1) / leaf_w in [0, 1]
    dy_rel: float  # (y1 - leaf_y1) / leaf_h in [0, 1]
    w_rel: float  # w / leaf_w in [0, 1]
    font_h: float  # normalized page height
    pitch_ratio: float  # pitch / font_h
    n_lines: int
    caption_style: str = "plain_title"
    align: str = "left"
    caption_number: int = 0  # Optional 1..32 box number if numbered_prefix

    def to_dict(self) -> dict[str, Any]:
        return {
            "leaf_idx": self.leaf_idx,
            "leaf_role": self.leaf_role,
            "exists": self.exists,
            "dx_rel": round(self.dx_rel, 4),
            "dy_rel": round(self.dy_rel, 4),
            "w_rel": round(self.w_rel, 4),
            "font_h": round(self.font_h, 5),
            "pitch_ratio": round(self.pitch_ratio, 4),
            "n_lines": self.n_lines,
            "caption_style": self.caption_style,
            "align": self.align,
            "caption_number": self.caption_number,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> LeafCaptionBlock:
        return cls(
            leaf_idx=int(d["leaf_idx"]),
            leaf_role=str(d["leaf_role"]),
            exists=bool(d["exists"]),
            dx_rel=float(d["dx_rel"]),
            dy_rel=float(d["dy_rel"]),
            w_rel=float(d["w_rel"]),
            font_h=float(d["font_h"]),
            pitch_ratio=float(d["pitch_ratio"]),
            n_lines=int(d["n_lines"]),
            caption_style=str(d.get("caption_style", "plain_title")),
            align=str(d.get("align", "left")),
            caption_number=int(d.get("caption_number", 0)),
        )


@dataclass(frozen=True, slots=True)
class MacroStaticBlock:
    """Page-level Blank-Form static furniture block (title, legal paragraphs, freight headers, margin)."""

    role: str
    exists: bool
    x1: float
    y1: float
    w: float
    h: float
    font_h: float
    pitch_ratio: float
    n_lines: int
    align: str = "left"
    is_rotated: bool = False

    def box_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, min(1.0, self.x1 + self.w), min(1.0, self.y1 + self.h))

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "exists": self.exists,
            "x1": round(self.x1, 4),
            "y1": round(self.y1, 4),
            "w": round(self.w, 4),
            "h": round(self.h, 4),
            "font_h": round(self.font_h, 5),
            "pitch_ratio": round(self.pitch_ratio, 4),
            "n_lines": self.n_lines,
            "align": self.align,
            "is_rotated": self.is_rotated,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MacroStaticBlock:
        return cls(
            role=str(d["role"]),
            exists=bool(d["exists"]),
            x1=float(d["x1"]),
            y1=float(d["y1"]),
            w=float(d["w"]),
            h=float(d["h"]),
            font_h=float(d["font_h"]),
            pitch_ratio=float(d["pitch_ratio"]),
            n_lines=int(d["n_lines"]),
            align=str(d.get("align", "left")),
            is_rotated=bool(d.get("is_rotated", False)),
        )


@dataclass(frozen=True, slots=True)
class ClerkStylePlan:
    """Coherent document-wide discrete clerk formatting choices (Stage 2A)."""

    cargo_layout_mode: str = "column_aligned"
    party_id_style: str = "inline_below"
    merge_vessel_voyage: bool = True
    merge_issue_place_date: bool = True
    sob_placement: str = "footer_cell"
    freight_terms_placement: str = "cargo_canvas"
    clerk_font_family: str = "sans_reg"
    n_cargo_remarks_blocks: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "cargo_layout_mode": self.cargo_layout_mode,
            "party_id_style": self.party_id_style,
            "merge_vessel_voyage": self.merge_vessel_voyage,
            "merge_issue_place_date": self.merge_issue_place_date,
            "sob_placement": self.sob_placement,
            "freight_terms_placement": self.freight_terms_placement,
            "clerk_font_family": self.clerk_font_family,
            "n_cargo_remarks_blocks": self.n_cargo_remarks_blocks,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ClerkStylePlan:
        return cls(
            cargo_layout_mode=str(d.get("cargo_layout_mode", "column_aligned")),
            party_id_style=str(d.get("party_id_style", "inline_below")),
            merge_vessel_voyage=bool(d.get("merge_vessel_voyage", True)),
            merge_issue_place_date=bool(d.get("merge_issue_place_date", True)),
            sob_placement=str(d.get("sob_placement", "footer_cell")),
            freight_terms_placement=str(d.get("freight_terms_placement", "cargo_canvas")),
            clerk_font_family=str(d.get("clerk_font_family", "sans_reg")),
            n_cargo_remarks_blocks=int(d.get("n_cargo_remarks_blocks", 1)),
        )


@dataclass(frozen=True, slots=True)
class ClerkBlockSpec:
    """One coherent aligned shipment data block placed by Stage 2B `BlockClerkFlow`."""

    role: str
    # Demand features (known prior to geometry generation)
    total_chars: int
    max_word_chars: int
    est_lines_8pt: int
    n_subitems: int
    digit_frac: float
    home_box: tuple[float, float, float, float]
    # Flowed geometry (6-D continuous + discrete align)
    x1: float
    y1: float
    w: float
    h: float
    font_h: float
    pitch_ratio: float
    n_lines: int
    align: str = "left"
    # Optional payload populated at synthetic inference for Stage 3 verbatim rendering
    payload_items: tuple[tuple[str, str], ...] = ()  # e.g. (("name", "ACME"), ("addr", "..."), ...)

    def box_xyxy(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, min(1.0, self.x1 + self.w), min(1.0, self.y1 + self.h))

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "total_chars": self.total_chars,
            "max_word_chars": self.max_word_chars,
            "est_lines_8pt": self.est_lines_8pt,
            "n_subitems": self.n_subitems,
            "digit_frac": round(self.digit_frac, 4),
            "home_box": [round(v, 4) for v in self.home_box],
            "x1": round(self.x1, 4),
            "y1": round(self.y1, 4),
            "w": round(self.w, 4),
            "h": round(self.h, 4),
            "font_h": round(self.font_h, 5),
            "pitch_ratio": round(self.pitch_ratio, 4),
            "n_lines": self.n_lines,
            "align": self.align,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ClerkBlockSpec:
        hb = d["home_box"]
        return cls(
            role=str(d["role"]),
            total_chars=int(d["total_chars"]),
            max_word_chars=int(d["max_word_chars"]),
            est_lines_8pt=int(d["est_lines_8pt"]),
            n_subitems=int(d["n_subitems"]),
            digit_frac=float(d["digit_frac"]),
            home_box=(float(hb[0]), float(hb[1]), float(hb[2]), float(hb[3])),
            x1=float(d["x1"]),
            y1=float(d["y1"]),
            w=float(d["w"]),
            h=float(d["h"]),
            font_h=float(d["font_h"]),
            pitch_ratio=float(d["pitch_ratio"]),
            n_lines=int(d["n_lines"]),
            align=str(d.get("align", "left")),
        )


HOME_REL_MIN_W: float = 0.06
HOME_REL_MIN_H: float = 0.03


def box_to_home_rel(
    x1: float,
    y1: float,
    w: float,
    h: float,
    home_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Invertible home-box-relative coordinate encoding `(dx, dy in [-0.5, 1.5], w/h in [0, 2.0]) -> [0, 1]^4`."""
    hx1, hy1, hx2, hy2 = home_box
    hw = max(HOME_REL_MIN_W, hx2 - hx1)
    hh = max(HOME_REL_MIN_H, hy2 - hy1)
    ux = clamp01(((x1 - hx1) / hw + 0.5) / 2.0)
    uy = clamp01(((y1 - hy1) / hh + 0.5) / 2.0)
    uw = clamp01((w / hw) / 2.0)
    uh = clamp01((h / hh) / 2.0)
    return ux, uy, uw, uh


def home_rel_to_box(
    ux: float,
    uy: float,
    uw: float,
    uh: float,
    home_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Exact inverse of `box_to_home_rel`, returning page-space `(x1, y1, w, h)`."""
    hx1, hy1, hx2, hy2 = home_box
    hw = max(HOME_REL_MIN_W, hx2 - hx1)
    hh = max(HOME_REL_MIN_H, hy2 - hy1)
    x1 = hx1 + (float(ux) * 2.0 - 0.5) * hw
    y1 = hy1 + (float(uy) * 2.0 - 0.5) * hh
    w = max(0.015, float(uw) * 2.0 * hw)
    h = max(0.008, float(uh) * 2.0 * hh)
    return x1, y1, w, h


def resolve_block_home_box(
    g_page: GuillotinePageRecord,
    block_role: str,
    *,
    clerk_style: ClerkStylePlan | None = None,
) -> tuple[float, float, float, float]:
    """Resolve the style-aware Flow v6.1 cell anchor box for a logical `ClerkBlockSpec` role."""
    resolved = resolve_flat_tree_boxes(g_page.global_frame, g_page.nodes)
    by_role: dict[str, list[tuple[float, float, float, float]]] = {}
    cargo_bxs: list[tuple[float, float, float, float]] = []
    footer_bxs: list[tuple[float, float, float, float]] = []
    rider_bxs: list[tuple[float, float, float, float]] = []
    is_rider = g_page.page_index > 0 and g_page.page_archetype in ("rider_table", "rider_inline", "mixed_cont")
    for ni, nd in enumerate(g_page.nodes):
        if nd.node_kind != "leaf":
            continue
        bx = resolved[ni]
        by_role.setdefault(nd.leaf_role, []).append(bx)
        if g_page.page_index == 0 and nd.zone_type == "cargo" and nd.leaf_role.startswith("cargo_col_"):
            cargo_bxs.append(bx)
        elif g_page.page_index == 0 and nd.zone_type in ("footer", "mid_freight"):
            footer_bxs.append(bx)
        elif is_rider and (nd.zone_type == "cont_body" or nd.leaf_role in ("cont_rider_inline", "cargo_col_description")):
            rider_bxs.append(bx)
    if cargo_bxs:
        by_role["cargo_canvas"] = [
            (min(b[0] for b in cargo_bxs), min(b[1] for b in cargo_bxs), max(b[2] for b in cargo_bxs), max(b[3] for b in cargo_bxs))
        ]
    if footer_bxs:
        by_role["footer_canvas"] = [
            (min(b[0] for b in footer_bxs), min(b[1] for b in footer_bxs), max(b[2] for b in footer_bxs), max(b[3] for b in footer_bxs))
        ]
    if rider_bxs:
        by_role["rider_canvas"] = [
            (min(b[0] for b in rider_bxs), min(b[1] for b in rider_bxs), max(b[2] for b in rider_bxs), max(b[3] for b in rider_bxs))
        ]

    prefs = CLERK_BLOCK_HOME_LEAF_ROLES.get(block_role, ("cargo_canvas", "rider_canvas"))
    if clerk_style is not None:
        if block_role == "sob_stamp_block":
            prefs = ("cargo_canvas", "shipped_on_board", "footer_canvas") if clerk_style.sob_placement == "cargo_canvas" else ("shipped_on_board", "place_and_date_combined", "footer_canvas", "cargo_canvas")
        elif block_role == "freight_terms_block":
            prefs = ("cargo_canvas", "freight_terms_cell", "freight_table_band") if clerk_style.freight_terms_placement == "cargo_canvas" else ("freight_terms_cell", "freight_table_band", "freight_payable_at", "footer_canvas")

    for pref in prefs:
        if pref in by_role:
            return by_role[pref][0]
    fallback = by_role.get("cargo_canvas") or by_role.get("rider_canvas")
    if fallback:
        return fallback[0]
    gf = g_page.global_frame
    return (float(gf.frame_x1), float(gf.frame_y1), float(gf.frame_x2), float(gf.frame_y2))


def build_clerk_block_demands_from_r35_target(
    *,
    g_page: GuillotinePageRecord,
    target: Mapping[str, Any],
    surf: Any,
    clerk_style: ClerkStylePlan,
    page_ctrs: list[Mapping[str, Any]],
    date_fmt_fn: Any,
    rng: Any,
) -> list[ClerkBlockSpec]:
    """Convert a synthetic R35 target + `ClerkStylePlan` into exact `ClerkBlockSpec` demand tokens."""
    from document_ocr.synthesis.direct_layout.html_realizer import V30_DG_HC_MAP

    blocks: list[ClerkBlockSpec] = []

    def _push(role: str, items: list[tuple[str, str]], *, n_sub_override: int | None = None) -> None:
        clean = [(k, " ".join(str(v or "").split())) for k, v in items if str(v or "").strip()]
        if not clean:
            return
        full_txt = " ".join(v for _, v in clean)
        tot_c = len(full_txt)
        words = full_txt.split(" ")
        max_w = max((len(w) for w in words), default=4)
        dg = sum(ch.isdigit() for ch in full_txt)
        hb = resolve_block_home_box(g_page, role, clerk_style=clerk_style)
        hb_w = max(0.08, hb[2] - hb[0])
        cpl = max(16, int(hb_w * 112.0))
        est_l = max(len(clean), math.ceil(tot_c / cpl))
        blocks.append(
            ClerkBlockSpec(
                role=role,
                total_chars=tot_c,
                max_word_chars=max_w,
                est_lines_8pt=min(24, est_l),
                n_subitems=n_sub_override if n_sub_override is not None else len(clean),
                digit_frac=dg / max(1, tot_c),
                home_box=hb,
                x1=hb[0],
                y1=hb[1],
                w=hb[2] - hb[0],
                h=hb[3] - hb[1],
                font_h=0.0092,
                pitch_ratio=1.22,
                n_lines=min(24, est_l),
                align="left",
                payload_items=tuple(clean),
            )
        )

    pts = target.get("parties") or {}
    tr = target.get("transport") or {}
    rt = target.get("route") or {}
    fr = target.get("freight") or {}
    goods = [g for g in (target.get("goodsItemDetails") or []) if isinstance(g, Mapping)]
    neg_raw = str(target.get("negotiability") or "non_negotiable")

    # Continuation pages (Page 1+)
    if g_page.page_index > 0:
        if target.get("billOfLadingNumber"):
            _push("bl_number", [("bl_number", str(target["billOfLadingNumber"]))])
        if tr.get("carrierName"):
            _push("carrier_name", [("carrier_name", str(tr["carrierName"]))])
        if g_page.page_archetype in ("rider_table", "rider_inline", "mixed_cont") and page_ctrs:
            split_qty: dict[str, int] = {}
            for g in goods:
                for sp in g.get("splitGoodsPlacement") or []:
                    if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                        split_qty[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])
            prim_pkg = (
                goods[0]["numberAndTypeOfPackages"][0]
                if (goods and goods[0].get("numberAndTypeOfPackages"))
                else {"packageFamily": "PACKAGE"}
            )
            ctr_items: list[tuple[str, str]] = []
            for ci, c in enumerate(page_ctrs):
                eid = str(c.get("equipmentIdentifier") or "").strip()
                if eid:
                    ctr_items.append((f"c{ci}:id", eid))
                sz = surf.format_eq_size_type(c, on_rider=True)
                if sz:
                    ctr_items.append((f"c{ci}:size", sz))
                seals_s = [surf.format_seal_plain(sl, on_rider=True) for sl in (c.get("seals") or []) if isinstance(sl, Mapping) and sl.get("sealNumber")]
                if seals_s:
                    ctr_items.append((f"c{ci}:seal", " / ".join(seals_s)))
                if eid in split_qty:
                    ctr_items.append((f"c{ci}:alloc", surf.format_package_surface({**prim_pkg, "packageQuantity": split_qty[eid]})))
                if c.get("verifiedGrossMass"):
                    ctr_items.append((f"c{ci}:vgm", f"VGM: {surf.format_measure(c['verifiedGrossMass'])}"))
                ts = c.get("temperatureSetpoint")
                if isinstance(ts, Mapping) and ts.get("value") is not None:
                    tu = "°C" if str(ts.get("unit") or "C").lower().startswith("c") else "°F"
                    ctr_items.append((f"c{ci}:temp", f"{ts['value']} {tu}"))
            _push("container_manifest_block", ctr_items, n_sub_override=len(page_ctrs))
        return blocks

    # ---- Page 0 Full R35 Logical Clerk Blocks ----
    if target.get("billOfLadingNumber"):
        _push("bl_number", [("bl_number", str(target["billOfLadingNumber"]))])
    if target.get("bookingNumber"):
        _push("booking_no", [("booking_no", str(target["bookingNumber"]))])
    alt_refs = []
    for k_alt, pfx in (("documentNumber", "DOC: "), ("masterBillOfLadingNumber", "MBL: "), ("originalBillOfLadingNumber", "OBL: ")):
        if target.get(k_alt):
            alt_refs.append(("alt_doc_ref", f"{pfx}{target[k_alt]}"))
    if alt_refs:
        _push("alt_doc_ref", alt_refs)
    if tr.get("carrierName"):
        cc = str(tr.get("carrierCode") or "").strip()
        _push("carrier_name", [("carrier_name", f"{tr['carrierName']} ({cc})" if cc else str(tr["carrierName"]))])

    # Party blocks (+ optional right_corner ID micro-blocks!)
    def _build_party(role_pfx: str, block_role: str, party: Any, *, is_consignee: bool = False, corner_role: str | None = None) -> None:
        has_p = isinstance(party, Mapping) and bool(party)
        main_items: list[tuple[str, str]] = []
        id_items: list[tuple[str, str]] = []
        if is_consignee and neg_raw == "negotiable":
            nm = str(party.get("name") or "").strip() if has_p else ""
            if not nm:
                _push(block_role, [("name", "TO ORDER")])
                return
            if "ORDER" not in nm.upper():
                pref = rng.choice(("TO ORDER OF", "TO THE ORDER OF"))
                main_items.append(("name", f"{pref} {nm}"))
            else:
                main_items.append(("name", nm))
        elif has_p and party.get("name"):
            main_items.append(("name", str(party["name"])))
        if has_p:
            if party.get("addressLine"):
                main_items.append(("addr", str(party["addressLine"])))
            pc = str(party.get("country") or "")
            for pid in party.get("partyIdentifiers") or []:
                if isinstance(pid, Mapping) and pid.get("value"):
                    fmt_id = surf.format_party_id_line(pid, pc, "", role_key=role_pfx) if pid.get("identifierType") else f"ID: {pid['value']}"
                    id_items.append(("id", fmt_id))
            cd = party.get("contactDetails")
            if isinstance(cd, Mapping):
                tel_lbl = surf.tel_label_for_party(role_pfx)
                if cd.get("contactName"):
                    main_items.append(("contact", f"{surf.doc_attn_lbl} {cd['contactName']}"))
                for ph in cd.get("phoneNumbers") or []:
                    main_items.append(("contact", f"{tel_lbl} {ph}"))
                for em in cd.get("emailAddresses") or []:
                    main_items.append(("contact", f"{surf.doc_email_lbl} {em}"))
                for wb in cd.get("websiteUrls") or []:
                    main_items.append(("contact", str(wb)))
        if id_items and corner_role and clerk_style.party_id_style == "right_corner":
            _push(corner_role, id_items)
        else:
            main_items.extend(id_items)
        _push(block_role, main_items)

    _build_party("shipper", "shipper_block", pts.get("shipper"), corner_role="shipper_id_corner")
    _build_party("consignee", "consignee_block", pts.get("consignee"), is_consignee=True, corner_role="consignee_id_corner")
    notify_list = [np_i for np_i in (pts.get("notifyParties") or []) if isinstance(np_i, Mapping)]
    if notify_list:
        notify_items: list[tuple[str, str]] = []
        notify_id_items: list[tuple[str, str]] = []
        for n_idx, np_i in enumerate(notify_list):
            if n_idx > 0:
                notify_items.append(("also_notify", "ALSO NOTIFY:"))
            if np_i.get("sameAs") and not np_i.get("name"):
                notify_items.append(("name", "SAME AS CONSIGNEE"))
                continue
            if np_i.get("name"):
                notify_items.append(("name", str(np_i["name"])))
            if np_i.get("addressLine"):
                notify_items.append(("addr", str(np_i["addressLine"])))
            pc_n = str(np_i.get("country") or "")
            for pid in np_i.get("partyIdentifiers") or []:
                if isinstance(pid, Mapping) and pid.get("value"):
                    fmt_id = (
                        surf.format_party_id_line(pid, pc_n, "", role_key="notify")
                        if pid.get("identifierType")
                        else f"ID: {pid['value']}"
                    )
                    if n_idx == 0 and clerk_style.party_id_style == "right_corner":
                        notify_id_items.append(("id", fmt_id))
                    else:
                        notify_items.append(("id", fmt_id))
            cd_n = np_i.get("contactDetails")
            if isinstance(cd_n, Mapping):
                tel_lbl_n = surf.tel_label_for_party("notify")
                if cd_n.get("contactName"):
                    notify_items.append(("contact", f"{surf.doc_attn_lbl} {cd_n['contactName']}"))
                for ph in cd_n.get("phoneNumbers") or []:
                    notify_items.append(("contact", f"{tel_lbl_n} {ph}"))
                for em in cd_n.get("emailAddresses") or []:
                    notify_items.append(("contact", f"{surf.doc_email_lbl} {em}"))
                for wb in cd_n.get("websiteUrls") or []:
                    notify_items.append(("contact", str(wb)))
        if notify_id_items:
            _push("notify_id_corner", notify_id_items)
        _push("notify_block", notify_items)
    if pts.get("deliveryAgent"):
        _build_party("delivery_agent", "delivery_agent_block", pts["deliveryAgent"])
    if pts.get("forwardingAgent"):
        _build_party("forwarding_agent", "forwarding_agent_block", pts["forwardingAgent"])
    if pts.get("consolidator"):
        _build_party("consolidator", "consolidator_block", pts["consolidator"])

    # Transport & Route
    v_nm = str(tr.get("vesselName") or "").strip()
    v_voy = str(tr.get("voyageNumber") or "").strip()
    v_imo = f"IMO {tr['vesselImoNumber']}" if tr.get("vesselImoNumber") else ""
    if clerk_style.merge_vessel_voyage:
        parts = [x for x in (v_nm, v_voy, v_imo) if x]
        if parts:
            sep = rng.choice((" / ", "  "))
            _push("vessel_voyage_block", [("vessel_voyage", sep.join(parts))])
    else:
        if v_nm:
            _push("vessel_only_block", [("vessel", f"{v_nm} {v_imo}".strip())])
        if v_voy:
            _push("voyage_only_block", [("voyage", v_voy)])

    for rk, br in (
        ("placeOfReceipt", "place_receipt_block"),
        ("portOfLoading", "port_loading_block"),
        ("portOfDischarge", "port_discharge_block"),
        ("transshipmentPort", "transshipment_block"),
    ):
        loc = rt.get(rk)
        if loc:
            val_l = surf.format_location(loc)
            if val_l:
                _push(br, [(rk, val_l)])
    deliv_items: list[tuple[str, str]] = []
    pd_val = surf.format_location(rt["placeOfDelivery"]) if rt.get("placeOfDelivery") else ""
    fd_val = surf.format_location(rt["finalDestination"]) if rt.get("finalDestination") else ""
    if pd_val:
        deliv_items.append(("placeOfDelivery", pd_val))
    if fd_val and fd_val.upper() != pd_val.upper():
        deliv_items.append(("finalDestination", f"FINAL DEST: {fd_val}" if pd_val else fd_val))
    if deliv_items:
        _push("place_delivery_block", deliv_items)

    sm = target.get("serviceMode")
    if isinstance(sm, Mapping):
        lm = str(sm.get("loadMode") or "")
        lm_s = "FCL/FCL" if lm == "FULL_CONTAINER_LOAD" else ("LCL/LCL" if lm == "LESS_THAN_CONTAINER_LOAD" else lm.replace("_", " "))
        st_s = "/".join(str(x) for x in (sm.get("receiptStage"), sm.get("deliveryStage")) if x)
        sm_txt = f"{lm_s} {st_s}".strip()
        if sm_txt:
            _push("service_mode_block", [("service_mode", sm_txt)])

    # Goods blocks
    marks_items, pkgs_items, desc_items, wt_items, vol_items = [], [], [], [], []
    split_qty_p0: dict[str, int] = {}
    for g in goods:
        if g.get("description"):
            desc_items.append(("desc", str(g["description"])))
        hs_l = [surf.format_hs_code(str(h)) for h in (g.get("hsCodes") or []) if h]
        if hs_l:
            desc_items.append(("hs", f"{surf.hs_lbl} {', '.join(hs_l)}"))
        m_l = [str(m) for m in (g.get("marksAndNumbers") or []) if m]
        if m_l:
            marks_items.append(("marks", ", ".join(m_l)))
        for pk in g.get("numberAndTypeOfPackages") or []:
            if isinstance(pk, Mapping):
                pk_s = (
                    surf.format_package_surface(pk)
                    if pk.get("packageFamily")
                    else f"{pk.get('packageQuantity', '')} {pk.get('typeOfPackages') or ''}".strip()
                )
                if pk_s:
                    pkgs_items.append(("pkgs", pk_s))
        if g.get("grossWeight"):
            wt_items.append(("gross_wt", surf.format_measure(g["grossWeight"])))
        if g.get("netWeight"):
            desc_items.append(("net_wt", f"NET: {surf.format_measure(g['netWeight'])}"))
        if g.get("volume"):
            vol_items.append(("vol", surf.format_measure(g["volume"])))
        ori = g.get("origin")
        if isinstance(ori, Mapping) and (ori.get("name") or ori.get("identifier")):
            o_s = " / ".join(str(x) for x in (ori.get("name"), ori.get("identifier")) if x)
            desc_items.append(("origin", f"ORIGIN: {o_s}"))
        for dg in g.get("dangerousGoods") or []:
            if isinstance(dg, Mapping):
                bits = []
                if dg.get("unNumber"):
                    bits.append(f"UN {dg['unNumber']}")
                if dg.get("hazardCategory"):
                    bits.append(f"IMDG CLASS {V30_DG_HC_MAP.get(str(dg['hazardCategory']), str(dg['hazardCategory']))}")
                pg_m = {"GREAT_DANGER": "PG I", "MEDIUM_DANGER": "PG II", "MINOR_DANGER": "PG III"}
                if dg.get("packingGroupCategory"):
                    bits.append(pg_m.get(str(dg["packingGroupCategory"]), str(dg["packingGroupCategory"])))
                fp = dg.get("flashPoint")
                if isinstance(fp, Mapping) and isinstance(fp.get("temperature"), Mapping) and fp["temperature"].get("value") is not None:
                    tu = "°C" if str(fp["temperature"].get("unit") or "C").lower().startswith("c") else "°F"
                    bits.append(f"FLASHPOINT {fp['temperature']['value']} {tu}")
                if bits:
                    desc_items.append(("dg", " / ".join(bits)))
        for hi in g.get("handlingInstructions") or []:
            desc_items.append(("handling", f"HANDLING: {hi}"))
        for sp in g.get("splitGoodsPlacement") or []:
            if isinstance(sp, Mapping) and sp.get("equipmentIdentifier") and sp.get("packageQuantity") is not None:
                split_qty_p0[str(sp["equipmentIdentifier"]).strip()] = int(sp["packageQuantity"])

    _push("goods_marks_block", marks_items)
    _push("goods_pkgs_block", pkgs_items)
    _push("goods_desc_block", desc_items)
    _push("goods_gross_wt_block", wt_items)
    _push("goods_vol_block", vol_items)

    # Page-0 Container Manifest Block (atomic, coherent block for all P0 containers!)
    if page_ctrs:
        prim_pkg_p0 = (
            goods[0]["numberAndTypeOfPackages"][0]
            if (goods and goods[0].get("numberAndTypeOfPackages"))
            else {"packageFamily": "PACKAGE"}
        )
        ctr_items = []
        for ci, c in enumerate(page_ctrs):
            eid = str(c.get("equipmentIdentifier") or "").strip()
            if eid:
                ctr_items.append((f"c{ci}:id", eid))
            sz = surf.format_eq_size_type(c)
            if sz:
                ctr_items.append((f"c{ci}:size", sz))
            seals_s = [surf.format_seal_plain(sl) for sl in (c.get("seals") or []) if isinstance(sl, Mapping) and sl.get("sealNumber")]
            if seals_s:
                ctr_items.append((f"c{ci}:seal", " / ".join(seals_s)))
            if eid in split_qty_p0:
                ctr_items.append((f"c{ci}:alloc", surf.format_package_surface({**prim_pkg_p0, "packageQuantity": split_qty_p0[eid]})))
            if c.get("verifiedGrossMass"):
                ctr_items.append((f"c{ci}:vgm", f"VGM: {surf.format_measure(c['verifiedGrossMass'])}"))
            ts = c.get("temperatureSetpoint")
            if isinstance(ts, Mapping) and ts.get("value") is not None:
                tu = "°C" if str(ts.get("unit") or "C").lower().startswith("c") else "°F"
                ctr_items.append((f"c{ci}:temp", f"SET TEMP: {ts['value']} {tu}"))
        _push("container_manifest_block", ctr_items, n_sub_override=len(page_ctrs))

    # Optional aligned Cargo Remarks Blocks (authentic commercial clauses — NEVER scattered confetti!)
    has_ctrs = bool(target.get("containerInformation"))
    if clerk_style.n_cargo_remarks_blocks >= 1:
        r0_lines = [
            ("clause", "SHIPPER'S LOAD, STOW AND COUNT" if has_ctrs else "SHIPPER'S WEIGHT, MEASURE AND COUNT"),
            ("clause", "SAID TO CONTAIN" if has_ctrs else "SAID BY SHIPPER TO CONTAIN"),
            ("clause", f"P.O. NO. {rng.randint(100000, 999999)}"),
        ]
        _push("cargo_remarks_0", r0_lines)
    if clerk_style.n_cargo_remarks_blocks >= 2:
        tot_ctrs = len(target.get("containerInformation") or [])
        say_line = f"SAY: {tot_ctrs} CONTAINER(S) ONLY" if has_ctrs else "CLEAN ON BOARD — CARGO STOWED UNDER DECK"
        r1_lines = [
            ("clause", say_line),
            ("clause", "ALL DESTINATION THC AND LOCAL CHARGES FOR CONSIGNEE'S ACCOUNT"),
        ]
        _push("cargo_remarks_1", r1_lines)

    # Freight & Execution blocks
    if fr.get("paymentArrangement"):
        arr_u = str(fr["paymentArrangement"]).replace("_", " ").upper()
        _push("freight_terms_block", [("freight_terms", f"FREIGHT {arr_u}")])
    if fr.get("paymentPlace"):
        fpl = surf.format_location(fr["paymentPlace"])
        if fpl:
            _push("freight_place_block", [("freight_place", fpl)])
    if target.get("shippedOnBoardDate"):
        _push("sob_stamp_block", [("sob_date", f"SHIPPED ON BOARD: {date_fmt_fn(target['shippedOnBoardDate'])}")])
    poi = surf.format_location(target["placeOfIssue"]) if target.get("placeOfIssue") else ""
    idt = date_fmt_fn(target["issueDate"]) if target.get("issueDate") else ""
    if clerk_style.merge_issue_place_date and poi and idt:
        _push("issue_combined_block", [("issue_combined", f"{poi},  {idt}")])
    else:
        if poi:
            _push("issue_place_block", [("issue_place", poi)])
        if idt:
            _push("issue_date_block", [("issue_date", idt)])
    if target.get("numberOfOriginals") is not None and str(target["numberOfOriginals"]).strip():
        _push("num_originals_block", [("num_originals", str(target["numberOfOriginals"]))])

    return blocks
