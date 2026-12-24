"""Canonical, corridor-free structural contracts and vector encodings for Flow v6.

Every continuous target is normalized to `[0, 1]` with explicit, invertible physical
ranges (e.g., typography floor >= 5.2 pt, explicit page ink frame `[x1, y1, x2, y2]`,
and parent-relative coordinates for table children so column tracks never drift).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Discrete vocabularies (explicit, compact, zero corridor!)
# ---------------------------------------------------------------------------

FORM_STYLES: tuple[str, ...] = ("ruled_grid", "semi_ruled", "open_text")
CARRIER_TIERS: tuple[str, ...] = ("major_liner", "regional_liner", "forwarder_hbl", "unknown")
DOCUMENT_TYPES: tuple[str, ...] = (
    "BILL_OF_LADING",
    "SEA_WAYBILL",
    "HBL",
    "MBL",
    "MULTIMODAL",
)
NEGOTIABILITY_VALUES: tuple[str, ...] = ("negotiable", "non_negotiable", "unknown")

# 3 + 4 + 5 + 3 + 2 (has_logo, has_stamp) = 17-D strictly corridor-free style context
STYLE_CONTEXT_DIM: int = (
    len(FORM_STYLES) + len(CARRIER_TIERS) + len(DOCUMENT_TYPES) + len(NEGOTIABILITY_VALUES) + 2
)

NODE_TYPES: tuple[str, ...] = (
    "header_banner",
    "id_refs_cell",
    "party_shipper",
    "party_consignee",
    "party_notify",
    "party_delivery_agent",
    "party_forwarding_agent",
    "party_other",
    "transport_cell",
    "route_cell",
    "cargo_table",
    "cargo_col_header",
    "cargo_col_body",
    "cargo_inline_block",
    "equipment_alloc_strip",
    "freight_block",
    "legal_filler_block",
    "footer_exec_block",
)
NODE_TYPE_INDEX: dict[str, int] = {name: i for i, name in enumerate(NODE_TYPES)}

COLUMN_ROLES: tuple[str, ...] = (
    "none",
    "marks",
    "packages",
    "description",
    "weight",
    "measurement",
    "container_id",
    "seal",
    "other",
)
COLUMN_ROLE_INDEX: dict[str, int] = {name: i for i, name in enumerate(COLUMN_ROLES)}

BORDER_STYLES: tuple[str, ...] = ("full_box", "top_bottom", "left_rule", "open")
BORDER_STYLE_INDEX: dict[str, int] = {name: i for i, name in enumerate(BORDER_STYLES)}

PAGE_FUNCTION_NAMES: tuple[str, ...] = (
    "cover_header",
    "parties",
    "route",
    "cargo_table",
    "cargo_inline",
    "equipment_schedule",
    "freight",
    "legal_terms",
    "signature",
)
PAGE_FUNCTION_INDEX: dict[str, int] = {name: i for i, name in enumerate(PAGE_FUNCTION_NAMES)}

MAX_ELEMENTS_PER_PAGE: int = 64
MAX_TRACK_GROUPS: int = 16
MAX_ROW_BANDS: int = 16

# Per-element continuous flowed target:
# [cx, cy, w, h, font_pt_norm, line_height_norm, pad_norm, align_left, align_center, align_right]
ELEMENT_CONT_DIM: int = 10

# Per-element text demand conditioning vector:
# [total_chars_norm, max_word_em_norm, total_advance_em_norm, est_lines_25ch_norm,
#  est_lines_45ch_norm, digit_ratio]
DEMAND_DIM: int = 6

# Page-level continuous flowed global frame:
# [aspect_norm, frame_x1, frame_y1, frame_x2, frame_y2, gutter_x, seam_y, footer_y,
#  col_gap_norm, rule_density_norm, base_font_norm, vertical_fill_ratio]
GLOBAL_FRAME_DIM: int = 12

# Physical calibration bounds for invertible normalization
FONT_PT_MIN: float = 5.2
FONT_PT_MAX: float = 16.0
LINE_HEIGHT_MIN: float = 1.05
LINE_HEIGHT_MAX: float = 1.65
ASPECT_MIN: float = 0.55
ASPECT_MAX: float = 1.15


def _clamp01(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"Non-finite continuous value: {value!r}")
    return max(0.0, min(1.0, float(value)))


def normalize_font_pt(font_pt: float) -> float:
    """Map physical font size in points (`[5.2, 16.0]`) to `[0, 1]`."""
    return _clamp01((float(font_pt) - FONT_PT_MIN) / (FONT_PT_MAX - FONT_PT_MIN))


def denormalize_font_pt(font_pt_norm: float) -> float:
    """Invert `normalize_font_pt` cleanly back to physical points (`>= 5.2 pt`)."""
    return FONT_PT_MIN + _clamp01(font_pt_norm) * (FONT_PT_MAX - FONT_PT_MIN)


def normalize_line_height(line_height: float) -> float:
    """Map line-height multiplier (`[1.05, 1.65]`) to `[0, 1]`."""
    return _clamp01((float(line_height) - LINE_HEIGHT_MIN) / (LINE_HEIGHT_MAX - LINE_HEIGHT_MIN))


def denormalize_line_height(line_height_norm: float) -> float:
    """Invert `normalize_line_height` back to CSS line-height multiplier."""
    return LINE_HEIGHT_MIN + _clamp01(line_height_norm) * (LINE_HEIGHT_MAX - LINE_HEIGHT_MIN)


def normalize_aspect(aspect_ratio: float) -> float:
    """Map page `width / height` ratio (`[0.55, 1.15]`) to `[0, 1]`."""
    return _clamp01((float(aspect_ratio) - ASPECT_MIN) / (ASPECT_MAX - ASPECT_MIN))


def denormalize_aspect(aspect_norm: float) -> float:
    """Invert `normalize_aspect` back to `width / height`."""
    return ASPECT_MIN + _clamp01(aspect_norm) * (ASPECT_MAX - ASPECT_MIN)


def encode_text_demand(
    *,
    total_chars: int,
    max_word_em: float,
    total_advance_em: float,
    digit_chars: int,
) -> tuple[float, float, float, float, float, float]:
    """Build the 6-D content-demand vector strictly available before rendering.

    Uses log-scaled text volume plus line-wrap demand at narrow (25-em) and wide
    (45-em) column widths so `FlowV6DiT` allocates physically feasible box dimensions.
    """
    chars = max(0, int(total_chars))
    digits = max(0, min(chars, int(digit_chars)))
    adv_em = max(0.0, float(total_advance_em))
    word_em = max(0.0, float(max_word_em))
    est_lines_25 = adv_em / 25.0
    est_lines_45 = adv_em / 45.0
    return (
        _clamp01(math.log1p(chars) / math.log1p(2500.0)),
        _clamp01(word_em / 30.0),
        _clamp01(math.log1p(adv_em) / math.log1p(1500.0)),
        _clamp01(math.log1p(est_lines_25) / math.log1p(60.0)),
        _clamp01(math.log1p(est_lines_45) / math.log1p(40.0)),
        _clamp01(float(digits) / float(max(chars, 1))),
    )


@dataclass(frozen=True, slots=True)
class StyleContext:
    """Corridor-free document-level layout regime context (`17-D`)."""

    form_style: str = "semi_ruled"
    carrier_tier: str = "unknown"
    document_type: str = "BILL_OF_LADING"
    negotiability: str = "unknown"
    has_logo: bool = False
    has_stamp: bool = False

    def __post_init__(self) -> None:
        if self.form_style not in FORM_STYLES:
            raise ValueError(f"Unknown form_style: {self.form_style!r}")
        if self.carrier_tier not in CARRIER_TIERS:
            raise ValueError(f"Unknown carrier_tier: {self.carrier_tier!r}")
        if self.document_type not in DOCUMENT_TYPES:
            raise ValueError(f"Unknown document_type: {self.document_type!r}")
        if self.negotiability not in NEGOTIABILITY_VALUES:
            raise ValueError(f"Unknown negotiability: {self.negotiability!r}")

    def to_vector(self) -> np.ndarray:
        """Encode strictly corridor-free `17-D` float32 conditioning vector."""
        vec = np.zeros(STYLE_CONTEXT_DIM, dtype=np.float32)
        offset = 0
        vec[offset + FORM_STYLES.index(self.form_style)] = 1.0
        offset += len(FORM_STYLES)
        vec[offset + CARRIER_TIERS.index(self.carrier_tier)] = 1.0
        offset += len(CARRIER_TIERS)
        vec[offset + DOCUMENT_TYPES.index(self.document_type)] = 1.0
        offset += len(DOCUMENT_TYPES)
        vec[offset + NEGOTIABILITY_VALUES.index(self.negotiability)] = 1.0
        offset += len(NEGOTIABILITY_VALUES)
        vec[offset] = 1.0 if self.has_logo else 0.0
        vec[offset + 1] = 1.0 if self.has_stamp else 0.0
        return vec

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> StyleContext:
        if "corridor" in raw:
            raise ValueError("Flow v6 StyleContext forbids `corridor` conditioning.")
        return cls(
            form_style=str(raw["form_style"]),
            carrier_tier=str(raw["carrier_tier"]),
            document_type=str(raw["document_type"]),
            negotiability=str(raw["negotiability"]),
            has_logo=bool(raw["has_logo"]),
            has_stamp=bool(raw["has_stamp"]),
        )


@dataclass(frozen=True, slots=True)
class PageGlobalFrame:
    """Explicit page-level geometry frame (`12-D`), never derived from `1 - margins`."""

    aspect_norm: float
    frame_x1: float
    frame_y1: float
    frame_x2: float
    frame_y2: float
    gutter_x: float
    seam_y: float
    footer_y: float
    col_gap_norm: float
    rule_density_norm: float
    base_font_norm: float
    vertical_fill_ratio: float

    def __post_init__(self) -> None:
        vals = self.to_tuple()
        for name, val in zip(
            (
                "aspect_norm",
                "frame_x1",
                "frame_y1",
                "frame_x2",
                "frame_y2",
                "gutter_x",
                "seam_y",
                "footer_y",
                "col_gap_norm",
                "rule_density_norm",
                "base_font_norm",
                "vertical_fill_ratio",
            ),
            vals,
            strict=True,
        ):
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"PageGlobalFrame.{name} out of [0, 1]: {val!r}")
        if self.frame_x2 <= self.frame_x1 or self.frame_y2 <= self.frame_y1:
            raise ValueError(
                f"Degenerate printable frame: [{self.frame_x1}, {self.frame_y1}, "
                f"{self.frame_x2}, {self.frame_y2}]"
            )

    def to_tuple(self) -> tuple[float, ...]:
        return (
            self.aspect_norm,
            self.frame_x1,
            self.frame_y1,
            self.frame_x2,
            self.frame_y2,
            self.gutter_x,
            self.seam_y,
            self.footer_y,
            self.col_gap_norm,
            self.rule_density_norm,
            self.base_font_norm,
            self.vertical_fill_ratio,
        )

    def to_vector(self) -> np.ndarray:
        return np.asarray(self.to_tuple(), dtype=np.float32)

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PageGlobalFrame:
        return cls(**{k: float(raw[k]) for k in cls.__slots__})


@dataclass(frozen=True, slots=True)
class FlowV6Element:
    """One concrete semantic/structural block or table column on a page (`M <= 64`)."""

    node_type: str
    parent_idx: int
    track_x_group: int
    row_band_group: int
    column_role: str
    border_style: str
    demand: tuple[float, float, float, float, float, float]
    # Continuous geometry + typography target (parent-relative cx, cy, w, h in [0, 1])
    cx: float
    cy: float
    w: float
    h: float
    font_pt_norm: float
    line_height_norm: float
    pad_norm: float
    align_left: float
    align_center: float
    align_right: float
    # Auxiliary audit metadata (never leaked as customer text)
    n_regions: int = 0
    total_chars: int = 0
    total_advance_em: float = 0.0
    source_kind: str = "semantic"

    def __post_init__(self) -> None:
        if self.node_type not in NODE_TYPE_INDEX:
            raise ValueError(f"Unknown node_type: {self.node_type!r}")
        if self.column_role not in COLUMN_ROLE_INDEX:
            raise ValueError(f"Unknown column_role: {self.column_role!r}")
        if self.border_style not in BORDER_STYLE_INDEX:
            raise ValueError(f"Unknown border_style: {self.border_style!r}")
        if self.parent_idx < -1 or self.parent_idx >= MAX_ELEMENTS_PER_PAGE:
            raise ValueError(f"Invalid parent_idx: {self.parent_idx}")
        if not (0 <= self.track_x_group < MAX_TRACK_GROUPS):
            raise ValueError(f"Invalid track_x_group: {self.track_x_group}")
        if not (0 <= self.row_band_group < MAX_ROW_BANDS):
            raise ValueError(f"Invalid row_band_group: {self.row_band_group}")
        if len(self.demand) != DEMAND_DIM or any(
            not math.isfinite(x) or not (0.0 <= x <= 1.0) for x in self.demand
        ):
            raise ValueError(f"Invalid 6-D demand vector: {self.demand!r}")
        for name, val in zip(
            (
                "cx",
                "cy",
                "w",
                "h",
                "font_pt_norm",
                "line_height_norm",
                "pad_norm",
                "align_left",
                "align_center",
                "align_right",
            ),
            self.to_cont_tuple(),
            strict=True,
        ):
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"FlowV6Element.{name} out of [0, 1]: {val!r}")
        if self.w <= 0.0 or self.h <= 0.0:
            raise ValueError(f"Degenerate element dimensions: w={self.w}, h={self.h}")

    def to_cont_tuple(self) -> tuple[float, ...]:
        return (
            self.cx,
            self.cy,
            self.w,
            self.h,
            self.font_pt_norm,
            self.line_height_norm,
            self.pad_norm,
            self.align_left,
            self.align_center,
            self.align_right,
        )

    def to_cont_vector(self) -> np.ndarray:
        return np.asarray(self.to_cont_tuple(), dtype=np.float32)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_type": self.node_type,
            "parent_idx": int(self.parent_idx),
            "track_x_group": int(self.track_x_group),
            "row_band_group": int(self.row_band_group),
            "column_role": self.column_role,
            "border_style": self.border_style,
            "demand": [round(float(x), 5) for x in self.demand],
            "cx": round(float(self.cx), 5),
            "cy": round(float(self.cy), 5),
            "w": round(float(self.w), 5),
            "h": round(float(self.h), 5),
            "font_pt_norm": round(float(self.font_pt_norm), 5),
            "line_height_norm": round(float(self.line_height_norm), 5),
            "pad_norm": round(float(self.pad_norm), 5),
            "align_left": round(float(self.align_left), 4),
            "align_center": round(float(self.align_center), 4),
            "align_right": round(float(self.align_right), 4),
            "n_regions": int(self.n_regions),
            "total_chars": int(self.total_chars),
            "total_advance_em": round(float(self.total_advance_em), 3),
            "source_kind": self.source_kind,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FlowV6Element:
        demand_raw = raw["demand"]
        if len(demand_raw) != DEMAND_DIM:
            raise ValueError(f"Expected {DEMAND_DIM}-D demand, got {len(demand_raw)}")
        return cls(
            node_type=str(raw["node_type"]),
            parent_idx=int(raw["parent_idx"]),
            track_x_group=int(raw["track_x_group"]),
            row_band_group=int(raw["row_band_group"]),
            column_role=str(raw["column_role"]),
            border_style=str(raw["border_style"]),
            demand=(
                float(demand_raw[0]),
                float(demand_raw[1]),
                float(demand_raw[2]),
                float(demand_raw[3]),
                float(demand_raw[4]),
                float(demand_raw[5]),
            ),
            cx=float(raw["cx"]),
            cy=float(raw["cy"]),
            w=float(raw["w"]),
            h=float(raw["h"]),
            font_pt_norm=float(raw["font_pt_norm"]),
            line_height_norm=float(raw["line_height_norm"]),
            pad_norm=float(raw["pad_norm"]),
            align_left=float(raw["align_left"]),
            align_center=float(raw["align_center"]),
            align_right=float(raw["align_right"]),
            n_regions=int(raw.get("n_regions", 0)),
            total_chars=int(raw.get("total_chars", 0)),
            total_advance_em=float(raw.get("total_advance_em", 0.0)),
            source_kind=str(raw.get("source_kind", "semantic")),
        )


@dataclass(frozen=True, slots=True)
class FlowV6PageRecord:
    """One compiled multi-page structural record (Page 0 or Continuation)."""

    page_index: int
    total_pages: int
    raster_sha256: str
    width_px: int
    height_px: int
    effective_dpi: float
    page_functions: tuple[str, ...]
    global_frame: PageGlobalFrame
    elements: tuple[FlowV6Element, ...]
    n_regions_total: int
    n_tracks: int
    n_rules: int
    has_pdf_anchors: bool
    has_tatr_table: bool

    def __post_init__(self) -> None:
        if self.page_index < 0 or self.total_pages < 1 or self.page_index >= self.total_pages:
            raise ValueError(
                f"Invalid page_index={self.page_index} for total_pages={self.total_pages}"
            )
        if not (1 <= len(self.elements) <= MAX_ELEMENTS_PER_PAGE):
            raise ValueError(
                f"Element count {len(self.elements)} outside [1, {MAX_ELEMENTS_PER_PAGE}]"
            )
        for fn in self.page_functions:
            if fn not in PAGE_FUNCTION_INDEX:
                raise ValueError(f"Unknown page function: {fn!r}")
        for idx, el in enumerate(self.elements):
            if el.parent_idx >= idx:
                raise ValueError(
                    f"Element {idx} parent_idx={el.parent_idx} must point to an earlier node or -1"
                )

    def page_function_vector(self) -> np.ndarray:
        vec = np.zeros(len(PAGE_FUNCTION_NAMES), dtype=np.float32)
        for fn in self.page_functions:
            vec[PAGE_FUNCTION_INDEX[fn]] = 1.0
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": int(self.page_index),
            "total_pages": int(self.total_pages),
            "raster_sha256": self.raster_sha256,
            "width_px": int(self.width_px),
            "height_px": int(self.height_px),
            "effective_dpi": round(float(self.effective_dpi), 2),
            "page_functions": list(self.page_functions),
            "global_frame": self.global_frame.to_dict(),
            "elements": [el.to_dict() for el in self.elements],
            "n_regions_total": int(self.n_regions_total),
            "n_tracks": int(self.n_tracks),
            "n_rules": int(self.n_rules),
            "has_pdf_anchors": bool(self.has_pdf_anchors),
            "has_tatr_table": bool(self.has_tatr_table),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FlowV6PageRecord:
        return cls(
            page_index=int(raw["page_index"]),
            total_pages=int(raw["total_pages"]),
            raster_sha256=str(raw["raster_sha256"]),
            width_px=int(raw["width_px"]),
            height_px=int(raw["height_px"]),
            effective_dpi=float(raw["effective_dpi"]),
            page_functions=tuple(str(x) for x in raw["page_functions"]),
            global_frame=PageGlobalFrame.from_dict(raw["global_frame"]),
            elements=tuple(FlowV6Element.from_dict(e) for e in raw["elements"]),
            n_regions_total=int(raw["n_regions_total"]),
            n_tracks=int(raw["n_tracks"]),
            n_rules=int(raw["n_rules"]),
            has_pdf_anchors=bool(raw["has_pdf_anchors"]),
            has_tatr_table=bool(raw["has_tatr_table"]),
        )


@dataclass(frozen=True, slots=True)
class FlowV6DocumentRecord:
    """Complete leak-free multi-page structural supervision record for Flow v6."""

    schema_version: int
    pdf_id: str
    source_document_id: str
    family_group_id: str
    split: str
    source_cohort: str
    label_source: str
    style: StyleContext
    demand_summary: dict[str, Any]
    pages: tuple[FlowV6PageRecord, ...]

    def __post_init__(self) -> None:
        if self.schema_version != 1:
            raise ValueError(f"Unsupported FlowV6DocumentRecord version: {self.schema_version}")
        if self.split not in ("train", "val"):
            raise ValueError(f"Invalid split: {self.split!r}")
        if not self.pages:
            raise ValueError(f"Document {self.pdf_id} has zero pages")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pdf_id": self.pdf_id,
            "source_document_id": self.source_document_id,
            "family_group_id": self.family_group_id,
            "split": self.split,
            "source_cohort": self.source_cohort,
            "label_source": self.label_source,
            "style": self.style.to_dict(),
            "demand_summary": self.demand_summary,
            "pages": [p.to_dict() for p in self.pages],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> FlowV6DocumentRecord:
        return cls(
            schema_version=int(raw["schema_version"]),
            pdf_id=str(raw["pdf_id"]),
            source_document_id=str(raw["source_document_id"]),
            family_group_id=str(raw["family_group_id"]),
            split=str(raw["split"]),
            source_cohort=str(raw["source_cohort"]),
            label_source=str(raw["label_source"]),
            style=StyleContext.from_dict(raw["style"]),
            demand_summary=dict(raw["demand_summary"]),
            pages=tuple(FlowV6PageRecord.from_dict(p) for p in raw["pages"]),
        )
