"""Typed schema, fixed-vector codec, and geometric constraint projector for Track 3 Macro-Layouts.

Encodes all five high-value layout representations beyond bare 8-zone bounding boxes:
  1. 10 semantic macro zones with per-zone typography (`font_height_norm`, `line_pitch_norm`,
     `align`).
  2. Cargo table column sub-grid (`marks`, `pkgs`, `desc`, `weight`, `volume`, seal col, rules).
  3. Optional placement & auxiliary visual slots (`notify_placement`, `delivery_agent_placement`,
     `bl_placement`, `logo_rect`, `stamp_rect`, `has_rider_pages`).
  4. Document-regime conditioning vector (`carrier_tier`, `page_bucket`, `container_bucket`,
     `negotiability`, `corridor`, `form_style`).
  5. Baseline row-sharing & structural boundary hints (`same_row_zone_pairs`, `gutter_x`, `seam_y`,
     `footer_y`).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

MACRO_ZONE_NAMES: tuple[str, ...] = (
    "header_banner",
    "bl_number",
    "shipper",
    "consignee",
    "notify",
    "delivery_agent",
    "route_vessel",
    "cargo_header",
    "cargo_body",
    "footer_issue",
)

ZONE_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(MACRO_ZONE_NAMES)}

# 21 fine-grained macro field slots (Proposal #1) partitioning Page 0 into individual
# field-level cells (`route_vessel` split into 6 route/vessel cells, `footer_issue` split
# into 5 freight/totals/issue/date/signature cells, plus `booking_export_ref` and
# `forwarding_agent`). Every fine slot maps deterministically to a parent coarse macro zone.
FINE_SLOT_NAMES: tuple[str, ...] = (
    "header_banner",
    "bl_number",
    "booking_export_ref",
    "shipper",
    "consignee",
    "notify",
    "delivery_agent",
    "forwarding_agent",
    "pre_carriage",
    "place_of_receipt",
    "vessel_voyage",
    "port_of_loading",
    "port_of_discharge",
    "place_of_delivery",
    "cargo_header",
    "cargo_body",
    "freight_terms",
    "declared_totals",
    "place_of_issue",
    "issue_sob_date",
    "signature_stamp",
)

FINE_SLOT_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(FINE_SLOT_NAMES)}
NUM_FINE_SLOTS: int = len(FINE_SLOT_NAMES)  # 21

FINE_TO_COARSE_ZONE: dict[str, str] = {
    "header_banner": "header_banner",
    "bl_number": "bl_number",
    "booking_export_ref": "bl_number",
    "shipper": "shipper",
    "consignee": "consignee",
    "notify": "notify",
    "delivery_agent": "delivery_agent",
    "forwarding_agent": "delivery_agent",
    "pre_carriage": "route_vessel",
    "place_of_receipt": "route_vessel",
    "vessel_voyage": "route_vessel",
    "port_of_loading": "route_vessel",
    "port_of_discharge": "route_vessel",
    "place_of_delivery": "route_vessel",
    "cargo_header": "cargo_header",
    "cargo_body": "cargo_body",
    "freight_terms": "footer_issue",
    "declared_totals": "footer_issue",
    "place_of_issue": "footer_issue",
    "issue_sob_date": "footer_issue",
    "signature_stamp": "footer_issue",
}

COARSE_TO_FINE_SLOTS: dict[str, tuple[str, ...]] = {
    coarse: tuple(f for f in FINE_SLOT_NAMES if FINE_TO_COARSE_ZONE[f] == coarse)
    for coarse in MACRO_ZONE_NAMES
}

FINE_ROUTE_SLOTS: tuple[str, ...] = COARSE_TO_FINE_SLOTS["route_vessel"]
FINE_FOOTER_SLOTS: tuple[str, ...] = COARSE_TO_FINE_SLOTS["footer_issue"]

SAME_ROW_CANDIDATE_PAIRS: tuple[tuple[str, str], ...] = (
    ("header_banner", "bl_number"),
    ("shipper", "bl_number"),
    ("shipper", "delivery_agent"),
    ("consignee", "bl_number"),
    ("consignee", "delivery_agent"),
    ("notify", "delivery_agent"),
)

AlignMode = Literal["left", "center", "right"]
ALIGN_CHOICES: tuple[AlignMode, ...] = ("left", "center", "right")

CarrierTier = Literal["major_liner", "regional_liner", "forwarder_hbl", "unknown"]
CARRIER_TIER_CHOICES: tuple[CarrierTier, ...] = (
    "major_liner",
    "regional_liner",
    "forwarder_hbl",
    "unknown",
)

PageBucket = Literal["1_page", "2_page", "3plus_page"]
PAGE_BUCKET_CHOICES: tuple[PageBucket, ...] = ("1_page", "2_page", "3plus_page")

ContainerBucket = Literal["0_ctr", "1_ctr", "2_4_ctr", "5plus_ctr"]
CONTAINER_BUCKET_CHOICES: tuple[ContainerBucket, ...] = (
    "0_ctr",
    "1_ctr",
    "2_4_ctr",
    "5plus_ctr",
)

NegotiabilityMode = Literal["negotiable", "non_negotiable", "unknown"]
NEGOTIABILITY_CHOICES: tuple[NegotiabilityMode, ...] = (
    "negotiable",
    "non_negotiable",
    "unknown",
)

CorridorMode = Literal["egypt_acid", "uae", "other"]
CORRIDOR_CHOICES: tuple[CorridorMode, ...] = ("egypt_acid", "uae", "other")

FormStyle = Literal["ruled_grid", "semi_ruled", "open_text"]
FORM_STYLE_CHOICES: tuple[FormStyle, ...] = ("ruled_grid", "semi_ruled", "open_text")

NotifyPlacement = Literal["left_stack", "right_column", "bottom_left", "absent"]
NOTIFY_PLACEMENT_CHOICES: tuple[NotifyPlacement, ...] = (
    "left_stack",
    "right_column",
    "bottom_left",
    "absent",
)

DeliveryAgentPlacement = Literal["right_upper", "right_mid", "bottom_left", "absent"]
DELIVERY_AGENT_PLACEMENT_CHOICES: tuple[DeliveryAgentPlacement, ...] = (
    "right_upper",
    "right_mid",
    "bottom_left",
    "absent",
)

BlPlacement = Literal["top_right", "mid_right", "top_left", "top_center"]
BL_PLACEMENT_CHOICES: tuple[BlPlacement, ...] = (
    "top_right",
    "mid_right",
    "top_left",
    "top_center",
)

LabelSource = Literal[
    "gold_real",
    "silver_r33",
    "silver_r33_relaxed",
    "llm_layout_tagged",
    "visual_caption_unlabeled",
    "generated_cvae",
    "generated_flow",
    "generated_dit_flow",
    "inpainted_dit_flow",
    "flowedit_dit_flow",
]
UpperTopology = Literal["quadrant_split", "unified_upper"]

CONDITION_DIM: int = (
    len(CARRIER_TIER_CHOICES)
    + len(PAGE_BUCKET_CHOICES)
    + len(CONTAINER_BUCKET_CHOICES)
    + len(NEGOTIABILITY_CHOICES)
    + len(CORRIDOR_CHOICES)
    + len(FORM_STYLE_CHOICES)
)  # 4 + 3 + 4 + 3 + 3 + 3 = 20
CONDITION_DIM_NO_CORRIDOR: int = CONDITION_DIM - len(CORRIDOR_CHOICES)  # 17

# Layout vector slice specification (100% deterministic, used by CVAE encoder/decoder).
#   - zone_present:         10 dims (binary)
#   - zone_geom_typo:       60 dims (10 zones x [cx, cy, w, h, font_h_scaled, pitch_scaled])
#   - zone_align_onehot:    30 dims (10 zones x 3)
#   - cargo_col_spans:      10 dims (5 cols x [x1, x2])
#   - cargo_col_flags:       3 dims ([has_seal_col, has_h_rules, has_v_rules])
#   - placement_onehot:     12 dims (notify 4 + delivery_agent 4 + bl 4)
#   - aux_rects_and_flags:  11 dims (logo_present + 4, stamp_present + 4, has_rider_pages)
#   - row_hints:             9 dims (gutter_x, seam_y, footer_y + 6 same-row pair flags)
LAYOUT_VECTOR_DIM: int = 10 + 60 + 30 + 10 + 3 + 12 + 11 + 9  # 145
# Upgrade A Flow vector extends `LAYOUT_VECTOR_DIM` with 3 global page descriptors:
#   - aspect_ratio_norm:    1 dim  ([0.60, 0.90] -> [0, 1])
#   - is_unified_upper:     1 dim  (0.0 = quadrant_split, 1.0 = unified_upper)
#   - p0_density_norm:      1 dim  (p0_region_count / 200.0 clamped to [0, 1])
FLOW_VECTOR_DIM: int = LAYOUT_VECTOR_DIM + 3  # 148

# Proposal #1 Set-Transformer / DiT Flow token layout (`DIT_FLOW_DIM = 258`):
#   - 21 fine-slot tokens x 10 dims: [present, cx, cy, w, h, font_h_s, pitch_s, align(3)] = 210
#   - 1 global page/cargo-grid token: cargo_spans(10) + cargo_flags(3) + placement_oh(12)
#     + aux_rects_and_flags(11) + row_hints(9) + flow_global(3) = 48
FINE_SLOT_TOKEN_DIM: int = 10
GLOBAL_TOKEN_DIM: int = 10 + 3 + 12 + 11 + 9 + 3  # 48
DIT_FLOW_DIM: int = NUM_FINE_SLOTS * FINE_SLOT_TOKEN_DIM + GLOBAL_TOKEN_DIM  # 258

ASPECT_MIN: float = 0.60
ASPECT_MAX: float = 0.90
DENSITY_MAX: float = 200.0

FONT_H_MIN: float = 0.005
FONT_H_MAX: float = 0.035
LINE_PITCH_MIN: float = 0.006
LINE_PITCH_MAX: float = 0.055


def _clamp(value: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, value)))


def _one_hot(value: str, choices: tuple[str, ...]) -> list[float]:
    if value not in choices:
        raise ValueError(f"Unexpected categorical value {value!r}; expected one of {choices}")
    return [1.0 if choice == value else 0.0 for choice in choices]


class MacroZoneBox(BaseModel):
    """Normalized Page-0 bounding box and per-zone typography descriptor."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    present: bool = True
    x1: float = Field(default=0.0, ge=0.0, le=1.0)
    y1: float = Field(default=0.0, ge=0.0, le=1.0)
    x2: float = Field(default=0.0, ge=0.0, le=1.0)
    y2: float = Field(default=0.0, ge=0.0, le=1.0)
    font_height_norm: float = Field(default=0.011, ge=0.003, le=0.060)
    line_pitch_norm: float = Field(default=0.015, ge=0.004, le=0.090)
    align: AlignMode = "left"
    n_lines_est: int = Field(default=0, ge=0, le=200)
    visual_cell_snapped: bool = False

    @model_validator(mode="after")
    def _validate_box(self) -> MacroZoneBox:
        if self.present and (self.x2 <= self.x1 + 1e-4 or self.y2 <= self.y1 + 1e-4):
            raise ValueError(
                f"Present MacroZoneBox requires positive area, got "
                f"({self.x1:.4f}, {self.y1:.4f}, {self.x2:.4f}, {self.y2:.4f})"
            )
        return self

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    def as_rect(self) -> tuple[float, float, float, float]:
        return (self.x1, self.y1, self.x2, self.y2)


class CargoColumnSubGrid(BaseModel):
    """Horizontal column geometry and ruling flags for the Page-0 cargo table."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    marks_x1: float = Field(default=0.03, ge=0.0, le=1.0)
    marks_x2: float = Field(default=0.22, ge=0.0, le=1.0)
    pkgs_x1: float = Field(default=0.22, ge=0.0, le=1.0)
    pkgs_x2: float = Field(default=0.35, ge=0.0, le=1.0)
    desc_x1: float = Field(default=0.35, ge=0.0, le=1.0)
    desc_x2: float = Field(default=0.72, ge=0.0, le=1.0)
    weight_x1: float = Field(default=0.72, ge=0.0, le=1.0)
    weight_x2: float = Field(default=0.86, ge=0.0, le=1.0)
    volume_x1: float = Field(default=0.86, ge=0.0, le=1.0)
    volume_x2: float = Field(default=0.97, ge=0.0, le=1.0)
    has_dedicated_seal_col: bool = False
    has_horizontal_rules: bool = True
    has_vertical_rules: bool = True

    @model_validator(mode="after")
    def _validate_order(self) -> CargoColumnSubGrid:
        spans = (
            ("marks", self.marks_x1, self.marks_x2),
            ("pkgs", self.pkgs_x1, self.pkgs_x2),
            ("desc", self.desc_x1, self.desc_x2),
            ("weight", self.weight_x1, self.weight_x2),
            ("volume", self.volume_x1, self.volume_x2),
        )
        for name, a, b in spans:
            if b <= a:
                raise ValueError(f"Cargo column {name} must satisfy x2 > x1, got ({a}, {b})")
        return self


class AuxLayoutSlots(BaseModel):
    """Zone placement regimes and reserved non-text visual regions (logos, stamps, riders)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    notify_placement: NotifyPlacement = "left_stack"
    delivery_agent_placement: DeliveryAgentPlacement = "absent"
    bl_placement: BlPlacement = "top_right"
    logo_rect: tuple[float, float, float, float] | None = None
    stamp_rect: tuple[float, float, float, float] | None = None
    has_rider_pages: bool = False
    n_pages: int = Field(default=1, ge=1, le=20)

    @model_validator(mode="after")
    def _validate_rects(self) -> AuxLayoutSlots:
        for field_name, rect in (("logo_rect", self.logo_rect), ("stamp_rect", self.stamp_rect)):
            if rect is None:
                continue
            x1, y1, x2, y2 = rect
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError(f"Invalid {field_name}: {rect}")
        return self


class LayoutCondition(BaseModel):
    """Document-regime conditioning descriptor controlling CVAE generation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    carrier_tier: CarrierTier = "forwarder_hbl"
    page_bucket: PageBucket = "1_page"
    container_bucket: ContainerBucket = "1_ctr"
    negotiability: NegotiabilityMode = "non_negotiable"
    corridor: CorridorMode = "other"
    form_style: FormStyle = "ruled_grid"

    def to_vector(self, *, include_corridor: bool = True) -> np.ndarray:
        """Encode conditioning fields into a deterministic 20-D (or corridor-free 17-D) vector."""
        vec = (
            _one_hot(self.carrier_tier, CARRIER_TIER_CHOICES)
            + _one_hot(self.page_bucket, PAGE_BUCKET_CHOICES)
            + _one_hot(self.container_bucket, CONTAINER_BUCKET_CHOICES)
            + _one_hot(self.negotiability, NEGOTIABILITY_CHOICES)
            + (_one_hot(self.corridor, CORRIDOR_CHOICES) if include_corridor else [])
            + _one_hot(self.form_style, FORM_STYLE_CHOICES)
        )
        return np.asarray(vec, dtype=np.float32)


class RowSharingHints(BaseModel):
    """Baseline alignment and macro-band separator anchors for Page 0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    same_row_zone_pairs: tuple[tuple[str, str], ...] = ()
    gutter_x: float = Field(default=0.50, ge=0.30, le=0.70)
    seam_y: float = Field(default=0.42, ge=0.20, le=0.68)
    footer_y: float = Field(default=0.80, ge=0.58, le=0.98)


class MacroLayoutBlueprint(BaseModel):
    """Complete conditional macro-layout specification for a Bill of Lading Page 0."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    blueprint_id: str
    source_document_id: str
    label_source: LabelSource
    page_aspect_ratio: float = Field(default=0.707, ge=0.50, le=1.50)
    upper_topology: UpperTopology = "quadrant_split"
    p0_region_count: int = Field(default=110, ge=1, le=500)
    condition: LayoutCondition
    zones: dict[str, MacroZoneBox]
    fine_slots: dict[str, MacroZoneBox] = Field(default_factory=dict)
    cargo_columns: CargoColumnSubGrid
    aux_slots: AuxLayoutSlots
    row_hints: RowSharingHints
    visual_cell_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_zones(self) -> MacroLayoutBlueprint:
        missing = [z for z in MACRO_ZONE_NAMES if z not in self.zones]
        extra = [z for z in self.zones if z not in ZONE_INDEX]
        if missing or extra:
            raise ValueError(f"Zone map mismatch: missing={missing}, extra={extra}")
        if self.fine_slots:
            f_missing = [s for s in FINE_SLOT_NAMES if s not in self.fine_slots]
            f_extra = [s for s in self.fine_slots if s not in FINE_SLOT_INDEX]
            if f_missing or f_extra:
                raise ValueError(f"Fine slot map mismatch: missing={f_missing}, extra={f_extra}")
        return self

    def to_feature_vector(self) -> np.ndarray:
        """Encode full macro-layout state into a normalized 145-D float32 vector."""
        present = np.zeros(len(MACRO_ZONE_NAMES), dtype=np.float32)
        geom_typo = np.zeros((len(MACRO_ZONE_NAMES), 6), dtype=np.float32)
        align_oh = np.zeros((len(MACRO_ZONE_NAMES), len(ALIGN_CHOICES)), dtype=np.float32)

        for idx, zname in enumerate(MACRO_ZONE_NAMES):
            zb = self.zones[zname]
            present[idx] = 1.0 if zb.present else 0.0
            if zb.present:
                fh_s = _clamp(
                    (zb.font_height_norm - FONT_H_MIN) / (FONT_H_MAX - FONT_H_MIN), 0.0, 1.0
                )
                lp_s = _clamp(
                    (zb.line_pitch_norm - LINE_PITCH_MIN) / (LINE_PITCH_MAX - LINE_PITCH_MIN),
                    0.0,
                    1.0,
                )
                geom_typo[idx] = [zb.cx, zb.cy, zb.width, zb.height, fh_s, lp_s]
            else:
                geom_typo[idx] = [0.5, 0.5, 0.1, 0.05, 0.25, 0.25]
            align_oh[idx] = _one_hot(zb.align, ALIGN_CHOICES)

        cc = self.cargo_columns
        cargo_spans = np.asarray(
            [
                cc.marks_x1,
                cc.marks_x2,
                cc.pkgs_x1,
                cc.pkgs_x2,
                cc.desc_x1,
                cc.desc_x2,
                cc.weight_x1,
                cc.weight_x2,
                cc.volume_x1,
                cc.volume_x2,
            ],
            dtype=np.float32,
        )
        cargo_flags = np.asarray(
            [
                1.0 if cc.has_dedicated_seal_col else 0.0,
                1.0 if cc.has_horizontal_rules else 0.0,
                1.0 if cc.has_vertical_rules else 0.0,
            ],
            dtype=np.float32,
        )

        aux = self.aux_slots
        placement_oh = np.asarray(
            _one_hot(aux.notify_placement, NOTIFY_PLACEMENT_CHOICES)
            + _one_hot(aux.delivery_agent_placement, DELIVERY_AGENT_PLACEMENT_CHOICES)
            + _one_hot(aux.bl_placement, BL_PLACEMENT_CHOICES),
            dtype=np.float32,
        )
        logo_vec = (
            [1.0, *aux.logo_rect] if aux.logo_rect is not None else [0.0, 0.04, 0.02, 0.26, 0.09]
        )
        stamp_vec = (
            [1.0, *aux.stamp_rect] if aux.stamp_rect is not None else [0.0, 0.62, 0.80, 0.94, 0.94]
        )
        aux_rects = np.asarray(
            logo_vec + stamp_vec + [1.0 if aux.has_rider_pages else 0.0],
            dtype=np.float32,
        )

        pair_set = {tuple(sorted(p)) for p in self.row_hints.same_row_zone_pairs}
        pair_flags = [
            1.0 if tuple(sorted(cand)) in pair_set else 0.0 for cand in SAME_ROW_CANDIDATE_PAIRS
        ]
        hints_vec = np.asarray(
            [
                self.row_hints.gutter_x,
                self.row_hints.seam_y,
                self.row_hints.footer_y,
                *pair_flags,
            ],
            dtype=np.float32,
        )

        vec = np.concatenate(
            [
                present,
                geom_typo.reshape(-1),
                align_oh.reshape(-1),
                cargo_spans,
                cargo_flags,
                placement_oh,
                aux_rects,
                hints_vec,
            ]
        )
        if vec.shape != (LAYOUT_VECTOR_DIM,):
            raise RuntimeError(f"Expected vector dim {LAYOUT_VECTOR_DIM}, got {vec.shape}")
        return vec.astype(np.float32)

    @classmethod
    def from_feature_vector(
        cls,
        vec: np.ndarray,
        *,
        blueprint_id: str,
        condition: LayoutCondition,
        source_document_id: str = "cvae_sample",
        label_source: LabelSource = "generated_cvae",
        page_aspect_ratio: float = 0.707,
        presence_threshold: float = 0.5,
    ) -> MacroLayoutBlueprint:
        """Decode a 145-D float vector and project onto valid non-overlapping geometry."""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape != (LAYOUT_VECTOR_DIM,):
            raise ValueError(f"Expected {LAYOUT_VECTOR_DIM}-D vector, got {arr.shape}")

        off = 0
        present = arr[off : off + 10]
        off += 10
        geom_typo = arr[off : off + 60].reshape(10, 6)
        off += 60
        align_oh = arr[off : off + 30].reshape(10, 3)
        off += 30
        cargo_spans = arr[off : off + 10]
        off += 10
        cargo_flags = arr[off : off + 3]
        off += 3
        placement_oh = arr[off : off + 12]
        off += 12
        aux_rects = arr[off : off + 11]
        off += 11
        hints = arr[off : off + 9]

        # Mandatory zones always present in a valid B/L blueprint.
        mandatory = {"bl_number", "shipper", "consignee", "route_vessel", "cargo_body"}
        zones: dict[str, MacroZoneBox] = {}
        for idx, zname in enumerate(MACRO_ZONE_NAMES):
            is_present = (zname in mandatory) or (float(present[idx]) >= presence_threshold)
            align_idx = int(np.argmax(align_oh[idx]))
            align = ALIGN_CHOICES[align_idx]
            cx, cy, w, h, fh_s, lp_s = (float(v) for v in geom_typo[idx])
            fh = FONT_H_MIN + _clamp(fh_s, 0.0, 1.0) * (FONT_H_MAX - FONT_H_MIN)
            lp = max(
                fh * 1.08,
                LINE_PITCH_MIN + _clamp(lp_s, 0.0, 1.0) * (LINE_PITCH_MAX - LINE_PITCH_MIN),
            )
            lp = _clamp(lp, LINE_PITCH_MIN, LINE_PITCH_MAX)
            if not is_present:
                zones[zname] = MacroZoneBox(
                    present=False,
                    x1=0.0,
                    y1=0.0,
                    x2=0.0,
                    y2=0.0,
                    font_height_norm=round(fh, 5),
                    line_pitch_norm=round(lp, 5),
                    align=align,
                    n_lines_est=0,
                )
                continue
            w = _clamp(w, 0.08, 0.94)
            h = _clamp(h, 0.022, 0.55)
            x1 = _clamp(cx - 0.5 * w, 0.015, 0.985 - w)
            y1 = _clamp(cy - 0.5 * h, 0.015, 0.985 - h)
            x2 = _clamp(x1 + w, x1 + 0.04, 0.985)
            y2 = _clamp(y1 + h, y1 + 0.018, 0.985)
            n_lines = max(1, min(60, round((y2 - y1) / max(lp, 0.008))))
            zones[zname] = MacroZoneBox(
                present=True,
                x1=round(x1, 5),
                y1=round(y1, 5),
                x2=round(x2, 5),
                y2=round(y2, 5),
                font_height_norm=round(fh, 5),
                line_pitch_norm=round(lp, 5),
                align=align,
                n_lines_est=n_lines,
            )

        # Decode cargo column sub-grid and enforce strict monotonic boundaries.
        raw_bounds = _project_cargo_columns(cargo_spans)
        cargo_cols = CargoColumnSubGrid(
            marks_x1=raw_bounds[0],
            marks_x2=raw_bounds[1],
            pkgs_x1=raw_bounds[2],
            pkgs_x2=raw_bounds[3],
            desc_x1=raw_bounds[4],
            desc_x2=raw_bounds[5],
            weight_x1=raw_bounds[6],
            weight_x2=raw_bounds[7],
            volume_x1=raw_bounds[8],
            volume_x2=raw_bounds[9],
            has_dedicated_seal_col=bool(cargo_flags[0] >= 0.5),
            has_horizontal_rules=bool(cargo_flags[1] >= 0.5),
            has_vertical_rules=bool(cargo_flags[2] >= 0.5),
        )

        notify_p = NOTIFY_PLACEMENT_CHOICES[int(np.argmax(placement_oh[0:4]))]
        deliv_p = DELIVERY_AGENT_PLACEMENT_CHOICES[int(np.argmax(placement_oh[4:8]))]
        bl_p = BL_PLACEMENT_CHOICES[int(np.argmax(placement_oh[8:12]))]

        logo_rect: tuple[float, float, float, float] | None = None
        if float(aux_rects[0]) >= 0.5:
            lx1, ly1, lx2, ly2 = (float(v) for v in aux_rects[1:5])
            lx1 = _clamp(lx1, 0.01, 0.80)
            ly1 = _clamp(ly1, 0.01, 0.14)
            lx2 = _clamp(max(lx2, lx1 + 0.06), lx1 + 0.06, 0.98)
            ly2 = _clamp(max(ly2, ly1 + 0.025), ly1 + 0.025, 0.18)
            logo_rect = (round(lx1, 4), round(ly1, 4), round(lx2, 4), round(ly2, 4))

        stamp_rect: tuple[float, float, float, float] | None = None
        if float(aux_rects[5]) >= 0.5:
            sx1, sy1, sx2, sy2 = (float(v) for v in aux_rects[6:10])
            sx1 = _clamp(sx1, 0.02, 0.85)
            sy1 = _clamp(sy1, 0.68, 0.92)
            sx2 = _clamp(max(sx2, sx1 + 0.08), sx1 + 0.08, 0.98)
            sy2 = _clamp(max(sy2, sy1 + 0.03), sy1 + 0.03, 0.98)
            stamp_rect = (round(sx1, 4), round(sy1, 4), round(sx2, 4), round(sy2, 4))

        has_rider = (condition.page_bucket != "1_page") or bool(aux_rects[10] >= 0.5)
        n_pages = 1 if not has_rider else (3 if condition.page_bucket == "3plus_page" else 2)
        aux_slots = AuxLayoutSlots(
            notify_placement="absent" if not zones["notify"].present else notify_p,
            delivery_agent_placement=("absent" if not zones["delivery_agent"].present else deliv_p),
            bl_placement=bl_p,
            logo_rect=logo_rect,
            stamp_rect=stamp_rect,
            has_rider_pages=has_rider,
            n_pages=n_pages,
        )

        same_pairs = tuple(
            pair
            for pair, flag in zip(SAME_ROW_CANDIDATE_PAIRS, hints[3:9], strict=True)
            if float(flag) >= 0.5 and zones[pair[0]].present and zones[pair[1]].present
        )
        row_hints = RowSharingHints(
            same_row_zone_pairs=same_pairs,
            gutter_x=round(_clamp(float(hints[0]), 0.36, 0.64), 4),
            seam_y=round(_clamp(float(hints[1]), 0.25, 0.60), 4),
            footer_y=round(_clamp(float(hints[2]), 0.66, 0.95), 4),
        )

        raw_bp = cls(
            blueprint_id=blueprint_id,
            source_document_id=source_document_id,
            label_source=label_source,
            page_aspect_ratio=page_aspect_ratio,
            condition=condition,
            zones=zones,
            cargo_columns=cargo_cols,
            aux_slots=aux_slots,
            row_hints=row_hints,
        )
        return project_blueprint(raw_bp)

    def to_flow_feature_vector(self) -> np.ndarray:
        """Encode full 148-D Flow Matching blueprint vector (145-D base + aspect/topo/density)."""
        base = self.to_feature_vector()
        aspect_norm = _clamp(
            (self.page_aspect_ratio - ASPECT_MIN) / (ASPECT_MAX - ASPECT_MIN), 0.0, 1.0
        )
        is_unified = 1.0 if self.upper_topology == "unified_upper" else 0.0
        density_norm = _clamp(float(self.p0_region_count) / DENSITY_MAX, 0.0, 1.0)
        extra = np.asarray([aspect_norm, is_unified, density_norm], dtype=np.float32)
        out = np.concatenate([base, extra], axis=0)
        if out.shape != (FLOW_VECTOR_DIM,):
            raise AssertionError(f"Expected {FLOW_VECTOR_DIM}-D flow vector, got {out.shape}")
        return out

    @classmethod
    def from_flow_feature_vector(
        cls,
        vec: np.ndarray,
        *,
        blueprint_id: str,
        condition: LayoutCondition,
        source_document_id: str = "generated",
        label_source: LabelSource = "generated_flow",
    ) -> MacroLayoutBlueprint:
        """Decode a 148-D Flow Matching vector into a projected, zero-overlap blueprint."""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape != (FLOW_VECTOR_DIM,):
            raise ValueError(f"Expected {FLOW_VECTOR_DIM}-D flow vector, got {arr.shape}")
        aspect_norm = _clamp(float(arr[LAYOUT_VECTOR_DIM]), 0.0, 1.0)
        aspect = round(ASPECT_MIN + aspect_norm * (ASPECT_MAX - ASPECT_MIN), 4)
        topo: UpperTopology = (
            "unified_upper" if float(arr[LAYOUT_VECTOR_DIM + 1]) >= 0.5 else "quadrant_split"
        )
        density_norm = _clamp(float(arr[LAYOUT_VECTOR_DIM + 2]), 0.15, 1.0)
        p0_count = max(30, min(300, round(density_norm * DENSITY_MAX)))
        bp = cls.from_feature_vector(
            arr[:LAYOUT_VECTOR_DIM],
            blueprint_id=blueprint_id,
            condition=condition,
            source_document_id=source_document_id,
            label_source=label_source,
            page_aspect_ratio=aspect,
        )
        return bp.model_copy(update={"upper_topology": topo, "p0_region_count": p0_count})

    def to_dit_flow_vector(self) -> np.ndarray:
        """Encode 21 fine-grained slot tokens (210-D) + 48-D global token into 258-D float32."""
        if not self.fine_slots:
            raise ValueError(
                f"Blueprint {self.blueprint_id!r} has no fine_slots; extract with v3 fine-slot "
                "extractor before encoding for MacroLayoutDiTFlow."
            )
        tokens = np.zeros((NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM), dtype=np.float32)
        for idx, sname in enumerate(FINE_SLOT_NAMES):
            sb = self.fine_slots[sname]
            if sb.present:
                fh_s = _clamp(
                    (sb.font_height_norm - FONT_H_MIN) / (FONT_H_MAX - FONT_H_MIN), 0.0, 1.0
                )
                lp_s = _clamp(
                    (sb.line_pitch_norm - LINE_PITCH_MIN) / (LINE_PITCH_MAX - LINE_PITCH_MIN),
                    0.0,
                    1.0,
                )
                align_oh = _one_hot(sb.align, ALIGN_CHOICES)
                tokens[idx] = [
                    1.0,
                    sb.cx,
                    sb.cy,
                    sb.width,
                    sb.height,
                    fh_s,
                    lp_s,
                    align_oh[0],
                    align_oh[1],
                    align_oh[2],
                ]
            else:
                # Present=0; remaining coordinates are masked out in DiT training loss.
                tokens[idx] = [0.0, 0.5, 0.5, 0.12, 0.035, 0.25, 0.25, 1.0, 0.0, 0.0]

        # Reuse exact 48-D global tail (indices 100..148 of the 148-D flow vector).
        global_tail = self.to_flow_feature_vector()[100:FLOW_VECTOR_DIM]
        out = np.concatenate([tokens.reshape(-1), global_tail], axis=0).astype(np.float32)
        if out.shape != (DIT_FLOW_DIM,):
            raise AssertionError(f"Expected {DIT_FLOW_DIM}-D DiT flow vector, got {out.shape}")
        return out

    @classmethod
    def from_dit_flow_vector(
        cls,
        vec: np.ndarray,
        *,
        blueprint_id: str,
        condition: LayoutCondition,
        source_document_id: str = "generated_dit",
        label_source: LabelSource = "generated_dit_flow",
        presence_threshold: float = 0.5,
        project: bool = True,
        pinned_slots: frozenset[str] = frozenset(),
    ) -> MacroLayoutBlueprint:
        """Decode a 258-D DiT Flow vector into a 21-slot + 10-zone `MacroLayoutBlueprint`."""
        arr = np.asarray(vec, dtype=np.float32).reshape(-1)
        if arr.shape != (DIT_FLOW_DIM,):
            raise ValueError(f"Expected {DIT_FLOW_DIM}-D DiT flow vector, got {arr.shape}")

        slot_tokens = arr[: NUM_FINE_SLOTS * FINE_SLOT_TOKEN_DIM].reshape(
            NUM_FINE_SLOTS, FINE_SLOT_TOKEN_DIM
        )
        global_tail = arr[NUM_FINE_SLOTS * FINE_SLOT_TOKEN_DIM :]

        mandatory_fine = {
            "bl_number",
            "shipper",
            "consignee",
            "vessel_voyage",
            "port_of_loading",
            "port_of_discharge",
            "cargo_body",
        }
        fine_slots: dict[str, MacroZoneBox] = {}
        for idx, sname in enumerate(FINE_SLOT_NAMES):
            tok = slot_tokens[idx]
            is_present = (sname in mandatory_fine) or (float(tok[0]) >= presence_threshold)
            align_idx = int(np.argmax(tok[7:10]))
            align = ALIGN_CHOICES[align_idx]
            cx, cy, w, h, fh_s, lp_s = (float(v) for v in tok[1:7])
            fh = FONT_H_MIN + _clamp(fh_s, 0.0, 1.0) * (FONT_H_MAX - FONT_H_MIN)
            lp = max(
                fh * 1.08,
                LINE_PITCH_MIN + _clamp(lp_s, 0.0, 1.0) * (LINE_PITCH_MAX - LINE_PITCH_MIN),
            )
            lp = _clamp(lp, LINE_PITCH_MIN, LINE_PITCH_MAX)
            if not is_present:
                fine_slots[sname] = MacroZoneBox(
                    present=False,
                    x1=0.0,
                    y1=0.0,
                    x2=0.0,
                    y2=0.0,
                    font_height_norm=round(fh, 5),
                    line_pitch_norm=round(lp, 5),
                    align=align,
                    n_lines_est=0,
                )
                continue
            w_min = 0.020
            h_min = 0.010
            w = _clamp(w, w_min, 0.96)
            h = _clamp(h, h_min, 0.60)
            x1 = _clamp(cx - 0.5 * w, 0.004, 0.996 - w)
            y1 = _clamp(cy - 0.5 * h, 0.004, 0.996 - h)
            x2 = _clamp(x1 + w, x1 + 0.020, 0.996)
            y2 = _clamp(y1 + h, y1 + 0.010, 0.996)
            n_lines = max(1, min(60, round((y2 - y1) / max(lp, 0.008))))
            fine_slots[sname] = MacroZoneBox(
                present=True,
                x1=round(x1, 5),
                y1=round(y1, 5),
                x2=round(x2, 5),
                y2=round(y2, 5),
                font_height_norm=round(fh, 5),
                line_pitch_norm=round(lp, 5),
                align=align,
                n_lines_est=n_lines,
            )

        zones = derive_coarse_zones_from_fine_slots(fine_slots)

        # Decode 48-D global tail identically to `from_flow_feature_vector`.
        off = 0
        cargo_spans = global_tail[off : off + 10]
        off += 10
        cargo_flags = global_tail[off : off + 3]
        off += 3
        placement_oh = global_tail[off : off + 12]
        off += 12
        aux_rects = global_tail[off : off + 11]
        off += 11
        hints = global_tail[off : off + 9]
        off += 9
        flow_global = global_tail[off : off + 3]

        raw_bounds = _project_cargo_columns(cargo_spans)
        cargo_cols = CargoColumnSubGrid(
            marks_x1=raw_bounds[0],
            marks_x2=raw_bounds[1],
            pkgs_x1=raw_bounds[2],
            pkgs_x2=raw_bounds[3],
            desc_x1=raw_bounds[4],
            desc_x2=raw_bounds[5],
            weight_x1=raw_bounds[6],
            weight_x2=raw_bounds[7],
            volume_x1=raw_bounds[8],
            volume_x2=raw_bounds[9],
            has_dedicated_seal_col=bool(cargo_flags[0] >= 0.5),
            has_horizontal_rules=bool(cargo_flags[1] >= 0.5),
            has_vertical_rules=bool(cargo_flags[2] >= 0.5),
        )

        notify_p = NOTIFY_PLACEMENT_CHOICES[int(np.argmax(placement_oh[0:4]))]
        deliv_p = DELIVERY_AGENT_PLACEMENT_CHOICES[int(np.argmax(placement_oh[4:8]))]
        bl_p = BL_PLACEMENT_CHOICES[int(np.argmax(placement_oh[8:12]))]

        logo_rect: tuple[float, float, float, float] | None = None
        if float(aux_rects[0]) >= 0.5:
            lx1, ly1, lx2, ly2 = (float(v) for v in aux_rects[1:5])
            lx1 = _clamp(lx1, 0.01, 0.80)
            ly1 = _clamp(ly1, 0.01, 0.14)
            lx2 = _clamp(max(lx2, lx1 + 0.06), lx1 + 0.06, 0.98)
            ly2 = _clamp(max(ly2, ly1 + 0.025), ly1 + 0.025, 0.18)
            logo_rect = (round(lx1, 4), round(ly1, 4), round(lx2, 4), round(ly2, 4))

        stamp_rect: tuple[float, float, float, float] | None = None
        if float(aux_rects[5]) >= 0.5:
            sx1, sy1, sx2, sy2 = (float(v) for v in aux_rects[6:10])
            sx1 = _clamp(sx1, 0.02, 0.85)
            sy1 = _clamp(sy1, 0.68, 0.92)
            sx2 = _clamp(max(sx2, sx1 + 0.08), sx1 + 0.08, 0.98)
            sy2 = _clamp(max(sy2, sy1 + 0.03), sy1 + 0.03, 0.98)
            stamp_rect = (round(sx1, 4), round(sy1, 4), round(sx2, 4), round(sy2, 4))

        has_rider = (condition.page_bucket != "1_page") or bool(aux_rects[10] >= 0.5)
        n_pages = 1 if not has_rider else (3 if condition.page_bucket == "3plus_page" else 2)
        aux_slots = AuxLayoutSlots(
            notify_placement="absent" if not zones["notify"].present else notify_p,
            delivery_agent_placement=("absent" if not zones["delivery_agent"].present else deliv_p),
            bl_placement=bl_p,
            logo_rect=logo_rect,
            stamp_rect=stamp_rect,
            has_rider_pages=has_rider,
            n_pages=n_pages,
        )

        same_pairs = tuple(
            pair
            for pair, flag in zip(SAME_ROW_CANDIDATE_PAIRS, hints[3:9], strict=True)
            if float(flag) >= 0.5 and zones[pair[0]].present and zones[pair[1]].present
        )
        row_hints = RowSharingHints(
            same_row_zone_pairs=same_pairs,
            gutter_x=round(_clamp(float(hints[0]), 0.36, 0.64), 4),
            seam_y=round(_clamp(float(hints[1]), 0.25, 0.60), 4),
            footer_y=round(_clamp(float(hints[2]), 0.66, 0.95), 4),
        )

        aspect_norm = _clamp(float(flow_global[0]), 0.0, 1.0)
        aspect = round(ASPECT_MIN + aspect_norm * (ASPECT_MAX - ASPECT_MIN), 4)
        topo: UpperTopology = (
            "unified_upper" if float(flow_global[1]) >= 0.5 else "quadrant_split"
        )
        density_norm = _clamp(float(flow_global[2]), 0.15, 1.0)
        p0_count = max(30, min(300, round(density_norm * DENSITY_MAX)))

        raw_bp = cls(
            blueprint_id=blueprint_id,
            source_document_id=source_document_id,
            label_source=label_source,
            page_aspect_ratio=aspect,
            upper_topology=topo,
            p0_region_count=p0_count,
            condition=condition,
            zones=zones,
            fine_slots=fine_slots,
            cargo_columns=cargo_cols,
            aux_slots=aux_slots,
            row_hints=row_hints,
        )
        if not project:
            return raw_bp
        return project_fine_slots_minimal(raw_bp, pinned_slots=pinned_slots)


def _project_cargo_columns(raw_spans: np.ndarray) -> tuple[float, ...]:
    """Enforce strictly ordered, realistic 5-column cargo table boundaries in [0.02, 0.98]."""
    min_widths = (0.10, 0.08, 0.20, 0.09, 0.07)
    x_left = _clamp(float(raw_spans[0]), 0.015, 0.12)
    x_right = _clamp(float(raw_spans[9]), 0.86, 0.985)
    # Extract desired widths from raw predictions and re-normalize into [x_left, x_right].
    desired = [
        max(mw, float(raw_spans[2 * i + 1] - raw_spans[2 * i])) for i, mw in enumerate(min_widths)
    ]
    total_avail = max(x_right - x_left, sum(min_widths) + 0.02)
    scale = total_avail / sum(desired)
    widths = [max(mw, d * scale) for d, mw in zip(desired, min_widths, strict=True)]
    # Re-scale excess gently so sum fits cleanly in [x_left, 0.985].
    max_total = 0.985 - x_left
    if sum(widths) > max_total:
        shrink = max_total / sum(widths)
        widths = [w * shrink for w in widths]

    cursor = x_left
    bounds: list[float] = []
    for w in widths:
        x1 = round(cursor, 4)
        x2 = round(min(0.985, cursor + w), 4)
        if x2 <= x1 + 0.01:
            x2 = round(min(0.985, x1 + 0.02), 4)
        bounds.extend([x1, x2])
        cursor = x2
    return tuple(bounds)


def _update_zone(
    zone: MacroZoneBox,
    *,
    x1: float | None = None,
    y1: float | None = None,
    x2: float | None = None,
    y2: float | None = None,
) -> MacroZoneBox:
    nx1 = _clamp(zone.x1 if x1 is None else x1, 0.015, 0.96)
    ny1 = _clamp(zone.y1 if y1 is None else y1, 0.012, 0.96)
    nx2 = _clamp(zone.x2 if x2 is None else x2, nx1 + 0.04, 0.985)
    ny2 = _clamp(zone.y2 if y2 is None else y2, ny1 + 0.018, 0.985)
    return zone.model_copy(
        update={
            "x1": round(nx1, 5),
            "y1": round(ny1, 5),
            "x2": round(nx2, 5),
            "y2": round(ny2, 5),
        }
    )


def project_blueprint(blueprint: MacroLayoutBlueprint) -> MacroLayoutBlueprint:
    """Deterministically enforce non-overlapping B/L macro-zone geometry and vertical hierarchy.

    Preserves the model's sampled proportions, gutter position, seam position, and placement
    regime while eliminating inter-zone collisions so downstream realization never overlaps text.
    """
    zones = dict(blueprint.zones)
    gutter_x = _clamp(blueprint.row_hints.gutter_x, 0.38, 0.62)
    gap = 0.008

    # 1. Header banner occupies top band if present; enforce strict clearance on occupied side(s).
    left_top_cursor = 0.018
    right_top_cursor = 0.018
    if zones["header_banner"].present:
        hb = zones["header_banner"]
        hb_h = _clamp(hb.height, 0.025, 0.090)
        hb_y1 = _clamp(hb.y1, 0.012, 0.040)
        hb_y2 = min(0.115, hb_y1 + hb_h)
        zones["header_banner"] = _update_zone(hb, y1=hb_y1, y2=hb_y2)
        if zones["header_banner"].x1 < gutter_x - 0.004:
            left_top_cursor = hb_y2 + gap
        if zones["header_banner"].x2 > gutter_x + 0.004:
            right_top_cursor = hb_y2 + gap

    # 2. Separate left-column party stack and right-column header/ref stack around `gutter_x`.
    left_party_names = [
        n
        for n in ("shipper", "consignee", "notify")
        if zones[n].present
        and not (n == "notify" and blueprint.aux_slots.notify_placement == "right_column")
    ]
    right_upper_names = [
        n
        for n in ("bl_number", "delivery_agent", "notify")
        if zones[n].present
        and (
            n == "bl_number"
            or (
                n == "delivery_agent"
                and blueprint.aux_slots.delivery_agent_placement != "bottom_left"
            )
            or (n == "notify" and blueprint.aux_slots.notify_placement == "right_column")
        )
    ]

    # Clamp upper-band bottom to make room for route + cargo + footer.
    seam_y = _clamp(blueprint.row_hints.seam_y, 0.30, 0.56)
    route_h = (
        _clamp(zones["route_vessel"].height, 0.055, 0.14) if zones["route_vessel"].present else 0.0
    )
    upper_max_y = max(max(left_top_cursor, right_top_cursor) + 0.16, seam_y - route_h - gap)

    def _stack_column(names: list[str], col_x1: float, col_x2: float, start_y: float) -> float:
        if not names:
            return start_y
        # Order top-to-bottom by predicted y1, with canonical tie-break.
        ordered = sorted(names, key=lambda n: (zones[n].y1, ZONE_INDEX[n]))
        desired_hs = [_clamp(zones[n].height, 0.035, 0.16) for n in ordered]
        avail = max(0.11, upper_max_y - start_y - gap * (len(ordered) - 1))
        total_h = sum(desired_hs)
        scale = min(1.0, avail / max(total_h, 1e-4))
        cur_y = start_y
        for n, dh in zip(ordered, desired_hs, strict=True):
            z = zones[n]
            h = max(0.028, dh * scale)
            zx1 = _clamp(z.x1, col_x1, max(col_x1, col_x2 - 0.14))
            zx2 = _clamp(z.x2, min(col_x2, zx1 + 0.14), col_x2)
            zones[n] = _update_zone(z, x1=zx1, y1=cur_y, x2=zx2, y2=cur_y + h)
            cur_y += h + gap
        return cur_y - gap

    left_end_y = _stack_column(left_party_names, 0.018, gutter_x - 0.006, left_top_cursor)
    right_end_y = _stack_column(right_upper_names, gutter_x + 0.006, 0.982, right_top_cursor)
    parties_bottom = max(left_end_y, right_end_y)

    # Also ensure delivery_agent if placed in bottom_left sits strictly between parties and route.
    if (
        zones["delivery_agent"].present
        and blueprint.aux_slots.delivery_agent_placement == "bottom_left"
    ):
        da = zones["delivery_agent"]
        da_h = _clamp(da.height, 0.035, 0.09)
        zones["delivery_agent"] = _update_zone(
            da,
            x1=0.018,
            y1=left_end_y + gap,
            x2=gutter_x - 0.006,
            y2=left_end_y + gap + da_h,
        )
        parties_bottom = max(parties_bottom, zones["delivery_agent"].y2)

    # 3. Route & Vessel band spans cleanly below parties and above cargo header.
    route_top = parties_bottom + gap
    if zones["route_vessel"].present:
        rv = zones["route_vessel"]
        rv_h = _clamp(rv.height, 0.055, 0.13)
        route_bottom = min(0.60, route_top + rv_h)
        zones["route_vessel"] = _update_zone(
            rv,
            x1=_clamp(rv.x1, 0.018, 0.18),
            y1=route_top,
            x2=_clamp(rv.x2, 0.78, 0.982),
            y2=route_bottom,
        )
        seam_y = route_bottom + gap
    else:
        seam_y = route_top

    # 4. Cargo Header -> Cargo Body -> Footer Issue strict vertical hierarchy.
    footer_present = zones["footer_issue"].present
    footer_h = _clamp(zones["footer_issue"].height, 0.065, 0.20) if footer_present else 0.0
    footer_y = _clamp(blueprint.row_hints.footer_y, max(seam_y + 0.18, 0.72), 0.97 - footer_h)

    cargo_top = seam_y
    if zones["cargo_header"].present:
        ch = zones["cargo_header"]
        ch_h = _clamp(ch.height, 0.022, 0.055)
        zones["cargo_header"] = _update_zone(
            ch,
            x1=blueprint.cargo_columns.marks_x1,
            y1=cargo_top,
            x2=blueprint.cargo_columns.volume_x2,
            y2=cargo_top + ch_h,
        )
        cargo_top = cargo_top + ch_h + 0.004

    cb = zones["cargo_body"]
    cargo_bottom = max(cargo_top + 0.12, footer_y - gap)
    cargo_bottom = min(cargo_bottom, 0.975 if not footer_present else 0.90)
    zones["cargo_body"] = _update_zone(
        cb,
        x1=blueprint.cargo_columns.marks_x1,
        y1=cargo_top,
        x2=blueprint.cargo_columns.volume_x2,
        y2=cargo_bottom,
    )

    if footer_present:
        fi = zones["footer_issue"]
        fi_y1 = cargo_bottom + gap
        fi_y2 = min(0.982, max(fi_y1 + 0.055, fi_y1 + footer_h))
        zones["footer_issue"] = _update_zone(
            fi,
            x1=_clamp(fi.x1, 0.018, 0.20),
            y1=fi_y1,
            x2=_clamp(fi.x2, 0.75, 0.982),
            y2=fi_y2,
        )
        footer_y = fi_y1

    # 5. Recompute realized same-row pairs accurately from projected geometry.
    realized_pairs: list[tuple[str, str]] = []
    for a, b in SAME_ROW_CANDIDATE_PAIRS:
        if not (zones[a].present and zones[b].present):
            continue
        za, zb = zones[a], zones[b]
        ov = min(za.y2, zb.y2) - max(za.y1, zb.y1)
        shorter = min(za.height, zb.height)
        if shorter > 0 and ov >= 0.35 * shorter:
            realized_pairs.append((a, b))

    updated_hints = blueprint.row_hints.model_copy(
        update={
            "gutter_x": round(gutter_x, 4),
            "seam_y": round(seam_y, 4),
            "footer_y": round(footer_y, 4),
            "same_row_zone_pairs": tuple(realized_pairs),
        }
    )
    return blueprint.model_copy(update={"zones": zones, "row_hints": updated_hints})


def derive_coarse_zones_from_fine_slots(
    fine_slots: dict[str, MacroZoneBox],
) -> dict[str, MacroZoneBox]:
    """Derive the 10 coarse `MACRO_ZONE_NAMES` boxes as tight unions of present fine slots."""
    zones: dict[str, MacroZoneBox] = {}
    for coarse in MACRO_ZONE_NAMES:
        children = COARSE_TO_FINE_SLOTS[coarse]
        present_children = [fine_slots[c] for c in children if fine_slots[c].present]
        if not present_children:
            primary = fine_slots[children[0]]
            zones[coarse] = MacroZoneBox(
                present=False,
                font_height_norm=primary.font_height_norm,
                line_pitch_norm=primary.line_pitch_norm,
                align=primary.align,
            )
            continue
        x1 = min(c.x1 for c in present_children)
        y1 = min(c.y1 for c in present_children)
        x2 = max(c.x2 for c in present_children)
        y2 = max(c.y2 for c in present_children)
        med_fh = float(np.median([c.font_height_norm for c in present_children]))
        med_lp = float(np.median([c.line_pitch_norm for c in present_children]))
        med_lp = max(med_fh * 1.05, med_lp)
        zones[coarse] = MacroZoneBox(
            present=True,
            x1=round(x1, 5),
            y1=round(y1, 5),
            x2=round(max(x1 + 0.01, x2), 5),
            y2=round(max(y1 + 0.008, y2), 5),
            font_height_norm=round(_clamp(med_fh, 0.003, 0.060), 5),
            line_pitch_norm=round(_clamp(med_lp, 0.004, 0.090), 5),
            align=present_children[0].align,
            n_lines_est=min(200, sum(max(1, c.n_lines_est) for c in present_children)),
            visual_cell_snapped=any(c.visual_cell_snapped for c in present_children),
        )
    return zones


def _pack_slots_into_container(
    slot_names: list[str],
    fine_slots: dict[str, MacroZoneBox],
    container: tuple[float, float, float, float],
) -> dict[str, MacroZoneBox]:
    """Pack present child fine slots into a parent band with zero overlap, preserving row grid."""
    px1, py1, px2, py2 = container
    cw = max(px2 - px1, 0.04)
    ch = max(py2 - py1, 0.018)
    if len(slot_names) == 1:
        s = slot_names[0]
        return {s: _update_zone(fine_slots[s], x1=px1, y1=py1, x2=px2, y2=py2)}

    # Group into horizontal rows by predicted vertical center `cy`.
    ordered_y = sorted(slot_names, key=lambda n: (fine_slots[n].cy, fine_slots[n].cx))
    rows: list[list[str]] = []
    for name in ordered_y:
        sb = fine_slots[name]
        placed = False
        for row in rows:
            row_cy = float(np.mean([fine_slots[r].cy for r in row]))
            row_h = max(0.014, float(np.median([fine_slots[r].height for r in row])))
            if abs(sb.cy - row_cy) <= 0.55 * row_h and len(row) < 3:
                row.append(name)
                placed = True
                break
        if not placed:
            rows.append([name])

    n_rows = len(rows)
    v_gap = min(0.003, ch * 0.05 / max(n_rows, 1))
    avail_h = max(0.012 * n_rows, ch - v_gap * (n_rows - 1))
    row_des_h = [max(0.012, max(fine_slots[n].height for n in row)) for row in rows]
    h_scale = avail_h / max(sum(row_des_h), 1e-5)

    out: dict[str, MacroZoneBox] = {}
    cur_y = py1
    for row, dh in zip(rows, row_des_h, strict=True):
        rh = max(0.008, dh * h_scale)
        ry1 = cur_y
        ry2 = min(py2, ry1 + rh)
        if ry2 <= ry1 + 0.004:
            ry2 = min(0.985, ry1 + 0.008)

        row_x = sorted(row, key=lambda n: (fine_slots[n].cx, FINE_SLOT_INDEX[n]))
        n_cols = len(row_x)
        h_gap = min(0.004, cw * 0.04 / max(n_cols, 1))
        avail_w = max(0.025 * n_cols, cw - h_gap * (n_cols - 1))
        col_des_w = [max(0.03, fine_slots[n].width) for n in row_x]
        w_scale = avail_w / max(sum(col_des_w), 1e-5)

        cur_x = px1
        for col_name, dw in zip(row_x, col_des_w, strict=True):
            sw = max(0.02, dw * w_scale)
            sx1 = cur_x
            sx2 = min(px2, sx1 + sw)
            if sx2 <= sx1 + 0.008:
                sx2 = min(0.985, sx1 + 0.015)
            out[col_name] = fine_slots[col_name].model_copy(
                update={
                    "x1": round(sx1, 5),
                    "y1": round(ry1, 5),
                    "x2": round(sx2, 5),
                    "y2": round(ry2, 5),
                }
            )
            cur_x = sx2 + h_gap
        cur_y = ry2 + v_gap
    return out


def project_fine_slots(
    blueprint: MacroLayoutBlueprint,
    *,
    pinned_slots: frozenset[str] = frozenset(),
) -> MacroLayoutBlueprint:
    """Project all 21 `fine_slots` cleanly inside their projected coarse bands with zero overlap.

    When `pinned_slots` is non-empty (Flow Inpainting), pinned slots keep their exact seed geometry.
    """
    if not blueprint.fine_slots:
        return blueprint
    updated = dict(blueprint.fine_slots)
    for coarse, children in COARSE_TO_FINE_SLOTS.items():
        parent_zone = blueprint.zones[coarse]
        present_children = [c for c in children if updated[c].present]
        if not present_children:
            continue
        if not parent_zone.present:
            for c in present_children:
                if c not in pinned_slots:
                    updated[c] = updated[c].model_copy(
                        update={"present": False, "x1": 0.0, "y1": 0.0, "x2": 0.0, "y2": 0.0}
                    )
            continue

        # When a coarse group has pinned slots (Flow Inpainting), keep pinned slots exact and
        # gently trim/separate any overlapping unpinned siblings without touching pinned boxes.
        if any(c in pinned_slots for c in present_children):
            pinned_rects = [updated[c].as_rect() for c in present_children if c in pinned_slots]
            unpinned = [c for c in present_children if c not in pinned_slots]
            placed_rects = list(pinned_rects)
            for u in unpinned:
                ux1, uy1, ux2, uy2 = updated[u].as_rect()
                for px1, py1, px2, py2 in placed_rects:
                    iw = min(ux2, px2) - max(ux1, px1)
                    ih = min(uy2, py2) - max(uy1, py1)
                    if iw <= 0.0 or ih <= 0.0:
                        continue
                    # Resolve intersection along the smallest penetration axis.
                    if iw <= ih:
                        if 0.5 * (ux1 + ux2) < 0.5 * (px1 + px2):
                            ux2 = max(ux1 + 0.015, px1 - 0.003)
                        else:
                            ux1 = min(ux2 - 0.015, px2 + 0.003)
                    else:
                        if 0.5 * (uy1 + uy2) < 0.5 * (py1 + py2):
                            uy2 = max(uy1 + 0.010, py1 - 0.003)
                        else:
                            uy1 = min(uy2 - 0.010, py2 + 0.003)
                if ux2 > ux1 + 0.012 and uy2 > uy1 + 0.008:
                    updated[u] = updated[u].model_copy(
                        update={
                            "x1": round(_clamp(ux1, 0.015, 0.97), 5),
                            "y1": round(_clamp(uy1, 0.012, 0.97), 5),
                            "x2": round(_clamp(ux2, 0.027, 0.985), 5),
                            "y2": round(_clamp(uy2, 0.020, 0.985), 5),
                        }
                    )
                    placed_rects.append(updated[u].as_rect())
            continue
        packed = _pack_slots_into_container(present_children, updated, parent_zone.as_rect())
        updated.update(packed)

    # Cross-group separation: ensure unpinned slots never overlap pinned slots from another band
    # (e.g., an unpinned `delivery_agent` inside a wide pinned `shipper` box).
    if pinned_slots:
        all_pinned_rects = [
            updated[s].as_rect()
            for s in FINE_SLOT_NAMES
            if s in pinned_slots and updated[s].present
        ]
        for u in FINE_SLOT_NAMES:
            if u in pinned_slots or not updated[u].present:
                continue
            ux1, uy1, ux2, uy2 = updated[u].as_rect()
            bh = max(0.014, uy2 - uy1)
            moved = False
            for px1, py1, px2, py2 in all_pinned_rects:
                iw = min(ux2, px2) - max(ux1, px1)
                ih = min(uy2, py2) - max(uy1, py1)
                if iw <= 0.0 or ih <= 0.0:
                    continue
                moved = True
                if iw <= ih and (px1 - 0.004 - ux1 >= 0.020 or ux2 - (px2 + 0.004) >= 0.020):
                    if 0.5 * (ux1 + ux2) < 0.5 * (px1 + px2) and px1 - 0.004 >= 0.035:
                        ux2 = px1 - 0.004
                        ux1 = min(ux1, ux2 - 0.020)
                    elif px2 + 0.004 <= 0.965:
                        ux1 = px2 + 0.004
                        ux2 = max(ux2, ux1 + 0.020)
                elif 0.5 * (uy1 + uy2) < 0.5 * (py1 + py2) and py1 - 0.004 >= 0.024:
                    uy2 = py1 - 0.004
                    uy1 = max(0.012, min(uy1, uy2 - bh))
                elif py2 + 0.004 + bh <= 0.985:
                    uy1 = py2 + 0.004
                    uy2 = min(0.985, max(uy2, uy1 + bh))
                elif py1 - 0.004 - bh >= 0.012:
                    uy2 = py1 - 0.004
                    uy1 = max(0.012, uy2 - bh)
            if moved and ux2 > ux1 + 0.012 and uy2 > uy1 + 0.008:
                updated[u] = updated[u].model_copy(
                    update={
                        "x1": round(_clamp(ux1, 0.015, 0.97), 5),
                        "y1": round(_clamp(uy1, 0.012, 0.97), 5),
                        "x2": round(_clamp(ux2, 0.027, 0.985), 5),
                        "y2": round(_clamp(uy2, 0.020, 0.985), 5),
                    }
                )
    return blueprint.model_copy(update={"fine_slots": updated})


def _fine_box_overlap(a: MacroZoneBox, b: MacroZoneBox) -> float:
    if not (a.present and b.present):
        return 0.0
    return max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1)) * max(
        0.0, min(a.y2, b.y2) - max(a.y1, b.y1)
    )


def _clamp_fine_box(
    box: MacroZoneBox,
    *,
    x1: float | None = None,
    y1: float | None = None,
    x2: float | None = None,
    y2: float | None = None,
) -> MacroZoneBox:
    if not box.present:
        return box
    nx1 = _clamp(box.x1 if x1 is None else x1, 0.004, 0.972)
    ny1 = _clamp(box.y1 if y1 is None else y1, 0.004, 0.980)
    nx2 = _clamp(box.x2 if x2 is None else x2, nx1 + 0.020, 0.996)
    ny2 = _clamp(box.y2 if y2 is None else y2, ny1 + 0.010, 0.996)
    return box.model_copy(
        update={
            "x1": round(nx1, 5),
            "y1": round(ny1, 5),
            "x2": round(nx2, 5),
            "y2": round(ny2, 5),
        }
    )


def _active_fine_overlap_area(
    slots: dict[str, MacroZoneBox],
    pinned_slots: frozenset[str],
) -> float:
    present = [(n, slots[n]) for n in FINE_SLOT_NAMES if n in slots and slots[n].present]
    total = 0.0
    for i in range(len(present)):
        na, a = present[i]
        for j in range(i + 1, len(present)):
            nb, b = present[j]
            if na in pinned_slots and nb in pinned_slots:
                continue
            total += _fine_box_overlap(a, b)
    return total


def _resolve_fine_pair_overlap(
    boxes: dict[str, MacroZoneBox],
    name_a: str,
    name_b: str,
    *,
    gap: float = 0.0005,
    pinned_slots: frozenset[str] = frozenset(),
) -> None:
    """Resolve pairwise fine-slot overlap along the smallest penetration axis without stretching."""
    a, b = boxes[name_a], boxes[name_b]
    if _fine_box_overlap(a, b) <= 1e-10:
        return

    a_pin = name_a in pinned_slots
    b_pin = name_b in pinned_slots
    if a_pin and b_pin:
        return

    if a_pin or b_pin:
        pin_n, free_n = (name_a, name_b) if a_pin else (name_b, name_a)
        pb, fb = boxes[pin_n], boxes[free_n]
        ov_x = min(pb.x2, fb.x2) - max(pb.x1, fb.x1)
        ov_y = min(pb.y2, fb.y2) - max(pb.y1, fb.y1)
        if ov_x < ov_y and abs(fb.cx - pb.cx) > 0.03:
            if fb.cx <= pb.cx and pb.x1 - gap >= 0.024:
                nx2 = pb.x1 - gap
                boxes[free_n] = _clamp_fine_box(fb, x1=min(fb.x1, nx2 - 0.020), x2=nx2)
                return
            if pb.x2 + gap <= 0.976:
                nx1 = pb.x2 + gap
                boxes[free_n] = _clamp_fine_box(fb, x1=nx1, x2=max(fb.x2, nx1 + 0.020))
                return
        if fb.cy <= pb.cy and pb.y1 - gap >= 0.016:
            ny2 = pb.y1 - gap
            boxes[free_n] = _clamp_fine_box(fb, y1=min(fb.y1, ny2 - 0.012), y2=ny2)
            return
        if pb.y2 + gap <= 0.984:
            ny1 = pb.y2 + gap
            boxes[free_n] = _clamp_fine_box(fb, y1=ny1, y2=max(fb.y2, ny1 + 0.012))
            return
        if pb.y1 - gap >= 0.016:
            ny2 = pb.y1 - gap
            boxes[free_n] = _clamp_fine_box(fb, y1=min(fb.y1, ny2 - 0.012), y2=ny2)
        return

    ov_x = min(a.x2, b.x2) - max(a.x1, b.x1)
    ov_y = min(a.y2, b.y2) - max(a.y1, b.y1)
    if ov_x < ov_y and abs(a.cx - b.cx) > 0.04:
        left_n, right_n = (name_a, name_b) if a.cx <= b.cx else (name_b, name_a)
        lb, rb = boxes[left_n], boxes[right_n]
        mid_x = 0.5 * (lb.x2 + rb.x1)
        if lb.x1 + 0.022 < mid_x - 0.5 * gap and mid_x + 0.5 * gap < rb.x2 - 0.022:
            boxes[left_n] = _clamp_fine_box(lb, x2=mid_x - 0.5 * gap)
            boxes[right_n] = _clamp_fine_box(rb, x1=mid_x + 0.5 * gap)
            if _fine_box_overlap(boxes[left_n], boxes[right_n]) <= 1e-7:
                return

    top_n, bot_n = (name_a, name_b) if a.cy <= b.cy else (name_b, name_a)
    tb, bb = boxes[top_n], boxes[bot_n]
    mid_y = 0.5 * (tb.y2 + bb.y1)
    if tb.y1 + 0.012 < mid_y - 0.5 * gap and mid_y + 0.5 * gap < bb.y2 - 0.012:
        boxes[top_n] = _clamp_fine_box(tb, y2=mid_y - 0.5 * gap)
        boxes[bot_n] = _clamp_fine_box(bb, y1=mid_y + 0.5 * gap)
        if _fine_box_overlap(boxes[top_n], boxes[bot_n]) <= 1e-7:
            return

    if tb.y2 + gap + 0.012 <= 0.996:
        ny1 = tb.y2 + gap
        boxes[bot_n] = _clamp_fine_box(bb, y1=ny1, y2=max(bb.y2, ny1 + 0.012))
        if _fine_box_overlap(boxes[top_n], boxes[bot_n]) <= 1e-7:
            return
    if bb.y1 - gap - 0.012 >= 0.004:
        ny2 = bb.y1 - gap
        boxes[top_n] = _clamp_fine_box(tb, y1=min(tb.y1, ny2 - 0.012), y2=ny2)
        if _fine_box_overlap(boxes[top_n], boxes[bot_n]) <= 1e-7:
            return

    left_n, right_n = (name_a, name_b) if a.cx <= b.cx else (name_b, name_a)
    lb, rb = boxes[left_n], boxes[right_n]
    split_x = _clamp(0.5 * (lb.cx + rb.cx), 0.04, 0.96)
    boxes[left_n] = _clamp_fine_box(
        lb, x1=min(lb.x1, split_x - 0.024), x2=max(0.024, split_x - 0.5 * gap)
    )
    boxes[right_n] = _clamp_fine_box(
        rb, x1=min(0.972, split_x + 0.5 * gap), x2=max(rb.x2, split_x + 0.024)
    )


def project_fine_slots_minimal(
    blueprint: MacroLayoutBlueprint,
    *,
    gap: float = 0.0005,
    pinned_slots: frozenset[str] = frozenset(),
) -> MacroLayoutBlueprint:
    """Geometry-preserving minimal-displacement overlap resolver for 21 Page-0 fine slots.

    Unlike legacy `project_blueprint` + `_pack_slots_into_container`, this preserves Flow's exact
    sampled page margins, right-rail headers, column widths, and left/right footer bimodality
    without stretching lone rows to full width or clamping to hardcoded `[0.018, 0.982]` columns.
    """
    if not blueprint.fine_slots:
        return blueprint

    boxes: dict[str, MacroZoneBox] = {
        name: (
            blueprint.fine_slots[name]
            if name in pinned_slots
            else _clamp_fine_box(blueprint.fine_slots[name])
        )
        for name in FINE_SLOT_NAMES
    }

    # 1. If a wide unpinned `signature_stamp` wraps smaller footer cells, trim `signature_stamp`
    #    along its least-area-loss side instead of displacing or stretching the smaller cells.
    if boxes["signature_stamp"].present and "signature_stamp" not in pinned_slots:
        sg = boxes["signature_stamp"]
        for k in ("freight_terms", "declared_totals", "place_of_issue", "issue_sob_date"):
            fb = boxes[k]
            if not fb.present or _fine_box_overlap(sg, fb) <= 1e-6:
                continue
            cands: list[tuple[float, MacroZoneBox]] = []
            if sg.y2 - (fb.y2 + gap) >= 0.022:
                nsg = _clamp_fine_box(sg, y1=fb.y2 + gap)
                cands.append((sg.width * sg.height - nsg.width * nsg.height, nsg))
            if sg.x2 - (fb.x2 + gap) >= 0.12:
                nsg = _clamp_fine_box(sg, x1=fb.x2 + gap)
                cands.append((sg.width * sg.height - nsg.width * nsg.height, nsg))
            if (fb.x1 - gap) - sg.x1 >= 0.12:
                nsg = _clamp_fine_box(sg, x2=fb.x1 - gap)
                cands.append((sg.width * sg.height - nsg.width * nsg.height, nsg))
            if (fb.y1 - gap) - sg.y1 >= 0.022:
                nsg = _clamp_fine_box(sg, y2=fb.y1 - gap)
                cands.append((sg.width * sg.height - nsg.width * nsg.height, nsg))
            if cands:
                cands.sort(key=lambda item: item[0])
                sg = cands[0][1]
        boxes["signature_stamp"] = sg

    # 2. Enforce universal physical invariant: `cargo_header` cleanly above `cargo_body`.
    if (
        boxes["cargo_header"].present
        and boxes["cargo_body"].present
        and "cargo_header" not in pinned_slots
        and "cargo_body" not in pinned_slots
    ):
        ch, cb = boxes["cargo_header"], boxes["cargo_body"]
        if ch.y2 + gap > cb.y1:
            sep_y = _clamp(ch.y2, ch.y1 + 0.012, max(ch.y1 + 0.012, cb.y2 - 0.045))
            boxes["cargo_header"] = _clamp_fine_box(ch, y2=sep_y)
            boxes["cargo_body"] = _clamp_fine_box(cb, y1=sep_y + gap)

    # 3. Iteratively resolve residual pairwise overlaps with minimal displacement.
    names = list(FINE_SLOT_NAMES)
    for _ in range(24):
        if _active_fine_overlap_area(boxes, pinned_slots) <= 1e-10:
            break
        for i in range(len(names)):
            na = names[i]
            if not boxes[na].present:
                continue
            for j in range(i + 1, len(names)):
                nb = names[j]
                if boxes[nb].present:
                    _resolve_fine_pair_overlap(
                        boxes, na, nb, gap=gap, pinned_slots=pinned_slots
                    )

    # 4. Guaranteed-feasible vertical fallback ONLY for extreme degenerate/random inputs.
    if not pinned_slots and compute_fine_slot_overlap_area(boxes) > 1e-6:
        active = sorted(
            [n for n in names if boxes[n].present],
            key=lambda n: (boxes[n].cy, boxes[n].cx),
        )
        n_act = len(active)
        slot_h = max(0.012, (0.96 - 0.003 * max(n_act - 1, 0)) / max(n_act, 1))
        for k, n in enumerate(active):
            y1 = 0.015 + k * (slot_h + 0.003)
            y2 = min(0.994, y1 + slot_h)
            boxes[n] = _clamp_fine_box(boxes[n], y1=y1, y2=y2)

    zones = derive_coarse_zones_from_fine_slots(boxes)
    seam_y = (
        boxes["cargo_header"].y1
        if boxes["cargo_header"].present
        else (boxes["cargo_body"].y1 if boxes["cargo_body"].present else blueprint.row_hints.seam_y)
    )
    footer_present_y1s = [boxes[k].y1 for k in FINE_FOOTER_SLOTS if boxes[k].present]
    footer_y = (
        min(footer_present_y1s)
        if footer_present_y1s
        else (
            min(0.96, boxes["cargo_body"].y2 + 0.01)
            if boxes["cargo_body"].present
            else blueprint.row_hints.footer_y
        )
    )
    realized_pairs: list[tuple[str, str]] = []
    for a, b in SAME_ROW_CANDIDATE_PAIRS:
        if zones[a].present and zones[b].present:
            za, zb = zones[a], zones[b]
            ov = min(za.y2, zb.y2) - max(za.y1, zb.y1)
            shorter = min(za.height, zb.height)
            if shorter > 0 and ov >= 0.35 * shorter:
                realized_pairs.append((a, b))

    updated_hints = blueprint.row_hints.model_copy(
        update={
            "seam_y": round(_clamp(seam_y, 0.20, 0.68), 4),
            "footer_y": round(_clamp(footer_y, 0.58, 0.98), 4),
            "same_row_zone_pairs": tuple(realized_pairs),
        }
    )
    return blueprint.model_copy(
        update={"fine_slots": boxes, "zones": zones, "row_hints": updated_hints}
    )


def compute_zone_overlap_area(zones: dict[str, MacroZoneBox]) -> float:
    """Return total pairwise intersection area across all present semantic macro zones."""
    present_rects = [zones[name].as_rect() for name in MACRO_ZONE_NAMES if zones[name].present]
    total = 0.0
    for i in range(len(present_rects)):
        ax1, ay1, ax2, ay2 = present_rects[i]
        for j in range(i + 1, len(present_rects)):
            bx1, by1, bx2, by2 = present_rects[j]
            iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0.0, min(ay2, by2) - max(ay1, by1))
            total += iw * ih
    return float(total)


def compute_fine_slot_overlap_area(fine_slots: dict[str, MacroZoneBox]) -> float:
    """Return total pairwise intersection area across all present 21 fine-grained slots."""
    if not fine_slots:
        return 0.0
    present_rects = [
        fine_slots[name].as_rect()
        for name in FINE_SLOT_NAMES
        if name in fine_slots and fine_slots[name].present
    ]
    total = 0.0
    for i in range(len(present_rects)):
        ax1, ay1, ax2, ay2 = present_rects[i]
        for j in range(i + 1, len(present_rects)):
            bx1, by1, bx2, by2 = present_rects[j]
            iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            ih = max(0.0, min(ay2, by2) - max(ay1, by1))
            total += iw * ih
    return float(total)


def blueprint_summary_dict(blueprint: MacroLayoutBlueprint) -> dict[str, Any]:
    """Compact human-readable audit summary for logging and JSON reports."""
    return {
        "blueprint_id": blueprint.blueprint_id,
        "label_source": blueprint.label_source,
        "condition": blueprint.condition.model_dump(),
        "present_zones": [z for z in MACRO_ZONE_NAMES if blueprint.zones[z].present],
        "present_fine_slots": [
            s
            for s in FINE_SLOT_NAMES
            if s in blueprint.fine_slots and blueprint.fine_slots[s].present
        ],
        "gutter_x": blueprint.row_hints.gutter_x,
        "seam_y": blueprint.row_hints.seam_y,
        "footer_y": blueprint.row_hints.footer_y,
        "total_overlap_area": round(compute_zone_overlap_area(blueprint.zones), 6),
        "fine_slot_overlap_area": round(compute_fine_slot_overlap_area(blueprint.fine_slots), 6),
        "visual_cell_count": blueprint.visual_cell_count,
    }
