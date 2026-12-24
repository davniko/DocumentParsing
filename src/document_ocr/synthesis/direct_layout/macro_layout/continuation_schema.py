"""Typed schema, fixed-vector codec, projector, and sequence prior for Two-Stage Multi-Page Flow.

Stage 2 of the Hierarchical Two-Stage Multi-Page Layout Flow models subsequent pages (`p2..p5`,
0-based `page_index in {1, 2, 3, 4}`) conditioned on:
  - Document-level `LayoutCondition` (`20`-D),
  - Target page archetype `RiderArchetype` (`8`-D one-hot),
  - Normalized page position (`page_index`, rel pos, `is_last_page`, `total_pages`; `4`-D),
  - Page-0 geometric/typographic style summary `Page0StyleSummary` (`12`-D), and
  - Previous page summary `PrevPageSummary` (`13`-D, autoregressive coupling `L_{k-1} -> L_k`).

Every continuation page is represented as `14` empirically grounded fine-grained continuation
slots (`10`-D token each = `140`-D) plus a `22`-D global continuation page/cargo-grid token
(`CONT_DIT_FLOW_DIM = 162`), projected deterministically to zero pairwise overlap and exact Page-0
canvas aspect-ratio inheritance.
"""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    ALIGN_CHOICES,
    ASPECT_MAX,
    ASPECT_MIN,
    CONDITION_DIM,
    CONDITION_DIM_NO_CORRIDOR,
    DENSITY_MAX,
    FONT_H_MAX,
    FONT_H_MIN,
    LINE_PITCH_MAX,
    LINE_PITCH_MIN,
    CargoColumnSubGrid,
    LabelSource,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    _clamp,
    _one_hot,
)

# 14 empirically grounded fine-grained continuation-page slots (measured across 1,348 real p2..p5
# B/L pages). Ordered top-to-bottom by typical page band: header repeat -> body -> footer.
CONT_SLOT_NAMES: tuple[str, ...] = (
    "header_banner_repeat",
    "page_num_indicator",
    "bl_number_repeat",
    "party_repeat_header",
    "vessel_route_repeat",
    "cargo_col_headers",
    "cargo_goods_body",
    "container_list_block",
    "freight_tariff_table",
    "legal_clauses_col1",
    "legal_clauses_col2",
    "totals_or_end_marker",
    "place_date_issue",
    "signature_stamp",
)

CONT_SLOT_INDEX: dict[str, int] = {name: idx for idx, name in enumerate(CONT_SLOT_NAMES)}
NUM_CONT_SLOTS: int = len(CONT_SLOT_NAMES)  # 14
CONT_SLOT_TOKEN_DIM: int = 10  # [present, cx, cy, w, h, font_h_s, pitch_s, align(3)]

CONT_HEADER_SLOTS: tuple[str, ...] = (
    "header_banner_repeat",
    "page_num_indicator",
    "bl_number_repeat",
    "party_repeat_header",
    "vessel_route_repeat",
)
CONT_BODY_SLOTS: tuple[str, ...] = (
    "cargo_col_headers",
    "cargo_goods_body",
    "container_list_block",
    "freight_tariff_table",
    "legal_clauses_col1",
    "legal_clauses_col2",
)
CONT_FOOTER_SLOTS: tuple[str, ...] = (
    "totals_or_end_marker",
    "place_date_issue",
    "signature_stamp",
)

RiderArchetype = Literal[
    "goods_desc_cont",
    "legal_terms",
    "tabular_ctr_cargo",
    "freight_schedule",
    "container_list",
    "sparse_overflow",
    "party_cargo_cont",
    "mixed_continuation",
]
RIDER_ARCHETYPE_CHOICES: tuple[RiderArchetype, ...] = (
    "goods_desc_cont",
    "legal_terms",
    "tabular_ctr_cargo",
    "freight_schedule",
    "container_list",
    "sparse_overflow",
    "party_cargo_cont",
    "mixed_continuation",
)

PrevPageArchetype = Literal[
    "page0_cover",
    "goods_desc_cont",
    "legal_terms",
    "tabular_ctr_cargo",
    "freight_schedule",
    "container_list",
    "sparse_overflow",
    "party_cargo_cont",
    "mixed_continuation",
]
PREV_ARCHETYPE_CHOICES: tuple[PrevPageArchetype, ...] = (
    "page0_cover",
    *RIDER_ARCHETYPE_CHOICES,
)

# Zero-GT-safe distractor archetypes eligible for compositional mid-doc / trailing page insertion.
DISTRACTOR_ARCHETYPES: frozenset[RiderArchetype] = frozenset(
    {"legal_terms", "freight_schedule", "sparse_overflow"}
)

CONT_DENSITY_MAX: float = 250.0
MAX_TOTAL_PAGES: int = 5

# Global continuation page token (22 dims):
#   - cargo_col_spans:  10 dims (5 cols x [x1, x2])
#   - cargo_col_flags:   3 dims ([has_seal_col, has_h_rules, has_v_rules])
#   - page_margins:      4 dims ([left_margin, right_margin, top_margin, bottom_margin])
#   - page_typo:         2 dims ([median_font_h_s, median_line_pitch_s])
#   - page_structure:    3 dims ([n_regions_norm, is_two_column, gutter_x])
CONT_GLOBAL_DIM: int = 10 + 3 + 4 + 2 + 3  # 22
CONT_DIT_FLOW_DIM: int = NUM_CONT_SLOTS * CONT_SLOT_TOKEN_DIM + CONT_GLOBAL_DIM  # 162

PAGE0_STYLE_DIM: int = 12
PREV_PAGE_DIM: int = len(PREV_ARCHETYPE_CHOICES) + 4  # 9 + 4 = 13
CONT_POS_DIM: int = 4
CONT_CONDITION_DIM: int = (
    CONDITION_DIM
    + len(RIDER_ARCHETYPE_CHOICES)
    + CONT_POS_DIM
    + PAGE0_STYLE_DIM
    + PREV_PAGE_DIM
)  # 20 + 8 + 4 + 12 + 13 = 57
CONT_CONDITION_DIM_NO_CORRIDOR: int = (
    CONDITION_DIM_NO_CORRIDOR
    + len(RIDER_ARCHETYPE_CHOICES)
    + CONT_POS_DIM
    + PAGE0_STYLE_DIM
    + PREV_PAGE_DIM
)  # 17 + 8 + 4 + 12 + 13 = 54


class Page0StyleSummary(BaseModel):
    """Compact 12-D geometric and typographic style signature of Page 0 (`s(L_0)`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_aspect_ratio: float = Field(default=0.7071, ge=0.50, le=1.50)
    left_margin: float = Field(default=0.04, ge=0.0, le=0.45)
    right_margin: float = Field(default=0.96, ge=0.55, le=1.0)
    top_margin: float = Field(default=0.03, ge=0.0, le=0.45)
    bottom_margin: float = Field(default=0.95, ge=0.55, le=1.0)
    gutter_x: float = Field(default=0.50, ge=0.25, le=0.75)
    seam_y: float = Field(default=0.42, ge=0.18, le=0.72)
    footer_y: float = Field(default=0.84, ge=0.55, le=0.98)
    median_font_h: float = Field(default=0.011, ge=0.003, le=0.060)
    median_line_pitch: float = Field(default=0.015, ge=0.004, le=0.090)
    p0_region_count: int = Field(default=90, ge=1, le=500)
    is_ruled_grid: bool = True

    @classmethod
    def from_page0_blueprint(cls, bp: MacroLayoutBlueprint) -> Page0StyleSummary:
        """Derive the deterministic style summary directly from a Page-0 blueprint."""
        present_boxes = [z for z in bp.zones.values() if z.present]
        if present_boxes:
            left_m = _clamp(min(z.x1 for z in present_boxes), 0.0, 0.45)
            right_m = _clamp(max(z.x2 for z in present_boxes), 0.55, 1.0)
            top_m = _clamp(min(z.y1 for z in present_boxes), 0.0, 0.45)
            bot_m = _clamp(max(z.y2 for z in present_boxes), 0.55, 1.0)
            med_fh = float(np.median([z.font_height_norm for z in present_boxes]))
            med_lp = float(np.median([z.line_pitch_norm for z in present_boxes]))
        else:
            left_m, right_m, top_m, bot_m = 0.04, 0.96, 0.03, 0.95
            med_fh, med_lp = 0.011, 0.015
        return cls(
            page_aspect_ratio=round(_clamp(bp.page_aspect_ratio, 0.50, 1.50), 4),
            left_margin=round(left_m, 4),
            right_margin=round(right_m, 4),
            top_margin=round(top_m, 4),
            bottom_margin=round(bot_m, 4),
            gutter_x=round(_clamp(bp.row_hints.gutter_x, 0.25, 0.75), 4),
            seam_y=round(_clamp(bp.row_hints.seam_y, 0.18, 0.72), 4),
            footer_y=round(_clamp(bp.row_hints.footer_y, 0.55, 0.98), 4),
            median_font_h=round(_clamp(med_fh, 0.003, 0.060), 5),
            median_line_pitch=round(_clamp(med_lp, 0.004, 0.090), 5),
            p0_region_count=max(1, min(500, int(bp.p0_region_count))),
            is_ruled_grid=bp.condition.form_style == "ruled_grid",
        )

    def to_vector(self) -> np.ndarray:
        """Encode Page-0 style summary into a 12-D float32 vector in `[0, 1]`."""
        aspect_s = _clamp(
            (self.page_aspect_ratio - ASPECT_MIN) / (ASPECT_MAX - ASPECT_MIN), 0.0, 1.0
        )
        fh_s = _clamp((self.median_font_h - FONT_H_MIN) / (FONT_H_MAX - FONT_H_MIN), 0.0, 1.0)
        lp_s = _clamp(
            (self.median_line_pitch - LINE_PITCH_MIN) / (LINE_PITCH_MAX - LINE_PITCH_MIN),
            0.0,
            1.0,
        )
        dens_s = _clamp(self.p0_region_count / DENSITY_MAX, 0.0, 1.0)
        vec = np.asarray(
            [
                aspect_s,
                self.left_margin,
                self.right_margin,
                self.top_margin,
                self.bottom_margin,
                self.gutter_x,
                self.seam_y,
                self.footer_y,
                fh_s,
                lp_s,
                dens_s,
                1.0 if self.is_ruled_grid else 0.0,
            ],
            dtype=np.float32,
        )
        assert vec.shape == (PAGE0_STYLE_DIM,)
        return vec


class PrevPageSummary(BaseModel):
    """Autoregressive summary of page `k - 1` (`13`-D) conditioning page `k`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    prev_archetype: PrevPageArchetype = "page0_cover"
    prev_left_margin: float = Field(default=0.04, ge=0.0, le=0.45)
    prev_right_margin: float = Field(default=0.96, ge=0.55, le=1.0)
    prev_region_count: int = Field(default=90, ge=0, le=500)
    prev_is_two_column: bool = False

    @classmethod
    def from_page0_blueprint(cls, bp: MacroLayoutBlueprint) -> PrevPageSummary:
        """Build the `k = 1` previous-page summary directly from Page 0."""
        p0 = Page0StyleSummary.from_page0_blueprint(bp)
        return cls(
            prev_archetype="page0_cover",
            prev_left_margin=p0.left_margin,
            prev_right_margin=p0.right_margin,
            prev_region_count=p0.p0_region_count,
            prev_is_two_column=bp.upper_topology == "quadrant_split",
        )

    @classmethod
    def from_continuation_blueprint(cls, cbp: ContinuationPageBlueprint) -> PrevPageSummary:
        """Build the `k -> k + 1` autoregressive summary from continuation page `k`."""
        return cls(
            prev_archetype=cbp.condition.archetype,
            prev_left_margin=round(_clamp(cbp.left_margin, 0.0, 0.45), 4),
            prev_right_margin=round(_clamp(cbp.right_margin, 0.55, 1.0), 4),
            prev_region_count=max(0, min(500, int(cbp.n_regions))),
            prev_is_two_column=bool(cbp.is_two_column),
        )

    def to_vector(self) -> np.ndarray:
        """Encode previous-page summary into a 13-D float32 vector."""
        vec = np.asarray(
            [
                *_one_hot(self.prev_archetype, PREV_ARCHETYPE_CHOICES),
                self.prev_left_margin,
                self.prev_right_margin,
                _clamp(self.prev_region_count / CONT_DENSITY_MAX, 0.0, 1.0),
                1.0 if self.prev_is_two_column else 0.0,
            ],
            dtype=np.float32,
        )
        assert vec.shape == (PREV_PAGE_DIM,)
        return vec


class ContinuationPageCondition(BaseModel):
    """Full 57-D conditioning vector for `ContinuationPageDiTFlow` on page `k >= 1`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_condition: LayoutCondition = Field(default_factory=LayoutCondition)
    archetype: RiderArchetype = "goods_desc_cont"
    page_index: int = Field(default=1, ge=1, le=MAX_TOTAL_PAGES - 1)
    total_pages: int = Field(default=2, ge=2, le=MAX_TOTAL_PAGES)
    p0_style: Page0StyleSummary = Field(default_factory=Page0StyleSummary)
    prev_summary: PrevPageSummary = Field(default_factory=PrevPageSummary)

    @model_validator(mode="after")
    def _validate_page_bounds(self) -> ContinuationPageCondition:
        if self.page_index >= self.total_pages:
            raise ValueError(
                f"page_index ({self.page_index}) must be < total_pages ({self.total_pages})"
            )
        return self

    def to_vector(self, *, include_corridor: bool = True) -> np.ndarray:
        """Encode full continuation conditioning into a 57-D (or corridor-free 54-D) vector."""
        doc_vec = self.doc_condition.to_vector(include_corridor=include_corridor)
        arch_vec = np.asarray(
            _one_hot(self.archetype, RIDER_ARCHETYPE_CHOICES), dtype=np.float32
        )
        pos_vec = np.asarray(
            [
                _clamp(self.page_index / float(MAX_TOTAL_PAGES - 1), 0.0, 1.0),
                _clamp(self.page_index / float(max(self.total_pages - 1, 1)), 0.0, 1.0),
                1.0 if self.page_index == self.total_pages - 1 else 0.0,
                _clamp((self.total_pages - 1) / float(MAX_TOTAL_PAGES - 1), 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        vec = np.concatenate(
            [doc_vec, arch_vec, pos_vec, self.p0_style.to_vector(), self.prev_summary.to_vector()],
            axis=0,
        )
        expected_dim = CONT_CONDITION_DIM if include_corridor else CONT_CONDITION_DIM_NO_CORRIDOR
        assert vec.shape == (expected_dim,)
        return vec


def _slot_box_overlap(a: MacroZoneBox, b: MacroZoneBox) -> float:
    if not (a.present and b.present):
        return 0.0
    ix1, iy1 = max(a.x1, b.x1), max(a.y1, b.y1)
    ix2, iy2 = min(a.x2, b.x2), min(a.y2, b.y2)
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_cont_slot_overlap_area(slots: Mapping[str, MacroZoneBox]) -> float:
    """Sum of pairwise overlapping areas across all 14 present continuation slots."""
    names = list(CONT_SLOT_NAMES)
    total = 0.0
    for i in range(len(names)):
        bi = slots[names[i]]
        if not bi.present:
            continue
        for j in range(i + 1, len(names)):
            bj = slots[names[j]]
            if bj.present:
                total += _slot_box_overlap(bi, bj)
    return total


def _clamp_cont_box(
    box: MacroZoneBox,
    *,
    x1: float | None = None,
    y1: float | None = None,
    x2: float | None = None,
    y2: float | None = None,
) -> MacroZoneBox:
    if not box.present:
        return box
    nx1 = _clamp(box.x1 if x1 is None else x1, 0.004, 0.960)
    ny1 = _clamp(box.y1 if y1 is None else y1, 0.004, 0.965)
    nx2 = _clamp(box.x2 if x2 is None else x2, nx1 + 0.020, 0.996)
    ny2 = _clamp(box.y2 if y2 is None else y2, ny1 + 0.012, 0.996)
    return box.model_copy(
        update={
            "x1": round(nx1, 5),
            "y1": round(ny1, 5),
            "x2": round(nx2, 5),
            "y2": round(ny2, 5),
        }
    )


def _active_cont_overlap_area(
    slots: Mapping[str, MacroZoneBox],
    pinned_slots: frozenset[str],
) -> float:
    """Return total pairwise overlap area across pairs with at least one unpinned slot."""
    present = [(n, b) for n, b in slots.items() if b.present]
    total = 0.0
    for i in range(len(present)):
        na, a = present[i]
        for j in range(i + 1, len(present)):
            nb, b = present[j]
            if na in pinned_slots and nb in pinned_slots:
                continue
            total += _slot_box_overlap(a, b)
    return total


def _resolve_cont_pair_overlap(
    boxes: dict[str, MacroZoneBox],
    name_a: str,
    name_b: str,
    *,
    gap: float = 0.004,
    pinned_slots: frozenset[str] = frozenset(),
) -> None:
    """Resolve pairwise overlap along the minimal-displacement axis without moving pinned slots."""
    a, b = boxes[name_a], boxes[name_b]
    if _slot_box_overlap(a, b) <= 1e-7:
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
        if ov_x < ov_y and abs(fb.cx - pb.cx) > 0.04:
            if fb.cx <= pb.cx and pb.x1 - gap >= 0.024:
                nx2 = pb.x1 - gap
                boxes[free_n] = _clamp_cont_box(fb, x1=min(fb.x1, nx2 - 0.020), x2=nx2)
                return
            if pb.x2 + gap <= 0.976:
                nx1 = pb.x2 + gap
                boxes[free_n] = _clamp_cont_box(fb, x1=nx1, x2=max(fb.x2, nx1 + 0.020))
                return
        if fb.cy <= pb.cy and pb.y1 - gap >= 0.018:
            ny2 = pb.y1 - gap
            boxes[free_n] = _clamp_cont_box(fb, y1=min(fb.y1, ny2 - 0.014), y2=ny2)
            return
        if pb.y2 + gap <= 0.982:
            ny1 = pb.y2 + gap
            boxes[free_n] = _clamp_cont_box(fb, y1=ny1, y2=max(fb.y2, ny1 + 0.014))
            return
        if pb.y1 - gap >= 0.018:
            ny2 = pb.y1 - gap
            boxes[free_n] = _clamp_cont_box(fb, y1=min(fb.y1, ny2 - 0.014), y2=ny2)
        return

    ov_x = min(a.x2, b.x2) - max(a.x1, b.x1)
    ov_y = min(a.y2, b.y2) - max(a.y1, b.y1)

    # Prefer horizontal split when boxes sit side-by-side (e.g., header banner vs B/L repeat,
    # legal col1 vs col2, place_date_issue vs signature_stamp).
    if ov_x < ov_y and abs(a.cx - b.cx) > 0.06:
        left_n, right_n = (name_a, name_b) if a.cx <= b.cx else (name_b, name_a)
        lb, rb = boxes[left_n], boxes[right_n]
        mid_x = _clamp(0.5 * (lb.x2 + rb.x1), lb.x1 + 0.025, rb.x2 - 0.025)
        if lb.x1 + 0.020 < mid_x - 0.5 * gap and mid_x + 0.5 * gap < rb.x2 - 0.020:
            boxes[left_n] = _clamp_cont_box(lb, x2=mid_x - 0.5 * gap)
            boxes[right_n] = _clamp_cont_box(rb, x1=mid_x + 0.5 * gap)
            if _slot_box_overlap(boxes[left_n], boxes[right_n]) <= 1e-7:
                return

    # Otherwise separate vertically preserving top-to-bottom order.
    top_n, bot_n = (name_a, name_b) if a.cy <= b.cy else (name_b, name_a)
    tb, bb = boxes[top_n], boxes[bot_n]
    mid_y = _clamp(0.5 * (tb.y2 + bb.y1), tb.y1 + 0.015, bb.y2 - 0.015)
    if tb.y1 + 0.012 < mid_y - 0.5 * gap and mid_y + 0.5 * gap < bb.y2 - 0.012:
        boxes[top_n] = _clamp_cont_box(tb, y2=mid_y - 0.5 * gap)
        boxes[bot_n] = _clamp_cont_box(bb, y1=mid_y + 0.5 * gap)
        if _slot_box_overlap(boxes[top_n], boxes[bot_n]) <= 1e-7:
            return

    # Hard push-down / shrink fallback guaranteeing exact zero overlap.
    new_by1 = tb.y2 + gap
    if new_by1 + 0.014 <= 0.996:
        boxes[bot_n] = _clamp_cont_box(bb, y1=new_by1, y2=max(bb.y2, new_by1 + 0.014))
        if _slot_box_overlap(boxes[top_n], boxes[bot_n]) <= 1e-7:
            return
    new_ty2 = bb.y1 - gap
    if new_ty2 - 0.014 >= 0.004:
        boxes[top_n] = _clamp_cont_box(tb, y1=min(tb.y1, new_ty2 - 0.014), y2=new_ty2)
        if _slot_box_overlap(boxes[top_n], boxes[bot_n]) <= 1e-7:
            return
    # Horizontal fallback when vertical headroom is exhausted (e.g., clustered near y=0.98).
    left_n, right_n = (name_a, name_b) if a.cx <= b.cx else (name_b, name_a)
    lb, rb = boxes[left_n], boxes[right_n]
    split_x = _clamp(0.5 * (lb.cx + rb.cx), 0.04, 0.96)
    boxes[left_n] = _clamp_cont_box(
        lb, x1=min(lb.x1, split_x - 0.024), x2=max(0.024, split_x - 0.5 * gap)
    )
    boxes[right_n] = _clamp_cont_box(
        rb, x1=min(0.972, split_x + 0.5 * gap), x2=max(rb.x2, split_x + 0.024)
    )


def project_continuation_blueprint(
    bp: ContinuationPageBlueprint,
    *,
    pinned_slots: frozenset[str] = frozenset(),
) -> ContinuationPageBlueprint:
    """Deterministically project a continuation blueprint onto valid non-overlapping geometry.

    When `pinned_slots` is non-empty (Flow Inpainting), pinned slots keep their exact seed geometry
    while unpinned slots are separated cleanly around them.
    """
    boxes: dict[str, MacroZoneBox] = {
        name: (bp.slots[name] if name in pinned_slots else _clamp_cont_box(bp.slots[name]))
        for name in CONT_SLOT_NAMES
    }
    gutter_x = _clamp(bp.gutter_x, 0.38, 0.62)

    # 1. Enforce crisp 2-column legal separation when both legal columns are present & unpinned.
    if (
        boxes["legal_clauses_col1"].present
        and boxes["legal_clauses_col2"].present
        and "legal_clauses_col1" not in pinned_slots
        and "legal_clauses_col2" not in pinned_slots
    ):
        c1, c2 = boxes["legal_clauses_col1"], boxes["legal_clauses_col2"]
        split_x = _clamp(0.5 * (c1.x2 + c2.x1), 0.40, 0.60)
        if c1.x1 + 0.08 < split_x - 0.004 and split_x + 0.004 < c2.x2 - 0.08:
            boxes["legal_clauses_col1"] = _clamp_cont_box(c1, x2=split_x - 0.004)
            boxes["legal_clauses_col2"] = _clamp_cont_box(c2, x1=split_x + 0.004)
            gutter_x = split_x

    # 2. Enforce canonical band ordering: top header repeat -> cargo headers -> body -> footer.
    header_present = [n for n in CONT_HEADER_SLOTS if boxes[n].present]
    body_present = [n for n in CONT_BODY_SLOTS if boxes[n].present]
    footer_present = [n for n in CONT_FOOTER_SLOTS if boxes[n].present]

    # Clamp header repeat band strictly above body top (when body exists).
    if header_present and body_present:
        pinned_hdr_max = max(
            (boxes[n].y2 for n in header_present if n in pinned_slots), default=0.0
        )
        hdr_max_y = max(pinned_hdr_max, min(0.32, max(boxes[n].y2 for n in header_present)))
        for n in header_present:
            if n in pinned_slots:
                continue
            b = boxes[n]
            if b.y2 > hdr_max_y:
                new_y1 = min(b.y1, max(0.006, hdr_max_y - max(0.016, b.height)))
                boxes[n] = _clamp_cont_box(b, y1=new_y1, y2=hdr_max_y)
        min_body_y = hdr_max_y + 0.005
        for n in body_present:
            if n in pinned_slots:
                continue
            b = boxes[n]
            if b.y1 < min_body_y:
                new_y2 = max(b.y2, min(0.95, min_body_y + max(0.020, b.height * 0.7)))
                boxes[n] = _clamp_cont_box(b, y1=min_body_y, y2=new_y2)

    # Keep cargo_col_headers strictly above cargo_goods_body / container_list_block.
    if boxes["cargo_col_headers"].present:
        ch = boxes["cargo_col_headers"]
        if "cargo_col_headers" not in pinned_slots:
            ch_y2 = min(ch.y2, ch.y1 + 0.065)
            boxes["cargo_col_headers"] = _clamp_cont_box(ch, y2=ch_y2)
        else:
            ch_y2 = ch.y2
        for below_n in ("cargo_goods_body", "container_list_block"):
            if below_n in pinned_slots:
                continue
            if boxes[below_n].present and boxes[below_n].y1 < ch_y2 + 0.004:
                bb = boxes[below_n]
                ny1 = min(0.92, ch_y2 + 0.004)
                boxes[below_n] = _clamp_cont_box(bb, y1=ny1, y2=max(bb.y2, ny1 + 0.03))

    # Keep footer slots strictly below body bottom.
    if body_present and footer_present:
        foot_min_y = max(0.68, min(boxes[n].y1 for n in footer_present))
        for n in body_present:
            if n in pinned_slots:
                continue
            b = boxes[n]
            if b.y2 > foot_min_y - 0.005:
                ny2 = max(b.y1 + 0.020, foot_min_y - 0.005)
                boxes[n] = _clamp_cont_box(b, y2=ny2)
        actual_body_max = max(boxes[n].y2 for n in body_present)
        for n in footer_present:
            if n in pinned_slots:
                continue
            b = boxes[n]
            if b.y1 < actual_body_max + 0.005:
                ny1 = min(0.975, actual_body_max + 0.005)
                boxes[n] = _clamp_cont_box(b, y1=ny1, y2=max(b.y2, ny1 + 0.015))

    # 3. Iteratively resolve any residual pairwise overlaps across all 14 continuation slots.
    names = list(CONT_SLOT_NAMES)
    for _ in range(12):
        if _active_cont_overlap_area(boxes, pinned_slots) <= 1e-6:
            break
        for i in range(len(names)):
            if not boxes[names[i]].present:
                continue
            for j in range(i + 1, len(names)):
                if boxes[names[j]].present:
                    _resolve_cont_pair_overlap(
                        boxes, names[i], names[j], pinned_slots=pinned_slots
                    )
    # Final guaranteed-feasible band allocation if extreme untrained noise stacked unpinned slots.
    if not pinned_slots and compute_cont_slot_overlap_area(boxes) > 1e-6:
        active = sorted(
            [n for n in names if boxes[n].present],
            key=lambda n: (boxes[n].cy, boxes[n].cx),
        )
        n_act = len(active)
        slot_h = max(0.014, (0.96 - 0.004 * max(n_act - 1, 0)) / max(n_act, 1))
        for k, n in enumerate(active):
            y1 = 0.02 + k * (slot_h + 0.004)
            y2 = min(0.994, y1 + slot_h)
            boxes[n] = _clamp_cont_box(boxes[n], y1=y1, y2=y2)

    # 4. Enforce monotonic 5-column cargo grid.
    cc = bp.cargo_columns
    m1 = _clamp(cc.marks_x1, 0.015, 0.14)
    p1 = _clamp(cc.pkgs_x1, m1 + 0.08, 0.36)
    d1 = _clamp(cc.desc_x1, p1 + 0.07, 0.50)
    w1 = _clamp(cc.weight_x1, d1 + 0.16, 0.82)
    v1 = _clamp(cc.volume_x1, w1 + 0.06, 0.91)
    v2 = _clamp(cc.volume_x2, v1 + 0.05, 0.99)
    clean_cc = CargoColumnSubGrid(
        marks_x1=round(m1, 4),
        marks_x2=round(p1, 4),
        pkgs_x1=round(p1, 4),
        pkgs_x2=round(d1, 4),
        desc_x1=round(d1, 4),
        desc_x2=round(w1, 4),
        weight_x1=round(w1, 4),
        weight_x2=round(v1, 4),
        volume_x1=round(v1, 4),
        volume_x2=round(v2, 4),
        has_dedicated_seal_col=cc.has_dedicated_seal_col,
        has_horizontal_rules=cc.has_horizontal_rules,
        has_vertical_rules=cc.has_vertical_rules,
    )

    present_boxes = [b for b in boxes.values() if b.present]
    if present_boxes:
        left_m = round(_clamp(min(b.x1 for b in present_boxes), 0.004, 0.45), 4)
        right_m = round(_clamp(max(b.x2 for b in present_boxes), 0.55, 0.996), 4)
        top_m = round(_clamp(min(b.y1 for b in present_boxes), 0.004, 0.45), 4)
        bot_m = round(_clamp(max(b.y2 for b in present_boxes), 0.55, 0.996), 4)
    else:
        left_m, right_m, top_m, bot_m = (
            bp.left_margin,
            bp.right_margin,
            bp.top_margin,
            bp.bottom_margin,
        )

    is_two_col = bool(
        bp.is_two_column
        or (boxes["legal_clauses_col1"].present and boxes["legal_clauses_col2"].present)
    )
    return bp.model_copy(
        update={
            "slots": boxes,
            "cargo_columns": clean_cc,
            "left_margin": left_m,
            "right_margin": right_m,
            "top_margin": top_m,
            "bottom_margin": bot_m,
            "gutter_x": round(gutter_x, 4),
            "is_two_column": is_two_col,
        }
    )


class ContinuationPageBlueprint(BaseModel):
    """Complete 14-slot geometric + typographic blueprint of a subsequent B/L page (`p2..p5`)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    blueprint_id: str = Field(min_length=1)
    source_document_id: str = Field(min_length=1)
    page_index: int = Field(ge=1, le=MAX_TOTAL_PAGES - 1)
    total_pages: int = Field(ge=2, le=MAX_TOTAL_PAGES)
    label_source: LabelSource
    page_aspect_ratio: float = Field(default=0.7071, ge=0.50, le=1.50)
    condition: ContinuationPageCondition
    slots: dict[str, MacroZoneBox]
    cargo_columns: CargoColumnSubGrid = Field(default_factory=CargoColumnSubGrid)
    left_margin: float = Field(default=0.04, ge=0.0, le=0.45)
    right_margin: float = Field(default=0.96, ge=0.55, le=1.0)
    top_margin: float = Field(default=0.03, ge=0.0, le=0.45)
    bottom_margin: float = Field(default=0.95, ge=0.55, le=1.0)
    median_font_h: float = Field(default=0.0105, ge=0.003, le=0.060)
    median_line_pitch: float = Field(default=0.0145, ge=0.004, le=0.090)
    n_regions: int = Field(default=60, ge=0, le=500)
    is_two_column: bool = False
    gutter_x: float = Field(default=0.50, ge=0.25, le=0.75)
    visual_cell_count: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _validate_slots_and_pages(self) -> ContinuationPageBlueprint:
        expected = set(CONT_SLOT_NAMES)
        actual = set(self.slots.keys())
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"Continuation slots mismatch: missing={missing}, extra={extra}"
            )
        if self.page_index != self.condition.page_index:
            raise ValueError("page_index must match condition.page_index")
        if self.total_pages != self.condition.total_pages:
            raise ValueError("total_pages must match condition.total_pages")
        return self

    def to_dit_flow_vector(self) -> np.ndarray:
        """Serialize to deterministic 162-D float32 vector (14 slot tokens x 10 + 22 global)."""
        slot_tokens: list[float] = []
        for sname in CONT_SLOT_NAMES:
            box = self.slots[sname]
            if box.present:
                fh_s = _clamp(
                    (box.font_height_norm - FONT_H_MIN) / (FONT_H_MAX - FONT_H_MIN), 0.0, 1.0
                )
                lp_s = _clamp(
                    (box.line_pitch_norm - LINE_PITCH_MIN) / (LINE_PITCH_MAX - LINE_PITCH_MIN),
                    0.0,
                    1.0,
                )
                slot_tokens.extend(
                    [
                        1.0,
                        box.cx,
                        box.cy,
                        box.width,
                        box.height,
                        fh_s,
                        lp_s,
                        *_one_hot(box.align, ALIGN_CHOICES),
                    ]
                )
            else:
                slot_tokens.extend([0.0, 0.5, 0.5, 0.0, 0.0, 0.2, 0.2, 1.0, 0.0, 0.0])

        cc = self.cargo_columns
        fh_g = _clamp((self.median_font_h - FONT_H_MIN) / (FONT_H_MAX - FONT_H_MIN), 0.0, 1.0)
        lp_g = _clamp(
            (self.median_line_pitch - LINE_PITCH_MIN) / (LINE_PITCH_MAX - LINE_PITCH_MIN),
            0.0,
            1.0,
        )
        glob = [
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
            1.0 if cc.has_dedicated_seal_col else 0.0,
            1.0 if cc.has_horizontal_rules else 0.0,
            1.0 if cc.has_vertical_rules else 0.0,
            self.left_margin,
            self.right_margin,
            self.top_margin,
            self.bottom_margin,
            fh_g,
            lp_g,
            _clamp(self.n_regions / CONT_DENSITY_MAX, 0.0, 1.0),
            1.0 if self.is_two_column else 0.0,
            self.gutter_x,
        ]
        vec = np.asarray(slot_tokens + glob, dtype=np.float32)
        assert vec.shape == (CONT_DIT_FLOW_DIM,)
        return vec

    @classmethod
    def from_dit_flow_vector(
        cls,
        vec: np.ndarray,
        *,
        blueprint_id: str,
        condition: ContinuationPageCondition,
        label_source: LabelSource = "generated_dit_flow",
        source_document_id: str | None = None,
        presence_threshold: float = 0.45,
        apply_projection: bool = True,
        pinned_slots: frozenset[str] = frozenset(),
    ) -> ContinuationPageBlueprint:
        """Decode a 162-D vector from `ContinuationPageDiTFlow` and project to valid geometry."""
        v = np.asarray(vec, dtype=np.float32).reshape(-1)
        if v.shape != (CONT_DIT_FLOW_DIM,):
            raise ValueError(
                f"Expected {CONT_DIT_FLOW_DIM}-D continuation flow vector, got {v.shape}"
            )

        slots: dict[str, MacroZoneBox] = {}
        for idx, sname in enumerate(CONT_SLOT_NAMES):
            base = idx * CONT_SLOT_TOKEN_DIM
            pres = float(v[base]) >= presence_threshold
            if not pres:
                slots[sname] = MacroZoneBox(present=False)
                continue
            cx = _clamp(float(v[base + 1]), 0.02, 0.98)
            cy = _clamp(float(v[base + 2]), 0.02, 0.98)
            w = _clamp(float(v[base + 3]), 0.03, 0.96)
            h = _clamp(float(v[base + 4]), 0.014, 0.92)
            x1 = _clamp(cx - 0.5 * w, 0.004, 0.960)
            y1 = _clamp(cy - 0.5 * h, 0.004, 0.965)
            x2 = _clamp(cx + 0.5 * w, x1 + 0.020, 0.996)
            y2 = _clamp(cy + 0.5 * h, y1 + 0.012, 0.996)
            fh = FONT_H_MIN + _clamp(float(v[base + 5]), 0.0, 1.0) * (FONT_H_MAX - FONT_H_MIN)
            lp = LINE_PITCH_MIN + _clamp(float(v[base + 6]), 0.0, 1.0) * (
                LINE_PITCH_MAX - LINE_PITCH_MIN
            )
            align_idx = int(np.argmax(v[base + 7 : base + 10]))
            n_lines = max(1, min(200, round((y2 - y1) / max(lp, 0.008))))
            slots[sname] = MacroZoneBox(
                present=True,
                x1=round(x1, 5),
                y1=round(y1, 5),
                x2=round(x2, 5),
                y2=round(y2, 5),
                font_height_norm=round(fh, 5),
                line_pitch_norm=round(max(lp, fh * 1.05), 5),
                align=ALIGN_CHOICES[align_idx],
                n_lines_est=n_lines,
                visual_cell_snapped=False,
            )

        # Guarantee at least one body slot is present for non-empty pages.
        if not any(b.present for b in slots.values()):
            default_slot = (
                "legal_clauses_col1"
                if condition.archetype == "legal_terms"
                else (
                    "freight_tariff_table"
                    if condition.archetype == "freight_schedule"
                    else (
                        "container_list_block"
                        if condition.archetype == "container_list"
                        else "cargo_goods_body"
                    )
                )
            )
            slots[default_slot] = MacroZoneBox(
                present=True,
                x1=0.05,
                y1=0.14,
                x2=0.95,
                y2=0.82,
                font_height_norm=0.010,
                line_pitch_norm=0.014,
                align="left",
                n_lines_est=30,
            )

        g_off = NUM_CONT_SLOTS * CONT_SLOT_TOKEN_DIM
        g = v[g_off:]
        m1 = _clamp(float(g[0]), 0.015, 0.14)
        p1 = _clamp(float(g[2]), m1 + 0.08, 0.36)
        d1 = _clamp(float(g[4]), p1 + 0.07, 0.50)
        w1 = _clamp(float(g[6]), d1 + 0.16, 0.82)
        v1 = _clamp(float(g[8]), w1 + 0.06, 0.91)
        v2 = _clamp(float(g[9]), v1 + 0.05, 0.99)
        cargo_cols = CargoColumnSubGrid(
            marks_x1=round(m1, 4),
            marks_x2=round(p1, 4),
            pkgs_x1=round(p1, 4),
            pkgs_x2=round(d1, 4),
            desc_x1=round(d1, 4),
            desc_x2=round(w1, 4),
            weight_x1=round(w1, 4),
            weight_x2=round(v1, 4),
            volume_x1=round(v1, 4),
            volume_x2=round(v2, 4),
            has_dedicated_seal_col=float(g[10]) >= 0.5,
            has_horizontal_rules=float(g[11]) >= 0.5,
            has_vertical_rules=float(g[12]) >= 0.5,
        )

        left_m = _clamp(float(g[13]), 0.004, 0.45)
        right_m = _clamp(float(g[14]), 0.55, 0.996)
        top_m = _clamp(float(g[15]), 0.004, 0.45)
        bot_m = _clamp(float(g[16]), 0.55, 0.996)
        fh_g = FONT_H_MIN + _clamp(float(g[17]), 0.0, 1.0) * (FONT_H_MAX - FONT_H_MIN)
        lp_g = LINE_PITCH_MIN + _clamp(float(g[18]), 0.0, 1.0) * (
            LINE_PITCH_MAX - LINE_PITCH_MIN
        )
        n_reg = max(1, min(500, round(_clamp(float(g[19]), 0.0, 1.0) * CONT_DENSITY_MAX)))
        is_two_col = float(g[20]) >= 0.5
        gutter_x = _clamp(float(g[21]), 0.25, 0.75)

        bp = cls(
            blueprint_id=blueprint_id,
            source_document_id=source_document_id or blueprint_id,
            page_index=condition.page_index,
            total_pages=condition.total_pages,
            label_source=label_source,
            # Strictly inherit Page 0's exact paper aspect ratio (r = +0.9999 in real B/Ls!).
            page_aspect_ratio=condition.p0_style.page_aspect_ratio,
            condition=condition,
            slots=slots,
            cargo_columns=cargo_cols,
            left_margin=round(left_m, 4),
            right_margin=round(right_m, 4),
            top_margin=round(top_m, 4),
            bottom_margin=round(bot_m, 4),
            median_font_h=round(fh_g, 5),
            median_line_pitch=round(max(lp_g, fh_g * 1.05), 5),
            n_regions=n_reg,
            is_two_column=is_two_col,
            gutter_x=round(gutter_x, 4),
            visual_cell_count=0,
        )
        return (
            project_continuation_blueprint(bp, pinned_slots=pinned_slots)
            if apply_projection
            else bp
        )


class PageSequencePrior:
    """Stage 2a controllable empirical + Markov page-plan model `p_seq(N, a_{1:N-1} | c)`.

    Models:
      1. Exact document page count `N in {1..5}` conditioned on `(page_bucket, container_bucket,
         carrier_tier)` with hierarchical backoff to `(page_bucket, container_bucket)` and
         `page_bucket`.
      2. Continuation page archetype sequences `a_{1:N-1}` via a blend of:
         - Exact empirical sequences observed for `(N, carrier_tier, container_bucket)` / `(N,)`,
         - First-order smoothed Markov transitions `P(a_k | a_{k-1}, page_index=k)` so novel yet
           realistic sequences (including mid-doc `legal_terms` inserts) can be sampled freely, AND
         - Explicit user/curriculum sequence override (`explicit_archetypes`) for targeted training.
    """

    def __init__(
        self,
        *,
        page_count_tables: dict[str, dict[int, float]],
        seq_tables: dict[str, dict[tuple[RiderArchetype, ...], float]],
        markov_tables: dict[str, dict[RiderArchetype, float]],
        n_documents_fitted: int,
        n_multipage_fitted: int,
    ) -> None:
        self.page_count_tables = page_count_tables
        self.seq_tables = seq_tables
        self.markov_tables = markov_tables
        self.n_documents_fitted = n_documents_fitted
        self.n_multipage_fitted = n_multipage_fitted

    @staticmethod
    def _normalize_counter(counts: Mapping[Any, float]) -> dict[Any, float]:
        tot = float(sum(counts.values()))
        if tot <= 0.0:
            return {}
        return {k: float(v) / tot for k, v in counts.items() if v > 0.0}

    @classmethod
    def fit(
        cls,
        p0_blueprints: Sequence[MacroLayoutBlueprint],
        cont_blueprints: Sequence[ContinuationPageBlueprint],
        *,
        markov_smoothing: float = 0.25,
    ) -> PageSequencePrior:
        """Fit `PageSequencePrior` directly from real Page-0 + continuation blueprints."""
        if not p0_blueprints:
            raise ValueError("Cannot fit PageSequencePrior on an empty blueprint list")

        cont_by_doc: dict[str, list[ContinuationPageBlueprint]] = defaultdict(list)
        for cbp in cont_blueprints:
            cont_by_doc[cbp.source_document_id].append(cbp)

        pc_counts: dict[str, Counter[int]] = defaultdict(Counter)
        seq_counts: dict[str, Counter[tuple[RiderArchetype, ...]]] = defaultdict(Counter)
        mk_counts: dict[str, Counter[RiderArchetype]] = defaultdict(Counter)
        n_mp = 0

        for p0 in p0_blueprints:
            cond = p0.condition
            doc_conts = sorted(
                cont_by_doc.get(p0.source_document_id, ()), key=lambda c: c.page_index
            )
            n_pages = min(MAX_TOTAL_PAGES, max(1, 1 + len(doc_conts)))
            # Keep page_bucket strictly aligned with realized page count.
            pb = "1_page" if n_pages == 1 else ("2_page" if n_pages == 2 else "3plus_page")

            for key in (
                f"{pb}|{cond.container_bucket}|{cond.carrier_tier}",
                f"{pb}|{cond.container_bucket}",
                f"{pb}",
            ):
                pc_counts[key][n_pages] += 1

            if n_pages < 2:
                continue
            n_mp += 1
            seq: tuple[RiderArchetype, ...] = tuple(c.condition.archetype for c in doc_conts)
            for key in (
                f"N={n_pages}|{cond.carrier_tier}|{cond.container_bucket}",
                f"N={n_pages}|{cond.carrier_tier}",
                f"N={n_pages}",
            ):
                seq_counts[key][seq] += 1

            prev_a: PrevPageArchetype = "page0_cover"
            for idx, cur_a in enumerate(seq, start=1):
                mk_counts[f"k={idx}|prev={prev_a}"][cur_a] += 1
                mk_counts[f"prev={prev_a}"][cur_a] += 1
                mk_counts["global"][cur_a] += 1
                prev_a = cur_a

        pc_tables = {k: cls._normalize_counter(c) for k, c in pc_counts.items()}
        seq_tables = {k: cls._normalize_counter(c) for k, c in seq_counts.items()}

        mk_tables: dict[str, dict[RiderArchetype, float]] = {}
        for k, counts in mk_counts.items():
            smoothed = {
                arch: float(counts.get(arch, 0)) + markov_smoothing
                for arch in RIDER_ARCHETYPE_CHOICES
            }
            mk_tables[k] = cls._normalize_counter(smoothed)

        return cls(
            page_count_tables=pc_tables,
            seq_tables=seq_tables,
            markov_tables=mk_tables,
            n_documents_fitted=len(p0_blueprints),
            n_multipage_fitted=n_mp,
        )

    @staticmethod
    def _weighted_choice(dist: Mapping[Any, float], rng: random.Random) -> Any:
        items = list(dist.items())
        weights = [w for _, w in items]
        return rng.choices([k for k, _ in items], weights=weights, k=1)[0]

    def sample_plan(
        self,
        condition: LayoutCondition,
        rng: random.Random,
        *,
        explicit_n_pages: int | None = None,
        explicit_archetypes: Sequence[RiderArchetype] | None = None,
        empirical_seq_prob: float = 0.65,
    ) -> tuple[int, tuple[RiderArchetype, ...]]:
        """Sample `(total_pages, archetype_sequence)` for a document, or apply explicit recipe."""
        if explicit_archetypes is not None:
            seq = tuple(explicit_archetypes)
            if len(seq) > MAX_TOTAL_PAGES - 1:
                raise ValueError(
                    f"explicit_archetypes supports at most {MAX_TOTAL_PAGES - 1} continuation "
                    f"pages, got {len(seq)}"
                )
            for a in seq:
                if a not in RIDER_ARCHETYPE_CHOICES:
                    raise ValueError(f"Unknown RiderArchetype: {a!r}")
            return 1 + len(seq), seq

        if explicit_n_pages is not None:
            if not (1 <= explicit_n_pages <= MAX_TOTAL_PAGES):
                raise ValueError(
                    f"explicit_n_pages must be in [1, {MAX_TOTAL_PAGES}], got {explicit_n_pages}"
                )
            n_pages = explicit_n_pages
        elif condition.page_bucket == "1_page":
            n_pages = 1
        elif condition.page_bucket == "2_page":
            n_pages = 2
        else:
            # 3plus_page: sample N in {3, 4, 5} from empirical conditional distribution.
            dist = None
            for key in (
                f"3plus_page|{condition.container_bucket}|{condition.carrier_tier}",
                f"3plus_page|{condition.container_bucket}",
                "3plus_page",
            ):
                cand = self.page_count_tables.get(key)
                if cand:
                    dist = {n: p for n, p in cand.items() if n >= 3}
                    if dist:
                        break
            n_pages = int(self._weighted_choice(dist, rng)) if dist else 3

        if n_pages == 1:
            return 1, ()

        # With probability `empirical_seq_prob`, sample an exact observed sequence matching N.
        if rng.random() < empirical_seq_prob:
            for key in (
                f"N={n_pages}|{condition.carrier_tier}|{condition.container_bucket}",
                f"N={n_pages}|{condition.carrier_tier}",
                f"N={n_pages}",
            ):
                sdist = self.seq_tables.get(key)
                if sdist:
                    return n_pages, tuple(self._weighted_choice(sdist, rng))

        # Otherwise generate via smoothed first-order Markov chain P(a_k | a_{k-1}, k).
        seq_out: list[RiderArchetype] = []
        prev_a: PrevPageArchetype = "page0_cover"
        for k in range(1, n_pages):
            mdist = (
                self.markov_tables.get(f"k={k}|prev={prev_a}")
                or self.markov_tables.get(f"prev={prev_a}")
                or self.markov_tables.get("global")
                or {a: 1.0 / len(RIDER_ARCHETYPE_CHOICES) for a in RIDER_ARCHETYPE_CHOICES}
            )
            chosen: RiderArchetype = self._weighted_choice(mdist, rng)
            seq_out.append(chosen)
            prev_a = chosen
        return n_pages, tuple(seq_out)

    def to_dict(self) -> dict[str, Any]:
        """Serialize sequence prior cleanly to JSON-compatible dict."""
        return {
            "schema_version": 1,
            "n_documents_fitted": self.n_documents_fitted,
            "n_multipage_fitted": self.n_multipage_fitted,
            "page_count_tables": {
                k: {str(n): round(p, 6) for n, p in sorted(v.items())}
                for k, v in sorted(self.page_count_tables.items())
            },
            "seq_tables": {
                k: {"|".join(seq): round(p, 6) for seq, p in sorted(v.items())}
                for k, v in sorted(self.seq_tables.items())
            },
            "markov_tables": {
                k: {a: round(p, 6) for a, p in sorted(v.items())}
                for k, v in sorted(self.markov_tables.items())
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> PageSequencePrior:
        """Deserialize `PageSequencePrior` from a dictionary."""
        pc = {
            k: {int(n): float(p) for n, p in v.items()}
            for k, v in payload["page_count_tables"].items()
        }
        seq = {
            k: {tuple(s.split("|")): float(p) for s, p in v.items()}  # type: ignore[misc]
            for k, v in payload["seq_tables"].items()
        }
        mk = {
            k: {a: float(p) for a, p in v.items()}  # type: ignore[misc]
            for k, v in payload["markov_tables"].items()
        }
        return cls(
            page_count_tables=pc,
            seq_tables=seq,
            markov_tables=mk,
            n_documents_fitted=int(payload["n_documents_fitted"]),
            n_multipage_fitted=int(payload["n_multipage_fitted"]),
        )

    def save_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> PageSequencePrior:
        if not path.exists():
            raise FileNotFoundError(f"PageSequencePrior JSON not found: {path}")
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))
