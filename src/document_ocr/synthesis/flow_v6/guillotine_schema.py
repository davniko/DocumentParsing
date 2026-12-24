"""Canonical Recursive Guillotine Partition Tree Schema for Flow v6.1.

Every document page (Page 0 cover AND continuation pages `p1..pN`) is represented as a
strictly non-overlapping, shared-boundary Recursive Guillotine Partition Tree (`VStack` /
`HStack` / `Leaf`) serialized in topological pre-order (`parent_idx[i] < i`, `depth <= 5`,
`N <= 64` nodes):

- **Global Page Frame (`8-D` in `[0, 1]`):**
  `[aspect_norm, frame_x1, frame_y1, frame_x2, frame_y2, outer_border_w_norm,
    header_scale_norm, base_pad_norm]`.
- **Per-Node Continuous State (`8-D` in `[0, 1]`):**
  `[log_weight_norm, body_font_pt_norm, caption_font_pt_norm, line_height_norm,
    pad_x_norm, pad_y_norm, align_center, align_right]`.
  For every internal split parent `p`, its children's exact split fractions are
  `softmax(log_weight)` across siblings (centered to zero mean on ground truth so the
  mapping is unique and permutation-equivariant). Every leaf's `[x1, y1, x2, y2]` box is
  computed deterministically and differentiably by walking down the tree from the page
  frame — guaranteeing `overlap == 0.0`, exact boundary sharing (`track_align == 0.0`,
  `row_align == 0.0`), and full frame coverage (`sum(leaf_area) == frame_area`) by
  construction!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from document_ocr.synthesis.flow_v6.schema import (
    BORDER_STYLE_INDEX,
    BORDER_STYLES,
    DEMAND_DIM,
    FONT_PT_MAX,
    FONT_PT_MIN,
    PAGE_FUNCTION_NAMES,
    StyleContext,
    denormalize_aspect,
    denormalize_font_pt,
    normalize_aspect,
    normalize_font_pt,
)

# ---------------------------------------------------------------------------
# Discrete Vocabularies (Strictly Corridor-Free)
# ---------------------------------------------------------------------------

NODE_KINDS: tuple[str, ...] = ("vstack", "hstack", "leaf")
NODE_KIND_INDEX: dict[str, int] = {k: i for i, k in enumerate(NODE_KINDS)}

ZONE_TYPES: tuple[str, ...] = (
    "root",
    "masthead",
    "upper",
    "upper_left",
    "upper_right",
    "route",
    "cargo",
    "mid_freight",
    "footer",
    "cont_header",
    "cont_body",
    "cont_footer",
)
ZONE_TYPE_INDEX: dict[str, int] = {z: i for i, z in enumerate(ZONE_TYPES)}

LEAF_ROLES: tuple[str, ...] = (
    "none",  # internal split node
    # Page-0 header & references
    "header_banner",
    "bl_number",
    "booking_export_ref",
    # Parties
    "shipper",
    "consignee",
    "notify",
    "delivery_agent",
    "forwarding_agent",
    "consolidator",
    # Auxiliary authentic form furniture
    "export_refs_aux",
    "carrier_notice_aux",
    "final_destination_aux",
    "service_mode_aux",
    "transshipment_aux",
    # Route & transport atomic cells
    "pre_carriage",
    "place_of_receipt",
    "vessel_voyage",
    "port_of_loading",
    "port_of_discharge",
    "place_of_delivery",
    # Cargo / rider table columns (first-class hstack children!)
    "cargo_col_marks",
    "cargo_col_container",
    "cargo_col_seal",
    "cargo_col_packages",
    "cargo_col_description",
    "cargo_col_weight",
    "cargo_col_measurement",
    "cargo_col_other",
    # Cargo summary / equipment strip / freight
    "cargo_totals_bar",
    "equipment_alloc_strip",
    "freight_table_band",
    "freight_payable_at",
    "freight_terms_cell",
    # Footer & execution cells
    "place_of_issue",
    "date_of_issue",
    "shipped_on_board",
    "num_originals",
    "place_and_date_combined",
    "witness_legal_footer",
    "signature_stamp",
    "bottom_terms_bar",
    # Continuation page roles
    "cont_header_banner",
    "cont_rider_inline",
    "cont_legal_col",
    "cont_footer_bar",
)
LEAF_ROLE_INDEX: dict[str, int] = {r: i for i, r in enumerate(LEAF_ROLES)}

MAX_GUILLOTINE_NODES: int = 64
MAX_TREE_DEPTH: int = 6
MAX_SIBLING_POS: int = 8

GUILLOTINE_GLOBAL_DIM: int = 8
GUILLOTINE_NODE_CONT_DIM: int = 8

# Physical normalization ranges (invertible)
LOG_WEIGHT_ABS_MAX: float = 3.0
CAP_FONT_PT_MIN: float = 4.6
CAP_FONT_PT_MAX: float = 8.6
LH_MIN: float = 1.05
LH_MAX: float = 1.55
PAD_X_MIN: float = 1.0
PAD_X_MAX: float = 7.0
PAD_Y_MIN: float = 0.5
PAD_Y_MAX: float = 5.5
OUTER_BORDER_MIN: float = 0.0
OUTER_BORDER_MAX: float = 2.0
HEADER_SCALE_MIN: float = 1.10
HEADER_SCALE_MAX: float = 1.85


def _clamp01(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError(f"Non-finite continuous value: {v!r}")
    return max(0.0, min(1.0, float(v)))


def normalize_log_weight(z: float) -> float:
    """Map centered sibling log-weight `z in [-3, 3]` to `[0, 1]`."""
    return _clamp01((float(z) + LOG_WEIGHT_ABS_MAX) / (2.0 * LOG_WEIGHT_ABS_MAX))


def denormalize_log_weight(z_norm: float) -> float:
    """Invert `normalize_log_weight` back to centered log-weight `z in [-3, 3]`."""
    return -LOG_WEIGHT_ABS_MAX + _clamp01(z_norm) * (2.0 * LOG_WEIGHT_ABS_MAX)


def ratios_to_centered_log_weights(ratios: list[float], *, min_ratio: float = 0.02) -> list[float]:
    """Convert positive sibling fractions (`sum == 1`) into unique zero-mean log-weights."""
    if not ratios:
        return []
    clipped = [max(min_ratio, float(r)) for r in ratios]
    tot = sum(clipped)
    logs = [math.log(r / tot) for r in clipped]
    mean_l = sum(logs) / len(logs)
    return [max(-LOG_WEIGHT_ABS_MAX, min(LOG_WEIGHT_ABS_MAX, lv - mean_l)) for lv in logs]


def log_weights_to_ratios(log_weights: list[float], *, min_ratio: float = 0.02) -> list[float]:
    """Softmax sibling log-weights cleanly into positive fractions summing to `1.0`."""
    if not log_weights:
        return []
    m = max(log_weights)
    exps = [math.exp(z - m) for z in log_weights]
    tot = sum(exps) or 1.0
    raw = [e / tot for e in exps]
    if min_ratio > 0.0 and len(raw) * min_ratio < 0.95:
        floored = [max(min_ratio, r) for r in raw]
        ft = sum(floored)
        return [r / ft for r in floored]
    return raw


def normalize_cap_font_pt(pt: float) -> float:
    return _clamp01((float(pt) - CAP_FONT_PT_MIN) / (CAP_FONT_PT_MAX - CAP_FONT_PT_MIN))


def denormalize_cap_font_pt(pt_norm: float) -> float:
    return CAP_FONT_PT_MIN + _clamp01(pt_norm) * (CAP_FONT_PT_MAX - CAP_FONT_PT_MIN)


def normalize_lh(lh: float) -> float:
    return _clamp01((float(lh) - LH_MIN) / (LH_MAX - LH_MIN))


def denormalize_lh(lh_norm: float) -> float:
    return LH_MIN + _clamp01(lh_norm) * (LH_MAX - LH_MIN)


def normalize_pad_x(px: float) -> float:
    return _clamp01((float(px) - PAD_X_MIN) / (PAD_X_MAX - PAD_X_MIN))


def denormalize_pad_x(px_norm: float) -> float:
    return PAD_X_MIN + _clamp01(px_norm) * (PAD_X_MAX - PAD_X_MIN)


def normalize_pad_y(py: float) -> float:
    return _clamp01((float(py) - PAD_Y_MIN) / (PAD_Y_MAX - PAD_Y_MIN))


def denormalize_pad_y(py_norm: float) -> float:
    return PAD_Y_MIN + _clamp01(py_norm) * (PAD_Y_MAX - PAD_Y_MIN)


@dataclass(frozen=True, slots=True)
class GuillotineGlobalFrame:
    """Page-level continuous global frame (`8-D` in `[0, 1]`)."""

    aspect_norm: float
    frame_x1: float
    frame_y1: float
    frame_x2: float
    frame_y2: float
    outer_border_w_norm: float
    header_scale_norm: float
    base_pad_norm: float

    def __post_init__(self) -> None:
        for val in self.to_tuple():
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"GuillotineGlobalFrame value out of [0,1]: {val!r}")
        if self.frame_x2 <= self.frame_x1 or self.frame_y2 <= self.frame_y1:
            raise ValueError(
                f"Degenerate Guillotine frame: [{self.frame_x1}, {self.frame_y1}, "
                f"{self.frame_x2}, {self.frame_y2}]"
            )

    def to_tuple(self) -> tuple[float, ...]:
        return (
            self.aspect_norm,
            self.frame_x1,
            self.frame_y1,
            self.frame_x2,
            self.frame_y2,
            self.outer_border_w_norm,
            self.header_scale_norm,
            self.base_pad_norm,
        )

    def to_vector(self) -> np.ndarray:
        return np.asarray(self.to_tuple(), dtype=np.float32)

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> GuillotineGlobalFrame:
        v = [float(x) for x in vec]
        fx1 = max(0.015, min(0.10, _clamp01(v[1])))
        fy1 = max(0.015, min(0.10, _clamp01(v[2])))
        fx2 = min(0.985, max(fx1 + 0.65, _clamp01(v[3])))
        fy2 = min(0.985, max(fy1 + 0.65, _clamp01(v[4])))
        return cls(
            aspect_norm=_clamp01(v[0]),
            frame_x1=fx1,
            frame_y1=fy1,
            frame_x2=fx2,
            frame_y2=fy2,
            outer_border_w_norm=_clamp01(v[5]),
            header_scale_norm=_clamp01(v[6]),
            base_pad_norm=_clamp01(v[7]),
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "aspect_norm": round(self.aspect_norm, 5),
            "frame_x1": round(self.frame_x1, 5),
            "frame_y1": round(self.frame_y1, 5),
            "frame_x2": round(self.frame_x2, 5),
            "frame_y2": round(self.frame_y2, 5),
            "outer_border_w_norm": round(self.outer_border_w_norm, 5),
            "header_scale_norm": round(self.header_scale_norm, 5),
            "base_pad_norm": round(self.base_pad_norm, 5),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GuillotineGlobalFrame:
        return cls(**{k: float(raw[k]) for k in cls.__slots__})

    def aspect_ratio(self) -> float:
        return denormalize_aspect(self.aspect_norm)


@dataclass(frozen=True, slots=True)
class GuillotineFlatNode:
    """One node (internal `vstack`/`hstack` or `leaf`) in topological pre-order (`parent_idx < idx`)."""

    node_kind: str  # "vstack" | "hstack" | "leaf"
    parent_idx: int  # -1 for root (index 0)
    depth: int  # 0..MAX_TREE_DEPTH-1
    sibling_pos: int  # 0..MAX_SIBLING_POS-1
    zone_type: str
    leaf_role: str  # "none" for internal splits
    border_style: str  # "full_box" | "top_bottom" | "left_rule" | "open"
    demand: tuple[float, float, float, float, float, float]
    # Continuous flowed state (`8-D` in [0, 1])
    log_weight_norm: float  # sibling split logit (0.5 for root)
    body_font_pt_norm: float
    caption_font_pt_norm: float
    line_height_norm: float
    pad_x_norm: float
    pad_y_norm: float
    align_center: float
    align_right: float
    # Auxiliary physical metadata for text-fit loss & audit (not flowed)
    total_chars: int = 0
    total_advance_em: float = 0.0
    kv_inline: bool = False
    fact_group_refs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.node_kind not in NODE_KIND_INDEX:
            raise ValueError(f"Unknown node_kind: {self.node_kind!r}")
        if self.zone_type not in ZONE_TYPE_INDEX:
            raise ValueError(f"Unknown zone_type: {self.zone_type!r}")
        if self.leaf_role not in LEAF_ROLE_INDEX:
            raise ValueError(f"Unknown leaf_role: {self.leaf_role!r}")
        if self.border_style not in BORDER_STYLE_INDEX:
            raise ValueError(f"Unknown border_style: {self.border_style!r}")
        if len(self.demand) != DEMAND_DIM:
            raise ValueError(f"demand len must be {DEMAND_DIM}, got {len(self.demand)}")
        if not (0 <= self.depth < MAX_TREE_DEPTH):
            raise ValueError(f"depth out of range: {self.depth}")
        if not (0 <= self.sibling_pos < MAX_SIBLING_POS):
            raise ValueError(f"sibling_pos out of range: {self.sibling_pos}")
        for val in self.to_cont_tuple():
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"GuillotineFlatNode cont value out of [0,1]: {val!r}")

    def to_cont_tuple(self) -> tuple[float, ...]:
        return (
            self.log_weight_norm,
            self.body_font_pt_norm,
            self.caption_font_pt_norm,
            self.line_height_norm,
            self.pad_x_norm,
            self.pad_y_norm,
            self.align_center,
            self.align_right,
        )

    def to_cont_vector(self) -> np.ndarray:
        return np.asarray(self.to_cont_tuple(), dtype=np.float32)

    def body_font_pt(self) -> float:
        return denormalize_font_pt(self.body_font_pt_norm)

    def caption_font_pt(self) -> float:
        return denormalize_cap_font_pt(self.caption_font_pt_norm)

    def line_height(self) -> float:
        return denormalize_lh(self.line_height_norm)

    def pad_x_px(self) -> float:
        return denormalize_pad_x(self.pad_x_norm)

    def pad_y_px(self) -> float:
        return denormalize_pad_y(self.pad_y_norm)

    def text_align(self) -> str:
        if self.align_right >= 0.55 and self.align_right >= self.align_center:
            return "right"
        if self.align_center >= 0.55:
            return "center"
        return "left"

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_kind": self.node_kind,
            "parent_idx": int(self.parent_idx),
            "depth": int(self.depth),
            "sibling_pos": int(self.sibling_pos),
            "zone_type": self.zone_type,
            "leaf_role": self.leaf_role,
            "border_style": self.border_style,
            "demand": [round(float(x), 5) for x in self.demand],
            "log_weight_norm": round(self.log_weight_norm, 5),
            "body_font_pt_norm": round(self.body_font_pt_norm, 5),
            "caption_font_pt_norm": round(self.caption_font_pt_norm, 5),
            "line_height_norm": round(self.line_height_norm, 5),
            "pad_x_norm": round(self.pad_x_norm, 5),
            "pad_y_norm": round(self.pad_y_norm, 5),
            "align_center": round(self.align_center, 5),
            "align_right": round(self.align_right, 5),
            "total_chars": int(self.total_chars),
            "total_advance_em": round(float(self.total_advance_em), 3),
            "kv_inline": bool(self.kv_inline),
            "fact_group_refs": list(self.fact_group_refs),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GuillotineFlatNode:
        return cls(
            node_kind=str(raw["node_kind"]),
            parent_idx=int(raw["parent_idx"]),
            depth=int(raw["depth"]),
            sibling_pos=int(raw["sibling_pos"]),
            zone_type=str(raw["zone_type"]),
            leaf_role=str(raw["leaf_role"]),
            border_style=str(raw["border_style"]),
            demand=tuple(float(x) for x in raw["demand"]),  # type: ignore[arg-type]
            log_weight_norm=float(raw["log_weight_norm"]),
            body_font_pt_norm=float(raw["body_font_pt_norm"]),
            caption_font_pt_norm=float(raw["caption_font_pt_norm"]),
            line_height_norm=float(raw["line_height_norm"]),
            pad_x_norm=float(raw["pad_x_norm"]),
            pad_y_norm=float(raw["pad_y_norm"]),
            align_center=float(raw["align_center"]),
            align_right=float(raw["align_right"]),
            total_chars=int(raw.get("total_chars", 0)),
            total_advance_em=float(raw.get("total_advance_em", 0.0)),
            kv_inline=bool(raw.get("kv_inline", False)),
            fact_group_refs=tuple(str(x) for x in (raw.get("fact_group_refs") or ())),
        )


def resolve_flat_tree_boxes(
    global_frame: GuillotineGlobalFrame,
    nodes: tuple[GuillotineFlatNode, ...] | list[GuillotineFlatNode],
    *,
    min_ratio: float = 0.02,
) -> list[tuple[float, float, float, float]]:
    """Deterministically resolve exact `[x1, y1, x2, y2]` for EVERY node in topological pre-order.

    Invariants guaranteed mathematically:
      - Every child lies strictly inside its parent.
      - Pairwise leaf overlap is identically `0.0`.
      - Sum of leaf areas equals `(frame_x2 - frame_x1) * (frame_y2 - frame_y1)`.
      - Adjacent siblings share identical floating-point wall coordinates.
    """
    n = len(nodes)
    if n == 0:
        return []
    if nodes[0].parent_idx != -1:
        raise ValueError("Node 0 must be root with parent_idx == -1")

    boxes: list[tuple[float, float, float, float]] = [(0.0, 0.0, 1.0, 1.0)] * n
    boxes[0] = (
        global_frame.frame_x1,
        global_frame.frame_y1,
        global_frame.frame_x2,
        global_frame.frame_y2,
    )

    children_by_parent: dict[int, list[int]] = {}
    for idx in range(1, n):
        p_idx = nodes[idx].parent_idx
        if not (0 <= p_idx < idx):
            raise ValueError(f"Tree violates topological pre-order at idx={idx}, parent={p_idx}")
        children_by_parent.setdefault(p_idx, []).append(idx)

    for p_idx in range(n):
        ch_idxs = children_by_parent.get(p_idx)
        if not ch_idxs:
            continue
        ch_idxs.sort(key=lambda ci: nodes[ci].sibling_pos)
        px1, py1, px2, py2 = boxes[p_idx]
        z_vals = [denormalize_log_weight(nodes[ci].log_weight_norm) for ci in ch_idxs]
        ratios = log_weights_to_ratios(z_vals, min_ratio=min_ratio)
        kind = nodes[p_idx].node_kind
        if kind == "vstack":
            cur = py1
            span = py2 - py1
            for k, (ci, frac) in enumerate(zip(ch_idxs, ratios, strict=True)):
                nxt = py2 if k == len(ch_idxs) - 1 else cur + frac * span
                boxes[ci] = (px1, cur, px2, nxt)
                cur = nxt
        elif kind == "hstack":
            cur = px1
            span = px2 - px1
            for k, (ci, frac) in enumerate(zip(ch_idxs, ratios, strict=True)):
                nxt = px2 if k == len(ch_idxs) - 1 else cur + frac * span
                boxes[ci] = (cur, py1, nxt, py2)
                cur = nxt
        else:
            raise ValueError(f"Leaf node {p_idx} unexpectedly has children {ch_idxs}")
    return boxes


def verify_guillotine_partition_invariants(
    global_frame: GuillotineGlobalFrame,
    nodes: tuple[GuillotineFlatNode, ...] | list[GuillotineFlatNode],
) -> dict[str, float]:
    """Assert strict zero-overlap & full-frame-coverage invariants; return exact diagnostics."""
    boxes = resolve_flat_tree_boxes(global_frame, nodes)
    leaf_boxes = [boxes[i] for i, nd in enumerate(nodes) if nd.node_kind == "leaf"]
    max_ov = 0.0
    for i in range(len(leaf_boxes)):
        ax1, ay1, ax2, ay2 = leaf_boxes[i]
        for j in range(i + 1, len(leaf_boxes)):
            bx1, by1, bx2, by2 = leaf_boxes[j]
            ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
            iy = max(0.0, min(ay2, by2) - max(ay1, by1))
            if ix * iy > max_ov:
                max_ov = ix * iy
    frame_area = (global_frame.frame_x2 - global_frame.frame_x1) * (
        global_frame.frame_y2 - global_frame.frame_y1
    )
    leaf_area = sum(max(0.0, (b[2] - b[0]) * (b[3] - b[1])) for b in leaf_boxes)
    area_ratio = leaf_area / max(frame_area, 1e-8)
    if max_ov > 1e-9:
        raise AssertionError(f"Guillotine partition violated zero-overlap: max_ov={max_ov}")
    if abs(area_ratio - 1.0) > 1e-5:
        raise AssertionError(f"Guillotine partition violated exact coverage: ratio={area_ratio}")
    return {
        "max_overlap": max_ov,
        "area_ratio": area_ratio,
        "n_nodes": float(len(nodes)),
        "n_leaves": float(len(leaf_boxes)),
    }


@dataclass(frozen=True, slots=True)
class GuillotinePageRecord:
    """Complete Flow v6.1 structural supervision for one B/L page (Page 0 or Continuation)."""

    page_index: int
    total_pages: int
    page_archetype: str  # "cover_p0" | "rider_table" | "rider_inline" | "legal_terms" | "mixed_continuation"
    page_functions: tuple[str, ...]
    global_frame: GuillotineGlobalFrame
    nodes: tuple[GuillotineFlatNode, ...]
    has_pdf_rules: bool = False
    n_regions_total: int = 0
    upper_topology: str = "quadrant_split"
    cargo_table_has_h_rules: bool = True
    cargo_table_has_v_rules: bool = True

    def __post_init__(self) -> None:
        if not (1 <= len(self.nodes) <= MAX_GUILLOTINE_NODES):
            raise ValueError(
                f"GuillotinePageRecord requires 1..{MAX_GUILLOTINE_NODES} nodes, got {len(self.nodes)}"
            )

    def page_function_vector(self) -> np.ndarray:
        vec = np.zeros(len(PAGE_FUNCTION_NAMES), dtype=np.float32)
        fn_set = set(self.page_functions)
        for i, name in enumerate(PAGE_FUNCTION_NAMES):
            if name in fn_set:
                vec[i] = 1.0
        return vec

    def to_dict(self) -> dict[str, Any]:
        return {
            "page_index": int(self.page_index),
            "total_pages": int(self.total_pages),
            "page_archetype": self.page_archetype,
            "page_functions": list(self.page_functions),
            "global_frame": self.global_frame.to_dict(),
            "nodes": [nd.to_dict() for nd in self.nodes],
            "has_pdf_rules": bool(self.has_pdf_rules),
            "n_regions_total": int(self.n_regions_total),
            "upper_topology": self.upper_topology,
            "cargo_table_has_h_rules": bool(self.cargo_table_has_h_rules),
            "cargo_table_has_v_rules": bool(self.cargo_table_has_v_rules),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GuillotinePageRecord:
        return cls(
            page_index=int(raw["page_index"]),
            total_pages=int(raw["total_pages"]),
            page_archetype=str(raw["page_archetype"]),
            page_functions=tuple(str(x) for x in raw["page_functions"]),
            global_frame=GuillotineGlobalFrame.from_dict(raw["global_frame"]),
            nodes=tuple(GuillotineFlatNode.from_dict(n) for n in raw["nodes"]),
            has_pdf_rules=bool(raw.get("has_pdf_rules", False)),
            n_regions_total=int(raw.get("n_regions_total", 0)),
            upper_topology=str(raw.get("upper_topology", "quadrant_split")),
            cargo_table_has_h_rules=bool(raw.get("cargo_table_has_h_rules", True)),
            cargo_table_has_v_rules=bool(raw.get("cargo_table_has_v_rules", True)),
        )


@dataclass(frozen=True, slots=True)
class GuillotineDocumentRecord:
    """Multi-page leak-free, corridor-free Guillotine Partition record for one real B/L."""

    schema_version: int
    pdf_id: str
    source_document_id: str
    family_group_id: str
    split: str  # "train" | "val"
    style: StyleContext
    pages: tuple[GuillotinePageRecord, ...]
    demand_summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "pdf_id": self.pdf_id,
            "source_document_id": self.source_document_id,
            "family_group_id": self.family_group_id,
            "split": self.split,
            "style": self.style.to_dict(),
            "pages": [p.to_dict() for p in self.pages],
            "demand_summary": self.demand_summary,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> GuillotineDocumentRecord:
        return cls(
            schema_version=int(raw["schema_version"]),
            pdf_id=str(raw["pdf_id"]),
            source_document_id=str(raw["source_document_id"]),
            family_group_id=str(raw["family_group_id"]),
            split=str(raw["split"]),
            style=StyleContext.from_dict(raw["style"]),
            pages=tuple(GuillotinePageRecord.from_dict(p) for p in raw["pages"]),
            demand_summary=dict(raw.get("demand_summary") or {}),
        )


__all__ = [
    "BORDER_STYLES",
    "BORDER_STYLE_INDEX",
    "CAP_FONT_PT_MAX",
    "CAP_FONT_PT_MIN",
    "FONT_PT_MAX",
    "FONT_PT_MIN",
    "GUILLOTINE_GLOBAL_DIM",
    "GUILLOTINE_NODE_CONT_DIM",
    "HEADER_SCALE_MAX",
    "HEADER_SCALE_MIN",
    "LEAF_ROLES",
    "LEAF_ROLE_INDEX",
    "LH_MAX",
    "LH_MIN",
    "LOG_WEIGHT_ABS_MAX",
    "MAX_GUILLOTINE_NODES",
    "MAX_SIBLING_POS",
    "MAX_TREE_DEPTH",
    "NODE_KINDS",
    "NODE_KIND_INDEX",
    "OUTER_BORDER_MAX",
    "OUTER_BORDER_MIN",
    "PAD_X_MAX",
    "PAD_X_MIN",
    "PAD_Y_MAX",
    "PAD_Y_MIN",
    "ZONE_TYPES",
    "ZONE_TYPE_INDEX",
    "GuillotineDocumentRecord",
    "GuillotineFlatNode",
    "GuillotineGlobalFrame",
    "GuillotinePageRecord",
    "denormalize_aspect",
    "denormalize_cap_font_pt",
    "denormalize_font_pt",
    "denormalize_lh",
    "denormalize_log_weight",
    "denormalize_pad_x",
    "denormalize_pad_y",
    "log_weights_to_ratios",
    "normalize_aspect",
    "normalize_cap_font_pt",
    "normalize_font_pt",
    "normalize_lh",
    "normalize_log_weight",
    "normalize_pad_x",
    "normalize_pad_y",
    "ratios_to_centered_log_weights",
    "resolve_flat_tree_boxes",
    "verify_guillotine_partition_invariants",
]
