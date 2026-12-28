"""Typed schema, provenance contracts, and renderer plans for Flow V8 (Guillotine-R38).

Reuses the exact closed R38 V2 vocabularies from `flow_v7.schema` without mutation so
`ml-release-12823-v2` and `flow_v7` remain frozen historical baselines while Flow V8 adds
exact physical-address provenance, recursive Guillotine trees, explicit overlays, heading gap
intervals, coherent carrier identities, and unified table column plans.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from document_ocr.synthesis.flow_v7.schema import (
    ASPECT_MAX,
    ASPECT_MIN,
    CAPTION_H_SCALE,
    CAPTION_PLACEMENTS,
    CHROME_TO_ID,
    CORE_COVER_ROLES,
    DEFAULT_V2_DIR,
    DEFAULT_V2_SUMMARY_SHA256,
    FORM_STYLE_TO_ID,
    FORM_STYLES,
    KIND_FAMILIES,
    KIND_FAMILY_TO_ID,
    KIND_TO_ID,
    LINE_BUCKET_TO_ID,
    MONETARY_GRID,
    MULTI_INSTANCE_ROLES,
    NUM_FORM_STYLE_TOKENS,
    NUM_FREIGHT_CTRL_TOKENS,
    NUM_KIND_TOKENS,
    NUM_PAGE_ROLE_TOKENS,
    NUM_ROLE_FAMILY_TOKENS,
    NUM_ROLE_TOKENS,
    ORIENTATION_TO_ID,
    ORIENTATIONS,
    PAGE_ROLE_TO_ID,
    PAGE_ROLES,
    PLACEMENT_TO_ID,
    PROTOCOL_V2,
    REGION_KINDS,
    ROLE_FAMILIES,
    ROLE_FAMILY_TO_ID,
    ROLE_TO_FAMILY,
    ROLE_TO_ID,
    SEMANTIC_ROLES,
    STATIC_CHROME_KINDS,
    STATIC_LINE_BUCKETS,
    TABLE_SLOTS,
    TABLES,
    decode_aspect_ratio,
    encode_aspect_ratio,
    encode_caption_h,
)
from document_ocr.synthesis.vector_pdf.schema import PdfFontFamily, TextAlign

FLOW_V8_CONTROL_PROTOCOL: str = "flow_v8_guillotine_r38_v1"
FLOW_V8_PROTOCOL: str = "flow_v8_guillotine_r38_v2"

# Strictly genuine non-partition overlay roles. Structural roles such as `cargo_header`,
# `vessel_voyage`, `signature`, or `container_schedule_band` must NEVER be silently peeled.
OVERLAY_ELIGIBLE_ROLES: frozenset[str] = frozenset({"margin_sidebar", "sob_stamp"})

# Core roles used for Directed Contact F1 stratification across all audits.
CORE_CONTACT_ROLES: frozenset[str] = frozenset(
    {
        "shipper",
        "consignee",
        "notify",
        "bl_number",
        "vessel_voyage",
        "vessel_only",
        "voyage_only",
        "port_loading",
        "port_discharge",
        "place_receipt",
        "place_delivery",
        "cargo_header",
        "cargo_canvas",
    }
)

# Roles whose values are atomic identifiers that must NEVER be silently sliced mid-token.
ATOMIC_IDENTIFIER_ROLES: frozenset[str] = frozenset(
    {
        "bl_number",
        "booking_ref",
        "export_refs",
        "consignee_ref",
        "service_contract",
        "scac_code",
        "num_originals",
        "date_of_issue",
        "declared_value",
        "page_number",
        "voyage_only",
    }
)

GeomTier = Literal["strict", "soft"]
SplitName = Literal["train", "val"]
SplitOrigin = Literal["v7_train_group", "v7_val_group", "new_group_train", "new_group_val"]
OverlaySide = Literal["left", "right", "top", "bottom", "floating"]
NodeKind = Literal["V", "H", "leaf", "spacer"]
RoleProvenanceTier = Literal["v2_granted", "reader_agreed", "conflicted", "unverified"]
CargoColumnFunction = Literal[
    "marks_and_container",
    "container_id",
    "seal_number",
    "equipment_type",
    "tare_weight",
    "hm_flag",
    "packages",
    "description",
    "gross_weight",
    "measurement",
    "weight_and_measurement",
    "marks_packages_description",
]
FreightColumnFunction = Literal[
    "charge_code",
    "charge_description",
    "rated_quantity",
    "basis_or_rate",
    "basis",
    "rate",
    "currency",
    "amount",
    "prepaid",
    "collect",
]

BoxTuple = tuple[float, float, float, float]


@dataclass(frozen=True, slots=True)
class RegionEvidence:
    """Single physical region retaining exact own-page V2 grants, second-reader status, and box."""

    region_id: str
    box: BoxTuple
    proposal_box: BoxTuple
    semantic_role: str | None
    proposal_role: str | None
    role_family: str | None
    region_kind: str | None
    proposal_kind: str | None
    kind_family: str | None
    caption_placement: str | None
    static_chrome_kind: str | None
    n_static_lines_bucket: str | None
    orientation: str
    caption_h_norm: float | None
    print_present: bool | None
    # Borders in canonical (left, top, right, bottom) order; None = unknown/masked.
    borders: tuple[bool | None, bool | None, bool | None, bool | None]
    proposal_borders: tuple[bool, bool, bool, bool]
    # Explicit own-page V2 provenance masks (never inferred from another page!)
    v2_box_mask: tuple[bool, bool, bool, bool]
    v2_allocated_mask: tuple[bool, bool, bool, bool]
    v2_border_mask: tuple[bool, bool, bool, bool]
    v2_role_granted: bool
    v2_kind_granted: bool
    v2_chrome_granted: bool
    v2_placement_granted: bool
    v2_caption_h_granted: bool
    v2_line_bucket_granted: bool
    v2_orientation_granted: bool
    v2_print_present_granted: bool
    # Independent second-reader (`cell_reviews.jsonl` & `attribute_reviews.jsonl`) provenance
    reader_pair_role_agreed: bool
    reader_pair_kind_agreed: bool
    reader_explicit_role_conflict: bool
    reader_explicit_kind_conflict: bool
    reader_adverse_instance: bool
    attr_adverse_basis: bool
    caption_anchor: Literal["left", "center"] | None = None
    caption_anchor_source: str = "unobserved"

    @property
    def role_provenance_tier(self) -> RoleProvenanceTier:
        if self.v2_role_granted and self.semantic_role is not None:
            return "v2_granted"
        if self.reader_explicit_role_conflict or self.reader_adverse_instance:
            return "conflicted"
        if self.reader_pair_role_agreed and self.proposal_role is not None:
            return "reader_agreed"
        return "unverified"

    @property
    def structural_role(self) -> str:
        """Role label for structural conditioning; conflicted or missing roles stay explicit."""
        if self.v2_role_granted and self.semantic_role is not None:
            return self.semantic_role
        if self.reader_explicit_role_conflict or self.reader_adverse_instance:
            return "[OCCUPIED_UNKNOWN]"
        if self.proposal_role is not None:
            return self.proposal_role
        return "[OCCUPIED_UNKNOWN]"

    @property
    def v2_box_complete(self) -> bool:
        return all(self.v2_box_mask)

    @property
    def v2_box_or_allocated_complete(self) -> bool:
        return all(a or b for a, b in zip(self.v2_box_mask, self.v2_allocated_mask, strict=True))

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "box": [round(v, 6) for v in self.box],
            "proposal_box": [round(v, 6) for v in self.proposal_box],
            "semantic_role": self.semantic_role,
            "proposal_role": self.proposal_role,
            "role_family": self.role_family,
            "region_kind": self.region_kind,
            "proposal_kind": self.proposal_kind,
            "kind_family": self.kind_family,
            "caption_placement": self.caption_placement,
            "caption_anchor": self.caption_anchor,
            "caption_anchor_source": self.caption_anchor_source,
            "static_chrome_kind": self.static_chrome_kind,
            "n_static_lines_bucket": self.n_static_lines_bucket,
            "orientation": self.orientation,
            "caption_h_norm": (
                None if self.caption_h_norm is None else round(self.caption_h_norm, 6)
            ),
            "print_present": self.print_present,
            "borders": list(self.borders),
            "proposal_borders": list(self.proposal_borders),
            "v2_box_mask": list(self.v2_box_mask),
            "v2_allocated_mask": list(self.v2_allocated_mask),
            "v2_border_mask": list(self.v2_border_mask),
            "v2_role_granted": self.v2_role_granted,
            "v2_kind_granted": self.v2_kind_granted,
            "v2_chrome_granted": self.v2_chrome_granted,
            "v2_placement_granted": self.v2_placement_granted,
            "v2_caption_h_granted": self.v2_caption_h_granted,
            "v2_line_bucket_granted": self.v2_line_bucket_granted,
            "v2_orientation_granted": self.v2_orientation_granted,
            "v2_print_present_granted": self.v2_print_present_granted,
            "reader_pair_role_agreed": self.reader_pair_role_agreed,
            "reader_pair_kind_agreed": self.reader_pair_kind_agreed,
            "reader_explicit_role_conflict": self.reader_explicit_role_conflict,
            "reader_explicit_kind_conflict": self.reader_explicit_kind_conflict,
            "reader_adverse_instance": self.reader_adverse_instance,
            "attr_adverse_basis": self.attr_adverse_basis,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RegionEvidence:
        return cls(
            region_id=str(data["region_id"]),
            box=tuple(float(v) for v in data["box"]),  # type: ignore[arg-type]
            proposal_box=tuple(float(v) for v in data["proposal_box"]),  # type: ignore[arg-type]
            semantic_role=data["semantic_role"],
            proposal_role=data["proposal_role"],
            role_family=data["role_family"],
            region_kind=data["region_kind"],
            proposal_kind=data["proposal_kind"],
            kind_family=data["kind_family"],
            caption_placement=data["caption_placement"],
            caption_anchor=data["caption_anchor"],
            caption_anchor_source=data["caption_anchor_source"],
            static_chrome_kind=data["static_chrome_kind"],
            n_static_lines_bucket=data["n_static_lines_bucket"],
            orientation=str(data["orientation"]),
            caption_h_norm=(
                None if data["caption_h_norm"] is None else float(data["caption_h_norm"])
            ),
            print_present=data["print_present"],
            borders=tuple(data["borders"]),  # type: ignore[arg-type]
            proposal_borders=tuple(bool(v) for v in data["proposal_borders"]),  # type: ignore[arg-type]
            v2_box_mask=tuple(bool(v) for v in data["v2_box_mask"]),  # type: ignore[arg-type]
            v2_allocated_mask=tuple(bool(v) for v in data["v2_allocated_mask"]),  # type: ignore[arg-type]
            v2_border_mask=tuple(bool(v) for v in data["v2_border_mask"]),  # type: ignore[arg-type]
            v2_role_granted=bool(data["v2_role_granted"]),
            v2_kind_granted=bool(data["v2_kind_granted"]),
            v2_chrome_granted=bool(data["v2_chrome_granted"]),
            v2_placement_granted=bool(data["v2_placement_granted"]),
            v2_caption_h_granted=bool(data["v2_caption_h_granted"]),
            v2_line_bucket_granted=bool(data["v2_line_bucket_granted"]),
            v2_orientation_granted=bool(data["v2_orientation_granted"]),
            v2_print_present_granted=bool(data["v2_print_present_granted"]),
            reader_pair_role_agreed=bool(data["reader_pair_role_agreed"]),
            reader_pair_kind_agreed=bool(data["reader_pair_kind_agreed"]),
            reader_explicit_role_conflict=bool(data["reader_explicit_role_conflict"]),
            reader_explicit_kind_conflict=bool(data["reader_explicit_kind_conflict"]),
            reader_adverse_instance=bool(data["reader_adverse_instance"]),
            attr_adverse_basis=bool(data["attr_adverse_basis"]),
        )


@dataclass(frozen=True, slots=True)
class OverlayItem:
    """Explicit non-partition page overlay (e.g., rotated margin sidebar or floating SOB stamp)."""

    region_id: str
    role: str
    box: BoxTuple
    orientation: str
    side: OverlaySide
    evidence: RegionEvidence

    def to_dict(self) -> dict[str, Any]:
        return {
            "region_id": self.region_id,
            "role": self.role,
            "box": [round(v, 6) for v in self.box],
            "orientation": self.orientation,
            "side": self.side,
            "evidence": self.evidence.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OverlayItem:
        return cls(
            region_id=str(data["region_id"]),
            role=str(data["role"]),
            box=tuple(float(v) for v in data["box"]),  # type: ignore[arg-type]
            orientation=str(data["orientation"]),
            side=data["side"],
            evidence=RegionEvidence.from_dict(data["evidence"]),
        )


@dataclass(frozen=True, slots=True)
class TableGapInterval:
    """Verified divider-free horizontal gap between consecutive printed column header stacks."""

    k: int  # 1-based interior boundary index between columns k-1 and k
    x_lo_norm: float
    x_hi_norm: float
    owner_rel_lo: float | None
    owner_rel_hi: float | None
    attr_agreed: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "x_lo_norm": round(self.x_lo_norm, 6),
            "x_hi_norm": round(self.x_hi_norm, 6),
            "owner_rel_lo": None if self.owner_rel_lo is None else round(self.owner_rel_lo, 6),
            "owner_rel_hi": None if self.owner_rel_hi is None else round(self.owner_rel_hi, 6),
            "attr_agreed": self.attr_agreed,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableGapInterval:
        return cls(
            k=int(data["k"]),
            x_lo_norm=float(data["x_lo_norm"]),
            x_hi_norm=float(data["x_hi_norm"]),
            owner_rel_lo=(None if data["owner_rel_lo"] is None else float(data["owner_rel_lo"])),
            owner_rel_hi=(None if data["owner_rel_hi"] is None else float(data["owner_rel_hi"])),
            attr_agreed=bool(data["attr_agreed"]),
        )


@dataclass(frozen=True, slots=True)
class TableTrackEvidence:
    """Per-table column occupancy, exact/censored count, inset, interior cuts, and gap bounds."""

    name: Literal["cargo", "freight"]
    owner_header_id: str | None
    owner_body_id: str | None
    owner_x1: float | None
    owner_x2: float | None
    exact_count: int | None  # Known terminal count (0..7); None if censored or unobserved
    lower_bound_count: int | None  # Observed contiguous positive prefix m when suffix is unknown
    slot_used: tuple[bool | None, ...]
    slot_used_mask: tuple[bool, ...]
    x_starts: tuple[float | None, ...]
    x_start_mask: tuple[bool, ...]
    first_col_inset_rel: float | None
    first_col_inset_mask: bool
    interior_cuts_rel: tuple[float | None, ...]
    interior_cut_mask: tuple[bool, ...]
    header_dividers: tuple[bool | None, ...]
    header_divider_mask: tuple[bool, ...]
    body_dividers: tuple[bool | None, ...]
    body_divider_mask: tuple[bool, ...]
    gap_intervals: tuple[TableGapInterval, ...]
    proposal_x_starts: tuple[float | None, ...]
    proposal_col_count: int
    attr_groups_agreed: bool
    corroborated_count: int | None = None
    semantic_order: tuple[str, ...] | None = None

    @property
    def supported_count(self) -> int | None:
        """Terminal V2 and separately confirmed heading counts, including explicit zero."""
        return self.exact_count if self.exact_count is not None else self.corroborated_count

    def __post_init__(self) -> None:
        if self.proposal_col_count != len(self.proposal_x_starts):
            raise ValueError("Proposed column count does not match the indexed slots")
        if self.exact_count is not None and self.lower_bound_count is not None:
            raise ValueError("A V2 count cannot be both terminal and right-censored")
        k = self.corroborated_count
        if k is not None and (
            not self.attr_groups_agreed
            or not self.owner_header_id
            or not 2 <= k <= TABLE_SLOTS
            or k != self.proposal_col_count
            or (self.exact_count is not None and k != self.exact_count)
            or (self.lower_bound_count is not None and k < self.lower_bound_count)
        ):
            raise ValueError("Corroborated heading count conflicts with its owner or slots")
        if self.semantic_order is not None and len(self.semantic_order) != k:
            raise ValueError("Semantic order requires a corroborated count of matching length")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "owner_header_id": self.owner_header_id,
            "owner_body_id": self.owner_body_id,
            "owner_x1": None if self.owner_x1 is None else round(self.owner_x1, 6),
            "owner_x2": None if self.owner_x2 is None else round(self.owner_x2, 6),
            "exact_count": self.exact_count,
            "lower_bound_count": self.lower_bound_count,
            "slot_used": list(self.slot_used),
            "slot_used_mask": list(self.slot_used_mask),
            "x_starts": [None if v is None else round(v, 6) for v in self.x_starts],
            "x_start_mask": list(self.x_start_mask),
            "first_col_inset_rel": (
                None if self.first_col_inset_rel is None else round(self.first_col_inset_rel, 6)
            ),
            "first_col_inset_mask": self.first_col_inset_mask,
            "interior_cuts_rel": [
                None if v is None else round(v, 6) for v in self.interior_cuts_rel
            ],
            "interior_cut_mask": list(self.interior_cut_mask),
            "header_dividers": list(self.header_dividers),
            "header_divider_mask": list(self.header_divider_mask),
            "body_dividers": list(self.body_dividers),
            "body_divider_mask": list(self.body_divider_mask),
            "gap_intervals": [g.to_dict() for g in self.gap_intervals],
            "proposal_x_starts": [
                None if v is None else round(v, 6) for v in self.proposal_x_starts
            ],
            "proposal_col_count": self.proposal_col_count,
            "attr_groups_agreed": self.attr_groups_agreed,
            "corroborated_count": self.corroborated_count,
            "semantic_order": (
                list(self.semantic_order) if self.semantic_order is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TableTrackEvidence:
        return cls(
            name=data["name"],
            owner_header_id=data["owner_header_id"],
            owner_body_id=data["owner_body_id"],
            owner_x1=None if data["owner_x1"] is None else float(data["owner_x1"]),
            owner_x2=None if data["owner_x2"] is None else float(data["owner_x2"]),
            exact_count=None if data["exact_count"] is None else int(data["exact_count"]),
            lower_bound_count=(
                None if data["lower_bound_count"] is None else int(data["lower_bound_count"])
            ),
            slot_used=tuple(data["slot_used"]),
            slot_used_mask=tuple(bool(v) for v in data["slot_used_mask"]),
            x_starts=tuple(None if v is None else float(v) for v in data["x_starts"]),
            x_start_mask=tuple(bool(v) for v in data["x_start_mask"]),
            first_col_inset_rel=(
                None if data["first_col_inset_rel"] is None else float(data["first_col_inset_rel"])
            ),
            first_col_inset_mask=bool(data["first_col_inset_mask"]),
            interior_cuts_rel=tuple(
                None if v is None else float(v) for v in data["interior_cuts_rel"]
            ),
            interior_cut_mask=tuple(bool(v) for v in data["interior_cut_mask"]),
            header_dividers=tuple(data["header_dividers"]),
            header_divider_mask=tuple(bool(v) for v in data["header_divider_mask"]),
            body_dividers=tuple(data["body_dividers"]),
            body_divider_mask=tuple(bool(v) for v in data["body_divider_mask"]),
            gap_intervals=tuple(TableGapInterval.from_dict(g) for g in data["gap_intervals"]),
            proposal_x_starts=tuple(
                None if v is None else float(v) for v in data["proposal_x_starts"]
            ),
            corroborated_count=data["corroborated_count"],
            semantic_order=(
                None if data["semantic_order"] is None else tuple(data["semantic_order"])
            ),
            proposal_col_count=int(data["proposal_col_count"]),
            attr_groups_agreed=bool(data["attr_groups_agreed"]),
        )


@dataclass(frozen=True, slots=True)
class GuillotineNode:
    """Immutable canonical recursive Guillotine partition node."""

    kind: NodeKind
    ratios: tuple[float, ...] = ()
    children: tuple[GuillotineNode, ...] = ()
    leaf_idx: int | None = None
    region_id: str | None = None
    role: str | None = None

    def __post_init__(self) -> None:
        if self.kind in ("V", "H"):
            if len(self.children) < 2 or len(self.ratios) != len(self.children):
                raise ValueError(
                    f"Split node {self.kind} requires >=2 children and matching ratios, "
                    f"got {len(self.children)} children and {len(self.ratios)} ratios"
                )
            if any(r <= 0.0 for r in self.ratios):
                raise ValueError(f"Split node {self.kind} has non-positive ratio: {self.ratios}")
        elif self.kind == "leaf":
            if self.leaf_idx is None:
                raise ValueError("Leaf node requires non-None leaf_idx")
            if self.children or self.ratios:
                raise ValueError("Leaf node cannot have children or ratios")
        elif self.kind == "spacer":
            if self.children or self.ratios:
                raise ValueError("Spacer node cannot have children or ratios")
        else:
            raise ValueError(f"Unknown GuillotineNode kind: {self.kind!r}")

    def to_dict(self) -> dict[str, Any]:
        if self.kind == "leaf":
            return {
                "kind": "leaf",
                "leaf_idx": self.leaf_idx,
                "region_id": self.region_id,
                "role": self.role,
            }
        if self.kind == "spacer":
            return {"kind": "spacer"}
        return {
            "kind": self.kind,
            "ratios": [round(float(r), 8) for r in self.ratios],
            "children": [child.to_dict() for child in self.children],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GuillotineNode:
        kind = data["kind"]
        if kind == "leaf":
            return cls(
                kind="leaf",
                leaf_idx=int(data["leaf_idx"]),
                region_id=data.get("region_id"),
                role=data.get("role"),
            )
        if kind == "spacer":
            return cls(kind="spacer")
        return cls(
            kind=kind,
            ratios=tuple(float(r) for r in data["ratios"]),
            children=tuple(cls.from_dict(c) for c in data["children"]),
        )


@dataclass(frozen=True, slots=True)
class CompiledPageRecord:
    """Exact-address compiled multi-page record with full V2 provenance and Guillotine tree."""

    page_key: str  # Stable anonymized SHA-256 prefix key for logs (never raw filename/OCR!)
    source_sha256: str
    source_page_index: int
    logical_index: int
    pdf_id: str
    proposal_sha256: str
    annotation_lane: str
    source_split: str
    staged_role: Literal["F", "R", "L"]
    isolation_group_id: str
    split_group_id: str
    assigned_split: SplitName
    split_origin: SplitOrigin
    aspect_ratio: float
    page_role_v2: str | None
    page_role_proposal: str | None
    form_style_v2: str | None
    form_style_proposal: str | None
    has_freight_table_v2: bool | None
    has_freight_table_proposal: bool | None
    frame: BoxTuple
    tree: GuillotineNode
    leaves: tuple[RegionEvidence, ...]
    overlays: tuple[OverlayItem, ...]
    cargo_table: TableTrackEvidence
    freight_table: TableTrackEvidence
    geom_tier: GeomTier
    max_coord_disp: float
    mean_leaf_iou: float
    has_v2_record: bool
    n_v2_border_sides: int
    visual_cluster_id: int = -1
    cluster_sampling_weight: float = 1.0
    protocol: str = FLOW_V8_PROTOCOL

    @property
    def effective_page_role(self) -> str:
        if self.page_role_v2 is not None:
            return self.page_role_v2
        if self.page_role_proposal is not None:
            return self.page_role_proposal
        return {"F": "cover_bl", "R": "continuation_rider", "L": "legal_terms"}[self.staged_role]

    def to_dict(self, *, include_source_identity: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "protocol": self.protocol,
            "page_key": self.page_key,
            "logical_index": self.logical_index,
            "annotation_lane": self.annotation_lane,
            "source_split": self.source_split,
            "staged_role": self.staged_role,
            "isolation_group_id": self.isolation_group_id,
            "split_group_id": self.split_group_id,
            "assigned_split": self.assigned_split,
            "split_origin": self.split_origin,
            "aspect_ratio": round(self.aspect_ratio, 6),
            "page_role_v2": self.page_role_v2,
            "page_role_proposal": self.page_role_proposal,
            "form_style_v2": self.form_style_v2,
            "form_style_proposal": self.form_style_proposal,
            "has_freight_table_v2": self.has_freight_table_v2,
            "has_freight_table_proposal": self.has_freight_table_proposal,
            "frame": [round(v, 8) for v in self.frame],
            "tree": self.tree.to_dict(),
            "leaves": [leaf.to_dict() for leaf in self.leaves],
            "overlays": [ov.to_dict() for ov in self.overlays],
            "cargo_table": self.cargo_table.to_dict(),
            "freight_table": self.freight_table.to_dict(),
            "geom_tier": self.geom_tier,
            "max_coord_disp": round(self.max_coord_disp, 6),
            "mean_leaf_iou": round(self.mean_leaf_iou, 6),
            "has_v2_record": self.has_v2_record,
            "n_v2_border_sides": self.n_v2_border_sides,
            "visual_cluster_id": self.visual_cluster_id,
            "cluster_sampling_weight": round(self.cluster_sampling_weight, 8),
        }
        if self.protocol == FLOW_V8_CONTROL_PROTOCOL:
            for item in payload["leaves"] + [ov["evidence"] for ov in payload["overlays"]]:
                del item["caption_anchor"], item["caption_anchor_source"]
            for name in ("cargo_table", "freight_table"):
                del payload[name]["corroborated_count"], payload[name]["semantic_order"]
        if include_source_identity:
            payload["source_sha256"] = self.source_sha256
            payload["source_page_index"] = self.source_page_index
            payload["pdf_id"] = self.pdf_id
            payload["proposal_sha256"] = self.proposal_sha256
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CompiledPageRecord:
        protocol = data.get("protocol")
        if protocol == FLOW_V8_CONTROL_PROTOCOL:
            # Frozen V8.3 controls lack registered anchors and header consensus.
            # Preserve their original count and coordinates verbatim on replay.
            def control_region(item: dict[str, Any]) -> dict[str, Any]:
                return dict(item, caption_anchor=None, caption_anchor_source="unobserved")

            data = dict(data)
            data["leaves"] = [control_region(item) for item in data["leaves"]]
            data["overlays"] = [
                dict(ov, evidence=control_region(ov["evidence"])) for ov in data["overlays"]
            ]
            for name in ("cargo_table", "freight_table"):
                data[name] = dict(data[name], corroborated_count=None, semantic_order=None)
        elif protocol != FLOW_V8_PROTOCOL:
            raise ValueError(f"Unrecognized Flow V8 protocol {protocol!r}")
        return cls(
            protocol=protocol,
            page_key=str(data["page_key"]),
            source_sha256=str(data.get("source_sha256", "")),
            source_page_index=int(data.get("source_page_index", -1)),
            logical_index=int(data["logical_index"]),
            pdf_id=str(data.get("pdf_id", "")),
            proposal_sha256=str(data.get("proposal_sha256", "")),
            annotation_lane=str(data["annotation_lane"]),
            source_split=str(data["source_split"]),
            staged_role=data["staged_role"],
            isolation_group_id=str(data["isolation_group_id"]),
            split_group_id=str(data["split_group_id"]),
            assigned_split=data["assigned_split"],
            split_origin=data["split_origin"],
            aspect_ratio=float(data["aspect_ratio"]),
            page_role_v2=data["page_role_v2"],
            page_role_proposal=data["page_role_proposal"],
            form_style_v2=data["form_style_v2"],
            form_style_proposal=data["form_style_proposal"],
            has_freight_table_v2=data["has_freight_table_v2"],
            has_freight_table_proposal=data["has_freight_table_proposal"],
            frame=tuple(float(v) for v in data["frame"]),  # type: ignore[arg-type]
            tree=GuillotineNode.from_dict(data["tree"]),
            leaves=tuple(RegionEvidence.from_dict(item) for item in data["leaves"]),
            overlays=tuple(OverlayItem.from_dict(item) for item in data["overlays"]),
            cargo_table=TableTrackEvidence.from_dict(data["cargo_table"]),
            freight_table=TableTrackEvidence.from_dict(data["freight_table"]),
            geom_tier=data["geom_tier"],
            max_coord_disp=float(data["max_coord_disp"]),
            mean_leaf_iou=float(data["mean_leaf_iou"]),
            has_v2_record=bool(data["has_v2_record"]),
            n_v2_border_sides=int(data["n_v2_border_sides"]),
            visual_cluster_id=int(data.get("visual_cluster_id", -1)),
            cluster_sampling_weight=float(data.get("cluster_sampling_weight", 1.0)),
        )


@dataclass(frozen=True, slots=True)
class CarrierIdentity:
    """Single immutable carrier profile shared across every page and sidebar of a blank packet."""

    carrier_id: str
    carrier_name: str
    short_brand: str
    scac: str
    hq_line1: str
    hq_line2: str
    agent_name: str
    form_rev_code: str
    sidebar_notice: str
    accent_rgb: tuple[float, float, float]
    caption_font: PdfFontFamily = "Helvetica"
    caption_bold_font: PdfFontFamily = "Helvetica-Bold"
    entry_font: PdfFontFamily = "Courier"
    entry_bold_font: PdfFontFamily = "Courier-Bold"
    is_unbranded: bool = False


@dataclass(frozen=True, slots=True)
class TableColumnSpec:
    """Single physical table column shared identically by header rendering and body row writer."""

    col_id: int
    semantic_function: str
    title: str
    x_left: float
    x_right: float
    align: TextAlign = "left"
    header_divider_left: bool = False
    body_divider_left: bool = False

    def __post_init__(self) -> None:
        if self.x_right <= self.x_left:
            raise ValueError(
                f"TableColumnSpec col_id={self.col_id} has non-positive width: "
                f"{self.x_left}..{self.x_right}"
            )


@dataclass(frozen=True, slots=True)
class TableColumnPlan:
    """Unified ordered column plan binding headers, interior cuts, dividers, and data cells."""

    table_name: Literal["cargo", "freight"]
    owner_x1: float
    owner_x2: float
    first_col_inset_norm: float
    columns: tuple[TableColumnSpec, ...] = field(default_factory=tuple)
    order_source: str = "authored"
    order_support: int = 0

    def __post_init__(self) -> None:
        if self.owner_x2 <= self.owner_x1:
            raise ValueError(f"Invalid table owner x-span: {self.owner_x1}..{self.owner_x2}")
        if not self.columns:
            raise ValueError("TableColumnPlan must contain at least one column")
        for idx, col in enumerate(self.columns):
            if col.col_id != idx:
                raise ValueError(f"Non-contiguous col_id at position {idx}: {col.col_id}")
            if idx > 0 and col.x_left < self.columns[idx - 1].x_right - 1e-6:
                raise ValueError(
                    f"Overlapping columns {idx - 1} and {idx}: "
                    f"{self.columns[idx - 1].x_right} > {col.x_left}"
                )

    @property
    def n_columns(self) -> int:
        return len(self.columns)

    @property
    def interior_cuts_norm(self) -> tuple[float, ...]:
        return tuple(col.x_left for col in self.columns[1:])


__all__ = [
    "ASPECT_MAX",
    "ASPECT_MIN",
    "ATOMIC_IDENTIFIER_ROLES",
    "CAPTION_H_SCALE",
    "CAPTION_PLACEMENTS",
    "CHROME_TO_ID",
    "CORE_CONTACT_ROLES",
    "CORE_COVER_ROLES",
    "DEFAULT_V2_DIR",
    "DEFAULT_V2_SUMMARY_SHA256",
    "FLOW_V8_CONTROL_PROTOCOL",
    "FLOW_V8_PROTOCOL",
    "FORM_STYLES",
    "FORM_STYLE_TO_ID",
    "KIND_FAMILIES",
    "KIND_FAMILY_TO_ID",
    "KIND_TO_ID",
    "LINE_BUCKET_TO_ID",
    "MONETARY_GRID",
    "MULTI_INSTANCE_ROLES",
    "NUM_FORM_STYLE_TOKENS",
    "NUM_FREIGHT_CTRL_TOKENS",
    "NUM_KIND_TOKENS",
    "NUM_PAGE_ROLE_TOKENS",
    "NUM_ROLE_FAMILY_TOKENS",
    "NUM_ROLE_TOKENS",
    "ORIENTATIONS",
    "ORIENTATION_TO_ID",
    "OVERLAY_ELIGIBLE_ROLES",
    "PAGE_ROLES",
    "PAGE_ROLE_TO_ID",
    "PLACEMENT_TO_ID",
    "PROTOCOL_V2",
    "REGION_KINDS",
    "ROLE_FAMILIES",
    "ROLE_FAMILY_TO_ID",
    "ROLE_TO_FAMILY",
    "ROLE_TO_ID",
    "SEMANTIC_ROLES",
    "STATIC_CHROME_KINDS",
    "STATIC_LINE_BUCKETS",
    "TABLES",
    "TABLE_SLOTS",
    "BoxTuple",
    "CargoColumnFunction",
    "CarrierIdentity",
    "CompiledPageRecord",
    "FreightColumnFunction",
    "GeomTier",
    "GuillotineNode",
    "NodeKind",
    "OverlayItem",
    "OverlaySide",
    "RegionEvidence",
    "RoleProvenanceTier",
    "SplitName",
    "SplitOrigin",
    "TableColumnPlan",
    "TableColumnSpec",
    "TableGapInterval",
    "TableTrackEvidence",
    "decode_aspect_ratio",
    "encode_aspect_ratio",
    "encode_caption_h",
]
