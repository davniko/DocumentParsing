"""Typed schema, closed vocabularies, and config contracts for R38 V2 `FlowV7DiT`.

Vocabularies match `scripts/r38_v2/contract.py` (`r38_conditional_layout_v2`) exactly.
Cosmetic and single-group-confounded heads (`fill_style`, `base_font_family`, fine stroke
sub-weights, margins, `carrier_tier`, `doc_type`, and the separate `container` column track)
are intentionally excluded from the V2 layout model and handled by the renderer/Clerk layers.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from document_ocr.synthesis.direct_layout.macro_layout.optimizers import FlowOptimizerConfig

PROTOCOL_V2: str = "r38_conditional_layout_v2"
DEFAULT_V2_SUMMARY_SHA256: str = "4381b27be98e0bd85b15d7271deefabf462e5f25d160cfceb85002350fb2d56e"
DEFAULT_V2_DIR: str = "data/corpora/r38-flow-v7-20261223/ml-release-12823-v2"

MAX_REGIONS: int = 52
TABLES: tuple[str, ...] = ("cargo", "freight")
TABLE_SLOTS: int = 7
MAX_ROLE_MULTIPLICITY: int = 12

# Continuous normalizations (invertible, O(1) scale matched to [0, 1] box coordinates)
ASPECT_MIN: float = 0.50
ASPECT_MAX: float = 1.50
CAPTION_H_SCALE: float = 10.0  # maps [0.0, 0.10] -> [0.0, 1.0]

# Exact 50 semantic roles from `scripts/r38_supervision/reader_schema.py` & `r38_v2/contract.py`
# Index 0 is reserved for `[UNK_ROLE]` (never emitted as a ground-truth class).
SEMANTIC_ROLES: tuple[str, ...] = (
    "also_notify",
    "bl_number",
    "booking_ref",
    "brand_logo",
    "cargo_canvas",
    "cargo_header",
    "carrier_header_info",
    "carrier_receipt",
    "consignee",
    "consignee_ref",
    "container_header",
    "container_schedule_band",
    "date_of_issue",
    "declared_value",
    "delivery_agent",
    "document_title",
    "export_refs",
    "final_dest",
    "forwarding_agent",
    "freight_charges",
    "freight_payable",
    "freight_totals",
    "issue_place_date",
    "legal_col_1",
    "legal_col_2",
    "legal_col_3",
    "legal_prose",
    "margin_sidebar",
    "movement_or_service_type",
    "notify",
    "num_originals",
    "other_ref_box",
    "other_route_box",
    "other_static_box",
    "page_number",
    "place_delivery",
    "place_of_issue",
    "place_receipt",
    "port_discharge",
    "port_loading",
    "pre_carriage",
    "scac_code",
    "service_contract",
    "shipper",
    "signature",
    "sob_stamp",
    "total_pkgs_or_ctrs_words",
    "vessel_only",
    "vessel_voyage",
    "voyage_only",
)
ROLE_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(SEMANTIC_ROLES)}
NUM_ROLE_TOKENS: int = len(SEMANTIC_ROLES) + 1  # 0 = [UNK_ROLE]

ROLE_FAMILIES: tuple[str, ...] = (
    "destination",
    "issue",
    "legal",
    "notification",
    "origin",
    "reference",
    "transport",
)
ROLE_FAMILY_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(ROLE_FAMILIES)}
NUM_ROLE_FAMILY_TOKENS: int = len(ROLE_FAMILIES) + 1  # 0 = [NONE/UNK]

ROLE_TO_FAMILY: dict[str, str] = {
    "legal_prose": "legal",
    "legal_col_1": "legal",
    "legal_col_2": "legal",
    "legal_col_3": "legal",
    "notify": "notification",
    "also_notify": "notification",
    "vessel_voyage": "transport",
    "vessel_only": "transport",
    "voyage_only": "transport",
    "issue_place_date": "issue",
    "place_of_issue": "issue",
    "date_of_issue": "issue",
    "port_discharge": "destination",
    "place_delivery": "destination",
    "final_dest": "destination",
    "place_receipt": "origin",
    "port_loading": "origin",
    "booking_ref": "reference",
    "export_refs": "reference",
    "service_contract": "reference",
    "consignee_ref": "reference",
    "other_ref_box": "reference",
}

_BASE_KINDS: tuple[str, ...] = (
    "brand_header",
    "cargo_canvas",
    "cargo_header",
    "container_band",
    "execution_box",
    "freight_table",
    "legal_clause",
    "margin_sidebar",
    "party_box",
    "ref_box",
    "route_box",
)
# The role-only architecture never indexes its kind table. Keep its parameter
# shape and initialization stream fixed for matched-seed comparisons.
ROLE_ONLY_KIND_ROWS = len(_BASE_KINDS) + 1
REGION_KINDS = (*_BASE_KINDS, "freight_panel", "freight_list", "freight_unspecified")
KIND_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(REGION_KINDS)}
NUM_KIND_TOKENS: int = len(REGION_KINDS) + 1  # 0 = [UNK_KIND]

# Only local evidence. No entry here is a negative for the whole page.
MONETARY_GRID = {
    "freight_table": True,
    "freight_panel": False,
    "freight_list": False,
    "freight_unspecified": None,
}

KIND_FAMILIES: tuple[str, ...] = ("field_box",)
KIND_FAMILY_TO_ID: dict[str, int] = {"field_box": 1}

PAGE_ROLES: tuple[str, ...] = (
    "cover_bl",
    "continuation_rider",
    "hybrid_rider",
    "legal_terms",
)
PAGE_ROLE_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(PAGE_ROLES)}
NUM_PAGE_ROLE_TOKENS: int = len(PAGE_ROLES) + 1  # 0 = [NULL]

FORM_STYLES: tuple[str, ...] = (
    "full_ruled",
    "semi_ruled_horiz",
    "borderless_overlay",
)
FORM_STYLE_TO_ID: dict[str, int] = {name: i + 1 for i, name in enumerate(FORM_STYLES)}
NUM_FORM_STYLE_TOKENS: int = len(FORM_STYLES) + 1  # 0 = [NULL]

# has_freight_table: 0=[NULL], 1=False, 2=True
NUM_FREIGHT_CTRL_TOKENS: int = 3

STATIC_CHROME_KINDS: tuple[str, ...] = (
    "brand_chrome",
    "caption_only",
    "cargo_col_hdrs",
    "form_code_stamp",
    "freight_col_hdrs",
    "legal_prose",
    "none",
    "rotated_legal",
)
CHROME_TO_ID: dict[str, int] = {name: i for i, name in enumerate(STATIC_CHROME_KINDS)}

CAPTION_PLACEMENTS: tuple[str, ...] = (
    "above",
    "beside",
    "full_panel",
    "none",
    "rotated_sidebar",
)
PLACEMENT_TO_ID: dict[str, int] = {name: i for i, name in enumerate(CAPTION_PLACEMENTS)}

STATIC_LINE_BUCKETS: tuple[str, ...] = (
    "0",
    "1",
    "2",
    "3_5",
    "6_15",
    "16_plus",
)
LINE_BUCKET_TO_ID: dict[str, int] = {name: i for i, name in enumerate(STATIC_LINE_BUCKETS)}

ORIENTATIONS: tuple[str, ...] = (
    "horizontal",
    "rotated_ccw_90",
)
ORIENTATION_TO_ID: dict[str, int] = {name: i for i, name in enumerate(ORIENTATIONS)}

CORE_COVER_ROLES: frozenset[str] = frozenset({"shipper", "consignee", "cargo_canvas"})
MULTI_INSTANCE_ROLES: frozenset[str] = frozenset(
    {
        "carrier_header_info",
        "other_ref_box",
        "other_route_box",
        "legal_prose",
        "margin_sidebar",
        "other_static_box",
        "freight_payable",
        "signature",
        "bl_number",
        "brand_logo",
        "freight_totals",
        "document_title",
        "movement_or_service_type",
    }
)

OTMode = Literal["independent", "masked_ot"]
ExperimentMode = Literal["geometry_only", "full_v2"]


def encode_aspect_ratio(aspect: float) -> float:
    """Map aspect ratio `[ASPECT_MIN, ASPECT_MAX]` linearly into `[0, 1]`."""
    return max(0.0, min(1.0, (aspect - ASPECT_MIN) / (ASPECT_MAX - ASPECT_MIN)))


def decode_aspect_ratio(aspect_norm: float) -> float:
    """Invert `encode_aspect_ratio` back into physical width/height ratio."""
    clamped = max(0.0, min(1.0, float(aspect_norm)))
    return ASPECT_MIN + clamped * (ASPECT_MAX - ASPECT_MIN)


def encode_caption_h(caption_h_norm: float) -> float:
    """Scale caption height `[0, 0.10]` into `[0, 1]` for balanced OT-CFM velocity."""
    return max(0.0, min(1.0, float(caption_h_norm) * CAPTION_H_SCALE))


def decode_caption_h(caption_h_scaled: float) -> float:
    """Invert `encode_caption_h` back into normalized page-height fraction."""
    return max(0.0, min(0.10, float(caption_h_scaled) / CAPTION_H_SCALE))


@dataclass(frozen=True)
class FlowV7Config:
    """Complete hyperparameters and experimental controls for Role-Conditioned `FlowV7DiT`."""

    experiment_name: str = "exp1_dev_geometry_baseline"
    mode: ExperimentMode = "geometry_only"
    lanes: tuple[str, ...] = ("development",)
    dataset_dir: str = DEFAULT_V2_DIR
    summary_sha256: str = DEFAULT_V2_SUMMARY_SHA256

    # Split & sampling discipline
    val_group_fraction: float = 0.20
    split_seed: int = 20261224
    group_balance_alpha: float = 0.50  # 0.0 = uniform, 0.5 = inv-sqrt, 0.75 = strong balance
    max_group_weight_cap: float = 1.0  # per-example cap; small groups never explode
    min_active_boxes_per_page: int = 1
    include_types_only_pages: bool = False  # types_only have 0 coordinates/borders

    # Architecture
    d_model: int = 256
    n_heads: int = 8
    n_layers: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.05
    time_embed_dim: int = 64
    use_region_kind_cond: bool = False  # Role-only by default (ablation toggleable!)
    use_transport_family_collapse: bool = False  # Optional V2 §5 sensitivity toggle
    border_self_cond_prob: float = 0.50  # Local wall-context self-conditioning
    use_pairwise_geo_attn: bool = False  # 14-D translation-invariant pairwise edge bias & messages
    geo_edge_dim: int = 48  # Pairwise geometric edge embedding dimension
    box_self_cond_prob: float = 0.0  # Analog-Bits iterative clean-box self-conditioning probability

    # Flow matching & optimization
    ot_mode: OTMode = "independent"
    batch_size: int = 32
    learning_rate: float = 8.0e-4
    weight_decay: float = 1.0e-4
    grad_clip_norm: float = 1.0
    cond_drop_prob: float = 0.15  # CFG dropout on page controls (page_role, form_style, freight)
    edm_unit_var_vel_weight: bool = False  # Exact EDM unit-variance velocity weighting across t
    overlap_t_power: int = 3  # Power of t gating loss_overlap (2 with self-cond, 3 baseline)
    overlap_containment_mode: bool = False  # Symmetric containment-aware overlap 0.5*(i/a + i/b)
    relative_size_loss: bool = False  # Scale-invariant dw/(w_gt+0.03) + dh/(h_gt+0.02) protection
    jitter_min_scale: float = 0.96  # Coherent page-affine min scale during training
    jitter_max_shift: float = 0.015  # Coherent page-affine max shift during training
    optimizer: FlowOptimizerConfig = field(default_factory=FlowOptimizerConfig)

    # Generous training budget + validation early stopping (prevent undercooking!)
    max_epochs: int = 2500
    min_epochs: int = 200
    eval_every_epochs: int = 10
    sample_eval_every_epochs: int = 50
    early_stop_patience_evals: int = 30  # 30 * 10 = 300 epochs without val improvement
    early_stop_min_delta: float = 1.0e-4

    # Loss weights (EDM RF exact u-vel + t^2 shape/L1 grid-align/frame + t^3 overlap)
    box_vel_weight: float = 1.0
    giou_weight: float = 0.5
    size_l1_weight: float = 1.0
    align_weight: float = 3.5
    aspect_vel_weight: float = 0.5
    bounds_hinge_weight: float = 2.0
    order_hinge_weight: float = 10.0
    overlap_weight: float = 3.0
    caption_h_vel_weight: float = 0.5
    border_bce_weight: float = 1.0
    chrome_ce_weight: float = 0.4
    placement_ce_weight: float = 0.4
    line_bucket_ce_weight: float = 0.3
    orientation_ce_weight: float = 0.2
    table_used_bce_weight: float = 0.8
    table_x_vel_weight: float = 1.0
    table_div_bce_weight: float = 0.5

    # Sampling / inference
    ode_steps: int = 40
    ode_t_stop: float = 1.0  # Clean EDM final denoised jump time (<1.0 avoids t->1 velocity noise)
    cfg_scale: float = 1.5
    val_t_grid: tuple[float, ...] = (0.10, 0.25, 0.40, 0.55, 0.70, 0.85, 0.92)
    seed: int = 7001

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FlowV7Config:
        raw = dict(data)
        if "optimizer" in raw and isinstance(raw["optimizer"], dict):
            opt_raw = dict(raw["optimizer"])
            if "betas" in opt_raw and isinstance(opt_raw["betas"], list):
                opt_raw["betas"] = tuple(opt_raw["betas"])
            raw["optimizer"] = FlowOptimizerConfig(**opt_raw)
        if "lanes" in raw and isinstance(raw["lanes"], list):
            raw["lanes"] = tuple(raw["lanes"])
        if "val_t_grid" in raw and isinstance(raw["val_t_grid"], list):
            raw["val_t_grid"] = tuple(float(v) for v in raw["val_t_grid"])
        return cls(**raw)


@dataclass(frozen=True)
class FlowV7RegionObservation:
    """Single active region slot from `ml-release-12823-v2` with explicit per-field masks."""

    region_id: str
    role_id: int  # 0 if unobserved
    role_family_id: int  # 0 if unobserved
    kind_id: int  # 0 if unobserved
    role_mult: int  # multiplicity of this role on the page (>= 1)
    is_sidebar: bool
    box: tuple[float, float, float, float]  # finite placeholders where mask is False
    box_mask: tuple[bool, bool, bool, bool]
    bounds: tuple[float, float, float, float]  # x1_ub, y1_ub, x2_lb, y2_lb
    bounds_mask: tuple[bool, bool, bool, bool]
    border_present: tuple[float, float, float, float]  # 0.0 / 1.0
    border_mask: tuple[bool, bool, bool, bool]
    chrome_id: int
    chrome_mask: bool
    placement_id: int
    placement_mask: bool
    line_bucket_id: int
    line_bucket_mask: bool
    orientation_id: int
    orientation_mask: bool
    caption_h_scaled: float
    caption_h_mask: bool

    @property
    def region_kind(self) -> str | None:
        return REGION_KINDS[self.kind_id - 1] if self.kind_id else None


@dataclass(frozen=True)
class FlowV7TableObservation:
    """Single 7-slot table track (`cargo` or `freight`) with explicit per-slot masks."""

    used: tuple[float, ...]  # len 7
    used_mask: tuple[bool, ...]
    x_start: tuple[float, ...]
    x_start_mask: tuple[bool, ...]
    header_div: tuple[float, ...]
    header_div_mask: tuple[bool, ...]
    body_div: tuple[float, ...]
    body_div_mask: tuple[bool, ...]


@dataclass(frozen=True)
class FlowV7Page:
    """Validated, privacy-free page training record built from one `ml-release-12823-v2` row."""

    sha256: str
    page_index: int
    logical_index: int
    pdf_id: str
    annotation_lane: str
    split_group_id: str
    isolation_group_id: str
    scope: str
    staged_role_hint: (
        str  # "F" if logical_index==0 else "L"/"R" (diagnostic only, NEVER a model input!)
    )
    page_role_id: int  # 0 = [NULL]
    form_style_id: int  # 0 = [NULL]
    has_freight_ctrl_id: int  # 0 = [NULL], 1 = False, 2 = True
    aspect_norm: float
    aspect_mask: bool
    regions: tuple[FlowV7RegionObservation, ...]
    cargo_track: FlowV7TableObservation
    freight_track: FlowV7TableObservation
    # Disjoint ground-truth pairs, independent of how many boxes have complete types
    disjoint_pairs: tuple[tuple[int, int], ...]

    @property
    def n_regions(self) -> int:
        return len(self.regions)

    @property
    def n_fully_boxed(self) -> int:
        return sum(1 for r in self.regions if all(r.box_mask))

    @property
    def n_typed_boxed(self) -> int:
        return sum(1 for r in self.regions if r.role_id > 0 and all(r.box_mask))


@dataclass(frozen=True)
class GeneratedRegion:
    """Single generated form region emitted by `FlowV7DiT`."""

    region_id: str
    semantic_role: str
    box: tuple[float, float, float, float]  # [x1, y1, x2, y2] in [0, 1]
    border_present: tuple[bool, bool, bool, bool]  # (left, top, right, bottom)
    border_probs: tuple[float, float, float, float]
    static_chrome_kind: str
    caption_placement: str
    n_static_lines_bucket: str
    orientation: str
    caption_h_norm: float
    region_kind: str | None = None  # supplied prompt, never a prediction


@dataclass(frozen=True)
class GeneratedTableTrack:
    """Generated 7-slot table column track (`cargo` or `freight`)."""

    table_name: str
    x_starts: tuple[float, ...]
    header_dividers: tuple[bool, ...]  # interior dividers for col 1..K-1
    body_dividers: tuple[bool, ...]


@dataclass(frozen=True)
class GeneratedBlankForm:
    """Complete generated blank B/L page ready for Gate 1-4 evaluation, Vector PDF, and Clerk."""

    form_id: str
    aspect_ratio: float
    page_role: str
    form_style: str | None
    has_freight_table: bool | None
    regions: tuple[GeneratedRegion, ...]
    cargo_track: GeneratedTableTrack
    freight_track: GeneratedTableTrack
    raw_valid: bool
    raw_overlap_pairs: int
    raw_max_overlap_frac: float
    raw_out_of_bounds_count: int
