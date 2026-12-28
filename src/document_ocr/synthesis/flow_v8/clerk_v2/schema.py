"""Strictly closed-schema Pydantic contracts for Layer 2 Reverse-KIE Clerking.

All models use `extra="forbid"` and avoid open-ended `dict[str, ...]` mappings so DSPy's
`JSONAdapter` can enforce strict JSON Schema decoding with zero open-ended schema fallback.
Every primitive is empirically verified against 75,202 real human clerk lines across 1,447
`extraction-12823` covers (99.6%+ lossless symbolic fit).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

_STRICT = ConfigDict(extra="forbid")

TextAlign = Literal["left", "center", "right"]
AnchorMode = Literal["below_caption", "inline_beside_caption"]
FormStyleName = Literal["full_ruled", "semi_ruled", "borderless"]
CargoRecordType = Literal["goods_item", "container_row", "clause", "summary", "equipment_table"]
CargoLayoutMode = Literal["columnar_row", "span_band", "equipment_table"]
VerticalAnchor = Literal["top_flow", "bottom_pinned"]
FreightPlanMode = Literal["empty", "text_only", "ledger"]
FreightPayMode = Literal["PREPAID", "COLLECT"]
RiderDisclosureMode = Literal[
    "cover_only",
    "rider_only",
    "genuine_split",
    "cover_preview_plus_rider",
]
StampZone = Literal[
    "cargo_lower_right",
    "cargo_lower_center",
    "footer_right",
    "upper_right_margin",
]
CasingStyle = Literal["ALL_CAPS", "TITLE_MIXED", "MIXED_NORMAL"]
VesselPrefixStyle = Literal["bare", "mv_prefix"]
DateFormatStyle = Literal[
    "DD_MMM_YYYY",
    "YYYY_MM_DD",
    "DD_MON_YY",
    "MON_DD_YYYY",
    "DD_SLASH_MM_SLASH_YYYY",
]
WeightFormatStyle = Literal["KGS_COMMA_DEC", "KGS_COMMA_INT", "KG_PLAIN", "KGS_SPACE"]
VolumeFormatStyle = Literal["CBM_3DEC", "CBM_2DEC", "M3_3DEC", "M3_2DEC"]
ContainerSizeStyle = Literal["40HC", "40_HIGH_CUBE", "40FT_HC", "40_DRY_9_6", "40GP_40HQ"]
SealLabelStyle = Literal["SEAL_COLON", "SL_COLON", "SEAL_NO", "SLASH_BARE", "BARE"]
PortCountryStyle = Literal["same_line_comma", "same_line_space", "port_only", "two_lines"]
OriginalsFormatStyle = Literal[
    "ZERO_SWB",
    "THREE_WORDS_DIGITS",
    "THREE_WORDS",
    "DIGIT_ONLY",
    "THREE_SLASH_THREE",
]
PartyIdPlacement = Literal["cargo_only", "party_box_only", "both"]
ErpProfile = Literal[
    "compact_erp",
    "standard_carrier",
    "dense_forwarder",
    "minimalist_line",
    "detailed_nvocc",
]
CargoBottomPinMode = Literal[
    "none",
    "totals_and_terms",
    "freight_and_agent",
    "stamps_and_remarks",
]
OperationalVerbosity = Literal["terse", "standard", "detailed"]
FreightLedgerMode = Literal["auto", "ledger", "text_or_empty"]
AuditSeverity = Literal["error", "warning"]


class BlankFormRegion(BaseModel):
    """Compact LLM-facing description of one bounded region on a blank B/L cover."""

    model_config = _STRICT

    region_id: str = Field(description="Stable region identifier on this blank cover (e.g. 'r0').")
    semantic_role: str = Field(description="Semantic role of the box (e.g. 'shipper', 'bl_number').")
    caption: str = Field(default="", description="Preprinted caption printed inside this box.")
    zone: str = Field(description="2D spatial zone tag (e.g. 'top_left', 'top_right', 'mid_canvas').")
    width_chars: int = Field(ge=1, description="Approximate usable character capacity per line.")
    max_lines: int = Field(ge=1, description="Approximate usable vertical line capacity at ~7.8pt.")
    has_box_borders: bool = Field(default=True, description="Whether this region has drawn borders.")
    allows_inline_beside_caption: bool = Field(
        default=False,
        description="Whether a value can realistically sit inline to the right of the caption.",
    )


class BlankCargoColumn(BaseModel):
    """One column definition inside the cover's `cargo_canvas`."""

    model_config = _STRICT

    col_idx: int = Field(ge=0, description="Zero-based column index left to right.")
    header_text: str = Field(default="", description="Preprinted column heading on the blank form.")
    role_hint: str = Field(
        default="other",
        description="Inferred column function (marks, packages, description, gross_weight, measurement, container, other).",
    )
    width_chars: int = Field(ge=4, description="Usable character width of this column at ~7.8pt.")
    has_left_divider: bool = Field(default=False, description="Whether a vertical rule borders the left side.")


class BlankFormSummary(BaseModel):
    """Complete, compact blank-form schema supplied to the Reverse-KIE Clerk."""

    model_config = _STRICT

    form_id: str = Field(description="Stable identifier for this blank form layout.")
    form_style: FormStyleName = Field(description="Physical ruling style of the cover form.")
    doc_type_expected: str = Field(description="Expected R35 documentType for this form.")
    aspect_ratio: float = Field(gt=0.3, lt=2.0, description="Cover page width/height ratio.")
    regions: list[BlankFormRegion] = Field(
        description="All fillable bounded regions on the cover (excluding static-only legal strips).",
    )
    cargo_region_id: str = Field(
        default="cargo_canvas",
        description="Region ID of the main cargo particulars area on the cover.",
    )
    cargo_columns: list[BlankCargoColumn] = Field(
        default_factory=list,
        description="Column geometry inside the cover cargo area (empty if uncolumned).",
    )
    cargo_max_lines: int = Field(ge=4, description="Usable line height of the cover cargo area.")
    freight_region_id: str | None = Field(
        default=None,
        description="Region ID of the freight/charges compartment if present on the cover.",
    )
    freight_columns: list[str] = Field(
        default_factory=list,
        description="Column headings of the freight table if structured.",
    )
    supports_rider_pages: bool = Field(default=True)
    rider_header_roles: list[str] = Field(
        default_factory=lambda: ["bl_number", "page_number", "vessel_voyage", "signature"],
        description="Header/footer roles available on continuation/hybrid rider sheets.",
    )


class ClerkPersona(BaseModel):
    """Stratified anti-collapse style seed calibrating clerk formatting and verbosity."""

    model_config = _STRICT

    erp_profile: ErpProfile = "standard_carrier"
    casing_style: CasingStyle = "ALL_CAPS"
    vessel_prefix_style: VesselPrefixStyle = "bare"
    date_style: DateFormatStyle = "DD_MMM_YYYY"
    weight_style: WeightFormatStyle = "KGS_COMMA_DEC"
    volume_style: VolumeFormatStyle = "CBM_3DEC"
    container_size_style: ContainerSizeStyle = "40HC"
    seal_label_style: SealLabelStyle = "SEAL_COLON"
    port_country_style: PortCountryStyle = "same_line_comma"
    originals_style: OriginalsFormatStyle = "THREE_WORDS_DIGITS"
    party_id_placement: PartyIdPlacement = "cargo_only"
    cargo_bottom_pin_mode: CargoBottomPinMode = "none"
    prefer_single_page: bool = True
    rider_disclosure_mode: RiderDisclosureMode = "cover_only"
    operational_verbosity: OperationalVerbosity = "standard"
    freight_ledger_mode: FreightLedgerMode = Field(
        default="auto",
        description=(
            "When 'ledger' and blank_form.freight_columns has >=3 columns, emit freight_plan.mode='ledger' "
            "with 2-4 realistic maritime charges (e.g. OCEAN FREIGHT, THC, DOC FEE) where rate*qty==amount, "
            "basis matches actual container sizes, and pay_mode matches freight.paymentArrangement."
        ),
    )


class ClerkConvention(BaseModel):
    """Document-locked formatting convention chosen and executed by the Clerk."""

    model_config = _STRICT

    casing_style: CasingStyle = Field(description="Dominant casing used for parties and goods.")
    vessel_prefix_style: VesselPrefixStyle = Field(
        description="Whether vessel name is printed bare (~98% real) or prefixed with M/V (~2%).",
    )
    date_style: DateFormatStyle = Field(description="Date formatting style applied across the bill.")
    weight_style: WeightFormatStyle = Field(description="Mass/weight numeric and unit formatting.")
    volume_style: VolumeFormatStyle = Field(description="Measurement/volume numeric and unit formatting.")
    container_size_style: ContainerSizeStyle = Field(
        description="Container size/type abbreviation style applied consistently across containers.",
    )
    seal_label_style: SealLabelStyle = Field(
        description="Seal label convention (avoid overusing 'NO.:').",
    )
    port_country_style: PortCountryStyle = Field(description="How port and country are formatted.")
    originals_style: OriginalsFormatStyle = Field(description="How numberOfOriginals is written.")
    party_id_placement: PartyIdPlacement = Field(
        description="Where party tax/VAT identifiers appear (cargo_only, party_box_only, or both).",
    )


class CellEntry(BaseModel):
    """Typed text lines assigned to one bounded cover region (`lines=[]` means genuinely blank)."""

    model_config = _STRICT

    region_id: str = Field(description="Target region_id from BlankFormSummary.regions.")
    lines: list[str] = Field(
        default_factory=list,
        description="Ordered lines of text typed into this region; empty list leaves the box blank.",
    )
    anchor_mode: AnchorMode = Field(
        default="below_caption",
        description="Place below the preprinted caption or inline to the right of the caption.",
    )
    align: TextAlign = Field(default="left", description="Horizontal alignment inside this region.")


class ColumnCell(BaseModel):
    """One column's text lines inside a `columnar_row` CargoBlock."""

    model_config = _STRICT

    col_idx: int = Field(ge=0, description="Zero-based cargo column index.")
    lines: list[str] = Field(
        default_factory=list,
        description="Ordered lines placed inside this column for this logical block.",
    )
    align: TextAlign = Field(default="left", description="Horizontal alignment inside this column.")


class EquipmentTableSpec(BaseModel):
    """Lossless template specification for rendering dense multi-container tables without digit typos.

    The Clerk defines header labels, row format style, and column mapping; the Vector Executor
    interpolates exact ISO container numbers, seals, package counts, weights, and volumes from
    the authoritative R35 target.
    """

    model_config = _STRICT

    layout_variant: Literal["column_aligned", "compact_single_line", "stacked_two_line"] = Field(
        default="compact_single_line",
        description="Visual arrangement of container rows.",
    )
    header_line: str = Field(
        default="",
        description="Optional section header printed above container rows (e.g. 'CONTAINER / SEAL / SIZE / PKGS / GROSS WT / MEAS').",
    )
    span_col_start: int = Field(default=0, ge=0, description="Start cargo column for compact/stacked table.")
    span_col_end: int = Field(default=0, ge=0, description="Inclusive end cargo column for compact/stacked table.")
    container_indices: list[int] = Field(
        default_factory=list,
        description="Zero-based indices into R35 containerInformation to render in this block.",
    )
    include_size_type: bool = Field(default=True)
    include_seals: bool = Field(default=True)
    include_packages: bool = Field(default=True)
    include_gross_weight: bool = Field(default=True)
    include_tare_weight: bool = Field(default=False)
    include_volume: bool = Field(default=True)
    include_totals_row: bool = Field(default=True)
    totals_prefix: str = Field(default="TOTAL:", description="Prefix label for the totals summary line.")


class CargoBlock(BaseModel):
    """One logical block inside `cargo_canvas` (`columnar_row`, `span_band`, or `equipment_table`)."""

    model_config = _STRICT

    record_type: CargoRecordType = Field(description="Semantic block category matching real B/L cargo records.")
    layout_mode: CargoLayoutMode = Field(
        description="'columnar_row' fills individual columns; 'span_band' spans col_start..col_end; 'equipment_table' interpolates containers losslessly.",
    )
    vertical_anchor: VerticalAnchor = Field(
        default="top_flow",
        description="'top_flow' stacks from top; 'bottom_pinned' pins to the bottom of cargo_canvas.",
    )
    gap_lines_before: int = Field(
        default=0,
        ge=0,
        le=2,
        description="Blank visual separator lines above this block (0, 1, or 2).",
    )
    column_cells: list[ColumnCell] = Field(
        default_factory=list,
        description="Per-column text entries when layout_mode == 'columnar_row'.",
    )
    span_col_start: int | None = Field(
        default=None,
        ge=0,
        description="Start cargo column index (inclusive) when layout_mode == 'span_band'.",
    )
    span_col_end: int | None = Field(
        default=None,
        ge=0,
        description="End cargo column index (inclusive) when layout_mode == 'span_band'.",
    )
    span_lines: list[str] = Field(
        default_factory=list,
        description="Lines spanning span_col_start..span_col_end when layout_mode == 'span_band'.",
    )
    span_align: TextAlign = Field(default="left")
    equipment_table: EquipmentTableSpec | None = Field(
        default=None,
        description="Lossless equipment table specification when layout_mode == 'equipment_table'.",
    )

    @model_validator(mode="after")
    def _validate_mode_consistency(self) -> CargoBlock:
        if self.layout_mode == "columnar_row":
            if not self.column_cells:
                raise ValueError("columnar_row CargoBlock requires non-empty column_cells")
        elif self.layout_mode == "span_band":
            if not self.span_lines:
                raise ValueError("span_band CargoBlock requires non-empty span_lines")
            if (
                self.span_col_start is not None
                and self.span_col_end is not None
                and self.span_col_end < self.span_col_start
            ):
                raise ValueError("span_col_end must be >= span_col_start")
        elif self.layout_mode == "equipment_table" and self.equipment_table is None:
            raise ValueError("equipment_table CargoBlock requires equipment_table spec")
        return self


class FreightRow(BaseModel):
    """One verified monetary freight charge row (`rate * qty == amount`)."""

    model_config = _STRICT

    charge_description: str = Field(min_length=1)
    basis: str = Field(
        default="LUMP SUM",
        description="Billing basis (e.g. '40HC', '20GP', 'CBM', 'TON', 'LUMP SUM', 'PER BL').",
    )
    rate: float = Field(ge=0.0)
    qty: float = Field(gt=0.0)
    currency: str = Field(default="USD", min_length=3, max_length=3)
    amount: float = Field(ge=0.0)
    pay_mode: FreightPayMode = Field(default="PREPAID")


class FreightPlan(BaseModel):
    """Freight & charges box execution plan."""

    model_config = _STRICT

    mode: FreightPlanMode = Field(
        default="text_only",
        description="'empty' leaves freight grid blank (~61% real), 'text_only' prints freight terms (e.g. FREIGHT PREPAID), 'ledger' renders itemized rows.",
    )
    summary_lines: list[str] = Field(
        default_factory=list,
        description="Non-itemized freight lines (e.g. 'OCEAN FREIGHT PREPAID', 'FREIGHT AS ARRANGED').",
    )
    rows: list[FreightRow] = Field(
        default_factory=list,
        description="Itemized monetary rows when mode == 'ledger'.",
    )


class RiderPlan(BaseModel):
    """Multi-page rider disclosure plan (evaluated post-pagination by Vector Executor)."""

    model_config = _STRICT

    disclosure_mode: RiderDisclosureMode = Field(
        default="cover_only",
        description="How multi-container lists are distributed across cover vs continuation riders.",
    )
    cover_container_indices: list[int] = Field(
        default_factory=list,
        description="Zero-based indices of containers rendered on the cover page.",
    )
    rider_container_indices: list[int] = Field(
        default_factory=list,
        description="Zero-based indices of containers rendered on attached rider page(s).",
    )
    repeat_header_roles: list[str] = Field(
        default_factory=lambda: ["bl_number", "page_number", "vessel_voyage"],
        description="Header/footer roles repeated on continuation/hybrid rider pages.",
    )
    rider_extra_clauses: list[str] = Field(
        default_factory=list,
        description="Optional rider-level operational notes or totals summary lines.",
    )
    cover_continuation_notice: str = Field(
        default="CONTINUED ON ATTACHED SHEET",
        description="Continuation marker printed ONLY if a rider page is physically emitted.",
    )


class FreeStamp(BaseModel):
    """Optional endorsement stamp placed in unoccupied whitespace with zero collisions."""

    model_config = _STRICT

    text: str = Field(min_length=2, max_length=60)
    zone: StampZone = "cargo_lower_right"
    boxed: bool = Field(default=True, description="Whether to draw a thin rubber-stamp border.")


class ClerkExecutionPlan(BaseModel):
    """Complete symbolic execution plan produced by any Layer 2 Reverse-KIE Clerk backend."""

    model_config = _STRICT

    clerk_convention: ClerkConvention
    cover_entries: list[CellEntry] = Field(
        description="Assignments for bounded cover regions (include empty lines=[] for intentionally blank regions).",
    )
    cargo_blocks: list[CargoBlock] = Field(
        min_length=1,
        description="Ordered logical blocks filling the cover cargo_canvas.",
    )
    freight_plan: FreightPlan = Field(default_factory=FreightPlan)
    rider_plan: RiderPlan = Field(default_factory=RiderPlan)
    free_stamps: list[FreeStamp] = Field(
        default_factory=list,
        max_length=2,
        description="0 to 2 whitespace endorsement stamps consistent with the R35 target.",
    )


class AuditIssue(BaseModel):
    """One deterministic pre-render audit finding (feeds both self-repair and GEPA feedback)."""

    model_config = _STRICT

    code: str = Field(description="Stable machine-readable issue code (e.g. 'MISSING_BL_NUMBER').")
    severity: AuditSeverity = Field(default="error")
    field_path: str = Field(default="", description="R35 field path or plan section implicated.")
    message: str = Field(description="Actionable diagnostic explanation for the Clerk/reflection LM.")


class AuditReport(BaseModel):
    """Full deterministic 2ms pre-render audit outcome for a ClerkExecutionPlan."""

    model_config = _STRICT

    passed: bool
    error_count: int = Field(ge=0)
    warning_count: int = Field(ge=0)
    fact_recall: float = Field(ge=0.0, le=1.0)
    issues: list[AuditIssue] = Field(default_factory=list)

    def format_feedback(self, max_items: int = 12) -> str:
        """Format compact, actionable critique for DSPy GEPA reflection or targeted self-repair."""
        if not self.issues:
            return f"PASS (fact_recall={self.fact_recall:.3f}, 0 errors, 0 warnings)."
        lines = [
            f"{'PASS' if self.passed else 'FAIL'} "
            f"(fact_recall={self.fact_recall:.3f}, errors={self.error_count}, warnings={self.warning_count}):"
        ]
        for issue in self.issues[:max_items]:
            loc = f" [{issue.field_path}]" if issue.field_path else ""
            lines.append(f"- ({issue.severity.upper()}) {issue.code}{loc}: {issue.message}")
        if len(self.issues) > max_items:
            lines.append(f"- ... plus {len(self.issues) - max_items} additional issues.")
        return "\n".join(lines)
