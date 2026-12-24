"""Shared semantic content bundle and structural engine selector for multi-engine B/L realization.

Every structural rendering engine (`flow_boxed_liner`, `flowing_html_table`,
`preprinted_form_overlay`, `open_boutique_bulk`) consumes the exact same immutable
`Page0ContentBundle` populated from verified R35/R34 fields so Gate-0 verbatim grounding
and semantic policy invariants hold identically across all 5 rendering paradigms.
"""

from __future__ import annotations

import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from document_ocr.synthesis.direct_layout.engine_names import (
    BUILTIN_STRUCTURAL_ENGINE_NAMES as BUILTIN_STRUCTURAL_ENGINE_NAMES,
)
from document_ocr.synthesis.direct_layout.engine_names import (
    STRUCTURAL_ENGINE_NAMES as STRUCTURAL_ENGINE_NAMES,
)
from document_ocr.synthesis.direct_layout.engine_names import (
    StructuralEngineName as StructuralEngineName,
)
from document_ocr.synthesis.direct_layout.flow_typography import PageTypographyProfile
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    MacroLayoutBlueprint,
    MacroZoneBox,
)


@dataclass(frozen=True)
class Page0ContentBundle:
    """Complete, pre-formatted semantic content required to render Page 0 under any structural engine."""

    # Geometry & typography context (derived from Flow v5)
    page0: MacroLayoutBlueprint
    slots: Mapping[str, MacroZoneBox]
    typo_profile: PageTypographyProfile
    page_w_mm: float
    page_h_mm: float
    hull_x1: float
    hull_x2: float
    hull_y1: float
    hull_y2: float
    total_pages: int

    # Theme & surface style
    theme_name: str
    body_font: str
    data_font: str
    title_font: str
    accent_color: str
    border_color: str
    header_bg: str
    caption_color: str
    border_width_px: float
    banner_inverted: bool
    numbered_captions: bool
    caption_casing: str
    use_non_ascii_glyphs: bool
    scan_profile: str

    # Document header & identity
    doc_type: str
    negotiability: str
    num_orig: int | None
    title_text: str
    carrier_name: str
    disp_carrier: str
    hide_carrier_in_hdr: bool
    carrier_placement_style: str
    status_badge: str
    carrier_hq_line: str
    show_giant_wordmark: bool
    bl_num: str
    bl_cap: str
    master_bl: str
    orig_bl_num: str
    booking_num: str
    bkg_cap: str
    carrier_code: str
    carrier_code_html: str
    carrier_code_plain: str
    export_ref_cap: str
    export_ref_lines: tuple[str, ...]
    service_mode_str: str
    service_mode_placement: str
    voyage_in_top_right_header: bool

    # Parties (plain & styled HTML)
    shipper_cap: str
    shipper_html: tuple[str, ...]
    shipper_plain: tuple[str, ...]
    consignee_cap: str
    consignee_html: tuple[str, ...]
    consignee_plain: tuple[str, ...]
    notify_cap: str
    notify_html: tuple[str, ...]
    notify_plain: tuple[str, ...]
    forwarding_cap: str
    forwarding_html: tuple[str, ...]
    forwarding_plain: tuple[str, ...]
    empty_forwarding_box: bool
    delivery_cap: str
    delivery_html: tuple[str, ...]
    delivery_plain: tuple[str, ...]
    delivery_agent_placement: str
    empty_delivery_box: bool
    delivery_agent_on_rider: bool

    # Route & transport
    pre_carriage_cap: str
    pre_carriage_lines: tuple[str, ...]
    place_of_receipt_cap: str
    place_of_receipt_lines: tuple[str, ...]
    vessel_cap: str
    vessel_display: str
    voyage_cap: str
    voyage_display: str
    imo_or_ref_line: str
    transshipment_str: str
    vessel_plain: tuple[str, ...]
    separate_vessel_voyage: bool
    pol_cap: str
    pol_lines: tuple[str, ...]
    pod_cap: str
    pod_lines: tuple[str, ...]
    place_of_delivery_cap: str
    place_of_delivery_lines: tuple[str, ...]
    goods_origin_name: str
    origin_placement: str

    # Cargo table & columns (verbatim Gate-0 columns!)
    cargo_table_mode: str
    cargo_hdr_cols: tuple[tuple[str, float], ...]
    cargo_col_specs: tuple[tuple[tuple[str, ...], float], ...]
    cargo_span_x1: float
    cargo_span_x2: float
    p0_ctrs_count: int
    all_ctrs_count: int
    all_ctrs_on_rider: bool
    show_totals_bar: bool
    totals_bar_cells: tuple[str, ...]
    totals_line_text: str

    # Legal, clauses, freight & footer
    upper_legal_cap: str
    upper_legal_paragraphs: tuple[str, ...]
    mid_disclaimer: str
    witness_clause: str
    freight_charge_rows: tuple[tuple[str, str, str, str, str, str], ...]
    freight_arr: str
    freight_place: str
    freight_payable_kw_distractor: str
    freight_checkbox_mode: bool
    freight_cap: str
    freight_lines: tuple[str, ...]
    use_bare_frt_place: bool
    empty_payable_at_caption: bool
    place_of_issue_str: str
    issue_date_str: str
    sob_date_str: str
    sob_only_in_cargo: bool
    combined_place_date_issue: bool
    originals_str: str
    sig_cap: str
    sig_lines_html: tuple[str, ...]
    sig_lines_plain: tuple[str, ...]
    footer_carrier_contact: str
    footer_corporate_lines: tuple[str, ...]
    form_version_footer: str
    rotated_margin_html: str
    stamp_html: str
    p0_page_tag: str
    blank_route_mask_slots: frozenset[str] = field(default_factory=frozenset)
    voyage_in_top_left_header: bool = False
    notify2_html: tuple[str, ...] = ()
    notify2_plain: tuple[str, ...] = ()
    notify2_in_upper: bool = False
    carrier_office_distractor_cap: str = ""
    carrier_office_distractor_lines: tuple[str, ...] = ()
    goods_origin_id: str = ""
    transshipment_dedicated_cell: bool = False
    service_mode_load_str: str = ""
    service_mode_handover_str: str = ""
    tight_scan_kerning_px: float = 0.0
    bare_waybill: bool = False
    originals_cap: str = ""
    booking_before_bl: bool = False
    reversed_sob_above_issue: bool = False
    freight_cargo_only: bool = False
    bottom_alloc_header: str = ""
    bottom_alloc_rows: tuple[str, ...] = ()


def select_structural_engine(
    page0: MacroLayoutBlueprint,
    opts: Mapping[str, Any],
    *,
    form_style: str,
    rng: random.Random,
    jinja_pool_available: bool = False,
) -> StructuralEngineName:
    """Select one of the decoupled Page-0 structural rendering engines cleanly.

    When the validated donor-free Jinja2 template pool (`jinja_pool`) is populated, dispatches
    strictly across the proven 2-engine donor-free portfolio (Probe 1 N=495 nested ablation proved
    reintroducing `flowing_html_table` + `preprinted_form_overlay` degraded Ext-89 equipmentIdentifier
    by +97.9 NLL, party phones by +110.7 NLL, and Val-60 UNSEEN F1/NLL):
      - `jinja_pool`       (~80%): 106 structurally orthogonal donor-free Jinja2 templates (49 manual + 57 Flow-v5-compiled, steered by Flow-v5 macro blueprint affinity)
      - `flow_boxed_liner` (~20%): Continuous Flow-v5 absolute-slot UNLK liner forms
    When no validated Jinja2 pool is installed, selects across the 4 built-in engines.
    """
    explicit = str(opts.get("structural_engine") or "").strip()
    if explicit in STRUCTURAL_ENGINE_NAMES:
        return explicit  # type: ignore[return-value]
    if explicit:
        raise ValueError(f"Unknown structural_engine={explicit!r}; expected one of {STRUCTURAL_ENGINE_NAMES}")

    if jinja_pool_available:
        return rng.choices(
            ("jinja_pool", "flow_boxed_liner"),
            weights=(0.80, 0.20),
            k=1,
        )[0]

    # Built-in 4-engine mix when jinja_pool is not populated
    if form_style == "open_text":
        return rng.choices(
            ("open_boutique_bulk", "flowing_html_table", "flow_boxed_liner", "preprinted_form_overlay"),
            weights=(0.52, 0.28, 0.14, 0.06),
            k=1,
        )[0]
    if form_style == "semi_ruled":
        return rng.choices(
            ("flowing_html_table", "open_boutique_bulk", "flow_boxed_liner", "preprinted_form_overlay"),
            weights=(0.42, 0.22, 0.22, 0.14),
            k=1,
        )[0]
    # ruled_grid
    return rng.choices(
        ("flowing_html_table", "flow_boxed_liner", "preprinted_form_overlay", "open_boutique_bulk"),
        weights=(0.34, 0.32, 0.26, 0.08),
        k=1,
    )[0]
