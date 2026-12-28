"""Donor-free Flow-guided HTML/CSS B/L realizer (Pillar 1 / Proposal C — v3).

Compiles any Flow-generated `(MacroLayoutBlueprint, Sequence[ContinuationPageBlueprint])`
paired with a pure synthetic R35 shipment scenario dict into a print-grade multi-page HTML/CSS
document ready for headless Chromium PDF rendering, optional scan augmentation, and real
production PaddleOCRv6 recognition.

Design invariants (v3 — visually, empirically, and Gate-0/Gate-1 verified against PP-OCRv6):
  - Zero real-document donor text or copied carrier boilerplate (100% synthetic original text).
  - Strict inner margin safety `[0.032, 0.968]` well inside `.page-frame` `[0.018, 0.982]` so
    vertical borders never clip leading/trailing glyph strokes.
  - Empirically verified `PP-OCRv6` safe fonts (`Courier 10 Pitch` / `Nimbus Mono PS` /
    `Liberation Sans`, avoiding `DejaVu Sans Mono` & `Noto Sans Mono` which trigger systematic
    `O -> 0` OCR confusion under scan blur).
  - Airtight multi-pass zero-overlap Page-0 slot hygiene (`verify_page0_slots_non_overlapping`)
    + per-box dynamic font-size auto-fit (`_fit_font_pt`) + `<span class="nw">` atomic nowrap.
  - Country-aware party-ID captions (`BRAZIL -> CNPJ`, `TURKEY -> VKN/TAX ID`, `UAE -> TRN`,
    `AUSTRALIA -> ABN`, `CHINA -> USCI`, `EU -> VAT/EORI`, `INDIA -> IEC/GSTIN`, etc.).
  - Authentic Page-0 commercial density & typography calibrated to Real-600 PaddleOCRv6 B/Ls
    (`~115-125` OCR regions, `~88-90%` non-target share, `~8.4pt` body text, full-width legal
    receipt & 4-row Freight & Charges mini-table, realistic form-overlay vertical baseline offset).
  - Full R35 schema fidelity: 3-axis packages, verbatim `marksAndNumbers`, typed semantic
    `partyIdentifiers[]` across box/cargo placements, `carrierName` + optional `carrierCode`,
    always-grounded `documentType` title banner, nullable `seals[].sealingParty`, and tightened
    3-category physical `handlingInstructions` alongside negative legal boilerplate distractors.
"""

from __future__ import annotations

import functools
import html as html_lib
import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_ocr.synthesis.direct_layout.boxed_bounds import BOXED_MARKER
from document_ocr.synthesis.direct_layout.engines import (
    ContinuationRenderContext,
    Page0ContentBundle,
    build_diagonal_watermark_html,
    build_scanner_artifact_strip_html,
    build_tiled_diagonal_watermark_html,
    load_jinja_template_pool,
    render_continuation_page_html,
    render_structural_page0,
    select_structural_engine,
)
from document_ocr.synthesis.direct_layout.flow_continuation_renderer import allocation_count_html
from document_ocr.synthesis.direct_layout.flow_typography import (
    PageTypographyProfile,
    apply_print_transform_to_aux_slots,
    apply_print_transform_to_cargo_columns,
    build_rotated_margin_strip_html,
    compute_clean_flow_cargo_widths,
    compute_flow_target_pt,
    compute_hull_frame_style,
    decorate_caption_non_ascii,
    pick_authentic_stamp_html,
    prepare_page0_flow_slots,
    sample_intl_non_ascii_hq_line,
    sample_page_typography_profile,
)
from document_ocr.synthesis.direct_layout.macro_layout.continuation_schema import (
    ContinuationPageBlueprint,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (
    MacroLayoutBlueprint,
    MacroZoneBox,
)
from document_ocr.synthesis.direct_layout.open_vocab_entities import (
    PROCEDURAL_FREIGHT_CHARGE_ITEMS,
    PROCEDURAL_NEGATIVE_CARGO_CLAUSES,
    TRADING_COUNTRY_NAMES,
    compose_particulars_disclaimer,
    compose_witness_clause,
    to_realistic_mixed_case,
)
from document_ocr.synthesis.direct_layout.party_identifiers import (
    BIC_CAPTIONS,
    PARTY_ID_CAPTIONS,
    other_id_captions,
)
from document_ocr.synthesis.direct_layout.r35_loads import KG_PER_POUND
from document_ocr.synthesis.direct_layout.rider_assignment import RiderPlan
from document_ocr.synthesis.direct_layout.seal_ownership import neutral_seal_text, owned_caption

_COUNTRY_NAME_TO_CC: dict[str, str] = {
    v.upper(): k.upper() for k, v in TRADING_COUNTRY_NAMES.items()
}
_CC_EXTRA_ABBREVS: dict[str, tuple[str, ...]] = {
    "AE": ("UAE", "U.A.E.", "AE"),
    "US": ("USA", "US"),
    "GB": ("UK", "GB"),
    "SA": ("SA", "KSA"),
    "KR": ("KR", "KOREA"),
    "CN": ("CN", "P.R.C."),
    "HK": ("HK",),
    "SG": ("SG",),
}


def _format_country_surface(country: str, port_name: str, rng: random.Random | None) -> str:
    """Vary printed OCR country surface (UPPER / Title / ISO-2 abbrev) without mutating canonical targets.

    Targets always store canonical UPPERCASE full English country names (e.g. ``BELGIUM``,
    ``NETHERLANDS``, ``UNITED ARAB EMIRATES``), while real B/Ls frequently print ``ANTWERP, BE``,
    ``JEDDAH, SA``, ``KHALIFA PORT, UAE``, or ``Rotterdam, Netherlands``.
    """
    cty_u = country.strip().upper()
    if not cty_u or rng is None:
        return country.strip()
    cc = _COUNTRY_NAME_TO_CC.get(cty_u, "")
    abbrevs: tuple[str, ...] = _CC_EXTRA_ABBREVS.get(cc, (cc,) if cc else ())
    port_is_mixed = bool(port_name and port_name != port_name.upper())
    roll = rng.random()
    if port_is_mixed:
        if roll < 0.62:
            return cty_u.title()
        if abbrevs and roll < 0.86:
            return rng.choice(abbrevs)
        return cty_u
    if roll < 0.56:
        return cty_u
    if abbrevs and roll < 0.88:
        return rng.choice(abbrevs)
    return cty_u.title()


DEFAULT_PHRASE_BANK_PATH: Path = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "synthesis"
    / "pillar1_carrier_phrase_bank_v2.json"
)


@functools.lru_cache(maxsize=4)
def load_carrier_phrase_bank(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate the donor-free LLM carrier phrase bank JSON (cached)."""
    from document_ocr.synthesis.direct_layout.package_policy import (
        attach_reviewed_package_declarations,
        validate_phrase_bank_packages,
    )

    target = Path(path) if path is not None else DEFAULT_PHRASE_BANK_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"Carrier phrase bank not found at {target}. "
            "Run scripts/generate_pillar1_phrase_bank.py first."
        )
    data = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "box_captions" not in data:
        raise ValueError(f"Malformed carrier phrase bank at {target}")
    validate_phrase_bank_packages(data)
    if target.resolve() == DEFAULT_PHRASE_BANK_PATH.resolve():
        attach_reviewed_package_declarations(data)
    return data


@dataclass(frozen=True, slots=True)
class HtmlTheme:
    """Visual and structural styling specification paired with a Flow `form_style`."""

    name: str
    form_style: str
    body_font: str
    data_font: str
    title_font: str
    accent_color: str
    border_color: str
    header_bg: str
    caption_color: str
    border_width_px: float
    ruled_cells: bool
    vertical_cargo_rules: bool
    horizontal_cargo_rules: bool
    numbered_captions: bool
    banner_inverted: bool
    show_page_frame: bool = True
    tight_gutters: bool = False
    value_font_scale: float = 1.0
    caption_bg: str = "transparent"


# 15 genuinely distinct CSS/structural engines across ruled_grid (6), semi_ruled (5), open_text (4).
# Every monospace/proportional font here is empirically verified zero-O/0-error on scanned PP-OCRv6
# (DejaVu Sans Mono and Noto Sans Mono are strictly forbidden).
THEMES: dict[str, HtmlTheme] = {
    "ruled_grid_classic": HtmlTheme(
        name="ruled_grid_classic",
        form_style="ruled_grid",
        body_font="'Liberation Sans', 'Nimbus Sans', 'DejaVu Sans', sans-serif",
        data_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        title_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        accent_color="#111111",
        border_color="#222222",
        header_bg="#efefef",
        caption_color="#222222",
        border_width_px=0.85,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=False,
        value_font_scale=1.04,
    ),
    "ruled_grid_navy_modern": HtmlTheme(
        name="ruled_grid_navy_modern",
        form_style="ruled_grid",
        body_font="'DejaVu Sans', 'Liberation Sans', sans-serif",
        data_font="'Liberation Sans', 'DejaVu Sans', sans-serif",
        title_font="'DejaVu Sans', 'Liberation Sans', sans-serif",
        accent_color="#163a5f",
        border_color="#3b5978",
        header_bg="#e9eff5",
        caption_color="#163a5f",
        border_width_px=0.85,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=True,
        value_font_scale=1.02,
    ),
    "ruled_grid_monochrome_edifact": HtmlTheme(
        name="ruled_grid_monochrome_edifact",
        form_style="ruled_grid",
        body_font="'Liberation Sans Narrow', 'Nimbus Sans Narrow', sans-serif",
        data_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        title_font="'Liberation Sans', sans-serif",
        accent_color="#000000",
        border_color="#333333",
        header_bg="#f5f5f5",
        caption_color="#333333",
        border_width_px=0.75,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=False,
        numbered_captions=True,
        banner_inverted=False,
        value_font_scale=0.98,
    ),
    "ruled_grid_charcoal_corporate": HtmlTheme(
        name="ruled_grid_charcoal_corporate",
        form_style="ruled_grid",
        body_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        data_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        title_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        accent_color="#1e293b",
        border_color="#475569",
        header_bg="#e2e8f0",
        caption_color="#1e293b",
        border_width_px=0.90,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=True,
        value_font_scale=1.12,
        caption_bg="#f1f5f9",
    ),
    "ruled_grid_emerald_regional": HtmlTheme(
        name="ruled_grid_emerald_regional",
        form_style="ruled_grid",
        body_font="'FreeSans', 'Liberation Sans', sans-serif",
        data_font="'Liberation Sans', 'FreeSans', sans-serif",
        title_font="'FreeSans', 'Liberation Sans', sans-serif",
        accent_color="#115e59",
        border_color="#4b6b68",
        header_bg="#ecfdf5",
        caption_color="#115e59",
        border_width_px=0.75,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=False,
        value_font_scale=1.06,
    ),
    "ruled_grid_typewriter_nimbus": HtmlTheme(
        name="ruled_grid_typewriter_nimbus",
        form_style="ruled_grid",
        body_font="'Nimbus Sans Narrow', 'Liberation Sans Narrow', sans-serif",
        data_font="'Liberation Mono', 'Courier 10 Pitch', monospace",
        title_font="'Liberation Serif', 'Nimbus Roman', serif",
        accent_color="#1c1917",
        border_color="#44403c",
        header_bg="#f5f5f4",
        caption_color="#292524",
        border_width_px=0.70,
        ruled_cells=True,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=False,
        tight_gutters=True,
        value_font_scale=0.96,
    ),
    "semi_ruled_liner": HtmlTheme(
        name="semi_ruled_liner",
        form_style="semi_ruled",
        body_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        data_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        title_font="'Liberation Serif', 'Nimbus Roman', serif",
        accent_color="#1f2937",
        border_color="#6b7280",
        header_bg="#f3f4f6",
        caption_color="#374151",
        border_width_px=0.70,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        value_font_scale=1.05,
    ),
    "semi_ruled_maroon_charter": HtmlTheme(
        name="semi_ruled_maroon_charter",
        form_style="semi_ruled",
        body_font="'Liberation Serif', 'Nimbus Roman', serif",
        data_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        title_font="'Liberation Serif', 'Nimbus Roman', serif",
        accent_color="#6b1d2b",
        border_color="#7c3f49",
        header_bg="#f9eff1",
        caption_color="#6b1d2b",
        border_width_px=0.75,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=True,
        value_font_scale=1.08,
    ),
    "semi_ruled_condensed_tariff": HtmlTheme(
        name="semi_ruled_condensed_tariff",
        form_style="semi_ruled",
        body_font="'Liberation Sans Narrow', 'Nimbus Sans Narrow', sans-serif",
        data_font="'Liberation Sans Narrow', 'Liberation Sans', sans-serif",
        title_font="'Liberation Sans Narrow', 'Liberation Sans', sans-serif",
        accent_color="#111827",
        border_color="#6b7280",
        header_bg="#f3f4f6",
        caption_color="#1f2937",
        border_width_px=0.60,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        tight_gutters=True,
        value_font_scale=1.10,
    ),
    "semi_ruled_ubuntu_digital": HtmlTheme(
        name="semi_ruled_ubuntu_digital",
        form_style="semi_ruled",
        body_font="'DejaVu Sans', 'Liberation Sans', sans-serif",
        data_font="'Liberation Mono', 'Courier 10 Pitch', monospace",
        title_font="'DejaVu Sans', sans-serif",
        accent_color="#0f4c81",
        border_color="#64748b",
        header_bg="#eff6ff",
        caption_color="#0f4c81",
        border_width_px=0.65,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        tight_gutters=True,
        value_font_scale=1.02,
        caption_bg="#f8fafc",
    ),
    "semi_ruled_teal_forwarder": HtmlTheme(
        name="semi_ruled_teal_forwarder",
        form_style="semi_ruled",
        body_font="'FreeSans', 'Nimbus Sans', sans-serif",
        data_font="'FreeSans', 'Liberation Sans', sans-serif",
        title_font="'FreeSans', 'Liberation Sans', sans-serif",
        accent_color="#0e4f5c",
        border_color="#5c7c85",
        header_bg="#eef7f9",
        caption_color="#0e4f5c",
        border_width_px=0.65,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=False,
        value_font_scale=1.12,
    ),
    "open_text_boutique": HtmlTheme(
        name="open_text_boutique",
        form_style="open_text",
        body_font="'Liberation Sans', 'FreeSans', sans-serif",
        data_font="'Liberation Sans', 'DejaVu Sans', sans-serif",
        title_font="'Liberation Serif', 'DejaVu Serif', serif",
        accent_color="#1c2b3a",
        border_color="#94a3b8",
        header_bg="#f8fafc",
        caption_color="#475569",
        border_width_px=0.55,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        value_font_scale=1.06,
    ),
    "open_text_borderless_forwarder": HtmlTheme(
        name="open_text_borderless_forwarder",
        form_style="open_text",
        body_font="'Nimbus Sans', 'FreeSans', sans-serif",
        data_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        title_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        accent_color="#111827",
        border_color="#cbd5e1",
        header_bg="#ffffff",
        caption_color="#334155",
        border_width_px=0.45,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        show_page_frame=False,
        tight_gutters=True,
        value_font_scale=1.14,
    ),
    "open_text_minimal_courier": HtmlTheme(
        name="open_text_minimal_courier",
        form_style="open_text",
        body_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        data_font="'Courier 10 Pitch', 'Nimbus Mono PS', monospace",
        title_font="'Liberation Serif', 'Nimbus Roman', serif",
        accent_color="#18181b",
        border_color="#a1a1aa",
        header_bg="#fafafa",
        caption_color="#3f3f46",
        border_width_px=0.45,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=False,
        numbered_captions=False,
        banner_inverted=False,
        show_page_frame=False,
        tight_gutters=True,
        value_font_scale=0.98,
    ),
    "open_text_modern_saas": HtmlTheme(
        name="open_text_modern_saas",
        form_style="open_text",
        body_font="'DejaVu Sans', 'Nimbus Sans', sans-serif",
        data_font="'Nimbus Sans', 'DejaVu Sans', sans-serif",
        title_font="'DejaVu Sans', 'Liberation Sans', sans-serif",
        accent_color="#1d3557",
        border_color="#94a3b8",
        header_bg="#f1f5f9",
        caption_color="#1d3557",
        border_width_px=0.55,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=True,
        show_page_frame=False,
        value_font_scale=1.10,
    ),
    "ruled_grid_nordic_slate": HtmlTheme(
        name="ruled_grid_nordic_slate",
        form_style="ruled_grid",
        body_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        data_font="'Liberation Sans', 'FreeSans', sans-serif",
        title_font="'Liberation Sans', sans-serif",
        accent_color="#334155",
        border_color="#64748b",
        header_bg="#f1f5f9",
        caption_color="#0f172a",
        border_width_px=0.80,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=False,
        numbered_captions=False,
        banner_inverted=False,
        caption_bg="#e2e8f0",
        value_font_scale=1.04,
    ),
    "ruled_grid_mediterranean_cobalt": HtmlTheme(
        name="ruled_grid_mediterranean_cobalt",
        form_style="ruled_grid",
        body_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        data_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        title_font="'Liberation Serif', 'Nimbus Roman', serif",
        accent_color="#1e3a8a",
        border_color="#3b5998",
        header_bg="#eff6ff",
        caption_color="#1e3a8a",
        border_width_px=0.85,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=True,
        value_font_scale=1.08,
    ),
    "ruled_grid_asian_compact_manifest": HtmlTheme(
        name="ruled_grid_asian_compact_manifest",
        form_style="ruled_grid",
        body_font="'Liberation Sans Narrow', 'Nimbus Sans Narrow', sans-serif",
        data_font="'Liberation Sans Narrow', 'Liberation Sans', sans-serif",
        title_font="'Liberation Sans', sans-serif",
        accent_color="#14532d",
        border_color="#4b5563",
        header_bg="#f0fdf4",
        caption_color="#14532d",
        border_width_px=0.65,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=False,
        tight_gutters=True,
        value_font_scale=0.97,
    ),
    "ruled_grid_amber_industrial": HtmlTheme(
        name="ruled_grid_amber_industrial",
        form_style="ruled_grid",
        body_font="'FreeSans', 'Liberation Sans', sans-serif",
        data_font="'Liberation Sans', 'FreeSans', sans-serif",
        title_font="'Liberation Sans', sans-serif",
        accent_color="#78350f",
        border_color="#57534e",
        header_bg="#fef3c7",
        caption_color="#78350f",
        border_width_px=0.80,
        ruled_cells=True,
        vertical_cargo_rules=True,
        horizontal_cargo_rules=False,
        numbered_captions=False,
        banner_inverted=False,
        value_font_scale=1.00,
    ),
    "semi_ruled_swiss_clean": HtmlTheme(
        name="semi_ruled_swiss_clean",
        form_style="semi_ruled",
        body_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        data_font="'Liberation Sans', 'FreeSans', sans-serif",
        title_font="'Liberation Sans', sans-serif",
        accent_color="#0f172a",
        border_color="#94a3b8",
        header_bg="#f8fafc",
        caption_color="#334155",
        border_width_px=0.55,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        tight_gutters=True,
        value_font_scale=1.09,
    ),
    "semi_ruled_crimson_express": HtmlTheme(
        name="semi_ruled_crimson_express",
        form_style="semi_ruled",
        body_font="'Nimbus Sans', 'FreeSans', sans-serif",
        data_font="'Liberation Sans', 'Nimbus Sans', sans-serif",
        title_font="'Nimbus Sans', sans-serif",
        accent_color="#991b1b",
        border_color="#7f1d1d",
        header_bg="#fef2f2",
        caption_color="#991b1b",
        border_width_px=0.70,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=True,
        banner_inverted=True,
        value_font_scale=1.06,
    ),
    "semi_ruled_olive_maritime": HtmlTheme(
        name="semi_ruled_olive_maritime",
        form_style="semi_ruled",
        body_font="'Liberation Serif', 'Nimbus Roman', serif",
        data_font="'Liberation Sans', 'DejaVu Sans', sans-serif",
        title_font="'Liberation Serif', 'Nimbus Roman', serif",
        accent_color="#365314",
        border_color="#6b7280",
        header_bg="#f7fee7",
        caption_color="#365314",
        border_width_px=0.65,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        value_font_scale=1.04,
    ),
    "open_text_scandinavian_waybill": HtmlTheme(
        name="open_text_scandinavian_waybill",
        form_style="open_text",
        body_font="'DejaVu Sans', 'Liberation Sans', sans-serif",
        data_font="'Liberation Sans', 'DejaVu Sans', sans-serif",
        title_font="'DejaVu Sans', sans-serif",
        accent_color="#0c4a6e",
        border_color="#cbd5e1",
        header_bg="#f0f9ff",
        caption_color="#0369a1",
        border_width_px=0.45,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=True,
        numbered_captions=False,
        banner_inverted=False,
        show_page_frame=False,
        caption_bg="#f8fafc",
        value_font_scale=1.08,
    ),
    "open_text_dense_nvocc": HtmlTheme(
        name="open_text_dense_nvocc",
        form_style="open_text",
        body_font="'Liberation Sans Narrow', 'Nimbus Sans Narrow', sans-serif",
        data_font="'Nimbus Sans', 'Liberation Sans', sans-serif",
        title_font="'Liberation Sans Narrow', sans-serif",
        accent_color="#312e81",
        border_color="#9ca3af",
        header_bg="#eef2ff",
        caption_color="#312e81",
        border_width_px=0.50,
        ruled_cells=False,
        vertical_cargo_rules=False,
        horizontal_cargo_rules=False,
        numbered_captions=True,
        banner_inverted=False,
        show_page_frame=False,
        tight_gutters=True,
        value_font_scale=1.03,
    ),
}

# The R35 annotation contract distinguishes a multimodal *document*
# from an ocean bill offering combined transport. Never sample one as
# evidence for the other. Preserve capitalization and hyphen alternatives.
_MULTIMODAL_TITLES = (
    "MULTIMODAL TRANSPORT DOCUMENT",
    "MULTI-MODAL TRANSPORT DOCUMENT",
    "Multimodal Transport Document",
)

_SHORT_DOCUMENT_TITLES: dict[str, tuple[str, ...]] = {
    "BILL_OF_LADING": (
        "BILL OF LADING",
        "OCEAN BILL OF LADING",
        "COMBINED TRANSPORT BILL OF LADING",
    ),
    "SEA_WAYBILL": ("SEA WAYBILL", "NON-NEGOTIABLE SEA WAYBILL", "WAYBILL", "EXPRESS SEA WAYBILL"),
    "HOUSE_BILL_OF_LADING": ("HOUSE BILL OF LADING",),
    "MASTER_BILL_OF_LADING": ("MASTER BILL OF LADING",),
    "MULTIMODAL_TRANSPORT_DOCUMENT": _MULTIMODAL_TITLES,
}

_LONG_DOCUMENT_TITLES: dict[str, tuple[str, ...]] = {
    "BILL_OF_LADING": (
        "BILL OF LADING",
        "OCEAN BILL OF LADING",
        "BILL OF LADING FOR OCEAN TRANSPORT OR MULTIMODAL TRANSPORT",
        "PORT TO PORT OR COMBINED TRANSPORT BILL OF LADING",
        "COMBINED TRANSPORT BILL OF LADING",
        "BILL OF LADING FOR PORT TO PORT OR COMBINED TRANSPORT",
    ),
    "SEA_WAYBILL": (
        "SEA WAYBILL",
        "NON-NEGOTIABLE SEA WAYBILL",
        "NON-NEGOTIABLE WAYBILL",
        "EXPRESS SEA WAYBILL",
        "WAYBILL",
    ),
    "HOUSE_BILL_OF_LADING": (
        "HOUSE BILL OF LADING",
        "NON-NEGOTIABLE HOUSE BILL OF LADING",
    ),
    "MASTER_BILL_OF_LADING": ("MASTER BILL OF LADING", "MASTER OCEAN BILL OF LADING"),
    "MULTIMODAL_TRANSPORT_DOCUMENT": (*_MULTIMODAL_TITLES, "Multi-Modal Transport Document"),
}

_ID_TYPE_CAPTIONS: dict[str, tuple[str, ...]] = {
    "VALUE_ADDED_TAX_NUMBER": ("VAT NO.", "VAT ID", "VAT NUMBER", "VAT REG.", "VAT#", "VAT"),
    "TAX_REGISTRATION_NUMBER": ("TRN", "TAX REG. NO.", "TAX REGISTRATION NO."),
    "TAX_IDENTIFICATION_NUMBER": (
        "TAX ID",
        "TAXID",
        "TIN",
        "TAX NO.",
        "TAX NUMBER",
        "TAXATION NUMBER",
        "TAX",
    ),
    "UNIFIED_SOCIAL_CREDIT_CODE": (
        "USCI",
        "USCI CODE",
        "USCC",
        "UNIFIED SOCIAL CREDIT CODE",
        "CHINA USCC",
        "UNIFIED SOCIAL CREDIT NO.",
    ),
    "ECONOMIC_OPERATOR_REGISTRATION_NUMBER": ("EORI", "EORI NO.", "EORINUMBER"),
    "IMPORTER_EXPORTER_REGISTRATION_NUMBER": (
        "EXPORTER REGISTRATION NUMBER",
        "FOREIGN EXPORTER ID",
        "EXPORTER ID",
        "EXP ID",
        "ERN NO",
        "EG EXP REG#",
        "EXPORTER NUMBER",
        "IMPORTER ID",
        "IMP ID",
        "ID#",
        "IEC NO.",
        "IEC CODE.",
        "IEC -",
    ),
    "COMMERCIAL_REGISTRATION_NUMBER": (
        "C.R. NO.",
        "CR NO.",
        "TRADE LICENSE",
        "ENTERPRISE CODE",
        "COMMERCIAL REG.",
        "COMMERCIAL REGISTRATION NUMBER",
        "COC NUMBER",
        "COC NO.",
        "CRN",
        "COMMERCIAL REG. NO.",
        "SIRET",
        "R.C.S.",
    ),
    # A bare ID after an IMPORTER or EXPORTER prefix denotes a trader
    # registration under R35. A natural person's ID must remain explicit.
    "NATIONAL_IDENTITY_NUMBER": ("EMIRATES ID", "NATIONAL ID", "NATIONAL ID NO."),
    "PASSPORT_NUMBER": ("PASSPORT NO.", "PASSPORT"),
    "OTHER_PARTY_IDENTIFIER": PARTY_ID_CAPTIONS,
}

_COUNTRY_TAX_CAPTIONS: dict[tuple[str, str], tuple[str, ...]] = {
    ("BRAZIL", "TAX_IDENTIFICATION_NUMBER"): ("CNPJ", "CNPJ/CPF"),
    ("AUSTRALIA", "TAX_IDENTIFICATION_NUMBER"): ("ABN", "TAX ID"),
    ("UNITED STATES", "TAX_IDENTIFICATION_NUMBER"): ("EIN", "TAX ID"),
    ("TURKEY", "TAX_IDENTIFICATION_NUMBER"): ("TAX ID", "VKN", "TAX NO."),
    ("TURKEY", "VALUE_ADDED_TAX_NUMBER"): ("VAT NO.", "VAT", "VAT ID", "VAT NUMBER"),
    ("TURKEY", "COMMERCIAL_REGISTRATION_NUMBER"): ("MERSIS NO.", "CR NO.", "TRADE REG. NO."),
    ("TURKEY", "IMPORTER_EXPORTER_REGISTRATION_NUMBER"): (
        "EXPORTER ID",
        "FOREIGN EXPORTER ID",
        "EXPORTER REGISTRATION NUMBER",
    ),
    ("SPAIN", "TAX_IDENTIFICATION_NUMBER"): ("CIF", "NIF", "TAX ID"),
    ("CHILE", "TAX_IDENTIFICATION_NUMBER"): ("RUT", "TAX ID"),
    ("EGYPT", "TAX_IDENTIFICATION_NUMBER"): (
        "TAX ID",
        "TAXID",
        "EGYPT TAX CODE",
        "IMPORTER TAXATION NUMBER",
        "TAXATION NUMBER",
        "TAX NO.",
        "TAX",
        "TAX ID NO.",
    ),
    ("EGYPT", "VALUE_ADDED_TAX_NUMBER"): (
        "VAT NO.",
        "EGYPTIAN IMPORTER VAT NUMBER",
        "VAT ID",
        "VAT NUMBER",
    ),
    ("INDIA", "TAX_REGISTRATION_NUMBER"): ("GSTIN", "GSTIN/UIN", "GST NO.", "TAX REG. NO."),
    ("INDIA", "VALUE_ADDED_TAX_NUMBER"): ("VAT NO.", "VAT REG. NO."),
    ("INDIA", "TAX_IDENTIFICATION_NUMBER"): ("PAN", "PAN NO.", "TAX ID", "TIN"),
    ("UNITED ARAB EMIRATES", "TAX_REGISTRATION_NUMBER"): ("TRN", "TRN NO.", "TAX REG. NO."),
    ("UNITED ARAB EMIRATES", "VALUE_ADDED_TAX_NUMBER"): ("VAT NO.", "VAT NUMBER", "VAT ID"),
    ("UNITED ARAB EMIRATES", "TAX_IDENTIFICATION_NUMBER"): ("TAX ID", "TAX NO.", "TIN"),
    ("INDIA", "IMPORTER_EXPORTER_REGISTRATION_NUMBER"): (
        "EXPORTER REGISTRATION NUMBER",
        "FOREIGN EXPORTER ID",
        "IEC NO.",
        "IEC CODE.",
        "IEC -",
        "EXPORTER IEC",
        "EXPORTER ID",
        "EXP ID",
    ),
    ("CHINA", "UNIFIED_SOCIAL_CREDIT_CODE"): (
        "USCI",
        "USCI CODE",
        "USCC",
        "UNIFIED SOCIAL CREDIT CODE",
        "CHINA USCC",
        "UNIFIED SOCIAL CREDIT NO.",
    ),
}

# v30 BUGFIX: Complete 9/9 HazardCategoryV7 enum -> IMDG numeric class map (fixes Class 5 & Class 9 raw-enum leaks!)
V30_DG_HC_MAP: dict[str, str] = {
    "EXPLOSIVES": "1",
    "GASES": "2",
    "FLAMMABLE_LIQUIDS": "3",
    "FLAMMABLE_SOLIDS": "4",
    "OXIDIZING_SUBSTANCES_AND_ORGANIC_PEROXIDES": "5",
    "TOXIC_AND_INFECTIOUS_SUBSTANCES": "6",
    "RADIOACTIVE_MATERIAL": "7",
    "CORROSIVE_SUBSTANCES": "8",
    "MISCELLANEOUS_DANGEROUS_SUBSTANCES_AND_ARTICLES": "9",
}

# Real-Train-600 calibrated weighted container size/type surface pools:
# Covers universal ISO height notations (`40 DRY 9'6`, `40 REEF 9'6`, `40'X9'6"`, `20 DRY 8'6`,
# `40 DRY 8'6`), standard carrier codes (`40HC`, `40HQ`, `20GP`, `20' DRY VAN`, `20'DC`, `40'DC`,
# `40' DRY HI-CUBE`), and dials rare ISO 6346 codes (`45G1`/`22G1`/`42G1`) down from 25% -> ~2-4%
# matching Real-Train-600 (0.5%)!
_SIZE_TYPE_WEIGHTED_SURFACES: dict[tuple[str | None, str | None], tuple[tuple[str, float], ...]] = {
    ("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): (
        ("20GP", 0.18),
        ("20'DV", 0.13),
        ("20' DRY VAN", 0.13),
        ("20 DRY 8'6", 0.13),
        ("20'DC", 0.11),
        ("20' DRY", 0.10),
        ("20ST", 0.09),
        ("20'GP", 0.06),
        ("22G0", 0.03),
        ("22G1", 0.02),
        ("20'X8'6\" DRY", 0.02),
    ),
    ("TWENTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): (
        ("20'HC", 0.50),
        ("20 DRY 9'6", 0.30),
        ("20' HIGH CUBE", 0.15),
        ("25G1", 0.05),
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): (
        ("40GP", 0.18),
        ("40'DV", 0.15),
        ("40'DC", 0.15),
        ("40' DRY", 0.15),
        ("40 DRY 8'6", 0.15),
        ("40ST", 0.09),
        ("40' DRY VAN", 0.07),
        ("42G0", 0.02),
        ("42G1", 0.02),
        ("40'X8'6\" DRY", 0.02),
    ),
    ("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): (
        ("40HC", 0.22),
        ("40 DRY 9'6", 0.20),
        ("40'HC", 0.13),
        ("40' HIGH CUBE", 0.10),
        ("40HQ", 0.10),
        ("40'HQ", 0.06),
        ("40' DRY HI-CUBE", 0.06),
        ("40 HC", 0.06),
        ("40'X9'6\" HIGH CUBE", 0.05),
        ("45G1", 0.02),
    ),
    ("FORTY_FIVE_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): (
        ("45'HC", 0.30),
        ("45HC", 0.28),
        ("45' HIGH CUBE", 0.16),
        ("45HQ", 0.14),
        ("45 DRY 9'6", 0.08),
        ("L5G1", 0.04),
    ),
    ("FORTY_FOOT_HIGH_CUBE", "REFRIGERATED"): (
        ("40 REEF 9'6", 0.24),
        ("40'RH", 0.20),
        ("40' HC REEFER", 0.18),
        ("40HR", 0.14),
        ("40'RQ", 0.10),
        ("40'X9'6\" REEFER", 0.10),
        ("45R0", 0.04),
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED"): (
        ("40'RF", 0.36),
        ("40' REEFER", 0.30),
        ("40 REEF 8'6", 0.26),
        ("42R0", 0.08),
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED"): (
        ("20'RF", 0.40),
        ("20' REEFER", 0.32),
        ("20 REEF 8'6", 0.20),
        ("22R0", 0.08),
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): (
        ("40'OT", 0.45),
        ("40' OPEN TOP", 0.45),
        ("42U1", 0.10),
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): (
        ("20'OT", 0.45),
        ("20' OPEN TOP", 0.45),
        ("22U1", 0.10),
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM"): (
        ("40'FR", 0.45),
        ("40' FLAT RACK", 0.45),
        ("42P0", 0.10),
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM_COLLAPSIBLE"): (
        ("40' COLLAPSIBLE FLAT RACK", 0.55),
        ("40' CFR", 0.30),
        ("42P3", 0.15),
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "DRY_BULK"): (
        ("20' BULK CONTAINER", 0.50),
        ("20' DRY BULK", 0.35),
        ("22B0", 0.15),
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "VENTILATED_GENERAL_PURPOSE"): (
        ("20' VENTILATED", 0.50),
        ("20'VH", 0.35),
        ("22V0", 0.15),
    ),
    ("FORTY_FOOT_HIGH_CUBE", "INSULATED"): (
        ("40'HC INSULATED", 0.55),
        ("45H6", 0.30),
        ("45H5", 0.15),
    ),
    ("FORTY_FOOT_STANDARD_HEIGHT", "INSULATED"): (
        ("40' INSULATED", 0.55),
        ("40'HI", 0.30),
        ("42H5", 0.15),
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "INSULATED"): (
        ("20' INSULATED", 0.55),
        ("20'HI", 0.30),
        ("22H5", 0.15),
    ),
    ("TWENTY_FOOT_STANDARD_HEIGHT", "PRESSURIZED_TANK"): (
        ("20'TK", 0.40),
        ("20' ISO TANK", 0.50),
        ("22KL", 0.10),
    ),
}

_SIZE_TYPE_SURFACES: dict[tuple[str | None, str | None], tuple[str, ...]] = {
    k: tuple(s for s, _ in v) for k, v in _SIZE_TYPE_WEIGHTED_SURFACES.items()
}

_UNIT_SURFACES: dict[str, tuple[str, ...]] = {
    "kilogram": ("KGS", "KGS", "KGS", "KGS", "KG"),
    "metric_tonne": ("MT", "MT", "MT", "M.T.", "TONNES", "TON", "TONS"),
    "pound": ("LBS", "LB"),
    "cubic_metre": ("CBM", "CBM", "CBM", "CBM", "M3"),
}

_ORIGIN_HANDOVER_SHORT: dict[str, str] = {
    "CONTAINER_YARD": "CY",
    "CONTAINER_FREIGHT_STATION": "CFS",
    "DOOR": "DOOR",
    "PORT": "PORT",
    "PIER": "PIER",
    "RAIL_RAMP": "RAMP",
    "FREE_IN": "FI",
}

_DEST_HANDOVER_SHORT: dict[str, str] = {
    "CONTAINER_YARD": "CY",
    "CONTAINER_FREIGHT_STATION": "CFS",
    "DOOR": "DOOR",
    "PORT": "PORT",
    "PIER": "PIER",
    "RAIL_RAMP": "RAMP",
    "FREE_OUT": "FO",
}

_LOAD_MODE_SHORT: dict[str, str] = {
    "FULL_CONTAINER_LOAD": "FCL/FCL",
    "LESS_THAN_CONTAINER_LOAD": "LCL/LCL",
    "FCL_TO_LCL": "FCL/LCL",
    "LCL_TO_FCL": "LCL/FCL",
    "BREAKBULK": "BREAKBULK",
}

_NUM_WORDS: dict[int, str] = {0: "ZERO", 1: "ONE", 2: "TWO", 3: "THREE", 4: "FOUR", 5: "FIVE"}

_SYNTHETIC_LEGAL_CLAUSES: tuple[tuple[str, str], ...] = (
    (
        "1. DEFINITIONS",
        'In this transport contract, "Carrier" means the maritime undertaking issuing this document; '
        '"Merchant" includes the Shipper, Holder, Consignee, Receiver of the Goods, and any Person '
        'owning or entitled to possession of the "Goods" or acting on behalf of any such Person.',
    ),
    (
        "2. CARRIER TARIFF",
        "The provisions of the Carrier's applicable tariff are incorporated herein. Copies of "
        "relevant tariff rules may be obtained from the Carrier or its authorized booking office "
        "upon written request. In the event of conflict, this transport document prevails.",
    ),
    (
        "3. SUB-CONTRACTING & INDEMNITY",
        "The Carrier shall be entitled to sub-contract on any terms the whole or any part of the "
        "carriage, loading, unloading, storing, warehousing, and handling of the Goods, and every "
        "sub-contractor shall benefit from all defenses and limitations available to the Carrier.",
    ),
    (
        "4. CARRIER RESPONSIBILITY",
        "Where carriage is port-to-port, liability of the Carrier for loss of or damage to the "
        "Goods occurring between loading onto and discharge from the ocean vessel shall be "
        "governed by the Hague-Visby Rules where compulsorily applicable by law.",
    ),
    (
        "5. PACKAGE LIMITATION",
        "Unless a higher value has been declared in writing prior to shipment and ad valorem "
        "freight paid, Carrier liability shall in no event exceed USD 500 per package or customary "
        "freight unit, or 2 SDR per kilogram of gross weight of goods lost or damaged.",
    ),
    (
        "6. MERCHANT PACKED CONTAINERS",
        "If a container has not been packed by the Carrier, this document is a receipt only for "
        "the number of containers stated as received. The Carrier makes no representation as to "
        "the weight, contents, measure, quantity, quality, or condition of the Goods inside.",
    ),
    (
        "7. VERIFIED GROSS MASS (VGM)",
        "Merchant warrants timely submission of accurate Verified Gross Mass (VGM) pursuant to "
        "SOLAS Chapter VI prior to vessel cut-off. Any discrepancy between the Verified Gross Mass "
        "(VGM) sent to the Carrier and actual scale weight shall be solely for Merchant's account.",
    ),
    (
        "8. INSPECTION & CUSTOMS COMPLIANCE",
        "The Carrier or any governmental or customs authority shall be entitled, without notice "
        "to the Merchant, to open any container or package to inspect, weigh, or verify contents. "
        "All customs fines, inspection charges, and delays remain strictly for Merchant's account.",
    ),
    (
        "9. FREIGHT & LIEN",
        "Full freight to destination shall be deemed completely earned upon receipt of the Goods "
        "by the Carrier and paid without offset or deduction. The Carrier shall have a general "
        "lien on the Goods and any documents relating thereto for all sums payable under this "
        "contract.",
    ),
    (
        "10. EMPTY CONTAINER RETURN & DETENTION",
        "The Merchant is responsible for returning any empty container, with interior clean, dry, "
        "odor-free, and free of dunnage or labels, to the Carrier's designated depot within free "
        "time allowed. All detention, demurrage, and cleaning costs accrue to Receiver's account.",
    ),
    (
        "11. METHODS & ROUTES OF CARRIAGE",
        "The Carrier may at any time and without notice use any vessel, transship, land, store "
        "afloat or ashore, proceed by any route whether customary or not, and comply with any "
        "orders or directions given by any port authority or government agency.",
    ),
    (
        "12. DECK CARGO LIBERTIES (CLAUSE 18)",
        "Goods of any description, whether containerized or not, may be stowed on deck or under "
        "deck without notice to the Merchant, and the Carrier retains full liberties in respect of "
        "on deck stowage (see clause 18) subject to applicable statutory limits.",
    ),
    (
        "13. TEMPERATURE CONTROLLED CARGO",
        "Merchant undertakes not to tender goods requiring refrigeration without giving written "
        "notice of nature and exact setpoint prior to receipt. Carrier does not warrant that "
        "thermograph equipment will correct pre-existing product temperature deviations.",
    ),
    (
        "14. DANGEROUS & HAZARDOUS GOODS",
        "Goods of an inflammable, explosive, corrosive, radioactive, or otherwise dangerous nature "
        "shall not be tendered without prior written consent and full IMDG Code compliance, proper "
        "marking, placarding, and certified Dangerous Goods Declaration.",
    ),
    (
        "15. NOTIFICATION & DELIVERY",
        "Any mention of parties to be notified is solely for information of the Carrier; failure "
        "to give notification shall not involve Carrier liability. Goods not collected within free "
        "port storage days may be unstuffed and stored at Merchant's exclusive risk and expense.",
    ),
    (
        "16. GENERAL AVERAGE & NEW JASON CLAUSE",
        "General Average shall be adjusted, stated, and settled according to York-Antwerp Rules "
        "at any port or place at Carrier's option. In the event of accident, danger, or disaster, "
        "Merchant shall contribute with Carrier in General Average.",
    ),
    (
        "17. BOTH-TO-BLAME COLLISION",
        "If the vessel comes into collision with another ship as a result of negligence of the "
        "other ship and any act, neglect, or default in navigation, Merchant will indemnify "
        "Carrier against all loss or liability to the other or non-carrying ship.",
    ),
    (
        "18. LAW & JURISDICTION",
        "Except as otherwise mandatorily provided by statute at port of loading or discharge, all "
        "disputes arising under or in connection with this transport contract shall be determined "
        "exclusively by the competent maritime courts at the Carrier's principal place of "
        "business.",
    ),
)

# Zones whose content must ALWAYS be left-aligned like authentic B/L forms.
_FORCE_LEFT_SLOTS: frozenset[str] = frozenset(
    {
        "shipper",
        "consignee",
        "notify",
        "forwarding_agent",
        "delivery_agent",
        "cargo_body",
        "vessel_voyage",
        "pre_carriage",
        "place_of_receipt",
        "port_of_loading",
        "port_of_discharge",
        "place_of_delivery",
        "freight_terms",
        "declared_totals",
        "place_of_issue",
        "issue_sob_date",
        "signature_stamp",
    }
)

# Authentic UN Layout Key (UNLK) standard maritime form captions (calibrated to REAL-749 Zipfian leaders!)
_UNLK_STANDARD_CAPTIONS: dict[str, tuple[str, ...]] = {
    "shipper": ("SHIPPER", "SHIPPER (NAME AND ADDRESS)", "SHIPPER / CONSIGNOR"),
    "consignee": ("CONSIGNEE", 'CONSIGNEE (IF "TO ORDER" SO INDICATE)'),
    "notify": (
        "NOTIFY PARTY",
        "NOTIFY PARTY (SEE CLAUSE 22)",
        "NOTIFY PARTY (NO CLAIM SHALL ATTACH FOR FAILURE TO NOTIFY)",
    ),
    "bl_number": ("B/L NO.", "BILL OF LADING NO.", "DOCUMENT NO."),
    "booking_export_ref": ("BOOKING NO.", "EXPORT REFERENCES", "BOOKING / REFERENCE NO."),
    "forwarding_agent": ("FORWARDING AGENT", "FORWARDING AGENT - REFERENCES"),
    "delivery_agent": (
        "FOR DELIVERY OF GOODS PLEASE APPLY TO",
        "DELIVERY AGENT",
        "APPLY FOR DELIVERY TO",
    ),
    "pre_carriage": (
        "PRE-CARRIAGE BY",
        "INITIAL CARRIAGE",
        "INLAND ROUTING",
        "FEEDER VESSEL",
        "COMBINED TRANSPORT PRE-CARRIER",
        "ON-CARRIAGE / FEEDER",
    ),
    "vessel_voyage": ("VESSEL", "OCEAN VESSEL", "VESSEL AND VOYAGE NO.", "VOYAGE NO."),
    "place_of_receipt": ("PLACE OF RECEIPT", "PLACE OF RECEIPT (COMBINED TRANSPORT)"),
    "port_of_loading": ("PORT OF LOADING",),
    "port_of_discharge": ("PORT OF DISCHARGE",),
    "place_of_delivery": ("PLACE OF DELIVERY", "PLACE OF DELIVERY (COMBINED TRANSPORT)"),
    "place_of_issue": ("PLACE AND DATE OF ISSUE",),
    "issue_sob_date": ("SHIPPED ON BOARD", "LADEN ON BOARD", "SHIPPED ON BOARD DATE"),
    "signature_stamp": (
        "SIGNATURE",
        "AUTHORIZED SIGNATURE",
        "CARRIER SIGNATURE",
        "SIGNED FOR THE CARRIER",
        "ISSUING OFFICE SIGNATURE",
    ),
}

# Slots that should NEVER collapse caption+value into one inline string (real B/Ls stack caption above).
_NO_INLINE_CAP_SLOTS: frozenset[str] = frozenset(
    {
        "bl_number",
        "booking_export_ref",
        "pre_carriage",
        "vessel_voyage",
        "place_of_receipt",
        "port_of_loading",
        "port_of_discharge",
        "place_of_delivery",
        "place_of_issue",
        "issue_sob_date",
        "freight_terms",
        "declared_totals",
    }
)

_SEA_WAYBILL_WITNESS_CLAUSES: tuple[str, ...] = (
    # Authentic real-B/L witness wording (including standard "the total number of containers or other
    # packages or units" & "In accepting this Bill of Lading, the Merchant expressly accepts and agrees...")
    (
        "RECEIVED by the Carrier in apparent good order and condition unless otherwise stated "
        "herein, the total number of containers or other packages or units enumerated below, to "
        "be carried subject to all terms of this non-negotiable Sea Waybill. Delivery of the "
        "Goods shall be made to the named Consignee without surrender of an original document."
    ),
    (
        "SHIPPED ON BOARD in apparent good order and condition unless otherwise indicated herein. "
        "In accepting this Sea Waybill, the Merchant expressly accepts and agrees to all its "
        "stipulations, exceptions and conditions, whether printed or stamped on the front or "
        "reverse side hereof; cargo release is authorized directly to the named Consignee."
    ),
    (
        "RECEIVED by the Carrier from the Shipper for carriage to the Port of Discharge or Place "
        "of Delivery subject to applicable standard Sea Waybill conditions. No negotiable "
        "originals are issued; delivery is granted to the named Consignee without surrender."
    ),
    (
        "RECEIVED IN APPARENT GOOD ORDER AND CONDITION for ocean or multimodal carriage under "
        "express release Sea Waybill terms. This non-negotiable instrument conveys no title by "
        "endorsement and authorizes release directly to the Consignee named above."
    ),
    (
        "CARRIER ACKNOWLEDGES RECEIPT of the containers or packages stated above under the "
        "terms of this non-negotiable Sea Waybill. Freight payable per contract; delivery to the "
        "named Consignee does not require presentation of an endorsed original."
    ),
    (
        "RECEIVED FOR SHIPMENT subject to the Carrier's standard Waybill Conditions and Hague-"
        "Visby Rules where mandatorily applicable. Issued as a non-negotiable Sea Waybill with "
        "zero originals; surrender of hard-copy documents is waived for destination release."
    ),
)

_NON_NEG_CLAUSE_RE = re.compile(
    r"\b(?:SEA\s*WAYBILL|NON[- ]NEGOTIABLE\s+(?:WAYBILL|BILL)|EXPRESS\s+RELEASE\s+WAYBILL|WAYBILL)\b",
    re.IGNORECASE,
)
_ORIG_SURRENDER_CLAUSE_RE = re.compile(
    r"\b(?:SURRENDER\s+OF\s+ORIGINALS?|ORIGINAL\s+BILLS?|ENDORSED\s+ORIGINAL|"
    r"THREE\s+ORIGINALS?|DUPLICATE\s+OR\s+TRIPLICATE\s+ORIGINALS?|NEGOTIABLE\s+BILL)\b",
    re.IGNORECASE,
)
_MIDPAGE_CARGO_HDR_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"PARTICULARS\s+(?:FURNISHED|DECLARED)\s+BY", re.IGNORECASE),
        "DETAILS SUPPLIED BY",
    ),
    (re.compile(r"MARKS\s*(?:&|AND)\s*NO(?:S|\.|MBERS?)?", re.IGNORECASE), "SHIPPING MARKS"),
    (re.compile(r"DESCRIPTION\s+OF\s+(?:GOODS|PACKAGES)", re.IGNORECASE), "CARGO SPECIFICATION"),
    (re.compile(r"KIND\s+OF\s+PACKAGES", re.IGNORECASE), "PACKING TYPE"),
)
_NUM_ORIG_WORDS: dict[int, str] = {1: "ONE", 2: "TWO", 3: "THREE", 4: "FOUR", 5: "FIVE"}

# Authentic mixed-case parenthetical captions common on real maritime B/Ls (Maersk/MSC/CMA/COSCO/NVOCC)
_MIXED_HINT_CAPTIONS: dict[str, tuple[str, ...]] = {
    "shipper": (
        "Shipper (Name and full address)",
        "Shipper (Name and Address)",
        "Shipper",
    ),
    "consignee": (
        'Consignee (if "To Order" so indicate)',
        'Consignee (Negotiable only if consigned "To Order")',
        "Consignee",
    ),
    "notify": (
        "Notify Party (No claim shall attach for failure to notify)",
        "Notify Party (see clause 22)",
        "Notify Party (It is agreed that no responsibility shall attach to Carrier)",
    ),
    "bl_number": ("B/L No.", "Bill of Lading No.", "Document No."),
    "booking_export_ref": ("Booking No.", "Export References", "Booking / Reference No."),
    "forwarding_agent": ("Forwarding Agent - References", "Export Agent / FMC No."),
    "delivery_agent": (
        "For delivery of goods please apply to:",
        "Delivery Agent / Destination Office",
        "Apply for Delivery to:",
        "Destination Office",
        "Discharge Port Agent:",
        "Port of Discharge Agent Address",
        "Agent at Destination:",
        "Details of the Agent at P.O.D.",
        "For delivery please contact",
        "For release of cargo contact",
        "Delivery Agent Name & Address",
        "Carrier's Agent at Port of Discharge",
    ),
    "pre_carriage": ("Pre-carriage by", "Pre-Carriage by"),
    "place_of_receipt": ("Place of Receipt", "Place of Receipt (Combined Transport)"),
    "vessel_voyage": ("Ocean Vessel / Voyage No.", "Vessel and Voyage No."),
    "port_of_loading": ("Port of Loading", "Port of Loading (Combined Transport)"),
    "port_of_discharge": ("Port of Discharge", "Port of Discharge (Combined Transport)"),
    "place_of_delivery": ("Place of Delivery", "Place of Delivery (Combined Transport)"),
    "freight_terms": ("Freight & Charges", "Freight Payable at", "Payable at"),
    "declared_totals": (
        "Number of Original Bs/L",
        "Total Number of Containers or Packages (in words)",
    ),
    "place_of_issue": ("Place and date of issue", "Place and Date of Issue"),
    "issue_sob_date": ("Shipped on Board", "Shipped on Board Date", "Laden on Board"),
    "signature_stamp": ("Signed for the Carrier", "Signed by or on behalf of Carrier"),
}

_DA_HEADINGS_POOL: tuple[str, ...] = (
    "FOR DELIVERY OF GOODS PLEASE APPLY TO",
    "DELIVERY AGENT / DESTINATION OFFICE",
    "DELIVERY AGENT",
    "DESTINATION AGENT",
    "FOR RELEASE OF CARGO PLEASE APPLY TO",
    "DESTINATION OFFICE",
    "DISCHARGE PORT AGENT",
    "PORT OF DISCHARGE AGENT ADDRESS",
    "AGENT AT DESTINATION",
    "DETAILS OF THE AGENT AT P.O.D.",
    "AGENT AT PORT OF DISCHARGE",
    "FOR DELIVERY PLEASE CONTACT",
    "FOR RELEASE OF CARGO CONTACT",
    "DELIVERY AGENT NAME & ADDRESS",
    "CARRIER'S AGENT AT PORT OF DISCHARGE",
    "APPLY FOR DELIVERY TO",
)

_EXPORT_REF_BOX_CAPTIONS: tuple[str, ...] = (
    "Export References & Routing",
    "Routing Instructions",
    "Point and Country of Origin",
    "Domestic Routing / Export Instructions",
    "Contract & Service Terms",
    "Carrier Routing Reference",
    "Routing & Haulage Instructions",
    "Forwarding Notes & References",
)

_RECEIPT_BOX_CAPTIONS: tuple[str, ...] = (
    "Carrier Receipt & Contract Clause",
    "Received for Shipment - Terms",
    "Bill of Lading Contract Notice",
    "Conditions of Carriage (Short Form)",
    "Jurisdiction & Receipt Clause",
    "Notice of Contract Terms",
    "Carrier Liability & Receipt",
    "Transport Document Terms",
)

_WITNESS_BOX_CAPTIONS: tuple[str, ...] = (
    "Carrier Receipt & Witness Clause",
    "In Witness Whereof",
    "Carrier Attestation & Terms",
    "Receipt & Surrender Conditions",
    "Contract of Carriage - Witness",
    "Delivery & Receipt Clause",
    "Terms of Issue & Acceptance",
    "Carrier Execution Clause",
)


def _apply_caption_style(text: str, style: str) -> str:
    """Format a form caption/header into authentic Title, Mixed, or UPPERCASE casing."""
    raw = str(text or "").strip()
    if not raw or style == "upper":
        return raw.upper()
    if style == "title":
        return to_realistic_mixed_case(raw, mode="title")
    # mixed_inst: preserve parenthetical lowercase instructions naturally
    if "(" in raw and ")" in raw:
        idx = raw.find("(")
        head = to_realistic_mixed_case(raw[:idx].strip(), mode="title")
        tail = to_realistic_mixed_case(raw[idx:].strip(), mode="sentence")
        return f"{head} {tail}".strip()
    return to_realistic_mixed_case(raw, mode="title")


def _format_num_caption(text: str, num_prefix: str | None, num_style: str) -> str:
    """Apply varied real-B/L box numbering (`(1)`, `1.`, `Box 1`, or plain)."""
    if not num_prefix or num_style == "none":
        return text
    if num_style == "dot":
        return f"{num_prefix}. {text}"
    if num_style == "paren":
        return f"({num_prefix}) {text}"
    return f"{num_prefix} {text}"


def _build_p0_dense_legal_paragraph(
    pb: Mapping[str, Any],
    *,
    doc_type: str,
    neg: str,
    num_orig: int | None,
    rng: random.Random,
    n_extra_clauses: int = 2,
    bare_waybill: bool = False,
    has_containers: bool = True,
) -> str:
    """Assemble a coherent sentence-case Page-0 legal/receipt paragraph (matching Real-600 density).

    Never contradicts `documentType`, `negotiability`, or `numberOfOriginals`!
    """
    wit = _pick_coherent_witness_clause(
        pb,
        doc_type=doc_type,
        neg=neg,
        num_orig=num_orig,
        rng=rng,
        bare_waybill=bare_waybill,
        has_containers=has_containers,
    )
    # Convert all-caps witness clauses into authentic sentence case so Page 0 reflects real B/L prose
    alphas = [c for c in wit if c.isalpha()]
    if alphas and sum(1 for c in alphas if c.islower()) / len(alphas) < 0.25:
        wit = to_realistic_mixed_case(wit, mode="sentence")

    # Draw coherent sentence-case contract clauses from legal_clause_sets or _SYNTHETIC_LEGAL_CLAUSES
    legal_sets = pb.get("legal_clause_sets") or []
    clause_bodies: list[str] = []
    if legal_sets:
        chosen_set = rng.choice(legal_sets)
        for item in chosen_set:
            body = str(item.get("body") or "").strip()
            if not body:
                continue
            if neg == "negotiable" and _NON_NEG_CLAUSE_RE.search(body):
                continue
            if (doc_type == "SEA_WAYBILL" or num_orig == 0) and _ORIG_SURRENDER_CLAUSE_RE.search(
                body
            ):
                continue
            if (not has_containers) and (
                "container" in body.lower() or "bolt seal" in body.lower()
            ):
                continue
            clause_bodies.append(body)
    if len(clause_bodies) < n_extra_clauses:
        clause_bodies.extend(
            body
            for _, body in _SYNTHETIC_LEGAL_CLAUSES
            if has_containers
            or ("container" not in body.lower() and "bolt seal" not in body.lower())
        )

    extras = rng.sample(clause_bodies, k=min(n_extra_clauses, len(clause_bodies)))
    parts = [wit.strip()]
    for ex in extras:
        ex_clean = _sanitize_midpage_disclaimer(ex.strip())
        if ex_clean and ex_clean not in parts:
            parts.append(ex_clean)
    joined = " ".join(parts)
    if bare_waybill:
        joined = re.sub(r"\bSEA\s+WAYBILL\b", "WAYBILL", joined)
        joined = re.sub(r"\bSea\s+Waybill\b", "Waybill", joined, flags=re.I)
    return joined


_MONTH_ABBRS: tuple[str, ...] = (
    "JAN",
    "FEB",
    "MAR",
    "APR",
    "MAY",
    "JUN",
    "JUL",
    "AUG",
    "SEP",
    "OCT",
    "NOV",
    "DEC",
)
_MONTH_FULL: tuple[str, ...] = (
    "JANUARY",
    "FEBRUARY",
    "MARCH",
    "APRIL",
    "MAY",
    "JUNE",
    "JULY",
    "AUGUST",
    "SEPTEMBER",
    "OCTOBER",
    "NOVEMBER",
    "DECEMBER",
)


def _format_date_surface(iso_date: str, fmt_style: str) -> str:
    """Format canonical ISO YYYY-MM-DD into authentic real-B/L surface date notation."""
    s = str(iso_date or "").strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if not m or fmt_style == "iso":
        return s
    y, mo_s, d_s = m.group(1), m.group(2), m.group(3)
    mo_i = max(1, min(12, int(mo_s))) - 1
    d_i = int(d_s)
    mon_a = _MONTH_ABBRS[mo_i]
    mon_f = _MONTH_FULL[mo_i]
    if fmt_style == "dd_mmm_yyyy":
        return f"{d_s}-{mon_a}-{y}"
    if fmt_style == "dd_space_mmm_yyyy":
        return f"{d_s} {mon_a} {y}"
    if fmt_style == "dd_slash_mm_yyyy":
        return f"{d_s}/{mo_s}/{y}"
    if fmt_style == "dd_month_yyyy":
        return f"{d_s} {mon_f} {y}"
    if fmt_style == "month_dd_yyyy":
        return f"{mon_f} {d_i}, {y}"
    if fmt_style == "dd_dot_mm_yyyy":
        return f"{d_s}.{mo_s}.{y}"
    if fmt_style == "yyyy_slash_mm_dd":
        return f"{y}/{mo_s}/{d_s}"
    if fmt_style == "mmm_dd_yyyy":
        return f"{mon_a} {d_s}, {y}"
    if fmt_style == "mmm_dot_dd_dot_yyyy":
        return f"{mon_a}.{d_s}.{y}"
    if fmt_style == "dd_hyphen_month_yyyy":
        return f"{d_s}-{mon_f}-{y}"
    raise ValueError(f"Unsupported date_format style: {fmt_style!r}")


def _format_hs_surface(code: str, *, dotted: bool = False, style: str | None = None) -> str:
    """Format a digit-only HS code as plain, dotted, spaced, or slashed tariff notation."""
    digits = "".join(ch for ch in str(code) if ch.isdigit())
    eff_style = style if style is not None else ("dotted" if dotted else "plain")
    if eff_style == "plain" or len(digits) < 6:
        return digits or str(code)
    if eff_style == "slashed":
        if len(digits) == 8:
            return f"{digits[:2]}/{digits[2:4]}/{digits[4:6]}/{digits[6:8]}"
        if len(digits) == 6:
            return f"{digits[:4]}/{digits[4:6]}"
        return f"{digits[:4]}/{digits[4:6]}/{digits[6:]}"
    sep = " " if eff_style == "spaced" else "."
    if len(digits) == 6:
        return f"{digits[:4]}{sep}{digits[4:6]}"
    if len(digits) == 8:
        return f"{digits[:4]}{sep}{digits[4:6]}{sep}{digits[6:8]}"
    if len(digits) == 10:
        return f"{digits[:4]}{sep}{digits[4:6]}{sep}{digits[6:8]}{sep}{digits[8:10]}"
    return f"{digits[:4]}{sep}{digits[4:6]}{sep}{digits[6:]}"


def _sanitize_midpage_disclaimer(text: str) -> str:
    """Prevent mid-page disclaimers from colliding with cargo-header duplication detectors."""
    out = str(text)
    for pat, repl in _MIDPAGE_CARGO_HDR_SUBS:
        out = pat.sub(repl, out)
    return out


def _pick_coherent_witness_clause(
    pb: Mapping[str, Any],
    *,
    doc_type: str,
    neg: str,
    num_orig: int | None,
    rng: random.Random,
    bare_waybill: bool = False,
    has_containers: bool = True,
) -> str:
    """Pick a witness/receipt clause strictly coherent with documentType, negotiability & originals."""
    # 85% procedural combinatorial composer (>3,800 coherent maritime witness variants), 15% curated bank
    if rng.random() < 0.85:
        return _sanitize_midpage_disclaimer(
            compose_witness_clause(
                rng,
                doc_type=doc_type,
                neg=neg,
                num_orig=num_orig,
                bare_waybill=bare_waybill,
                has_containers=has_containers,
            )
        )
    if doc_type == "SEA_WAYBILL":
        sw_pool = list(_SEA_WAYBILL_WITNESS_CLAUSES)
        if num_orig is None:
            # Avoid explicit "zero originals" / "without originals" phrasing when target omits numberOfOriginals
            sw_no_zero = [
                w
                for w in sw_pool
                if not re.search(
                    r"\b(?:ZERO\s+ORIGINALS?|WITHOUT\s+ORIGINALS?|NO\s+NEGOTIABLE\s+ORIGINALS?)\b",
                    w,
                    re.I,
                )
            ]
            sw_pool = sw_no_zero or sw_pool
        picked_sw = rng.choice(sw_pool)
        if bare_waybill:
            picked_sw = re.sub(r"\bSEA\s+WAYBILL\b", "WAYBILL", picked_sw)
            picked_sw = re.sub(r"\bSea\s+Waybill\b", "Waybill", picked_sw, flags=re.I)
        return picked_sw
    if num_orig == 0 and neg != "negotiable":
        return rng.choice(
            [
                "Received by the Carrier in apparent good order and condition unless otherwise noted "
                "herein, to be carried subject to all terms of this non-negotiable transport document. "
                "Issued with zero originals (express release); cargo shall be delivered to the named "
                "Consignee upon verification without surrender of an original.",
                "Shipped or received for carriage in apparent good order and condition under the "
                "Carrier's standard terms and conditions. Issued as a non-negotiable express release "
                "document with zero originals; delivery is authorized to the named Consignee.",
            ]
        )
    pool = [str(w) for w in (pb.get("witness_clauses") or []) if str(w).strip()]
    if neg == "negotiable":
        pool = [w for w in pool if not _NON_NEG_CLAUSE_RE.search(w)]
    if not has_containers:
        pool = [w for w in pool if "container" not in w.lower()]
    if not pool:
        pool = [
            "RECEIVED by the Carrier from the Shipper in apparent good order and condition "
            "unless otherwise noted herein, to be transported subject to all terms and "
            "conditions of this Bill of Lading. IN WITNESS WHEREOF the Master or Agent has "
            "signed the number of Original Bills of Lading stated herein, one being "
            "accomplished, the others to stand void."
        ]
    chosen = rng.choice(pool)
    if num_orig is None:
        chosen = re.sub(
            r"\bTHREE\s+(?:IDENTICAL\s+)?ORIGINAL(?:\s+BILLS?(?:\s+OF\s+LADING)?|S)\b",
            "THE STATED NUMBER OF ORIGINAL BILLS OF LADING",
            chosen,
            flags=re.IGNORECASE,
        )
    elif isinstance(num_orig, int) and num_orig in _NUM_ORIG_WORDS and num_orig != 3:
        word = _NUM_ORIG_WORDS[num_orig]
        chosen = re.sub(
            r"\bTHREE\s+ORIGINALS?\b", f"{word} ORIGINAL(S)", chosen, flags=re.IGNORECASE
        )
        chosen = re.sub(
            r"\bTHREE\s+(?:IDENTICAL\s+)?ORIGINAL\s+BILLS\b",
            f"{word} ORIGINAL BILL(S)",
            chosen,
            flags=re.IGNORECASE,
        )
    return _sanitize_midpage_disclaimer(chosen)


def _filter_coherent_negative_clauses(
    pb: Mapping[str, Any],
    *,
    doc_type: str,
    neg: str,
    num_orig: int | None,
) -> list[str]:
    """Filter negative non-handling clauses so they never contradict doc_type or negotiability."""
    raw = [
        str(c)
        for c in (
            list(PROCEDURAL_NEGATIVE_CARGO_CLAUSES) + list(pb.get("negative_cargo_clauses") or [])
        )
        if str(c).strip()
    ]
    out: list[str] = []
    for clause in raw:
        if neg == "negotiable" and _NON_NEG_CLAUSE_RE.search(clause):
            continue
        if (doc_type == "SEA_WAYBILL" or num_orig == 0) and _ORIG_SURRENDER_CLAUSE_RE.search(
            clause
        ):
            continue
        out.append(_sanitize_midpage_disclaimer(clause))
    return out or [
        "MERCHANT RESPONSIBLE FOR VERIFIED GROSS MASS (VGM) ACCURACY PER SOLAS CHAPTER VI."
    ]


def _esc(text: Any) -> str:
    return html_lib.escape(str(text), quote=True)


def _nw(text: Any) -> str:
    """Wrap an atomic identifier/date in a non-breaking span so lines never split mid-token."""
    return f'<span class="nw">{_esc(text)}</span>'


def _word_trunc(text: str, max_len: int) -> str:
    s = " ".join(text.split())
    if len(s) <= max_len:
        return s
    cut = s[:max_len].rsplit(" ", 1)[0]
    return cut if len(cut) >= max_len // 2 else s[:max_len]


def select_theme(bp: MacroLayoutBlueprint, rng: random.Random) -> HtmlTheme:
    """Select an authentic CSS visual theme matched to the Flow blueprint's `form_style`."""
    style = bp.condition.form_style
    matched = [t for t in THEMES.values() if t.form_style == style]
    if matched:
        return rng.choice(matched)
    return rng.choice(list(THEMES.values()))


def _pick_caption(
    slot: str,
    default_text: str,
    *,
    num_prefix: str | None,
    theme: HtmlTheme,
    phrase_bank: Mapping[str, Any] | None,
    rng: random.Random,
    max_chars: int | None = None,
    caption_casing: str = "upper",
    num_style: str = "paren",
) -> str:
    """Pick an authentic form box caption with Zipfian real-maritime weighting (~86% canonical UNLK)."""
    hint_pool = _MIXED_HINT_CAPTIONS.get(slot)
    unlk_pool = _UNLK_STANDARD_CAPTIONS.get(slot)
    pool = ((phrase_bank or {}).get("box_captions") or {}).get(slot)
    cap_roll = rng.random()
    if unlk_pool and cap_roll < 0.86:
        cands = list(unlk_pool)
        if max_chars is not None:
            short = [x for x in cands if len(x) <= max_chars]
            cands = short or [min(cands, key=len)]
        # Zipfian head weighting: index 0 canonical UNLK phrase leads (~76%, matching REAL-749!)
        head_p = 0.58 if slot == "notify" else 0.78
        chosen = cands[0] if (len(cands) == 1 or rng.random() < head_p) else rng.choice(cands[1:])
        text = _apply_caption_style(chosen, caption_casing)
    elif hint_pool and cap_roll < 0.94:
        cands = list(hint_pool)
        if max_chars is not None:
            short = [x for x in cands if len(x) <= max_chars]
            cands = short or [min(cands, key=len)]
        text = rng.choice(cands)
        if caption_casing == "upper":
            text = text.upper()
    elif pool:
        cands = [str(x).strip() for x in pool if str(x).strip()]
        if max_chars is not None:
            short = [x for x in cands if len(x) <= max_chars]
            cands = short or [min(cands, key=len)]
        text = _apply_caption_style(rng.choice(cands), caption_casing)
    else:
        text = _apply_caption_style(default_text, caption_casing)
    if theme.numbered_captions and num_prefix:
        return _format_num_caption(text, num_prefix, num_style)
    return text


def _format_pkg_surface(
    pkg: Mapping[str, Any], rng: random.Random, *, surface_alias: str | None = None
) -> tuple[str, str]:
    """Return `(short_pkg_col_text, verbose_desc_text)` for a 3-axis R35 package entry."""
    qty = pkg.get("packageQuantity")
    if pkg.get("packageFamily") is None and qty is not None:
        q_int = int(qty)
        q_bare = f"{q_int:,}" if (q_int >= 1000 and rng.random() < 0.45) else str(q_int)
        return q_bare, q_bare
    fam = str(pkg.get("packageFamily") or "PACKAGE")
    mat = pkg.get("packageMaterial")
    quals = list(pkg.get("packageQualifiers") or [])
    fallback_txt = pkg.get("typeOfPackages")

    plural = qty is None or qty != 1
    if fam == "OTHER_PACKAGE_TYPE" and fallback_txt:
        noun = str(fallback_txt).upper()
    elif surface_alias:
        noun = str(surface_alias).upper()
    else:
        noun_map = {
            "INTERMEDIATE_BULK_CONTAINER": ("IBC", "IBCS"),
            "PACKAGE": ("PACKAGE", "PACKAGES") if rng.random() < 0.65 else ("PKG", "PKGS"),
            "PALLET": ("PALLET", "PALLETS") if rng.random() < 0.75 else ("PLT", "PLTS"),
            "CARTON": ("CARTON", "CARTONS") if rng.random() < 0.70 else ("CTN", "CTNS"),
            "BAG": ("BAG", "BAGS"),
            "DRUM": ("DRUM", "DRUMS"),
            "BOX": ("BOX", "BOXES"),
            "CASE": ("CASE", "CASES"),
            "CRATE": ("CRATE", "CRATES"),
            "BUNDLE": ("BUNDLE", "BUNDLES"),
            "BALE": ("BALE", "BALES"),
            "ROLL": ("ROLL", "ROLLS"),
            "PIECE": ("PIECE", "PIECES") if rng.random() < 0.6 else ("PC", "PCS"),
            "UNIT": ("UNIT", "UNITS"),
            "UNPACKAGED": rng.choice(
                [
                    ("UNPACKAGED UNIT", "UNPACKAGED UNITS"),
                    ("UNPACKED UNIT", "UNPACKED UNITS"),
                    ("UNPACKED", "UNPACKED"),
                    ("LOOSE UNIT", "LOOSE UNITS"),
                ]
            ),
            "VEHICLE": ("VEHICLE", "VEHICLES"),
            "BULK": ("BULK", "BULK"),
            "CASK": ("CASK", "CASKS"),
            "JERRICAN": ("JERRICAN", "JERRICANS"),
            "CYLINDER": ("CYLINDER", "CYLINDERS"),
            "COIL": ("COIL", "COILS"),
            "REEL": ("REEL", "REELS"),
            "SKID": ("SKID", "SKIDS"),
            "RACK": ("RACK", "RACKS"),
            "SACK": ("SACK", "SACKS"),
            "SLAB": ("SLAB", "SLABS"),
            "BLOCK": ("BLOCK", "BLOCKS"),
            "OCTABIN": ("OCTABIN", "OCTABINS"),
            "BIN": ("BIN", "BINS"),
            "TANK": ("TANK", "TANKS"),
            "BARREL": ("BARREL", "BARRELS"),
            "BOTTLE": ("BOTTLE", "BOTTLES"),
            "BUCKET": ("BUCKET", "BUCKETS"),
            "CAN": ("CAN", "CANS"),
            "INGOT": ("INGOT", "INGOTS"),
            "PARCEL": ("PARCEL", "PARCELS"),
            "SHEET": ("SHEET", "SHEETS"),
            "TRAY": ("TRAY", "TRAYS"),
            "TUBE": ("TUBE", "TUBES"),
            "LOT": ("LOT", "LOTS"),
            "SET": ("SET", "SETS"),
            "FLEXITANK": ("FLEXITANK", "FLEXITANKS"),
            "FLEXIBAG": ("FLEXIBAG", "FLEXIBAGS"),
        }
        s_form, p_form = noun_map.get(fam, (fam, fam + "S"))
        noun = p_form if plural else s_form

    mat_adj_map = {
        "WOOD": "WOODEN",
        "PLASTIC": "PLASTIC",
        "STEEL": "STEEL",
        "METAL": "METAL",
        "ALUMINIUM": "ALUMINIUM",
        "PAPER": "PAPER",
        "CARDBOARD": "CARDBOARD",
        "FIBREBOARD": "FIBREBOARD",
        "FIBRE": "FIBRE",
        "TEXTILE": "WOVEN TEXTILE",
        "PLYWOOD": "PLYWOOD",
        "GLASS": "GLASS",
    }
    qual_prefix_map = {
        "MULTI_WALL": "MULTI-WALL",
        "FLEXIBLE": "FLEXIBLE",
        "RIGID": "RIGID",
        "JUMBO": "JUMBO",
        "SUPER_BULK": "SUPER BULK",
        "OPEN_HEAD": "OPEN-HEAD",
        "CLOSED_HEAD": "CLOSED-HEAD",
        "SOLID_BULK": "SOLID",
        "LIQUID_BULK": "LIQUID",
        "COMPRESSED": "COMPRESSED",
        "NON_COMPRESSED": "NON-COMPRESSED",
        "SINGLE_UNIT": "SINGLE-UNIT",
    }
    parts: list[str] = []
    for q in quals:
        if q in qual_prefix_map:
            parts.append(qual_prefix_map[q])
    if mat and str(mat) in mat_adj_map:
        parts.append(mat_adj_map[str(mat)])
    parts.append(noun)
    full_phrase = " ".join(parts)
    qty_str = (
        f"{qty:,}"
        if isinstance(qty, int) and qty >= 1000 and rng.random() < 0.4
        else (str(qty) if qty is not None else "")
    )
    verbose = f"{qty_str} {full_phrase}".strip()
    return verbose, verbose


def _is_consignee_like_role(role_key: str, role_prefix: str) -> bool:
    rk = role_key.lower().strip()
    rp = role_prefix.upper().strip()
    if rk in ("consignee", "notifyparties", "notify"):
        return True
    return any(tok in rp for tok in ("CONSIGNEE", "IMPORTER", "CNEE", "NOTIFY"))


def _is_shipper_like_role(role_key: str, role_prefix: str) -> bool:
    rk = role_key.lower().strip()
    rp = role_prefix.upper().strip()
    if rk == "shipper":
        return True
    return any(tok in rp for tok in ("SHIPPER", "EXPORTER"))


def _filter_role_captions(
    caps: tuple[str, ...], *, role_key: str, role_prefix: str
) -> tuple[str, ...]:
    """Never emit EXPORTER captions on consignee/notify, IMPORTER on shipper, or either on agents."""
    rk = role_key.lower().strip()
    if rk in ("deliveryagent", "forwardingagent", "consolidator"):
        filtered = tuple(
            c
            for c in caps
            if not any(
                w in c.upper() for w in ("IMPORTER", "EXPORTER", "SHIPPER", "CONSIGNEE", "IEC")
            )
        )
        return filtered or ("TAX ID", "VAT NO.", "REGISTRATION NO.", "CRN")
    if _is_consignee_like_role(role_key, role_prefix):
        filtered = tuple(c for c in caps if "EXPORTER" not in c.upper() and "IEC" not in c.upper())
        return filtered or ("TAX ID", "REGISTRATION NO.", "ID NO.")
    if _is_shipper_like_role(role_key, role_prefix):
        filtered = tuple(c for c in caps if "IMPORTER" not in c.upper())
        return filtered or ("TAX ID", "REGISTRATION NO.", "ID NO.")
    return caps


def _format_party_id_line(
    pid: Mapping[str, Any],
    country: str,
    role_prefix: str,
    rng: random.Random,
    *,
    role_key: str = "",
) -> str:
    id_type = str(pid["identifierType"])
    val = str(pid["value"])
    if id_type == "OTHER_PARTY_IDENTIFIER":
        # Keep the original four-way draw for both in-panel and cargo/rider
        # placements. The financing bank's BIC belongs to the consignee even
        # when the cargo block also names a commercial importer.
        cap = rng.choice(other_id_captions(val, consignee=role_key == "consignee"))
        if cap in BIC_CAPTIONS and "IMPORTER" in role_prefix.upper():
            role_prefix = "CONSIGNEE"
        prefix = f"{role_prefix} " if role_prefix else ""
        return f"{prefix}{cap}: {val}"
    c_key = (country.upper().strip(), id_type)
    if id_type == "TAX_REGISTRATION_NUMBER" and re.fullmatch(
        r"\d{2}[A-Z]{5}\d{4}[A-Z][0-9A-Z]Z[0-9A-Z]", val.strip().upper()
    ):
        raw_caps: tuple[str, ...] = ("GSTIN", "GSTIN", "GSTIN/UIN", "GST NO.", "TAX REG. NO.")
    else:
        raw_caps = _COUNTRY_TAX_CAPTIONS.get(c_key) or _ID_TYPE_CAPTIONS.get(id_type, ("ID NO.",))
    caps = _filter_role_captions(raw_caps, role_key=role_key, role_prefix=role_prefix)
    rp_up = role_prefix.upper().strip()
    # v30: Authentic bare/unlabeled party IDs (~9% real): EU VAT (16%), China 18-char USCI (12%),
    # India 15-char GSTIN (10%), Egypt CRN/TIN (6%) printed directly under party address!
    c_up = country.upper().strip()
    if not role_prefix:
        if (
            id_type == "VALUE_ADDED_TAX_NUMBER"
            and re.match(r"^[A-Z]{2}\d{8,}", val)
            and rng.random() < 0.28
        ):
            return val
        if (
            id_type == "UNIFIED_SOCIAL_CREDIT_CODE"
            and re.match(r"^9[1-9][0-9A-Z]{16}$", val)
            and rng.random() < 0.12
        ):
            return val
        if (
            c_up == "INDIA"
            and id_type == "TAX_REGISTRATION_NUMBER"
            and re.match(r"^\d{2}[A-Z]{5}\d{4}[A-Z]1Z\d$", val)
            and rng.random() < 0.10
        ):
            return val
    if id_type == "IMPORTER_EXPORTER_REGISTRATION_NUMBER":
        if role_key.lower().strip() in ("deliveryagent", "forwardingagent", "consolidator"):
            caps = (
                "EXPORTER/IMPORTER REG. NO.",
                "CUSTOMS REG. NO.",
                "IMP/EXP REG. NO.",
                "AGENT IMP/EXP ID",
            )
        elif _is_consignee_like_role(role_key, role_prefix):
            caps = (
                "IMPORTER ID",
                "IMP ID",
                "IMPORTER REGISTRATION NUMBER",
                "IMPORTER NUMBER",
                "IMPORTER REG. NO.",
            )
        else:
            caps = (
                "EXPORTER REGISTRATION NUMBER",
                "FOREIGN EXPORTER ID",
                "EXPORTER ID",
                "EXP ID",
                "ERN NO",
                "EG EXP REG#",
                "SHIPPER ID",
                "IEC NO.",
                "IEC CODE.",
                "IEC -",
            )
    if _is_consignee_like_role(role_key, role_prefix):
        filtered_caps = tuple(
            c for c in caps if not any(w in c.upper() for w in ("EXPORTER", "SHIPPER"))
        )
        if filtered_caps:
            caps = filtered_caps
    elif role_key == "shipper" or "EXPORTER" in rp_up or "SHIPPER" in rp_up:
        filtered_caps = tuple(
            c for c in caps if not any(w in c.upper() for w in ("IMPORTER", "CONSIGNEE"))
        )
        if filtered_caps:
            caps = filtered_caps
    cap = rng.choice(caps)
    if (
        cap in ("EXP ID", "IMP ID", "EORINUMBER", "SIRET")
        and not role_prefix
        and rng.random() < 0.55
    ):
        return f"{cap} {val}"
    if cap == "IEC -" and not role_prefix:
        return f"IEC - {val}"
    if cap == "VAT" and not role_prefix and rng.random() < 0.14:
        return f"VAT{val}"
    if cap == "TAXID" and not role_prefix and rng.random() < 0.25:
        return f"TAXID:{val}"
    if cap == "ID#" and not role_prefix:
        return f"ID#{val}"
    if role_prefix:
        if (
            (cap.upper().startswith("EXPORTER") and "EXPORTER" in rp_up)
            or (cap.upper().startswith("IMPORTER") and "IMPORTER" in rp_up)
            or (cap.upper().startswith("SHIPPER") and "SHIPPER" in rp_up)
            or (cap.upper().startswith("CONSIGNEE") and "CONSIGNEE" in rp_up)
        ):
            if "FOREIGN" in rp_up and cap.upper().startswith("EXPORTER"):
                return f"FOREIGN {cap}: {val}"
            return f"{cap}: {val}"
        if cap.upper().startswith("FOREIGN EXPORTER") and "EXPORTER" in rp_up:
            return f"{cap}: {val}"
        if cap.upper().startswith("EGYPTIAN IMPORTER") and "IMPORTER" in rp_up:
            return f"{cap}: {val}"
        return f"{role_prefix} {cap}: {val}"
    return f"{cap}: {val}"


def _wrap_address_lines(addr: str, max_line_chars: int = 44) -> list[str]:
    """Split a long single-line address into 2-4 natural comma/word-wrapped lines for OCR realism."""
    s = " ".join(addr.split())
    if len(s) <= max_line_chars:
        return [s]
    lines: list[str] = []
    cur = ""
    # Split ONLY after comma+whitespace so verbatim tight commas (`DORTMUND,17344`) stay glued!
    tokens = [tok for tok in re.split(r"(,\s+)", s) if tok]
    segs: list[str] = []
    i = 0
    while i < len(tokens):
        if i + 1 < len(tokens) and tokens[i + 1].startswith(","):
            segs.append(tokens[i] + ",")
            i += 2
        else:
            segs.append(tokens[i])
            i += 1
    for seg in segs:
        if len(seg) > max_line_chars:
            if cur:
                lines.append(cur)
                cur = ""
            for w in seg.split():
                if not cur:
                    cur = w
                elif len(cur) + 1 + len(w) <= max_line_chars:
                    cur = f"{cur} {w}"
                else:
                    lines.append(cur)
                    cur = w
        elif not cur:
            cur = seg
        elif len(cur) + 1 + len(seg) <= max_line_chars:
            cur = f"{cur} {seg}"
        else:
            lines.append(cur)
            cur = seg
    if cur:
        lines.append(cur)
    return lines[:4] if len(lines) <= 4 else [*lines[:3], " ".join(lines[3:])]


def _party_display_lines(
    lines: Sequence[str], name: str, *, bold: bool, measure_em: float | None
) -> list[str]:
    """Flow only a complete standalone name. Preserve authored field boundaries."""
    if not lines:
        return []
    if name and lines[0].startswith(f"{name}, "):
        return [_esc(line) for line in lines]
    first = lines[0].upper()
    start = int(first in ("TO ORDER OF", "TO THE ORDER OF") or first.startswith("SAME AS "))
    end = 0
    if name:
        for i in range(start, len(lines)):
            candidate = " ".join(lines[start : i + 1])
            for prefix in ("TO THE ORDER OF ", "TO ORDER OF "):
                if candidate.upper().startswith(prefix):
                    candidate = candidate[len(prefix) :].strip()
                    break
            if candidate == name:
                end = i + 1
                break
            if not name.startswith(candidate + " "):
                break

    parts = [
        f"<b>{_esc(line)}</b>" if bold and i < (end or 1) else _esc(line)
        for i, line in enumerate(lines)
    ]
    if measure_em is None or len(lines) == 1:
        return parts
    if end:
        text = _esc(" ".join(lines[start:end]))
        if bold:
            text = f"<b>{text}</b>"
        # Reflow across the planner's estimated breaks and avoid orphaning
        # short terminal abbreviations while preserving literal spaces.
        parts[start:end] = [
            f'<span style="display:inline-block;max-width:{measure_em:.2f}em;'
            f'white-space:normal;text-wrap:pretty;vertical-align:top">{text}</span>'
        ]
    # R34 real-train vs initial synthetic multiline address median pitch /
    # OCR height 1.19 vs 1.27. Retain the form's variation above a one-em floor.
    body = "<br/>".join(parts)
    return [f'<span style="display:block;line-height:min(1lh,max(1em,0.94lh))">{body}</span>']


def _wrap_name_lines(name: str, *, max_line_chars: int = 34) -> list[str]:
    """Wrap long legal party names cleanly on whitespace into up to 2 OCR-recoverable lines."""
    clean = " ".join(str(name or "").split()).strip()
    if not clean or len(clean) <= max_line_chars:
        return [clean] if clean else []
    words = clean.split(" ")
    if len(words) < 2:
        return [clean]
    line1_words: list[str] = []
    cur_len = 0
    split_idx = 0
    for idx, word in enumerate(words):
        add_len = len(word) if not line1_words else len(word) + 1
        if line1_words and cur_len + add_len > max_line_chars:
            split_idx = idx
            break
        line1_words.append(word)
        cur_len += add_len
        split_idx = idx + 1
    if split_idx <= 0 or split_idx >= len(words):
        return [clean]
    line1 = " ".join(words[:split_idx])
    line2 = " ".join(words[split_idx:])
    if not line2 or (len(words[:split_idx]) == 1 and len(line1) < 10):
        return [clean]
    return [line1, line2]


def _int_to_english_words(n: int) -> str:
    """Convert a positive integer (1..999,999) into Title Case English words for B/L total-in-words lines."""
    if n <= 0:
        return "Zero"
    ones = (
        "",
        "One",
        "Two",
        "Three",
        "Four",
        "Five",
        "Six",
        "Seven",
        "Eight",
        "Nine",
        "Ten",
        "Eleven",
        "Twelve",
        "Thirteen",
        "Fourteen",
        "Fifteen",
        "Sixteen",
        "Seventeen",
        "Eighteen",
        "Nineteen",
    )
    tens = ("", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety")

    def _under_1000(val: int) -> str:
        parts: list[str] = []
        if val >= 100:
            parts.append(f"{ones[val // 100]} Hundred")
            val %= 100
            if val > 0:
                parts.append("and")
        if val >= 20:
            t_w = tens[val // 10]
            o_w = ones[val % 10]
            parts.append(f"{t_w} {o_w}".strip())
        elif val > 0:
            parts.append(ones[val])
        return " ".join(parts)

    if n >= 1000:
        hi = _under_1000(n // 1000)
        lo = n % 1000
        if lo == 0:
            return f"{hi} Thousand"
        joiner = " and " if lo < 100 else " "
        return f"{hi} Thousand{joiner}{_under_1000(lo)}"
    return _under_1000(n)


def _format_party_block(
    party: Mapping[str, Any] | None,
    *,
    render_ids_in_box: bool,
    rng: random.Random,
    contact_no_space: bool = False,
    caption_casing: str = "upper",
    fax_number: str = "",
    swift_bic: str = "",
    add_addr_prefix: bool = False,
    role_key: str = "",
    glued_name_addr: bool = False,
    glued_addr_contact: bool = False,
    disjoint_interrupted: bool = False,
    target_path_prefix: str = "",
    disjoint_out: dict[str, list[str]] | None = None,
    contact_name_bare_line: bool = False,
    id_indices_in_box: set[int] | None = None,
    addr_wrap_max_chars: int | None = None,
) -> list[str]:
    if not party:
        return []
    lines: list[str] = []
    country = str(party.get("country") or "")
    sep = ":" if contact_no_space else ": "
    if party.get("sameAs"):
        sa = str(party["sameAs"])
        if caption_casing != "upper" and rng.random() < 0.65:
            lines.append(f"Same as {sa.capitalize()}")
        else:
            lines.append(f"SAME AS {sa.upper()}")

    # Pre-format PIDs & contacts so v30 glued-addr+contact & disjoint-interrupted modes never duplicate them!
    pid_lines_all: list[str] = []
    raw_pids = list(party.get("partyIdentifiers") or [])
    if id_indices_in_box is not None:
        selected_pids = [pid for i_p, pid in enumerate(raw_pids) if i_p in id_indices_in_box]
    elif render_ids_in_box:
        selected_pids = raw_pids
    else:
        selected_pids = []
    for pid in selected_pids:
        id_line = _format_party_id_line(pid, country, "", rng, role_key=role_key)
        if contact_no_space:
            id_line = id_line.replace(": ", ":", 1)
        pid_lines_all.append(id_line)

    contacts = party.get("contactDetails") or {}
    phones = [str(ph) for ph in (contacts.get("phoneNumbers") or []) if str(ph).strip()]
    emails = [str(em) for em in (contacts.get("emailAddresses") or []) if str(em).strip()]
    webs = [str(web).strip() for web in (contacts.get("websiteUrls") or []) if str(web).strip()]
    fax_clean = str(fax_number or "").strip()
    if rng.random() < 0.14:
        tel_lbl = (
            rng.choice(["T", "Direct Tel", "H/P"])
            if caption_casing != "upper"
            else rng.choice(["T", "DIRECT TEL", "H/P"])
        )
    else:
        tel_lbl = (
            rng.choice(["Tel", "Phone", "Ph"])
            if (caption_casing != "upper" and rng.random() < 0.48)
            else rng.choice(["TEL", "PHONE", "PH"])
        )

    name_lines: list[str] = []
    if party.get("name"):
        name_wrap_w = rng.randint(38, 52)
        name_lines = _wrap_name_lines(str(party["name"]), max_line_chars=name_wrap_w)

    raw_wrapped_addr: list[str] = []
    wrapped_addr: list[str] = []
    if party.get("addressLine"):
        addr_raw = str(party["addressLine"])
        wrap_w = (
            int(addr_wrap_max_chars) if addr_wrap_max_chars is not None else rng.randint(28, 42)
        )
        raw_wrapped_addr = _wrap_address_lines(addr_raw, max_line_chars=wrap_w)
        wrapped_addr = list(raw_wrapped_addr)

    consumed_pid_0 = False
    consumed_phone_0 = False
    eff_glued_name_addr = bool(
        glued_name_addr
        and name_lines
        and wrapped_addr
        and (not add_addr_prefix)
        and (not party.get("sameAs"))
    )
    eff_disjoint = bool(
        disjoint_interrupted
        and (not eff_glued_name_addr)
        and len(raw_wrapped_addr) >= 2
        and bool(re.match(r"^[A-Za-z0-9]", raw_wrapped_addr[-1].strip()))
        and target_path_prefix
        and (pid_lines_all or phones)
    )

    if add_addr_prefix and wrapped_addr and not eff_glued_name_addr:
        add_lbl = (
            rng.choice(["Add: ", "Add:", "Address: "])
            if (caption_casing != "upper" and rng.random() < 0.45)
            else rng.choice(["ADD: ", "ADD:", "ADDRESS: ", "ADDR: "])
        )
        wrapped_addr[0] = f"{add_lbl}{wrapped_addr[0]}"

    if eff_glued_name_addr:
        # Match Real Val+Ext separator distribution (closing-paren boundaries almost always space-separated!)
        last_nl = name_lines[-1].rstrip()
        g_sep_roll = rng.random()
        if last_nl.endswith(")"):
            sep_gl = " " if g_sep_roll < 0.96 else ", "
        else:
            sep_gl = " " if g_sep_roll < 0.82 else ", "
        name_lines[-1] = f"{last_nl}{sep_gl}{wrapped_addr[0]}"
        lines.extend(name_lines)
        addr_tail = wrapped_addr[1:]
        if glued_addr_contact and (pid_lines_all or phones):
            if pid_lines_all and (not phones or rng.random() < 0.48):
                glue_tok = pid_lines_all[0]
                consumed_pid_0 = True
            else:
                glue_tok = f"{tel_lbl}{sep}{phones[0]}"
                consumed_phone_0 = True
            if addr_tail:
                addr_tail[-1] = f"{addr_tail[-1]} {glue_tok}"
            else:
                lines[-1] = f"{lines[-1]} {glue_tok}"
        lines.extend(addr_tail)
    else:
        lines.extend(name_lines)
        if eff_disjoint:
            # Split before final city/country line and interleave 1 PID or TEL line; record UNPREFIXED segments!
            if pid_lines_all and (not phones or rng.random() < 0.62):
                iv_line = pid_lines_all[0]
                consumed_pid_0 = True
            else:
                iv_line = f"{tel_lbl}{sep}{phones[0]}"
                consumed_phone_0 = True
            lines.extend(wrapped_addr[:-1])
            lines.append(iv_line)
            lines.append(wrapped_addr[-1])
            if disjoint_out is not None:
                disjoint_out[f"{target_path_prefix}.addressLine"] = [
                    " ".join(raw_wrapped_addr[:-1]),
                    raw_wrapped_addr[-1],
                ]
        elif wrapped_addr:
            if glued_addr_contact and (pid_lines_all or phones):
                if pid_lines_all and (not phones or rng.random() < 0.48):
                    glue_tok = pid_lines_all[0]
                    consumed_pid_0 = True
                else:
                    glue_tok = f"{tel_lbl}{sep}{phones[0]}"
                    consumed_phone_0 = True
                wrapped_addr[-1] = f"{wrapped_addr[-1]} {glue_tok}"
            lines.extend(wrapped_addr)
        elif party.get("country"):
            # Authentic addressless party with explicit country printed (`name -> country` grounded in OCR!)
            lines.append(str(party["country"]))

    # Emit remaining R35-grounded partyIdentifiers BEFORE optional TEL/EMAIL so tight boxes never clip tax IDs!
    for p_i, id_line in enumerate(pid_lines_all):
        if p_i == 0 and consumed_pid_0:
            continue
        lines.append(id_line)

    rem_phones = phones[1:] if consumed_phone_0 else list(phones)
    compact_contacts = (
        len(lines)
        + len(rem_phones)
        + len(emails)
        + len(webs)
        + int(bool(contacts.get("contactName")))
        + int(bool(fax_clean))
    ) >= 7

    # v30/v31b contactName & phone surface diversity matching REAL-149 (incl. **PIC: Name <num>,
    # Mr. Name: <num>, TEL/FAX: a / b, ATTN: <num>, bare phone lines, HOTLINE, and SWIFT/BIC!)
    cname_val = str(contacts.get("contactName") or "").strip()
    inline_cname_mode = ""
    if cname_val:
        cn_roll = rng.random()
        if contact_name_bare_line or cn_roll < 0.14:
            lines.append(cname_val)
        elif cn_roll < 0.28:
            cp_lbl = (
                rng.choice(["Contact Person:", "Contact Person -", "Kind attn:", "CONTACTPERSON:"])
                if caption_casing != "upper"
                else rng.choice(
                    ["CONTACT PERSON:", "CONTACT PERSON -", "CONTACTPERSON:", "KIND ATTN:"]
                )
            )
            lines.append(f"{cp_lbl} {cname_val}")
        elif cn_roll < 0.40 and rem_phones:
            inline_cname_mode = "after_phone"
        elif cn_roll < 0.54 and rem_phones:
            inline_cname_mode = rng.choice(["pic_star", "pic_hp", "mr_colon"])
        else:
            attn_lbl = (
                rng.choice(["Attn", "Contact", "Ctc", "PIC"])
                if (caption_casing != "upper" and rng.random() < 0.55)
                else rng.choice(["ATTN", "CONTACT", "CTC", "PIC"])
            )
            lines.append(f"{attn_lbl}{sep}{cname_val}")

    fax_lbl = "Fax" if (caption_casing != "upper" and rng.random() < 0.5) else "FAX"
    em_lbl = (
        rng.choice(["Email", "E-mail"])
        if (caption_casing != "upper" and rng.random() < 0.45)
        else rng.choice(["EMAIL", "E-MAIL"])
    )
    glue_tel_email = bool(
        rem_phones
        and emails
        and (not inline_cname_mode)
        and (not fax_clean)
        and len(rem_phones) == 1
        and len(emails) == 1
        and rng.random() < 0.16
    )
    if glue_tel_email:
        if rng.random() < 0.35:
            # Bare email on same line right after phone/EXT (`+2034815012EXT:2028 OPS@EXAMPLE.AE`)
            lines.append(f"{tel_lbl}{sep}{rem_phones[0]} {emails[0]}")
        else:
            lines.append(f"{tel_lbl}{sep}{rem_phones[0]} / {em_lbl}{sep}{emails[0]}")
        rem_phones = []
        emails = []

    if rem_phones:
        if inline_cname_mode == "after_phone":
            lines.append(f"{tel_lbl}{sep}{rem_phones[0]} / {cname_val}")
            rem_phones = rem_phones[1:]
        elif inline_cname_mode == "pic_star":
            lines.append(f"**PIC: {cname_val} {rem_phones[0]}")
            rem_phones = rem_phones[1:]
        elif inline_cname_mode == "pic_hp":
            lines.append(f"PIC: {cname_val} H/P: {rem_phones[0]}")
            rem_phones = rem_phones[1:]
        elif inline_cname_mode == "mr_colon":
            lines.append(f"{cname_val}: {rem_phones[0]}")
            rem_phones = rem_phones[1:]
        if len(rem_phones) >= 2 and (compact_contacts or rng.random() < 0.62):
            p_join = rng.choices([" / ", ", ", ",", " or "], weights=[0.42, 0.28, 0.16, 0.14], k=1)[
                0
            ].join(rem_phones)
            if fax_clean and (compact_contacts or rng.random() < 0.50):
                lines.append(
                    f"{tel_lbl}{sep}{p_join} {rng.choice(['-', '/'])} {fax_lbl}{sep}{fax_clean}"
                )
                fax_clean = ""
            else:
                lines.append(f"{tel_lbl}{sep}{p_join}")
        else:
            for p_idx, ph in enumerate(rem_phones):
                if p_idx == len(rem_phones) - 1 and fax_clean and rng.random() < 0.22:
                    tf_lbl = (
                        "Tel/Fax"
                        if (caption_casing != "upper" and rng.random() < 0.45)
                        else "TEL/FAX"
                    )
                    lines.append(f"{tf_lbl}{sep}{ph} / {fax_clean}")
                    fax_clean = ""
                    continue
                if (
                    p_idx == 0
                    and (not inline_cname_mode)
                    and (not cname_val)
                    and (not fax_clean)
                    and rng.random() < 0.08
                ):
                    lines.append(f"ATTN{sep}{ph}")
                    continue
                if (
                    p_idx == 0
                    and (not inline_cname_mode)
                    and (not fax_clean)
                    and rng.random() < 0.10
                ):
                    # Bare uncaptioned phone line matching real B/L party boxes
                    lines.append(ph)
                    continue
                if (
                    p_idx == 0
                    and (not inline_cname_mode)
                    and (not fax_clean)
                    and rng.random() < 0.06
                ):
                    hl_lbl = (
                        "Hotline"
                        if (caption_casing != "upper" and rng.random() < 0.45)
                        else "HOTLINE"
                    )
                    lines.append(f"{hl_lbl}{sep}{ph}")
                    continue
                lbl_i = (
                    tel_lbl
                    if (p_idx == 0 and not inline_cname_mode)
                    else rng.choice(
                        ["MOB", "TEL", "PHONE"]
                        if caption_casing == "upper"
                        else ["Mob", "Tel", "Direct"]
                    )
                )
                if (
                    p_idx == len(rem_phones) - 1
                    and fax_clean
                    and (compact_contacts or rng.random() < 0.50)
                ):
                    lines.append(
                        f"{lbl_i}{sep}{ph} {rng.choice(['-', '/'])} {fax_lbl}{sep}{fax_clean}"
                    )
                    fax_clean = ""
                else:
                    lines.append(f"{lbl_i}{sep}{ph}")
    if fax_clean:
        lines.append(f"{fax_lbl}{sep}{fax_clean}")

    if emails:
        if len(emails) >= 2 and (compact_contacts or rng.random() < 0.60):
            lines.append(f"{em_lbl}{sep}{', '.join(emails)}")
        else:
            for em in emails:
                lines.append(f"{em_lbl}{sep}{em}")
    for w_str in webs:
        w_lbl = (
            rng.choice(["Web", "Website", ""])
            if caption_casing != "upper"
            else rng.choice(["WEB", "WEBSITE", ""])
        )
        lines.append(f"{w_lbl}{sep}{w_str}" if w_lbl else w_str)
    if swift_bic:
        sw_lbl = rng.choice(["SWIFT", "SWIFT/BIC", "BIC"])
        lines.append(f"{sw_lbl}{sep}{swift_bic}")
    return lines


def _format_location(loc: Mapping[str, Any] | None, rng: random.Random | None = None) -> str:
    if not loc:
        return ""
    name = str(loc.get("name") or "").strip()
    country = str(loc.get("country") or "").strip()
    if name and country and country.lower() not in name.lower():
        cty_disp = _format_country_surface(country, name, rng)
        return f"{name}, {cty_disp}"
    return name or country


def _format_service_mode_parts(
    sm: Mapping[str, Any] | None, rng: random.Random | None = None
) -> tuple[str, str]:
    """Return `(load_mode_str, handover_str)` with authentic real-B/L surface diversity."""
    if not sm:
        return "", ""
    load_s = ""
    hand_s = ""
    if sm.get("loadMode"):
        lm = str(sm["loadMode"])
        if rng is not None:
            lm_pool = {
                "FULL_CONTAINER_LOAD": ("FCL/FCL", "FCL/FCL", "FCL/FCL", "FCL", "FCL", "FCL-FCL"),
                "LESS_THAN_CONTAINER_LOAD": ("LCL/LCL", "LCL", "LCL", "LCL-LCL"),
                "FCL_TO_LCL": ("FCL/LCL", "FCL-LCL"),
                "LCL_TO_FCL": ("LCL/FCL", "LCL-FCL"),
                "BREAKBULK": ("BREAKBULK", "BREAK BULK"),
            }.get(lm)
            load_s = rng.choice(lm_pool) if lm_pool else _LOAD_MODE_SHORT.get(lm, lm)
        else:
            load_s = _LOAD_MODE_SHORT.get(lm, lm)
    if sm.get("originHandover") and sm.get("destinationHandover"):
        o_k = str(sm["originHandover"])
        d_k = str(sm["destinationHandover"])
        o = _ORIGIN_HANDOVER_SHORT.get(o_k, o_k)
        d = _DEST_HANDOVER_SHORT.get(d_k, d_k)
        if rng is not None:
            if o_k == "PORT" and d_k == "PORT" and rng.random() < 0.50:
                hand_s = "PORT TO PORT"
            elif o_k == "FREE_IN" and d_k == "FREE_OUT":
                hand_s = rng.choices(
                    [
                        "FREE IN / FREE OUT",
                        "FREE IN FREE OUT",
                        "FREE IN/FREE OUT",
                        "FI/FO",
                        "FI-FO",
                    ],
                    weights=[0.30, 0.28, 0.18, 0.16, 0.08],
                    k=1,
                )[0]
            else:
                if o_k == "FREE_IN" and rng.random() < 0.65:
                    o = "FREE IN"
                if d_k == "FREE_OUT" and rng.random() < 0.65:
                    d = "FREE OUT"
                sep_h = rng.choices(["/", " / ", "-"], weights=[0.58, 0.26, 0.16], k=1)[0]
                hand_s = f"{o}{sep_h}{d}"
        else:
            hand_s = f"{o}/{d}"
    return load_s, hand_s


def _format_service_mode(sm: Mapping[str, Any] | None, rng: random.Random | None = None) -> str:
    load_s, hand_s = _format_service_mode_parts(sm, rng)
    return " ".join(p for p in (load_s, hand_s) if p)


def _format_originals(n: int | None, rng: random.Random) -> str:
    if n is None:
        return ""
    word = _NUM_WORDS.get(n, str(n))
    if n == 0:
        # Strictly unambiguous zero formats (NEVER '0/THREE', which conflicts with 3 originals!)
        return rng.choices(
            ["ZERO (0)", "0 (ZERO)", "0/0", "ZERO", "0"],
            weights=[0.42, 0.18, 0.16, 0.14, 0.10],
            k=1,
        )[0]
    style = rng.choices(
        [
            "seq_num_slash",
            "seq_slash",
            "seq_of",
            "word_paren",
            "num_paren",
            "bare",
            "word_only",
            "zero_pad",
        ],
        weights=[0.16, 0.14, 0.08, 0.24, 0.14, 0.10, 0.08, 0.06],
        k=1,
    )[0]
    if style == "seq_num_slash":
        # Authentic '3/3', '1/3', '1/1' format (never 0/N for non-zero originals!)
        seq_k = rng.choice([1, n]) if n >= 2 else 1
        return f"{seq_k}/{n}"
    if style == "seq_slash":
        seq_k = rng.choice([1, n]) if n >= 2 else 1
        return f"{seq_k}/{word}"
    if style == "seq_of" and n >= 1:
        seq_k = rng.randint(1, n)
        return f"{seq_k} OF {word}"
    if style == "word_paren":
        return f"{word} ({n})"
    if style == "num_paren":
        return f"{n} ({word})"
    if style == "word_only":
        return word
    if style == "zero_pad" and 1 <= n <= 9:
        return f"{n:02d}"
    return str(n)


def _synth_ctr_tare_kg(ctr: Mapping[str, Any], rng: random.Random) -> int:
    """Realistic ISO container tare weight (kg) matching real CMA CGM / Maersk / MSC B/L tables."""
    sz = str(ctr.get("sizeCategory") or "")
    tp = str(ctr.get("typeCategory") or "")
    if "TWENTY" in sz:
        return rng.choice([2100, 2160, 2180, 2200, 2230, 2250, 2280, 2320])
    if "FORTY_FIVE" in sz:
        return rng.choice([4630, 4700, 4750, 4800])
    if tp == "REFRIGERATED":
        return rng.choice([4070, 4150, 4400, 4520, 4630])
    return rng.choice([3700, 3740, 3780, 3800, 3840, 3900, 3980])


def _format_seal_html(
    seal: Mapping[str, Any], rng: random.Random, *, allow_bare: bool = True
) -> str:
    """Render seal caption + non-breaking atomic seal ID so narrow columns wrap before the ID.

    Real B/Ls print ~61.6% of seals bare/unlabeled (relying on column headers or row structure)
    and ~38.4% with explicit prefixes (`SEAL:`, `SEAL NO.`, `SEAL/`, `C.S.NO:`, or role captions).
    """
    num = str(seal["sealNumber"])
    sp = seal.get("sealingParty")
    if sp is not None:
        cap, sep, heading = owned_caption(sp, rng)
        prefix = "Seal Number:<br/>" if heading else ""
        return f"{prefix}{_nw(cap)}{sep}{_nw(num)}"
    return _neutral_seal_prefix(rng, allow_bare) + _nw(num)


def _neutral_seal_prefix(rng: random.Random, allow_bare: bool) -> str:
    if allow_bare and rng.random() < 0.60:
        return ""
    # Include authentic negative-contrast bare seal prefixes (`SEAL/`, `C.S.NO:`, `A.S.NO:`) with sealingParty=None!
    cap = rng.choices(
        ["SEAL:", "SEAL NO.", "Seal:", "SEAL/", "C.S.NO:", "A.S.NO:", "SL:"],
        weights=[0.30, 0.22, 0.14, 0.12, 0.08, 0.07, 0.07],
        k=1,
    )[0]
    return _nw(cap) + ("" if cap in ("SEAL/", "C.S.NO:", "SL:") else " ")


@dataclass(slots=True)
class _InlineSealStyle:
    """Share the first neutral seal caption across one running equipment list."""

    prefix: str | None = None

    def __call__(self, number: str, rng: random.Random) -> str:
        # Consume the ordinary draw even when sharing. Otherwise changing one
        # list would silently redraw subsequent quantities, terms and pages.
        proposal = _neutral_seal_prefix(rng, True)
        if self.prefix is None:
            self.prefix = proposal
        return self.prefix + _nw(number)


def _format_second_seal_subline(seal: Mapping[str, Any], rng: random.Random) -> str:
    """Format a 2nd/3rd container seal as a separate sub-line matching Val[14]/Val[22] real patterns."""
    if seal.get("sealingParty"):
        return _format_seal_html(seal, rng, allow_bare=False)
    num = str(seal["sealNumber"])
    lbl = rng.choice(["SEAL/", "SEAL NO:", "A.S.NO:", "2ND SEAL:", "SEAL : ", "E-SEAL: "])
    if lbl.endswith("/") or lbl.endswith(" "):
        return f"{_nw(lbl)}{_nw(num)}"
    return f"{_nw(lbl)} {_nw(num)}"


def _format_eq_size_type(ctr: Mapping[str, Any], rng: random.Random) -> str:
    sz = ctr.get("sizeCategory")
    tp = ctr.get("typeCategory")
    if sz is None and tp is None:
        return str(ctr["typeDescription"]) if ctr.get("typeDescription") else ""
    key = (sz, tp)
    if key in _SIZE_TYPE_WEIGHTED_SURFACES:
        weighted = _SIZE_TYPE_WEIGHTED_SURFACES[key]
        return rng.choices([s for s, _ in weighted], weights=[w for _, w in weighted], k=1)[0]
    if ctr.get("typeDescription"):
        return str(ctr["typeDescription"])
    return "40'HC"


_PREFIX_LENGTH = {
    "TWENTY_FOOT_STANDARD_HEIGHT": "20",
    "TWENTY_FOOT_HIGH_CUBE": "20",
    "FORTY_FOOT_STANDARD_HEIGHT": "40",
    "FORTY_FOOT_HIGH_CUBE": "40",
    "FORTY_FIVE_FOOT_HIGH_CUBE": "45",
}
_HIGH_CUBE_ISO_SIZE = {
    "TWENTY_FOOT_HIGH_CUBE": "25",
    "FORTY_FOOT_HIGH_CUBE": "45",
    "FORTY_FIVE_FOOT_HIGH_CUBE": "L5",
}


def _format_eq_size_prefix_token(ctr: Mapping[str, Any], rng: random.Random) -> str:
    """The prefix replaces the row's entire equipment declaration."""
    sz = str(ctr.get("sizeCategory") or "")
    tp = str(ctr.get("typeCategory") or "")
    sz_num = _PREFIX_LENGTH.get(sz)
    if not sz_num:
        return ""
    if sz in _HIGH_CUBE_ISO_SIZE:
        # Literal-foot 40RH/40HR establish high-cube reefer. Bare 40RF and 40HI
        # default to standard height, so use ISO dimensions for insulated boxes.
        if tp == "REFRIGERATED" and sz_num == "40":
            tp_tok = rng.choice(("RH", "HR"))
        elif tp == "INSULATED":
            sz_num = _HIGH_CUBE_ISO_SIZE[sz]
            tp_tok = rng.choice(("H5", "H6"))
        elif tp in ("REFRIGERATED", "REFRIGERATED_AND_HEATED"):
            sz_num = _HIGH_CUBE_ISO_SIZE[sz]
            tp_tok = "R0" if tp == "REFRIGERATED" else "R1"
        else:
            tp_tok = rng.choice(("HC", "HQ"))
    else:
        # Keep both draws in the same order so later fields retain their seeded choices.
        tp_tok = {
            "GENERAL_PURPOSE": rng.choice(("GP", "DC", "DV")),
            "VENTILATED_GENERAL_PURPOSE": "VH",
            "REFRIGERATED": rng.choice(("RE", "RF")),
            "REFRIGERATED_AND_HEATED": "RT",
            "OPEN_TOP": "OT",
            "PLATFORM": "PL",
            "PLATFORM_FIXED": "PF",
            "PLATFORM_COLLAPSIBLE": "PC",
            "PRESSURIZED_TANK": "TK",
            "DRY_BULK": "BU",
        }.get(tp, "")
        if tp == "INSULATED":
            # The prior length-only form used no random spacing draw.
            return f"{sz_num}HI"
    if not tp_tok:
        return f"{sz_num}'"
    return f"{sz_num} {tp_tok}" if rng.random() < 0.55 else f"{sz_num}{tp_tok}"


def _format_eq_id_surface(eq_id: str, style: str, *, size_prefix_tok: str = "") -> str:
    """Format canonical 11-char ISO 6346 ID with realistic real-B/L spacing/hyphenation/size-prefix."""
    s = str(eq_id or "").strip().upper()
    if len(s) != 11 or style == "plain":
        return s
    if style == "space":
        return f"{s[:4]} {s[4:]}"
    if style == "hyphen":
        return f"{s[:10]}-{s[10]}"
    if style == "dot_hyphen":
        return f"{s[:4]} {s[4:7]}.{s[7:10]}-{s[10]}"
    if style == "size_prefix" and size_prefix_tok:
        return f"{size_prefix_tok}-{s}"
    return s


def _format_measure(
    m: Mapping[str, Any] | None,
    rng: random.Random,
    *,
    style: str = "space",
    unit_override: str | None = None,
) -> str:
    if not m or m.get("value") is None:
        return ""
    raw_val = m["value"]
    unit = (
        unit_override
        if unit_override is not None
        else rng.choice(_UNIT_SURFACES.get(str(m["unit"]), (str(m["unit"]).upper(),)))
    )
    # Preserve exact mathematical value matching target JSON (ZERO 3dp -> 2dp rounding loss!)
    if style == "leading_zero":
        # Authentic ERP fixed-width zero-padded OCR numbers (`0020.0 KGS`, `00145.500 KGS`, `008.450 CBM`)
        # -> JSON target stays valid canonical float/int without leading zeros (fixes doc_2c01b1d0 crash!).
        val_f = float(raw_val)
        raw_str = f"{val_f:.6f}".rstrip("0").rstrip(".")
        dp = len(raw_str.split(".")[1]) if "." in raw_str else 0
        eff_dp = max(1, dp) if dp <= 2 else dp
        base_s = f"{val_f:.{eff_dp}f}"
        pad = "00" if val_f < 1000.0 else "0"
        num_s = f"{pad}{base_s}"
        return f"{num_s} {unit}" if rng.random() < 0.80 else f"{num_s}{unit}"
    if style == "euro_dot_comma":
        val_f = float(raw_val)
        raw_str = f"{val_f:.6f}".rstrip("0").rstrip(".")
        dp = len(raw_str.split(".")[1]) if "." in raw_str else 0
        eff_dp = max(2, dp) if dp <= 2 else dp
        if eff_dp == 2 and rng.random() < 0.45:
            eff_dp = 3
        if rng.random() < 0.42:
            # Bare European comma-decimal without dot thousands sep (e.g. `1564,000 KGS`, `719,000 KG`, `350,00 KGS`)
            num_s = f"{val_f:.{eff_dp}f}".replace(".", ",")
        else:
            us_s = f"{val_f:,.{eff_dp}f}"
            num_s = us_s.replace(",", "_").replace(".", ",").replace("_", ".")
        return f"{num_s} {unit}" if rng.random() < 0.78 else f"{num_s}{unit}"
    if isinstance(raw_val, int):
        if style == "trailing3":
            num_s = f"{float(raw_val):.3f}"
        elif style == "nospace":
            num_s = f"{float(raw_val):.2f}" if rng.random() < 0.65 else f"{raw_val:d}"
        else:
            num_s = f"{raw_val:,d}" if rng.random() < 0.55 else f"{float(raw_val):,.2f}"
    else:
        val = float(raw_val)
        raw_str = f"{val:.6f}".rstrip("0").rstrip(".")
        dp = len(raw_str.split(".")[1]) if "." in raw_str else 0
        if dp >= 3:
            num_s = f"{val:.{dp}f}" if style == "nospace" else f"{val:,.{dp}f}"
        elif style == "trailing3":
            num_s = f"{val:.3f}" if rng.random() < 0.6 else f"{val:,.3f}"
        elif dp == 2:
            num_s = f"{val:.2f}" if style == "nospace" else f"{val:,.2f}"
        elif dp == 1:
            if style == "nospace":
                num_s = f"{val:.3f}" if rng.random() < 0.5 else f"{val:.2f}"
            else:
                num_s = f"{val:,.2f}" if rng.random() < 0.55 else f"{val:,.1f}"
        else:
            num_s = (
                f"{val:.2f}"
                if style == "nospace"
                else (f"{val:,.2f}" if rng.random() < 0.65 else f"{round(val):,d}")
            )
    if style == "bare_under_hdr":
        return num_s
    if style == "nospace":
        return f"{num_s}{unit}"
    return f"{num_s} {unit}"


def _svg_carrier_logo(carrier_name: str, accent: str) -> str:
    words = [w for w in carrier_name.split() if w]
    initials = "".join(w[0] for w in words[:3]).upper()
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 180 42" '
        f'style="width:100%;height:100%;display:block;">'
        f'<rect x="2" y="4" width="34" height="34" rx="4" fill="{accent}"/>'
        f'<path d="M8 26 L19 11 L30 26 Z" fill="none" stroke="#ffffff" stroke-width="2.2"/>'
        f'<line x1="7" y1="30" x2="31" y2="30" stroke="#ffffff" stroke-width="1.8"/>'
        f'<text x="44" y="21" font-family="Liberation Sans, sans-serif" font-size="11.5" '
        f'font-weight="700" fill="{accent}">{_esc(initials)} MARITIME</text>'
        f'<text x="44" y="34" font-family="Liberation Sans, sans-serif" font-size="6.8" '
        f'fill="#555555">{_esc(carrier_name[:28])}</text>'
        f"</svg>"
    )


def _rect_overlaps_any(
    rect: tuple[float, float, float, float], boxes: Sequence[MacroZoneBox]
) -> bool:
    rx1, ry1, rx2, ry2 = rect
    for b in boxes:
        if not b.present:
            continue
        if min(rx2, b.x2) > max(rx1, b.x1) + 0.004 and min(ry2, b.y2) > max(ry1, b.y1) + 0.004:
            return True
    return False


def verify_page0_slots_non_overlapping(
    slots: Mapping[str, MacroZoneBox], *, tol: float = 1e-4
) -> list[tuple[str, str]]:
    """Return any pairs of present Page-0 fine slots (excluding cargo_body/header) that overlap."""
    keys = [k for k, b in slots.items() if b.present and k not in ("cargo_header", "cargo_body")]
    overlaps: list[tuple[str, str]] = []
    for i, ka in enumerate(keys):
        ba = slots[ka]
        for kb in keys[i + 1 :]:
            bb = slots[kb]
            if (
                min(ba.x2, bb.x2) > max(ba.x1, bb.x1) + tol
                and min(ba.y2, bb.y2) > max(ba.y1, bb.y1) + tol
            ):
                overlaps.append((ka, kb))
    return overlaps


def _make_zone_box(
    x1: float, y1: float, x2: float, y2: float, *, align: str = "left", font_h: float = 0.010
) -> MacroZoneBox:
    return MacroZoneBox(
        present=True,
        x1=round(x1, 4),
        y1=round(y1, 4),
        x2=round(x2, 4),
        y2=round(y2, 4),
        font_height_norm=font_h,
        line_pitch_norm=round(font_h * 1.4, 4),
        align=align,
    )


def _estimate_wrapped_lines(
    plain_lines: Sequence[str],
    box_w_mm: float,
    font_pt: float,
    *,
    is_mono: bool = False,
    extra_h_pad_mm: float = 0.0,
) -> int:
    """Estimate physical wrapped line count for `plain_lines` inside `box_w_mm` at `font_pt`,
    respecting uppercase/bold glyph width, actual horizontal padding/margin, and word wrapping."""
    # Realistic uppercase Liberation Sans (~0.66em) & Mono (~0.74em) prevents overflow:hidden clipping!
    char_w_mm = font_pt * 0.3528 * (0.74 if is_mono else 0.66)
    usable_w = max(8.0, box_w_mm - 3.0 - extra_h_pad_mm)
    chars_per_line = max(5, int(usable_w / max(char_w_mm, 0.35)))
    total = 0
    for idx_l, ln in enumerate(plain_lines):
        s = ln.strip()
        if not s:
            continue
        # Line 0 is often bold (`<b>` party name / vessel / voyage), ~8% wider
        cpl_eff = max(5, int(chars_per_line * 0.92)) if idx_l == 0 else chars_per_line
        words = s.split()
        cur = 0
        lines_for_s = 1
        for w in words:
            wlen = len(w)
            if cur == 0:
                if wlen > cpl_eff:
                    lines_for_s += math.ceil(wlen / cpl_eff) - 1
                    cur = wlen % cpl_eff or cpl_eff
                else:
                    cur = wlen
            elif cur + 1 + wlen <= cpl_eff:
                cur += 1 + wlen
            else:
                lines_for_s += 1
                if wlen > cpl_eff:
                    lines_for_s += math.ceil(wlen / cpl_eff) - 1
                    cur = wlen % cpl_eff or cpl_eff
                else:
                    cur = wlen
        total += lines_for_s
    return max(1, total)


def _fit_font_pt(
    box: MacroZoneBox,
    plain_lines: Sequence[str],
    *,
    page_w_mm: float,
    page_h_mm: float,
    has_caption: bool,
    max_pt: float,
    min_pt: float = 5.2,
    is_mono: bool = False,
    extra_v_pad_mm: float = 0.0,
    extra_h_pad_mm: float = 0.0,
) -> tuple[float, float]:
    """Compute `(font_pt, line_height)` so all `plain_lines` fit strictly inside `box.height`."""
    bw_mm = max(12.0, box.width * page_w_mm)
    bh_mm = max(4.5, box.height * page_h_mm)
    cap_mm = 2.8 if has_caption else 0.5
    avail_h_mm = max(2.4, bh_mm - cap_mm - 2.2 - extra_v_pad_mm)

    for step in range(44):
        pt = max(min_pt, max_pt - step * 0.20)
        lh = 1.12 if pt < 5.6 else (1.16 if pt < 7.2 else 1.18)
        eff_w_pt = pt if is_mono else pt * 1.10
        n_lines = _estimate_wrapped_lines(
            plain_lines, bw_mm, eff_w_pt, is_mono=is_mono, extra_h_pad_mm=extra_h_pad_mm
        )
        needed_mm = n_lines * (pt * 0.3528 * lh)
        if needed_mm <= avail_h_mm or pt <= min_pt:
            return round(pt, 2), lh
    return min_pt, 1.12


def _cell_div_fit(
    slot_name: str,
    box: MacroZoneBox,
    caption: str,
    html_lines: Sequence[str],
    plain_lines: Sequence[str],
    theme: HtmlTheme,
    *,
    page_w_mm: float,
    page_h_mm: float,
    max_pt: float = 9.4,
    extra_cls: str = "",
    rng: random.Random | None = None,
    profile: PageTypographyProfile | None = None,
) -> str:
    if not box.present:
        return ""
    is_mono = "Mono" in theme.data_font or "Courier" in theme.data_font
    non_empty_lines = [p for p in plain_lines if p.strip()]
    box_h_mm = box.height * page_h_mm
    inline_cap = (
        bool(caption)
        and len(non_empty_lines) <= 1
        and ((box_h_mm < 8.4) or ((slot_name not in _NO_INLINE_CAP_SLOTS) and (box_h_mm < 9.2)))
    )
    effective_plain = (
        [f"{caption}: {plain_lines[0]}"] if (inline_cap and plain_lines) else list(plain_lines)
    )
    dense_cell = len(non_empty_lines) >= 5 or (box.width * page_w_mm < 46.0)
    collapsed_grid = bool(profile is not None and profile.use_collapsed_grid)
    max_pad = min(
        1.2 if (dense_cell or collapsed_grid) else 3.6, max(0.6, box.height * page_h_mm * 0.12)
    )
    pad_top = round(rng.uniform(0.5, max_pad), 1) if (rng is not None and not inline_cap) else 0.8
    val_mt = (
        round(rng.uniform(0.2, min(0.8 if dense_cell else 1.8, max_pad * 0.5)), 1)
        if (rng is not None and not inline_cap)
        else 0.0
    )
    h_pad = 1.6 if (theme.tight_gutters or collapsed_grid) else 3.0
    val_ml = (
        round(
            rng.uniform(
                0.0,
                min(
                    4.0 if dense_cell else 12.0,
                    max(1.0, box.width * page_w_mm * (0.04 if dense_cell else 0.09)),
                ),
            ),
            1,
        )
        if (
            rng is not None
            and not inline_cap
            and slot_name not in ("header_banner", "voyage_number", "bl_number")
        )
        else 0.0
    )
    # Pre-printed form overlay mode (~22% of ruled forms): shift typed data gently relative to
    # pre-printed caption while reserving the offset BEFORE font-fit so ZERO lines ever clip!
    if (
        profile is not None
        and profile.preprinted_overlay
        and not inline_cap
        and not dense_cell
        and slot_name not in ("header_banner",)
    ):
        val_ml = round(
            min(val_ml + profile.overlay_dx_px, max(4.0, box.width * page_w_mm * 0.12)), 1
        )
        val_mt = round(
            min(val_mt + profile.overlay_dy_px, max(1.2, box.height * page_h_mm * 0.14)), 1
        )

    target_pt, cap_pt = compute_flow_target_pt(
        box,
        page_h_mm=page_h_mm,
        default_max_pt=max_pt,
        theme_scale=theme.value_font_scale,
        profile=profile,
    )
    extra_h_mm = (val_ml + 2.0 * h_pad) * 0.2646 + 1.0
    # Account accurately for multi-line wrapped captions so narrow/shallow boxes NEVER clip!
    cap_avail_w_mm = max(10.0, box.width * page_w_mm - 2.0 * h_pad * 0.2646 - 1.0)
    if (box_h_mm < 12.0 or dense_cell) and not inline_cap:
        cap_pt = round(min(cap_pt, 4.8 if box_h_mm < 8.8 else 5.2), 2)
    cap_lines = (
        max(1, math.ceil((len(caption) * cap_pt * 0.66 * 0.3528) / cap_avail_w_mm))
        if (caption and not inline_cap)
        else 0
    )
    if cap_lines > 1 and box.height * page_h_mm < 12.5:
        cap_pt = round(min(cap_pt, 4.8), 2)
        cap_lines = max(1, math.ceil((len(caption) * cap_pt * 0.66 * 0.3528) / cap_avail_w_mm))
    cap_h_mm = (cap_lines * cap_pt * 0.3528 * 1.24 + 1.2) if cap_lines else 0.4
    extra_v_mm = (pad_top + val_mt) * 0.2646 + max(0.0, cap_h_mm - 2.4) + 1.4
    # Bold uppercase IDs (B/L No., Booking No., Voyage) are ~22% wider than regular proportional text
    # and use white-space:nowrap, so enforce an explicit single-line horizontal width ceiling!
    is_id_slot = slot_name in ("bl_number", "booking_export_ref", "voyage_number")
    eff_is_mono = is_mono or is_id_slot
    eff_max_pt = target_pt
    if is_id_slot and non_empty_lines:
        longest_id = max(len(ln.strip()) for ln in effective_plain if ln.strip())
        if longest_id >= 8:
            avail_id_w_mm = max(12.0, box.width * page_w_mm - extra_h_mm - 2.0)
            id_w_factor = 0.80 if slot_name == "bl_number" else 0.74
            single_line_cap_pt = avail_id_w_mm / (longest_id * id_w_factor * 0.3528)
            eff_max_pt = min(eff_max_pt, max(4.6, single_line_cap_pt))
    font_pt, lh = _fit_font_pt(
        box,
        effective_plain,
        page_w_mm=page_w_mm,
        page_h_mm=page_h_mm,
        has_caption=(bool(caption) and not inline_cap),
        max_pt=eff_max_pt,
        min_pt=5.2,
        is_mono=eff_is_mono,
        extra_v_pad_mm=extra_v_mm,
        extra_h_pad_mm=extra_h_mm,
    )
    # Ensure caption never visually dwarfs body text on tight slots
    cap_pt = round(min(cap_pt, max(4.6, font_pt * 0.88)), 2)
    align = "left" if slot_name in _FORCE_LEFT_SLOTS else box.align
    if (
        slot_name == "bl_number"
        and align == "left"
        and box.x2 >= 0.85
        and box.y1 <= 0.12
        and rng is not None
        and rng.random() < 0.38
    ):
        align = "right"
    cls = f"zone {'ruled' if theme.ruled_cells else 'open'} {extra_cls}".strip()
    style = (
        f"left:{box.x1 * 100:.3f}%;top:{box.y1 * 100:.3f}%;width:{box.width * 100:.3f}%;"
        f"height:{box.height * 100:.3f}%;font-size:{font_pt:.2f}pt;line-height:{lh:.2f};"
        f"text-align:{align};padding:{pad_top:.1f}px {h_pad:.1f}px 1.2px {h_pad:.1f}px;"
    )
    if inline_cap:
        val_txt = html_lines[0] if html_lines else "&nbsp;"
        return (
            f'<div class="{cls}" style="{style}">'
            f'<span class="cap-inl" style="font-size:{cap_pt:.2f}pt;">{_esc(caption)}:</span> '
            f'<span class="val">{val_txt}</span></div>'
        )
    non_empty_plain = [p for p in plain_lines if p.strip()]
    side_by_side = (
        bool(caption)
        and (
            slot_name
            in (
                "port_of_loading",
                "port_of_discharge",
                "place_of_receipt",
                "place_of_delivery",
                "vessel_voyage",
            )
        )
        and (box.width >= 0.42)
        and (len(non_empty_plain) == 1)
        and (len(non_empty_plain[0]) <= 22)
        and (len(caption) <= 24)
        and (rng is not None and rng.random() < 0.16)
    )
    if side_by_side:
        val_txt = html_lines[0] if html_lines else "&nbsp;"
        sbs_box = box.model_copy(update={"x2": box.x1 + box.width * 0.56})
        sbs_pt, sbs_lh = _fit_font_pt(
            sbs_box,
            non_empty_plain,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            has_caption=False,
            max_pt=min(target_pt, 9.6),
            min_pt=5.6,
            is_mono=is_mono,
        )
        sbs_style = (
            f"left:{box.x1 * 100:.3f}%;top:{box.y1 * 100:.3f}%;width:{box.width * 100:.3f}%;"
            f"height:{box.height * 100:.3f}%;font-size:{sbs_pt:.2f}pt;line-height:{sbs_lh:.2f};"
            f"padding:1.5px {h_pad:.1f}px;display:flex;align-items:center;justify-content:space-between;gap:18px;"
        )
        return (
            f'<div class="{cls}" style="{sbs_style}">'
            f'<div class="cap" style="font-size:{cap_pt:.2f}pt;margin:0;flex:0 0 auto;white-space:nowrap;">{_esc(caption)}</div>'
            f'<div class="val" style="flex:1 1 auto;text-align:left;padding-left:6px;">{val_txt}</div></div>'
        )
    cap_html = (
        f'<div class="cap" style="font-size:{cap_pt:.2f}pt;">{_esc(caption)}</div>'
        if caption
        else ""
    )
    joined_lines = "<br/>".join(html_lines)
    return (
        f'<div class="{cls}" style="{style}">{cap_html}'
        f'<div class="val" style="margin-top:{val_mt:.1f}px;margin-left:{val_ml:.1f}px;">{joined_lines}</div></div>'
    )


def compile_flow_document_to_html(
    page0: MacroLayoutBlueprint,
    cont_pages: Sequence[ContinuationPageBlueprint],
    scenario: Mapping[str, Any],
    *,
    seed: int = 42,
    theme_override: HtmlTheme | None = None,
    phrase_bank: Mapping[str, Any] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Compile a Flow multi-page blueprint + pure R35 scenario into print-grade HTML/CSS."""
    rng = random.Random(seed)
    theme = theme_override or select_theme(page0, rng)
    pb = phrase_bank or {}

    tgt = scenario["target"]
    opts = scenario.get("render_options") or {}
    party_id_placement = str(opts.get("party_id_placement", "PARTY_BOX"))
    party_id_mentions_opt = opts.get("party_id_mentions") or {}
    cargo_qty_mode = str(opts.get("cargo_qty_mode") or "equal")
    alloc_pkg_index = int(opts.get("alloc_pkg_index") or 0)
    c0_short_non_roro = bool(opts.get("c0_short_non_roro", False))
    c0_iso_ref_distractor = str(opts.get("c0_iso_ref_distractor") or "").strip()
    interleave_seal_subrow = bool(opts.get("interleave_seal_subrow", False))
    marks_distractor_ctr = bool(opts.get("interleave_ctr_in_marks_col", True))
    cross_line_pkg_generic = bool(opts.get("cross_line_generic_pkg_header", False))
    include_negative_clauses = bool(opts.get("include_negative_legal_clauses", True))
    vessel_prefix = str(opts.get("vessel_prefix", ""))
    voyage_prefix = str(opts.get("voyage_prefix", ""))
    date_format = str(opts.get("date_format", "iso"))
    hs_dotted = bool(opts.get("hs_dotted", False))
    hs_surface_style = str(opts.get("hs_surface_style") or ("dotted" if hs_dotted else "plain"))
    contact_name_bare_line = bool(opts.get("contact_name_bare_line", False))
    bare_to_order_consignee = bool(opts.get("bare_to_order_consignee", False))
    caption_casing = str(
        opts.get("caption_casing")
        or rng.choices(["title", "upper", "mixed_inst"], weights=[0.55, 0.30, 0.15], k=1)[0]
    )
    contact_no_space = bool(opts.get("contact_no_space", rng.random() < 0.48))
    inline_bl_number = bool(opts.get("inline_bl_number", rng.random() < 0.30))
    show_carrier_hq = bool(opts.get("show_carrier_hq_distractor", rng.random() < 0.45))
    carrier_hq_line = str(opts.get("carrier_hq_line") or "")
    show_giant_wordmark = bool(opts.get("show_giant_wordmark", rng.random() < 0.65))
    dense_p0_legal = bool(opts.get("dense_p0_legal", True))
    flat_cargo_typography = bool(opts.get("flat_cargo_typography", rng.random() < 0.55))
    show_totals_bar = bool(opts.get("show_totals_bar", rng.random() < 0.30))
    inline_to_order = bool(opts.get("inline_to_order", rng.random() < 0.50))
    slash_ctr_rows = bool(opts.get("slash_ctr_rows", False))
    sm_placement = str(opts.get("sm_placement") or "cargo")
    bl_bare_numeric_ref = str(opts.get("bl_bare_numeric_ref") or "")
    ctr_id_surface_style = str(opts.get("ctr_id_surface_style", "plain"))
    measure_surface_style = str(opts.get("measure_surface_style", "space"))
    delivery_agent_in_footer = bool(opts.get("delivery_agent_in_footer", False))
    delivery_agent_placement = str(
        opts.get("delivery_agent_placement") or ("footer" if delivery_agent_in_footer else "upper")
    )
    origin_placement = str(opts.get("origin_placement", "cargo_or_marks"))
    sob_in_cargo = bool(opts.get("sob_in_cargo", False))
    sob_only_in_cargo = bool(opts.get("sob_only_in_cargo", False))
    invoice_date_distractor = str(opts.get("invoice_date_distractor") or "")
    cargo_boilerplate_hdr = bool(opts.get("cargo_boilerplate_hdr", False))
    freight_cargo_only = bool(opts.get("freight_cargo_only", False))
    cargo_freight_stamp = bool(opts.get("cargo_freight_stamp", False) or freight_cargo_only)
    fax_distractors = opts.get("fax_distractors") or {}
    acid_distractor = str(opts.get("acid_distractor") or "")
    acid_prefix_tin_only = bool(opts.get("acid_prefix_tin_only", False))
    non_pid_reference_distractors = [
        str(x) for x in (opts.get("non_pid_reference_distractors") or []) if str(x).strip()
    ]
    demurrage_free_time_distractor = str(opts.get("demurrage_free_time_distractor") or "")
    final_dest_in_cargo = bool(opts.get("final_dest_in_cargo", False))
    corridor_opt = str(opts.get("corridor") or "")
    vin_distractor = str(opts.get("vin_distractor") or "")
    separate_vessel_voyage_boxes = bool(opts.get("separate_vessel_voyage_boxes", False))
    per_ctr_measures: Mapping[str, Mapping[str, Any]] = opts.get("per_ctr_measures") or {}
    dual_imperial_units = bool(opts.get("dual_imperial_units", False))
    empty_payable_at_caption = bool(opts.get("empty_payable_at_caption", False))
    empty_forwarding_agent_box = bool(opts.get("empty_forwarding_agent_box", False))
    net_weight_in_desc = bool(opts.get("net_weight_in_desc", False))
    party_add_prefix: Mapping[str, Any] = opts.get("party_add_prefix") or {}
    empty_delivery_agent_box = bool(opts.get("empty_delivery_agent_box", False))
    footer_carrier_contact = str(opts.get("footer_carrier_contact") or "")
    footer_corporate_lines = [
        str(x) for x in (opts.get("footer_corporate_lines") or []) if str(x).strip()
    ]
    blank_route_mask_slots = set(opts.get("blank_route_mask_slots") or ())
    stack_per_ctr_wt_above_total = bool(opts.get("stack_per_ctr_wt_above_total", False))
    repeat_ctr_summary = bool(opts.get("repeat_ctr_summary", False))
    unbranded_logo_only = bool(opts.get("unbranded_logo_only", False))
    carrier_in_signature_only = bool(opts.get("carrier_in_signature_only", False))
    carrier_placement_style = str(
        opts.get("carrier_placement_style")
        or ("signature_only" if carrier_in_signature_only else "")
    )
    carrier_code_style = str(
        opts.get("carrier_code_style")
        or rng.choices(
            ["scac_colon", "scac_space", "carrier_code_colon", "dedicated_box"],
            weights=[0.35, 0.20, 0.25, 0.20],
            k=1,
        )[0]
    )
    non_imo_vessel_ref_distractor = str(opts.get("non_imo_vessel_ref_distractor") or "")
    exporter_country_distractor = str(opts.get("exporter_country_distractor") or "")
    exporter_country_code_distractor = str(opts.get("exporter_country_code_distractor") or "")
    package_surface_alias = opts.get("package_surface_alias")
    all_ctrs = list(tgt.get("containerInformation") or [])
    rider_plan = RiderPlan.resolve(
        tuple(c.condition.archetype for c in cont_pages),
        len(all_ctrs),
        keep_3_5_on_cover=bool(opts.get("keep_3_5_ctrs_on_p0", False)),
        repeat_cover=bool(opts.get("cross_page_ctr_repeat", False)),
    )
    # Resolve before any cover-only field is suppressed or page numbers are printed.
    spill_allowed = rider_plan.accepts_spill
    hs_on_rider = bool(spill_allowed and opts.get("hs_on_rider", False))
    net_wt_on_rider = bool(spill_allowed and opts.get("net_wt_on_rider", False))
    handling_on_rider = bool(spill_allowed and opts.get("handling_on_rider", False))
    party_id_on_rider = bool(spill_allowed and opts.get("party_id_on_rider", False))
    delivery_agent_on_rider = bool(spill_allowed and opts.get("delivery_agent_on_rider", False))
    marks_on_rider = bool(spill_allowed and opts.get("marks_on_rider", False))
    marks_in_desc_col = bool((not marks_on_rider) and opts.get("marks_in_desc_col", False))
    voyage_in_top_left_header = bool(opts.get("voyage_in_top_left_header", False))
    voyage_in_top_right_header = bool(opts.get("voyage_in_top_right_header", False))
    notify2_in_upper_opt = bool(opts.get("notify2_in_upper", False))
    transshipment_dedicated_cell = bool(opts.get("transshipment_dedicated_cell", False))
    dual_kg_col_mt_body = bool(opts.get("dual_kg_col_mt_body", False))
    carrier_office_distractor_cap = str(opts.get("carrier_office_distractor_cap") or "")
    carrier_office_distractor_lines = [
        str(x) for x in (opts.get("carrier_office_distractor_lines") or []) if str(x).strip()
    ]
    swift_bic_distractors: Mapping[str, Any] = opts.get("swift_bic_distractors") or {}
    negative_year_distractor = str(opts.get("negative_year_distractor") or "")
    combined_place_date_issue = bool(opts.get("combined_place_date_issue", False))
    explicit_ctr_table_hdr = bool(opts.get("explicit_ctr_table_hdr", False))
    unnumbered_captions_override = bool(opts.get("unnumbered_captions_override", False))
    form_version_footer = str(opts.get("form_version_footer") or "")
    cont_page_style = str(opts.get("cont_page_style") or "standard_rider")
    freight_checkbox_mode = bool(opts.get("freight_checkbox_mode", False))
    freight_payable_keyword_distractor = str(opts.get("freight_payable_keyword_distractor") or "")
    per_ctr_p0_rider_total_mode = bool(opts.get("per_ctr_p0_rider_total_mode", False))
    total_pkg_in_words_mode = bool(opts.get("total_pkg_in_words_mode", False))
    unquantified_secondary_pkg = bool(opts.get("unquantified_secondary_pkg", False))
    desc_glued_prefix_mode = str(opts.get("desc_glued_prefix_mode") or "")
    desc_glued_suffix_mode = str(opts.get("desc_glued_suffix_mode") or "")
    desc_repeat_mode = str(opts.get("desc_repeat_mode") or "")
    desc_on_rider_only = bool(spill_allowed and opts.get("desc_on_rider_only", False))
    desc_split_p0_rider = bool(spill_allowed and opts.get("desc_split_p0_rider", False))
    repeat_hs_per_ctr = bool(opts.get("repeat_hs_per_ctr", False))
    same_page_ctr_repeat = bool(opts.get("same_page_ctr_repeat", False))
    bottom_alloc_strip = bool(opts.get("bottom_alloc_strip", False))
    zero_cbm_placeholder = bool(opts.get("zero_cbm_placeholder", False))
    soc_container_tag = bool(opts.get("soc_container_tag", False))
    ctr_count_in_pkgs_col = bool(opts.get("ctr_count_in_pkgs_col", False))
    desc_disjoint_hs_interleave = bool(opts.get("desc_disjoint_hs_interleave", False))
    desc_semicolon_join = bool(opts.get("desc_semicolon_join", False))
    goods_description_lines_opt = opts.get("goods_description_lines")
    party_glued_name_addr: Mapping[str, Any] = opts.get("party_glued_name_addr") or {}
    party_glued_addr_contact: Mapping[str, Any] = opts.get("party_glued_addr_contact") or {}
    party_disjoint_interrupted: Mapping[str, Any] = opts.get("party_disjoint_interrupted") or {}
    disjoint_verbatim_segments: dict[str, list[str]] = {}
    num_style = rng.choices(["dot", "paren", "plain"], weights=[0.52, 0.36, 0.12], k=1)[0]

    page_w_mm = 210.0
    page_h_mm = round(page_w_mm / max(0.58, min(0.88, float(page0.page_aspect_ratio))), 1)
    total_pages = 1 + len(rider_plan.retained)

    typo_rng = random.Random(seed ^ 0x7F19)
    typo_profile = sample_page_typography_profile(
        page0,
        theme_show_frame=theme.show_page_frame,
        theme_ruled_cells=theme.ruled_cells,
        rng=typo_rng,
    )

    def cap_for(
        slot: str, default: str, num: str | None = None, *, box: MacroZoneBox | None = None
    ) -> str:
        max_c = 18 if (box is not None and box.present and box.width < 0.19) else None
        eff_num = None if unnumbered_captions_override else num
        picked = _pick_caption(
            slot,
            default,
            num_prefix=eff_num,
            theme=theme,
            phrase_bank=pb,
            rng=rng,
            max_chars=max_c,
            caption_casing=caption_casing,
            num_style=num_style,
        )
        return decorate_caption_non_ascii(picked, slot, typo_profile, rng)

    fit_cell = functools.partial(_cell_div_fit, profile=typo_profile)
    slots = prepare_page0_flow_slots(page0, profile=typo_profile)
    aux_eff = apply_print_transform_to_aux_slots(page0.aux_slots, typo_profile)

    def get_slot(name: str) -> MacroZoneBox:
        b = slots.get(name)
        return b if (b is not None and b.present) else MacroZoneBox(present=False)

    present_p0_boxes = [b for b in slots.values() if b.present]
    hull_x1 = min((b.x1 for b in present_p0_boxes), default=0.032)
    hull_x2 = max((b.x2 for b in present_p0_boxes), default=0.968)
    shipper_s = get_slot("shipper")
    gutter_x = (
        min(hull_x2 - 0.24, max(hull_x1 + 0.28, shipper_s.x2 + 0.005))
        if shipper_s.present and shipper_s.x2 < hull_x2 - 0.20
        else 0.5 * (hull_x1 + hull_x2)
    )
    # Detect 2-column split footer organically from Flow's actual generated footer geometry
    _ft_chk = get_slot("freight_terms")
    _sg_chk = get_slot("signature_stamp")
    _pi_chk = get_slot("place_of_issue")
    is_split_footer_topo = bool(
        (_ft_chk.present and _sg_chk.present and abs(_ft_chk.x1 - _sg_chk.x1) >= 0.22)
        or (_ft_chk.present and _pi_chk.present and abs(_ft_chk.x1 - _pi_chk.x1) >= 0.22)
    )

    if typo_profile.use_non_ascii_glyphs and show_carrier_hq and not carrier_hq_line:
        carrier_hq_line = sample_intl_non_ascii_hq_line(rng)
    elif typo_profile.use_non_ascii_glyphs and show_carrier_hq and rng.random() < 0.65:
        carrier_hq_line = sample_intl_non_ascii_hq_line(rng)

    doc_type = str(tgt.get("documentType") or "BILL_OF_LADING")
    hdr_box = get_slot("header_banner")
    # Pick title length matched to Flow header_banner width; match real Maersk/CMA bare WAYBILL rate (~55%)!
    if doc_type == "SEA_WAYBILL" and rng.random() < 0.55:
        title_text = rng.choice(["WAYBILL", "NON-NEGOTIABLE WAYBILL", "WAYBILL"])
    else:
        title_pool = (
            _LONG_DOCUMENT_TITLES.get(doc_type, ("BILL OF LADING",))
            if (hdr_box.present and hdr_box.width >= 0.55 and hdr_box.height >= 0.042)
            else _SHORT_DOCUMENT_TITLES.get(doc_type, ("BILL OF LADING",))
        )
        title_text = rng.choice(title_pool)
    bare_waybill = bool(doc_type == "SEA_WAYBILL" and "SEA" not in title_text.upper())

    tr = tgt.get("transport") or {}
    carrier_name = "" if unbranded_logo_only else str(tr.get("carrierName") or "")
    carrier_code = None if unbranded_logo_only else tr.get("carrierCode")
    bl_num = str(tgt.get("billOfLadingNumber") or "")
    orig_bl_num = tgt.get("originalBillOfLadingNumber")
    booking_num = tgt.get("bookingNumber")
    master_bl = tgt.get("masterBillOfLadingNumber")
    neg = str(tgt.get("negotiability") or "non_negotiable")
    num_orig = tgt.get("numberOfOriginals")
    sm_load_str, sm_hand_str = _format_service_mode_parts(tgt.get("serviceMode"), rng)
    sm_str = " ".join(p for p in (sm_load_str, sm_hand_str) if p)
    split_sm_parts = bool(sm_load_str and sm_hand_str and rng.random() < 0.40)

    parties = tgt.get("parties") or {}
    ids_in_box = party_id_placement in ("PARTY_BOX", "BOTH")
    ids_in_cargo = party_id_placement in ("CARGO_BODY", "BOTH")

    def _box_pid_indices(role_k: str, p_obj: Mapping[str, Any] | None) -> set[int] | None:
        if not isinstance(p_obj, Mapping):
            return None
        mentions_list = party_id_mentions_opt.get(role_k)
        if not isinstance(mentions_list, list):
            return None
        return {i_m for i_m, loc in enumerate(mentions_list) if str(loc) in ("PARTY_BOX", "BOTH")}

    consolidator_lines = _format_party_block(
        parties.get("consolidator"),
        render_ids_in_box=False,
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=caption_casing,
    )

    shipper_lines = _format_party_block(
        parties.get("shipper"),
        render_ids_in_box=ids_in_box,
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=caption_casing,
        fax_number=str(fax_distractors.get("shipper") or ""),
        add_addr_prefix=bool(party_add_prefix.get("shipper", False)),
        role_key="shipper",
        glued_name_addr=bool(party_glued_name_addr.get("shipper", False)),
        glued_addr_contact=bool(party_glued_addr_contact.get("shipper", False)),
        disjoint_interrupted=bool(party_disjoint_interrupted.get("shipper", False)),
        target_path_prefix="parties.shipper",
        disjoint_out=disjoint_verbatim_segments,
        contact_name_bare_line=contact_name_bare_line,
        id_indices_in_box=_box_pid_indices("shipper", parties.get("shipper")),
    )
    consignee_lines = _format_party_block(
        parties.get("consignee"),
        render_ids_in_box=bool(ids_in_box and not acid_prefix_tin_only),
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=caption_casing,
        fax_number=str(fax_distractors.get("consignee") or ""),
        swift_bic=str(swift_bic_distractors.get("consignee") or ""),
        add_addr_prefix=bool(party_add_prefix.get("consignee", False)),
        role_key="consignee",
        glued_name_addr=bool(party_glued_name_addr.get("consignee", False)),
        glued_addr_contact=bool(party_glued_addr_contact.get("consignee", False)),
        disjoint_interrupted=bool(party_disjoint_interrupted.get("consignee", False)),
        target_path_prefix="parties.consignee",
        disjoint_out=disjoint_verbatim_segments,
        contact_name_bare_line=contact_name_bare_line,
        id_indices_in_box=(
            set()
            if acid_prefix_tin_only
            else _box_pid_indices("consignee", parties.get("consignee"))
        ),
    )
    if not consignee_lines and bare_to_order_consignee:
        consignee_lines = ["TO ORDER"]
    elif neg == "negotiable" and consignee_lines and "ORDER" not in consignee_lines[0].upper():
        to_pref = rng.choice(["TO ORDER OF", "TO THE ORDER OF"])
        if inline_to_order:
            consignee_lines[0] = f"{to_pref} {consignee_lines[0]}"
        else:
            consignee_lines.insert(0, to_pref)
    notify_list = parties.get("notifyParties") or []
    notify_lines = _format_party_block(
        notify_list[0] if notify_list else None,
        render_ids_in_box=ids_in_box,
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=caption_casing,
        fax_number=str(fax_distractors.get("notify") or ""),
        swift_bic=str(swift_bic_distractors.get("notify") or ""),
        add_addr_prefix=bool(party_add_prefix.get("notify", False)),
        role_key="notifyParties",
        glued_name_addr=bool(party_glued_name_addr.get("notify", False)),
        glued_addr_contact=bool(party_glued_addr_contact.get("notify", False)),
        disjoint_interrupted=bool(party_disjoint_interrupted.get("notify", False)),
        target_path_prefix="parties.notifyParties[0]",
        disjoint_out=disjoint_verbatim_segments,
        contact_name_bare_line=contact_name_bare_line,
        id_indices_in_box=_box_pid_indices(
            "notifyParties", notify_list[0] if notify_list else None
        ),
    )
    notify2_lines = _format_party_block(
        notify_list[1] if len(notify_list) >= 2 else None,
        render_ids_in_box=ids_in_box,
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=caption_casing,
        fax_number="",
        add_addr_prefix=False,
        role_key="notifyParties",
        contact_name_bare_line=contact_name_bare_line,
    )
    fwd_lines = _format_party_block(
        parties.get("forwardingAgent"),
        render_ids_in_box=ids_in_box,
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=caption_casing,
        fax_number=str(fax_distractors.get("forwardingAgent") or ""),
        role_key="forwardingAgent",
        glued_name_addr=bool(party_glued_name_addr.get("forwardingAgent", False)),
        glued_addr_contact=bool(party_glued_addr_contact.get("forwardingAgent", False)),
        disjoint_interrupted=bool(party_disjoint_interrupted.get("forwardingAgent", False)),
        target_path_prefix="parties.forwardingAgent",
        disjoint_out=disjoint_verbatim_segments,
        contact_name_bare_line=contact_name_bare_line,
        id_indices_in_box=_box_pid_indices("forwardingAgent", parties.get("forwardingAgent")),
    )
    del_agent_lines = _format_party_block(
        parties.get("deliveryAgent"),
        render_ids_in_box=True,
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=caption_casing,
        fax_number=str(fax_distractors.get("deliveryAgent") or ""),
        add_addr_prefix=bool(party_add_prefix.get("deliveryAgent", False)),
        role_key="deliveryAgent",
        glued_name_addr=bool(party_glued_name_addr.get("deliveryAgent", False)),
        glued_addr_contact=bool(party_glued_addr_contact.get("deliveryAgent", False)),
        disjoint_interrupted=bool(party_disjoint_interrupted.get("deliveryAgent", False)),
        target_path_prefix="parties.deliveryAgent",
        disjoint_out=disjoint_verbatim_segments,
        contact_name_bare_line=contact_name_bare_line,
        id_indices_in_box=_box_pid_indices("deliveryAgent", parties.get("deliveryAgent")),
    )

    rt = tgt.get("route") or {}
    por_str = _format_location(rt.get("placeOfReceipt"))
    ts_str = _format_location(rt.get("transshipmentPort"))
    del_str = _format_location(rt.get("placeOfDelivery") or rt.get("finalDestination"))

    vsl_name_raw = str(tr.get("vesselName") or "").strip()
    vsl_display = (
        f"{vessel_prefix}{vsl_name_raw}"
        if (
            vessel_prefix
            and vsl_name_raw
            and not vsl_name_raw.upper().startswith(("MV ", "M/V", "M.V"))
        )
        else vsl_name_raw
    )
    voy_raw = str(tr.get("voyageNumber") or "").strip()
    voy_display = f"{voyage_prefix}{voy_raw}" if (voyage_prefix and voy_raw) else voy_raw
    bl_box_check = get_slot("bl_number")
    use_top_left_voyage = bool(voyage_in_top_left_header and voy_display)
    use_hdr_voyage = bool(
        (not use_top_left_voyage)
        and voyage_in_top_right_header
        and voy_display
        and bl_box_check.present
        and bl_box_check.width >= 0.22
    )
    # Match CMA CGM top-left VOYAGE NUMBER (`x < 0.30, y < 0.06`) AND top-right header voyage!
    voy_hdr_on_left = bool(use_hdr_voyage and rng.random() < 0.45)
    omit_voy_from_vessel = bool(use_hdr_voyage or use_top_left_voyage)
    vessel_parts = [p for p in (vsl_display, "" if omit_voy_from_vessel else voy_display) if p]
    # Match REAL-149 Vessel+Voyage separators (~44% single space, ~12% wide space, ~24% slash, ~12% hyphen, ~8% double space)
    vsl_sep = rng.choices(
        [" ", "  ", " / ", " - ", "   "], weights=[0.44, 0.12, 0.24, 0.12, 0.08], k=1
    )[0]
    vessel_plain = [vsl_sep.join(vessel_parts)]
    imo_or_ref_line = ""
    imo_right_zone_line = ""
    if tr.get("vesselImoNumber"):
        if get_slot("booking_export_ref").present and rng.random() < 0.58:
            # Authentic MSC/liner right-zone IMO placement (`Lloyds / IMO Number = 9741082`)
            imo_right_zone_line = rng.choice(
                [
                    f"Lloyds / IMO Number = {tr['vesselImoNumber']}",
                    f"LLOYDS / IMO NO.: {tr['vesselImoNumber']}",
                    f"IMO Number: {tr['vesselImoNumber']}",
                ]
            )
        else:
            imo_lbl = rng.choice(["IMO NO:", "IMO:", "IMO NUMBER:", "LLOYDS IMO:", "IMO NO."])
            imo_or_ref_line = f"{imo_lbl} {tr['vesselImoNumber']}"
    elif non_imo_vessel_ref_distractor:
        imo_or_ref_line = non_imo_vessel_ref_distractor
    if imo_or_ref_line:
        vessel_plain.append(imo_or_ref_line)
    # Only tuck transshipment inside vessel_plain if dedicated route cell is not active
    ts_in_vessel_plain = bool(ts_str and not transshipment_dedicated_cell)
    if ts_in_vessel_plain:
        vessel_plain.append(f"TRANSSHIPMENT: {ts_str}")

    proposed_cover, cover_count, rider_slices = rider_plan.assign(rng)
    p0_ctrs = all_ctrs[:cover_count]
    rider_ctrs = {i: all_ctrs[rows] for i, rows in rider_slices.items()}
    all_ctrs_on_rider = bool(all_ctrs and not p0_ctrs and rider_ctrs)
    eff_cross_page_ctr_repeat = bool(rider_plan.repeat_cover and p0_ctrs and rider_ctrs)
    split_ctr_id_2box = bool(
        all_ctrs and ctr_id_surface_style != "size_prefix" and rng.random() < 0.035
    )
    if len(p0_ctrs) >= 6:
        # Compact 1-line container rows only when 6+ containers stay on Page 0 so 3-5 ctr docs keep stacked lines!
        slash_ctr_rows = True

    p0_parts: list[str] = (
        [f'<div class="page-frame" style="{compute_hull_frame_style(slots)}"></div>']
        if typo_profile.show_page_frame
        else []
    )

    # Header banner & 4-way carrier placement matching Real-Train-600 & Val-60 (~50% footer-only legal entity!):
    # - header_only (~20%): full legal carrierName verbatim in header; generic execution signature
    # - brand_logo_plus_sig_legal (~36%): strictly shorter brand wordmark top + full legal carrier in signature
    # - header_and_sig (~24%): full legal carrierName verbatim in header + carrier/agent in signature
    # - signature_only (~20%): unbranded header + full legal carrierName in signature
    # ZERO `| SCAC:` header shortcut (0.0% in Real-Train-600) and ZERO Title Case mangling of carrierName!
    brand_rng = random.Random(seed ^ 0x5B17)
    if not carrier_placement_style:
        carrier_placement_style = brand_rng.choices(
            ["brand_logo_plus_sig_legal", "header_and_sig", "header_only", "signature_only"],
            weights=[0.36, 0.24, 0.20, 0.20],
            k=1,
        )[0]
    sg_slot_present = get_slot("signature_stamp").present
    if not sg_slot_present and carrier_placement_style in (
        "signature_only",
        "brand_logo_plus_sig_legal",
    ):
        carrier_placement_style = "header_only"
    elif not hdr_box.present and carrier_placement_style == "header_only" and sg_slot_present:
        carrier_placement_style = "signature_only"

    hide_carrier_in_hdr = bool(
        (not carrier_name) or (carrier_placement_style == "signature_only" and sg_slot_present)
    )
    _legal_tail_re = re.compile(
        r"(?:,?\s+(?:LTD\.?|LIMITED|S\.A\.E\.?|S\.A\.|GMBH|B\.V\.|N\.V\.|PTE\.?\s*LTD\.?|INC\.?|LLC|L\.L\.C\.|"
        r"CO\.?,?\s*LTD\.?|S\.R\.L\.|A/S|A\.S\.|AB|S\.P\.A\.|AG|AKTIENGESELLSCHAFT|CORP\.?|CORPORATION|"
        r"PLC|S\.L\.|KG|SDN\.?\s*BHD\.?|FZE|FZC))+$",
        re.IGNORECASE,
    )
    _brand_core = _legal_tail_re.sub("", carrier_name).strip() if carrier_name else ""
    _brand_words = [w for w in _brand_core.split() if w]
    short_brand_in_hdr = bool(
        (not hide_carrier_in_hdr)
        and sg_slot_present
        and carrier_placement_style == "brand_logo_plus_sig_legal"
        and bool(_brand_words)
    )
    carrier_code_printed_upper = False
    scan_profile_opt = str(opts.get("scan_profile") or "digital")
    jinja_pool_dir_opt = Path(str(opts["jinja_pool_dir"])) if opts.get("jinja_pool_dir") else None
    jinja_template_id_opt = str(opts.get("jinja_template_id") or "")
    jinja_pool_available = bool(load_jinja_template_pool(jinja_pool_dir_opt))
    engine_rng = random.Random(seed ^ 0x51A7)
    structural_engine = select_structural_engine(
        page0,
        opts,
        form_style=page0.condition.form_style,
        rng=engine_rng,
        jinja_pool_available=jinja_pool_available,
    )
    disp_carrier = carrier_name if not hide_carrier_in_hdr else ""
    status_badge = ""
    bkg_cap = _apply_caption_style(
        "BOOKING NO." if booking_num else "EXPORT REFERENCES", caption_casing
    )
    sig_h: list[str] = []
    sig_p: list[str] = []
    sg_cap_override: str | None = None
    if hdr_box.present:
        if hide_carrier_in_hdr:
            disp_carrier = ""
        elif short_brand_in_hdr:
            # Guarantee header brand banner is STRICTLY shorter than full legal carrierName so the full
            # legal entity (with suffix like A/S, S.A., GmbH, Pte. Ltd.) appears ONLY in the footer signature!
            banner_ov = str(opts.get("carrier_brand_banner_override") or "").strip()
            if banner_ov and banner_ov.lower() != carrier_name.lower():
                disp_carrier = banner_ov
            else:
                cands_short: list[str] = []
                if _brand_core and _brand_core.lower() != carrier_name.lower():
                    cands_short.append(_brand_core)
                if len(_brand_words) >= 2:
                    w1 = _brand_words[0]
                    if w1.lower() != carrier_name.lower() and len(w1) >= 3:
                        cands_short.append(w1)
                    w2 = " ".join(_brand_words[:2])
                    if w2.lower() != carrier_name.lower():
                        cands_short.append(w2)
                if not cands_short:
                    # 1-word carrier without legal suffix -> crisp 3-4 letter acronym banner top, full name in footer
                    acro = "".join(w[0] for w in carrier_name.split() if w).upper()
                    short_raw = acro if len(acro) >= 2 else carrier_name[:4].upper()
                else:
                    short_raw = brand_rng.choice(cands_short)
                disp_carrier = (
                    to_realistic_mixed_case(short_raw, mode="title")
                    if (
                        caption_casing != "upper"
                        and len(short_raw) > 4
                        and brand_rng.random() < 0.45
                    )
                    else short_raw.upper()
                )
        else:
            # Preserve exact canonical target casing of carrierName so OCR matches target verbatim
            disp_carrier = carrier_name

    # Logo rect (only when strictly clear of all text slots AND never leaking full legal carrierName on footer-only docs!)
    upper_text_boxes = [
        get_slot(s)
        for s in (
            "header_banner",
            "bl_number",
            "booking_export_ref",
            "shipper",
            "consignee",
            "notify",
            "delivery_agent",
            "forwarding_agent",
        )
    ]
    placed_logo_box: MacroZoneBox | None = None
    if aux_eff.logo_rect and tr.get("carrierName") and (not hide_carrier_in_hdr) and disp_carrier:
        lx1, ly1, lx2, ly2 = aux_eff.logo_rect
        if not _rect_overlaps_any((lx1, ly1, lx2, ly2), upper_text_boxes):
            logo_w = max(12.0, (lx2 - lx1) * 100)
            logo_h = max(3.6, (ly2 - ly1) * 100)
            placed_logo_box = MacroZoneBox(
                present=True,
                x1=lx1,
                y1=ly1,
                x2=min(0.98, lx1 + logo_w / 100.0),
                y2=min(0.45, ly1 + logo_h / 100.0),
                font_height_norm=0.010,
                line_pitch_norm=0.014,
                align="left",
            )
            p0_parts.append(
                f'<div class="logo-box" style="left:{lx1 * 100:.2f}%;top:{ly1 * 100:.2f}%;'
                f'width:{logo_w:.2f}%;height:{logo_h:.2f}%;">'
                f"{_svg_carrier_logo(disp_carrier, theme.accent_color)}</div>"
            )

    if hdr_box.present:
        show_neg_badge = (doc_type == "SEA_WAYBILL") or (rng.random() < 0.10)
        if show_neg_badge:
            if doc_type == "SEA_WAYBILL":
                status_badge = rng.choice(
                    [
                        "NON-NEGOTIABLE",
                        "WAYBILL - EXPRESS RELEASE",
                        "EXPRESS RELEASE",
                        "NON-NEGOTIABLE WAYBILL",
                    ]
                    if bare_waybill
                    else [
                        "NON-NEGOTIABLE",
                        "SEA WAYBILL - EXPRESS RELEASE",
                        "EXPRESS RELEASE",
                        "NON-NEGOTIABLE SEA WAYBILL",
                    ]
                )
            elif neg == "negotiable":
                orig_badges = ["ORIGINAL", "FIRST ORIGINAL", "NEGOTIABLE"]
                if isinstance(num_orig, int) and num_orig >= 2:
                    orig_badges.append("SECOND ORIGINAL")
                if isinstance(num_orig, int) and num_orig >= 3:
                    orig_badges.append("THIRD ORIGINAL")
                status_badge = rng.choice(orig_badges)
            else:
                non_neg_badges = ["NON-NEGOTIABLE", "NON-NEGOTIABLE COPY", "COPY NON-NEGOTIABLE"]
                if isinstance(num_orig, int) and num_orig >= 1:
                    # Straight Bills of Lading with issued originals frequently print ORIGINAL!
                    # Breaks the synthetic `ORIGINAL -> negotiable` shortcut!
                    non_neg_badges.extend(["ORIGINAL", "FIRST ORIGINAL", "ORIGINAL"])
                if num_orig in (0, None):
                    non_neg_badges.extend(["SURRENDERED", "TELEX RELEASE"])
                status_badge = rng.choice(non_neg_badges)
            neg_label = (
                to_realistic_mixed_case(status_badge, mode="title")
                if caption_casing != "upper"
                else status_badge
            )
            sub_txt = f"{disp_carrier} | {neg_label}" if disp_carrier else neg_label
        else:
            sub_txt = disp_carrier if disp_carrier else "PORT TO PORT OR COMBINED TRANSPORT"
        title_pt, _ = _fit_font_pt(
            hdr_box,
            [title_text, sub_txt],
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            has_caption=False,
            max_pt=round(16.8 * theme.value_font_scale, 2),
            min_pt=9.6,
        )
        sub_pt = max(6.0, min(8.0, title_pt * 0.48))
        banner_cls = "banner-inv" if theme.banner_inverted else "banner-plain"
        hq_sub_html = (
            f'<div style="font-size:4.7pt;opacity:0.86;line-height:1.08;margin-top:1px;">{_esc(carrier_hq_line)}</div>'
            if (
                show_carrier_hq
                and carrier_hq_line
                and not hide_carrier_in_hdr
                and hdr_box.height >= 0.056
                and hdr_box.width >= 0.44
            )
            else ""
        )
        # Tall bold brand wordmark (22-28pt) inside spacious header banners lifts maxH/medH to Real-600's 3.5-5x!
        # NEVER print bare unlabeled SCAC above/as the top-left wordmark (teaches grabbing 'CMAC'/'MSC' logos as carrierCode!).
        hdr_align_eff = rng.choice(["left", "center", hdr_box.align])
        use_wordmark = (
            (not hide_carrier_in_hdr)
            and show_giant_wordmark
            and hdr_box.height >= 0.050
            and hdr_box.width >= 0.38
        )
        if use_wordmark:
            wm_words = [w for w in carrier_name.split() if w]
            wm_txt = (
                wm_words[0].upper()[:8]
                if (wm_words and len(wm_words[0]) >= 3 and rng.random() < 0.55)
                else "".join(w[0] for w in wm_words[:3]).upper()[:6]
            ) or "LINE"
            wm_pt = min(28.0, max(19.0, hdr_box.height * page_h_mm * 1.48))
            wm_color = "#ffffff" if theme.banner_inverted else theme.accent_color
            p0_parts.append(
                f'<div class="zone {banner_cls}" style="left:{hdr_box.x1 * 100:.3f}%;'
                f"top:{hdr_box.y1 * 100:.3f}%;width:{hdr_box.width * 100:.3f}%;"
                f'height:{hdr_box.height * 100:.3f}%;padding:2px 5px;display:flex;align-items:center;gap:8px;">'
                f'<div style="flex:0 0 auto;text-align:center;">'
                f'<div style="font-family:{theme.title_font};font-size:{wm_pt:.1f}pt;font-weight:900;'
                f'letter-spacing:1.2px;line-height:0.95;color:{wm_color};">{_esc(wm_txt)}</div></div>'
                f'<div style="flex:1 1 auto;min-width:0;text-align:{hdr_align_eff};">'
                f'<div class="doc-title" style="font-size:{min(title_pt, 13.5):.2f}pt;">{_esc(title_text)}</div>'
                f'<div class="carrier-sub" style="font-size:{sub_pt:.2f}pt;">{_esc(sub_txt)}</div>'
                f"{hq_sub_html}</div></div>"
            )
        else:
            p0_parts.append(
                f'<div class="zone {banner_cls}" style="left:{hdr_box.x1 * 100:.3f}%;'
                f"top:{hdr_box.y1 * 100:.3f}%;width:{hdr_box.width * 100:.3f}%;"
                f'height:{hdr_box.height * 100:.3f}%;text-align:{hdr_align_eff};padding:2px 5px;">'
                f'<div class="doc-title" style="font-size:{title_pt:.2f}pt;">{_esc(title_text)}</div>'
                f'<div class="carrier-sub" style="font-size:{sub_pt:.2f}pt;">{_esc(sub_txt)}</div>'
                f"{hq_sub_html}</div>"
            )

    def _format_carrier_code_pair(code: str) -> tuple[str, str]:
        c_nw = _nw(code)
        # Match real Maersk/Sealand stacked SCAC\nXXXX layout (~50% of SCAC docs!)
        if rng.random() < 0.50:
            sc_cap = rng.choice(["SCAC", "SCAC CODE", "CARRIER SCAC"])
            return (
                f'<span class="cap-inl" style="font-size:5.2pt;">{sc_cap}</span><br/><b>{c_nw}</b>',
                f"{sc_cap}\n{code}",
            )
        if carrier_code_style == "scac_colon":
            return f"SCAC: {c_nw}", f"SCAC: {code}"
        if carrier_code_style == "scac_space":
            return f"SCAC {c_nw}", f"SCAC {code}"
        if carrier_code_style == "carrier_code_colon":
            lbl = (
                rng.choice(["SCAC Code :", "Carrier SCAC:"])
                if (caption_casing != "upper" and rng.random() < 0.5)
                else rng.choice(["SCAC CODE :", "CARRIER SCAC:"])
            )
            return f"{_esc(lbl)} {c_nw}", f"{lbl} {code}"
        lbl_d = rng.choice(["SCAC CODE:", "CARRIER SCAC:", "SCAC NO.:"])
        if caption_casing != "upper" and rng.random() < 0.4:
            lbl_d = to_realistic_mixed_case(lbl_d, mode="title").replace("Scac", "SCAC")
        return (
            f'<span class="cap-inl" style="font-size:5.6pt;">{_esc(lbl_d)}</span> <b>{c_nw}</b>',
            f"{lbl_d} {code}",
        )

    # B/L Number & Booking / Export Ref cells (supports 30% inline B/L No. matching Real-600!)
    bl_box = get_slot("bl_number")
    bkg_box = get_slot("booking_export_ref")
    bl_cap = cap_for("bl_number", "BILL OF LADING NO.", "4", box=bl_box)
    use_inline_bl = (
        inline_bl_number
        and bl_box.present
        and bl_box.width >= 0.22
        and not master_bl
        and not orig_bl_num
        and (bkg_box.present or (not booking_num and not carrier_code))
    )
    # CMA-style top-LEFT VOYAGE NUMBER strip (`x < 0.30, y < 0.06`) in flow_boxed_liner when clear above Shipper!
    boxed_top_left_voy_placed = False
    if use_top_left_voyage:
        sh_slot_chk = get_slot("shipper")
        tl_cand = (
            (
                hull_x1,
                max(0.006, sh_slot_chk.y1 - 0.026),
                min(gutter_x - 0.004, hull_x1 + 0.28),
                sh_slot_chk.y1 - 0.002,
            )
            if (sh_slot_chk.present and sh_slot_chk.y1 >= 0.036)
            else None
        )
        if tl_cand is not None and not _rect_overlaps_any(tl_cand, upper_text_boxes):
            tl_box = _make_zone_box(*tl_cand, font_h=0.010)
            tl_cap = _apply_caption_style(
                rng.choice(["VOYAGE NUMBER", "VOYAGE NO.", "VOYAGE"]), caption_casing
            )
            p0_parts.append(
                fit_cell(
                    "voyage_number",
                    tl_box,
                    "",
                    [
                        f'<span class="cap-inl" style="font-size:5.8pt;">{_esc(tl_cap)}:</span> <b>{_nw(voy_display)}</b>'
                    ],
                    [f"{tl_cap}: {voy_display}"],
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=8.8,
                    rng=rng,
                )
            )
            boxed_top_left_voy_placed = True
        elif bl_box.present and bl_box.width >= 0.22:
            use_hdr_voyage = True
            voy_hdr_on_left = True
            boxed_top_left_voy_placed = True
        elif voy_display and voy_display not in vessel_plain[0]:
            # Fallback if neither top-left margin nor wide B/L box exists on this Flow sample
            vessel_plain[0] = vsl_sep.join(p for p in (vsl_display, voy_display) if p)
            omit_voy_from_vessel = False

    if use_hdr_voyage:
        # Support BOTH top-left VOYAGE NUMBER (CMA CGM style) and top-right VOYAGE NUMBER!
        if voy_hdr_on_left:
            split_bl_x = bl_box.x1 + bl_box.width * 0.42
            voy_hdr_box = _make_zone_box(
                bl_box.x1, bl_box.y1, split_bl_x - 0.002, bl_box.y2, font_h=bl_box.font_height_norm
            )
            bl_sub_box = _make_zone_box(
                split_bl_x + 0.002, bl_box.y1, bl_box.x2, bl_box.y2, font_h=bl_box.font_height_norm
            )
        else:
            split_bl_x = bl_box.x1 + bl_box.width * 0.58
            bl_sub_box = _make_zone_box(
                bl_box.x1, bl_box.y1, split_bl_x - 0.002, bl_box.y2, font_h=bl_box.font_height_norm
            )
            voy_hdr_box = _make_zone_box(
                split_bl_x + 0.002, bl_box.y1, bl_box.x2, bl_box.y2, font_h=bl_box.font_height_norm
            )
        bl_html = [f"<b>{_nw(bl_num)}</b>"]
        bl_plain = [bl_num]
        if master_bl:
            mbl_lbl = _apply_caption_style(
                rng.choice(["Master B/L No:", "MBL No:"]), caption_casing
            )
            bl_html.append(f'<span class="sub-id">{_esc(mbl_lbl)} {_nw(master_bl)}</span>')
            bl_plain.append(f"{mbl_lbl} {master_bl}")
        if orig_bl_num:
            obl_lbl = _apply_caption_style(
                rng.choice(["Original B/L No:", "Orig. B/L No:"]), caption_casing
            )
            bl_html.append(f'<span class="sub-id">{_esc(obl_lbl)} {_nw(orig_bl_num)}</span>')
            bl_plain.append(f"{obl_lbl} {orig_bl_num}")
        if booking_num and not bkg_box.present:
            bk_l = _apply_caption_style("Booking No:", caption_casing)
            bl_html.append(f'<span class="sub-id">{_esc(bk_l)} {_nw(booking_num)}</span>')
            bl_plain.append(f"{bk_l} {booking_num}")
        if carrier_code and not bkg_box.present:
            cc_h, cc_p = _format_carrier_code_pair(str(carrier_code))
            bl_html.append(f'<span class="sub-id">{cc_h}</span>')
            bl_plain.append(cc_p)
            carrier_code_printed_upper = True
        p0_parts.append(
            fit_cell(
                "bl_number",
                bl_sub_box,
                bl_cap,
                bl_html,
                bl_plain,
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=10.0,
                rng=rng,
            )
        )
        voy_hdr_cap = _apply_caption_style(
            rng.choice(["VOYAGE NUMBER", "VOYAGE NO.", "VOYAGE"]), caption_casing
        )
        p0_parts.append(
            fit_cell(
                "voyage_number",
                voy_hdr_box,
                voy_hdr_cap,
                [f"<b>{_nw(voy_display)}</b>"],
                [voy_display],
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=9.6,
                rng=rng,
            )
        )
    elif use_inline_bl:
        bl_lbl_short = _apply_caption_style(
            rng.choice(["B/L No.", "B/L NO:", "Bill of Lading No."]), caption_casing
        )
        bl_sep = "" if bl_lbl_short.endswith(":") else " "
        bl_html = [
            f'<span class="cap-inl" style="font-size:6.8pt;">{_esc(bl_lbl_short)}</span>{bl_sep}<b>{_nw(bl_num)}</b>'
        ]
        bl_plain = [f"{bl_lbl_short}{bl_sep}{bl_num}"]
        if sm_str and not bkg_box.present and bl_box.height >= 0.040:
            bl_html.append(f'<span class="sub-id">{_esc(sm_str)}</span>')
            bl_plain.append(sm_str)
        p0_parts.append(
            fit_cell(
                "bl_number",
                bl_box,
                "",
                bl_html,
                bl_plain,
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=10.2,
                rng=rng,
            )
        )
    else:
        bl_html = [f"<b>{_nw(bl_num)}</b>"]
        bl_plain = [bl_num]
        if master_bl:
            mbl_lbl = _apply_caption_style(
                rng.choice(["Master B/L No:", "MBL No:"]), caption_casing
            )
            bl_html.append(f'<span class="sub-id">{_esc(mbl_lbl)} {_nw(master_bl)}</span>')
            bl_plain.append(f"{mbl_lbl} {master_bl}")
        if orig_bl_num:
            obl_lbl = _apply_caption_style(
                rng.choice(["Original B/L No:", "Orig. B/L No:"]), caption_casing
            )
            bl_html.append(f'<span class="sub-id">{_esc(obl_lbl)} {_nw(orig_bl_num)}</span>')
            bl_plain.append(f"{obl_lbl} {orig_bl_num}")
        if booking_num and not bkg_box.present:
            bk_l = _apply_caption_style("Booking No:", caption_casing)
            bl_html.append(f'<span class="sub-id">{_esc(bk_l)} {_nw(booking_num)}</span>')
            bl_plain.append(f"{bk_l} {booking_num}")
        if carrier_code and not bkg_box.present:
            cc_h, cc_p = _format_carrier_code_pair(str(carrier_code))
            bl_html.append(f'<span class="sub-id">{cc_h}</span>')
            bl_plain.append(cc_p)
            carrier_code_printed_upper = True
        if sm_str and not bkg_box.present and bl_box.height >= 0.040:
            bl_html.append(f'<span class="sub-id">{_esc(sm_str)}</span>')
            bl_plain.append(sm_str)
        p0_parts.append(
            fit_cell(
                "bl_number",
                bl_box,
                bl_cap,
                bl_html,
                bl_plain,
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=10.4,
                rng=rng,
            )
        )

    if bkg_box.present:
        # Strict policy coupling: NEVER label a real bookingNumber as "SHIPPER'S REFERENCE",
        # and NEVER title an empty-booking box "BOOKING NO."!
        raw_bkg_caps = [
            str(x).strip()
            for x in (((pb.get("box_captions") or {}).get("booking_export_ref")) or [])
            if str(x).strip()
        ]
        if booking_num:
            bkg_pool = [
                c for c in raw_bkg_caps if "BOOKING" in c.upper() and "EXPORT" not in c.upper()
            ] or [
                "BOOKING NO.",
                "CARRIER'S BOOKING NO.",
                "BOOKING / REFERENCE NO.",
                "BOOKING NUMBER",
            ]
            bkg_choice = "BOOKING NO." if rng.random() < 0.65 else rng.choice(bkg_pool)
        else:
            bkg_pool = [
                c
                for c in raw_bkg_caps
                if "BOOKING" not in c.upper()
                and "S/O" not in c.upper()
                and "SHIPPING ORDER" not in c.upper()
            ] or [
                "EXPORT REFERENCES",
                "EXPORT / CUSTOMS REFERENCE",
                "DOCUMENT REFERENCES",
            ]
            bkg_choice = "EXPORT REFERENCES" if rng.random() < 0.65 else rng.choice(bkg_pool)
        bkg_cap_raw = _apply_caption_style(bkg_choice, caption_casing)
        bkg_cap = (
            _format_num_caption(bkg_cap_raw, "5", num_style)
            if theme.numbered_captions
            else bkg_cap_raw
        )

        bkg_html, bkg_plain = [], []
        if booking_num:
            bkg_html.append(f"<b>{_nw(booking_num)}</b>")
            bkg_plain.append(str(booking_num))
        if sm_str and sm_placement == "upper":
            sm_disp = (
                f"{rng.choice(['TYPE OF MOVEMENT: ', 'SERVICE TYPE: ', 'MOVEMENT: '])}{sm_str}"
                if rng.random() < 0.38
                else sm_str
            )
            bkg_html.append(_esc(sm_disp))
            bkg_plain.append(sm_disp)
        if carrier_code and not carrier_code_printed_upper:
            cc_h, cc_p = _format_carrier_code_pair(str(carrier_code))
            bkg_html.append(cc_h)
            bkg_plain.append(cc_p)
            carrier_code_printed_upper = True
        if imo_right_zone_line:
            bkg_html.append(_esc(imo_right_zone_line))
            bkg_plain.append(imo_right_zone_line)
        # Match REAL-749: only ~5.7% of Page-0 documents print "Page 1 of N" / "Sheet 1 of N"!
        if typo_profile.emit_p0_page_num:
            pg_lbl = (
                f"Sheet 1 of {total_pages}"
                if rng.random() < 0.35
                else (
                    f"Page 1 of {total_pages}"
                    if caption_casing != "upper"
                    else f"PAGE 1 OF {total_pages}"
                )
            )
            bkg_html.append(pg_lbl)
            bkg_plain.append(pg_lbl)
        if not bkg_html:
            # Authentic blank reference box when bookingNumber/SCAC/IMO are absent
            bkg_html.append("&nbsp;")
            bkg_plain.append("")

        # On ~40% of wide booking/reference boxes with >=2 items, use a crisp 2-col sub-grid
        if bkg_box.width >= 0.24 and len(bkg_html) >= 2 and rng.random() < 0.40:
            left_col_h = "<br/>".join(bkg_html[:-1])
            right_col_h = bkg_html[-1]
            bkg_cls = f"zone {'ruled' if theme.ruled_cells else 'open'}"
            _, bkg_cap_pt = compute_flow_target_pt(
                bkg_box,
                page_h_mm=page_h_mm,
                default_max_pt=9.4,
                theme_scale=theme.value_font_scale,
                profile=typo_profile,
            )
            p0_parts.append(
                f'<div class="{bkg_cls}" style="left:{bkg_box.x1 * 100:.3f}%;top:{bkg_box.y1 * 100:.3f}%;'
                f'width:{bkg_box.width * 100:.3f}%;height:{bkg_box.height * 100:.3f}%;padding:1.5px 3.5px;">'
                f'<div class="cap" style="font-size:{bkg_cap_pt:.2f}pt;">{_esc(bkg_cap)}</div>'
                f'<div class="sub-grid">'
                f'<div style="font-size:8.6pt;line-height:1.15;">{left_col_h}</div>'
                f'<div style="font-size:6.4pt;line-height:1.18;text-align:right;color:#333;">{right_col_h}</div>'
                f"</div></div>"
            )
        else:
            p0_parts.append(
                fit_cell(
                    "booking_export_ref",
                    bkg_box,
                    bkg_cap,
                    bkg_html,
                    bkg_plain,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=9.6,
                    rng=rng,
                )
            )

    # Party boxes (v33b: ~72% uniform unbolded weight matching real B/Ls so the extractor learns
    # semantic company-vs-landmark-address boundaries instead of relying on bold line 0 cues!)
    bold_party_names = rng.random() < 0.28

    # Fixed-height boxes pre-fit their explicit line count. Jinja's flowing
    # cells are measured by Chromium after styling, so their available width
    # can also constrain the name. Use one measure throughout the form.
    # R34 train wrapped names: (first width + half the next word) / line
    # height is about 19-27 at p40-p90. Use the wider side since observing
    # wraps selects for narrow forms. The actual cell may be narrower.
    party_measure = (
        random.Random(f"{seed}:party-measure").uniform(19, 27)
        if structural_engine == "jinja_pool"
        else None
    )

    def _style_party_html(
        lines: Sequence[str], party_obj: Mapping[str, Any] | None = None
    ) -> list[str]:
        name = " ".join(str((party_obj or {}).get("name") or "").split())
        return _party_display_lines(lines, name, bold=bold_party_names, measure_em=party_measure)

    p0_parts.append(
        fit_cell(
            "shipper",
            get_slot("shipper"),
            cap_for("shipper", "SHIPPER", "1"),
            _style_party_html(shipper_lines, parties.get("shipper")),
            shipper_lines,
            theme,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            max_pt=10.4,
            rng=rng,
        )
    )
    p0_parts.append(
        fit_cell(
            "consignee",
            get_slot("consignee"),
            cap_for("consignee", "CONSIGNEE", "2"),
            _style_party_html(consignee_lines, parties.get("consignee")),
            consignee_lines,
            theme,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            max_pt=10.4,
            rng=rng,
        )
    )
    # Guarantee BOTH notify, forwardingAgent, and deliveryAgent ALWAYS print (never silently dropped
    # when Flow sets a slot present=False!) + populate authentic UNLK upper-right reference boxes.
    used_upper_boxes = [
        b
        for k, b in slots.items()
        if b.present and k not in ("cargo_header", "cargo_body") and b.y1 < 0.50
    ]
    if placed_logo_box is not None:
        used_upper_boxes.append(placed_logo_box)
    upper_y_ceiling = (
        min(
            (
                slots[k].y1
                for k in ("cargo_header", "cargo_body")
                if k in slots and slots[k].present
            ),
            default=0.41,
        )
        - 0.004
    )

    def _place_upper_box(
        preferred: MacroZoneBox,
        *,
        x1: float | None = None,
        x2: float | None = None,
        min_h: float = 0.058,
        y_tries: Sequence[float] | None = None,
    ) -> MacroZoneBox | None:
        if preferred.present:
            return preferred
        rx1 = gutter_x + 0.004 if x1 is None else x1
        rx2 = hull_x2 if x2 is None else x2
        if rx2 - rx1 < 0.18:
            return None
        scan_ys = (
            list(y_tries)
            if y_tries is not None
            else [round(0.065 + 0.014 * k, 4) for k in range(20)]
        )
        for y_try in scan_ys:
            if y_try + 0.044 > upper_y_ceiling:
                continue
            y2_cand = min(upper_y_ceiling, y_try + min_h)
            cand = (rx1, y_try, rx2, y2_cand)
            if cand[3] - cand[1] < 0.044:
                continue
            if not _rect_overlaps_any(cand, used_upper_boxes):
                grow_y2 = y2_cand
                while grow_y2 + 0.010 <= min(upper_y_ceiling, y_try + min_h + 0.036):
                    if not _rect_overlaps_any((rx1, y_try, rx2, grow_y2 + 0.010), used_upper_boxes):
                        grow_y2 += 0.010
                    else:
                        break
                box_new = MacroZoneBox(
                    present=True,
                    x1=round(rx1, 4),
                    y1=round(y_try, 4),
                    x2=round(rx2, 4),
                    y2=round(grow_y2, 4),
                    font_height_norm=0.010,
                    line_pitch_norm=0.014,
                    align="left",
                )
                used_upper_boxes.append(box_new)
                return box_new
        return None

    notify_printed = False
    if notify_lines:
        np_box = _place_upper_box(
            get_slot("notify"),
            x1=hull_x1,
            x2=gutter_x - 0.004,
            min_h=0.056,
            y_tries=(0.220, 0.255, 0.285, 0.190, 0.315),
        )
        if np_box is None:
            np_box = _place_upper_box(MacroZoneBox(present=False), min_h=0.056)
        if np_box is not None:
            notify_printed = True
            p0_parts.append(
                fit_cell(
                    "notify",
                    np_box,
                    cap_for("notify", "NOTIFY PARTY", "3"),
                    _style_party_html(notify_lines, notify_list[0] if notify_list else None),
                    notify_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=9.2,
                    rng=rng,
                )
            )

    def _place_upper_right_box(
        preferred: MacroZoneBox, min_h: float = 0.058
    ) -> MacroZoneBox | None:
        return _place_upper_box(preferred, x1=gutter_x + 0.004, x2=hull_x2, min_h=min_h)

    fwd_printed = False
    del_agent_printed = False
    export_ref_filled = False
    origin_printed_upper = False
    _goods_orig_obj = ((tgt.get("goodsItemDetails") or [{}])[0]).get("origin") or {}
    goods_origin_name = str(_goods_orig_obj.get("name") or "").strip()
    goods_origin_id = str(_goods_orig_obj.get("identifier") or "").strip()
    if goods_origin_name and goods_origin_id:
        goods_origin_disp = (
            f"{goods_origin_name} ({goods_origin_id})"
            if rng.random() < 0.60
            else f"{goods_origin_name} / {goods_origin_id}"
        )
    else:
        goods_origin_disp = goods_origin_name or goods_origin_id
    p0_legal_upper = _build_p0_dense_legal_paragraph(
        pb,
        doc_type=doc_type,
        neg=neg,
        num_orig=num_orig,
        rng=rng,
        n_extra_clauses=1,
        bare_waybill=bare_waybill,
        has_containers=bool(all_ctrs),
    )
    export_ref_cap = _apply_caption_style(rng.choice(_EXPORT_REF_BOX_CAPTIONS), caption_casing)
    receipt_box_cap = _apply_caption_style(rng.choice(_RECEIPT_BOX_CAPTIONS), caption_casing)
    # Never print fake "Point of origin: <shipper_country>" OR a company name in an empty forwarding/export-ref box!
    if dense_p0_legal:
        export_ref_lines = [p0_legal_upper]
    else:
        export_ref_lines = [
            rng.choice(
                [
                    "Carrier standard terms and port regulations govern this transport contract.",
                    "Subject to reverse side conditions and applicable maritime conventions.",
                    "Export customs clearance and haulage subject to carrier contract terms.",
                ]
            )
        ]
    neg_yr_in_refs = bool(negative_year_distractor and rng.random() < 0.42)
    if neg_yr_in_refs:
        export_ref_lines.insert(0, negative_year_distractor)
    if bl_bare_numeric_ref:
        ref_lbl = rng.choice(["DOC REF:", "REF NO.:", "SHIPMENT REF:", "CARRIER REF:"])
        export_ref_lines.insert(0, f"{ref_lbl} {bl_bare_numeric_ref}")
    if c0_iso_ref_distractor and not (tgt.get("containerInformation") or []):
        c0_d_lbl = rng.choice(
            [
                "PRIOR BOOKING / EXPORT FILE REF:",
                "EXPORT FILE REF:",
                "CARGO RELEASE REF:",
                "DEPOT FILE NO.:",
                "BOOKING SUB-REF:",
            ]
        )
        export_ref_lines.insert(0, f"{c0_d_lbl} {c0_iso_ref_distractor}")

    def _emit_origin_upper_box(box_target: MacroZoneBox) -> None:
        nonlocal origin_printed_upper
        orig_cap = _apply_caption_style(
            rng.choice(
                [
                    "POINT AND COUNTRY OF ORIGIN OF GOODS",
                    "POINT AND COUNTRY OF ORIGIN",
                    "COUNTRY OF ORIGIN OF GOODS",
                    "ORIGIN CODE / COUNTRY OF ORIGIN"
                    if goods_origin_id
                    else "POINT AND COUNTRY OF ORIGIN (FOR MERCHANT'S REFERENCE ONLY)",
                ]
            ),
            caption_casing,
        )
        origin_printed_upper = True
        p0_parts.append(
            fit_cell(
                "origin_of_goods",
                box_target,
                orig_cap,
                [f"<b>{_esc(goods_origin_disp)}</b>"],
                [goods_origin_disp],
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=9.4,
                rng=rng,
            )
        )

    notify2_printed_upper_boxed = False
    if notify2_lines and notify2_in_upper_opt:
        n2_box = _place_upper_right_box(MacroZoneBox(present=False), min_h=0.052)
        if n2_box is not None:
            notify2_printed_upper_boxed = True
            n2_cap_u = _apply_caption_style(
                rng.choice(["2ND NOTIFY PARTY", "ALSO NOTIFY PARTY", "SECOND NOTIFY PARTY"]),
                caption_casing,
            )
            p0_parts.append(
                fit_cell(
                    "notify",
                    n2_box,
                    n2_cap_u,
                    _style_party_html(
                        notify2_lines, notify_list[1] if len(notify_list) >= 2 else None
                    ),
                    notify2_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=8.4,
                    rng=rng,
                )
            )

    emitted_empty_forwarding_box = False
    if fwd_lines:
        fwd_box = _place_upper_right_box(get_slot("forwarding_agent"), min_h=0.068)
        if fwd_box is not None:
            fwd_printed = True
            p0_parts.append(
                fit_cell(
                    "forwarding_agent",
                    fwd_box,
                    cap_for("forwarding_agent", "FORWARDING AGENT / FMC", "6", box=fwd_box),
                    _style_party_html(fwd_lines, parties.get("forwardingAgent")),
                    fwd_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=8.4,
                    rng=rng,
                )
            )
    elif get_slot("forwarding_agent").present:
        if goods_origin_disp and origin_placement == "upper_box" and not origin_printed_upper:
            export_ref_filled = True
            _emit_origin_upper_box(get_slot("forwarding_agent"))
        elif empty_forwarding_agent_box:
            # Authentic blank UNLK Forwarding Agent box (~20% of docs -> teaches model empty box == None!)
            export_ref_filled = True
            emitted_empty_forwarding_box = True
            emp_fwd_cap = _apply_caption_style(
                rng.choice(
                    [
                        "FORWARDING AGENT",
                        "FORWARDING AGENT - REFERENCES",
                        "FORWARDING AGENT F.M.C. NO.",
                    ]
                ),
                caption_casing,
            )
            p0_parts.append(
                fit_cell(
                    "forwarding_agent",
                    get_slot("forwarding_agent"),
                    emp_fwd_cap,
                    ["&nbsp;"],
                    [""],
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=7.0,
                    rng=rng,
                )
            )
        elif rng.random() < 0.75:
            export_ref_filled = True
            p0_parts.append(
                fit_cell(
                    "forwarding_agent",
                    get_slot("forwarding_agent"),
                    export_ref_cap,
                    [_esc(x) for x in export_ref_lines],
                    export_ref_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=5.4 if dense_p0_legal else 6.4,
                    extra_cls="micro-legal",
                    rng=rng,
                )
            )
    # Single-print deliveryAgent placement invariant across ALL 4 engines (0.0% double-print!):
    # Engines 2/3/4 natively render upper-right AND lower-left footer without needing `declared_totals`.
    da_on_rider_eff = bool(del_agent_lines and delivery_agent_on_rider and spill_allowed)
    if structural_engine == "flow_boxed_liner":
        da_footer_mode = bool(
            del_agent_lines
            and (not da_on_rider_eff)
            and delivery_agent_placement == "footer"
            and get_slot("declared_totals").present
        )
        da_mid_cargo_mode = bool(
            del_agent_lines
            and (not da_on_rider_eff)
            and (
                delivery_agent_placement == "mid_cargo"
                or (
                    delivery_agent_placement == "footer" and not get_slot("declared_totals").present
                )
            )
        )
    else:
        da_footer_mode = bool(
            del_agent_lines and (not da_on_rider_eff) and delivery_agent_placement == "footer"
        )
        da_mid_cargo_mode = bool(
            del_agent_lines and (not da_on_rider_eff) and delivery_agent_placement == "mid_cargo"
        )
    emitted_empty_delivery_box = False
    if del_agent_lines and not da_footer_mode and not da_mid_cargo_mode and not da_on_rider_eff:
        da_slot = get_slot("delivery_agent")
        # Never squeeze a multi-line deliveryAgent into a <24%-wide sliver (causes bottom contact clipping!)
        da_pref = (
            da_slot if (da_slot.present and da_slot.width >= 0.24) else MacroZoneBox(present=False)
        )
        da_box_use = _place_upper_right_box(da_pref, min_h=0.076)
        if da_box_use is None and da_slot.present:
            da_box_use = da_slot
        if da_box_use is not None:
            del_agent_printed = True
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    da_box_use,
                    cap_for(
                        "delivery_agent",
                        rng.choice(_DA_HEADINGS_POOL),
                        box=da_box_use,
                    ),
                    _style_party_html(del_agent_lines, parties.get("deliveryAgent")),
                    del_agent_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=8.4,
                    rng=rng,
                )
            )
    elif get_slot("delivery_agent").present or (
        not del_agent_lines and carrier_name and not hide_carrier_in_hdr
    ):
        da_slot_alt = get_slot("delivery_agent")
        da_box = (
            da_slot_alt
            if da_slot_alt.present
            else _place_upper_right_box(MacroZoneBox(present=False), min_h=0.072)
        )
        if (
            da_box is not None
            and goods_origin_disp
            and origin_placement == "upper_box"
            and not origin_printed_upper
        ):
            _emit_origin_upper_box(da_box)
        elif (
            da_box is not None
            and not del_agent_lines
            and carrier_office_distractor_lines
            and carrier_placement_style != "signature_only"
        ):
            # Explicit multi-line Carrier Origin Branch / Booking Desk / HQ negative contrast block
            co_cap_styled = _apply_caption_style(
                carrier_office_distractor_cap or "CARRIER ORIGIN OFFICE", caption_casing
            )
            co_html = [
                f"<b>{_esc(ln)}</b>" if idx_c == 0 else _esc(ln)
                for idx_c, ln in enumerate(carrier_office_distractor_lines)
            ]
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    da_box,
                    co_cap_styled,
                    co_html,
                    carrier_office_distractor_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=7.2,
                    rng=rng,
                )
            )
        elif (
            da_box is not None
            and not del_agent_lines
            and carrier_name
            and not hide_carrier_in_hdr
            and carrier_placement_style != "signature_only"
            and rng.random() < 0.14
        ):
            # Authentic real-B/L upper-right Carrier Corporate HQ / Registered Office block
            # (CMA CGM, Grimaldi, Messina, Sealand, Turkon, Dalaro): destroys the spatial shortcut
            # that "any company+address in upper-right box == deliveryAgent" AND teaches carrierName!
            hq_lines_p: list[str] = []
            hq_lines_h: list[str] = []
            c_style = rng.choices(["cma_carrier_prefix", "corp_hq_box"], weights=[0.55, 0.45], k=1)[
                0
            ]
            if c_style == "cma_carrier_prefix":
                hq_cap = _apply_caption_style(
                    rng.choice(["CARRIER", "CARRIER DETAILS", "ISSUING CARRIER"]),
                    caption_casing,
                )
                l0 = f"CARRIER: {carrier_name}"
                hq_lines_p.append(l0)
                hq_lines_h.append(f"<b>{_esc(l0)}</b>")
            else:
                hq_cap = _apply_caption_style(
                    rng.choice(["CARRIER'S REGISTERED OFFICE", "CARRIER HEADQUARTERS", "CARRIER"]),
                    caption_casing,
                )
                hq_lines_p.append(carrier_name)
                hq_lines_h.append(f"<b>{_esc(carrier_name)}</b>")
            if carrier_hq_line:
                hq_lines_p.append(carrier_hq_line)
                hq_lines_h.append(_esc(carrier_hq_line))
            for fcl in footer_corporate_lines[:1]:
                if fcl and fcl.lower() not in " ".join(hq_lines_p).lower():
                    hq_lines_p.append(fcl)
                    hq_lines_h.append(_esc(fcl))
            if footer_carrier_contact:
                hq_lines_p.append(footer_carrier_contact)
                hq_lines_h.append(_esc(footer_carrier_contact))
            elif len(hq_lines_p) < 2:
                reg_line = f"Registered Office - Reg. No. {rng.randint(10000000, 99999999)}"
                hq_lines_p.append(reg_line)
                hq_lines_h.append(_esc(reg_line))
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    da_box,
                    hq_cap,
                    hq_lines_h,
                    hq_lines_p,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=7.2,
                    rng=rng,
                )
            )
        elif da_box is not None and empty_delivery_agent_box and not del_agent_lines:
            # Authentic blank captioned delivery-agent box (~7-12% on Real-600 -> teaches empty box == None!)
            emitted_empty_delivery_box = True
            emp_da_cap = _apply_caption_style(
                rng.choice(_DA_HEADINGS_POOL),
                caption_casing,
            )
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    da_box,
                    emp_da_cap,
                    ["&nbsp;"],
                    [""],
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=7.0,
                    rng=rng,
                )
            )
        elif da_box is not None and rng.random() < 0.62:
            notice_txt = _build_p0_dense_legal_paragraph(
                pb,
                doc_type=doc_type,
                neg=neg,
                num_orig=num_orig,
                rng=rng,
                n_extra_clauses=1,
                bare_waybill=bare_waybill,
                has_containers=bool(all_ctrs),
            )
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    da_box,
                    receipt_box_cap,
                    [_esc(notice_txt)],
                    [notice_txt],
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=6.4,
                    extra_cls="micro-legal",
                    rng=rng,
                )
            )

    # Place dedicated upper-right UNLK Point & Country of Origin box if still pending!
    if goods_origin_disp and origin_placement == "upper_box" and not origin_printed_upper:
        orig_gap = _place_upper_right_box(MacroZoneBox(present=False), min_h=0.044)
        if orig_gap is not None:
            _emit_origin_upper_box(orig_gap)

    # Fill authentic standard UNLK maritime upper-right reference/receipt legal boxes if empty space remains
    upper_filler_blocks: list[tuple[str, list[str], bool]] = []
    if (
        (not del_agent_lines)
        and carrier_office_distractor_lines
        and carrier_placement_style != "signature_only"
        and not any(carrier_office_distractor_lines[0] in part for part in p0_parts)
    ):
        upper_filler_blocks.append(
            (
                _apply_caption_style(
                    carrier_office_distractor_cap or "CARRIER ORIGIN OFFICE", caption_casing
                ),
                carrier_office_distractor_lines,
                False,
            )
        )
    if not export_ref_filled:
        upper_filler_blocks.append((export_ref_cap, export_ref_lines, False))
    upper_filler_blocks.append(
        (
            receipt_box_cap,
            [
                _build_p0_dense_legal_paragraph(
                    pb,
                    doc_type=doc_type,
                    neg=neg,
                    num_orig=num_orig,
                    rng=rng,
                    n_extra_clauses=2,
                    bare_waybill=bare_waybill,
                    has_containers=bool(all_ctrs),
                ),
            ],
            True,
        )
    )
    for f_cap, f_lines, is_legal_notice in upper_filler_blocks:
        gap_box = _place_upper_right_box(MacroZoneBox(present=False), min_h=0.042)
        if gap_box is not None:
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    gap_box,
                    f_cap,
                    [_esc(x) for x in f_lines],
                    f_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=7.0 if (is_legal_notice and gap_box.height >= 0.072) else 6.4,
                    extra_cls="micro-legal",
                    rng=rng,
                )
            )

    def _loc_lines(loc: Mapping[str, Any] | None, sb: MacroZoneBox) -> list[str]:
        if not loc:
            return [""]
        nm = str(loc.get("name") or "").strip()
        cty = str(loc.get("country") or "").strip()
        if not nm:
            return [cty]
        if cty and cty.lower() not in nm.lower():
            cty_disp = _format_country_surface(cty, nm, rng)
            # Stack port name & country onto 2 crisp narrow lines when vertical space allows
            # (keeps port OCR width ~0.12 like Real-600 while grounding BOTH name and country!)
            if sb.height >= 0.028 and len(cty_disp) > 4 and rng.random() < 0.65:
                return [nm, cty_disp]
            return [f"{nm}, {cty_disp}"]
        return [nm]

    # Route & Vessel slots (STRICT placeOfDelivery vs finalDestination caption disambiguation!
    # NEVER label placeOfDelivery as "Final Destination" and NEVER label finalDestination as "Place of Delivery"!)
    is_final_dest = bool(rt.get("finalDestination") and not rt.get("placeOfDelivery"))
    if is_final_dest:
        del_cap_pool = [
            "FINAL DESTINATION",
            "Final Destination (for the merchant's reference only)",
            "FINAL DESTINATION (FOR MERCHANT'S REF. ONLY)",
            "Final destination (on-carriage)",
            "ULTIMATE DESTINATION",
        ]
        raw_fd_cap = rng.choice(del_cap_pool)
        del_cap_chosen = (
            raw_fd_cap
            if (caption_casing != "upper" and any(ch.islower() for ch in raw_fd_cap))
            else _apply_caption_style(raw_fd_cap, caption_casing)
        )
    else:
        pld_cap_pool = [
            "PLACE OF DELIVERY",
            "PLACE OF DELIVERY (COMBINED TRANSPORT)",
            "PLACE OF DELIVERY*",
            "PLACE OF DELIVERY BY ON-CARRIER",
            "DELIVERY PLACE",
            "INLAND PLACE OF DELIVERY",
        ]
        # Canonical UNLK head weighting (~72% "PLACE OF DELIVERY") with ZERO "FINAL DESTINATION" leakage!
        raw_pld_cap = pld_cap_pool[0] if rng.random() < 0.72 else rng.choice(pld_cap_pool[1:])
        del_cap_chosen = _apply_caption_style(raw_pld_cap, caption_casing)
    if theme.numbered_captions:
        del_cap_chosen = _format_num_caption(del_cap_chosen, "12", num_style)

    # Decouple pre_carriage completely from placeOfReceipt (ZERO FEEDER/TRUCK shortcut!)
    # On real B/Ls, pre_carriage is blank ~80% of the time regardless of whether placeOfReceipt is filled.
    emitted_blank_route_masks: list[str] = []
    pre_carriage_lines = (
        [rng.choice(["FEEDER", "TRUCK", "RAIL", "BARGE", "BY ROAD", "INTERMODAL", "FEEDER VESSEL"])]
        if rng.random() < 0.20
        else [""]
    )
    if (
        pre_carriage_lines == [""]
        and "pre_carriage" in blank_route_mask_slots
        and get_slot("pre_carriage").present
    ):
        pre_carriage_lines = [rng.choice(["XXXXXXXX", "XXXXX", "********"])]
        emitted_blank_route_masks.append("pre_carriage")
    por_lines = _loc_lines(rt.get("placeOfReceipt"), get_slot("place_of_receipt"))
    if (
        por_lines == [""]
        and "place_of_receipt" in blank_route_mask_slots
        and get_slot("place_of_receipt").present
    ):
        por_lines = [rng.choice(["XXXXXXXX", "XXXXX", "********"])]
        emitted_blank_route_masks.append("place_of_receipt")
    pld_lines = _loc_lines(
        rt.get("placeOfDelivery") or rt.get("finalDestination"), get_slot("place_of_delivery")
    )
    if (
        pld_lines == [""]
        and "place_of_delivery" in blank_route_mask_slots
        and get_slot("place_of_delivery").present
    ):
        pld_lines = [rng.choice(["XXXXXXXX", "XXXXX", "********"])]
        emitted_blank_route_masks.append("place_of_delivery")
    # Dedicated TRANSSHIPMENT PORT route cell in flow_boxed_liner when pre_carriage slot is blank!
    ts_in_precarriage_boxed = bool(
        transshipment_dedicated_cell
        and ts_str
        and pre_carriage_lines == [""]
        and get_slot("pre_carriage").present
    )
    if ts_in_precarriage_boxed:
        pre_carriage_cap_use = _apply_caption_style(
            rng.choice(["TRANSSHIPMENT PORT", "PORT OF TRANSSHIPMENT", "TRANSSHIPMENT AT"]),
            caption_casing,
        )
        pre_carriage_lines_use = [ts_str]
    else:
        pre_carriage_cap_use = rng.choice(_UNLK_STANDARD_CAPTIONS["pre_carriage"])
        pre_carriage_lines_use = pre_carriage_lines
        if ts_str and not ts_in_vessel_plain and structural_engine == "flow_boxed_liner":
            vessel_plain.append(f"TRANSSHIPMENT: {ts_str}")
            ts_in_vessel_plain = True

    route_specs: list[tuple[str, str, str, list[str]]] = [
        ("pre_carriage", pre_carriage_cap_use, "7", pre_carriage_lines_use),
        ("place_of_receipt", "PLACE OF RECEIPT", "8", por_lines),
        ("vessel_voyage", "OCEAN VESSEL / VOYAGE NO.", "9", vessel_plain),
        (
            "port_of_loading",
            "PORT OF LOADING",
            "10",
            _loc_lines(rt.get("portOfLoading"), get_slot("port_of_loading")),
        ),
        (
            "port_of_discharge",
            "PORT OF DISCHARGE",
            "11",
            _loc_lines(rt.get("portOfDischarge"), get_slot("port_of_discharge")),
        ),
        ("place_of_delivery", del_cap_chosen, "12", pld_lines),
    ]
    printed_route_keys: set[str] = set()
    used_separate_vessel_voyage = False
    for s_name, def_cap, num_p, p_lines in route_specs:
        sb = get_slot(s_name)
        if not sb.present:
            continue
        printed_route_keys.add(s_name)
        if (
            s_name == "vessel_voyage"
            and (not omit_voy_from_vessel)
            and separate_vessel_voyage_boxes
            and sb.width >= 0.28
            and vsl_display
            and voy_display
        ):
            # Split vessel_voyage slot into 2 distinct side-by-side boxes (58/42 split so 9-char voyages NEVER clip!)
            used_separate_vessel_voyage = True
            split_x = sb.x1 + sb.width * 0.58
            vsl_box = _make_zone_box(
                sb.x1, sb.y1, split_x - 0.002, sb.y2, font_h=sb.font_height_norm
            )
            voy_box = _make_zone_box(
                split_x + 0.002, sb.y1, sb.x2, sb.y2, font_h=sb.font_height_norm
            )
            vsl_cap = _apply_caption_style(
                rng.choice(["OCEAN VESSEL", "VESSEL NAME", "VESSEL"]), caption_casing
            )
            voy_cap = _apply_caption_style(
                rng.choice(["VOYAGE NO.", "VOYAGE NUMBER", "VOYAGE"]), caption_casing
            )
            if theme.numbered_captions:
                vsl_cap = _format_num_caption(vsl_cap, num_p, num_style)
            vsl_p_lines = [vsl_display]
            if imo_or_ref_line:
                vsl_p_lines.append(imo_or_ref_line)
            if ts_str and ts_in_vessel_plain:
                vsl_p_lines.append(f"TRANSSHIPMENT: {ts_str}")
            vsl_h_lines = [
                f"<b>{_esc(x)}</b>" if idx_v == 0 else _esc(x)
                for idx_v, x in enumerate(vsl_p_lines)
            ]
            p0_parts.append(
                fit_cell(
                    "vessel_voyage",
                    vsl_box,
                    vsl_cap,
                    vsl_h_lines,
                    vsl_p_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=10.0,
                    rng=rng,
                )
            )
            p0_parts.append(
                fit_cell(
                    "voyage_number",
                    voy_box,
                    voy_cap,
                    [f"<b>{_nw(voy_display)}</b>"],
                    [voy_display],
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=10.0,
                    rng=rng,
                )
            )
            continue
        cap_clean = (
            _apply_caption_style(
                rng.choice(["VESSEL", "OCEAN VESSEL", "VESSEL NAME"]), caption_casing
            )
            if (s_name == "vessel_voyage" and omit_voy_from_vessel)
            else (
                def_cap
                if (
                    s_name == "place_of_delivery"
                    or (s_name == "pre_carriage" and ts_in_precarriage_boxed)
                )
                else cap_for(s_name, def_cap, num_p, box=sb)
            )
        )
        h_lines = [
            (f"<b>{_esc(x)}</b>" if (idx_r == 0 and x) else (_esc(x) if x else "&nbsp;"))
            for idx_r, x in enumerate(p_lines)
        ]
        p0_parts.append(
            fit_cell(
                s_name,
                sb,
                cap_clean,
                h_lines,
                p_lines,
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=10.2,
                rng=rng,
            )
        )

    # Orthogonal structural modes for cargo table & Page-0 mid/freight band
    cc = apply_print_transform_to_cargo_columns(page0.cargo_columns, typo_profile)
    cargo_mode_override = opts.get("cargo_table_mode")
    if cargo_mode_override:
        cargo_table_mode = str(cargo_mode_override)
    elif p0_ctrs and ((cc.has_dedicated_seal_col and rng.random() < 0.22) or rng.random() < 0.12):
        cargo_table_mode = "dedicated_seal_6col"
    elif (not per_ctr_p0_rider_total_mode) and rng.random() < 0.10:
        cargo_table_mode = "compact_3col_cargo"
    elif theme.tight_gutters or rng.random() < 0.24:
        cargo_table_mode = "unruled_tight_5col"
    elif rng.random() < 0.12:
        cargo_table_mode = "compact_inline_5col"
    else:
        cargo_table_mode = "classic_5col"

    # Cargo Header + 5- or 6-Column Cargo Body anchored directly to Flow's learned bounds & column widths
    ch_box = get_slot("cargo_header")
    cb_box = get_slot("cargo_body")
    cargo_x1, cargo_x2, w_marks, w_pkgs, w_desc, w_wt, w_vol = compute_clean_flow_cargo_widths(
        cc, cb_box=cb_box, hull_x1=hull_x1, hull_x2=hull_x2
    )
    cargo_span = max(cargo_x2 - cargo_x1, 0.72)

    # Precompute goods, measure unit tags, and footer dates/originals so cargo headers & SOB remarks can use them
    goods = (tgt.get("goodsItemDetails") or [{}])[0]
    poi_str = _format_location(tgt.get("placeOfIssue"), rng=rng)
    iss_date = _format_date_surface(str(tgt.get("issueDate") or ""), date_format)
    sob_date = _format_date_surface(str(tgt.get("shippedOnBoardDate") or ""), date_format)
    orig_str = _format_originals(num_orig, rng)

    _hdr_unit_map = {
        "kilogram": "KGS",
        "metric_tonne": "MT",
        "pound": "LBS",
        "cubic_metre": "CBM",
        "cubic_foot": "CFT",
    }
    gw_unit_code = str((goods.get("grossWeight") or {}).get("unit") or "kilogram")
    nw_unit_code = str((goods.get("netWeight") or {}).get("unit") or gw_unit_code)
    vol_unit_code = str((goods.get("volume") or {}).get("unit") or "cubic_metre")
    eff_dual_kg_mt_pre = bool(
        dual_kg_col_mt_body and gw_unit_code == "metric_tonne" and nw_unit_code == "metric_tonne"
    )
    wt_hdr_tag = "KGS" if eff_dual_kg_mt_pre else _hdr_unit_map.get(gw_unit_code, "KGS")
    vol_hdr_tag = _hdr_unit_map.get(vol_unit_code, "CBM")
    use_bare_wt_hdr = (
        measure_surface_style == "bare_under_hdr"
        and cargo_table_mode != "compact_3col_cargo"
        and nw_unit_code == gw_unit_code
        and not eff_dual_kg_mt_pre
    )
    use_bare_vol_hdr = (
        measure_surface_style == "bare_under_hdr" and cargo_table_mode != "compact_3col_cargo"
    )
    eff_wt_style = (
        "bare_under_hdr"
        if use_bare_wt_hdr
        else ("nospace" if measure_surface_style == "bare_under_hdr" else measure_surface_style)
    )
    eff_vol_style = (
        "bare_under_hdr"
        if use_bare_vol_hdr
        else ("nospace" if measure_surface_style == "bare_under_hdr" else measure_surface_style)
    )

    _HDR_UNIT_RE = re.compile(r"\s*\((?:KGS?|MT|TONS?|TONNES?|LBS?|CBM|M3|CFT)\)", re.I)

    def _with_unit_hdr(lbl: str, tag: str, enabled: bool) -> str:
        had_unit = bool(_HDR_UNIT_RE.search(lbl))
        clean_lbl = _HDR_UNIT_RE.sub("", lbl).strip()
        if enabled or had_unit:
            return f"{clean_lbl} ({tag})"
        return clean_lbl

    ch_y1 = ch_box.y1 if ch_box.present else 0.395
    ch_h = max(0.026, min(0.036, ch_box.height if ch_box.present else 0.030))
    w_marks_3 = round(max(13.0, min(19.5, w_marks * 0.88)), 2)
    w_wtvol_3 = round(max(19.5, min(26.5, w_wt + w_vol)), 2)
    w_desc_3 = round(100.0 - w_marks_3 - w_wtvol_3, 2)
    if cargo_table_mode == "dedicated_seal_6col":
        # Give Container/Seal col 18.0-19.5% so 16-char bold `size_prefix` IDs (`40HQ-AMFU8729353`)
        # never overflow across the cell border into `No. of Packages`!
        w_marks_6 = max(9.0, min(10.5, w_marks * 0.62))
        w_ctr_6 = max(18.0, min(19.5, w_marks * 0.25 + w_desc * 0.30))
        w_pkgs_6 = max(8.5, min(9.5, w_pkgs * 0.85))
        w_desc_6 = max(33.5, min(38.5, w_desc * 0.84))
        w_wt_6 = max(11.5, min(13.0, w_wt * 0.92))
        w_vol_6 = max(10.0, 100.0 - (w_marks_6 + w_ctr_6 + w_pkgs_6 + w_desc_6 + w_wt_6))
        tot6 = w_marks_6 + w_ctr_6 + w_pkgs_6 + w_desc_6 + w_wt_6 + w_vol_6
        w_marks_6, w_ctr_6, w_pkgs_6, w_desc_6, w_wt_6, w_vol_6 = (
            100.0 * w / tot6 for w in (w_marks_6, w_ctr_6, w_pkgs_6, w_desc_6, w_wt_6, w_vol_6)
        )
        hdr6_pool = pb.get("cargo_col_headers_6col") or []
        lbls6 = (
            [str(x) for x in rng.choice(hdr6_pool)[:6]]
            if hdr6_pool
            else [
                "MARKS & NOS.",
                "CONTAINER / SEAL NO.",
                "NO. & KIND OF PKGS",
                "DESCRIPTION OF GOODS",
                "GROSS WEIGHT",
                "MEASUREMENT",
            ]
        )
        lbls6[4] = _with_unit_hdr(lbls6[4], wt_hdr_tag, use_bare_wt_hdr)
        lbls6[5] = _with_unit_hdr(lbls6[5], vol_hdr_tag, use_bare_vol_hdr)
        hdr_cols = tuple(
            zip(
                [_esc(_apply_caption_style(x, caption_casing)) for x in lbls6],
                (w_marks_6, w_ctr_6, w_pkgs_6, w_desc_6, w_wt_6, w_vol_6),
                strict=True,
            )
        )
    elif cargo_table_mode == "compact_3col_cargo":
        if not all_ctrs:
            lbls3 = rng.choice(
                [
                    (
                        "Marks and Nos.",
                        "No. of Packages & Description of Goods",
                        "Gross Weight & Measurement",
                    ),
                    (
                        "Marks & Numbers",
                        "Kind of Packages / Units & Description of Goods",
                        "Weight / Measurement",
                    ),
                    (
                        "Marks and Nos.",
                        "Packages & Particulars Furnished by Shipper",
                        "Gross Weight & Measurement",
                    ),
                ]
            )
        else:
            lbls3 = rng.choice(
                [
                    (
                        "Marks and Nos. / Container No.",
                        "No. of Packages & Description of Goods",
                        "Gross Weight & Measurement",
                    ),
                    (
                        "Container / Marks and Nos.",
                        "Kind of Packages & Description of Goods",
                        "Weight / Measurement",
                    ),
                    (
                        "Marks and Nos.",
                        "Packages & Particulars Furnished by Shipper",
                        "Gross Weight & Measurement",
                    ),
                ]
            )
        hdr_cols = tuple(
            zip(
                [_esc(_apply_caption_style(x, caption_casing)) for x in lbls3],
                (w_marks_3, w_desc_3, w_wtvol_3),
                strict=True,
            )
        )
    else:
        non_ctr_5col_sets = [
            [
                "Marks and Nos.",
                "No. of Packages",
                "Description of Packages and Goods",
                "Gross Weight",
                "Measurement",
            ],
            ["Marks and Nos.", "Kind of Packages", "Description of Goods", "Weight", "Measurement"],
            [
                "Marks & Numbers",
                "No. & Kind of Units",
                "Description of Goods",
                "Gross Weight",
                "Measurement",
            ],
            [
                "Marks & Nos.",
                "No. & Kind",
                "Particulars Furnished by Shipper",
                "Gross Weight",
                "Measurement",
            ],
            [
                "Marks and Numbers",
                "Number of Units / Pkgs",
                "Description of Cargo",
                "Gross Weight",
                "Volume",
            ],
        ]
        canonical_5col_sets = [
            [
                "Marks and Nos.",
                "No. of Packages",
                "Description of Packages and Goods",
                "Gross Weight",
                "Measurement",
            ],
            ["Marks and Nos.", "Kind of Packages", "Description of Goods", "Weight", "Measurement"],
            [
                "Container No. / Marks & Nos.",
                "No. & Kind of Packages",
                "Description of Packages and Goods",
                "Gross Weight",
                "Measurement",
            ],
            [
                "Marks & Numbers",
                "No. of Pkgs",
                "Particulars Furnished by Shipper",
                "Gross Weight",
                "Measurement",
            ],
        ]
        hdr5_pool = pb.get("cargo_col_headers_5col") or []
        if not all_ctrs:
            # Strict non-containerized headers on c=0 Ro-Ro / breakbulk docs (kills 96.2% CONTAINER/SEAL leak!)
            non_ctr_pool = [
                h
                for h in hdr5_pool
                if h
                and not any(
                    k in " ".join(str(x).upper() for x in h) for k in ("CONTAINER", "CNTR", "SEAL")
                )
            ]
            if non_ctr_pool and rng.random() < 0.35:
                lbls5 = [str(x) for x in rng.choice(non_ctr_pool)[:5]]
            else:
                lbls5 = list(rng.choice(non_ctr_5col_sets))
        elif rng.random() < 0.65 or not hdr5_pool:
            lbls5 = list(rng.choice(canonical_5col_sets))
        else:
            lbls5 = [str(x) for x in rng.choice(hdr5_pool)[:5]]
        lbls5[3] = _with_unit_hdr(lbls5[3], wt_hdr_tag, use_bare_wt_hdr)
        lbls5[4] = _with_unit_hdr(lbls5[4], vol_hdr_tag, use_bare_vol_hdr)
        hdr_cols = tuple(
            zip(
                [_esc(_apply_caption_style(x, caption_casing)) for x in lbls5],
                (w_marks, w_pkgs, w_desc, w_wt, w_vol),
                strict=True,
            )
        )
    hdr_cells = "".join(
        f'<div class="ccol-h" style="width:{w:.2f}%;">{lbl}</div>' for lbl, w in hdr_cols
    )
    p0_parts.append(
        f'<div class="cargo-hdr-bar" style="left:{cargo_x1 * 100:.2f}%;top:{ch_y1 * 100:.2f}%;'
        f'width:{cargo_span * 100:.2f}%;height:{ch_h * 100:.2f}%;">'
        f"{hdr_cells}</div>"
    )

    # Assemble Page-0 5- or 6-column cargo contents (with per-container splitGoodsPlacement & zero shortcuts!)
    split_qty_by_ctr: dict[str, int] = {}
    for sp_item in goods.get("splitGoodsPlacement") or []:
        eq_k = str(sp_item.get("equipmentIdentifier") or "").strip()
        if eq_k and sp_item.get("packageQuantity") is not None:
            split_qty_by_ctr[eq_k] = int(sp_item["packageQuantity"])

    pkg_rows = goods.get("numberAndTypeOfPackages") or []
    # A printed PKGS suffix declares the R35 family PACKAGE. The optional
    # family belongs to the allocation level, independently of the count.
    primary_pkg_noun: str | None = None
    if pkg_rows:
        eff_alloc_idx = alloc_pkg_index if 0 <= alloc_pkg_index < len(pkg_rows) else 0
        alloc_pkg_entry = pkg_rows[eff_alloc_idx]
        if alloc_pkg_entry.get("packageFamily") is not None:
            _, _p0_verb = _format_pkg_surface({**alloc_pkg_entry, "packageQuantity": None}, rng)
            primary_pkg_noun = _p0_verb.strip()
            if not primary_pkg_noun:
                raise ValueError("An explicit allocation family requires a printable package noun")
        else:
            cross_line_pkg_generic = False

    # Match Real-Train-600: on ~15% of homogeneous containerized shipments, print container size/type
    # ONCE as a shipment-level header (`4 X 40'HC` / `10 X 20' GP CONTAINER`) instead of repeating it
    # on every individual container row (prevents scale overfitting to per-row-only sizeCategory!).
    uniq_ctr_sz_tp = {
        (c.get("sizeCategory"), c.get("typeCategory"))
        for c in all_ctrs
        if c.get("sizeCategory") is not None or c.get("typeCategory") is not None
    }
    shipment_level_ctr_sz = bool(
        all_ctrs
        and ctr_id_surface_style != "size_prefix"
        and len(uniq_ctr_sz_tp) == 1
        and all(
            c.get("sizeCategory") is not None or c.get("typeCategory") is not None for c in all_ctrs
        )
        and rng.random() < 0.15
    )
    # Document-level surface consistency cache (mirrors `_InlineSealStyle`: consumes the
    # ordinary `rng` draws while pinning the first chosen convention per document so a
    # single B/L never mixes equipment aliases, seal prefixes/owners, weight/volume units,
    # or container row syntaxes without disturbing downstream seeded choices).
    _doc_eq_sz_cache: dict[tuple[Any, Any], str] = {}
    _doc_unit_cache: dict[str, str] = {}
    _doc_owned_seal_cache: dict[str, tuple[str, str, bool]] = {}
    _doc_neutral_seal_cache: dict[bool, str] = {}
    _doc_second_seal_lbl: list[str | None] = [None]
    _doc_inline_m_style: list[str | None] = [None]
    _doc_soc_suffix: list[str | None] = [None]
    _doc_tare_style: list[int | None] = [None]

    def _pick_inline_m_style(_rng: random.Random) -> str:
        proposal = _rng.choice(["space", "nospace"])
        if _doc_inline_m_style[0] is None:
            _doc_inline_m_style[0] = proposal
        return _doc_inline_m_style[0]

    def _doc_eq_size_type(c: Mapping[str, Any]) -> str:
        proposal = _format_eq_size_type(c, rng)
        sz = c.get("sizeCategory")
        tp = c.get("typeCategory")
        if sz is None and tp is None:
            return proposal
        key = (sz, tp)
        if key not in _doc_eq_sz_cache:
            _doc_eq_sz_cache[key] = proposal
        return _doc_eq_sz_cache[key]

    def _doc_measure(
        m: Mapping[str, Any] | None, _rng: random.Random, *, style: str = "space"
    ) -> str:
        if not m or m.get("value") is None:
            return ""
        u_key = str(m["unit"])
        u_prop = _rng.choice(_UNIT_SURFACES.get(u_key, (u_key.upper(),)))
        if u_key not in _doc_unit_cache:
            _doc_unit_cache[u_key] = u_prop
        return _format_measure(m, _rng, style=style, unit_override=_doc_unit_cache[u_key])

    def _doc_seal_html(
        seal: Mapping[str, Any], _rng: random.Random, *, allow_bare: bool = True
    ) -> str:
        num = str(seal["sealNumber"])
        sp = seal.get("sealingParty")
        if sp is not None:
            sp_k = str(sp)
            prop_owned = owned_caption(sp_k, _rng)
            if sp_k not in _doc_owned_seal_cache:
                _doc_owned_seal_cache[sp_k] = prop_owned
            cap, sep_s, heading = _doc_owned_seal_cache[sp_k]
            prefix = "Seal Number:<br/>" if heading else ""
            return f"{prefix}{_nw(cap)}{sep_s}{_nw(num)}"
        prop_pfx = _neutral_seal_prefix(_rng, allow_bare)
        if allow_bare not in _doc_neutral_seal_cache:
            _doc_neutral_seal_cache[allow_bare] = prop_pfx
        return _doc_neutral_seal_cache[allow_bare] + _nw(num)

    def _doc_second_seal_subline(seal: Mapping[str, Any], _rng: random.Random) -> str:
        if seal.get("sealingParty"):
            return _doc_seal_html(seal, _rng, allow_bare=False)
        num = str(seal["sealNumber"])
        prop_lbl = _rng.choice(["SEAL/", "SEAL NO:", "A.S.NO:", "2ND SEAL:", "SEAL : ", "E-SEAL: "])
        if _doc_second_seal_lbl[0] is None:
            _doc_second_seal_lbl[0] = prop_lbl
        lbl = _doc_second_seal_lbl[0]
        if lbl.endswith("/") or lbl.endswith(" "):
            return f"{_nw(lbl)}{_nw(num)}"
        return f"{_nw(lbl)} {_nw(num)}"

    shipment_ctr_sz_header = ""
    if shipment_level_ctr_sz:
        sz_tok = _doc_eq_size_type(all_ctrs[0])
        if sz_tok:
            hdr_suffix = rng.choice(
                [
                    "",
                    " CONTAINER(S)",
                    " CTR(S)",
                    " CONTAINER" if len(all_ctrs) == 1 else " CONTAINERS",
                ]
            )
            x_sep = rng.choice([" X ", "X", " x "])
            if soc_container_tag:
                soc_prop = rng.choice([" SOC", " (SOC)", " SHIPPER OWNED"])
                if _doc_soc_suffix[0] is None:
                    _doc_soc_suffix[0] = soc_prop
                soc_hdr = _doc_soc_suffix[0]
            else:
                soc_hdr = ""
            shipment_ctr_sz_header = f"{len(all_ctrs)}{x_sep}{sz_tok}{hdr_suffix}{soc_hdr}"

    ctr_size_prefix_by_id: dict[str, str] = {}
    if ctr_id_surface_style == "size_prefix" and not shipment_level_ctr_sz:
        for c_item in all_ctrs:
            eq_k = str(c_item.get("equipmentIdentifier") or "").strip().upper()
            pref_tok = _format_eq_size_prefix_token(c_item, rng)
            if eq_k and pref_tok:
                ctr_size_prefix_by_id[eq_k] = pref_tok

    def _eq_disp(c: Mapping[str, Any]) -> str:
        eq_k = str(c["equipmentIdentifier"]).strip().upper()
        return _format_eq_id_surface(
            eq_k,
            ctr_id_surface_style,
            size_prefix_tok=ctr_size_prefix_by_id.get(eq_k, ""),
        )

    def _eq_disp_html(c: Mapping[str, Any]) -> str:
        raw_disp = _eq_disp(c)
        compact = raw_disp.replace(" ", "").replace("-", "")
        if (
            split_ctr_id_2box
            and len(compact) == 11
            and compact[:4].isalpha()
            and compact[4:].isdigit()
        ):
            return (
                f'<span class="cargo-hi" style="display:inline-flex;gap:8px;">'
                f"{_nw(compact[:4])}{_nw(compact[4:])}</span>"
            )
        return f'<span class="cargo-hi">{_nw(raw_disp)}</span>'

    def _row_eq_sz(c: Mapping[str, Any]) -> str:
        eq_k = str(c.get("equipmentIdentifier") or "").strip().upper()
        if shipment_level_ctr_sz:
            return ""
        if eq_k in ctr_size_prefix_by_id:
            return "SOC" if soc_container_tag else ""
        sz_s = _doc_eq_size_type(c)
        if soc_container_tag and sz_s and "SOC" not in sz_s.upper():
            soc_prop = rng.choice([" SOC", " (SOC)", " SHIPPER OWNED"])
            if _doc_soc_suffix[0] is None:
                _doc_soc_suffix[0] = soc_prop
            sz_s = f"{sz_s}{_doc_soc_suffix[0]}"
        return sz_s

    stack_ctr_size_below = bool((not slash_ctr_rows) and rng.random() < 0.28)

    def _ctr_hdr_lines(c: Mapping[str, Any]) -> list[str]:
        eq_sz = _row_eq_sz(c)
        eq_id_h = _eq_disp_html(c)
        if not eq_sz:
            return [eq_id_h]
        if stack_ctr_size_below:
            return [eq_id_h, f'<span class="cargo-lo">{_esc(eq_sz)}</span>']
        return [f"{eq_id_h} / {_esc(eq_sz)}"]

    def _ctr_pkg_line(c: Mapping[str, Any]) -> str:
        q_c = split_qty_by_ctr.get(str(c["equipmentIdentifier"]))
        if q_c is not None and (len(all_ctrs) >= 2 or cargo_qty_mode == "nested_different"):
            count = allocation_count_html(q_c, primary_pkg_noun, in_column=False)
            return f'<span class="cargo-lo">{count}</span>'
        return ""

    eff_per_ctr_p0_rider_total = bool(
        per_ctr_p0_rider_total_mode
        and bool(rider_ctrs)
        and bool(per_ctr_measures)
        and len(pkg_rows) == 1
        and pkg_rows[0].get("packageQuantity") is not None
        and bool(p0_ctrs)
        and all(str(c["equipmentIdentifier"]) in split_qty_by_ctr for c in p0_ctrs)
        and (cargo_table_mode != "compact_3col_cargo")
    )
    if eff_per_ctr_p0_rider_total:
        show_totals_bar = False
    # Allow per-container weights stacked BEFORE total weight on ~86% of multi-ctr docs (up to 6 ctrs on P0 ->
    # fills c02 pkgs_col, c08-09 wt_col, and c10 vol_col authentically just like REAL multi-container B/Ls!)
    eff_dual_kg_mt = bool(
        dual_kg_col_mt_body
        and (goods.get("grossWeight") or {}).get("unit") == "metric_tonne"
        and (goods.get("netWeight") or {}).get("unit") == "metric_tonne"
    )
    use_stacked_wt_col = bool(
        (stack_per_ctr_wt_above_total or (bool(per_ctr_measures) and rng.random() < 0.35))
        and (not eff_per_ctr_p0_rider_total)
        and (not eff_dual_kg_mt)
        and per_ctr_measures
        and (2 <= len(p0_ctrs) <= 6)
        and (cargo_table_mode not in ("compact_3col_cargo",))
    )

    def _ctr_meas_text(c: Mapping[str, Any]) -> str:
        if use_stacked_wt_col or eff_per_ctr_p0_rider_total:
            return ""
        cm = per_ctr_measures.get(str(c["equipmentIdentifier"]))
        if not cm:
            return ""
        bits: list[str] = []
        m_st = (
            "euro_dot_comma"
            if measure_surface_style == "euro_dot_comma"
            else _pick_inline_m_style(rng)
        )
        cw = _doc_measure(cm.get("grossWeight"), rng, style=m_st)
        if cw:
            bits.append(cw)
        cv = _doc_measure(cm.get("volume"), rng, style=m_st)
        if cv:
            bits.append(cv)
        return " / ".join(bits)

    include_ctr_tare = bool(all_ctrs and rng.random() < 0.24)
    if "ctr_tare_by_id" in opts:
        # A sampled VGM already includes this tare. Reuse it on every page.
        ctr_tare_by_id: dict[str, int] = opts["ctr_tare_by_id"]
        if set(ctr_tare_by_id) != {c["equipmentIdentifier"] for c in all_ctrs}:
            raise ValueError("Tare map must cover exactly the listed equipment")
    else:
        ctr_tare_by_id = {
            str(c["equipmentIdentifier"]): _synth_ctr_tare_kg(c, rng)
            for c in all_ctrs
            if c.get("equipmentIdentifier")
        }

    # Pin first container row's syntax choices across all rows in this document
    # while consuming the ordinary draws per row (zero downstream RNG drift).
    _slash_pinned: dict[str, Any] = {}

    def _format_slash_ctr_row(c: Mapping[str, Any]) -> str:
        # Match Real-Train-600: ~32% space-separated tabular inline rows (`MRKU8504207 ML-IN2387098 20 DRY 8'6 10 PKGS`),
        # ~22% CMA CGM / MSC inline `1x45HC 990 BAGS` / `CTRU/40HC | 3065 PACKAGE` rows, and ~46% slash-delimited rows!
        row_roll_p = rng.random()
        if "row_roll" not in _slash_pinned:
            _slash_pinned["row_roll"] = row_roll_p
        row_roll = _slash_pinned["row_roll"]
        use_cma_msc_inline = bool(row_roll < 0.22)
        use_space_row = bool(0.22 <= row_roll < 0.54)
        sep_p = (
            " "
            if (use_space_row or use_cma_msc_inline)
            else ("/<wbr>" if rng.random() < 0.55 else " / ")
        )
        if "sep" not in _slash_pinned:
            _slash_pinned["sep"] = sep_p
        sep = _slash_pinned["sep"]
        parts: list[str] = [_eq_disp_html(c)]
        eq_sz = _row_eq_sz(c)
        q_c = split_qty_by_ctr.get(str(c["equipmentIdentifier"]))
        include_row_pkg = bool(
            q_c is not None
            and (len(all_ctrs) >= 2 or cargo_qty_mode == "nested_different" or rng.random() < 0.72)
        )
        if use_cma_msc_inline:
            if eq_sz:
                sz_compact = eq_sz.replace("'", "").replace(" ", "")
                use_1x_p = rng.random() < 0.55
                if "cma_1x" not in _slash_pinned:
                    _slash_pinned["cma_1x"] = use_1x_p
                if _slash_pinned["cma_1x"]:
                    parts.append(f'<span class="cargo-lo">1x{_esc(sz_compact)}</span>')
                else:
                    parts[0] = f"{parts[0]}/{_esc(sz_compact)}"
            if include_row_pkg:
                q_tok = allocation_count_html(q_c, primary_pkg_noun, in_column=False)
                pipe_p = rng.random() < 0.45
                if "cma_pipe" not in _slash_pinned:
                    _slash_pinned["cma_pipe"] = pipe_p
                parts.append(
                    f'<span class="cargo-lo">| {q_tok}</span>'
                    if _slash_pinned["cma_pipe"]
                    else f'<span class="cargo-lo">{q_tok}</span>'
                )
            seals_c = list(c.get("seals") or [])
            extra_seal_sublines: list[str] = []
            for s_idx, s in enumerate(seals_c):
                if s_idx >= 1 and rng.random() < 0.55:
                    extra_seal_sublines.append(
                        f'<span class="cargo-lo">{_doc_second_seal_subline(s, rng)}</span>'
                    )
                elif s.get("sealingParty"):
                    parts.append(
                        f'<span class="cargo-lo">{_doc_seal_html(s, rng, allow_bare=False)}</span>'
                    )
                else:
                    bare_p = rng.random() < 0.65
                    pfx_p = "" if bare_p else rng.choice(["SEAL ", "SEAL: ", "SL:"])
                    if "cma_seal_pfx" not in _slash_pinned:
                        _slash_pinned["cma_seal_pfx"] = pfx_p
                    parts.append(
                        f'<span class="cargo-lo">{_slash_pinned["cma_seal_pfx"]}{_nw(str(s["sealNumber"]))}</span>'
                    )
        elif use_space_row:
            # Maersk/liner space-separated order: CTR_ID SEAL SIZE/TYPE PKGS WEIGHT
            seals_c = list(c.get("seals") or [])
            extra_seal_sublines = []
            for s_idx, s in enumerate(seals_c):
                if s_idx >= 1 and rng.random() < 0.60:
                    extra_seal_sublines.append(
                        f'<span class="cargo-lo">{_doc_second_seal_subline(s, rng)}</span>'
                    )
                elif s.get("sealingParty"):
                    parts.append(
                        f'<span class="cargo-lo">{_doc_seal_html(s, rng, allow_bare=False)}</span>'
                    )
                else:
                    parts.append(f'<span class="cargo-lo">{_nw(str(s["sealNumber"]))}</span>')
            if eq_sz:
                parts.append(f'<span class="cargo-lo">{_esc(eq_sz)}</span>')
        else:
            if eq_sz:
                parts.append(f'<span class="cargo-lo">{_esc(eq_sz)}</span>')
            if sm_str and "FCL" in sm_str:
                fcl_p = rng.random() < 0.30
                if "slash_fcl" not in _slash_pinned:
                    _slash_pinned["slash_fcl"] = fcl_p
                if _slash_pinned["slash_fcl"]:
                    parts.append('<span class="cargo-lo">FCL</span>')
            seals_c = list(c.get("seals") or [])
            extra_seal_sublines = []
            for s_idx, s in enumerate(seals_c):
                if s_idx >= 1 and rng.random() < 0.55:
                    extra_seal_sublines.append(
                        f'<span class="cargo-lo">{_doc_second_seal_subline(s, rng)}</span>'
                    )
                elif s.get("sealingParty"):
                    parts.append(
                        f'<span class="cargo-lo">{_doc_seal_html(s, rng, allow_bare=False)}</span>'
                    )
                else:
                    pfx_p = "" if rng.random() < 0.70 else "SEAL:"
                    if "slash_seal_pfx" not in _slash_pinned:
                        _slash_pinned["slash_seal_pfx"] = pfx_p
                    parts.append(
                        f'<span class="cargo-lo">{_slash_pinned["slash_seal_pfx"]}{_nw(str(s["sealNumber"]))}</span>'
                    )
        if (not use_cma_msc_inline) and include_row_pkg:
            count = allocation_count_html(q_c, primary_pkg_noun, in_column=False)
            parts.append(f'<span class="cargo-lo">{count}</span>')
        cm_txt = _ctr_meas_text(c)
        if cm_txt:
            parts.append(f'<span class="cargo-lo">{_esc(cm_txt)}</span>')
        elif len(all_ctrs) == 1 and goods.get("grossWeight") and rng.random() < 0.45:
            wt_inline = _doc_measure(goods.get("grossWeight"), rng, style=_pick_inline_m_style(rng))
            if wt_inline:
                parts.append(f'<span class="cargo-lo">{_esc(wt_inline)}</span>')
        if c.get("verifiedGrossMass"):
            vgm_s = _doc_measure(c["verifiedGrossMass"], rng, style="space")
            if vgm_s:
                parts.append(f'<span class="cargo-lo">VGM: {_nw(vgm_s)}</span>')
        if include_ctr_tare:
            t_kg = ctr_tare_by_id.get(str(c["equipmentIdentifier"]))
            if t_kg:
                t_idx_p = rng.choice([0, 1, 2])
                if _doc_tare_style[0] is None:
                    _doc_tare_style[0] = t_idx_p
                t_fmt = [f"TARE: {t_kg} KGS", f"TARE {t_kg} KG", f"TARE: {t_kg}"][
                    _doc_tare_style[0]
                ]
                parts.append(f'<span class="cargo-lo">{_esc(t_fmt)}</span>')
        if c.get("temperatureSetpoint"):
            ts = c["temperatureSetpoint"]
            u = (
                "°C"
                if (typo_profile.use_non_ascii_glyphs and ts["unit"] == "celsius")
                else ("C" if ts["unit"] == "celsius" else "F")
            )
            temp_val = f"{ts['value']:+.1f} {u}"
            parts.append(f'<span class="cargo-lo">SET TEMP: {_nw(temp_val)}</span>')
        row_main = sep.join(parts)
        if extra_seal_sublines:
            return row_main + "<br/>" + "<br/>".join(extra_seal_sublines)
        return row_main

    marks_col: list[str] = []
    ctr_col: list[str] = []
    pkgs_col: list[str] = []
    desc_col: list[str] = []
    wt_col: list[str] = []
    vol_col: list[str] = []

    use_bottom_alloc_strip = bool(
        bottom_alloc_strip
        and p0_ctrs
        and 1 <= len(p0_ctrs) <= 5
        and cargo_table_mode != "dedicated_seal_6col"
        and (not eff_per_ctr_p0_rider_total)
        and (not use_stacked_wt_col)
    )
    use_slash_rows = bool(
        slash_ctr_rows
        and p0_ctrs
        and cargo_table_mode != "dedicated_seal_6col"
        and (not use_bottom_alloc_strip)
    )
    p0_ctrs_emitted_in_left_col = False
    # Match real B/L variation: ~55% place shipping marks / N/M BELOW container/seal rows in Marks col
    # (prevents shortcutting exclusively to line-0 directly beneath the column header!).
    marks_lines_raw = list(goods.get("marksAndNumbers") or [])
    if marks_on_rider and marks_lines_raw:
        # Marks travel with the spill block on the selected continuation.
        if rng.random() < 0.40:
            marks_col.append('<span class="cargo-lo">SEE ATTACHED</span>')
        marks_below_ctr = False
    elif marks_in_desc_col and marks_lines_raw:
        marks_below_ctr = False
    else:
        marks_below_ctr = bool(
            marks_lines_raw and p0_ctrs and (not use_bottom_alloc_strip) and (rng.random() < 0.55)
        )
        if not marks_below_ctr:
            for mk in marks_lines_raw:
                marks_col.append(_esc(mk))

    def _emit_col_ctr_block(
        dest_col: list[str], c: Mapping[str, Any], *, hdr_stacked: bool = False
    ) -> None:
        if hdr_stacked:
            dest_col.append(f'<span class="cargo-hi">{_nw(_eq_disp(c))}</span>')
            eq_sz = _row_eq_sz(c)
            if eq_sz:
                dest_col.append(f'<span class="cargo-lo">{_esc(eq_sz)}</span>')
        else:
            dest_col.extend(_ctr_hdr_lines(c))
        seals_c = list(c.get("seals") or [])
        seal_htmls = [
            f'<span class="cargo-lo">{_doc_second_seal_subline(s, rng) if (s_idx >= 1 and rng.random() < 0.55) else _doc_seal_html(s, rng)}</span>'
            for s_idx, s in enumerate(seals_c)
        ]
        cp_l = _ctr_pkg_line(c)
        cm_t = _ctr_meas_text(c)
        # Authentic real-B/L interleaving (`Ext[6]` / `Ext[20]`): ~40% of multi-ctr columnar rows
        # place packages & gross weight/volume BEFORE the seal line(s) so seal is separated by 2-6 OCR regions!
        if interleave_seal_subrow and (cp_l or cm_t) and seal_htmls:
            if cp_l:
                dest_col.append(cp_l)
            if cm_t:
                dest_col.append(f'<span class="cargo-lo">{_esc(cm_t)}</span>')
            dest_col.extend(seal_htmls)
        else:
            dest_col.extend(seal_htmls)
            if cp_l:
                dest_col.append(cp_l)
            if cm_t:
                dest_col.append(f'<span class="cargo-lo">{_esc(cm_t)}</span>')
        if c.get("verifiedGrossMass"):
            vgm_s = _doc_measure(c["verifiedGrossMass"], rng, style="space")
            if vgm_s:
                dest_col.append(f'<span class="cargo-lo">VGM: {_nw(vgm_s)}</span>')
        if include_ctr_tare:
            t_kg = ctr_tare_by_id.get(str(c["equipmentIdentifier"]))
            if t_kg:
                dest_col.append(f'<span class="cargo-lo">TARE: {t_kg} KGS</span>')
        if c.get("temperatureSetpoint"):
            ts = c["temperatureSetpoint"]
            u = "C" if ts["unit"] == "celsius" else "F"
            temp_val = f"{ts['value']:+.1f} {u}"
            dest_col.append(f'<span class="cargo-lo">SET TEMP: {_nw(temp_val)}</span>')

    if cargo_table_mode == "dedicated_seal_6col" and p0_ctrs:
        p0_ctrs_emitted_in_left_col = True
        for c in p0_ctrs:
            _emit_col_ctr_block(ctr_col, c, hdr_stacked=False)
    elif (not use_bottom_alloc_strip) and (not use_slash_rows) and marks_distractor_ctr and p0_ctrs:
        p0_ctrs_emitted_in_left_col = True
        for c in p0_ctrs:
            _emit_col_ctr_block(marks_col, c, hdr_stacked=False)
    elif (not use_bottom_alloc_strip) and (not use_slash_rows) and (not marks_col) and p0_ctrs:
        p0_ctrs_emitted_in_left_col = True
        for c in p0_ctrs:
            _emit_col_ctr_block(marks_col, c, hdr_stacked=True)
    if marks_below_ctr:
        if marks_col:
            marks_col.append('<span class="cargo-lo">---</span>' if rng.random() < 0.25 else "")
        for mk in marks_lines_raw:
            marks_col.append(_esc(mk))
        marks_col = [m for m in marks_col if m]

    # Realistic non-container alphanumeric distractors (Egyptian ACID customs ref, vehicle VIN)
    if acid_distractor:
        acid_txt = rng.choice(
            [
                f"ACID NO: {acid_distractor}",
                f"ACID #{acid_distractor}",
                f"ACID NUMBER: {acid_distractor}",
            ]
        )
        if rng.random() < 0.50:
            marks_col.append(f'<span class="cargo-lo">{_esc(acid_txt)}</span>')
        else:
            desc_col.append(f'<span class="cargo-lo">{_esc(acid_txt)}</span>')
    if c0_iso_ref_distractor and not all_ctrs and rng.random() < 0.55:
        c0_d_txt = rng.choice(
            [
                f"PRIOR BOOKING / EXPORT FILE REF: {c0_iso_ref_distractor}",
                f"PREVIOUS BOOKING REF: {c0_iso_ref_distractor}",
                f"CANCELLED CONTAINER RESERVATION REF: {c0_iso_ref_distractor}",
            ]
        )
        desc_col.append(f'<span class="cargo-lo">{_esc(c0_d_txt)}</span>')
    # Hard-negative calibration on 0-marks docs: realistic invoice/incoterm/L/C references
    # in the cargo body so the extractor never grabs them into `marksAndNumbers` or `partyIdentifiers`.
    if (not marks_lines_raw) and rng.random() < 0.16:
        inv_num = f"{rng.choice(['PI', 'INV', 'LC', 'DC'])}{rng.randint(100400, 999899)}"
        pod_u = str(
            (tgt.get("route") or {}).get("portOfDischarge", {}).get("name") or "PORT"
        ).upper()
        neg_ref_txt = rng.choice(
            [
                f"AS PER PROFORMA INVOICE NO. {inv_num}",
                f"INCOTERMS 2020: CIF {pod_u}",
                f"DOCUMENTARY CREDIT NUMBER {inv_num}-XL",
                f"TERMS: FOB / INVOICE REF. {inv_num}",
            ]
        )
        desc_col.append(f'<span class="cargo-lo">{_esc(neg_ref_txt)}</span>')

    pkg_summary_bits: list[str] = []
    inline_packages: list[str] = []
    for p_idx, pkg in enumerate(pkg_rows):
        bare_count = pkg.get("packageFamily") is None
        if bare_count and pkg.get("packageQuantity") is None:
            raise ValueError("A package declaration requires a quantity or a family")
        _, verbose_p = _format_pkg_surface(
            pkg, rng, surface_alias=(package_surface_alias if p_idx == 0 else None)
        )
        pkg_summary_bits.append(verbose_p)
        # A caption distinguishes a bare quantity from a seal, size or
        # measurement when the count is repeated outside the package column.
        inline_packages.append(f"PACKAGES: {verbose_p}" if bare_count else verbose_p)
    if (
        cargo_qty_mode in ("nested_different", "equal_unquantified_secondary")
        and len(inline_packages) == 2
    ):
        nest_join = rng.choice([" CONTAINING ", " STC ", " / ", " (PACKED IN ", " - "])
        if nest_join == " (PACKED IN ":
            inline_summary = f"{inline_packages[0]} (PACKED IN {inline_packages[1]})"
        else:
            inline_summary = f"{inline_packages[0]}{nest_join}{inline_packages[1]}"
    else:
        inline_summary = " + ".join(inline_packages)
    if ctr_count_in_pkgs_col and all_ctrs and (not eff_per_ctr_p0_rider_total):
        c_u_lbl = rng.choice(
            ["CTNR", "CNTR", "CONTAINER"]
            if len(all_ctrs) == 1
            else ["CTNRS", "CNTRS", "CONTAINERS"]
        )
        pkgs_col.append(f'<span class="cargo-lo">{len(all_ctrs)} {c_u_lbl}</span>')
    if eff_per_ctr_p0_rider_total:
        # v30: Page 0 prints ONLY per-container package counts; grand TOTAL prints ONLY on the final rider page!
        for c_p0 in p0_ctrs:
            q_p0 = split_qty_by_ctr[str(c_p0["equipmentIdentifier"])]
            count = allocation_count_html(q_p0, primary_pkg_noun, in_column=True)
            pkgs_col.append(f'<span class="cargo-hi">{count}</span>')
    elif (
        cargo_qty_mode == "nested_different"
        and len(pkg_rows) == 2
        and pkg_rows[0].get("packageQuantity") is not None
        and pkg_rows[1].get("packageQuantity") is not None
    ):
        # Authentic nested multi-level packaging (e.g. `20 PALLETS CONTAINING 400 CARTONS`):
        # NEVER prints `+` or sums outer+inner; placements allocate strictly at `alloc_pkg_index`!
        p_phrase = rng.choice(
            [
                f"{pkg_summary_bits[0]} CONTAINING {pkg_summary_bits[1]}",
                f"{pkg_summary_bits[0]} ({pkg_summary_bits[1]})",
                f"{pkg_summary_bits[0]} / {pkg_summary_bits[1]}",
                f"{pkg_summary_bits[0]} STC {pkg_summary_bits[1]}",
            ]
        )
        pkgs_col.append(f'<span class="cargo-hi">{_esc(pkg_summary_bits[0])}</span>')
        desc_col.append(f'<span class="cargo-lo">{_esc(p_phrase)}</span>')
    elif (
        unquantified_secondary_pkg
        and len(pkg_rows) == 2
        and pkg_rows[0].get("packageQuantity") is not None
        and pkg_rows[1].get("packageQuantity") is None
    ):
        # Authentic real-B/L nested inner/outer packaging (`20 PALLETS CONTAINING BAGS`)
        p_phrase = rng.choice(
            [
                f"{pkg_summary_bits[0]} CONTAINING {pkg_summary_bits[1]}",
                f"{pkg_summary_bits[0]} (INNER {pkg_summary_bits[1]})",
                f"{pkg_summary_bits[0]} WITH {pkg_summary_bits[1]}",
            ]
        )
        pkgs_col.append(f'<span class="cargo-hi">{_esc(pkg_summary_bits[0])}</span>')
        desc_col.append(f'<span class="cargo-lo">{_esc(p_phrase)}</span>')
    else:
        pkg_mat_in_desc = bool(opts.get("pkg_material_in_desc", False))
        for p_idx, pkg in enumerate(pkg_rows):
            short_p = pkg_summary_bits[p_idx]
            verbose_p = pkg_summary_bits[p_idx]
            if cross_line_pkg_generic and pkg.get("packageQuantity") and len(pkg_rows) == 1:
                pkgs_col.append(
                    f'<span class="cargo-hi">{_esc(f"{pkg['packageQuantity']} PACKAGES")}</span>'
                )
                desc_col.append(
                    f'<span class="cargo-lo">{_esc(f"SAID TO CONTAIN: {verbose_p}")}</span>'
                )
            elif pkg_mat_in_desc and pkg.get("packageMaterial") and len(pkg_rows) == 1:
                # Match REAL-149 (~62% of material docs): generic family in pkg col + material stated in desc col!
                bare_pkg = {
                    k: v
                    for k, v in pkg.items()
                    if k not in ("packageMaterial", "packageQualifiers")
                }
                bare_str, _ = _format_pkg_surface(bare_pkg, rng)
                mat_only = re.sub(r"^\d[\d,]*\s+", "", verbose_p).strip()
                mat_line = rng.choice(
                    [
                        f"PACKING TYPE: {mat_only}",
                        f"PACKED IN {mat_only}",
                        f"PACKAGE SPECIFICATION: {verbose_p}",
                    ]
                )
                pkgs_col.append(f'<span class="cargo-hi">{_esc(bare_str)}</span>')
                desc_col.append(f'<span class="cargo-lo">{_esc(mat_line)}</span>')
            else:
                if (
                    use_stacked_wt_col
                    and len(pkg_rows) == 1
                    and pkg.get("packageQuantity") is not None
                    and all(str(c_p["equipmentIdentifier"]) in split_qty_by_ctr for c_p in p0_ctrs)
                ):
                    for c_p in p0_ctrs:
                        q_cp = split_qty_by_ctr[str(c_p["equipmentIdentifier"])]
                        count = allocation_count_html(q_cp, primary_pkg_noun, in_column=True)
                        pkgs_col.append(f'<span class="cargo-lo">{count}</span>')
                    pkgs_col.append(f'<span class="cargo-hi">TOTAL: {_esc(short_p)}</span>')
                else:
                    if cargo_table_mode == "compact_3col_cargo":
                        short_p = inline_packages[p_idx]
                    pkgs_col.append(f'<span class="cargo-hi">{_esc(short_p)}</span>')
    if sm_str and sm_placement != "footer":
        if split_sm_parts:
            # Authentic real-B/L split serviceMode: loadMode (`FCL/FCL`) in pkgs_col + handover (`FREE IN FREE OUT` / `CY/CY`) in desc_col!
            pkgs_col.append(f'<span class="cargo-lo">{_esc(sm_load_str)}</span>')
            sm_h_lbl = rng.choice(["", "", "DELIVERY TERMS: ", "MOVEMENT: "])
            desc_col.append(f'<span class="cargo-lo">{_esc(f"{sm_h_lbl}{sm_hand_str}")}</span>')
        elif sm_placement == "cargo" and rng.random() < 0.50:
            sm_c_lbl = rng.choice(["", "SERVICE MODE: ", "MOVEMENT: "])
            desc_col.append(f'<span class="cargo-lo">{_esc(f"{sm_c_lbl}{sm_str}")}</span>')
        else:
            pkgs_col.append(f'<span class="cargo-lo">{_esc(sm_str)}</span>')
    if shipment_ctr_sz_header:
        # Place shipment-level container summary in desc_col only (never push pkgs_col/sm_str down!)
        desc_col.append(f'<span class="cargo-hi">{_esc(shipment_ctr_sz_header)}</span>')

    # Diversify SLAC wording & placement (and omit ~22% of the time like real B/Ls!)
    slac_variants = [
        f"SHIPPER'S LOAD, STOW, WEIGHT AND COUNT ({len(all_ctrs)} CONTAINER(S))",
        "SHIPPER'S LOAD AND COUNT.",
        f"SAID TO CONTAIN ({len(all_ctrs)} CTR)",
        "SHIPPER'S LOAD, STOW AND COUNT",
        f"SLAC - {len(all_ctrs)} CONTAINER(S)",
        "SHIPPER'S LOAD, COUNT & WEIGHT",
        f"SHIPPER'S LOAD, STOW & COUNT ({len(all_ctrs)} UNIT(S))",
        "SAID TO WEIGH / SHIPPER'S LOAD AND COUNT",
        f"S.L.A.C. ({len(all_ctrs)} CONTAINER(S) ONLY)",
        "STOWED AND COUNTED BY SHIPPER",
        f"STC / SLAC - {len(all_ctrs)} SEALED CONTAINER(S)",
        "SHIPPER PACKED, LOADED, STOWED AND COUNTED",
        f"TOTAL: {len(all_ctrs)} CONTAINER(S) - SHIPPER'S LOAD & COUNT",
        "MERCHANT'S LOAD, STOW, WEIGHT AND COUNT",
        f"SAID TO CONTAIN - {len(all_ctrs)} CONTAINER(S) SLAC",
        "SHIPPER'S STOW, LOAD, COUNT AND WEIGHT",
    ]
    slac_line = (
        f'<span class="cargo-lo">{_esc(rng.choice(slac_variants))}</span>' if all_ctrs else ""
    )
    slac_mode = rng.choices(
        ["below_desc", "in_pkgs", "line0", "omit"], weights=[0.34, 0.24, 0.20, 0.22], k=1
    )[0]
    # Major-liner cargo STC lead-in (~25% of containerized docs, e.g. Maersk/CMA CGM style)
    if (
        opts.get("major_liner_stc_leadin")
        and all_ctrs
        and pkg_summary_bits
        and not (cross_line_pkg_generic and len(pkg_rows) == 1)
    ):
        n_c_lbl = "CONTAINER" if len(all_ctrs) == 1 else "CONTAINERS"
        stc_lead = rng.choice(
            [
                f"{len(all_ctrs)} {n_c_lbl} SAID TO CONTAIN {inline_summary}",
                f"{len(all_ctrs)} {n_c_lbl} S.T.C. {inline_summary}",
                f"SAID TO CONTAIN: {inline_summary} ({len(all_ctrs)} {n_c_lbl})",
            ]
        )
        desc_col.append(f'<span class="cargo-lo">{_esc(stc_lead)}</span>')

    # Realistic cargo-header boilerplate & freight stamp distractors (NEVER extracted as goods.description!)
    if cargo_boilerplate_hdr:
        bp_hdr = rng.choices(
            [
                "PARTICULARS FURNISHED BY SHIPPER",
                "ABOVE PARTICULARS AS DECLARED BY SHIPPER",
                "PARTICULARS DECLARED BY SHIPPER - NOT VERIFIED",
                "SHIPPER'S LOAD, STOW AND COUNT",
                "DETAILS BELOW AS FURNISHED BY SHIPPER",
                "SAID TO BE - PARTICULARS FURNISHED BY SHIPPER",
            ],
            weights=[0.42, 0.16, 0.12, 0.12, 0.09, 0.09],
            k=1,
        )[0]
        desc_col.append(f'<span class="cargo-lo">{_esc(bp_hdr)}</span>')
    if slac_line and slac_mode == "line0":
        desc_col.append(slac_line)
    # v30: Stacked, HS-interleaved disjoint, ;-joined, glued-prefix, glued-suffix, and repeated descriptions!
    rider_spillover_lines: list[str] = []
    hs_already_emitted = False
    origin_already_emitted = False
    hs_codes_list = list(goods.get("hsCodes") or [])
    hs_lbl_chosen = rng.choice(
        ["HS CODE:", "H.S. CODE:", "H.S.CODE:", "HS:", "HSCODE:", "HS NO:", "HARMONIZED CODE:"]
    )
    hs_fmt_all = ", ".join(
        _nw(_format_hs_surface(h, style=hs_surface_style)) for h in hs_codes_list
    )

    desc_str_full = str(goods.get("description") or "").strip()
    if (
        isinstance(goods_description_lines_opt, list)
        and goods_description_lines_opt
        and " ".join(str(x).strip() for x in goods_description_lines_opt if str(x).strip())
        == desc_str_full
    ):
        desc_lines_use = [str(x).strip() for x in goods_description_lines_opt if str(x).strip()]
    else:
        desc_lines_use = [desc_str_full] if desc_str_full else []

    eff_desc_disjoint_hs = bool(
        len(desc_lines_use) >= 2
        and hs_codes_list
        and (not hs_on_rider)
        and desc_disjoint_hs_interleave
    )
    eff_desc_semicolon = bool(
        len(desc_lines_use) >= 2 and (not eff_desc_disjoint_hs) and desc_semicolon_join
    )

    eff_desc_on_rider_only = bool(desc_on_rider_only and spill_allowed and desc_lines_use)
    eff_desc_split_p0_rider = bool(
        desc_split_p0_rider
        and spill_allowed
        and (not eff_desc_on_rider_only)
        and (not eff_desc_disjoint_hs)
        and (not eff_desc_semicolon)
        and len(desc_lines_use) >= 2
    )
    eff_repeat_desc_in_rider_rows = bool(
        desc_repeat_mode == "per_ctr_rows"
        and bool(rider_ctrs)
        and all(len(v) <= 8 for v in rider_ctrs.values())
        and bool(desc_str_full)
        and len(desc_str_full) <= 130
    )
    eff_repeat_hs_in_rider_rows = bool(
        eff_repeat_desc_in_rider_rows and repeat_hs_per_ctr and bool(hs_codes_list)
    )

    emitted_desc_deferral_notice = False
    if desc_lines_use:
        if eff_desc_on_rider_only:
            # Real-B/L mode (8.5-16.9% of real docs): Page 0 defers goods description entirely to Page 2+!
            # ~18% omit any explicit deferral banner (just STC/pkgs summary on P0, matching real doc_a44bb232/doc_165dcc01);
            # ~82% sample across 22 authentic real-carrier deferral wordings & mixed/upper casing!
            if rng.random() >= 0.18:
                defer_phrase = rng.choice(
                    [
                        "AS PER ATTACHED LIST",
                        "AS PER ATTACHED",
                        "SEE ATTACHMENT",
                        "(SEE ATTACHMENT)",
                        "AS PER APPENDIX",
                        "AS PER ATTACHED PAGE(S)",
                        "AS PER ATTACHED RIDER",
                        "AS PER ATTACHED SHEET",
                        "SEE ATTACHED SHEET",
                        "SEE ATTACHED PAPER",
                        "SEE ATTACHED LIST ***",
                        "*** AS PER ATTACHED SPECIFICATION",
                        "TO BE CONTINUED ON ATTACHED LIST",
                        "GOODS AS PER LIST ATTACHED.",
                        "CARGO DETAILS AS PER ATTACHED STATEMENT",
                        "DESCRIPTION OF GOODS AS PER ATTACHED STATEMENT",
                        "MARKS, DESCRIPTION OF GOODS AS PER ATTACHED STATEMENT",
                        "PLEASE SEE ATTACHED RIDER FOR CONTAINER / CARGO DESCRIPTION(S).",
                        "Please see attached RIDER for Container / Cargo Description(s).",
                        "PLEASE SEE ATTACHED RIDER PAGE(S) FOR DESCRIPTION OF PACKAGES AND GOODS",
                        "(Continued on attached Bill of Lading Rider page(s), if applicable)",
                        "CARGO PARTICULARS CONTINUED ON ATTACHED SHEET",
                    ]
                )
                desc_col.append(f'<span class="cargo-lo">{_esc(defer_phrase)}</span>')
                emitted_desc_deferral_notice = True
            if not eff_repeat_desc_in_rider_rows:
                rider_desc_hdr = rng.choice(
                    [
                        "DESCRIPTION OF GOODS:",
                        "CARGO DESCRIPTION:",
                        "PARTICULARS OF GOODS:",
                        "DESCRIPTION OF PACKAGES AND GOODS:",
                        "",
                        "",
                    ]
                )
                if rider_desc_hdr:
                    rider_spillover_lines.append(f"<b>{_esc(rider_desc_hdr)}</b>")
                for dl_r in desc_lines_use:
                    rider_spillover_lines.append(_esc(dl_r))
            if hs_codes_list and not eff_repeat_hs_in_rider_rows:
                rider_spillover_lines.append(f"<b>{hs_lbl_chosen}</b> {hs_fmt_all}")
                hs_already_emitted = True
            elif eff_repeat_hs_in_rider_rows:
                hs_already_emitted = True
        elif eff_desc_split_p0_rider:
            # Real-B/L mode: multi-line goods description starts on Page 0 and continues on Page 2+!
            split_mid = max(1, len(desc_lines_use) // 2)
            disjoint_verbatim_segments["goodsItemDetails[0].description"] = list(desc_lines_use)
            for dl_p0 in desc_lines_use[:split_mid]:
                desc_col.append(f'<span class="cargo-hi">{_esc(dl_p0)}</span>')
            if rng.random() >= 0.20:
                cont_mk = rng.choice(
                    [
                        "--- CONTINUED ON ATTACHED SHEET ---",
                        "CONTINUED ON ATTACHED RIDER",
                        "CONT'D ON NEXT PAGE",
                        "(CONTINUED ON ATTACHED LIST)",
                        "*** CONTINUED ON SUPPLEMENTARY SHEET ***",
                        "SEE CONTINUATION SHEET",
                        "CONT. ON ATTACHED PAGE(S)",
                        "CONTINUED OVERLEAF",
                        "*** CONT'D ***",
                        "TO BE CONTINUED ON ATTACHED SHEET",
                        "CONTINUED ON PAGE 2",
                        "SEE ATTACHED SHEET",
                    ]
                )
                desc_col.append(f'<span class="cargo-lo">{_esc(cont_mk)}</span>')
            split_rider_hdr = rng.choice(
                [
                    "DESCRIPTION OF GOODS (CONTINUED):",
                    "CARGO PARTICULARS (CONT'D):",
                    "GOODS DESCRIPTION (CONTINUED):",
                    "",
                    "",
                ]
            )
            if split_rider_hdr:
                rider_spillover_lines.append(f"<b>{_esc(split_rider_hdr)}</b>")
            for dl_r in desc_lines_use[split_mid:]:
                rider_spillover_lines.append(_esc(dl_r))
        elif eff_desc_disjoint_hs:
            # True same-column disjoint HS-interleaved multi-item description (matches REAL-749 4.6%!)
            disjoint_verbatim_segments["goodsItemDetails[0].description"] = list(desc_lines_use)
            for idx_dl, dl_txt in enumerate(desc_lines_use):
                desc_col.append(f'<span class="cargo-hi">{_esc(dl_txt)}</span>')
                if idx_dl < len(desc_lines_use) - 1:
                    if idx_dl < len(hs_codes_list):
                        h_one = _nw(
                            _format_hs_surface(hs_codes_list[idx_dl], style=hs_surface_style)
                        )
                        desc_col.append(f'<span class="cargo-lo">{hs_lbl_chosen} {h_one}</span>')
                    elif idx_dl == 0:
                        desc_col.append(
                            f'<span class="cargo-lo">{hs_lbl_chosen} {hs_fmt_all}</span>'
                        )
            # Ensure any remaining HS codes beyond len(desc_lines_use)-1 are still grounded right below!
            if len(hs_codes_list) >= len(desc_lines_use):
                rem_hs = ", ".join(
                    _nw(_format_hs_surface(h, style=hs_surface_style))
                    for h in hs_codes_list[len(desc_lines_use) - 1 :]
                )
                desc_col.append(f'<span class="cargo-lo">{hs_lbl_chosen} {rem_hs}</span>')
            hs_already_emitted = True
        else:
            rendered_desc_htmls = (
                [f'<span class="cargo-hi">{_esc("; ".join(desc_lines_use))}</span>']
                if eff_desc_semicolon
                else [f'<span class="cargo-hi">{_esc(dl)}</span>' for dl in desc_lines_use]
            )
            # Optional glued prefix on line 0 (`12 BUNDLES OF <desc>`, `1X40' HC STC: 500 BAGS <desc>`, `6 PALLETS WITH <desc>`)
            if desc_glued_prefix_mode and pkg_summary_bits and (not eff_per_ctr_p0_rider_total):
                p0_bit = _esc(inline_packages[0])
                if pkg_rows[0].get("packageFamily") is None:
                    rendered_desc_htmls[0] = (
                        f'<span class="cargo-lo">{p0_bit} /</span> {rendered_desc_htmls[0]}'
                    )
                elif desc_glued_prefix_mode == "pkg_of":
                    rendered_desc_htmls[0] = (
                        f'<span class="cargo-lo">{p0_bit} OF</span> {rendered_desc_htmls[0]}'
                    )
                elif desc_glued_prefix_mode == "pkg_with":
                    rendered_desc_htmls[0] = (
                        f'<span class="cargo-lo">{p0_bit} WITH</span> {rendered_desc_htmls[0]}'
                    )
                elif desc_glued_prefix_mode == "ctr_stc_pkg":
                    if all_ctrs:
                        sz_c0 = _doc_eq_size_type(all_ctrs[0]) or "40'HC"
                        c_pref = f"{len(all_ctrs)}X{sz_c0} CONTAINER STC: {pkg_summary_bits[0]}"
                    else:
                        c_pref = f"STC: {pkg_summary_bits[0]}"
                    rendered_desc_htmls[0] = (
                        f'<span class="cargo-lo">{_esc(c_pref)}</span> {rendered_desc_htmls[0]}'
                    )
            # Optional glued suffix on last line (`<desc> HS:841490` or `<desc> (ORIGIN: INDIA)`)
            if desc_glued_suffix_mode == "hs_inline" and hs_codes_list and not hs_on_rider:
                rendered_desc_htmls[-1] = (
                    f'{rendered_desc_htmls[-1]} <span class="cargo-lo">HS:{hs_fmt_all}</span>'
                )
                hs_already_emitted = True
            elif (
                desc_glued_suffix_mode == "origin_inline"
                and goods_origin_disp
                and not origin_printed_upper
                and origin_placement == "cargo_line"
            ):
                rendered_desc_htmls[-1] = (
                    f'{rendered_desc_htmls[-1]} <span class="cargo-lo">(ORIGIN: {_esc(goods_origin_disp)})</span>'
                )
                origin_already_emitted = True
            desc_col.extend(rendered_desc_htmls)

            # Optional repeated description on Page-0 per-container rows OR continuation rider (single deduplicated target!)
            # Covers BOTH repeating HS code per container AND single shared HS code!
            if (
                desc_repeat_mode == "per_ctr_rows"
                and len(p0_ctrs) >= 2
                and len(desc_str_full) <= 105
            ):
                prefix_with_eq = bool(same_page_ctr_repeat)
                for idx_rep, c_rep in enumerate(p0_ctrs[:4], start=1):
                    q_rep = split_qty_by_ctr.get(str(c_rep["equipmentIdentifier"]))
                    count = allocation_count_html(q_rep, primary_pkg_noun, in_column=False)
                    q_rep_s = f"{count} - " if count else ""
                    hs_rep_s = (
                        f" | {hs_lbl_chosen} {hs_fmt_all}"
                        if (repeat_hs_per_ctr and hs_codes_list)
                        else ""
                    )
                    row_pfx = f"{_nw(_eq_disp(c_rep))}: " if prefix_with_eq else f"ITEM {idx_rep}: "
                    desc_col.append(
                        f'<span class="cargo-lo">{row_pfx}{q_rep_s}'
                        f"{_esc(desc_str_full)}{hs_rep_s}</span>"
                    )
                if repeat_hs_per_ctr and hs_codes_list:
                    hs_already_emitted = True
            elif desc_repeat_mode == "on_rider" and spill_allowed and len(desc_str_full) <= 130:
                rider_spillover_lines.append(f"<b>DESCRIPTION OF GOODS:</b> {_esc(desc_str_full)}")
                if hs_codes_list and (not hs_on_rider) and rng.random() < 0.55:
                    rider_spillover_lines.append(f"<b>{hs_lbl_chosen}</b> {hs_fmt_all}")

    # Optional total packages / containers in words line (incl. authentic `TWO (2) CONTAINERS ONLY` wording!)
    if total_pkg_in_words_mode and pkg_rows:
        tot_q_words = sum(
            int(p["packageQuantity"]) for p in pkg_rows if isinstance(p.get("packageQuantity"), int)
        )
        if all_ctrs and len(all_ctrs) <= 20 and rng.random() < 0.45:
            c_words = _int_to_english_words(len(all_ctrs)).upper()
            c_noun = "CONTAINER" if len(all_ctrs) == 1 else "CONTAINERS"
            tot_w_line = rng.choice(
                [
                    f"TOTAL: {c_words} ({len(all_ctrs)}) {c_noun} ONLY",
                    f"SAY {c_words} ({len(all_ctrs)}) {c_noun} ONLY",
                    f"TOTAL NO. OF CONTAINERS (IN WORDS): {c_words} ({len(all_ctrs)}) {c_noun} ONLY",
                ]
            )
            if eff_per_ctr_p0_rider_total:
                rider_spillover_lines.append(f"<b>{_esc(tot_w_line)}</b>")
            else:
                desc_col.append(f'<span class="cargo-lo">{_esc(tot_w_line)}</span>')
        elif 1 <= tot_q_words <= 999_999:
            words_s = _int_to_english_words(tot_q_words)
            if primary_pkg_noun is None:
                tot_w_line = (
                    f"TOTAL NO. OF PACKAGES (IN WORDS): {words_s.upper()} ({tot_q_words}) ONLY"
                )
            elif rng.random() < 0.45:
                tot_w_line = (
                    f"TOTAL: {words_s.upper()} ({tot_q_words}) {primary_pkg_noun.upper()} ONLY"
                )
            else:
                tot_w_line = (
                    f"Total Number Of Packages (in words): {words_s} {primary_pkg_noun.title()} Only"
                    if caption_casing != "upper"
                    else f"TOTAL NO. OF PACKAGES (IN WORDS): {words_s.upper()} ONLY"
                )
            if eff_per_ctr_p0_rider_total:
                rider_spillover_lines.append(f"<b>{_esc(tot_w_line)}</b>")
            else:
                desc_col.append(f'<span class="cargo-lo">{_esc(tot_w_line)}</span>')

    if vin_distractor:
        vin_txt = rng.choice([f"VIN: {vin_distractor}", f"CHASSIS / VIN NO: {vin_distractor}"])
        desc_col.append(f'<span class="cargo-lo">{_esc(vin_txt)}</span>')
    if invoice_date_distractor:
        desc_col.append(f'<span class="cargo-lo">{_esc(invoice_date_distractor)}</span>')
    if negative_year_distractor and not neg_yr_in_refs:
        desc_col.append(f'<span class="cargo-lo">{_esc(negative_year_distractor)}</span>')
    for np_ref in non_pid_reference_distractors:
        desc_col.append(f'<span class="cargo-lo">{_esc(np_ref)}</span>')
    if demurrage_free_time_distractor:
        desc_col.append(f'<span class="cargo-lo">{_esc(demurrage_free_time_distractor)}</span>')
    if final_dest_in_cargo and rt.get("finalDestination"):
        fd_cargo_str = _format_location(rt.get("finalDestination"), rng=rng)
        if fd_cargo_str:
            fd_phrase = rng.choice(
                [
                    f"FINAL DESTINATION: {fd_cargo_str}",
                    f"CARGO WILL BE IN TRANSIT TO {fd_cargo_str}",
                    f"IN TRANSIT TO FINAL DESTINATION: {fd_cargo_str}",
                ]
            )
            desc_col.append(f'<span class="cargo-lo">{_esc(fd_phrase)}</span>')
    # Keep spill fields together. The destination is assigned after duplex reordering.
    if hs_codes_list and not hs_already_emitted:
        if hs_on_rider:
            rider_spillover_lines.append(f"<b>{hs_lbl_chosen}</b> {hs_fmt_all}")
        else:
            desc_col.append(f'<span class="cargo-lo">{hs_lbl_chosen} {hs_fmt_all}</span>')
    if goods_origin_disp and not origin_printed_upper and not origin_already_emitted:
        orig_in_marks_already = bool(
            goods_origin_name
            and (not goods_origin_id)
            and any(goods_origin_name in str(mk) for mk in marks_lines_raw)
        )
        orig_in_desc_already = bool(
            goods_origin_name and (not goods_origin_id) and (goods_origin_name in desc_str_full)
        )
        if not (orig_in_marks_already or orig_in_desc_already):
            if goods_origin_id and not goods_origin_name:
                orig_lbl = rng.choice(
                    ["ORIGIN CODE:", "COUNTRY OF ORIGIN CODE:", "ORIGIN LOCODE:", "ORIGIN:"]
                )
            else:
                orig_lbl = rng.choice(
                    [
                        "COUNTRY OF ORIGIN:",
                        "ORIGIN:",
                        "MADE IN",
                        "PRODUCT OF",
                        "COO:",
                        "ORIGIN OF GOODS:",
                        "GOODS ORIGIN:",
                    ]
                )
            orig_html = f'<span class="cargo-lo">{_esc(f"{orig_lbl} {goods_origin_disp}")}</span>'
            if origin_placement == "marks" or rng.random() < 0.30:
                marks_col.append(orig_html)
            else:
                desc_col.append(orig_html)
    if exporter_country_distractor:
        exp_ctry_lbl = rng.choice(
            [
                "FOREIGN EXPORTER COUNTRY:",
                "EXPORTER COUNTRY:",
                "FOREIGN EXPORTER COUNTRY NAME:",
            ]
        )
        desc_col.append(
            f'<span class="cargo-lo">{_esc(f"{exp_ctry_lbl} {exporter_country_distractor}")}</span>'
        )
        if exporter_country_code_distractor:
            exp_code_lbl = rng.choice(
                [
                    "FOREIGN EXPORTER COUNTRY CODE:",
                    "EXPORTER COUNTRY CODE:",
                ]
            )
            desc_col.append(
                f'<span class="cargo-lo">{_esc(f"{exp_code_lbl} {exporter_country_code_distractor}")}</span>'
            )
    if (sob_in_cargo or sob_only_in_cargo) and sob_date:
        sob_clause = rng.choice(
            [
                f"SHIPPED ON BOARD {vsl_display} {sob_date}"
                if vsl_display
                else f"SHIPPED ON BOARD {sob_date}",
                f"LADEN ON BOARD THE VESSEL {vsl_display} ON {sob_date}"
                if vsl_display
                else f"LADEN ON BOARD {sob_date}",
                f"SHIPPED ON BOARD THE VESSEL {vsl_display} ON {sob_date}"
                if vsl_display
                else f"SHIPPED ON BOARD {sob_date}",
                f"SHIPPED ON BOARD {sob_date}",
                f"SHIPPED ON BOARD : {sob_date}",
                f"ON BOARD DATE: {sob_date}",
                f"CLEAN ON BOARD {sob_date}",
                f"LADEN ON BOARD {sob_date}",
            ]
        )
        desc_col.append(f'<span class="cargo-lo">{_esc(sob_clause)}</span>')
    if cargo_freight_stamp:
        frt_arr_c = (
            str((tgt.get("freight") or {}).get("paymentArrangement") or "")
            .upper()
            .replace("_", " ")
        )
        if frt_arr_c == "PREPAID":
            frt_stamp_txt = rng.choices(
                [
                    "FREIGHT PREPAID",
                    "Freight Prepaid",
                    "FREIGHT PREPAID / EXPRESS RELEASE",
                    "OCEAN FREIGHT PREPAID",
                ],
                weights=[0.52, 0.24, 0.14, 0.10],
                k=1,
            )[0]
            desc_col.append(f'<span class="cargo-lo">{_esc(frt_stamp_txt)}</span>')
        elif frt_arr_c == "COLLECT":
            frt_stamp_txt = rng.choices(
                ["FREIGHT COLLECT", "Freight Collect", "OCEAN FREIGHT COLLECT"],
                weights=[0.58, 0.28, 0.14],
                k=1,
            )[0]
            desc_col.append(f'<span class="cargo-lo">{_esc(frt_stamp_txt)}</span>')
    if slac_line and slac_mode == "below_desc":
        desc_col.append(slac_line)
    elif all_ctrs and slac_mode == "in_pkgs":
        pkgs_col.append(f'<span class="cargo-lo">{_esc(f"STC {len(all_ctrs)} CTR(S)")}</span>')

    # If Flow omitted place_of_delivery / place_of_receipt slot, print clearly in cargo remarks!
    if del_str and "place_of_delivery" not in printed_route_keys:
        del_fb_lbl = "FINAL DESTINATION" if is_final_dest else "PLACE OF DELIVERY"
        desc_col.append(_esc(f"{del_fb_lbl}: {del_str}"))
    if por_str and "place_of_receipt" not in printed_route_keys:
        desc_col.append(_esc(f"PLACE OF RECEIPT: {por_str}"))

    for dg in goods.get("dangerousGoods") or []:
        un_v = str(dg.get("unNumber") or "").strip()
        hc_raw = str(dg.get("hazardCategory") or "").strip()
        hc_str = V30_DG_HC_MAP[hc_raw] if hc_raw in V30_DG_HC_MAP else hc_raw.replace("_", " ")
        sub_strs = [
            V30_DG_HC_MAP[str(sh)] if str(sh) in V30_DG_HC_MAP else str(sh).replace("_", " ")
            for sh in (dg.get("subsidiaryHazardCategories") or [])
        ]
        pg_rom = {"HIGH_DANGER": "I", "MEDIUM_DANGER": "II", "LOW_DANGER": "III"}.get(
            str(dg.get("packingGroupCategory") or ""), str(dg.get("packingGroupCategory") or "")
        )
        fp_val = ""
        fp_unit = ""
        if (dg.get("flashPoint") or {}).get("temperature"):
            ft = dg["flashPoint"]["temperature"]
            fp_val = str(ft["value"])
            fp_unit = "C" if ft["unit"] == "celsius" else "F"

        # v30: Diversify across 4 authentic real-B/L DG formats (with 9/9 fixed IMDG numeric classes!)
        dg_fmt = rng.choices(
            ["slash_std", "compact_cl", "imo_colon", "imdg_first"],
            weights=[0.35, 0.25, 0.20, 0.20],
            k=1,
        )[0]
        if dg_fmt == "compact_cl":
            bits = []
            if un_v:
                bits.append(f"UN{un_v}")
            if hc_str:
                bits.append(f"CL. {hc_str}" + (f" ({', '.join(sub_strs)})" if sub_strs else ""))
            if pg_rom:
                bits.append(f"PG {pg_rom}")
            if fp_val:
                bits.append(f"FP {fp_val} {fp_unit}")
            if bits:
                desc_col.append(_esc(" ".join(bits)))
        elif dg_fmt == "imo_colon":
            bits = []
            if hc_str:
                bits.append(f"IMO CLASS: {hc_str}")
            if un_v:
                bits.append(f"UN NO: {un_v}")
            if sub_strs:
                bits.append(f"SUB RISK: {', '.join(sub_strs)}")
            if pg_rom:
                bits.append(f"PG: {pg_rom}")
            if fp_val:
                bits.append(f"FLASH POINT: {fp_val} DEG {fp_unit}")
            if bits:
                desc_col.append(_esc("  ".join(bits)))
        elif dg_fmt == "imdg_first":
            bits = []
            if hc_str:
                bits.append(f"IMDG {hc_str}")
            if un_v:
                bits.append(f"UN {un_v}")
            if sub_strs:
                bits.append(f"SUB {','.join(sub_strs)}")
            if pg_rom:
                bits.append(f"PG {pg_rom}")
            if fp_val:
                bits.append(f"FP {fp_val}{fp_unit}")
            if bits:
                desc_col.append(_esc(" ".join(bits)))
        else:
            dg_bits = []
            if un_v:
                dg_bits.append(f"UN {un_v}")
            if hc_str:
                dg_bits.append(f"IMDG CLASS {hc_str}")
            if sub_strs:
                dg_bits.append(f"SUB RISK {', '.join(sub_strs)}")
            if pg_rom:
                dg_bits.append(f"PG {pg_rom}")
            if fp_val:
                dg_bits.append(f"FLASH POINT: {fp_val} DEG {fp_unit}")
            if dg_bits:
                desc_col.append(_esc("DANGEROUS GOODS: " + " / ".join(dg_bits)))

    for hi in goods.get("handlingInstructions") or []:
        if handling_on_rider:
            hi_pfx = (
                rng.choice(["<b>STORAGE:</b> ", "<b>SPECIAL HANDLING:</b> ", "<b>REMARKS:</b> "])
                if rng.random() < 0.12
                else ""
            )
            rider_spillover_lines.append(f"{hi_pfx}{_esc(hi)}")
        elif (
            re.search(r"^(?:UNSTACKABLE|NON[\s-]?STACKABLE|KEEP\s+DRY|FRAGILE)$", hi.strip(), re.I)
            and rng.random() < 0.28
        ):
            # Authentic starred inline emphasis (`***NONSTACKABLE***` / `*NON STACKABLE*`)
            star = "***" if rng.random() < 0.5 else "*"
            desc_col.append(f'<span class="cargo-hi">{star}{_esc(hi)}{star}</span>')
        else:
            desc_col.append(_esc(hi))

    if marks_on_rider and marks_lines_raw:
        rider_spillover_lines.append("<b>MARKS &amp; NUMBERS:</b>")
        for mk in marks_lines_raw:
            rider_spillover_lines.append(_esc(mk))
    elif marks_in_desc_col and marks_lines_raw:
        for mk in marks_lines_raw:
            desc_col.append(_esc(mk))

    any_cargo_or_rider_pids = bool(
        ids_in_cargo
        or any(
            str(loc) in ("CARGO_BODY", "RIDER_PAGE", "BOTH")
            for locs in party_id_mentions_opt.values()
            if isinstance(locs, list)
            for loc in locs
        )
    )
    if any_cargo_or_rider_pids:
        _cng_p = parties.get("consignee")
        _cng_is_bank_or_to = bool(
            _cng_p is None
            or not str(_cng_p.get("name") or "").strip()
            or any(
                bw in str(_cng_p.get("name") or "").upper()
                for bw in ("BANK", "TO ORDER", "TO THE ORDER")
            )
        )
        _is_eg_corridor = bool(corridor_opt == "egypt_acid" or bool(acid_distractor))
        _cargo_role_prefixes: dict[str, tuple[str, ...]] = {
            "shipper": ("SHIPPER", "EXPORTER", "FOREIGN EXPORTER", "SHIPPER'S"),
            "consignee": (
                ("EGYPTIAN IMPORTER", "EGYPTIAN IMPORTER", "CONSIGNEE", "IMPORTER")
                if _is_eg_corridor
                else ("CONSIGNEE", "IMPORTER", "LOCAL IMPORTER")
            ),
            "notifyParties": (
                (
                    (
                        "EGYPTIAN IMPORTER",
                        "EGYPTIAN IMPORTER",
                        "IMPORTER",
                        "IMPORTER",
                        "LOCAL IMPORTER",
                    )
                    if _is_eg_corridor
                    else ("IMPORTER", "IMPORTER", "LOCAL IMPORTER", "IMPORTER'S", "NOTIFY PARTY")
                )
                if _cng_is_bank_or_to
                else ("NOTIFY", "NOTIFY PARTY")
            ),
            "forwardingAgent": ("FORWARDER", "FORWARDING AGENT"),
        }
        # Format in a stable draw order, then order complete declarations per
        # surface. A registration type and value must move together.
        cargo_declarations: dict[str, list[str]] = {}
        rider_declarations: dict[str, list[str]] = {}
        for role_key, prefix_choices in _cargo_role_prefixes.items():
            if role_key == "consignee" and acid_prefix_tin_only:
                # Disabled by policy (0/138 real docs); kept only if explicitly requested by a unit test.
                continue
            p_obj = (
                (parties.get(role_key) or [None])[0]
                if role_key == "notifyParties"
                else parties.get(role_key)
            )
            if isinstance(p_obj, Mapping):
                p_c = str(p_obj.get("country") or "")
                prefix = rng.choice(prefix_choices)
                # Bug C fix: Calibrate 2-line NAFEZA override strictly to realistic Egypt/GCC rate (~40% Egypt, ~10% other)
                # and exclude IMPORTER_EXPORTER_REGISTRATION_NUMBER so bare 1-line EXPORTER REGISTRATION NUMBER
                # / FOREIGN EXPORTER ID maps unambiguously to IMPORTER_EXPORTER_REGISTRATION_NUMBER!
                two_line_reg_prob = 0.40 if _is_eg_corridor else 0.10
                role_mentions = party_id_mentions_opt.get(role_key)
                for pid_idx, pid in enumerate(p_obj.get("partyIdentifiers") or []):
                    if isinstance(role_mentions, list) and pid_idx < len(role_mentions):
                        m_loc = str(role_mentions[pid_idx])
                        if m_loc == "PARTY_BOX":
                            continue
                        emit_on_rider = (m_loc == "RIDER_PAGE") or (
                            m_loc in ("CARGO_BODY", "BOTH") and party_id_on_rider
                        )
                    else:
                        if not ids_in_cargo:
                            continue
                        emit_on_rider = bool(party_id_on_rider)
                    declarations = (
                        rider_declarations
                        if emit_on_rider and spill_allowed
                        else cargo_declarations
                    )
                    role_lines = declarations.setdefault(role_key, [])
                    pid_t = str(pid["identifierType"])
                    if (
                        role_key == "shipper"
                        and pid_t
                        in (
                            "COMMERCIAL_REGISTRATION_NUMBER",
                            "VALUE_ADDED_TAX_NUMBER",
                            "TAX_REGISTRATION_NUMBER",
                            "TAX_IDENTIFICATION_NUMBER",
                            "UNIFIED_SOCIAL_CREDIT_CODE",
                        )
                        and rng.random() < two_line_reg_prob
                    ):
                        if pid_t == "COMMERCIAL_REGISTRATION_NUMBER":
                            reg_type_lbl = rng.choice(
                                [
                                    "FOREIGN EXPORTER REGISTRATION TYPE: COMPANY REGISTRATION NUMBER",
                                    "Shipper Registration Type: Company Registration Number",
                                    "EXPORTER REGISTRATION TYPE: COMMERCIAL REGISTRATION",
                                    "FOREIGN EXPORTER ID TYPE: COMMERCIAL REGISTRY",
                                    "EXPORTER REGISTRATION TYPE: CRN",
                                ]
                            )
                        elif pid_t == "VALUE_ADDED_TAX_NUMBER":
                            reg_type_lbl = rng.choice(
                                [
                                    "Foreign Exporter Registration Type: VAT Number",
                                    "FOREIGN EXPORTER REGISTRATION TYPE: VAT",
                                    "REGISTRATION TYPE: VAT NUMBER",
                                ]
                            )
                        elif pid_t == "TAX_REGISTRATION_NUMBER":
                            reg_type_lbl = rng.choice(
                                [
                                    "FOREIGN EXPORTER REGISTRATION TYPE: GST/TAX REG NUMBER",
                                    "Foreign Exporter Registration Type: Tax Registration Number",
                                ]
                            )
                        elif pid_t == "TAX_IDENTIFICATION_NUMBER":
                            reg_type_lbl = rng.choice(
                                [
                                    "FOREIGN EXPORTER REGISTRATION TYPE: TAX ID",
                                    "Foreign Exporter Registration Type: Tax Identification Number",
                                    "EXPORTER REGISTRATION TYPE: TIN",
                                ]
                            )
                        elif pid_t == "UNIFIED_SOCIAL_CREDIT_CODE":
                            reg_type_lbl = rng.choice(
                                [
                                    "FOREIGN EXPORTER REGISTRATION TYPE: UNIFIED SOCIAL CREDIT CODE",
                                    "Foreign Exporter Registration Type: USCC",
                                ]
                            )
                        else:
                            reg_type_lbl = rng.choice(
                                [
                                    "FOREIGN EXPORTER REGISTRATION TYPE: EXPORTER REGISTRY",
                                    "EXPORTER REGISTRATION TYPE: IMPORTER/EXPORTER CODE",
                                ]
                            )
                        reg_id_lbl = rng.choice(
                            [
                                "FOREIGN EXPORTER ID",
                                "Foreign Exporter ID",
                                "Shipper ID",
                                "FOREIGN EXPORTER REGISTRATION NO",
                                "EXPORTER REGISTRATION ID",
                            ]
                        )
                        reg_val = str(pid.get("value") or "").strip()
                        role_lines.extend(
                            (_esc(reg_type_lbl), f"{_esc(reg_id_lbl)}: {_nw(reg_val)}")
                        )
                        continue
                    raw_pid_line = _format_party_id_line(pid, p_c, prefix, rng, role_key=role_key)
                    if ": " in raw_pid_line:
                        cap_p, val_p = raw_pid_line.rsplit(": ", 1)
                        pid_line = f"{_esc(cap_p)}: {_nw(val_p)}"
                    else:
                        pid_line = _esc(raw_pid_line)
                    role_lines.append(pid_line)
        # 343 of 394 nearby importer/exporter caption pairs in R34 real train
        # were importer first. One document-level convention, independent of
        # caption sampling and the cargo/rider allocation.
        importer = "notifyParties" if _cng_is_bank_or_to else "consignee"
        importer_first = random.Random(f"{seed}:declarations").random() < 343 / 394
        for groups, destination in (
            (cargo_declarations, desc_col),
            (rider_declarations, rider_spillover_lines),
        ):
            if importer_first and importer in groups and "shipper" in groups:
                destination.extend(groups.pop(importer))
            for group in groups.values():
                destination.extend(group)

    # Always print Page-0 containers (bottom full-width allocation strip OR slash rows OR structured lines)
    # Fix v35: NEVER accidentally double-print p0_ctrs in both marks_col AND desc_col; only repeat on Page 0
    # when `same_page_ctr_repeat` is explicitly active (~3.5%, matching Real 3.0-4.5%!).
    bottom_alloc_header = ""
    bottom_alloc_rows: tuple[str, ...] = ()
    if use_bottom_alloc_strip and p0_ctrs:
        # P1_0020 realism fix: NEVER invent "EQUIPMENT ALLOCATION DETAILS" (0/749 real docs!).
        # ~70% of real lower-page container rows float unheaded directly below cargo text (Maersk space rows,
        # slash rows, or staggered unaligned 2-line floating rows); ~30% carry authentic container column headers.
        if rng.random() < 0.30:
            bottom_alloc_header = rng.choice(
                [
                    "CONTAINER NO. / SEAL NO. / TYPE / PACKAGES / WEIGHT",
                    "Container No.   Seal No.   Size/Type   Packages   Weight",
                    "CONTAINER / SEAL DETAILS",
                ]
            )
        staggered_float = (not bottom_alloc_header) and len(p0_ctrs) <= 4 and rng.random() < 0.28
        if staggered_float:
            st_rows: list[str] = []
            for c in p0_ctrs:
                eq_sz = _row_eq_sz(c)
                q_c = split_qty_by_ctr.get(str(c["equipmentIdentifier"]))
                seals_list = list(c.get("seals") or [])
                seal_s = "  ".join(
                    (_doc_seal_html(s, rng) if s.get("sealingParty") else _nw(str(s["sealNumber"])))
                    for s in seals_list
                )
                pkg_s = allocation_count_html(q_c, primary_pkg_noun, in_column=False)
                cm_s = _ctr_meas_text(c) or (
                    _doc_measure(goods.get("grossWeight"), rng, style="space")
                    if (len(all_ctrs) == 1 and goods.get("grossWeight"))
                    else ""
                )
                vgm_s = (
                    f"VGM: {_nw(_doc_measure(c['verifiedGrossMass'], rng, style='space'))}"
                    if c.get("verifiedGrossMass")
                    else ""
                )
                temp_s_bit = ""
                if c.get("temperatureSetpoint"):
                    ts = c["temperatureSetpoint"]
                    u = (
                        "°C"
                        if (typo_profile.use_non_ascii_glyphs and ts["unit"] == "celsius")
                        else ("C" if ts["unit"] == "celsius" else "F")
                    )
                    temp_val_s = f"{ts['value']:+.1f} {u}"
                    temp_s_bit = f"SET TEMP: {_nw(temp_val_s)}"
                indent_px = rng.choice([0, 8, 16, 24])
                ln1 = f"{_eq_disp_html(c)}" + (f" &nbsp; {_esc(eq_sz)}" if eq_sz else "")
                ln2_bits = [
                    b for b in (seal_s, pkg_s, _esc(cm_s) if cm_s else "", vgm_s, temp_s_bit) if b
                ]
                if ln2_bits:
                    st_rows.append(
                        f'{ln1}<br/><span class="cargo-lo" style="padding-left:{indent_px}px;">'
                        + " &nbsp;&nbsp; ".join(ln2_bits)
                        + "</span>"
                    )
                else:
                    st_rows.append(ln1)
            bottom_alloc_rows = tuple(st_rows)
        else:
            bottom_alloc_rows = tuple(_format_slash_ctr_row(c) for c in p0_ctrs)
    else:
        need_ctrs_in_desc = bool(
            p0_ctrs
            and (
                use_slash_rows
                or (not p0_ctrs_emitted_in_left_col and cargo_table_mode != "dedicated_seal_6col")
            )
        )
        if explicit_ctr_table_hdr and need_ctrs_in_desc:
            ctr_sub_hdr = rng.choice(
                [
                    "CONTAINER NO. / SEAL NO. / SIZE & TYPE / PACKAGES / WEIGHT",
                    "Container No.   Seal No.   Type   Packages   Gross Weight",
                    "CNTR NO. / SEAL NO. / TYPE / QTY / GROSS WT.",
                ]
            )
            desc_col.append(f'<span class="cap-inl">{_esc(ctr_sub_hdr)}</span>')
        if use_slash_rows:
            for c in p0_ctrs:
                desc_col.append(_format_slash_ctr_row(c))
        elif need_ctrs_in_desc:
            for c in p0_ctrs:
                seals_list = list(c.get("seals") or [])
                if (
                    len(seals_list) >= 2
                    and all(not s.get("sealingParty") for s in seals_list)
                    and rng.random() < 0.45
                ):
                    seals_txt = " / ".join(_nw(str(s["sealNumber"])) for s in seals_list)
                else:
                    seals_txt = " / ".join(_doc_seal_html(s, rng) for s in seals_list)
                eq_sz = _row_eq_sz(c)
                q_c = split_qty_by_ctr.get(str(c["equipmentIdentifier"]))
                q_bit = (
                    f" / {allocation_count_html(q_c, primary_pkg_noun, in_column=False)}"
                    if (
                        q_c is not None
                        and (len(all_ctrs) >= 2 or cargo_qty_mode == "nested_different")
                    )
                    else ""
                )
                cm_t = _ctr_meas_text(c)
                cm_bit = f" / {_esc(cm_t)}" if cm_t else ""
                sz_bit = f" / {_esc(eq_sz)}" if eq_sz else ""
                vgm_bit = (
                    f" / VGM: {_nw(_doc_measure(c['verifiedGrossMass'], rng, style='space'))}"
                    if c.get("verifiedGrossMass")
                    else ""
                )
                tare_bit = ""
                if include_ctr_tare:
                    t_kg = ctr_tare_by_id.get(str(c["equipmentIdentifier"]))
                    if t_kg:
                        tare_bit = f" / TARE: {t_kg} KG"
                temp_bit = ""
                if c.get("temperatureSetpoint"):
                    ts = c["temperatureSetpoint"]
                    u = (
                        "°C"
                        if (typo_profile.use_non_ascii_glyphs and ts["unit"] == "celsius")
                        else ("C" if ts["unit"] == "celsius" else "F")
                    )
                    temp_val_s = f"{ts['value']:+.1f} {u}"
                    temp_bit = f" / SET TEMP: {_nw(temp_val_s)}"
                desc_col.append(
                    f"{_eq_disp_html(c)}"
                    f'<span class="cargo-lo">{sz_bit} / {seals_txt}{q_bit}{cm_bit}{vgm_bit}{tare_bit}{temp_bit}</span>'
                )
    if all_ctrs_on_rider:
        att_notice = rng.choice(
            [
                f"SEE ATTACHED LIST ({len(all_ctrs)} CONTAINERS)",
                "AS PER ATTACHED LIST",
                "AS PER ATTACHED CONTAINER RIDER",
                "AS PER ATTACHED RIDER",
                "SEE ATTACHMENT",
                "(SEE ATTACHMENT)",
                "AS PER ATTACHED PAGE(S)",
                "AS PER APPENDIX",
                "*** AS PER ATTACHED SPECIFICATION",
                f"CONTAINER & SEAL DETAILS AS PER ATTACHED SHEET ({len(all_ctrs)} UNITS)",
                "ATTACHED SHEET - CONTAINER SPECIFICATION",
                "CONTAINER DETAILS AS PER ATTACHED LIST",
                "SEE ATTACHED SHEET",
                "AS PER ATTACHED",
            ]
        )
        marks_col.append(f'<span class="cargo-lo">{_esc(att_notice)}</span>')
        if not emitted_desc_deferral_notice and rng.random() >= 0.22:
            desc_col.append(f'<span class="cargo-lo">{_esc(att_notice)}</span>')
    elif rider_ctrs and rng.random() >= 0.20:
        ctr_cont_mk = rng.choice(
            [
                "*** CONTINUED ON ATTACHED SHEET ***",
                "CONTINUED ON ATTACHED LIST",
                "REMAINING CONTAINERS AS PER ATTACHED RIDER",
                "SEE ATTACHED SHEET FOR BALANCE CONTAINERS",
                "(CONTINUED ON ATTACHED RIDER PAGE(S))",
                "CONT'D ON ATTACHED SHEET",
                "AS PER ATTACHED LIST",
                "SEE ATTACHMENT",
                "TO BE CONTINUED ON ATTACHED LIST",
                "CONT'D ON NEXT PAGE",
                "BALANCE CONTAINERS ON ATTACHED PAGE(S)",
            ]
        )
        desc_col.append(f'<span class="cargo-lo">{_esc(ctr_cont_mk)}</span>')
    emitted_repeat_ctr_summary = False
    emitted_same_page_ctr_repeat = False
    if (
        (repeat_ctr_summary or same_page_ctr_repeat)
        and p0_ctrs
        and len(p0_ctrs) <= 4
        and (not use_bottom_alloc_strip)
    ):
        if rng.random() < 0.50:
            for c_dup in p0_ctrs:
                desc_col.append(_format_slash_ctr_row(c_dup))
        else:
            ctr_sum_lbl = rng.choice(["CONTAINER(S):", "CNTR NO(S):", "EQUIPMENT REF:"])
            ctr_sum_vals = ", ".join(_nw(_eq_disp(c)) for c in p0_ctrs)
            desc_col.append(f'<span class="cargo-lo">{_esc(ctr_sum_lbl)} {ctr_sum_vals}</span>')
        if repeat_ctr_summary:
            emitted_repeat_ctr_summary = True
        if same_page_ctr_repeat:
            emitted_same_page_ctr_repeat = True

    # A second, differently ordered list describes the same physical boxes.
    # Keep the existing treatment for already-repeated or inline-tare bills.
    # Record every decision, including skips, without using the renderer RNG.
    tare_contrast: dict[str, Any] = {}
    tare_html = ""
    if "complementary_tare" in opts:
        if opts["complementary_tare"] is not True:
            raise ValueError("complementary_tare requires an explicit positive request")
        if len(all_ctrs) < 2:
            tare_contrast["status"] = "not_multi"
        elif same_page_ctr_repeat or repeat_ctr_summary or eff_cross_page_ctr_repeat:
            tare_contrast["status"] = "repeat_selected"
        elif include_ctr_tare:
            tare_contrast["status"] = "inline_tare_selected"
        else:
            from document_ocr.synthesis.direct_layout.equipment_index import tare_index

            listing = tare_index(all_ctrs, ctr_tare_by_id, seed=seed)
            tare_html = listing.html
            desc_col.append(tare_html)
            tare_contrast = {
                "status": "authored",
                "rows": [[row.equipment_id, row.tare_kg] for row in listing.rows],
            }

    # Guarantee notify / 2nd notify / forwarding / delivery agents print intact (NEVER truncate lines!)
    if notify_lines and not notify_printed:
        desc_col.append("<b>NOTIFY PARTY:</b>")
        for nl in notify_lines:
            desc_col.append(_esc(nl))
    notify2_in_upper_eff = bool(
        notify2_lines
        and (
            (structural_engine == "flow_boxed_liner" and notify2_printed_upper_boxed)
            or (structural_engine != "flow_boxed_liner" and notify2_in_upper_opt)
        )
    )
    if notify2_lines and not notify2_in_upper_eff:
        n2_hdr = rng.choice(["2ND NOTIFY PARTY:", "ALSO NOTIFY:", "SECOND NOTIFY PARTY:"])
        desc_col.append(f"<b>{_esc(n2_hdr)}</b>")
        for n2l in notify2_lines:
            desc_col.append(_esc(n2l))
    if fwd_lines and not fwd_printed:
        desc_col.append("<b>FORWARDING AGENT:</b>")
        for fl in fwd_lines:
            desc_col.append(_esc(fl))
    if consolidator_lines:
        desc_col.append("<b>CONSOLIDATOR:</b>")
        for cln in consolidator_lines:
            desc_col.append(_esc(cln))
    if da_on_rider_eff:
        da_r_hdr = rng.choice(_DA_HEADINGS_POOL)
        rider_spillover_lines.append(f"<b>{_esc(da_r_hdr)}:</b>")
        for dl in del_agent_lines:
            rider_spillover_lines.append(_esc(dl))
    elif del_agent_lines and (
        (
            structural_engine == "flow_boxed_liner"
            and (not del_agent_printed)
            and (not da_footer_mode)
        )
        or (structural_engine != "flow_boxed_liner" and delivery_agent_placement == "mid_cargo")
    ):
        da_c_hdr = rng.choice(_DA_HEADINGS_POOL)
        desc_col.append(f"<b>{_esc(da_c_hdr)}:</b>")
        for dl in del_agent_lines:
            desc_col.append(_esc(dl))

    coherent_neg_pool = _filter_coherent_negative_clauses(
        pb, doc_type=doc_type, neg=neg, num_orig=num_orig
    )
    if include_negative_clauses:
        n_neg = 2 if rng.random() < 0.45 else 1
        for nc in rng.sample(coherent_neg_pool, k=min(n_neg, len(coherent_neg_pool))):
            desc_col.append(f'<span class="cargo-lo">{_esc(nc)}</span>')

    gw_str = _doc_measure(goods.get("grossWeight"), rng, style=eff_wt_style)
    nw_str = _doc_measure(goods.get("netWeight"), rng, style=eff_wt_style)
    vol_str = _doc_measure(goods.get("volume"), rng, style=eff_vol_style)
    gw_str_unit = (
        _doc_measure(goods.get("grossWeight"), rng, style="space")
        if eff_wt_style == "bare_under_hdr"
        else gw_str
    )
    vol_str_unit = (
        _doc_measure(goods.get("volume"), rng, style="space")
        if eff_vol_style == "bare_under_hdr"
        else vol_str
    )

    def _fmt_m_html(m_txt: str) -> str:
        if " " in m_txt:
            m_num, _, m_u = m_txt.partition(" ")
            return f"{_nw(m_num)} {_esc(m_u)}"
        return _nw(m_txt)

    has_per_ctr_m = bool(per_ctr_measures)
    gw_lbl_pool = ["Gross Weight:", "Gross Wt:", "G.W.:", "Gross:"]
    vol_lbl_pool = ["Measurement:", "Volume:", "Meas.:"]
    gw_lbl_txt = _apply_caption_style(rng.choice(gw_lbl_pool), caption_casing)
    nw_lbl_txt = _apply_caption_style(
        rng.choice(["Net Weight:", "Net Wt:", "N.W.:", "Net:"]), caption_casing
    )
    vol_lbl_txt = _apply_caption_style(rng.choice(vol_lbl_pool), caption_casing)

    # Match Real-Train-600 (68.4% of netWeight printed inside cargo description body, x < 0.62,
    # and ~18% on continuation/rider pages!) + Maersk dual-unit KGS column / MT body rule!
    nw_in_desc_emitted = False
    omit_nw_from_wt_col = False
    if eff_dual_kg_mt:
        # Print BOTH GROSS WT & NET WT together in MT inside cargo body, and equivalent KGS in wt_col!
        gw_mt_s = _doc_measure(goods.get("grossWeight"), rng, style=_pick_inline_m_style(rng))
        nw_mt_s = _doc_measure(goods.get("netWeight"), rng, style=_pick_inline_m_style(rng))
        desc_col.append(f'<span class="cargo-lo">GROSS WT: {_fmt_m_html(gw_mt_s)}</span>')
        desc_col.append(f'<span class="cargo-lo">NET WT: {_fmt_m_html(nw_mt_s)}</span>')
        gw_kg_equiv = round(float(goods["grossWeight"]["value"]) * 1000.0, 2)
        gw_str = f"{gw_kg_equiv:,.2f} KGS"
        nw_in_desc_emitted = True
        omit_nw_from_wt_col = True
    elif nw_str and net_wt_on_rider:
        nw_r_str = _doc_measure(goods.get("netWeight"), rng, style=_pick_inline_m_style(rng))
        rider_spillover_lines.append(f"<b>TOTAL NET WEIGHT:</b> {_fmt_m_html(nw_r_str)}")
        omit_nw_from_wt_col = True
    elif nw_str and net_weight_in_desc:
        nw_desc_str = (
            _doc_measure(goods.get("netWeight"), rng, style=_pick_inline_m_style(rng))
            if eff_wt_style == "bare_under_hdr"
            else nw_str
        )
        nw_desc_lbl = _apply_caption_style(
            rng.choice(["NET WEIGHT:", "N.W.:", "NET WT:", "TOTAL NET WEIGHT:", "NETT WEIGHT:"]),
            caption_casing,
        )
        desc_col.append(
            f'<span class="cargo-lo">{_esc(nw_desc_lbl)} {_fmt_m_html(nw_desc_str)}</span>'
        )
        nw_in_desc_emitted = True
        omit_nw_from_wt_col = rng.random() < 0.80

    # Optional authentic dual Metric + Imperial secondary display (calibrated to Real-600: ~2% LBS, ~0.5% CFT!)
    lbs_sub = ""
    cft_sub = ""
    if dual_imperial_units:
        gw_o = goods.get("grossWeight")
        if gw_o and gw_o.get("unit") == "kilogram" and gw_o.get("value") is not None:
            lbs_v = float(gw_o["value"]) / KG_PER_POUND
            lbs_sub = f"{lbs_v:,.2f} LBS"
        vo_o = goods.get("volume")
        if (
            vo_o
            and vo_o.get("unit") == "cubic_metre"
            and vo_o.get("value") is not None
            and rng.random() < 0.25
        ):
            # One international foot is exactly 0.3048 metres.
            cft_v = float(vo_o["value"]) / 0.3048**3
            cft_sub = f"{cft_v:,.2f} CFT"

    if eff_per_ctr_p0_rider_total:
        # v30: Page 0 prints ONLY per-container weights/volumes; grand TOTAL prints ONLY on final rider page!
        for c_w in p0_ctrs:
            cm_w = per_ctr_measures.get(str(c_w["equipmentIdentifier"])) or {}
            cw_s = _doc_measure(cm_w.get("grossWeight"), rng, style=eff_wt_style)
            if cw_s:
                wt_col.append(f'<span class="cargo-hi">{_fmt_m_html(cw_s)}</span>')
            cv_s = _doc_measure(cm_w.get("volume"), rng, style=eff_vol_style)
            if cv_s:
                vol_col.append(f'<span class="cargo-hi">{_fmt_m_html(cv_s)}</span>')
        if nw_str and not omit_nw_from_wt_col:
            wt_col.append(f'<span class="cargo-lo">{_esc(nw_lbl_txt)} {_fmt_m_html(nw_str)}</span>')
    elif use_stacked_wt_col:
        # Match Real-Train-600 multi-container tables: per-container weights stacked FIRST in wt_col,
        # followed by shipment TOTAL at the bottom (eliminates the "grab 1st weight" shortcut!).
        for c_w in p0_ctrs:
            cm_w = per_ctr_measures.get(str(c_w["equipmentIdentifier"])) or {}
            cw_s = _doc_measure(cm_w.get("grossWeight"), rng, style=eff_wt_style)
            if cw_s:
                wt_col.append(f'<span class="cargo-lo">{_fmt_m_html(cw_s)}</span>')
            cv_s = _doc_measure(cm_w.get("volume"), rng, style=eff_vol_style)
            if cv_s:
                vol_col.append(f'<span class="cargo-lo">{_fmt_m_html(cv_s)}</span>')
        tot_wt_lbl = _apply_caption_style(
            rng.choice(["TOTAL:", "TOTAL GROSS WEIGHT:", "TOTAL"]), caption_casing
        )
        if gw_str:
            wt_col.append(f'<span class="cargo-lo">{_esc(tot_wt_lbl)}</span>')
            wt_col.append(f'<span class="cargo-hi">{_fmt_m_html(gw_str)}</span>')
            if lbs_sub:
                wt_col.append(f'<span class="cargo-lo">{_esc(lbs_sub)}</span>')
        if nw_str and not omit_nw_from_wt_col:
            wt_col.append(f'<span class="cargo-lo">{_esc(nw_lbl_txt)} {_fmt_m_html(nw_str)}</span>')
        if vol_str:
            tot_vol_lbl = (
                re.sub(r"\s*GROSS\s+WEIGHT", "", tot_wt_lbl, flags=re.IGNORECASE).strip()
                or "TOTAL:"
            )
            vol_col.append(f'<span class="cargo-lo">{_esc(tot_vol_lbl)}</span>')
            vol_col.append(f'<span class="cargo-hi">{_fmt_m_html(vol_str)}</span>')
            if cft_sub:
                vol_col.append(f'<span class="cargo-lo">{_esc(cft_sub)}</span>')
    elif cargo_table_mode in ("compact_inline_5col", "compact_3col_cargo"):
        if gw_str:
            wt_col.append(
                f'<span class="cargo-lo">{_esc(gw_lbl_txt)}</span> <span class="cargo-hi">{_fmt_m_html(gw_str)}</span>'
            )
            if lbs_sub:
                wt_col.append(f'<span class="cargo-lo">({_esc(lbs_sub)})</span>')
        if nw_str and not omit_nw_from_wt_col:
            wt_col.append(f'<span class="cargo-lo">{_esc(nw_lbl_txt)} {_fmt_m_html(nw_str)}</span>')
        if vol_str:
            vol_col.append(
                f'<span class="cargo-lo">{_esc(vol_lbl_txt)}</span> <span class="cargo-hi">{_fmt_m_html(vol_str)}</span>'
            )
            if cft_sub:
                vol_col.append(f'<span class="cargo-lo">({_esc(cft_sub)})</span>')
    else:
        if gw_str:
            if use_bare_wt_hdr:
                wt_col.append(f'<span class="cargo-hi">{_fmt_m_html(gw_str)}</span>')
            else:
                wt_col.extend(
                    [
                        f'<span class="cargo-lo">{_esc(gw_lbl_txt)}</span>',
                        f'<span class="cargo-hi">{_fmt_m_html(gw_str)}</span>',
                    ]
                )
            if lbs_sub:
                wt_col.append(f'<span class="cargo-lo">{_esc(lbs_sub)}</span>')
        if nw_str and not omit_nw_from_wt_col:
            wt_col.extend(
                [
                    f'<span class="cargo-lo">{_esc(nw_lbl_txt)}</span>',
                    f'<span class="cargo-lo">{_fmt_m_html(nw_str)}</span>',
                ]
            )
        if vol_str:
            # Match Real-Train-600 (99.0% bare under MEASUREMENT column header — NEVER force synthetic 'Total Measurement:'!)
            vol_col.append(f'<span class="cargo-hi">{_fmt_m_html(vol_str)}</span>')
            if cft_sub:
                vol_col.append(f'<span class="cargo-lo">{_esc(cft_sub)}</span>')
    if zero_cbm_placeholder and (not vol_str) and (not vol_col):
        vol_col.append(
            f'<span class="cargo-lo">{_esc(rng.choice(["0.000 CBM", "0 CBM", "0.00 CBM", "0.0"]))}</span>'
        )

    # Diverse Page-0 mid-band modes (prevents pixel-locked 6-col table uniformity across docs!)
    footer_keys = (
        "freight_terms",
        "declared_totals",
        "place_of_issue",
        "issue_sob_date",
        "signature_stamp",
    )
    footer_top = min(
        (slots[k].y1 for k in footer_keys if k in slots and slots[k].present), default=0.81
    )
    cb_y1 = ch_y1 + ch_h + 0.002
    cb_y2_raw = max(cb_y1 + 0.16, footer_top - 0.004)
    avail_cargo_h = cb_y2_raw - cb_y1

    frt_mode_override = opts.get("freight_band_mode")
    if frt_mode_override:
        freight_band_mode = str(frt_mode_override)
    elif is_split_footer_topo:
        freight_band_mode = rng.choices(
            ["split_footer_table", "split_footer_clauses", "split_footer_compact"],
            weights=[0.55, 0.25, 0.20],
            k=1,
        )[0]
    elif avail_cargo_h < 0.21:
        freight_band_mode = "two_col_clauses"
    else:
        freight_band_mode = rng.choices(
            ["full_4row", "compact_2row", "two_col_clauses", "clauses_only"],
            weights=[0.46, 0.24, 0.20, 0.10],
            k=1,
        )[0]
    has_mid_freight_tbl = freight_band_mode in (
        "full_4row",
        "compact_2row",
        "split_footer_table",
        "split_footer_compact",
    )
    mid_band_h_map = {
        "full_4row": 0.136,
        "compact_2row": 0.098,
        "two_col_clauses": 0.098,
        "clauses_only": 0.090,
        "split_footer_table": 0.046,
        "split_footer_clauses": 0.046,
        "split_footer_compact": 0.046,
    }
    mid_band_h = mid_band_h_map.get(freight_band_mode, 0.095)
    cb_body_y2 = max(cb_y1 + 0.14, cb_y2_raw - mid_band_h - 0.003)

    use_vrule = (
        (theme.vertical_cargo_rules or cc.has_vertical_rules)
        and cargo_table_mode != "unruled_tight_5col"
        and not theme.tight_gutters
    )
    v_rule_cls = "vrule" if use_vrule else ""
    # Generous horizontal gutter (>=6.5px / >=8.0px borderless!) so PP-OCRv6 NEVER bridges adjacent cargo columns!
    col_hpad = 6.8 if cargo_table_mode == "dedicated_seal_6col" else (8.2 if not use_vrule else 6.5)
    col_specs = (
        (
            (marks_col, w_marks_6),
            (ctr_col, w_ctr_6),
            (pkgs_col, w_pkgs_6),
            (desc_col, w_desc_6),
            (wt_col, w_wt_6),
            (vol_col, w_vol_6),
        )
        if cargo_table_mode == "dedicated_seal_6col"
        else (
            (
                (marks_col, w_marks_3),
                (pkgs_col + desc_col, w_desc_3),
                (wt_col + vol_col, w_wtvol_3),
            )
            if cargo_table_mode == "compact_3col_cargo"
            else (
                (marks_col, w_marks),
                (pkgs_col, w_pkgs),
                (desc_col, w_desc),
                (wt_col, w_wt),
                (vol_col, w_vol),
            )
        )
    )
    # Dynamically auto-fit cargo body font honoring Flow's `cb_box.font_height_norm` & doc profile!
    # Sample target padding & line-height BEFORE the fit loop so rendered HTML NEVER overflows `cb_body_y2`!
    is_mono_cargo = "Mono" in theme.data_font or "Courier" in theme.data_font
    base_cargo_pt = 8.4 if is_mono_cargo else 9.2
    target_cargo_pt, ccol_h_pt = compute_flow_target_pt(
        cb_box,
        page_h_mm=page_h_mm,
        default_max_pt=base_cargo_pt,
        theme_scale=theme.value_font_scale,
        profile=typo_profile,
    )
    target_cargo_pt = round(max(7.2, min(11.0, target_cargo_pt)), 2)
    ccol_h_pt = round(max(5.8, min(8.2, ccol_h_pt)), 2)
    want_ptop = round(rng.uniform(3.0, 9.5), 1)
    want_lh = round(rng.uniform(1.26, 1.44), 2)
    cb_raw_mm = max(20.0, (cb_body_y2 - cb_y1) * page_h_mm)
    alloc_reserve_mm = (
        (len(bottom_alloc_rows) + (1 if bottom_alloc_header else 0)) * 3.8 + 2.5
        if bottom_alloc_rows
        else 0.0
    )
    cargo_body_pt = target_cargo_pt
    eff_col_lh = want_lh
    eff_col_ptop = want_ptop
    max_used_mm = cb_raw_mm
    for step_c in range(30):
        cand_pt = max(5.2, target_cargo_pt - step_c * 0.22)
        cand_lh = want_lh if step_c == 0 else max(1.13, want_lh - min(0.24, step_c * 0.025))
        cand_ptop = want_ptop if step_c == 0 else 2.0
        avail_mm = max(12.0, cb_raw_mm - alloc_reserve_mm - (cand_ptop + 4.0) * 0.2646 - 2.0)
        fits_all = True
        step_max_mm = 0.0
        for ls_c, w_c in col_specs:
            if not ls_c:
                continue
            plain_c = [re.sub(r"<[^>]+>", "", item) for item in ls_c]
            col_w_mm = max(
                10.0, (w_c / 100.0) * cargo_span * page_w_mm - (2.0 * col_hpad) * 0.2646 - 1.5
            )
            # Conservative bold + .cargo-hi width & height allowance so ZERO bottom lines ever clip!
            est_l = _estimate_wrapped_lines(
                plain_c, col_w_mm, cand_pt * 1.16, is_mono=is_mono_cargo
            )
            used_mm = est_l * (cand_pt * 1.10 * 0.3528 * cand_lh)
            step_max_mm = max(step_max_mm, used_mm)
            if used_mm > avail_mm:
                fits_all = False
                break
        if fits_all or cand_pt <= 5.2:
            cargo_body_pt = round(cand_pt, 2)
            eff_col_lh = round(cand_lh, 2)
            eff_col_ptop = round(cand_ptop, 1)
            max_used_mm = step_max_mm
            break

    # When Flow provides generous cargo vertical space, relax line-height & add natural rhythm
    # ONLY with strict >=12mm bottom safety reserve so ZERO bottom deliveryAgent/ctr lines ever clip!
    avail_after_fit = max(14.0, cb_raw_mm - (eff_col_ptop + 4.0) * 0.2646 - 4.0)
    cargo_split_gap_px = 0.0
    if max_used_mm < avail_after_fit * 0.68 and max_used_mm > 1.0:
        base_lh = max(eff_col_lh, 1.10)
        slack_ratio = min(1.24, (avail_after_fit * 0.74) / max_used_mm)
        eff_col_lh = round(min(1.62, base_lh * rng.uniform(1.03, slack_ratio)), 2)
        new_used_mm = max_used_mm * (eff_col_lh / base_lh)
        rem_mm = max(0.0, avail_after_fit - new_used_mm - 12.0)
        if rem_mm >= 4.0 and rng.random() < 0.60:
            cargo_split_gap_px = round(min(22.0, rem_mm * 3.7795 * rng.uniform(0.35, 0.65)), 1)

    right_align_nums = rng.random() < 0.62
    body_cols_html = ""
    n_c_specs = len(col_specs)
    num_col_start = 2 if n_c_specs == 3 else n_c_specs - 2
    for c_idx, (ls, w) in enumerate(col_specs):
        col_align = "right" if (right_align_nums and c_idx >= num_col_start) else "left"
        if cargo_split_gap_px >= 6.0 and len(ls) >= 5 and c_idx < num_col_start:
            split_at = max(2, int(len(ls) * rng.uniform(0.50, 0.72)))
            inner_html = (
                "<br/>".join(ls[:split_at])
                + f'<div style="height:{cargo_split_gap_px:.1f}px;"></div>'
                + "<br/>".join(ls[split_at:])
            )
        else:
            inner_html = "<br/>".join(ls)
        body_cols_html += (
            f'<div class="ccol-b {v_rule_cls}" style="width:{w:.2f}%;'
            f"padding:{eff_col_ptop:.1f}px {col_hpad:.1f}px 3px {col_hpad:.1f}px;"
            f'line-height:{eff_col_lh:.2f};text-align:{col_align};">{inner_html}</div>'
        )
    if bottom_alloc_rows:
        alloc_hdr_p0 = (
            f'<div class="cap-inl" style="margin-bottom:1px;">{_esc(bottom_alloc_header)}</div>'
            if bottom_alloc_header
            else ""
        )
        alloc_top_border = (
            f"border-top:0.6px solid {theme.border_color};"
            if (bottom_alloc_header or rng.random() < 0.45)
            else ""
        )
        alloc_lpad = col_hpad + (0.0 if bottom_alloc_header else rng.choice([0.0, 2.0, 6.0, 12.0]))
        alloc_p0_html = (
            f'<div style="width:100%;padding:2.5px {col_hpad:.1f}px 2.5px {alloc_lpad:.1f}px;{alloc_top_border}'
            f'font-family:{theme.data_font};font-size:{max(5.5, cargo_body_pt - 0.3):.2f}pt;line-height:1.22;">'
            f"{alloc_hdr_p0}{'<br/>'.join(bottom_alloc_rows)}</div>"
        )
        p0_parts.append(
            f'<div class="cargo-body-box" style="left:{cargo_x1 * 100:.2f}%;top:{cb_y1 * 100:.2f}%;'
            f'width:{cargo_span * 100:.2f}%;height:{(cb_body_y2 - cb_y1) * 100:.2f}%;flex-direction:column;">'
            f'<div style="display:flex;flex-direction:row;align-items:stretch;flex:1;min-height:1px;">'
            f"{body_cols_html}</div>{alloc_p0_html}</div>"
        )
    else:
        p0_parts.append(
            f'<div class="cargo-body-box" style="left:{cargo_x1 * 100:.2f}%;top:{cb_y1 * 100:.2f}%;'
            f'width:{cargo_span * 100:.2f}%;height:{(cb_body_y2 - cb_y1) * 100:.2f}%;">'
            f"{body_cols_html}</div>"
        )

    # Page-0 Totals Summary + Full-Width Disclaimer + Optional Freight Mini-Table / 2-Col Clauses
    frt = tgt.get("freight") or {}
    frt_arr = str(frt.get("paymentArrangement") or "").upper().replace("_", " ")
    frt_place = _format_location(frt.get("paymentPlace"), rng=rng)
    eff_freight_cargo_only = bool(
        freight_cargo_only
        and frt_arr in ("PREPAID", "COLLECT")
        and (not frt_place)
        and (not freight_checkbox_mode)
    )
    frt_arr_footer = "" if eff_freight_cargo_only else frt_arr
    tot_strip_y = cb_body_y2 + 0.002

    disc_pool = pb.get("particulars_disclaimers") or [
        "ABOVE PARTICULARS AS DECLARED BY SHIPPER. WEIGHT, MEASURE, MARKS, NUMBERS, QUANTITY, "
        "CONTENTS AND VALUE UNKNOWN TO CARRIER. RECEIVED BY THE CARRIER IN APPARENT GOOD ORDER "
        "AND CONDITION FOR CARRIAGE SUBJECT TO ALL TERMS AND CONDITIONS PRINTED ON THIS "
        "TRANSPORT DOCUMENT, HAGUE-VISBY RULES, AND LOCAL PORT "
        "REGULATIONS."
    ]
    disc_txt_raw = (
        compose_particulars_disclaimer(rng, has_containers=bool(all_ctrs))
        if rng.random() < 0.85
        else str(rng.choice(disc_pool))
    )
    # Never trigger Gate-B duplicate cargo header regex on a mid-page disclaimer sentence;
    # render in authentic sentence case on dense_p0_legal docs so Page 0 reflects real prose!
    if doc_type == "SEA_WAYBILL":
        disc_txt_raw = re.sub(r"\bTHIS BILL OF LADING\b", "THIS WAYBILL", disc_txt_raw, flags=re.I)
    disc_txt = _sanitize_midpage_disclaimer(neutral_seal_text(disc_txt_raw))
    if dense_p0_legal or caption_casing != "upper":
        disc_txt = to_realistic_mixed_case(disc_txt, mode="sentence")
    # ZERO "VOL N/A" / "GROSS N/A" shortcuts & kill 65x BREAKBULK spam (Real 0.3% vs Synth 19.5%!).
    is_explicit_bb_mode = (
        str((tgt.get("serviceMode") or {}).get("loadMode") or "").upper() == "BREAKBULK"
    )
    non_ctr_tot_label = (
        "BREAKBULK CARGO"
        if is_explicit_bb_mode
        else rng.choice(["TOTAL AS DECLARED", "GENERAL CARGO", "CARGO AS DECLARED"])
    )
    tot_line_parts: list[str] = [
        f"{len(all_ctrs)} CONTAINER(S)" if all_ctrs else non_ctr_tot_label,
        _esc(inline_summary or "AS DECLARED"),
    ]
    if gw_str_unit:
        tot_line_parts.append(f"GROSS {_esc(gw_str_unit)}")
    if vol_str_unit:
        tot_line_parts.append(f"MEASUREMENT {_esc(vol_str_unit)}")
    tot_summary_line = " &nbsp;|&nbsp; ".join(tot_line_parts)

    tot_row_spans: list[str] = [
        (
            f"<span><b>{len(all_ctrs)}</b> CONTAINER(S)</span>"
            if all_ctrs
            else f"<span><b>{_esc(non_ctr_tot_label)}</b></span>"
        ),
        f"<span><b>{_esc(inline_summary or 'AS DECLARED')}</b></span>",
    ]
    if gw_str_unit:
        tot_row_spans.append(f"<span>GROSS <b>{_esc(gw_str_unit)}</b></span>")
    if vol_str_unit:
        tot_row_spans.append(f"<span>VOL <b>{_esc(vol_str_unit)}</b></span>")
    tot_row_html = f'<div class="tot-row">{"".join(tot_row_spans)}</div>' if show_totals_bar else ""
    tot_line_html = f'<div class="tot-line">{tot_summary_line}</div>' if show_totals_bar else ""

    mid_band_max_h = max(0.030, footer_top - tot_strip_y - 0.003)
    tot_bar_html = (
        f'<div class="totals-band" {BOXED_MARKER} '
        f'style="left:{cargo_x1 * 100:.2f}%;top:{tot_strip_y * 100:.2f}%;'
        f'width:{cargo_span * 100:.2f}%;height:{mid_band_max_h * 100:.2f}%;overflow:hidden;">'
    )
    frt_item_pool = list(PROCEDURAL_FREIGHT_CHARGE_ITEMS) + list(
        pb.get("freight_charge_items") or []
    )
    if not all_ctrs:
        non_ctr_frt = [
            f
            for f in frt_item_pool
            if str(f.get("basis") or "").upper() != "CNTR"
            and not any(
                kw in str(f.get("description") or "").upper()
                for kw in ("CONTAINER", "CNTR", "FCL", "SEAL", "VGM", "EMPTY EQUIPMENT")
            )
        ]
        if non_ctr_frt:
            frt_item_pool = non_ctr_frt
    if freight_band_mode in ("split_footer_table", "split_footer_clauses", "split_footer_compact"):
        extra_wit_sf = (
            f'<div class="disc-row">{_esc(_pick_coherent_witness_clause(pb, doc_type=doc_type, neg=neg, num_orig=num_orig, rng=rng, bare_waybill=bare_waybill, has_containers=bool(all_ctrs)))}</div>'
            if mid_band_max_h >= 0.068
            else ""
        )
        tot_bar_html += (
            tot_row_html + f'<div class="disc-row">{_esc(disc_txt)}</div>' + extra_wit_sf
        )
    elif freight_band_mode in ("full_4row", "compact_2row"):
        extra_wit_fw = (
            f'<div class="disc-row">{_esc(_pick_coherent_witness_clause(pb, doc_type=doc_type, neg=neg, num_orig=num_orig, rng=rng, bare_waybill=bare_waybill, has_containers=bool(all_ctrs)))}</div>'
            if mid_band_max_h >= 0.115
            else ""
        )
        tot_bar_html += (
            tot_row_html + f'<div class="disc-row">{_esc(disc_txt)}</div>' + extra_wit_fw
        )
        n_frt_rows = 4 if freight_band_mode == "full_4row" else 2
        chosen_frt = rng.sample(list(frt_item_pool), k=min(n_frt_rows, len(frt_item_pool)))
        pp_txt = "PREPAID" if frt_arr_footer == "PREPAID" else ""
        cc_txt = "COLLECT" if frt_arr_footer == "COLLECT" else ""
        frt_rows_html = ""
        for idx_r, f_item in enumerate(chosen_frt):
            desc_f = _esc(f_item.get("description") or "OCEAN FREIGHT")
            basis_f = _esc(f_item.get("basis") or "CNTR")
            rev_f = "" if rng.random() < 0.72 else ("1.00" if idx_r == 0 else "-")
            rt_f = ""
            p_cell = pp_txt if idx_r == 0 else ""
            c_cell = cc_txt if idx_r == 0 else ""
            frt_rows_html += (
                f"<tr><td>{desc_f}</td><td>{rev_f}</td><td>{rt_f}</td>"
                f"<td>{basis_f}</td><td>{p_cell}</td><td>{c_cell}</td></tr>"
            )
        frt_c0 = rng.choices(
            [
                "Freight & Charges",
                "Freight Details",
                "Ocean Freight & Charges",
                "Charge Description",
            ],
            weights=[0.44, 0.24, 0.18, 0.14],
            k=1,
        )[0]
        th_frt = [
            _esc(_apply_caption_style(x, caption_casing))
            for x in (frt_c0, "Revenue Tons", "Rate", "Per", "Prepaid", "Collect")
        ]
        tot_bar_html += (
            '<table class="mini-frt"><thead><tr>'
            + "".join(f"<th>{t}</th>" for t in th_frt)
            + f"</tr></thead><tbody>{frt_rows_html}</tbody></table>"
        )
    elif freight_band_mode == "two_col_clauses":
        extra_clause = _pick_coherent_witness_clause(
            pb,
            doc_type=doc_type,
            neg=neg,
            num_orig=num_orig,
            rng=rng,
            bare_waybill=bare_waybill,
            has_containers=bool(all_ctrs),
        )
        if mid_band_max_h < 0.095 and len(extra_clause) > 210:
            cut_pos = extra_clause.rfind(" ", 0, 210)
            extra_clause = extra_clause[: cut_pos if cut_pos > 140 else 210].rstrip(".,; ") + "."
        repeat_pay_in_mid = (not get_slot("freight_terms").present) or (rng.random() < 0.35)
        pay_line_mid = (
            f"FREIGHT PAYABLE AT {_esc(frt_place)} &nbsp;|&nbsp; FREIGHT {_esc(frt_arr_footer)}"
            if (repeat_pay_in_mid and frt_place and frt_arr_footer)
            else (
                f"FREIGHT {_esc(frt_arr_footer)}"
                if frt_arr_footer
                else (
                    "FREIGHT &amp; CHARGES AS PER CARGO BODY"
                    if eff_freight_cargo_only
                    else "OCEAN FREIGHT PER CONTRACT"
                )
            )
        )
        clause_note_c1 = rng.choice(
            [
                "DECLARED VALUE SUBJECT TO CARRIER CONDITIONS OF CARRIAGE",
                "DETENTION AND DEMURRAGE APPLY AFTER FREE TIME EXPIRY",
                "ALL PORT AND TERMINAL CHARGES FOR MERCHANT ACCOUNT",
                "CARRIER LIABILITY LIMITED PER APPLICABLE MARITIME CONVENTION",
            ]
        )
        tot_bar_html += (
            tot_line_html + f'<div class="two-col-mid">'
            f'<div class="mid-c1">{_esc(disc_txt)}<br/>{_esc(clause_note_c1)}</div>'
            f'<div class="mid-c2">{_esc(extra_clause)}<br/>'
            f"{pay_line_mid}</div></div>"
        )
    else:
        extra_clause = _pick_coherent_witness_clause(
            pb,
            doc_type=doc_type,
            neg=neg,
            num_orig=num_orig,
            rng=rng,
            bare_waybill=bare_waybill,
            has_containers=bool(all_ctrs),
        )
        repeat_pay_in_mid = (not get_slot("freight_terms").present) or (rng.random() < 0.35)
        pay_at_bit = f" | PAYABLE AT {_esc(frt_place)}" if (repeat_pay_in_mid and frt_place) else ""
        frt_sum_bit = (
            f"BASIC OCEAN FREIGHT ({_esc(frt_arr_footer)})"
            if frt_arr_footer
            else (
                "FREIGHT &amp; CHARGES DETAILS"
                if eff_freight_cargo_only
                else "BASIC OCEAN FREIGHT PER CONTRACT"
            )
        )
        tot_bar_html += (
            tot_line_html + f'<div class="disc-row">{_esc(disc_txt)}</div>'
            f'<div class="disc-row">{_esc(extra_clause)}</div>'
            f'<div class="disc-row">FREIGHT SUMMARY - {frt_sum_bit}{pay_at_bit}.</div>'
        )
    tot_bar_html += "</div>"
    p0_parts.append(tot_bar_html)

    # Footer cells: diversify dedicated caption-only `Freight Payable at` / `FREIGHT TO BE PAID AT` (<CITY>)
    # vs inline `FREIGHT PAYABLE AT <CITY>` / `FREIGHT TO BE PAID AT <CITY>`!
    # v30: When paymentPlace is None and freight_payable_keyword_distractor is active ("ORIGIN"|"DESTINATION"),
    # explicitly render "FREIGHT PAYABLE AT: DESTINATION"/"ORIGIN" as a negative teaching surface!
    use_bare_frt_place = bool(frt_place and rng.random() < 0.62)
    frt_lines: list[str] = []
    if use_bare_frt_place:
        frt_lines.append(frt_place)
        if frt_arr_footer:
            frt_lines.append(f"FREIGHT {frt_arr_footer}")
    else:
        if frt_arr_footer:
            frt_lines.append(f"FREIGHT {frt_arr_footer}")
        if frt_place:
            pay_inline_lbl = rng.choice(
                ["FREIGHT PAYABLE AT", "FREIGHT TO BE PAID AT", "OCEAN FREIGHT PAYABLE AT"]
            )
            frt_lines.append(f"{pay_inline_lbl} {frt_place}")
        elif freight_payable_keyword_distractor:
            pay_kw_lbl = rng.choice(
                ["FREIGHT PAYABLE AT:", "FREIGHT TO BE PAID AT:", "PAYABLE AT:"]
            )
            frt_lines.append(f"{pay_kw_lbl} {freight_payable_keyword_distractor}")

    if sm_str and sm_placement == "footer":
        frt_lines.append(f"{rng.choice(['MOVEMENT: ', 'SERVICE TYPE: ', ''])}{sm_str}")
    ft_box = get_slot("freight_terms")
    dt_box = get_slot("declared_totals")
    pi_box = get_slot("place_of_issue")
    id_box = get_slot("issue_sob_date")
    sg_box = get_slot("signature_stamp")

    coherent_witness_main = _build_p0_dense_legal_paragraph(
        pb,
        doc_type=doc_type,
        neg=neg,
        num_orig=num_orig,
        rng=rng,
        has_containers=bool(all_ctrs),
        n_extra_clauses=1,
        bare_waybill=bare_waybill,
    )

    # Couple freight_terms & declared_totals captions strictly to paymentPlace & doc_type!
    raw_ft_caps = [
        str(x).strip()
        for x in (((pb.get("box_captions") or {}).get("freight_terms")) or [])
        if str(x).strip()
    ]
    if frt_place and use_bare_frt_place:
        ft_pay_caps = [
            "FREIGHT PAYABLE AT",
            "FREIGHT TO BE PAID AT",
            "FREIGHT TO BE PAID AT",
            "Ocean freight payable at",
            "FREIGHT & CHARGES PAYABLE AT",
            "PLACE OF FREIGHT PAYMENT",
        ]
        ft_cap_val = _apply_caption_style(rng.choice(ft_pay_caps), caption_casing)
    elif frt_place:
        ft_cap_val = _apply_caption_style(
            rng.choice(
                raw_ft_caps or ["FREIGHT & CHARGES", "FREIGHT PAYABLE AT", "FREIGHT TO BE PAID AT"]
            ),
            caption_casing,
        )
    elif empty_payable_at_caption:
        # Match Real-Train-600 & Val-60: print "FREIGHT PAYABLE AT" / "FREIGHT TO BE PAID AT" caption
        # with NO city value (teaches empty caption != copy placeOfIssue!).
        ft_cap_val = _apply_caption_style(
            rng.choice(
                [
                    "FREIGHT PAYABLE AT",
                    "FREIGHT TO BE PAID AT",
                    "FREIGHT & CHARGES PAYABLE AT",
                    "Freight payable at",
                ]
            ),
            caption_casing,
        )
    else:
        ft_no_pay = [
            c
            for c in raw_ft_caps
            if "PAYABLE AT" not in c.upper()
            and "FREIGHT TERMS" not in c.upper()
            and "PREPAID" not in c.upper()
        ]
        ft_cap_val = _apply_caption_style(
            rng.choice(ft_no_pay or ["FREIGHT & CHARGES", "FREIGHT DETAILS", "FREIGHT AMOUNT"]),
            caption_casing,
        )

    raw_dt_caps = [
        str(x).strip()
        for x in (((pb.get("box_captions") or {}).get("declared_totals")) or [])
        if str(x).strip()
    ]
    if doc_type == "SEA_WAYBILL":
        dt_sw = [
            c
            for c in raw_dt_caps
            if "BILL" not in c.upper() and (num_orig is not None or "ORIGINAL" not in c.upper())
        ]
        dt_cap_val = _apply_caption_style(
            rng.choice(dt_sw or ["TOTAL NO. OF CONTAINERS / PACKAGES", "DECLARED TOTALS"]),
            caption_casing,
        )
    else:
        dt_cap_val = _apply_caption_style(
            rng.choice(raw_dt_caps or ["DECLARED TOTALS / NO. OF ORIGINALS"]), caption_casing
        )

    emitted_freight_checkbox = False
    if ft_box.present:
        if not frt_arr and not frt_place:
            # When target.freight is intentionally absent (~7.5% of docs matching REAL-149's 6.7%),
            # emit authentic real-B/L null-arrangement lines (NEVER PREPAID/COLLECT!).
            null_frt_style = rng.choice(["charter", "advance", "tariff"])
            if null_frt_style == "charter":
                nf_cap = _apply_caption_style("Freight & Charges", caption_casing)
                nf_lines = [
                    rng.choice(["FREIGHT AS PER CHARTER PARTY", "FREIGHT PAYABLE AS PER CHARTER"]),
                    "ALL TERMS AND EXCEPTIONS AS PER CHARTER PARTY.",
                ]
            elif null_frt_style == "advance":
                nf_cap = _apply_caption_style("Freight Payable As Per", caption_casing)
                nf_lines = [
                    "FREIGHT ADVANCE",
                    "RECEIVED ON ACCOUNT OF FREIGHT AS PER AGREEMENT.",
                ]
            else:
                nf_cap = "FREIGHT & DEMURRAGE TERMS"
                nf_lines = [
                    "ALL CARRIAGE SUBJECT TO CARRIER STANDARD CONDITIONS & LOCAL PORT CHARGES.",
                    "CONTAINER DEMURRAGE & DETENTION APPLY AFTER FREE TIME EXPIRY.",
                ]
            p0_parts.append(
                fit_cell(
                    "freight_terms",
                    ft_box,
                    nf_cap,
                    [_esc(x) for x in nf_lines],
                    nf_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=6.8,
                    extra_cls="micro-legal",
                    rng=rng,
                )
            )
        elif eff_freight_cargo_only:
            # Freight printed exclusively in cargo body; keep footer Freight & Charges table headers with blank cells!
            frt_cls = f"zone {'ruled' if theme.ruled_cells else 'open'}"
            th_bl = [
                _esc(_apply_caption_style(x, caption_casing))
                for x in ("Freight & Charges", "Prepaid", "Collect")
            ]
            p0_parts.append(
                f'<div class="{frt_cls}" style="left:{ft_box.x1 * 100:.3f}%;top:{ft_box.y1 * 100:.3f}%;'
                f'width:{ft_box.width * 100:.3f}%;height:{ft_box.height * 100:.3f}%;padding:2px 3.5px;">'
                f'<div class="cap" style="font-size:4.6pt;">{_esc(ft_cap_val)}</div>'
                f'<table class="mini-frt" style="font-size:5.8pt;margin-top:2px;"><thead><tr>'
                + "".join(f"<th>{t}</th>" for t in th_bl)
                + "</tr></thead><tbody><tr><td>OCEAN FREIGHT</td><td></td><td></td></tr>"
                "<tr><td>LOCAL CHARGES</td><td></td><td></td></tr></tbody></table></div>"
            )
        elif freight_checkbox_mode and frt_arr in ("PREPAID", "COLLECT") and not frt_place:
            # Authentic real-B/L column-checkbox freight indicator (`PREPAID | COLLECT` with `X` mark!)
            emitted_freight_checkbox = True
            frt_cls = f"zone {'ruled' if theme.ruled_cells else 'open'}"
            pp_x = "<b>X</b>" if frt_arr == "PREPAID" else ""
            cc_x = "<b>X</b>" if frt_arr == "COLLECT" else ""
            th_cb = [
                _esc(_apply_caption_style(x, caption_casing))
                for x in ("Freight & Charges", "Rate", "Prepaid", "Collect")
            ]
            p0_parts.append(
                f'<div class="{frt_cls}" style="left:{ft_box.x1 * 100:.3f}%;top:{ft_box.y1 * 100:.3f}%;'
                f'width:{ft_box.width * 100:.3f}%;height:{ft_box.height * 100:.3f}%;padding:2px 3.5px;">'
                f'<div class="cap" style="font-size:4.6pt;">{_esc(ft_cap_val)}</div>'
                f'<table class="mini-frt" style="font-size:6.2pt;margin-top:2px;"><thead><tr>'
                + "".join(f"<th>{t}</th>" for t in th_cb)
                + f"</tr></thead><tbody>"
                f"<tr><td>OCEAN FREIGHT</td><td></td><td style='text-align:center;'>{pp_x}</td><td style='text-align:center;'>{cc_x}</td></tr>"
                f"<tr><td>LOCAL CHARGES</td><td></td><td></td><td></td></tr>"
                f"</tbody></table></div>"
            )
        elif (
            is_split_footer_topo
            and ft_box.height >= 0.095
            and freight_band_mode in ("split_footer_table", "split_footer_compact")
        ):
            # Authentic 2-column split-footer compact Freight & Charges mini-table:
            # Place `pay_note` ABOVE the mini-table and cap to 2 rows so paymentPlace NEVER clips!
            n_sp_rows = (
                3 if (freight_band_mode == "split_footer_table" and ft_box.height >= 0.145) else 2
            )
            chosen_sp = rng.sample(list(frt_item_pool), k=min(n_sp_rows, len(frt_item_pool)))
            pp_v = (
                "Prepaid"
                if (frt_arr == "PREPAID" and caption_casing != "upper")
                else ("PREPAID" if frt_arr == "PREPAID" else "")
            )
            cc_v = (
                "Collect"
                if (frt_arr == "COLLECT" and caption_casing != "upper")
                else ("COLLECT" if frt_arr == "COLLECT" else "")
            )
            sp_rows_html = ""
            for idx_s, f_item in enumerate(chosen_sp):
                raw_desc_f = _word_trunc(str(f_item.get("description") or "OCEAN FREIGHT"), 26)
                d_s = _esc(
                    to_realistic_mixed_case(raw_desc_f, mode="title")
                    if caption_casing != "upper"
                    else raw_desc_f
                )
                b_s = _esc(f_item.get("basis") or "CNTR")
                sp_rows_html += (
                    f"<tr><td>{d_s}</td><td>{b_s}</td>"
                    f"<td>{pp_v if idx_s == 0 else ''}</td>"
                    f"<td>{cc_v if idx_s == 0 else ''}</td></tr>"
                )
            frt_cls = f"zone {'ruled' if theme.ruled_cells else 'open'}"
            ft_cap = ft_cap_val
            pay_bits = []
            if use_bare_frt_place and frt_place:
                pay_bits.append(f"<b>{_esc(frt_place)}</b>")
                if frt_arr:
                    pay_bits.append(f"FREIGHT {_esc(frt_arr)}")
            else:
                if frt_arr:
                    pay_bits.append(f"<b>FREIGHT {_esc(frt_arr)}</b>")
                if frt_place:
                    pay_bits.append(f"FREIGHT PAYABLE AT <b>{_esc(frt_place)}</b>")
                elif freight_payable_keyword_distractor:
                    pay_bits.append(
                        f"FREIGHT PAYABLE AT: <b>{_esc(freight_payable_keyword_distractor)}</b>"
                    )
            pay_note = " &nbsp;|&nbsp; ".join(pay_bits) or "FREIGHT PER CONTRACT"
            th_sp = [
                _esc(_apply_caption_style(x, caption_casing))
                for x in ("Freight & Charges", "Per", "Prepaid", "Collect")
            ]
            p0_parts.append(
                f'<div class="{frt_cls}" style="left:{ft_box.x1 * 100:.3f}%;top:{ft_box.y1 * 100:.3f}%;'
                f'width:{ft_box.width * 100:.3f}%;height:{ft_box.height * 100:.3f}%;padding:2px 3.5px;">'
                f'<div class="cap" style="font-size:4.6pt;">{_esc(ft_cap)}</div>'
                f'<div style="font-size:7.6pt;margin:1.5px 0 2px 0;color:#111;">{pay_note}</div>'
                f'<table class="mini-frt" style="font-size:5.5pt;margin-top:1px;"><thead><tr>'
                + "".join(f"<th>{t}</th>" for t in th_sp)
                + f"</tr></thead><tbody>{sp_rows_html}</tbody></table></div>"
            )
        else:
            p0_parts.append(
                fit_cell(
                    "freight_terms",
                    ft_box,
                    ft_cap_val,
                    [
                        f"<b>{_esc(x)}</b>" if (idx_f == 0 and use_bare_frt_place) else _esc(x)
                        for idx_f, x in enumerate(frt_lines)
                    ],
                    frt_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=8.4,
                    rng=rng,
                )
            )
    # Varied authentic REAL-749 originals caption across all 4 engines (<=2% "NO. OF ORIGINAL B(S)/L")
    if doc_type == "SEA_WAYBILL":
        orig_cap_choices = (
            [
                "NUMBER OF ORIGINAL WAYBILLS",
                "NO. OF ORIGINAL WAYBILLS",
                "NO. OF ORIGINALS",
                "ORIGINALS ISSUED",
            ]
            if bare_waybill
            else [
                "NUMBER OF ORIGINAL WAYBILLS",
                "NO. OF ORIGINAL WAYBILLS",
                "NUMBER OF ORIGINAL SEA WAYBILL(S)",
                "NO. OF ORIGINALS",
                "ORIGINALS ISSUED",
            ]
        )
        originals_cap_v = _apply_caption_style(rng.choice(orig_cap_choices), caption_casing)
    else:
        originals_cap_v = _apply_caption_style(
            rng.choices(
                [
                    "NUMBER OF ORIGINAL BILLS OF LADING",
                    "NO. OF ORIGINAL B/L",
                    "NO. OF ORIGINALS",
                    "NUMBER OF ORIGINALS",
                    "NO. OF BILLS OF LADING",
                    "NUMBER OF ORIGINAL B/LS",
                    "ORIGINALS ISSUED",
                    "NO. OF ORIGINAL B(S)/L",
                ],
                weights=[0.30, 0.24, 0.16, 0.10, 0.08, 0.06, 0.04, 0.02],
                k=1,
            )[0],
            caption_casing,
        )

    if dt_box.present:
        if da_footer_mode:
            del_agent_printed = True
            da_ftr_cap = _apply_caption_style(
                rng.choice(_DA_HEADINGS_POOL),
                caption_casing,
            )
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    dt_box,
                    da_ftr_cap,
                    _style_party_html(del_agent_lines, parties.get("deliveryAgent")),
                    del_agent_lines,
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=8.0,
                    rng=rng,
                )
            )
        else:
            if orig_str and rng.random() < 0.68:
                p0_parts.append(
                    fit_cell(
                        "declared_totals",
                        dt_box,
                        originals_cap_v,
                        [f"<b>{_esc(orig_str)}</b>"],
                        [orig_str],
                        theme,
                        page_w_mm=page_w_mm,
                        page_h_mm=page_h_mm,
                        max_pt=9.6,
                        rng=rng,
                    )
                )
            else:
                if orig_str:
                    orig_lbl_v = rng.choice(
                        [
                            f"NO. OF ORIGINAL WAYBILLS: {orig_str}",
                            f"NO. OF ORIGINALS: {orig_str}",
                            f"ORIGINALS ISSUED {orig_str}",
                        ]
                        if doc_type == "SEA_WAYBILL"
                        else [
                            f"NO. OF ORIGINAL B/LS: {orig_str}",
                            f"NUMBER OF ORIGINALS: {orig_str}",
                            f"NO. OF ORIGINALS: {orig_str}",
                            f"ORIGINALS ISSUED {orig_str}",
                        ]
                    )
                else:
                    orig_lbl_v = (
                        (
                            "WAYBILL - EXPRESS RELEASE"
                            if bare_waybill
                            else "SEA WAYBILL - EXPRESS RELEASE"
                        )
                        if doc_type == "SEA_WAYBILL"
                        else "CARRIER TERMS APPLY"
                    )
                if all_ctrs:
                    n_c_w = _NUM_WORDS.get(len(all_ctrs), str(len(all_ctrs)))
                    ctr_rec_line = rng.choice(
                        [
                            f"SAY {n_c_w} ({len(all_ctrs)}) CONTAINER(S) ONLY",
                            f"TOTAL CONTAINERS: {len(all_ctrs)} UNIT(S)",
                            f"TOTAL: {len(all_ctrs)} CONTAINER(S) - SHIPPER'S LOAD & COUNT",
                        ]
                    )
                else:
                    pkg_sum_txt = inline_summary or "CARGO AS DECLARED"
                    ctr_rec_line = (
                        "BREAKBULK CARGO AS DECLARED"
                        if is_explicit_bb_mode
                        else rng.choice(
                            [
                                f"TOTAL: {pkg_sum_txt}",
                                f"SAY {pkg_sum_txt} ONLY",
                                "PARTICULARS AS DECLARED",
                            ]
                        )
                    )
                tot_l = [ctr_rec_line, orig_lbl_v]
                p0_parts.append(
                    fit_cell(
                        "declared_totals",
                        dt_box,
                        dt_cap_val,
                        [_esc(x) for x in tot_l],
                        tot_l,
                        theme,
                        page_w_mm=page_w_mm,
                        page_h_mm=page_h_mm,
                        max_pt=8.4,
                        rng=rng,
                    )
                )

    # On split-footer topologies, populate the dedicated Carrier Receipt & Witness Clause box
    # directly above Place/Date of Issue ONLY if strictly clear of all footer slots!
    footer_all_boxes = [get_slot(k) for k in footer_keys]
    if (
        is_split_footer_topo
        and pi_box.present
        and id_box.present
        and pi_box.y1 - footer_top >= 0.045
    ):
        wit_x1 = min(pi_box.x1, id_box.x1)
        wit_x2 = max(pi_box.x2, id_box.x2)
        wit_rect = (wit_x1, footer_top, wit_x2, pi_box.y1 - 0.004)
        if not _rect_overlaps_any(wit_rect, footer_all_boxes):
            wit_box = _make_zone_box(wit_x1, footer_top, wit_x2, pi_box.y1 - 0.004, font_h=0.007)
            wit_cap_txt = _apply_caption_style(rng.choice(_WITNESS_BOX_CAPTIONS), caption_casing)
            p0_parts.append(
                fit_cell(
                    "delivery_agent",
                    wit_box,
                    wit_cap_txt,
                    [_esc(coherent_witness_main)],
                    [coherent_witness_main],
                    theme,
                    page_w_mm=page_w_mm,
                    page_h_mm=page_h_mm,
                    max_pt=5.4,
                    extra_cls="micro-legal",
                    rng=rng,
                )
            )

    dt_has_originals = dt_box.present and not da_footer_mode
    use_combined_pdi = bool(combined_place_date_issue and poi_str and iss_date and pi_box.present)
    if pi_box.present:
        if use_combined_pdi:
            pdi_style = rng.choices(
                ["space_pair", "comma_pair", "two_line"], weights=[0.46, 0.34, 0.20], k=1
            )[0]
            if pdi_style == "space_pair":
                pdi_line = f"{poi_str} {iss_date}"
                pi_h = [f"<b>{_esc(poi_str)} {_nw(iss_date)}</b>"]
                pi_p = [pdi_line]
            elif pdi_style == "comma_pair":
                pdi_line = f"{poi_str}, {iss_date}"
                pi_h = [f"<b>{_esc(poi_str)}, {_nw(iss_date)}</b>"]
                pi_p = [pdi_line]
            else:
                pi_h = [f"<b>{_esc(poi_str)}</b>", f"<b>{_nw(iss_date)}</b>"]
                pi_p = [poi_str, iss_date]
            pi_cap = _apply_caption_style(
                rng.choice(
                    ["PLACE AND DATE OF ISSUE", "Place and date of issue", "Place & Date of Issue"]
                ),
                caption_casing,
            )
        else:
            pi_h, pi_p = ([f"<b>{_esc(poi_str)}</b>"], [poi_str]) if poi_str else ([], [])
            if iss_date and not id_box.present:
                pi_h.append(f"<b>{_nw(iss_date)}</b>")
                pi_p.append(iss_date)
                pi_cap = cap_for("place_of_issue", "PLACE AND DATE OF ISSUE")
            else:
                pi_cap = _apply_caption_style(
                    rng.choice(["PLACE OF ISSUE", "ISSUED AT", "PLACE OF B/L ISSUE"]),
                    caption_casing,
                )
        if orig_str and not dt_has_originals:
            pi_h.append(_esc(f"NO. OF ORIGINALS {orig_str}"))
            pi_p.append(f"NO. OF ORIGINALS {orig_str}")
        p0_parts.append(
            fit_cell(
                "place_of_issue",
                pi_box,
                pi_cap,
                pi_h,
                pi_p,
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=9.6,
                rng=rng,
            )
        )
    if id_box.present:
        d_h, d_p = [], []
        if iss_date and not use_combined_pdi:
            d_h.append(f"<b>{_nw(iss_date)}</b>")
            d_p.append(iss_date)
        if sob_date and not sob_only_in_cargo:
            sob_cap = _apply_caption_style(
                rng.choice(
                    [
                        "Shipped on Board Date (Local Time)",
                        "Date Laden on Board",
                        "Shipped on Board",
                        "On Board Date",
                        "Laden on Board the Vessel",
                        "Laden on Board",
                    ]
                ),
                caption_casing,
            )
            d_h.append(f'<span class="cap-inl" style="font-size:4.7pt;">{_esc(sob_cap)}</span>')
            d_p.append(sob_cap)
            d_h.append(f"<b>{_nw(sob_date)}</b>")
            d_p.append(sob_date)
        if orig_str and not dt_has_originals and not pi_box.present:
            d_h.append(_esc(f"ORIGINALS {orig_str}"))
            d_p.append(f"ORIGINALS {orig_str}")
        # Keep narrow date box captions strictly accurate: NEVER label issueDate as "Date Laden on Board"!
        if use_combined_pdi or (not iss_date and sob_date):
            id_cap = _apply_caption_style(
                rng.choice(
                    [
                        "Shipped on Board Date (Local Time)",
                        "Date Laden on Board",
                        "Shipped on Board Date",
                    ]
                ),
                caption_casing,
            )
        elif id_box.width < 0.24:
            id_cap = _apply_caption_style(
                rng.choice(
                    [
                        "Date of Issue",
                        "Date of Issue of B/L",
                        "Issued On",
                        "Dated",
                        "Date of Issue of Waybill"
                        if doc_type == "SEA_WAYBILL"
                        else "Date of B/L Issue",
                    ]
                ),
                caption_casing,
            )
        else:
            id_cap = cap_for("issue_sob_date", "DATE OF ISSUE", box=id_box)
        p0_parts.append(
            fit_cell(
                "issue_sob_date",
                id_box,
                id_cap,
                d_h,
                d_p,
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=10.0,
                rng=rng,
            )
        )
    emitted_footer_carrier_contact = False
    emitted_footer_corp = False
    bundle_sig_h: list[str] = []
    bundle_sig_p: list[str] = []
    sg_cap_override: str | None = None
    if sg_box.present:
        if carrier_name:
            # Never emit artificial `(LINER)` suffix; only echo SCAC in signature if not yet printed upper (~15% extra echo)
            scac_sig = (
                f" (SCAC: {carrier_code})"
                if (carrier_code and (not carrier_code_printed_upper or rng.random() < 0.15))
                else ""
            )
            sig_witness = (
                coherent_witness_main
                if sg_box.height >= 0.085
                else "Received in apparent good order and condition subject to carrier terms."
            )
            c_base = " ".join(carrier_name.split()[:2]).strip(",. ") or carrier_name
            _pol_obj = (tgt.get("route") or {}).get("portOfLoading") or {}
            pol_c_name = str(_pol_obj.get("country") or _pol_obj.get("name") or "MARITIME").title()
            indep_agency_prefixes = (
                "SEABRIDGE",
                "EASTERN PORT",
                "GOODRICH",
                "CORTEN",
                "UNITED HARBOUR",
                "NORTHGATE",
                "CENTRAL",
                "ORIENTAL",
                "BLUEWAVE",
                "MARINER",
                "PORTLAND",
                "GULFSTREAM",
                "CONTINENTAL",
                "TRANSWORLD",
                "MEDPORT",
                "ATLANTIC",
            )
            indep_agency_suffixes = (
                "MARITIME AGENCIES PVT. LTD.",
                "SHIPPING AGENCY CO., LTD.",
                "MARINE SERVICES S.P.A.",
                "SHIPPING LIMITED",
                "OCEAN SHIPPING AGENCY",
                "MARITIME PTE LTD",
                "PORT SERVICES L.L.C.",
                "SHIPPING AGENCIES S.A.E.",
            )
            indep_agent = f"{rng.choice(indep_agency_prefixes)} {rng.choice(indep_agency_suffixes)}"
            if rng.random() < 0.45:
                indep_agent = to_realistic_mixed_case(indep_agent, mode="title")
            subsidiary_agent = rng.choice(
                [
                    f"{c_base} {pol_c_name} Pvt. Ltd.",
                    f"{c_base} ({pol_c_name}) Co., Ltd.",
                    f"{c_base} Line {pol_c_name} Pvt Ltd",
                    f"{c_base} {pol_c_name} B.V.",
                    f"{c_base} S.A.L.",
                    f"{c_base} Branch {pol_c_name}",
                ]
            )
            local_agent = indep_agent if rng.random() < 0.50 else subsidiary_agent
            if carrier_placement_style == "header_only":
                # Only bold an independent local signing agent (~30%) when FULL carrier_name is verbatim in header!
                if (not short_brand_in_hdr) and rng.random() < 0.30:
                    ag_sub = (
                        rng.choice(
                            [
                                "AS AGENT(S) FOR THE CARRIER",
                                "As Agent for and on behalf of the Carrier",
                                "AS AGENT ONLY - AUTHORIZED SIGNATURE",
                            ]
                        )
                        + scac_sig
                    )
                    if is_split_footer_topo:
                        sig_h = [f"<b>{_esc(indep_agent)}</b>", _esc(ag_sub)]
                        sig_p = [indep_agent, ag_sub]
                    else:
                        sig_h = [_esc(sig_witness), f"<b>{_esc(indep_agent)}</b>", _esc(ag_sub)]
                        sig_p = [sig_witness, indep_agent, ag_sub]
                else:
                    exec_line = rng.choice(
                        [
                            "AUTHORIZED SIGNATURE & COMPANY STAMP",
                            "SIGNED AT PLACE OF ISSUE - MASTER / AUTHORIZED SIGNATORY",
                            "EXECUTED BY AUTHORIZED REPRESENTATIVE",
                            "ISSUED BY MASTER OR DULY AUTHORIZED SIGNATORY",
                            "STAMP & SIGNATURE OF ISSUING OFFICE",
                        ]
                    )
                    if scac_sig:
                        exec_line = f"{exec_line}{scac_sig}"
                    if is_split_footer_topo:
                        sig_h = [_esc(exec_line)]
                        sig_p = [exec_line]
                    else:
                        sig_h = [_esc(sig_witness), _esc(exec_line)]
                        sig_p = [sig_witness, exec_line]
            else:
                must_print_full_carrier = short_brand_in_hdr or hide_carrier_in_hdr
                use_distinct_agent = (
                    (carrier_placement_style == "brand_logo_plus_sig_legal" and rng.random() < 0.80)
                    or (carrier_placement_style == "signature_only" and rng.random() < 0.72)
                    or (carrier_placement_style == "header_and_sig" and rng.random() < 0.68)
                )
                if use_distinct_agent:
                    # Exact real Maersk/CMA CGM signature patterns:
                    # 45% CAPTION carries principal carrier (`Signed for the Carrier <Carrier>`) while body carries
                    #     `BY <LocalAgent> / as agents for the carrier <Carrier>` OR `<LocalAgent> / As Agent(s)` OR bare `As Agent(s)`!
                    # 25% Inline Carrier FIRST (`Signed for the Carrier <Carrier>`) / `<LocalAgent> As Agent(s)`
                    # 30% Local Agent FIRST / `AS AGENT FOR THE CARRIER: <Carrier>` (ALWAYS includes carrierName when needed!)
                    sig_roll = rng.random()
                    if sig_roll < 0.56:
                        sg_cap_override = rng.choice(
                            [
                                f"Signed for the Carrier {carrier_name}",
                                f"SIGNED FOR THE CARRIER {carrier_name}",
                            ]
                        )
                        sub_pat = rng.choices(
                            ["cma_by", "maersk_ag", "maersk_bare"], weights=[0.35, 0.50, 0.15], k=1
                        )[0]
                        if sub_pat == "cma_by":
                            l1 = f"BY {local_agent}"
                            l2 = f"as agents for the carrier {carrier_name}{scac_sig}"
                            sig_h = [f"<b>{_esc(l1)}</b>", _esc(l2)]
                            sig_p = [l1, l2]
                        elif sub_pat == "maersk_ag":
                            # Authentic Maersk vertical gap between top caption (`Signed for the Carrier <X>`)
                            # and centered bottom agent signature (`<LocalAgent>` / `As Agent(s)`).
                            l2 = f"As Agent(s){scac_sig}"
                            sig_h = [
                                f'<div style="margin-top:10px;"><b>{_esc(local_agent)}</b></div>',
                                _esc(l2),
                            ]
                            sig_p = [local_agent, l2]
                        else:
                            l1 = f"As Agent(s){scac_sig}"
                            sig_h = [_esc(l1)]
                            sig_p = [l1]
                        if not is_split_footer_topo:
                            sig_h.insert(0, _esc(sig_witness))
                            sig_p.insert(0, sig_witness)
                    elif sig_roll < 0.78 and (must_print_full_carrier or rng.random() < 0.90):
                        line1_c = (
                            rng.choice(
                                [
                                    f"Signed for the Carrier {carrier_name}",
                                    f"SIGNED FOR THE CARRIER {carrier_name}",
                                    f"FOR {carrier_name}",
                                ]
                            )
                            + scac_sig
                        )
                        line2_a = f"{local_agent} As Agent(s)"
                        if is_split_footer_topo:
                            sig_h = [f"<b>{_esc(line1_c)}</b>", _esc(line2_a)]
                            sig_p = [line1_c, line2_a]
                        else:
                            sig_h = [_esc(sig_witness), f"<b>{_esc(line1_c)}</b>", _esc(line2_a)]
                            sig_p = [sig_witness, line1_c, line2_a]
                    else:
                        if must_print_full_carrier or rng.random() < 0.88:
                            sig_line_2 = (
                                rng.choice(
                                    [
                                        f"AS AGENT FOR THE CARRIER: {carrier_name}",
                                        f"SIGNED FOR THE CARRIER {carrier_name} AS AGENT",
                                        f"AS AGENT FOR AND ON BEHALF OF {carrier_name}",
                                        f"ON BEHALF OF {carrier_name} AS AGENT",
                                    ]
                                )
                                + scac_sig
                            )
                        else:
                            sig_line_2 = (
                                rng.choice(
                                    [
                                        "AS AGENT FOR AND ON BEHALF OF THE CARRIER",
                                        "AS AGENT ONLY - AUTHORIZED SIGNATURE",
                                        "SIGNED AS AGENT ON BEHALF OF CARRIER",
                                    ]
                                )
                                + scac_sig
                            )
                        if is_split_footer_topo:
                            sig_h = [f"<b>{_esc(local_agent)}</b>", _esc(sig_line_2)]
                            sig_p = [local_agent, sig_line_2]
                        else:
                            sig_h = [
                                _esc(sig_witness),
                                f"<b>{_esc(local_agent)}</b>",
                                _esc(sig_line_2),
                            ]
                            sig_p = [sig_witness, local_agent, sig_line_2]
                else:
                    direct_hdr = rng.choice(
                        [
                            carrier_name,
                            f"SIGNED FOR {carrier_name}",
                            f"FOR {carrier_name}",
                        ]
                    )
                    direct_sub = (
                        rng.choice(
                            [
                                "AS CARRIER - AUTHORIZED SIGNATURE",
                                "FOR THE CARRIER - AUTHORIZED SIGNATORY",
                                "AUTHORIZED SIGNATURE & STAMP",
                                "SIGNED ON BEHALF OF THE CARRIER",
                            ]
                        )
                        + scac_sig
                    )
                    if is_split_footer_topo:
                        sig_h = [f"<b>{_esc(direct_hdr)}</b>", _esc(direct_sub)]
                        sig_p = [direct_hdr, direct_sub]
                    else:
                        sig_h = [_esc(sig_witness), f"<b>{_esc(direct_hdr)}</b>", _esc(direct_sub)]
                        sig_p = [sig_witness, direct_hdr, direct_sub]
        else:
            sig_witness = (
                coherent_witness_main
                if sg_box.height >= 0.085
                else "Received in apparent good order and condition subject to carrier terms."
            )
            sig_h = [
                _esc(sig_witness),
                "AUTHORIZED SIGNATURE &amp; STAMP",
            ]
            sig_p = [
                sig_witness,
                "AUTHORIZED SIGNATURE & STAMP",
            ]
        # Snapshot clean carrier/agent signature lines BEFORE appending flow_boxed_liner fallback
        # footer fields & witness prose (Engines 2/3/4 render Freight/Originals/Issue/Witness in
        # their own dedicated right-footer cells and must never duplicate them!).
        bundle_sig_h = [h for h, p in zip(sig_h, sig_p, strict=True) if p != sig_witness]
        bundle_sig_p = [p for p in sig_p if p != sig_witness]

        if not ft_box.present and frt_lines:
            sig_h.insert(0, _esc(" | ".join(frt_lines)))
            sig_p.insert(0, " | ".join(frt_lines))
        if (
            not id_box.present
            and iss_date
            and sob_date
            and (not sob_only_in_cargo)
            and sg_box.height < 0.085
            and (pi_box.present or not poi_str)
        ):
            sig_h.append(f"DATED {_nw(iss_date)} &nbsp;|&nbsp; SHIPPED ON BOARD {_nw(sob_date)}")
            sig_p.append(f"DATED {iss_date} | SHIPPED ON BOARD {sob_date}")
        else:
            if not pi_box.present and poi_str and (not id_box.present and iss_date):
                sig_h.append(_esc(f"PLACE AND DATE OF ISSUE: {poi_str}, {iss_date}"))
                sig_p.append(f"PLACE AND DATE OF ISSUE: {poi_str}, {iss_date}")
            else:
                if not pi_box.present and poi_str:
                    sig_h.append(_esc(f"ISSUED AT {poi_str}"))
                    sig_p.append(f"ISSUED AT {poi_str}")
                if not id_box.present and iss_date:
                    sig_h.append(f"DATED {_nw(iss_date)}")
                    sig_p.append(f"DATED {iss_date}")
            if not id_box.present and sob_date and not sob_only_in_cargo:
                sig_h.append(f"SHIPPED ON BOARD {_nw(sob_date)}")
                sig_p.append(f"SHIPPED ON BOARD {sob_date}")
        if not dt_has_originals and not pi_box.present and not id_box.present and orig_str:
            sig_h.append(_esc(f"NO. OF ORIGINALS {orig_str}"))
            sig_p.append(f"NO. OF ORIGINALS {orig_str}")
        if (
            carrier_name
            and carrier_placement_style != "header_only"
            and footer_corporate_lines
            and sg_box.height >= 0.042
            and len(sig_p) <= 5
        ):
            for corp_ln in footer_corporate_lines:
                sig_h.append(f'<span style="font-size:0.74em;color:#333;">{_esc(corp_ln)}</span>')
                sig_p.append(corp_ln)
            emitted_footer_corp = True
        elif (
            carrier_name
            and carrier_placement_style != "header_only"
            and footer_carrier_contact
            and sg_box.height >= 0.042
            and len(sig_p) <= 5
        ):
            sig_h.append(
                f'<span style="font-size:0.78em;color:#333;">{_esc(footer_carrier_contact)}</span>'
            )
            sig_p.append(footer_carrier_contact)
            emitted_footer_carrier_contact = True
        p0_parts.append(
            fit_cell(
                "signature_stamp",
                sg_box,
                sg_cap_override or cap_for("signature_stamp", "SIGNED FOR THE CARRIER"),
                sig_h,
                sig_p,
                theme,
                page_w_mm=page_w_mm,
                page_h_mm=page_h_mm,
                max_pt=8.2 if is_split_footer_topo else 7.2,
                rng=rng,
            )
        )

    # Guarantee critical footer facts are printed if Flow omitted all fine footer slots —
    # anchored cleanly directly beneath the lowest Flow slot (NEVER pinned at y=0.994!)
    printed_blob = " ".join(p0_parts)
    missing_bits: list[str] = []
    if frt_arr and (not emitted_freight_checkbox) and frt_arr not in printed_blob:
        missing_bits.append(f"FREIGHT {frt_arr}")
    if frt_place and frt_place not in printed_blob:
        missing_bits.append(f"PAYABLE AT {frt_place}")
    if poi_str and poi_str not in printed_blob:
        missing_bits.append(f"PLACE OF ISSUE: {poi_str}")
    if iss_date and iss_date not in printed_blob:
        missing_bits.append(f"ISSUED ON: {iss_date}")
    if sob_date and sob_date not in printed_blob:
        missing_bits.append(f"SHIPPED ON BOARD: {sob_date}")
    if orig_str and orig_str not in printed_blob:
        missing_bits.append(f"NO. OF ORIGINALS: {orig_str}")
    if sm_str and sm_placement == "footer" and sm_str not in printed_blob:
        missing_bits.append(f"MOVEMENT: {sm_str}")
    if imo_right_zone_line and imo_right_zone_line not in printed_blob:
        missing_bits.append(imo_right_zone_line)

    lowest_y2 = max((b.y2 for b in slots.values() if b.present), default=0.92)
    extra_bottom_bits: list[str] = list(missing_bits)
    if form_version_footer and lowest_y2 <= 0.974:
        extra_bottom_bits.append(form_version_footer)
    elif (not extra_bottom_bits) and lowest_y2 <= 0.955 and rng.random() < 0.50:
        if typo_profile.use_non_ascii_glyphs and rng.random() < 0.45:
            extra_bottom_bits.append(sample_intl_non_ascii_hq_line(rng))
        else:
            extra_bottom_bits.append(
                rng.choice(
                    [
                        "SUBJECT TO TERMS AND CONDITIONS ON REVERSE HEREOF",
                        "FOR TERMS OF CARRIAGE SEE REVERSE SIDE OR CARRIER WEBSITE",
                        f"FORM BL-{rng.randint(2020, 2026)} REV.{rng.randint(1, 9):02d}",
                    ]
                )
            )
    if extra_bottom_bits:
        bot_y = min(0.976, max(lowest_y2 + 0.006, rng.uniform(0.942, 0.968)))
        bot_align = rng.choice(["left", "center", "right"])
        p0_parts.append(
            f'<div style="position:absolute;left:{hull_x1 * 100:.2f}%;top:{bot_y * 100:.2f}%;'
            f"width:{(hull_x2 - hull_x1) * 100:.2f}%;font-family:{theme.body_font};font-size:6.5pt;"
            f'color:#333333;text-align:{bot_align};">'
            + " &nbsp;|&nbsp; ".join(_esc(b) for b in extra_bottom_bits)
            + "</div>"
        )

    # Authentic Flow-anchored ink stamp (NEVER clamped to x=0.75..0.79 and ZERO "CARRIER AUTHENTICATED"!)
    footer_boxes = [get_slot(k) for k in footer_keys]
    stamp_html = pick_authentic_stamp_html(
        aux_eff.stamp_rect,
        cb_y1=cb_y1,
        cb_body_y2=cb_body_y2,
        hull_x1=hull_x1,
        hull_x2=hull_x2,
        footer_boxes=footer_boxes,
        doc_type=doc_type,
        neg=neg,
        num_orig=num_orig,
        frt_arr=frt_arr,
        carrier_code=str(carrier_code) if carrier_code else None,
        show_giant_wordmark=show_giant_wordmark,
        rng=rng,
        bare_waybill=bare_waybill,
    )
    if stamp_html:
        p0_parts.append(stamp_html)

    # Authentic rotated vertical margin strip (~13.5% of Page 0s, matching REAL-749's 13.1%!)
    rot_margin_html = build_rotated_margin_strip_html(
        slots,
        profile=typo_profile,
        doc_type=doc_type,
        neg=neg,
        num_orig=num_orig,
        rng=rng,
        bare_waybill=bare_waybill,
    )
    if rot_margin_html:
        p0_parts.append(rot_margin_html)

    # Layer-3 physical page watermark (including ~2.8% tiled diagonal security-paper watermarks on scans!)
    wm_tiled_p0 = build_tiled_diagonal_watermark_html(
        carrier_token=disp_carrier or carrier_name,
        doc_type=doc_type,
        neg=neg,
        num_orig=num_orig,
        scan_profile=scan_profile_opt,
        rng=rng,
        bare_waybill=bare_waybill,
    )
    wm_p0 = (
        wm_tiled_p0
        if wm_tiled_p0
        else build_diagonal_watermark_html(
            doc_type=doc_type, neg=neg, num_orig=num_orig, rng=rng, bare_waybill=bare_waybill
        )
    )
    if wm_p0:
        p0_parts.insert(0, wm_p0)
    scan_strip_p0 = build_scanner_artifact_strip_html(scan_profile=scan_profile_opt, rng=rng)
    if scan_strip_p0:
        p0_parts.append(scan_strip_p0)

    booking_before_bl = (
        bool(opts.get("booking_before_bl"))
        if "booking_before_bl" in opts
        else (rng.random() < 0.48)
    )
    reversed_sob_above_issue = (
        bool(opts.get("reversed_sob_above_issue"))
        if "reversed_sob_above_issue" in opts
        else (rng.random() < 0.42)
    )
    extra_engine_css = ""
    jinja_template_id_used = ""
    if structural_engine == "flow_boxed_liner":
        pages_html = [f'<div class="page">{"".join(p0_parts)}</div>']
    else:
        # Build unified semantic Page0ContentBundle so Engines 2/3/4 render 100% identical
        # verified R35 target fields across genuinely distinct structural DOM/CSS paradigms!
        cc_pair_h, cc_pair_p = (
            _format_carrier_code_pair(str(carrier_code)) if carrier_code else ("", "")
        )
        p0_pg_tag_b = ""
        if typo_profile.emit_p0_page_num:
            p0_pg_tag_b = (
                f"Sheet 1 of {total_pages}"
                if rng.random() < 0.35
                else (
                    f"Page 1 of {total_pages}"
                    if caption_casing != "upper"
                    else f"PAGE 1 OF {total_pages}"
                )
            )
        # Ensure carrierName is always present in signature lines if header hid it or sg_box was absent
        eff_sig_h = list(bundle_sig_h)
        eff_sig_p = list(bundle_sig_p)
        if not eff_sig_h:
            if carrier_name and carrier_placement_style != "header_only":
                eff_sig_h = [
                    f"<b>{_esc(carrier_name)}</b>",
                    "SIGNED FOR THE CARRIER - AUTHORIZED SIGNATURE",
                ]
                eff_sig_p = [carrier_name, "SIGNED FOR THE CARRIER - AUTHORIZED SIGNATURE"]
            else:
                eff_sig_h = ["AUTHORIZED SIGNATURE &amp; STAMP"]
                eff_sig_p = ["AUTHORIZED SIGNATURE & STAMP"]
        if carrier_name and (hide_carrier_in_hdr or short_brand_in_hdr):
            if carrier_name.lower() not in " ".join(eff_sig_p).lower():
                eff_sig_h.insert(0, f"<b>Signed for the Carrier {_esc(carrier_name)}</b>")
                eff_sig_p.insert(0, f"Signed for the Carrier {carrier_name}")

        # Build authentic 6-row freight charge table rows with sparse real-B/L rate cells (<=5% AS ARRANGED)
        n_bundle_frt = min(6, len(frt_item_pool))
        chosen_bundle_frt = rng.sample(list(frt_item_pool), k=n_bundle_frt) if n_bundle_frt else []
        pp_col_v = "PREPAID" if frt_arr_footer == "PREPAID" else ""
        cc_col_v = "COLLECT" if frt_arr_footer == "COLLECT" else ""
        show_as_arr_frt = rng.random() < 0.05
        bundle_frt_rows: list[tuple[str, str, str, str, str, str]] = []
        for idx_bf, f_item in enumerate(chosen_bundle_frt):
            d_bf = _word_trunc(str(f_item.get("description") or "OCEAN FREIGHT"), 28)
            if caption_casing != "upper":
                d_bf = to_realistic_mixed_case(d_bf, mode="title")
            b_bf = (
                str(f_item.get("basis") or rng.choice(["CNTR", "BL", "WM", "UNIT"]))
                if (idx_bf == 0 or rng.random() < 0.45)
                else ""
            )
            rv_bf = (
                rng.choice(["1.00", f"{len(all_ctrs) or 1}.00", ""])
                if idx_bf == 0
                else ("" if rng.random() < 0.72 else "-")
            )
            rt_bf = ""
            p_v = pp_col_v if (pp_col_v and idx_bf == 0) else ""
            c_v = cc_col_v if (cc_col_v and idx_bf == 0) else ""
            bundle_frt_rows.append((d_bf, rv_bf, rt_bf, b_bf, p_v, c_v))

        # Avoid duplicate rendering: Engines 2/3/4 own upper/footer DA directly; desc_col owns mid_cargo!
        eff_fwd_html = (
            tuple(_style_party_html(fwd_lines, parties.get("forwardingAgent")))
            if (fwd_lines and fwd_printed)
            else ()
        )
        eff_fwd_plain = tuple(fwd_lines) if (fwd_lines and fwd_printed) else ()
        eff_da_placement = delivery_agent_placement
        eff_da_html = (
            tuple(_style_party_html(del_agent_lines, parties.get("deliveryAgent")))
            if del_agent_lines
            else ()
        )
        eff_da_plain = tuple(del_agent_lines) if del_agent_lines else ()
        eff_orig_placement = (
            "upper_box"
            if (goods_origin_disp and origin_placement == "upper_box")
            else ("upper_box" if origin_printed_upper else "cargo_or_marks")
        )
        if eff_orig_placement == "upper_box":
            origin_printed_upper = True
        tight_scan_kerning_px = (
            round(rng.uniform(-0.38, -0.22), 2)
            if (scan_profile_opt in ("scan", "photocopy", "noisy_scan_fax") and rng.random() < 0.18)
            else 0.0
        )

        eff_imo_line = imo_or_ref_line or imo_right_zone_line
        upper_legals = (
            ()
            if c0_short_non_roro
            else (
                _build_p0_dense_legal_paragraph(
                    pb,
                    doc_type=doc_type,
                    neg=neg,
                    num_orig=num_orig,
                    rng=rng,
                    n_extra_clauses=1,
                    bare_waybill=bare_waybill,
                    has_containers=bool(all_ctrs),
                ),
            )
        )
        # Never pass multi-sentence legal prose into short `export_ref_lines` for Engines 2/3/4
        short_bundle_export_refs = tuple(x for x in export_ref_lines if len(str(x).strip()) <= 55)
        tot_pkg_bar = (
            inline_packages[0]
            if cargo_qty_mode in ("nested_different", "equal_unquantified_secondary")
            and inline_packages
            else (inline_summary or "AS DECLARED")
        )
        tot_cells_b = [
            f"{len(all_ctrs)} CONTAINER(S)" if all_ctrs else non_ctr_tot_label,
            tot_pkg_bar,
        ]
        if gw_str_unit:
            tot_cells_b.append(f"GROSS {gw_str_unit}")
        if vol_str_unit:
            tot_cells_b.append(f"VOL {vol_str_unit}")

        hull_y1_eff = min((bx.y1 for bx in slots.values() if bx.present), default=0.025)
        hull_y2_eff = max((bx.y2 for bx in slots.values() if bx.present), default=0.955)
        _bundle_wit = (
            "IN WITNESS WHEREOF the Carrier has signed this transport document."
            if c0_short_non_roro
            else _pick_coherent_witness_clause(
                pb,
                doc_type=doc_type,
                neg=neg,
                num_orig=num_orig,
                rng=rng,
                bare_waybill=bare_waybill,
                has_containers=bool(all_ctrs),
            )
        )
        if upper_legals and _bundle_wit.strip() in " ".join(upper_legals):
            _bundle_wit = _pick_coherent_witness_clause(
                pb,
                doc_type=doc_type,
                neg=neg,
                num_orig=num_orig,
                rng=rng,
                bare_waybill=bare_waybill,
                has_containers=bool(all_ctrs),
            )
        p0_bundle = Page0ContentBundle(
            page0=page0,
            slots=slots,
            typo_profile=typo_profile,
            page_w_mm=page_w_mm,
            page_h_mm=page_h_mm,
            hull_x1=hull_x1,
            hull_x2=hull_x2,
            hull_y1=hull_y1_eff,
            hull_y2=hull_y2_eff,
            total_pages=total_pages,
            theme_name=theme.name,
            body_font=theme.body_font,
            data_font=theme.data_font,
            title_font=theme.title_font,
            accent_color=theme.accent_color,
            border_color=theme.border_color,
            header_bg=theme.header_bg,
            caption_color=theme.caption_color,
            border_width_px=theme.border_width_px,
            banner_inverted=theme.banner_inverted,
            numbered_captions=theme.numbered_captions,
            caption_casing=caption_casing,
            use_non_ascii_glyphs=typo_profile.use_non_ascii_glyphs,
            scan_profile=scan_profile_opt,
            doc_type=doc_type,
            negotiability=neg,
            num_orig=num_orig,
            title_text=title_text,
            carrier_name=carrier_name,
            disp_carrier=disp_carrier,
            hide_carrier_in_hdr=hide_carrier_in_hdr,
            carrier_placement_style=carrier_placement_style,
            status_badge=status_badge,
            carrier_hq_line=carrier_hq_line,
            show_giant_wordmark=show_giant_wordmark,
            bl_num=bl_num,
            bl_cap=bl_cap,
            master_bl=master_bl,
            orig_bl_num=orig_bl_num,
            booking_num=str(booking_num or ""),
            bkg_cap=bkg_cap,
            carrier_code=str(carrier_code or ""),
            carrier_code_html=cc_pair_h,
            carrier_code_plain=cc_pair_p,
            export_ref_cap=export_ref_cap,
            export_ref_lines=short_bundle_export_refs,
            service_mode_str=sm_str,
            service_mode_placement=sm_placement,
            voyage_in_top_right_header=bool(use_hdr_voyage and not use_top_left_voyage),
            shipper_cap=cap_for("shipper", "SHIPPER", "1"),
            shipper_html=tuple(_style_party_html(shipper_lines, parties.get("shipper"))),
            shipper_plain=tuple(shipper_lines),
            consignee_cap=cap_for("consignee", "CONSIGNEE", "2"),
            consignee_html=tuple(_style_party_html(consignee_lines, parties.get("consignee"))),
            consignee_plain=tuple(consignee_lines),
            notify_cap=cap_for("notify", "NOTIFY PARTY", "3"),
            notify_html=tuple(
                _style_party_html(notify_lines, notify_list[0] if notify_list else None)
            )
            if notify_lines
            else (),
            notify_plain=tuple(notify_lines) if notify_lines else (),
            forwarding_cap=(
                _apply_caption_style(
                    rng.choice(
                        [
                            "FORWARDING AGENT",
                            "Forwarding Agent - References",
                            "FORWARDING AGENT / FMC NO.",
                        ]
                    ),
                    caption_casing,
                )
                if empty_forwarding_agent_box
                else cap_for("forwarding_agent", "FORWARDING AGENT")
            ),
            forwarding_html=eff_fwd_html,
            forwarding_plain=eff_fwd_plain,
            empty_forwarding_box=empty_forwarding_agent_box,
            delivery_cap=_apply_caption_style(rng.choice(_DA_HEADINGS_POOL), caption_casing),
            delivery_html=eff_da_html,
            delivery_plain=eff_da_plain,
            delivery_agent_placement=eff_da_placement,
            empty_delivery_box=empty_delivery_agent_box,
            delivery_agent_on_rider=da_on_rider_eff,
            pre_carriage_cap=cap_for("pre_carriage", pre_carriage_cap_use, "7"),
            pre_carriage_lines=tuple(pre_carriage_lines),
            place_of_receipt_cap=cap_for("place_of_receipt", "PLACE OF RECEIPT", "8"),
            place_of_receipt_lines=tuple(por_lines),
            vessel_cap=cap_for("vessel_voyage", "VESSEL", "9"),
            vessel_display=vsl_display,
            voyage_cap=_apply_caption_style(
                rng.choice(["VOYAGE NO.", "VOYAGE NUMBER", "VOYAGE"]), caption_casing
            ),
            voyage_display=voy_display,
            imo_or_ref_line=eff_imo_line,
            transshipment_str=ts_str,
            vessel_plain=tuple(vessel_plain),
            separate_vessel_voyage=separate_vessel_voyage_boxes,
            pol_cap=cap_for("port_of_loading", "PORT OF LOADING", "10"),
            pol_lines=tuple(_loc_lines(rt.get("portOfLoading"), get_slot("port_of_loading"))),
            pod_cap=cap_for("port_of_discharge", "PORT OF DISCHARGE", "11"),
            pod_lines=tuple(_loc_lines(rt.get("portOfDischarge"), get_slot("port_of_discharge"))),
            place_of_delivery_cap=del_cap_chosen,
            place_of_delivery_lines=tuple(pld_lines),
            goods_origin_name=goods_origin_disp,
            origin_placement=eff_orig_placement,
            cargo_table_mode=cargo_table_mode,
            cargo_hdr_cols=tuple((str(lbl), float(w)) for lbl, w in hdr_cols),
            cargo_col_specs=tuple((tuple(ls), float(w)) for ls, w in col_specs),
            cargo_span_x1=cargo_x1,
            cargo_span_x2=cargo_x2,
            p0_ctrs_count=len(p0_ctrs),
            all_ctrs_count=len(all_ctrs),
            all_ctrs_on_rider=all_ctrs_on_rider,
            show_totals_bar=show_totals_bar,
            totals_bar_cells=tuple(tot_cells_b),
            totals_line_text="",
            upper_legal_cap=receipt_box_cap,
            upper_legal_paragraphs=upper_legals,
            mid_disclaimer=disc_txt,
            witness_clause=_bundle_wit,
            freight_charge_rows=tuple(bundle_frt_rows),
            freight_arr=frt_arr,
            freight_place=frt_place,
            freight_payable_kw_distractor=freight_payable_keyword_distractor,
            freight_checkbox_mode=freight_checkbox_mode,
            freight_cap=ft_cap_val,
            freight_lines=tuple(frt_lines),
            use_bare_frt_place=use_bare_frt_place,
            empty_payable_at_caption=empty_payable_at_caption,
            place_of_issue_str=poi_str,
            issue_date_str=iss_date,
            sob_date_str=sob_date,
            sob_only_in_cargo=sob_only_in_cargo,
            combined_place_date_issue=combined_place_date_issue,
            originals_str=orig_str,
            sig_cap=sg_cap_override or cap_for("signature_stamp", "SIGNED FOR THE CARRIER"),
            sig_lines_html=tuple(eff_sig_h),
            sig_lines_plain=tuple(eff_sig_p),
            footer_carrier_contact=footer_carrier_contact,
            footer_corporate_lines=tuple(footer_corporate_lines),
            form_version_footer=form_version_footer,
            rotated_margin_html=rot_margin_html,
            stamp_html=stamp_html,
            p0_page_tag=p0_pg_tag_b,
            blank_route_mask_slots=frozenset(blank_route_mask_slots),
            voyage_in_top_left_header=use_top_left_voyage,
            notify2_html=(
                tuple(
                    _style_party_html(
                        notify2_lines, notify_list[1] if len(notify_list) >= 2 else None
                    )
                )
                if notify2_lines
                else ()
            ),
            notify2_plain=tuple(notify2_lines) if notify2_lines else (),
            notify2_in_upper=notify2_in_upper_eff,
            carrier_office_distractor_cap=(
                _apply_caption_style(carrier_office_distractor_cap, caption_casing)
                if carrier_office_distractor_cap
                else ""
            ),
            carrier_office_distractor_lines=tuple(carrier_office_distractor_lines),
            goods_origin_id=goods_origin_id,
            transshipment_dedicated_cell=bool(ts_str and transshipment_dedicated_cell),
            service_mode_load_str=sm_load_str,
            service_mode_handover_str=sm_hand_str,
            tight_scan_kerning_px=tight_scan_kerning_px,
            bare_waybill=bare_waybill,
            originals_cap=originals_cap_v,
            booking_before_bl=booking_before_bl,
            reversed_sob_above_issue=reversed_sob_above_issue,
            freight_cargo_only=eff_freight_cargo_only,
            bottom_alloc_header=bottom_alloc_header,
            bottom_alloc_rows=bottom_alloc_rows,
        )
        p0_alt_html, extra_engine_css, jinja_template_id_used = render_structural_page0(
            structural_engine,
            p0_bundle,
            engine_rng,
            jinja_template_id=jinja_template_id_opt,
            jinja_pool_dir=jinja_pool_dir_opt,
        )
        pages_html = [p0_alt_html]
        if footer_carrier_contact:
            emitted_footer_carrier_contact = footer_carrier_contact in html_lib.unescape(
                p0_alt_html
            )

    # Duplex T&C ordering (~22% of multi-page docs with both `legal_terms` and a container rider):
    # place the reverse-side T&C page at P1 (r_idx=0) BEFORE the P2+ container rider, matching REAL-749!
    cont_order = list(rider_plan.retained)
    legal_indices = [i for i in cont_order if rider_plan.roles[i] == "legal_terms"]
    duplex_tc_pre_ctr = False
    if len(cont_order) >= 2 and legal_indices and rider_ctrs and rng.random() < 0.42:
        first_legal = legal_indices[0]
        cont_order = [first_legal] + [i for i in cont_order if i != first_legal]
        duplex_tc_pre_ctr = True

    ordered_cont_pages = [cont_pages[i] for i in cont_order]
    ordered_rider_ctrs: dict[int, list[Mapping[str, Any]]] = {
        new_i: rider_ctrs[old_i] for new_i, old_i in enumerate(cont_order) if old_i in rider_ctrs
    }
    last_ctr_rider_idx = max(ordered_rider_ctrs.keys()) if ordered_rider_ctrs else -1
    spill_destination = rider_plan.spill_page(cont_order, rider_ctrs)
    if rider_spillover_lines and spill_destination is None:
        raise ValueError("Cargo spill has no eligible continuation page")
    spillover_r_idx = spill_destination if spill_destination is not None else -1

    cont_ctx = ContinuationRenderContext(
        theme_accent=theme.accent_color,
        theme_border=theme.border_color,
        theme_header_bg=theme.header_bg,
        theme_caption_color=theme.caption_color,
        theme_body_font=theme.body_font,
        theme_data_font=theme.data_font,
        show_page_frame=typo_profile.show_page_frame,
        carrier_name=carrier_name,
        hide_carrier_in_hdr=hide_carrier_in_hdr,
        title_text=title_text,
        bl_num=bl_num,
        voyage_num=str(tr.get("voyageNumber") or ""),
        vessel_joined_html=_esc(vsl_sep.join(vessel_parts)),
        pol_str=_format_location(rt.get("portOfLoading")),
        pod_str=_format_location(rt.get("portOfDischarge")),
        shipper_name=str((parties.get("shipper") or {}).get("name") or ""),
        consignee_name=str((parties.get("consignee") or {}).get("name") or ""),
        doc_type=doc_type,
        neg=neg,
        num_orig=num_orig,
        total_pages=total_pages,
        cont_page_style=cont_page_style,
        caption_casing=caption_casing,
        frt_arr=frt_arr,
        frt_place=frt_place,
        sm_str=sm_str,
        gw_str_unit=gw_str_unit,
        vol_str_unit=vol_str_unit,
        pkg_summary_bits=pkg_summary_bits,
        primary_pkg_noun=primary_pkg_noun,
        all_ctrs=all_ctrs,
        split_qty_by_ctr=split_qty_by_ctr,
        per_ctr_measures=per_ctr_measures,
        ctr_tare_by_id=ctr_tare_by_id,
        include_ctr_tare=include_ctr_tare,
        has_per_ctr_m=has_per_ctr_m,
        eff_per_ctr_p0_rider_total=eff_per_ctr_p0_rider_total,
        all_ctrs_on_rider=all_ctrs_on_rider,
        coherent_neg_pool=coherent_neg_pool,
        phrase_bank=pb,
        use_non_ascii_glyphs=typo_profile.use_non_ascii_glyphs,
        split_ctr_id_2box=split_ctr_id_2box,
        goods_desc_full=desc_str_full,
        page_h_mm=page_h_mm,
        bare_waybill=bare_waybill,
        hs_codes_formatted=hs_fmt_all,
        hs_label=hs_lbl_chosen,
        repeat_desc_in_rider_rows=eff_repeat_desc_in_rider_rows,
        repeat_hs_in_rider_rows=eff_repeat_hs_in_rider_rows,
    )

    def _pick_witness_cont() -> str:
        return _pick_coherent_witness_clause(
            pb,
            doc_type=doc_type,
            neg=neg,
            num_orig=num_orig,
            rng=rng,
            bare_waybill=bare_waybill,
            has_containers=bool(all_ctrs),
        )

    share_seal_style = "section_seal_style" in opts
    if share_seal_style and opts["section_seal_style"] is not True:
        raise ValueError("section_seal_style requires an explicit positive request")
    # Build Continuation Pages (`p2..p5`) faithfully driven by Stage-2b Flow `ContinuationPageBlueprint`s
    for r_idx, cbp in enumerate(ordered_cont_pages):
        pages_html.append(
            render_continuation_page_html(
                cbp,
                cont_ctx,
                r_idx=r_idx,
                ctrs_here=ordered_rider_ctrs.get(r_idx) or [],
                last_ctr_rider_idx=last_ctr_rider_idx,
                rider_spillover_lines=rider_spillover_lines,
                eq_disp_fn=_eq_disp,
                row_eq_sz_fn=_row_eq_sz,
                format_seal_fn=_doc_seal_html,
                section_seal_fn=_InlineSealStyle() if share_seal_style else None,
                format_measure_fn=_doc_measure,
                pick_witness_fn=_pick_witness_cont,
                word_trunc_fn=_word_trunc,
                rng=rng,
                spillover_r_idx=spillover_r_idx,
            )
        )

    # Bounded per-document CSS visual perturbations (eliminates fixed-theme visual memorization at 10k+ scale!)
    bw_eff = round(max(0.35, theme.border_width_px + rng.uniform(-0.12, 0.14)), 2)
    boxed_val_lh = round(rng.uniform(1.20, 1.34), 2)
    boxed_scan_kern_css = (
        f"letter-spacing: {round(rng.uniform(-0.38, -0.22), 2):.2f}px;"
        if (scan_profile_opt in ("scan", "photocopy", "noisy_scan_fax") and rng.random() < 0.18)
        else ""
    )
    zebra_css = (
        f".rider-tbl tbody tr:nth-child(even) {{ background: {theme.header_bg}; }}"
        if rng.random() < 0.35
        else ""
    )
    cap_bg_css = (
        f"background:{theme.caption_bg};padding:0.5px 2px;"
        if theme.caption_bg != "transparent"
        else ""
    )
    css = f"""
@page {{
  size: {page_w_mm:.1f}mm {page_h_mm:.1f}mm;
  margin: 0;
}}
* {{ box-sizing: border-box; }}
html, body {{
  margin: 0; padding: 0; background: #ffffff; color: #111111;
  font-family: {theme.body_font};
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}}
.nw {{ white-space: nowrap; }}
.page {{
  width: {page_w_mm:.1f}mm;
  height: {page_h_mm:.1f}mm;
  position: relative;
  overflow: hidden;
  page-break-after: always;
  background: #ffffff;
}}
.page:last-child {{ page-break-after: auto; }}
.page-frame {{
  position: absolute; left: 1.8%; top: 1.6%; width: 96.4%; height: 95.8%;
  border: {theme.border_width_px * 1.35:.2f}px solid {theme.border_color};
  pointer-events: none;
}}
.zone {{
  position: absolute; overflow: hidden;
  font-family: {theme.data_font};
}}
.zone.ruled {{
  border: {bw_eff:.2f}px solid {theme.border_color};
}}
.zone.open {{
  border-top: {bw_eff:.2f}px solid {theme.border_color};
}}
.cap {{
  font-family: {theme.body_font}; font-weight: 700;
  color: {theme.caption_color}; letter-spacing: 0.15px;
  line-height: 1.08; margin-bottom: 1.2px; {cap_bg_css}
}}
.cap-inl {{
  font-family: {theme.body_font}; font-weight: 700;
  color: {theme.caption_color}; letter-spacing: 0.10px;
}}
.val {{ font-size: inherit; color: #111111; line-height: {boxed_val_lh:.2f}; {boxed_scan_kern_css} overflow-wrap: break-word; word-break: normal; }}
.micro-legal .val {{ line-height: 1.28; color: #333333; }}
.banner-inv {{
  background: {theme.accent_color}; color: #ffffff; border: none;
}}
.banner-inv .doc-title {{
  font-family: {theme.title_font}; font-weight: 700; letter-spacing: 0.7px; line-height: 1.1;
}}
.banner-inv .carrier-sub {{ opacity: 0.92; margin-top: 1px; line-height: 1.1; }}
.banner-plain {{ border-bottom: 1.6px solid {theme.accent_color}; }}
.banner-plain .doc-title {{
  font-family: {theme.title_font}; font-weight: 700;
  color: {theme.accent_color}; letter-spacing: 0.5px; line-height: 1.1;
}}
.banner-plain .carrier-sub {{ color: #333333; font-weight: 600; line-height: 1.1; }}
.logo-box {{ position: absolute; overflow: hidden; z-index: 3; }}
.stamp-box {{ position: absolute; z-index: 4; pointer-events: none; }}
.cargo-hdr-bar {{
  position: absolute; display: flex; flex-direction: row; align-items: center;
  background: {theme.header_bg};
  border-top: {theme.border_width_px * 1.2:.2f}px solid {theme.border_color};
  border-bottom: {theme.border_width_px * 1.2:.2f}px solid {theme.border_color};
}}
.ccol-h {{
  font-family: {theme.body_font}; font-size: {ccol_h_pt:.2f}pt; font-weight: 700;
  color: {theme.caption_color}; padding: 2px 4px; text-align: left; line-height: 1.10;
  border-right: {theme.border_width_px:.2f}px solid {theme.border_color};
}}
.ccol-h:last-child {{ border-right: none; }}
.cargo-body-box {{
  position: absolute; display: flex; flex-direction: row; align-items: stretch;
  border-bottom: {theme.border_width_px:.2f}px solid {theme.border_color};
  overflow: hidden;
}}
.ccol-b {{
  font-family: {theme.data_font}; font-size: {cargo_body_pt:.2f}pt; line-height: 1.24;
  padding: 4px 5px; color: #111111; overflow-wrap: break-word; word-break: normal;
}}
.cargo-hi {{ {"font-size: 1.00em; font-weight: 400; color: #111111;" if flat_cargo_typography else f"font-size: 1.12em; font-weight: {'600' if is_mono_cargo else '700'}; color: #0a0a0a;"} }}
.cargo-lo {{ {"font-size: 0.96em; font-weight: 400; color: #1a1a1a;" if flat_cargo_typography else "font-size: 0.72em; color: #2d2d2d;"} }}
.sub-id {{ font-size: 0.70em; font-weight: 600; color: #222222; }}
.sub-grid {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 6px; margin-top: 1px; }}
.ccol-b.vrule {{ border-right: 0.6px solid {theme.border_color}; }}
.ccol-b.vrule:last-child {{ border-right: none; }}
.totals-band {{
  position: absolute; font-family: {theme.body_font};
}}
.tot-row {{
  display: flex; justify-content: space-between; align-items: center;
  background: {theme.header_bg}; border: 0.6px solid {theme.border_color};
  padding: 2.5px 5px; font-size: 7.1pt; color: #111111;
}}
.tot-line {{
  font-size: 7.3pt; font-weight: 700; color: #111111;
  border-bottom: 0.6px solid {theme.border_color}; padding: 2px 3px;
}}
.two-col-mid {{
  display: flex; gap: 2.5%; margin-top: 3px; font-size: 6.8pt; line-height: 1.24; color: #333333;
}}
.two-col-mid .mid-c1, .two-col-mid .mid-c2 {{ flex: 1; }}
.disc-row {{
  font-size: 6.9pt; line-height: 1.24; color: #2a2a2a; padding: 2.5px 3px;
}}
.mini-frt {{
  width: 100%; border-collapse: collapse; font-size: 7.1pt; margin-top: 1px;
}}
.mini-frt th {{
  background: {theme.header_bg}; color: {theme.caption_color}; text-align: left;
  padding: 2.0px 4px; border: 0.55px solid {theme.border_color}; font-size: 6.6pt;
}}
.mini-frt td {{
  padding: 2.0px 4px; border: 0.55px solid {theme.border_color}; color: #222222;
}}
.cont-hdr {{
  position: absolute; left: 3%; top: 2.4%; width: 94%;
  display: flex; justify-content: space-between; align-items: baseline;
  border-bottom: 1.3px solid {theme.accent_color}; padding-bottom: 3px;
  font-size: 7.4pt; color: #111111;
}}
.cont-body {{
  position: absolute; left: 3%; top: 7.0%; width: 94%; height: 87%;
  font-family: {theme.data_font}; font-size: 7.5pt; line-height: 1.30;
}}
.section-bar {{
  background: {theme.header_bg}; color: {theme.caption_color}; font-family: {theme.body_font};
  font-size: 7.1pt; font-weight: 700; padding: 3px 6px; margin-bottom: 6px;
  border: 0.7px solid {theme.border_color};
}}
.rider-tbl {{ width: 100%; border-collapse: collapse; font-size: 7.1pt; }}
.rider-tbl th {{
  background: {theme.header_bg}; color: {theme.caption_color}; text-align: left;
  padding: 4px 5px; border: 0.7px solid {theme.border_color}; font-size: 6.3pt;
}}
.rider-tbl td {{
  padding: 4px 5px; border: 0.6px solid {theme.border_color}; vertical-align: top;
}}
{zebra_css}
.micro-note {{ font-size: 6.2pt; color: #444444; margin-top: 8px; }}
.legal-col {{ position: absolute; font-family: {theme.body_font}; line-height: 1.24; color: #222; }}
.legal-col p {{ margin: 0 0 3.5px 0; }}
.legal-hdr {{
  font-size: 7.0pt; font-weight: 700; margin-bottom: 4px; color: {theme.accent_color};
}}
.legal-two-col {{
  position: absolute; left: 3%; top: 6.8%; width: 94%; height: 88%;
  display: flex; gap: 2.5%; font-size: 5.9pt; line-height: 1.25; color: #222;
}}
.legal-three-col {{
  position: absolute; left: 3%; top: 6.8%; width: 94%; height: 88%;
  display: flex; gap: 2.0%; font-size: 5.5pt; line-height: 1.22; color: #222;
}}
.legal-two-col .lcol, .legal-three-col .lcol {{ flex: 1; }}
.legal-two-col p, .legal-three-col p {{ margin: 0 0 3.2px 0; }}
"""

    full_html = (
        "<!doctype html><html><head><meta charset='utf-8'>"
        f"<style>{css}\n{extra_engine_css}</style></head><body>{''.join(pages_html)}</body></html>"
    )
    if tare_html and pages_html[0].count(tare_html) != 1:
        raise ValueError("The cover must contain the complete complementary tare list once")
    meta = {
        "blueprint_id": page0.blueprint_id,
        "fit_protocol": 1,
        **({"boxed_fit_protocol": 1} if structural_engine == "flow_boxed_liner" else {}),
        "structural_engine": structural_engine,
        "jinja_template_id": jinja_template_id_used,
        "theme": theme.name,
        "form_style": page0.condition.form_style,
        "carrier_tier": page0.condition.carrier_tier,
        "page_w_mm": page_w_mm,
        "page_h_mm": page_h_mm,
        "total_pages": total_pages,
        "continuation_proposals": list(rider_plan.roles),
        "continuation_retired": [
            {"proposed_page": i + 1, "reason": reason} for i, reason in rider_plan.retired
        ],
        "cover_equipment_proposed": proposed_cover,
        "cover_equipment_rows": cover_count,
        "continuation_archetypes": [c.condition.archetype for c in ordered_cont_pages],
        # Assignments follow print order and retain their original proposal numbers.
        "continuation_assignments": [
            {
                "proposed_page": source_idx + 1,
                "equipment_rows": len(ordered_rider_ctrs.get(index, ())),
                "spillover_lines": len(rider_spillover_lines) if index == spillover_r_idx else 0,
            }
            for index, source_idx in enumerate(cont_order)
        ],
        "duplex_tc_pre_ctr": duplex_tc_pre_ctr,
        "bare_waybill": bare_waybill,
        "bold_party_names": bold_party_names,
        "booking_before_bl": booking_before_bl,
        "reversed_sob_above_issue": reversed_sob_above_issue,
        "freight_cargo_only": eff_freight_cargo_only,
        "party_id_placement": party_id_placement,
        "interleave_ctr_in_marks_col": marks_distractor_ctr,
        "cross_line_generic_pkg_header": cross_line_pkg_generic,
        "include_negative_legal_clauses": include_negative_clauses,
        "has_mid_freight_tbl": has_mid_freight_tbl,
        "freight_band_mode": freight_band_mode,
        "cargo_table_mode": cargo_table_mode,
        "page0_topology": "flow_v5_native",
        "all_ctrs_on_rider": all_ctrs_on_rider,
        "preprinted_overlay": typo_profile.preprinted_overlay,
        "emit_rotated_margin": typo_profile.emit_rotated_margin,
        "emit_p0_page_num": typo_profile.emit_p0_page_num,
        "split_ctr_id_2box": split_ctr_id_2box,
        "used_phrase_bank": bool(pb),
        "flat_cargo_typography": flat_cargo_typography,
        "show_totals_bar": show_totals_bar,
        "slash_ctr_rows": use_slash_rows,
        "ctr_id_surface_style": ctr_id_surface_style,
        "measure_surface_style": measure_surface_style,
        "da_footer_mode": da_footer_mode,
        "origin_printed_upper": origin_printed_upper,
        "sob_only_in_cargo": sob_only_in_cargo,
        "separate_vessel_voyage": used_separate_vessel_voyage,
        "has_per_ctr_measures": has_per_ctr_m,
        "dual_imperial_units": dual_imperial_units,
        "empty_payable_at": bool(
            empty_payable_at_caption and ft_box.present and bool(frt_arr) and not frt_place
        ),
        "empty_forwarding_box": emitted_empty_forwarding_box,
        "empty_delivery_box": emitted_empty_delivery_box,
        "net_weight_in_desc": nw_in_desc_emitted,
        "footer_carrier_contact": emitted_footer_carrier_contact,
        "footer_corporate_lines": emitted_footer_corp if sg_box.present else False,
        "stack_per_ctr_wt_above_total": use_stacked_wt_col,
        "blank_route_mask_slots": emitted_blank_route_masks,
        "repeat_ctr_summary": emitted_repeat_ctr_summary,
        "same_page_ctr_repeat": emitted_same_page_ctr_repeat,
        **({"complementary_tare": tare_contrast} if tare_contrast else {}),
        "shipment_level_ctr_sz": shipment_level_ctr_sz,
        "carrier_placement_style": carrier_placement_style,
        "disp_carrier": disp_carrier,
        "carrier_code_style": carrier_code_style,
        "has_tiled_watermark": bool(wm_tiled_p0)
        if structural_engine == "flow_boxed_liner"
        else ("wm-tiled" in pages_html[0]),
        "has_exporter_country_distractor": bool(exporter_country_distractor),
        "has_non_imo_vessel_ref_distractor": bool(non_imo_vessel_ref_distractor),
        "per_ctr_p0_rider_total_mode": eff_per_ctr_p0_rider_total,
        "desc_on_rider_only": eff_desc_on_rider_only,
        "emitted_desc_deferral_notice": emitted_desc_deferral_notice,
        "desc_split_p0_rider": eff_desc_split_p0_rider,
        "bottom_alloc_strip": use_bottom_alloc_strip,
        "cross_page_ctr_repeat": eff_cross_page_ctr_repeat,
        "repeat_desc_in_rider_rows": eff_repeat_desc_in_rider_rows,
        "repeat_hs_in_rider_rows": eff_repeat_hs_in_rider_rows,
        "ctr_count_in_pkgs_col": bool(
            ctr_count_in_pkgs_col and all_ctrs and (not eff_per_ctr_p0_rider_total)
        ),
        "zero_cbm_placeholder": bool(zero_cbm_placeholder and (not vol_str)),
        "soc_container_tag": bool(soc_container_tag and all_ctrs),
        "disjoint_verbatim_segments": disjoint_verbatim_segments,
    }
    return full_html, meta
