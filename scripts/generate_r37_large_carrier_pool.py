"""R37 Large-Carrier Jinja2 Template Pool Compiler & GPU PP-OCRv6 Stress Validator.

Authors 48 carrier-faithful Jinja2 `.html.j2` templates (`c01..c48`) covering all 23 real ocean
carrier groups (26 profiles) observed in `Real-Train-600` (ZERO validation documents touched!).

CRITICAL DESIGN INVARIANTS:
  1. ZERO hardcoded real carrier names, B/L numbers, addresses, or shipment text inside `.html.j2`!
     Every template renders `{{ doc.wordmark_text }}`, `{{ doc.disp_carrier }}`, `{{ doc.carrier_code_html }}`,
     `{{ footer.sig_html }}`, etc. dynamically from `Page0ContentBundle`, so EVERY template supports BOTH:
       - ~85% authentic carrier identity (`Maersk A/S`, `CMA CGM S.A.`, `MSC`, `ONE`, etc.) with fresh
         synthetic shipment data, AND
       - ~15% anti-fixation fictional carrier brand swaps on the exact same spatial layout skeleton!
  2. Every candidate MUST pass BOTH:
       - Fast 10-scenario adversarial HTML stress gate (`validate_template_html_fast`), AND
       - Production RTX 4090 GPU PP-OCRv6 Gate-0 100.0% leaf survival across all 10/10 stress scenarios,
         0 contradictions, 0 double-printed deliveryAgent, 1-page strictness, and no collapsed layout!

Usage:
  1. Generate candidates + build stress OCR batch (Windows, network required for OpenRouter):
       python scripts/generate_r37_large_carrier_pool.py --phase generate
  2. Run production GPU PP-OCRv6 on the stress batch (WSL GPU):
       python scripts/run_pillar1_validation_batch.py --phase ocr \
         --out-dir data/synthesis/r37_large_carrier_pool/stress_ocr_batch \
         --device gpu:0 --n-workers 2 --cpu-threads 8 --preview-limit 48
  3. Post-OCR strict Gate-0 100.0% promotion to `data/synthesis/r37_large_carrier_pool/validated/`:
       python scripts/generate_r37_large_carrier_pool.py --phase select
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

from document_ocr.spatial_inputs.paddle import pages_from_record  # noqa: E402
from document_ocr.synthesis.direct_layout.engines.jinja_template_engine import (  # noqa: E402
    clear_jinja_template_pool_cache,
)
from document_ocr.synthesis.direct_layout.engines.large_carrier_profiles import (  # noqa: E402
    DEFAULT_LARGE_CARRIER_POOL_DIR,
    LARGE_CARRIER_PROFILES,
)
from document_ocr.synthesis.direct_layout.html_realizer import (  # noqa: E402
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.post_ocr_align import (  # noqa: E402
    audit_r35_verbatim_and_contradictions,
)
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (  # noqa: E402
    load_openrouter_api_key,
)
from document_ocr.synthesis.direct_layout.realism_audit import (  # noqa: E402
    extract_spatial_audit_features,
)
from generate_v33_template_pool import (  # noqa: E402
    _BANNED_CRUTCH_PATTERNS,
    TemplateBrief,
    _author_one_template_async,
    _make_standard_p0_blueprint,
    build_10_stress_scenarios,
    validate_template_html_fast,
)
from run_pillar1_validation_batch import _audit_gate0_r35  # noqa: E402

DEFAULT_LC_POOL_ROOT = DEFAULT_LARGE_CARRIER_POOL_DIR.parent


@dataclass(frozen=True, slots=True)
class LargeCarrierTemplateSpec:
    template_id: str
    carrier_id: str
    carrier_variant: str
    archetype: str
    form_style: str
    da_zone: str
    brief: str

    def to_template_brief(self) -> TemplateBrief:
        return TemplateBrief(
            template_id=self.template_id,
            archetype=self.archetype,
            form_style=self.form_style,
            da_zone=self.da_zone,
            brief=self.brief,
        )


LARGE_CARRIER_SPECS: tuple[LargeCarrierTemplateSpec, ...] = (
    # ---------------- MAERSK & SEALAND (5) ----------------
    LargeCarrierTemplateSpec(
        "c01_maersk_orig_bl",
        "maersk",
        "orig_bl",
        "maersk_orig_bl",
        "ruled_grid",
        "upper_right",
        "NORTHERN-EUROPEAN GLOBAL LINER ORIGINAL B/L ANATOMY (clean thin #666 horizontal & vertical grid, modern sans-serif): "
        "TOP HEADER BAR: Left 49% has prominent bold Carrier Wordmark (`doc.wordmark_text` / `doc.disp_carrier`) + subtle `doc.carrier_hq_line`; "
        "Right 51% splits into center-right stacked bold Title (`doc.title_text`) + `doc.status_badge` AND far-right stacked `doc.carrier_code_html` (SCAC) over bold `doc.bl_cap` + `doc.bl_num` (+ `doc.master_bl` / `doc.orig_bl_num` if present). "
        "UPPER 50/50 PARTY GRID: Left 50% stacks `Shipper` (`parties.shipper`) over `Consignee` (`parties.consignee`); "
        "Right 50% stacks `Booking No.` (`doc.booking_num`), 2-col row (`Export references` | `Forwarding Agent` or `Upper Origin`), `Delivery Agent` (or `Carrier Office` if no DA), and `Notify Party` (`parties.notify` + `parties.notify2`) positioned cleanly in right-mid! "
        "ROUTE GRID (2 rows x 3 cols): Row 1 = `Vessel` (`route.vessel_display` 25%) | `Voyage No.` (`route.voyage_display` 25%) | `Place of Receipt` (`route.place_of_receipt` + `route.pre_carriage` 50%); "
        "Row 2 = `Port of Loading` (25%) | `Port of Discharge` (25%) | `{{ route.place_of_delivery.cap }}` (`route.place_of_delivery` + `route.transshipment_str` 50%). "
        "CARGO SECTION: centered `PARTICULARS FURNISHED BY SHIPPER` sub-bar over clean open-vertical-border cargo table (`cargo.hdr_cols` / `cargo.col_specs`) + `cargo.bottom_alloc_rows`. "
        "BOTTOM 3-COLUMN EXECUTION FOOTER: Full-width slim `Freight & Charges` table (`footer.freight_charge_rows` / `footer.freight_lines`) above 3 columns: "
        "Col 1 (24%) stacks `Carrier's Receipt` (totals/service mode) / `{{ footer.originals_cap }}` (`footer.originals_str`) / `Freight Payable At` (`footer.freight_place`); "
        "Col 2 (26%) stacks `Place of Issue` (`footer.place_of_issue_str`) / `Date of Issue` (`footer.issue_date_str`) / `Shipped on Board Date (Local Time)` (`footer.sob_date_str`); "
        "Col 3 (50%) has compact legal receipt (`legal.upper_paragraphs` + `legal.witness_clause`) over right-aligned `{{ footer.sig_cap }}` + `footer.sig_html` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c02_maersk_waybill",
        "maersk",
        "sea_waybill",
        "maersk_waybill",
        "ruled_grid",
        "footer_left",
        "NORTHERN-EUROPEAN GLOBAL LINER WAYBILL ANATOMY: "
        "TOP HEADER: Left 49% large bold Carrier Wordmark (`doc.wordmark_text` / `doc.disp_carrier`); Right 51% bold Title (`doc.title_text`) + `doc.status_badge` on left, far-right `doc.carrier_code_html` stacked over `doc.bl_cap` + `doc.bl_num` + `doc.page_tag`. "
        "UPPER 50/50 SPLIT: Left 50% stacks ALL THREE primary parties (`Shipper` -> `Consignee` -> `Notify Party` + `Notify2`); "
        "Right 50% stacks `Booking No.`, `Export references` + `Forwarding Agent` + `Upper Origin`, followed by prominent multi-line Waybill Terms & Conditions (`legal.upper_paragraphs`) occupying right-mid above `Onward inland routing`. "
        "ROUTE GRID (2 rows x 3 cols): Row 1 = `Vessel` (25%) | `Voyage No.` (25%) | `Place of Receipt` + `Pre-Carriage` (50%); Row 2 = `Port of Loading` (25%) | `Port of Discharge` (25%) | `{{ route.place_of_delivery.cap }}` + `Transshipment` (50%). "
        "CARGO SECTION: centered `PARTICULARS FURNISHED BY SHIPPER` header over crisp horizontal-ruled cargo table (`cargo.hdr_cols` / `cargo.col_specs`). "
        "BOTTOM FOOTER: Compact freight charge strip (`footer.freight_charge_rows`) above 3-col execution: Left (26%) = `Delivery Agent` (or `Carrier Office`) + `{{ footer.originals_cap }}` + `Freight Payable At`; Middle (24%) = `Place of Issue` + `Date of Issue` + `Shipped on Board Date`; Right (50%) = `legal.witness_clause` + `footer.sig_html` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c03_maersk_dense_multi",
        "maersk",
        "orig_bl_dense",
        "maersk_orig_bl_dense",
        "semi_ruled",
        "upper_right",
        "DENSE MULTI-CONTAINER EUROPEAN LINER B/L (tight vertical rhythm for 4-5 container rows, thin crisp hairlines): "
        "Compact top band (left: bold Wordmark + Carrier; center: Title + badge; right: `SCAC` + `BL No.` + `Booking No.` + `doc.page_tag`). "
        "Left 48% stacks `Shipper`, `Consignee`, `Notify Party`; Right 52% splits into top 2-col (`Export References` | `Forwarding Agent`), mid `Delivery Agent` (or `Carrier Office`) + `Notify2` + `Upper Origin`, and concise `legal.upper_paragraphs`. "
        "Single tight 2-row 4-col Route grid (`Pre-Carriage | Place of Receipt | Vessel | Voyage` over `POL | POD | {{ route.place_of_delivery.cap }} | Transshipment`). "
        "Spacious open cargo table (`flex: 1 0 auto`) with compact typography. "
        "Compact 2-row footer: Row 1 = Freight block (`footer.freight_charge_rows` / `footer.freight_lines`) + `Freight Payable At`; Row 2 = 3 cols (`Originals` & `Service Mode` | `Place/Date of Issue` & `Shipped on Board` | `Witness` & `Signature`).",
    ),
    LargeCarrierTemplateSpec(
        "c04_maersk_modern_digital",
        "maersk",
        "sea_waybill_modern",
        "maersk_modern_digital",
        "open_text",
        "footer_left",
        "MODERN BORDERLESS DIGITAL LINER E-WAYBILL (clean white canvas, 1.5px dark accent top border and section dividers, zero heavy vertical grid lines): "
        "Top letterhead: Left = prominent bold Carrier Wordmark + `doc.disp_carrier` + HQ; Right = right-aligned bold Title + `doc.status_badge` + `BL No.` + `Booking No.` + `SCAC` + `doc.page_tag`. "
        "Upper 52/48 hairline-separated grid: Left 52% = `Shipper`, `Consignee`, `Notify Party`; Right 48% = `Export References`, `Forwarding Agent`, `Notify2`, `Upper Origin`, `legal.upper_paragraphs`. "
        "Clean 2-row 3-col Route strip separated by 1px horizontal rules (`Vessel / Voyage | Place of Receipt / Pre-Carriage | Service Mode` over `POL | POD | {{ route.place_of_delivery.cap }} + Transshipment`). "
        "Borderless cargo table with bold bottom header border only. "
        "Clean 3-col footer: Left 34% = `Freight` block + `Delivery Agent` (or `Carrier Office`); Middle 30% = `Freight Payable At`, `Originals`, `Place of Issue`, `Date of Issue`, `Shipped on Board Date`; Right 36% = `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c05_sealand_orig_bl",
        "sealand",
        "sealand_bl",
        "sealand_orig_bl",
        "ruled_grid",
        "upper_right",
        "INTRA-REGIONAL LINER 1-PAGE COMPACT B/L (tight clean border grid, high density): "
        "Top band: Left 49% bold Wordmark + Carrier; Right 51% Title (`doc.title_text`) + `SCAC` (`doc.carrier_code_html`) + `BL No.` + `doc.page_tag`. "
        "Upper 50/50: Left 50% = `Shipper` over `Consignee`; Right 50% = `Booking No.` -> `Export references` | `Forwarding Agent` -> `Notify Party` (+ `Notify2`) -> `Delivery Agent` (or `Carrier Office`) + `Upper Origin`. "
        "2-row 3-col Route grid (`Vessel | Voyage No. | Place of Receipt & Pre-Carriage` over `POL | POD | {{ route.place_of_delivery.cap }} & Transshipment`). "
        "Compact Cargo table with `PARTICULARS FURNISHED BY SHIPPER` sub-header. "
        "Bottom 3-col footer (`Freight` + `Originals` + `Freight Payable At` | `Place/Date of Issue` + `Shipped on Board` | `Upper Legal` + `Witness` + `Signature`).",
    ),
    # ---------------- CMA CGM / APL / ANL (5) ----------------
    LargeCarrierTemplateSpec(
        "c06_cmacgm_classic_bl",
        "cma_cgm",
        "orig_bl",
        "cmacgm_classic_3p",
        "ruled_grid",
        "footer_left",
        "FRENCH GLOBAL LINER CLASSIC B/L ANATOMY (crisp fine-line grid, iconic 4-column Route+Freight/Originals ribbon & 2-column bottom Additional Clauses): "
        "UPPER SPLIT (48% LEFT / 52% RIGHT): "
        "Left 48% stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTY, Carrier not to be responsible for failure to notify` (+ `Notify2`). "
        "Right 52% TOP ROW splits into center Title (`doc.status_badge` over bold `doc.title_text`) on left 60% AND far-right stacked `VOYAGE NUMBER` (`route.voyage_display` if `doc.voyage_in_top_right_header`) over `BILL OF LADING NUMBER` (`doc.bl_num`) + `Booking No.` + `SCAC`; "
        "Right 52% MID-TOP has `EXPORT REFERENCES` (+ `Forwarding Agent` + `Upper Origin`); "
        "Right 52% MID-BOTTOM has prominent centered Carrier Wordmark (`doc.wordmark_text` / `doc.disp_carrier`) + `CARRIER:` legal line + `doc.carrier_hq_line` + `footer.corporate_lines`! "
        "ICONIC 4-COLUMN ROUTE + METADATA RIBBON (2 rows x 4 equal 25% columns!): "
        "Row 1 = `PRE CARRIAGE BY*` | `PLACE OF RECEIPT*` | `FREIGHT TO BE PAID AT` (`footer.freight_place` / `footer.freight_lines`) | `{{ footer.originals_cap }}` (`footer.originals_str`); "
        "Row 2 = `VESSEL` (`route.vessel_display` + voyage if not top-right) | `PORT OF LOADING` | `PORT OF DISCHARGE` | `{{ route.place_of_delivery.cap }}` (+ `route.transshipment_str`). "
        "CARGO TABLE: dense full-width grid (`cargo.hdr_cols` / `cargo.col_specs`) with `ABOVE PARTICULARS DECLARED BY SHIPPER. CARRIER NOT RESPONSIBLE.` banner below it. "
        "FOOTER: Slim 2-col `ADDITIONAL CLAUSES` / `legal.upper_paragraphs` band (`footer.freight_charge_rows` included cleanly) above bottom 3-col execution: Left (36%) = `Delivery Agent` (or `Carrier Office`); Middle (28%) = `Place of Issue` + `Date of Issue` + `Shipped on Board`; Right (36%) = `legal.witness_clause` + `footer.sig_html`.",
    ),
    LargeCarrierTemplateSpec(
        "c07_cmacgm_waybill",
        "cma_cgm",
        "waybill",
        "cmacgm_waybill_3p",
        "ruled_grid",
        "upper_right",
        "FRENCH GLOBAL LINER WAYBILL ANATOMY (distinctive 4-col `PRE CARRIAGE | PLACE OF RECEIPT | FREIGHT TO BE PAID AT | ORIGINALS` ribbon): "
        "Left 48% stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTY` (+ `Notify2`). "
        "Right 52%: top-right splits Title + `doc.status_badge` (left) | `VOYAGE` + `WAYBILL / B/L NUMBER` + `Booking` + `SCAC` (right); below that `EXPORT REFERENCES` | `Forwarding Agent`; below that prominent Carrier Wordmark + `doc.disp_carrier` + HQ; below that `Delivery Agent` (or `Carrier Office`) + `Upper Origin`. "
        "4-COLUMN ROUTE RIBBON: Row 1 = `PRE CARRIAGE BY*` | `PLACE OF RECEIPT*` | `FREIGHT TO BE PAID AT` | `{{ footer.originals_cap }}`; "
        "Row 2 = `VESSEL` (`route.vessel_display` + `route.voyage_display`) | `PORT OF LOADING` | `PORT OF DISCHARGE` | `{{ route.place_of_delivery.cap }}` (+ `Transshipment`). "
        "Full-width ruled Cargo table + `ABOVE PARTICULARS DECLARED BY SHIPPER` divider. "
        "Bottom 2-col footer: Left 52% = `Freight` table + 2-col `ADDITIONAL CLAUSES` (`legal.upper_paragraphs`); Right 48% = `Place of Issue` + `Date of Issue` + `Shipped on Board` + `Witness` + `Signature`.",
    ),
    LargeCarrierTemplateSpec(
        "c08_cmacgm_1p_agency",
        "cma_cgm",
        "orig_bl_1_2p",
        "cmacgm_agency_1p",
        "ruled_grid",
        "upper_right",
        "COMPACT 1-PAGE AGENCY / MULTIMODAL B/L ANATOMY (clean full-border boxes): "
        "Top bar: Left 52% Carrier Wordmark + `doc.disp_carrier` + `doc.carrier_code_html`; Right 48% bold Title + `FOR PORT-TO-PORT OR COMBINED TRANSPORT` subtitle. "
        "Upper 51/49 split: Left 51% stacks `EXPORTER` (`parties.shipper`) -> `CONSIGNEE TO` (`parties.consignee`) -> `NOTIFY PARTY / INTERMEDIATE CONSIGNEE` (+ `Notify2`); "
        "Right 49% stacks 2-col (`BOOKING NUMBER` | `BILL OF LADING NUMBER`), `EXPORT REFERENCES`, `FORWARDING AGENT REFERENCES`, `POINT (STATE) OF ORIGIN` (`route.goods_origin_name`), and `DESTINATION AGENT` (`parties.delivery` or `Carrier Office`). "
        "Route 2-row grid: Left 51% (`*PRE-CARRIAGE BY | *PLACE OF RECEIPT` over `VESSEL / VOYAGE | PORT OF LOADING/EXPORT` over `FOREIGN PORT OF UNLOADING | {{ route.place_of_delivery.cap }}`); Right 49% (`TYPE OF MOVE` + `Transshipment` + `Upper Legal`). "
        "Full-width Cargo table with `CARRIER'S RECEIPT | PARTICULARS FURNISHED BY SHIPPER` split sub-header. "
        "Compact 2-col footer: Left 52% = `Freight` table + `Freight Payable At` + `Originals`; Right 48% = `Place/Date of Issue` + `CLEAN ON BOARD` (`footer.sob_date_str`) + `Witness` + `Signature`.",
    ),
    LargeCarrierTemplateSpec(
        "c09_apl_waybill",
        "apl",
        "apl_anl_bl",
        "apl_group_waybill",
        "semi_ruled",
        "footer_left",
        "TRANS-PACIFIC AFFILIATE GROUP WAYBILL (CMA CGM family 4-column route/freight bar, crisp horizontal dividers): "
        "Left 48% stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTY` (+ `Notify2`). "
        "Right 52%: Top 2-col (`doc.title_text` + `doc.status_badge` | `B/L / WAYBILL NUMBER` + `Booking No.` + `SCAC` + `doc.page_tag`), mid `EXPORT REFERENCES` + `Forwarding Agent`, bold centered Wordmark + `doc.disp_carrier` + HQ + `Upper Origin`. "
        "4-COLUMN ROUTE BAR: Row 1 = `PRE-CARRIAGE BY*` | `PLACE OF RECEIPT*` | `FREIGHT PAYABLE AT` | `{{ footer.originals_cap }}`; "
        "Row 2 = `VESSEL / VOYAGE` | `PORT OF LOADING` | `PORT OF DISCHARGE` | `{{ route.place_of_delivery.cap }}` (+ `Transshipment`). "
        "Clean semi-ruled Cargo table. "
        "Bottom 3-col footer: Left 35% = `Delivery Agent` (or `Carrier Office`) + `Freight` block; Middle 30% = `Place of Issue` + `Date of Issue` + `Shipped on Board` + `legal.upper_paragraphs`; Right 35% = `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c10_anl_orig_bl",
        "anl",
        "apl_anl_bl",
        "anl_group_orig_bl",
        "ruled_grid",
        "footer_left",
        "OCEANIA-MEDITERRANEAN AFFILIATE GROUP ORIGINAL B/L (4-column Route+Freight seam, crisp bordered layout): "
        "Left 49% stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTY` (+ `Notify2`). "
        "Right 51%: Top banner (`doc.title_text` + `doc.status_badge` left, `BILL OF LADING NUMBER` + `Booking No.` + `SCAC` right); mid `EXPORT REFERENCES` | `Forwarding Agent`; bold Carrier Wordmark + legal name + HQ + `Upper Origin`. "
        "4-COLUMN ROUTE RIBBON: Row 1 = `PRE-CARRIAGE BY*` | `PLACE OF RECEIPT*` | `FREIGHT TO BE PAID AT` | `{{ footer.originals_cap }}`; "
        "Row 2 = `VESSEL` + `VOYAGE` | `PORT OF LOADING` | `PORT OF DISCHARGE` | `{{ route.place_of_delivery.cap }}` (+ `Transshipment`). "
        "Full-width Cargo table + `ADDITIONAL CLAUSES` (`legal.upper_paragraphs`) strip. "
        "Footer 2-col: Left 48% = `Delivery Agent` (or `Carrier Office`) + `Freight` table; Right 52% = `Place of Issue` | `Date of Issue` | `Shipped on Board` above `Witness` + `Signature`.",
    ),
    # ---------------- MSC (4) ----------------
    LargeCarrierTemplateSpec(
        "c11_msc_classic_orig_bl",
        "msc",
        "orig_bl",
        "msc_swiss_orig_bl",
        "ruled_grid",
        "upper_right",
        "SWISS GLOBAL LINER CLASSIC B/L ANATOMY (distinctive `CARRIER'S AGENTS ENDORSEMENTS: (Include Agent(s) at POD)` right-mid box and 2-row 4-cell route strip): "
        "TOP HEADER: Left 48% has large bold Carrier Wordmark + legal name (`doc.disp_carrier`) + `doc.carrier_hq_line` + `SCAC Code:` (`doc.carrier_code_html`) on bottom-right of left block; "
        "Right 52% has bold `BILL OF LADING No.` + `doc.bl_num` + `doc.title_text` + `doc.status_badge`, and directly beneath it a 2-col mini-strip (`{{ footer.originals_cap }}` + `footer.originals_str` | `NO. OF RIDER PAGES` / `doc.page_tag`). "
        "UPPER 48/52 SPLIT: Left 48% stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTIES` (+ `Notify2`); "
        "Right 52% stacks `FORWARDING AGENT` -> **`CARRIER'S AGENTS ENDORSEMENTS: (Include Agent(s) at POD)`** (renders `parties.delivery` or `Carrier Office`!) -> concise carrier contract terms (`legal.upper_paragraphs`) + `Upper Origin`. "
        "DISTINCTIVE 2-ROW ROUTE GRID: "
        "Row 1 = `VESSEL & VOYAGE NO.` (33%) | `PORT OF LOADING` (24%) | `PLACE OF RECEIPT` + `Pre-Carriage` (43%); "
        "Row 2 = `BOOKING REF` (`doc.booking_num` 18%) | `EXPORT REFERENCES` (15%) | `PORT OF DISCHARGE` (24%) | `{{ route.place_of_delivery.cap }}` + `Transshipment` (43%). "
        "CARGO SECTION: full-width `PARTICULARS FURNISHED BY THE SHIPPER - NOT CHECKED BY CARRIER` strip over ruled cargo table (`cargo.hdr_cols` / `cargo.col_specs`). "
        "BOTTOM 2-COLUMN FOOTER: Left 50% = `Freight` table + `Freight Payable At`; Right 50% = `Place of Issue` | `Date of Issue` | `Shipped on Board` above `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c12_msc_waybill",
        "msc",
        "sea_waybill",
        "msc_swiss_waybill",
        "ruled_grid",
        "upper_right",
        "SWISS GLOBAL LINER WAYBILL ANATOMY (clean light-gray rule grid, `CARRIER'S AGENTS ENDORSEMENTS` right-mid DA box): "
        "Top slim notice bar; Header split 48/52 (Left: bold Wordmark + `doc.disp_carrier` + HQ + `SCAC Code`; Right: `doc.title_text` + `doc.status_badge` + bold `doc.bl_num` + `{{ footer.originals_cap }}` + `doc.page_tag`). "
        "Left 48% stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTIES` (+ `Notify2`); "
        "Right 52% stacks `FORWARDING AGENT` -> `CARRIER'S AGENTS ENDORSEMENTS (Agent at POD)` (`parties.delivery` or `Carrier Office`) -> Waybill incorporation clause (`legal.upper_paragraphs`). "
        "2-row Route grid: Row 1 = `VESSEL & VOYAGE NO.` | `PORT OF LOADING` | `PLACE OF RECEIPT` (+ `Pre-Carriage`); Row 2 = `BOOKING REF` | `EXPORT REFERENCES` + `Upper Origin` | `PORT OF DISCHARGE` | `{{ route.place_of_delivery.cap }}` (+ `Transshipment`). "
        "Cargo table + compact 2-col footer (`Freight` + `Freight Payable At` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    LargeCarrierTemplateSpec(
        "c13_msc_reefer_bl",
        "msc",
        "reefer_bl",
        "msc_reefer_dense",
        "semi_ruled",
        "upper_right",
        "SWISS GLOBAL LINER REEFER / HIGH-DENSITY CARGO B/L (compact upper zone maximizing cargo table height for multi-line reefer/temp/vent/DG clauses): "
        "Compact header: Left 48% Wordmark + `doc.disp_carrier` + `SCAC`; Right 52% `doc.title_text` + `doc.bl_num` + `doc.status_badge` + `Originals` + `doc.page_tag`. "
        "Compact 48/52 upper: Left = `SHIPPER`, `CONSIGNEE`, `NOTIFY PARTIES`; Right = `FORWARDING AGENT`, `CARRIER'S AGENTS ENDORSEMENTS` (`parties.delivery` or `Carrier Office`), `Booking Ref` & `Export References` & `Upper Origin`. "
        "Single tight 2-row Route grid (`VESSEL & VOYAGE | POL | RECEIPT & PRE-CARRIAGE` over `POD | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT & SERVICE MODE`). "
        "Extra-tall Cargo table (`flex: 1 0 auto`) with crisp horizontal dividers. "
        "Slim bottom 2-col footer (`Freight` + `Freight Payable At` + `legal.upper_paragraphs` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    LargeCarrierTemplateSpec(
        "c14_msc_us_numbered_bl",
        "msc",
        "orig_bl_numbered",
        "us_numbered_export_bl",
        "ruled_grid",
        "upper_right",
        "CLASSIC US-EXPORT NUMBERED-BOX OCEAN B/L (authentic 1..22 numbered grid used on US-origin MSC/liner shipments): "
        "Top bar: Left 68% large bold Carrier Wordmark + `doc.disp_carrier`; Right 32% bold `doc.title_text` + `doc.status_badge`. "
        "Upper 46/54 split: Left 46% stacks `1. EXPORTER` (`parties.shipper`) -> `3. CONSIGNED TO` (`parties.consignee`) -> `4. NOTIFY PARTY / INTERMEDIATE CONSIGNEE` (+ `Notify2`); "
        "Right 54% stacks 2-col (`5. DOCUMENT / BOOKING NUMBER` | `5A. B/L NUMBER` + `SCAC`), `6. EXPORTER REFERENCES`, `7. FORWARDING AGENT`, `8. ORIGIN` (`route.goods_origin_name`), and `9. DOMESTIC ROUTING / EXPORT INSTRUCTIONS` (`parties.delivery` or `Carrier Office`!). "
        "Numbered 3-row Route grid: Row 1 = `12. PRE-CARRIAGE BY` (26%) | `13. PLACE OF RECEIPT` (20%) | `legal.upper_paragraphs` (54%); "
        "Row 2 = `14. EXPORTING CARRIER` (`route.vessel_display` + `route.voyage_display` 26%) | `15. PORT OF LOADING/EXPORT` (20%) | `10. LOADING PIER / SERVICE MODE` (54%); "
        "Row 3 = `16. FOREIGN PORT OF UNLADING` (`route.pod` 26%) | `17. {{ route.place_of_delivery.cap }}` (26%) | `11. TYPE OF MOVE / TRANSSHIPMENT` (48%). "
        "Numbered-header Cargo table `(18)..(22)` (`cargo.hdr_cols` / `cargo.col_specs`). "
        "Footer 2-col: Left 50% = `Freight` table + `Freight Payable At` + `Originals`; Right 50% = `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature`.",
    ),
    # ---------------- ONE (3) ----------------
    LargeCarrierTemplateSpec(
        "c15_one_orig_bl",
        "one",
        "orig_bl",
        "one_orig_bl",
        "ruled_grid",
        "footer_left",
        "JAPANESE-SINGAPOREAN GLOBAL LINER ORIGINAL B/L ANATOMY (distinctive top-left giant Wordmark, right 57% Booking-LEFT / B/L-RIGHT split & 3-row asymmetric route): "
        "TOP HEADER: Left 32% giant bold Carrier Wordmark (`doc.wordmark_text`) + `doc.disp_carrier` subtitle; Center 30% status badge (`doc.status_badge`); Right 38% `PAGE:` (`doc.page_tag`) over bold `doc.title_text` + `(NON NEGOTIABLE UNLESS CONSIGNED TO ORDER)` if negotiable. "
        "UPPER 56/44 SPLIT (wider left parties, 44% right column!): "
        "Left 56% stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTY (no responsibility shall attach to Carrier for failure to notify)` (+ `Notify2`); "
        "Right 44% stacks: Top 2-col (`BOOKING NO.` LEFT | `BILL OF LADING NO.` RIGHT + `SCAC`), `EXPORT REFERENCES`, `FORWARDING AGENT-REFERENCES / FMC NO.`, and dense multi-line `RECEIVED by the Carrier...` legal prose (`legal.upper_paragraphs`). "
        "3-ROW ASYMMETRIC ROUTE GRID: "
        "Row 1 = `PRE-CARRIAGE BY` (28%) | `PLACE OF RECEIPT` (28%) | `Upper Origin / Carrier HQ` (44%); "
        "Row 2 = `OCEAN VESSEL VOYAGE NO. FLAG` (28%) | `PORT OF LOADING` (28%) | `{{ route.place_of_delivery.cap }}` (`route.place_of_delivery` 44%); "
        "Row 3 = `PORT OF DISCHARGE` (28%) | `Transshipment / Onward` (28%) | `TYPE OF MOVEMENT` (`doc.service_mode_str` 44%). "
        "CARGO TABLE: full-width `PARTICULARS DECLARED BY SHIPPER BUT NOT ACKNOWLEDGED BY THE CARRIER` bar over crisp cargo table. "
        "FOOTER 2-COL: Left 48% = `Delivery Agent` (or `Carrier Office`) + `Freight` table + `Freight Payable At`; Right 52% = 2-col (`{{ footer.originals_cap }}` | `Place/Date of Issue` + `Shipped on Board`) above `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c16_one_waybill",
        "one",
        "sea_waybill",
        "one_waybill",
        "ruled_grid",
        "footer_left",
        "JAPANESE-SINGAPOREAN GLOBAL LINER WAYBILL ANATOMY: "
        "Top header: Left giant Wordmark + `doc.disp_carrier`; Right `PAGE:` + bold `doc.title_text` + `doc.status_badge`. "
        "Upper 55/45: Left 55% = `SHIPPER`, `CONSIGNEE`, `NOTIFY PARTY` (+ `Notify2`); Right 45% = 2-col (`BOOKING NO.` | `WAYBILL / B/L NO.` + `SCAC`), `EXPORT REFERENCES`, `FORWARDING AGENT-REFERENCES`, `legal.upper_paragraphs`. "
        "3-row Route grid (`PRE-CARRIAGE BY | PLACE OF RECEIPT | POINT OF ORIGIN`; `OCEAN VESSEL VOYAGE NO. | PORT OF LOADING | {{ route.place_of_delivery.cap }}`; `PORT OF DISCHARGE | TRANSSHIPMENT | TYPE OF MOVEMENT`). "
        "Full-width Cargo table. "
        "Bottom 2-col footer: Left 50% = `Freight` table + `Delivery Agent` (or `Carrier Office`) + `Freight Payable At`; Right 50% = `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature`.",
    ),
    LargeCarrierTemplateSpec(
        "c17_one_semi_da_right",
        "one",
        "orig_bl_da",
        "one_semi_ruled",
        "semi_ruled",
        "upper_right",
        "MODERN ASIAN LINER SEMI-RULED B/L (clean horizontal rules, right-column Delivery Agent): "
        "Top header: Left bold Wordmark + `doc.disp_carrier` + HQ; Right bold Title + `doc.status_badge` + `doc.page_tag`. "
        "Upper 52/48: Left 52% = `SHIPPER`, `CONSIGNEE`, `NOTIFY PARTY`; Right 48% = 2-col (`BOOKING NO.` | `BILL OF LADING NO.` + `SCAC`), `EXPORT REFERENCES`, `FORWARDING AGENT`, `AGENT AT PORT OF DISCHARGE` (`parties.delivery` or `Carrier Office`), `Notify2` + `Upper Origin`. "
        "2-row 4-col Route strip (`PRE-CARRIAGE | PLACE OF RECEIPT | VESSEL & VOYAGE | PORT OF LOADING` over `PORT OF DISCHARGE | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | TYPE OF MOVEMENT`). "
        "Clean Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `legal.upper_paragraphs` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- YANG MING (3) ----------------
    LargeCarrierTemplateSpec(
        "c18_yangming_orig_bl",
        "yang_ming",
        "orig_bl",
        "yangming_orig_bl",
        "ruled_grid",
        "footer_left",
        "TAIWANESE GLOBAL LINER ORIGINAL B/L ANATOMY (full-width top centered bold carrier banner, 3-col route with `Delivery status` & right-bottom `Place and Date of issue` + `On Board Date`): "
        "TOP HEADER: Full-width bold centered Carrier Name (`doc.disp_carrier` + `doc.wordmark_text`) with `doc.title_text` + `doc.status_badge` right below / beside it. "
        "UPPER 50/50 SPLIT: Left 50% stacks `Shipper` -> `Consignee` -> `Notify Party`; "
        "Right 50% stacks 2-col (`Booking No.` | `B/L No.` + `SCAC`), `Export References`, `Forwarding agent references`, `Point and Country of origin of goods` (`route.goods_origin_name`), and `ALSO NOTIFY` (`parties.notify2` or `legal.upper_paragraphs`). "
        "3-ROW 3-COL ROUTE GRID (33% / 33% / 34%): "
        "Row 1 = `*Precarried by` | `*Place of Receipt` | `Onward inland routing` (`route.transshipment_str`); "
        "Row 2 = `Vessel` + `Voy No.` | `Port of Loading` | `Service Contract / SCAC`; "
        "Row 3 = `Port of Discharge` | `{{ route.place_of_delivery.cap }}` | `Delivery status` (`doc.service_mode_str`). "
        "CARGO SECTION: centered `PARTICULARS FURNISHED BY MERCHANT` header over crisp ruled Cargo table. "
        "BOTTOM FOOTER (47% LEFT / 53% RIGHT): Left 47% = `Declared Value $` notice + `Freight` table + `Delivery Agent` (or `Carrier Office`); "
        "Right 53% = stacked key-value strips (`Place and Date of issue` / `On Board Date` / `{{ footer.originals_cap }}` / `Freight Payable At`) above `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c19_yangming_waybill",
        "yang_ming",
        "waybill",
        "yangming_waybill",
        "ruled_grid",
        "upper_right",
        "TAIWANESE GLOBAL LINER WAYBILL ANATOMY: "
        "Top bar: Left 58% bold full Carrier Banner (`doc.disp_carrier`); Right 42% bold Title (`doc.title_text`) + `doc.status_badge` + `doc.page_tag`. "
        "Upper 51/49: Left 51% = `Shipper`, `Consignee`, `Notify Party`; Right 49% = 2-col (`Booking No.` | `Waybill / B/L No.` + `SCAC`), `Export References`, `Forwarding agent references`, `Point and Country of origin of goods`, `ALSO NOTIFY` / `Delivery Agent` (or `Carrier Office`). "
        "3-row 3-col Route grid (`*Precarried by | *Place of Receipt | Onward inland routing`; `Vessel & Voy No. | Port of Loading | Service Mode`; `Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment`). "
        "Cargo table (`PARTICULARS FURNISHED BY MERCHANT`) + 2-col footer (`Freight` + `Freight Payable At` + `legal.upper_paragraphs` left; `Place/Date of Issue` + `On Board Date` + `Originals` + `Witness` + `Signature` right).",
    ),
    LargeCarrierTemplateSpec(
        "c20_yangming_semi_dense",
        "yang_ming",
        "orig_bl_dense",
        "yangming_semi_ruled",
        "semi_ruled",
        "footer_right",
        "TAIWANESE LINER SEMI-RULED COMPACT B/L (clean horizontal hairlines, right-footer Delivery Agent): "
        "Top centered Carrier Banner + bold Title right; Upper 50/50 (`Shipper / Consignee / Notify` left; `Booking | B/L No. | SCAC`, `Export References`, `Forwarding Agent`, `Origin`, `Notify2`, `Upper Legal` right). "
        "2-row 4-col Route strip (`Pre-Carriage | Receipt | Vessel & Voyage | POL` over `POD | {{ route.place_of_delivery.cap }} | Transshipment | Delivery Status`). "
        "Spacious open-vertical Cargo table. "
        "Footer 2-col: Left 52% = `Freight` table + `Freight Payable At` + `Originals` + `Place/Date of Issue` + `On Board Date`; Right 48% = `Delivery Agent` (or `Carrier Office`) stacked above `Witness` + `Signature`.",
    ),
    # ---------------- COSCO (3) ----------------
    LargeCarrierTemplateSpec(
        "c21_cosco_orig_bl",
        "cosco",
        "orig_bl",
        "cosco_numbered_orig_bl",
        "ruled_grid",
        "upper_right",
        "CHINESE GLOBAL LINER NUMBERED B/L ANATOMY (boxes numbered `1.` through `10.`, 55/45 upper split): "
        "TOP HEADER: Left 55% bold Carrier Wordmark + legal name (`doc.disp_carrier`); Right 45% `doc.status_badge` + `doc.carrier_hq_line` + bold Title (`doc.title_text`). "
        "UPPER 55/45 SPLIT: Left 55% stacks `1. Shipper` -> `2. Consignee` -> `3. Notify Party`; "
        "Right 45% stacks 2-col (`Booking No.` | `Bill of Lading No.` + `SCAC`), `Export References`, `Forwarding Agent and References`, `Point and Country of Origin` (`route.goods_origin_name`), and `Also Notify Party - Routing & Instructions` (`parties.delivery` or `Carrier Office` + `Notify2`!). "
        "NUMBERED 3-ROW ROUTE GRID: "
        "Row 1 = `4. Combined Transport Pre-Carriage by` (27%) | `5. Combined Transport * Place of Receipt` (28%) | `legal.upper_paragraphs` (45%); "
        "Row 2 = `6. Ocean Vessel Voy. No.` (27%) | `7. Port of Loading` (28%) | `Service Contract / Transshipment` (45%); "
        "Row 3 = `8. Port of Discharge` (27%) | `9. {{ route.place_of_delivery.cap }}` (28%) | `Type of Movement` (`doc.service_mode_str` 45%). "
        "CARGO TABLE: classic 5-col ruled grid (`Marks & Nos. Container / Seal No. | No. of Container or Packages | Description of Goods | Gross Weight | Measurement`) + `10. Total Number of Containers and/or Packages` totals strip. "
        "FOOTER 2-COL: Left 52% = `Freight` table + `Freight & Charges Payable at / by` (`footer.freight_place`); Right 48% = `{{ footer.originals_cap }}` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c22_cosco_waybill",
        "cosco",
        "sea_waybill",
        "cosco_numbered_waybill",
        "ruled_grid",
        "footer_left",
        "CHINESE GLOBAL LINER NUMBERED WAYBILL ANATOMY: "
        "Top header: Left 52% bold Wordmark + `doc.disp_carrier`; Right 48% `doc.title_text` + `PAGE:` (`doc.page_tag`) + `doc.status_badge`. "
        "Left 55% = `1. Shipper`, `2. Consignee`, `3. Notify Party`; Right 45% = 2-col (`Booking No.` | `Waybill / B/L No.` + `SCAC`), `Export References`, `Forwarding Agent and References`, `Also Notify` (`parties.notify2`), `Point and Country of Origin`. "
        "Numbered Route (`4. Pre-Carriage | 5. Place of Receipt | Upper Legal`; `6. Ocean Vessel Voy. No. | 7. Port of Loading | Transshipment`; `8. Port of Discharge | 9. {{ route.place_of_delivery.cap }} | Type of Movement`). "
        "Ruled Cargo table + `10. Total` strip. "
        "Footer 2-col: Left 50% = `Delivery Agent` (or `Carrier Office`) + `Freight` block + `Freight Payable At`; Right 50% = `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature`.",
    ),
    LargeCarrierTemplateSpec(
        "c23_cosco_compact_semi",
        "cosco",
        "orig_bl_footer_da",
        "cosco_semi_ruled",
        "semi_ruled",
        "footer_left",
        "EAST-ASIAN LINER COMPACT SEMI-RULED B/L (numbered captions `1.`..`9.`, clean hairline dividers): "
        "Top letterhead (`doc.wordmark_text` + `doc.disp_carrier` left; `doc.title_text` + `B/L No.` + `Booking No.` + `SCAC` right). "
        "52/48 upper (`1. Shipper`, `2. Consignee`, `3. Notify Party` left; `Export References`, `Forwarding Agent`, `Notify2`, `Origin`, `Upper Legal` right). "
        "2-row 4-col numbered route (`4. Pre-Carriage | 5. Place of Receipt | 6. Vessel & Voyage | 7. Port of Loading` over `8. Port of Discharge | 9. {{ route.place_of_delivery.cap }} | Transshipment | Service Mode`). "
        "Crisp Cargo table + 2-col footer (`Delivery Agent` / `Carrier Office` + `Freight` + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- HAPAG-LLOYD (2) ----------------
    LargeCarrierTemplateSpec(
        "c24_hapag_orig_bl",
        "hapag_lloyd",
        "orig_bl",
        "hapag_german_orig_bl",
        "semi_ruled",
        "upper_right",
        "GERMAN GLOBAL LINER ORIGINAL B/L ANATOMY (iconic 3-part top line with `Carrier:` left, centered Title, `Multimodal Transport or Port to Port Shipment` right; right-upper bold Wordmark + `Page:` + `B/L-No.:`): "
        "TOP SLIM LINE: Left 36% `Carrier: {{ doc.disp_carrier }}` + `doc.carrier_hq_line`; Center 28% bold `doc.title_text` + `doc.status_badge`; Right 36% `Multimodal Transport or Port to Port Shipment`. "
        "UPPER 50/50 SPLIT (clean thin horizontal borders, subtle vertical center rule): "
        "Left 50% stacks `Shipper:` -> `Consignee:` -> `Notify Address:` (+ `Notify2`); "
        "Right 50% stacks: Top row = right-aligned large bold Carrier Wordmark (`doc.wordmark_text`) with `Page:` (`doc.page_tag`), `B/L-No.:` (`doc.bl_num`), `Booking No.:` (`doc.booking_num`), `SCAC` (`doc.carrier_code_html`); "
        "below that `Export References:` -> `Forwarding Agent:` -> `Delivery Agent / Local Agent at POD:` (`parties.delivery` or `Carrier Office`) + `Upper Origin`. "
        "CLEAN 2-ROW 4-COL ROUTE GRID: Row 1 = `Pre-Carriage by:` | `Place of Receipt:` | `Vessel(s):` | `Voyage-No.:`; "
        "Row 2 = `Port of Loading:` | `Port of Discharge:` | `{{ route.place_of_delivery.cap }}` | `Transshipment / Movement:`. "
        "OPEN-GRID CARGO TABLE (horizontal rules only, crisp sans-serif). "
        "FOOTER 2-COL: Left 50% = `Freight` table + `Freight Payable at:` + `legal.upper_paragraphs`; Right 50% = `{{ footer.originals_cap }}` + `Place of Issue:` + `Date of Issue:` + `Shipped on Board:` + `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c25_hapag_waybill",
        "hapag_lloyd",
        "sea_waybill",
        "hapag_german_waybill",
        "open_text",
        "footer_left",
        "GERMAN GLOBAL LINER BORDERLESS DIGITAL WAYBILL (minimalist white form, crisp horizontal hairlines only, zero outer frame): "
        "Top 3-column hairline bar (`Carrier: {{ doc.disp_carrier }}` left | bold `doc.title_text` center | `Multimodal Transport or Port to Port` right). "
        "Upper 50/50 open columns: Left = `Shipper:`, `Consignee:`, `Notify Address:` (+ `Notify2`); Right = bold Carrier Wordmark + `Page:` + `B/L-No.:` + `Booking No.:` + `SCAC`, `Export References:`, `Forwarding Agent:`, `Upper Origin`, `legal.upper_paragraphs`. "
        "2-row hairline Route strip (`Pre-Carriage | Place of Receipt | Vessel | Voyage` over `Port of Loading | Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment`). "
        "Borderless Cargo table with thin top/bottom header rules. "
        "Open 2-col footer: Left 48% = `Delivery Agent` (or `Carrier Office`) + `Freight` block + `Freight Payable at:`; Right 52% = `Originals`, `Place of Issue`, `Date of Issue`, `Shipped on Board`, `Witness`, `Signature`.",
    ),
    # ---------------- TURKON (2, incl. TR/EN bilingual!) ----------------
    LargeCarrierTemplateSpec(
        "c26_turkon_english_bl",
        "turkon",
        "english_bl",
        "turkon_med_english_bl",
        "ruled_grid",
        "footer_left",
        "TURKISH-MEDITERRANEAN LINER ENGLISH B/L ANATOMY: "
        "Top header: Left 35% bold Carrier Wordmark; Right 65% bold `doc.title_text` + `FOR COMBINED TRANSPORT SHIPMENT OR PORT TO PORT SHIPMENT` + `doc.status_badge`. "
        "Upper 49/51 split: Left 49% stacks `Shipper (complete name and address)` -> `Consignee` -> `Notify Party` (+ `Notify2`); "
        "Right 51% stacks: `B/L NO.` + `Booking No.` + `SCAC`, `Export References` | `Forwarding Agent`, prominent mid-right Carrier Wordmark + legal name (`doc.disp_carrier`) + HQ + `Upper Origin`, and `legal.upper_paragraphs`. "
        "2-row 4-col Route grid (`Pre-Carriage by | Place of Receipt | Ocean Vessel | Voyage No.` over `Port of Loading | Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment`). "
        "Ruled Cargo table + 2-col footer (`Delivery Agent` / `Carrier Office` + `Freight` table + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    LargeCarrierTemplateSpec(
        "c27_turkon_bilingual_tr_en",
        "turkon",
        "bilingual_tr_en",
        "turkon_bilingual_tr_en",
        "ruled_grid",
        "footer_left",
        "AUTHENTIC TURKISH/ENGLISH BILINGUAL LINER B/L ANATOMY (UTF-8 Turkish/English bilingual captions while keeping ALL dynamic Jinja target variables untouched!): "
        "UPPER 48/52 SPLIT: Left 48% stacks `Shipper / Yukleten` (`parties.shipper`) -> `Consignee / Alici` (`parties.consignee`) -> `Notify Party / Bildirim Tarafi` (`parties.notify` + `Notify2`); "
        "Right 52% stacks: Top row = `doc.title_text` + `doc.status_badge` (left) | `B/L No (Konsimento No)` (`doc.bl_num` + `Booking No.` + `SCAC` right); "
        "Row 2 = 2-col (`F/Agent Name & Ref (Acente ismi)` | `Shipper's Ref (Yukleten Referansi)` + `Upper Origin`); "
        "Row 3 = prominent Carrier Wordmark + legal carrier name (`doc.disp_carrier`) + `doc.carrier_hq_line` + `legal.upper_paragraphs`. "
        "BILINGUAL 2-ROW 4-COL ROUTE GRID: "
        "Row 1 = `Pre-Carriage / On Tasima` | `Place of Receipt (Teslim alma yeri)*` | `Vessel / Gemi` + `Voyage / Sefer` | `Port of Loading (Yukleme Limani)`; "
        "Row 2 = `Port of Discharge (Tahliye Limani)` | `{{ route.place_of_delivery.cap }} (Teslim Yeri)` | `Transshipment / Aktarma` | `Service Mode / Tasima Sekli`. "
        "Full-width ruled Cargo table (`cargo.hdr_cols` / `cargo.col_specs`). "
        "BILINGUAL 2-COL FOOTER: Left 48% = `Agent at POD / Tahliye Limani Acentesi` (`parties.delivery` or `Carrier Office`) + `Freight / Navlun` + `Freight Payable At / Navlun Odeme Yeri`; "
        "Right 52% = `{{ footer.originals_cap }} (Orijinal Adedi)` + `Place & Date of Issue / Duzenleme Yeri ve Tarihi` (`footer.place_of_issue_str` / `footer.issue_date_str`) + `Shipped on Board / Gemiye Yukleme` (`footer.sob_date_str`) + `Witness` + `Signature`.",
    ),
    # ---------------- MEDKON (2) ----------------
    LargeCarrierTemplateSpec(
        "c28_medkon_1p_dense",
        "medkon",
        "orig_bl",
        "medkon_dense_1p",
        "ruled_grid",
        "upper_right",
        "MEDITERRANEAN HIGH-DENSITY 1-PAGE LINER B/L ANATOMY (compact 44/56 split with right-hand shipping clauses & explicit `DETAILS OF THE AGENT AT P.O.D :` panel): "
        "Full-width centered bold uppercase title (`doc.title_text`) + `doc.status_badge` + top-left Wordmark & `doc.disp_carrier`. "
        "UPPER 44/56 SPLIT: Left 44% compactly stacks `SHIPPER` -> `CONSIGNEE` -> `NOTIFY PARTY` (+ `Notify2`) -> 2-col mini-route (`PRE-CARRIAGE | PLACE OF RECEIPT`, `VESSEL & VOYAGE | PORT OF LOADING`, `PORT OF DISCHARGE | {{ route.place_of_delivery.cap }}`); "
        "Right 56% stacks: Top 3-col strip (`B/L NO.` | `BOOKING NO.` | `Page` + `SCAC`), `EXPORT REFERENCES` | `FORWARDING AGENT` + `Upper Origin`, dense deck/demurrage shipping clauses (`legal.upper_paragraphs`), AND explicit **`DETAILS OF THE AGENT AT P.O.D :`** box (`parties.delivery` or `Carrier Office`) + `Transshipment` at bottom of right column! "
        "Full-width dense Cargo table (`cargo.hdr_cols` / `cargo.col_specs`). "
        "Compact 2-col footer: Left 50% = `Freight` table + `Freight Payable At` + `Originals`; Right 50% = `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c29_medkon_compact_waybill",
        "medkon",
        "sea_waybill",
        "medkon_semi_waybill",
        "semi_ruled",
        "upper_right",
        "MEDITERRANEAN COMPACT SEMI-RULED WAYBILL (clean tight layout with `AGENT AT P.O.D` right-mid): "
        "Top centered Title + Wordmark left + `B/L No. / Page` right; Left 46% = `SHIPPER`, `CONSIGNEE`, `NOTIFY`; Right 54% = `Booking No. | SCAC | Export Refs`, `Forwarding Agent`, `AGENT AT P.O.D` (`parties.delivery` or `Carrier Office`), `Notify2` + `Upper Origin` + `Upper Legal`. "
        "2-row 4-col Route strip (`PRE-CARRIAGE | RECEIPT | VESSEL & VOYAGE | POL` over `POD | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | SERVICE MODE`). "
        "Compact Cargo table + 2-col footer (`Freight` + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- GRIMALDI (2 — Ro-Ro 0-container!) ----------------
    LargeCarrierTemplateSpec(
        "c30_grimaldi_roro_orig",
        "grimaldi",
        "roro_vehicle_0ctr",
        "grimaldi_roro_orig",
        "ruled_grid",
        "footer_left",
        "ITALIAN RO-RO / VEHICLE CARRIER ORIGINAL B/L ANATOMY (spacious non-containerized cargo body, top-left brand + legal name, top-right bold combined-transport title): "
        "TOP HEADER: Left 48% bold Carrier Wordmark + legal name (`doc.disp_carrier`) + HQ; Right 52% bold `doc.title_text` + `To be used also as PORT TO PORT B/L` + `doc.status_badge`. "
        "UPPER 49/51 SPLIT: Left 49% stacks `Shipper` -> `Consignee` -> `Notify Party` (+ `Notify2`); "
        "Right 51% stacks: 2-col (`Booking No.` | `B/L No.` + `SCAC`), `Export References` | `Forwarding Agent`, `Upper Origin`, and Ro-Ro FAS/Free-Out merchant risk clauses (`legal.upper_paragraphs`). "
        "2-ROW 4-COL ROUTE GRID: Row 1 = `Pre-Carriage by` | `Place of Receipt` | `Vessel` + `Voyage No.` | `Port of Loading`; "
        "Row 2 = `Port of Discharge` | `{{ route.place_of_delivery.cap }}` | `Transshipment` | `Type of Move / Service Mode`. "
        "SPACIOUS CARGO TABLE (`flex: 1 0 auto`) tailored for multi-line vehicle/chassis/machinery descriptions & weights/measurements (`cargo.hdr_cols` / `cargo.col_specs`). "
        "FOOTER 2-COL: Left 48% = `Line's Agent at Port of Discharge` (`parties.delivery` or `Carrier Office`) + `Freight` table + `Freight Payable At`; "
        "Right 52% = `{{ footer.originals_cap }}` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    LargeCarrierTemplateSpec(
        "c31_grimaldi_roro_waybill",
        "grimaldi",
        "roro_waybill",
        "grimaldi_roro_waybill",
        "semi_ruled",
        "footer_right",
        "ITALIAN RO-RO CARRIER WAYBILL ANATOMY (semi-ruled horizontal grid, generous cargo body): "
        "Top bar: Left Wordmark + `doc.disp_carrier`; Right Title + `doc.status_badge` + `B/L No.` + `Booking No.` + `SCAC`. "
        "Upper 50/50: Left = `Shipper`, `Consignee`, `Notify Party`; Right = `Export References`, `Forwarding Agent`, `Notify2`, `Upper Origin`, `legal.upper_paragraphs`. "
        "2-row 4-col Route strip (`Pre-Carriage | Place of Receipt | Vessel / Voyage | Port of Loading` over `Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment | Service Mode`). "
        "Spacious open Cargo table. "
        "Footer 2-col: Left 52% = `Freight` table + `Freight Payable At` + `Originals` + `Place/Date of Issue` + `Shipped on Board`; Right 48% = `Line's Agent at POD` (`parties.delivery` or `Carrier Office`) above `Witness` + `Signature`.",
    ),
    # ---------------- BAHRI (2 — Container + Ro-Ro) ----------------
    LargeCarrierTemplateSpec(
        "c32_bahri_container_bl",
        "bahri",
        "container_bl",
        "bahri_container_bl",
        "ruled_grid",
        "upper_right",
        "MIDDLE-EAST NATIONAL LINER CONTAINER B/L ANATOMY (bold top-right status badge & wide `MULTIMODAL TRANSPORT` header): "
        "TOP HEADER: Left 48% bold Wordmark + `doc.disp_carrier` + HQ; Right 52% prominent `doc.status_badge` above bold `doc.title_text` + `NON NEGOTIABLE UNLESS CONSIGNED TO ORDER` (only if negotiable). "
        "UPPER 48/52 SPLIT: Left 48% stacks `Shipper` -> `Consignee` -> `Notify Party` (+ `Notify2`); "
        "Right 52% stacks: 2-col (`Booking No.` | `Bill of Lading No.` + `SCAC`), 2-col (`Forwarding Agent Name & Ref.` | `Shipper's Ref.` + `Upper Origin`), **`Carrier's Agent at Port of Discharge`** (`parties.delivery` or `Carrier Office`), and `legal.upper_paragraphs`. "
        "2-row 4-col Route grid (`Pre-Carriage | Place of Receipt | Ocean Vessel & Voyage | Port of Loading` over `Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment | Service Mode`). "
        "Ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `Originals` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    LargeCarrierTemplateSpec(
        "c33_bahri_roro_0ctr",
        "bahri",
        "roro_0ctr",
        "bahri_roro_numbered",
        "ruled_grid",
        "upper_right",
        "MIDDLE-EAST RO-RO LINER PARENTHESIZED-NUMBER B/L ANATOMY (top-center Title, top-right Wordmark, parenthesized box numbers `(1)..(8)`): "
        "TOP HEADER: Center bold `doc.title_text` + `doc.status_badge`; Far-right bold Carrier Wordmark + `doc.disp_carrier`. "
        "UPPER 52/48 SPLIT: Left 52% stacks `SHIPPER (1)` -> `CONSIGNEE (2)` -> `NOTIFY PARTY (3)` (+ `Notify2`); "
        "Right 48% stacks: 2-col (`BOOKING NO.` | `B/L NO.` + `SCAC`), `EXPORT REFERENCES (5)`, `FORWARDING AGENT-REFERENCES (6)`, `POINT OF ORIGIN (7)` (`route.goods_origin_name`), and **`CARRIER'S AGENT AT PORT OF DISCHARGE AND TELEPHONE NO. (8)`** (`parties.delivery` or `Carrier Office`!). "
        "2-row 4-col Route grid (`PRE-CARRIAGE BY | PLACE OF RECEIPT | VESSEL & VOYAGE | PORT OF LOADING` over `PORT OF DISCHARGE | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | SERVICE MODE`). "
        "Spacious Ro-Ro Cargo table (`flex: 1 0 auto`) + 2-col footer (`Freight` + `Freight Payable At` + `legal.upper_paragraphs` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- EVERGREEN (2) ----------------
    LargeCarrierTemplateSpec(
        "c34_evergreen_orig_bl",
        "evergreen",
        "orig_bl",
        "evergreen_parenthesized_bl",
        "ruled_grid",
        "upper_right",
        "TAIWANESE MAJOR LINER PARENTHESIZED-NUMBER ORIGINAL B/L ANATOMY (top-left wide bold Carrier Banner, top-right bold Title + status badge, `(2)..(8)` numbered boxes): "
        "TOP HEADER: Left 54% wide bold Carrier Wordmark + `doc.disp_carrier`; Right 46% bold `doc.title_text` + `doc.status_badge` + `doc.page_tag`. "
        "UPPER 54/46 SPLIT: Left 54% stacks `(2) Shipper (complete name and address)` -> `(3) Consignee` -> `(4) Notify Party` (+ `Notify2`); "
        "Right 46% stacks: `(5) B/L No. & Booking No.` (+ `SCAC`), `(6) Export References`, `(7) Forwarding Agent`, `(8) Point and Country of Origin / Domestic Routing / Agent at POD` (`route.goods_origin_name` + `parties.delivery` or `Carrier Office`) + `legal.upper_paragraphs`. "
        "2-row 4-col Route grid (`(9) Pre-Carriage by | (10) Place of Receipt | (11) Ocean Vessel & Voy. No. | (12) Port of Loading` over `(13) Port of Discharge | (14) {{ route.place_of_delivery.cap }} | Transshipment | Type of Movement`). "
        "Ruled Cargo table + 2-col footer (`Freight` table + `Freight Payable At` + `Originals` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` + `footer.corporate_lines` right).",
    ),
    LargeCarrierTemplateSpec(
        "c35_evergreen_waybill",
        "evergreen",
        "sea_waybill",
        "evergreen_semi_waybill",
        "semi_ruled",
        "footer_left",
        "TAIWANESE MAJOR LINER SEMI-RULED WAYBILL (parenthesized box numbers `(2)..(14)`, clean horizontal dividers): "
        "Top banner: Left wide bold Wordmark + `doc.disp_carrier`; Right bold `doc.title_text` + `doc.status_badge` + `B/L No.` + `Booking No.` + `SCAC`. "
        "Upper 53/47: Left = `(2) Shipper`, `(3) Consignee`, `(4) Notify Party`; Right = `(6) Export References`, `(7) Forwarding Agent`, `(8) Origin & Notify2`, `legal.upper_paragraphs`. "
        "2-row 4-col Route strip (`Pre-Carriage | Receipt | Vessel & Voyage | POL` over `POD | {{ route.place_of_delivery.cap }} | Transshipment | Service Mode`). "
        "Semi-ruled Cargo table + 2-col footer (`Delivery Agent` / `Carrier Office` + `Freight` + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- TARROS (2) ----------------
    LargeCarrierTemplateSpec(
        "c36_tarros_orig_bl",
        "tarros",
        "orig_bl",
        "tarros_italian_orig_bl",
        "ruled_grid",
        "footer_left",
        "ITALIAN MEDITERRANEAN LINER ORIGINAL B/L ANATOMY (distinctive right-aligned uppercase micro-captions in left 47% column + mid-right bold Carrier Banner & Website): "
        "UPPER 47/53 SPLIT: Left 47% stacks `SHIPPER` -> `CONSIGNEE OR ORDER` -> `NOTIFY PARTY / ADDRESS` (+ `Notify2`) with right-aligned micro-captions inside each box; "
        "Right 53% stacks: Top row = bold `doc.title_text` + `doc.status_badge` (left) | `B/L No.` + `Booking No.` + `SCAC` (right); "
        "Row 2 = `Export References` | `Forwarding Agent` + `Upper Origin`; "
        "Row 3 = prominent bold Carrier Wordmark + `doc.disp_carrier` + `doc.carrier_hq_line` + `footer.carrier_contact`; "
        "Row 4 = compact legal receipt prose (`legal.upper_paragraphs`). "
        "2-ROW 4-COL ROUTE GRID: Row 1 = `PRE-CARRIAGE` | `PLACE OF RECEIPT` | `VESSEL` | `VOYAGE NO.`; "
        "Row 2 = `PORT OF LOADING` | `PORT OF DISCHARGE` | `{{ route.place_of_delivery.cap }}` | `TRANSSHIPMENT`. "
        "Full-width ruled Cargo table + bottom 2-col footer: Left 48% = `Agent at Port of Discharge` (`parties.delivery` or `Carrier Office`) + `Freight` block + `Freight Payable At`; "
        "Right 52% = `{{ footer.originals_cap }}` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature`.",
    ),
    LargeCarrierTemplateSpec(
        "c37_tarros_agency_waybill",
        "tarros",
        "agency_waybill",
        "tarros_med_semi",
        "semi_ruled",
        "upper_right",
        "MEDITERRANEAN SHORT-SEA LINER SEMI-RULED WAYBILL (clean Italian/Mediterranean spacing): "
        "Top letterhead: Left Wordmark + `doc.disp_carrier` + HQ; Right Title + `doc.status_badge` + `B/L No.` + `Booking No.` + `SCAC`. "
        "Upper 48/52: Left = `SHIPPER`, `CONSIGNEE`, `NOTIFY PARTY`; Right = `Export References`, `Forwarding Agent`, `POD AGENT` (`parties.delivery` or `Carrier Office`), `Notify2` + `Upper Origin` + `Upper Legal`. "
        "2-row 4-col Route strip (`PRE-CARRIAGE | PLACE OF RECEIPT | VESSEL & VOYAGE | POL` over `POD | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | SERVICE MODE`). "
        "Semi-ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- EMIRATES SHIPPING LINE (1) ----------------
    LargeCarrierTemplateSpec(
        "c38_emirates_orig_bl",
        "emirates",
        "orig_bl",
        "emirates_centered_bl",
        "ruled_grid",
        "upper_right",
        "UAE-DUBAI CENTERED-LETTERHEAD LINER B/L ANATOMY: "
        "TOP HEADER: Full-width centered bold Carrier Name (`doc.disp_carrier` + `doc.wordmark_text`) directly over centered uppercase `doc.title_text` + `FOR PORT TO PORT AND INTERMODAL SHIPMENT` + `doc.status_badge`. "
        "UPPER 53/47 SPLIT: Left 53% stacks `SHIPPER (NAME AND FULL ADDRESS)` -> `CONSIGNEE (NAME AND FULL ADDRESS)` -> `NOTIFY (NAME AND ADDRESS)` (+ `Notify2`); "
        "Right 47% stacks: 2-col (`BOOKING NO` | `B/L NO` + `SCAC`), `EXPORT REFERENCES`, `FORWARDING AGENT - REFERENCES`, **`AGENT AT PORT OF DISCHARGE`** (`parties.delivery` or `Carrier Office`) + `Upper Origin`, and `legal.upper_paragraphs`. "
        "2-ROW 4-COL ROUTE GRID: Row 1 = `PRE-CARRIAGE BY` | `PLACE OF RECEIPT BY PRECARRIER(*)` | `VESSEL (vessel/voyage/leg)` | `PORT OF LOADING`; "
        "Row 2 = `PORT OF DISCHARGE` | `{{ route.place_of_delivery.cap }}` | `TRANSSHIPMENT` | `SERVICE MODE`. "
        "Full-width ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `Originals` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` + `footer.corporate_lines` right).",
    ),
    # ---------------- SEA LEAD (2) ----------------
    LargeCarrierTemplateSpec(
        "c39_sealead_orig_bl",
        "sea_lead",
        "orig_bl",
        "sealead_right_banner_bl",
        "ruled_grid",
        "upper_right",
        "SINGAPORE-DUBAI LINER RIGHT-BANNER B/L ANATOMY (top-right `Page 1 of N`, right-half Carrier Banner & Title stacked above Booking/Export Refs): "
        "UPPER 50/50 SPLIT: Left 50% stacks `SHIPPER (NAME AND FULL ADDRESS)` -> `CONSIGNEE (NAME AND FULL ADDRESS)` -> `NOTIFY (NAME AND FULL ADDRESS)` (+ `Notify2`); "
        "Right 50% stacks: Top far-right `doc.page_tag`, bold centered Carrier Wordmark + `doc.disp_carrier` over `doc.title_text` + `doc.status_badge`, then 2-col (`BOOKING NO.` | `B/L NO.` + `SCAC`), `EXPORT REFERENCES` | `Forwarding Agent`, **`DELIVERY AGENT / AGENT AT POD`** (`parties.delivery` or `Carrier Office`) + `Upper Origin`, and `legal.upper_paragraphs`. "
        "2-row 4-col Route grid (`PRE-CARRIAGE BY | PLACE OF RECEIPT BY PRECARRIER (*) | VESSEL / VOYAGE | PORT OF LOADING` over `PORT OF DISCHARGE | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | SERVICE MODE`). "
        "Ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `Originals` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    LargeCarrierTemplateSpec(
        "c40_sealead_waybill",
        "sea_lead",
        "sea_waybill",
        "sealead_semi_waybill",
        "semi_ruled",
        "footer_left",
        "SINGAPORE-DUBAI LINER SEMI-RULED WAYBILL (top-right `Page` + Carrier Banner + Title): "
        "Left 50% = `SHIPPER`, `CONSIGNEE`, `NOTIFY` (+ `Notify2`); Right 50% = `doc.page_tag`, bold Wordmark + `doc.disp_carrier` + `doc.title_text` + `doc.status_badge`, `BOOKING NO. | WAYBILL / B/L NO. | SCAC`, `EXPORT REFERENCES`, `Forwarding Agent`, `Upper Origin`, `legal.upper_paragraphs`. "
        "2-row 4-col Route strip (`PRE-CARRIAGE | PLACE OF RECEIPT | VESSEL & VOYAGE | POL` over `POD | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | SERVICE MODE`). "
        "Semi-ruled Cargo table + 2-col footer (`Delivery Agent` / `Carrier Office` + `Freight` + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- TRANSMAR (1) ----------------
    LargeCarrierTemplateSpec(
        "c41_transmar_orig_bl",
        "transmar",
        "orig_bl",
        "transmar_redsea_bl",
        "ruled_grid",
        "upper_right",
        "RED-SEA / MENA REGIONAL LINER B/L ANATOMY (left `Consignor/Shipper` -> `Consignee` -> `Notify`, prominent mid-right Carrier Legal Name + Contact): "
        "UPPER 46/54 SPLIT: Left 46% stacks `Consignor / Shipper` -> `Consignee` -> `Notify` (+ `Notify2`); "
        "Right 54% stacks: Top 2-col (`doc.title_text` + `doc.status_badge` | `B/L No.` + `Booking No.` + `SCAC`), bold Carrier Wordmark + legal name (`doc.disp_carrier`) + `doc.carrier_hq_line` + `footer.carrier_contact`, `Export References` | `Forwarding Agent`, and **`Agent at Port of Discharge`** (`parties.delivery` or `Carrier Office`) + `Upper Origin`. "
        "2-ROW 4-COL ROUTE GRID: Row 1 = `Pre-Carriage` | `Place of Receipt *` | `Ocean Vessel` + `Voyage` | `Port of Loading`; "
        "Row 2 = `Port of Discharge` | `{{ route.place_of_delivery.cap }}` | `Transshipment` | `Service Mode`. "
        "Ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `legal.upper_paragraphs` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- DSV BIMCO COMBICONWAYBILL (1) ----------------
    LargeCarrierTemplateSpec(
        "c42_dsv_combicon_waybill",
        "dsv",
        "combiconwaybill",
        "bimco_combicon_waybill",
        "ruled_grid",
        "upper_right",
        "BIMCO COMBICONBILL / COMBICONWAYBILL NORDIC NVOCC ANATOMY (iconic BIMCO 2-col upper split with `Based on BIMCO COMBICON` subtitle and prominent mid-right Carrier block): "
        "UPPER 48/52 SPLIT: Left 48% stacks `Shipper` -> `Consigned to` (`parties.consignee`) -> `Notify party / address` (+ `Notify2`); "
        "Right 52% stacks: Top 2-col (`doc.status_badge` | `B/L or Waybill No.` + `Booking No.` + `SCAC`), bold `doc.title_text` + `Based on BIMCO COMBICON` micro-subtitle, prominent Carrier Wordmark + legal name (`doc.disp_carrier`) + HQ, `Export References` | `Forwarding Agent`, and **`Delivery Agent / Agent at POD`** (`parties.delivery` or `Carrier Office`) + `Upper Origin`. "
        "CLASSIC BIMCO 2-ROW ROUTE GRID: Row 1 = `Pre-carriage by` | `Place of Receipt` | `Ocean Vessel` + `Voyage`; "
        "Row 2 = `Port of loading` | `Port of discharge` | `{{ route.place_of_delivery.cap }}` (+ `Transshipment`). "
        "Clean BIMCO Cargo table (minimal vertical hairlines, crisp bottom total). "
        "BIMCO 2-COL FOOTER: Left 48% = `Freight` table + `Freight payable at` + `legal.upper_paragraphs`; Right 52% = `{{ footer.originals_cap }}` + `Place and date of issue` (`footer.place_of_issue_str` / `footer.issue_date_str`) + `Shipped on Board` + `Witness` + `Signature` + `footer.corporate_lines`.",
    ),
    # ---------------- PIL (1) ----------------
    LargeCarrierTemplateSpec(
        "c43_pil_orig_bl",
        "pil",
        "orig_bl",
        "pil_right_route_bl",
        "ruled_grid",
        "footer_left",
        "SINGAPORE LINER EMBEDDED-RIGHT-ROUTE B/L ANATOMY (iconic layout where Place of Receipt, Vessel/Voyage, POL, POD, and Place of Delivery sit in a 2-col sub-grid inside the RIGHT upper column beside Consignee/Notify!): "
        "TOP HEADER: Left 28% large bold Wordmark + `doc.disp_carrier`; Right 72% centered bold `doc.title_text` + `PORT-TO-PORT OR COMBINED TRANSPORT` + `doc.status_badge`. "
        "UPPER 46/54 SPLIT: Left 46% stacks `Shipper:` -> `Consignee:` -> `Notify Party:` (+ `Notify2`) -> `Forwarding Agent:`; "
        "Right 54% stacks: Top row = `Bill of Lading No.` + `doc.bl_num` + `SCAC`, Row 2 = `Booking No.` | `Export Reference:`, "
        "**EMBEDDED 2-COL ROUTE SUB-GRID** (`Pre-Carriage:` | `Place of Receipt:`, `Vessel/Voyage Number:` | `Port of Loading:`, `Port of Discharge:` | `{{ route.place_of_delivery.cap }}`), plus `Transshipment` + `Upper Origin`! "
        "Full-width ruled Cargo table (`cargo.hdr_cols` / `cargo.col_specs`). "
        "FOOTER 2-COL: Left 48% = `Delivery Agent` (or `Carrier Office`) + `Freight` table + `Freight Payable At`; Right 52% = `Originals` + `Place/Date of Issue` + `Shipped on Board` + `legal.upper_paragraphs` + `Witness` + `Signature`.",
    ),
    # ---------------- ARKAS (1) ----------------
    LargeCarrierTemplateSpec(
        "c44_arkas_orig_bl",
        "arkas",
        "orig_bl",
        "arkas_med_orig_bl",
        "ruled_grid",
        "footer_left",
        "MEDITERRANEAN LINER DUAL-LOGO ORIGINAL B/L ANATOMY (top-left bold Wordmark, top-right bold Title, mid-right secondary Carrier Legal Name + Contact + Receipt clause): "
        "TOP HEADER: Left 38% bold Wordmark; Right 62% bold `doc.title_text` + `FOR COMBINED TRANSPORT SHIPMENT OR PORT TO PORT SHIPMENT` + `doc.status_badge`. "
        "UPPER 51/49 SPLIT: Left 51% stacks `Shipper (complete name and address)` -> `Consignee` -> `Notify Party` (+ `Notify2`); "
        "Right 49% stacks: 2-col (`B/L NO.` | `Booking No.` + `SCAC`), `Export References` | `Forwarding Agent`, bold mid-right Carrier Legal Name (`doc.disp_carrier`) + `doc.carrier_hq_line` + `footer.carrier_contact` + `Upper Origin`, and `RECEIVED by the Carrier...` (`legal.upper_paragraphs`). "
        "2-row 4-col Route grid (`Pre-Carriage | Place of Receipt | Vessel & Voyage | Port of Loading` over `Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment | Service Mode`). "
        "Ruled Cargo table + 2-col footer (`Delivery Agent` / `Carrier Office` + `Freight` + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- HMM (1) ----------------
    LargeCarrierTemplateSpec(
        "c45_hmm_orig_bl",
        "hmm",
        "orig_bl",
        "hmm_korean_orig_bl",
        "ruled_grid",
        "upper_right",
        "KOREAN GLOBAL LINER ORIGINAL B/L ANATOMY (top-center bold Title, top-right giant bold Wordmark, `Also Notify Party / Domestic Routing / Export Instructions` right-mid): "
        "TOP HEADER: Left 28% `doc.status_badge` + `doc.page_tag`; Center 44% bold `doc.title_text`; Right 28% giant bold Carrier Wordmark (`doc.wordmark_text`) + `doc.disp_carrier`. "
        "UPPER 47/53 SPLIT: Left 47% stacks `Shipper (Complete name and address)` -> `Consignee (Complete name and address)` -> `Notify Party (Complete name and address)`; "
        "Right 53% stacks: 2-col (`Booking No.` | `B/L No.` + `SCAC`), `Export References`, `Forwarding Agent References`, and `Also Notify Party / Domestic Routing / Export Instructions` (`parties.delivery` or `Carrier Office` + `Notify2` + `Upper Origin`!). "
        "2-row 4-col Route grid (`Pre-Carriage | Place of Receipt | Ocean Vessel & Voy. No. | Port of Loading` over `Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment | Type of Movement`). "
        "Ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `legal.upper_paragraphs` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- ZIM (1) ----------------
    LargeCarrierTemplateSpec(
        "c46_zim_orig_bl",
        "zim",
        "orig_bl",
        "zim_left_title_bl",
        "ruled_grid",
        "upper_right",
        "LEVANT-MEDITERRANEAN GLOBAL LINER B/L ANATOMY (distinctive TOP-LEFT bold Title & TOP-RIGHT bold Carrier Legal Name): "
        "TOP HEADER: Left 49% bold `doc.title_text` + `FOR PORT TO PORT OR COMBINED TRANSPORT` + `doc.status_badge`; Right 51% bold Carrier Wordmark + legal name (`doc.disp_carrier`) + `doc.carrier_hq_line`. "
        "UPPER 49/51 SPLIT: Left 49% stacks `SHIPPER (NAME & ADDRESS)` -> `CONSIGNEE (NAME & ADDRESS)` -> `NOTIFY PARTY` (+ `Notify2`); "
        "Right 51% stacks: 2-col (`BOOKING No.` | `BILL OF LADING No.` + `SCAC`), `EXPORT REFERENCES`, `FORWARDING AGENT F.M.C. No.`, `DELIVERY AGENT / POD AGENT` (`parties.delivery` or `Carrier Office`) + `Upper Origin`, and `legal.upper_paragraphs`. "
        "2-row 4-col Route grid (`PRE-CARRIAGE BY | PLACE OF RECEIPT | VESSEL & VOYAGE | PORT OF LOADING` over `PORT OF DISCHARGE | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | SERVICE MODE`). "
        "Ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `Originals` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
    # ---------------- OOCL (1) ----------------
    LargeCarrierTemplateSpec(
        "c47_oocl_orig_bl",
        "oocl",
        "orig_bl",
        "oocl_hk_orig_bl",
        "ruled_grid",
        "upper_right",
        "HONG KONG GLOBAL LINER ORIGINAL B/L ANATOMY (top-left wide Wordmark + full legal name, center status badge, far-right bold Title): "
        "TOP HEADER: Left 52% bold Carrier Wordmark + legal name (`doc.disp_carrier`); Center 16% `doc.status_badge`; Right 32% right-aligned bold `doc.title_text` + `doc.page_tag`. "
        "UPPER 55/45 SPLIT: Left 55% stacks `SHIPPER (COMPLETE NAME AND ADDRESS)` -> `CONSIGNEE (COMPLETE NAME AND ADDRESS)` -> `NOTIFY PARTY` (+ `Notify2`); "
        "Right 45% stacks: 2-col (`BOOKING NO.` | `BILL OF LADING NO.` + `SCAC`), `EXPORT REFERENCES`, `FORWARDING AGENT-REFERENCES`, `DESTINATION AGENT` (`parties.delivery` or `Carrier Office`) + `Upper Origin`, and `legal.upper_paragraphs`. "
        "2-row 4-col Route grid (`PRE-CARRIAGE BY | PLACE OF RECEIPT | VESSEL & VOYAGE NO. | PORT OF LOADING` over `PORT OF DISCHARGE | {{ route.place_of_delivery.cap }} | TRANSSHIPMENT | SERVICE MODE`). "
        "Ruled Cargo table + 2-col footer (`Freight` + `Freight Payable At` + `Originals` left; `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` + `footer.corporate_lines` right).",
    ),
    # ---------------- WAN HAI (1) ----------------
    LargeCarrierTemplateSpec(
        "c48_wanhai_orig_bl",
        "wan_hai",
        "orig_bl",
        "wanhai_taiwan_bl",
        "ruled_grid",
        "footer_left",
        "INTRA-ASIA TAIWANESE LINER B/L ANATOMY (top-center wide `COMBINED TRANSPORT` title, mid-right bold Carrier & `Ocean Bill of Lading` block + dense right-mid receipt prose): "
        "TOP HEADER: Full-width centered bold `doc.title_text` + `doc.status_badge`. "
        "UPPER 52/48 SPLIT: Left 52% stacks `Shipper` -> `Consignee (If \"To Order\" so Indicate)` -> `Notify Party` (+ `Notify2`); "
        "Right 48% stacks: 2-col (`Booking No.` | `B/L No.` + `SCAC`), `Export References` | `Forwarding Agent`, bold mid-right Carrier Wordmark + `doc.disp_carrier` + HQ + `Upper Origin`, and dense right-mid `IN WITNESS WHEREOF / Receipt` prose (`legal.upper_paragraphs`). "
        "2-row 4-col Route grid (`Pre-Carriage by | Place of Receipt | Ocean Vessel & Voyage | Port of Loading` over `Port of Discharge | {{ route.place_of_delivery.cap }} | Transshipment | Service Mode`). "
        "Ruled Cargo table + 2-col footer (`Agent at Port of Discharge` [`parties.delivery` or `Carrier Office`] + `Freight` + `Freight Payable At` left; `Originals` + `Place/Date of Issue` + `Shipped on Board` + `Witness` + `Signature` right).",
    ),
)

# Assert every spec binds to a real carrier profile in LARGE_CARRIER_PROFILES at import time!
for _sp in LARGE_CARRIER_SPECS:
    if _sp.carrier_id not in LARGE_CARRIER_PROFILES:
        raise KeyError(f"Spec {_sp.template_id} references unknown carrier_id={_sp.carrier_id!r}")


async def run_phase_generate(args: argparse.Namespace) -> None:
    pool_root = Path(args.out_dir)
    cand_dir = pool_root / "candidates"
    scratch_dir = pool_root / "_scratch_validate"
    stress_dir = Path(args.stress_dir) if args.stress_dir else (pool_root / "stress_ocr_batch")
    stress_html_dir = stress_dir / "html"
    cand_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    stress_html_dir.mkdir(parents=True, exist_ok=True)

    pb = load_carrier_phrase_bank()
    bp = _make_standard_p0_blueprint()
    stress_cases = build_10_stress_scenarios(pb)

    only_ids = {s.strip() for s in str(args.only_ids or "").split(",") if s.strip()}
    active_specs = [s for s in LARGE_CARRIER_SPECS if (not only_ids or s.template_id in only_ids)]
    spec_by_id = {s.template_id: s for s in LARGE_CARRIER_SPECS}
    api_key = load_openrouter_api_key()

    to_generate: list[LargeCarrierTemplateSpec] = []
    ready_results: list[dict[str, Any]] = []
    for sp in active_specs:
        b = sp.to_template_brief()
        c_tpl = cand_dir / f"{sp.template_id}.html.j2"
        if c_tpl.exists() and (not args.force) and (not only_ids):
            src = c_tpl.read_text(encoding="utf-8")
            errs, rdocs = validate_template_html_fast(b, src, stress_cases, bp, pb, scratch_dir)
            if not errs:
                ready_results.append(
                    {
                        "template_id": sp.template_id,
                        "ok": True,
                        "attempts": 0,
                        "cost_usd": 0.0,
                        "source_j2": src,
                        "rendered_docs": rdocs,
                        "brief": b,
                    }
                )
                continue
        to_generate.append(sp)

    print(
        f"[R37 Large-Carrier Pool: Generate] cached_ok={len(ready_results)} | to_author={len(to_generate)} "
        f"| total_specs={len(LARGE_CARRIER_SPECS)} | model={args.model} reasoning={args.reasoning} conc={args.concurrency}",
        flush=True,
    )

    t0 = time.perf_counter()
    total_cost = 0.0
    if to_generate:
        sem = asyncio.Semaphore(args.concurrency)
        async with httpx.AsyncClient() as client:
            tasks = [
                _author_one_template_async(
                    client,
                    sem,
                    sp.to_template_brief(),
                    stress_cases,
                    bp,
                    pb,
                    scratch_dir,
                    api_key=api_key,
                    model=args.model,
                    reasoning_effort=args.reasoning,
                    max_retries=args.max_retries,
                )
                for sp in to_generate
            ]
            for coro in asyncio.as_completed(tasks):
                res = await coro
                total_cost += float(res.get("cost_usd") or 0.0)
                tid = res["template_id"]
                sp = spec_by_id[tid]
                if res["ok"]:
                    (cand_dir / f"{tid}.html.j2").write_text(res["source_j2"], encoding="utf-8")
                    meta_obj = {
                        "template_id": tid,
                        "carrier_id": sp.carrier_id,
                        "carrier_variant": sp.carrier_variant,
                        "archetype": sp.archetype,
                        "form_style": sp.form_style,
                        "da_zone": sp.da_zone,
                        "weight": 1.0,
                        "validated": False,
                        "author_model": args.model,
                        "pool_kind": "large_carrier",
                    }
                    (cand_dir / f"{tid}.meta.json").write_text(json.dumps(meta_obj, indent=2), encoding="utf-8")
                    ready_results.append(res)
                    print(
                        f"  [PASS HTML 10/10] {tid:36s} ({sp.carrier_id:11s}) | att={res['attempts']} | ${res['cost_usd']:.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [FAIL HTML]       {tid:36s} ({sp.carrier_id:11s}) | att={res['attempts']} | {res['errors'][:2]}",
                        flush=True,
                    )

    # Rebuild complete 10-scenario stress OCR manifest across ALL passing candidates
    all_passing: list[tuple[LargeCarrierTemplateSpec, list[tuple[dict[str, Any], str, dict[str, Any]]]]] = []
    ready_by_id = {r["template_id"]: r for r in ready_results if r["ok"]}
    for sp in LARGE_CARRIER_SPECS:
        if sp.template_id in ready_by_id:
            all_passing.append((sp, ready_by_id[sp.template_id]["rendered_docs"]))
            continue
        c_tpl = cand_dir / f"{sp.template_id}.html.j2"
        if c_tpl.exists():
            errs, rdocs = validate_template_html_fast(
                sp.to_template_brief(), c_tpl.read_text(encoding="utf-8"), stress_cases, bp, pb, scratch_dir
            )
            if not errs:
                all_passing.append((sp, rdocs))

    manifest_rows: list[dict[str, Any]] = []
    for sp, rdocs in all_passing:
        for case, html_str, html_meta in rdocs:
            doc_id = f"{sp.template_id}__s{case['stress_idx']:02d}"
            (stress_html_dir / f"{doc_id}.html").write_text(html_str, encoding="utf-8")
            manifest_rows.append(
                {
                    "documentId": doc_id,
                    "seed": case["seed"],
                    "html_rel": f"html/{doc_id}.html",
                    "render_meta": case["render_meta"],
                    "html_meta": {
                        **html_meta,
                        "candidate_template_id": sp.template_id,
                        "carrier_id": sp.carrier_id,
                        "carrier_variant": sp.carrier_variant,
                        "stress_idx": case["stress_idx"],
                    },
                    "target": case["scenario"]["target"],
                }
            )

    (stress_dir / "batch_manifest.json").write_text(
        json.dumps(
            {
                "n_docs": len(manifest_rows),
                "total_pages": len(manifest_rows),
                "base_seed": 370100,
                "documents": manifest_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    shutil.rmtree(scratch_dir, ignore_errors=True)
    print(
        f"[DONE Generate R37 Large-Carrier in {time.perf_counter() - t0:.1f}s] "
        f"passing_candidates={len(all_passing)}/{len(LARGE_CARRIER_SPECS)} "
        f"| stress_docs={len(manifest_rows)} | total_api_cost=${total_cost:.4f} -> {stress_dir}",
        flush=True,
    )


def run_phase_select(args: argparse.Namespace) -> None:
    pool_root = Path(args.out_dir)
    cand_dir = pool_root / "candidates"
    val_dir = pool_root / "validated"
    prev_dir = pool_root / "previews"
    stress_dir = Path(args.stress_dir) if args.stress_dir else (pool_root / "stress_ocr_batch")
    rec_path = stress_dir / "batch_records.jsonl"
    if not rec_path.exists():
        raise FileNotFoundError(f"Missing GPU OCR output {rec_path}; run --phase ocr in WSL first.")

    spec_by_id = {s.template_id: s for s in LARGE_CARRIER_SPECS}
    by_tpl: dict[str, list[dict[str, Any]]] = {}
    with rec_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            did = str(rec.get("documentId") or "")
            tid = did.rsplit("__s", 1)[0]
            by_tpl.setdefault(tid, []).append(rec)

    survivors: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    print(
        f"=== R37 LARGE-CARRIER POST-OCR STRICT GATE ({len(by_tpl)} candidates x 10 stress docs) ===",
        flush=True,
    )
    for tid in sorted(by_tpl.keys()):
        recs = sorted(by_tpl[tid], key=lambda r: str(r.get("documentId") or ""))
        fails: list[str] = []
        tot_p = tot_c = 0
        reg_counts: list[int] = []
        max_y2s: list[float] = []

        if len(recs) != 10:
            fails.append(f"expected 10 stress docs, got {len(recs)}")

        for rec in recs:
            did = str(rec.get("documentId") or "")
            s_tag = did.rsplit("__", 1)[-1]
            pgs_raw = rec.get("pages") or []
            if len(pgs_raw) != 1:
                fails.append(f"{s_tag}: multi-page overflow ({len(pgs_raw)} pages)")
                continue

            g0 = _audit_gate0_r35(rec)
            tot_p += int(g0["passed"])
            tot_c += int(g0["total"])
            if g0["passed"] != g0["total"]:
                missed = g0.get("missed") or g0.get("failed") or g0.get("missing") or []
                fails.append(f"{s_tag}: Gate-0 missed {missed[:3]}")

            pgs = pages_from_record(rec)
            va = audit_r35_verbatim_and_contradictions(rec["target"], pgs)
            contrs = va if isinstance(va, list) else (va.get("contradictions") or [])
            if contrs:
                fails.append(f"{s_tag}: contradictions={contrs[:2]}")

            all_txt = "\n".join(rg.text for pg in pgs for rg in pg.regions)
            all_u = " ".join(all_txt.upper().split())
            da = ((rec.get("target") or {}).get("parties") or {}).get("deliveryAgent")
            if da and da.get("name"):
                da_nm = str(da["name"]).strip().upper()
                # Check first 2 words (or 14 chars) so multi-column OCR interleaving across wrapped DA lines never false-rejects
                da_words = da_nm.split()
                probe = " ".join(da_words[:2]) if len(da_words) >= 2 and len(" ".join(da_words[:2])) >= 7 else da_nm[:14]
                occ = all_u.count(probe)
                if occ == 0:
                    fails.append(f"{s_tag}: deliveryAgent missing in OCR ({probe!r})")
                elif occ >= 2:
                    fails.append(f"{s_tag}: deliveryAgent double-printed ({occ}x) in OCR")
            if (rec.get("target") or {}).get("documentType") == "SEA_WAYBILL":
                hm = rec.get("html_meta") or {}
                if s_tag == "s03" and hm.get("bare_waybill") and "SEA WAYBILL" in all_u:
                    fails.append(f"{s_tag}: bare WAYBILL leaked 'SEA WAYBILL' in OCR")
            # Check banned crutch phrases ONLY on the template source (dynamic `footer.originals_cap`
            # legitimately draws "NO. OF ORIGINAL B(S)/L" at 2% weight in `html_realizer.py`!).
            tpl_src_path = cand_dir / f"{tid}.html.j2"
            if tpl_src_path.is_file():
                tpl_src = tpl_src_path.read_text(encoding="utf-8")
                for cname, cpat in _BANNED_CRUTCH_PATTERNS:
                    if cpat.search(tpl_src):
                        fails.append(f"{s_tag}: template hardcodes banned crutch tell {cname!r}")

            f26, _fp174 = extract_spatial_audit_features(rec)
            reg_counts.append(int(f26[2]))
            max_y2s.append(float(f26[22]))

        mean_regs = float(np.mean(reg_counts)) if reg_counts else 0.0
        peak_y2 = float(np.max(max_y2s)) if max_y2s else 1.0
        if mean_regs < 36.0:
            fails.append(f"collapsed page density mean regions_p0={mean_regs:.1f} < 36")

        sp = spec_by_id.get(tid)
        row_info = {
            "template_id": tid,
            "carrier_id": sp.carrier_id if sp else "unknown",
            "carrier_variant": sp.carrier_variant if sp else "unknown",
            "passed_leaves": tot_p,
            "total_leaves": tot_c,
            "leaf_pct": round(100.0 * tot_p / max(tot_c, 1), 3),
            "mean_regions_p0": round(mean_regs, 1),
            "max_y2": round(peak_y2, 4),
            "fails": fails,
        }
        if not fails:
            survivors.append(row_info)
            print(
                f"  [PASS OCR 10/10] {tid:36s} ({row_info['carrier_id']:11s}) | leaves={tot_p}/{tot_c} (100.0%) | reg_p0={mean_regs:5.1f} | max_y2={peak_y2:.3f}",
                flush=True,
            )
        else:
            rejected.append(row_info)
            print(
                f"  [REJECT OCR]     {tid:36s} ({row_info['carrier_id']:11s}) | leaves={tot_p}/{tot_c} ({row_info['leaf_pct']:.2f}%) | {fails[:2]}",
                flush=True,
            )

    # Promote ALL 100%-Gate-0 passing carrier templates (preserve carrier variant coverage — no cosine dropping!)
    val_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    for old_f in val_dir.glob("*"):
        old_f.unlink()

    ocr_prev_dir = stress_dir / "previews"
    for item in survivors:
        tid = item["template_id"]
        sp = spec_by_id[tid]
        shutil.copy2(cand_dir / f"{tid}.html.j2", val_dir / f"{tid}.html.j2")
        meta_src = json.loads((cand_dir / f"{tid}.meta.json").read_text(encoding="utf-8"))
        meta_src.update(
            {
                "carrier_id": sp.carrier_id,
                "carrier_variant": sp.carrier_variant,
                "archetype": sp.archetype,
                "form_style": sp.form_style,
                "da_zone": sp.da_zone,
                "validated": True,
                "stress_leaf_pct": item["leaf_pct"],
                "stress_mean_regions_p0": item["mean_regions_p0"],
                "stress_max_y2": item["max_y2"],
            }
        )
        (val_dir / f"{tid}.meta.json").write_text(json.dumps(meta_src, indent=2), encoding="utf-8")
        for p_cand in sorted(ocr_prev_dir.glob(f"{tid}__s*_p0_ocr.png")):
            shutil.copy2(p_cand, prev_dir / f"{tid}_p0_ocr.png")
            break

    carriers_covered = sorted({s["carrier_id"] for s in survivors})
    carriers_missing = sorted(set(LARGE_CARRIER_PROFILES.keys()) - set(carriers_covered))
    report = {
        "n_specs": len(LARGE_CARRIER_SPECS),
        "n_candidates_tested": len(by_tpl),
        "n_promoted_validated": len(survivors),
        "n_carriers_covered": len(carriers_covered),
        "carriers_covered": carriers_covered,
        "carriers_missing": carriers_missing,
        "selected": survivors,
        "rejected": rejected,
    }
    (pool_root / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    clear_jinja_template_pool_cache()
    print(
        f"\n[DONE Select R37 Large-Carrier] Promoted={len(survivors)}/{len(by_tpl)} | "
        f"Carriers covered={len(carriers_covered)}/{len(LARGE_CARRIER_PROFILES)} (missing={carriers_missing}) -> {val_dir}",
        flush=True,
    )
    if rejected:
        print(f"  Rejected IDs: {','.join(r['template_id'] for r in rejected)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Compile & stress-validate R37 Large-Carrier Jinja2 template pool.")
    ap.add_argument("--phase", choices=("generate", "select"), required=True)
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_LC_POOL_ROOT))
    ap.add_argument("--stress-dir", type=str, default="")
    ap.add_argument("--model", type=str, default="anthropic/claude-haiku-5.5")
    ap.add_argument("--reasoning", type=str, default="medium")
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--only-ids", type=str, default="")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.phase == "generate":
        asyncio.run(run_phase_generate(args))
    else:
        run_phase_select(args)


if __name__ == "__main__":
    main()
