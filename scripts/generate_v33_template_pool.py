"""Offline Donor-Free Jinja2 B/L Template Library Generator & Automated Stress-Test Validator (v33).

Authors genuinely orthogonal maritime Bill of Lading Jinja2 `.html.j2` templates from
abstract structural layout briefs (100% donor-free — zero real PDFs or real carrier forms!),
validates every candidate on 10 deterministic adversarial stress scenarios (fast HTML gate +
real Headless Chromium -> PDF -> GPU PP-OCRv6 Gate-0 100.0% leaf survival + 1-page strictness +
0 contradictions + 0 double-printed DA + 174-D LayoutFP pairwise novelty filtering), and
promotes surviving validated templates to `data/synthesis/v33_template_pool/validated/`.

Usage:
  1. Generate candidates + build stress OCR batch (Windows, network required for OpenRouter):
       python scripts/generate_v33_template_pool.py --phase generate
  2. Run production GPU PP-OCRv6 on the stress batch (WSL GPU):
       python scripts/run_pillar1_validation_batch.py --phase ocr \
         --out-dir data/synthesis/v33_template_pool/stress_ocr_batch --device gpu:0 --n-workers 2 --preview-limit 35
  3. Post-OCR Gate-0 + 174-D LayoutFP novelty selection & promotion (Windows):
       python scripts/generate_v33_template_pool.py --phase select --target-count 24
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import html as html_lib
import json
import random
import re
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
from document_ocr.synthesis.direct_layout.engines.flow_template_compiler import (  # noqa: E402
    FlowCompiledBrief,
    compile_blueprint_to_brief,
    select_diverse_flow_blueprints,
)
from document_ocr.synthesis.direct_layout.engines.jinja_template_engine import (  # noqa: E402
    DEFAULT_TEMPLATE_POOL_DIR,
    clear_jinja_template_pool_cache,
)
from document_ocr.synthesis.direct_layout.html_realizer import (  # noqa: E402
    THEMES,
    compile_flow_document_to_html,
    load_carrier_phrase_bank,
)
from document_ocr.synthesis.direct_layout.macro_layout.schema import (  # noqa: E402
    FINE_SLOT_NAMES,
    MACRO_ZONE_NAMES,
    AuxLayoutSlots,
    CargoColumnSubGrid,
    LayoutCondition,
    MacroLayoutBlueprint,
    MacroZoneBox,
    RowSharingHints,
)
from document_ocr.synthesis.direct_layout.post_ocr_align import (  # noqa: E402
    audit_r35_verbatim_and_contradictions,
)
from document_ocr.synthesis.direct_layout.r35_llm_linguistics import (  # noqa: E402
    OPENROUTER_CHAT_URL,
    _FORBIDDEN_BRAND_PATTERNS,
    load_openrouter_api_key,
)
from document_ocr.synthesis.direct_layout.r35_scenario_sampler import (  # noqa: E402
    compute_imo_check_digit,
    compute_iso6346_check_digit,
    sample_r35_document_spec,
)
from document_ocr.synthesis.direct_layout.realism_audit import (  # noqa: E402
    extract_spatial_audit_features,
)
from document_ocr.synthesis.evidence.fit import fit_rejection  # noqa: E402
from run_pillar1_validation_batch import S1_CKPT, _audit_gate0_r35  # noqa: E402

DEFAULT_POOL_ROOT = DEFAULT_TEMPLATE_POOL_DIR.parent

_BANNED_CRUTCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OCEAN FREIGHT AS ARRANGED", re.compile(r"OCEAN\s+FREIGHT\s+AS\s+ARRANGED", re.I)),
    ("AS ARRANGED", re.compile(r"\bAS\s+ARRANGED\b", re.I)),
    ("BOOKING / EXPORT REFERENCES", re.compile(r"BOOKING\s*/\s*EXPORT\s+REFERENCES", re.I)),
    ("SHIPPER / EXPORTER", re.compile(r"SHIPPER\s*/\s*EXPORTER", re.I)),
    ("PORT OF SHIPMENT", re.compile(r"\bPORT\s+OF\s+SHIPMENT\b", re.I)),
    ("NO. OF ORIGINAL B(S)/L", re.compile(r"NO\.?\s+OF\s+ORIGINAL\s+B\(S\)/L", re.I)),
)

_FORBIDDEN_CSS_RE = re.compile(
    r"(?:@page\b|position\s*:\s*fixed\b|page-break-(?:before|after)\s*:\s*always\b|break-(?:before|after)\s*:\s*page\b)",
    re.I,
)


@dataclass(frozen=True, slots=True)
class TemplateBrief:
    template_id: str
    archetype: str
    form_style: str
    da_zone: str
    brief: str
    flow_compiled: bool = False
    flow_summary: dict[str, Any] | None = None


# 28 genuinely orthogonal structural B/L layout briefs (100% donor-free, covering distinct 174-D spatial clusters!)
TEMPLATE_BRIEFS: tuple[TemplateBrief, ...] = (
    TemplateBrief(
        "t01_fullwidth_letterhead_2col_parties",
        "euro_letterhead_2col",
        "semi_ruled",
        "footer_left",
        "FULL-WIDTH TOP LETTERHEAD (left: wordmark + carrier + HQ; center: bold title + badge; right: B/L No, Booking, Master/Orig B/L, SCAC, top-right voyage). "
        "Below header: SIDE-BY-SIDE 2-column party row (Shipper 50% LEFT | Consignee 50% RIGHT), then second 2-column row (Notify + Notify2 LEFT | Forwarding Agent + Export Refs + Upper Origin + Upper Legal RIGHT). "
        "Single-row 4-column Route ribbon (Pre-carriage/Receipt | Vessel/Voyage | POL | POD/Delivery + Transshipment). "
        "Clean horizontal-rules-only Cargo table (zero vertical lines, generous spacing). "
        "3-COLUMN FOOTER: Left (Freight table + Delivery Agent / Carrier Office) | Middle (Freight Payable At + Originals + Place/Date of Issue + Shipped on Board) | Right (Witness clause + Signature).",
    ),
    TemplateBrief(
        "t02_three_col_party_strip_erp",
        "modern_erp_3col_parties",
        "open_text",
        "mid_band",
        "MODERN BORDERLESS SAAS/ERP DIGITAL BILL: Clean minimal top bar (left: title + carrier subtitle + optional top-left voyage; right: pill/bordered B/L No + Booking + SCAC + page tag). "
        "3-COLUMN HORIZONTAL PARTY STRIP across full width (Shipper 34% | Consignee 33% | Notify 33%) with subtle accent top-border per card. "
        "MID-BAND HORIZONTAL METADATA STRIP (2-3 columns): Delivery Agent (or Carrier Office), Forwarding Agent, Notify2, Export Refs, Upper Origin, concise upper legal. "
        "Compact 6-item inline flex Route ribbon with bold uppercase micro-labels (no table grid). "
        "Borderless Cargo table with bold bottom header underline only. "
        "FULL-WIDTH STACKED FOOTER BANDS: Band 1 = Freight block + Freight Payable At; Band 2 = 4-col horizontal strip (Originals | Place/Date of Issue | Shipped on Board | Service Mode); Band 3 = 2-col (Witness + Corporate LEFT | Signature RIGHT).",
    ),
    TemplateBrief(
        "t03_inverted_right_parties_left_meta",
        "inverted_mediterranean_agency",
        "ruled_grid",
        "upper_left",
        "INVERTED LEFT/RIGHT STRUCTURE (authentic Mediterranean/Asian NVOCC layout): "
        "LEFT COLUMN (44% wide): Top Document Title + Carrier Wordmark + B/L No + Booking + Master/Orig B/L + SCAC + Export Refs + Delivery Agent (or Carrier Office) + Upper Origin + Upper Legal. "
        "RIGHT COLUMN (56% wide): Shipper stacked over Consignee stacked over Notify (+ Notify2 + Forwarding Agent). "
        "Full-width 2-row x 3-col Route grid (Row 1: Pre-carriage | Place of Receipt | Vessel & Voyage; Row 2: POL | POD | Place of Delivery + Transshipment). "
        "Classic full-bordered Cargo table. "
        "INVERTED FOOTER: Place/Date of Issue + Shipped on Board + Originals + Signature on the LEFT (48%), Freight table + Freight Payable At + Witness on the RIGHT (52%).",
    ),
    TemplateBrief(
        "t04_right_sidebar_route_and_refs",
        "right_sidebar_multimodal",
        "semi_ruled",
        "sidebar",
        "ASYMMETRIC LEFT-MAIN (64%) + RIGHT-SIDEBAR (36%) UPPER ZONE: "
        "Full-width slim top title bar (dark accent or thick underline, title left, B/L No + Booking + top voyage right). "
        "Left 64%: Stacked Shipper -> Consignee -> Notify -> Forwarding Agent (spacious horizontal width). "
        "Right 36% continuous vertical SIDEBAR: Export Refs, SCAC, Master/Orig B/L, Upper Origin, VERTICAL KEY-VALUE ROUTE LIST (Pre-Carriage, Receipt, Vessel, Voyage, POL, POD, Delivery, Transshipment), and Delivery Agent (or Carrier Office) at bottom of sidebar! "
        "Full-width Cargo table starts cleanly beneath the split zone. "
        "Clean 2-column footer (Left 58%: Freight table + Freight Summary + Lower clauses; Right 42%: Originals + Place/Date + SOB + Witness + Signature).",
    ),
    TemplateBrief(
        "t05_congenbill_serif_charter_open",
        "congenbill_serif_bulk",
        "open_text",
        "footer_right",
        "CLASSIC SERIF MARITIME CHARTER / BULK FORM (Liberation Serif / DejaVu Serif body + bold serif headings, heavy outer double border on header/cargo): "
        "Centered formal serif Title + Carrier banner at very top with B/L No boxed top-right and Reference/Booking top-left. "
        "Full-width stacked horizontal bands (each spanning 96-100% width with thin bottom hairlines): Shipper band, Consignee band, Notify (+ Notify2) band, compact 2-col Forwarding + Export Refs/Origin band. "
        "2-row clean serif Route strip (Vessel | Voyage | Pre-Carriage | Receipt on row 1; POL | POD | Delivery | Transshipment on row 2). "
        "Heavy outer-frame, OPEN-INTERIOR Cargo box (zero internal vertical borders, horizontal header rule only). "
        "Bottom formal execution block: Upper Legal + Witness prose across full width, then 2-col (Left: Freight block + Freight Summary + Originals + Place/Date + SOB; Right: Delivery Agent / Carrier Office stacked above formal Signature block).",
    ),
    TemplateBrief(
        "t06_monospace_dotmatrix_continuous",
        "dotmatrix_erp_monospace",
        "ruled_grid",
        "footer_left",
        "CONTINUOUS DOT-MATRIX / LEGACY ERP MONOSPACE FORM (Liberation Mono / Nimbus Mono everywhere, crisp 0.7px monochrome #222 grid, dashed inner dividers, high information density): "
        "Top split 58/42: Left = numbered 1. Shipper / 2. Consignee; Right = Monospace Title box + B/L No + Booking + SCAC + Export Refs + Forwarding Agent. "
        "Row 2 split 58/42: Left = 3. Notify Party (+ Notify2); Right = 2x2 micro-grid of Pre-Carriage, Place of Receipt, Vessel, Voyage. "
        "Row 3: 4-col Port Strip (POL | POD | Place of Delivery | Transshipment / Upper Origin). "
        "Monospace tabular Cargo table with dashed vertical column rules and explicit totals line. "
        "Compact 2-col footer: Left 52% (Freight table + Delivery Agent / Carrier Office); Right 48% (Freight Payable At | Originals on row 1; Place/Date | SOB on row 2; Witness + Signature below).",
    ),
    TemplateBrief(
        "t07_asian_compact_manifest_grid",
        "asian_compact_forwarder",
        "ruled_grid",
        "upper_right",
        "COMPACT EAST-ASIAN FORWARDER / NVOCC MANIFEST (tight clean padding, shaded light-gray caption bars, thin solid borders, crisp sans-serif): "
        "Top narrow accent header strip (Carrier + Wordmark left, Title center, B/L No right). "
        "Dense 2-col upper table (Left 48%: Shipper, Consignee, Notify; Right 52%: 2-col Booking/SCAC/Master/Orig + Export Refs, Delivery Agent or Carrier Office, Forwarding Agent, Notify2, Upper Origin, Upper Legal). "
        "Compact 3-col x 2-row Route table with shaded micro-headers (Vessel | Voyage | Pre-Carriage / POL | POD | Place of Receipt & Delivery + Transshipment). "
        "Full-bordered compact Cargo table. "
        "3-ROW STACKED FOOTER: Row 1 = 4-col strip (Freight Payable At | Originals | Place/Date of Issue | Shipped on Board); Row 2 = 2-col (Freight block 55% | Witness + Signature 45%).",
    ),
    TemplateBrief(
        "t08_scandinavian_minimal_whitespace",
        "nordic_minimal_digital",
        "open_text",
        "footer_left",
        "AIRY SCANDINAVIAN MINIMALIST DIGITAL WAYBILL (generous margins, zero outer page border, crisp thin gray bottom hairlines, accent-colored uppercase micro-captions, clean modern sans): "
        "Wide top letterhead: Left = Giant Wordmark + Carrier + HQ; Right = Right-aligned Title, bold B/L No, Booking, SCAC, Master/Orig B/L, top voyage. "
        "Two-column clean unboxed parties (Left 52%: Shipper + Notify; Right 48%: Consignee + Forwarding + Notify2 + Export Refs + Upper Origin). "
        "Clean 2-row 4-column unboxed Route section separated by 1.5px accent hairline top and bottom. "
        "Minimalist Cargo table (no vertical rules, soft light-tinted header bar, crisp typography). "
        "2-column airy footer: Left 48% (Freight Summary + Freight block + Delivery Agent / Carrier Office + Upper Legal); Right 52% (clean key-value rows for Originals, Place/Date, SOB + Signature line).",
    ),
    TemplateBrief(
        "t09_top_route_banner_cargo_first",
        "route_top_shipping_order",
        "semi_ruled",
        "mid_band",
        "ROUTE-HIGHLIGHTED MODERN CARRIER FORM: "
        "Top bar: Title + Carrier left (55%), B/L No + Booking + SCAC + Export Refs right (45%). "
        "IMMEDIATE HIGHLIGHTED ROUTE BANNER directly below header (tinted header_bg 4-col bar: Vessel/Voyage | POL | POD | Place of Delivery, with secondary micro-bar for Pre-Carriage, Receipt, Transshipment, Upper Origin)! "
        "Below Route: 2-column Party grid (Left: Shipper + Consignee; Right: Notify + Notify2 + Forwarding + Delivery Agent / Carrier Office + Upper Legal). "
        "Wide Cargo table with clean vertical hairlines. "
        "Inverted compact footer: Left 44% (Originals + Place/Date + SOB + Signature); Right 56% (Freight Summary + Freight block + Witness + Corporate).",
    ),
    TemplateBrief(
        "t10_classic_unlk_wide_left_60_40",
        "unlk_wide_left_6040",
        "ruled_grid",
        "upper_right",
        "ASYMMETRIC 60/40 CLASSIC UNLK LINER FORM (breaks 50/50 vertical gutter completely!): "
        "Left 60%: Shipper, Consignee, Notify stacked cleanly in wide horizontal boxes. "
        "Right 40%: Inverted-color Banner (Title + Carrier + Badge), B/L No stacked over Booking/Master/Orig/SCAC, Export Refs, Delivery Agent (or Carrier Office), Forwarding Agent, Upper Origin, Upper Legal. "
        "Asymmetric 2-row Route table matching the 60/40 vertical seam (Left 60% split 30/30 for Pre-Carriage|Receipt & Vessel|Voyage; Right 40% split 20/20 for POL|POD & Delivery|Transshipment). "
        "Standard ruled Cargo table. "
        "Asymmetric 62/38 Footer: Left 62% (Freight table + Freight Summary + Witness); Right 38% (stacked Originals -> Place/Date -> SOB -> Signature).",
    ),
    TemplateBrief(
        "t11_classic_unlk_narrow_left_40_60",
        "unlk_narrow_left_4060",
        "ruled_grid",
        "footer_right",
        "ASYMMETRIC 40/60 REVERSE-SPLIT LINER FORM (narrow 40% left party column, wide 60% right carrier/document column): "
        "Left 40%: Shipper, Consignee, Notify stacked cleanly. "
        "Right 60%: Bold full-width Carrier/Title block, 3-column metadata strip (B/L No | Booking | SCAC & Refs), side-by-side Forwarding Agent & Notify2/Upper Origin, spacious Upper Legal receipt notice. "
        "4-column balanced Route table (25/25/25/25). "
        "Ruled Cargo table with subtle tinted header. "
        "Footer split 42/58: Left 42% (Freight Payable At + Freight block + Originals + Place/Date + SOB); Right 58% (Delivery Agent / Carrier Office side-by-side with Witness + Signature).",
    ),
    TemplateBrief(
        "t12_european_multimodal_fbl_cards",
        "euro_fiata_cards",
        "semi_ruled",
        "footer_left",
        "EUROPEAN MULTIMODAL FORWARDER CARD LAYOUT (distinct rounded-corner 2px framed cards with 4px gutters between sections, clean sans-serif): "
        "Top row of 2 separate cards: Left card (58%) = Shipper; Right card (42%) = Title + Carrier + B/L No + Booking + SCAC + Export Refs. "
        "Second row of 2 separate cards: Left card (50%) = Consignee; Right card (50%) = Notify (+ Notify2) + Forwarding Agent + Upper Origin. "
        "Third standalone card: 2-row Route grid (Pre-Carriage | Receipt | Vessel | Voyage / POL | POD | Delivery | Transshipment). "
        "Fourth standalone framed Cargo card (no vertical cell borders, bold header bar). "
        "Bottom row of 3 separate cards: Card 1 (35%) = Freight Summary + Freight block + Delivery Agent / Carrier Office; Card 2 (30%) = Originals + Place/Date + SOB + Upper Legal; Card 3 (35%) = Witness + Signature.",
    ),
    TemplateBrief(
        "t13_gulf_agency_bilingual_header_grid",
        "gulf_maritime_agency",
        "ruled_grid",
        "mid_band",
        "MIDDLE-EAST / GULF PORT SHIPPING AGENCY FORM (bold accent top border, formal uppercase captions, structured double-rule header divider): "
        "Top full-width Agency Letterhead (Carrier Name + HQ centered, Wordmark left, Bold Title bar directly below spanning 100%, flanked by B/L No right and Booking/SCAC/Refs left). "
        "2-col Party grid (50/50): Row 1 = Shipper | Consignee; Row 2 = Notify (+ Notify2) | Delivery Agent (or Carrier Office) + Forwarding Agent. "
        "Compact 4-column single-row Route bar (Vessel/Voyage | POL | POD | Place of Delivery) + sub-bar (Pre-Carriage | Receipt | Transshipment | Upper Origin). "
        "Clean boxed Cargo table. "
        "2-col Footer: Left 50% (Freight table + Freight Summary + Upper Legal); Right 50% (Place/Date | SOB on top row; Originals | Signature on bottom row with Witness above).",
    ),
    TemplateBrief(
        "t14_two_by_two_party_quad_compact",
        "compact_quad_parties",
        "semi_ruled",
        "upper_right",
        "ULTRA-COMPACT 2x2 PARTY QUAD (pushes Cargo table high up to y~0.26, maximizing cargo breathing room!): "
        "Single slim top bar: Wordmark + Carrier + Title on left, B/L No + Booking + SCAC + top voyage on right. "
        "Compact 2x2 Party Quad (4 equal-width boxes): Top-Left = Shipper | Top-Right = Consignee | Bottom-Left = Notify (+ Notify2) | Bottom-Right = Delivery Agent (or Carrier Office) + Forwarding Agent. "
        "Single compact horizontal strip combining Export Refs, Upper Origin, and Route (Vessel/Voyage | POL | POD | Receipt/Delivery/Transshipment). "
        "Generous Cargo table occupying middle ~42% of page. "
        "Rich lower zone: Upper Legal + Lower Clauses strip, then full-width Freight block, then 3-col bottom bar (Freight Summary + Originals | Place/Date + SOB | Witness + Signature).",
    ),
    TemplateBrief(
        "t15_dark_header_modern_liner",
        "dark_banner_corporate_liner",
        "semi_ruled",
        "footer_left",
        "CORPORATE DARK-BANNER LINER BILL (solid dark accent_color full-width top banner with crisp white typography, sharp hairline gray grid below): "
        "Full-width dark banner: Left = bold white Wordmark + Carrier + HQ; Right = white Title + status badge + page tag. "
        "Slim light-tinted Reference Bar directly beneath banner (4 inline cells: B/L No | Booking No | SCAC / Master / Orig B/L | Export Refs & Service Mode). "
        "2-col Parties (Left 52%: Shipper stacked over Consignee; Right 48%: Notify stacked over Forwarding + Notify2 + Upper Origin + Upper Legal). "
        "Clean 2-row Route table (4 columns). "
        "Sharp corporate Cargo table with subtle dark accent top/bottom border. "
        "Split 2-col Footer (50/50): Left = Delivery Agent (or Carrier Office) stacked over Freight block; Right = 2x2 grid (Freight Payable At | Originals / Place & Date | SOB) stacked over Witness + Signature.",
    ),
    TemplateBrief(
        "t16_banded_description_liner",
        "banded_cargo_liner",
        "ruled_grid",
        "upper_right",
        "FULL-WIDTH BANDED CARGO LINER (classic multinational liner style where Cargo table renders clean horizontal bands + wide footer): "
        "Top 2-col UNLK (Left 52%: Shipper -> Consignee -> Notify; Right 48%: Title/Carrier + B/L & Booking + Delivery Agent / Carrier Office + Forwarding + Upper Origin + Upper Legal). "
        "Classic 2-row x 4-col Route grid (Pre-Carriage | Receipt | POL | Transshipment on Row 1; Vessel | Voyage | POD | Place of Delivery on Row 2). "
        "Cargo table rendered with distinct double horizontal borders around headers and explicit totals/disclaimer footer band. "
        "Full-width Freight Charges band spanning 100% width directly below cargo disclaimer, followed by a 3-column execution footer: Left (Freight Payable At + Originals + Corporate) | Center (Place/Date of Issue + SOB + Witness) | Right (Signature box).",
    ),
    TemplateBrief(
        "t17_left_rail_ids_wide_right_body",
        "left_id_rail_manifest",
        "semi_ruled",
        "sidebar",
        "LEFT METADATA RAIL (28% wide) + WIDE RIGHT PARTIES & ROUTE (72% wide) IN UPPER HALF: "
        "Top full-width slim bar with Carrier Wordmark + Title centered + top voyage. "
        "Left 28% vertical rail: B/L No (large bold), Booking No, Master/Orig B/L, SCAC, Export Refs, Service Mode, Upper Origin, Delivery Agent (or Carrier Office). "
        "Right 72% stacked blocks: Row 1 = Shipper (50%) | Consignee (50%); Row 2 = Notify (50%) | Forwarding + Notify2 + Upper Legal (50%); Row 3 = 4-col Route strip (Vessel/Voyage | POL | POD | Place of Delivery + Receipt/Pre-Carriage/Transshipment). "
        "Full-width Cargo table across 100%. "
        "Full-width 2-col bottom footer: Left 55% (Freight block + Freight Summary); Right 45% (Originals + Place/Date + SOB + Witness + Signature).",
    ),
    TemplateBrief(
        "t18_open_prose_forwarder_letter",
        "open_letter_forwarder",
        "open_text",
        "footer_right",
        "BORDERLESS COMMERCIAL LETTER-STYLE HOUSE B/L (zero table borders except a single horizontal divider under header and cargo header; clean typographic hierarchy like bespoke forwarder PDFs): "
        "Left-aligned Carrier letterhead + bold Document Title; right-aligned vertical metadata list (B/L No, Booking, SCAC, Master/Orig B/L, Export Refs, Page Tag). "
        "Indented key-value party stack (Shipper | Consignee side by side on top, Notify + Notify2 + Forwarding below with bold uppercase labels on the left). "
        "Borderless 2-column Route summary block (Left: Vessel, Voyage, Pre-Carriage, Receipt; Right: POL, POD, Place of Delivery, Transshipment, Upper Origin). "
        "Open-space Cargo columns with thin top/bottom hairlines only. "
        "Open 2-column footer: Left (Freight Summary + Freight block + Place/Date + SOB + Originals); Right (Delivery Agent / Carrier Office + Witness + Signature).",
    ),
    TemplateBrief(
        "t19_heavy_outer_box_numbered_unlk",
        "heavy_frame_numbered_unlk",
        "ruled_grid",
        "footer_left",
        "TRADITIONAL HEAVY-FRAMED NUMBERED MARITIME FORM (1.5px solid outer box frame around entire form, crisp numbered uppercase captions 1..12, dense legal authenticity): "
        "Top split 48/52: Left = Box 1 Shipper, Box 2 Consignee, Box 3 Notify; Right = Formal Carrier/Title Header, Box 4 B/L No & Booking, Box 5 Export Refs & SCAC & Forwarding, Box 6 Upper Origin & Upper Legal. "
        "Middle Route Strip: Box 7 Pre-Carriage | Box 8 Receipt | Box 9 Vessel & Voyage | Box 10 POL | Box 11 POD | Box 12 Place of Delivery (+ Transshipment). "
        "Full-grid Cargo table with thin vertical rules. "
        "Heavy-framed 2-col Footer (46/54): Left = Freight block + Delivery Agent (or Carrier Office); Right = 3 stacked rows (Freight Payable At | Originals, Place/Date | SOB, Witness + Signature).",
    ),
    TemplateBrief(
        "t20_split_top_banner_three_col_footer",
        "split_banner_3col_footer",
        "semi_ruled",
        "footer_right",
        "CLEAN SPLIT TOP BANNER + 3-COLUMN EXECUTION FOOTER: "
        "Top split: Left 40% = Large Carrier Wordmark + Name + HQ + top-left voyage; Center 30% = Centered Document Title + Badge; Right 30% = Boxed B/L No + Booking + Master/Orig + SCAC. "
        "2-col Parties (54/46): Left = Shipper -> Consignee -> Notify; Right = Forwarding + Notify2 + Export Refs + Upper Origin + Upper Legal (with light tinted background). "
        "3-col x 2-row Route grid (Vessel/Voyage | Pre-Carriage | Receipt on row 1; POL | POD | Place of Delivery + Transshipment on row 2). "
        "Clean Cargo table with shaded header row and subtle bottom rules. "
        "EQUAL 3-COLUMN FOOTER (34% | 33% | 33%): Col 1 = Freight block + Freight Summary; Col 2 = Originals + Place/Date + SOB + Witness; Col 3 = Delivery Agent (or Carrier Office) stacked over Signature.",
    ),
    TemplateBrief(
        "t21_serif_double_rule_european_liner",
        "serif_double_rule_liner",
        "semi_ruled",
        "upper_right",
        "CLASSIC EUROPEAN DOUBLE-RULE SERIF LINER (Liberation Serif captions & headings + crisp Liberation Sans data values, refined double-line section dividers): "
        "Top 2-col (50/50): Left = Shipper -> Consignee; Right = Formal Serif Title + Carrier + B/L No / Booking / SCAC + Delivery Agent (or Carrier Office). "
        "Mid row (50/50): Left = Notify (+ Notify2); Right = Forwarding Agent + Export Refs + Upper Origin + Upper Legal. "
        "Elegant 4-col Route table separated by double horizontal border. "
        "Crisp Cargo table with serif headers and sans-serif data columns. "
        "Bottom 2-col execution (55/45): Left = Freight block + Freight Summary + Corporate; Right = 3 separate inline metadata lines (Originals, Place of Issue, Date of Issue / SOB) + Witness + Signature.",
    ),
    TemplateBrief(
        "t22_high_density_tabular_manifest",
        "dense_tabular_manifest",
        "ruled_grid",
        "mid_band",
        "HIGH-DENSITY TABULAR SHIPPING MANIFEST (tight 1px padding, crisp small headers, compact 2-line metadata strips, designed to resemble dense multi-container customs manifests): "
        "Full-width compact header strip (Carrier + Title left, B/L + Booking + Master/Orig + SCAC + Export Refs in 3 mini-cells right). "
        "Dense 3-column Party Row (Shipper 34% | Consignee 33% | Notify 33%) + compact 3-column Auxiliary Row (Delivery Agent / Carrier Office 34% | Forwarding + Notify2 33% | Upper Origin + Upper Legal 33%). "
        "Single-row 6-column ultra-compact Route grid (Pre-Carriage | Receipt | Vessel/Voyage | POL | POD | Delivery + Transshipment). "
        "Full-grid Cargo table with explicit column dividers and bold totals bar. "
        "Compact 2-row Footer: Row 1 = full-width Freight table; Row 2 = 4-col strip (Freight Payable At | Originals | Place/Date & SOB | Witness + Signature).",
    ),
    TemplateBrief(
        "t23_accent_left_stripe_modern_waybill",
        "accent_stripe_modern",
        "open_text",
        "sidebar",
        "MODERN ACCENT-STRIPE WAYBILL (3.5px solid accent_color vertical accent bar down the left edge of header and party blocks, clean white surface, zero full box grids): "
        "Header with thick left accent bar: Carrier + Title left, B/L No + Booking + SCAC + Export Refs right. "
        "2-col asymmetrical Parties & Sidebar (62% Left: Shipper -> Consignee -> Notify -> Forwarding; 38% Right soft-shaded sidebar card: Route summary list + Upper Origin + Delivery Agent / Carrier Office + Notify2). "
        "Borderless clean Cargo table with accent top bar and alternating hairline row bottom. "
        "Clean horizontal Footer: Top strip = Freight Summary + Freight block + Upper Legal; Bottom 3-col strip = Originals + Place/Date | SOB + Witness | Signature.",
    ),
    TemplateBrief(
        "t24_bottom_heavy_legal_ocean_bl",
        "bottom_heavy_legal_bl",
        "ruled_grid",
        "footer_left",
        "CLASSIC OCEAN B/L WITH PROMINENT BOTTOM LEGAL & FREIGHT ZONE: "
        "Compact upper half (Left 50%: Shipper, Consignee, Notify; Right 50%: Title/Carrier banner, B/L No | Booking, Forwarding + Export Refs + Upper Origin + Notify2). "
        "2-row 4-col Route table (Vessel | Voyage | Pre-Carriage | Receipt / POL | POD | Delivery | Transshipment). "
        "Standard ruled Cargo table. "
        "Prominent full-width Carrier Receipt & Witness Clause box spanning 100% directly under cargo disclaimer (combining upper_legal + witness_clause clearly). "
        "2-col Bottom Footer (48/52): Left = Freight block + Delivery Agent (or Carrier Office); Right = Freight Payable At + Originals + Place/Date + SOB + Signature.",
    ),
    TemplateBrief(
        "t25_mirrored_footer_two_tier_header",
        "two_tier_header_mirrored_footer",
        "semi_ruled",
        "footer_right",
        "TWO-TIER FULL-WIDTH HEADER + MIRRORED FOOTER: "
        "Tier 1 (top bar): Carrier Wordmark & Name left, Document Title & Status Badge right. "
        "Tier 2 (4-col ID ribbon with tinted bg): B/L Number | Booking Number | Carrier SCAC & Master/Orig | Export References & Service Mode. "
        "2-col Parties (48/52): Left = Shipper -> Consignee; Right = Notify (+ Notify2) -> Forwarding Agent -> Upper Origin -> Upper Legal. "
        "2-row 3-col Route grid (Pre-Carriage & Receipt | Vessel | Voyage on row 1; POL | POD | Delivery & Transshipment on row 2). "
        "Clean Cargo table with subtle horizontal borders. "
        "MIRRORED FOOTER: Left 46% = Signature + Witness + Place/Date + SOB + Originals; Right 54% = Freight Summary + Freight block + Delivery Agent (or Carrier Office).",
    ),
    TemplateBrief(
        "t26_split_route_boxed_forwarder",
        "split_route_forwarder",
        "ruled_grid",
        "upper_right",
        "SPLIT-ROUTE FORWARDER BILL (Origin route legs placed ABOVE Consignee/Notify; Ocean/Destination legs placed BELOW Notify): "
        "Top row (50/50): Shipper LEFT | Carrier/Title + B/L No + Booking + SCAC + Export Refs RIGHT. "
        "Origin Mini-Bar (3 cols): Pre-Carriage | Place of Receipt | Port of Loading (+ Upper Origin). "
        "Second Party Row (50/50): Consignee + Notify (+ Notify2) LEFT | Delivery Agent (or Carrier Office) + Forwarding + Upper Legal RIGHT. "
        "Ocean & Destination Bar (4 cols): Vessel | Voyage | Port of Discharge | Place of Delivery (+ Transshipment). "
        "Ruled Cargo table. "
        "2-col Footer (52/48): Left = Freight block + Freight Summary; Right = Originals | Place/Date | SOB + Witness + Signature.",
    ),
    TemplateBrief(
        "t27_minimal_courier_mono_hybrid",
        "courier_mono_hybrid",
        "open_text",
        "mid_band",
        "MINIMALIST TYPEWRITER / SANS HYBRID (Liberation Sans bold micro-captions + Liberation Mono data values, clean thin underline rules, zero outer box borders): "
        "Top 2-col: Left = Bold Title + Carrier Name; Right = B/L No, Booking, SCAC, Master/Orig B/L, Export Refs in monospace key: value stack. "
        "2-col Parties (50/50): Left = Shipper + Notify (+ Notify2); Right = Consignee + Forwarding + Upper Origin. "
        "Single-row 2-col Mid-Band: Left 50% = Delivery Agent (or Carrier Office); Right 50% = compact Route key-value table (Vessel/Voyage, POL, POD, Receipt, Delivery, Pre-Carriage, Transshipment). "
        "Monospace open-column Cargo table with crisp underline header. "
        "Bottom 3-column open footer: Col 1 = Freight Summary + Freight block; Col 2 = Originals + Place/Date + SOB + Upper Legal; Col 3 = Witness + Signature.",
    ),
    TemplateBrief(
        "t28_wide_shaded_sections_corporate",
        "shaded_section_bands",
        "semi_ruled",
        "footer_left",
        "SHADED SECTION-HEADER CORPORATE B/L (distinct light accent/gray full-width section headers 'PARTIES', 'VOYAGE & ROUTING', 'CARGO PARTICULARS', 'FREIGHT & EXECUTION'): "
        "Clean top header: Left = Wordmark + Carrier + HQ + Title; Right = Bordered Document Control box (B/L No, Booking, Master/Orig B/L, SCAC, Export Refs, Page Tag). "
        "Section 1 ('PARTIES'): 3-col grid (Shipper | Consignee | Notify + Notify2) + optional row for Forwarding Agent & Upper Origin. "
        "Section 2 ('VOYAGE & ROUTING'): 4-col x 2-row clean shaded-label grid (Vessel | Voyage | Pre-Carriage | Receipt / POL | POD | Delivery | Transshipment). "
        "Section 3 ('CARGO PARTICULARS'): Crisp multi-column Cargo table + totals + disclaimer. "
        "Section 4 ('FREIGHT & EXECUTION'): 2-col (Left 48%: Freight block + Delivery Agent / Carrier Office + Upper Legal; Right 52%: Freight Summary + Originals + Place/Date + SOB + Witness + Signature).",
    ),
    # =========================================================================
    # v33b Expansion: 22 Donor-Free Major-Liner UNLK Structural Idioms (t29..t50)
    # =========================================================================
    TemplateBrief(
        "t29_unlk_liner_bkg_left_bl_right",
        "unlk_liner_bkg_left",
        "ruled_grid",
        "upper_right",
        "CLASSIC 50/50 UNLK OCEAN LINER GRID WITH BOOKING ON THE LEFT AND B/L ON THE RIGHT: "
        "Left 50%: Shipper -> Consignee -> Notify stacked cleanly in uniform-weight unbolded cells. "
        "Right 50%: Row 1 = 2-col split with BOOKING NO. ON THE LEFT (48%) and B/L NO. ON THE RIGHT (52%, plus Master/Orig B/L & SCAC); "
        "Row 2 = Carrier Wordmark + Title + Badge + Export Refs; Row 3 = Forwarding Agent + Notify2 + Upper Origin; Row 4 = Delivery Agent (or Carrier Office) + concise Upper Legal. "
        "2-row x 4-col Route table (Pre-Carriage | Place of Receipt | Vessel | Voyage on Row 1; POL | POD | Place of Delivery | Transshipment on Row 2). "
        "Classic full-bordered Cargo table. "
        "2-col split Footer (50/50): Left = Freight block + prominent corporate footer (`footer.corporate_html`); Right = 2x2 grid (Freight Payable At | Originals / `pdi` | `date`) stacked over Witness + Signature.",
    ),
    TemplateBrief(
        "t30_nordic_hrule_liner_bkg_above_bl",
        "nordic_hrule_liner_stacked_ids",
        "semi_ruled",
        "footer_left",
        "MODERN MINIMALIST HORIZONTAL-RULES-ONLY OCEAN LINER (zero vertical borders in upper party/route bands, crisp dark hairlines): "
        "Left 52%: Shipper -> Consignee -> Notify separated by clean horizontal lines. "
        "Right 48%: Top Carrier Wordmark + Title + Badge; directly below, STACKED metadata rows with BOOKING NO. ABOVE B/L NO. (Row A: Booking No. + Service Mode Upper; Row B: B/L No. + SCAC + Master/Orig B/L; Row C: Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal). "
        "Clean 2-row x 4-col horizontal-rule Route band (Vessel | Voyage | Pre-Carriage | Receipt / POL | POD | Place of Delivery | Transshipment). "
        "Horizontal-rules-only Cargo table (no vertical lines). "
        "2-col Footer (48/52): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = stacked `pdi` row ABOVE `date` row + Freight Payable At + Originals + Witness + Signature.",
    ),
    TemplateBrief(
        "t31_alpine_dense_unlk_bkg_left",
        "alpine_dense_unlk_grid",
        "ruled_grid",
        "footer_left",
        "DENSE CLASSIC RULED OCEAN LINER FORM (compact crisp thin black grid, numbered micro-captions, high information density): "
        "Left 50%: Shipper, Consignee, Notify (+ Notify2) in crisp numbered cells. "
        "Right 50%: Top-right Title + Carrier Wordmark + HQ; directly below, 2-col metadata bar with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig); below that, Export Refs + Forwarding Agent + Upper Origin + dense Upper Legal receipt box. "
        "Compact 2-row x 4-col Route table (Pre-Carriage | Place of Receipt | POL | Transshipment on Row 1; Vessel | Voyage | POD | Place of Delivery on Row 2). "
        "Classic full-bordered Cargo table. "
        "2-col Footer (52/48): Left = Freight block + Delivery Agent (or Carrier Office) + corporate head-office footer; Right = Freight Payable At | Originals on row 1, `pdi` | `date` side-by-side on row 2, Witness + Signature below.",
    ),
    TemplateBrief(
        "t32_continental_4col_route_liner",
        "continental_4col_route_liner",
        "ruled_grid",
        "upper_right",
        "CONTINENTAL WIDE-RIGHT OCEAN LINER WITH TOP-LEFT VOYAGE BAR AND 4-COLUMN MAIN ROUTE ROW: "
        "Optional top-left Voyage bar directly above Shipper (`doc.voyage_in_top_left`). "
        "Upper 48/52 split: Left 48% = Shipper -> Consignee -> Notify; Right 52% = Carrier Wordmark + Title banner, 2-col strip with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ Master/Orig/SCAC), Export Refs + Forwarding + Notify2 + Upper Origin, Delivery Agent (or Carrier Office), concise Upper Legal. "
        "Distinct 4-col Route table: Row 1 = Pre-Carriage | Place of Receipt | Freight Summary | Originals; Row 2 = Vessel (+ Voyage if in route) | POL | POD | Place of Delivery (+ Transshipment row if present). "
        "Crisp Cargo table with bold bottom header border. "
        "2-col Footer (50/50): Left = Freight block + corporate footer; Right = `pdi` | `date` side-by-side above Witness + Signature.",
    ),
    TemplateBrief(
        "t33_east_asian_shaded_unlk_bkg_left",
        "east_asian_shaded_unlk",
        "ruled_grid",
        "upper_right",
        "EAST-ASIAN FLAGSHIP OCEAN LINER UNLK (light-tinted `typo.header_bg` caption bars with dark text, crisp hairline grid): "
        "Left 49%: Shipper -> Consignee -> Notify with shaded micro-caption bars. "
        "Right 51%: Shaded Title + Wordmark banner; 2-col ID row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig/top-right voyage); Export Refs + Forwarding + Notify2 + Upper Origin; Delivery Agent (or Carrier Office); Upper Legal receipt box. "
        "2-row x 4-col Route grid with shaded headers (Pre-Carriage | Receipt | Vessel | Voyage / POL | POD | Place of Delivery | Transshipment). "
        "Ruled Cargo table with shaded header row. "
        "2-col Footer (50/50): Left = Freight block + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t34_transpacific_top_ribbon_liner",
        "transpacific_ribbon_liner",
        "semi_ruled",
        "footer_left",
        "TRANS-PACIFIC MODERN LINER WITH FULL-WIDTH 4-CELL TOP CONTROL RIBBON: "
        "Top full-width 4-cell control bar: Cell 1 (36%) = Wordmark + Carrier + Title + Badge; Cell 2 (21%) = BOOKING NO. (+ Service Mode Upper); Cell 3 (23%) = B/L NO. (+ Master/Orig); Cell 4 (20%) = SCAC + Export Refs + Page Tag. "
        "Below ribbon, 50/50 UNLK upper table: Left = Shipper -> Consignee -> Notify; Right = Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "2-row x 4-col Route table (Vessel | Voyage | Pre-Carriage | Receipt / POL | POD | Place of Delivery | Transshipment). "
        "Clean Cargo table with subtle horizontal borders. "
        "2-col Footer (48/52): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t35_hanseatic_3row_route_liner",
        "hanseatic_3row_route_liner",
        "ruled_grid",
        "upper_right",
        "NORTH-ATLANTIC HANSEATIC LINER FORM (sharp thin dark borders, stacked Booking-above-B/L, 3-row route block): "
        "Upper 52/48 split: Left 52% = Shipper -> Consignee -> Notify; Right 48% = Carrier Title/Wordmark, STACKED ID boxes with BOOKING NO. ABOVE B/L NO. (+ Master/Orig/SCAC), Export Refs + Forwarding + Notify2 + Upper Origin, Delivery Agent (or Carrier Office), Upper Legal. "
        "Classic 3-row Route grid: Row 1 = Pre-Carriage (50%) | Place of Receipt (50%); Row 2 = Vessel (34%) | Voyage (22%) | POL (44%); Row 3 = POD (50%) | Place of Delivery (50%) (+ Transshipment if present). "
        "Full-grid Cargo table. "
        "2-col Footer (52/48): Left = Freight block + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t36_pacific_twin_header_bkg_left",
        "pacific_twin_header_liner",
        "semi_ruled",
        "upper_right",
        "PACIFIC CONTAINER LINE TWIN-COLUMN HEADER (bold bottom rule under header, Booking LEFT | B/L RIGHT): "
        "Top 48/52 split: Left 48% = Shipper -> Consignee -> Notify (+ Notify2); Right 52% = Wordmark + Carrier + Title banner, 2-col ID row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig), Export Refs + Forwarding + Upper Origin, Delivery Agent (or Carrier Office), Upper Legal. "
        "Compact 2-row x 4-col Route table (Pre-Carriage | Receipt | POL | Transshipment / Vessel | Voyage | POD | Place of Delivery). "
        "Clean Cargo table with bold header rule and light column dividers. "
        "2-row Stacked Footer: Row 1 = 4-col strip (Freight Payable At | Originals | `pdi` | `date`); Row 2 = 2-col (Freight block + corporate footer 52% | Witness + Signature 48%).",
    ),
    TemplateBrief(
        "t37_classic_unlk_54_46_bl_left",
        "classic_unlk_5446_bl_left",
        "ruled_grid",
        "footer_left",
        "CLASSIC 54/46 OCEAN LINER UNLK (balanced B/L LEFT | Booking RIGHT, numbered boxes 1..10, strong corporate footer): "
        "Left 54%: Box 1 Shipper, Box 2 Consignee, Box 3 Notify (+ Notify2). "
        "Right 46%: Carrier Wordmark + Title banner, 2-col ID strip (B/L NO. LEFT | BOOKING NO. RIGHT + SCAC/Master/Orig), Export Refs + Forwarding + Upper Origin + Upper Legal. "
        "2-row x 4-col Route grid (Pre-Carriage | Receipt | Vessel | Voyage / POL | POD | Place of Delivery | Transshipment). "
        "Full-bordered Cargo table with bold totals row. "
        "2-col Footer (54/46): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t38_suez_flagship_double_rule_liner",
        "suez_flagship_liner",
        "ruled_grid",
        "footer_left",
        "RED-SEA / SUEZ REGIONAL FLAGSHIP OCEAN LINER (formal double horizontal header divider, Booking LEFT | B/L RIGHT): "
        "Full-width top letterhead separated by double bottom rule: Left = Wordmark + Carrier + HQ; Center = Title + Badge; Right = 2-col mini-grid with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig/Page Tag). "
        "50/50 Upper UNLK: Left = Shipper -> Consignee -> Notify; Right = Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "2-row x 4-col Route table. "
        "Classic boxed Cargo table. "
        "2-col Footer (50/50): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t39_orient_open_cargo_liner_bkg_left",
        "orient_open_cargo_liner",
        "semi_ruled",
        "upper_right",
        "FAR-EAST LINER WITH RULED UPPER UNLK AND UNRULED-VERTICAL CARGO TABLE (Booking LEFT | B/L RIGHT): "
        "Upper 50/50 ruled grid: Left = Shipper -> Consignee -> Notify; Right = Carrier/Title banner, 2-col row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT, Export Refs + SCAC + Master/Orig + Forwarding + Notify2 + Upper Origin, Delivery Agent (or Carrier Office), Upper Legal. "
        "2-row x 4-col ruled Route table. "
        "Clean OPEN-VERTICAL Cargo table (horizontal top/bottom header rules ONLY, ZERO vertical column borders!). "
        "2-col Footer (52/48): Left = Freight block + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t40_fullwidth_id_bar_unlk_liner",
        "fullwidth_id_bar_unlk",
        "ruled_grid",
        "footer_left",
        "CLASSIC MARITIME LINER WITH FULL-WIDTH TOP 4-COLUMN ID BAR (Booking FIRST on the far left!): "
        "Row 0 slim top banner: Carrier Wordmark + Name left, Title + Badge + Page Tag right. "
        "Row 1 full-width 4-col ID bar: Col 1 (24%) = BOOKING NO.; Col 2 (28%) = B/L NO.; Col 3 (24%) = Master/Orig B/L + SCAC + Service Mode Upper; Col 4 (24%) = Export Refs + top voyage. "
        "50/50 UNLK Parties: Left = Shipper -> Consignee -> Notify; Right = Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "2-row x 3-col Route table (Pre-Carriage & Receipt | Vessel | Voyage / POL | POD | Place of Delivery + Transshipment). "
        "Full-grid Cargo table. "
        "2-col Footer (50/50): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t41_modern_liner_stacked_bkg_3col_ftr",
        "modern_liner_3col_ftr",
        "semi_ruled",
        "footer_right",
        "MODERN OCEAN CARRIER WITH STACKED BOOKING-ABOVE-B/L AND 3-COLUMN EXECUTION FOOTER: "
        "Upper 55/45 split: Left 55% = Shipper -> Consignee -> Notify; Right 45% = Large Wordmark + Title, stacked BOOKING NO. row ABOVE B/L NO. row (+ SCAC/Master/Orig), Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "Single-row 4-col primary Route strip (Vessel/Voyage | POL | POD | Place of Delivery) + compact sub-row (Pre-Carriage | Place of Receipt | Transshipment). "
        "Clean Cargo table with subtle shaded header. "
        "3-col Footer (36% | 32% | 32%): Col 1 = Freight block + Freight Summary + corporate footer; Col 2 = Originals + `pdi` + `date` + Witness; Col 3 = Delivery Agent (or Carrier Office) stacked over Signature.",
    ),
    TemplateBrief(
        "t42_erp_mono_data_unlk_bkg_left",
        "erp_mono_data_unlk",
        "ruled_grid",
        "upper_right",
        "LEGACY MAINFRAME ERP LINER FORM (sans-serif micro-captions + monospace Liberation Mono data values, Booking LEFT | B/L RIGHT): "
        "Upper 50/50 grid: Left = Shipper -> Consignee -> Notify; Right = Title/Carrier box, 2-col row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig), Export Refs + Forwarding + Notify2 + Upper Origin, Delivery Agent (or Carrier Office), Upper Legal. "
        "2-row x 4-col Route table with monospace values. "
        "Ruled monospace Cargo table. "
        "2-col Footer (50/50): Left = Freight block + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t43_deepsea_46_54_3cell_hdr_liner",
        "deepsea_4654_3cell_hdr",
        "ruled_grid",
        "upper_right",
        "DEEP-SEA CONTAINER LINE 46/54 WIDE-RIGHT UNLK WITH 3-CELL HEADER STRIP (BOOKING | B/L | EXPORT REFS): "
        "Left 46%: Shipper -> Consignee -> Notify. "
        "Right 54%: Carrier Wordmark + Title banner; 3-cell horizontal strip (`BOOKING NO.` 32% | `B/L NO.` 38% | `EXPORT REFS & SCAC` 30%); Forwarding + Notify2 + Upper Origin; Delivery Agent (or Carrier Office); Upper Legal. "
        "2-row x 4-col Route grid matching crisp alignment. "
        "Full-bordered Cargo table. "
        "45/55 Footer: Left 45% = Freight block + corporate footer; Right 55% = Freight Payable At | Originals, `pdi` | `date`, side-by-side Witness | Signature.",
    ),
    TemplateBrief(
        "t44_dynamic_order_classic_unlk_liner",
        "dynamic_order_unlk_liner",
        "ruled_grid",
        "footer_left",
        "CLASSIC 50/50 UNLK LINER WITH DYNAMIC BOOKING/B/L COLUMN ORDER (`{% if doc.booking_before_bl %}` puts Booking LEFT & B/L RIGHT; else B/L LEFT & Booking RIGHT!): "
        "Left 50%: Shipper -> Consignee -> Notify. "
        "Right 50%: Carrier Wordmark + Title banner; dynamic 2-col ID row honoring `doc.booking_before_bl`; Export Refs + SCAC + Master/Orig + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "2-row x 4-col Route table (Pre-Carriage | Receipt | Vessel | Voyage / POL | POD | Delivery | Transshipment). "
        "Full-bordered Cargo table. "
        "2-col Footer (50/50): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t45_intercontinental_58_42_bl_above_bkg",
        "intercontinental_5842_unlk",
        "ruled_grid",
        "footer_left",
        "INTERCONTINENTAL OCEAN CARRIER 58/42 WIDE-LEFT UNLK (balanced B/L ABOVE Booking in right stack): "
        "Left 58%: Spacious Shipper -> Consignee -> Notify. "
        "Right 42%: Carrier/Title header, B/L NO. stacked ABOVE BOOKING NO. (+ SCAC/Master/Orig), Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "2-row Route table: Row 1 = Pre-Carriage (28%) | Receipt (30%) | POL (42%); Row 2 = Vessel (32%) | Voyage (18%) | POD (25%) | Delivery (25%) (+ Transshipment if present). "
        "Ruled Cargo table. "
        "2-col Footer (56/44): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At + Originals + `pdi` + `date` + Witness + Signature.",
    ),
    TemplateBrief(
        "t46_port_erp_fullwidth_freight_liner",
        "port_erp_fullwidth_frt",
        "ruled_grid",
        "upper_right",
        "HIGH-THROUGHPUT PORT-TO-PORT ERP LINER WITH SHADED HEADERS AND FULL-WIDTH FREIGHT BAND (Booking LEFT | B/L RIGHT): "
        "Upper 50/50 grid: Left = Shipper -> Consignee -> Notify; Right = Title/Wordmark banner, 2-col ID row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig), Forwarding + Export Refs + Notify2 + Upper Origin, Delivery Agent (or Carrier Office), Upper Legal. "
        "2-row x 4-col Route table with light-tinted caption cells (`typo.header_bg` + dark text). "
        "Tight ruled Cargo table. "
        "Full-width Freight Charges band spanning 100%, followed by 2-col bottom execution (Left 48%: Freight Payable At + Originals + `pdi` + `date` + corporate footer; Right 52%: Witness + Signature).",
    ),
    TemplateBrief(
        "t47_global_twotier_banner_bkg_top",
        "global_twotier_banner_liner",
        "semi_ruled",
        "footer_left",
        "GLOBAL CONTAINER LINE TWO-TIER BANNER + 50/50 UNLK (Booking ABOVE B/L in top-right stack): "
        "Full-width Tier-1 Header: Left (34%) = Giant Wordmark + Carrier + HQ; Center (34%) = Centered Title + Badge; Right (32%) = Boxed stack with BOOKING NO. ON TOP and B/L NO. BELOW (+ SCAC/Master/Orig/Page Tag). "
        "50/50 Upper UNLK: Left = Shipper -> Consignee -> Notify; Right = Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "2-row x 4-col Route grid. "
        "Clean Cargo table. "
        "2-col Footer (50/50): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t48_shortsea_feeder_mid_da_liner",
        "shortsea_feeder_liner",
        "ruled_grid",
        "mid_band",
        "SHORT-SEA / FEEDER REGIONAL CONTAINER LINER (Booking LEFT | B/L RIGHT, Delivery Agent in full-width mid-band above footer): "
        "Upper 48/52 split: Left 48% = Shipper -> Consignee -> Notify; Right 52% = Title/Carrier, 2-col row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig), Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "Compact 2-row x 4-col Route grid. "
        "Crisp Cargo table. "
        "Full-width mid-band directly below Cargo holding Delivery Agent (or Carrier Office) alongside Freight Payable At + Originals. "
        "2-col Bottom Footer (52/48): Left = Freight block + corporate footer; Right = `pdi` | `date` stacked over Witness + Signature.",
    ),
    TemplateBrief(
        "t49_numbered_unlk_4col_exec_strip",
        "numbered_unlk_4col_exec",
        "ruled_grid",
        "upper_right",
        "CLASSIC NUMBERED UNLK OCEAN LINER WITH 4-COLUMN BOTTOM EXECUTION STRIP (balanced B/L LEFT | Booking RIGHT): "
        "Upper 50/50 numbered boxes: Left = 1. Shipper, 2. Consignee, 3. Notify; Right = Title/Carrier, 4. B/L No. | 5. Booking No. (+ SCAC/Master/Orig), 6. Export Refs + Forwarding + Notify2 + Upper Origin, 7. Delivery Agent (or Carrier Office) + Upper Legal. "
        "2-row x 4-col Route table. "
        "Full-bordered Cargo table. "
        "Full-width Freight block spanning 100%, followed by a 4-column bottom execution strip (Freight Payable At 22% | Originals + `pdi` 24% | `date` + Witness 24% | Signature + corporate footer 30%).",
    ),
    TemplateBrief(
        "t50_executive_serif_unlk_bkg_left",
        "executive_serif_unlk",
        "semi_ruled",
        "footer_left",
        "EXECUTIVE SERIF-HEADING OCEAN LINER UNLK (Liberation Serif headings & captions + Liberation Sans data values, Booking LEFT | B/L RIGHT): "
        "Upper 50/50 split: Left = Shipper -> Consignee -> Notify; Right = Formal serif Title + Wordmark, 2-col row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig), Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "2-row x 4-col Route grid with serif captions. "
        "Clean horizontal-rule Cargo table. "
        "2-col Footer (50/50): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    # =========================================================================
    # v33b Expansion: 20 New Orthogonal Boutique / Forwarder / ERP Idioms (t51..t70)
    # =========================================================================
    TemplateBrief(
        "t51_accent_erp_house_2x2_bkg_left",
        "accent_erp_house_2x2",
        "semi_ruled",
        "mid_band",
        "LEFT-ACCENTED ERP HOUSE B/L WITH 2x2 PARTY GRID AND BOOKING LEFT | B/L RIGHT TOP RIBBON: "
        "Top full-width bar with 3px accent bottom rule: Left = Wordmark + Carrier + Title; Right = 2-col strip with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig/Page Tag). "
        "2-col Row 1 = Shipper (50%) | Consignee (50%); 2-col Row 2 = Notify + Notify2 (50%) | Forwarding + Export Refs + Upper Origin + Delivery Agent (or Carrier Office) (50%). "
        "Single-row 4-col Route bar (Vessel/Voyage | POL | POD | Place of Delivery) + micro-bar (Pre-Carriage | Receipt | Transshipment). "
        "Open-vertical Cargo table. "
        "2-col Footer (52/48): Left = Freight block + Upper Legal + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t52_portal_shaded_cards_bkg_top",
        "portal_shaded_cards",
        "open_text",
        "sidebar",
        "BORDERLESS MODERN LOGISTICS PORTAL BILL (soft `typo.header_bg` cards with dark text, zero outer box grid, Booking ABOVE B/L): "
        "Top clean bar: Left = Title + Carrier + Badge; Right = soft-shaded ID card with BOOKING NO. ABOVE B/L NO. (+ SCAC/Master/Orig/Page Tag). "
        "56/44 Split: Left 56% = three crisp shaded party cards (Shipper, Consignee, Notify + Notify2); Right 44% = vertical logistics rail holding Route key-value list (Pre-Carriage, Receipt, Vessel, Voyage, POL, POD, Delivery, Transshipment), Export Refs, Upper Origin, Forwarding, and Delivery Agent (or Carrier Office). "
        "Clean borderless Cargo table with accent bottom header underline. "
        "Stacked 2-band Footer: Band 1 = Freight block + Freight Payable At + Upper Legal; Band 2 = 3-col (Originals + `pdi` | `date` + Witness | Signature + corporate footer).",
    ),
    TemplateBrief(
        "t53_inverted_forwarder_v2_bkg_left",
        "inverted_forwarder_v2",
        "ruled_grid",
        "upper_left",
        "INVERTED MEDITERRANEAN FORWARDER LAYOUT V2 (Metadata & Route LEFT 45%, Parties RIGHT 55%, Booking LEFT | B/L RIGHT): "
        "Left 45%: Carrier Wordmark + Title; 2-col row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig); Export Refs + Upper Origin; Delivery Agent (or Carrier Office); concise Upper Legal. "
        "Right 55%: Shipper -> Consignee -> Notify (+ Notify2) -> Forwarding Agent. "
        "2-row x 3-col Route grid (Pre-Carriage | Receipt | Vessel & Voyage / POL | POD | Place of Delivery + Transshipment). "
        "Classic full-bordered Cargo table. "
        "Inverted Footer: Left 48% = Originals + `pdi` + `date` + Witness + Signature; Right 52% = Freight block + Freight Payable At + corporate footer.",
    ),
    TemplateBrief(
        "t54_three_col_cards_bkg_left_banner",
        "three_col_cards_bkg_left",
        "semi_ruled",
        "mid_band",
        "3-COLUMN HORIZONTAL PARTY STRIP WITH BOOKING LEFT | B/L RIGHT TOP BANNER: "
        "Slim full-width header: Left = Wordmark + Carrier + Title; Right = BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ Master/Orig/SCAC/top voyage). "
        "3-column horizontal Party row (Shipper 34% | Consignee 33% | Notify 33%) with crisp top accent hairlines. "
        "2-col Mid-Band: Left 50% = Delivery Agent (or Carrier Office) + Forwarding + Notify2; Right 50% = compact 2x3 Route grid (Vessel/Voyage, POL, POD, Pre-Carriage/Receipt, Delivery/Transshipment, Export Refs & Upper Origin). "
        "Horizontal-rules-only Cargo table. "
        "3-col Footer (38% | 30% | 32%): Col 1 = Freight block + Upper Legal; Col 2 = Freight Payable At + Originals + `pdi` + `date`; Col 3 = Witness + Signature + corporate footer.",
    ),
    TemplateBrief(
        "t55_typewriter_courier_open_bkg_top",
        "typewriter_courier_open",
        "open_text",
        "footer_left",
        "CLASSIC TYPEWRITER COURIER HOUSE B/L (Liberation Mono / Courier body, subtle dashed horizontal dividers, ZERO boxes, Booking ABOVE B/L): "
        "Left-aligned monospace Carrier + Title letterhead; right-aligned stack with BOOKING NO. ABOVE B/L NO., Master/Orig B/L, SCAC, Export Refs, Page Tag. "
        "Full-width sequential party strips separated by dashed rules: Shipper, Consignee, Notify (+ Notify2 + Forwarding). "
        "2-column dashed Route summary (Left: Vessel, Voyage, Pre-Carriage, Receipt; Right: POL, POD, Place of Delivery, Transshipment, Upper Origin). "
        "Open-column monospace Cargo table with dashed header divider. "
        "2-col Footer (50/50): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = Freight Payable At + Originals + `pdi` + `date` + Upper Legal + Witness + Signature.",
    ),
    TemplateBrief(
        "t56_south_asian_nvocc_left_id_grid",
        "south_asian_nvocc_grid",
        "ruled_grid",
        "footer_right",
        "COMPACT SOUTH-ASIAN / GULF NVOCC FORWARDER FORM (ID control box top-LEFT with Booking LEFT | B/L RIGHT): "
        "Top 3-part header: Left (42%) = 2-col ID box with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig); Center (34%) = Centered Title + Badge; Right (24%) = Wordmark + Carrier + Page Tag. "
        "50/50 Party grid: Row 1 = Shipper | Consignee; Row 2 = Notify (+ Notify2) | Forwarding + Export Refs + Upper Origin + Upper Legal. "
        "2-row x 3-col Route grid (Pre-Carriage & Receipt | Vessel | Voyage / POL | POD | Place of Delivery + Transshipment). "
        "Dense full-bordered Cargo table. "
        "2-col Footer (52/48): Left = Freight block + Freight Payable At + Originals + `pdi` + `date`; Right = Delivery Agent (or Carrier Office) stacked over Witness + Signature + corporate footer.",
    ),
    TemplateBrief(
        "t57_euro_multimodal_dynamic_quad",
        "euro_multimodal_dynamic",
        "semi_ruled",
        "footer_left",
        "EUROPEAN MULTIMODAL TRANSPORT DOCUMENT WITH ROUNDED FRAMED PANELS AND DYNAMIC BOOKING/B/L ORDER (`{% if doc.booking_before_bl %}`): "
        "Top framed panel: Left = Wordmark + Carrier + Title; Right = dynamic 2-col Booking / B/L strip honoring `doc.booking_before_bl` (+ SCAC/Master/Orig/Export Refs). "
        "2x2 Framed Party Quad: Top-Left = Shipper | Top-Right = Consignee | Bottom-Left = Notify (+ Notify2) | Bottom-Right = Forwarding + Upper Origin + Upper Legal. "
        "Framed 4-col Route panel (Vessel/Voyage | Pre-Carriage/Receipt | POL/POD | Place of Delivery/Transshipment). "
        "Framed semi-ruled Cargo panel. "
        "3-panel Bottom Footer: Left = Freight block + Delivery Agent (or Carrier Office); Center = Freight Payable At + Originals + `pdi` + `date`; Right = Witness + Signature + corporate footer.",
    ),
    TemplateBrief(
        "t58_route_first_dispatch_bkg_left",
        "route_first_dispatch_bl",
        "semi_ruled",
        "footer_left",
        "ROUTE-FIRST FORWARDER DISPATCH BILL (Booking LEFT | B/L RIGHT, highlighted Route strip directly beneath header): "
        "Top header: Left = Wordmark + Carrier + Title; Right = BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig/Export Refs). "
        "Immediate full-width light-tinted Route banner (`typo.header_bg` + dark text): 4 cols (Vessel/Voyage | POL | POD | Place of Delivery) + sub-bar (Pre-Carriage | Receipt | Transshipment | Upper Origin). "
        "2-col Parties below Route: Left 50% = Shipper -> Consignee; Right 50% = Notify (+ Notify2) -> Forwarding -> Upper Legal. "
        "Clean Cargo table. "
        "2-col Footer (50/50): Left = Delivery Agent (or Carrier Office) + Freight block + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t59_right_rail_boutique_bkg_top",
        "right_rail_boutique_v2",
        "open_text",
        "sidebar",
        "CLEAN OPEN-TEXT 60/40 RIGHT-RAIL BOUTIQUE WAYBILL (Booking ABOVE B/L inside right vertical sidebar): "
        "Slim full-width title bar with dark bottom accent border (Wordmark + Carrier left, Title + Badge right). "
        "60/40 Asymmetric Upper Split: Left 60% = open-spaced Shipper -> Consignee -> Notify (+ Notify2) -> Forwarding; Right 40% = vertical sidebar separated by thin left rule holding BOOKING NO. ABOVE B/L NO., SCAC, Master/Orig, Export Refs, vertical Route summary (Vessel, Voyage, Pre-Carriage, Receipt, POL, POD, Delivery, Transshipment, Upper Origin), and Delivery Agent (or Carrier Office). "
        "Full-width borderless Cargo table with crisp header underline. "
        "2-col Footer (54/46): Left = Freight block + Upper Legal + corporate footer; Right = Freight Payable At + Originals + `pdi` + `date` + Witness + Signature.",
    ),
    TemplateBrief(
        "t60_left_rail_nvocc_32_68_bkg_top",
        "left_rail_nvocc_3268",
        "semi_ruled",
        "sidebar",
        "LEFT-RAIL NVOCC MANIFEST (32% Left Metadata Rail with Booking ABOVE B/L + 68% Right Parties & Route): "
        "32/68 Split Upper Zone: Left 32% vertical shaded sidebar (`typo.header_bg` + dark text) = Wordmark + Carrier + Title, BOOKING NO. ABOVE B/L NO., Master/Orig B/L, SCAC, Export Refs, Service Mode Upper, Upper Origin, Delivery Agent (or Carrier Office); "
        "Right 68% = Row 1 Shipper (50%) | Consignee (50%); Row 2 Notify + Notify2 (50%) | Forwarding + Upper Legal (50%); Row 3 = 4-col Route strip (Vessel/Voyage | POL | POD | Delivery + Pre-Carriage/Receipt/Transshipment). "
        "Full-width Cargo table across 100%. "
        "3-col Bottom Footer (38% | 30% | 32%): Freight block + corporate | Freight Payable At + Originals + `pdi` + `date` | Witness + Signature.",
    ),
    TemplateBrief(
        "t61_serif_agency_charter_v2_bkg_left",
        "serif_agency_charter_v2",
        "open_text",
        "footer_right",
        "FORMAL SERIF MARITIME AGENCY BILL V2 (Liberation Serif typography, Booking LEFT | B/L RIGHT boxed strip): "
        "Centered formal serif Carrier + Title + HQ letterhead, followed by a clean 2-col boxed ID bar with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ Master/Orig/SCAC/Export Refs). "
        "2-col Shipper (50%) | Consignee (50%), then full-width compact Notify (+ Notify2) + Forwarding + Upper Origin row. "
        "4-col clean serif Route strip (Vessel/Voyage | Pre-Carriage/Receipt | POL/POD | Place of Delivery/Transshipment). "
        "Heavy outer-framed, open-interior Cargo box (no internal vertical borders). "
        "2-col Formal Footer (50/50): Left = Freight block + Freight Payable At + Originals + `pdi` + `date` + Upper Legal; Right = Delivery Agent (or Carrier Office) stacked above Witness + Signature + corporate footer.",
    ),
    TemplateBrief(
        "t62_cloud_saas_waybill_dynamic_ids",
        "cloud_saas_waybill_dynamic",
        "open_text",
        "footer_left",
        "ULTRA-CLEAN CLOUD SAAS FREIGHT WAYBILL (zero outer borders, thin light-gray horizontal dividers, dynamic Booking/B/L via `{% if doc.booking_before_bl %}`): "
        "Wide top letterhead: Left = Wordmark + Carrier + Title + Badge; Right = dynamic 2-col Booking / B/L pair honoring `doc.booking_before_bl` (+ SCAC/Master/Orig/Page Tag). "
        "52/48 Unboxed Parties: Left = Shipper -> Notify (+ Notify2); Right = Consignee -> Forwarding -> Export Refs -> Upper Origin -> Upper Legal. "
        "Clean 2-row x 4-col unboxed Route ribbon bounded by 1px accent lines. "
        "Airy borderless Cargo table with light-tinted header bar. "
        "2-col Footer (48/52): Left = Freight block + Delivery Agent (or Carrier Office) + corporate footer; Right = clean KV rows (Freight Payable At, Originals, `pdi`, `date`) + Witness + Signature.",
    ),
    TemplateBrief(
        "t63_wide_left_62_38_fwd_bkg_left",
        "wide_left_6238_forwarder",
        "ruled_grid",
        "upper_right",
        "ASYMMETRIC 62/38 WIDE-LEFT FORWARDER GRID (Booking LEFT | B/L RIGHT in right column, breaks 50/50 seam): "
        "Left 62%: Spacious Shipper -> Consignee -> Notify (+ Notify2). "
        "Right 38%: Carrier/Title banner; 2-col row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig); Export Refs + Forwarding + Upper Origin; Delivery Agent (or Carrier Office); Upper Legal. "
        "Asymmetric 2-row Route table (Pre-Carriage | Receipt | Vessel | Voyage / POL | POD | Delivery | Transshipment). "
        "Full-bordered Cargo table. "
        "58/42 Footer: Left 58% = Freight block + corporate footer; Right 42% = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t64_narrow_left_38_62_3col_ids",
        "narrow_left_3862_consolidator",
        "ruled_grid",
        "upper_right",
        "ASYMMETRIC 38/62 NARROW-LEFT CONSOLIDATOR GRID (3-col ID strip BOOKING | B/L | SCAC & REFS): "
        "Left 38%: Compact Shipper -> Consignee -> Notify. "
        "Right 62%: Wide Carrier/Title banner; 3-col ID strip (BOOKING NO. 32% | B/L NO. 38% | SCAC & Master/Orig & Export Refs 30%); side-by-side Forwarding + Notify2/Upper Origin; Delivery Agent (or Carrier Office); Upper Legal. "
        "4-col Route table (25/25/25/25). "
        "Ruled Cargo table. "
        "44/56 Footer: Left 44% = Freight block + corporate footer; Right 56% = Freight Payable At | Originals, `pdi` | `date`, side-by-side Witness | Signature.",
    ),
    TemplateBrief(
        "t65_split_route_forwarder_v2_bkg_left",
        "split_route_forwarder_v2",
        "ruled_grid",
        "upper_right",
        "SPLIT-ROUTE FORWARDER BILL V2 (Origin legs above Consignee, Ocean/Dest legs below Notify, Booking LEFT | B/L RIGHT): "
        "Top Row (50/50): Shipper LEFT | Carrier/Title + 2-col BOOKING NO. LEFT / B/L NO. RIGHT + SCAC/Master/Orig/Export Refs RIGHT. "
        "Origin Route Bar (3 cols): Pre-Carriage | Place of Receipt | Port of Loading (+ Upper Origin). "
        "Second Party Row (50/50): Consignee + Notify (+ Notify2) LEFT | Delivery Agent (or Carrier Office) + Forwarding + Upper Legal RIGHT. "
        "Ocean & Destination Bar (4 cols): Vessel | Voyage | Port of Discharge | Place of Delivery (+ Transshipment). "
        "Ruled Cargo table. "
        "2-col Footer (52/48): Left = Freight block + Freight Payable At + corporate footer; Right = Originals + `pdi` + `date` + Witness + Signature.",
    ),
    TemplateBrief(
        "t66_dark_top_banner_quad_bkg_left",
        "dark_banner_quad_bkg_left",
        "semi_ruled",
        "footer_left",
        "SHADED DUAL-BAND CORPORATE FORWARDER (solid dark `typo.accent_color` full-width top banner with crisp white `.t66-inv, .t66-inv * { color: #ffffff !important; }` typography, Booking LEFT | B/L RIGHT sub-bar): "
        "Full-width dark banner: Left = bold white Wordmark + Carrier + HQ; Right = white Title + Badge + Page Tag. "
        "Light-tinted 4-col Reference Bar (`typo.header_bg` + dark text): BOOKING NO. | B/L NO. | SCAC & Master/Orig | Export Refs & Service Mode Upper. "
        "2x2 Party Quad: Top-Left Shipper | Top-Right Consignee | Bottom-Left Notify (+ Notify2) | Bottom-Right Forwarding + Upper Origin + Upper Legal. "
        "2-row x 4-col Route table. "
        "Clean Cargo table. "
        "2-col Footer (50/50): Left = Delivery Agent (or Carrier Office) + Freight block + corporate footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
    TemplateBrief(
        "t67_executive_letter_mirrored_bkg_top",
        "executive_letter_mirrored",
        "open_text",
        "footer_right",
        "MINIMALIST EXECUTIVE LETTER-STYLE WAYBILL WITH MIRRORED FOOTER (open_text, Booking ABOVE B/L): "
        "Top header: Left = clean Carrier letterhead + Title; Right = key-value list with BOOKING NO. ABOVE B/L NO., Master/Orig, SCAC, Export Refs, Page Tag. "
        "Unboxed 2-col Parties: Left = Shipper -> Notify (+ Notify2); Right = Consignee -> Forwarding -> Upper Origin -> Upper Legal. "
        "Borderless 2-col Route block (Left: Vessel, Voyage, Pre-Carriage, Receipt; Right: POL, POD, Delivery, Transshipment). "
        "Open-space Cargo table with bold header bottom border only. "
        "Mirrored Footer: Left 46% = Originals + `pdi` + `date` + Witness + Signature; Right 54% = Freight Payable At + Freight block + Delivery Agent (or Carrier Office) + corporate footer.",
    ),
    TemplateBrief(
        "t68_dense_customs_manifest_v2_bkg_left",
        "dense_customs_manifest_v2",
        "ruled_grid",
        "mid_band",
        "DENSE TABULAR CUSTOMS / NVOCC MANIFEST V2 (compact 1px grid, Booking LEFT | B/L RIGHT, 6-col single-row route): "
        "Compact top bar: Carrier + Title left (44%), 3 mini-cells right (BOOKING NO. 19% | B/L NO. 21% | SCAC & Master/Orig & Refs 16%). "
        "3-col Party Row (Shipper 34% | Consignee 33% | Notify 33%) + 3-col Aux Row (Delivery Agent / Carrier Office 34% | Forwarding + Notify2 33% | Upper Origin + Upper Legal 33%). "
        "Single-row 6-col Route grid (Pre-Carriage | Receipt | Vessel/Voyage | POL | POD | Delivery + Transshipment). "
        "Full-grid Cargo table. "
        "2-row Footer: Row 1 = full-width Freight block; Row 2 = 3-col strip (Freight Payable At + Originals | `pdi` + `date` + corporate footer | Witness + Signature).",
    ),
    TemplateBrief(
        "t69_accent_bar_boutique_dynamic_ids",
        "accent_bar_boutique_v2",
        "semi_ruled",
        "footer_right",
        "MODERN ACCENT-FRAMED BOUTIQUE BILL (2.5px solid `typo.accent_color` left stripe on sections, dynamic Booking/B/L via `{% if doc.booking_before_bl %}`, mono IDs + sans body): "
        "Top left-striped Header: Left = Wordmark + Carrier + Title; Right = dynamic 2-col Booking / B/L pair honoring `doc.booking_before_bl` (+ SCAC/Master/Orig/Export Refs). "
        "50/50 Left-striped Parties: Left = Shipper -> Consignee; Right = Notify (+ Notify2) -> Forwarding -> Upper Origin -> Upper Legal. "
        "2-row x 3-col Route block (Vessel/Voyage | Pre-Carriage | Receipt / POL | POD | Place of Delivery + Transshipment). "
        "Semi-ruled Cargo table with accent top border. "
        "3-col Footer (36% | 32% | 32%): Col 1 = Freight block + Freight Summary; Col 2 = Originals + `pdi` + `date` + Witness; Col 3 = Delivery Agent (or Carrier Office) stacked over Signature + corporate footer.",
    ),
    TemplateBrief(
        "t70_traditional_double_rule_agency",
        "traditional_double_rule_agency",
        "ruled_grid",
        "footer_left",
        "TRADITIONAL HEAVY DOUBLE-RULED MERCHANT SHIPPING AGENCY BILL (1.5px outer border, double horizontal section rules, Booking LEFT | B/L RIGHT): "
        "Top 50/50 split: Left = Shipper -> Consignee -> Notify; Right = Formal Carrier Wordmark + Title, 2-col row with BOOKING NO. ON THE LEFT and B/L NO. ON THE RIGHT (+ SCAC/Master/Orig), Export Refs + Forwarding + Notify2 + Upper Origin + Upper Legal. "
        "Double-ruled 2-row x 4-col Route grid (Pre-Carriage | Receipt | Vessel | Voyage / POL | POD | Place of Delivery | Transshipment). "
        "Full-grid Cargo table bounded by double top/bottom rules. "
        "2-col Footer (50/50): Left = Freight block + Delivery Agent (or Carrier Office) + prominent corporate HQ footer; Right = Freight Payable At | Originals, `pdi` | `date`, Witness + Signature.",
    ),
)

AUTHOR_SYSTEM_PROMPT = """You are a principal maritime document designer and HTML/CSS/Jinja2 engineer authoring 100% ORIGINAL, DONOR-FREE ocean Bill of Lading templates for synthetic OCR training.

You will receive ONE structural layout brief (`template_id`, `archetype`, `form_style`, `da_zone`, `brief`) and MUST output ONE self-contained Jinja2 HTML+CSS fragment containing:
1. Exactly ONE `<style>...</style>` block with ALL selectors strictly scoped under a unique root class `.{{ template_id_prefix }}-wrap` (e.g. `.t01-wrap`).
2. Exactly ONE root `<div class="{{ template_id_prefix }}-wrap">...</div>` element that fits cleanly inside its parent `.jt-sheet` (`width: 100%; height: 100%; display: flex; flex-direction: column; overflow: hidden;`).

CRITICAL ENGINEERING CONSTRAINTS (ZERO-TOLERANCE):
- NEVER include `<!doctype>`, `<html>`, `<head>`, `<body>`, `@page`, `<div class="page">`, `position: fixed`, `page-break-before: always`, or `page-break-after: always` — the host engine wraps your fragment inside `.page > .jt-sheet` automatically!
- Jinja2 runs with `autoescape=True` and `StrictUndefined`. Use ONLY the EXACT context keys listed below (ANY typo causes an immediate crash!). All `*_html` keys are already `Markup` (do NOT escape or pipe `|safe` unnecessarily).
- **100% FIELD COMPLETENESS & EXACT TYPES** (CRITICAL: `bool` keys MUST ONLY be used in `{% if ... %}`, NEVER printed with `{{ ... }}`!):
  * `doc`:
    - Strings (`str`): `title_text`, `sub_carrier`, `status_badge`, `wordmark_text`, `carrier_hq_line`, `bl_cap`, `bl_num`, `bkg_cap`, `booking_num`, `master_bl`, `orig_bl_num`, `export_ref_cap`, `service_mode_upper`, `voyage_cap`, `voyage_display`, `p0_page_tag`, `form_version_footer`
    - Pre-formatted HTML (`Markup`): `carrier_code_html`
    - List (`list[str]`): `export_ref_lines`
    - Booleans (`bool` — `{% if ... %}` ONLY, NEVER `{{ ... }}`!): `voyage_in_top_left`, `voyage_in_top_right`, `bare_waybill`, `booking_before_bl`
    - Exact conditional patterns:
      `{% if doc.status_badge %}<span class="badge">{{ doc.status_badge }}</span>{% endif %}` (NEVER hardcode `NEGOTIABLE` or `BARE WAYBILL`!)
      `{% if doc.voyage_in_top_left %}<div>{{ doc.voyage_cap }}: <b>{{ doc.voyage_display }}</b></div>{% endif %}`
      `{% if doc.voyage_in_top_right %}<div>{{ doc.voyage_cap }}: <b>{{ doc.voyage_display }}</b></div>{% endif %}`
      `{% if doc.master_bl %}<div>Master B/L: {{ doc.master_bl }}</div>{% endif %}`
      `{% if doc.orig_bl_num %}<div>Orig. B/L: {{ doc.orig_bl_num }}</div>{% endif %}`
      `{% if doc.carrier_code_html %}<div>{{ doc.carrier_code_html }}</div>{% endif %}`
      `{% if doc.service_mode_upper %}<div>{{ doc.service_mode_upper }}</div>{% endif %}`
      `{% if doc.p0_page_tag %}<div>{{ doc.p0_page_tag }}</div>{% endif %}`
  * `parties`:
    - `parties.shipper` (`cap: str`, `html: Markup`, `present: bool`)
    - `parties.consignee` (`cap: str`, `html: Markup`, `present: bool`)
    - `parties.notify` (`cap: str`, `html: Markup`, `present: bool`)
    - `parties.notify2_upper` (`cap: str`, `html: Markup`, `present: bool`) — MUST render when `parties.notify2_upper.present`!
    - `parties.forwarding` (`cap: str`, `html: Markup`, `present: bool`, `show_empty_box: bool`) — render when `present` or `show_empty_box`!
    - `parties.delivery_agent` (`cap: str`, `html: Markup`, `present: bool`, `show_empty_box: bool`) — MUST render ONCE in the brief's `da_zone` when `present` (or empty captioned box when `show_empty_box`)! NEVER render `parties.delivery_agent` twice!
    - `parties.carrier_office` (`cap: str`, `html: Markup`, `present: bool`) — render when `present` (mutually exclusive with `delivery_agent`)!
  * `route`:
    - `route.pre_carriage`, `route.place_of_receipt`, `route.vessel`, `route.pol`, `route.pod`, `route.place_of_delivery` (each has `cap: str`, `html: Markup`, `text: str`)
    - `route.voyage` (`cap: str`, `html: Markup`, `text: str`, `show_in_route: bool`) — MUST render when `route.voyage.show_in_route`!
    - `route.transshipment` (`cap: str`, `html: Markup`, `text: str`, `present: bool`) — MUST render when `route.transshipment.present`!
    - `route.origin_upper` (`cap: str`, `html: Markup`, `present: bool`) — MUST render when `route.origin_upper.present`!
  * `cargo`:
    - `cargo.columns` (list of `col` dicts with `col.header_html: Markup`, `col.width_pct: float`, `col.body_html: Markup`, `col.align: str`, `col.is_num: bool`) — MUST iterate `{% for col in cargo.columns %}` for BOTH headers and body cells! Use `table-layout: fixed; width: 100%;` and generous horizontal cell padding (`4px 5.5px`) so PP-OCRv6 NEVER merges adjacent cargo columns!
    - `cargo.n_cols: int`, `cargo.totals_html: Markup`, `cargo.mid_disclaimer: str`, `cargo.stamp_html: Markup` (render `cargo.stamp_html` inside a `position: relative` cargo wrapper!)
  * `footer`:
    - `footer.upper_legal_cap: str`, `footer.upper_legal_html: Markup` (render only when `footer.upper_legal_html` and `not typo.is_very_dense`!)
    - `footer.lower_clauses_html: Markup` (render when `footer.lower_clauses_html` and `not typo.is_dense`!)
    - `footer.freight_block_html: Markup` (ALWAYS render when `footer.freight_block_html` — contains freight checkboxes/table!)
    - `footer.freight_cap: str`, `footer.freight_summary_html: Markup`, `footer.empty_payable_at_caption: bool` (`bool` ONLY — NEVER print `{{ footer.empty_payable_at_caption }}`! Always render `footer.freight_cap` + `footer.freight_summary_html`!)
    - `footer.originals_cap: str`, `footer.originals_html: Markup` (ALWAYS render!)
    - `footer.pdi_cap: str`, `footer.pdi_html: Markup`, `footer.date_cap: str`, `footer.date_html: Markup` (ALWAYS render BOTH `pdi` and `date` boxes — they already handle combined vs split Place of Issue / Date of Issue / Shipped on Board accurately!)
    - `footer.witness_clause: str` (render cleanly above/beside signature)
    - `footer.sig_cap: str`, `footer.sig_html: Markup` (ALWAYS render BOTH `sig_cap` AND `sig_html` — `sig_cap` frequently holds `Signed for the Carrier <carrierName>`!)
    - `footer.corporate_html: Markup` (render cleanly in the footer when `footer.corporate_html and not typo.is_very_dense` — provides realistic carrier HQ/Tel/Fax contrast!)
  * **PARTY TYPOGRAPHY & BOOKING/B/L ORDER (v33b):**
    - NEVER add CSS `font-weight: bold` to party values or `::first-line` of party cells (`parties.*.html` already controls bold vs uniform-weight party names organically!).
    - Strictly honor the brief's Booking vs B/L placement (`BOOKING ON THE LEFT | B/L ON THE RIGHT`, `BOOKING ABOVE B/L`, or dynamic `{% if doc.booking_before_bl %}`).
  * `typo`:
    - Numbers/strings: `base_pt`, `cargo_pt`, `cap_pt`, `micro_pt`, `title_pt`, `wm_pt`, `bl_pt`, `body_lh`, `cargo_lh`, `cell_pad_v`, `body_font`, `data_font`, `title_font`, `accent_color`, `border_color`, `header_bg`, `caption_color`, `border_width_px`, `scan_kern_css`, `total_est`
    - Booleans (`bool` — `{% if ... %}` ONLY!): `banner_inverted`, `is_dense`, `is_very_dense`
- **COLOR & CONTRAST SAFETY (ZERO-TOLERANCE — PREVENTS INVISIBLE OCR TEXT!)**:
  * `typo.header_bg` is ALWAYS a **LIGHT pastel tint** (`#efefef`..`#f8fafc`). ALWAYS pair `typo.header_bg` with DARK text (`#111`, `{{ typo.accent_color }}`, or `{{ typo.caption_color }}`). **NEVER put white `#fff` / `#ffffff` text on `typo.header_bg`!**
  * `typo.accent_color` is ALWAYS a **DARK corporate color** (`#111111`, `#163a5f`, `#6b1d2b`, `#0f4c81`, etc.). Whenever you use `background: {{ typo.accent_color }}` (e.g. dark banner or `{% if typo.banner_inverted %}`), you MUST set white text on the container AND ALL descendants (e.g. `.tXX-inv, .tXX-inv * { color: #ffffff !important; }`) so `.micro`/`.sub`/`.small` carrier lines NEVER render dark `caption_color` on dark `accent_color`!
- **ZERO OVERFLOW, ZERO FOOTER OVERLAP, & ZERO CLIPPING**:
  * `.jt-sheet` ALREADY provides authentic physical page margins (`x1..x2`, `y1..y2`). NEVER add large outer millimeter padding (`padding: 8mm..14mm`) on `.tXX-wrap`! Keep `.tXX-wrap` outer padding `0` to `2px`, and use `padding: {{ typo.cell_pad_v }}px 5.5px` (scaled `px`, NEVER fixed `mm`!) on cells/sections so dense documents compress smoothly!
  * Every vertical section (header, parties, route, footer) MUST use `flex: 0 0 auto;` while the cargo section uses **`flex: 1 0 auto;`** — **NEVER write `min-height: 0` anywhere in `<style>`** (in static PDF print, `min-height: 0` lets `.cargo` shrink smaller than its own table so the footer overlaps directly on top of cargo rows!).
  * **NEVER set `overflow: hidden`, `max-height`, or `text-overflow: ellipsis` on ANY inner cell or sub-container** (only the root `.tXX-wrap` itself may have `overflow: hidden`)!
  * **B/L Number & Booking Number Anti-Clipping:** Give the B/L Number box generous width (`>= 26%` of sheet width, or full-width row inside a narrow right column), set `font-size: min({{ typo.bl_pt }}pt, 10pt); overflow-wrap: anywhere; word-break: break-word; padding-right: 6px;`, and NEVER put `white-space: nowrap` on B/L Number, Booking Number, Carrier, or Party values!
  * Guard optional decorative/legal filler (`footer.upper_legal_html`, `footer.lower_clauses_html`, `footer.corporate_html`, `doc.form_version_footer`) with `{% if not typo.is_very_dense %}` so dense documents NEVER push footer dates/signatures off-page!
- **ZERO BANNED PHRASES, ZERO FORCED UPPERCASE, & ZERO REAL CARRIERS**:
  * NEVER write `text-transform: uppercase` anywhere in `<style>` (caption casing is pre-formatted in title/upper/mixed_inst by the realizer to match real mixed-case B/Ls!).
  * NEVER hardcode any real shipping line name (no Maersk, MSC, CMA CGM, Hapag-Lloyd, COSCO, Evergreen, OOCL, ONE, Yang Ming, ZIM, HMM, Wan Hai, PIL, DHL, DSV, etc.).
  * NEVER hardcode `"SEA WAYBILL"`, `"BARE WAYBILL"`, standalone `"NEGOTIABLE"`, `"AS ARRANGED"`, `"BOOKING / EXPORT REFERENCES"`, `"SHIPPER / EXPORTER"`, `"PORT OF SHIPMENT"`, or `"NO. OF ORIGINAL B(S)/L"` anywhere in the template! Always use `doc.status_badge` and the caption variables from `doc` / `parties` / `route` / `footer`!

OUTPUT FORMAT:
Return ONLY the raw Jinja2 HTML+CSS template (`<style>...</style>` followed by `<div class="...">...</div>`). Do NOT wrap in markdown explanation text outside optional ```html fences."""


def _make_standard_p0_blueprint() -> MacroLayoutBlueprint:
    """Create a clean non-overlapping Page-0 Flow blueprint for deterministic stress-testing."""
    def _bx(x1: float, y1: float, x2: float, y2: float) -> MacroZoneBox:
        return MacroZoneBox(
            present=True, x1=x1, y1=y1, x2=x2, y2=y2,
            font_height_norm=0.010, line_pitch_norm=0.014, align="left",
        )

    fine: dict[str, MacroZoneBox] = {name: MacroZoneBox(present=False) for name in FINE_SLOT_NAMES}
    fine.update(
        {
            "header_banner": _bx(0.510, 0.025, 0.965, 0.090),
            "bl_number": _bx(0.510, 0.092, 0.740, 0.145),
            "booking_export_ref": _bx(0.742, 0.092, 0.965, 0.145),
            "shipper": _bx(0.035, 0.025, 0.505, 0.135),
            "consignee": _bx(0.035, 0.138, 0.505, 0.238),
            "notify": _bx(0.035, 0.240, 0.505, 0.315),
            "forwarding_agent": _bx(0.510, 0.148, 0.965, 0.228),
            "delivery_agent": _bx(0.510, 0.230, 0.965, 0.315),
            "pre_carriage": _bx(0.035, 0.318, 0.270, 0.355),
            "place_of_receipt": _bx(0.272, 0.318, 0.505, 0.355),
            "vessel_voyage": _bx(0.035, 0.357, 0.505, 0.396),
            "port_of_loading": _bx(0.510, 0.318, 0.965, 0.355),
            "port_of_discharge": _bx(0.510, 0.357, 0.738, 0.396),
            "place_of_delivery": _bx(0.740, 0.357, 0.965, 0.396),
            "cargo_header": _bx(0.035, 0.400, 0.965, 0.432),
            "cargo_body": _bx(0.035, 0.434, 0.965, 0.720),
            "freight_terms": _bx(0.035, 0.785, 0.505, 0.950),
            "declared_totals": _bx(0.510, 0.785, 0.965, 0.825),
            "place_of_issue": _bx(0.510, 0.828, 0.738, 0.872),
            "issue_sob_date": _bx(0.740, 0.828, 0.965, 0.872),
            "signature_stamp": _bx(0.510, 0.875, 0.965, 0.950),
        }
    )
    zones: dict[str, MacroZoneBox] = {name: MacroZoneBox(present=False) for name in MACRO_ZONE_NAMES}
    zones.update(
        {
            "header_banner": _bx(0.510, 0.025, 0.965, 0.090),
            "bl_number": _bx(0.510, 0.092, 0.965, 0.145),
            "shipper": _bx(0.035, 0.025, 0.505, 0.135),
            "consignee": _bx(0.035, 0.138, 0.505, 0.238),
            "notify": _bx(0.035, 0.240, 0.505, 0.315),
            "delivery_agent": _bx(0.510, 0.230, 0.965, 0.315),
            "route_vessel": _bx(0.035, 0.318, 0.965, 0.396),
            "cargo_header": _bx(0.035, 0.400, 0.965, 0.432),
            "cargo_body": _bx(0.035, 0.434, 0.965, 0.720),
            "footer_issue": _bx(0.035, 0.785, 0.965, 0.950),
        }
    )
    return MacroLayoutBlueprint(
        blueprint_id="v33_stress_p0",
        source_document_id="stress_bp",
        label_source="generated_dit_flow",
        page_aspect_ratio=0.707,
        condition=LayoutCondition(
            page_bucket="1_page",
            form_style="semi_ruled",
            carrier_tier="major_liner",
            container_bucket="1_ctr",
            negotiability="non_negotiable",
            corridor="uae",
        ),
        zones=zones,
        fine_slots=fine,
        cargo_columns=CargoColumnSubGrid(
            marks_x1=0.035,
            marks_x2=0.250,
            pkgs_x1=0.250,
            pkgs_x2=0.350,
            desc_x1=0.350,
            desc_x2=0.740,
            weight_x1=0.740,
            weight_x2=0.860,
            volume_x1=0.860,
            volume_x2=0.965,
            has_vertical_rules=True,
        ),
        aux_slots=AuxLayoutSlots(stamp_rect=(0.72, 0.60, 0.89, 0.66)),
        row_hints=RowSharingHints(),
    )


def build_10_stress_scenarios(pb: dict[str, Any]) -> list[dict[str, Any]]:
    """Build 10 deterministic, maximally diverse adversarial Page-0 stress scenarios."""
    cases: list[dict[str, Any]] = []
    # Sample 10 base specs from distinct seeds, then explicitly pin adversarial edge cases!
    base_seeds = [330101, 330117, 330131, 330149, 330163, 330179, 330193, 330211, 330227, 330241]
    for idx, sd in enumerate(base_seeds):
        _cond, scen, rmeta = sample_r35_document_spec(seed=sd, phrase_bank=pb)
        scen = copy.deepcopy(scen)
        rmeta = copy.deepcopy(rmeta)
        tgt = scen["target"]
        opts = scen["render_options"]
        # Always single-page Page-0 stress tests (all containers stay on Page 0!)
        opts["all_ctrs_on_rider"] = False
        opts["delivery_agent_on_rider"] = False
        opts["hs_on_rider"] = False
        opts["net_wt_on_rider"] = False
        opts["handling_on_rider"] = False
        opts["party_id_on_rider"] = False
        opts["marks_on_rider"] = False
        rmeta["scan_profile"] = "digital" if idx % 3 != 2 else "scan"
        rmeta["dpi"] = 190 if rmeta["scan_profile"] == "digital" else 185

        if idx == 0:
            # S0: Standard 1-ctr UAE digital + booking + SCAC + origin upper box + upper DA
            tgt["documentType"] = "BILL_OF_LADING"
            tgt["negotiability"] = "non_negotiable"
            tgt["numberOfOriginals"] = 3
            tgt["bookingNumber"] = "BKNV4829103"
            tgt["transport"]["carrierCode"] = "NVLU"
            tgt["containerInformation"] = [
                {
                    "equipmentIdentifier": f"NVLU527653{compute_iso6346_check_digit('NVLU', '527653')}",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "GENERAL_PURPOSE",
                    "seals": [{"sealNumber": "SL527653"}],
                }
            ]
            tgt["goodsItemDetails"][0]["origin"] = {"name": "TURKEY", "identifier": "TRIZM"}
            tgt["parties"]["deliveryAgent"] = {
                "name": "AL BADA MARITIME AGENCY LLC",
                "addressLine": "BLDG:4 JEBEL ALI FREE ZONE, DUBAI, UNITED ARAB EMIRATES",
                "country": "UNITED ARAB EMIRATES",
                "contactDetails": {"phoneNumbers": ["048812345"], "emailAddresses": ["ops@albadamaritime.ae"]},
            }
            opts.update({
                "delivery_agent_placement": "upper",
                "delivery_agent_in_footer": False,
                "origin_placement": "upper_box",
                "combined_place_date_issue": True,
                "sob_only_in_cargo": False,
                "separate_vessel_voyage_boxes": False,
                "voyage_in_top_left_header": False,
                "voyage_in_top_right_header": False,
            })
        elif idx == 1:
            # S1: Dense 5-ctr cargo + long colon/slash/paren addresses + footer DA!
            tgt["parties"]["shipper"]["addressLine"] = (
                "PLOT NO:14, 2/F GIDC INDUSTRIAL ESTATE PHASE III, STATE: GUJARAT (395002), INDIA"
            )
            tgt["parties"]["shipper"]["country"] = "INDIA"
            tgt["parties"]["consignee"]["addressLine"] = (
                "UNIT 402/B, AL QUOZ INDUSTRIAL AREA 3, P.O. BOX 48192, DUBAI, UNITED ARAB EMIRATES"
            )
            tgt["parties"]["consignee"]["country"] = "UNITED ARAB EMIRATES"
            tgt["parties"]["deliveryAgent"] = {
                "name": "KHALIJ PORT LOGISTICS SERVICES L.L.C.",
                "addressLine": "OFFICE 1204, PORT RASHID TOWER, DUBAI, U.A.E.",
                "country": "UNITED ARAB EMIRATES",
                "contactDetails": {"phoneNumbers": ["+971 4 398 1200"], "contactName": "TARIQ AL MANSOORI"},
            }
            tgt["goodsItemDetails"][0]["origin"] = {"name": "ITALY"}
            ctrs_5 = []
            for k, pref in enumerate(("TCKU481201", "GESU629104", "MSDU741298", "TEMU512093", "BEAU883102")):
                eid = f"{pref}{compute_iso6346_check_digit(pref[:4], pref[4:])}"
                ctrs_5.append(
                    {
                        "equipmentIdentifier": eid,
                        "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                        "typeCategory": "GENERAL_PURPOSE",
                        "seals": [{"sealNumber": f"SL88{k}9102"}],
                    }
                )
            tgt["containerInformation"] = ctrs_5
            opts.update({
                "delivery_agent_placement": "footer",
                "delivery_agent_in_footer": True,
                "keep_3_5_ctrs_on_p0": True,
                "slash_ctr_rows": True,
                "per_ctr_measures": {},
                "per_ctr_p0_rider_total_mode": False,
                "stack_per_ctr_wt_above_total": False,
                "combined_place_date_issue": True,
            })
        elif idx == 2:
            # S2: 0-ctr breakbulk + forwardingAgent + notify2_in_upper + dedicated transshipment!
            tgt.pop("containerInformation", None)
            tgt["parties"]["forwardingAgent"] = {
                "name": "HANSA NORDIC FREIGHT FORWARDING GMBH",
                "addressLine": "AM SANDTORKAI 52, 20457 HAMBURG, GERMANY",
                "country": "GERMANY",
            }
            tgt["parties"]["notifyParties"] = [
                {
                    "name": "NILE DELTA CUSTOMS CLEARANCE CO.",
                    "addressLine": "18 EL HORREYA RD, ALEXANDRIA, EGYPT",
                    "country": "EGYPT",
                    "sameAs": None,
                },
                {
                    "name": "DELTA BANK TRADE FINANCE S.A.E.",
                    "addressLine": "45 ZAMALEK ST, CAIRO, EGYPT",
                    "country": "EGYPT",
                    "sameAs": None,
                },
            ]
            tgt["route"]["portOfDischarge"] = {"name": "ALEXANDRIA", "country": "EGYPT"}
            tgt["route"]["transshipmentPort"] = {"name": "SINGAPORE"}
            tgt["parties"].pop("deliveryAgent", None)
            opts.update({
                "notify2_in_upper": True,
                "transshipment_dedicated_cell": True,
                "per_ctr_measures": {},
                "slash_ctr_rows": False,
            })
        elif idx == 3:
            # S3: Bare SEA_WAYBILL (0 'SEA WAYBILL' leaks!) + freight checkbox mode!
            tgt["documentType"] = "SEA_WAYBILL"
            tgt["negotiability"] = "non_negotiable"
            tgt["numberOfOriginals"] = 0
            tgt["freight"] = {"paymentArrangement": "prepaid"}
            opts.update({
                "freight_checkbox_mode": True,
                "empty_payable_at_caption": False,
                "freight_payable_keyword_distractor": "",
            })
        elif idx == 4:
            # S4: Addressless shipper + bare TO ORDER consignee + sameAs notify + empty DA/fwd boxes!
            tgt["negotiability"] = "negotiable"
            tgt["documentType"] = "BILL_OF_LADING"
            tgt["parties"]["shipper"] = {"name": "ORION METALS TRADING FZE"}
            tgt["parties"].pop("consignee", None)
            tgt["parties"]["notifyParties"] = [
                {
                    "name": "GULF INDUSTRIAL IMPORTS LLC",
                    "addressLine": "PLOT 88 SHARJAH INDUSTRIAL AREA, SHARJAH, UAE",
                    "country": "UNITED ARAB EMIRATES",
                    "sameAs": None,
                }
            ]
            tgt["parties"].pop("deliveryAgent", None)
            tgt["parties"].pop("forwardingAgent", None)
            opts.update({
                "bare_to_order_consignee": True,
                "empty_delivery_agent_box": True,
                "empty_forwarding_agent_box": True,
                "carrier_office_distractor_lines": [],
            })
        elif idx == 5:
            # S5: Split PLACE OF ISSUE / DATE OF ISSUE (`issueDate != sobDate`) + separate vessel/voyage!
            tgt["placeOfIssue"] = {"name": "ROTTERDAM", "country": "NETHERLANDS"}
            tgt["issueDate"] = "2024-12-18"
            tgt["shippedOnBoardDate"] = "2024-12-15"
            tgt["transport"]["vesselName"] = "NORDIC POLARIS"
            tgt["transport"]["voyageNumber"] = "428W"
            tgt["transport"]["vesselImoNumber"] = f"964821{compute_imo_check_digit('964821')}"
            opts.update({
                "combined_place_date_issue": False,
                "sob_only_in_cargo": False,
                "separate_vessel_voyage_boxes": True,
                "voyage_in_top_left_header": False,
                "voyage_in_top_right_header": False,
                "date_format": "dd_mmm_yyyy",
            })
        elif idx == 6:
            # S6: Top-left voyage + masterBillOfLadingNumber + originalBillOfLadingNumber + bl_bare_numeric_ref!
            tgt["documentType"] = "HOUSE_BILL_OF_LADING"
            tgt["billOfLadingNumber"] = "TRVU6382497230"
            tgt["masterBillOfLadingNumber"] = "MBL918273645"
            tgt["originalBillOfLadingNumber"] = "OBL554433221"
            tgt["bookingNumber"] = "BKTR4419283"
            tgt["transport"]["voyageNumber"] = "041E24"
            opts.update({
                "voyage_in_top_left_header": True,
                "voyage_in_top_right_header": False,
                "bl_bare_numeric_ref": "6382497230",
            })
        elif idx == 7:
            # S7: Top-right voyage + carrier_office_distractor (no DA) + signature_only carrier placement!
            tgt["parties"].pop("deliveryAgent", None)
            tgt["transport"]["carrierName"] = "BALTIKA CONTAINER NAVIGATION A/S"
            tgt["transport"]["voyageNumber"] = "902S"
            opts.update({
                "unbranded_logo_only": False,
                "carrier_placement_style": "signature_only",
                "carrier_in_signature_only": True,
                "voyage_in_top_left_header": False,
                "voyage_in_top_right_header": True,
                "carrier_office_distractor_cap": "CARRIER ORIGIN BRANCH",
                "carrier_office_distractor_lines": [
                    "BALTIKA CONTAINER NAVIGATION A/S (Origin Desk)",
                    "Hafenstrasse 12, Bremen, Germany",
                ],
            })
        elif idx == 8:
            # S8: Reefer + DG + 6-col dedicated seal + size_prefix ctr ID + mid_cargo DA!
            tgt["containerInformation"] = [
                {
                    "equipmentIdentifier": f"AMFU872935{compute_iso6346_check_digit('AMFU', '872935')}",
                    "sizeCategory": "FORTY_FOOT_HIGH_CUBE",
                    "typeCategory": "REFRIGERATED",
                    "seals": [{"sealNumber": "RF442190", "sealingParty": "CARRIER"}],
                    "temperatureSetpoint": {"value": -18.0, "unit": "celsius"},
                    "verifiedGrossMass": {"value": 24850.5, "unit": "kilogram"},
                }
            ]
            tgt["goodsItemDetails"][0]["dangerousGoods"] = [
                {
                    "unNumber": "1993",
                    "hazardCategory": "FLAMMABLE_LIQUIDS",
                    "packingGroupCategory": "MEDIUM_DANGER",
                }
            ]
            tgt["goodsItemDetails"][0]["handlingInstructions"] = ["VENTILATION CLOSED", "KEEP DRY"]
            tgt["parties"]["deliveryAgent"] = {
                "name": "RED SEA MARITIME CLEARANCE AGENT",
                "addressLine": "PORT SAID FREE ZONE, EGYPT",
                "country": "EGYPT",
            }
            opts.update({
                "cargo_table_mode": "dedicated_seal_6col",
                "ctr_id_surface_style": "size_prefix",
                "delivery_agent_placement": "mid_cargo",
                "delivery_agent_in_footer": False,
                "per_ctr_measures": {},
                "slash_ctr_rows": False,
            })
        else:
            # S9: Compact 3-col cargo + 2 realistic containers + null freight + sob_only_in_cargo + serviceMode footer + scan!
            tgt.pop("freight", None)
            ctrs_2 = []
            for k, (pref, sz, seal_no) in enumerate(
                (("NVLU541820", "FORTY_FOOT_HIGH_CUBE", "SL440912"), ("KRLU719405", "TWENTY_FOOT", "SL440913"))
            ):
                eid = f"{pref}{compute_iso6346_check_digit(pref[:4], pref[4:])}"
                ctrs_2.append(
                    {
                        "equipmentIdentifier": eid,
                        "sizeCategory": sz,
                        "typeCategory": "GENERAL_PURPOSE",
                        "seals": [{"sealNumber": seal_no}],
                    }
                )
            tgt["containerInformation"] = ctrs_2
            tgt["serviceMode"] = {
                "loadMode": "FULL_CONTAINER_LOAD",
                "originHandover": "CONTAINER_YARD",
                "destinationHandover": "CONTAINER_YARD",
            }
            tgt["shippedOnBoardDate"] = "2025-03-10"
            tgt["issueDate"] = "2025-03-11"
            opts.update({
                "cargo_table_mode": "compact_3col_cargo",
                "sm_placement": "footer",
                "sob_only_in_cargo": True,
                "sob_in_cargo": True,
                "freight_checkbox_mode": False,
                "empty_payable_at_caption": False,
                "per_ctr_measures": {},
            })
            rmeta["scan_profile"] = "scan"
            rmeta["dpi"] = 185

        # Keep splitGoodsPlacement clean with any overridden containerInformation
        if "containerInformation" in tgt:
            valid_ids = {c["equipmentIdentifier"] for c in tgt["containerInformation"]}
            sgp = tgt["goodsItemDetails"][0].get("splitGoodsPlacement") or []
            if any(x.get("equipmentIdentifier") not in valid_ids for x in sgp):
                tgt["goodsItemDetails"][0].pop("splitGoodsPlacement", None)
        else:
            tgt["goodsItemDetails"][0].pop("splitGoodsPlacement", None)

        cases.append(
            {
                "stress_idx": idx,
                "seed": sd,
                "scenario": scen,
                "render_meta": rmeta,
            }
        )
    return cases


def _strip_code_fences(raw: str) -> str:
    s = str(raw or "").strip()
    m = re.search(r"```(?:html|jinja2?|django)?\s*\n(.*?)```", s, flags=re.I | re.S)
    if m:
        return m.group(1).strip()
    s = re.sub(r"^```(?:html|jinja2?|django)?\s*", "", s, flags=re.I)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _extract_critical_strings(tgt: dict[str, Any]) -> list[tuple[str, str]]:
    """Extract critical target leaves for fast pre-OCR HTML completeness verification."""
    out: list[tuple[str, str]] = []
    for k in ("billOfLadingNumber", "bookingNumber", "masterBillOfLadingNumber", "originalBillOfLadingNumber"):
        if tgt.get(k):
            out.append((k, str(tgt[k])))
    tr = tgt.get("transport") or {}
    for k in ("vesselName", "voyageNumber", "carrierName", "carrierCode", "vesselImoNumber"):
        if tr.get(k):
            out.append((f"transport.{k}", str(tr[k])))
    rt = tgt.get("route") or {}
    for k in ("portOfLoading", "portOfDischarge", "placeOfReceipt", "placeOfDelivery", "finalDestination", "transshipmentPort"):
        v = rt.get(k)
        if isinstance(v, dict) and v.get("name"):
            out.append((f"route.{k}", str(v["name"])))
    pts = tgt.get("parties") or {}
    for role in ("shipper", "consignee", "deliveryAgent", "forwardingAgent", "consolidator"):
        p = pts.get(role)
        if isinstance(p, dict):
            if p.get("name"):
                out.append((f"parties.{role}.name", str(p["name"])))
            if p.get("addressLine"):
                out.append((f"parties.{role}.addressLine", str(p["addressLine"])))
            cd = p.get("contactDetails") or {}
            if cd.get("contactName"):
                out.append((f"parties.{role}.contactName", str(cd["contactName"])))
            for ph in cd.get("phoneNumbers") or []:
                out.append((f"parties.{role}.phone", str(ph)))
            for em in cd.get("emailAddresses") or []:
                out.append((f"parties.{role}.email", str(em)))
            for pid in p.get("partyIdentifiers") or []:
                out.append((f"parties.{role}.pid", str(pid["value"])))
    for i_np, np_obj in enumerate(pts.get("notifyParties") or []):
        if isinstance(np_obj, dict) and not np_obj.get("sameAs"):
            if np_obj.get("name"):
                out.append((f"parties.notifyParties[{i_np}].name", str(np_obj["name"])))
            if np_obj.get("addressLine"):
                out.append((f"parties.notifyParties[{i_np}].addressLine", str(np_obj["addressLine"])))
    g0 = (tgt.get("goodsItemDetails") or [{}])[0]
    if g0.get("description"):
        out.append(("goodsItemDetails[0].description", str(g0["description"])))
    if (g0.get("origin") or {}).get("name"):
        out.append(("goods.origin.name", str(g0["origin"]["name"])))
    if (g0.get("origin") or {}).get("identifier"):
        out.append(("goods.origin.identifier", str(g0["origin"]["identifier"])))
    for hi in g0.get("handlingInstructions") or []:
        out.append(("goods.handling", str(hi)))
    for c in tgt.get("containerInformation") or []:
        out.append(("ctr.id", str(c["equipmentIdentifier"])))
        for sl in c.get("seals") or []:
            out.append(("ctr.seal", str(sl["sealNumber"])))
    if (tgt.get("placeOfIssue") or {}).get("name"):
        out.append(("placeOfIssue", str(tgt["placeOfIssue"]["name"])))
    frt = tgt.get("freight") or {}
    if (frt.get("paymentPlace") or {}).get("name"):
        out.append(("freight.paymentPlace", str(frt["paymentPlace"]["name"])))
    return out


def validate_template_html_fast(
    brief: TemplateBrief,
    source_j2: str,
    stress_cases: list[dict[str, Any]],
    bp: MacroLayoutBlueprint,
    pb: dict[str, Any],
    scratch_dir: Path,
) -> tuple[list[str], list[tuple[dict[str, Any], str, dict[str, Any]]]]:
    """Run fast Python static + 10-scenario HTML stress validation on a candidate `.html.j2`."""
    errors: list[str] = []
    if "<style" not in source_j2.lower() or "</style>" not in source_j2.lower():
        errors.append("Template must contain a <style>...</style> block.")
    if "<div" not in source_j2.lower():
        errors.append("Template must contain a root <div> layout container.")
    if re.search(r"<!doctype|<html\b|<head\b|<body\b|class=[\"']page[\"']", source_j2, re.I):
        errors.append("Template must NOT include <!doctype>/<html>/<head>/<body> or <div class='page'>.")
    if _FORBIDDEN_CSS_RE.search(source_j2):
        errors.append("Template contains forbidden CSS (@page, position:fixed, or page-break:always).")
    # Static CSS safety gates preventing recurring OCR overlap, clipping, and invisible-contrast bugs
    style_blocks = re.findall(r"<style\b[^>]*>(.*?)</style>", source_j2, flags=re.I | re.S)
    css_raw = "\n".join(style_blocks)
    if re.search(r"min-height\s*:\s*0(?:px|mm|pt|%)?\s*[;}'\"]", source_j2, re.I):
        errors.append(
            "Template contains `min-height: 0` (in <style> or inline style) which lets cells shrink behind the footer and cause text overlap! "
            "Remove `min-height: 0` and use `flex: 1 0 auto;` on the cargo section."
        )
    if re.search(r"text-overflow\s*:\s*ellipsis", source_j2, re.I):
        errors.append("Template contains `text-overflow: ellipsis` which silently truncates target text!")
    if re.search(r"text-transform\s*:\s*uppercase", source_j2, re.I):
        errors.append("Template contains `text-transform: uppercase` which destroys mixed-case caption diversity! Remove it.")
    if re.search(r"\bBARE\s+WAYBILL\b", source_j2, re.I):
        errors.append("Template hardcodes internal phrase 'BARE WAYBILL'! Use `doc.status_badge` instead.")
    if re.search(r"(?<!NON[- ])\bNEGOTIABLE\b", re.sub(r"\{#.*?#\}", "", source_j2, flags=re.S), re.I):
        errors.append("Template hardcodes standalone 'NEGOTIABLE' (causes Gate-B conflict on non-negotiable B/Ls)! Use `doc.status_badge`.")
    if re.search(r"padding[^;{}]*\b(?:[5-9]|\d{2,})mm\b", css_raw, re.I):
        errors.append(
            "CSS uses large millimeter padding (>=5mm) inside `.jt-sheet` (which already applies page margins). "
            "Use `0..2px` on `.tXX-wrap` and `{{ typo.cell_pad_v }}px` on inner cells!"
        )
    # Parse CSS declarations cleanly (neutralizing Jinja tags so `{` / `}` inside `{{ ... }}` never splits CSS blocks)
    css_for_rules = re.sub(r"\{%.*?%\}", "\n", css_raw, flags=re.S)
    css_for_rules = re.sub(r"\{\{(.*?)\}\}", lambda m: f"__J_{m.group(1).strip()}__", css_for_rules, flags=re.S)
    for m_rule in re.finditer(r"([^{}]+)\{([^{}]+)\}", css_for_rules):
        sel = " ".join(m_rule.group(1).split())
        decl = m_rule.group(2)
        if re.search(r"background(?:-color)?\s*:[^;]*typo\.header_bg", decl, re.I) and re.search(
            r"(?<!-)color\s*:\s*(?:#fff\b|#ffffff\b|white\b|rgba?\(\s*255\s*,\s*255\s*,\s*255)", decl, re.I
        ):
            errors.append(
                f"CSS rule `{sel}` sets white text on light `typo.header_bg` (invisible to OCR)! "
                "Use dark text on `typo.header_bg`, or `background: {{ typo.accent_color }}` for white text."
            )
        if re.search(r"overflow(?:-x|-y)?\s*:\s*hidden", decl, re.I):
            sel_parts = [p.strip() for p in sel.split(",")]
            if not all(re.fullmatch(r"\.[a-z]\d+-wrap(?:\.[a-z0-9_-]+)?", sp, re.I) for sp in sel_parts):
                errors.append(
                    f"CSS rule `{sel}` sets `overflow: hidden` on an inner element (clips long B/L numbers or addresses)! "
                    "Only root `.tXX-wrap` / `.fXX-wrap` may use `overflow: hidden`."
                )
    if "banner_inverted" in source_j2 and "caption_color" in css_raw:
        if not re.search(
            r"(?:inv|dark|banner)[^{]*\*\s*\{[^}]*color\s*:\s*(?:#fff|#ffffff|white|rgba\(\s*255\s*,\s*255\s*,\s*255)",
            css_for_rules,
            re.I,
        ):
            errors.append(
                "Template uses `typo.banner_inverted` and `typo.caption_color`, so it MUST include an explicit "
                "descendant rule (e.g. `.tXX-inv, .tXX-inv * { color: #ffffff !important; }`) so `.micro`/`.sub` "
                "carrier lines never render dark text on a dark inverted banner!"
            )
    if "banner_inverted" in source_j2 and not re.search(
        r"background(?:-color)?\s*:[^;\n]*(?:typo\.accent_color|#[0-5][0-9a-f]{2,5})",
        css_for_rules,
        re.I,
    ):
        errors.append(
            "Template uses `typo.banner_inverted` with white text, so its inverted banner class MUST explicitly set "
            "`background: {{ typo.accent_color }};` — otherwise inverted banners render invisible white text on white!"
        )
    for pat in _FORBIDDEN_BRAND_PATTERNS:
        m_br = pat.search(source_j2)
        if m_br:
            errors.append(f"Template hardcodes forbidden real carrier brand: {m_br.group(0)!r}")
            break
    for cname, cpat in _BANNED_CRUTCH_PATTERNS:
        if cpat.search(source_j2):
            errors.append(f"Template hardcodes banned crutch phrase: {cname!r}")
    if re.search(r"\bSEA\s+WAYBILL\b", source_j2, re.I):
        errors.append("Template hardcodes 'SEA WAYBILL' (violates bare-waybill zero-leak invariant!).")
    if errors:
        return errors, []

    # Write candidate into temporary folder so `compile_flow_document_to_html` exercises the EXACT production path
    tmp_dir = scratch_dir / brief.template_id
    tmp_dir.mkdir(parents=True, exist_ok=True)
    (tmp_dir / f"{brief.template_id}.html.j2").write_text(source_j2, encoding="utf-8")
    (tmp_dir / f"{brief.template_id}.meta.json").write_text(
        json.dumps(
            {
                "template_id": brief.template_id,
                "archetype": brief.archetype,
                "form_style": brief.form_style,
                "da_zone": brief.da_zone,
                "weight": 1.0,
                "validated": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    clear_jinja_template_pool_cache()

    theme_list = tuple(THEMES.values()) if isinstance(THEMES, dict) else tuple(THEMES)
    rendered_docs: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    for case in stress_cases:
        s_idx = case["stress_idx"]
        scen = copy.deepcopy(case["scenario"])
        opts = dict(scen.get("render_options") or {})
        opts["structural_engine"] = "jinja_pool"
        opts["jinja_pool_dir"] = str(tmp_dir)
        opts["jinja_template_id"] = brief.template_id
        opts["scan_profile"] = str(case["render_meta"]["scan_profile"])
        scen["render_options"] = opts
        try:
            html_out, meta = compile_flow_document_to_html(
                bp,
                [],
                scen,
                seed=case["seed"] + 2000,
                theme_override=theme_list[s_idx % len(theme_list)],
                phrase_bank=pb,
            )
        except Exception as exc:
            errors.append(f"Stress S{s_idx} Jinja render crash: {type(exc).__name__}: {exc}")
            return errors, []

        # Strip <style> before text verification so CSS rules don't pollute plain text
        body_only = re.sub(r"<style\b[^>]*>.*?</style>", " ", html_out, flags=re.I | re.S)
        plain = " ".join(html_lib.unescape(re.sub(r"<[^>]+>", " ", body_only)).split())
        plain_u = plain.upper()
        plain_alnum = re.sub(r"[^a-z0-9]", "", plain.lower())

        # Verify 100% critical target leaf presence in HTML (respecting disjoint_verbatim_segments!)
        disjoint_map = meta.get("disjoint_verbatim_segments") or {}
        for field_k, val in _extract_critical_strings(scen["target"]):
            segs = disjoint_map.get(field_k)
            if segs:
                for seg in segs:
                    seg_alnum = re.sub(r"[^a-z0-9]", "", str(seg).lower())
                    if seg_alnum and seg_alnum not in plain_alnum:
                        errors.append(f"Stress S{s_idx} DROPPED disjoint segment {field_k}={seg!r} from rendered HTML!")
                        if len(errors) >= 8:
                            return errors, []
            else:
                val_alnum = re.sub(r"[^a-z0-9]", "", val.lower())
                if val_alnum and val_alnum not in plain_alnum:
                    errors.append(f"Stress S{s_idx} DROPPED {field_k}={val!r} from rendered HTML!")
                    if len(errors) >= 8:
                        return errors, []

        # Verify single-print deliveryAgent
        da_obj = (scen["target"].get("parties") or {}).get("deliveryAgent")
        if da_obj and da_obj.get("name"):
            da_nm = str(da_obj["name"]).strip().upper()
            cnt_da = plain_u.count(da_nm)
            if cnt_da != 1:
                errors.append(
                    f"Stress S{s_idx} deliveryAgent {da_nm!r} printed {cnt_da} times (must be EXACTLY 1)!"
                )
        # Verify NO raw Python boolean ('True'/'False') leaked from printing a bool flag with {{ ... }}!
        if re.search(r"\b(?:True|False)\b", plain):
            errors.append(
                f"Stress S{s_idx} printed literal Python boolean True/False! Use boolean flags ONLY inside {{% if ... %}}, never {{{{ ... }}}}."
            )
            return errors, []
        # Verify bare waybill zero leak
        if meta.get("bare_waybill") and "SEA WAYBILL" in plain_u:
            errors.append(f"Stress S{s_idx} bare WAYBILL leaked 'SEA WAYBILL'!")
        # Verify split place/date of issue on S5
        if s_idx == 5 and "PLACE AND DATE OF ISSUE" in plain_u:
            errors.append("Stress S5 collapsed split Place of Issue / Date of Issue into 'PLACE AND DATE OF ISSUE'!")

        rendered_docs.append((case, html_out, meta))

    return errors, rendered_docs


async def _author_one_template_async(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    brief: TemplateBrief,
    stress_cases: list[dict[str, Any]],
    bp: MacroLayoutBlueprint,
    pb: dict[str, Any],
    scratch_dir: Path,
    *,
    api_key: str,
    model: str,
    reasoning_effort: str,
    max_retries: int,
) -> dict[str, Any]:
    prefix = brief.template_id.split("_", 1)[0]
    user_prompt = (
        f"Author ONE complete, visually crisp, 100% donor-free Jinja2 HTML+CSS B/L template:\n"
        f"- template_id: `{brief.template_id}`\n"
        f"- CSS root scope class: `.{prefix}-wrap` (ALL CSS selectors must start with `.{prefix}-wrap`)\n"
        f"- archetype: `{brief.archetype}`\n"
        f"- form_style: `{brief.form_style}`\n"
        f"- deliveryAgent physical zone (`da_zone`): `{brief.da_zone}`\n"
        f"- STRUCTURAL LAYOUT BRIEF:\n  {brief.brief}\n\n"
        f"Remember: return ONLY `<style>...</style>` followed by `<div class=\"{prefix}-wrap\">...</div>`. "
        f"Ensure EVERY documented field renders when present, zero fields drop, zero double-printed deliveryAgent, "
        f"and layout compresses smoothly on dense 5-container docs without pushing footer off the bottom of `.jt-sheet`."
    )
    sys_msg: dict[str, Any] = (
        {
            "role": "system",
            "content": [{"type": "text", "text": AUTHOR_SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        }
        if model.startswith("anthropic/")
        else {"role": "system", "content": AUTHOR_SYSTEM_PROMPT}
    )
    messages: list[dict[str, Any]] = [sys_msg, {"role": "user", "content": user_prompt}]
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://documentparsing.local",
        "X-Title": "DocumentParsing-v33-TemplatePool",
    }

    total_cost = 0.0
    last_errors: list[str] = []
    for attempt in range(1, max_retries + 2):
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": 0.65 if attempt == 1 else 0.35,
            "max_tokens": 16000,
            "usage": {"include": True},
        }
        if reasoning_effort and reasoning_effort.lower() not in ("none", "off"):
            payload["reasoning"] = {"effort": reasoning_effort}

        async with sem:
            resp = await client.post(OPENROUTER_CHAT_URL, headers=headers, json=payload, timeout=180.0)
        if resp.status_code != 200:
            last_errors = [f"HTTP {resp.status_code}: {resp.text[:300]}"]
            await asyncio.sleep(2.0 * attempt)
            continue
        body = resp.json()
        usage = body.get("usage") or {}
        total_cost += float(usage.get("cost") or 0.0)
        content = str(((body.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        src_j2 = _strip_code_fences(content)
        drafts_dir = scratch_dir.parent / "drafts"
        drafts_dir.mkdir(parents=True, exist_ok=True)
        (drafts_dir / f"{brief.template_id}.a{attempt}.html.j2").write_text(src_j2, encoding="utf-8")

        errs, rendered_docs = validate_template_html_fast(
            brief, src_j2, stress_cases, bp, pb, scratch_dir
        )
        if not errs:
            return {
                "template_id": brief.template_id,
                "ok": True,
                "attempts": attempt,
                "cost_usd": total_cost,
                "source_j2": src_j2,
                "rendered_docs": rendered_docs,
                "brief": brief,
            }
        last_errors = errs
        messages.append({"role": "assistant", "content": content})
        messages.append(
            {
                "role": "user",
                "content": (
                    "Your template FAILED automated 10-scenario stress validation with these EXACT errors:\n- "
                    + "\n- ".join(errs[:10])
                    + "\n\nFix EVERY single error above while keeping the requested structural layout brief intact. "
                    "Return ONLY the corrected `<style>...</style>` + `<div class=\"...\">...</div>`."
                ),
            }
        )

    return {
        "template_id": brief.template_id,
        "ok": False,
        "attempts": max_retries + 1,
        "cost_usd": total_cost,
        "errors": last_errors,
        "brief": brief,
    }


def build_flow_compiled_briefs(
    *,
    flow_count: int,
    pool_samples: int,
    seed: int,
    cfg_scale: float,
    pb: dict[str, Any],
    cache_path: Path,
    force_resample: bool = False,
    start_index: int = 1,
    seed_validated_dir: Path | None = None,
    s1_ckpt: Path | None = None,
) -> list[TemplateBrief]:
    """Sample diverse Flow-v5 Page-0 blueprints and compile them into `TemplateBrief` specs."""
    if cache_path.exists() and not force_resample:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(cached) >= flow_count:
            return [
                TemplateBrief(
                    template_id=str(row["template_id"]),
                    archetype=str(row["archetype"]),
                    form_style=str(row["form_style"]),
                    da_zone=str(row["da_zone"]),
                    brief=str(row["brief"]),
                    flow_compiled=True,
                    flow_summary=dict(row["flow_summary"]),
                )
                for row in cached[:flow_count]
            ]

    from document_ocr.synthesis.direct_layout.macro_layout.flow_model import (
        load_macro_dit_flow_checkpoint,
        sample_dit_flow_blueprints,
    )

    eff_s1_ckpt = s1_ckpt or S1_CKPT
    print(
        f"[Flow Template Compiler] Loading Stage-1 Flow ({eff_s1_ckpt}) & sampling {pool_samples} candidate blueprints...",
        flush=True,
    )
    s1_model = load_macro_dit_flow_checkpoint(eff_s1_ckpt, device="cpu")
    # Stratified form_style override on 35% of draws ensures rich open_text + semi_ruled + ruled_grid supply
    style_cycle = ("ruled_grid", "semi_ruled", "open_text")
    conds = [
        sample_r35_document_spec(
            seed=seed + i * 23,
            phrase_bank=pb,
            form_style_override=style_cycle[i % 3] if (i % 3 == 2 or i < pool_samples // 3) else None,
        )[0]
        for i in range(pool_samples)
    ]
    bps = sample_dit_flow_blueprints(
        s1_model,
        conds,
        n_steps=24,
        cfg_scale=cfg_scale,
        seed=seed + 1009,
        device="cpu",
        id_prefix="flow_tpl",
    )
    seed_vecs: list[list[float]] = []
    if seed_validated_dir is not None and seed_validated_dir.exists():
        for mp in sorted(seed_validated_dir.glob("*.meta.json")):
            mobj = json.loads(mp.read_text(encoding="utf-8"))
            fs = mobj.get("flow_summary")
            if isinstance(fs, dict) and isinstance(fs.get("geom_vector"), list):
                seed_vecs.append(fs["geom_vector"])
    if seed_vecs:
        print(
            f"[Flow Template Compiler] Orthogonalizing against {len(seed_vecs)} existing validated Flow template vectors...",
            flush=True,
        )
    selected = select_diverse_flow_blueprints(
        bps,
        target_count=flow_count,
        seed_vectors=seed_vecs or None,
    )
    out_briefs: list[TemplateBrief] = []
    cache_rows: list[dict[str, Any]] = []
    for idx, (bp_i, sm_i) in enumerate(selected, start=start_index):
        tid = f"f{idx:03d}_{sm_i.carrier_tier[:3]}_{sm_i.header_pos}_{sm_i.form_style[:4]}_r{sm_i.route_rows}_{sm_i.da_zone[:5]}" if idx >= 100 else f"f{idx:02d}_{sm_i.carrier_tier[:3]}_{sm_i.header_pos}_{sm_i.form_style[:4]}_r{sm_i.route_rows}_{sm_i.da_zone[:5]}"
        fb: FlowCompiledBrief = compile_blueprint_to_brief(bp_i, template_id=tid, summary=sm_i)
        sm_dict = fb.summary.to_meta_dict()
        out_briefs.append(
            TemplateBrief(
                template_id=fb.template_id,
                archetype=fb.archetype,
                form_style=fb.form_style,
                da_zone=fb.da_zone,
                brief=fb.brief,
                flow_compiled=True,
                flow_summary=sm_dict,
            )
        )
        cache_rows.append(
            {
                "template_id": fb.template_id,
                "archetype": fb.archetype,
                "form_style": fb.form_style,
                "da_zone": fb.da_zone,
                "brief": fb.brief,
                "flow_summary": sm_dict,
                "ascii_wireframe": fb.ascii_wireframe,
            }
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache_rows, indent=2), encoding="utf-8")
    print(
        f"[Flow Template Compiler] Selected {len(out_briefs)} orthogonal coherent Flow-v5 blueprints -> {cache_path}",
        flush=True,
    )
    return out_briefs


async def run_phase_generate(args: argparse.Namespace) -> None:
    pool_root = Path(args.out_dir)
    cand_dir = pool_root / "candidates"
    scratch_dir = pool_root / "_scratch_validate"
    default_stress_name = "stress_ocr_batch_flow" if args.mode == "flow" else "stress_ocr_batch"
    stress_dir = Path(args.stress_dir) if args.stress_dir else (pool_root / default_stress_name)
    stress_html_dir = stress_dir / "html"
    cand_dir.mkdir(parents=True, exist_ok=True)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    stress_html_dir.mkdir(parents=True, exist_ok=True)

    pb = load_carrier_phrase_bank()
    bp = _make_standard_p0_blueprint()
    stress_cases = build_10_stress_scenarios(pb)

    active_briefs: list[TemplateBrief] = []
    if args.mode in ("manual", "all"):
        active_briefs.extend(TEMPLATE_BRIEFS)
    if args.mode in ("flow", "all"):
        flow_cache = Path(args.flow_cache_path) if args.flow_cache_path else (pool_root / "flow_compiled_briefs.json")
        flow_briefs = build_flow_compiled_briefs(
            flow_count=int(args.flow_count),
            pool_samples=int(args.flow_pool_samples),
            seed=int(args.flow_seed),
            cfg_scale=float(args.flow_cfg),
            pb=pb,
            cache_path=flow_cache,
            force_resample=bool(args.force_resample_flow),
            start_index=int(args.flow_start_index),
            seed_validated_dir=(pool_root / "validated") if args.seed_existing_flow else None,
            s1_ckpt=Path(args.s1_ckpt) if args.s1_ckpt else None,
        )
        active_briefs.extend(flow_briefs)

    only_ids = {s.strip() for s in str(args.only_ids or "").split(",") if s.strip()}
    briefs = [b for b in active_briefs if (not only_ids or b.template_id in only_ids)]
    api_key = load_openrouter_api_key()

    # Reuse already-cached passing candidates unless `--force` or explicitly in `--only-ids`
    to_generate: list[TemplateBrief] = []
    ready_results: list[dict[str, Any]] = []
    for b in briefs:
        c_tpl = cand_dir / f"{b.template_id}.html.j2"
        if c_tpl.exists() and (not args.force) and (not only_ids):
            src = c_tpl.read_text(encoding="utf-8")
            errs, rdocs = validate_template_html_fast(b, src, stress_cases, bp, pb, scratch_dir)
            if not errs:
                ready_results.append(
                    {"template_id": b.template_id, "ok": True, "attempts": 0, "cost_usd": 0.0, "source_j2": src, "rendered_docs": rdocs, "brief": b}
                )
                continue
        to_generate.append(b)

    print(
        f"[v33 Template Pool: Generate mode={args.mode}] cached_ok={len(ready_results)} | to_author={len(to_generate)} "
        f"| model={args.model} reasoning={args.reasoning} conc={args.concurrency}",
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
                    b,
                    stress_cases,
                    bp,
                    pb,
                    scratch_dir,
                    api_key=api_key,
                    model=args.model,
                    reasoning_effort=args.reasoning,
                    max_retries=args.max_retries,
                )
                for b in to_generate
            ]
            for coro in asyncio.as_completed(tasks):
                res = await coro
                total_cost += float(res.get("cost_usd") or 0.0)
                tid = res["template_id"]
                if res["ok"]:
                    (cand_dir / f"{tid}.html.j2").write_text(res["source_j2"], encoding="utf-8")
                    meta_obj: dict[str, Any] = {
                        "template_id": tid,
                        "archetype": res["brief"].archetype,
                        "form_style": res["brief"].form_style,
                        "da_zone": res["brief"].da_zone,
                        "weight": 1.0,
                        "validated": False,
                        "author_model": args.model,
                        "flow_compiled": bool(res["brief"].flow_compiled),
                    }
                    if res["brief"].flow_summary is not None:
                        meta_obj["flow_summary"] = res["brief"].flow_summary
                    (cand_dir / f"{tid}.meta.json").write_text(
                        json.dumps(meta_obj, indent=2),
                        encoding="utf-8",
                    )
                    ready_results.append(res)
                    print(
                        f"  [PASS HTML 10/10] {tid:48s} | attempts={res['attempts']} | cost=${res['cost_usd']:.4f}",
                        flush=True,
                    )
                else:
                    print(
                        f"  [FAIL HTML]       {tid:48s} | attempts={res['attempts']} | errs={res['errors'][:2]}",
                        flush=True,
                    )

    # Rebuild full stress OCR batch manifest across ALL passing candidates in `active_briefs`
    all_passing: list[tuple[TemplateBrief, list[tuple[dict[str, Any], str, dict[str, Any]]]]] = []
    ready_by_id = {r["template_id"]: r for r in ready_results if r["ok"]}
    for b in active_briefs:
        if b.template_id in ready_by_id:
            all_passing.append((b, ready_by_id[b.template_id]["rendered_docs"]))
            continue
        c_tpl = cand_dir / f"{b.template_id}.html.j2"
        if c_tpl.exists():
            errs, rdocs = validate_template_html_fast(b, c_tpl.read_text(encoding="utf-8"), stress_cases, bp, pb, scratch_dir)
            if not errs:
                all_passing.append((b, rdocs))

    manifest_rows: list[dict[str, Any]] = []
    for b, rdocs in all_passing:
        for case, html_str, html_meta in rdocs:
            doc_id = f"{b.template_id}__s{case['stress_idx']:02d}"
            (stress_html_dir / f"{doc_id}.html").write_text(html_str, encoding="utf-8")
            manifest_rows.append(
                {
                    "documentId": doc_id,
                    "seed": case["seed"],
                    "html_rel": f"html/{doc_id}.html",
                    "render_meta": case["render_meta"],
                    "html_meta": {**html_meta, "candidate_template_id": b.template_id, "stress_idx": case["stress_idx"]},
                    "target": case["scenario"]["target"],
                }
            )

    (stress_dir / "batch_manifest.json").write_text(
        json.dumps(
            {
                "n_docs": len(manifest_rows),
                "total_pages": len(manifest_rows),
                "base_seed": 330100,
                "documents": manifest_rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    shutil.rmtree(scratch_dir, ignore_errors=True)
    print(
        f"[DONE Generate mode={args.mode} in {time.perf_counter() - t0:.1f}s] passing_candidates={len(all_passing)}/{len(active_briefs)} "
        f"| stress_docs={len(manifest_rows)} | total_api_cost=${total_cost:.4f} -> {stress_dir}",
        flush=True,
    )


def run_phase_select(args: argparse.Namespace) -> None:
    pool_root = Path(args.out_dir)
    cand_dir = pool_root / "candidates"
    val_dir = Path(args.validated_out_dir) if args.validated_out_dir else (pool_root / "validated")
    prev_dir = val_dir.parent / f"{val_dir.name}_previews" if args.validated_out_dir else (pool_root / "previews")

    stress_dirs: list[Path] = []
    if args.stress_dir:
        stress_dirs.append(Path(args.stress_dir))
    elif args.mode == "flow":
        stress_dirs.append(pool_root / "stress_ocr_batch_flow")
    elif args.mode == "all":
        stress_dirs.extend([pool_root / "stress_ocr_batch", pool_root / "stress_ocr_batch_flow"])
    else:
        stress_dirs.append(pool_root / "stress_ocr_batch")
    seen_resolved = {p.resolve() for p in stress_dirs}
    for extra in args.extra_stress_dirs or []:
        p_ex = Path(extra)
        if p_ex.resolve() not in seen_resolved:
            stress_dirs.append(p_ex)
            seen_resolved.add(p_ex.resolve())

    by_tpl: dict[str, list[dict[str, Any]]] = {}
    ocr_prev_dirs: list[Path] = []
    for s_dir in stress_dirs:
        rec_path = s_dir / "batch_records.jsonl"
        if not rec_path.exists():
            raise FileNotFoundError(f"Missing GPU OCR output {rec_path}; run --phase ocr in WSL first.")
        ocr_prev_dirs.append(s_dir / "previews")
        with rec_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                did = str(rec.get("documentId") or "")
                tid = did.rsplit("__s", 1)[0]
                by_tpl.setdefault(tid, []).append(rec)

    brief_by_id = {b.template_id: b for b in TEMPLATE_BRIEFS}
    survivors: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    print(
        f"=== v33/v34 POST-OCR TEMPLATE QUALITY GATE ({len(by_tpl)} candidates x 10 stress docs | mode={args.mode}) ===",
        flush=True,
    )
    for tid in sorted(by_tpl.keys()):
        recs = sorted(by_tpl[tid], key=lambda r: str(r.get("documentId") or ""))
        fails: list[str] = []
        tot_p = tot_c = 0
        fp_vecs: list[np.ndarray] = []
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

            fit_err = fit_rejection(rec.get("html_meta") or {}, len(pgs_raw))
            if fit_err is not None:
                fails.append(f"{s_tag}: {fit_err}")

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
            all_u = all_txt.upper()
            da = ((rec.get("target") or {}).get("parties") or {}).get("deliveryAgent")
            if da and da.get("name"):
                da_nm = str(da["name"]).strip().upper()
                # Check first 18 chars in case long name wrapped across 2 OCR lines
                probe = da_nm[:18]
                occ = all_u.count(probe)
                if occ == 0:
                    fails.append(f"{s_tag}: deliveryAgent missing in OCR ({probe!r})")
                elif occ >= 2:
                    fails.append(f"{s_tag}: deliveryAgent double-printed ({occ}x) in OCR")
            if (rec.get("target") or {}).get("documentType") == "SEA_WAYBILL":
                if s_tag == "s03" and "SEA WAYBILL" in all_u:
                    # Only fail if html_meta had bare_waybill=True
                    hm = rec.get("html_meta") or {}
                    if hm.get("bare_waybill"):
                        fails.append(f"{s_tag}: bare WAYBILL leaked 'SEA WAYBILL' in OCR")

            f26, fp174 = extract_spatial_audit_features(rec)
            fp_vecs.append(fp174)
            reg_counts.append(int(f26[2]))  # regions_p0
            max_y2s.append(float(f26[22]))  # max_y2

        tpl_src_path = cand_dir / f"{tid}.html.j2"
        if tpl_src_path.is_file():
            tpl_src = tpl_src_path.read_text(encoding="utf-8")
            for cname, cpat in _BANNED_CRUTCH_PATTERNS:
                if cpat.search(tpl_src):
                    fails.append(f"template source hardcodes banned crutch tell {cname!r}")

        mean_regs = float(np.mean(reg_counts)) if reg_counts else 0.0
        peak_y2 = float(np.max(max_y2s)) if max_y2s else 1.0
        if mean_regs < 36.0:
            fails.append(f"collapsed page density mean regions_p0={mean_regs:.1f} < 36")

        row_info = {
            "template_id": tid,
            "passed_leaves": tot_p,
            "total_leaves": tot_c,
            "leaf_pct": round(100.0 * tot_p / max(tot_c, 1), 3),
            "mean_regions_p0": round(mean_regs, 1),
            "max_y2": round(peak_y2, 4),
            "fails": fails,
        }
        if not fails and fp_vecs:
            row_info["mean_fp174"] = np.mean(np.vstack(fp_vecs), axis=0)
            survivors.append(row_info)
            print(
                f"  [PASS OCR 10/10] {tid:42s} | leaves={tot_p}/{tot_c} (100.0%) | reg_p0={mean_regs:5.1f} | max_y2={peak_y2:.3f}",
                flush=True,
            )
        else:
            rejected.append(row_info)
            print(
                f"  [REJECT OCR]     {tid:42s} | leaves={tot_p}/{tot_c} ({row_info['leaf_pct']:.2f}%) | {fails[:3]}",
                flush=True,
            )

    # Pairwise 174-D LayoutFP novelty filtering + greedy farthest-point diversity selection
    selected: list[dict[str, Any]] = []
    if survivors:
        fps = np.vstack([s["mean_fp174"] for s in survivors])
        norms = np.linalg.norm(fps, axis=1, keepdims=True) + 1e-9
        fps_u = fps / norms
        cos_mat = fps_u @ fps_u.T

        # Seed with existing validated templates if requested (strict monotonic expansion!)
        locked_ids: set[str] = set()
        if args.lock_existing_validated:
            existing_val = pool_root / "validated"
            if existing_val.exists():
                locked_ids = {p.name[: -len(".html.j2")] for p in existing_val.glob("*.html.j2")}

        chosen_idxs: list[int] = [i for i, s in enumerate(survivors) if s["template_id"] in locked_ids]
        if not chosen_idxs:
            chosen_idxs = [0]
        target_k = min(int(args.target_count), len(survivors))
        while len(chosen_idxs) < target_k:
            best_idx = -1
            best_max_cos = 2.0
            for j in range(len(survivors)):
                if j in chosen_idxs:
                    continue
                max_c = float(np.max(cos_mat[j, chosen_idxs]))
                if max_c < best_max_cos:
                    best_max_cos = max_c
                    best_idx = j
            if best_idx < 0 or best_max_cos >= float(args.max_pair_cos):
                break
            chosen_idxs.append(best_idx)

        for idx_s in chosen_idxs:
            item = dict(survivors[idx_s])
            other_cos = [float(cos_mat[idx_s, k]) for k in chosen_idxs if k != idx_s]
            item["max_pair_cos"] = round(max(other_cos), 4) if other_cos else 0.0
            item.pop("mean_fp174", None)
            selected.append(item)

    # Promote selected validated templates cleanly
    val_dir.mkdir(parents=True, exist_ok=True)
    prev_dir.mkdir(parents=True, exist_ok=True)
    for old_f in val_dir.glob("*"):
        old_f.unlink()

    for item in selected:
        tid = item["template_id"]
        b = brief_by_id.get(tid)
        shutil.copy2(cand_dir / f"{tid}.html.j2", val_dir / f"{tid}.html.j2")
        meta_src = json.loads((cand_dir / f"{tid}.meta.json").read_text(encoding="utf-8"))
        meta_src.update(
            {
                "validated": True,
                "stress_leaf_pct": item["leaf_pct"],
                "stress_mean_regions_p0": item["mean_regions_p0"],
                "stress_max_y2": item["max_y2"],
                "max_pair_cos_174d": item["max_pair_cos"],
                "archetype": b.archetype if b else meta_src.get("archetype", "custom"),
                "form_style": b.form_style if b else meta_src.get("form_style", "semi_ruled"),
                "da_zone": b.da_zone if b else meta_src.get("da_zone", "upper_right"),
            }
        )
        (val_dir / f"{tid}.meta.json").write_text(json.dumps(meta_src, indent=2), encoding="utf-8")
        # Copy first available preview PNG for visual QC
        for pdir in ocr_prev_dirs:
            found_prev = False
            for p_cand in sorted(pdir.glob(f"{tid}__s*_p0_ocr.png")):
                shutil.copy2(p_cand, prev_dir / f"{tid}_p0_ocr.png")
                found_prev = True
                break
            if found_prev:
                break

    report = {
        "mode": args.mode,
        "validated_out_dir": str(val_dir),
        "n_candidates_tested": len(by_tpl),
        "n_ocr_survivors": len(survivors),
        "n_promoted_validated": len(selected),
        "n_flow_compiled_promoted": sum(1 for s in selected if s["template_id"].startswith("f")),
        "n_manual_promoted": sum(1 for s in selected if s["template_id"].startswith("t")),
        "selected": selected,
        "rejected": rejected,
    }
    report_name = f"validation_report_{val_dir.name}.json" if args.validated_out_dir else "validation_report.json"
    (pool_root / report_name).write_text(json.dumps(report, indent=2), encoding="utf-8")
    clear_jinja_template_pool_cache()
    print(
        f"\n[DONE Select] OCR survivors={len(survivors)}/{len(by_tpl)} | Promoted validated={len(selected)} -> {val_dir}",
        flush=True,
    )
    if rejected:
        rej_ids = ",".join(r["template_id"] for r in rejected)
        print(f"  Rejected IDs (for optional targeted repair): {rej_ids}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate & stress-validate donor-free v33/v34 Jinja2 B/L templates.")
    ap.add_argument("--phase", choices=("generate", "select"), required=True)
    ap.add_argument("--mode", choices=("manual", "flow", "all"), default="manual")
    ap.add_argument("--out-dir", type=str, default=str(DEFAULT_POOL_ROOT))
    ap.add_argument("--stress-dir", type=str, default="")
    ap.add_argument("--extra-stress-dirs", nargs="*", default=[])
    ap.add_argument("--validated-out-dir", type=str, default="")
    ap.add_argument("--lock-existing-validated", action="store_true")
    ap.add_argument("--flow-count", type=int, default=75)
    ap.add_argument("--flow-start-index", type=int, default=1)
    ap.add_argument("--flow-cache-path", type=str, default="")
    ap.add_argument("--seed-existing-flow", action="store_true")
    ap.add_argument("--flow-pool-samples", type=int, default=1200)
    ap.add_argument("--flow-seed", type=int, default=340000)
    ap.add_argument("--flow-cfg", type=float, default=1.05)
    ap.add_argument("--s1-ckpt", type=str, default="")
    ap.add_argument("--force-resample-flow", action="store_true")
    ap.add_argument("--model", type=str, default="anthropic/claude-haiku-5.5")
    ap.add_argument("--reasoning", type=str, default="medium")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--only-ids", type=str, default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--target-count", type=int, default=24)
    ap.add_argument("--max-pair-cos", type=float, default=0.985)
    args = ap.parse_args()

    if args.phase == "generate":
        asyncio.run(run_phase_generate(args))
    else:
        run_phase_select(args)


if __name__ == "__main__":
    main()
