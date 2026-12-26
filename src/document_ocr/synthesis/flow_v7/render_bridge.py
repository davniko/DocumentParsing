"""Direct Vector PDF bridge, Fair Clerking simulator, and 3-panel visual inspection renderer.

Converts `GeneratedBlankForm` directly into `VectorPageSpec` using coherent document-level
appearance profiles (replacing the V2-dropped cosmetic heads), populates realistic synthetic
shipment facts fairly using `estimate_cell_capacity`, and renders side-by-side inspection PNGs:
  Panel 1: Raw model predictions with 3-state borders + overlap highlights + table tracks.
  Panel 2: Rasterized Blank Vector PDF (via `pypdfium2`).
  Panel 3: Rasterized Fair-Clerked Populated Vector PDF (via `pypdfium2`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pypdfium2 as pdfium
from PIL import Image, ImageDraw, ImageFont

from document_ocr.synthesis.flow_v7.schema import (
    MONETARY_GRID,
    GeneratedBlankForm,
    GeneratedRegion,
)
from document_ocr.synthesis.vector_pdf import (
    BorderWeight,
    PageGeometryValidationError,
    PdfFontFamily,
    RegionBorders,
    VectorDocumentSpec,
    VectorPageSpec,
    VectorRect,
    VectorRule,
    VectorTextLine,
    calibrate_font_size_pt,
    estimate_cell_capacity,
    render_vector_document_pdf_bytes,
    validate_page_geometry,
)

# ---------------------------------------------------------------------------
# Coherent document-level appearance profiles (handles dropped cosmetic heads)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RendererProfile:
    """Coherent blank-form + clerk typography and stroke profile."""

    name: str
    caption_font: PdfFontFamily
    caption_bold_font: PdfFontFamily
    entry_font: PdfFontFamily
    entry_bold_font: PdfFontFamily
    border_weight: BorderWeight
    stroke_rgb: tuple[float, float, float]
    caption_rgb: tuple[float, float, float]
    entry_rgb: tuple[float, float, float]
    header_tint_rgb: tuple[float, float, float] | None


RENDERER_PROFILES: tuple[RendererProfile, ...] = (
    RendererProfile(
        name="classic_carrier_sans",
        caption_font="Helvetica",
        caption_bold_font="Helvetica-Bold",
        entry_font="Helvetica",
        entry_bold_font="Helvetica-Bold",
        border_weight="thin",
        stroke_rgb=(0.18, 0.18, 0.18),
        caption_rgb=(0.22, 0.22, 0.22),
        entry_rgb=(0.04, 0.04, 0.04),
        header_tint_rgb=(0.93, 0.95, 0.97),
    ),
    RendererProfile(
        name="typewriter_manifest_mono",
        caption_font="Helvetica",
        caption_bold_font="Helvetica-Bold",
        entry_font="Courier",
        entry_bold_font="Courier-Bold",
        border_weight="thin",
        stroke_rgb=(0.16, 0.16, 0.16),
        caption_rgb=(0.20, 0.20, 0.20),
        entry_rgb=(0.03, 0.03, 0.03),
        header_tint_rgb=None,
    ),
    RendererProfile(
        name="traditional_serif_ruled",
        caption_font="Times-Roman",
        caption_bold_font="Times-Bold",
        entry_font="Helvetica",
        entry_bold_font="Helvetica-Bold",
        border_weight="hairline",
        stroke_rgb=(0.12, 0.12, 0.12),
        caption_rgb=(0.15, 0.15, 0.15),
        entry_rgb=(0.05, 0.05, 0.05),
        header_tint_rgb=None,
    ),
    RendererProfile(
        name="modern_forwarder_clean",
        caption_font="Helvetica",
        caption_bold_font="Helvetica-Bold",
        entry_font="Helvetica",
        entry_bold_font="Helvetica-Bold",
        border_weight="hairline",
        stroke_rgb=(0.14, 0.24, 0.36),
        caption_rgb=(0.12, 0.22, 0.34),
        entry_rgb=(0.05, 0.05, 0.05),
        header_tint_rgb=(0.94, 0.96, 0.99),
    ),
)

# Generic form captions (100% synthetic, standard maritime B/L terminology)
_ROLE_CAPTIONS: dict[str, str] = {
    "shipper": "SHIPPER / EXPORTER",
    "consignee": "CONSIGNEE",
    "notify": "NOTIFY PARTY (IF DIFFERENT FROM CONSIGNEE)",
    "also_notify": "ALSO NOTIFY PARTY",
    "forwarding_agent": "FORWARDING AGENT / REFERENCES",
    "delivery_agent": "FOR DELIVERY OF GOODS PLEASE APPLY TO",
    "bl_number": "B/L NO.",
    "booking_ref": "BOOKING NO.",
    "export_refs": "EXPORT REFERENCES",
    "service_contract": "SERVICE CONTRACT NO.",
    "consignee_ref": "CONSIGNEE REFERENCE",
    "scac_code": "SCAC",
    "other_ref_box": "CARRIER REFERENCE",
    "pre_carriage": "PRE-CARRIAGE BY",
    "place_receipt": "PLACE OF RECEIPT",
    "vessel_voyage": "OCEAN VESSEL / VOYAGE NO.",
    "vessel_only": "OCEAN VESSEL",
    "voyage_only": "VOYAGE NO.",
    "port_loading": "PORT OF LOADING",
    "port_discharge": "PORT OF DISCHARGE",
    "place_delivery": "PLACE OF DELIVERY",
    "final_dest": "FINAL DESTINATION",
    "other_route_box": "ROUTING INSTRUCTIONS",
    "movement_or_service_type": "TYPE OF MOVEMENT",
    "total_pkgs_or_ctrs_words": "TOTAL NO. OF CONTAINERS OR PACKAGES (IN WORDS)",
    "carrier_receipt": "CARRIER'S RECEIPT",
    "declared_value": "SHIPPER'S DECLARED VALUE",
    "freight_charges": "FREIGHT & CHARGES",
    "freight_payable": "FREIGHT PAYABLE AT",
    "freight_totals": "TOTAL PREPAID / COLLECT",
    "num_originals": "NO. OF ORIGINAL B(s)/L",
    "issue_place_date": "PLACE AND DATE OF ISSUE",
    "place_of_issue": "PLACE OF ISSUE",
    "date_of_issue": "DATE OF ISSUE",
    "signature": "SIGNED ON BEHALF OF THE CARRIER",
    "sob_stamp": "SHIPPED ON BOARD",
    "page_number": "PAGE",
    "brand_logo": "MERIDIAN LINE",
    "document_title": "BILL OF LADING",
    "carrier_header_info": "MERIDIAN CONTAINER LINES LTD.",
    "container_header": "CONTAINER / SEAL / TYPE / WEIGHT / VOLUME",
    "container_schedule_band": "CONTAINER SCHEDULE",
    "margin_sidebar": "MERIDIAN CONTAINER LINES - ORIGINAL BILL OF LADING FORM REV. 2026",
    "other_static_box": "NOTICE TO MERCHANT",
}

_STATIC_ONLY_ROLES: frozenset[str] = frozenset(
    {
        "brand_logo",
        "document_title",
        "carrier_header_info",
        "cargo_header",
        "container_header",
        "legal_prose",
        "legal_col_1",
        "legal_col_2",
        "legal_col_3",
        "margin_sidebar",
        "other_static_box",
    }
)

_CARGO_COLUMN_TITLES: dict[int, tuple[str, ...]] = {
    2: ("MARKS & NOS. / DESCRIPTION OF GOODS", "WEIGHT / MEAS."),
    3: ("CONTAINER / MARKS", "DESCRIPTION OF GOODS", "GROSS WEIGHT / CBM"),
    4: ("CONTAINER / SEAL", "PKGS", "DESCRIPTION OF GOODS", "GROSS WT / MEAS"),
    5: ("CONTAINER / SEAL", "NO. OF PKGS", "DESCRIPTION OF GOODS", "GROSS WEIGHT", "MEASUREMENT"),
    6: ("CONTAINER NO.", "SEAL NO.", "PKGS", "DESCRIPTION OF GOODS", "GROSS WEIGHT", "MEASUREMENT"),
    7: ("CONTAINER", "SEAL", "TYPE", "PKGS", "DESCRIPTION OF GOODS", "GROSS WT", "MEAS."),
}

_FREIGHT_COLUMN_TITLES: dict[int, tuple[str, ...]] = {
    2: ("FREIGHT & CHARGES", "AMOUNT"),
    3: ("FREIGHT & CHARGES", "PREPAID", "COLLECT"),
    4: ("FREIGHT & CHARGES", "RATE / BASIS", "PREPAID", "COLLECT"),
    5: ("CHARGE", "BASIS", "RATE", "PREPAID", "COLLECT"),
    6: ("CHARGE", "BASIS", "RATE", "CURR", "PREPAID", "COLLECT"),
    7: ("CODE", "CHARGE", "BASIS", "RATE", "CURR", "PREPAID", "COLLECT"),
}

_LEGAL_CLAUSE_LINES: tuple[str, ...] = (
    "RECEIVED by the Carrier from the Shipper in apparent good order and condition unless",
    "otherwise indicated herein, the Goods or container(s) or package(s) said to contain",
    "the cargo herein mentioned, to be carried subject to all the terms and conditions on",
    "the face and reverse hereof from the place of receipt or port of loading to the port",
    "of discharge or place of delivery shown herein. In accepting this Bill of Lading the",
    "Merchant agrees to be bound by all stipulations, exceptions, terms and conditions.",
    "One original Bill of Lading duly endorsed must be surrendered in exchange for Goods.",
    "Jurisdiction: any claim arising hereunder shall be governed by applicable maritime law.",
)

_LEGAL_TERMS_COLUMN_TEXT: tuple[str, ...] = (
    "1. DEFINITIONS. Carrier means the party named on the face hereof. Merchant includes the "
    "Shipper, Consignee, Holder, and Owner of the Goods.",
    "2. CARRIER TARIFF. The terms of the Carrier applicable Tariff are incorporated herein and "
    "copies are obtainable upon request.",
    "3. WARRANTY. The Merchant warrants that in agreeing to the terms hereof he is or has the "
    "authority of the person owning the Goods.",
    "4. SUB-CONTRACTING. The Carrier shall be entitled to sub-contract on any terms the whole "
    "or any part of the carriage and handling.",
    "5. CARRIER RESPONSIBILITY. Port-to-port and multimodal liability regimes apply per "
    "applicable Hague-Visby or mandatory national statute.",
    "6. PACKAGE LIMITATION. Neither the Carrier nor the vessel shall become liable for loss "
    "exceeding statutory SDR limits unless declared.",
    "7. SHIPPER PACKED CONTAINERS. Carrier is not responsible for loss or damage caused by "
    "improper stowage, packing, or unsuitability.",
    "8. DANGEROUS GOODS. No Goods of an inflammable, explosive, or hazardous nature shall be "
    "tendered without prior written consent.",
    "9. FREIGHT AND CHARGES. Freight shall be deemed fully earned on receipt of Goods and "
    "payable without deduction or set-off.",
    "10. LIEN. Carrier shall have a lien on the Goods and any documents relating thereto for "
    "all sums payable under this contract.",
    "11. GENERAL AVERAGE. General Average shall be adjusted at any port or place at Carrier "
    "option in accordance with York-Antwerp Rules.",
    "12. LAW AND JURISDICTION. Except as otherwise provided herein, disputes shall be "
    "determined under the exclusive jurisdiction stated.",
)

# 100% synthetic maritime shipment scenarios for fair clerking validation (ZERO private data!)
_SYNTHETIC_SHIPMENTS: tuple[dict[str, Any], ...] = (
    {
        "carrier": "MERIDIAN CONTAINER LINES",
        "bl_number": "MRDN260481920",
        "booking_ref": "BKG-26-88412",
        "export_refs": "EXP-REF-44901 / PO 77102",
        "service_contract": "SC-2026-EU-9914",
        "consignee_ref": "IMP-DE-55210",
        "scac_code": "MRDN",
        "shipper": (
            "NORDIC PRECISION MACHINERY AB",
            "INDUSTRIVAGEN 44, GOTHENBURG",
            "SE-417 55 SWEDEN  VAT: SE556412890101",
        ),
        "consignee": (
            "ATLANTIC INDUSTRIAL SUPPLY LLC",
            "1820 HARBOR COMMERCE BLVD, STE 400",
            "SAVANNAH, GA 31405 USA  EIN: 58-2419083",
        ),
        "notify": (
            "COASTAL CUSTOMS BROKERAGE INC.",
            "905 BAY STREET, SAVANNAH, GA 31401",
            "TEL: +1-912-555-0148  EMAIL: OPS@COASTALCB.TEST",
        ),
        "also_notify": ("EASTERN LOGISTICS DESK LLC", "CHARLESTON, SC 29401 USA"),
        "forwarding_agent": ("SCANDIA FREIGHT FORWARDING AB", "FMC NO. 029418  GOTHENBURG"),
        "delivery_agent": ("MERIDIAN AGENCIES USA INC.", "210 EAST BAY ST, SAVANNAH GA 31401"),
        "pre_carriage": "FEEDER BALTIC STAR",
        "place_receipt": "GOTHENBURG CY",
        "vessel_only": "MV NORDIC HORIZON",
        "voyage_only": "042W",
        "vessel_voyage": "MV NORDIC HORIZON / 042W",
        "port_loading": "GOTHENBURG, SWEDEN",
        "port_discharge": "SAVANNAH, GA USA",
        "place_delivery": "SAVANNAH CFS",
        "final_dest": "ATLANTA, GA USA",
        "movement": "FCL / FCL CY-CY",
        "num_originals": "3 (THREE)",
        "place_of_issue": "GOTHENBURG",
        "date_of_issue": "14-APR-2026",
        "issue_place_date": "GOTHENBURG, 14-APR-2026",
        "freight_payable": "PREPAID AT GOTHENBURG",
        "declared_value": "USD 0.00 (NOT DECLARED)",
        "total_words": "SAY TWO (2) X 40FT HIGH CUBE CONTAINERS ONLY",
        "carrier_receipt": "2 X 40HC CONTAINERS (48 CRATES)",
        "signature": "MERIDIAN CONTAINER LINES AS CARRIER",
        "sob_stamp": "SHIPPED ON BOARD 14-APR-2026",
        "cargo_rows": (
            (
                "MRDU4829104 / SEAL ML882411",
                "24 CRATES",
                "HYDRAULIC PUMP ASSEMBLIES\nHS CODE: 8413.50\nSHIPPER'S LOAD, STOW & COUNT",
                "14,250.00 KGS",
                "46.400 CBM",
            ),
            (
                "MRDU4829219 / SEAL ML882412",
                "24 CRATES",
                "PRECISION VALVE MANIFOLDS\nHS CODE: 8481.20\nCLEAN ON BOARD",
                "13,890.00 KGS",
                "45.100 CBM",
            ),
        ),
        "freight_currency": "USD",
        "freight_rows": (
            ("OCEAN FREIGHT 40HC", "2 CNTR", "2,450.00", "4,900.00", ""),
            ("ORIGIN THC", "2 CNTR", "260.00", "520.00", ""),
            ("DESTINATION THC", "2 CNTR", "310.00", "", "620.00"),
        ),
        "freight_totals": "PREPAID: USD 5,420.00   COLLECT: USD 620.00",
    },
    {
        "carrier": "PACIFIC CREST SHIPPING CO.",
        "bl_number": "PCSU260917344",
        "booking_ref": "PBK-902311",
        "export_refs": "INV-2026-0881",
        "service_contract": "PC-SC-44021",
        "consignee_ref": "PO-NL-88310",
        "scac_code": "PCSU",
        "shipper": (
            "SOLARIS AGRO EXPORTS PTE LTD",
            "12 MARINA LINK, #14-08",
            "SINGAPORE 018982  UEN: 201844219K",
        ),
        "consignee": (
            "TO ORDER OF EUROTRADE BANK N.V.",
            "MAASBOULEVARD 110, 3011 TX ROTTERDAM",
            "THE NETHERLANDS",
        ),
        "notify": (
            "BENELUX FOODS IMPORT B.V.",
            "WAALHAVEN ZUIDZIJDE 52, ROTTERDAM",
            "TEL: +31-10-555-0192  EORI: NL854210944",
        ),
        "also_notify": ("RHINE PORT LOGISTICS B.V.", "ROTTERDAM, NL"),
        "forwarding_agent": ("STRAITS MARITIME LOGISTICS PTE", "SINGAPORE"),
        "delivery_agent": ("PACIFIC CREST EUROPE B.V.", "SEATTLEWEG 7, 3195 ND PERNIS"),
        "pre_carriage": "TRUCK / CY",
        "place_receipt": "JURONG PORT",
        "vessel_only": "MV PACIFIC VANGUARD",
        "voyage_only": "118W",
        "vessel_voyage": "MV PACIFIC VANGUARD / 118W",
        "port_loading": "SINGAPORE",
        "port_discharge": "ROTTERDAM, NETHERLANDS",
        "place_delivery": "ROTTERDAM CY",
        "final_dest": "ANTWERP, BELGIUM",
        "movement": "FCL / FCL PORT-PORT",
        "num_originals": "3 / THREE",
        "place_of_issue": "SINGAPORE",
        "date_of_issue": "21-MAY-2026",
        "issue_place_date": "SINGAPORE, 21-MAY-2026",
        "freight_payable": "COLLECT AT ROTTERDAM",
        "declared_value": "N/A",
        "total_words": "SAY ONE (1) X 20FT DRY CONTAINER ONLY",
        "carrier_receipt": "1 X 20GP CONTAINER (840 BAGS)",
        "signature": "PACIFIC CREST SHIPPING CO. AS AGENT",
        "sob_stamp": "ON BOARD 21-MAY-2026 SINGAPORE",
        "cargo_rows": (
            (
                "PCSU2194037 / SEAL PC773190",
                "840 BAGS",
                "ORGANIC ROASTED COCOA NIBS\nHS CODE: 1801.00\n"
                "NET WT: 21,000.00 KGS\nFREIGHT COLLECT",
                "21,420.00 KGS",
                "28.500 CBM",
            ),
        ),
        "freight_currency": "USD",
        "freight_rows": (
            ("OCEAN FREIGHT 20GP", "1 CNTR", "1,650.00", "", "1,650.00"),
            ("BUNKER ADJUSTMENT", "1 CNTR", "210.00", "", "210.00"),
            ("DOCUMENTATION FEE", "1 B/L", "85.00", "85.00", ""),
        ),
        "freight_totals": "PREPAID: USD 85.00   COLLECT: USD 1,860.00",
    },
    {
        "carrier": "VECTRA GLOBAL LINES",
        "bl_number": "VGLU261055281",
        "booking_ref": "VGL-771490",
        "export_refs": "SHP-2026-3319",
        "service_contract": "VGL-TP-2026-19",
        "consignee_ref": "WH-HAM-2091",
        "scac_code": "VGLU",
        "shipper": (
            "KANSAI POLYMER COMPONENTS KK",
            "3-14-2 NANKO-KITA, SUMINOE-KU",
            "OSAKA 559-0034 JAPAN",
        ),
        "consignee": (
            "HANSEATIC AUTOMOTIVE SYSTEMS GMBH",
            "AM SANDTORKAI 71, 20457 HAMBURG",
            "GERMANY  VAT: DE294810552",
        ),
        "notify": (
            "ELBE CLEARANCE & FREIGHT GMBH",
            "BROOKTORKAI 18, 20457 HAMBURG",
            "TEL: +49-40-555-0174",
        ),
        "also_notify": ("HANSEATIC WAREHOUSE LOGISTICS", "BREMEN, GERMANY"),
        "forwarding_agent": ("NIPPON PORT AGENCY CO. LTD", "OSAKA, JAPAN"),
        "delivery_agent": ("VECTRA GERMANY GMBH", "HAMBURG, GERMANY"),
        "pre_carriage": "BARGE OSAKA-KOBE",
        "place_receipt": "OSAKA CY",
        "vessel_only": "MV VECTRA AURORA",
        "voyage_only": "009W",
        "vessel_voyage": "MV VECTRA AURORA / 009W",
        "port_loading": "KOBE, JAPAN",
        "port_discharge": "HAMBURG, GERMANY",
        "place_delivery": "HAMBURG CY",
        "final_dest": "WOLFSBURG, GERMANY",
        "movement": "FCL / FCL CY-DOOR",
        "num_originals": "ZERO (SEA WAYBILL)",
        "place_of_issue": "KOBE",
        "date_of_issue": "03-JUN-2026",
        "issue_place_date": "KOBE, 03-JUN-2026",
        "freight_payable": "PREPAID AT KOBE",
        "declared_value": "NIL",
        "total_words": "SAY THREE (3) X 40FT CONTAINERS ONLY",
        "carrier_receipt": "3 X 40DV CONTAINERS (96 PALLETS)",
        "signature": "VECTRA GLOBAL LINES AS CARRIER",
        "sob_stamp": "SHIPPED ON BOARD 03-JUN-2026",
        "cargo_rows": (
            (
                "VGLU6011428 / SEAL VG40112",
                "32 PLTS",
                "INJECTION MOLDED POLYMER HOUSINGS\nHS CODE: 3926.90",
                "11,200.00 KGS",
                "52.000 CBM",
            ),
            (
                "VGLU6011590 / SEAL VG40113",
                "32 PLTS",
                "AUTOMOTIVE SENSOR BRACKETS\nHS CODE: 8708.29",
                "11,450.00 KGS",
                "53.100 CBM",
            ),
            (
                "VGLU6011612 / SEAL VG40114",
                "32 PLTS",
                "CABLE HARNESS CONDUITS\nHS CODE: 8544.30",
                "10,980.00 KGS",
                "51.800 CBM",
            ),
        ),
        "freight_currency": "USD",
        "freight_rows": (
            ("OCEAN FREIGHT 40DV", "3 CNTR", "2,200.00", "6,600.00", ""),
            ("LOW SULFUR SURCHARGE", "3 CNTR", "140.00", "420.00", ""),
            ("BILL OF LADING FEE", "1 B/L", "60.00", "60.00", ""),
        ),
        "freight_totals": "TOTAL PREPAID: USD 7,080.00",
    },
)


@dataclass(frozen=True)
class SlotCapacitySpec:
    """Exact fillable cell contract exposed to Fair Clerking & future DeepSeek Clerk Writer."""

    region_id: str
    semantic_role: str
    entry_box: tuple[float, float, float, float]
    max_lines: int
    max_chars_per_line: int
    font_family: PdfFontFamily
    font_size_pt: float


@dataclass(frozen=True)
class ClerkRenderReport:
    """Explicit diagnostic receipt from blank-form Vector PDF conversion & fair clerking."""

    form_id: str
    profile_name: str
    raw_valid: bool
    raw_overlap_pairs: int
    raw_out_of_bounds_count: int
    dropped_invalid_regions: int
    blank_geometry_valid: bool
    blank_geometry_error: str | None
    clerk_enabled: bool
    fillable_regions_total: int
    fillable_regions_populated: int
    cells_too_small: int
    truncated_cells: int
    cargo_columns_usable: bool
    freight_grid_requested: bool
    freight_columns_usable: bool
    clerk_geometry_valid: bool
    clerk_geometry_error: str | None
    slot_capacities: tuple[SlotCapacitySpec, ...]


def _wrap_text(text: str, max_chars: int) -> list[str]:
    if max_chars <= 2:
        return []
    lines: list[str] = []
    for raw_para in text.split("\n"):
        words = raw_para.split()
        if not words:
            continue
        cur = words[0]
        for w in words[1:]:
            if len(cur) + 1 + len(w) <= max_chars:
                cur = f"{cur} {w}"
            else:
                lines.append(cur[:max_chars])
                cur = w
        lines.append(cur[:max_chars])
    return lines


def _clamp_box_in_bounds(
    box: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    x1, y1, x2, y2 = box
    x1 = max(0.0, min(1.0, float(x1)))
    y1 = max(0.0, min(1.0, float(y1)))
    x2 = max(0.0, min(1.0, float(x2)))
    y2 = max(0.0, min(1.0, float(y2)))
    if x2 - x1 < 0.004 or y2 - y1 < 0.004:
        return None
    return (x1, y1, x2, y2)


def _select_profile(seed: int) -> RendererProfile:
    return RENDERER_PROFILES[abs(seed) % len(RENDERER_PROFILES)]


def _column_spans(
    x_starts: tuple[float, ...],
    box_x1: float,
    box_x2: float,
) -> list[tuple[float, float]]:
    """Build clean non-overlapping `[cx1, cx2]` spans inside `[box_x1, box_x2]`."""
    interior = [x for x in sorted(x_starts) if box_x1 + 0.015 < x < box_x2 - 0.015]
    edges = [box_x1, *interior, box_x2]
    spans: list[tuple[float, float]] = []
    for i in range(len(edges) - 1):
        if edges[i + 1] - edges[i] >= 0.025:
            spans.append((edges[i], edges[i + 1]))
    return spans


def _freight_grid(form: GeneratedBlankForm) -> GeneratedRegion | None:
    """Bind the single track only to an evidenced or uniquely requested grid."""
    charges = [r for r in form.regions if r.semantic_role == "freight_charges"]
    grids = [r for r in charges if r.region_kind == "freight_table"]
    if grids:
        if form.has_freight_table is False or len(grids) != 1:
            raise ValueError("Inconsistent local grid request for a single freight track")
        return grids[0]
    if form.has_freight_table is True:
        available = [r for r in charges if MONETARY_GRID.get(r.region_kind) is not False]
        if len(available) == 1:
            return available[0]
    return None


def _freight_cells(row: tuple[str, ...], currency: str, columns: int) -> tuple[str, ...]:
    name, basis, rate, prepaid, collect = row
    if columns == 2:
        return name, prepaid or collect
    if columns == 3:
        return name, prepaid, collect
    if columns == 4:
        return name, f"{basis} @ {rate}", prepaid, collect
    if columns == 5:
        return row
    # The seven-column form asks for a charge code that the fixtures omit.
    prefix = ("",) if columns == 7 else ()
    return (*prefix, name, basis, rate, currency, prepaid, collect)


def _payment_lines(
    shipment: dict[str, Any], *, payable: bool, max_lines: int, max_chars: int
) -> tuple[list[str], bool]:
    """Keep each charge with its payment direction. Never clip a choice mid-word."""
    items = [shipment["freight_payable"]] if payable else []
    for name, _, _, prepaid, collect in shipment["freight_rows"]:
        if bool(prepaid) == bool(collect):
            raise ValueError("A payment list requires exactly one direction per charge")
        items.append(f"{name} {'PREPAID' if prepaid else 'COLLECT'}")
    lines: list[str] = []
    compact = len(items) > max_lines
    for item in items:
        # A low, wide strip can fit multiple intact choices on each line.
        if compact and lines:
            inline = f"{lines[-1]} / {item}"
            if len(inline) <= max_chars:
                lines[-1] = inline
                continue
        if len(item) <= max_chars:
            parts = [item]
        else:
            if any(len(word) > max_chars for word in item.split()):
                return lines, True
            parts = _wrap_text(item, max_chars)
        if len(lines) + len(parts) > max_lines:
            return lines, True
        lines.extend(parts)
    return lines, False


def _region_entry_text(role: str, shipment: dict[str, Any], page_role: str) -> str | None:
    if role in _STATIC_ONLY_ROLES:
        return None
    mapping: dict[str, str] = {
        "shipper": "\n".join(shipment["shipper"]),
        "consignee": "\n".join(shipment["consignee"]),
        "notify": "\n".join(shipment["notify"]),
        "also_notify": "\n".join(shipment["also_notify"]),
        "forwarding_agent": "\n".join(shipment["forwarding_agent"]),
        "delivery_agent": "\n".join(shipment["delivery_agent"]),
        "bl_number": shipment["bl_number"],
        "booking_ref": shipment["booking_ref"],
        "export_refs": shipment["export_refs"],
        "service_contract": shipment["service_contract"],
        "consignee_ref": shipment["consignee_ref"],
        "scac_code": shipment["scac_code"],
        "other_ref_box": shipment["booking_ref"],
        "pre_carriage": shipment["pre_carriage"],
        "place_receipt": shipment["place_receipt"],
        "vessel_voyage": shipment["vessel_voyage"],
        "vessel_only": shipment["vessel_only"],
        "voyage_only": shipment["voyage_only"],
        "port_loading": shipment["port_loading"],
        "port_discharge": shipment["port_discharge"],
        "place_delivery": shipment["place_delivery"],
        "final_dest": shipment["final_dest"],
        "other_route_box": shipment["movement"],
        "movement_or_service_type": shipment["movement"],
        "total_pkgs_or_ctrs_words": shipment["total_words"],
        "carrier_receipt": shipment["carrier_receipt"],
        "declared_value": shipment["declared_value"],
        "freight_totals": shipment["freight_totals"],
        "num_originals": shipment["num_originals"],
        "issue_place_date": shipment["issue_place_date"],
        "place_of_issue": shipment["place_of_issue"],
        "date_of_issue": shipment["date_of_issue"],
        "signature": shipment["signature"],
        "sob_stamp": shipment["sob_stamp"],
        "page_number": "2 / 2" if page_role != "cover_bl" else "1 / 2",
    }
    return mapping.get(role)


def blank_form_to_vector_page(
    form: GeneratedBlankForm,
    *,
    profile: RendererProfile | None = None,
    seed: int = 0,
    include_clerk_entries: bool = False,
    clerk_scenario_idx: int = 0,
    page_width_pt: float = 595.28,
) -> tuple[VectorPageSpec, ClerkRenderReport]:
    """Convert `GeneratedBlankForm` into `VectorPageSpec` with optional Fair Clerking entries."""
    prof = profile if profile is not None else _select_profile(seed)
    shipment = _SYNTHETIC_SHIPMENTS[abs(clerk_scenario_idx) % len(_SYNTHETIC_SHIPMENTS)]
    aspect = max(0.55, min(1.45, float(form.aspect_ratio)))
    page_h_pt = page_width_pt / aspect

    rects: list[VectorRect] = []
    rules: list[VectorRule] = []
    blank_lines: list[VectorTextLine] = []
    clerk_lines: list[VectorTextLine] = []
    slot_specs: list[SlotCapacitySpec] = []

    dropped_invalid = 0
    fillable_total = 0
    fillable_populated = 0
    cells_too_small = 0
    truncated_cells = 0

    # Locate cargo/freight boxes for column divider anchoring
    cargo_hdr_box: tuple[float, float, float, float] | None = None
    cargo_body_box: tuple[float, float, float, float] | None = None
    freight_grid = _freight_grid(form)
    freight_usable = False

    valid_regions: list[tuple[GeneratedRegion, tuple[float, float, float, float]]] = []
    for reg in form.regions:
        clamped = _clamp_box_in_bounds(reg.box)
        if clamped is None:
            dropped_invalid += 1
            continue
        valid_regions.append((reg, clamped))
        if reg.semantic_role == "cargo_header" and cargo_hdr_box is None:
            cargo_hdr_box = clamped
        elif reg.semantic_role == "cargo_canvas" and cargo_body_box is None:
            cargo_body_box = clamped

    def _borders_for(reg: GeneratedRegion) -> RegionBorders:
        # GeneratedRegion.border_present is (left, top, right, bottom)
        b_l, b_t, b_r, b_b = reg.border_present
        w = prof.border_weight
        return RegionBorders(
            top=w if b_t else "none",
            right=w if b_r else "none",
            bottom=w if b_b else "none",
            left=w if b_l else "none",
        )

    # 1. Emit rects + blank-form static chrome/captions
    for reg, (x1, y1, x2, y2) in valid_regions:
        role = reg.semantic_role
        bw = x2 - x1
        bh = y2 - y1
        fill_rgb: tuple[float, float, float] | None = None
        if prof.header_tint_rgb is not None and role in ("cargo_header", "container_header"):
            fill_rgb = prof.header_tint_rgb
        rects.append(
            VectorRect(
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                borders=_borders_for(reg),
                fill_rgb=fill_rgb,
                stroke_rgb=prof.stroke_rgb,
                region_id=reg.region_id,
            )
        )

        # Static chrome / printed captions
        cap_h = max(0.006, min(0.020, float(reg.caption_h_norm)))
        pad_x = min(0.006, bw * 0.08)
        pad_y = min(0.003, bh * 0.08)

        if reg.orientation == "rotated_ccw_90" or role == "margin_sidebar":
            if bw >= 0.008 and bh >= 0.08:
                blank_lines.append(
                    VectorTextLine(
                        text=_ROLE_CAPTIONS.get(role, "FORM NOTICE"),
                        x1=x1 + bw * 0.15,
                        y1=y1 + pad_y,
                        x2=x2 - bw * 0.15,
                        y2=y2 - pad_y,
                        font_family=prof.caption_font,
                        font_size_pt=5.5,
                        color_rgb=prof.caption_rgb,
                        rotated_ccw_90=True,
                        match_box_width_tz=False,
                        region_id=reg.region_id,
                    )
                )
            continue

        if role == "brand_logo":
            h_logo = min(bh * 0.55, 0.028)
            if bw >= 0.05 and h_logo >= 0.008:
                blank_lines.append(
                    VectorTextLine(
                        text=shipment["carrier"],
                        x1=x1 + pad_x,
                        y1=y1 + (bh - h_logo) * 0.5,
                        x2=x2 - pad_x,
                        y2=y1 + (bh + h_logo) * 0.5,
                        font_family=prof.caption_bold_font,
                        font_size_pt=calibrate_font_size_pt(
                            h_logo * page_h_pt, prof.caption_bold_font, min_pt=7.0, max_pt=14.0
                        ),
                        align="left",
                        color_rgb=prof.stroke_rgb,
                        match_box_width_tz=True,
                        region_id=reg.region_id,
                    )
                )
            continue

        if role == "document_title":
            h_tit = min(bh * 0.55, 0.024)
            title_txt = (
                "TERMS AND CONDITIONS"
                if form.page_role == "legal_terms"
                else (
                    "BILL OF LADING - ATTACHED SHEET"
                    if form.page_role != "cover_bl"
                    else "BILL OF LADING"
                )
            )
            if bw >= 0.06 and h_tit >= 0.008:
                blank_lines.append(
                    VectorTextLine(
                        text=title_txt,
                        x1=x1 + pad_x,
                        y1=y1 + (bh - h_tit) * 0.5,
                        x2=x2 - pad_x,
                        y2=y1 + (bh + h_tit) * 0.5,
                        font_family=prof.caption_bold_font,
                        font_size_pt=calibrate_font_size_pt(
                            h_tit * page_h_pt, prof.caption_bold_font, min_pt=7.0, max_pt=13.0
                        ),
                        align="center",
                        color_rgb=prof.stroke_rgb,
                        match_box_width_tz=True,
                        region_id=reg.region_id,
                    )
                )
            continue

        if role in ("legal_prose", "legal_col_1", "legal_col_2", "legal_col_3", "other_static_box"):
            src_lines = (
                _LEGAL_TERMS_COLUMN_TEXT if role.startswith("legal_col_") else _LEGAL_CLAUSE_LINES
            )
            fs = 5.0 if role.startswith("legal_col_") else 5.4
            max_l, max_c = estimate_cell_capacity(
                bw * page_width_pt,
                bh * page_h_pt,
                font_family=prof.caption_font,
                font_size_pt=fs,
                line_pitch_ratio=1.22,
                pad_x_pt=3.0,
                pad_y_pt=2.5,
            )
            wrapped = _wrap_text(" ".join(src_lines), max_c)[:max_l]
            if wrapped:
                line_h = (fs * 1.22) / page_h_pt
                y_cur = y1 + pad_y
                for ln in wrapped:
                    if y_cur + line_h > y2 - pad_y:
                        break
                    blank_lines.append(
                        VectorTextLine(
                            text=ln,
                            x1=x1 + pad_x,
                            y1=y_cur,
                            x2=x2 - pad_x,
                            y2=y_cur + line_h * 0.88,
                            font_family=prof.caption_font,
                            font_size_pt=fs,
                            color_rgb=prof.caption_rgb,
                            match_box_width_tz=False,
                            region_id=reg.region_id,
                        )
                    )
                    y_cur += line_h
            continue

        if role == "cargo_header":
            spans = _column_spans(form.cargo_track.x_starts, x1, x2)
            if not spans:
                spans = [
                    (x1, x1 + bw * 0.22),
                    (x1 + bw * 0.22, x1 + bw * 0.34),
                    (x1 + bw * 0.34, x1 + bw * 0.74),
                    (x1 + bw * 0.74, x1 + bw * 0.87),
                    (x1 + bw * 0.87, x2),
                ]
            titles = _CARGO_COLUMN_TITLES.get(
                len(spans), tuple(f"COL {k + 1}" for k in range(len(spans)))
            )
            fs_hdr = calibrate_font_size_pt(
                min(bh, cap_h * 1.15) * page_h_pt, prof.caption_bold_font, min_pt=5.2, max_pt=7.2
            )
            lh = (fs_hdr * 1.15) / page_h_pt
            y_mid = y1 + max(pad_y, (bh - lh) * 0.5)
            for (cx1, cx2), title in zip(spans, titles, strict=True):
                if cx2 - cx1 >= 0.025 and y_mid + lh <= y2 + 0.002:
                    blank_lines.append(
                        VectorTextLine(
                            text=title,
                            x1=cx1 + 0.003,
                            y1=y_mid,
                            x2=cx2 - 0.003,
                            y2=min(y2 - 0.001, y_mid + lh),
                            font_family=prof.caption_bold_font,
                            font_size_pt=fs_hdr,
                            align="center",
                            color_rgb=prof.caption_rgb,
                            match_box_width_tz=True,
                            region_id=reg.region_id,
                        )
                    )
            continue

        # Standard field caption (when static_chrome_kind != 'none' and placement != 'none')
        caption_txt = _ROLE_CAPTIONS.get(role)
        payment_list = reg.region_kind == "freight_list" and role in (
            "freight_payable",
            "freight_charges",
        )
        if payment_list:
            # The list is a printed choice even when the Clerk has entered nothing.
            caption_txt = f"{caption_txt}    PREPAID / COLLECT"
        has_caption = (
            caption_txt is not None
            and reg.static_chrome_kind != "none"
            and reg.caption_placement != "none"
            and role != "cargo_canvas"
            and reg is not freight_grid
        )
        entry_x1, entry_y1, entry_x2, entry_y2 = x1 + pad_x, y1 + pad_y, x2 - pad_x, y2 - pad_y

        if has_caption and caption_txt is not None:
            if reg.caption_placement == "beside" and bw >= 0.14:
                cap_w = min(bw * 0.42, 0.16)
                fs_c = calibrate_font_size_pt(
                    min(bh * 0.65, cap_h) * page_h_pt, prof.caption_font, min_pt=5.0, max_pt=7.0
                )
                lh_c = (fs_c * 1.15) / page_h_pt
                if lh_c < bh:
                    blank_lines.append(
                        VectorTextLine(
                            text=caption_txt,
                            x1=x1 + pad_x,
                            y1=y1 + pad_y,
                            x2=x1 + cap_w - 0.003,
                            y2=min(y2 - pad_y, y1 + pad_y + lh_c),
                            font_family=prof.caption_font,
                            font_size_pt=fs_c,
                            color_rgb=prof.caption_rgb,
                            match_box_width_tz=True,
                            region_id=reg.region_id,
                        )
                    )
                    entry_x1 = x1 + cap_w + 0.003
            else:
                fs_c = calibrate_font_size_pt(
                    min(bh * 0.40, cap_h) * page_h_pt, prof.caption_font, min_pt=4.8, max_pt=6.8
                )
                lh_c = min(bh * 0.42, (fs_c * 1.20) / page_h_pt)
                if lh_c >= 0.005 and bw >= 0.03:
                    blank_lines.append(
                        VectorTextLine(
                            text=caption_txt,
                            x1=x1 + pad_x,
                            y1=y1 + pad_y,
                            x2=x2 - pad_x,
                            y2=y1 + pad_y + lh_c,
                            font_family=prof.caption_font,
                            font_size_pt=fs_c,
                            color_rgb=prof.caption_rgb,
                            match_box_width_tz=True,
                            region_id=reg.region_id,
                        )
                    )
                    entry_y1 = y1 + pad_y + lh_c + 0.002

        # 2. Fair Clerking slot capacity & population
        if role in _STATIC_ONLY_ROLES:
            continue

        if role == "cargo_canvas":
            fillable_total += 1
            spans = _column_spans(form.cargo_track.x_starts, x1, x2)
            if not spans:
                spans = [
                    (x1, x1 + bw * 0.22),
                    (x1 + bw * 0.22, x1 + bw * 0.34),
                    (x1 + bw * 0.34, x1 + bw * 0.74),
                    (x1 + bw * 0.74, x1 + bw * 0.87),
                    (x1 + bw * 0.87, x2),
                ]
            fs_e = 6.8
            max_l, max_c = estimate_cell_capacity(
                (x2 - x1) * page_width_pt,
                (y2 - y1) * page_h_pt,
                font_family=prof.entry_font,
                font_size_pt=fs_e,
            )
            slot_specs.append(
                SlotCapacitySpec(
                    reg.region_id,
                    role,
                    (entry_x1, entry_y1, entry_x2, entry_y2),
                    max_l,
                    max_c,
                    prof.entry_font,
                    fs_e,
                )
            )
            if include_clerk_entries:
                if max_l < 2 or len(spans) < 2:
                    cells_too_small += 1
                else:
                    fillable_populated += 1
                    line_h = (fs_e * 1.28) / page_h_pt
                    y_row = entry_y1 + 0.004
                    for row_tuple in shipment["cargo_rows"]:
                        # Map 5 canonical cargo columns cleanly into 2..7 predicted column spans
                        if len(spans) >= 7:
                            parts = [p.strip() for p in row_tuple[0].split("/", maxsplit=1)]
                            cntr_txt = parts[0]
                            seal_txt = parts[1].replace("SEAL ", "") if len(parts) > 1 else ""
                            col_texts = [
                                cntr_txt,
                                seal_txt,
                                "40'HC",
                                row_tuple[1],
                                row_tuple[2],
                                row_tuple[3],
                                row_tuple[4],
                            ] + [""] * (len(spans) - 7)
                        elif len(spans) == 6:
                            parts = [p.strip() for p in row_tuple[0].split("/", maxsplit=1)]
                            cntr_txt = parts[0]
                            seal_txt = parts[1].replace("SEAL ", "") if len(parts) > 1 else ""
                            col_texts = [
                                cntr_txt,
                                seal_txt,
                                row_tuple[1],
                                row_tuple[2],
                                row_tuple[3],
                                row_tuple[4],
                            ]
                        elif len(spans) == 5:
                            col_texts = list(row_tuple)
                        elif len(spans) == 4:
                            col_texts = [
                                row_tuple[0],
                                row_tuple[1],
                                row_tuple[2],
                                f"{row_tuple[3]}\n{row_tuple[4]}",
                            ]
                        elif len(spans) == 3:
                            col_texts = [
                                f"{row_tuple[0]}\n{row_tuple[1]}",
                                row_tuple[2],
                                f"{row_tuple[3]}\n{row_tuple[4]}",
                            ]
                        else:
                            col_texts = [
                                f"{row_tuple[0]} / {row_tuple[1]}\n{row_tuple[2]}",
                                f"{row_tuple[3]}\n{row_tuple[4]}",
                            ]

                        max_row_lines = 0
                        for (cx1, cx2), ctxt in zip(spans, col_texts, strict=True):
                            if not ctxt:
                                continue
                            _, col_max_c = estimate_cell_capacity(
                                (cx2 - cx1) * page_width_pt,
                                (entry_y2 - y_row) * page_h_pt,
                                font_family=prof.entry_font,
                                font_size_pt=fs_e,
                                pad_x_pt=2.5,
                                pad_y_pt=1.5,
                            )
                            w_lines = _wrap_text(ctxt, max(6, col_max_c))
                            max_row_lines = max(max_row_lines, len(w_lines))
                            for li, ln in enumerate(w_lines):
                                ly1 = y_row + li * line_h
                                ly2 = ly1 + line_h * 0.85
                                if ly2 > entry_y2:
                                    truncated_cells += 1
                                    break
                                clerk_lines.append(
                                    VectorTextLine(
                                        text=ln,
                                        x1=cx1 + 0.004,
                                        y1=ly1,
                                        x2=cx2 - 0.004,
                                        y2=ly2,
                                        font_family=prof.entry_font,
                                        font_size_pt=fs_e,
                                        color_rgb=prof.entry_rgb,
                                        match_box_width_tz=False,
                                        region_id=reg.region_id,
                                    )
                                )
                        y_row += max(1, max_row_lines) * line_h + 0.007
                        if y_row + line_h > entry_y2:
                            break
            continue

        if reg is freight_grid:
            fillable_total += 1
            track = form.freight_track
            # Slot zero is the first column, never an interior divider.
            interior = track.x_starts[1:]
            spans = _column_spans(interior, x1, x2)
            hdr_h = min(bh * 0.25, 0.018)
            fs_fh = 5.4
            lh_fh = (fs_fh * 1.15) / page_h_pt
            freight_usable = (
                len(spans) == len(track.x_starts)
                and len(spans) in _FREIGHT_COLUMN_TITLES
                and hdr_h >= lh_fh
                and bh >= 0.03
            )
            if freight_usable:
                titles = _FREIGHT_COLUMN_TITLES[len(spans)]
                for (cx1, cx2), title in zip(spans, titles, strict=True):
                    if cx2 - cx1 >= 0.025:
                        blank_lines.append(
                            VectorTextLine(
                                text=title,
                                x1=cx1 + 0.003,
                                y1=y1 + 0.002,
                                x2=cx2 - 0.003,
                                y2=min(y1 + hdr_h, y1 + 0.002 + lh_fh),
                                font_family=prof.caption_bold_font,
                                font_size_pt=fs_fh,
                                align="center",
                                color_rgb=prof.caption_rgb,
                                match_box_width_tz=True,
                                region_id=reg.region_id,
                            )
                        )
                rules.append(
                    VectorRule(
                        x1=x1,
                        y1=y1 + hdr_h,
                        x2=x2,
                        y2=y1 + hdr_h,
                        weight=prof.border_weight,
                        color_rgb=prof.stroke_rgb,
                    )
                )
                for vx, header, body in zip(
                    interior, track.header_dividers, track.body_dividers, strict=True
                ):
                    if header or body:
                        rules.append(
                            VectorRule(
                                x1=vx,
                                y1=y1 if header else y1 + hdr_h,
                                x2=vx,
                                y2=y2 if body else y1 + hdr_h,
                                weight=prof.border_weight,
                                color_rgb=prof.stroke_rgb,
                            )
                        )
                fy1 = y1 + hdr_h + 0.003
            else:
                cells_too_small += 1
                continue

            fs_fe = 6.2
            max_l, max_c = estimate_cell_capacity(
                bw * page_width_pt,
                (y2 - fy1) * page_h_pt,
                font_family=prof.entry_font,
                font_size_pt=fs_fe,
            )
            slot_specs.append(
                SlotCapacitySpec(
                    reg.region_id,
                    role,
                    (x1 + pad_x, fy1, x2 - pad_x, y2 - pad_y),
                    max_l,
                    max_c,
                    prof.entry_font,
                    fs_fe,
                )
            )
            if include_clerk_entries:
                if max_l < 1:
                    cells_too_small += 1
                else:
                    line_h = (fs_fe * 1.25) / page_h_pt
                    y_cur = fy1
                    for ix, frow in enumerate(shipment["freight_rows"]):
                        if y_cur + line_h > y2 - pad_y:
                            truncated_cells += 1
                            break
                        if ix == 0:
                            fillable_populated += 1
                        cells = _freight_cells(frow, shipment["freight_currency"], len(spans))
                        for ci, ((cx1, cx2), val) in enumerate(zip(spans, cells, strict=True)):
                            if not val or cx2 - cx1 < 0.02:
                                continue
                            clerk_lines.append(
                                VectorTextLine(
                                    text=val,
                                    x1=cx1 + 0.003,
                                    y1=y_cur,
                                    x2=cx2 - 0.003,
                                    y2=y_cur + line_h * 0.85,
                                    font_family=prof.entry_font,
                                    font_size_pt=fs_fe,
                                    align="right" if ci >= len(spans) - 2 else "left",
                                    color_rgb=prof.entry_rgb,
                                    match_box_width_tz=True,
                                    region_id=reg.region_id,
                                )
                            )
                        y_cur += line_h
            continue

        # General single-cell or party-box field
        if role in ("freight_payable", "freight_charges"):
            entry_txt = shipment["freight_payable"]
        else:
            entry_txt = _region_entry_text(role, shipment, form.page_role)
        if entry_txt is None:
            continue
        fillable_total += 1
        ew_pt = max(0.0, (entry_x2 - entry_x1) * page_width_pt)
        eh_pt = max(0.0, (entry_y2 - entry_y1) * page_h_pt)
        is_party = role in (
            "shipper",
            "consignee",
            "notify",
            "also_notify",
            "forwarding_agent",
            "delivery_agent",
        )
        fs_e = 7.0 if is_party else 7.2
        max_l, max_c = estimate_cell_capacity(
            ew_pt, eh_pt, font_family=prof.entry_font, font_size_pt=fs_e, pad_x_pt=2.0, pad_y_pt=1.5
        )
        slot_specs.append(
            SlotCapacitySpec(
                reg.region_id,
                role,
                (entry_x1, entry_y1, entry_x2, entry_y2),
                max_l,
                max_c,
                prof.entry_font,
                fs_e,
            )
        )
        if include_clerk_entries:
            if max_l < 1 or max_c < 4:
                cells_too_small += 1
            else:
                if payment_list:
                    wrapped, truncated = _payment_lines(
                        shipment,
                        payable=role == "freight_payable",
                        max_lines=max_l,
                        max_chars=max_c,
                    )
                    truncated_cells += int(truncated)
                else:
                    wrapped = _wrap_text(entry_txt, max_c)
                    if len(wrapped) > max_l:
                        truncated_cells += 1
                        wrapped = wrapped[:max_l]
                if wrapped:
                    fillable_populated += 1
                    line_h = (fs_e * 1.24) / page_h_pt
                    y_cur = entry_y1
                    for li, ln in enumerate(wrapped):
                        if y_cur + line_h * 0.85 > entry_y2 + 0.002:
                            break
                        clerk_lines.append(
                            VectorTextLine(
                                text=ln,
                                x1=entry_x1,
                                y1=y_cur,
                                x2=entry_x2,
                                y2=min(entry_y2, y_cur + line_h * 0.85),
                                font_family=(
                                    prof.entry_bold_font
                                    if (is_party and li == 0) or role == "bl_number"
                                    else prof.entry_font
                                ),
                                font_size_pt=fs_e,
                                color_rgb=prof.entry_rgb,
                                match_box_width_tz=(len(wrapped) == 1),
                                region_id=reg.region_id,
                            )
                        )
                        y_cur += line_h

    # 3. Emit predicted cargo dividers across separate header and body regions.
    cargo_usable = False
    if cargo_body_box is not None:
        cx1, cy1, cx2, cy2 = cargo_body_box
        c_spans = _column_spans(form.cargo_track.x_starts, cx1, cx2)
        cargo_usable = len(c_spans) >= 2
        interior_xs = [x for x in form.cargo_track.x_starts[1:] if cx1 + 0.015 < x < cx2 - 0.015]
        for idx, vx in enumerate(interior_xs):
            h_draw = (
                form.cargo_track.header_dividers[idx]
                if idx < len(form.cargo_track.header_dividers)
                else False
            )
            b_draw = (
                form.cargo_track.body_dividers[idx]
                if idx < len(form.cargo_track.body_dividers)
                else False
            )
            if h_draw and cargo_hdr_box is not None:
                rules.append(
                    VectorRule(
                        x1=vx,
                        y1=cargo_hdr_box[1],
                        x2=vx,
                        y2=cargo_hdr_box[3],
                        weight=prof.border_weight,
                        color_rgb=prof.stroke_rgb,
                    )
                )
            if b_draw:
                rules.append(
                    VectorRule(
                        x1=vx,
                        y1=cy1,
                        x2=vx,
                        y2=cy2,
                        weight=prof.border_weight,
                        color_rgb=prof.stroke_rgb,
                    )
                )

    blank_page = VectorPageSpec(
        aspect_ratio=aspect,
        page_width_pt=page_width_pt,
        rects=tuple(rects),
        rules=tuple(rules),
        text_lines=tuple(blank_lines),
        page_role=form.page_role,
    )
    blank_valid = True
    blank_err: str | None = None
    try:
        validate_page_geometry(blank_page, check_text_overlaps=True)
    except PageGeometryValidationError as exc:
        blank_valid = False
        blank_err = str(exc)

    final_page = (
        VectorPageSpec(
            aspect_ratio=aspect,
            page_width_pt=page_width_pt,
            rects=tuple(rects),
            rules=tuple(rules),
            text_lines=tuple(blank_lines + clerk_lines),
            page_role=form.page_role,
        )
        if include_clerk_entries
        else blank_page
    )
    clerk_valid = blank_valid
    clerk_err = blank_err
    if include_clerk_entries:
        try:
            validate_page_geometry(final_page, check_text_overlaps=True)
            clerk_valid = True
            clerk_err = None
        except PageGeometryValidationError as exc:
            clerk_valid = False
            clerk_err = str(exc)

    report = ClerkRenderReport(
        form_id=form.form_id,
        profile_name=prof.name,
        raw_valid=form.raw_valid,
        raw_overlap_pairs=form.raw_overlap_pairs,
        raw_out_of_bounds_count=form.raw_out_of_bounds_count,
        dropped_invalid_regions=dropped_invalid,
        blank_geometry_valid=blank_valid,
        blank_geometry_error=blank_err,
        clerk_enabled=include_clerk_entries,
        fillable_regions_total=fillable_total,
        fillable_regions_populated=fillable_populated,
        cells_too_small=cells_too_small,
        truncated_cells=truncated_cells,
        cargo_columns_usable=cargo_usable,
        freight_grid_requested=freight_grid is not None or form.has_freight_table is True,
        freight_columns_usable=freight_usable,
        clerk_geometry_valid=clerk_valid,
        clerk_geometry_error=clerk_err,
        slot_capacities=tuple(slot_specs),
    )
    return final_page, report


def rasterize_vector_page_to_pil(
    page: VectorPageSpec,
    *,
    document_id: str = "preview",
    dpi: int = 150,
) -> Image.Image:
    """Render `VectorPageSpec` to PDF bytes and rasterize with `pypdfium2` (no silent fallback)."""
    pdf_bytes = render_vector_document_pdf_bytes(
        VectorDocumentSpec(document_id=document_id, pages=(page,)),
        check_text_overlaps=False,
    )
    doc = pdfium.PdfDocument(pdf_bytes)
    try:
        pdf_page = doc[0]
        bitmap = pdf_page.render(scale=dpi / 72.0)
        return bitmap.to_pil().convert("RGB")
    finally:
        doc.close()


def _draw_dashed_line(
    draw: ImageDraw.ImageDraw,
    p0: tuple[int, int],
    p1: tuple[int, int],
    *,
    fill: tuple[int, int, int],
    dash: int = 6,
    gap: int = 5,
    width: int = 1,
) -> None:
    x0, y0 = p0
    x1, y1 = p1
    dist = float(np.hypot(x1 - x0, y1 - y0))
    if dist < 1.0:
        return
    step = dash + gap
    n = int(dist // step) + 1
    for i in range(n):
        t0 = min(1.0, (i * step) / dist)
        t1 = min(1.0, (i * step + dash) / dist)
        a = (int(x0 + t0 * (x1 - x0)), int(y0 + t0 * (y1 - y0)))
        b = (int(x0 + t1 * (x1 - x0)), int(y0 + t1 * (y1 - y0)))
        draw.line([a, b], fill=fill, width=width)


def render_raw_diagnostic_panel(
    form: GeneratedBlankForm,
    *,
    width_px: int = 720,
) -> Image.Image:
    """Render Panel 1: raw predictions with 3-state borders, red overlaps & table tracks."""
    aspect = max(0.55, min(1.45, float(form.aspect_ratio)))
    height_px = round(width_px / aspect)
    img = Image.new("RGB", (width_px, height_px), (252, 252, 250))
    draw = ImageDraw.Draw(img, "RGBA")
    font = ImageFont.load_default()

    # Detect overlapping non-sidebar boxes directly on raw predictions
    overlap_idx: set[int] = set()
    regs = form.regions
    freight_grid = _freight_grid(form)
    for i in range(len(regs)):
        if regs[i].semantic_role == "margin_sidebar":
            continue
        ax1, ay1, ax2, ay2 = regs[i].box
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        for j in range(i + 1, len(regs)):
            if regs[j].semantic_role == "margin_sidebar":
                continue
            bx1, by1, bx2, by2 = regs[j].box
            iw = min(ax2, bx2) - max(ax1, bx1)
            ih = min(ay2, by2) - max(ay1, by1)
            if iw > 0.0 and ih > 0.0:
                frac = (iw * ih) / min(area_a, max(1e-6, (bx2 - bx1) * (by2 - by1)))
                if frac > 0.005:
                    overlap_idx.add(i)
                    overlap_idx.add(j)

    for idx, reg in enumerate(regs):
        x1, y1, x2, y2 = reg.box
        px1 = round(max(0.0, min(1.0, x1)) * (width_px - 1))
        py1 = round(max(0.0, min(1.0, y1)) * (height_px - 1))
        px2 = round(max(0.0, min(1.0, x2)) * (width_px - 1))
        py2 = round(max(0.0, min(1.0, y2)) * (height_px - 1))
        if px2 <= px1 or py2 <= py1:
            continue

        if idx in overlap_idx:
            fill = (255, 80, 80, 65)
        elif reg.semantic_role in ("cargo_canvas", "cargo_header"):
            fill = (195, 225, 250, 75)
        elif reg.semantic_role in ("freight_charges", "freight_totals"):
            fill = (245, 215, 240, 75)
        elif reg.semantic_role in ("shipper", "consignee", "notify"):
            fill = (205, 240, 210, 75)
        else:
            fill = (232, 236, 242, 65)
        draw.rectangle([px1, py1, px2, py2], fill=fill)

        # 3-state border rendering: solid dark (drawn p>=0.5), dashed light gray (open p<0.5)
        b_l, b_t, b_r, b_b = reg.border_present
        sides = (
            (b_l, (px1, py1), (px1, py2)),
            (b_t, (px1, py1), (px2, py1)),
            (b_r, (px2, py1), (px2, py2)),
            (b_b, (px1, py2), (px2, py2)),
        )
        for drawn, p0, p1 in sides:
            if drawn:
                draw.line([p0, p1], fill=(20, 25, 35, 255), width=2)
            else:
                _draw_dashed_line(draw, p0, p1, fill=(165, 170, 180), width=1)

        label = reg.semantic_role[:18]
        draw.text((px1 + 3, py1 + 2), label, fill=(25, 30, 45, 255), font=font)

    # Overlay cargo (cyan) and freight (magenta) column x_starts
    for reg in regs:
        if reg.semantic_role == "cargo_canvas":
            _, cy1, _, cy2 = reg.box
            for vx in form.cargo_track.x_starts[1:]:
                px = round(vx * (width_px - 1))
                draw.line(
                    [(px, int(cy1 * height_px)), (px, int(cy2 * height_px))],
                    fill=(0, 145, 195, 220),
                    width=2,
                )
        elif reg is freight_grid:
            _, fy1, _, fy2 = reg.box
            for vx in form.freight_track.x_starts[1:]:
                px = round(vx * (width_px - 1))
                draw.line(
                    [(px, int(fy1 * height_px)), (px, int(fy2 * height_px))],
                    fill=(185, 35, 140, 220),
                    width=2,
                )

    return img.convert("RGB")


def render_form_triptych_png(
    form: GeneratedBlankForm,
    out_path: Path,
    *,
    seed: int = 0,
    clerk_scenario_idx: int = 0,
    dpi: int = 140,
) -> ClerkRenderReport:
    """Save a crisp 3-panel PNG (`Raw+Borders | Blank Vector PDF | Fair-Clerked PDF`)."""
    prof = _select_profile(seed)
    blank_spec, _ = blank_form_to_vector_page(
        form,
        profile=prof,
        seed=seed,
        include_clerk_entries=False,
        clerk_scenario_idx=clerk_scenario_idx,
    )
    clerk_spec, report = blank_form_to_vector_page(
        form,
        profile=prof,
        seed=seed,
        include_clerk_entries=True,
        clerk_scenario_idx=clerk_scenario_idx,
    )

    p2 = rasterize_vector_page_to_pil(blank_spec, document_id=f"{form.form_id}_blank", dpi=dpi)
    p3 = rasterize_vector_page_to_pil(clerk_spec, document_id=f"{form.form_id}_clerk", dpi=dpi)
    p1 = render_raw_diagnostic_panel(form, width_px=p2.width)
    if p1.size != p2.size:
        p1 = p1.resize(p2.size, Image.Resampling.BILINEAR)

    header_h = 46
    gap = 12
    total_w = p1.width * 3 + gap * 4
    total_h = p1.height + header_h + gap * 2
    canvas = Image.new("RGB", (total_w, total_h), (238, 240, 244))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    status = (
        f"{form.form_id} | role={form.page_role} style={form.form_style or 'any'} "
        f"freight={form.has_freight_table} | raw_valid={form.raw_valid} "
        f"(ov={form.raw_overlap_pairs}, oob={form.raw_out_of_bounds_count}) | "
        f"clerk_fit={report.fillable_regions_populated}/{report.fillable_regions_total} "
        f"small={report.cells_too_small} trunc={report.truncated_cells} "
        f"pdf_ok={report.clerk_geometry_valid} | prof={prof.name}"
    )
    draw.text((gap, 8), status, fill=(20, 24, 34), font=font)

    titles = (
        "1. Raw Model + 3-State Borders & Tracks",
        "2. Blank Vector PDF",
        "3. Fair-Clerked Populated PDF",
    )
    for i, (panel, title) in enumerate(zip((p1, p2, p3), titles, strict=True)):
        ox = gap + i * (p1.width + gap)
        draw.text((ox, 26), title, fill=(45, 55, 72), font=font)
        canvas.paste(panel, (ox, header_h))
        draw.rectangle(
            [ox, header_h, ox + panel.width - 1, header_h + panel.height - 1],
            outline=(160, 165, 175),
            width=1,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG", optimize=True)
    return report
