"""Stage 3: Overflow-Aware R35 Clerk Writer & Fact-to-Mention Conservation Engine.

Populates Flow V8 multi-page blank blueprints (`MultiPagePacketBlueprint`) with authentic
`BillOfLadingR35DirectTarget` scenarios from `r35_scenario_sampler.py`:
  1. Reuses exact R35 surface formatting policies (`html_realizer`, `seal_ownership`,
     `party_identifiers`) so party IDs, 3-axis packages, negotiable `"TO ORDER"` logic,
     structured seals, measures, dates, and HS codes stay 100% aligned with R35 gold rules.
  2. Strict zero-contradiction guarantees: `documentType` / `negotiability` title coherence,
     `carrierName=None` zero-leak enforcement, and `paymentArrangement` freight alignment.
  3. Automatic multi-page overflow routing: long container manifests, cargo descriptions,
     or secondary notes never clip or drop silently — they spill onto `continuation_rider` /
     `hybrid_rider` pages (spawning additional rider pages dynamically when needed).
  4. Emits an explicit `FactConservationReport` verifying every non-null R35 leaf fact landed
     physically inside valid horizontal/vertical ink bounds (`validate_page_geometry`).
"""

from __future__ import annotations

import math
import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from document_ocr.synthesis.direct_layout.flow_continuation_renderer import _DENSE_TC_ARTICLES
from document_ocr.synthesis.direct_layout.html_realizer import (
    _DA_HEADINGS_POOL,
    _EXPORT_REF_BOX_CAPTIONS,
    _LONG_DOCUMENT_TITLES,
    _SHORT_DOCUMENT_TITLES,
    _UNIT_SURFACES,
    V30_DG_HC_MAP,
    _format_date_surface,
    _format_eq_id_surface,
    _format_eq_size_prefix_token,
    _format_eq_size_type,
    _format_hs_surface,
    _format_location,
    _format_measure,
    _format_originals,
    _format_party_block,
    _format_party_id_line,
    _format_pkg_surface,
    _format_service_mode,
)
from document_ocr.synthesis.direct_layout.seal_ownership import owned_caption
from document_ocr.synthesis.flow_v8.packets import MultiPagePacketBlueprint
from document_ocr.synthesis.flow_v8.physical_form import (
    DEFAULT_ROLE_MIN_HEIGHTS_COVER,
    primary_cargo_region,
    resolve_page_border_segments,
)
from document_ocr.synthesis.flow_v8.printed_type import (
    COVER_CAPTION_ROLES,
    PRINT_PROTOCOL,
    cover_print_for_edition,
)
from document_ocr.synthesis.flow_v8.renderer import (
    _LEGAL_TERMS_PARAS,
    _ROLE_CAPTIONS,
    RenderPageBlueprint,
    RenderRegionSpec,
    _emit_static_block,
    _emit_static_centered,
    _emit_table_header_row,
    _select_safe_sidebar_box,
    align_rider_table_header,
    build_unified_table_column_plan,
    cargo_header_covers_plan,
    freight_grid_owner,
)
from document_ocr.synthesis.flow_v8.repro import derive_sub_rng
from document_ocr.synthesis.flow_v8.schema import (
    ATOMIC_IDENTIFIER_ROLES,
    BoxTuple,
    CarrierIdentity,
    TableColumnPlan,
)
from document_ocr.synthesis.flow_v8.stationery import (
    CarrierStationeryProfile,
    format_non_formulaic_admin_lines,
    sample_default_stationery_profile,
    stationery_for_document,
)
from document_ocr.synthesis.flow_v8.table_delivery import (
    CARGO_FLAG_MIN_FONT_PT,
    CARGO_FLAG_MIN_TZ,
    CARGO_SIDE_PADDING_PT,
    FreightRow,
    cargo_titles_with_units,
    confirmed_header_units,
    freight_entry_lines,
    freight_rows,
    inline_unit_headings,
    plan_freight_layout,
)
from document_ocr.synthesis.vector_pdf.metrics import (
    OPTICAL_CLEARANCE_PT,
    calibrate_font_size_pt,
    estimate_text_width_pt,
    fit_horizontal_scale_tz,
    fit_text_into_box,
)
from document_ocr.synthesis.vector_pdf.renderer import normalize_target_winansi
from document_ocr.synthesis.vector_pdf.schema import (
    BorderWeight,
    RegionBorders,
    TextAlign,
    VectorDocumentSpec,
    VectorPageSpec,
    VectorRect,
    VectorRule,
    VectorTextLine,
    compute_text_line_ink_box_norm,
    validate_page_geometry,
)

ExtraRiderFactory = Callable[[MultiPagePacketBlueprint, int], RenderPageBlueprint]

_CAPTION_VARIANTS: dict[str, tuple[str, ...]] = {
    "shipper": ("SHIPPER / EXPORTER", "SHIPPER", "EXPORTER / SHIPPER", "EXPORTER"),
    "consignee": ("CONSIGNEE", "CONSIGNEE (IF ORDER SO INDICATE)"),
    "notify": ("NOTIFY PARTY", "NOTIFY ADDRESS", "1ST NOTIFY PARTY"),
    "also_notify": ("ALSO NOTIFY PARTY", "2ND NOTIFY PARTY"),
    "forwarding_agent": (
        "FORWARDING AGENT",
        "EXPORT AGENT / FORWARDER",
        "FORWARDING AGENT - REFERENCES",
    ),
    "delivery_agent": _DA_HEADINGS_POOL,
    "bl_number": ("B/L NO.", "BILL OF LADING NO.", "DOCUMENT NO."),
    "booking_ref": ("BOOKING NO.", "BOOKING REF."),
    "export_refs": ("EXPORT REFERENCES", "SHIPPER'S REFERENCE", "EXPORTER'S REFERENCES"),
    "other_ref_box": (
        "EXPORT REFERENCES",
        "SHIPPER'S REFERENCE",
        "FMC / SCAC REF.",
        "CONTRACT / TARIFF NO.",
        "FORWARDING REFERENCES",
    ),
    "other_route_box": tuple(s.upper() for s in _EXPORT_REF_BOX_CAPTIONS),
    "port_loading": ("PORT OF LOADING", "LOADING PORT"),
    "port_discharge": ("PORT OF DISCHARGE", "DISCHARGE PORT"),
    "place_receipt": ("PLACE OF RECEIPT", "RECEIPT PLACE"),
    "place_delivery": ("PLACE OF DELIVERY", "DELIVERY PLACE"),
    "vessel_voyage": ("OCEAN VESSEL / VOYAGE", "VESSEL / VOYAGE NO."),
    "vessel_only": ("OCEAN VESSEL", "VESSEL"),
    "voyage_only": ("VOYAGE NO.", "VOYAGE"),
    "freight_payable": (
        "FREIGHT PAYABLE AT",
        "FREIGHT & CHARGES PAYABLE AT",
        "FREIGHT TO BE PAID AT",
        "OCEAN FREIGHT PAYABLE AT",
        "PLACE OF FREIGHT PAYMENT",
    ),
    "issue_place_date": ("PLACE AND DATE OF ISSUE", "ISSUED AT / DATE", "PLACE & DATE OF ISSUE"),
    "sob_stamp": ("SHIPPED ON BOARD", "LADEN ON BOARD", "ON BOARD DATE", "SHIPPED ON BOARD DATE"),
    "movement_or_service_type": (
        "SERVICE TYPE",
        "TYPE OF MOVE",
        "MOVEMENT",
        "SHIPMENT MODE",
        "TRAFFIC MODE",
        "DELIVERY TERMS",
    ),
    "signature": (
        "SIGNED BY / FOR THE CARRIER",
        "SIGNATURE OF CARRIER OR AGENT",
        "EXECUTED AT PLACE OF ISSUE",
        "AUTHORIZED SIGNATURE",
        "IN WITNESS WHEREOF",
        "FOR THE MASTER / CARRIER",
        "ISSUING OFFICE SIGNATURE",
        "CARRIER / AGENT SIGNATURE",
        "STAMP & AUTHORIZED SIGNATURE",
        "SIGNED AS CARRIER OR AGENT",
        "BY OR ON BEHALF OF CARRIER",
        "MASTER OR AGENT EXECUTION",
    ),
}

_ACRONYM_TOKENS: frozenset[str] = frozenset(
    {
        "B/L",
        "B/LS",
        "BL",
        "SWB",
        "FCL",
        "LCL",
        "CY",
        "CFS",
        "FI",
        "FO",
        "HS",
        "UN",
        "IMDG",
        "VGM",
        "SOLAS",
        "KGS",
        "KG",
        "MT",
        "LBS",
        "CBM",
        "CFT",
        "M3",
        "SCAC",
        "FMC",
        "USD",
        "EUR",
        "GBP",
        "AED",
        "SOC",
        "NVOCC",
        "STC",
        "SLAC",
        "SDR",
        "VAT",
        "TRN",
        "TIN",
        "CRN",
        "EORI",
        "USCI",
        "GSTIN",
        "ACID",
        "THC",
        "BAF",
        "OFT",
        "ISPS",
        "DOC",
        "CNTR",
        "W/M",
        "WT/MEAS",
        "NO.",
        "NOS.",
        "PO",
        "ID",
        "I",
        "II",
        "III",
        "PG",
    }
)

_LOWER_TITLE_WORDS: frozenset[str] = frozenset(
    {"of", "and", "or", "for", "the", "at", "by", "in", "on", "to", "as", "per", "if", "with"}
)


def _join_lbl_val(label: str, value: str, rng: random.Random) -> str:
    """Join an inline label and value without doubling terminal punctuation."""
    lbl = label.rstrip()
    if lbl.endswith(":"):
        return f"{lbl} {value}"
    if lbl.endswith("."):
        return f"{lbl} {value}" if rng.random() < 0.86 else f"{lbl}: {value}"
    return f"{lbl}: {value}" if rng.random() < 0.68 else f"{lbl} {value}"


def _apply_doc_casing(text: str, casing: str) -> str:
    """Apply realistic form casing (`upper`/`title`/`sentence`) while keeping acronyms intact."""
    if not text or casing == "upper":
        return text
    if casing == "sentence":
        lines_out: list[str] = []
        for ln in text.split("\n"):
            words = ln.split(" ")
            out_w: list[str] = []
            for wi, w in enumerate(words):
                core = w.strip(".,:;()[]/-")
                if core.upper() in _ACRONYM_TOKENS or any(c.isdigit() for c in w):
                    out_w.append(w)
                elif wi == 0:
                    out_w.append(w[:1].upper() + w[1:].lower())
                else:
                    out_w.append(w.lower())
            lines_out.append(" ".join(out_w))
        return "\n".join(lines_out)
    # Title Case preserving maritime acronyms & prepositions
    lines_out = []
    for ln in text.split("\n"):
        words = ln.split(" ")
        out_w = []
        for wi, w in enumerate(words):
            core = w.strip(".,:;()[]/-")
            if core.upper() in _ACRONYM_TOKENS or any(c.isdigit() for c in w):
                out_w.append(w)
            elif "/" in w:
                sub = [
                    (
                        p
                        if p.strip(".,:;()[]").upper() in _ACRONYM_TOKENS
                        else (p[:1].upper() + p[1:].lower())
                    )
                    for p in w.split("/")
                ]
                out_w.append("/".join(sub))
            elif wi > 0 and w.lower() in _LOWER_TITLE_WORDS:
                out_w.append(w.lower())
            else:
                out_w.append(w[:1].upper() + w[1:].lower())
        lines_out.append(" ".join(out_w))
    return "\n".join(lines_out)


_C0_ISO_DISTRACTOR_LABELS: tuple[str, ...] = (
    "FILE REF.",
    "INTERNAL REF.",
    "PRIOR REF.",
    "CUSTOMER REF.",
    "OUR REF.",
    "EXPORT REF.",
    "ORDER NO.",
    "MANIFEST REF.",
)

_DESC_LEADIN_PHRASES: tuple[str, ...] = (
    "SAID TO CONTAIN: ",
    "STC: ",
    "SHIPPER'S LOAD AND COUNT - ",
    "SLAC - ",
    "SAID BY SHIPPER TO CONTAIN: ",
    "PARTICULARS DECLARED BY SHIPPER: ",
    "CARGO DESCRIPTION: ",
    "COMMODITY: ",
    "CONTAINING: ",
    "MERCHANDISE AS DECLARED: ",
)

_INDEP_SIGNING_PREFIXES: tuple[str, ...] = (
    "GULF",
    "HORIZON",
    "MERIDIAN",
    "ATLAS",
    "SOLARIS",
    "VENTURE",
    "TRIDENT",
    "ALBATROSS",
    "LEVANT",
    "NORDIC",
    "PACIFIC",
    "BALTIC",
    "EMIRATES PORT",
    "RED SEA",
    "CRESCENT",
    "STERLING",
    "SEAWAYS",
    "BEACON",
)

_INDEP_SIGNING_SUFFIXES: tuple[str, ...] = (
    "MARITIME AGENCIES LLC",
    "SHIPPING AGENCY LTD.",
    "PORT SERVICES CO.",
    "LINE AGENCIES PTE LTD",
    "CARGO SERVICES GMBH",
    "MARITIME SERVICES S.A.",
    "LOGISTICS AGENCIES B.V.",
    "SHIPPING AGENCIES S.A.E.",
    "TERMINAL AGENCY CORP.",
)

_COVER_SCHEDULE_POINTERS: tuple[str, ...] = (
    "AS PER ATTACHED CONTAINER LIST ({n} UNITS)",
    "CONTAINER PARTICULARS ON ATTACHED SHEET ({n} UNITS)",
    "SEE ATTACHED SCHEDULE FOR {n} CONTAINERS",
    "EQUIPMENT LIST CONTINUED OVERLEAF ({n} UNITS)",
    "ATTACHED RIDER FORMS PART HEREOF - {n} UNITS",
    "DETAILS OF {n} CONTAINERS AS PER ATTACHED MANIFEST",
    "CONTAINER SCHEDULE ATTACHED ({n} UNITS)",
    "CONTINUED ON ATTACHED SPECIFICATION SHEET ({n} UNITS)",
    "PARTICULARS OF {n} CONTAINERS PER ATTACHED RIDER",
    "REFER TO ATTACHED CONTAINER SPECIFICATION ({n} UNITS)",
)

_COVER_SINGLE_CTR_POINTERS: tuple[str, ...] = (
    "EQUIPMENT PARTICULARS ON ATTACHED SHEET",
    "CONTAINER DETAILS CONTINUED OVERLEAF",
    "SEE ATTACHED SPECIFICATION FOR CONTAINER DETAILS",
    "UNIT DETAILS AS PER ATTACHED RIDER",
    "CONTAINER MANIFEST CONTINUED ON NEXT PAGE",
    "REFER TO ATTACHED CONTINUATION FOR UNIT PARTICULARS",
)

_RIDER_SIGN_OFF_BLOCKS: tuple[str, ...] = (
    (
        "CONTINUATION ENDORSEMENT:\n"
        "The particulars set out above form an integral part of the transport document.\n"
        "Authorized Signatory / Stamp: ____________________________"
    ),
    (
        "RIDER VERIFICATION:\n"
        "Attached specification is incorporated into and governed by the terms on Page 1.\n"
        "Issuing Office Verification: ____________________________"
    ),
    (
        "ATTACHED SCHEDULE AUTHENTICATION:\n"
        "Shipper-furnished particulars on this sheet remain unverified by Carrier as to contents.\n"
        "Master / Agent Signature: ____________________________"
    ),
    (
        "CARGO SPECIFICATION ATTESTATION:\n"
        "This sheet is valid only when attached to the matching transport document.\n"
        "Countersigned by Issuing Agent: ____________________________"
    ),
    (
        "MANIFEST CONTINUATION RECORD:\n"
        "Subject to Carrier tariff rules, detention schedules, and local port regulations.\n"
        "Executed by Authorized Representative: ____________________________"
    ),
    (
        "SUPPLEMENTAL SCHEDULE NOTICE:\n"
        "No separate contract of carriage is created by the attached schedule.\n"
        "Carrier / Agent Stamp: ____________________________"
    ),
    (
        "SCHEDULE CONFIRMATION:\n"
        "Particulars declared by Merchant and recorded without Carrier inspection of contents."
        "\nSigned at Place of Issue: ____________________________"
    ),
    (
        "ATTACHMENT CERTIFICATION:\n"
        "All clauses, exceptions, and liability limits on the principal document apply in full.\n"
        "Office Stamp & Initials: ____________________________"
    ),
)

_NUMBERED_BOX_PREFIXES: dict[str, str] = {
    "shipper": "1. ",
    "consignee": "2. ",
    "notify": "3. ",
    "bl_number": "4. ",
    "booking_ref": "5. ",
    "export_refs": "6. ",
    "pre_carriage": "7. ",
    "place_receipt": "8. ",
    "vessel_voyage": "9. ",
    "port_loading": "10. ",
    "port_discharge": "11. ",
    "place_delivery": "12. ",
    "freight_payable": "13. ",
    "num_originals": "14. ",
    "issue_place_date": "15. ",
}

# Authentic continuation-sheet remarks (strictly neutral w.r.t. serviceMode/negotiability/freight)
_RIDER_CONTINUATION_REMARKS: tuple[str, ...] = (
    (
        "Shipper Particulars: Marks, counts, weights, measurements, and cargo descriptions listed "
        "on this continuation sheet are Merchant-declared."
    ),
    (
        "Incorporation: This attached schedule forms an integral part of the referenced transport "
        "document and is governed by the same terms."
    ),
    (
        "Manifest Accuracy: Merchant warrants correctness of tariff codes, seal numbers, package "
        "tallies, and advance customs declarations."
    ),
    (
        "Equipment Redelivery: Containers must be returned swept, clean, odor-free, and stripped "
        "of labels within published depot free time."
    ),
    (
        "Terminal Surcharges: Storage, quay rent, customs scanning, and physical inspection costs "
        "after free time are for Merchant's account."
    ),
    (
        "SOLAS Weight Compliance: Declared container mass figures are relied upon by Carrier for "
        "vessel stowage without re-weighing."
    ),
    (
        "Stowage Discretion: Containers listed above may be stowed on deck or below deck without "
        "notice according to vessel stability plans."
    ),
    (
        "Seal Integrity: Carrier's responsibility for shipper-sealed units is limited to "
        "delivering the container with outer seal intact."
    ),
    (
        "Discharge Readiness: Consignee shall arrange customs release and haulage promptly upon "
        "vessel arrival to avoid terminal congestion fees."
    ),
    (
        "Transshipment Liberty: Listed units may be relayed via feeder vessels or connecting "
        "carriers under the same contractual terms."
    ),
    (
        "Tariff Application: Local destination charges, documentation fees, and equipment "
        "hand-over costs apply per Carrier's local tariff."
    ),
    (
        "Inspection Indemnity: Any authority-ordered devanning, fumigation, or sampling of listed "
        "containers proceeds at Merchant's risk."
    ),
    (
        "Split Delivery Policy: Release of individual containers from this schedule remains "
        "subject to full settlement of all freight and charges."
    ),
    (
        "Cargo Conditioning: Ventilation, humidity, or ambient exposure inside non-reefer dry "
        "equipment is at Merchant's sole risk."
    ),
    (
        "Claims Notice: Apparent damage or shortage on any listed container must be noted in "
        "writing at the time of gate-out delivery."
    ),
    (
        "Weight Tolerance: Minor weighing variances attributable to certified port weighbridge "
        "calibration do not constitute Carrier fault."
    ),
    (
        "Hazardous Placards: Merchant must remove all IMDG placards and residue prior to empty "
        "container return to Carrier's depot."
    ),
    (
        "Documentation Continuity: The transport document number identifies this "
        "attachment and the principal carriage contract."
    ),
)

_FREIGHT_ARR_HUMAN: dict[str, str] = {
    "prepaid": "PREPAID",
    "collect": "COLLECT",
    "payable_elsewhere": "PAYABLE ELSEWHERE",
    "third_party": "THIRD PARTY",
}

_DG_PACKING_GROUP_MAP: dict[str, str] = {
    "HIGH_DANGER": "I",
    "MEDIUM_DANGER": "II",
    "LOW_DANGER": "III",
    "GROUP_I": "I",
    "GROUP_II": "II",
    "GROUP_III": "III",
}

_COMPACT_SIZE_TYPE_MAP: dict[tuple[str | None, str | None], str] = {
    ("TWENTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): "20'GP",
    ("TWENTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): "20'HC",
    ("FORTY_FOOT_STANDARD_HEIGHT", "GENERAL_PURPOSE"): "40'GP",
    ("FORTY_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): "40'HC",
    ("FORTY_FIVE_FOOT_HIGH_CUBE", "GENERAL_PURPOSE"): "45'HC",
    ("FORTY_FOOT_HIGH_CUBE", "REFRIGERATED"): "40'RH",
    ("FORTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED"): "40'RF",
    ("TWENTY_FOOT_STANDARD_HEIGHT", "REFRIGERATED"): "20'RF",
    ("FORTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): "40'OT",
    ("TWENTY_FOOT_STANDARD_HEIGHT", "OPEN_TOP"): "20'OT",
    ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM"): "40'FR",
    ("FORTY_FOOT_STANDARD_HEIGHT", "PLATFORM_COLLAPSIBLE"): "40'CFR",
    ("TWENTY_FOOT_STANDARD_HEIGHT", "DRY_BULK"): "20'BK",
    ("TWENTY_FOOT_STANDARD_HEIGHT", "VENTILATED_GENERAL_PURPOSE"): "20'VH",
    ("FORTY_FOOT_HIGH_CUBE", "INSULATED"): "45H5",
    ("FORTY_FOOT_STANDARD_HEIGHT", "INSULATED"): "40'HI",
    ("TWENTY_FOOT_STANDARD_HEIGHT", "INSULATED"): "20'HI",
    ("TWENTY_FOOT_STANDARD_HEIGHT", "PRESSURIZED_TANK"): "20'TK",
}

_BESIDE_CAPTION_ROLES: frozenset[str] = frozenset(
    {
        "bl_number",
        "booking_ref",
        "scac_code",
        "port_loading",
        "port_discharge",
        "place_receipt",
        "place_delivery",
        "vessel_voyage",
        "vessel_only",
        "voyage_only",
        "num_originals",
        "movement_or_service_type",
        "issue_place_date",
        "place_of_issue",
        "date_of_issue",
        "sob_stamp",
        "freight_payable",
    }
)


def _compact_service_mode_surface(sm: Mapping[str, Any] | None) -> str:
    """Build a guaranteed compact single-line `serviceMode` surface (e.g. `FCL FI/CY`)."""
    if not isinstance(sm, Mapping):
        return ""
    load_map = {
        "FULL_CONTAINER_LOAD": "FCL",
        "LESS_THAN_CONTAINER_LOAD": "LCL",
        "FCL_TO_LCL": "FCL/LCL",
        "LCL_TO_FCL": "LCL/FCL",
        "BREAKBULK": "BREAKBULK",
    }
    hand_map = {
        "CONTAINER_YARD": "CY",
        "CONTAINER_FREIGHT_STATION": "CFS",
        "DOOR": "DOOR",
        "PORT": "PORT",
        "PIER": "PIER",
        "RAIL_RAMP": "RAMP",
        "FREE_IN": "FI",
        "FREE_OUT": "FO",
    }
    parts: list[str] = []
    if sm.get("loadMode"):
        lm = str(sm["loadMode"])
        parts.append(load_map.get(lm, lm))
    if sm.get("originHandover") and sm.get("destinationHandover"):
        oh = hand_map.get(str(sm["originHandover"]), str(sm["originHandover"]))
        dh = hand_map.get(str(sm["destinationHandover"]), str(sm["destinationHandover"]))
        parts.append(f"{oh}/{dh}")
    return " ".join(parts)


_EXTRA_TC_ARTICLES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "SUB-CONTRACTING AND INDEMNITIES",
        (
            "The Carrier shall be entitled to sub-contract on any terms whatsoever the whole or "
            "any part of the Carriage, loading, unloading, storing, warehousing, handling, and "
            "any duties undertaken by the Carrier in relation to the Goods.",
            "Every servant, agent, stevedore, terminal operator, and sub-contractor of the "
            "Carrier shall have the benefit of all exemptions, limitations, provisions, and "
            "liberties benefiting the Carrier as if expressly made for their benefit.",
        ),
    ),
    (
        "MERCHANT'S RESPONSIBILITY AND WARRANTY",
        (
            "All persons coming within the definition of Merchant shall be jointly and severally "
            "liable to the Carrier for the due fulfillment of all obligations undertaken by the "
            "Merchant in this Transport Document.",
            "The Merchant warrants that the description, particulars, tariff classifications, "
            "marks, numbers, quantities, weights, and measurements furnished by or on behalf of "
            "the Shipper are accurate and complete.",
        ),
    ),
    (
        "FREIGHT, CHARGES, AND GENERAL LIEN",
        (
            "Full freight and charges shall be deemed completely earned upon receipt of the "
            "Goods by the Carrier and shall be paid and non-returnable in any event, vessel or "
            "cargo lost or not lost.",
            "The Carrier shall have a general lien on the Goods and any documents relating "
            "thereto for all sums payable to the Carrier under this contract or any prior "
            "contract, including storage, demurrage, detention, and recovery expenses.",
        ),
    ),
    (
        "GENERAL AVERAGE AND SALVAGE",
        (
            "General Average shall be adjusted, stated, and settled at any port or place at the "
            "Carrier's option according to the York-Antwerp Rules and any statutory amendments "
            "applicable thereto.",
            "In the event of accident, danger, damage, or disaster before or after commencement "
            "of the voyage resulting from any cause whatsoever, the Merchant shall contribute "
            "with the Carrier in General Average and pay salvage charges incurred.",
        ),
    ),
    (
        "BOTH-TO-BLAME COLLISION AND DECK STOWAGE",
        (
            "If the Vessel comes into collision with another vessel as a result of negligence "
            "of the other vessel and any act or default in navigation or management of the "
            "carrying Vessel, the Merchant shall indemnify the Carrier against all loss or "
            "liability to the other vessel insofar as it represents loss of the Goods.",
            "Goods stuffed in containers may be carried on or under deck without notice to the "
            "Merchant, and all such Goods shall participate in General Average and be deemed "
            "within the definition of Goods for statutory limitation purposes.",
        ),
    ),
    (
        "GOVERNING LAW, JURISDICTION, AND SEVERABILITY",
        (
            "Except as otherwise compulsorily provided by international convention or national "
            "statute, any claim or dispute arising out of or in connection with this contract "
            "shall be determined in accordance with maritime law at the Carrier's principal "
            "place of business.",
            "If any stipulation, clause, or limitation herein is held void or unenforceable in "
            "whole or in part by any court of competent jurisdiction, all remaining provisions "
            "shall continue in full legal force and effect.",
        ),
    ),
)


def _build_dense_tc_paragraphs(rng: random.Random, *, dense: bool) -> list[str]:
    """Assemble shuffled donor-free maritime T&C articles deduplicated strictly by topic."""
    raw_articles = [*_DENSE_TC_ARTICLES, *_EXTRA_TC_ARTICLES]
    rng.shuffle(raw_articles)
    # Deduplicate overlapping legal subjects (e.g. two freight-and-lien or general-average articles
    # from the merged pools — eliminating the 42% duplicate-subject defect on legal pages!).
    seen_topics: set[str] = set()
    articles: list[tuple[str, tuple[str, ...]]] = []
    for heading, sub_paras in raw_articles:
        h_up = heading.upper()
        if "FREIGHT" in h_up or "LIEN" in h_up:
            topic = "freight_lien"
        elif "GENERAL AVERAGE" in h_up or "SALVAGE" in h_up:
            topic = "general_average"
        elif "BOTH-TO-BLAME" in h_up or "COLLISION" in h_up:
            topic = "collision"
        elif "SUB-CONTRACT" in h_up or "HIMALAYA" in h_up:
            topic = "subcontract"
        elif "DEFINITION" in h_up:
            topic = "definitions"
        elif "JURISDICTION" in h_up or "GOVERNING LAW" in h_up:
            topic = "jurisdiction"
        elif "WARRANTY" in h_up or "MERCHANT" in h_up:
            topic = "merchant_warranty"
        else:
            topic = h_up
        if topic in seen_topics:
            continue
        seen_topics.add(topic)
        articles.append((heading, sub_paras))

    out: list[str] = []
    # Cap at <=14 articles so reverse legal pages stay realistic with 0 Qwen3 6,140-token clips!
    target_articles = (
        min(rng.randint(12, 14), len(articles)) if dense else min(rng.randint(9, 11), len(articles))
    )
    for idx, (heading, sub_paras) in enumerate(articles[:target_articles], start=1):
        chosen_paras = sub_paras if dense else sub_paras[: max(1, min(2, len(sub_paras)))]
        body = " ".join(chosen_paras)
        out.append(f"{idx}. {heading}. {body}")
    return out


@dataclass(frozen=True, slots=True)
class _ClerkTypoProfile:
    """Per-document typography & registration profile calibrated to real PP-OCRv6 distributions."""

    name: str
    caption_nom_fs: float
    caption_max_fs: float
    table_hdr_fs: float
    party_nom_fs: float
    entry_nom_fs: float
    bl_nom_fs: float
    cargo_nom_fs: float
    freight_nom_fs: float
    legal_nom_fs: float
    title_max_fs: float
    brand_max_fs: float
    line_pitch_mult: float
    jitter_x_max_pt: float
    jitter_y_max_pt: float
    use_numbered_captions: bool
    bold_captions: bool
    beside_cap_prob: float
    doc_caption_casing: str = "upper"


def _sample_clerk_typo_profile(
    rng: random.Random,
    entry_font: str,
    scan_profile: str = "digital",
) -> _ClerkTypoProfile:
    """Sample one realistic maritime typography profile matching Real-149 height mean & spread.

    Models BOTH true cross-document scale diversity (`doc_scale` spanning compact liner forms
    to large-print forwarder forms, matching Real `sd(h_p50) = 0.14%`) AND authentic within-page
    contrast between small pre-printed form captions/legal (`P10 ~ 0.76%`) and bold ERP-entered
    shipment data / B/L numbers / headers (`P50 ~ 0.93%`, `P90 ~ 1.15%`, `IQR ~ 0.39%`).
    """
    del scan_profile  # Preserve natural scan-vs-digital cross-document variance (zero flattening!)
    is_mono = entry_font in ("Courier", "Courier-Bold")
    is_serif = entry_font in ("Times-Roman", "Times-Bold")
    font_bump = 0.80 if is_mono else (0.50 if is_serif else 0.0)
    # Real-149 covers span a broad continuous per-document print scale (~0.82x to ~1.22x)
    doc_scale = max(0.82, min(1.22, rng.gauss(1.00, 0.11)))
    roll = rng.random()
    # Real B/Ls number boxes on ~7% of forms (overridden directly by Layer 1C stationery profile!)
    use_num = rng.random() < 0.07
    bold_caps = rng.random() < 0.36
    beside_p = rng.uniform(0.26, 0.44)
    # Calibrated to Real-149 cover casing (overridden directly by Layer 1C stationery profile!)
    doc_casing = rng.choices(["upper", "title", "sentence"], weights=[0.52, 0.34, 0.14], k=1)[0]
    if roll < 0.38:
        entry_fs = rng.uniform(8.6, 9.9) * doc_scale + font_bump
        return _ClerkTypoProfile(
            name="standard_liner",
            caption_nom_fs=rng.uniform(5.6, 6.4) * doc_scale,
            caption_max_fs=7.4 * doc_scale,
            table_hdr_fs=rng.uniform(6.0, 7.0) * doc_scale,
            party_nom_fs=rng.uniform(8.5, 9.7) * doc_scale + font_bump,
            entry_nom_fs=entry_fs,
            bl_nom_fs=entry_fs + rng.uniform(3.2, 5.2),
            cargo_nom_fs=rng.uniform(8.3, 9.5) * doc_scale + font_bump,
            freight_nom_fs=rng.uniform(7.4, 8.5) * doc_scale + font_bump,
            legal_nom_fs=max(5.9, rng.uniform(6.0, 6.7) * doc_scale),
            title_max_fs=rng.uniform(19.0, 24.5) * doc_scale,
            brand_max_fs=rng.uniform(22.0, 28.5) * doc_scale,
            line_pitch_mult=rng.uniform(1.19, 1.29),
            jitter_x_max_pt=rng.uniform(2.6, 5.2),
            jitter_y_max_pt=rng.uniform(4.2, 7.8),
            use_numbered_captions=use_num,
            bold_captions=bold_caps,
            beside_cap_prob=beside_p,
            doc_caption_casing=doc_casing,
        )
    if roll < 0.66:
        entry_fs = rng.uniform(9.2, 10.7) * doc_scale + font_bump
        return _ClerkTypoProfile(
            name="spacious_forwarder",
            caption_nom_fs=rng.uniform(5.7, 6.6) * doc_scale,
            caption_max_fs=7.7 * doc_scale,
            table_hdr_fs=rng.uniform(6.3, 7.4) * doc_scale,
            party_nom_fs=rng.uniform(8.9, 10.2) * doc_scale + font_bump,
            entry_nom_fs=entry_fs,
            bl_nom_fs=entry_fs + rng.uniform(3.4, 5.4),
            cargo_nom_fs=rng.uniform(8.7, 10.0) * doc_scale + font_bump,
            freight_nom_fs=rng.uniform(7.7, 8.8) * doc_scale + font_bump,
            legal_nom_fs=max(6.0, rng.uniform(6.1, 6.8) * doc_scale),
            title_max_fs=rng.uniform(20.0, 26.0) * doc_scale,
            brand_max_fs=rng.uniform(23.0, 29.5) * doc_scale,
            line_pitch_mult=rng.uniform(1.22, 1.33),
            jitter_x_max_pt=rng.uniform(3.0, 5.8),
            jitter_y_max_pt=rng.uniform(4.6, 8.4),
            use_numbered_captions=use_num,
            bold_captions=bold_caps,
            beside_cap_prob=beside_p,
            doc_caption_casing=doc_casing,
        )
    if roll < 0.86:
        entry_fs = rng.uniform(8.8, 10.2) * doc_scale + font_bump
        return _ClerkTypoProfile(
            name="typewriter_erp",
            caption_nom_fs=rng.uniform(5.5, 6.2) * doc_scale,
            caption_max_fs=7.1 * doc_scale,
            table_hdr_fs=rng.uniform(5.9, 6.8) * doc_scale,
            party_nom_fs=rng.uniform(8.6, 9.9) * doc_scale + font_bump,
            entry_nom_fs=entry_fs,
            bl_nom_fs=entry_fs + rng.uniform(3.0, 4.8),
            cargo_nom_fs=rng.uniform(8.5, 9.8) * doc_scale + font_bump,
            freight_nom_fs=rng.uniform(7.5, 8.6) * doc_scale + font_bump,
            legal_nom_fs=max(5.9, rng.uniform(6.0, 6.6) * doc_scale),
            title_max_fs=rng.uniform(18.5, 23.5) * doc_scale,
            brand_max_fs=rng.uniform(21.0, 27.5) * doc_scale,
            line_pitch_mult=rng.uniform(1.20, 1.31),
            jitter_x_max_pt=rng.uniform(3.2, 6.2),
            jitter_y_max_pt=rng.uniform(4.8, 8.6),
            use_numbered_captions=use_num,
            bold_captions=bold_caps,
            beside_cap_prob=beside_p,
            doc_caption_casing=doc_casing,
        )
    entry_fs = rng.uniform(7.9, 9.1) * doc_scale + font_bump
    return _ClerkTypoProfile(
        name="compact_dense",
        caption_nom_fs=rng.uniform(5.4, 6.0) * doc_scale,
        caption_max_fs=6.8 * doc_scale,
        table_hdr_fs=rng.uniform(5.6, 6.5) * doc_scale,
        party_nom_fs=rng.uniform(7.8, 8.9) * doc_scale + font_bump,
        entry_nom_fs=entry_fs,
        bl_nom_fs=entry_fs + rng.uniform(2.8, 4.4),
        cargo_nom_fs=rng.uniform(7.8, 8.9) * doc_scale + font_bump,
        freight_nom_fs=rng.uniform(6.9, 7.9) * doc_scale + font_bump,
        legal_nom_fs=max(5.8, rng.uniform(5.9, 6.4) * doc_scale),
        title_max_fs=rng.uniform(17.5, 22.0) * doc_scale,
        brand_max_fs=rng.uniform(20.0, 26.0) * doc_scale,
        line_pitch_mult=rng.uniform(1.17, 1.26),
        jitter_x_max_pt=rng.uniform(2.2, 4.4),
        jitter_y_max_pt=rng.uniform(3.6, 6.6),
        use_numbered_captions=use_num,
        bold_captions=bold_caps,
        beside_cap_prob=beside_p * 0.85,
        doc_caption_casing=doc_casing,
    )


_PARTY_ROLES: frozenset[str] = frozenset(
    {"shipper", "consignee", "notify", "also_notify", "forwarding_agent", "delivery_agent"}
)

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

_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _norm_alnum(text: str) -> str:
    return _ALNUM_RE.sub("", text.lower())


@dataclass(frozen=True, slots=True)
class FactMention:
    """One verified physical placement of an R35 target fact onto a rendered page."""

    fact_path: str
    surface_text: str
    page_index: int
    region_id: str
    role: str
    overflowed: bool = False


@dataclass(frozen=True, slots=True)
class FactConservationReport:
    """End-to-end audit verifying zero silent drops across the complete multi-page packet."""

    conservation_ok: bool
    total_facts: int
    placed_facts: int
    overflow_facts: int
    missing_facts: tuple[str, ...]
    mentions: tuple[FactMention, ...]


@dataclass(frozen=True, slots=True)
class ClerkedPacketBundle:
    """Complete rendered multi-page Flow V8 + R35 Clerk packet ready for PDF & PP-OCRv6."""

    document_id: str
    packet: MultiPagePacketBlueprint
    document_spec: VectorDocumentSpec
    blank_document_spec: VectorDocumentSpec
    target: dict[str, Any]
    disjoint_verbatim_segments: dict[str, list[str]]
    conservation: FactConservationReport
    pages_rendered: int
    overflow_riders_added: int
    carrier_contradictions: int
    clerk_meta: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _PreparedContainerRow:
    ctr_idx: int
    eq_id_raw: str
    eq_id_surface: str
    size_type_str: str
    compact_size_type_str: str
    seal_lines: tuple[str, ...]
    pkg_str: str
    gross_str: str
    vol_str: str
    gross_bare_str: str
    vol_bare_str: str
    gross_unit: str
    vol_unit: str
    vgm_str: str
    temp_str: str
    tare_str: str
    soc_str: str
    fact_paths: tuple[tuple[str, str], ...]


@dataclass(frozen=True, slots=True)
class _CargoLineItem:
    """One logical unit (summary block, container row, or overflow note) queued for cargo canvas."""

    kind: str  # "narrative_row" | "container_row" | "note_block"
    col_values: dict[str, str]  # semantic_function -> text (for column-aligned rendering)
    full_lines: tuple[str, ...]  # fallback full-width lines when a column is too narrow
    fact_paths: tuple[tuple[str, str], ...]  # (fact_path, surface_text)
    atomic_cols: frozenset[str] = frozenset()
    prefer_rider: bool = False
    is_overflow: bool = False
    is_totals_row: bool = False
    prepared_container: _PreparedContainerRow | None = None
    bare_wt_str: str = ""
    bare_vol_str: str = ""
    wt_unit: str = ""
    vol_unit: str = ""


def _document_title_for_r35(
    target: Mapping[str, Any],
    page_role: str,
    rng: random.Random,
    *,
    wide_box: bool = False,
) -> str:
    """Select a page title strictly coherent with the R35 `documentType` & `negotiability` rules.

    Reuses `_SHORT_DOCUMENT_TITLES` / `_LONG_DOCUMENT_TITLES` from `html_realizer.py` so:
      - `BILL_OF_LADING` authentically includes `"COMBINED TRANSPORT BILL OF LADING"` and
        `"BILL OF LADING FOR OCEAN TRANSPORT OR MULTIMODAL TRANSPORT"` (matching real B/Ls);
      - `MULTIMODAL_TRANSPORT_DOCUMENT` uses strictly multimodal *document* titles;
      - `MASTER_BILL_OF_LADING` explicitly carries `"MASTER BILL OF LADING"`.
    """
    doc_type = str(target.get("documentType") or "BILL_OF_LADING")
    neg = str(target.get("negotiability") or "non_negotiable")
    if page_role == "legal_terms":
        return "TERMS AND CONDITIONS OF CARRIAGE"
    if page_role in ("continuation_rider", "hybrid_rider"):
        if doc_type == "SEA_WAYBILL":
            return rng.choice(("CONTINUATION SHEET - SEA WAYBILL", "SEA WAYBILL - ATTACHED RIDER"))
        if doc_type == "MULTIMODAL_TRANSPORT_DOCUMENT":
            return "CONTINUATION SHEET - MULTIMODAL TRANSPORT DOCUMENT"
        if doc_type == "MASTER_BILL_OF_LADING":
            return "CONTINUATION SHEET - MASTER BILL OF LADING"
        if doc_type == "HOUSE_BILL_OF_LADING":
            return "CONTINUATION SHEET - HOUSE BILL OF LADING"
        return rng.choice(
            (
                "CONTINUATION SHEET - BILL OF LADING",
                "ATTACHED RIDER - BILL OF LADING",
                "BILL OF LADING CONTINUATION",
            )
        )
    pool_map = (
        _LONG_DOCUMENT_TITLES if (wide_box and rng.random() < 0.55) else _SHORT_DOCUMENT_TITLES
    )
    candidates = pool_map.get(doc_type, _SHORT_DOCUMENT_TITLES["BILL_OF_LADING"])
    if doc_type == "BILL_OF_LADING" and neg == "negotiable":
        candidates = (*candidates, "ORIGINAL BILL OF LADING")
    elif doc_type == "BILL_OF_LADING" and neg == "non_negotiable":
        candidates = (*candidates, "NON-NEGOTIABLE BILL OF LADING")
    elif doc_type == "HOUSE_BILL_OF_LADING" and neg == "negotiable":
        candidates = ("HOUSE BILL OF LADING", "ORIGINAL HOUSE BILL OF LADING")
    if target.get("numberOfOriginals") in (0, "0"):
        candidates = tuple(t for t in candidates if not re.search(r"\bORIGINAL\b", t, re.I))
    chosen_t = rng.choice(candidates)
    return _apply_doc_casing(chosen_t, "title") if rng.random() < 0.36 else chosen_t


@dataclass(slots=True)
class _DocFormattingStyle:
    """Document-level Clerk formatting conventions kept consistent across all rows of one B/L.

    A real ERP / B/L clerk does not mix `40'HC`, `40'HQ`, `40 DRY 9'6`, `24,202 KGS` and
    `20,962.00 KG`, or bare seals vs `SEAL:` vs `SL:` inside the same container table.
    Sampling these choices ONCE per document preserves full cross-document diversity while
    guaranteeing within-document typographic and numeric consistency.
    """

    measure_style: str
    unowned_seal_first_prefix: str
    unowned_seal_extra_prefix: str
    int_use_2dp: bool
    dp1_use_2dp: bool
    nospace_dp1_use_3dp: bool
    trailing3_commas: bool
    euro_use_3dp: bool
    euro_bare_comma: bool
    euro_space_unit: bool
    lead_zero_space_unit: bool
    unit_surfaces: dict[str, str]
    size_type_surfaces: dict[tuple[str | None, str | None], str]
    size_prefix_surfaces: dict[tuple[str | None, str | None], str]
    pkg_unit_surfaces: dict[str, str]
    pkg_use_comma: bool
    eq_space_hyphen_chk: bool = False
    ctr_multiline_subrow: bool = False
    single_ctr_inline_mode: bool = False
    eq_seal_adjacent: bool = False
    eq_seal_same_line: bool = False


def _sample_doc_formatting_style(
    rng: random.Random,
    measure_surface_style: str,
) -> _DocFormattingStyle:
    """Sample one consistent per-document Clerk style for units, decimals, seals, and sizes."""
    # Unowned seal style: 55% bare across all rows; 45% one consistent prefix token across all rows.
    if rng.random() < 0.55:
        first_seal_pref = ""
    else:
        cap = rng.choices(
            ["SEAL:", "SEAL NO.", "Seal:", "SEAL/", "SL:"],
            weights=[0.36, 0.28, 0.16, 0.12, 0.08],
            k=1,
        )[0]
        first_seal_pref = cap if (cap.endswith(("/", ":")) and rng.random() < 0.45) else f"{cap} "
    extra_cap = rng.choices(
        ["SEAL:", "SEAL NO.", "Seal:", "SEAL/", "SL:"],
        weights=[0.36, 0.28, 0.16, 0.12, 0.08],
        k=1,
    )[0]
    extra_seal_pref = (
        extra_cap if (extra_cap.endswith(("/", ":")) and rng.random() < 0.45) else f"{extra_cap} "
    )
    unit_surfaces = {
        u_key: rng.choice(surfaces) for u_key, surfaces in _UNIT_SURFACES.items() if surfaces
    }
    return _DocFormattingStyle(
        measure_style=measure_surface_style,
        unowned_seal_first_prefix=first_seal_pref,
        unowned_seal_extra_prefix=extra_seal_pref,
        int_use_2dp=(rng.random() < 0.55),
        dp1_use_2dp=(rng.random() < 0.60),
        nospace_dp1_use_3dp=(rng.random() < 0.45),
        trailing3_commas=(rng.random() < 0.45),
        euro_use_3dp=(rng.random() < 0.45),
        euro_bare_comma=(rng.random() < 0.42),
        euro_space_unit=(rng.random() < 0.78),
        lead_zero_space_unit=(rng.random() < 0.80),
        unit_surfaces=unit_surfaces,
        size_type_surfaces={},
        size_prefix_surfaces={},
        pkg_unit_surfaces={},
        pkg_use_comma=(rng.random() < 0.55),
        # Real-149 pattern (`ABCD 123456-7`, space after 4 letters + hyphen before check digit):
        # previously absent from both Phase 4 and R37-OptB!
        eq_space_hyphen_chk=(rng.random() < 0.14),
        # ~18% of multi-container bills stack seal/weight onto a subline (Real 81.8% vs P4 98.3%)
        ctr_multiline_subrow=(rng.random() < 0.18),
        # ~55% of single-container bills print ID+seal+pkgs compactly on a shared baseline
        single_ctr_inline_mode=(rng.random() < 0.55),
        # Keep container ID and primary seal adjacent on ~78% of bills (moves `ctr_seal_dist_gt2`
        # from 61.8% down toward Real-149's 39.7%, while honoring `interleave_seal_subrow`!).
        eq_seal_adjacent=(rng.random() < 0.78),
        eq_seal_same_line=(rng.random() < 0.65),
    )


def _format_measure_consistent(
    m: Mapping[str, Any] | None,
    doc_style: _DocFormattingStyle,
    *,
    style: str = "space",
) -> str:
    """Format a weight/volume using document-locked unit surface and decimal convention."""
    if not m or m.get("value") is None:
        return ""
    raw_val = m["value"]
    u_key = str(m.get("unit") or "")
    unit = doc_style.unit_surfaces.get(u_key, u_key.upper())
    val_f = float(raw_val)
    raw_str = f"{val_f:.6f}".rstrip("0").rstrip(".")
    dp = len(raw_str.split(".")[1]) if "." in raw_str else 0

    if style == "leading_zero":
        eff_dp = max(1, dp) if dp <= 2 else dp
        base_s = f"{val_f:.{eff_dp}f}"
        pad = "00" if val_f < 1000.0 else "0"
        num_s = f"{pad}{base_s}"
        return f"{num_s} {unit}" if doc_style.lead_zero_space_unit else f"{num_s}{unit}"

    if style == "euro_dot_comma":
        eff_dp = max(2, dp) if dp <= 2 else dp
        if eff_dp == 2 and doc_style.euro_use_3dp:
            eff_dp = 3
        if doc_style.euro_bare_comma:
            num_s = f"{val_f:.{eff_dp}f}".replace(".", ",")
        else:
            us_s = f"{val_f:,.{eff_dp}f}"
            num_s = us_s.replace(",", "_").replace(".", ",").replace("_", ".")
        return f"{num_s} {unit}" if doc_style.euro_space_unit else f"{num_s}{unit}"

    if dp >= 3:
        num_s = f"{val_f:.{dp}f}" if style == "nospace" else f"{val_f:,.{dp}f}"
    elif style == "trailing3":
        num_s = f"{val_f:,.3f}" if doc_style.trailing3_commas else f"{val_f:.3f}"
    elif dp == 2:
        num_s = f"{val_f:.2f}" if style == "nospace" else f"{val_f:,.2f}"
    elif dp == 1:
        if style == "nospace":
            num_s = f"{val_f:.3f}" if doc_style.nospace_dp1_use_3dp else f"{val_f:.2f}"
        else:
            num_s = f"{val_f:,.2f}" if doc_style.dp1_use_2dp else f"{val_f:,.1f}"
    else:
        # Whole number: apply ONE document-locked choice (either all `.00` or all integer)!
        if style == "nospace":
            num_s = f"{val_f:.2f}" if doc_style.int_use_2dp else f"{round(val_f):d}"
        else:
            num_s = f"{val_f:,.2f}" if doc_style.int_use_2dp else f"{round(val_f):,d}"

    if style == "bare_under_hdr":
        return num_s
    if style == "nospace":
        return f"{num_s}{unit}"
    return f"{num_s} {unit}"


def _format_eq_size_type_consistent(
    ctr: Mapping[str, Any],
    rng: random.Random,
    doc_style: _DocFormattingStyle | None,
) -> str:
    """Format `(sizeCategory, typeCategory)` consistently across all rows of one B/L."""
    if doc_style is None:
        return _format_eq_size_type(ctr, rng)
    sz = ctr.get("sizeCategory")
    tp = ctr.get("typeCategory")
    if sz is None and tp is None:
        return str(ctr["typeDescription"]) if ctr.get("typeDescription") else ""
    key = (str(sz) if sz is not None else None, str(tp) if tp is not None else None)
    cached = doc_style.size_type_surfaces.get(key)
    if cached is not None:
        return cached
    chosen = _format_eq_size_type(ctr, rng)
    doc_style.size_type_surfaces[key] = chosen
    return chosen


def _format_eq_size_prefix_consistent(
    ctr: Mapping[str, Any],
    rng: random.Random,
    doc_style: _DocFormattingStyle | None,
) -> str:
    """Format container size-prefix consistently across all rows of one B/L."""
    if doc_style is None:
        return _format_eq_size_prefix_token(ctr, rng)
    sz = ctr.get("sizeCategory")
    tp = ctr.get("typeCategory")
    key = (str(sz) if sz is not None else None, str(tp) if tp is not None else None)
    cached = doc_style.size_prefix_surfaces.get(key)
    if cached is not None:
        return cached
    chosen = _format_eq_size_prefix_token(ctr, rng)
    doc_style.size_prefix_surfaces[key] = chosen
    return chosen


def _split_description_across_pages(desc: str) -> tuple[str, str] | None:
    """Split a goods description cleanly into `(cover_part, rider_part)` without mid-word cuts."""
    clean = desc.strip()
    if not clean:
        return None
    raw_lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if len(raw_lines) >= 2:
        mid = max(1, len(raw_lines) // 2)
        return "\n".join(raw_lines[:mid]), "\n".join(raw_lines[mid:])
    for sep in ("; ", ", "):
        clauses = [c.strip() for c in clean.split(sep) if c.strip()]
        if len(clauses) >= 2:
            mid = max(1, len(clauses) // 2)
            return sep.join(clauses[:mid]), sep.join(clauses[mid:])
    words = clean.split()
    if len(words) >= 8:
        mid = len(words) // 2
        return " ".join(words[:mid]), " ".join(words[mid:])
    return None


def _format_seal_plain(
    seal: Mapping[str, Any],
    rng: random.Random,
    *,
    allow_bare: bool = True,
    doc_style: _DocFormattingStyle | None = None,
) -> str:
    """Format one R35 container seal in plain text strictly preserving `sealingParty` evidence."""
    num = str(seal["sealNumber"]).strip()
    sp = seal.get("sealingParty")
    if sp is not None:
        cap, sep, heading = owned_caption(str(sp), rng)
        prefix = "Seal Number: " if heading else ""
        return f"{prefix}{cap}{sep}{num}"
    if doc_style is not None:
        pref = (
            doc_style.unowned_seal_first_prefix
            if allow_bare
            else doc_style.unowned_seal_extra_prefix
        )
        return f"{pref}{num}"
    if allow_bare and rng.random() < 0.55:
        return num
    cap = rng.choices(
        ["SEAL:", "SEAL NO.", "Seal:", "SEAL/", "SL:"],
        weights=[0.36, 0.28, 0.16, 0.12, 0.08],
        k=1,
    )[0]
    return f"{cap}{num}" if cap.endswith(("/", ":")) and rng.random() < 0.45 else f"{cap} {num}"


def _format_party_lines_r35(
    role_key: str,
    party: Mapping[str, Any] | None,
    *,
    negotiable_consignee: bool,
    bare_to_order: bool,
    inline_to_order: bool,
    id_indices_in_box: set[int],
    render_options: Mapping[str, Any],
    rng: random.Random,
    disjoint_out: dict[str, list[str]],
    target_path_prefix: str,
    box_w_pt: float = 0.0,
) -> list[str]:
    """Render one R35 party into plain lines with exact negotiable `"TO ORDER"` semantics."""
    if role_key == "consignee" and party is None:
        return ["TO ORDER"] if (negotiable_consignee or bare_to_order) else []
    if party is None:
        return []

    cap_casing = str(render_options.get("caption_casing") or "upper")
    contact_no_space = bool(render_options.get("contact_no_space"))
    glued_na_map = render_options.get("party_glued_name_addr") or {}
    glued_ac_map = render_options.get("party_glued_addr_contact") or {}
    disjoint_map = render_options.get("party_disjoint_interrupted") or {}
    add_pref_map = render_options.get("party_add_prefix") or {}
    fax_map = render_options.get("fax_distractors") or {}
    swift_map = render_options.get("swift_bic_distractors") or {}
    rk_opt = "notify" if role_key.startswith("notify") else role_key

    # Box-width-aware address wrapping: allow 36-64 char addresses to stay in ONE OCR region
    # on ~24% of wide party boxes (matching Real-149's 20/223 = 9.0% single-region rate!).
    addr_wrap_cap: int | None = None
    if box_w_pt >= 195.0 and rng.random() < 0.24:
        addr_wrap_cap = rng.randint(54, 72)

    lines = _format_party_block(
        party,
        render_ids_in_box=bool(id_indices_in_box),
        id_indices_in_box=id_indices_in_box,
        rng=rng,
        contact_no_space=contact_no_space,
        caption_casing=cap_casing,
        fax_number=str(fax_map.get(rk_opt) or ""),
        swift_bic=str(swift_map.get(rk_opt) or ""),
        add_addr_prefix=bool(add_pref_map.get(rk_opt)),
        role_key=role_key,
        glued_name_addr=bool(glued_na_map.get(rk_opt)),
        glued_addr_contact=bool(glued_ac_map.get(rk_opt)),
        disjoint_interrupted=bool(disjoint_map.get(rk_opt, False)),
        target_path_prefix=target_path_prefix,
        disjoint_out=disjoint_out,
        contact_name_bare_line=bool(render_options.get("contact_name_bare_line")),
        addr_wrap_max_chars=addr_wrap_cap,
    )
    if role_key == "consignee" and negotiable_consignee and lines:
        to_pref = rng.choice(("TO ORDER OF", "TO THE ORDER OF"))
        if inline_to_order and not lines[0].upper().startswith(("TO ORDER", "TO THE ORDER")):
            lines[0] = f"{to_pref} {lines[0]}"
        elif not lines[0].upper().startswith(("TO ORDER", "TO THE ORDER")):
            lines = [to_pref, *lines]
    return lines


def _format_flash_point(temperature: Mapping[str, Any]) -> str:
    """Preserve the printed sign, magnitude and scale without converting or rounding."""
    value = temperature["value"]
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"Invalid flash point temperature {value!r}")
    unit = {"celsius": "C", "fahrenheit": "F"}[temperature["unit"]]
    return f"FLASH POINT: {value} DEG {unit}"


def _collect_required_r35_facts(target: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Enumerate every non-null leaf fact in `target` that MUST appear in rendered OCR."""
    facts: list[tuple[str, str]] = []

    def add(path: str, val: Any) -> None:
        if val is not None and str(val).strip():
            facts.append((path, str(val).strip()))

    for key in (
        "billOfLadingNumber",
        "originalBillOfLadingNumber",
        "masterBillOfLadingNumber",
        "bookingNumber",
        "issueDate",
        "shippedOnBoardDate",
    ):
        add(key, target.get(key))

    if target.get("numberOfOriginals") is not None:
        add("numberOfOriginals", str(target["numberOfOriginals"]))

    sm = target.get("serviceMode")
    if isinstance(sm, Mapping):
        add("serviceMode.loadMode", sm.get("loadMode"))
        add("serviceMode.originHandover", sm.get("originHandover"))
        add("serviceMode.destinationHandover", sm.get("destinationHandover"))

    poi = target.get("placeOfIssue")
    if isinstance(poi, Mapping):
        add("placeOfIssue.name", poi.get("name"))

    tr = target.get("transport") or {}
    if isinstance(tr, Mapping):
        for tk in ("carrierName", "carrierCode", "vesselName", "voyageNumber", "vesselImoNumber"):
            add(f"transport.{tk}", tr.get(tk))

    rt = target.get("route") or {}
    if isinstance(rt, Mapping):
        for rk in (
            "placeOfReceipt",
            "portOfLoading",
            "transshipmentPort",
            "portOfDischarge",
            "placeOfDelivery",
            "finalDestination",
        ):
            loc = rt.get(rk)
            if isinstance(loc, Mapping):
                add(f"route.{rk}.name", loc.get("name"))

    pts = target.get("parties") or {}
    if isinstance(pts, Mapping):
        for role in ("shipper", "consignee", "forwardingAgent", "deliveryAgent", "consolidator"):
            p_obj = pts.get(role)
            if isinstance(p_obj, Mapping):
                add(f"parties.{role}.name", p_obj.get("name"))
                add(f"parties.{role}.addressLine", p_obj.get("addressLine"))
                for pi, pid in enumerate(p_obj.get("partyIdentifiers") or []):
                    add(f"parties.{role}.partyIdentifiers[{pi}].value", pid.get("value"))
                cd = p_obj.get("contactDetails") or {}
                if isinstance(cd, Mapping):
                    add(f"parties.{role}.contactDetails.contactName", cd.get("contactName"))
                    for ei, em in enumerate(cd.get("emailAddresses") or []):
                        add(f"parties.{role}.contactDetails.emailAddresses[{ei}]", em)
                    for wi, wu in enumerate(cd.get("websiteUrls") or []):
                        add(f"parties.{role}.contactDetails.websiteUrls[{wi}]", wu)
                    for phi, ph in enumerate(cd.get("phoneNumbers") or []):
                        add(f"parties.{role}.contactDetails.phoneNumbers[{phi}]", ph)
        for ni, np_obj in enumerate(pts.get("notifyParties") or []):
            if isinstance(np_obj, Mapping):
                add(f"parties.notifyParties[{ni}].name", np_obj.get("name"))
                add(f"parties.notifyParties[{ni}].addressLine", np_obj.get("addressLine"))
                for pi, pid in enumerate(np_obj.get("partyIdentifiers") or []):
                    add(
                        f"parties.notifyParties[{ni}].partyIdentifiers[{pi}].value",
                        pid.get("value"),
                    )
                cd = np_obj.get("contactDetails") or {}
                if isinstance(cd, Mapping):
                    add(
                        f"parties.notifyParties[{ni}].contactDetails.contactName",
                        cd.get("contactName"),
                    )
                    for ei, em in enumerate(cd.get("emailAddresses") or []):
                        add(f"parties.notifyParties[{ni}].contactDetails.emailAddresses[{ei}]", em)
                    for wi, wu in enumerate(cd.get("websiteUrls") or []):
                        add(f"parties.notifyParties[{ni}].contactDetails.websiteUrls[{wi}]", wu)
                    for phi, ph in enumerate(cd.get("phoneNumbers") or []):
                        add(f"parties.notifyParties[{ni}].contactDetails.phoneNumbers[{phi}]", ph)

    for ci, ctr in enumerate(target.get("containerInformation") or []):
        if not isinstance(ctr, Mapping):
            continue
        add(f"containerInformation[{ci}].equipmentIdentifier", ctr.get("equipmentIdentifier"))
        if ctr.get("sizeCategory") or ctr.get("typeCategory"):
            st_lbl = f"{ctr.get('sizeCategory') or ''}/{ctr.get('typeCategory') or ''}"
            add(f"containerInformation[{ci}].sizeType", st_lbl)
        vgm = ctr.get("verifiedGrossMass")
        if isinstance(vgm, Mapping) and vgm.get("value") is not None:
            add(f"containerInformation[{ci}].verifiedGrossMass", vgm["value"])
        for si, seal in enumerate(ctr.get("seals") or []):
            add(f"containerInformation[{ci}].seals[{si}].sealNumber", seal.get("sealNumber"))
            if seal.get("sealingParty"):
                add(f"containerInformation[{ci}].seals[{si}].sealingParty", seal["sealingParty"])

    for gi, g_obj in enumerate(target.get("goodsItemDetails") or []):
        if not isinstance(g_obj, Mapping):
            continue
        add(f"goodsItemDetails[{gi}].description", g_obj.get("description"))
        for hi, hs in enumerate(g_obj.get("hsCodes") or []):
            add(f"goodsItemDetails[{gi}].hsCodes[{hi}]", hs)
        for mi, mk in enumerate(g_obj.get("marksAndNumbers") or []):
            add(f"goodsItemDetails[{gi}].marksAndNumbers[{mi}]", mk)
        for pi, pk in enumerate(g_obj.get("numberAndTypeOfPackages") or []):
            if pk.get("packageQuantity") is not None:
                add(f"goodsItemDetails[{gi}].packages[{pi}].qty", pk["packageQuantity"])
            if pk.get("typeOfPackages"):
                add(f"goodsItemDetails[{gi}].packages[{pi}].typeOfPackages", pk["typeOfPackages"])
        for hi_i, hi_s in enumerate(g_obj.get("handlingInstructions") or []):
            add(f"goodsItemDetails[{gi}].handlingInstructions[{hi_i}]", hi_s)
        g_orig = g_obj.get("origin")
        if isinstance(g_orig, Mapping):
            add(f"goodsItemDetails[{gi}].origin.name", g_orig.get("name"))
            add(f"goodsItemDetails[{gi}].origin.identifier", g_orig.get("identifier"))
        for di, dg in enumerate(g_obj.get("dangerousGoods") or []):
            dg_path = f"goodsItemDetails[{gi}].dangerousGoods[{di}]"
            add(f"{dg_path}.unNumber", dg.get("unNumber"))
            if dg.get("flashPoint") is not None:
                temperature = dg["flashPoint"]["temperature"]
                add(f"{dg_path}.flashPoint.temperature.value", temperature["value"])
                add(f"{dg_path}.flashPoint.temperature.unit", temperature["unit"])

    frt = target.get("freight")
    if isinstance(frt, Mapping):
        pp = frt.get("paymentPlace")
        if isinstance(pp, Mapping):
            add("freight.paymentPlace.name", pp.get("name"))

    return facts


def _prepare_container_rows(
    target: Mapping[str, Any],
    render_options: Mapping[str, Any],
    rng: random.Random,
    *,
    wt_style_override: str | None = None,
    vol_style_override: str | None = None,
    doc_style: _DocFormattingStyle | None = None,
) -> list[_PreparedContainerRow]:
    """Build per-container payloads joined with `splitGoodsPlacement` and `per_ctr_measures`."""
    containers = list(target.get("containerInformation") or [])
    if not containers:
        return []
    goods_list = list(target.get("goodsItemDetails") or [])
    goods0 = goods_list[0] if goods_list else {}
    placements = {
        str(p.get("equipmentIdentifier") or ""): p
        for p in (goods0.get("splitGoodsPlacement") or [])
        if isinstance(p, Mapping)
    }
    per_ctr_measures: Mapping[str, Any] = render_options.get("per_ctr_measures") or {}
    pkg_rows = list(goods0.get("numberAndTypeOfPackages") or [])
    alloc_idx = int(render_options.get("alloc_pkg_index") or 0)
    # D5b FIX: Detect mixed-family additive package splits (e.g. `120 CARTONS + 40 DRUMS = 160`
    # summed into per-container totals). NEVER slap line-0's specific family noun (`CARTONS`)
    # onto combined multi-family totals — use neutral generic `PKGS` / `PACKAGES` instead!
    distinct_pkg_fams = {
        str(p.get("packageFamily") or p.get("typeOfPackages") or "").strip().upper()
        for p in pkg_rows
        if isinstance(p, Mapping) and (p.get("packageFamily") or p.get("typeOfPackages"))
    }
    pkg_qty_list = [
        int(p["packageQuantity"])
        for p in pkg_rows
        if isinstance(p, Mapping) and p.get("packageQuantity") is not None
    ]
    split_qty_sum = sum(
        int(p["packageQuantity"])
        for p in placements.values()
        if isinstance(p, Mapping) and p.get("packageQuantity") is not None
    )
    is_mixed_additive_pkgs = bool(
        len(distinct_pkg_fams) >= 2
        and len(pkg_qty_list) >= 2
        and split_qty_sum > 0
        and split_qty_sum == sum(pkg_qty_list)
        and split_qty_sum not in pkg_qty_list
    )
    if is_mixed_additive_pkgs:
        alloc_pkg_template: dict[str, Any] = {"packageFamily": "PACKAGE", "typeOfPackages": "PKGS"}
    else:
        alloc_pkg_template = (
            dict(pkg_rows[alloc_idx])
            if 0 <= alloc_idx < len(pkg_rows)
            else (dict(pkg_rows[0]) if pkg_rows else {"packageFamily": "PACKAGE"})
        )
    eq_style = str(render_options.get("ctr_id_surface_style") or "plain")
    raw_meas_style = str(render_options.get("measure_surface_style") or "space")
    eff_wt_style = wt_style_override or (
        "space" if raw_meas_style == "bare_under_hdr" else raw_meas_style
    )
    eff_vol_style = vol_style_override or (
        "space" if raw_meas_style == "bare_under_hdr" else raw_meas_style
    )
    tare_map = render_options.get("ctr_tare_by_id") or {}
    soc_tag = bool(render_options.get("soc_container_tag"))

    rows: list[_PreparedContainerRow] = []
    for ci, ctr in enumerate(containers):
        eq_id = str(ctr["equipmentIdentifier"]).strip()
        sz_pref = (
            _format_eq_size_prefix_consistent(ctr, rng, doc_style)
            if eq_style == "size_prefix"
            else ""
        )
        eq_surf = _format_eq_id_surface(eq_id, eq_style, size_prefix_tok=sz_pref)
        if (
            doc_style is not None
            and doc_style.eq_space_hyphen_chk
            and eq_style != "size_prefix"
            and len(eq_id) == 11
            and eq_id[:4].isalpha()
            and eq_id[4:].isdigit()
        ):
            eq_surf = f"{eq_id[:4]} {eq_id[4:10]}-{eq_id[10]}"
        st_str = (
            ""
            if (eq_style == "size_prefix" and sz_pref)
            else _format_eq_size_type_consistent(ctr, rng, doc_style)
        )
        compact_st = (
            ""
            if (eq_style == "size_prefix" and sz_pref)
            else _COMPACT_SIZE_TYPE_MAP.get(
                (
                    str(ctr["sizeCategory"]) if ctr.get("sizeCategory") else None,
                    str(ctr["typeCategory"]) if ctr.get("typeCategory") else None,
                ),
                st_str,
            )
        )

        seals_out: list[str] = []
        fact_paths: list[tuple[str, str]] = [
            (f"containerInformation[{ci}].equipmentIdentifier", eq_surf)
        ]
        if ctr.get("sizeCategory") or ctr.get("typeCategory"):
            fact_paths.append(
                (f"containerInformation[{ci}].sizeType", sz_pref if sz_pref else st_str)
            )
        for si, seal in enumerate(ctr.get("seals") or []):
            s_str = _format_seal_plain(seal, rng, allow_bare=(si == 0), doc_style=doc_style)
            seals_out.append(s_str)
            fact_paths.append((f"containerInformation[{ci}].seals[{si}].sealNumber", s_str))
            if seal.get("sealingParty"):
                fact_paths.append((f"containerInformation[{ci}].seals[{si}].sealingParty", s_str))

        pl = placements.get(eq_id, {})
        cm = per_ctr_measures.get(eq_id) if isinstance(per_ctr_measures, Mapping) else None
        pkg_str = ""
        if isinstance(pl, Mapping) and pl.get("packageQuantity") is not None:
            qty_int = int(pl["packageQuantity"])
            pkg_dict = {
                **alloc_pkg_template,
                "packageQuantity": qty_int,
            }
            if doc_style is not None:
                pk_key = str(
                    alloc_pkg_template.get("typeOfPackages")
                    or alloc_pkg_template.get("packageFamily")
                    or "PACKAGE"
                )
                unit_lbl = doc_style.pkg_unit_surfaces.get(pk_key)
                if unit_lbl is None:
                    sample_surf, _ = _format_pkg_surface(pkg_dict, rng)
                    # Extract the surface unit word(s) after the leading quantity token
                    unit_lbl = re.sub(r"^\s*[\d,]+\s*", "", sample_surf).strip() or "PKGS"
                    doc_style.pkg_unit_surfaces[pk_key] = unit_lbl
                q_fmt = f"{qty_int:,d}" if doc_style.pkg_use_comma else f"{qty_int:d}"
                pkg_str = f"{q_fmt} {unit_lbl}"
            else:
                pkg_str, _ = _format_pkg_surface(pkg_dict, rng)

        # Preserve per-container measures from splitGoodsPlacement or per_ctr_measures!
        # On a single-container bill, always sync the row measure with authoritative goods0 target
        # so downstream target edits can never leave stale `per_ctr_measures` values behind.
        gw_obj = (pl.get("grossWeight") if isinstance(pl, Mapping) else None) or (
            cm.get("grossWeight") if isinstance(cm, Mapping) else None
        )
        vol_obj = (pl.get("volume") if isinstance(pl, Mapping) else None) or (
            cm.get("volume") if isinstance(cm, Mapping) else None
        )
        if len(containers) == 1:
            g0_gw = goods0.get("grossWeight") if isinstance(goods0, Mapping) else None
            g0_vol = goods0.get("volume") if isinstance(goods0, Mapping) else None
            if gw_obj is not None:
                gw_obj = g0_gw if isinstance(g0_gw, Mapping) else None
            if vol_obj is not None:
                vol_obj = g0_vol if isinstance(g0_vol, Mapping) else None
        inline_wt_style = "space" if eff_wt_style == "bare_under_hdr" else eff_wt_style
        inline_vol_style = "space" if eff_vol_style == "bare_under_hdr" else eff_vol_style
        if doc_style is not None:
            gross_str = (
                _format_measure_consistent(gw_obj, doc_style, style=inline_wt_style)
                if gw_obj
                else ""
            )
            vol_str = (
                _format_measure_consistent(vol_obj, doc_style, style=inline_vol_style)
                if vol_obj
                else ""
            )
            gross_bare_str = (
                _format_measure_consistent(gw_obj, doc_style, style="bare_under_hdr")
                if (gw_obj and raw_meas_style == "bare_under_hdr")
                else ""
            )
            vol_bare_str = (
                _format_measure_consistent(vol_obj, doc_style, style="bare_under_hdr")
                if (vol_obj and raw_meas_style == "bare_under_hdr")
                else ""
            )
        else:
            gross_str = _format_measure(gw_obj, rng, style=inline_wt_style) if gw_obj else ""
            vol_str = _format_measure(vol_obj, rng, style=inline_vol_style) if vol_obj else ""
            gross_bare_str = (
                _format_measure(gw_obj, rng, style="bare_under_hdr")
                if (gw_obj and raw_meas_style == "bare_under_hdr")
                else ""
            )
            vol_bare_str = (
                _format_measure(vol_obj, rng, style="bare_under_hdr")
                if (vol_obj and raw_meas_style == "bare_under_hdr")
                else ""
            )
        gross_unit = str(gw_obj.get("unit") or "").lower() if isinstance(gw_obj, Mapping) else ""
        vol_unit = str(vol_obj.get("unit") or "").lower() if isinstance(vol_obj, Mapping) else ""
        if len(containers) == 1:
            if gross_str:
                fact_paths.append(("goodsItemDetails[0].grossWeight", gross_str))
            if vol_str:
                fact_paths.append(("goodsItemDetails[0].volume", vol_str))

        vgm_str = ""
        vgm = ctr.get("verifiedGrossMass")
        if isinstance(vgm, Mapping) and vgm.get("value") is not None:
            vgm_fmt = (
                _format_measure_consistent(vgm, doc_style, style=inline_wt_style)
                if doc_style is not None
                else _format_measure(vgm, rng, style=inline_wt_style)
            )
            vgm_str = f"VGM: {vgm_fmt}"
            fact_paths.append((f"containerInformation[{ci}].verifiedGrossMass", vgm_str))

        temp_str = ""
        t_sp = ctr.get("temperatureSetpoint")
        if isinstance(t_sp, Mapping) and t_sp.get("value") is not None:
            t_unit = "C" if str(t_sp.get("unit") or "celsius").lower().startswith("c") else "F"
            temp_str = f"TEMP: {t_sp['value']} DEG {t_unit}"

        tare_str = f"TARE: {tare_map[eq_id]} KGS" if eq_id in tare_map else ""
        soc_str = "SOC / SHIPPER OWNED" if (soc_tag and ci == 0) else ""

        rows.append(
            _PreparedContainerRow(
                ctr_idx=ci,
                eq_id_raw=eq_id,
                eq_id_surface=eq_surf,
                size_type_str=st_str,
                compact_size_type_str=compact_st,
                seal_lines=tuple(seals_out),
                pkg_str=pkg_str,
                gross_str=gross_str,
                vol_str=vol_str,
                gross_bare_str=gross_bare_str,
                vol_bare_str=vol_bare_str,
                gross_unit=gross_unit,
                vol_unit=vol_unit,
                vgm_str=vgm_str,
                temp_str=temp_str,
                tare_str=tare_str,
                soc_str=soc_str,
                fact_paths=tuple(fact_paths),
            )
        )
    return rows


def _cargo_row_to_item(
    row: _PreparedContainerRow,
    plan: TableColumnPlan | None = None,
    *,
    bare_wt_unit: str = "",
    bare_vol_unit: str = "",
    page_w_pt: float = 595.28,
    rider_desc_subline: str = "",
    compact_single_inline: bool = False,
    multiline_subrow: bool = False,
    eq_seal_adjacent: bool = False,
    eq_seal_same_line: bool = False,
    is_dangerous_goods: bool = False,
    compact_inline_rider: bool = False,
) -> _CargoLineItem:
    """Convert one `_PreparedContainerRow` into plan-aware column-mapped & full-width views.

    Guarantees `row.size_type_str` lands in ONE destination across 3/4/5/6/7-col plans:
      - If the table has a dedicated `equipment_type` column -> `size_type_str` goes ONLY there.
      - Else if it has a split `container_id` column -> goes on line 2 of `container_id`.
      - Else (`marks_and_container` / 3-5 col) -> goes once inside `marks_and_container`.
    Switches narrow container/equipment columns (`< 105pt`) to compact ISO codes (`40HC`, `40OT`,
    `20TK`, `40FR`) so multi-word equipment descriptions never wrap across 2-3 lines and drop OCR!
    Honors authentic `tare_weight` and `hm_flag` columns without fabricating absent tare or DG data.
    """
    col_fns = {c.semantic_function for c in plan.columns} if plan is not None else set()
    has_dedicated_type_col = "equipment_type" in col_fns
    has_tare_col = "tare_weight" in col_fns
    has_hm_col = "hm_flag" in col_fns
    eq_type_col_w_pt = 999.0
    marks_col_w_pt = 999.0
    if plan is not None:
        for c in plan.columns:
            w_pt = (c.x_right - c.x_left) * page_w_pt
            if c.semantic_function == "equipment_type":
                eq_type_col_w_pt = w_pt
            if c.semantic_function in ("marks_and_container", "container_id"):
                marks_col_w_pt = min(marks_col_w_pt, w_pt)

    # Compact ISO code when a container column is too narrow for multi-word descriptions
    eff_marks_st = (
        row.compact_size_type_str
        if (marks_col_w_pt < 105.0 and row.compact_size_type_str)
        else row.size_type_str
    )
    eff_st_str = (
        row.compact_size_type_str
        if (has_dedicated_type_col and eq_type_col_w_pt < 54.0 and row.compact_size_type_str)
        else row.size_type_str
    )

    marks_parts = [row.eq_id_surface]
    if eq_seal_adjacent and not has_dedicated_type_col and row.seal_lines:
        if eq_seal_same_line and len(row.seal_lines[0]) <= 22:
            marks_parts = [f"{row.eq_id_surface} / {row.seal_lines[0]}"]
            marks_parts.extend(row.seal_lines[1:])
        else:
            marks_parts.extend(row.seal_lines)
        if eff_marks_st:
            marks_parts.append(eff_marks_st)
    else:
        if eff_marks_st and not has_dedicated_type_col:
            marks_parts.append(eff_marks_st)
        marks_parts.extend(row.seal_lines)

    # Single-container compact inline mode: keep ID + size + first seal together on one OCR line
    if compact_single_inline and not has_dedicated_type_col and len(marks_parts) >= 2:
        marks_cell_txt = " / ".join(marks_parts[:3])
        if len(marks_parts) > 3:
            marks_cell_txt = marks_cell_txt + "\n" + "\n".join(marks_parts[3:])
    else:
        marks_cell_txt = "\n".join(marks_parts)

    cid_text = (
        f"{row.eq_id_surface}\n{eff_marks_st}"
        if (eff_marks_st and not has_dedicated_type_col)
        else row.eq_id_surface
    )

    col_gross = (
        row.gross_bare_str
        if (bare_wt_unit and row.gross_unit == bare_wt_unit and row.gross_bare_str)
        else row.gross_str
    )
    col_vol = (
        row.vol_bare_str
        if (bare_vol_unit and row.vol_unit == bare_vol_unit and row.vol_bare_str)
        else row.vol_str
    )
    tare_col_val = (
        re.sub(r"^\s*TARE\s*:\s*", "", row.tare_str, flags=re.IGNORECASE).strip()
        if (has_tare_col and row.tare_str)
        else ""
    )

    has_dedicated_pkg_col = "packages" in col_fns
    desc_extras = [
        p
        for p in (
            row.vgm_str,
            row.temp_str,
            "" if tare_col_val else row.tare_str,
            row.soc_str,
        )
        if p
    ]
    desc_col_parts = [
        p
        for p in (
            "" if has_dedicated_pkg_col else row.pkg_str,
            rider_desc_subline,
            "  ".join(desc_extras),
        )
        if p
    ]
    pkg_cell_txt = row.pkg_str if has_dedicated_pkg_col else ""
    if multiline_subrow and pkg_cell_txt and eff_marks_st:
        pkg_cell_txt = f"{eff_marks_st if not has_dedicated_type_col else '-'}\n{pkg_cell_txt}"
    wt_cbm = "\n".join(p for p in (col_gross, col_vol) if p)

    col_values: dict[str, str] = (
        {}
        if compact_inline_rider
        else {
            "container_id": cid_text,
            "seal_number": "\n".join(row.seal_lines),
            "equipment_type": eff_st_str if has_dedicated_type_col else "",
            "marks_and_container": marks_cell_txt,
            "packages": pkg_cell_txt,
            "hm_flag": ("DG" if (has_hm_col and is_dangerous_goods) else ""),
            "description": "\n".join(desc_col_parts),
            "gross_weight": col_gross,
            "tare_weight": tare_col_val,
            "measurement": col_vol,
            "weight_and_measurement": wt_cbm,
            "marks_packages_description": "  ".join(
                p
                for p in (
                    row.eq_id_surface,
                    eff_marks_st,
                    *row.seal_lines,
                    row.pkg_str,
                    *desc_extras,
                )
                if p
            ),
        }
    )

    # Clean structured single/two-line full-width container row when narrow columns cannot fit
    # (ALWAYS carries inline units so fallback never produces unitless numbers!).
    line1_parts = [
        p
        for p in (
            row.eq_id_surface,
            row.size_type_str,
            " / ".join(row.seal_lines) if row.seal_lines else "",
            row.pkg_str,
            row.gross_str,
            row.vol_str,
        )
        if p
    ]
    full_lines = ["  ".join(line1_parts)]
    if rider_desc_subline:
        full_lines.append(rider_desc_subline)
    if desc_extras:
        full_lines.append("  ".join(desc_extras))

    return _CargoLineItem(
        kind="container_row",
        col_values=col_values,
        full_lines=tuple(full_lines),
        fact_paths=row.fact_paths,
        atomic_cols=frozenset(
            {
                "container_id",
                "seal_number",
                "equipment_type",
                "marks_and_container",
                "gross_weight",
                "measurement",
                "weight_and_measurement",
            }
        ),
        prepared_container=row,
    )


def _select_caption(
    role: str,
    rng: random.Random,
    *,
    role_seen_count: int = 0,
    use_numbered: bool = False,
    doc_casing: str = "upper",
    used_captions: set[str] | None = None,
    stationery: CarrierStationeryProfile | None = None,
    region_id: str | None = None,
    compact: bool = False,
) -> str | None:
    if stationery is not None:
        # A repeated reference is still this issuer's field. A generic synonym
        # can turn a sea waybill number into a bill number on the same form.
        st_cap = stationery.caption_for_role(role, region_id=region_id, compact=compact)
        if st_cap is not None:
            if role_seen_count or not use_numbered:
                st_cap = re.sub(r"^\(?\d{1,2}[.)]\s+", "", st_cap)
            if used_captions is not None:
                used_captions.add(st_cap.upper())
            styled_st = (
                st_cap
                if stationery.preserve_exact_casing
                else _apply_doc_casing(st_cap, doc_casing)
            )
            if (
                use_numbered
                and not role_seen_count
                and not stationery.preserve_exact_casing
                and role in _NUMBERED_BOX_PREFIXES
                and not re.match(r"^\(?\d{1,2}[.)]\s+", styled_st)
            ):
                return f"{_NUMBERED_BOX_PREFIXES[role]}{styled_st}"
            return styled_st
    variants = _CAPTION_VARIANTS.get(role)
    if variants:
        start_idx = (role_seen_count + rng.randrange(len(variants))) % len(variants)
        base = variants[start_idx]
        if used_captions is not None:
            for off in range(len(variants)):
                cand = variants[(start_idx + off) % len(variants)]
                if cand.upper() not in used_captions:
                    base = cand
                    break
    else:
        base = _ROLE_CAPTIONS.get(role)
    if base is None:
        return None
    if used_captions is not None:
        used_captions.add(base.upper())
    styled = _apply_doc_casing(base, doc_casing)
    if use_numbered and role_seen_count == 0 and role in _NUMBERED_BOX_PREFIXES:
        return f"{_NUMBERED_BOX_PREFIXES[role]}{styled}"
    return styled


def _build_r35_freight_rows(
    target: Mapping[str, Any],
    rng: random.Random,
    *,
    reserve_only: bool = False,
) -> list[FreightRow]:
    """Only assert a specific basis when every equipment record supports it."""
    labels = [
        _COMPACT_SIZE_TYPE_MAP.get(
            (ctr.get("sizeCategory"), ctr.get("typeCategory")), "PER CNTR"
        )
        for ctr in target.get("containerInformation") or ()
    ]
    return freight_rows(target, rng, labels, reserve_only=reserve_only)


def _render_box_text_lines(
    text: str,
    box: BoxTuple,
    page_w_pt: float,
    page_h_pt: float,
    font_family: Any,
    *,
    bold_first_line_font: Any | None = None,
    nom_fs: float = 7.6,
    min_fs: float = 4.8,
    min_tz_pct: float = 75.0,
    line_pitch_mult: float = 1.23,
    align: TextAlign = "left",
    color_rgb: tuple[float, float, float] = (0.04, 0.04, 0.04),
    atomic_tokens: bool = False,
    region_id: str = "",
) -> tuple[bool, list[VectorTextLine], float]:
    """Fit and emit `VectorTextLine`s strictly inside `box`; returns `(fit_ok, lines, y_end)`."""
    x1, y1, x2, y2 = box
    uw = max(0.0, (x2 - x1) * page_w_pt)
    uh = max(0.0, (y2 - y1) * page_h_pt)
    fit = fit_text_into_box(
        text,
        uw,
        uh,
        font_family=font_family,
        font_size_pt=nom_fs,
        min_font_size_pt=min_fs,
        min_tz_pct=min_tz_pct,
        atomic_tokens=atomic_tokens,
    )
    if not fit.fit_ok or not fit.lines:
        return False, [], y1

    r_pitch = (fit.used_font_size_pt * line_pitch_mult) / page_h_pt
    r_glyph = (fit.used_font_size_pt * 0.94) / page_h_pt
    # Clamp pitch if multi-line text would slightly exceed box bottom due to custom pitch_mult
    n_ln = len(fit.lines)
    if n_ln > 1 and (y1 + (n_ln - 1) * r_pitch + r_glyph) > y2:
        r_pitch = max((fit.used_font_size_pt * 1.08) / page_h_pt, (y2 - y1 - r_glyph) / (n_ln - 1))
    y_cur = y1
    out: list[VectorTextLine] = []
    for li, ln in enumerate(fit.lines):
        ly2 = min(y2, y_cur + r_glyph)
        ff = bold_first_line_font if (bold_first_line_font is not None and li == 0) else font_family
        # Re-check Tz when bold first line is slightly wider than regular font
        tz = fit.recommended_tz_pct
        if ff != font_family:
            bw = estimate_text_width_pt(ln, ff, fit.used_font_size_pt)
            if bw * (tz / 100.0) > uw:
                tz = fit_horizontal_scale_tz(uw, bw)
                if tz < 70.0:
                    ff = font_family
                    tz = fit.recommended_tz_pct
        out.append(
            VectorTextLine(
                text=ln,
                x1=x1,
                y1=y_cur,
                x2=x2,
                y2=ly2,
                font_family=ff,
                font_size_pt=fit.used_font_size_pt,
                align=align,
                color_rgb=color_rgb,
                match_box_width_tz=False,
                explicit_tz_pct=tz,
                region_id=region_id,
            )
        )
        y_cur += r_pitch
    return True, out, y_cur


def _page_notices(
    profile: CarrierStationeryProfile, rng: random.Random, *, cover: bool
) -> list[tuple[str, ...]]:
    """One inventory per face. A compact notice replaces its long version."""
    clauses = profile.cover_legal_clauses
    micro = profile.micro_legal_notices
    pending = []
    used: set[str] = set()
    # The stationery writer assigns priority to receipt and execution on a cover.
    # A continuation is a separate form with supporting notices, not a second issue.
    first = 0 if cover else 2
    for i, clause in enumerate(clauses[first:2], first):
        variants = (clause, *micro[i : i + 1])
        pending.append(variants)
        used.update(map(_norm_alnum, variants))
    extras = [*clauses[2:], *profile.extra_cover_clauses, *micro[2:]]
    rng.shuffle(extras)
    for extra in extras:
        key = _norm_alnum(extra)
        if key and key not in used:
            pending.append((extra,))
            used.add(key)
    return pending


def _fill_notice_box(
    pending: list[tuple[str, ...]],
    region: RenderRegionSpec,
    page_width_pt: float,
    page_h_pt: float,
    font: Any,
    size: float,
    *,
    dense: bool,
    columns: int,
) -> list[VectorTextLine]:
    """Place only measured, complete paragraphs and consume each once on this page."""
    x1, y1, x2, y2 = region.box
    gutter = 9.0 / page_width_pt
    width = (x2 - x1 - (columns - 1) * gutter) / columns
    pad_x, pad_y = 2.8 / page_width_pt, 1.6 / page_h_pt
    bottom = y2 - pad_y
    out: list[VectorTextLine] = []
    min_size = max(5.8, size - 0.4)
    for col in range(columns):
        left = x1 + col * (width + gutter)
        top = y1 + pad_y
        for group in tuple(pending):
            if (bottom - top) * page_h_pt < min_size or width <= 2 * pad_x:
                break
            for text in group:
                fits, lines, _ = _render_box_text_lines(
                    text,
                    (left + pad_x, top, left + width - pad_x, bottom),
                    page_width_pt,
                    page_h_pt,
                    font,
                    nom_fs=size,
                    min_fs=min_size,
                    min_tz_pct=78,
                    line_pitch_mult=1.20,
                    color_rgb=(0.22, 0.22, 0.22),
                    region_id=region.region_id,
                )
                if fits:
                    out.extend(lines)
                    pending.remove(group)
                    top = lines[-1].y2 + (0.25 if dense else 0.65) * size / page_h_pt
                    break
    return out


def _reserve_cargo_legend(
    region: RenderRegionSpec,
    options: Sequence[str],
    page_width_pt: float,
    page_h_pt: float,
    font: Any,
) -> tuple[RenderRegionSpec, list[VectorTextLine]]:
    """Commit a complete static strip before any rows are packed.

    Keep the cover's physical minimum usable. The strip takes at most three lines
    (about 19pt, the observed median cumulative particulars height) plus rule clearance.
    There is no information about entered rows or pagination in this decision.
    """
    x1, y1, x2, y2 = region.box
    pad_x = 3.0 / page_width_pt
    pad_y = 2.0 / page_h_pt
    top = max(
        y1 + DEFAULT_ROLE_MIN_HEIGHTS_COVER["cargo_canvas"] + pad_y,
        y2 - pad_y - 3 * 5.6 * 1.16 / page_h_pt,
    )
    box = (x1 + pad_x, top, x2 - pad_x, y2 - pad_y)
    if box[0] >= box[2] or box[1] >= box[3]:
        return region, []
    for text in dict.fromkeys(options):
        if not text:
            continue
        ok, lines, _ = _render_box_text_lines(
            text,
            box,
            page_width_pt,
            page_h_pt,
            font,
            nom_fs=5.6,
            min_fs=5.2,
            line_pitch_mult=1.16,
            color_rgb=(0.24, 0.24, 0.24),
            region_id=region.region_id,
        )
        if ok and lines and len(lines) <= 3:
            shift = box[3] - lines[-1].y2
            lines = [replace(ln, y1=ln.y1 + shift, y2=ln.y2 + shift) for ln in lines]
            return replace(region, box=(x1, y1, x2, lines[0].y1 - pad_y)), lines
    return region, []


def _pack_cargo_items_into_canvas(
    items: Sequence[_CargoLineItem],
    reg: RenderRegionSpec,
    plan: TableColumnPlan,
    carrier: CarrierIdentity,
    page_w_pt: float,
    page_h_pt: float,
    page_index: int,
    *,
    border_weight: BorderWeight,
    stroke_rgb: tuple[float, float, float],
    entry_rgb: tuple[float, float, float],
    fs_nom: float = 7.4,
    line_pitch_mult: float = 1.24,
    row_gap_pt: float = 3.6,
    rng: random.Random | None = None,
    jitter_y_max_pt: float = 2.0,
    bare_wt_unit: str = "",
    bare_vol_unit: str = "",
    has_more_pages_hint: bool = False,
    rider_desc_subline: str = "",
    rider_bottom_remarks: Sequence[str] = (),
    rider_footer_line: str = "",
    compact_single_inline: bool = False,
    multiline_subrow: bool = False,
    eq_seal_adjacent: bool = False,
    eq_seal_same_line: bool = False,
    is_dangerous_goods: bool = False,
    compact_inline_rider: bool = False,
) -> tuple[
    list[VectorTextLine],
    list[VectorRule],
    list[FactMention],
    list[_CargoLineItem],
]:
    """Pack queued `_CargoLineItem`s vertically into `reg.box`, returning overflow items."""
    x1, y1, x2, y2 = reg.box
    pad_x = CARGO_SIDE_PADDING_PT / page_w_pt
    pad_y = 1.8 / page_h_pt
    reserve_cont_h = (9.5 / page_h_pt) if has_more_pages_hint else 0.0
    reserve_ftr_h = (15.0 / page_h_pt) if (rider_footer_line and not has_more_pages_hint) else 0.0
    y_limit = y2 - pad_y - max(reserve_cont_h, reserve_ftr_h)
    y_cur = y1 + pad_y + 0.002

    lines_out: list[VectorTextLine] = []
    rules_out: list[VectorRule] = []
    mentions_out: list[FactMention] = []
    remaining: list[_CargoLineItem] = []

    col_div_y_end = y1
    used_full_width = False
    col_spans: list[tuple[float, float]] = []
    saw_any_full_width_before_col = False

    for idx, raw_item in enumerate(items):
        # Remap container & narrative rows cleanly to THIS page's column plan & header units!
        if raw_item.kind == "container_row" and raw_item.prepared_container is not None:
            item = _cargo_row_to_item(
                raw_item.prepared_container,
                plan,
                bare_wt_unit=bare_wt_unit,
                bare_vol_unit=bare_vol_unit,
                page_w_pt=page_w_pt,
                rider_desc_subline=rider_desc_subline,
                compact_single_inline=compact_single_inline,
                multiline_subrow=multiline_subrow,
                eq_seal_adjacent=eq_seal_adjacent,
                eq_seal_same_line=eq_seal_same_line,
                is_dangerous_goods=is_dangerous_goods,
                compact_inline_rider=compact_inline_rider,
            )
        elif raw_item.kind == "narrative_row" and (bare_wt_unit or bare_vol_unit):
            nc = dict(raw_item.col_values)
            eff_gw = (
                raw_item.bare_wt_str
                if (bare_wt_unit and raw_item.wt_unit == bare_wt_unit and raw_item.bare_wt_str)
                else nc.get("gross_weight", "")
            )
            eff_vol = (
                raw_item.bare_vol_str
                if (bare_vol_unit and raw_item.vol_unit == bare_vol_unit and raw_item.bare_vol_str)
                else nc.get("measurement", "")
            )
            nc["gross_weight"] = eff_gw
            nc["measurement"] = eff_vol
            nc["weight_and_measurement"] = "\n".join(p for p in (eff_gw, eff_vol) if p)
            item = _CargoLineItem(
                kind=raw_item.kind,
                col_values=nc,
                full_lines=raw_item.full_lines,
                fact_paths=raw_item.fact_paths,
                atomic_cols=raw_item.atomic_cols,
                prefer_rider=raw_item.prefer_rider,
                is_overflow=raw_item.is_overflow,
                is_totals_row=raw_item.is_totals_row,
                bare_wt_str=raw_item.bare_wt_str,
                bare_vol_str=raw_item.bare_vol_str,
                wt_unit=raw_item.wt_unit,
                vol_unit=raw_item.vol_unit,
            )
        else:
            item = raw_item
        if y_cur + (6.2 / page_h_pt) >= y_limit:
            remaining.extend(items[idx:])
            break

        placed_ok = False
        row_lines: list[VectorTextLine] = []
        row_y_end = y_cur

        # Mode 1: Column-aligned table rendering (narrative & container rows when columns fit;
        # an earlier `note_block` MUST NEVER disable column alignment for container rows!)
        if item.kind in ("narrative_row", "container_row") and len(plan.columns) >= 2:
            # Check that every non-empty column value in this item has a matching column AND fits!
            matched_cols: list[tuple[Any, str]] = []
            handled_fns: set[str] = set()
            for col in plan.columns:
                val = item.col_values.get(col.semantic_function, "")
                if val:
                    matched_cols.append((col, val))
                    handled_fns.add(col.semantic_function)

            # Verify no critical column text was silently dropped due to missing semantic_function
            required_present = True
            if item.kind == "container_row":
                has_eq = any(
                    col.semantic_function
                    in ("container_id", "marks_and_container", "marks_packages_description")
                    for col, _ in matched_cols
                )
                has_eq_type = (not item.col_values.get("equipment_type")) or any(
                    col.semantic_function == "equipment_type" for col, _ in matched_cols
                )
                has_seal = (not item.col_values.get("seal_number")) or any(
                    col.semantic_function
                    in ("seal_number", "marks_and_container", "marks_packages_description")
                    for col, _ in matched_cols
                )
                has_pkg = (not item.col_values.get("packages")) or any(
                    col.semantic_function in ("packages", "marks_packages_description")
                    for col, _ in matched_cols
                )
                has_desc = (not item.col_values.get("description")) or any(
                    col.semantic_function in ("description", "marks_packages_description")
                    for col, _ in matched_cols
                )
                has_wt = (not item.col_values.get("gross_weight")) or any(
                    col.semantic_function in ("gross_weight", "weight_and_measurement")
                    for col, _ in matched_cols
                )
                has_vol = (not item.col_values.get("measurement")) or any(
                    col.semantic_function in ("measurement", "weight_and_measurement")
                    for col, _ in matched_cols
                )
                required_present = (
                    has_eq
                    and has_eq_type
                    and has_seal
                    and has_pkg
                    and has_desc
                    and has_wt
                    and has_vol
                )
            elif item.kind == "narrative_row":
                has_desc = (not item.col_values.get("description")) or any(
                    col.semantic_function in ("description", "marks_packages_description")
                    for col, _ in matched_cols
                )
                has_pkg = (not item.col_values.get("packages")) or any(
                    col.semantic_function in ("packages", "marks_packages_description")
                    for col, _ in matched_cols
                )
                has_marks = (not item.col_values.get("marks_and_container")) or any(
                    col.semantic_function
                    in ("marks_and_container", "container_id", "marks_packages_description")
                    for col, _ in matched_cols
                )
                has_wt = (not item.col_values.get("gross_weight")) or any(
                    col.semantic_function in ("gross_weight", "weight_and_measurement")
                    for col, _ in matched_cols
                )
                has_vol = (not item.col_values.get("measurement")) or any(
                    col.semantic_function in ("measurement", "weight_and_measurement")
                    for col, _ in matched_cols
                )
                required_present = has_desc and has_pkg and has_marks and has_wt and has_vol

            if required_present and matched_cols:
                all_col_ok = True
                vertical_shortfall = False
                cand_lines: list[VectorTextLine] = []
                cand_y_end = y_cur
                for col, val in matched_cols:
                    # The learned inset can be zero. Preserve larger indents while
                    # giving the first column the same minimum clearance as its peers.
                    cx1 = col.x_left + (
                        max(pad_x, plan.first_col_inset_norm) if col.col_id == 0 else pad_x
                    )
                    cx2 = col.x_right - pad_x
                    # An HM mark is an atomic one- or two-letter symbol. Test
                    # its actual width instead of the narrative text minimum.
                    is_flag = col.semantic_function == "hm_flag"
                    if not is_flag and cx2 - cx1 < 12.0 / page_w_pt:
                        all_col_ok = False
                        break
                    # Small independent per-column vertical offset mimics real ERP/typewriter prints
                    col_dy = (
                        rng.uniform(0.0, min(jitter_y_max_pt, 3.8)) / page_h_pt
                        if (rng is not None and jitter_y_max_pt > 0.0 and y_limit - y_cur > 0.03)
                        else 0.0
                    )
                    is_col_atomic = col.semantic_function in item.atomic_cols
                    col_min_fs = (
                        4.6
                        if col.semantic_function
                        in (
                            "gross_weight",
                            "measurement",
                            "weight_and_measurement",
                            "seal_number",
                            "packages",
                        )
                        else 5.0
                    )
                    col_min_tz = (
                        68.0
                        if col.semantic_function
                        in (
                            "gross_weight",
                            "measurement",
                            "weight_and_measurement",
                            "seal_number",
                            "packages",
                        )
                        else 72.0
                    )
                    ok_c, clines, cy_end = _render_box_text_lines(
                        val,
                        (cx1, y_cur + col_dy, cx2, y_limit),
                        page_w_pt,
                        page_h_pt,
                        carrier.entry_font,
                        nom_fs=fs_nom,
                        min_fs=CARGO_FLAG_MIN_FONT_PT if is_flag else col_min_fs,
                        min_tz_pct=CARGO_FLAG_MIN_TZ if is_flag else col_min_tz,
                        line_pitch_mult=line_pitch_mult,
                        align=col.align,
                        color_rgb=entry_rgb,
                        atomic_tokens=is_flag or is_col_atomic,
                        region_id=reg.region_id,
                    )
                    # Keep owned seal phrases (`CARRIER SEAL:XXXX`) intact on 1 line per seal so
                    # the sealingParty token never detaches onto a separate OCR line!
                    if (
                        ok_c
                        and col.semantic_function == "seal_number"
                        and len(clines) > len(val.split("\n"))
                        and any(
                            kw in val.upper()
                            for kw in ("CARRIER", "SHIPPER", "CUSTOMS", "LINE", "VET")
                        )
                    ):
                        ok_c = False
                    # For narrow weight/measurement/packages columns, split cleanly into
                    # 2 atomic lines (`161,657.000\nKGS` or `611\nCARTONS`) instead of collapsing!
                    if (
                        not ok_c
                        and col.semantic_function
                        in ("gross_weight", "measurement", "weight_and_measurement", "packages")
                        and " " in val
                    ):
                        val_2ln = "\n".join(
                            seg.replace(" ", "\n", 1) if " " in seg else seg
                            for seg in val.split("\n")
                        )
                        ok_c, clines, cy_end = _render_box_text_lines(
                            val_2ln,
                            (cx1, y_cur + col_dy, cx2, y_limit),
                            page_w_pt,
                            page_h_pt,
                            carrier.entry_font,
                            nom_fs=fs_nom,
                            min_fs=4.8,
                            min_tz_pct=70.0,
                            line_pitch_mult=line_pitch_mult,
                            align=col.align,
                            color_rgb=entry_rgb,
                            atomic_tokens=True,
                            region_id=reg.region_id,
                        )
                    if not ok_c:
                        ok_tall, _, _ = _render_box_text_lines(
                            val,
                            (cx1, 0.0, cx2, 0.80),
                            page_w_pt,
                            page_h_pt,
                            carrier.entry_font,
                            nom_fs=fs_nom,
                            min_fs=5.0,
                            min_tz_pct=74.0,
                            line_pitch_mult=line_pitch_mult,
                            align=col.align,
                            color_rgb=entry_rgb,
                            atomic_tokens=(col.semantic_function in item.atomic_cols),
                            region_id=reg.region_id,
                        )
                        if ok_tall:
                            vertical_shortfall = True
                        all_col_ok = False
                        break
                    cand_lines.extend(clines)
                    cand_y_end = max(cand_y_end, cy_end)
                if all_col_ok:
                    placed_ok = True
                    row_lines = cand_lines
                    row_y_end = cand_y_end
                    span_top = (
                        y1 if (not col_spans and not saw_any_full_width_before_col) else y_cur
                    )
                    if col_spans and not used_full_width:
                        col_spans[-1] = (col_spans[-1][0], max(col_spans[-1][1], row_y_end))
                    else:
                        col_spans.append((span_top, row_y_end))
                    col_div_y_end = max(col_div_y_end, row_y_end)
                    used_full_width = False
                elif vertical_shortfall and item.kind == "container_row":
                    remaining.extend(items[idx:])
                    break

        # Mode 2: Full-width structured lines inside cargo canvas (zero divider collision!)
        if not placed_ok and item.full_lines:
            full_text = "\n".join(item.full_lines)
            ok_f, flines, fy_end = _render_box_text_lines(
                full_text,
                (x1 + pad_x, y_cur, x2 - pad_x, y_limit),
                page_w_pt,
                page_h_pt,
                carrier.entry_font,
                nom_fs=fs_nom,
                min_fs=5.0,
                min_tz_pct=74.0,
                line_pitch_mult=line_pitch_mult,
                align="left",
                color_rgb=entry_rgb,
                atomic_tokens=(item.kind == "container_row"),
                region_id=reg.region_id,
            )
            if ok_f:
                placed_ok = True
                used_full_width = True
                if not col_spans:
                    saw_any_full_width_before_col = True
                row_lines = flines
                row_y_end = fy_end

        if not placed_ok:
            remaining.extend(items[idx:])
            break

        lines_out.extend(row_lines)
        for fp, surf in item.fact_paths:
            mentions_out.append(
                FactMention(
                    fact_path=fp,
                    surface_text=surf,
                    page_index=page_index,
                    region_id=reg.region_id,
                    role=reg.role,
                    overflowed=(page_index > 0 or item.is_overflow),
                )
            )
        y_cur = row_y_end + (row_gap_pt / page_h_pt)

    # Emit vertical body dividers strictly down to where column-aligned content ended
    # (stopping cleanly above any full-width rows, rider remarks, or continuation footer!)
    # On continuation riders whose packed rows finish with room remaining, emit authentic neutral
    # maritime continuation remarks & a lower-band endorsement block (naturally populating both the
    # 40-80% mid band AND the lower quarter y=0.76..0.92 matching Real-149's 12.5% bottom share!).
    will_draw_rider_remarks = bool(
        not remaining and rider_bottom_remarks and y_cur < min(0.74, y2 - 0.10)
    )
    will_draw_rider_footer = bool(
        not remaining and rider_footer_line and (y_cur + (14.0 / page_h_pt)) <= (y2 - pad_y)
    )
    # Reserve continuation-banner y-band BEFORE emitting vertical dividers so zero vertical rule
    # EVER cuts through `"-- CONTINUED ON ATTACHED SHEET --"` (fixes 11/33 admitted covers!).
    will_draw_cont_banner = bool(remaining and y_cur + (5.5 / page_h_pt) <= y2 - pad_y)
    cont_banner_y1 = max(y_cur, y2 - pad_y - 8.5 / page_h_pt) if will_draw_cont_banner else y2
    divider_y_ceiling = (
        min(y2, cont_banner_y1 - (1.8 / page_h_pt)) if will_draw_cont_banner else y2
    )
    if border_weight != "none" and col_spans:
        for sp_idx, (sp_y1, sp_y2) in enumerate(col_spans):
            is_only_full_col = (
                len(col_spans) == 1
                and sp_idx == 0
                and not saw_any_full_width_before_col
                and not used_full_width
                and not will_draw_rider_remarks
                and not will_draw_rider_footer
                and not will_draw_cont_banner
            )
            # A full-width row can start just 1.5 pt after the column block.
            # Keep its first glyphs clear of the divider without moving the row.
            extension_pt = 1.5
            if sp_idx + 1 < len(col_spans) or used_full_width:
                extension_pt = min(extension_pt, row_gap_pt - OPTICAL_CLEARANCE_PT)
            seg_bottom = min(
                divider_y_ceiling,
                y2 if is_only_full_col else min(y2, sp_y2 + extension_pt / page_h_pt),
            )
            if seg_bottom > sp_y1 + 4.0 / page_h_pt:
                for col in plan.columns[1:]:
                    if col.body_divider_left:
                        rules_out.append(
                            VectorRule(
                                x1=col.x_left,
                                y1=sp_y1,
                                x2=col.x_left,
                                y2=seg_bottom,
                                weight=border_weight,
                                color_rgb=stroke_rgb,
                            )
                        )

    # On continuation riders whose packed rows end in the upper half, emit authentic neutral
    # maritime continuation remarks & sign-off block spanning the 40-80% body band!
    if will_draw_rider_remarks:
        sep_y = max(y_cur + (8.0 / page_h_pt), col_div_y_end + (8.0 / page_h_pt))
        rem_y_end = (
            y2 - pad_y - ((18.0 / page_h_pt) if will_draw_rider_footer else (4.0 / page_h_pt))
        )
        if sep_y + (30.0 / page_h_pt) < rem_y_end:
            rules_out.append(
                VectorRule(
                    x1=x1 + pad_x,
                    y1=sep_y,
                    x2=x2 - pad_x,
                    y2=sep_y,
                    weight="hairline",
                    color_rgb=stroke_rgb,
                )
            )
            rem_y_start = sep_y + (9.0 / page_h_pt)
            canvas_w = (x2 - x1) - 2.0 * pad_x
            # When remarks start high (< 0.32), use generous single-column layout so the rider
            # naturally populates past y=0.45..0.68 like real B/L riders!
            use_two_col = (
                canvas_w >= 0.55 and len(rider_bottom_remarks) >= 4 and rem_y_start >= 0.32
            )
            rem_fs = max(7.0, min(8.2, fs_nom - 0.6))
            if use_two_col:
                gap_n = 10.0 / page_w_pt
                cw_n = 0.5 * (canvas_w - gap_n)
                mid_i = max(1, len(rider_bottom_remarks) // 2)
                cols_txt = (
                    "\n\n".join(rider_bottom_remarks[:mid_i]),
                    "\n\n".join(rider_bottom_remarks[mid_i:]),
                )
                for ci_r, c_txt in enumerate(cols_txt):
                    rx1 = x1 + pad_x + ci_r * (cw_n + gap_n)
                    rx2 = rx1 + cw_n
                    ok_rm, rm_ls, rm_ye = _render_box_text_lines(
                        c_txt,
                        (rx1, rem_y_start, rx2, rem_y_end),
                        page_w_pt,
                        page_h_pt,
                        carrier.caption_font,
                        nom_fs=rem_fs,
                        min_fs=5.8,
                        line_pitch_mult=1.36,
                        color_rgb=(0.18, 0.18, 0.18),
                        region_id=reg.region_id,
                    )
                    if ok_rm:
                        lines_out.extend(rm_ls)
                        y_cur = max(y_cur, rm_ye)
            else:
                ok_rm, rm_ls, rm_ye = _render_box_text_lines(
                    "\n\n".join(rider_bottom_remarks),
                    (x1 + pad_x, rem_y_start, x2 - pad_x, rem_y_end),
                    page_w_pt,
                    page_h_pt,
                    carrier.caption_font,
                    nom_fs=rem_fs,
                    min_fs=5.8,
                    line_pitch_mult=1.40,
                    color_rgb=(0.18, 0.18, 0.18),
                    region_id=reg.region_id,
                )
                if ok_rm:
                    lines_out.extend(rm_ls)
                    y_cur = max(y_cur, rm_ye)

            # Place a varied Carrier Verification / Sign-Off block in the lower quarter of the
            # rider canvas (y=0.755..0.88 when space allows) matching real attached sheet footers!
            if y_cur < 0.74 and rem_y_end >= 0.76:
                sign_y = max(y_cur + (14.0 / page_h_pt), min(rem_y_end - 0.10, 0.755))
                sign_block = (
                    rng.choice(_RIDER_SIGN_OFF_BLOCKS)
                    if rng is not None
                    else _RIDER_SIGN_OFF_BLOCKS[0]
                )
                ok_sg, sg_ls, sg_ye = _render_box_text_lines(
                    sign_block,
                    (x1 + pad_x, sign_y, x2 - pad_x, rem_y_end),
                    page_w_pt,
                    page_h_pt,
                    carrier.caption_font,
                    nom_fs=max(6.8, rem_fs - 0.3),
                    min_fs=5.6,
                    line_pitch_mult=1.42,
                    color_rgb=(0.18, 0.18, 0.18),
                    region_id=reg.region_id,
                )
                if ok_sg:
                    lines_out.extend(sg_ls)
                    y_cur = max(y_cur, sg_ye)

    if will_draw_rider_footer:
        ftr_y = max(y_cur + (5.0 / page_h_pt), y2 - pad_y - (13.0 / page_h_pt))
        if ftr_y + (7.5 / page_h_pt) <= y2 - pad_y:
            rules_out.append(
                VectorRule(
                    x1=x1 + pad_x,
                    y1=ftr_y - (2.0 / page_h_pt),
                    x2=x2 - pad_x,
                    y2=ftr_y - (2.0 / page_h_pt),
                    weight="hairline",
                    color_rgb=stroke_rgb,
                )
            )
            ok_ft, ft_ls, _ = _render_box_text_lines(
                rider_footer_line,
                (x1 + pad_x, ftr_y, x2 - pad_x, y2 - pad_y),
                page_w_pt,
                page_h_pt,
                carrier.caption_bold_font,
                nom_fs=6.8,
                min_fs=5.4,
                align="left",
                color_rgb=(0.16, 0.16, 0.16),
                region_id=reg.region_id,
            )
            if ok_ft:
                lines_out.extend(ft_ls)

    if will_draw_cont_banner:
        ok_cont, cont_lines, _ = _render_box_text_lines(
            "-- CONTINUED ON ATTACHED SHEET --",
            (x1 + pad_x, cont_banner_y1, x2 - pad_x, y2 - pad_y),
            page_w_pt,
            page_h_pt,
            carrier.caption_bold_font,
            nom_fs=6.4,
            min_fs=5.0,
            align="right",
            color_rgb=(0.22, 0.22, 0.22),
            region_id=reg.region_id,
        )
        if ok_cont:
            lines_out.extend(cont_lines)

    return lines_out, rules_out, mentions_out, remaining


_REFERENCE_CAPTION = re.compile(r"\bREF(?:ERENCE)?S?\b", re.I)
_CONTRACT_CAPTION = re.compile(r"\b(?:CONTRACT|TARIFF|RATE AGREEMENT)\b", re.I)


def _accepts_reference_entry(
    stationery: CarrierStationeryProfile, region: RenderRegionSpec
) -> bool:
    """Both the full and fitted heading for this occurrence must invite the entry."""
    pattern = _CONTRACT_CAPTION if region.role == "service_contract" else _REFERENCE_CAPTION
    for compact in (False, True):
        caption = stationery.caption_for_role(
            region.role, region_id=region.region_id, compact=compact
        )
        if not caption or not pattern.search(caption) or re.search(r"\bORIGIN\b", caption, re.I):
            return False
    return True


def clerk_fill_r35_packet(
    packet: MultiPagePacketBlueprint,
    target: Mapping[str, Any],
    render_options: Mapping[str, Any],
    render_meta: Mapping[str, Any],
    *,
    document_id: str,
    seed: int,
    extra_rider_factory: ExtraRiderFactory | None = None,
    page_width_pt: float = 595.28,
    max_extra_riders: int = 4,
    validate: bool = True,
    use_single_owner_strokes: bool = True,
    stationery_profile: CarrierStationeryProfile | None = None,
    measured_print: bool = False,
) -> ClerkedPacketBundle:
    """Fill a multi-page Flow V8 packet with an R35 scenario using overflow-aware Clerking."""
    # Isolated per-component RNG substreams (eliminates `case219` layout->cargo phase shifts!)
    rng = derive_sub_rng(seed, "clerk_core")
    rng_typo = derive_sub_rng(seed, "clerk_typo")
    rng_style = derive_sub_rng(seed, "clerk_doc_style")
    rng_refs = derive_sub_rng(seed, "clerk_refs")
    rng_route = derive_sub_rng(seed, "clerk_route")
    rng_pagination = derive_sub_rng(seed, "clerk_pagination")

    # Optional disclosures need a planned continuation. An emergency rider factory
    # may absorb real overflow after packing, but cannot influence the initial plan.
    has_planned_riders = bool(packet.riders)

    # Normalize non-WinAnsi Latin characters in sync between target and PDF (zero `?` corruption!)
    target = normalize_target_winansi(dict(target))
    carrier = packet.carrier
    scan_profile_meta = str(render_meta.get("scan_profile") or "digital")
    is_sea_waybill = str(target.get("documentType") or "") == "SEA_WAYBILL"
    if measured_print and stationery_profile is None:
        raise ValueError("Measured print requires an explicit stationery profile")
    stationery = stationery_profile or sample_default_stationery_profile(
        seed,
        carrier=carrier,
        form_style=packet.form_style,
        is_sea_waybill=is_sea_waybill,
    )
    stationery = stationery_for_document(stationery, target)
    paper = (
        cover_print_for_edition(stationery.profile_id, stationery.caption_casing)
        if measured_print
        else None
    )
    print_decisions: dict[str, dict[str, Any]] = {}
    typo_base = _sample_clerk_typo_profile(
        rng_typo, carrier.entry_font, scan_profile=scan_profile_meta
    )
    typo = replace(
        typo_base,
        use_numbered_captions=stationery.use_numbered_boxes,
        doc_caption_casing=stationery.caption_casing,
    )
    target_copy: dict[str, Any] = dict(target)
    disjoint_out: dict[str, list[str]] = {}
    mentions: list[FactMention] = []

    date_fmt = str(render_options.get("date_format") or "dd_mmm_yyyy")
    hs_style = str(render_options.get("hs_surface_style") or "plain")
    meas_style = str(render_options.get("measure_surface_style") or "space")
    inline_meas_style = "space" if meas_style == "bare_under_hdr" else meas_style
    doc_style = _sample_doc_formatting_style(rng_style, meas_style)
    neg = str(target.get("negotiability") or "non_negotiable")
    is_negotiable = neg == "negotiable"
    bare_to_order = bool(render_options.get("bare_to_order_consignee"))
    inline_to_order = bool(render_options.get("inline_to_order"))

    transport = target.get("transport") or {}
    route = target.get("route") or {}
    parties = target.get("parties") or {}
    goods_list = list(target.get("goodsItemDetails") or [])
    goods0 = goods_list[0] if goods_list else {}
    freight = target.get("freight") or {}
    pid_mentions_plan = render_options.get("party_id_mentions") or {}

    # 1. Partition party IDs across PARTY_BOX, CARGO_BODY, and RIDER_PAGE with authentic
    # maritime owner aliases (matching real-B/L importer/exporter/NAFEZA ownership cues).
    pid_box_indices: dict[str, set[int]] = {}
    cargo_pid_by_role: dict[str, list[tuple[str, str]]] = {}
    rider_pid_by_role: dict[str, list[tuple[str, str]]] = {}

    _cng_p = parties.get("consignee")
    _cng_is_bank_or_to = bool(
        _cng_p is None
        or not isinstance(_cng_p, Mapping)
        or not str(_cng_p.get("name") or "").strip()
        or any(
            bw in str(_cng_p.get("name") or "").upper()
            for bw in ("BANK", "TO ORDER", "TO THE ORDER")
        )
    )
    _is_eg_corridor = bool(
        render_options.get("corridor") == "egypt_acid"
        or bool(render_options.get("acid_distractor"))
    )
    _cargo_role_prefix_pools: dict[str, tuple[str, ...]] = {
        "shipper": ("EXPORTER", "FOREIGN EXPORTER", "EXPORTER", "SHIPPER", "SHIPPER'S"),
        "consignee": (
            ("EGYPTIAN IMPORTER", "EGYPTIAN IMPORTER", "IMPORTER", "CONSIGNEE")
            if _is_eg_corridor
            else ("IMPORTER", "LOCAL IMPORTER", "CONSIGNEE", "IMPORTER")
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
                else ("IMPORTER", "IMPORTER", "LOCAL IMPORTER", "IMPORTER'S")
            )
            if _cng_is_bank_or_to
            else ()
        ),
        "forwardingAgent": ("FORWARDER", "FORWARDING AGENT"),
        "deliveryAgent": ("DELIVERY AGENT", "DESTINATION AGENT"),
        "consolidator": ("CONSOLIDATOR",),
    }
    _two_line_reg_prob = 0.40 if _is_eg_corridor else 0.10

    for r_key in (
        "shipper",
        "consignee",
        "notifyParties",
        "forwardingAgent",
        "deliveryAgent",
        "consolidator",
    ):
        p_obj = (
            (parties.get("notifyParties") or [None])[0]
            if r_key == "notifyParties"
            else parties.get(r_key)
        )
        if not isinstance(p_obj, Mapping):
            continue
        pids = list(p_obj.get("partyIdentifiers") or [])
        if not pids:
            continue
        locs = list(pid_mentions_plan.get(r_key) or ["PARTY_BOX"] * len(pids))
        country = str(p_obj.get("country") or "")
        in_box: set[int] = set()
        prefix_pool = _cargo_role_prefix_pools[r_key]
        role_prefix = rng.choice(prefix_pool) if prefix_pool else ""
        for pi, pid in enumerate(pids):
            loc = locs[pi] if pi < len(locs) else "PARTY_BOX"
            # On ordinary named-consignee B/Ls, real notify party IDs live in the Notify Party
            # box without a `NOTIFY VAT:` prefix (Real-149 has 0/56 `NOTIFY`-prefixed IDs;
            # only bank / TO-ORDER consignee B/Ls put notify IDs in cargo as `IMPORTER ...`).
            if r_key == "notifyParties" and not _cng_is_bank_or_to:
                loc = "PARTY_BOX"
            fp = (
                f"parties.notifyParties[0].partyIdentifiers[{pi}].value"
                if r_key == "notifyParties"
                else f"parties.{r_key}.partyIdentifiers[{pi}].value"
            )
            if loc in ("PARTY_BOX", "BOTH"):
                in_box.add(pi)
            if loc in ("CARGO_BODY", "BOTH", "RIDER_PAGE"):
                use_rider_pid = (
                    loc == "RIDER_PAGE"
                    or (
                        loc in ("CARGO_BODY", "BOTH")
                        and bool(render_options.get("party_id_on_rider"))
                    )
                ) and has_planned_riders
                dest_map = rider_pid_by_role if use_rider_pid else cargo_pid_by_role
                dest_lines = dest_map.setdefault(r_key, [])
                pid_t = str(pid.get("identifierType") or "")
                if (
                    r_key == "shipper"
                    and pid_t
                    in (
                        "COMMERCIAL_REGISTRATION_NUMBER",
                        "VALUE_ADDED_TAX_NUMBER",
                        "TAX_REGISTRATION_NUMBER",
                        "TAX_IDENTIFICATION_NUMBER",
                        "UNIFIED_SOCIAL_CREDIT_CODE",
                    )
                    and rng.random() < _two_line_reg_prob
                ):
                    reg_type_map = {
                        "COMMERCIAL_REGISTRATION_NUMBER": (
                            "FOREIGN EXPORTER REGISTRATION TYPE: COMPANY REGISTRATION NUMBER",
                            "EXPORTER REGISTRATION TYPE: COMMERCIAL REGISTRATION",
                        ),
                        "VALUE_ADDED_TAX_NUMBER": (
                            "FOREIGN EXPORTER REGISTRATION TYPE: VAT",
                            "REGISTRATION TYPE: VAT NUMBER",
                        ),
                        "TAX_REGISTRATION_NUMBER": (
                            "FOREIGN EXPORTER REGISTRATION TYPE: GST/TAX REG NUMBER",
                        ),
                        "TAX_IDENTIFICATION_NUMBER": (
                            "FOREIGN EXPORTER REGISTRATION TYPE: TAX ID",
                            "EXPORTER REGISTRATION TYPE: TIN",
                        ),
                        "UNIFIED_SOCIAL_CREDIT_CODE": (
                            "FOREIGN EXPORTER REGISTRATION TYPE: UNIFIED SOCIAL CREDIT CODE",
                        ),
                    }
                    reg_type_lbl = rng.choice(reg_type_map[pid_t])
                    reg_id_lbl = rng.choice(
                        (
                            "FOREIGN EXPORTER ID",
                            "EXPORTER REGISTRATION NO",
                            "SHIPPER ID",
                        )
                    )
                    reg_val = str(pid.get("value") or "").strip()
                    dest_lines.append((fp, f"{reg_type_lbl}\n{reg_id_lbl}: {reg_val}"))
                else:
                    id_ln = _format_party_id_line(
                        pid,
                        country,
                        role_prefix,
                        rng,
                        role_key=("notify" if r_key == "notifyParties" else r_key),
                    )
                    dest_lines.append((fp, id_ln))
        pid_box_indices[r_key] = in_box

    # Real B/Ls list importer IDs before exporter IDs ~87% of the time when both appear in cargo.
    _importer_key = "notifyParties" if _cng_is_bank_or_to else "consignee"
    _importer_first = random.Random(f"{seed}:declarations").random() < (343.0 / 394.0)

    def _ordered_pid_entries(by_role: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str]]:
        out_entries: list[tuple[str, str]] = []
        rem = dict(by_role)
        if _importer_first and _importer_key in rem and "shipper" in rem:
            out_entries.extend(rem.pop(_importer_key))
            out_entries.extend(rem.pop("shipper"))
        for rk in (
            "shipper",
            "consignee",
            "notifyParties",
            "forwardingAgent",
            "deliveryAgent",
            "consolidator",
        ):
            if rk in rem:
                out_entries.extend(rem.pop(rk))
        return out_entries

    cargo_pid_entries = _ordered_pid_entries(cargo_pid_by_role)
    rider_pid_entries = _ordered_pid_entries(rider_pid_by_role)

    # 2. Build Cover Slot Texts & Identify Compartments Present on Cover
    cover_roles = {r.role for r in packet.cover.regions}
    overflow_notes: list[
        tuple[str, list[tuple[str, str]], bool]
    ] = []  # (text, fact_paths, prefer_rider)

    bl_num = str(target.get("billOfLadingNumber") or "").strip()
    # Inline references need a short, unnumbered heading even when the form's
    # primary caption is numbered, absent, or too large to fit its compartment.
    is_multimodal_document = target.get("documentType") == "MULTIMODAL_TRANSPORT_DOCUMENT"
    document_number_label = (
        "WAYBILL NO." if is_sea_waybill else "DOCUMENT NO." if is_multimodal_document else "B/L NO."
    )
    booking_num = str(target.get("bookingNumber") or "").strip()
    orig_bl = str(target.get("originalBillOfLadingNumber") or "").strip()
    master_bl = str(target.get("masterBillOfLadingNumber") or "").strip()
    carrier_name = str(transport.get("carrierName") or "").strip()
    carrier_code = str(transport.get("carrierCode") or "").strip()
    vessel = str(transport.get("vesselName") or "").strip()
    voyage = str(transport.get("voyageNumber") or "").strip()
    imo = str(transport.get("vesselImoNumber") or "").strip()

    # C1 FIX: Read top-level `target.get("serviceMode")` (canonical path, not transport!).
    sm_obj = target.get("serviceMode")
    sm_str = _format_service_mode(sm_obj, rng) if isinstance(sm_obj, Mapping) else ""
    sm_fps: list[tuple[str, str]] = []
    if isinstance(sm_obj, Mapping) and sm_str:
        for sk in ("loadMode", "originHandover", "destinationHandover"):
            if sm_obj.get(sk):
                sm_fps.append((f"serviceMode.{sk}", sm_str))

    issue_date_s = (
        _format_date_surface(str(target["issueDate"]), date_fmt) if target.get("issueDate") else ""
    )
    sob_date_s = (
        _format_date_surface(str(target["shippedOnBoardDate"]), date_fmt)
        if target.get("shippedOnBoardDate")
        else ""
    )
    poi_s = _format_location(target.get("placeOfIssue"), rng)
    num_orig_s = (
        _format_originals(int(target["numberOfOriginals"]), rng)
        if target.get("numberOfOriginals") is not None
        else ""
    )

    # C2 & C10 FIX: Humanize paymentArrangement & support paymentPlace + keyword distractors.
    raw_frt_arr = str(freight.get("paymentArrangement") or "").strip().lower()
    frt_arr_disp = _FREIGHT_ARR_HUMAN.get(raw_frt_arr, raw_frt_arr.replace("_", " ").upper())
    frt_place = _format_location(freight.get("paymentPlace"), rng)
    frt_kw_distractor = (
        str(render_options.get("freight_payable_keyword_distractor") or "").strip().upper()
    )

    frt_box_lines: list[str] = []
    use_bare_frt_place = bool(
        frt_place and "freight_payable" in cover_roles and rng.random() < 0.58
    )
    if use_bare_frt_place:
        frt_box_lines.append(frt_place)
        if frt_arr_disp:
            frt_box_lines.append(f"FREIGHT {frt_arr_disp}")
    else:
        if frt_arr_disp:
            frt_box_lines.append(f"FREIGHT {frt_arr_disp}")
        if frt_place:
            pay_inline_lbl = rng.choice(
                ("FREIGHT PAYABLE AT", "FREIGHT TO BE PAID AT", "OCEAN FREIGHT PAYABLE AT")
            )
            frt_box_lines.append(f"{pay_inline_lbl}: {frt_place}")
        elif frt_kw_distractor:
            pay_kw_lbl = rng.choice(
                ("FREIGHT PAYABLE AT:", "FREIGHT TO BE PAID AT:", "PAYABLE AT:")
            )
            frt_box_lines.append(f"{pay_kw_lbl} {frt_kw_distractor}")
    frt_text_box = "\n".join(frt_box_lines)
    frt_text_inline = "  ".join(
        p
        for p in (
            f"FREIGHT {frt_arr_disp}" if frt_arr_disp else "",
            (
                f"{rng.choice(('FREIGHT PAYABLE AT', 'FREIGHT TO BE PAID AT'))}: {frt_place}"
                if frt_place
                else (f"FREIGHT PAYABLE AT: {frt_kw_distractor}" if frt_kw_distractor else "")
            ),
        )
        if p
    )

    # Extra reference lines that must land (booking, original/master B/L, SCAC, distractors).
    ref_extra_lines: list[tuple[str, str]] = []
    if orig_bl:
        ref_extra_lines.append(
            ("originalBillOfLadingNumber", _join_lbl_val("ORIGINAL B/L NO.", orig_bl, rng_refs))
        )
    if master_bl:
        ref_extra_lines.append(
            ("masterBillOfLadingNumber", _join_lbl_val("MASTER B/L NO.", master_bl, rng_refs))
        )
    if render_options.get("bl_bare_numeric_ref"):
        ref_extra_lines.append(
            ("", _join_lbl_val("REF NO.", str(render_options["bl_bare_numeric_ref"]), rng_refs))
        )
    if render_options.get("c0_iso_ref_distractor"):
        iso_dist_lbl = _apply_doc_casing(
            rng.choice(_C0_ISO_DISTRACTOR_LABELS), typo.doc_caption_casing
        )
        ref_extra_lines.append(
            (
                "",
                _join_lbl_val(iso_dist_lbl, str(render_options["c0_iso_ref_distractor"]), rng_refs),
            )
        )
    if render_options.get("invoice_date_distractor"):
        raw_inv = str(render_options["invoice_date_distractor"]).strip()
        # Sampler already emits full `"INV NO. EX-1234 DT. 12/04/2025"` string; only format if ISO!
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw_inv):
            inv_d = _format_date_surface(raw_inv, date_fmt)
            ref_extra_lines.append(("", f"INVOICE DATE: {inv_d}"))
        elif raw_inv:
            ref_extra_lines.append(("", raw_inv))

    # Party payloads (with tracking of which facts each party block carries)
    def _party_fact_paths(
        role_path: str, p_obj: Mapping[str, Any], in_box_ids: set[int]
    ) -> list[tuple[str, str]]:
        fps: list[tuple[str, str]] = []
        if p_obj.get("name"):
            fps.append((f"{role_path}.name", str(p_obj["name"])))
        if p_obj.get("addressLine"):
            fps.append((f"{role_path}.addressLine", str(p_obj["addressLine"])))
        for pi in sorted(in_box_ids):
            pids = p_obj.get("partyIdentifiers") or []
            if pi < len(pids):
                fps.append((f"{role_path}.partyIdentifiers[{pi}].value", str(pids[pi]["value"])))
        cd = p_obj.get("contactDetails") or {}
        if isinstance(cd, Mapping):
            if cd.get("contactName"):
                fps.append((f"{role_path}.contactDetails.contactName", str(cd["contactName"])))
            for ei, em in enumerate(cd.get("emailAddresses") or []):
                fps.append((f"{role_path}.contactDetails.emailAddresses[{ei}]", str(em)))
            for wi, wu in enumerate(cd.get("websiteUrls") or []):
                fps.append((f"{role_path}.contactDetails.websiteUrls[{wi}]", str(wu)))
            for phi, ph in enumerate(cd.get("phoneNumbers") or []):
                fps.append((f"{role_path}.contactDetails.phoneNumbers[{phi}]", str(ph)))
        return fps

    cover_slot_payloads: dict[str, tuple[str, list[tuple[str, str]]]] = {}
    cover_slot_payloads_by_id: dict[str, tuple[str, list[tuple[str, str]]]] = {}
    cover_caption_override_by_id: dict[str, str] = {}

    # Parties -> Cover slots (or explicit labeled overflow block when cover lacks that slot!)
    notify_list = list(parties.get("notifyParties") or [])
    # C3 FIX: Use full 16-item maritime `_DA_HEADINGS_POOL` for delivery_agent overflow headings!
    da_overflow_heading = rng.choice(_DA_HEADINGS_POOL)
    party_slot_bindings: list[tuple[str, str, str, Mapping[str, Any] | None, str]] = [
        ("shipper", "shipper", "parties.shipper", parties.get("shipper"), "SHIPPER"),
        ("consignee", "consignee", "parties.consignee", parties.get("consignee"), "CONSIGNEE"),
        (
            "notify",
            "notifyParties",
            "parties.notifyParties[0]",
            notify_list[0] if len(notify_list) >= 1 else None,
            "NOTIFY PARTY",
        ),
        (
            "also_notify",
            "notifyParties_1",
            "parties.notifyParties[1]",
            notify_list[1] if len(notify_list) >= 2 else None,
            "2ND NOTIFY PARTY",
        ),
        (
            "forwarding_agent",
            "forwardingAgent",
            "parties.forwardingAgent",
            parties.get("forwardingAgent"),
            "FORWARDING AGENT",
        ),
        (
            "delivery_agent",
            "deliveryAgent",
            "parties.deliveryAgent",
            parties.get("deliveryAgent"),
            da_overflow_heading,
        ),
    ]
    cover_slot_w_pt: dict[str, float] = {}
    for rg_c in packet.cover.regions:
        if rg_c.role not in cover_slot_w_pt:
            cover_slot_w_pt[rg_c.role] = (rg_c.box[2] - rg_c.box[0]) * 595.28

    for slot_role, pid_key, t_path, p_obj, heading in party_slot_bindings:
        in_box_ids = (
            set(range(len(p_obj.get("partyIdentifiers") or [])))
            if (pid_key == "notifyParties_1" and isinstance(p_obj, Mapping))
            else pid_box_indices.get(pid_key, set())
        )
        p_lines = _format_party_lines_r35(
            "consignee" if slot_role == "consignee" else pid_key,
            p_obj,
            negotiable_consignee=(slot_role == "consignee" and is_negotiable),
            bare_to_order=(slot_role == "consignee" and bare_to_order),
            inline_to_order=inline_to_order,
            id_indices_in_box=in_box_ids,
            render_options=render_options,
            rng=rng,
            disjoint_out=disjoint_out,
            target_path_prefix=t_path,
            box_w_pt=cover_slot_w_pt.get(slot_role, 0.0),
        )
        if not p_lines:
            continue
        p_fps = _party_fact_paths(t_path, p_obj, in_box_ids) if isinstance(p_obj, Mapping) else []
        prefer_rider = bool(
            slot_role == "delivery_agent"
            and render_options.get("delivery_agent_on_rider")
            and has_planned_riders
            and rng.random() < 0.72
        )
        if slot_role in cover_roles and not prefer_rider:
            cover_slot_payloads[slot_role] = ("\n".join(p_lines), p_fps)
        else:
            overflow_notes.append((f"{heading}:\n" + "\n".join(p_lines), p_fps, prefer_rider))

    # Consolidator (rare R35 party without dedicated R38 box -> explicit labeled cargo note)
    if isinstance(parties.get("consolidator"), Mapping):
        c_obj = parties["consolidator"]
        c_ids = pid_box_indices.get("consolidator", set())
        c_lines = _format_party_lines_r35(
            "consolidator",
            c_obj,
            negotiable_consignee=False,
            bare_to_order=False,
            inline_to_order=False,
            id_indices_in_box=c_ids,
            render_options=render_options,
            rng=rng,
            disjoint_out=disjoint_out,
            target_path_prefix="parties.consolidator",
        )
        if c_lines:
            overflow_notes.append(
                (
                    "CONSOLIDATOR:\n" + "\n".join(c_lines),
                    _party_fact_paths("parties.consolidator", c_obj, c_ids),
                    False,
                )
            )

    # Extra notify parties beyond index 1 (rare)
    for ni in range(2, len(notify_list)):
        np_extra = notify_list[ni]
        if isinstance(np_extra, Mapping):
            all_ids = set(range(len(np_extra.get("partyIdentifiers") or [])))
            n_lines = _format_party_lines_r35(
                "notify",
                np_extra,
                negotiable_consignee=False,
                bare_to_order=False,
                inline_to_order=False,
                id_indices_in_box=all_ids,
                render_options=render_options,
                rng=rng,
                disjoint_out=disjoint_out,
                target_path_prefix=f"parties.notifyParties[{ni}]",
            )
            if n_lines:
                overflow_notes.append(
                    (
                        f"ADDITIONAL NOTIFY PARTY {ni + 1}:\n" + "\n".join(n_lines),
                        _party_fact_paths(f"parties.notifyParties[{ni}]", np_extra, all_ids),
                        False,
                    )
                )

    # References & Identifiers (+ authentic left-half standalone distinct bookings & upper-right
    # reference/office density matching Real-149's upper-right region & digit count!)
    if bl_num:
        if "bl_number" in cover_roles:
            cover_slot_payloads["bl_number"] = (bl_num, [("billOfLadingNumber", bl_num)])
        else:
            overflow_notes.append(
                (f"{document_number_label}: {bl_num}", [("billOfLadingNumber", bl_num)], False)
            )

    bk_is_distinct = bool(
        booking_num
        and bl_num
        and _ALNUM_RE.sub("", booking_num.lower()) != _ALNUM_RE.sub("", bl_num.lower())
        and not _ALNUM_RE.sub("", bl_num.lower()).endswith(_ALNUM_RE.sub("", booking_num.lower()))
    )
    # Occurrence-keyed left-half reference slot (`region_id` preserved so left bookings NEVER
    # get hijacked by an earlier upper-right `export_refs`/`other_ref_box` occurrence!).
    left_ref_reg = next(
        (
            rg_c
            for rg_c in packet.cover.regions
            if rg_c.role in ("other_ref_box", "export_refs", "other_route_box")
            and 0.5 * (rg_c.box[0] + rg_c.box[2]) < 0.50
            and 0.22 <= 0.5 * (rg_c.box[1] + rg_c.box[3]) <= 0.50
        ),
        None,
    )
    if booking_num:
        if bk_is_distinct and left_ref_reg is not None and rng_refs.random() < 0.35:
            bk_cap_lbl = (
                stationery.caption_for_role("booking_ref", "BOOKING NO.", compact=True)
                or "BOOKING NO."
            )
            bk_cap_lbl = re.sub(r"^\(?\d{1,2}[\.\)]\s*", "", bk_cap_lbl).strip() or "BOOKING NO."
            cover_slot_payloads_by_id[left_ref_reg.region_id] = (
                booking_num,
                [("bookingNumber", booking_num)],
            )
            cover_caption_override_by_id[left_ref_reg.region_id] = bk_cap_lbl
        elif "booking_ref" in cover_roles:
            cover_slot_payloads["booking_ref"] = (booking_num, [("bookingNumber", booking_num)])
        else:
            bk_inline_lbl = (
                stationery.caption_for_role("booking_ref", "BOOKING NO.", compact=True)
                or "BOOKING NO."
            )
            bk_inline_lbl = (
                re.sub(r"^\(?\d{1,2}[\.\)]\s*", "", bk_inline_lbl).strip() or "BOOKING NO."
            )
            ref_extra_lines.insert(
                0, ("bookingNumber", _join_lbl_val(bk_inline_lbl, booking_num, rng_refs))
            )

    if carrier_code:
        if "scac_code" in cover_roles:
            cover_slot_payloads["scac_code"] = (
                carrier_code,
                [("transport.carrierCode", carrier_code)],
            )
        else:
            ref_extra_lines.append(("transport.carrierCode", f"SCAC: {carrier_code}"))

    if ref_extra_lines:
        ref_txt = "\n".join(ln for _, ln in ref_extra_lines)
        ref_fps = [(fp, ln) for fp, ln in ref_extra_lines if fp]
        # Target an upper-right/unoccupied reference region by exact `region_id`
        free_exp_reg = next(
            (
                rg_c
                for rg_c in packet.cover.regions
                if rg_c.role == "export_refs"
                and rg_c.region_id not in cover_slot_payloads_by_id
                and _accepts_reference_entry(stationery, rg_c)
            ),
            None,
        )
        free_oth_reg = next(
            (
                rg_c
                for rg_c in packet.cover.regions
                if rg_c.role == "other_ref_box"
                and rg_c.region_id not in cover_slot_payloads_by_id
                and _accepts_reference_entry(stationery, rg_c)
            ),
            None,
        )
        if free_exp_reg is not None and "export_refs" not in cover_slot_payloads:
            cover_slot_payloads_by_id[free_exp_reg.region_id] = (ref_txt, ref_fps)
        elif free_oth_reg is not None and "other_ref_box" not in cover_slot_payloads:
            cover_slot_payloads_by_id[free_oth_reg.region_id] = (ref_txt, ref_fps)
        else:
            overflow_notes.append((ref_txt, ref_fps, False))

    # Populate empty upper-right administrative/reference boxes with authentic, non-formulaic
    # maritime admin references from Layer 1C stationery (ZERO `FILE NO.:` / `DOC REF:` / `SC-`
    # regex giveaways and ZERO premature `ATTACHED SHEETS: N RIDER(S)` before pagination!).
    for adm_role, prob in (
        ("service_contract", 0.58),
        ("export_refs", 0.62),
        ("other_ref_box", 0.58),
        ("consignee_ref", 0.52),
    ):
        cand_reg = next(
            (
                rg_c
                for rg_c in packet.cover.regions
                if rg_c.role == adm_role
                and 0.5 * (rg_c.box[0] + rg_c.box[2]) >= 0.48
                and 0.5 * (rg_c.box[1] + rg_c.box[3]) < 0.50
                and rg_c.region_id not in cover_slot_payloads_by_id
                and _accepts_reference_entry(stationery, rg_c)
            ),
            None,
        )
        if (
            cand_reg is not None
            and adm_role not in cover_slot_payloads
            and rng_refs.random() < prob
        ):
            adm_lns = format_non_formulaic_admin_lines(
                stationery, carrier=carrier, rng=rng_refs, slot_role=adm_role
            )
            if adm_lns:
                cover_slot_payloads_by_id[cand_reg.region_id] = ("\n".join(adm_lns), [])

    # Vessel / Voyage / IMO
    v_pref = str(render_options.get("vessel_prefix") or "")
    voy_pref = str(render_options.get("voyage_prefix") or "")
    v_disp = f"{v_pref}{vessel}".strip() if vessel else ""
    voy_disp = f"{voy_pref}{voyage}".strip() if voyage else ""
    imo_disp = f"IMO: {imo}" if imo else ""

    if "vessel_voyage" in cover_roles:
        vv_parts = [p for p in (" / ".join(x for x in (v_disp, voy_disp) if x), imo_disp) if p]
        vv_fps = [
            (k, v)
            for k, v in (
                ("transport.vesselName", vessel),
                ("transport.voyageNumber", voyage),
                ("transport.vesselImoNumber", imo),
            )
            if v
        ]
        if vv_parts:
            cover_slot_payloads["vessel_voyage"] = ("\n".join(vv_parts), vv_fps)
    elif "vessel_only" in cover_roles:
        v_fps = [("transport.vesselName", vessel)] if vessel else []
        v_lines_box = [v_disp] if v_disp else []
        if imo_disp:
            v_lines_box.append(imo_disp)
            v_fps.append(("transport.vesselImoNumber", imo))
        if "voyage_only" in cover_roles:
            if voy_disp:
                cover_slot_payloads["voyage_only"] = (
                    voy_disp,
                    [("transport.voyageNumber", voyage)],
                )
        elif voy_disp:
            v_lines_box.append(f"VOY: {voy_disp}")
            v_fps.append(("transport.voyageNumber", voyage))
        if v_lines_box:
            cover_slot_payloads["vessel_only"] = ("\n".join(v_lines_box), v_fps)
    else:
        vv_parts = [
            p
            for p in (
                f"VESSEL: {v_disp}" if v_disp else "",
                f"VOYAGE: {voy_disp}" if voy_disp else "",
                imo_disp,
            )
            if p
        ]
        vv_fps = [
            (k, v)
            for k, v in (
                ("transport.vesselName", vessel),
                ("transport.voyageNumber", voyage),
                ("transport.vesselImoNumber", imo),
            )
            if v
        ]
        if vv_parts:
            overflow_notes.append(("  ".join(vv_parts), vv_fps, False))

    # Route locations
    route_bindings = (
        ("placeOfReceipt", "place_receipt", "PLACE OF RECEIPT"),
        ("portOfLoading", "port_loading", "PORT OF LOADING"),
        ("transshipmentPort", "other_route_box", "TRANSSHIPMENT PORT"),
        ("portOfDischarge", "port_discharge", "PORT OF DISCHARGE"),
        ("placeOfDelivery", "place_delivery", "PLACE OF DELIVERY"),
        ("finalDestination", "final_dest", "FINAL DESTINATION"),
    )
    for r_field, r_slot, r_lbl in route_bindings:
        loc_obj = route.get(r_field)
        if not isinstance(loc_obj, Mapping) or not loc_obj.get("name"):
            continue
        loc_txt = _format_location(loc_obj, rng_route)
        r_fp = [(f"route.{r_field}.name", str(loc_obj["name"]))]
        if r_field == "transshipmentPort":
            # Never place transshipmentPort under an unrelated `POINT AND COUNTRY OF ORIGIN`
            # or `CONTRACT / TARIFF NO.` heading — bind by `region_id` with explicit caption!
            tp_reg = next(
                (
                    rg_c
                    for rg_c in packet.cover.regions
                    if rg_c.role == "other_route_box"
                    and rg_c.region_id not in cover_slot_payloads_by_id
                ),
                None,
            )
            if tp_reg is not None and "other_route_box" not in cover_slot_payloads:
                cover_slot_payloads_by_id[tp_reg.region_id] = (loc_txt, r_fp)
                cover_caption_override_by_id[tp_reg.region_id] = "TRANSSHIPMENT PORT"
            else:
                overflow_notes.append((f"{r_lbl}: {loc_txt}", r_fp, False))
        elif r_slot in cover_roles and r_slot not in cover_slot_payloads:
            cover_slot_payloads[r_slot] = (loc_txt, r_fp)
        else:
            overflow_notes.append((f"{r_lbl}: {loc_txt}", r_fp, False))

    # C1 FIX + Clerk-v3 anti-shortcut: render bare `CY/CY` / `CFS/CY` without same-region
    # `"SERVICE MODE:"` caption on ~62% of handover-positive bills (~74% of CY/CY bills), matching
    # Real-149 (`0/39` same-region captioned CY/CY) and eliminating Step-186 caption overfitting!
    sm_is_cy_cy = bool(
        isinstance(sm_obj, Mapping)
        and str(sm_obj.get("originHandover") or "") == "CONTAINER_YARD"
        and str(sm_obj.get("destinationHandover") or "") == "CONTAINER_YARD"
    )
    sm_want_bare = bool(sm_str and (rng.random() < (0.88 if sm_is_cy_cy else 0.68)))
    if sm_str:
        if "movement_or_service_type" in cover_roles and not (sm_want_bare and rng.random() < 0.55):
            cover_slot_payloads["movement_or_service_type"] = (sm_str, sm_fps)
        elif sm_want_bare:
            overflow_notes.append((sm_str, sm_fps, False))
        else:
            sm_lbl = _apply_doc_casing(
                rng.choice(("SERVICE MODE", "MOVEMENT", "TYPE OF MOVE", "SHIPMENT MODE", "TERMS")),
                typo.doc_caption_casing,
            )
            overflow_notes.append((f"{sm_lbl}: {sm_str}", sm_fps, False))

    # Freight text (for non-grid boxes or paymentPlace)
    frt_fps = (
        [("freight.paymentPlace.name", str(freight["paymentPlace"]["name"]))]
        if isinstance(freight.get("paymentPlace"), Mapping) and freight["paymentPlace"].get("name")
        else []
    )
    if frt_text_box or frt_text_inline:
        if "freight_payable" in cover_roles:
            cover_slot_payloads["freight_payable"] = (frt_text_box or frt_text_inline, frt_fps)
        elif "freight_charges" in cover_roles and not packet.has_freight_grid:
            cover_slot_payloads["freight_charges"] = (frt_text_inline or frt_text_box, frt_fps)
        elif "freight_totals" in cover_roles:
            cover_slot_payloads["freight_totals"] = (frt_text_inline or frt_text_box, frt_fps)
        else:
            overflow_notes.append((frt_text_inline or frt_text_box, frt_fps, False))

    # C11 FIX: Track numberOfOriginals mentions & spill explicitly if cover lacks the slot!
    if num_orig_s:
        orig_fps = [("numberOfOriginals", num_orig_s)]
        if "num_originals" in cover_roles:
            cover_slot_payloads["num_originals"] = (num_orig_s, orig_fps)
        else:
            orig_lbl = rng.choice(
                (
                    "NO. OF ORIGINALS"
                    if is_sea_waybill or is_multimodal_document
                    else "NO. OF ORIGINAL B/LS",
                    "NUMBER OF ORIGINALS",
                    "ORIGINALS ISSUED",
                )
            )
            overflow_notes.append((f"{orig_lbl}: {num_orig_s}", orig_fps, False))

    issue_fps: list[tuple[str, str]] = []
    if poi_s:
        issue_fps.append(("placeOfIssue.name", str(target["placeOfIssue"]["name"])))
    if issue_date_s:
        issue_fps.append(("issueDate", issue_date_s))
    if poi_s or issue_date_s:
        if "issue_place_date" in cover_roles:
            cover_slot_payloads["issue_place_date"] = (
                ", ".join(p for p in (poi_s, issue_date_s) if p),
                issue_fps,
            )
        elif "place_of_issue" in cover_roles and "date_of_issue" in cover_roles:
            if poi_s:
                cover_slot_payloads["place_of_issue"] = (
                    poi_s,
                    [("placeOfIssue.name", str(target["placeOfIssue"]["name"]))],
                )
            if issue_date_s:
                cover_slot_payloads["date_of_issue"] = (issue_date_s, [("issueDate", issue_date_s)])
        elif "place_of_issue" in cover_roles:
            cover_slot_payloads["place_of_issue"] = (
                ", ".join(p for p in (poi_s, issue_date_s) if p),
                issue_fps,
            )
        elif "date_of_issue" in cover_roles:
            cover_slot_payloads["date_of_issue"] = (
                ", ".join(p for p in (poi_s, issue_date_s) if p),
                issue_fps,
            )
        else:
            overflow_notes.append(
                (
                    f"PLACE & DATE OF ISSUE: {', '.join(p for p in (poi_s, issue_date_s) if p)}",
                    issue_fps,
                    False,
                )
            )

    # C4 FIX: Authentic maritime phrasing diversity for `shippedOnBoardDate`!
    if sob_date_s:
        if "sob_stamp" in cover_roles and not render_options.get("sob_only_in_cargo"):
            sob_box_txt = rng.choices(
                [
                    sob_date_s,
                    f"ON BOARD {sob_date_s}",
                    f"SHIPPED ON BOARD {sob_date_s}",
                    f"LADEN ON BOARD {sob_date_s}",
                ],
                weights=[0.38, 0.24, 0.22, 0.16],
                k=1,
            )[0]
            cover_slot_payloads["sob_stamp"] = (
                sob_box_txt,
                [("shippedOnBoardDate", sob_date_s)],
            )
        else:
            sob_cargo_choices = [
                f"SHIPPED ON BOARD {sob_date_s}",
                f"LADEN ON BOARD {sob_date_s}",
                f"ON BOARD DATE: {sob_date_s}",
                f"SHIPPED ON BOARD : {sob_date_s}",
            ]
            if v_disp:
                sob_cargo_choices.append(f"SHIPPED ON BOARD {v_disp} ON {sob_date_s}")
            overflow_notes.append(
                (rng.choice(sob_cargo_choices), [("shippedOnBoardDate", sob_date_s)], False)
            )

    # Clerk-v3: Honor `carrier_placement_style` + authentic inline `"Signed for the Carrier <X>"`
    # and competing local signing agent constructions (eliminating the OCR-grouping shortcut!).
    carrier_placement_style = str(render_options.get("carrier_placement_style") or "").strip()
    if not carrier_placement_style:
        carrier_placement_style = (
            "unbranded"
            if not carrier_name
            else (
                "signature_only"
                if bool(render_options.get("carrier_in_signature_only"))
                else "header_and_sig"
            )
        )
    signature_caption_override: str | None = None
    signature_caption_carries_carrier = False
    has_brand_slot = ("brand_logo" in cover_roles) or ("carrier_header_info" in cover_roles)
    if "signature" in cover_roles:
        sig_fps: list[tuple[str, str]] = []
        if carrier_name:
            pol_name_s = str(
                ((target.get("route") or {}).get("portOfLoading") or {}).get("name") or "PORT"
            ).strip()
            c_base_toks = [w for w in carrier_name.split()[:2] if len(w) >= 2]
            c_base = " ".join(c_base_toks) or carrier_name.split()[0]
            indep_agent = (
                f"{rng.choice(_INDEP_SIGNING_PREFIXES)} {rng.choice(_INDEP_SIGNING_SUFFIXES)}"
            )
            if rng.random() < 0.48:
                indep_agent = _apply_doc_casing(indep_agent, "title")
            sub_agent = rng.choice(
                (
                    f"{c_base} {pol_name_s.title()} Agencies Ltd.",
                    f"{c_base} ({pol_name_s.title()}) Shipping Co.",
                    f"{c_base} Maritime Agency {pol_name_s.title()}",
                    f"{c_base} Branch Office {pol_name_s.title()}",
                )
            )
            local_agent = indep_agent if rng.random() < 0.55 else sub_agent
            if carrier_placement_style == "header_only" and has_brand_slot:
                if rng.random() < 0.34:
                    ag_role = rng.choice(
                        (
                            "As Agent(s) for the Carrier",
                            "AS AGENT(S) FOR THE CARRIER",
                            "As Agent for and on behalf of the Carrier",
                            "AS AGENT ONLY - AUTHORIZED SIGNATURE",
                        )
                    )
                    sig_txt = f"{indep_agent}\n{ag_role}"
                else:
                    sig_txt = rng.choice(
                        (
                            "AUTHORIZED SIGNATURE & COMPANY STAMP",
                            "Authorized Signatory — Issuing Office",
                            "Executed by Master or Authorized Representative",
                            "SIGNED AT PLACE OF ISSUE - AUTHORIZED SIGNATORY",
                            "Stamp & Signature of Issuing Office",
                        )
                    )
            else:
                sig_roll = rng.random()
                if sig_roll < 0.38:
                    # Inline principal caption (`Signed for the Carrier <X>`) + competing agent
                    signature_caption_override = rng.choice(
                        (
                            f"Signed for the Carrier {carrier_name}",
                            f"SIGNED FOR THE CARRIER {carrier_name}",
                            f"For the Carrier {carrier_name}",
                        )
                    )
                    signature_caption_carries_carrier = True
                    sub_pat = rng.choices(
                        ["by_as_agents", "agent_only", "bare_agents"],
                        weights=[0.42, 0.43, 0.15],
                        k=1,
                    )[0]
                    if sub_pat == "by_as_agents":
                        sig_txt = f"BY {local_agent}\nas agents for the carrier"
                    elif sub_pat == "agent_only":
                        sig_txt = f"{local_agent}\nAs Agent(s)"
                    else:
                        sig_txt = "As Agent(s) for the Carrier"
                elif sig_roll < 0.62:
                    # Single-line inline carrier attribution (carrier + cue in SAME OCR region!)
                    sig_txt = rng.choice(
                        (
                            f"Signed for the Carrier {carrier_name}",
                            f"SIGNED FOR THE CARRIER {carrier_name}",
                            f"For the Carrier {carrier_name}",
                            f"AS AGENT FOR THE CARRIER {carrier_name}",
                            f"{carrier_name} as Carrier",
                        )
                    )
                    sig_fps.append(("transport.carrierName", carrier_name))
                elif sig_roll < 0.82:
                    # Competing local agent first + inline carrier attribution line
                    as_ag = rng.choice(
                        (
                            f"As Agent for the Carrier {carrier_name}",
                            f"AS AGENTS FOR THE CARRIER {carrier_name}",
                            f"For the Carrier {carrier_name}",
                        )
                    )
                    sig_txt = f"{local_agent}\n{as_ag}"
                    sig_fps.append(("transport.carrierName", carrier_name))
                else:
                    # Classic separate-line carrier execution (~18%)
                    sig_pref = rng.choice(
                        (
                            "Signed for the Carrier",
                            "SIGNED AS AGENT FOR THE CARRIER",
                            "For and on behalf of the Carrier",
                            "AS AGENT FOR THE CARRIER",
                            "Issued by",
                        )
                    )
                    sig_txt = f"{sig_pref}\n{carrier_name}"
                    sig_fps.append(("transport.carrierName", carrier_name))
        else:
            sig_txt = f"Signed as Agent {issue_date_s}".strip()
        cover_slot_payloads["signature"] = (sig_txt, sig_fps)
    elif carrier_name and (
        carrier_placement_style in ("signature_only", "brand_logo_plus_sig_legal")
        or not has_brand_slot
    ):
        overflow_notes.append(
            (
                f"Signed for the Carrier {carrier_name}",
                [("transport.carrierName", carrier_name)],
                False,
            )
        )

    # R1: Populate realistic non-contradictory secondary cover compartments!
    if "carrier_receipt" in cover_roles and "carrier_receipt" not in cover_slot_payloads:
        rcpt_txt = (
            "SHIPPER'S LOAD, STOW AND COUNT"
            if target.get("containerInformation")
            else "RECEIVED IN APPARENT GOOD ORDER AND CONDITION"
        )
        cover_slot_payloads["carrier_receipt"] = (rcpt_txt, [])
    if "declared_value" in cover_roles and "declared_value" not in cover_slot_payloads:
        cover_slot_payloads["declared_value"] = (
            rng.choice(("DECLARED VALUE NOT STATED", "AS PER CARRIER TARIFF")),
            [],
        )
    if (
        "pre_carriage" in cover_roles
        and "pre_carriage" not in cover_slot_payloads
        and isinstance(route.get("placeOfReceipt"), Mapping)
        and route["placeOfReceipt"].get("name")
        and str(route["placeOfReceipt"].get("name")).strip().upper()
        != str((route.get("portOfLoading") or {}).get("name") or "").strip().upper()
    ):
        cover_slot_payloads["pre_carriage"] = ("FEEDER / INLAND CARRIER", [])
    if (
        "freight_totals" in cover_roles
        and "freight_totals" not in cover_slot_payloads
        and raw_frt_arr in ("prepaid", "collect")
    ):
        cover_slot_payloads["freight_totals"] = (f"FREIGHT {frt_arr_disp} AS ARRANGED", [])

    # 3. Build Cargo Queue: Narrative Block + Container Schedule Rows + Overflow Notes
    cargo_queue: list[_CargoLineItem] = []

    # 3a. Goods narrative block (description, 3-axis packages, HS, origin, DG, weights, marks).
    pkg_surfaces: list[str] = []
    pkg_fps: list[tuple[str, str]] = []
    for pi, pk in enumerate(goods0.get("numberAndTypeOfPackages") or []):
        surf, _ = _format_pkg_surface(
            pk,
            rng,
            surface_alias=(
                str(render_options["package_surface_alias"])
                if pi == 0 and render_options.get("package_surface_alias")
                else None
            ),
        )
        if surf:
            pkg_surfaces.append(surf)
        if pk.get("packageQuantity") is not None:
            pkg_fps.append((f"goodsItemDetails[0].packages[{pi}].qty", str(pk["packageQuantity"])))
        if pk.get("typeOfPackages"):
            pkg_fps.append(
                (f"goodsItemDetails[0].packages[{pi}].typeOfPackages", str(pk["typeOfPackages"]))
            )

    marks_lines = [str(m).strip() for m in (goods0.get("marksAndNumbers") or []) if str(m).strip()]
    marks_fps = [
        (f"goodsItemDetails[0].marksAndNumbers[{mi}]", mk) for mi, mk in enumerate(marks_lines)
    ]

    # 3b-early. Container schedule rows (computed before totals/description placement decisions!)
    prepared_ctrs = _prepare_container_rows(target, render_options, rng, doc_style=doc_style)

    # C7 FIX: Prepare BOTH inline & optional bare surfaces for goods0 grossWeight / volume
    gw_obj0 = goods0.get("grossWeight") if isinstance(goods0.get("grossWeight"), Mapping) else None
    vol_obj0 = goods0.get("volume") if isinstance(goods0.get("volume"), Mapping) else None
    gw_unit0 = str(gw_obj0.get("unit") or "").lower() if gw_obj0 else ""
    vol_unit0 = str(vol_obj0.get("unit") or "").lower() if vol_obj0 else ""

    gw_str = (
        _format_measure_consistent(gw_obj0, doc_style, style=inline_meas_style) if gw_obj0 else ""
    )
    gw_bare_str = (
        _format_measure_consistent(gw_obj0, doc_style, style="bare_under_hdr")
        if (gw_obj0 and meas_style == "bare_under_hdr")
        else ""
    )
    vol_str = (
        _format_measure_consistent(vol_obj0, doc_style, style=inline_meas_style)
        if vol_obj0
        else ("0.000 CBM" if render_options.get("zero_cbm_placeholder") else "")
    )
    vol_bare_str = (
        _format_measure_consistent(vol_obj0, doc_style, style="bare_under_hdr")
        if (vol_obj0 and meas_style == "bare_under_hdr")
        else ""
    )
    wt_cbm_str = "\n".join(p for p in (gw_str, vol_str) if p)
    pkg_txt = "\n".join(pkg_surfaces)

    # Clerk-v5: Decouple shipment totals placement AND allow singleton rows carrying gross/volume
    # to serve as the primary weight/volume witness (matching real single-container bills!).
    has_ship_totals = bool(pkg_surfaces or gw_str or vol_str)
    singleton_has_row_wt = bool(len(prepared_ctrs) == 1 and prepared_ctrs[0].gross_str)
    if singleton_has_row_wt and has_ship_totals:
        totals_placement_mode = rng.choices(
            ["early_only", "late_only", "both_early_and_late", "singleton_row_only"],
            weights=[0.24, 0.34, 0.14, 0.28],
            k=1,
        )[0]
    elif prepared_ctrs and has_ship_totals:
        totals_placement_mode = rng.choices(
            ["early_only", "late_only", "both_early_and_late"],
            weights=[0.32, 0.50, 0.18],
            k=1,
        )[0]
    else:
        totals_placement_mode = "early_only"

    # Double-guard description omission: NEVER print `goods_description_lines` when target
    # `goods0.description` is null/empty (fixes omitted-description leak even on cached replays!).
    target_desc_raw = str(goods0.get("description") or "").strip()
    opt_desc_lines = [
        str(ln).strip()
        for ln in (render_options.get("goods_description_lines") or [])
        if str(ln).strip()
    ]
    raw_desc_txt = (
        ("\n".join(opt_desc_lines) if opt_desc_lines else target_desc_raw)
        if target_desc_raw
        else ""
    )
    eff_desc_on_rider_only = bool(
        render_options.get("desc_on_rider_only") and has_planned_riders and raw_desc_txt
    )
    split_desc_pair = (
        _split_description_across_pages(raw_desc_txt)
        if (
            render_options.get("desc_split_p0_rider")
            and has_planned_riders
            and (not eff_desc_on_rider_only)
            and raw_desc_txt
        )
        else None
    )
    eff_desc_split_p0_rider = split_desc_pair is not None

    # Honor `marks_on_rider` & `marks_in_desc_col` (matches Real-149's ~20-24% rider-only marks!)
    eff_marks_on_rider = bool(
        has_planned_riders
        and marks_lines
        and (
            bool(render_options.get("marks_on_rider"))
            or (
                packet.populate_planned_riders
                and len(marks_lines) >= 2
                and rng.random() < 0.16
            )
        )
    )
    eff_marks_in_desc_col = bool(
        (not eff_marks_on_rider) and marks_lines and bool(render_options.get("marks_in_desc_col"))
    )

    desc_parts: list[str] = []
    desc_fps: list[tuple[str, str]] = []
    rider_desc_items: list[_CargoLineItem] = []

    if eff_marks_on_rider:
        rider_desc_items.append(
            _CargoLineItem(
                kind="note_block",
                col_values={},
                full_lines=(
                    _apply_doc_casing("MARKS & NUMBERS:", typo.doc_caption_casing),
                    *marks_lines,
                ),
                fact_paths=tuple(marks_fps),
                prefer_rider=True,
                is_overflow=False,
            )
        )

    # Particulars are part of the carrier's form, never a line of goods or a rider.
    particulars = stationery.middle_particulars_clause
    if not particulars and render_options.get("cargo_boilerplate_hdr"):
        particulars = derive_sub_rng(seed, "particulars").choice(
            (
                "PARTICULARS FURNISHED BY SHIPPER",
                "PARTICULARS DECLARED BY SHIPPER - NOT VERIFIED",
                "SHIPPER'S LOAD, STOW AND COUNT",
                "SAID TO BE - PARTICULARS FURNISHED BY SHIPPER",
            )
        )
    if particulars and not stationery.preserve_exact_casing:
        particulars = _apply_doc_casing(particulars, typo.doc_caption_casing)

    hs_already_emitted = False
    origin_already_emitted = False
    g_orig = goods0.get("origin") if isinstance(goods0.get("origin"), Mapping) else None
    hs_codes_all = list(goods0.get("hsCodes") or [])

    def _chunk_hs_note_items(
        codes: Sequence[Any], *, prefer_rider_flag: bool
    ) -> list[_CargoLineItem]:
        """Chunk long HS code lists cleanly (4/line, <=3 lines per item) so 68+ HS codes fit."""
        items_hs: list[_CargoLineItem] = []
        hs_lbl = _apply_doc_casing("HS CODE(S)", typo.doc_caption_casing)
        per_chunk = 12
        for start in range(0, len(codes), per_chunk):
            chunk_codes = codes[start : start + per_chunk]
            lines_c: list[str] = []
            fps_c: list[tuple[str, str]] = []
            for row_off in range(0, len(chunk_codes), 4):
                sub = chunk_codes[row_off : row_off + 4]
                surfs = [_format_hs_surface(str(h), style=hs_style) for h in sub]
                prefix = f"{hs_lbl}: " if (start == 0 and row_off == 0) else "HS: "
                lines_c.append(prefix + ", ".join(surfs))
                for j, hs_s in enumerate(surfs):
                    fps_c.append((f"goodsItemDetails[0].hsCodes[{start + row_off + j}]", hs_s))
            items_hs.append(
                _CargoLineItem(
                    kind="note_block",
                    col_values={},
                    full_lines=tuple(lines_c),
                    fact_paths=tuple(fps_c),
                    prefer_rider=prefer_rider_flag,
                    is_overflow=False,
                )
            )
        return items_hs

    if raw_desc_txt:
        if eff_desc_on_rider_only:
            # Real-B/L mode: defer goods description completely to the continuation rider!
            if rng.random() >= 0.18:
                defer_phrase = rng.choice(
                    (
                        "AS PER ATTACHED LIST",
                        "SEE ATTACHED SHEET",
                        "DESCRIPTION OF GOODS AS PER ATTACHED STATEMENT",
                        "CARGO PARTICULARS CONTINUED ON ATTACHED SHEET",
                        "GOODS AS PER LIST ATTACHED",
                        "PLEASE SEE ATTACHED RIDER FOR CARGO DESCRIPTION",
                    )
                )
                desc_parts.append(_apply_doc_casing(defer_phrase, typo.doc_caption_casing))
            rider_desc_lines = [
                _apply_doc_casing("DESCRIPTION OF GOODS:", typo.doc_caption_casing),
                *raw_desc_txt.splitlines(),
            ]
            rider_desc_fps: list[tuple[str, str]] = [
                ("goodsItemDetails[0].description", raw_desc_txt)
            ]
            if len(hs_codes_all) <= 6:
                for hi, hs in enumerate(hs_codes_all):
                    hs_s = _format_hs_surface(str(hs), style=hs_style)
                    hs_lbl = _apply_doc_casing("HS CODE", typo.doc_caption_casing)
                    rider_desc_lines.append(f"{hs_lbl}: {hs_s}")
                    rider_desc_fps.append((f"goodsItemDetails[0].hsCodes[{hi}]", hs_s))
            rider_desc_items.append(
                _CargoLineItem(
                    kind="note_block",
                    col_values={},
                    full_lines=tuple(rider_desc_lines),
                    fact_paths=tuple(rider_desc_fps),
                    prefer_rider=True,
                    is_overflow=False,
                )
            )
            if len(hs_codes_all) > 6:
                rider_desc_items.extend(_chunk_hs_note_items(hs_codes_all, prefer_rider_flag=True))
            hs_already_emitted = True
        elif eff_desc_split_p0_rider and split_desc_pair is not None:
            part_p0, part_rider = split_desc_pair
            disjoint_out["goodsItemDetails[0].description"] = [part_p0, part_rider]
            desc_parts.append(part_p0)
            if rng.random() >= 0.20:
                desc_parts.append(
                    _apply_doc_casing(
                        rng.choice(
                            (
                                "--- CONTINUED ON ATTACHED SHEET ---",
                                "CONTINUED ON ATTACHED RIDER",
                                "CONT'D ON ATTACHED LIST",
                            )
                        ),
                        typo.doc_caption_casing,
                    )
                )
            desc_fps.append(("goodsItemDetails[0].description", part_p0))
            rider_desc_items.append(
                _CargoLineItem(
                    kind="note_block",
                    col_values={},
                    full_lines=(
                        _apply_doc_casing(
                            "DESCRIPTION OF GOODS (CONTINUED):", typo.doc_caption_casing
                        ),
                        *part_rider.splitlines(),
                    ),
                    fact_paths=(("goodsItemDetails[0].description", part_rider),),
                    prefer_rider=True,
                    is_overflow=False,
                )
            )
        else:
            d_lns = raw_desc_txt.splitlines()
            glued_pref_mode = str(render_options.get("desc_glued_prefix_mode") or "")
            glued_suff_mode = str(render_options.get("desc_glued_suffix_mode") or "")
            applied_glued_pref = False
            # Honor glued numeric prefixes (`12 BUNDLES OF <desc>`, `1X40'HC STC: 500 BAGS <desc>`)
            # ONLY when totals are not deferred late (never leaking packages ahead of containers!).
            if glued_pref_mode and pkg_surfaces and totals_placement_mode != "late_only":
                p0_surf = pkg_surfaces[0]
                pkg_rows0 = goods0.get("numberAndTypeOfPackages") or []
                if pkg_rows0 and pkg_rows0[0].get("packageFamily") is None:
                    d_lns[0] = f"{p0_surf} / {d_lns[0]}"
                    applied_glued_pref = True
                elif glued_pref_mode == "pkg_of":
                    d_lns[0] = f"{p0_surf} OF {d_lns[0]}"
                    applied_glued_pref = True
                elif glued_pref_mode == "pkg_with":
                    d_lns[0] = f"{p0_surf} WITH {d_lns[0]}"
                    applied_glued_pref = True
                elif glued_pref_mode == "ctr_stc_pkg":
                    if prepared_ctrs:
                        sz_c0 = prepared_ctrs[0].size_type_str or "40'HC"
                        d_lns[0] = (
                            f"{len(prepared_ctrs)}X{sz_c0} CONTAINER STC: {p0_surf} {d_lns[0]}"
                        )
                    else:
                        d_lns[0] = f"STC: {p0_surf} {d_lns[0]}"
                    applied_glued_pref = True
            if (not applied_glued_pref) and rng.random() < 0.22:
                lead_in = _apply_doc_casing(
                    rng.choice(_DESC_LEADIN_PHRASES), typo.doc_caption_casing
                )
                d_lns[0] = f"{lead_in}{d_lns[0]}"

            if glued_suff_mode == "hs_inline" and hs_codes_all:
                hs_joined = ", ".join(
                    _format_hs_surface(str(h), style=hs_style) for h in hs_codes_all
                )
                d_lns[-1] = f"{d_lns[-1]} HS:{hs_joined}"
                for hi, hs in enumerate(hs_codes_all):
                    desc_fps.append(
                        (
                            f"goodsItemDetails[0].hsCodes[{hi}]",
                            _format_hs_surface(str(hs), style=hs_style),
                        )
                    )
                hs_already_emitted = True
            elif glued_suff_mode == "origin_inline" and g_orig and g_orig.get("name"):
                d_lns[-1] = f"{d_lns[-1]} (ORIGIN: {g_orig['name']})"
                desc_fps.append(("goodsItemDetails[0].origin.name", str(g_orig["name"])))
                if not g_orig.get("identifier"):
                    origin_already_emitted = True

            desc_parts.append("\n".join(d_lns))
            desc_fps.append(("goodsItemDetails[0].description", raw_desc_txt))

    if eff_marks_in_desc_col:
        desc_parts.append(_apply_doc_casing("MARKS & NOS.:", typo.doc_caption_casing))
        desc_parts.extend(marks_lines)
        desc_fps.extend(marks_fps)

    if not hs_already_emitted:
        if len(hs_codes_all) <= 6:
            for hi, hs in enumerate(hs_codes_all):
                hs_s = _format_hs_surface(str(hs), style=hs_style)
                desc_parts.append(f"HS CODE: {hs_s}")
                desc_fps.append((f"goodsItemDetails[0].hsCodes[{hi}]", hs_s))
        else:
            # Split long HS schedules cleanly into bounded note items so 68-HS bills never stall!
            for hs_it in _chunk_hs_note_items(hs_codes_all, prefer_rider_flag=False):
                overflow_notes.append(("\n".join(hs_it.full_lines), list(hs_it.fact_paths), False))

    if g_orig is not None:
        if g_orig.get("name") and not origin_already_emitted:
            desc_parts.append(f"COUNTRY OF ORIGIN: {g_orig['name']}")
            desc_fps.append(("goodsItemDetails[0].origin.name", str(g_orig["name"])))
        if g_orig.get("identifier"):
            desc_parts.append(f"ORIGIN CODE: {g_orig['identifier']}")
            desc_fps.append(("goodsItemDetails[0].origin.identifier", str(g_orig["identifier"])))

    for di, dg in enumerate(goods0.get("dangerousGoods") or []):
        dg_path = f"goodsItemDetails[0].dangerousGoods[{di}]"
        dg_bits = [f"UN {dg['unNumber']}"] if dg.get("unNumber") else []
        hc_raw = str(dg.get("hazardCategory") or "").strip()
        if hc_raw:
            hc_disp = V30_DG_HC_MAP.get(hc_raw, hc_raw.replace("_", " "))
            dg_bits.append(f"IMDG CLASS {hc_disp}")
        sub_hcs = [
            V30_DG_HC_MAP.get(str(sh), str(sh).replace("_", " "))
            for sh in (dg.get("subsidiaryHazardCategories") or [])
        ]
        if sub_hcs:
            dg_bits.append(f"SUB {', '.join(sub_hcs)}")
        pg_raw = str(dg.get("packingGroupCategory") or "").strip()
        if pg_raw:
            pg_disp = _DG_PACKING_GROUP_MAP.get(pg_raw, pg_raw.replace("_", " "))
            dg_bits.append(f"PG {pg_disp}")
        if dg.get("properShippingName"):
            dg_bits.append(str(dg["properShippingName"]))
        if dg_bits:
            dg_ln = " ".join(dg_bits)
            desc_parts.append(dg_ln)
            if dg.get("unNumber"):
                desc_fps.append((f"{dg_path}.unNumber", dg_ln))
        if dg.get("flashPoint") is not None:
            flash_line = _format_flash_point(dg["flashPoint"]["temperature"])
            desc_parts.append(flash_line)
            desc_fps.append((f"{dg_path}.flashPoint.temperature.value", flash_line))
            desc_fps.append((f"{dg_path}.flashPoint.temperature.unit", flash_line))

    # Clerk-v4: Break 100% literal same-region `NET WEIGHT:` shortcut (Real-149: 27.9%!) while
    # preserving inline units & explicit net-weight cues across 4 authentic maritime styles!
    net_wt_style = "none"
    late_net_wt_item: _CargoLineItem | None = None
    if goods0.get("netWeight"):
        nw_s = _format_measure_consistent(goods0["netWeight"], doc_style, style=inline_meas_style)
        if nw_s:
            want_nw_rider = bool(render_options.get("net_wt_on_rider") and has_planned_riders)
            if want_nw_rider:
                net_wt_style = "rider"
                nw_lbl = rng.choice(("TOTAL NET WEIGHT:", "NET WT:", "N.W.:", "NET WEIGHT:"))
                rider_desc_items.append(
                    _CargoLineItem(
                        kind="note_block",
                        col_values={},
                        full_lines=(f"{nw_lbl} {nw_s}",),
                        fact_paths=(),
                        prefer_rider=True,
                        is_overflow=False,
                    )
                )
            else:
                nw_choices = (
                    ["inline_full", "inline_abbrev", "two_line", "after_ctrs"]
                    if prepared_ctrs
                    else ["inline_full", "inline_abbrev", "two_line"]
                )
                nw_weights = [0.26, 0.42, 0.22, 0.10] if prepared_ctrs else [0.28, 0.48, 0.24]
                net_wt_style = rng.choices(nw_choices, weights=nw_weights, k=1)[0]
                if net_wt_style == "inline_full":
                    nw_lbl = rng.choice(("NET WEIGHT:", "TOTAL NET WEIGHT:"))
                    desc_parts.append(f"{nw_lbl} {nw_s}")
                elif net_wt_style == "inline_abbrev":
                    nw_lbl = rng.choice(
                        ("N.W.:", "NW:", "NET WT:", "NET WT.:", "NET:", "NT. WT.:", "N/W:")
                    )
                    desc_parts.append(f"{nw_lbl} {nw_s}")
                elif net_wt_style == "two_line":
                    nw_hdr = _apply_doc_casing(
                        rng.choice(("NET WEIGHT", "NET WT", "N.W.")), typo.doc_caption_casing
                    )
                    desc_parts.append(f"{nw_hdr}\n{nw_s}")
                else:
                    nw_lbl = rng.choice(("N.W.:", "NET WT:", "NET WEIGHT:", "TOTAL NET WT:"))
                    late_net_wt_item = _CargoLineItem(
                        kind="note_block",
                        col_values={},
                        full_lines=(f"{nw_lbl} {nw_s}",),
                        fact_paths=(),
                        is_overflow=False,
                        is_totals_row=True,
                    )

    for hi_i, hi_s in enumerate(goods0.get("handlingInstructions") or []):
        h_clean = str(hi_s).strip()
        if h_clean:
            desc_parts.append(h_clean)
            desc_fps.append((f"goodsItemDetails[0].handlingInstructions[{hi_i}]", h_clean))

    # Optional realistic distractors (zero label contradiction; teaches negative discrimination!)
    exporter_country_rendered = False
    exp_ctry = str(render_options.get("exporter_country_distractor") or "").strip()
    if exp_ctry:
        exp_ctry_lbl = rng.choice(
            (
                "FOREIGN EXPORTER COUNTRY:",
                "EXPORTER COUNTRY:",
                "FOREIGN EXPORTER COUNTRY NAME:",
            )
        )
        desc_parts.append(f"{exp_ctry_lbl} {exp_ctry}")
        exporter_country_rendered = True
        exp_cc = str(render_options.get("exporter_country_code_distractor") or "").strip()
        if exp_cc:
            exp_cc_lbl = rng.choice(("FOREIGN EXPORTER COUNTRY CODE:", "EXPORTER COUNTRY CODE:"))
            desc_parts.append(f"{exp_cc_lbl} {exp_cc}")

    if render_options.get("acid_distractor"):
        desc_parts.append(f"ACID NO.: {render_options['acid_distractor']}")
    for np_ref in render_options.get("non_pid_reference_distractors") or []:
        np_s = str(np_ref).strip()
        if np_s:
            desc_parts.append(np_s)
    if render_options.get("demurrage_free_time_distractor"):
        desc_parts.append(str(render_options["demurrage_free_time_distractor"]))
    if render_options.get("cargo_freight_stamp"):
        if raw_frt_arr == "prepaid":
            desc_parts.append(
                rng.choices(
                    [
                        "FREIGHT PREPAID",
                        "Freight Prepaid",
                        "FREIGHT PREPAID / EXPRESS RELEASE",
                        "OCEAN FREIGHT PREPAID",
                    ],
                    weights=[0.52, 0.24, 0.14, 0.10],
                    k=1,
                )[0]
            )
        elif raw_frt_arr == "collect":
            desc_parts.append(
                rng.choices(
                    ["FREIGHT COLLECT", "Freight Collect", "OCEAN FREIGHT COLLECT"],
                    weights=[0.58, 0.28, 0.14],
                    k=1,
                )[0]
            )

    # Cargo-body party identifiers (ordered with realistic importer-first convention!)
    for fp, id_ln in cargo_pid_entries:
        desc_parts.append(id_ln)
        desc_fps.append((fp, id_ln))

    # The shipment declaration sets the default unit. Per-equipment exceptions
    # keep their own inline units. Without a declaration, use a unanimous unit.
    wt_units = {c.gross_unit for c in prepared_ctrs if c.gross_unit}
    vol_units = {c.vol_unit for c in prepared_ctrs if c.vol_unit}
    hdr_wt_unit = gw_unit0 or (next(iter(wt_units)) if len(wt_units) == 1 else "")
    hdr_vol_unit = vol_unit0 or (next(iter(vol_units)) if len(vol_units) == 1 else "")
    # Start from the carrier's Layer 1C `stationery.cargo_column_titles` (NEVER clobber them
    # with hardcoded fallbacks!), using an isolated sub-RNG so fallback pools never perturb `rng`.
    hdr_fb_rng = derive_sub_rng(seed, "cargo_hdr_fallback")
    fallback_cargo_titles: dict[str, str] = {
        "marks_and_container": hdr_fb_rng.choice(
            ("MARKS & NOS. / CONTAINER", "CONTAINER / SEAL", "MARKS & NUMBERS", "CNTR / SEAL NO.")
        ),
        "packages": hdr_fb_rng.choice(("NO. OF PKGS", "PACKAGES", "QTY / PKGS", "NO. OF PACKAGES")),
        "description": hdr_fb_rng.choice(
            ("DESCRIPTION OF GOODS", "PARTICULARS OF GOODS", "DESCRIPTION OF PACKAGES AND GOODS")
        ),
        "gross_weight": hdr_fb_rng.choice(("GROSS WEIGHT", "GROSS WT.", "WEIGHT")),
        "tare_weight": hdr_fb_rng.choice(("TARE WEIGHT", "TARE WT.", "TARE")),
        "measurement": hdr_fb_rng.choice(("MEASUREMENT", "GROSS MEASUREMENT")),
        "weight_and_measurement": hdr_fb_rng.choice(
            ("GROSS WT / MEAS", "WEIGHT & MEASUREMENT", "WT/MEAS")
        ),
    }
    cargo_hdr_unit_overrides = cargo_titles_with_units(
        {**fallback_cargo_titles, **stationery.cargo_column_titles},
        hdr_wt_unit,
        hdr_vol_unit,
        need_units=meas_style == "bare_under_hdr",
        inline_preferences=inline_unit_headings(stationery.profile_id),
    )

    # Populate secondary total summary / schedule band slots once containers are prepared
    if (
        "total_pkgs_or_ctrs_words" in cover_roles
        and "total_pkgs_or_ctrs_words" not in cover_slot_payloads
    ):
        if prepared_ctrs:
            tot_w = f"TOTAL: {len(prepared_ctrs)} CONTAINER(S) ONLY"
        elif pkg_surfaces:
            tot_w = f"SAY TOTAL: {pkg_surfaces[0]} ONLY"
        else:
            tot_w = ""
        if tot_w:
            cover_slot_payloads["total_pkgs_or_ctrs_words"] = (tot_w, [])
    if (
        "container_schedule_band" in cover_roles
        and "container_schedule_band" not in cover_slot_payloads
        and prepared_ctrs
    ):
        cover_slot_payloads["container_schedule_band"] = (
            f"TOTAL EQUIPMENT: {len(prepared_ctrs)} CONTAINER(S) - PARTICULARS AS DECLARED",
            [],
        )

    cover_has_pkg_col = bool(
        packet.cover.cargo_plan is not None
        and any(c.semantic_function == "packages" for c in packet.cover.cargo_plan.columns)
    )
    emit_totals_early = totals_placement_mode in ("early_only", "both_early_and_late")
    emit_totals_late = totals_placement_mode in ("late_only", "both_early_and_late")
    # For `singleton_row_only`, packages still appear early if nested (>=2 levels) or row lacks pkg
    singleton_needs_early_pkg = bool(
        totals_placement_mode == "singleton_row_only"
        and pkg_surfaces
        and (len(pkg_surfaces) >= 2 or not prepared_ctrs or not prepared_ctrs[0].pkg_str)
    )
    singleton_needs_early_vol = bool(
        totals_placement_mode == "singleton_row_only"
        and vol_str
        and (not prepared_ctrs or not prepared_ctrs[0].vol_str)
    )
    emit_pkg_early = emit_totals_early or singleton_needs_early_pkg

    cover_marks_lines: list[str] = (
        [] if (eff_marks_on_rider or eff_marks_in_desc_col) else list(marks_lines)
    )
    cover_marks_txt = "\n".join(cover_marks_lines)
    if eff_marks_on_rider and rng.random() >= 0.20:
        cover_marks_txt = _apply_doc_casing(
            rng.choice(("AS PER ATTACHED LIST", "MARKS PER ATTACHED SHEET", "SEE RIDER")),
            typo.doc_caption_casing,
        )
    cover_marks_fps = [] if (eff_marks_on_rider or eff_marks_in_desc_col) else list(marks_fps)

    # Wire `ctr_count_in_pkgs_col` (`1 X 40'HC` / `1 CTR` competing container-count cue before
    # package quantity — matching Real-149's 23/61 = 37.7% and Real-600's 161/329 = 48.9%!)
    ctr_count_cue = ""
    want_ctr_count_cue = bool(
        prepared_ctrs
        and (
            bool(render_options.get("ctr_count_in_pkgs_col"))
            or (len(prepared_ctrs) == 1 and len(pkg_surfaces) == 1 and rng.random() < 0.28)
        )
    )
    if want_ctr_count_cue:
        sz_tok = prepared_ctrs[0].compact_size_type_str or "40'HC"
        n_ct = len(prepared_ctrs)
        ctr_count_cue = rng.choice(
            (
                f"{n_ct} X {sz_tok}",
                f"{n_ct}X{sz_tok}",
                f"{n_ct} X {sz_tok} CTR",
                f"{n_ct} CONTAINER" if n_ct == 1 else f"{n_ct} CONTAINERS",
            )
        )

    early_pkg_txt = pkg_txt if emit_pkg_early else ""
    if ctr_count_cue:
        early_pkg_txt = f"{ctr_count_cue}\n{early_pkg_txt}" if early_pkg_txt else ctr_count_cue
    early_pkg_surfaces = pkg_surfaces if emit_pkg_early else []
    early_pkg_fps = pkg_fps if emit_pkg_early else []
    early_gw_str = gw_str if emit_totals_early else ""
    early_gw_bare = gw_bare_str if emit_totals_early else ""
    early_vol_str = vol_str if (emit_totals_early or singleton_needs_early_vol) else ""
    early_vol_bare = vol_bare_str if (emit_totals_early or singleton_needs_early_vol) else ""
    early_wt_cbm = "\n".join(p for p in (early_gw_str, early_vol_str) if p)

    desc_with_opt_pkg = (
        "\n".join(desc_parts)
        if (cover_has_pkg_col or not early_pkg_txt)
        else "\n".join((early_pkg_txt, *desc_parts))
    )
    narr_col_vals: dict[str, str] = {
        "marks_and_container": cover_marks_txt,
        "container_id": cover_marks_txt,
        "packages": early_pkg_txt if cover_has_pkg_col else "",
        "hm_flag": ("X" if goods0.get("dangerousGoods") else ""),
        "description": desc_with_opt_pkg,
        "gross_weight": early_gw_str,
        "measurement": early_vol_str,
        "weight_and_measurement": early_wt_cbm,
        "marks_packages_description": "\n".join(
            p for p in (cover_marks_txt, early_pkg_txt, "\n".join(desc_parts)) if p
        ),
    }
    # Vertical per-mark fallback lines (NEVER slash-join marks into a single dense string!)
    narr_marks_full: tuple[str, ...] = (
        (_apply_doc_casing("MARKS & NOS.:", typo.doc_caption_casing), *cover_marks_lines)
        if cover_marks_lines
        else ((cover_marks_txt,) if cover_marks_txt else ())
    )
    narr_full_lines = tuple(
        ln
        for ln in (
            *narr_marks_full,
            f"PACKAGES: {' ; '.join(early_pkg_surfaces)}" if early_pkg_surfaces else "",
            *desc_parts,
            "  ".join(
                p
                for p in (
                    f"GROSS WT: {early_gw_str}" if early_gw_str else "",
                    f"MEASUREMENT: {early_vol_str}" if early_vol_str else "",
                )
                if p
            ),
        )
        if ln
    )
    narr_fps = (*cover_marks_fps, *early_pkg_fps, *desc_fps)
    if narr_full_lines:
        cargo_queue.append(
            _CargoLineItem(
                kind="narrative_row",
                col_values=narr_col_vals,
                full_lines=narr_full_lines,
                fact_paths=narr_fps,
                atomic_cols=frozenset({"gross_weight", "measurement", "weight_and_measurement"}),
                bare_wt_str=early_gw_bare,
                bare_vol_str=early_vol_bare,
                wt_unit=gw_unit0 if emit_totals_early else "",
                vol_unit=vol_unit0 if emit_totals_early else "",
            )
        )

    # Late totals row placed AFTER all container schedule rows when `late_only` or `both`!
    late_totals_items: list[_CargoLineItem] = []
    if emit_totals_late and has_ship_totals:
        tot_lbl_col = (
            f"TOTAL ({len(prepared_ctrs)} CTRS)"
            if (prepared_ctrs and rng.random() < 0.55)
            else "TOTAL:"
        )
        tot_pkg_lbl_full = (
            f"TOTAL PACKAGES: {' ; '.join(pkg_surfaces)}"
            if (pkg_surfaces and any(ch.isdigit() for ch in pkg_surfaces[0]))
            else (f"PACKAGES: {' ; '.join(pkg_surfaces)}" if pkg_surfaces else "")
        )
        tot_full_bits = [
            p
            for p in (
                f"TOTAL ({len(prepared_ctrs)} CONTAINERS)" if prepared_ctrs else "TOTAL",
                tot_pkg_lbl_full,
                f"GROSS WT: {gw_str}" if gw_str else "",
                f"MEASUREMENT: {vol_str}" if vol_str else "",
            )
            if p
        ]
        tot_fps = tuple(pkg_fps) if totals_placement_mode == "late_only" else ()
        use_col_totals_row = rng.random() < 0.65
        if use_col_totals_row:
            tot_col_vals: dict[str, str] = {
                "marks_and_container": tot_lbl_col,
                "container_id": tot_lbl_col,
                "packages": pkg_txt if cover_has_pkg_col else "",
                "description": "" if cover_has_pkg_col else pkg_txt,
                "gross_weight": gw_str,
                "measurement": vol_str,
                "weight_and_measurement": wt_cbm_str,
                "marks_packages_description": "  ".join(p for p in (tot_lbl_col, pkg_txt) if p),
            }
            late_totals_items.append(
                _CargoLineItem(
                    kind="narrative_row",
                    col_values=tot_col_vals,
                    full_lines=("  |  ".join(tot_full_bits),),
                    fact_paths=tot_fps,
                    atomic_cols=frozenset(
                        {"gross_weight", "measurement", "weight_and_measurement"}
                    ),
                    is_totals_row=True,
                    bare_wt_str=gw_bare_str,
                    bare_vol_str=vol_bare_str,
                    wt_unit=gw_unit0,
                    vol_unit=vol_unit0,
                )
            )
        else:
            late_totals_items.append(
                _CargoLineItem(
                    kind="note_block",
                    col_values={},
                    full_lines=("  |  ".join(tot_full_bits),),
                    fact_paths=tot_fps,
                    is_totals_row=True,
                )
            )
    if late_net_wt_item is not None:
        late_totals_items.append(late_net_wt_item)

    # Additional goods items if ever present (>1 goods item)
    for gi in range(1, len(goods_list)):
        g_ex = goods_list[gi]
        ex_lines: list[str] = []
        ex_fps: list[tuple[str, str]] = []
        if g_ex.get("description"):
            ex_lines.append(str(g_ex["description"]).strip())
            ex_fps.append((f"goodsItemDetails[{gi}].description", str(g_ex["description"]).strip()))
        for hi, hs in enumerate(g_ex.get("hsCodes") or []):
            ex_lines.append(f"HS CODE: {_format_hs_surface(str(hs), style=hs_style)}")
            ex_fps.append((f"goodsItemDetails[{gi}].hsCodes[{hi}]", str(hs)))
        for mi, mk in enumerate(g_ex.get("marksAndNumbers") or []):
            ex_lines.append(f"MARKS: {mk}")
            ex_fps.append((f"goodsItemDetails[{gi}].marksAndNumbers[{mi}]", str(mk)))
        for hi_i, hi_s in enumerate(g_ex.get("handlingInstructions") or []):
            ex_lines.append(str(hi_s))
            ex_fps.append((f"goodsItemDetails[{gi}].handlingInstructions[{hi_i}]", str(hi_s)))
        if ex_lines:
            cargo_queue.append(
                _CargoLineItem(
                    kind="note_block",
                    col_values={},
                    full_lines=tuple(ex_lines),
                    fact_paths=tuple(ex_fps),
                )
            )

    # Append container schedule rows to cargo_queue, followed by any late totals rows!
    ctr_items_all: list[_CargoLineItem] = [_cargo_row_to_item(crow) for crow in prepared_ctrs]
    cargo_queue.extend(ctr_items_all)
    if late_totals_items:
        cargo_queue.extend(late_totals_items)
    if render_options.get("same_page_ctr_repeat") and prepared_ctrs and len(prepared_ctrs) <= 4:
        rep_ids = ", ".join(c.eq_id_surface for c in prepared_ctrs[:2])
        cargo_queue.append(
            _CargoLineItem(
                kind="note_block",
                col_values={},
                full_lines=(
                    f"{_apply_doc_casing('CONTAINER SUMMARY', typo.doc_caption_casing)}: {rep_ids}",
                ),
                fact_paths=(),
                is_overflow=False,
            )
        )

    # 3c. Explicit overflow notes (unslotted route/ref/party items) + rider-routed PIDs & desc
    rider_queue: list[_CargoLineItem] = [*rider_desc_items]
    for txt, fps, pref_r in overflow_notes:
        item_n = _CargoLineItem(
            kind="note_block",
            col_values={},
            full_lines=tuple(txt.split("\n")),
            fact_paths=tuple(fps),
            prefer_rider=pref_r,
            is_overflow=True,
        )
        if pref_r and has_planned_riders:
            rider_queue.append(item_n)
        else:
            cargo_queue.append(item_n)

    for fp, id_ln in rider_pid_entries:
        rider_queue.append(
            _CargoLineItem(
                kind="note_block",
                col_values={},
                full_lines=tuple(id_ln.split("\n")),
                fact_paths=((fp, id_ln),),
                prefer_rider=True,
                is_overflow=False,
            )
        )

    # 4. Helper to render ONE page cleanly (pure w.r.t. mentions & deferred `PAGE k OF N` slots!).
    # Cover retries replace their own receipts. Unused rider attempts are excluded at export.
    table_receipts: dict[str, dict[str, Any]] = {}
    delivered_freight_plan = packet.cover.freight_plan

    def _render_single_page(
        bp: RenderPageBlueprint,
        page_index: int,
        page_cargo_items: list[_CargoLineItem],
        *,
        is_cover: bool,
        allow_cover_overflow_out: list[_CargoLineItem],
        has_more_pages_hint: bool,
        page_rng_salt: int = 0,
    ) -> tuple[
        VectorPageSpec,
        VectorPageSpec,
        list[_CargoLineItem],
        list[FactMention],
        list[tuple[str, BoxTuple, float, bool]],
    ]:
        nonlocal delivered_freight_plan
        receipt: dict[str, Any] = {}
        table_receipts[bp.page_id] = receipt
        if is_cover and paper is not None:
            print_decisions.clear()
        # A retry changes the overlay. It cannot change the preprinted form.
        form_salt = 0 if is_cover else page_rng_salt
        p_rng = derive_sub_rng(seed, "page_chrome", page_index, form_salt)
        p_rng_legal = derive_sub_rng(seed, "page_legal", page_index, form_salt)
        entry_rng = derive_sub_rng(seed, "page_entry", page_index, page_rng_salt)
        p_rng_freight = derive_sub_rng(seed, "page_freight", page_index, 0)
        p_rng_cargo = derive_sub_rng(seed, "page_cargo", page_index, page_rng_salt)
        aspect = max(0.50, min(1.50, bp.aspect_ratio))
        page_h_pt = page_width_pt / aspect
        border_weight: BorderWeight = "none" if bp.form_style == "borderless_overlay" else "thin"
        stroke_rgb = (0.18, 0.18, 0.18)
        caption_rgb = (0.12, 0.12, 0.12)
        entry_rgb = (0.04, 0.04, 0.04)

        rects: list[VectorRect] = []
        rules: list[VectorRule] = []
        row_rules: list[VectorRule] = []
        printed_particulars = False
        notices = _page_notices(
            stationery,
            derive_sub_rng(seed, "page_notices", page_index, form_salt),
            cover=is_cover,
        )
        blank_lines: list[VectorTextLine] = []
        clerk_lines: list[VectorTextLine] = []
        page_mentions: list[FactMention] = []
        page_num_slots: list[tuple[str, BoxTuple, float, bool]] = []
        deferred_spill_ptrs: list[tuple[str, BoxTuple, set[str]]] = []

        if use_single_owner_strokes:
            rules.extend(
                resolve_page_border_segments(
                    bp.regions,
                    frame=bp.frame,
                    form_style=bp.form_style,
                    has_freight_grid=bp.has_freight_grid,
                    border_weight=border_weight,
                    stroke_rgb=stroke_rgb,
                    page_role=bp.page_role,
                )
            )

        pad_x_pt = 2.4
        pad_y_pt = 1.6
        optical_cap_gap_pt = 1.2
        pad_x = pad_x_pt / page_width_pt
        pad_y = pad_y_pt / page_h_pt

        primary = primary_cargo_region(bp.regions)
        primary_cargo_id = primary.region_id if primary is not None else None
        freight_grid_id: str | None = None
        if is_cover and bp.has_freight_grid:
            if bp.freight_plan is None:
                raise ValueError(f"{bp.page_id}: freight grid lacks a plan")
            fr_owner = freight_grid_owner(
                bp.regions, plan=bp.freight_plan, physical_contract=use_single_owner_strokes
            )
            if fr_owner is None:
                raise ValueError(f"{bp.page_id}: no matching freight grid owner")
            freight_grid_id = fr_owner.region_id

        consumed_cover_roles: set[str] = set()
        used_page_captions: set[str] = set()
        role_seen_counts: dict[str, int] = {}
        cargo_overflow: list[_CargoLineItem] = list(page_cargo_items)
        printed_cargo_titles: dict[str, str] = {}
        deferred_cargo_reg: RenderRegionSpec | None = None

        # Pre-generate shuffled dense/medium T&C articles once for `legal_terms` pages
        tc_is_dense = bool(bp.page_role == "legal_terms" and p_rng_legal.random() < 0.58)
        tc_articles_page = (
            _build_dense_tc_paragraphs(p_rng_legal, dense=tc_is_dense)
            if bp.page_role == "legal_terms"
            else []
        )
        tc_fs_page = (
            p_rng_legal.uniform(4.95, 5.45) if tc_is_dense else p_rng_legal.uniform(5.55, 6.20)
        )

        # First pass: draw rects, static headers/titles, and all non-cargo compartments
        for reg in bp.regions:
            x1, y1, x2, y2 = reg.box
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 1e-4 or bh <= 1e-4:
                continue

            seen_n = role_seen_counts.get(reg.role, 0)
            role_seen_counts[reg.role] = seen_n + 1

            if use_single_owner_strokes:
                rects.append(
                    VectorRect(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        borders=RegionBorders(top="none", right="none", bottom="none", left="none"),
                        stroke_rgb=stroke_rgb,
                        region_id=reg.region_id,
                    )
                )
            else:
                b_left, b_top, b_right, b_bot = reg.borders
                if (
                    reg.role in ("legal_prose", "other_static_box")
                    and y1 > 0.88
                    and bh < 0.025
                    and (int(b_left) + int(b_top) + int(b_right) + int(b_bot)) < 4
                ):
                    b_left = b_top = b_right = b_bot = False
                rects.append(
                    VectorRect(
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        borders=RegionBorders(
                            top=border_weight if b_top else "none",
                            right=border_weight if b_right else "none",
                            bottom=border_weight if b_bot else "none",
                            left=border_weight if b_left else "none",
                        ),
                        stroke_rgb=stroke_rgb,
                        region_id=reg.region_id,
                    )
                )

            # Static brand / title / legal / headers
            if reg.role == "brand_logo":
                # Respect `carrier_placement_style == "signature_only"` & emit at most ONCE/cover!
                if (
                    not carrier.is_unbranded
                    and carrier.short_brand
                    and carrier_placement_style != "signature_only"
                    and (not is_cover or "brand_logo" not in consumed_cover_roles)
                ):
                    ok_bl = _emit_static_centered(
                        blank_lines,
                        carrier.short_brand,
                        reg.box,
                        page_width_pt,
                        page_h_pt,
                        carrier.caption_bold_font,
                        max_fs=typo.brand_max_fs,
                        color_rgb=carrier.accent_rgb,
                        region_id=reg.region_id,
                    )
                    if ok_bl and is_cover:
                        consumed_cover_roles.add("brand_logo")
                        if carrier.short_brand == carrier.carrier_name:
                            page_mentions.append(
                                FactMention(
                                    "transport.carrierName",
                                    carrier.short_brand,
                                    page_index,
                                    reg.region_id,
                                    reg.role,
                                )
                            )
                continue

            if reg.role == "document_title":
                title_txt = _document_title_for_r35(
                    target, bp.page_role, p_rng, wide_box=(bw >= 0.36)
                )
                sub_txt = (stationery.title_subtitle or "").strip() if is_cover else ""
                if sub_txt and (bh * page_h_pt) >= 25.0:
                    split_y = y1 + bh * 0.62
                    sub_max_fs = min(6.4, max(4.8, (bh * 0.36 * page_h_pt) * 0.72))
                    _emit_static_centered(
                        blank_lines,
                        title_txt,
                        (x1, y1, x2, split_y),
                        page_width_pt,
                        page_h_pt,
                        carrier.caption_bold_font,
                        max_fs=typo.title_max_fs,
                        color_rgb=caption_rgb,
                        region_id=reg.region_id,
                    )
                    _emit_static_centered(
                        blank_lines,
                        sub_txt,
                        (x1, split_y, x2, y2),
                        page_width_pt,
                        page_h_pt,
                        carrier.caption_font,
                        max_fs=sub_max_fs,
                        color_rgb=(0.24, 0.24, 0.24),
                        region_id=reg.region_id,
                    )
                else:
                    _emit_static_centered(
                        blank_lines,
                        title_txt,
                        reg.box,
                        page_width_pt,
                        page_h_pt,
                        carrier.caption_bold_font,
                        max_fs=typo.title_max_fs,
                        color_rgb=caption_rgb,
                        region_id=reg.region_id,
                    )
                continue

            if reg.role == "carrier_header_info":
                if (
                    not carrier.is_unbranded
                    and carrier.carrier_name
                    and carrier_placement_style != "signature_only"
                    and "carrier_header_info" not in consumed_cover_roles
                ):
                    consumed_cover_roles.add("carrier_header_info")
                    # `brand_logo_plus_sig_legal` shows short brand at top, legal entity in footer
                    top_c_label = (
                        carrier.short_brand
                        if (
                            carrier_placement_style == "brand_logo_plus_sig_legal"
                            and carrier.short_brand
                        )
                        else carrier.carrier_name
                    )
                    hdr_parts = [
                        p
                        for p in (top_c_label, carrier.hq_line1, carrier.hq_line2)
                        if p and p.strip()
                    ]
                    hx1 = x1 + pad_x
                    hy1 = y1 + pad_y
                    hx2 = x2 - pad_x
                    hy2 = y2 - pad_y
                    ok_h, h_ls, _ = _render_box_text_lines(
                        "\n".join(hdr_parts),
                        (hx1, hy1, hx2, hy2),
                        page_width_pt,
                        page_h_pt,
                        carrier.caption_font,
                        bold_first_line_font=carrier.caption_bold_font,
                        nom_fs=min(8.2, typo.entry_nom_fs * 0.94),
                        min_fs=4.6,
                        line_pitch_mult=typo.line_pitch_mult,
                        color_rgb=caption_rgb,
                        region_id=reg.region_id,
                    )
                    if not ok_h:
                        ok_h, h_ls, _ = _render_box_text_lines(
                            top_c_label,
                            (hx1, hy1, hx2, hy2),
                            page_width_pt,
                            page_h_pt,
                            carrier.caption_bold_font,
                            nom_fs=min(7.8, typo.entry_nom_fs * 0.90),
                            min_fs=4.6,
                            color_rgb=caption_rgb,
                            region_id=reg.region_id,
                        )
                    if ok_h:
                        blank_lines.extend(h_ls)
                        if is_cover and top_c_label == carrier.carrier_name:
                            page_mentions.append(
                                FactMention(
                                    "transport.carrierName",
                                    carrier.carrier_name,
                                    page_index,
                                    reg.region_id,
                                    reg.role,
                                )
                            )
                continue

            if reg.role in (
                "legal_prose",
                "legal_col_1",
                "legal_col_2",
                "legal_col_3",
                "other_static_box",
            ):
                page_roles_set = {r.role for r in bp.regions}
                box_area_pt2 = (bw * page_width_pt) * (bh * page_h_pt)
                if bp.page_role == "legal_terms" and (
                    reg.role.startswith("legal_col_") or reg.role == "legal_prose"
                ):
                    if reg.role.startswith("legal_col_"):
                        col_idx = int(reg.role[-1]) - 1
                        n_lcols = max(
                            1,
                            sum(
                                1
                                for c in ("legal_col_1", "legal_col_2", "legal_col_3")
                                if c in page_roles_set
                            ),
                        )
                        per_col = max(1, math.ceil(len(tc_articles_page) / n_lcols))
                        sub_arts = tc_articles_page[col_idx * per_col : (col_idx + 1) * per_col]
                        if not sub_arts:
                            sub_arts = list(_LEGAL_TERMS_PARAS[col_idx * 10 : (col_idx + 1) * 10])
                        _emit_static_block(
                            blank_lines,
                            "\n".join(sub_arts),
                            reg.box,
                            page_width_pt,
                            page_h_pt,
                            carrier.caption_font,
                            nom_fs=tc_fs_page,
                            min_fs=max(4.35, tc_fs_page - 0.25),
                            color_rgb=(0.20, 0.20, 0.20),
                            region_id=reg.region_id,
                        )
                    elif bw >= 0.65:
                        # Split single wide `legal_prose` page into 2 or 3 crisp newspaper columns!
                        n_sub = 3 if (tc_is_dense and p_rng.random() < 0.50) else 2
                        gap_x = 8.0 / page_width_pt
                        sub_w = (bw - gap_x * (n_sub - 1)) / n_sub
                        per_col = max(1, math.ceil(len(tc_articles_page) / n_sub))
                        for sc in range(n_sub):
                            sx1 = x1 + sc * (sub_w + gap_x)
                            sx2 = sx1 + sub_w
                            sub_arts = tc_articles_page[sc * per_col : (sc + 1) * per_col]
                            if not sub_arts:
                                continue
                            _emit_static_block(
                                blank_lines,
                                "\n".join(sub_arts),
                                (sx1, y1, sx2, y2),
                                page_width_pt,
                                page_h_pt,
                                carrier.caption_font,
                                nom_fs=tc_fs_page,
                                min_fs=max(4.35, tc_fs_page - 0.25),
                                color_rgb=(0.20, 0.20, 0.20),
                                region_id=reg.region_id,
                            )
                    else:
                        _emit_static_block(
                            blank_lines,
                            "\n".join(tc_articles_page or _LEGAL_TERMS_PARAS),
                            reg.box,
                            page_width_pt,
                            page_h_pt,
                            carrier.caption_font,
                            nom_fs=tc_fs_page,
                            min_fs=max(4.35, tc_fs_page - 0.25),
                            color_rgb=(0.20, 0.20, 0.20),
                            region_id=reg.region_id,
                        )
                    continue
                # Named columns and independent cells spend the same notice inventory.
                co_office_lines = [
                    str(x).strip()
                    for x in (render_options.get("carrier_office_distractor_lines") or [])
                    if str(x).strip()
                ]
                co_office_cap = str(
                    render_options.get("carrier_office_distractor_cap") or ""
                ).strip()
                if (
                    is_cover
                    and reg.role == "other_static_box"
                    and (not carrier.is_unbranded)
                    and co_office_lines
                    and "carrier_office_distractor" not in consumed_cover_roles
                    and box_area_pt2 >= 2600.0
                ):
                    consumed_cover_roles.add("carrier_office_distractor")
                    office_txt = "\n".join(
                        ([co_office_cap] if co_office_cap else []) + co_office_lines
                    )
                    _emit_static_block(
                        blank_lines,
                        office_txt,
                        reg.box,
                        page_width_pt,
                        page_h_pt,
                        carrier.caption_font,
                        nom_fs=max(5.2, typo.caption_nom_fs),
                        min_fs=4.6,
                        color_rgb=(0.20, 0.20, 0.20),
                        region_id=reg.region_id,
                    )
                    continue

                columns = 2 if bw >= 0.54 and bh >= 0.068 and p_rng_legal.random() < 0.48 else 1
                blank_lines.extend(
                    _fill_notice_box(
                        notices,
                        reg,
                        page_width_pt,
                        page_h_pt,
                        carrier.caption_font,
                        max(5.9, typo.legal_nom_fs),
                        dense=bool(is_cover and render_options.get("dense_p0_legal", True)),
                        columns=columns,
                    )
                )
                continue

            if reg.role == "cargo_header":
                if bp.cargo_plan is not None:
                    if cargo_header_covers_plan(bp.cargo_plan, reg.box, page_width_pt):
                        hdr_y1 = y1
                        # Only reserve a title band when the actual words fit in it.
                        if (bh * page_h_pt) >= 30.0 and is_cover and particulars:
                            banner_h = 9.5 / page_h_pt
                            printed_particulars = _emit_static_centered(
                                blank_lines,
                                particulars,
                                (x1, y1, x2, y1 + banner_h),
                                page_width_pt,
                                page_h_pt,
                                carrier.caption_bold_font,
                                max_fs=min(6.4, typo.table_hdr_fs),
                                color_rgb=caption_rgb,
                                region_id=reg.region_id,
                            )
                            if printed_particulars:
                                hdr_y1 = y1 + banner_h
                                if border_weight != "none":
                                    rules.append(
                                        VectorRule(
                                            x1=x1,
                                            y1=hdr_y1,
                                            x2=x2,
                                            y2=hdr_y1,
                                            weight="hairline",
                                            color_rgb=stroke_rgb,
                                        )
                                    )
                        hdr_tf = (
                            None
                            if stationery.preserve_exact_casing
                            else (lambda s: _apply_doc_casing(s, typo.doc_caption_casing))
                        )
                        emitted_titles = _emit_table_header_row(
                            blank_lines,
                            rules,
                            bp.cargo_plan,
                            hdr_y1,
                            y2,
                            page_width_pt,
                            page_h_pt,
                            carrier.caption_bold_font,
                            caption_rgb,
                            border_weight,
                            stroke_rgb,
                            reg.region_id,
                            title_overrides=cargo_hdr_unit_overrides,
                            # Real cover cargo headers commonly share the ordinary
                            # heading em. The table fitter retains its own limits.
                            nom_fs=(
                                paper.size_pt
                                if paper is not None and is_cover
                                else typo.table_hdr_fs
                            ),
                            title_transform=hdr_tf,
                            clip_x=(x1, x2),
                        )
                        missing = [
                            c.semantic_function for c in bp.cargo_plan.columns
                            if c.semantic_function not in emitted_titles
                        ]
                        if missing:
                            raise ValueError(f"{bp.page_id}: unprintable cargo headers {missing}")
                        printed_cargo_titles = emitted_titles
                        receipt["cargo_header_id"] = reg.region_id
                        receipt["cargo_titles"] = printed_cargo_titles
                    else:
                        receipt.setdefault("unbound_cargo_headers", []).append(reg.region_id)
                continue

            if reg.role == "container_header":
                ctr_hdr_txt = stationery.caption_for_role("container_header", None)
                if not ctr_hdr_txt:
                    cc_map = stationery.cargo_column_titles
                    ctr_parts = [
                        cc_map.get("container_id") or "CONTAINER NO.",
                        cc_map.get("seal_number") or "SEAL NO.",
                        "SIZE / TYPE" if typo.doc_caption_casing == "upper" else "Size / Type",
                        cc_map.get("gross_weight") or "GROSS WEIGHT",
                        cc_map.get("measurement") or "MEASUREMENT",
                    ]
                    ctr_hdr_txt = " / ".join(ctr_parts)
                if not stationery.preserve_exact_casing:
                    ctr_hdr_txt = _apply_doc_casing(ctr_hdr_txt, typo.doc_caption_casing)
                _emit_static_centered(
                    blank_lines,
                    ctr_hdr_txt,
                    reg.box,
                    page_width_pt,
                    page_h_pt,
                    carrier.caption_bold_font,
                    max_fs=typo.table_hdr_fs,
                    color_rgb=caption_rgb,
                    region_id=reg.region_id,
                )
                continue

            if reg.role == "cargo_canvas":
                if reg.region_id == primary_cargo_id:
                    deferred_cargo_reg = reg
                continue

            # Freight monetary grid on cover
            if reg.region_id == freight_grid_id and bp.freight_plan is not None:
                ledger = _build_r35_freight_rows(target, p_rng_freight)
                reservation = (
                    () if ledger else _build_r35_freight_rows(
                        target, p_rng_freight, reserve_only=True
                    )
                )
                layout = plan_freight_layout(
                    bp.freight_plan,
                    ledger,
                    reservation=reservation,
                    page_width_pt=page_width_pt,
                    page_height_pt=page_h_pt,
                    height_pt=bh * page_h_pt,
                    nominal_font_pt=typo.freight_nom_fs,
                    entry_font=carrier.entry_font,
                    caption_font=carrier.caption_bold_font,
                )
                fplan = delivered_freight_plan = layout.plan
                hdr_h = layout.header_height_pt / page_h_pt
                freight_titles = _emit_table_header_row(
                    blank_lines,
                    rules,
                    fplan,
                    y1,
                    y1 + hdr_h,
                    page_width_pt,
                    page_h_pt,
                    carrier.caption_bold_font,
                    caption_rgb,
                    border_weight,
                    stroke_rgb,
                    reg.region_id,
                    title_overrides=stationery.freight_column_titles,
                    nom_fs=typo.table_hdr_fs,
                    title_transform=(
                        None
                        if stationery.preserve_exact_casing
                        else (lambda s: _apply_doc_casing(s, typo.doc_caption_casing))
                    ),
                    clip_x=(x1, x2),
                )
                if border_weight != "none":
                    rules.append(
                        VectorRule(
                            x1=x1,
                            y1=y1 + hdr_h,
                            x2=x2,
                            y2=y1 + hdr_h,
                            weight=border_weight,
                            color_rgb=stroke_rgb,
                        )
                    )
                    for col in fplan.columns[1:]:
                        if col.body_divider_left:
                            rules.append(
                                VectorRule(
                                    x1=col.x_left,
                                    y1=y1 + hdr_h,
                                    x2=col.x_left,
                                    y2=y2,
                                    weight=border_weight,
                                    color_rgb=stroke_rgb,
                                )
                            )
                if any(c.semantic_function not in freight_titles for c in fplan.columns):
                    raise ValueError(f"{bp.page_id}: freight grid heading missing")
                entry_lines = freight_entry_lines(
                    layout,
                    box=reg.box,
                    region_id=reg.region_id,
                    page_width_pt=page_width_pt,
                    page_height_pt=page_h_pt,
                    entry_font=carrier.entry_font,
                    color_rgb=entry_rgb,
                )
                clerk_lines.extend(entry_lines)
                receipt["freight"] = {
                    "region_id": reg.region_id,
                    "titles": freight_titles,
                    "reallocated": bp.freight_plan != fplan,
                    "side_padding_pt": layout.side_padding_pt,
                    "disclosure": layout.disclosure,
                    "source_codes": [row.code for row in ledger],
                    "printed_codes": [row.code for row in layout.rows],
                    "cells": len(entry_lines),
                }
                continue

            # Standard compartment caption (occurrence-id override > signature > stationery)
            is_empty_da_slot = (
                is_cover
                and reg.role == "delivery_agent"
                and "delivery_agent" not in cover_slot_payloads
                and reg.region_id not in cover_slot_payloads_by_id
            )
            # The compact check also applies to signature and role overrides.
            want_compact_cap = (
                (bw * page_width_pt) < 118.0
                or (bh * page_h_pt) < 24.0
                or reg.caption_placement == "beside"
            )
            if is_cover and reg.region_id in cover_caption_override_by_id:
                caption_txt = _apply_doc_casing(
                    cover_caption_override_by_id[reg.region_id], typo.doc_caption_casing
                )
            elif is_empty_da_slot and p_rng.random() < 0.86:
                caption_txt = None
            elif is_cover and reg.role == "signature" and signature_caption_override is not None:
                caption_txt = signature_caption_override
            else:
                caption_txt = _select_caption(
                    reg.role,
                    p_rng,
                    role_seen_count=seen_n,
                    use_numbered=(is_cover and typo.use_numbered_captions),
                    doc_casing=typo.doc_caption_casing,
                    used_captions=used_page_captions,
                    stationery=stationery,
                    region_id=reg.region_id if is_cover else None,
                    compact=want_compact_cap,
                )
            has_caption = (
                caption_txt is not None
                and reg.static_chrome_kind != "none"
                and reg.caption_placement != "none"
            )
            entry_x1 = x1 + pad_x
            entry_y1 = y1 + pad_y
            entry_x2 = x2 - pad_x
            entry_y2 = y2 - pad_y
            drew_caption_text = ""
            drew_caption_has_page_word = False
            drew_sig_override_ok = False

            if has_caption and caption_txt is not None:
                box_h_pt = bh * page_h_pt
                box_w_pt = bw * page_width_pt
                cap_font = carrier.caption_bold_font if typo.bold_captions else carrier.caption_font
                # Keep the existing draw in both arms to isolate typography from
                # subsequent stationery wording and presentation choices.
                max_cap_inset = min(3.2, max(1.4, (box_h_pt - 16.0) * 0.14))
                cap_top_pt = p_rng.uniform(1.3, max_cap_inset) if max_cap_inset > 1.4 else pad_y_pt
                caption_print = (
                    paper
                    if is_cover and paper is not None and reg.role in COVER_CAPTION_ROLES
                    else None
                )
                centered = caption_print is not None and reg.role in caption_print.centered
                cap_top_y = y1 + cap_top_pt / page_h_pt

                # Authentic `beside` inline caption-value placement on wide shallow single-line
                # boxes — NEVER beside on `movement_or_service_type` (avoids same-region CY/CY!)
                want_beside = (
                    (reg.role != "movement_or_service_type")
                    and (reg.role != "signature")
                    and (
                        reg.caption_placement == "beside"
                        or (
                            is_cover
                            and reg.role in _BESIDE_CAPTION_ROLES
                            and box_w_pt >= 122.0
                            and box_h_pt <= 38.0
                            and p_rng.random() < typo.beside_cap_prob
                        )
                    )
                )
                drew_beside = False
                # An explicit inline cell retains its own geometry. A random
                # above-to-inline conversion must not replace a centered heading.
                if centered and reg.caption_placement == "above":
                    want_beside = False
                if want_beside and box_w_pt >= 90.0:
                    if caption_print is not None:
                        # Keep a beside label in the same edition type as the above
                        # headings, subject to the existing single-line height limit.
                        fs_c = max(4.6, min(caption_print.size_pt, box_h_pt * 0.56))
                    else:
                        fs_c = calibrate_font_size_pt(
                            min(
                                box_h_pt * 0.56,
                                max(typo.caption_nom_fs, reg.caption_h_norm * page_h_pt),
                            ),
                            cap_font,
                            min_pt=max(5.4, typo.caption_nom_fs - 0.8),
                            max_pt=typo.caption_max_fs,
                        )
                    fs_c = round(fs_c, 2)
                    cap_draw_b = caption_txt
                    cap_nat_w = estimate_text_width_pt(cap_draw_b, cap_font, fs_c)
                    cap_w_pt = min(box_w_pt * 0.42, cap_nat_w + 3.0)
                    tz_c = fit_horizontal_scale_tz(cap_w_pt - 2.0, cap_nat_w)
                    if tz_c < 78.0 and not want_compact_cap:
                        short_cand = _select_caption(
                            reg.role,
                            p_rng,
                            role_seen_count=seen_n,
                            use_numbered=(is_cover and typo.use_numbered_captions),
                            doc_casing=typo.doc_caption_casing,
                            used_captions=None,
                            stationery=stationery,
                            region_id=reg.region_id if is_cover else None,
                            compact=True,
                        )
                        if short_cand and short_cand != cap_draw_b:
                            sc_nat_w = estimate_text_width_pt(short_cand, cap_font, fs_c)
                            sc_w_pt = min(box_w_pt * 0.42, sc_nat_w + 3.0)
                            sc_tz = fit_horizontal_scale_tz(sc_w_pt - 2.0, sc_nat_w)
                            if sc_tz > tz_c:
                                cap_draw_b = short_cand
                                cap_nat_w = sc_nat_w
                                cap_w_pt = sc_w_pt
                                tz_c = sc_tz
                    if tz_c < 72.0 and " / " in cap_draw_b:
                        cap_draw_b = cap_draw_b.split(" / ", 1)[0].strip()
                        cap_nat_w = estimate_text_width_pt(cap_draw_b, cap_font, fs_c)
                        cap_w_pt = min(box_w_pt * 0.42, cap_nat_w + 3.0)
                        tz_c = fit_horizontal_scale_tz(cap_w_pt - 2.0, cap_nat_w)
                    cap_h_pt = fs_c * 1.05
                    cand_entry_x1 = x1 + pad_x + (cap_w_pt + 3.5) / page_width_pt
                    rem_w_pt = (entry_x2 - cand_entry_x1) * page_width_pt
                    # Check prospective cover payload fits inside reduced width when atomic/short
                    beside_fits = True
                    _beside_pl = (
                        cover_slot_payloads_by_id.get(reg.region_id)
                        or cover_slot_payloads.get(reg.role)
                        if is_cover
                        else None
                    )
                    if is_cover and _beside_pl is not None:
                        p_txt_chk = _beside_pl[0]
                        if "\n" in p_txt_chk:
                            beside_fits = False
                        else:
                            chk_f = (
                                carrier.entry_bold_font
                                if reg.role == "bl_number"
                                else carrier.entry_font
                            )
                            ok_chk, _, _ = _render_box_text_lines(
                                p_txt_chk,
                                (cand_entry_x1, entry_y1, entry_x2, entry_y2),
                                page_width_pt,
                                page_h_pt,
                                chk_f,
                                nom_fs=(
                                    typo.bl_nom_fs if reg.role == "bl_number" else typo.entry_nom_fs
                                ),
                                min_fs=5.2,
                                min_tz_pct=74.0,
                                atomic_tokens=(
                                    reg.role in ATOMIC_IDENTIFIER_ROLES
                                    or reg.role == "movement_or_service_type"
                                ),
                                region_id=reg.region_id,
                            )
                            beside_fits = ok_chk
                    if (
                        beside_fits
                        and tz_c >= 72.0
                        and cap_h_pt + cap_top_pt + pad_y_pt <= box_h_pt
                        and rem_w_pt >= 42.0
                    ):
                        cap_x2 = x1 + pad_x + cap_w_pt / page_width_pt
                        blank_lines.append(
                            VectorTextLine(
                                text=cap_draw_b,
                                x1=x1 + pad_x,
                                y1=cap_top_y,
                                x2=cap_x2,
                                y2=min(entry_y2, cap_top_y + cap_h_pt / page_h_pt),
                                font_family=cap_font,
                                font_size_pt=fs_c,
                                color_rgb=caption_rgb,
                                match_box_width_tz=False,
                                explicit_tz_pct=tz_c,
                                region_id=reg.region_id,
                            )
                        )
                        entry_x1 = cand_entry_x1
                        drew_beside = True
                        drew_caption_text = cap_draw_b
                        drew_caption_has_page_word = "PAGE" in cap_draw_b.upper()

                if not drew_beside:
                    cap_align: TextAlign = "left"
                    cap_x1 = entry_x1
                    cap_size = typo.caption_nom_fs
                    if caption_print is not None:
                        # Keep the value origin independent of horizontal heading
                        # registration. Leave the established minimum clearances.
                        cap_size = caption_print.size_pt
                        cap_top_pt = min(max_cap_inset, max(1.3, caption_print.top_pt))
                        cap_top_y = y1 + cap_top_pt / page_h_pt
                        if centered:
                            cap_align = "center"
                        else:
                            cap_x1 = x1 + max(pad_x_pt, caption_print.left_pt) / page_width_pt
                    fs_c = max(4.6, min(cap_size, box_h_pt * 0.34))
                    fs_c = round(fs_c, 2)
                    cap_h_pt = fs_c * 0.95
                    if box_h_pt >= cap_h_pt + cap_top_pt + pad_y_pt + 4.4 and box_w_pt >= 18.0:
                        cap_avail_w = max(1.0, (entry_x2 - cap_x1) * page_width_pt)
                        cap_nat_w = estimate_text_width_pt(caption_txt, cap_font, fs_c)
                        if caption_print is not None and cap_nat_w > cap_avail_w:
                            # Spend excess indentation before compressing the heading.
                            cap_x1 = max(entry_x1, entry_x2 - cap_nat_w / page_width_pt)
                            cap_avail_w = (entry_x2 - cap_x1) * page_width_pt
                        # Scale inline principal signature caption gracefully down to 4.2pt so
                        # `"Signed for the Carrier <LegalName>"` stays on ONE unbroken line!
                        is_inline_sig_cap = (
                            is_cover
                            and reg.role == "signature"
                            and signature_caption_carries_carrier
                        )
                        if is_inline_sig_cap and cap_nat_w > cap_avail_w * 0.96:
                            target_fs = fs_c * (cap_avail_w / max(cap_nat_w * 0.88, 1.0))
                            fs_c = round(max(4.2, min(fs_c, target_fs)), 2)
                            cap_h_pt = fs_c * 0.95
                            cap_nat_w = estimate_text_width_pt(caption_txt, cap_font, fs_c)
                        tz_c = fit_horizontal_scale_tz(cap_avail_w, cap_nat_w)
                        cap_draw = caption_txt
                        drew_wrapped_cap = False
                        # Tall boxes can wrap long authentic parenthetical captions cleanly onto
                        # 2 lines at full 100% width instead of squishing — while reserving ample
                        # body height (38pt on party boxes) so multi-line addresses never clip!
                        min_body_after_wrap_pt = (
                            38.0
                            if reg.role
                            in {
                                "shipper",
                                "consignee",
                                "notify",
                                "also_notify",
                                "forwarding_agent",
                                "delivery_agent",
                            }
                            else 24.0
                        )
                        if (
                            tz_c < 76.0
                            and not is_inline_sig_cap
                            and box_h_pt
                            >= (2.0 * fs_c * 1.15 + cap_top_pt + pad_y_pt + min_body_after_wrap_pt)
                            and " " in cap_draw
                        ):
                            ok_wc, wc_ls, wc_y_end = _render_box_text_lines(
                                cap_draw,
                                (
                                    cap_x1,
                                    cap_top_y,
                                    entry_x2,
                                    min(entry_y2, cap_top_y + (2.35 * fs_c) / page_h_pt),
                                ),
                                page_width_pt,
                                page_h_pt,
                                cap_font,
                                nom_fs=fs_c,
                                min_fs=max(4.6, fs_c - 0.6),
                                align=cap_align,
                                min_tz_pct=78.0,
                                line_pitch_mult=1.12,
                                color_rgb=caption_rgb,
                                region_id=reg.region_id,
                            )
                            if ok_wc and 1 <= len(wc_ls) <= 2:
                                blank_lines.extend(wc_ls)
                                entry_y1 = wc_y_end + (optical_cap_gap_pt / page_h_pt)
                                drew_caption_text = cap_draw
                                drew_caption_has_page_word = "PAGE" in cap_draw.upper()
                                drew_wrapped_cap = True
                        if not drew_wrapped_cap:
                            if tz_c < 76.0 and not is_inline_sig_cap:
                                short_cand = _select_caption(
                                    reg.role,
                                    p_rng,
                                    role_seen_count=seen_n,
                                    use_numbered=(is_cover and typo.use_numbered_captions),
                                    doc_casing=typo.doc_caption_casing,
                                    used_captions=None,
                                    stationery=stationery,
                                    region_id=reg.region_id if is_cover else None,
                                    compact=True,
                                )
                                if short_cand and short_cand != cap_draw:
                                    sc_nat_w = estimate_text_width_pt(short_cand, cap_font, fs_c)
                                    sc_tz = fit_horizontal_scale_tz(cap_avail_w, sc_nat_w)
                                    if sc_tz > tz_c:
                                        cap_draw = short_cand
                                        cap_nat_w = sc_nat_w
                                        tz_c = sc_tz
                            if tz_c < 72.0 and " / " in cap_draw:
                                cap_draw = cap_draw.split(" / ", 1)[0].strip()
                                cap_nat_w = estimate_text_width_pt(cap_draw, cap_font, fs_c)
                                tz_c = fit_horizontal_scale_tz(cap_avail_w, cap_nat_w)
                            min_tz_cap = 60.0 if is_inline_sig_cap else 65.0
                            if caption_print is not None and tz_c < min_tz_cap:
                                # Keep tight reference cells printable. At the horizontal
                                # floor, choose the largest legal two-decimal Tf before
                                # declaring the heading unprintable.
                                fit_fs = cap_avail_w * fs_c * 100.0 / (cap_nat_w * min_tz_cap)
                                fs_c = max(
                                    4.2 if is_inline_sig_cap else 4.6,
                                    math.floor(100 * fit_fs) / 100,
                                )
                                cap_h_pt = fs_c * 0.95
                                cap_nat_w = estimate_text_width_pt(cap_draw, cap_font, fs_c)
                                tz_c = fit_horizontal_scale_tz(cap_avail_w, cap_nat_w)
                            if tz_c >= min_tz_cap:
                                cap_y2 = cap_top_y + cap_h_pt / page_h_pt
                                blank_lines.append(
                                    VectorTextLine(
                                        text=cap_draw,
                                        x1=cap_x1,
                                        align=cap_align,
                                        y1=cap_top_y,
                                        x2=entry_x2,
                                        y2=cap_y2,
                                        font_family=cap_font,
                                        font_size_pt=fs_c,
                                        color_rgb=caption_rgb,
                                        match_box_width_tz=False,
                                        explicit_tz_pct=tz_c,
                                        region_id=reg.region_id,
                                    )
                                )
                                entry_y1 = cap_y2 + (optical_cap_gap_pt / page_h_pt)
                                drew_caption_text = cap_draw
                                drew_caption_has_page_word = "PAGE" in cap_draw.upper()
                                if (
                                    is_cover
                                    and reg.role == "signature"
                                    and signature_caption_carries_carrier
                                    and carrier_name
                                    and carrier_name.upper() in cap_draw.upper()
                                ):
                                    drew_sig_override_ok = True
                                    page_mentions.append(
                                        FactMention(
                                            "transport.carrierName",
                                            carrier_name,
                                            page_index,
                                            reg.region_id,
                                            reg.role,
                                            overflowed=False,
                                        )
                                    )

                if paper is not None and is_cover:
                    line = blank_lines[-1] if drew_caption_text else None
                    print_decisions[reg.region_id] = {
                        "role": reg.role,
                        "scope": (
                            "outside_study"
                            if caption_print is None
                            else "inline"
                            if drew_beside
                            else "above"
                        ),
                        "align": line.align if line is not None else None,
                        "font_pt": line.font_size_pt if line is not None else None,
                        "slot_left_pt": round((line.x1 - x1) * page_width_pt, 2) if line else None,
                        "slot_top_pt": round(cap_top_pt, 2) if line else None,
                    }

            if reg.role in _STATIC_ONLY_ROLES:
                continue

            # R3 FIX: Defer `page_number` text emission until final total page count N is known!
            if reg.role == "page_number":
                page_num_slots.append(
                    (
                        reg.region_id,
                        (entry_x1, entry_y1, entry_x2, entry_y2),
                        page_h_pt,
                        drew_caption_has_page_word,
                    )
                )
                continue

            if not is_cover:
                # Riders repeat B/L #, vessel/voyage, and ports in their header slots.
                rider_hdr_map: dict[str, str] = {}
                if bl_num:
                    rider_hdr_map["bl_number"] = bl_num
                if booking_num:
                    rider_hdr_map["booking_ref"] = booking_num
                if vessel:
                    rider_hdr_map["vessel_voyage"] = " / ".join(x for x in (v_disp, voy_disp) if x)
                    rider_hdr_map["vessel_only"] = v_disp
                if voyage:
                    rider_hdr_map["voyage_only"] = voy_disp
                if isinstance(route.get("portOfLoading"), Mapping) and route["portOfLoading"].get(
                    "name"
                ):
                    rider_hdr_map["port_loading"] = _format_location(route["portOfLoading"], p_rng)
                if isinstance(route.get("portOfDischarge"), Mapping) and route[
                    "portOfDischarge"
                ].get("name"):
                    rider_hdr_map["port_discharge"] = _format_location(
                        route["portOfDischarge"], p_rng
                    )
                r_txt = rider_hdr_map.get(reg.role)
                if r_txt:
                    ok_r, r_ls, _ = _render_box_text_lines(
                        r_txt,
                        (entry_x1, entry_y1, entry_x2, entry_y2),
                        page_width_pt,
                        page_h_pt,
                        carrier.entry_bold_font if reg.role == "bl_number" else carrier.entry_font,
                        nom_fs=typo.entry_nom_fs,
                        min_fs=4.8,
                        line_pitch_mult=typo.line_pitch_mult,
                        color_rgb=entry_rgb,
                        atomic_tokens=(reg.role in ATOMIC_IDENTIFIER_ROLES),
                        region_id=reg.region_id,
                    )
                    if ok_r:
                        clerk_lines.extend(r_ls)
                continue

            # Cover fillable slot (region_id binding takes strict precedence over role binding!)
            payload: tuple[str, list[tuple[str, str]]] | None = None
            if reg.region_id in cover_slot_payloads_by_id:
                payload = cover_slot_payloads_by_id[reg.region_id]
            elif reg.role not in consumed_cover_roles:
                payload = cover_slot_payloads.get(reg.role)
                if payload is not None:
                    consumed_cover_roles.add(reg.role)
            if payload is None:
                continue
            slot_txt, slot_fps = payload
            # Guarantee explicit caption/prefix for policy-critical slots when a tight box dropped
            # its caption (`scac_code` `2/44`, `transshipmentPort` `7/10`, left `bookingNumber`!).
            cap_up_drawn = drew_caption_text.upper()
            if is_cover and reg.role == "scac_code" and not re.search(r"\bSCAC\b", cap_up_drawn):
                slot_txt = f"SCAC: {slot_txt}"
            elif (
                is_cover
                and reg.region_id in cover_caption_override_by_id
                and cover_caption_override_by_id[reg.region_id].upper() == "TRANSSHIPMENT PORT"
                and "TRANSSHIP" not in cap_up_drawn
            ):
                slot_txt = f"TRANSSHIPMENT PORT: {slot_txt}"
            elif (
                is_cover
                and any(fp == "bookingNumber" for fp, _ in slot_fps)
                and not any(k in cap_up_drawn for k in ("BOOKING", "BKG", "B/N"))
                and not any(k in slot_txt.upper() for k in ("BOOKING", "BKG", "B/N"))
            ):
                slot_txt = _join_lbl_val("BOOKING NO.", slot_txt, p_rng)
            # If an inline principal signature caption (`Signed for the Carrier <X>`) was too wide
            # for the single-line caption bar, prepend it into the box body so carrierName stays!
            if (
                is_cover
                and reg.role == "signature"
                and signature_caption_carries_carrier
                and not drew_sig_override_ok
                and signature_caption_override
                and carrier_name
            ):
                slot_txt = f"{signature_caption_override}\n{slot_txt}"
                slot_fps = [*slot_fps, ("transport.carrierName", carrier_name)]
            is_party = reg.role in _PARTY_ROLES
            is_atomic = (reg.role in ATOMIC_IDENTIFIER_ROLES) or (
                reg.role == "movement_or_service_type"
            )
            slot_nom_fs = (
                typo.bl_nom_fs
                if reg.role == "bl_number"
                else (typo.party_nom_fs if is_party else typo.entry_nom_fs)
            )
            # Keep inline `"Signed for the Carrier <LegalName>"` unbroken on ONE horizontal line
            # inside signature boxes so PaddleOCR groups cue + legal carrier together!
            is_inline_sig_body = (
                is_cover
                and reg.role == "signature"
                and bool(carrier_name)
                and any(
                    "CARRIER" in ln.upper() and carrier_name.upper() in ln.upper()
                    for ln in slot_txt.split("\n")
                )
            )
            # Independent per-box line pitch introduces authentic left/right vertical stagger!
            box_pitch = typo.line_pitch_mult * entry_rng.uniform(0.94, 1.09)
            ok_s = False
            s_ls: list[VectorTextLine] = []
            if is_inline_sig_body:
                sig_avail_w = max(1.0, (entry_x2 - entry_x1) * page_width_pt)
                sig_avail_h = max(1.0, (entry_y2 - entry_y1) * page_h_pt)
                raw_sig_lns = [ln.strip() for ln in slot_txt.split("\n") if ln.strip()]
                max_ln_w = max(
                    estimate_text_width_pt(ln, carrier.entry_font, slot_nom_fs)
                    for ln in raw_sig_lns
                )
                # Prefer legible font >= 4.6pt with condensed horizontal Tz (>= 68%) before wrapping
                sig_fs = slot_nom_fs
                if max_ln_w > sig_avail_w / 0.84:
                    sig_fs = max(
                        4.6, min(sig_fs, sig_fs * (sig_avail_w / max(max_ln_w * 0.86, 1.0)))
                    )
                sig_fs = round(sig_fs, 2)
                req_h = (len(raw_sig_lns) - 1) * sig_fs * box_pitch + sig_fs * 0.96
                max_w_at_fs = max(
                    estimate_text_width_pt(ln, carrier.entry_font, sig_fs) for ln in raw_sig_lns
                )
                worst_tz = fit_horizontal_scale_tz(sig_avail_w, max_w_at_fs)
                if req_h <= sig_avail_h and worst_tz >= 68.0:
                    y_cur_s = entry_y1
                    r_pitch_s = (sig_fs * box_pitch) / page_h_pt
                    r_glyph_s = (sig_fs * 0.94) / page_h_pt
                    for ln_s in raw_sig_lns:
                        w_s = estimate_text_width_pt(ln_s, carrier.entry_font, sig_fs)
                        tz_s = fit_horizontal_scale_tz(sig_avail_w, w_s)
                        s_ls.append(
                            VectorTextLine(
                                text=ln_s,
                                x1=entry_x1,
                                y1=y_cur_s,
                                x2=entry_x2,
                                y2=min(entry_y2, y_cur_s + r_glyph_s),
                                font_family=carrier.entry_font,
                                font_size_pt=sig_fs,
                                color_rgb=entry_rgb,
                                match_box_width_tz=False,
                                explicit_tz_pct=tz_s,
                                region_id=reg.region_id,
                            )
                        )
                        y_cur_s += r_pitch_s
                    ok_s = True
            if not ok_s:
                ok_s, s_ls, _ = _render_box_text_lines(
                    slot_txt,
                    (entry_x1, entry_y1, entry_x2, entry_y2),
                    page_width_pt,
                    page_h_pt,
                    carrier.entry_bold_font if reg.role == "bl_number" else carrier.entry_font,
                    bold_first_line_font=(carrier.entry_bold_font if is_party else None),
                    nom_fs=slot_nom_fs,
                    min_fs=4.8 if is_party else 5.0,
                    min_tz_pct=72.0,
                    line_pitch_mult=box_pitch,
                    color_rgb=entry_rgb,
                    atomic_tokens=is_atomic,
                    region_id=reg.region_id,
                )
            # Keep `serviceMode` intact on 1 line: if `FREE IN/CY` or `CY/FREE OUT` wraps in a
            # narrow box, retry with compact equivalent `FI/CY` / `CY/FO` before spilling!
            if (not ok_s or len(s_ls) > 1) and reg.role == "movement_or_service_type":
                compact_sm = _compact_service_mode_surface(sm_obj)
                if compact_sm:
                    ok_sm2, sm2_ls, _ = _render_box_text_lines(
                        compact_sm,
                        (entry_x1, entry_y1, entry_x2, entry_y2),
                        page_width_pt,
                        page_h_pt,
                        carrier.entry_font,
                        nom_fs=slot_nom_fs,
                        min_fs=5.0,
                        min_tz_pct=70.0,
                        line_pitch_mult=typo.line_pitch_mult,
                        color_rgb=entry_rgb,
                        atomic_tokens=True,
                        region_id=reg.region_id,
                    )
                    if ok_sm2 and len(sm2_ls) == 1:
                        ok_s, s_ls = True, sm2_ls
                        slot_fps = [(fp, compact_sm) for fp, _ in slot_fps]
                    elif len(s_ls) > 1:
                        ok_s = False
            if ok_s:
                # R1: Apply headroom-clamped ERP/typewriter registration jitter (0 overrun risk!)
                max_ink_x2 = max(
                    compute_text_line_ink_box_norm(ln, page_width_pt, page_h_pt)[2] for ln in s_ls
                )
                max_ink_y2 = max(ln.y2 for ln in s_ls)
                free_x = max(0.0, entry_x2 - max_ink_x2 - (0.8 / page_width_pt))
                free_y = max(0.0, entry_y2 - max_ink_y2 - (0.6 / page_h_pt))
                dx = (
                    entry_rng.uniform(0.0, min(typo.jitter_x_max_pt / page_width_pt, free_x * 0.52))
                    if free_x > 1e-4
                    else 0.0
                )
                dy = (
                    entry_rng.uniform(0.0, min(typo.jitter_y_max_pt / page_h_pt, free_y * 0.65))
                    if free_y > 1e-4
                    else 0.0
                )
                if dx > 1e-5 or dy > 1e-5:
                    s_ls = [
                        VectorTextLine(
                            text=ln.text,
                            x1=ln.x1 + dx,
                            y1=ln.y1 + dy,
                            x2=ln.x2,
                            y2=min(entry_y2, ln.y2 + dy),
                            font_family=ln.font_family,
                            font_size_pt=ln.font_size_pt,
                            align=ln.align,
                            color_rgb=ln.color_rgb,
                            rotated_ccw_90=ln.rotated_ccw_90,
                            match_box_width_tz=ln.match_box_width_tz,
                            explicit_tz_pct=ln.explicit_tz_pct,
                            region_id=ln.region_id,
                        )
                        for ln in s_ls
                    ]
                clerk_lines.extend(s_ls)
                for fp, surf in slot_fps:
                    page_mentions.append(
                        FactMention(fp, surf, page_index, reg.region_id, reg.role, overflowed=False)
                    )
            else:
                # Zero silent drops: spill intact compartment text to cargo / continuation.
                # Defer pointer text (`SEE BELOW` vs `SEE ATTACHED`) until after Page 0 cargo
                # packing finishes so we NEVER print false `"SEE ATTACHED"` on a 1-page bill!
                lbl_up = (
                    da_overflow_heading
                    if reg.role == "delivery_agent"
                    else (
                        cover_caption_override_by_id.get(reg.region_id)
                        or (document_number_label if reg.role == "bl_number" else None)
                        or (
                            "NUMBER OF ORIGINALS"
                            if reg.role == "num_originals"
                            and (is_sea_waybill or is_multimodal_document)
                            else None
                        )
                        or _ROLE_CAPTIONS.get(reg.role)
                        or reg.role.upper()
                    ).upper()
                )
                allow_cover_overflow_out.append(
                    _CargoLineItem(
                        kind="note_block",
                        col_values={},
                        full_lines=(f"{lbl_up}:", *slot_txt.split("\n")),
                        fact_paths=tuple(slot_fps),
                        is_overflow=True,
                    )
                )
                deferred_spill_ptrs.append(
                    (
                        reg.region_id,
                        (entry_x1, entry_y1, entry_x2, entry_y2),
                        {fp for fp, _ in slot_fps},
                    )
                )

        # Guarantee `transport.carrierName` lands on Page 0 if brand/header/signature missed.
        if (
            is_cover
            and carrier_name
            and not any(m.fact_path == "transport.carrierName" for m in page_mentions)
        ):
            fx1, fy1, fx2, _ = bp.frame
            placed_cn = False
            if fy1 >= 12.0 / page_h_pt:
                ok_cn, cn_ls, _ = _render_box_text_lines(
                    carrier_name,
                    (fx1, max(0.006, fy1 - 13.0 / page_h_pt), fx2, fy1 - 1.5 / page_h_pt),
                    page_width_pt,
                    page_h_pt,
                    carrier.caption_bold_font,
                    nom_fs=min(10.5, typo.title_max_fs * 0.85),
                    min_fs=5.0,
                    align="left",
                    color_rgb=carrier.accent_rgb,
                    region_id="HDR_CARRIER",
                )
                if ok_cn:
                    blank_lines.extend(cn_ls)
                    page_mentions.append(
                        FactMention(
                            "transport.carrierName",
                            carrier_name,
                            page_index,
                            "HDR_CARRIER",
                            "carrier_header_info",
                        )
                    )
                    placed_cn = True
            if not placed_cn:
                allow_cover_overflow_out.insert(
                    0,
                    _CargoLineItem(
                        kind="note_block",
                        col_values={},
                        full_lines=(f"CARRIER: {carrier_name}",),
                        fact_paths=(("transport.carrierName", carrier_name),),
                        is_overflow=True,
                    ),
                )

        # Second pass: pack cargo canvas (including any cover-slot overflow!)
        if deferred_cargo_reg is not None:
            combined_items = [*cargo_overflow, *allow_cover_overflow_out]
            allow_cover_overflow_out.clear()
            c_plan = bp.cargo_plan
            cx1, cy1, cx2, cy2 = deferred_cargo_reg.box
            if (
                c_plan is None
                or abs(c_plan.owner_x1 - cx1) > 0.03
                or abs(c_plan.owner_x2 - cx2) > 0.03
            ):
                c_plan = (
                    build_unified_table_column_plan("cargo", cx1, cx2, [0.22, 0.34, 0.74, 0.87])
                    if (cx2 - cx1) >= 0.45
                    else build_unified_table_column_plan("cargo", cx1, cx2, [])
                )

            if (
                is_cover
                and bp.cargo_plan is not None
                and receipt.get("unbound_cargo_headers")
                and not printed_cargo_titles
            ):
                raise ValueError(f"{bp.page_id}: cargo header does not cover the planned tracks")
            page_bare_wt_unit = page_bare_vol_unit = ""
            if meas_style == "bare_under_hdr" and c_plan == bp.cargo_plan:
                page_bare_wt_unit, page_bare_vol_unit = confirmed_header_units(
                    printed_cargo_titles, hdr_wt_unit, hdr_vol_unit
                )
            receipt["bare_weight_unit"] = page_bare_wt_unit
            receipt["bare_volume_unit"] = page_bare_vol_unit

            # Isolated `p_rng_cargo` ensures layout/caption changes NEVER shift cargo row spacing!
            n_rider_ctrs = sum(1 for it in combined_items if it.kind == "container_row")
            want_compact_inline_rider = bool(
                (not is_cover) and n_rider_ctrs >= 2 and p_rng_cargo.random() < 0.40
            )
            cargo_fs = typo.cargo_nom_fs * (0.94 if (not is_cover and n_rider_ctrs >= 4) else 1.0)
            row_gap_pt = (
                p_rng_cargo.uniform(1.5, 3.2) if not is_cover else p_rng_cargo.uniform(3.2, 5.2)
            )
            rider_desc_sub = ""
            if (
                not is_cover
                and not want_compact_inline_rider
                and goods0.get("description")
                and len(str(goods0["description"]).strip()) <= 95
                and n_rider_ctrs <= 4
                and p_rng_cargo.random() < 0.25
            ):
                rider_desc_sub = str(goods0["description"]).strip()

            rider_remarks_list: list[str] = []
            rider_ftr_str = ""
            if not is_cover and not has_more_pages_hint and (cy2 - cy1) >= 0.45:
                n_rem_cl = 3 if len(combined_items) <= 4 else 2
                rider_remarks_list = list(
                    p_rng_cargo.sample(
                        _RIDER_CONTINUATION_REMARKS,
                        k=min(n_rem_cl, len(_RIDER_CONTINUATION_REMARKS)),
                    )
                )
                if p_rng_cargo.random() < 0.10:
                    end_tag = _apply_doc_casing(
                        p_rng_cargo.choice(
                            (
                                "--- END OF SEA WAYBILL SCHEDULE ---",
                                "END OF ATTACHED SEA WAYBILL SHEET",
                                "*** END OF WAYBILL CONTINUATION ***",
                            )
                            if is_sea_waybill
                            else (
                                "--- END OF CARGO SCHEDULE ---",
                                "END OF ATTACHED SPECIFICATION",
                                "*** END OF CONTINUATION SHEET ***",
                                "END OF TRANSPORT DOCUMENT RIDER"
                                if is_multimodal_document
                                else "END OF BILL OF LADING RIDER",
                            )
                        ),
                        typo.doc_caption_casing,
                    )
                    rider_remarks_list.append(end_tag)
                has_bottom_sig = any(
                    r.role in ("signature", "legal_prose") and r.box[1] >= 0.78 for r in bp.regions
                )
                if not has_bottom_sig:
                    ftr_bits = [
                        (
                            _join_lbl_val(
                                _apply_doc_casing(document_number_label, typo.doc_caption_casing),
                                bl_num,
                                p_rng_cargo,
                            )
                            if bl_num
                            else _apply_doc_casing(
                                "ATTACHED CONTINUATION SHEET", typo.doc_caption_casing
                            )
                        ),
                        p_rng_cargo.choice(
                            (
                                "All clauses and tariff terms on Page 1 apply.",
                                "Incorporated into principal transport document.",
                                "Subject to Carrier's standard terms of carriage.",
                                "Forms part of the matching transport document.",
                            )
                        ),
                    ]
                    if carrier.form_rev_code:
                        ftr_bits.append(carrier.form_rev_code)
                    rider_ftr_str = "   |   ".join(ftr_bits)

            if is_cover:
                # The first cover statement can instead occupy the strip on forms
                # without a legal cell. A failed fit never becomes a truncated clause.
                primary = particulars if particulars and not printed_particulars else ""
                options = []
                for group in notices:
                    if group[0] not in stationery.cover_legal_clauses[:2]:
                        continue
                    if primary:
                        options.extend(f"{variant}  {primary}" for variant in group)
                    else:
                        options.extend(group)
                    break
                if primary:
                    options.append(primary)
                options.extend(stationery.cargo_footer_clauses)
                deferred_cargo_reg, legend = _reserve_cargo_legend(
                    deferred_cargo_reg, options, page_width_pt, page_h_pt, carrier.caption_font
                )
                if legend:
                    blank_lines.extend(legend)
                    if border_weight != "none":
                        rule_y = deferred_cargo_reg.box[3]
                        rules.append(
                            VectorRule(
                                x1=cx1,
                                y1=rule_y,
                                x2=cx2,
                                y2=rule_y,
                                weight="hairline",
                                color_rgb=stroke_rgb,
                            )
                        )
            c_lines, c_rules, c_mentions, cargo_overflow = _pack_cargo_items_into_canvas(
                combined_items,
                deferred_cargo_reg,
                c_plan,
                carrier,
                page_width_pt,
                page_h_pt,
                page_index,
                border_weight=border_weight,
                stroke_rgb=stroke_rgb,
                entry_rgb=entry_rgb,
                fs_nom=cargo_fs,
                line_pitch_mult=typo.line_pitch_mult,
                row_gap_pt=row_gap_pt,
                rng=p_rng_cargo,
                jitter_y_max_pt=typo.jitter_y_max_pt,
                bare_wt_unit=page_bare_wt_unit,
                bare_vol_unit=page_bare_vol_unit,
                has_more_pages_hint=has_more_pages_hint,
                rider_desc_subline=rider_desc_sub,
                rider_bottom_remarks=rider_remarks_list,
                rider_footer_line=rider_ftr_str,
                compact_single_inline=(
                    len(prepared_ctrs) == 1 and doc_style.single_ctr_inline_mode
                ),
                multiline_subrow=(len(prepared_ctrs) >= 2 and doc_style.ctr_multiline_subrow),
                eq_seal_adjacent=(
                    doc_style.eq_seal_adjacent
                    and not bool(render_options.get("interleave_seal_subrow"))
                ),
                eq_seal_same_line=doc_style.eq_seal_same_line,
                is_dangerous_goods=bool(goods0.get("dangerousGoods")),
                compact_inline_rider=want_compact_inline_rider,
            )
            clerk_lines.extend(c_lines)
            # These strokes stop and restart around entered full-width lines.
            row_rules.extend(c_rules)
            page_mentions.extend(c_mentions)

        # Resolve deferred cover spill pointers accurately: print `SEE BELOW` if the spilled
        # facts actually landed in Page 0's cargo canvas, and `SEE ATTACHED` ONLY if they
        # actually spilled beyond Page 0 (`127`/`183` pagination truth fix!).
        if is_cover and deferred_spill_ptrs:
            landed_on_p0_fps = {m.fact_path for m in page_mentions}
            for sp_rid, sp_box, sp_fps in deferred_spill_ptrs:
                went_to_rider = bool(
                    cargo_overflow
                    and (not sp_fps or any(fp not in landed_on_p0_fps for fp in sp_fps))
                )
                ptr_lbl = "SEE ATTACHED" if went_to_rider else "SEE BELOW"
                ok_ptr, ptr_ls, _ = _render_box_text_lines(
                    ptr_lbl,
                    sp_box,
                    page_width_pt,
                    page_h_pt,
                    carrier.entry_font,
                    nom_fs=5.6,
                    min_fs=4.6,
                    color_rgb=entry_rgb,
                    region_id=sp_rid,
                )
                if ok_ptr:
                    clerk_lines.extend(ptr_ls)

        # Optional authentic bottom-margin form-revision / multimodal footnote / corporate footer
        route_ids = {
            r.region_id for r in bp.regions
            if r.role in ("pre_carriage", "place_receipt", "place_delivery", "final_dest")
        }
        starred = {
            i for i, ln in enumerate(blank_lines) if ln.region_id in route_ids and "*" in ln.text
        }
        bound_star = False
        has_star_caption = is_cover and bool(starred)
        star_fn_txt = (
            (stationery.multimodal_asterisk_footnote or "").strip() if has_star_caption else ""
        )
        opt_ftr_corp = [
            str(x).strip()
            for x in (render_options.get("footer_corporate_lines") or [])
            if str(x).strip()
        ]
        opt_ftr_contact = str(render_options.get("footer_carrier_contact") or "").strip()
        want_cover_ftr = bool(
            is_cover
            and (bool(star_fn_txt) or bp.frame[3] <= 0.968)
            and (
                bool(star_fn_txt)
                or (
                    not carrier.is_unbranded
                    and (opt_ftr_corp or opt_ftr_contact)
                    and p_rng.random() < 0.85
                )
                or p_rng.random() < 0.65
            )
        )
        if want_cover_ftr:
            fx1, _, fx2, fy2 = bp.frame
            ftr_y1 = fy2 + (2.6 / page_h_pt)
            ftr_y2 = min(0.994, ftr_y1 + (13.0 / page_h_pt))
            if ftr_y2 - ftr_y1 >= (6.0 / page_h_pt):
                cov_ftr_parts: list[str] = []
                if star_fn_txt:
                    cov_ftr_parts.append(star_fn_txt)
                if not carrier.is_unbranded:
                    if opt_ftr_corp:
                        cov_ftr_parts.extend(opt_ftr_corp[:2])
                    if opt_ftr_contact:
                        cov_ftr_parts.append(opt_ftr_contact)
                if not cov_ftr_parts:
                    cov_ftr_parts = [p for p in (carrier.form_rev_code, carrier.hq_line2) if p]
                if not cov_ftr_parts:
                    cov_ftr_parts = ["ORIGINAL FORM - SUBJECT TO CARRIER TARIFF TERMS"]
                ok_cf, cf_ls, _ = _render_box_text_lines(
                    "   |   ".join(cov_ftr_parts),
                    (fx1, ftr_y1, fx2, ftr_y2),
                    page_width_pt,
                    page_h_pt,
                    carrier.caption_font,
                    nom_fs=5.4,
                    min_fs=4.5,
                    align="left",
                    color_rgb=(0.28, 0.28, 0.28),
                    region_id="FTR_FORM_REV",
                )
                if not ok_cf and star_fn_txt and len(cov_ftr_parts) > 1:
                    # An optional office footer must not displace a linked qualification.
                    ok_cf, cf_ls, _ = _render_box_text_lines(
                        star_fn_txt, (fx1, ftr_y1, fx2, ftr_y2),
                        page_width_pt, page_h_pt, carrier.caption_font,
                        nom_fs=5.4, min_fs=4.5, align="left",
                        color_rgb=(0.28, 0.28, 0.28), region_id="FTR_FORM_REV",
                    )
                if ok_cf:
                    blank_lines.extend(cf_ls)
                    bound_star = bool(star_fn_txt and cf_ls)
        if starred and not bound_star:
            # In a short margin use the unqualified edition. Only route
            # captions belong to this note, never shipment or reference text.
            for line_index in sorted(starred, reverse=True):
                ln = blank_lines[line_index]
                label = ln.text.replace("*", "").strip()
                if label:
                    blank_lines[line_index] = replace(ln, text=label)
                else:
                    blank_lines.pop(line_index)

        # Safe outer margin sidebar overlay (strictly suppressed when carrier.is_unbranded!)
        used_sidebar_sides: set[str] = set()
        for ov in bp.overlays:
            if ov.role == "margin_sidebar" and not carrier.is_unbranded and carrier.sidebar_notice:
                placed = _select_safe_sidebar_box(
                    ov,
                    bp.frame,
                    page_width_pt,
                    page_h_pt,
                    carrier.sidebar_notice,
                    carrier.caption_font,
                )
                if placed is None:
                    continue
                sbox, sfs, stz, stxt = placed
                placed_side = "left" if 0.5 * (sbox[0] + sbox[2]) < 0.5 else "right"
                if placed_side in used_sidebar_sides:
                    continue
                line_sb = VectorTextLine(
                    text=stxt,
                    x1=sbox[0],
                    y1=sbox[1],
                    x2=sbox[2],
                    y2=sbox[3],
                    font_family=carrier.caption_font,
                    font_size_pt=sfs,
                    color_rgb=(0.25, 0.25, 0.25),
                    rotated_ccw_90=True,
                    match_box_width_tz=False,
                    explicit_tz_pct=stz,
                    region_id=ov.region_id,
                )
                ix1, iy1, ix2, iy2 = compute_text_line_ink_box_norm(
                    line_sb, page_width_pt, page_h_pt
                )
                fx1, _, fx2, _ = bp.frame
                if (
                    ix1 >= 0.0
                    and iy1 >= 0.0
                    and ix2 <= 1.0
                    and iy2 <= 1.0
                    and (ix2 <= fx1 + 1e-4 or ix1 >= fx2 - 1e-4)
                ):
                    blank_lines.append(line_sb)
                    used_sidebar_sides.add(placed_side)

        blank_spec = VectorPageSpec(
            aspect_ratio=aspect,
            page_width_pt=page_width_pt,
            rects=tuple(rects),
            rules=tuple(rules),
            text_lines=tuple(blank_lines),
            page_role=bp.page_role,
        )
        filled_spec = VectorPageSpec(
            aspect_ratio=aspect,
            page_width_pt=page_width_pt,
            rects=tuple(rects),
            rules=tuple((*rules, *row_rules)),
            text_lines=tuple((*blank_lines, *clerk_lines)),
            page_role=bp.page_role,
        )
        if validate:
            validate_page_geometry(
                blank_spec, check_text_overlaps=True, check_horizontal_ink_bounds=True
            )
            validate_page_geometry(
                filled_spec, check_text_overlaps=True, check_horizontal_ink_bounds=True
            )
        return blank_spec, filled_spec, cargo_overflow, page_mentions, page_num_slots

    # 5. Overflow-Aware Multi-Page Rendering Loop (Full-Schedule Transfer, Balanced Multi-Rider
    #    Slicing, Grand Totals, Duplex Legal Interleaving & Zero-Progress Guard!)
    cur_packet = packet
    overflow_riders_added = 0

    cover_spill_notes: list[_CargoLineItem] = []

    b0, f0, rem_after_cover, m0, pn0 = _render_single_page(
        cur_packet.cover,
        0,
        cargo_queue,
        is_cover=True,
        allow_cover_overflow_out=cover_spill_notes,
        has_more_pages_hint=(has_planned_riders or len(prepared_ctrs) >= 3),
    )

    # Build optional Grand Total summary item for the final container rider (zero new target facts!)
    pkg_tot_lbl = (
        f"PACKAGES: {' ; '.join(pkg_surfaces)}"
        if (pkg_surfaces and any(ch.isdigit() for ch in pkg_surfaces[0]))
        else (f"PKG TYPE: {' ; '.join(pkg_surfaces)}" if pkg_surfaces else "")
    )
    tot_rider_bits = [
        p
        for p in (
            f"TOTAL ({len(prepared_ctrs)} CONTAINERS)" if prepared_ctrs else "",
            pkg_tot_lbl,
            f"GROSS WT: {gw_str}" if gw_str else "",
            f"MEASUREMENT: {vol_str}" if vol_str else "",
        )
        if p
    ]
    grand_total_rider_item: _CargoLineItem | None = (
        _CargoLineItem(
            kind="note_block",
            col_values={},
            full_lines=("  |  ".join(tot_rider_bits),),
            fact_paths=(),
            is_overflow=False,
        )
        if (prepared_ctrs and len(tot_rider_bits) >= 2)
        else None
    )

    # Equipment Disclosure Policy (Clerk-v3): explicitly supports ALL FIVE real maritime modes:
    #   1. `cover_only`: all container rows fit and remain on Page 0
    #   2. `genuine_split`: distinct prefix rows stay on Page 0 AND remaining distinct suffix rows
    #      continue on Page 1+ (BOTH pages required to recover the complete inventory!)
    #   3. `preview_plus_full_rider`: 1-2 leading preview IDs on Page 0 + full schedule on rider
    #   4. `rider_only`: cover pointer only + full schedule on rider(s)
    #   5. `none`: zero-container shipment
    prospective_rider_items = [*rem_after_cover, *cover_spill_notes, *rider_queue]
    spilled_ctrs = sum(1 for it in rem_after_cover if it.kind == "container_row")
    cover_fit_ctrs = len(prepared_ctrs) - spilled_ctrs
    keep_3_5_on_p0 = bool(render_options.get("keep_3_5_ctrs_on_p0"))
    want_cross_page_repeat = bool(
        render_options.get("cross_page_ctr_repeat") and has_planned_riders and prepared_ctrs
    )
    want_single_ctr_transfer = bool(
        has_planned_riders
        and len(prepared_ctrs) == 1
        and cur_packet.populate_planned_riders
        and rng_pagination.random() < 0.55
    )

    equipment_disclosure_mode = "none"
    if not prepared_ctrs:
        equipment_disclosure_mode = "none"
    elif want_cross_page_repeat:
        equipment_disclosure_mode = "preview_plus_full_rider"
    elif want_single_ctr_transfer:
        equipment_disclosure_mode = "rider_only"
    elif spilled_ctrs and (not has_planned_riders or len(prepared_ctrs) == 1):
        # A physical spill is a split only if some rows actually fit on the cover.
        equipment_disclosure_mode = "genuine_split" if cover_fit_ctrs else "rider_only"
    elif len(prepared_ctrs) >= 2 and has_planned_riders:
        if spilled_ctrs > 0 and cover_fit_ctrs >= 1:
            # Genuine physical spill: KEEP the genuine cover+rider partition ~78% of the time!
            equipment_disclosure_mode = (
                "genuine_split" if rng_pagination.random() < 0.78 else "rider_only"
            )
        elif spilled_ctrs == len(prepared_ctrs):
            equipment_disclosure_mode = "rider_only"
        elif (
            cur_packet.populate_planned_riders
            and not (keep_3_5_on_p0 and len(prepared_ctrs) <= 5)
        ):
            # Planned rider with all rows fitting on cover: mix genuine_split + rider_only!
            if len(prepared_ctrs) >= 4:
                equipment_disclosure_mode = rng_pagination.choices(
                    ["genuine_split", "rider_only", "cover_only"],
                    weights=[0.46, 0.44, 0.10],
                    k=1,
                )[0]
            else:
                equipment_disclosure_mode = rng_pagination.choices(
                    ["genuine_split", "rider_only", "cover_only"],
                    weights=[0.28, 0.30, 0.42],
                    k=1,
                )[0]
        else:
            equipment_disclosure_mode = "cover_only"
    else:
        equipment_disclosure_mode = "cover_only"

    if (
        equipment_disclosure_mode == "genuine_split"
        and spilled_ctrs == 0
        and len(prepared_ctrs) >= 2
    ):
        # Planned genuine split: keep `k_cov` prefix rows on Page 0 and send remaining distinct
        # suffix rows (plus any late totals rows!) exclusively to the continuation rider!
        k_cov = rng.randint(1, min(4, len(prepared_ctrs) - 2)) if len(prepared_ctrs) >= 4 else 1
        non_ctr_cover_items = [
            it for it in cargo_queue if it.kind != "container_row" and not it.is_totals_row
        ]
        deferred_totals_items = [it for it in cargo_queue if it.is_totals_row]
        rem_n_ctrs = len(prepared_ctrs) - k_cov
        split_cover_items = [
            *non_ctr_cover_items,
            *ctr_items_all[:k_cov],
            _CargoLineItem(
                kind="note_block",
                col_values={},
                full_lines=(
                    _apply_doc_casing(
                        rng.choice(
                            (
                                f"REMAINING {rem_n_ctrs} CONTAINER(S) CONTINUED ON ATTACHED SHEET",
                                "BALANCE OF EQUIPMENT SCHEDULE CONTINUED OVERLEAF",
                                "--- CONTAINER LIST CONTINUED ON RIDER ---",
                            )
                        ),
                        typo.doc_caption_casing,
                    ),
                ),
                fact_paths=(),
                is_overflow=False,
            ),
        ]
        cover_spill_notes_sp: list[_CargoLineItem] = []
        b0_sp, f0_sp, rem_sp, m0_sp, pn0_sp = _render_single_page(
            cur_packet.cover,
            0,
            split_cover_items,
            is_cover=True,
            allow_cover_overflow_out=cover_spill_notes_sp,
            has_more_pages_hint=True,
            page_rng_salt=555,
        )
        b0, f0, rem_after_cover, m0, pn0 = b0_sp, f0_sp, rem_sp, m0_sp, pn0_sp
        cover_spill_notes = cover_spill_notes_sp
        rem_sp_clean = [
            it
            for it in rem_after_cover
            if not (
                it.kind == "note_block"
                and not it.fact_paths
                and any(
                    (
                        "CONTINUED ON ATTACHED" in ln.upper()
                        or "CONTINUED OVERLEAF" in ln.upper()
                        or "CONTINUED ON RIDER" in ln.upper()
                    )
                    for ln in it.full_lines
                )
            )
        ]
        # Verify at least 1 container actually landed on Page 0; otherwise classify as rider_only
        spilled_from_prefix = sum(1 for it in rem_sp_clean if it.kind == "container_row")
        if spilled_from_prefix >= k_cov:
            equipment_disclosure_mode = "rider_only"
        rider_table_items = [
            *(it for it in rem_sp_clean if it.kind in ("narrative_row", "container_row")),
            *ctr_items_all[k_cov:],
            *deferred_totals_items,
        ]
        rider_note_items = [
            *(it for it in rem_sp_clean if it.kind not in ("narrative_row", "container_row")),
            *cover_spill_notes,
            *rider_queue,
        ]
        pending_rider_items: list[_CargoLineItem] = [*rider_table_items, *rider_note_items]
    elif has_planned_riders and equipment_disclosure_mode in (
        "preview_plus_full_rider",
        "rider_only",
    ):
        non_ctr_cover_items = [
            it for it in cargo_queue if it.kind != "container_row" and not it.is_totals_row
        ]
        deferred_totals_items = [it for it in cargo_queue if it.is_totals_row]
        if equipment_disclosure_mode == "preview_plus_full_rider":
            preview_ids = ", ".join(
                c.eq_id_surface for c in prepared_ctrs[: min(2, len(prepared_ctrs))]
            )
            extra_lbl = f" (+{len(prepared_ctrs) - 2} more)" if len(prepared_ctrs) > 2 else ""
            ptr_line = rng.choice(
                (
                    f"Containers: {preview_ids}{extra_lbl} — complete list attached",
                    f"UNIT(S): {preview_ids}{extra_lbl} / BALANCE PER RIDER",
                    f"EQUIPMENT: {preview_ids}{extra_lbl} (FULL DETAILS OVERLEAF)",
                )
            )
        elif len(prepared_ctrs) == 1:
            ptr_line = _apply_doc_casing(
                rng.choice(_COVER_SINGLE_CTR_POINTERS), typo.doc_caption_casing
            )
        else:
            ptr_line = _apply_doc_casing(
                rng.choice(_COVER_SCHEDULE_POINTERS).format(n=len(prepared_ctrs)),
                typo.doc_caption_casing,
            )
        ptr_item = _CargoLineItem(
            kind="note_block",
            col_values={},
            full_lines=(ptr_line,),
            fact_paths=(),
            is_overflow=False,
        )
        # Keep preview container IDs right after primary narrative so they always land on Page 0!
        if equipment_disclosure_mode == "preview_plus_full_rider" and non_ctr_cover_items:
            non_ctr_cover_items.insert(1, ptr_item)
        else:
            non_ctr_cover_items.append(ptr_item)
        cover_spill_notes_2: list[_CargoLineItem] = []
        b0_2, f0_2, rem_2, m0_2, pn0_2 = _render_single_page(
            cur_packet.cover,
            0,
            non_ctr_cover_items,
            is_cover=True,
            allow_cover_overflow_out=cover_spill_notes_2,
            has_more_pages_hint=True,
            page_rng_salt=777,
        )
        b0, f0, rem_after_cover, m0, pn0 = b0_2, f0_2, rem_2, m0_2, pn0_2
        cover_spill_notes = cover_spill_notes_2
        # Never carry cover-only schedule pointers onto the rider!
        rem_after_cover_clean = [
            it
            for it in rem_after_cover
            if not (it.kind == "note_block" and not it.fact_paths and ptr_line in it.full_lines)
        ]
        rider_table_items = [
            *(it for it in rem_after_cover_clean if it.kind in ("narrative_row", "container_row")),
            *ctr_items_all,
            *deferred_totals_items,
        ]
        rider_note_items = [
            *(
                it
                for it in rem_after_cover_clean
                if it.kind not in ("narrative_row", "container_row")
            ),
            *cover_spill_notes,
            *rider_queue,
        ]
        pending_rider_items = [*rider_table_items, *rider_note_items]
    else:
        # `cover_only` OR natural physical `genuine_split` (prefix already on Page 0, spilled suffix
        # in `rem_after_cover`!): place spilled table rows (with late totals at tail) before notes!
        rider_table_items = [
            it
            for it in prospective_rider_items
            if it.kind in ("narrative_row", "container_row") and not it.is_totals_row
        ]
        rider_totals_items = [it for it in prospective_rider_items if it.is_totals_row]
        rider_note_items = [
            it
            for it in prospective_rider_items
            if it.kind not in ("narrative_row", "container_row") and not it.is_totals_row
        ]
        pending_rider_items = [*rider_table_items, *rider_totals_items, *rider_note_items]

    # For planned non-container multi-page continuation sheets (`populate_planned_riders=True` with
    # 0-1 containers where cover absorbed all mandatory fields), synthesize a substantive, strictly
    # non-contradictory Continuation Particulars / Cargo Remarks sheet so the planned rider renders!
    if (
        not pending_rider_items
        and cur_packet.populate_planned_riders
        and has_planned_riders
    ):
        cont_hdr_line = (
            stationery.middle_particulars_clause
            if (
                stationery.middle_particulars_clause
                and len(stationery.middle_particulars_clause) <= 95
            )
            else _apply_doc_casing(
                rng.choice(
                    (
                        "PARTICULARS FURNISHED BY SHIPPER (CONTINUED)",
                        "CONTINUATION OF CARGO PARTICULARS",
                        "SHIPPER'S DECLARED CARGO DETAILS - CONTINUED",
                        "CARGO SCHEDULE CONTINUATION",
                    )
                ),
                typo.doc_caption_casing,
            )
        )
        cont_recap_lines: list[str] = [cont_hdr_line]
        if raw_desc_txt:
            cont_recap_lines.append(f"DESCRIPTION OF GOODS: {raw_desc_txt}")
        if pkg_surfaces:
            cont_recap_lines.append(f"DECLARED PACKAGES: {' ; '.join(pkg_surfaces)}")
        if gw_str or vol_str:
            cont_recap_lines.append(
                "  |  ".join(
                    p
                    for p in (
                        f"GROSS WEIGHT: {gw_str}" if gw_str else "",
                        f"MEASUREMENT: {vol_str}" if vol_str else "",
                    )
                    if p
                )
            )
        if sm_str:
            cont_recap_lines.append(f"SHIPMENT MODE: {sm_str}")
        if frt_text_inline:
            cont_recap_lines.append(frt_text_inline)
        pending_rider_items.append(
            _CargoLineItem(
                kind="note_block",
                col_values={},
                full_lines=tuple(cont_recap_lines),
                fact_paths=(),
                is_overflow=False,
            )
        )

    # Append Grand Total summary row at the tail of container rider schedules (only when a late
    # totals item is not already queued on the rider!)
    if (
        pending_rider_items
        and grand_total_rider_item is not None
        and any(it.kind == "container_row" for it in pending_rider_items)
        and not any(it.is_totals_row for it in pending_rider_items)
        and totals_placement_mode != "early_only"
    ):
        pending_rider_items.append(grand_total_rider_item)

    # Render riders with balanced slicing across planned multi-rider packets + zero-progress guard!
    rendered_riders: list[
        tuple[
            RenderPageBlueprint,
            VectorPageSpec,
            VectorPageSpec,
            list[FactMention],
            list[tuple[str, BoxTuple, float, bool]],
        ]
    ] = []
    used_riders: list[RenderPageBlueprint] = []
    rider_cursor = 0
    while pending_rider_items and (
        rider_cursor < len(cur_packet.riders)
        or (extra_rider_factory is not None and overflow_riders_added < max_extra_riders)
    ):
        if rider_cursor >= len(cur_packet.riders):
            assert extra_rider_factory is not None
            new_rider = extra_rider_factory(cur_packet, seed + 5003 * (overflow_riders_added + 1))
            cur_packet = cur_packet.with_appended_rider(new_rider)
            overflow_riders_added += 1
        rider_bp = align_rider_table_header(cur_packet.riders[rider_cursor], page_width_pt)
        rem_planned = max(1, len(cur_packet.riders) - rider_cursor)
        # Split container schedules evenly when >=2 riders are planned (so every rider is dense!)
        if rem_planned >= 2 and len(pending_rider_items) >= rem_planned * 2:
            take_n = max(2, math.ceil(len(pending_rider_items) / rem_planned))
            batch_items = pending_rider_items[:take_n]
            deferred_tail = pending_rider_items[take_n:]
        else:
            batch_items = pending_rider_items
            deferred_tail = []

        before_n = len(batch_items)
        br, fr, after_batch, mr, pnr = _render_single_page(
            rider_bp,
            1 + len(rendered_riders),
            batch_items,
            is_cover=False,
            allow_cover_overflow_out=[],
            has_more_pages_hint=(bool(deferred_tail) or len(batch_items) > 10),
        )
        if len(after_batch) >= before_n:
            # R3 FIX: Zero-progress rider guard! Never emit an empty rider or spin forever.
            rider_cursor += 1
            if rider_cursor >= len(cur_packet.riders) and (
                extra_rider_factory is None or overflow_riders_added >= max_extra_riders
            ):
                break
            continue
        pending_rider_items = [*after_batch, *deferred_tail]
        used_riders.append(rider_bp)
        rendered_riders.append((rider_bp, br, fr, mr, pnr))
        rider_cursor += 1

    # Sync final packet rider list & legal pages so `all_pages()` and `PAGE k OF N` match 100%!
    cur_packet = MultiPagePacketBlueprint(
        packet_id=cur_packet.packet_id,
        carrier=cur_packet.carrier,
        form_style=cur_packet.form_style,
        has_freight_grid=cur_packet.has_freight_grid,
        aspect_ratio=cur_packet.aspect_ratio,
        topology_mode=cur_packet.topology_mode,
        cover=replace(cur_packet.cover, freight_plan=delivered_freight_plan),
        riders=tuple(used_riders),
        legal_page=cur_packet.legal_page,
        extra_legal_pages=cur_packet.extra_legal_pages,
        duplex_legal_after_cover=cur_packet.duplex_legal_after_cover,
        populate_planned_riders=cur_packet.populate_planned_riders,
    )

    # Render all Legal Terms reverse pages (each with distinct salt for varied article ordering)
    rendered_legals: list[
        tuple[
            RenderPageBlueprint,
            VectorPageSpec,
            VectorPageSpec,
            list[FactMention],
            list[tuple[str, BoxTuple, float, bool]],
        ]
    ] = []
    for l_idx, leg_bp in enumerate(cur_packet.legal_pages()):
        bl, fl, _, ml, pnl = _render_single_page(
            leg_bp,
            1 + len(rendered_riders) + l_idx,
            [],
            is_cover=False,
            allow_cover_overflow_out=[],
            has_more_pages_hint=False,
            page_rng_salt=3001 * (l_idx + 1),
        )
        rendered_legals.append((leg_bp, bl, fl, ml, pnl))

    # Assemble final ordered page sequence matching `cur_packet.all_pages()` (honoring duplex!)
    ordered_bundles: list[
        tuple[
            VectorPageSpec,
            VectorPageSpec,
            list[FactMention],
            list[tuple[str, BoxTuple, float, bool]],
        ]
    ] = [(b0, f0, m0, pn0)]
    rem_legals_q = list(rendered_legals)
    if cur_packet.duplex_legal_after_cover and rem_legals_q:
        _, bl0, fl0, ml0, pnl0 = rem_legals_q.pop(0)
        ordered_bundles.append((bl0, fl0, ml0, pnl0))
        for _, br_i, fr_i, mr_i, pnr_i in rendered_riders:
            ordered_bundles.append((br_i, fr_i, mr_i, pnr_i))
            if rem_legals_q:
                _, bl_k, fl_k, ml_k, pnl_k = rem_legals_q.pop(0)
                ordered_bundles.append((bl_k, fl_k, ml_k, pnl_k))
        for _, bl_k, fl_k, ml_k, pnl_k in rem_legals_q:
            ordered_bundles.append((bl_k, fl_k, ml_k, pnl_k))
    else:
        for _, br_i, fr_i, mr_i, pnr_i in rendered_riders:
            ordered_bundles.append((br_i, fr_i, mr_i, pnr_i))
        for _, bl_k, fl_k, ml_k, pnl_k in rem_legals_q:
            ordered_bundles.append((bl_k, fl_k, ml_k, pnl_k))

    blank_specs: list[VectorPageSpec] = []
    filled_specs: list[VectorPageSpec] = []
    deferred_page_num_slots: list[list[tuple[str, BoxTuple, float, bool]]] = []
    for final_p_idx, (bsp_o, fsp_o, m_o, pn_o) in enumerate(ordered_bundles):
        blank_specs.append(bsp_o)
        filled_specs.append(fsp_o)
        deferred_page_num_slots.append(pn_o)
        mentions.extend(replace(fm, page_index=final_p_idx) for fm in m_o)

    # R3 FIX: Emit `PAGE k OF N` AFTER total page count N is locked (zero stale counters &
    # zero duplicate `PAGE PAGE k OF N` when the box already drew a `PAGE` caption!).
    final_total_pages = len(filled_specs)
    final_blank_specs: list[VectorPageSpec] = []
    final_filled_specs: list[VectorPageSpec] = []
    for p_idx, (bsp, fsp, p_slots) in enumerate(
        zip(blank_specs, filled_specs, deferred_page_num_slots, strict=True)
    ):
        if not p_slots:
            final_blank_specs.append(bsp)
            final_filled_specs.append(fsp)
            continue
        extra_pn_lines: list[VectorTextLine] = []
        target_short = f"{p_idx + 1}/{final_total_pages}"
        for rid, slot_box, p_h_pt, has_page_cap in p_slots:
            target_long = (
                f"{p_idx + 1} OF {final_total_pages}"
                if has_page_cap
                else f"PAGE {p_idx + 1} OF {final_total_pages}"
            )
            ok_p, p_ls, _ = _render_box_text_lines(
                target_long,
                slot_box,
                page_width_pt,
                p_h_pt,
                carrier.entry_font,
                nom_fs=min(7.6, typo.entry_nom_fs),
                min_fs=4.8,
                color_rgb=(0.04, 0.04, 0.04),
                region_id=rid,
            )
            if not ok_p or len(p_ls) > 1:
                ok_s2, p_ls2, _ = _render_box_text_lines(
                    target_short,
                    slot_box,
                    page_width_pt,
                    p_h_pt,
                    carrier.entry_font,
                    nom_fs=min(7.6, typo.entry_nom_fs),
                    min_fs=4.8,
                    color_rgb=(0.04, 0.04, 0.04),
                    region_id=rid,
                )
                if ok_s2:
                    p_ls = p_ls2
                    ok_p = True
            if ok_p:
                extra_pn_lines.extend(p_ls)
        if extra_pn_lines:
            fsp_upd = VectorPageSpec(
                aspect_ratio=fsp.aspect_ratio,
                page_width_pt=fsp.page_width_pt,
                rects=fsp.rects,
                rules=fsp.rules,
                text_lines=tuple((*fsp.text_lines, *extra_pn_lines)),
                page_role=fsp.page_role,
            )
            if validate:
                validate_page_geometry(
                    fsp_upd, check_text_overlaps=True, check_horizontal_ink_bounds=True
                )
            final_blank_specs.append(bsp)
            final_filled_specs.append(fsp_upd)
        else:
            final_blank_specs.append(bsp)
            final_filled_specs.append(fsp)
    blank_specs = final_blank_specs
    filled_specs = final_filled_specs

    # 6. Strict Fact-to-Mention Conservation Audit (R4: NO loose substring fallback for
    #    serviceMode.*, numberOfOriginals, or sizeType so boilerplate never grants false credit!).
    cover_preprint = " ".join(
        " ".join(ln.text for ln in blank_specs[0].text_lines).split()
    ).casefold()
    all_rendered_text = " ".join(ln.text for pg in filled_specs for ln in pg.text_lines if ln.text)
    all_rendered_alnum = _norm_alnum(all_rendered_text)
    mentioned_paths = {m.fact_path for m in mentions}
    required_facts = _collect_required_r35_facts(target)
    missing: list[str] = []
    for fp, val in required_facts:
        if fp in mentioned_paths:
            continue
        if (
            fp.startswith("serviceMode.")
            or fp == "numberOfOriginals"
            or fp.endswith(".sizeType")
            or ".flashPoint.temperature." in fp
        ):
            missing.append(fp)
            continue
        if fp in ("issueDate", "shippedOnBoardDate"):
            formatted_d = _format_date_surface(val, date_fmt)
            if _norm_alnum(formatted_d) in all_rendered_alnum:
                continue
        elif _norm_alnum(val) and _norm_alnum(val) in all_rendered_alnum:
            continue
        missing.append(fp)

    overflow_fact_count = sum(1 for m in mentions if m.overflowed)
    conservation = FactConservationReport(
        conservation_ok=(len(missing) == 0 and len(pending_rider_items) == 0),
        total_facts=len(required_facts),
        placed_facts=len(required_facts) - len(missing),
        overflow_facts=overflow_fact_count,
        missing_facts=tuple(missing),
        mentions=tuple(mentions),
    )

    # Verify zero carrier-null contradictions on Page 0
    carrier_contradictions = 0
    if not carrier_name:
        p0_text = " ".join(ln.text for ln in filled_specs[0].text_lines)
        if re.search(
            r"(?<![-\w])CARRIER\s*:\s*[A-Z]{4,}|\bSIGNED\s+FOR\s+(?:THE\s+CARRIER\s+)?[A-Z].*?\b(?:LTD|LIMITED|LINES?|SHIPPING|MARITIME)\b",
            p0_text,
            re.I,
        ):
            carrier_contradictions = 1

    return ClerkedPacketBundle(
        document_id=document_id,
        packet=cur_packet,
        document_spec=VectorDocumentSpec(document_id=document_id, pages=tuple(filled_specs)),
        blank_document_spec=VectorDocumentSpec(
            document_id=f"{document_id}_blank", pages=tuple(blank_specs)
        ),
        target=target_copy,
        disjoint_verbatim_segments=disjoint_out,
        conservation=conservation,
        pages_rendered=len(filled_specs),
        overflow_riders_added=overflow_riders_added,
        carrier_contradictions=carrier_contradictions,
        clerk_meta={
            "topology_mode": cur_packet.topology_mode,
            "table_delivery": {
                page.page_id: table_receipts[page.page_id]
                for page in cur_packet.all_pages()
                if table_receipts.get(page.page_id)
            },
            "form_style": cur_packet.form_style,
            "has_freight_grid": cur_packet.has_freight_grid,
            "aspect_ratio": round(cur_packet.aspect_ratio, 4),
            "particulars_placement": (
                "not_requested"
                if not particulars
                else "cover"
                if " ".join(particulars.split()).casefold() in cover_preprint
                else "unplaced"
            ),
            **(
                {
                    "measured_print": {
                        "protocol": PRINT_PROTOCOL,
                        "size_pt": paper.size_pt,
                        "left_pt": paper.left_pt,
                        "top_pt": paper.top_pt,
                        "centered_roles": sorted(paper.centered),
                        "cover_captions": print_decisions,
                    }
                }
                if paper is not None
                else {}
            ),
            "typo_profile": typo.name,
            "doc_caption_casing": typo.doc_caption_casing,
            "carrier_placement_style": carrier_placement_style,
            "equipment_disclosure_mode": equipment_disclosure_mode,
            "totals_placement_mode": totals_placement_mode,
            "net_wt_style": net_wt_style,
            "marks_on_rider": eff_marks_on_rider,
            "exporter_country_rendered": exporter_country_rendered,
            "service_mode_bare": sm_want_bare,
            "pages_rendered": len(filled_specs),
            "planned_riders": len(packet.riders),
            "overflow_riders_added": overflow_riders_added,
            "has_legal_page": cur_packet.legal_page is not None,
            "n_legal_pages": len(cur_packet.legal_pages()),
            "duplex_legal_after_cover": cur_packet.duplex_legal_after_cover,
            "unplaced_cargo_items": len(pending_rider_items),
            "conservation_ok": conservation.conservation_ok,
            "missing_facts": list(conservation.missing_facts),
            "scan_profile": str(render_meta.get("scan_profile") or "digital"),
            "dpi": int(render_meta.get("dpi") or 200),
            "stationery_profile_id": stationery.profile_id,
            "stationery_provenance": stationery.provenance,
            "stationery_tier": stationery.carrier_tier,
            "use_numbered_boxes": stationery.use_numbered_boxes,
            "has_middle_particulars_clause": stationery.middle_particulars_clause is not None,
            "corridor": str(render_options.get("corridor") or ""),
            "cargo_qty_mode": str(render_options.get("cargo_qty_mode") or ""),
        },
    )


__all__ = [
    "ClerkedPacketBundle",
    "ExtraRiderFactory",
    "FactConservationReport",
    "FactMention",
    "clerk_fill_r35_packet",
]
